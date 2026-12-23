"""
injury_impact.py — turn the injury report into per-unit rating adjustments.

Combines the 2025 on/off impact (build_player_impact.py) with each player's 2026
snap share and the current injury report to produce, per (week, team), the
expected EPA/play drop for that team's OFFENSE and DEFENSE when the listed
players are missing.

  per-player EPA drop = shrunk_impact (2025) × snap_share (2026) × status_weight
  unit EPA drop       = sum of per-player drops in that phase

daily_2 uses these two ways:
  • GSF rating:  points = unit_epa_drop × projected plays in that phase
  • Monte Carlo: subtract unit_epa_drop from that unit per play, and widen its
    variance a touch for the extra backup unpredictability.

Status weights: Out / IR / reserve = 1.0, Doubtful = 0.75, Questionable = 0.25.
QBs are skipped (daily_2's starting_qb mechanism handles them). Players with no
2025 impact data (e.g. 2026 rookies) contribute 0 — matching the "replacement
backup impact is minimal" assumption.

v1 note: on/off impacts use a garbage-time + opponent filter (not a full
down/distance regression yet), so rotational-player values are approximate.
"""
import os

import numpy as np
import pandas as pd

IMPACT_PATH = os.path.join("nfl-power-ratings", "game_detail_cache",
                           "player_impact_2025.csv")

STATUS_WEIGHT = {
    "Out": 1.0, "IR": 1.0, "Reserve": 1.0, "Doubtful": 0.75, "Questionable": 0.25,
}
RESERVE_STATUSES = ("RES", "EXE", "E01")   # weekly-roster codes that mean "out"
# Variance widening: a unit missing this much EPA/play gets its sim sigma bumped.
VAR_PER_EPA = 1.5   # sigma multiplier grows by this × epa_drop (capped)
VAR_CAP = 1.25
# v1 guardrail: cap a unit's total EPA/play drop so linear stacking of many
# listed players can't produce an absurd adjustment. True diminishing-returns
# (vacated-snap accounting) is a Phase-B refinement. ~0.09 EPA/play ≈ 5.7 pts/63.
UNIT_CAP = 0.09


def load_player_impact(path=IMPACT_PATH):
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    return {str(r["gsis_id"]): {"phase": r["phase"],
                                "impact": float(r["shrunk_impact"]),
                                "position": r.get("position")}
            for _, r in df.iterrows()}


def build_snap_share(year):
    """gsis_id -> {'offense': share, 'defense': share, 'special': share}, the
    player's normal snap share (median over games where they actually played a
    meaningful share, so early-exit/injury games don't deflate it)."""
    import nflreadpy as nfl
    import polars as pl
    sc = nfl.load_snap_counts(seasons=[year]).to_pandas()
    players = nfl.load_players().to_pandas()
    # pfr_id -> gsis_id (snap counts key on pfr id); fall back to name.
    pfr_col = next((c for c in ("pfr_id", "pfr_player_id", "gsis_pfr_id") if c in players.columns), None)
    name_col = "display_name" if "display_name" in players.columns else "full_name"
    pfr_to_gsis = (players.dropna(subset=[pfr_col]).set_index(pfr_col)["gsis_id"].to_dict()
                   if pfr_col else {})
    name_to_gsis = players.dropna(subset=[name_col]).set_index(name_col)["gsis_id"].to_dict()

    def to_gsis(row):
        g = pfr_to_gsis.get(row.get("pfr_player_id"))
        return g or name_to_gsis.get(row.get("player"))

    sc["gsis_id"] = sc.apply(to_gsis, axis=1)
    sc = sc.dropna(subset=["gsis_id"])
    out = {}
    for gid, grp in sc.groupby("gsis_id"):
        rec = {}
        for phase, col in (("offense", "offense_pct"), ("defense", "defense_pct"),
                           ("special", "st_pct")):
            if col in grp.columns:
                # 75th percentile of meaningful-participation games = the player's
                # normal healthy share, robust to early-exit and ramp-up games
                # (median under-counts a player returning from injury).
                vals = grp[col][grp[col] > 0.25]
                rec[phase] = float(vals.quantile(0.75)) if len(vals) else 0.0
        out[str(gid)] = rec
    return out


def _reserve_index(year):
    """{(week, team): set(gsis_id)} of players on reserve/IR that week."""
    import nflreadpy as nfl
    import polars as pl
    try:
        rw = nfl.load_rosters_weekly(seasons=[year])
    except Exception:
        return {}
    res = rw.filter(pl.col("status").is_in(list(RESERVE_STATUSES)))
    idx = {}
    for r in res.select(["week", "team", "gsis_id"]).to_dicts():
        if r.get("gsis_id"):
            idx.setdefault((int(r["week"]), r["team"]), set()).add(r["gsis_id"])
    return idx


def build_injury_index(year):
    """{(week, team_abbr): {'offense': epa_drop, 'defense': epa_drop,
    'off_var': mult, 'def_var': mult, 'detail': [...]}}.

    Combines the weekly injury report (Out/Doubtful/Questionable) with reserve/IR
    lists. A player's phase comes from their 2025 impact record."""
    import nflreadpy as nfl
    impact = load_player_impact()
    if not impact:
        print("  [injury] no player_impact file — run build_player_impact.py first.")
        return {}
    snap = build_snap_share(year)
    reserve = _reserve_index(year)

    # Start from reserve/IR (weight 1.0), then layer the weekly report.
    entries = {}   # (week, team) -> {gsis_id: status}
    for (wk, team), gids in reserve.items():
        for g in gids:
            entries.setdefault((wk, team), {})[g] = "IR"
    try:
        inj = nfl.load_injuries(seasons=[year])
        for r in inj.filter(
                __import__("polars").col("report_status").is_in(["Out", "Doubtful", "Questionable"])
            ).select(["week", "team", "gsis_id", "report_status"]).to_dicts():
            g = r.get("gsis_id")
            if not g:
                continue
            key = (int(r["week"]), r["team"])
            # Don't downgrade an IR entry to a weekly status.
            if entries.get(key, {}).get(g) != "IR":
                entries.setdefault(key, {})[g] = r["report_status"]
    except Exception as e:
        print(f"  [injury] load_injuries failed: {e}")

    index = {}
    for (wk, team), players in entries.items():
        off_drop = def_drop = 0.0
        detail = []
        for gid, status in players.items():
            imp = impact.get(str(gid))
            if imp is None:
                continue   # no 2025 data (rookie/limited) -> ~0
            phase = imp["phase"]
            if phase == "special":
                continue   # ST handled minimally; skip for core
            share = snap.get(str(gid), {}).get(phase)
            if share is None or share <= 0:
                continue   # not a 2026 contributor
            w = STATUS_WEIGHT.get(status, 0.0)
            drop = imp["impact"] * share * w
            if phase == "offense":
                off_drop += drop
            else:
                def_drop += drop
            detail.append({"gsis_id": gid, "status": status, "phase": phase,
                           "snap_share": round(share, 3), "impact": imp["impact"],
                           "epa_drop": round(drop, 4)})
        if not detail:
            continue
        off_drop = min(off_drop, UNIT_CAP)   # v1 stacking guardrail
        def_drop = min(def_drop, UNIT_CAP)
        index[(wk, team)] = {
            "offense": round(off_drop, 4),
            "defense": round(def_drop, 4),
            "off_var": round(min(VAR_CAP, 1 + VAR_PER_EPA * off_drop), 3),
            "def_var": round(min(VAR_CAP, 1 + VAR_PER_EPA * def_drop), 3),
            "detail": detail,
        }
    return index


def points_from_drop(epa_drop, projected_plays):
    """Convert a unit EPA/play drop into a point adjustment for the GSF rating."""
    return round(epa_drop * projected_plays, 2)


if __name__ == "__main__":
    # Demo / validation: show the biggest team-week injury hits this season.
    import sys
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
    idx = build_injury_index(year)
    rows = sorted(idx.items(), key=lambda kv: kv[1]["offense"] + kv[1]["defense"], reverse=True)
    print(f"\nTop injury-impacted team-weeks, {year} (EPA/play drop):")
    for (wk, team), v in rows[:12]:
        print(f"  W{wk} {team}: off {v['offense']:+.3f} def {v['defense']:+.3f} "
              f"| ~pts off@63 {points_from_drop(v['offense'],63)} def@63 {points_from_drop(v['defense'],63)} "
              f"| {len(v['detail'])} players")
