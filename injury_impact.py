"""
injury_impact.py — turn the injury report + roster changes into per-unit rating
adjustments for daily_2.

Combines the prior season's on/off impact (build_player_impact.py) with each
player's current snap share and the current injury report to produce, per
(week, team), the expected EPA/play drop for that team's OFFENSE and DEFENSE.

  per-player EPA drop = impact (prior season) × snap_share × status_weight × trade_factor
  unit EPA drop       = Σ non-QB drops (capped) + Σ QB drops (uncapped)

Seasons are dynamic: impact comes from `current_season - 1` (the latest season
with per-play participation), everything else from the current season — so next
year it rolls to 2026 impact automatically.

Roster changes:
  • Traded player — impact follows the player to his new team (injury/IR data
    carries the current team); because the fit is uncertain, it's leaned toward
    the positional prior via TRADE_FACTOR.
  • Departed player (cut / retired, e.g. Rodgers) — never appears in a team's
    injury/IR list, so it's never re-subtracted (the team's rating + the
    replacement already reflect the loss); it's logged in the weekly diffs.

Status weights: Out/IR/reserve = 1.0, Doubtful = 0.75, Questionable = 0.25.
QBs are included (include_qb=True) and use the quality-aware over-replacement
value; set include_qb=False if daily_2's starting_qb mechanism owns QBs instead.
"""
import os

import numpy as np
import pandas as pd

CACHE_DIR = os.path.join("nfl-power-ratings", "game_detail_cache")

STATUS_WEIGHT = {"Out": 1.0, "IR": 1.0, "Reserve": 1.0, "Doubtful": 0.75, "Questionable": 0.25}
RESERVE_STATUSES = ("RES", "EXE", "E01")
VAR_PER_EPA = 1.5
VAR_CAP = 1.25
UNIT_CAP = 0.09          # cap on the NON-QB stacked drop per unit (QB added on top)
TRADE_FACTOR = 0.6       # lean a traded player's impact toward the prior


def current_year():
    try:
        from season_dates import resolve_week_context
        return int(resolve_week_context().target_year)
    except Exception:
        from datetime import datetime
        n = datetime.now()
        return n.year if n.month >= 6 else n.year - 1


def load_player_impact(impact_season):
    path = os.path.join(CACHE_DIR, f"player_impact_{impact_season}.csv")
    if not os.path.exists(path):
        print(f"  [injury] missing {path} — run build_player_impact.py --season {impact_season}")
        return {}
    df = pd.read_csv(path)
    return {str(r["gsis_id"]): {"phase": r["phase"], "impact": float(r["shrunk_impact"]),
                                "position": r.get("position"), "team": r.get("team")}
            for _, r in df.iterrows()}


# Blend each player's impact across the previous two seasons, recency-weighted.
# Weights are renormalized over whichever seasons a player actually appears in,
# so a one-season player (rookie / missed a full year) keeps his full impact
# rather than being dampened toward zero by a flat multiplier.
IMPACT_BLEND_WEIGHTS = (0.75, 0.25)   # (latest season, season before it)


def load_player_impact_blended(latest_season, weights=IMPACT_BLEND_WEIGHTS):
    """Recency-weighted blend of player_impact_{latest_season}.csv and
    player_impact_{latest_season-1}.csv. Metadata (phase/position/team) comes from
    the latest season a player appears in. Falls back to whichever single season
    exists if the other is missing."""
    w1, w2 = weights
    s1 = load_player_impact(latest_season)          # most recent prior season
    s2 = load_player_impact(latest_season - 1)      # two seasons back
    if not s2:
        return s1                                   # only the latest season available
    if not s1:
        print(f"  [injury] no {latest_season} impact — using {latest_season - 1} only")
        return s2
    blended = {}
    for gid in set(s1) | set(s2):
        a, b = s1.get(gid), s2.get(gid)
        if a and b:
            imp = (w1 * a["impact"] + w2 * b["impact"]) / (w1 + w2)
            meta = a
        elif a:
            imp, meta = a["impact"], a            # only latest season
        else:
            imp, meta = b["impact"], b            # only two-seasons-ago
        blended[gid] = {"phase": meta["phase"], "impact": imp,
                        "position": meta.get("position"), "team": meta.get("team")}
    return blended


def build_snap_share(year):
    import nflreadpy as nfl
    sc = nfl.load_snap_counts(seasons=[year]).to_pandas()
    players = nfl.load_players().to_pandas()
    pfr_col = next((c for c in ("pfr_id", "pfr_player_id", "gsis_pfr_id") if c in players.columns), None)
    name_col = "display_name" if "display_name" in players.columns else "full_name"
    pfr_to_gsis = (players.dropna(subset=[pfr_col]).set_index(pfr_col)["gsis_id"].to_dict()
                   if pfr_col else {})
    name_to_gsis = players.dropna(subset=[name_col]).set_index(name_col)["gsis_id"].to_dict()
    sc["gsis_id"] = sc.apply(
        lambda r: pfr_to_gsis.get(r.get("pfr_player_id")) or name_to_gsis.get(r.get("player")), axis=1)
    sc = sc.dropna(subset=["gsis_id"])
    out = {}
    for gid, grp in sc.groupby("gsis_id"):
        rec = {}
        for phase, col in (("offense", "offense_pct"), ("defense", "defense_pct"), ("special", "st_pct")):
            if col in grp.columns:
                vals = grp[col][grp[col] > 0.25]
                rec[phase] = float(vals.quantile(0.75)) if len(vals) else 0.0
        out[str(gid)] = rec
    return out


def _rosters(year):
    """(current_team_by_gsis, reserve_index). current_team = latest week a player
    appears on any roster; reserve_index = {(week,team): set(gsis_id)} on IR/reserve."""
    import nflreadpy as nfl
    import polars as pl
    try:
        rw = nfl.load_rosters_weekly(seasons=[year])
    except Exception:
        return {}, {}
    df = rw.select([c for c in ["week", "team", "gsis_id", "status"] if c in rw.columns]).to_pandas()
    df = df.dropna(subset=["gsis_id"])
    current_team = (df.sort_values("week").groupby("gsis_id")["team"].last().to_dict())
    reserve = {}
    for _, r in df[df["status"].isin(RESERVE_STATUSES)].iterrows():
        reserve.setdefault((int(r["week"]), r["team"]), set()).add(str(r["gsis_id"]))
    return {str(k): v for k, v in current_team.items()}, reserve


def _entries(year, reserve):
    """(week, team) -> {gsis_id: status} from reserve/IR + the weekly report."""
    import nflreadpy as nfl
    import polars as pl
    entries = {}
    for (wk, team), gids in reserve.items():
        for g in gids:
            entries.setdefault((wk, team), {})[g] = "IR"
    try:
        inj = nfl.load_injuries(seasons=[year]).filter(
            pl.col("report_status").is_in(["Out", "Doubtful", "Questionable"]))
        for r in inj.select(["week", "team", "gsis_id", "report_status"]).to_dicts():
            g = r.get("gsis_id")
            if not g:
                continue
            key = (int(r["week"]), r["team"])
            if entries.get(key, {}).get(g) != "IR":
                entries.setdefault(key, {})[g] = r["report_status"]
    except Exception as e:
        print(f"  [injury] load_injuries failed: {e}")
    return entries


def build_injury_index(year=None, include_qb=True):
    year = year or current_year()
    impact = load_player_impact_blended(year - 1)
    if not impact:
        return {}
    snap = build_snap_share(year)
    current_team, reserve = _rosters(year)
    entries = _entries(year, reserve)

    index = {}
    for (wk, team), players in entries.items():
        off_qb = off_nonqb = def_drop = 0.0
        detail = []
        for gid, status in players.items():
            imp = impact.get(str(gid))
            if imp is None:
                continue
            is_qb = imp["position"] == "QB"
            if is_qb and not include_qb:
                continue
            phase = imp["phase"]
            if phase == "special":
                continue
            share = 1.0 if is_qb else snap.get(str(gid), {}).get(phase, 0.0)
            if share <= 0:
                continue
            w = STATUS_WEIGHT.get(status, 0.0)
            # Traded: player's current team differs from his prior-season team.
            traded = current_team.get(str(gid)) not in (None, imp.get("team"))
            tf = TRADE_FACTOR if traded else 1.0
            drop = imp["impact"] * share * w * tf
            if phase == "offense":
                if is_qb:
                    off_qb += drop
                else:
                    off_nonqb += drop
            else:
                def_drop += drop
            detail.append({"gsis_id": gid, "status": status, "position": imp["position"],
                           "phase": phase, "snap_share": round(share, 3),
                           "traded": traded, "epa_drop": round(drop, 4)})
        if not detail:
            continue
        off_drop = min(off_nonqb, UNIT_CAP) + off_qb      # QB uncapped
        def_drop = min(def_drop, UNIT_CAP)
        index[(wk, team)] = {
            "offense": round(off_drop, 4), "defense": round(def_drop, 4),
            "off_var": round(min(VAR_CAP, 1 + VAR_PER_EPA * off_drop), 3),
            "def_var": round(min(VAR_CAP, 1 + VAR_PER_EPA * def_drop), 3),
            "detail": detail,
        }
    return index


def build_weekly_diffs(year=None, include_qb=True):
    """Per-team week-over-week availability changes (new out, returned, status
    change). Saved to game_detail_cache/injury_diffs_<year>.csv for tracking."""
    year = year or current_year()
    idx = build_injury_index(year, include_qb=include_qb)
    # gsis_id -> status by (team, week)
    by_team = {}
    for (wk, team), v in idx.items():
        for d in v["detail"]:
            by_team.setdefault(team, {}).setdefault(wk, {})[d["gsis_id"]] = d["status"]
    rows = []
    for team, weeks in by_team.items():
        for wk in sorted(weeks):
            prev = weeks.get(wk - 1, {})
            cur = weeks[wk]
            for g, st in cur.items():
                if g not in prev:
                    rows.append({"week": wk, "team": team, "gsis_id": g, "change": "added", "status": st})
                elif prev[g] != st:
                    rows.append({"week": wk, "team": team, "gsis_id": g, "change": "status", "status": f"{prev[g]}→{st}"})
            for g, st in prev.items():
                if g not in cur:
                    rows.append({"week": wk, "team": team, "gsis_id": g, "change": "returned", "status": st})
    out = pd.DataFrame(rows)
    if len(out):
        os.makedirs(CACHE_DIR, exist_ok=True)
        out.to_csv(os.path.join(CACHE_DIR, f"injury_diffs_{year}.csv"), index=False)
    return out


def points_from_drop(epa_drop, projected_plays):
    return round(epa_drop * projected_plays, 2)


# --- Memoized accessor for daily_2 (build once per process, look up per game) ---
_INDEX_CACHE = {}


def get_injury_index(year=None, include_qb=False):
    """Cached build_injury_index. daily_2 calls this per game row; the network
    fetch + modeling runs only on the first call. include_qb defaults to False
    because the sim's QB-rating mechanism (auto_starters + qb_rating_map) already
    owns QB quality; this index supplies only the non-QB units."""
    key = (year, bool(include_qb))
    if key not in _INDEX_CACHE:
        try:
            _INDEX_CACHE[key] = build_injury_index(year=year, include_qb=include_qb)
        except Exception as e:
            print(f"   ⚠️  injury index unavailable ({e}) — injuries treated as none")
            _INDEX_CACHE[key] = {}
    return _INDEX_CACHE[key]


def lookup(index, nfl_week, team_abbr):
    """Safe (week, team)->record lookup. Returns zero-drop record if absent."""
    rec = index.get((int(nfl_week), str(team_abbr).strip().upper()))
    if rec is None:
        return {"offense": 0.0, "defense": 0.0, "off_var": 0.0, "def_var": 0.0, "detail": []}
    return rec


# --- Team pace: scrimmage plays/game, for the EPA/play -> points conversion ---
_PACE_CACHE = {}
PACE_DEFAULT = 63.0  # league-ish fallback when a team/season has no data


def get_team_pace(year=None, min_games=4):
    """{ABBR: {'offense': off_ppg, 'defense': def_ppg}} of scrimmage plays/game.
    'offense' = the team's own offensive plays/game; 'defense' = the plays the
    team's defense faces/game. Current season; teams with < min_games played are
    blended 50/50 with the prior season, and anything still missing falls back to
    PACE_DEFAULT. Cached per year. Used by daily_2's GSF injury conversion."""
    if year is None:
        year = current_year()
    if year in _PACE_CACHE:
        return _PACE_CACHE[year]
    try:
        import nflreadpy as nfl
        import polars as pl
    except Exception:
        _PACE_CACHE[year] = {}
        return {}

    def _season(yr):
        try:
            pbp = nfl.load_pbp(seasons=[yr]).filter(pl.col("play_type").is_in(["pass", "run"]))
        except Exception:
            return {}, {}, {}
        o, d, g = {}, {}, {}
        for r in pbp.group_by("posteam").agg(
                [pl.len().alias("p"), pl.col("game_id").n_unique().alias("g")]).iter_rows(named=True):
            if r["posteam"] and r["g"]:
                o[r["posteam"]] = r["p"] / r["g"]
                g[r["posteam"]] = r["g"]
        for r in pbp.group_by("defteam").agg(
                [pl.len().alias("p"), pl.col("game_id").n_unique().alias("g")]).iter_rows(named=True):
            if r["defteam"] and r["g"]:
                d[r["defteam"]] = r["p"] / r["g"]
        return o, d, g

    o, d, g = _season(year)
    lo = sum(o.values()) / len(o) if o else PACE_DEFAULT
    ld = sum(d.values()) / len(d) if d else PACE_DEFAULT
    po, pd_ = {}, {}
    if (not o) or any(g.get(t, 0) < min_games for t in set(o) | set(d)):
        po, pd_, _ = _season(year - 1)

    pace = {}
    for t in set(o) | set(d) | set(po) | set(pd_):
        games = g.get(t, 0)
        if games >= min_games:
            off, dff = o.get(t, lo), d.get(t, ld)
        elif games > 0:                       # thin current sample: blend w/ prior
            off = 0.5 * o.get(t, lo) + 0.5 * po.get(t, lo)
            dff = 0.5 * d.get(t, ld) + 0.5 * pd_.get(t, ld)
        else:                                 # no current data: prior season, else league
            off, dff = po.get(t, lo), pd_.get(t, ld)
        pace[t] = {"offense": round(off, 1), "defense": round(dff, 1)}
    _PACE_CACHE[year] = pace
    return pace


if __name__ == "__main__":
    import sys
    yr = int(sys.argv[1]) if len(sys.argv) > 1 else None
    idx = build_injury_index(yr)
    rows = sorted(idx.items(), key=lambda kv: kv[1]["offense"] + kv[1]["defense"], reverse=True)
    print(f"\nTop injury-impacted team-weeks (EPA/play drop):")
    for (wk, team), v in rows[:12]:
        qbs = [d for d in v["detail"] if d["position"] == "QB"]
        print(f"  W{wk} {team}: off {v['offense']:+.3f} def {v['defense']:+.3f}"
              f" | pts off@63 {points_from_drop(v['offense'],63)} def@63 {points_from_drop(v['defense'],63)}"
              f"{' | QB out' if qbs else ''}")
    d = build_weekly_diffs(yr)
    print(f"\nWeekly availability diffs: {len(d)} changes logged.")
