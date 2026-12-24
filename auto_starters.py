"""
auto_starters.py — automatic starting-QB resolution (replaces the hand-kept
starting_qb_injuries_<year>.py module).

For the upcoming week, the starter at each team is the top depth-chart QB who
isn't ruled Out / on IR. Returns (typical, current) dicts keyed by UPPERCASE team
abbreviation, with values = the QB's player_name as it appears in
nflreadpy.load_player_stats — so daily_2's qb_rating_map (keyed by player_name)
rates the resolved starter directly.

  typical  = depth-chart QB1 (or season primary), the team's normal starter
  current  = top depth-chart QB available for the upcoming week (injuries applied)

So if the normal starter is ruled out, `current` rolls to the backup, the sim
rates the backup, and (because daily_2 writes current into *_Starting_QB) the
game-detail card shows the backup and pulls his splits — no manual upkeep.
"""
import numpy as np
import pandas as pd

RESERVE_STATUSES = ("RES", "EXE", "E01")


def _gsis_to_name(year):
    """gsis_id -> player_name exactly as load_player_stats spells it (so names
    match qb_rating_map); fall back to the season primary passer per team."""
    import nflreadpy as nfl
    stats = nfl.load_player_stats(seasons=[year]).to_pandas()
    qbs = stats[stats.get("position") == "QB"].copy() if "position" in stats.columns else stats
    id_col = next((c for c in ("player_id", "gsis_id") if c in qbs.columns), None)
    name_col = next((c for c in ("player_name", "player_display_name") if c in qbs.columns), None)
    g2n = {}
    if id_col and name_col:
        g2n = qbs.dropna(subset=[id_col, name_col]).set_index(id_col)[name_col].to_dict()
    return {str(k): v for k, v in g2n.items()}


def _nfl_week(fallback):
    """The raw NFL week (what load_injuries keys on), not the Circa-shifted one."""
    try:
        from season_dates import resolve_week_context
        return int(resolve_week_context().starting_week)
    except Exception:
        return fallback


def _out_qbs(year, nfl_week):
    """set of gsis_id QBs unavailable for the week (Out/Doubtful + IR/reserve)."""
    import nflreadpy as nfl
    import polars as pl
    out = set()
    try:
        inj = nfl.load_injuries(seasons=[year]).filter(
            (pl.col("week") == nfl_week)
            & (pl.col("report_status").is_in(["Out", "Doubtful"])) )
        for r in inj.select(["gsis_id", "position", "report_status"]).to_dicts():
            # Doubtful QBs usually don't start; treat Out/Doubtful as unavailable.
            if r.get("gsis_id") and r.get("position") == "QB":
                out.add(str(r["gsis_id"]))
    except Exception:
        pass
    try:
        rw = nfl.load_rosters_weekly(seasons=[year])
        res = rw.filter((pl.col("status").is_in(list(RESERVE_STATUSES)))
                        & (pl.col("position") == "QB"))
        for r in res.select(["gsis_id"]).to_dicts():
            if r.get("gsis_id"):
                out.add(str(r["gsis_id"]))
    except Exception:
        pass
    return out


def _as_of():
    """Pipeline as-of datetime when replaying history (run_config), else None (live)."""
    try:
        from run_config import as_of_datetime, is_replay
        if is_replay():
            return as_of_datetime()
    except Exception:
        pass
    return None


def _qb_depth(year, as_of=None):
    """team(abbr) -> [gsis_id,...] ordered by depth (pos_rank).

    Uses the most recent depth-chart snapshot at or before `as_of` (so a
    historical replay doesn't see future charts); with as_of=None it uses the
    latest snapshot, i.e. identical to live behavior."""
    import nflreadpy as nfl
    dc = nfl.load_depth_charts(seasons=[year]).to_pandas()
    qb = dc[dc["pos_abb"] == "QB"].copy() if "pos_abb" in dc.columns else dc[dc.get("position") == "QB"].copy()
    if "dt" in qb.columns:
        qb["dt"] = pd.to_datetime(qb["dt"], errors="coerce", utc=True).dt.tz_localize(None)
        if as_of is not None:
            qb = qb[qb["dt"] <= pd.Timestamp(as_of)]
        if not qb.empty:
            qb = qb[qb["dt"] == qb["dt"].max()]       # latest snapshot <= as_of
    qb = qb.dropna(subset=["gsis_id"])
    qb["pos_rank"] = pd.to_numeric(qb["pos_rank"], errors="coerce").fillna(99)
    depth = {}
    for team, grp in qb.sort_values("pos_rank").groupby("team"):
        depth[str(team).strip().upper()] = [str(g) for g in grp["gsis_id"].tolist()]
    return depth


def resolve_starters(year, upcoming_week):
    """Return (typical, current) dicts {TEAM_ABBR: qb_player_name}."""
    as_of = _as_of()                 # None on live runs; a past date when replaying
    depth = _qb_depth(year, as_of=as_of)
    g2n = _gsis_to_name(year)
    # Injuries key on the raw NFL week, not the Circa-shifted upcoming_week.
    nfl_week = _nfl_week(upcoming_week)
    out = _out_qbs(year, nfl_week) if nfl_week else set()

    typical, current = {}, {}
    for team, ids in depth.items():
        if not ids:
            continue
        # typical = QB1 on the chart
        qb1 = ids[0]
        if qb1 in g2n:
            typical[team] = g2n[qb1]
        # current = first available QB (not Out/IR); if all out, keep QB1
        avail = next((g for g in ids if g not in out), ids[0])
        if avail in g2n:
            current[team] = g2n[avail]
    return typical, current


if __name__ == "__main__":
    import sys
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
    week = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    typ, cur = resolve_starters(year, week)
    print(f"Resolved starters for {year} week {week}: {len(cur)} teams")
    changed = [(t, typ.get(t), cur.get(t)) for t in sorted(cur) if typ.get(t) != cur.get(t)]
    print("\nAll current starters:")
    for t in sorted(cur):
        flag = "  <-- backup (starter out)" if typ.get(t) != cur.get(t) else ""
        print(f"  {t}: {cur[t]}{flag}")
    print(f"\nStarter changes from injury: {len(changed)}")
