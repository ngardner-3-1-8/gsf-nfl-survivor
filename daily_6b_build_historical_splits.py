"""
build_historical_splits.py — precompute situational ATS / O-U / SU records
(league-wide + team-specific) for the game-detail card (Phase 3).

Reads the newest cumulative season file for every year from 2020 on, tags each
team-game with the same situational buckets the live card uses (via
api.historical_splits), scores it against the spread / total / straight-up, and
tallies the records into one JSON cache:

    nfl-power-ratings/game_detail_cache/historical_splits.json

The live endpoint (api/game_detail.py) loads that JSON and, for the game being
viewed, shows the historical record for each situational spot that applies.

Run as a pipeline step (it's cheap — a few thousand team-games):
    python build_historical_splits.py            # all years 2020..latest
    python build_historical_splits.py --since 2020
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from api.historical_splits import (
    SPLITS_PATH, active_buckets, add_outcome, ats_result, build_team_schedule,
    derive_game_context, empty_record, su_result, team_betting_spread,
    total_result,
)

DATA_DIR = "nfl-power-ratings"
FIRST_SEASON = 2020


def _num(v):
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return None
        f = float(v)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _yes(v):
    return str(v).strip() in ("Yes", "True", "true", "1")


def _newest_season_file(year):
    files = glob.glob(os.path.join(
        DATA_DIR, "final_data", f"{year}_final_data",
        f"Season_{year}_Through_Week_*_Final_Data.csv"))
    if not files:
        return None
    return max(files, key=lambda p: int(re.search(r"Week_(\d+)_", p).group(1)))


def _parse_gid(gid):
    try:
        y, w, away, home = str(gid).split("_")
        return int(y), int(w), away, home
    except (ValueError, AttributeError):
        return None


def _result_for(row, is_home):
    hp, ap = _num(row.get("Home Team Points")), _num(row.get("Away Team Points"))
    if hp is None or ap is None:
        return None
    return (hp - ap) if is_home else (ap - hp)   # team margin


def _outcomes(row, team_name, is_home, opp_name):
    """(ats, total, su) for a team-game, any of which may be None."""
    margin = _result_for(row, is_home)
    if margin is None:
        return None, None, None
    side = "Home" if is_home else "Away"
    favorite = (str(row.get("Sportsbook Favorite")).strip()
                if row.get("Sportsbook Favorite") is not None else None)
    mag = _num(row.get(f"{side} Team Sportsbook Spread"))
    mag = abs(mag) if mag is not None else None
    S = team_betting_spread(favorite, team_name, opp_name, mag)
    hp, ap = _num(row.get("Home Team Points")), _num(row.get("Away Team Points"))
    total_pts = (hp + ap) if hp is not None and ap is not None else None
    line = _num(row.get("Total Line"))
    return ats_result(margin, S), total_result(total_pts, line), su_result(margin)


def process_season(df, scopes, season):
    sched = build_team_schedule(df)
    skey = str(season)
    for i, row in df.iterrows():
        gid = _parse_gid(row.get("Game ID"))
        if gid is None:
            continue
        _, _, away, home = gid
        if _result_for(row, True) is None:
            continue   # unplayed game
        home_name, away_name = str(row.get("Home Team")), str(row.get("Away Team"))
        # Compute both perspectives first, so each team can also be tallied under
        # the OPPONENT's situation buckets (the inverse / "vs" records).
        persp = {}
        for team, is_home, opp, tname, oname in (
                (away, False, home, away_name, home_name),
                (home, True, away, home_name, away_name)):
            ctx = derive_game_context(df, sched, row, team, is_home, opp, tname, oname)
            ats, tot, su = _outcomes(row, tname, is_home, oname)
            persp[is_home] = {"team": team, "buckets": active_buckets(ctx),
                              "ats": ats, "tot": tot, "su": su}

        for is_home, P in persp.items():
            if P["ats"] is None and P["tot"] is None and P["su"] is None:
                continue
            opp_buckets = persp[not is_home]["buckets"]
            # own-situation buckets, plus the opponent's buckets as "vs_<bucket>"
            # (this team's record when the opponent was in that spot).
            for bucket in list(P["buckets"]) + [f"vs_{b}" for b in opp_buckets]:
                for scope in ("ALL", P["team"]):
                    rec = (scopes.setdefault(scope, {}).setdefault(bucket, {})
                           .setdefault(skey, empty_record()))
                    add_outcome(rec, P["ats"], P["tot"], P["su"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=int, default=FIRST_SEASON)
    args = ap.parse_args()

    scopes = {}
    seasons_used, last_label = [], None
    for year in range(args.since, 2100):
        path = _newest_season_file(year)
        if path is None:
            if year > args.since:
                break   # no more seasons
            continue
        df = pd.read_csv(path)
        process_season(df, scopes, year)
        seasons_used.append(year)
        wk = int(re.search(r"Week_(\d+)_", os.path.basename(path)).group(1))
        last_label = f"{year}-W{wk}"
        print(f"  processed {year}: {len(df)} games ({os.path.basename(path)})")

    if not seasons_used:
        print("No season files found — nothing to build.")
        return

    out = {"meta": {"through": last_label, "seasons": seasons_used,
                    "current_season": seasons_used[-1]}, "scopes": scopes}
    os.makedirs(os.path.dirname(SPLITS_PATH), exist_ok=True)
    with open(SPLITS_PATH, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    n_teams = len([k for k in scopes if k != "ALL"])
    print(f"\n✓ wrote {SPLITS_PATH}")
    print(f"  seasons {seasons_used[0]}–{seasons_used[-1]} · "
          f"{len(scopes.get('ALL', {}))} league buckets · {n_teams} teams")


if __name__ == "__main__":
    main()
