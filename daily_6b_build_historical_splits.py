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
    CLOSE_LOSS_MARGIN, SPLITS_PATH, active_buckets, add_outcome, ats_result,
    empty_record, su_result, team_betting_spread, total_result,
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


def _team_schedule(df):
    """abbr -> sorted list of (nfl_week, row_index) from Game IDs."""
    sched = {}
    for i, gid in df["Game ID"].items():
        p = _parse_gid(gid)
        if p is None:
            continue
        _, wk, away, home = p
        sched.setdefault(away, []).append((wk, i))
        sched.setdefault(home, []).append((wk, i))
    for abbr in sched:
        sched[abbr].sort()
    return sched


def _result_for(row, is_home):
    hp, ap = _num(row.get("Home Team Points")), _num(row.get("Away Team Points"))
    if hp is None or ap is None:
        return None
    return (hp - ap) if is_home else (ap - hp)   # team margin


def derive_context(df, sched, row, team, is_home, opponent, team_name, opp_name):
    """Situational facts for one historical team-game — mirrors the live card.
    `team`/`opponent` are abbrs (schedule keys); `*_name` are full names used to
    match the Sportsbook Favorite field."""
    gid = _parse_gid(row.get("Game ID"))
    nfl_week = gid[1] if gid else None
    games = sched.get(team, [])
    prev_idx = next_idx = None
    for k, (wk, idx) in enumerate(games):
        if idx == row.name:
            if k > 0:
                prev_idx = games[k - 1]
            if k + 1 < len(games):
                next_idx = games[k + 1]
            break

    # Coming off a loss / close loss
    coming_off_loss = coming_off_close_loss = False
    if prev_idx is not None:
        pw, pi = prev_idx
        prow = df.loc[pi]
        p_home = str(prow.get("Home Team Abbr", "")) == team or \
            (_parse_gid(prow.get("Game ID")) or (0, 0, "", ""))[3] == team
        margin = _result_for(prow, p_home)
        if margin is not None and margin < 0:
            coming_off_loss = True
            coming_off_close_loss = margin >= -CLOSE_LOSS_MARGIN

    # Off a bye (gap of >= 2 NFL weeks since previous game)
    off_bye = (prev_idx is not None and nfl_week is not None
               and (nfl_week - prev_idx[0]) >= 2)

    # Opponent off a bye
    opp_off_bye = False
    ogames = sched.get(opponent, [])
    for k, (wk, idx) in enumerate(ogames):
        if idx == row.name:
            if k > 0 and nfl_week is not None:
                opp_off_bye = (nfl_week - ogames[k - 1][0]) >= 2
            break

    # Back-to-back road: away this game and away in the previous game
    back_to_back_road = False
    if not is_home and prev_idx is not None:
        pgid = _parse_gid(df.loc[prev_idx[1]].get("Game ID"))
        back_to_back_road = bool(pgid and pgid[2] == team)   # team was away

    # Coming off an OT game (previous game went to overtime)
    coming_off_ot = False
    if prev_idx is not None:
        coming_off_ot = _num(df.loc[prev_idx[1]].get("Game Went to OT")) == 1

    side = "Home" if is_home else "Away"
    short_rest = _yes(row.get(f"{side} Team Short Rest"))
    divisional = _yes(row.get("Divisional Matchup?")) or _num(row.get("Divisional Matchup Boolean")) == 1
    thursday = _yes(row.get("Thursday Night Game")) or str(row.get("Day of Week")).strip() == "Thursday"
    primetime = _yes(row.get("Primetime"))
    dome_raw = row.get("Dome")
    dome = None if (dome_raw is None or (isinstance(dome_raw, float) and pd.isna(dome_raw))) else _yes(dome_raw)

    favorite = (str(row.get("Sportsbook Favorite")).strip()
                if row.get("Sportsbook Favorite") is not None else None)
    is_favorite = None
    if favorite in (team_name, opp_name):
        is_favorite = (favorite == team_name)

    return {
        "is_home": is_home,
        "is_favorite": is_favorite,
        "short_rest": short_rest,
        "off_bye": off_bye,
        "opp_off_bye": opp_off_bye,
        "coming_off_loss": coming_off_loss,
        "coming_off_close_loss": coming_off_close_loss,
        "back_to_back_road": back_to_back_road,
        "divisional": bool(divisional),
        "thursday": bool(thursday),
        "coming_off_ot": coming_off_ot,
        "primetime": primetime,
        "dome": dome,
    }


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


def process_season(df, scopes):
    sched = _team_schedule(df)
    for i, row in df.iterrows():
        gid = _parse_gid(row.get("Game ID"))
        if gid is None:
            continue
        _, _, away, home = gid
        if _result_for(row, True) is None:
            continue   # unplayed game
        home_name, away_name = str(row.get("Home Team")), str(row.get("Away Team"))
        for team, is_home, opp, tname, oname in (
                (away, False, home, away_name, home_name),
                (home, True, away, home_name, away_name)):
            ctx = derive_context(df, sched, row, team, is_home, opp, tname, oname)
            ats, tot, su = _outcomes(row, tname, is_home, oname)
            if ats is None and tot is None and su is None:
                continue
            for bucket in active_buckets(ctx):
                for scope in ("ALL", team):
                    rec = scopes.setdefault(scope, {}).setdefault(bucket, empty_record())
                    add_outcome(rec, ats, tot, su)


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
        process_season(df, scopes)
        seasons_used.append(year)
        wk = int(re.search(r"Week_(\d+)_", os.path.basename(path)).group(1))
        last_label = f"{year}-W{wk}"
        print(f"  processed {year}: {len(df)} games ({os.path.basename(path)})")

    if not seasons_used:
        print("No season files found — nothing to build.")
        return

    out = {"meta": {"through": last_label, "seasons": seasons_used}, "scopes": scopes}
    os.makedirs(os.path.dirname(SPLITS_PATH), exist_ok=True)
    with open(SPLITS_PATH, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    n_teams = len([k for k in scopes if k != "ALL"])
    print(f"\n✓ wrote {SPLITS_PATH}")
    print(f"  seasons {seasons_used[0]}–{seasons_used[-1]} · "
          f"{len(scopes.get('ALL', {}))} league buckets · {n_teams} teams")


if __name__ == "__main__":
    main()
