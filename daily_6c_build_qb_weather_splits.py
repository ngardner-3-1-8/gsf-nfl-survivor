"""
build_qb_weather_splits.py — precompute each QB's passing splits by weather
condition vs his overall baseline, for the game-detail card (Phase 3 add-on).

Joins nflreadpy per-game QB passing lines (2020+) to each game's recorded
weather (from the cumulative season files) and tallies, per QB:
  • overall baseline across all starts, and
  • cold / windy / hot / rain / snow / dome splits.

Output: nfl-power-ratings/game_detail_cache/qb_weather_splits.json

Run as a pipeline step (after the season files exist):
    python build_qb_weather_splits.py            # 2020..latest
    python build_qb_weather_splits.py --since 2020
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from api.qb_weather import (
    MIN_ATTEMPTS, QB_SPLITS_PATH, add_game, empty_agg, rest_conditions,
    summarize_agg, weather_conditions,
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
    return max(files, key=lambda p: int(re.search(r"Week_(\d+)_", p).group(1))) if files else None


def build_game_context(year):
    """{(year, nfl_week, team_abbr): {temp,wind,precip,dome,short_rest,off_bye}}
    from the season file (weather + rest context per team-game)."""
    path = _newest_season_file(year)
    if path is None:
        return {}, None
    df = pd.read_csv(path)

    # Per-team sorted weeks for off-bye (gap >= 2) detection.
    weeks = {}
    for _, row in df.iterrows():
        try:
            y, w, away, home = str(row.get("Game ID")).split("_")
            w = int(w)
        except (ValueError, AttributeError):
            continue
        weeks.setdefault(away, []).append(w)
        weeks.setdefault(home, []).append(w)
    for t in weeks:
        weeks[t] = sorted(weeks[t])

    def off_bye(team, w):
        wk_list = weeks.get(team, [])
        prev = [x for x in wk_list if x < w]
        return bool(prev and (w - prev[-1]) >= 2)

    ctx = {}
    for _, row in df.iterrows():
        try:
            y, w, away, home = str(row.get("Game ID")).split("_")
            y, w = int(y), int(w)
        except (ValueError, AttributeError):
            continue
        weather = (_num(row.get("Temperature")), _num(row.get("Wind")),
                   _num(row.get("Precipitation")), _yes(row.get("Dome")))
        for abbr, side in ((away, "Away"), (home, "Home")):
            rest = _num(row.get(f"{side} Team Weekly Rest"))
            ctx[(y, w, abbr)] = {
                "weather": weather,
                "short_week": rest is not None and 0 < rest <= 6,
                "off_bye": off_bye(abbr, w),
            }
    wk = int(re.search(r"Week_(\d+)_", os.path.basename(path)).group(1))
    return ctx, f"{year}-W{wk}"


def process_year(year, qbs):
    """Add a year's QB-games into the running per-QB aggregates."""
    import nflreadpy as nfl
    import polars as pl
    ctx, label = build_game_context(year)
    if not ctx:
        return None
    try:
        ps = nfl.load_player_stats(seasons=[year]).filter(pl.col("position") == "QB")
    except Exception as e:
        print(f"  [{year}] load_player_stats failed: {e}")
        return label

    cols = ["player_name", "team", "week", "attempts", "completions",
            "passing_yards", "passing_tds", "passing_interceptions", "passing_epa"]
    cols = [c for c in cols if c in ps.columns]
    for r in ps.select(cols).to_dicts():
        att = r.get("attempts") or 0
        if att < MIN_ATTEMPTS:
            continue   # not a real start
        name = r.get("player_name")
        if not name:
            continue
        att = int(att)
        cmp = int(r.get("completions") or 0)
        yds = int(r.get("passing_yards") or 0)
        td = int(r.get("passing_tds") or 0)
        intc = int(r.get("passing_interceptions") or 0)
        epa = r.get("passing_epa")

        rec = qbs.setdefault(name, {"overall": empty_agg(), "conditions": {}})
        add_game(rec["overall"], att, cmp, yds, td, intc, epa)

        gc = ctx.get((year, int(r["week"]), r.get("team")))
        if gc is not None:
            temp, wind, precip, dome = gc["weather"]
            conds = (weather_conditions(temp, wind, precip, dome)
                     + rest_conditions(gc["short_week"], gc["off_bye"]))
            for cond in conds:
                cagg = rec["conditions"].setdefault(cond, empty_agg())
                add_game(cagg, att, cmp, yds, td, intc, epa)
    return label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=int, default=FIRST_SEASON)
    args = ap.parse_args()

    qbs_agg = {}
    seasons_used, last_label = [], None
    for year in range(args.since, 2100):
        if _newest_season_file(year) is None:
            if year > args.since:
                break
            continue
        label = process_year(year, qbs_agg)
        if label:
            seasons_used.append(year)
            last_label = label
            print(f"  processed {year}")

    if not seasons_used:
        print("No season files found — nothing to build.")
        return

    # Summarize aggregates to display-ready metrics.
    qbs_out = {}
    for name, rec in qbs_agg.items():
        overall = summarize_agg(rec["overall"])
        if not overall:
            continue
        conditions = {k: summarize_agg(v) for k, v in rec["conditions"].items()}
        conditions = {k: v for k, v in conditions.items() if v}
        qbs_out[name] = {"overall": overall, "conditions": conditions}

    out = {
        "meta": {"through": last_label, "seasons": seasons_used,
                 "min_attempts": MIN_ATTEMPTS},
        "qbs": qbs_out,
    }
    os.makedirs(os.path.dirname(QB_SPLITS_PATH), exist_ok=True)
    with open(QB_SPLITS_PATH, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"\n✓ wrote {QB_SPLITS_PATH}")
    print(f"  seasons {seasons_used[0]}–{seasons_used[-1]} · {len(qbs_out)} QBs")


if __name__ == "__main__":
    main()
