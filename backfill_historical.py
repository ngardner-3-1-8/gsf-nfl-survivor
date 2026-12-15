"""
backfill_historical.py — one-time backfill of game-detail data into the
cumulative season files (2020+), so the historical splits and the card have it.

Three independent families (pick with flags; --all does everything):
  --overtime : 'Game Went to OT' + 'Primetime' from nflreadpy schedules (fast).
  --precip   : real 'Precipitation' for outdoor past games from the open-meteo
               ARCHIVE api (the forecast api doesn't reach the past). Needed
               because precip is 0 for every game before 2026.
  --opening  : opening lines from The Odds API history (needs ODDS_API_KEY;
               costs one historical credit per uncached game — can be a lot).

Idempotent + resumable: overtime/primetime are recomputed each run; precip is
cached per game so re-runs skip; opening lines use the same cache the enrich
step does.

    python backfill_historical.py --all
    python backfill_historical.py --overtime --precip
    python backfill_historical.py --opening --since 2023

Targets the newest cumulative season file per year (what the splits engine and
the historical card read).
"""
import argparse
import glob
import os
import re
import time
from datetime import datetime

import numpy as np
import pandas as pd

from daily_6a_enrich_game_detail_data import (
    DATA_DIR, CACHE_DIR, _parse_game_id,
    build_schedule_index, build_opening_lines,
)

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
PRECIP_CACHE = os.path.join(CACHE_DIR, "precip_archive_{year}.csv")


def _newest_season_file(year):
    files = glob.glob(os.path.join(
        DATA_DIR, "final_data", f"{year}_final_data",
        f"Season_{year}_Through_Week_*_Final_Data.csv"))
    return max(files, key=lambda p: int(re.search(r"Week_(\d+)_", p).group(1))) if files else None


# ── Overtime + primetime ───────────────────────────────────────────────────
def backfill_overtime(df, year):
    idx = build_schedule_index(year)
    if not idx:
        return 0
    missing = [c for c in ("Game Went to OT", "Primetime") if c not in df.columns]
    if missing:
        blanks = pd.DataFrame({c: pd.Series([np.nan] * len(df), dtype=object)
                               for c in missing}, index=df.index)
        df = pd.concat([df, blanks], axis=1)
    n = 0
    for i, row in df.iterrows():
        sc = idx.get(str(row.get("Game ID")))
        if not sc:
            continue
        if sc.get("ot") is not None:
            df.at[i, "Game Went to OT"] = sc["ot"]
        if sc.get("primetime") is not None:
            df.at[i, "Primetime"] = sc["primetime"]
        n += 1
    print(f"  [overtime] tagged {n} games.")
    return df


# ── Precipitation (open-meteo archive) ─────────────────────────────────────
def _load_precip_cache(year):
    path = PRECIP_CACHE.format(year=year)
    if os.path.exists(path):
        try:
            return {str(r["Game ID"]): r["Precipitation"]
                    for _, r in pd.read_csv(path).iterrows()}
        except Exception:
            return {}
    return {}


def _save_precip_cache(year, cache):
    if not cache:
        return
    os.makedirs(CACHE_DIR, exist_ok=True)
    pd.DataFrame([{"Game ID": k, "Precipitation": v} for k, v in cache.items()]) \
        .to_csv(PRECIP_CACHE.format(year=year), index=False)


def fetch_archive_precip(lat, lon, date_str):
    """Total game-window precipitation (inches) for a past date, or None."""
    import requests
    clean = str(date_str)[:10]
    try:
        datetime.strptime(clean, "%Y-%m-%d")
    except (ValueError, TypeError):
        return None
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat, "longitude": lon, "start_date": clean, "end_date": clean,
        "hourly": "precipitation", "precipitation_unit": "inch", "timezone": "auto",
    }
    try:
        data = requests.get(url, params=params, timeout=15).json()
        hrs = data.get("hourly", {}).get("precipitation")
        if not hrs:
            return None
        window = [h for h in hrs[12:23] if h is not None]   # ~noon–11pm local
        return round(float(np.nansum(window)), 2) if window else None
    except Exception:
        return None


def backfill_precip(df, year):
    cache = _load_precip_cache(year)
    if "Precipitation" not in df.columns:
        df["Precipitation"] = pd.Series([np.nan] * len(df), dtype=object)
    fetched = 0
    for i, row in df.iterrows():
        gid = str(row.get("Game ID"))
        if _parse_game_id(gid) is None:
            continue
        if _yes(row.get("Dome")):
            df.at[i, "Precipitation"] = 0.0      # indoors
            continue
        if gid in cache:
            df.at[i, "Precipitation"] = cache[gid]
            continue
        lat, lon = row.get("Actual Stadium Latitude"), row.get("Actual Stadium Longitude")
        if pd.isna(lat) or pd.isna(lon):
            continue
        p = fetch_archive_precip(lat, lon, row.get("Date_x"))
        if p is not None:
            cache[gid] = p
            df.at[i, "Precipitation"] = p
            fetched += 1
            if fetched % 25 == 0:
                _save_precip_cache(year, cache)
                time.sleep(1)   # be gentle with the archive api
    _save_precip_cache(year, cache)
    print(f"  [precip] fetched {fetched} new; {len(cache)} cached total.")
    return df


# ── Opening lines (reuse the enrich fetch/cache) ───────────────────────────
def backfill_opening(df, year, api_key):
    opening = build_opening_lines(df, year, api_key)
    newc = [c for c in ("Opening Home Spread", "Opening Total",
                        "Opening Home Moneyline", "Opening Away Moneyline")
            if c not in df.columns]
    if newc:
        blanks = pd.DataFrame({c: pd.Series([np.nan] * len(df), dtype=object)
                               for c in newc}, index=df.index)
        df = pd.concat([df, blanks], axis=1)
    n = 0
    for i, row in df.iterrows():
        od = opening.get(str(row.get("Game ID")))
        if od is not None:
            df.at[i, "Opening Home Spread"] = od.get("Opening Home Spread")
            df.at[i, "Opening Total"] = od.get("Opening Total")
            df.at[i, "Opening Home Moneyline"] = od.get("Opening Home Moneyline")
            df.at[i, "Opening Away Moneyline"] = od.get("Opening Away Moneyline")
            n += 1
    print(f"  [opening] wrote lines for {n} games.")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=int, default=FIRST_SEASON)
    ap.add_argument("--overtime", action="store_true")
    ap.add_argument("--precip", action="store_true")
    ap.add_argument("--opening", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    do_ot = args.overtime or args.all
    do_precip = args.precip or args.all
    do_opening = args.opening or args.all
    if not (do_ot or do_precip or do_opening):
        print("Nothing to do — pass --overtime / --precip / --opening / --all.")
        return
    api_key = os.environ.get("ODDS_API_KEY")

    for year in range(args.since, 2100):
        path = _newest_season_file(year)
        if path is None:
            if year > args.since:
                break
            continue
        print(f"\n{year}: {os.path.basename(path)}")
        df = pd.read_csv(path)
        if "Game ID" not in df.columns:
            print("  [skip] no 'Game ID'.")
            continue
        if do_ot:
            df = backfill_overtime(df, year)
        if do_precip:
            df = backfill_precip(df, year)
        if do_opening:
            df = backfill_opening(df, year, api_key)
        df.to_csv(path, index=False)
        print(f"  ✓ saved {len(df)} rows.")


if __name__ == "__main__":
    main()
