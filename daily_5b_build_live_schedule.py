#!/usr/bin/env python3
"""
build_live_schedule.py — build ONE "Live Schedule" file per season spanning the
whole season, so the Schedule and Optimizer tabs can look at (and optimize over)
ANY week, not just the upcoming one.

  completed weeks  <- nfl-power-ratings/final_data/{year}_final_data/
                      Season_{year}_Through_Week_{W}_Final_Data.csv   (cumulative 1..W, ACTUALS)
  upcoming+future  <- nfl-power-ratings/final_sim_results_with_variance_week_{U}_{year}.csv  (PROJECTIONS)

Output: nfl-power-ratings/live_schedule_{year}.csv

The actuals file is a column SUPERSET of the sim file (it adds the "Actual *"
columns, e.g. "Home/Away Actual Pick %", "Actual Circa Home/Away Pick %",
"Actual Home/Away Team Win %"/"EV"). Concatenating aligns on column name, so
completed weeks carry actuals and future weeks have NaN in the Actual columns.

  * mid-season : actuals(1..W) + projection(W+1..end)
  * season over: just the actuals file (no projection past the last week)
  * preseason  : just the projection file (no actuals yet)
"""
import argparse, glob, os, re
import pandas as pd

KEYS = ["NFL Week", "Home Team", "Away Team"]


def _detect_year(data_dir):
    """Pick the latest season year present, from the sim files and the
    {year}_final_data directories, so the pipeline step needs no yearly bump."""
    years = set()
    ratings = os.path.join(data_dir, "nfl-power-ratings")
    for f in glob.glob(os.path.join(ratings, "final_sim_results_with_variance_week_*_*.csv")):
        m = re.search(r"_week_\d+_(\d{4})\.csv$", os.path.basename(f))
        if m:
            years.add(int(m.group(1)))
    for d in glob.glob(os.path.join(ratings, "final_data", "*_final_data")):
        m = re.search(r"(\d{4})_final_data$", os.path.basename(d))
        if m:
            years.add(int(m.group(1)))
    return max(years) if years else None


def _latest_final_data(data_dir, year):
    pat = os.path.join(data_dir, "nfl-power-ratings", "final_data",
                       f"{year}_final_data",
                       f"Season_{year}_Through_Week_*_Final_Data.csv")
    best, best_w = None, -1
    for f in glob.glob(pat):
        m = re.search(r"Through_Week_(\d+)_", os.path.basename(f))
        if m and int(m.group(1)) > best_w:
            best_w, best = int(m.group(1)), f
    return best, (best_w if best is not None else None)


def _latest_sim(data_dir, year):
    pat = os.path.join(data_dir, "nfl-power-ratings",
                       f"final_sim_results_with_variance_week_*_{year}.csv")
    best, best_w = None, -1
    for f in glob.glob(pat):
        m = re.search(rf"week_(\d+)_{year}\.csv$", os.path.basename(f))
        if m and int(m.group(1)) > best_w:
            best_w, best = int(m.group(1)), f
    return best, (best_w if best is not None else None)


def build(data_dir=".", year=None):
    if year is None:
        year = _detect_year(data_dir)
        if year is None:
            raise SystemExit(f"Could not detect a season year under {data_dir}/nfl-power-ratings.")
        print(f"  detected season year: {year}")
    fd_path, last_completed = _latest_final_data(data_dir, year)
    sim_path, upcoming = _latest_sim(data_dir, year)
    out = os.path.join(data_dir, "nfl-power-ratings", f"live_schedule_{year}.csv")

    fd = pd.read_csv(fd_path) if fd_path is not None else None
    sim = pd.read_csv(sim_path) if sim_path is not None else None

    frames = []
    if fd is not None:
        frames.append(fd)
        print(f"  actuals   : {os.path.basename(fd_path)} (through week {last_completed}, {len(fd)} rows)")
    if sim is not None:
        # Keep only the sim's weeks that the actuals DON'T already cover. Split
        # on "Week_x" (the Circa-shifted week), because that is the numbering the
        # final-data filename ("Through_Week_N") and both files share — NOT the
        # raw "NFL Week". The two diverge at holiday weeks (Circa inserts a
        # Thanksgiving/Christmas week, so Week_x = NFL Week + 1 afterwards); using
        # NFL Week here silently dropped the upcoming NFL week during those weeks.
        split_col = "Week_x" if (fd is not None and "Week_x" in sim.columns and "Week_x" in fd.columns) else (
            "NFL Week" if (fd is not None and "NFL Week" in sim.columns and "NFL Week" in fd.columns) else None)
        if split_col is not None:
            completed = set(pd.to_numeric(fd[split_col], errors="coerce").dropna().astype(int))
            sim = sim[~pd.to_numeric(sim[split_col], errors="coerce").isin(completed)]
        frames.append(sim)
        print(f"  projection: {os.path.basename(sim_path)} ({len(sim)} future-week rows kept)")

    if not frames:
        raise SystemExit(f"No final_data or sim file found for {year}; nothing to build.")

    combined = pd.concat(frames, ignore_index=True, sort=False)  # actuals first -> win de-dup
    # De-dup on the Circa week + matchup so a game can't appear twice; Week_x (not
    # NFL Week) because at a holiday the same NFL Week spans two Circa weeks.
    dedup_keys = [k for k in ["Week_x", "Home Team", "Away Team"] if k in combined.columns] \
        or [k for k in KEYS if k in combined.columns]
    if dedup_keys:
        combined = combined.drop_duplicates(subset=dedup_keys, keep="first")
    sortcol = "Week_x" if "Week_x" in combined.columns else ("NFL Week" if "NFL Week" in combined.columns else None)
    if sortcol:
        combined = combined.sort_values(
            by=sortcol, key=lambda s: pd.to_numeric(s, errors="coerce"), kind="stable"
        )

    combined = combined.copy()  # de-fragment before writing
    combined.to_csv(out, index=False)
    print(f"✅ wrote {out}: {len(combined)} rows x {combined.shape[1]} cols")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    _env_year = os.environ.get("LIVE_SCHEDULE_YEAR")
    ap.add_argument("--year", type=int, default=(int(_env_year) if _env_year else None),
                    help="Season year; auto-detected from the data files when omitted.")
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    a = ap.parse_args()
    build(a.data_dir, a.year)
