#!/usr/bin/env python3
"""
regrade_spreads.py — one-off correction for the inverted spread-grading bug.

Background
----------
The spread grader in weekly_1_collect_last_weeks_pick_data.py uses the standard
cover formula:

    margin = (team_points - opponent_points) + team_spread      # cover if > 0

which is only correct when ``team_spread`` is in betting-line convention (the
favorite is NEGATIVE). But it was fed the ``Home/Away Team Sportsbook Spread``
columns, which store the spread with the FAVORITE AS POSITIVE (a power-margin
convention). So the grader added +8.5 where it should have added -8.5 and
flipped the Win/Loss — and therefore the P/L — of every spread bet decided
*within* its margin (blowouts happened to grade right either way). Moneyline and
total bets never touch the spread sign and were always graded correctly.

weekly_1 is now fixed for future weeks, but it only grades the newest week and
carries prior weeks forward unchanged, so the already-graded weeks stay wrong.
This script regrades EVERY spread bet in the season Final_Data file(s) using the
actual game scores and the correct sign, recomputing both the ``* Win/Loss`` and
``* P/L`` columns. Moneyline and total columns are left untouched.

It is idempotent — running it twice produces the same result — because it always
recomputes from the scores, never from the current (possibly wrong) grade.

Usage
-----
    python regrade_spreads.py --year 2026            # regrade in place (writes .bak)
    python regrade_spreads.py --year 2026 --dry-run  # report only, write nothing
"""
import argparse
import glob
import os
import re
import shutil

import pandas as pd

DEFAULT_UNIT_RISK = 110.0
DEFAULT_UNIT_WIN = 100.0

# label -> (Bet column, unit-risk source, unit-win source). A string source is a
# column name; a number is a flat value. Mirrors weekly_1's spread bet_configs.
SPREAD_CONFIGS = [
    {"label": "GSF Spread",         "bet": "GSF Spread Bet",           "risk": DEFAULT_UNIT_RISK,       "win": DEFAULT_UNIT_WIN},
    {"label": "MP Spread",          "bet": "Massey-Peabody Spread Bet","risk": DEFAULT_UNIT_RISK,       "win": DEFAULT_UNIT_WIN},
    {"label": "Sim Spread",         "bet": "Monte Carlo Spread Bet",   "risk": "MC Spread Unit Wager",  "win": "MC Spread Unit to Win"},
    {"label": "Sim Spread (Kelly)", "bet": "Monte Carlo Spread Bet",   "risk": "MC Spread Kelly Wager", "win": "MC Spread Kelly To Win"},
    {"label": "Consensus Spread",   "bet": "Consensus Spread Bet",     "risk": DEFAULT_UNIT_RISK,       "win": DEFAULT_UNIT_WIN},
]
HOME_SPREAD_COL = "Home Team Sportsbook Spread"
AWAY_SPREAD_COL = "Away Team Sportsbook Spread"
SCORES_FILES = ["df_api_schedule.csv",
                "contest-historical-data/Historical Home and Away data.csv"]


# Complete abbreviation -> full-name map, self-contained so the script needs no
# project imports in CI. Includes the scores-feed variants that differ between
# columns (e.g. "LA"/"LAR" for the Rams, "WAS"/"WSH", "JAC"/"JAX").
ABBR_FULL = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "JAC": "Jacksonville Jaguars", "KC": "Kansas City Chiefs", "LAC": "Los Angeles Chargers",
    "LAR": "Los Angeles Rams", "LA": "Los Angeles Rams", "LV": "Las Vegas Raiders",
    "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings", "NE": "New England Patriots",
    "NO": "New Orleans Saints", "NYG": "New York Giants", "NYJ": "New York Jets",
    "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers", "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers", "TEN": "Tennessee Titans",
    "WAS": "Washington Commanders", "WSH": "Washington Commanders",
}


def _abbr_to_full():
    mapping = dict(ABBR_FULL)
    try:  # optional: let the project's canonical names win if available
        from entry_analytics import ABBR_TO_FULL
        mapping.update(ABBR_TO_FULL)
    except Exception:
        pass
    return mapping


def load_scores(data_dir, year):
    """Return {(nfl_week, home_full, away_full): (home_pts, away_pts)} for a year."""
    a2f = _abbr_to_full()
    src = None
    df = None
    for rel in SCORES_FILES:
        p = os.path.join(data_dir, rel)
        if os.path.exists(p):
            d = pd.read_csv(p)
            d = d[pd.to_numeric(d.get("Year"), errors="coerce") == year]
            if len(d):
                df, src = d, p
                break
    if df is None:
        raise SystemExit(f"No scores found for {year} in {SCORES_FILES}.")

    lookup, skipped = {}, 0
    for _, r in df.iterrows():
        hw, aw = str(r["Home Team"]).strip(), str(r["Away Team"]).strip()
        hf, af = a2f.get(hw), a2f.get(aw)
        ptsw, ptsl = r.get("PtsW"), r.get("PtsL")
        # Map the winner through the same table and compare FULL names — the
        # Winner/tie column sometimes uses a different abbreviation than the
        # Home/Away columns (e.g. "LA" vs "LAR" for the Rams).
        wf = a2f.get(str(r.get("Winner/tie")).strip())
        wk = pd.to_numeric(r.get("Week"), errors="coerce")
        if hf is None or af is None or pd.isna(ptsw) or pd.isna(ptsl) or pd.isna(wk):
            skipped += 1
            continue
        ptsw, ptsl = float(ptsw), float(ptsl)
        if wf == hf:
            hs, as_ = ptsw, ptsl
        elif wf == af:
            hs, as_ = ptsl, ptsw
        elif ptsw == ptsl:          # tie
            hs = as_ = ptsw
        else:                        # winner didn't match either side
            skipped += 1
            continue
        lookup[(int(wk), hf, af)] = (hs, as_)
    print(f"  scores: {src} — {len(lookup)} games loaded ({skipped} unmatched/empty)")
    return lookup


def cover(bet_team, home_team, home_pts, away_pts, home_spread, away_spread):
    """True=cover, False=no cover, None=push. home/away_spread are the stored
    (favorite-positive) values, so they are SUBTRACTED to reach betting sign."""
    if bet_team == home_team:
        margin = (home_pts - away_pts) - float(home_spread)
    else:
        margin = (away_pts - home_pts) - float(away_spread)
    if margin > 0:
        return True
    if margin < 0:
        return False
    return None


def stake(row, key, default):
    if isinstance(key, (int, float)):
        return float(key)
    v = row.get(key)
    try:
        return float(v) if pd.notna(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def regrade_file(path, scores, dry_run):
    df = pd.read_csv(path)
    wk_col = "NFL Week" if "NFL Week" in df.columns else ("Week" if "Week" in df.columns else None)
    if wk_col is None or "Home Team" not in df.columns:
        print(f"  skip {os.path.basename(path)} — missing NFL Week / Home Team")
        return 0
    changed_total = 0
    per_label = {}
    unmatched = 0

    for cfg in SPREAD_CONFIGS:
        label, bet_col = cfg["label"], cfg["bet"]
        wl_col, pnl_col = f"{label} Win/Loss", f"{label} P/L"
        if bet_col not in df.columns or wl_col not in df.columns:
            continue
        changed = 0
        for idx, row in df.iterrows():
            bet_team = row.get(bet_col)
            if pd.isna(bet_team) or str(bet_team).strip().lower() in ("", "nan", "no bet"):
                new_wl, new_pl = "No Bet", 0.0
            else:
                key = (int(pd.to_numeric(row.get(wk_col), errors="coerce")),
                       str(row.get("Home Team")), str(row.get("Away Team")))
                sc = scores.get(key)
                if sc is None:
                    unmatched += 1
                    continue  # no score -> leave this cell untouched
                home_pts, away_pts = sc
                won = cover(str(bet_team).strip(), str(row.get("Home Team")),
                            home_pts, away_pts,
                            row.get(HOME_SPREAD_COL, 0), row.get(AWAY_SPREAD_COL, 0))
                if won is None:
                    new_wl, new_pl = "Push", 0.0
                elif won:
                    new_wl, new_pl = "Win", stake(row, cfg["win"], DEFAULT_UNIT_WIN)
                else:
                    new_wl, new_pl = "Loss", -abs(stake(row, cfg["risk"], DEFAULT_UNIT_RISK))
            old_wl = row.get(wl_col)
            old_pl = row.get(pnl_col)
            if str(old_wl) != str(new_wl) or (pd.notna(old_pl) and round(float(old_pl), 2) != round(new_pl, 2)):
                changed += 1
                if not dry_run:
                    df.at[idx, wl_col] = new_wl
                    df.at[idx, pnl_col] = round(new_pl, 2)
        per_label[label] = changed
        changed_total += changed

    print(f"  {os.path.basename(path)}: {changed_total} cells changed "
          + " | ".join(f"{k}={v}" for k, v in per_label.items())
          + (f"  ({unmatched} rows had no score match)" if unmatched else ""))
    if changed_total and not dry_run:
        shutil.copy2(path, path + ".bak")
        df.to_csv(path, index=False)
        print(f"    ✅ wrote {os.path.basename(path)} (backup: {os.path.basename(path)}.bak)")
    return changed_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=int(os.environ.get("REGRADE_YEAR", 2026)))
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    ap.add_argument("--dry-run", action="store_true", help="report changes without writing")
    a = ap.parse_args()

    print(f"Regrading spread Win/Loss + P/L for {a.year} (dry-run={a.dry_run})")
    scores = load_scores(a.data_dir, a.year)

    season_glob = os.path.join(
        a.data_dir, "nfl-power-ratings", "final_data", f"{a.year}_final_data",
        f"Season_{a.year}_Through_Week_*_Final_Data.csv")
    files = sorted(glob.glob(season_glob),
                   key=lambda p: int(re.search(r"Through_Week_(\d+)_", p).group(1)))
    if not files:
        raise SystemExit(f"No season Final_Data files found: {season_glob}")

    total = sum(regrade_file(f, scores, a.dry_run) for f in files)
    print(f"\n{'[dry-run] would change' if a.dry_run else 'Changed'} {total} spread cells across {len(files)} file(s).")


if __name__ == "__main__":
    main()
