"""
contest_live_stats.py

Live contest entry counts, read straight from the committed picks files, so the
UI no longer needs those numbers hand-maintained. The STATIC fields (entry fee,
total prize, double-pick weeks) stay in each contest's config; only the counts
that change weekly are derived here.

  total_entries     = number of rows in the picks file (the field size)
  surviving_entries = entries still alive as of the upcoming week:
                        • Splash picks carry a 'Status' column (Alive/Eliminated)
                          -> count the ones that aren't 'Eliminated'
                        • Circa picks carry 'Total_Wins'
                          -> count Total_Wins >= upcoming_week - 1
"""

import os
import re

import pandas as pd

from contest_config import CONTESTS


def _as_of_week(df):
    """Highest Week_N column in the picks file that actually carries picks — i.e.
    the last week this file reflects. Lets the UI label a frozen/ended contest's
    count ('as of Week 15') instead of showing it as if it were current."""
    weeks = []
    for c in df.columns:
        m = re.fullmatch(r"Week_(\d+)", str(c))
        if not m:
            continue
        col = df[c].astype(str).str.strip().str.lower()
        if (col.ne("") & col.ne("nan")).any():
            weeks.append(int(m.group(1)))
    return max(weeks) if weeks else None


def live_entry_counts(contest_key, year, upcoming_week=None):
    """(total_entries, surviving_entries, as_of_week) for a contest from its picks
    file, or (None, None, None) when the file is missing/unreadable (caller falls
    back to the manual config). Handles both the Splash 'Status' and Circa
    'Total_Wins' survival signals. as_of_week is the last week the file reflects."""
    cfg = CONTESTS.get(contest_key)
    if not cfg:
        return (None, None, None)
    pattern = cfg.get("picks_pattern")
    if not pattern:
        return (None, None, None)
    path = pattern.format(year=year)
    if not os.path.exists(path):
        return (None, None, None)
    try:
        df = pd.read_csv(path)
    except Exception:
        return (None, None, None)

    total = int(len(df))
    as_of_week = _as_of_week(df)
    surviving = None
    if "Status" in df.columns:
        status = df["Status"].astype(str).str.strip().str.lower()
        surviving = int((status != "eliminated").sum())
    elif "Total_Wins" in df.columns and upcoming_week is not None:
        wins = pd.to_numeric(df["Total_Wins"], errors="coerce").fillna(0)
        # Circa survivors are the entries that haven't lost — i.e. those tied for
        # the most wins. The nominal bar is (upcoming_week - 1), but upcoming_week
        # is Circa-shifted (holiday weeks inflate it), so testing against it
        # collapses the count to ~0 once it outruns the actual games recorded.
        # Cap the bar at the best record the file actually holds.
        max_wins = int(wins.max()) if len(wins) else 0
        bar = min(upcoming_week - 1, max_wins)
        surviving = int((wins >= bar).sum()) if max_wins > 0 else None
    return (total, surviving, as_of_week)
