"""
Historical situational-splits — shared logic + lookup (Phase 3).

One source of truth for:
  • the canonical situational "buckets" (back-to-back road, away underdog on
    short rest, off a bye, …) and their human labels,
  • how a team-game is scored against the spread / total / straight-up,
  • loading the precomputed splits JSON and looking up a game's active buckets.

Both the builder (build_historical_splits.py, which tallies every game back to
2020) and the live card (api/game_detail.py, which reads the current game's
active buckets) import from here so their definitions never drift apart.

Splits JSON shape:
{
  "meta": {"through": "2026-W14", "seasons": [2020, ..., 2026]},
  "scopes": {
     "ALL": { "<bucket>": {"ats": {"w","l","p"}, "total": {"o","u","p"},
                            "su": {"w","l","p"}, "n": int}, ... },
     "DET": { ... }, ...
  }
}
"""
import json
import os

import numpy as np
import pandas as pd

CLOSE_LOSS_MARGIN = 4    # lost by <= this many points = a "close" loss
BLOWOUT_MARGIN = 20      # won/lost by >= this many points = a "blowout"
SHORT_WEEK_DAYS = 6      # <= this many days rest = a "short week"
EARLY_KICKOFF = "13:30"  # kickoff (ET) at/before this = an "early" game

SPLITS_PATH = os.path.join("nfl-power-ratings", "game_detail_cache",
                           "historical_splits.json")

# US time-zone rank (0 = Pacific … 3 = Eastern). The DIFFERENCE between two US
# zones is constant year-round, so DST doesn't matter for travel direction.
TZ_RANK = {
    "Los_Angeles": 0, "Tijuana": 0, "Vancouver": 0,
    "Denver": 1, "Phoenix": 1, "Boise": 1, "Edmonton": 1,
    "Chicago": 2, "Winnipeg": 2, "Mexico_City": 2,
    "New_York": 3, "Detroit": 3, "Indianapolis": 3, "Toronto": 3, "Montreal": 3,
}


def tz_rank(tz):
    if not tz:
        return None
    for key, rank in TZ_RANK.items():
        if key in str(tz):
            return rank
    return None


def is_long_travel(home_tz, game_tz, kickoff):
    """True for the away team when it travels >=2 zones east into an early
    (body-clock-disadvantaged) kickoff — the classic West-Coast-at-1pm-ET spot."""
    hr, gr = tz_rank(home_tz), tz_rank(game_tz)
    if hr is None or gr is None or (gr - hr) < 2:
        return False
    k = str(kickoff or "")
    return bool(k) and k <= EARLY_KICKOFF


# Canonical bucket key -> short human label (grouped for display order).
BUCKET_LABELS = {
    # Form / previous result
    "coming_off_loss": "Coming off a loss",
    "coming_off_close_loss": "Coming off a close loss",
    "coming_off_blowout_win": "Coming off a blowout win",
    "coming_off_blowout_loss": "Coming off a blowout loss",
    "coming_off_ot": "Coming off an OT game",
    "revenge_game": "Revenge game (lost earlier meeting)",
    # Rest / schedule
    "off_bye": "Off a bye",
    "opp_off_bye": "Opponent off a bye",
    "short_week": "On a short week (≤6 days)",
    "short_rest": "On short rest",
    "rest_edge": "Rest edge (≥2 days more)",
    "rest_deficit": "Rest deficit (≥2 days fewer)",
    "three_in_ten": "3 games in 10 days",
    "four_in_seventeen": "4 games in 17 days",
    "back_to_back_road": "Back-to-back road games",
    "third_straight_road": "3rd straight road game",
    "off_ot_short_road": "Off OT, short week, on road",
    "sandwich_divisional": "Between two divisional games",
    "long_travel": "Long travel, early kickoff (W→E)",
    # Short-week matrix
    "favorite_short_week": "Favorite, short week",
    "underdog_short_week": "Underdog, short week",
    "away_short_week": "Away on a short week",
    "home_short_week": "Home on a short week",
    "away_favorite_short_week": "Away favorite, short week",
    "away_underdog_short_week": "Away underdog, short week",
    "home_favorite_short_week": "Home favorite, short week",
    "home_underdog_short_week": "Home underdog, short week",
    # Thursday matrix
    "thursday": "Thursday game",
    "away_thursday": "Away on Thursday night",
    "home_thursday": "Home on Thursday night",
    "away_favorite_thursday": "Away favorite, Thursday night",
    "away_underdog_thursday": "Away underdog, Thursday night",
    "home_favorite_thursday": "Home favorite, Thursday night",
    "home_underdog_thursday": "Home underdog, Thursday night",
    # Location × role
    "home_favorite": "Home favorite",
    "home_underdog": "Home underdog",
    "away_favorite": "Away favorite",
    "away_underdog": "Away underdog",
    # Environment
    "divisional": "Divisional matchup",
    "primetime": "Primetime game",
    "dome": "Indoors (dome)",
    "outdoor": "Outdoors",
}


def active_buckets(c):
    """Given a context dict of situational facts for a team-game, return the
    ordered list of bucket keys that apply. Missing facts are treated as False."""
    b = []
    # Simple flag buckets
    for k in ("coming_off_loss", "coming_off_close_loss", "coming_off_blowout_win",
              "coming_off_blowout_loss", "coming_off_ot", "revenge_game",
              "off_bye", "opp_off_bye", "short_rest", "rest_edge", "rest_deficit",
              "three_in_ten", "four_in_seventeen",
              "back_to_back_road", "third_straight_road", "sandwich_divisional",
              "long_travel", "divisional", "primetime"):
        if c.get(k):
            b.append(k)

    home = c.get("is_home")
    fav = c.get("is_favorite")
    loc = None if home is None else ("home" if home else "away")

    # Short week (<=6 days rest) + its location/role matrix
    if c.get("short_week"):
        b.append("short_week")
        if fav is not None:                       # location-agnostic role split
            b.append(f"{'favorite' if fav else 'underdog'}_short_week")
        if loc:
            b.append(f"{loc}_short_week")
            if fav is not None:
                b.append(f"{loc}_{'favorite' if fav else 'underdog'}_short_week")
        if home is False and c.get("coming_off_ot"):
            b.append("off_ot_short_road")

    # Thursday + its location/role matrix
    if c.get("thursday"):
        b.append("thursday")
        if loc:
            b.append(f"{loc}_thursday")
            if fav is not None:
                b.append(f"{loc}_{'favorite' if fav else 'underdog'}_thursday")

    # Location × role
    if loc and fav is not None:
        b.append(f"{loc}_{'favorite' if fav else 'underdog'}")

    # Environment
    if c.get("dome") is True:
        b.append("dome")
    elif c.get("dome") is False:
        b.append("outdoor")

    return [k for k in BUCKET_LABELS if k in set(b)]


# ── Shared situational-context derivation (one source of truth) ────────────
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


def parse_gid(gid):
    try:
        y, w, away, home = str(gid).split("_")
        return int(y), int(w), away, home
    except (ValueError, AttributeError):
        return None


def _margin(row, team_is_home):
    hp, ap = _num(row.get("Home Team Points")), _num(row.get("Away Team Points"))
    if hp is None or ap is None:
        return None
    return (hp - ap) if team_is_home else (ap - hp)


def build_team_schedule(df):
    """abbr -> sorted [(nfl_week, row_index)] parsed from Game IDs."""
    sched = {}
    for idx, gid in df["Game ID"].items():
        p = parse_gid(gid)
        if p is None:
            continue
        _, wk, away, home = p
        sched.setdefault(away, []).append((wk, idx))
        sched.setdefault(home, []).append((wk, idx))
    for abbr in sched:
        sched[abbr].sort()
    return sched


def derive_game_context(df, sched, row, team, is_home, opponent, team_name, opp_name):
    """Full situational-fact dict for a team-game, used by BOTH the historical
    builder and the live card so their bucket definitions never diverge.
    `team`/`opponent` are abbreviations; `*_name` are full names (favorite field)."""
    gid = parse_gid(row.get("Game ID"))
    nfl_week = gid[1] if gid else None
    games = sched.get(team, [])
    k = next((j for j, (wk, idx) in enumerate(games) if idx == row.name), None)
    prev_idx = games[k - 1] if (k is not None and k > 0) else None
    prev2_idx = games[k - 2] if (k is not None and k > 1) else None
    next_idx = games[k + 1] if (k is not None and k + 1 < len(games)) else None

    def away_in(idx):
        g = parse_gid(df.loc[idx].get("Game ID"))
        return bool(g and g[2] == team)

    # Previous-game margin -> loss / close / blowout flags
    prev_margin = None
    if prev_idx is not None:
        prow = df.loc[prev_idx[1]]
        pg = parse_gid(prow.get("Game ID"))
        prev_margin = _margin(prow, bool(pg and pg[3] == team))
    coming_off_loss = prev_margin is not None and prev_margin < 0
    coming_off_close_loss = coming_off_loss and prev_margin >= -CLOSE_LOSS_MARGIN
    coming_off_blowout_win = prev_margin is not None and prev_margin >= BLOWOUT_MARGIN
    coming_off_blowout_loss = prev_margin is not None and prev_margin <= -BLOWOUT_MARGIN

    off_bye = (prev_idx is not None and nfl_week is not None
               and (nfl_week - prev_idx[0]) >= 2)

    opp_off_bye = False
    ogames = sched.get(opponent, [])
    ok = next((j for j, (wk, idx) in enumerate(ogames) if idx == row.name), None)
    if ok is not None and ok > 0 and nfl_week is not None:
        opp_off_bye = (nfl_week - ogames[ok - 1][0]) >= 2

    back_to_back_road = bool(not is_home and prev_idx is not None and away_in(prev_idx[1]))
    third_straight_road = bool(not is_home and prev_idx is not None and prev2_idx is not None
                               and away_in(prev_idx[1]) and away_in(prev2_idx[1]))
    coming_off_ot = prev_idx is not None and _num(df.loc[prev_idx[1]].get("Game Went to OT")) == 1

    # Revenge: an earlier meeting this season that this team lost
    revenge_game = False
    for (wk, idx) in games:
        if nfl_week is None or wk >= nfl_week:
            continue
        g = parse_gid(df.loc[idx].get("Game ID"))
        if not g:
            continue
        earlier_opp = g[3] if g[2] == team else g[2]
        if earlier_opp == opponent and (_margin(df.loc[idx], g[3] == team) or 0) < 0:
            revenge_game = True
            break

    side = "Home" if is_home else "Away"
    rest_days = _num(row.get(f"{side} Team Weekly Rest"))
    short_week = rest_days is not None and 0 < rest_days <= SHORT_WEEK_DAYS
    short_rest = _yes(row.get(f"{side} Team Short Rest"))
    rest_adv = _num(row.get(f"Weekly {side} Rest Advantage"))   # signed days vs opp
    rest_edge = rest_adv is not None and rest_adv >= 2          # differential > 1 day
    rest_deficit = rest_adv is not None and rest_adv <= -2
    three_in_ten = _yes(row.get(f"{side} Team 3 games in 10 days"))
    four_in_seventeen = _yes(row.get(f"{side} Team 4 games in 17 days"))
    divisional = _yes(row.get("Divisional Matchup?")) or _num(row.get("Divisional Matchup Boolean")) == 1
    thursday = _yes(row.get("Thursday Night Game")) or str(row.get("Day of Week")).strip() == "Thursday"
    primetime = _yes(row.get("Primetime"))
    dome_raw = row.get("Dome")
    dome = None if (dome_raw is None or (isinstance(dome_raw, float) and pd.isna(dome_raw))) else _yes(dome_raw)

    sandwich_divisional = bool(
        prev_idx is not None and next_idx is not None
        and _yes(df.loc[prev_idx[1]].get("Divisional Matchup?"))
        and _yes(df.loc[next_idx[1]].get("Divisional Matchup?")))

    long_travel = (is_long_travel(row.get("Away Stadium TimeZone"),
                                  row.get("Actual Stadium TimeZone"), row.get("Time"))
                   if not is_home else False)

    favorite = (str(row.get("Sportsbook Favorite")).strip()
                if row.get("Sportsbook Favorite") is not None else None)
    is_favorite = (favorite == team_name) if favorite in (team_name, opp_name) else None

    return {
        "is_home": is_home, "is_favorite": is_favorite,
        "short_week": short_week, "short_rest": short_rest,
        "rest_edge": rest_edge, "rest_deficit": rest_deficit,
        "thursday": bool(thursday),
        "off_bye": off_bye, "opp_off_bye": opp_off_bye,
        "coming_off_loss": coming_off_loss, "coming_off_close_loss": coming_off_close_loss,
        "coming_off_blowout_win": coming_off_blowout_win,
        "coming_off_blowout_loss": coming_off_blowout_loss,
        "coming_off_ot": coming_off_ot, "revenge_game": revenge_game,
        "back_to_back_road": back_to_back_road, "third_straight_road": third_straight_road,
        "three_in_ten": three_in_ten, "four_in_seventeen": four_in_seventeen,
        "sandwich_divisional": sandwich_divisional, "long_travel": long_travel,
        "divisional": bool(divisional), "primetime": primetime, "dome": dome,
    }


# ── Outcome classification (team perspective) ──────────────────────────────
def team_betting_spread(favorite, team, opponent, mag):
    """Team's spread in standard convention (favorite lays points = negative).
    `mag` is the absolute spread magnitude. None if unknown."""
    if mag is None:
        return None
    if favorite == team:
        return -abs(mag)
    if favorite == opponent:
        return abs(mag)
    return None


def ats_result(margin, spread):
    """'W' cover / 'L' / 'P' push, or None if inputs missing."""
    if margin is None or spread is None:
        return None
    v = margin + spread
    return "P" if abs(v) < 1e-9 else ("W" if v > 0 else "L")


def total_result(total_points, line):
    if total_points is None or line is None:
        return None
    v = total_points - line
    return "P" if abs(v) < 1e-9 else ("O" if v > 0 else "U")


def su_result(margin):
    if margin is None:
        return None
    return "P" if margin == 0 else ("W" if margin > 0 else "L")


# ── Empty tallies + accumulation (used by the builder) ─────────────────────
def empty_record():
    return {"ats": {"w": 0, "l": 0, "p": 0},
            "total": {"o": 0, "u": 0, "p": 0},
            "su": {"w": 0, "l": 0, "p": 0},
            "n": 0}


def add_outcome(rec, ats, tot, su):
    rec["n"] += 1
    if ats == "W":
        rec["ats"]["w"] += 1
    elif ats == "L":
        rec["ats"]["l"] += 1
    elif ats == "P":
        rec["ats"]["p"] += 1
    if tot == "O":
        rec["total"]["o"] += 1
    elif tot == "U":
        rec["total"]["u"] += 1
    elif tot == "P":
        rec["total"]["p"] += 1
    if su == "W":
        rec["su"]["w"] += 1
    elif su == "L":
        rec["su"]["l"] += 1
    elif su == "P":
        rec["su"]["p"] += 1


# ── Lookup (used by the API) ───────────────────────────────────────────────
def load_splits(path=SPLITS_PATH):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (ValueError, OSError):
        return None


def _pct(w, l):
    tot = w + l
    return round(w / tot, 3) if tot else None


def summarize(rec):
    """Add win-pct / over-pct conveniences for display; None-safe."""
    if not rec:
        return None
    a, t, s = rec["ats"], rec["total"], rec["su"]
    return {
        "n": rec["n"],
        "ats": {**a, "pct": _pct(a["w"], a["l"])},
        "total": {**t, "over_pct": _pct(t["o"], t["u"])},
        "su": {**s, "pct": _pct(s["w"], s["l"])},
    }


# Time windows for the card's toggle. span = number of seasons back (inclusive);
# None = all time.
RANGES = {"all_time": None, "last5": 5, "last3": 3, "this_year": 1}
RANGE_LABELS = {"all_time": "All time", "last5": "Last 5 yrs",
                "last3": "Last 3 yrs", "this_year": "This year"}


def season_set(current_season, range_key):
    """The set of seasons a window covers, or None for all time."""
    span = RANGES.get(range_key)
    if span is None or current_season is None:
        return None
    return set(range(int(current_season) - span + 1, int(current_season) + 1))


def _add_record(rec, r):
    for market in ("ats", "total", "su"):
        for k, v in r.get(market, {}).items():
            rec[market][k] += v
    rec["n"] += r.get("n", 0)


def _aggregate(per_season, seasons):
    """Sum a bucket's per-season records over the selected seasons (all if None)."""
    rec = empty_record()
    if not per_season:
        return rec
    # Backward-compat: an old flat cache stores one record directly (no season
    # nesting). Count it only for the all-time window.
    if "ats" in per_season and "n" in per_season:
        if seasons is None:
            _add_record(rec, per_season)
        return rec
    for s, r in per_season.items():
        try:
            sy = int(s)
        except (ValueError, TypeError):
            continue
        if seasons is not None and sy not in seasons:
            continue
        _add_record(rec, r)
    return rec


def lookup(splits, buckets, team_abbr, seasons=None):
    """For each active bucket return {key,label,league,team} with records
    summarized over `seasons` (None = all time). Buckets with no games in the
    window are skipped. `team` is None when that team has no games in it."""
    if not splits:
        return None
    scopes = splits.get("scopes", {})
    league = scopes.get("ALL", {})
    team_scope = scopes.get(team_abbr, {})
    out = []
    for key in buckets:
        lg = summarize(_aggregate(league.get(key), seasons))
        if not lg or lg["n"] == 0:
            continue   # no league history in this window -> skip
        tm = summarize(_aggregate(team_scope.get(key), seasons))
        # "vs_<bucket>" = this team's record when the OPPONENT was in <bucket>.
        label = ("Opp: " + BUCKET_LABELS.get(key[3:], key[3:])) if key.startswith("vs_") \
            else BUCKET_LABELS.get(key, key)
        out.append({
            "key": key,
            "label": label,
            "league": lg,
            "team": tm if (tm and tm["n"]) else None,
        })
    return out or None
