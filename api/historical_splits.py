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

CLOSE_LOSS_MARGIN = 4   # lost by <= this many points = a "close" loss

SPLITS_PATH = os.path.join("nfl-power-ratings", "game_detail_cache",
                           "historical_splits.json")

# Canonical bucket key -> short human label (ordered most-telling first).
BUCKET_LABELS = {
    "coming_off_ot": "Coming off an OT game",
    "off_ot_short_road": "Off OT, short week, on road",
    "off_bye": "Off a bye",
    "opp_off_bye": "Opponent off a bye",
    "coming_off_loss": "Coming off a loss",
    "coming_off_close_loss": "Coming off a close loss",
    "back_to_back_road": "Back-to-back road games",
    "short_rest": "On short rest",
    "away_short_rest": "Away on short rest",
    "away_underdog_short_rest": "Away underdog, short rest",
    "away_favorite_short_rest": "Away favorite, short rest",
    "home_favorite": "Home favorite",
    "home_underdog": "Home underdog",
    "away_favorite": "Away favorite",
    "away_underdog": "Away underdog",
    "divisional": "Divisional matchup",
    "primetime": "Primetime game",
    "thursday": "Thursday game",
    "dome": "Indoors (dome)",
    "outdoor": "Outdoors",
}


def active_buckets(c):
    """Given a context dict of situational facts for a team-game, return the
    ordered list of bucket keys that apply. Missing facts are treated as False."""
    b = []
    if c.get("coming_off_ot"):
        b.append("coming_off_ot")
        if c.get("short_rest") and c.get("is_home") is False:
            b.append("off_ot_short_road")
    if c.get("off_bye"):
        b.append("off_bye")
    if c.get("opp_off_bye"):
        b.append("opp_off_bye")
    if c.get("coming_off_loss"):
        b.append("coming_off_loss")
    if c.get("coming_off_close_loss"):
        b.append("coming_off_close_loss")
    if c.get("back_to_back_road"):
        b.append("back_to_back_road")
    if c.get("short_rest"):
        b.append("short_rest")
    if c.get("divisional"):
        b.append("divisional")
    if c.get("primetime"):
        b.append("primetime")
    if c.get("thursday"):
        b.append("thursday")
    if c.get("dome") is True:
        b.append("dome")
    elif c.get("dome") is False:
        b.append("outdoor")

    home = c.get("is_home")
    fav = c.get("is_favorite")
    if home is not None and fav is not None:
        loc = "home" if home else "away"
        side = "favorite" if fav else "underdog"
        b.append(f"{loc}_{side}")
    if home is False and c.get("short_rest"):
        b.append("away_short_rest")
        if fav is True:
            b.append("away_favorite_short_rest")
        elif fav is False:
            b.append("away_underdog_short_rest")
    # Keep canonical order
    return [k for k in BUCKET_LABELS if k in set(b)]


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


def lookup(splits, buckets, team_abbr):
    """For each active bucket return {key,label,league,team} with summarized
    records. `team` is None when that team has no games in the bucket."""
    if not splits:
        return None
    scopes = splits.get("scopes", {})
    league = scopes.get("ALL", {})
    team_scope = scopes.get(team_abbr, {})
    out = []
    for key in buckets:
        lg = summarize(league.get(key))
        if not lg:
            continue   # no league history for this bucket -> skip
        out.append({
            "key": key,
            "label": BUCKET_LABELS.get(key, key),
            "league": lg,
            "team": summarize(team_scope.get(key)),
        })
    return out or None
