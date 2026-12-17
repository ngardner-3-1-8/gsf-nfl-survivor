"""
QB weather splits — shared logic + lookup (Phase 3 add-on).

How the starting QB has performed in the weather this game projects (cold, wind,
heat, rain, snow, dome) versus his overall baseline. One source of truth for the
condition thresholds, the passer-rating math, and the splits lookup, imported by
both the builder (build_qb_weather_splits.py) and the live card
(api/game_detail.py).

Splits JSON shape:
{
  "meta": {"through": "...", "seasons": [...], "min_attempts": 10},
  "qbs": {
    "J.Goff": {
      "overall":   {"n","comp_pct","ypa","td_pg","int_pg","rating","epa_play"},
      "conditions": {"cold": {...same...}, "windy": {...}, ...}
    }, ...
  }
}

Weather history note: precipitation is absent (0) in the data before 2026, so the
`rain`/`snow` buckets carry small samples until precip history is backfilled;
`cold`, `windy`, `hot` and `dome` are backed by all seasons.
"""
import json
import os

QB_SPLITS_PATH = os.path.join("nfl-power-ratings", "game_detail_cache",
                              "qb_weather_splits.json")
MIN_ATTEMPTS = 10   # count a game as a QB start

# Thresholds (°F / mph)
COLD_MAX = 35
HOT_MIN = 85
WIND_MIN = 15
FREEZING = 34       # precip at/below this = snow, above = rain

CONDITION_LABELS = {
    "cold": "Cold (≤35°F)",
    "windy": "Windy (≥15 mph)",
    "hot": "Hot (≥85°F)",
    "rain": "Rain",
    "snow": "Snow / freezing",
    "dome": "Dome / indoors",
    # Rest conditions (shown when the game is off a bye / on a short week)
    "off_bye": "Off a bye",
    "short_week": "Short week",
}
WEATHER_KEYS = ["cold", "windy", "hot", "rain", "snow", "dome"]


def weather_conditions(temp, wind, precip, dome):
    """Active weather condition keys for a game (a game can be cold AND windy)."""
    if dome:
        return ["dome"]
    c = []
    if temp is not None and temp <= COLD_MAX:
        c.append("cold")
    if temp is not None and temp >= HOT_MIN:
        c.append("hot")
    if wind is not None and wind >= WIND_MIN:
        c.append("windy")
    if precip is not None and precip > 0:
        c.append("snow" if (temp is not None and temp <= FREEZING) else "rain")
    return [k for k in WEATHER_KEYS if k in set(c)]


def rest_conditions(short_rest, off_bye):
    """Rest-based QB condition keys for a game."""
    r = []
    if off_bye:
        r.append("off_bye")
    if short_rest:
        r.append("short_week")
    return r


def _clamp(x):
    return max(0.0, min(2.375, x))


def passer_rating(cmp, att, yds, td, intc):
    """Standard NFL passer rating from aggregate totals."""
    if not att:
        return None
    a = _clamp((cmp / att - 0.3) * 5)
    b = _clamp((yds / att - 3) * 0.25)
    c = _clamp((td / att) * 20)
    d = _clamp(2.375 - (intc / att) * 25)
    return round((a + b + c + d) / 6 * 100, 1)


# ── Aggregation (builder) ──────────────────────────────────────────────────
def empty_agg():
    return {"n": 0, "att": 0, "cmp": 0, "yds": 0, "td": 0, "int": 0, "epa": 0.0}


def add_game(agg, att, cmp, yds, td, intc, epa):
    agg["n"] += 1
    agg["att"] += att
    agg["cmp"] += cmp
    agg["yds"] += yds
    agg["td"] += td
    agg["int"] += intc
    if epa is not None:
        agg["epa"] += epa


def summarize_agg(agg):
    if not agg or agg["n"] == 0:
        return None
    att = agg["att"]
    return {
        "n": agg["n"],
        "comp_pct": round(agg["cmp"] / att, 3) if att else None,
        "ypa": round(agg["yds"] / att, 2) if att else None,
        "td_pg": round(agg["td"] / agg["n"], 2),
        "int_pg": round(agg["int"] / agg["n"], 2),
        "rating": passer_rating(agg["cmp"], att, agg["yds"], agg["td"], agg["int"]),
        "epa_play": round(agg["epa"] / att, 3) if att else None,
    }


# ── Lookup (API) ───────────────────────────────────────────────────────────
def load_qb_splits(path=QB_SPLITS_PATH):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (ValueError, OSError):
        return None


def _agg_seasons(per_season, seasons):
    """Sum a QB's per-season raw totals over the selected seasons (all if None)."""
    out = empty_agg()
    if not per_season:
        return out
    # Backward-compat: an old cache stored summarized metrics (no 'att'), not raw
    # per-season sums — skip it rather than crash (a rebuild fixes it).
    for s, a in per_season.items():
        try:
            sy = int(s)
        except (ValueError, TypeError):
            continue
        if not isinstance(a, dict) or "att" not in a:
            continue
        if seasons is not None and sy not in seasons:
            continue
        for k in ("n", "att", "cmp", "yds", "td", "int"):
            out[k] += a.get(k, 0)
        out["epa"] += a.get("epa", 0.0)
    return out


def lookup_qb(splits, qb_name, conditions, seasons=None):
    """Return {qb, overall, conditions:[{key,label,split}]} for the QB in the
    given conditions, summarized over `seasons` (None = all time). None if the
    QB isn't in the data."""
    if not splits or not qb_name:
        return None
    rec = splits.get("qbs", {}).get(qb_name)
    if not rec:
        return None
    overall = summarize_agg(_agg_seasons(rec.get("overall"), seasons))
    cond_out = []
    for key in conditions:
        split = summarize_agg(_agg_seasons(rec.get("conditions", {}).get(key), seasons))
        if split:
            cond_out.append({"key": key, "label": CONDITION_LABELS.get(key, key),
                             "split": split})
    return {"qb": qb_name, "overall": overall, "conditions": cond_out}
