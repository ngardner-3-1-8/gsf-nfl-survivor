"""
Game-detail builder for the optimizer's clickable game card (Phase 1).

Assembles everything about a single game that already lives in the season data
(current lines, model spreads, bet recommendation + projected game script,
rest/short-rest/divisional, weather, QBs) plus the *derived* situational spots
(off a bye, opponent off a bye, coming off a loss / close loss, look-ahead,
back-to-back road). Everything is null-safe: a field that isn't available for a
future week (or is missing from older data) comes back as None and the UI shows
"unavailable".

Phase 2 (injuries, opening lines, weather forecast) and Phase 3 (historical
situational splits) attach to the `injuries`, `opening_lines` and
`historical_splits` keys, which are None here.
"""
import json

import numpy as np
import pandas as pd

from api import historical_splits as hs
from api import qb_weather as qbw

# Load the precomputed caches once and reuse (refreshed only on process start).
_SPLITS_CACHE = {"loaded": False, "data": None}
_QB_CACHE = {"loaded": False, "data": None}


def _splits():
    if not _SPLITS_CACHE["loaded"]:
        _SPLITS_CACHE["data"] = hs.load_splits()
        _SPLITS_CACHE["loaded"] = True
    return _SPLITS_CACHE["data"]


def _qb_splits():
    if not _QB_CACHE["loaded"]:
        _QB_CACHE["data"] = qbw.load_qb_splits()
        _QB_CACHE["loaded"] = True
    return _QB_CACHE["data"]

CLOSE_LOSS_MARGIN = 4   # lost by <= this many points = a "close" loss


def _ml_to_prob(ml):
    """American moneyline -> implied win probability (includes the vig)."""
    if ml is None:
        return None
    ml = float(ml)
    return (-ml) / ((-ml) + 100) if ml < 0 else 100 / (ml + 100)


def _prob_to_ml(p):
    """Win probability -> American moneyline."""
    if p is None or p <= 0 or p >= 1:
        return None
    return -round(p / (1 - p) * 100) if p >= 0.5 else round((1 - p) / p * 100)


def _round1(v):
    return round(v, 1) if v is not None else None


def _half(v):
    """Round to the nearest 0.5 — real sportsbook lines sit on a half-point grid;
    averaging across books produces ugly repeating decimals otherwise."""
    return round(v * 2) / 2 if v is not None else None


def _num(v):
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return None
        f = float(v)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _str(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    return s or None


def _yes(v):
    return _str(v) in ("Yes", "True", "true", "1")


def _team_rows(df, team, wk_col):
    """All of a team's games, sorted by NFL week."""
    m = (df["Away Team"].astype(str) == team) | (df["Home Team"].astype(str) == team)
    t = df[m].copy()
    t["_wk"] = pd.to_numeric(t[wk_col], errors="coerce")
    return t.dropna(subset=["_wk"]).sort_values("_wk")


def _result_for(row, team):
    """(won, margin) for `team` in a completed game row, else (None, None)."""
    hp, ap = _num(row.get("Home Team Points")), _num(row.get("Away Team Points"))
    if hp is None or ap is None:
        return None, None
    is_home = str(row.get("Home Team")) == team
    tp, op = (hp, ap) if is_home else (ap, hp)
    return (tp > op), (tp - op)


def _prev_next(trows, this_wk):
    prev = trows[trows["_wk"] < this_wk]
    nxt = trows[trows["_wk"] > this_wk]
    return (prev.iloc[-1] if len(prev) else None,
            nxt.iloc[0] if len(nxt) else None)


def _opponent(row, team):
    h, a = str(row.get("Home Team")), str(row.get("Away Team"))
    return a if h == team else h


def build_game_detail(df, year, week, team, contest="circa"):
    """Return the detail dict for `team`'s game in `week`, or None if not found."""
    # Week column: Circa uses Week_x (holiday-inserted), Splash uses NFL Week.
    wk_col = "Week_x" if (contest == "circa" and "Week_x" in df.columns) else (
        "NFL Week" if "NFL Week" in df.columns else "Week_x")
    nfl_col = "NFL Week" if "NFL Week" in df.columns else wk_col

    wk = pd.to_numeric(df[wk_col], errors="coerce")
    mask = (wk == week) & (
        (df["Away Team"].astype(str) == team) | (df["Home Team"].astype(str) == team))
    rows = df[mask]
    if rows.empty:
        return None
    row = rows.iloc[0]
    is_home = str(row.get("Home Team")) == team
    side = "Home" if is_home else "Away"
    oside = "Away" if is_home else "Home"
    opp = _opponent(row, team)

    def g(col):
        return row.get(col)

    # ── Lines (current). The scraped sportsbook spread column's SIGN is not a
    #    reliable convention (some rows store the favorite positive, some the
    #    standard negative), but its magnitude is, and the "Sportsbook Favorite"
    #    field agrees with the moneyline. So orient the displayed betting spread
    #    from magnitude + favorite: the favorite lays points (negative). ──
    favorite = _str(g("Sportsbook Favorite")) or _str(g("Favorite"))
    raw_spread = _num(g(f"{side} Team Sportsbook Spread"))
    mag = abs(raw_spread) if raw_spread is not None else None
    if mag is None:
        spread_current = None
    elif favorite == team:
        spread_current = -mag
    elif favorite == opp:
        spread_current = mag
    else:
        spread_current = -raw_spread   # unknown favorite: fall back to raw sign
    # Moneyline + implied / fair (no-vig) odds. The fair line strips the vig by
    # normalizing both sides' implied probabilities to sum to 100%.
    ml_team = _num(g(f"{side} Team Sportsbook Moneyline"))
    ml_opp = _num(g(f"{oside} Team Sportsbook Moneyline"))
    imp_team = _ml_to_prob(ml_team)
    imp_opp = _ml_to_prob(ml_opp)
    both = (imp_team + imp_opp) if imp_team is not None and imp_opp is not None else None
    fair_prob = (imp_team / both) if both else None
    vig = (both - 1) if both is not None else None   # bookmaker hold
    detail_lines = {
        "spread": _half(spread_current),
        "total": _half(_num(g("Total Line"))),
        "moneyline": ml_team,
        "opponent_moneyline": ml_opp,
        "implied_prob": imp_team,          # from the posted line (with vig)
        "fair_prob": fair_prob,            # vig removed
        "fair_moneyline": _prob_to_ml(fair_prob),
        "vig": vig,
        "favorite": favorite,
    }
    # ── Opening lines (Phase 2). Opening Home Spread is the home team's line in
    #    standard convention; orient to the picked team. Null if not gathered. ──
    open_home_spread = _num(g("Opening Home Spread"))
    if open_home_spread is not None:
        team_open = open_home_spread if is_home else -open_home_spread
        detail_lines["opening_spread"] = _half(team_open)
    else:
        detail_lines["opening_spread"] = None
    detail_lines["opening_total"] = _half(_num(g("Opening Total")))
    detail_lines["opening_moneyline"] = _num(
        g("Opening Home Moneyline") if is_home else g("Opening Away Moneyline"))

    # ── Model projections + projected game script ──
    # Sim_Spread_Mean is the HOME team's spread (favorite negative), so the home
    # team's projected margin is its negation; the away team's margin equals it.
    sim_margin = _num(g("Sim_Spread_Mean"))
    if sim_margin is not None and is_home:
        sim_margin = -sim_margin
    proj_total = _num(g("Sim_Total_Mean"))
    proj_team = proj_opp = None
    if sim_margin is not None and proj_total is not None:
        proj_team = round(proj_total / 2 + sim_margin / 2, 1)
        proj_opp = round(proj_total / 2 - sim_margin / 2, 1)
    model = {
        # MP/GSF team spreads are already standard betting lines (favorite
        # negative) in the team's own column, so use them as-is.
        "mp_spread": _round1(_num(g(f"Massey-Peabody {side} Team Spread"))),
        "gsf_spread": _round1(_num(g(f"Generic Sports Fan {side} Team Spread"))),
        "projected_margin": round(sim_margin, 1) if sim_margin is not None else None,
        "projected_total": round(proj_total, 1) if proj_total is not None else None,
        "projected_team_score": proj_team,
        "projected_opp_score": proj_opp,
        "sim_win_pct": _num(g(f"Consensus {side} Win Pct")),
    }

    # ── Betting recommendation per market (Consensus is the headline; MC for totals) ──
    def _rec(bet_col, edge_col):
        pick = _str(g(bet_col))
        edge = _num(g(edge_col))
        if pick is None or pick.lower() == "no bet":
            return {"side": "No bet", "on_team": None, "edge": edge}
        if pick in (team, opp):
            return {"side": ("This team" if pick == team else "Opponent"),
                    "on_team": pick, "edge": edge}
        return {"side": pick, "on_team": None, "edge": edge}   # Over / Under

    rec = {
        "spread": _rec("Consensus Spread Bet", "Consensus Spread Edge"),
        "moneyline": _rec("Consensus Moneyline Bet", "Consensus Moneyline Edge"),
        "total": _rec("Monte Carlo Total Bet", "Monte Carlo Total Edge"),
    }

    # ── Situational spots ──
    trows = _team_rows(df, team, nfl_col)
    orows = _team_rows(df, opp, nfl_col)
    this_nfl = _num(g(nfl_col))
    prev_t, next_t = _prev_next(trows, this_nfl) if this_nfl is not None else (None, None)
    prev_o, _ = _prev_next(orows, this_nfl) if this_nfl is not None else (None, None)

    def _loss_flags(prev_row, who):
        if prev_row is None:
            return {"played": False, "lost": None, "close_loss": None, "margin": None}
        won, margin = _result_for(prev_row, who)
        if won is None:
            return {"played": False, "lost": None, "close_loss": None, "margin": None}
        return {"played": True, "lost": (not won),
                "close_loss": (not won) and margin is not None and margin >= -CLOSE_LOSS_MARGIN,
                "margin": int(margin) if margin is not None else None}

    def _off_bye(prev_row):
        if prev_row is None or this_nfl is None:
            return None
        return (this_nfl - float(prev_row["_wk"])) >= 2

    # Look-ahead: a "big" next game = divisional, or the team is an underdog next week.
    look_ahead = None
    if next_t is not None:
        n_opp = _opponent(next_t, team)
        n_home = str(next_t.get("Home Team")) == team
        n_spread = _num(next_t.get(f"{'Home' if n_home else 'Away'} Team Sportsbook Spread"))
        # stored favorite-positive -> team is an underdog next week if raw spread < 0
        n_dog = (n_spread is not None and n_spread < 0)
        n_div = _yes(next_t.get("Divisional Matchup?")) or _num(next_t.get("Divisional Matchup?")) == 1
        look_ahead = {
            "next_week": int(next_t["_wk"]),
            "next_opponent": n_opp,
            "divisional": bool(n_div),
            "underdog": bool(n_dog),
            "big_game": bool(n_div or n_dog),
        }

    prev_opp = _opponent(prev_t, team) if prev_t is not None else None
    situational = {
        "day": _str(g("Day of Week")),
        "divisional": _yes(g("Divisional Matchup?")) or _num(g("Divisional Matchup?")) == 1,
        "short_rest": _yes(g(f"{side} Team Short Rest")),
        "rest_days": _num(g(f"{side} Team Weekly Rest")),
        "rest_advantage": _num(g(f"Weekly {side} Rest Advantage")),
        "cumulative_rest_advantage": _num(g(f"{side} Team Current Week Cumulative Rest Advantage")),
        "back_to_back_road": (not is_home and prev_t is not None
                              and str(prev_t.get("Away Team")) == team),
        "off_bye": _off_bye(prev_t),
        "opponent_off_bye": _off_bye(prev_o),
        "coming_off_ot": (prev_t is not None and _num(prev_t.get("Game Went to OT")) == 1),
        "primetime": _yes(g("Primetime")),
        "coming_off": {**_loss_flags(prev_t, team), "opponent": prev_opp},
        "opponent_coming_off": {**_loss_flags(prev_o, opp), "opponent": (_opponent(prev_o, opp) if prev_o is not None else None)},
        "look_ahead": look_ahead,
    }

    # ── Weather. For completed games use the recorded values; for upcoming games
    #    prefer the enrichment's fresh forecast (Forecast* columns) when present,
    #    falling back to whatever daily_2 wrote. ──
    completed = _num(g("Home Team Points")) is not None
    is_forecast = _yes(g("Weather Is Forecast")) or (not completed)
    fc_temp = _num(g("Forecast Temperature"))
    use_fc = is_forecast and fc_temp is not None
    weather = {
        "temperature": fc_temp if use_fc else _num(g("Temperature")),
        "wind": _num(g("Forecast Wind")) if use_fc else _num(g("Wind")),
        "precipitation": _num(g("Forecast Precipitation")) if use_fc else _num(g("Precipitation")),
        "dome": bool(_yes(g("Dome"))) if _str(g("Dome")) is not None else None,
        "is_forecast": is_forecast,
    }

    # ── Injuries (Phase 2). None if the data was never gathered (old files);
    #    otherwise a per-side report (possibly empty = "none reported"). ──
    def _team_injuries(sd):
        col = f"{sd} Team Injuries"
        if col not in row.index:
            return None
        raw = g(col)
        players = []
        if _str(raw) is not None:
            try:
                players = json.loads(raw)
            except (ValueError, TypeError):
                players = []
        impact = None
        icol = f"{sd} Team Injury Impact"
        if icol in row.index and _str(g(icol)) is not None:
            try:
                impact = json.loads(g(icol))
            except (ValueError, TypeError):
                impact = None
        return {
            "out_doubtful": int(_num(g(f"{sd} Team Injury Count")) or 0),
            "questionable": int(_num(g(f"{sd} Team Questionable Count")) or 0),
            "reserve": int(_num(g(f"{sd} Team Reserve Count")) or 0),
            "players": players,
            "impact": impact,
        }

    team_inj = _team_injuries(side)
    injuries = None if team_inj is None else {
        "available": True,
        "team": team_inj,
        "opponent": _team_injuries(oside),
    }

    def _team_playoff(sd):
        col = f"{sd} Team Playoff Status"
        if col not in row.index or _str(g(col)) is None:
            return None
        try:
            return json.loads(g(col))
        except (ValueError, TypeError):
            return None

    _tp, _op = _team_playoff(side), _team_playoff(oside)
    playoff = None if (_tp is None and _op is None) else {"team": _tp, "opponent": _op}

    # ── Historical situational splits (Phase 3). Map this game's facts to the
    #    canonical buckets and look up league-wide + team records. ──
    gid = str(g("Game ID")).split("_")
    team_abbr = gid[3] if (len(gid) == 4 and is_home) else (gid[2] if len(gid) == 4 else None)
    opp_abbr = gid[2] if (len(gid) == 4 and is_home) else (gid[3] if len(gid) == 4 else None)
    # Use the SAME context derivation the historical builder uses, so the live
    # card's active buckets exactly match the precomputed records.
    sched = hs.build_team_schedule(df)
    ctx = hs.derive_game_context(df, sched, row, team_abbr, is_home, opp_abbr, team, opp)
    splits = _splits()
    active = hs.active_buckets(ctx)
    current_season = (splits.get("meta") or {}).get("current_season") if splits else None
    # Records for every time window, so the card's toggle switches instantly.
    historical = ({rk: hs.lookup(splits, active, team_abbr, hs.season_set(current_season, rk))
                   for rk in hs.RANGES} if splits else None)
    # Inverse: how THIS team fares when the OPPONENT is in its situational spot.
    # Derive the opponent's context (team/opp swapped) and look the team up under
    # the "vs_<bucket>" keys the builder stored.
    historical_vs = None
    if splits:
        opp_ctx = hs.derive_game_context(df, sched, row, opp_abbr, not is_home,
                                         team_abbr, opp, team)
        vs_active = [f"vs_{b}" for b in hs.active_buckets(opp_ctx)]
        historical_vs = {rk: hs.lookup(splits, vs_active, team_abbr,
                                       hs.season_set(current_season, rk))
                         for rk in hs.RANGES}
    historical_meta = None
    if splits:
        historical_meta = dict(splits.get("meta") or {})
        historical_meta["ranges"] = [{"key": k, "label": v}
                                     for k, v in hs.RANGE_LABELS.items()]

    # ── Starting QB's splits vs his baseline (weather + rest), per time window. ──
    qb_data = _qb_splits()
    qb_conditions = (qbw.weather_conditions(
        weather["temperature"], weather["wind"], weather["precipitation"],
        bool(weather["dome"]))
        + qbw.rest_conditions(ctx["short_week"], ctx["off_bye"]))
    qb_name = _str(g(f"{side}_Starting_QB"))
    qb_weather_block = None
    if qb_data:
        qb_season = (qb_data.get("meta") or {}).get("current_season") or current_season
        qb_weather_block = {rk: qbw.lookup_qb(qb_data, qb_name, qb_conditions,
                                              hs.season_set(qb_season, rk))
                            for rk in hs.RANGES}

    return {
        "year": year,
        "week": week,
        "nfl_week": int(this_nfl) if this_nfl is not None else None,
        "circa_week": _str(g("Circa Week")),
        "team": team,
        "opponent": opp,
        "home_or_away": side,
        "stadium": _str(g(f"{side} Stadium")) or _str(g("Actual Stadium")),
        "qb": _str(g(f"{side}_Starting_QB")) or _str(g(f"{side} QB")),
        "opponent_qb": _str(g(f"{oside}_Starting_QB")) or _str(g(f"{oside} QB")),
        "completed": completed,
        "lines": detail_lines,
        "model": model,
        "recommendation": rec,
        "situational": situational,
        "weather": weather,
        "injuries": injuries,
        "playoff": playoff,
        "historical_splits": historical,
        "historical_vs": historical_vs,
        "historical_meta": historical_meta,
        "qb_weather": qb_weather_block,
    }
