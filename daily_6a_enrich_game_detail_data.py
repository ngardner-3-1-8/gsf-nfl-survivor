"""
enrich_game_detail_data.py — Phase 2 data for the optimizer game-detail card.

Adds three families of columns to the whole-season files the game-detail
endpoint reads — nfl-power-ratings/live_schedule_{year}.csv and the cumulative
nfl-power-ratings/final_data/{year}_final_data/Season_{year}_Through_Week_*_Final_Data.csv
— WITHOUT touching the daily_2 simulation:

  • Injuries         — nflreadpy load_injuries(), aggregated per team per week
  • Opening lines    — The Odds API historical snapshot (cached per game)
  • Weather forecast — open-meteo forecast for upcoming outdoor games (<=16 days),
                       written to Forecast* columns + a "Weather Is Forecast" flag

Design principles:
  - Additive: only new columns are written; existing columns are untouched
    (weather forecast goes to NEW Forecast* columns, never over daily_2's values).
  - Graceful: a source that is unavailable (no API key, a future week with no
    injury report yet, a network error) simply leaves its columns blank, and the
    card renders "unavailable".
  - Idempotent + cheap: opening lines are cached to disk (they never change once
    a game has opened), so re-runs don't re-spend Odds API credits.

Run as a pipeline step AFTER the live schedule is built (i.e. after daily_5b):
    python enrich_game_detail_data.py --year 2026
    python enrich_game_detail_data.py --file path/to/any_season_file.csv

Env:
    ODDS_API_KEY   optional; opening lines are skipped (left blank) if unset.
"""
import argparse
import glob
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

DATA_DIR = os.path.join("nfl-power-ratings")
CACHE_DIR = os.path.join(DATA_DIR, "game_detail_cache")

# Only lock a going-forward opener once a game is within this many days of
# kickoff (i.e. the upcoming week). Ignores the unreliable full-season lines
# books post in May. Tue→following Mon night is <=6 days; 8 gives buffer.
OPENING_WINDOW_DAYS = 8

# nflreadpy / Game ID abbreviations -> full team names (to match Odds API events).
ABBR_TO_NAME = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LV": "Las Vegas Raiders", "LAC": "Los Angeles Chargers",
    "LA": "Los Angeles Rams", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SF": "San Francisco 49ers", "SEA": "Seattle Seahawks", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}

# Weekly injury-report statuses that matter (from load_injuries).
INJURY_STATUSES = ["Out", "Doubtful", "Questionable"]

# Roster designations that make a player unavailable — the "reserve" tier, a
# step more severe than the weekly game-status report. These come from the
# weekly roster status (RES = reserve lists, EXE/E01 = commissioner exempt /
# suspended). Map the NFL transaction codes to a readable label; default
# "Reserve". Covers IR, PUP, NFI, suspensions, did-not-report and exempt.
RESERVE_STATUSES = ["RES", "EXE", "E01"]
RES_CODE_LABELS = {
    "R01": "IR",        # Reserve/Injured
    "R48": "IR",        # Reserve/Injured (variant)
    "R40": "IR-R",      # Reserve/Injured – designated for return
    "R04": "PUP",       # Reserve/Physically Unable to Perform
    "R05": "NFI",       # Reserve/Non-Football Injury
    "R27": "SUS",       # Reserve/Suspended
    "R23": "SUS",       # Reserve/Suspended
    "R06": "DNR",       # Reserve/Did Not Report
    "E01": "EXE",       # Commissioner Exempt list
    "E02": "EXE",       # Commissioner Exempt list (permission / suspension)
}
# Every label that counts as "reserve / unavailable" (plus the generic default).
RESERVE_LABELS = set(RES_CODE_LABELS.values()) | {"Reserve"}

# Combined sort order across reserve + report tiers, most severe first.
STATUS_ORDER = {
    "IR": 0, "IR-R": 0,
    "PUP": 1, "NFI": 1, "SUS": 1, "EXE": 1, "DNR": 1, "Reserve": 1,
    "Out": 2, "Doubtful": 3, "Questionable": 4,
}


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────
def _parse_game_id(gid):
    """'2026_07_MIA_NYJ' -> (2026, 7, 'MIA', 'NYJ'); None on anything unexpected."""
    try:
        y, w, away, home = str(gid).split("_")
        return int(y), int(w), away, home
    except (ValueError, AttributeError):
        return None


def _completed(row):
    return pd.notna(row.get("Home Team Points")) and pd.notna(row.get("Away Team Points"))


def _str(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    return s or None


# ──────────────────────────────────────────────────────────────────────────
# 1) INJURIES  (nflreadpy)
# ──────────────────────────────────────────────────────────────────────────
def build_injury_index(year):
    """{(nfl_week, team_abbr): [ {name,pos,status,injury}, ... severe-first ]}."""
    try:
        import nflreadpy as nfl
        import polars as pl
    except ImportError:
        print("  [injuries] nflreadpy/polars not installed — skipping.")
        return {}
    try:
        inj = nfl.load_injuries(seasons=[year])
    except Exception as e:
        print(f"  [injuries] load_injuries({year}) failed: {e} — skipping.")
        return {}
    if inj is None or inj.height == 0:
        print(f"  [injuries] no injury rows for {year} yet — leaving blank.")
        return {}

    # Only designated game-status rows (Out / Doubtful / Questionable).
    import polars as pl
    inj = inj.filter(pl.col("report_status").is_in(INJURY_STATUSES))
    index = {}
    for r in inj.to_dicts():
        key = (int(r["week"]), r["team"])
        index.setdefault(key, []).append({
            "name": r.get("full_name"),
            "pos": r.get("position"),
            "status": r.get("report_status"),
            "injury": r.get("report_primary_injury"),
        })
    print(f"  [injuries] indexed {len(index)} team-weeks for {year}.")
    return index


def build_schedule_index(year):
    """{game_id: {"ot": 0/1/None, "primetime": bool/None}} from nflreadpy
    schedules. Game IDs match the season files' 'Game ID' exactly."""
    try:
        import nflreadpy as nfl
    except ImportError:
        return {}
    try:
        sch = nfl.load_schedules(seasons=[year])
    except Exception as e:
        print(f"  [schedule] load_schedules({year}) failed: {e} — skipping OT/primetime.")
        return {}
    if sch is None or sch.height == 0:
        return {}
    cols = [c for c in ["game_id", "overtime", "gametime", "weekday"] if c in sch.columns]
    idx = {}
    for r in sch.select(cols).to_dicts():
        gt = str(r.get("gametime") or "")
        primetime = None
        if ":" in gt:
            try:
                hour = int(gt.split(":")[0])
                primetime = hour >= 19   # 7pm+ ET kickoff = primetime (SNF/MNF/TNF)
            except ValueError:
                primetime = None
        ot = r.get("overtime")
        idx[r["game_id"]] = {"ot": (int(ot) if ot is not None else None),
                             "primetime": primetime}
    print(f"  [schedule] indexed {len(idx)} games for {year} (OT + primetime).")
    return idx


def build_reserve_index(year):
    """Reserve-tier players (IR, PUP, NFI, suspended, exempt, DNR) from weekly
    rosters.

    Returns (by_week, latest): by_week[(week, team)] -> [player,...]; latest[team]
    -> [player,...] from that team's most recent week (these designations persist,
    so they carry forward to upcoming games that have no roster row yet)."""
    try:
        import nflreadpy as nfl
        import polars as pl
    except ImportError:
        return {}, {}
    try:
        rw = nfl.load_rosters_weekly(seasons=[year])
    except Exception as e:
        print(f"  [reserve] load_rosters_weekly({year}) failed: {e} — skipping.")
        return {}, {}
    if rw is None or rw.height == 0:
        return {}, {}
    import polars as pl
    res = rw.filter(pl.col("status").is_in(RESERVE_STATUSES))
    by_week, latest_wk = {}, {}
    for r in res.to_dicts():
        wk, team = int(r["week"]), r["team"]
        player = {
            "name": r.get("full_name"),
            "pos": r.get("position"),
            "status": RES_CODE_LABELS.get(r.get("status_description_abbr"), "Reserve"),
            "injury": None,
        }
        by_week.setdefault((wk, team), []).append(player)
        latest_wk[team] = max(latest_wk.get(team, 0), wk)
    latest = {team: by_week.get((wk, team), []) for team, wk in latest_wk.items()}
    print(f"  [reserve] indexed reserve/suspended lists for {len(latest)} teams "
          f"through week {max(latest_wk.values()) if latest_wk else 0}.")
    return by_week, latest


def _injury_cols(players):
    """Return (json, out_doubtful_count, questionable_count, reserve_count)."""
    if not players:
        return None, 0, 0, 0
    out_doubtful = sum(1 for p in players if p["status"] in ("Out", "Doubtful"))
    questionable = sum(1 for p in players if p["status"] == "Questionable")
    reserve = sum(1 for p in players if p["status"] in RESERVE_LABELS)
    return json.dumps(players), out_doubtful, questionable, reserve


def _combine(ir_players, report_players):
    """Merge IR + report lists, de-dupe by name (IR wins), sort most-severe first."""
    seen, merged = set(), []
    for p in list(ir_players) + list(report_players):
        nm = p.get("name")
        if nm in seen:
            continue
        seen.add(nm)
        merged.append(p)
    merged.sort(key=lambda p: (STATUS_ORDER.get(p["status"], 9), p["pos"] or "ZZ"))
    return merged


# ──────────────────────────────────────────────────────────────────────────
# 2) OPENING LINES  (The Odds API historical snapshot, cached)
# ──────────────────────────────────────────────────────────────────────────
def _opening_cache_path(year):
    return os.path.join(CACHE_DIR, f"opening_lines_{year}.csv")


def load_opening_cache(year):
    path = _opening_cache_path(year)
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            # Return plain dicts (not Series) so loaded + newly-fetched entries
            # serialize together cleanly on save.
            return {str(r["Game ID"]): r.to_dict() for _, r in df.iterrows()}
        except Exception:
            return {}
    return {}


def save_opening_cache(year, cache):
    if not cache:
        return
    os.makedirs(CACHE_DIR, exist_ok=True)
    # Coerce every value to a plain dict (a loaded cache may hold Series) so a
    # mix never breaks DataFrame construction.
    rows = [dict(v) for v in cache.values()]
    pd.DataFrame(rows).to_csv(_opening_cache_path(year), index=False)


def _avg_event_markets(event, home_name, away_name):
    """Average spread/total/moneyline for one Odds API event across books.
    Returns dict with opening_home_spread, opening_total, opening_home_ml,
    opening_away_ml (any of which may be None)."""
    home_spreads, totals, home_mls, away_mls = [], [], [], []
    for bk in event.get("bookmakers", []):
        for mk in bk.get("markets", []):
            key = mk.get("key")
            for oc in mk.get("outcomes", []):
                nm, pt, price = oc.get("name"), oc.get("point"), oc.get("price")
                if key == "spreads" and nm == home_name and pt is not None:
                    home_spreads.append(pt)
                elif key == "totals" and nm == "Over" and pt is not None:
                    totals.append(pt)
                elif key == "h2h" and price is not None:
                    if nm == home_name:
                        home_mls.append(price)
                    elif nm == away_name:
                        away_mls.append(price)
    mean = lambda xs: round(float(np.mean(xs)), 4) if xs else None
    return {
        "Opening Home Spread": mean(home_spreads),
        "Opening Total": mean(totals),
        "Opening Home Moneyline": mean(home_mls),
        "Opening Away Moneyline": mean(away_mls),
    }


def _snapshot_iso(kickoff_date):
    """The ~opening snapshot time for a game: 6 days before kickoff at 18:00Z
    (roughly when next week's lines are posted). None if the date is unparseable."""
    try:
        kd = datetime.strptime(str(kickoff_date)[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None
    return (kd - timedelta(days=6)).replace(hour=18, minute=0, second=0)


def fetch_snapshot(snap_dt, api_key):
    """One historical-odds snapshot for the whole NFL slate at `snap_dt`.
    Returns {(home_name, away_name): event} or None. ONE call covers every game
    sharing that snapshot time, so the whole slate costs one request."""
    import requests
    url = "https://api.the-odds-api.com/v4/historical/sports/americanfootball_nfl/odds"
    params = {
        "apiKey": api_key, "regions": "us", "markets": "h2h,spreads,totals",
        "oddsFormat": "american", "date": snap_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    try:
        r = requests.get(url, params=params, timeout=25)
        if r.status_code != 200:
            print(f"  [opening] snapshot {params['date']} -> HTTP {r.status_code}"
                  f"{' (historical endpoint needs a paid plan)' if r.status_code in (401, 403) else ''}")
            return None
        payload = r.json()
        events = payload.get("data", payload) if isinstance(payload, dict) else payload
        return {(ev.get("home_team"), ev.get("away_team")): ev for ev in (events or [])}
    except Exception as e:
        print(f"  [opening] snapshot fetch failed: {e}")
        return None


def build_opening_lines(df, year, api_key):
    """Return {Game ID: opening dict}, fetching only games not already cached.
    Games that share a snapshot time are fetched together (one API call per
    distinct snapshot, not per game) to minimize historical-odds credits."""
    from collections import defaultdict
    cache = load_opening_cache(year)
    if not api_key:
        msg = (f"using {len(cache)} cached only." if cache
               else "and no cache — leaving blank.")
        print(f"  [opening] no ODDS_API_KEY — {msg}")
        return {k: v for k, v in cache.items()}

    now = datetime.now(timezone.utc)
    groups = defaultdict(list)   # snapshot datetime -> [(gid, home_name, away_name)]
    for _, row in df.iterrows():
        gid = str(row.get("Game ID"))
        parsed = _parse_game_id(gid)
        if parsed is None or gid in cache:
            continue
        snap = _snapshot_iso(row.get("Date_x"))
        if snap is None or snap > now:     # not opened yet -> skip
            continue
        _, _, away_abbr, home_abbr = parsed
        groups[snap].append((gid, ABBR_TO_NAME.get(home_abbr), ABBR_TO_NAME.get(away_abbr)))

    fetched, calls = 0, 0
    for snap in sorted(groups):
        events = fetch_snapshot(snap, api_key)
        calls += 1
        if not events:
            continue
        for gid, home_name, away_name in groups[snap]:
            ev = events.get((home_name, away_name))
            if ev is None:
                continue
            od = _avg_event_markets(ev, home_name, away_name)
            od["Game ID"] = gid
            cache[gid] = od
            fetched += 1
        save_opening_cache(year, cache)    # incremental: resumable mid-run
    if calls:
        print(f"  [opening] {calls} snapshot call(s) -> {fetched} new games; "
              f"{len(cache)} cached total.")
    else:
        print(f"  [opening] nothing new to fetch; {len(cache)} cached.")
    return {k: v for k, v in cache.items()}


def _flt(v):
    try:
        return None if (v is None or pd.isna(v)) else float(v)
    except (TypeError, ValueError):
        return None


def capture_opening_from_current(df, year):
    """Going-forward opening lines at NO extra API cost.

    Snapshots the CURRENT posted line (already fetched cheaply by daily_2 into the
    schedule) as the OPENING line, first-write-wins. Because the daily cycle runs
    early in the week, the first time a game's line appears it is effectively the
    opener; once cached it's never overwritten. Only upcoming games with a posted
    line are captured (a finished game's stored line is its CLOSING number, which
    we must not record as the opener — those come from the historical backfill)."""
    cache = load_opening_cache(year)
    today = datetime.now().date()

    # Primary: use daily_2's own week logic to find the upcoming RAW NFL week
    # (ctx.starting_week, which Game IDs use). This locks exactly the upcoming
    # week's games, keeps a week "open" until its last game is done (so a
    # rescheduled Tuesday game is still captured), and lets a Wed run grab what a
    # Tue run missed. Falls back to a kickoff-day window if the context can't be
    # resolved.
    upcoming_week, mode = None, None
    try:
        from season_dates import resolve_week_context
        ctx = resolve_week_context()
        if int(getattr(ctx, "target_year", -1)) == int(year):
            upcoming_week = int(ctx.starting_week)
            mode = f"NFL week {upcoming_week}"
    except Exception as e:
        print(f"  [opening] week context unavailable ({type(e).__name__}: {e})")
    if upcoming_week is None:
        mode = f"{OPENING_WINDOW_DAYS}d window (fallback)"

    captured = 0
    for _, row in df.iterrows():
        gid = str(row.get("Game ID"))
        parsed = _parse_game_id(gid)
        if parsed is None or gid in cache or _completed(row):
            continue
        g_year, g_week = parsed[0], parsed[1]
        if upcoming_week is not None:
            if g_year != int(year) or g_week != upcoming_week:
                continue   # not the upcoming week
        else:
            # Fallback: only lock openers within the upcoming-week day window,
            # skipping far-future full-season lines.
            try:
                kd = datetime.strptime(str(row.get("Date_x"))[:10], "%Y-%m-%d").date()
            except (ValueError, TypeError):
                continue
            if not (0 <= (kd - today).days <= OPENING_WINDOW_DAYS):
                continue
        mag = _flt(row.get("Home Team Sportsbook Spread"))
        total = _flt(row.get("Total Line"))
        if mag is None or total is None:
            continue   # line not posted yet
        # Orient the home spread to a standard betting line via the favorite field
        # (the raw sportsbook-spread SIGN is unreliable; its magnitude is not).
        fav = _str(row.get("Sportsbook Favorite"))
        home_name = _str(row.get("Home Team"))
        away_name = _str(row.get("Away Team"))
        if fav == home_name:
            home_spread = -abs(mag)
        elif fav == away_name:
            home_spread = abs(mag)
        else:
            home_spread = -mag   # unknown favorite: fall back to raw sign
        cache[gid] = {
            "Game ID": gid,
            "Opening Home Spread": round(home_spread, 4),
            "Opening Total": round(total, 4),
            "Opening Home Moneyline": _flt(row.get("Home Team Sportsbook Moneyline")),
            "Opening Away Moneyline": _flt(row.get("Away Team Sportsbook Moneyline")),
        }
        captured += 1
    if captured:
        save_opening_cache(year, cache)
        print(f"  [opening] captured {captured} opener(s) for {mode} from current "
              f"lines (no API cost); {len(cache)} cached.")
    else:
        print(f"  [opening] no new openers to capture for {mode}; {len(cache)} cached.")
    return {k: v for k, v in cache.items()}


# ──────────────────────────────────────────────────────────────────────────
# 3) WEATHER FORECAST  (open-meteo, upcoming outdoor games only)
# ──────────────────────────────────────────────────────────────────────────
def fetch_forecast(lat, lon, date_str):
    """Open-meteo forecast for a game date within ~16 days. (wind, precip, temp)
    averaged over the afternoon window, or None if out of range / unavailable."""
    import requests
    try:
        clean = str(date_str)[:10]
        days_out = (datetime.strptime(clean, "%Y-%m-%d") - datetime.now()).days
    except (ValueError, TypeError):
        return None
    if days_out < 0 or days_out > 16:
        return None   # open-meteo forecast only reaches ~16 days ahead
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": ["temperature_2m", "precipitation", "wind_speed_10m"],
        "start_date": clean, "end_date": clean,
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "timezone": "auto",
    }
    try:
        data = requests.get(url, params=params, timeout=10).json()
        h = data.get("hourly", {})
        if not h:
            return None
        wind = float(np.nanmean(h["wind_speed_10m"][13:17]))
        precip = float(np.nansum(h["precipitation"][13:17]))
        temp = float(np.nanmean(h["temperature_2m"][13:17]))
        if any(np.isnan(x) for x in (wind, temp)):
            return None
        return round(wind, 1), round(precip, 2), round(temp, 1)
    except Exception:
        return None


# ──────────────────────────────────────────────────────────────────────────
# Enrich one dataframe in place
# ──────────────────────────────────────────────────────────────────────────
INJ_PLAYS = 63   # league-avg plays/game, to express EPA/play impact as rating points


def _gsis_name_map():
    """gsis_id -> display name, for labeling the quantified injury impact."""
    try:
        import nflreadpy as nfl
        p = nfl.load_players().to_pandas()
        ncol = "display_name" if "display_name" in p.columns else "full_name"
        p = p.dropna(subset=["gsis_id", ncol])
        return dict(zip(p["gsis_id"].astype(str), p[ncol]))
    except Exception:
        return {}


def _impact_payload(impact_index, name_map, week, abbr):
    """Per-team quantified injury-rating impact (points) from injury_impact, or
    None when there's nothing to report. Positive points = team weakened; a
    returning player contributes negative points (strengthens the team)."""
    rec = impact_index.get((int(week), abbr))
    if not rec or not rec.get("detail"):
        return None
    players = []
    for d in rec["detail"]:
        players.append({
            "name": name_map.get(str(d["gsis_id"]), d["position"]),
            "pos": d["position"], "kind": d.get("kind", "out"),
            "status": d["status"], "decay": d.get("decay"), "ramp": d.get("ramp"),
            "pts": round(d["epa_drop"] * INJ_PLAYS, 2),
        })
    players.sort(key=lambda x: abs(x["pts"]), reverse=True)
    off_pts = round(rec["offense"] * INJ_PLAYS, 2)
    def_pts = round(rec["defense"] * INJ_PLAYS, 2)
    return {
        "net_pts": round(off_pts + def_pts, 2),
        "offense_pts": off_pts, "defense_pts": def_pts,
        "players": players,
    }


def enrich_df(df, year, api_key, do_weather=True):
    inj_index = build_injury_index(year)
    res_by_week, res_latest = build_reserve_index(year)
    sched_index = build_schedule_index(year)

    # Quantified injury-rating impact (decayed out-penalties + return boosts),
    # non-QB (the QB starter mechanism owns QBs). Guarded: any failure leaves the
    # impact columns blank and the modal just omits the section.
    try:
        import injury_impact as _ii
        impact_index = _ii.get_injury_index(year, include_qb=False)
        impact_names = _gsis_name_map() if impact_index else {}
        print(f"  [injury-impact] quantified impact for {len(impact_index)} team-weeks.")
    except Exception as e:
        print(f"  [injury-impact] unavailable ({e}) — skipping quantified impact.")
        impact_index, impact_names = {}, {}

    # Playoff clinch/seed status + late-season motivation, per team-week.
    try:
        import playoff_standings as _ps
        import motivation as _mot
        _mot_index = _mot.get_motivation_index(year)
        _ps_ok = True
        print("  [playoff] clinch/seed + motivation enabled.")
    except Exception as e:
        print(f"  [playoff] unavailable ({e}) — skipping playoff status.")
        _ps_ok, _mot_index = False, {}

    # League-wide SU/ATS records per scenario (precomputed by backtest_scorecard
    # --json). Optional context for the modal.
    _scn_splits = {}
    try:
        _sp = os.path.join(CACHE_DIR, "playoff_scenario_splits.json")
        if os.path.exists(_sp):
            with open(_sp) as _fh:
                _scn_splits = json.load(_fh)
    except Exception:
        _scn_splits = {}

    def _primary_scenario(cl):
        if cl["clinched_bye"]:
            return "clinched_bye"
        if cl["seed_locked"] and cl["clinched_berth"]:
            return "seed_locked"
        if cl["eliminated"]:
            return "eliminated"
        if cl["clinched_division"]:
            return "clinched_division"
        if cl["clinched_berth"]:
            return "playing_for_seed"
        return "in_the_hunt"

    def _playoff_payload(abbr, week):
        if not _ps_ok:
            return None
        try:
            cl = _ps.clinch_status(year, through_week=int(week) - 1).get(abbr)
            if not cl:
                return None
            m = _mot.lookup(_mot_index, int(week), abbr)
            scn = _primary_scenario(cl)
            rec = (_scn_splits.get("scenarios", {}) or {}).get(scn)
            return {
                "seed": cl["seed"] if cl["seed"] and cl["seed"] <= 7 else None,
                "clinched_division": cl["clinched_division"], "clinched_berth": cl["clinched_berth"],
                "clinched_bye": cl["clinched_bye"], "eliminated": cl["eliminated"],
                "seed_locked": cl["seed_locked"],
                "motivation_pts": m["net_pts"], "motivation_reason": m["reason"],
                "scenario": scn,
                "scenario_record": rec,   # league-wide {games, su_pct, cover_pct, avg_ats_pts}
                "scenario_span": _scn_splits.get("seasons"),
            }
        except Exception:
            return None
    # Going forward: capture opening lines from the current posted line (free).
    # The paid historical fetch (build_opening_lines) is used only by the one-time
    # backfill of past seasons.
    opening = capture_opening_from_current(df, year)

    # Pre-create columns so partial fills still produce a consistent schema.
    newcols = [
        "Away Team Injuries", "Home Team Injuries",
        "Away Team Injury Count", "Home Team Injury Count",
        "Away Team Questionable Count", "Home Team Questionable Count",
        "Away Team Reserve Count", "Home Team Reserve Count",
        "Away Team Injury Impact", "Home Team Injury Impact",
        "Away Team Playoff Status", "Home Team Playoff Status",
        "Opening Home Spread", "Opening Total",
        "Opening Home Moneyline", "Opening Away Moneyline",
        "Forecast Temperature", "Forecast Wind", "Forecast Precipitation",
        "Weather Is Forecast",
        "Game Went to OT", "Primetime",
    ]
    # Create all missing columns at once (object dtype so string injury JSON and
    # numeric fills coexist without pandas float-coercion errors; CSV round-trips
    # fine). One concat avoids per-insert fragmentation warnings.
    missing = [c for c in newcols if c not in df.columns]
    if missing:
        blanks = pd.DataFrame(
            {c: pd.Series([np.nan] * len(df), dtype=object) for c in missing},
            index=df.index)
        df = pd.concat([df, blanks], axis=1)

    wx_calls = 0
    for i, row in df.iterrows():
        parsed = _parse_game_id(row.get("Game ID"))
        if parsed is None:
            continue
        _, week, away_abbr, home_abbr = parsed

        # Weekly injury report + reserve tier (IR/PUP/NFI/suspended/exempt),
        # carried forward for weeks whose roster isn't published yet.
        def _players(abbr):
            report = inj_index.get((week, abbr), [])
            res = res_by_week.get((week, abbr))
            if res is None:
                res = res_latest.get(abbr, [])   # future week: carry latest forward
            return _combine(res, report)

        aw, hm = _players(away_abbr), _players(home_abbr)
        aj, a_out, a_q, a_res = _injury_cols(aw)
        hj, h_out, h_q, h_res = _injury_cols(hm)
        df.at[i, "Away Team Injuries"] = aj
        df.at[i, "Home Team Injuries"] = hj
        df.at[i, "Away Team Injury Count"] = a_out
        df.at[i, "Home Team Injury Count"] = h_out
        df.at[i, "Away Team Questionable Count"] = a_q
        df.at[i, "Home Team Questionable Count"] = h_q
        df.at[i, "Away Team Reserve Count"] = a_res
        df.at[i, "Home Team Reserve Count"] = h_res

        # Quantified injury-rating impact (points), per team.
        ai = _impact_payload(impact_index, impact_names, week, away_abbr)
        hi = _impact_payload(impact_index, impact_names, week, home_abbr)
        if ai is not None:
            df.at[i, "Away Team Injury Impact"] = json.dumps(ai)
        if hi is not None:
            df.at[i, "Home Team Injury Impact"] = json.dumps(hi)

        # Playoff clinch/seed + motivation status, per team.
        ap = _playoff_payload(away_abbr, week)
        hp = _playoff_payload(home_abbr, week)
        if ap is not None:
            df.at[i, "Away Team Playoff Status"] = json.dumps(ap)
        if hp is not None:
            df.at[i, "Home Team Playoff Status"] = json.dumps(hp)

        # Overtime + primetime (from the schedule index, keyed by Game ID)
        sc = sched_index.get(str(row.get("Game ID")))
        if sc is not None:
            if sc.get("ot") is not None:
                df.at[i, "Game Went to OT"] = sc["ot"]
            if sc.get("primetime") is not None:
                df.at[i, "Primetime"] = sc["primetime"]

        # Opening lines
        od = opening.get(str(row.get("Game ID")))
        if od is not None:
            df.at[i, "Opening Home Spread"] = od.get("Opening Home Spread")
            df.at[i, "Opening Total"] = od.get("Opening Total")
            df.at[i, "Opening Home Moneyline"] = od.get("Opening Home Moneyline")
            df.at[i, "Opening Away Moneyline"] = od.get("Opening Away Moneyline")

        # Weather forecast — only upcoming, outdoor, not-yet-played games.
        if do_weather and not _completed(row):
            dome = str(row.get("Dome")).strip() in ("True", "true", "1")
            df.at[i, "Weather Is Forecast"] = True
            if not dome:
                lat = row.get("Actual Stadium Latitude")
                lon = row.get("Actual Stadium Longitude")
                if pd.notna(lat) and pd.notna(lon):
                    fc = fetch_forecast(lat, lon, row.get("Date_x"))
                    wx_calls += 1
                    if fc is not None:
                        wind, precip, temp = fc
                        df.at[i, "Forecast Wind"] = wind
                        df.at[i, "Forecast Precipitation"] = precip
                        df.at[i, "Forecast Temperature"] = temp
    if do_weather:
        print(f"  [weather] attempted {wx_calls} forecast lookups for upcoming games.")
    return df


# ──────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────
def enrich_file(path, year, api_key, do_weather=True):
    print(f"\nEnriching {path} (year {year})")
    df = pd.read_csv(path)
    if "Game ID" not in df.columns:
        print("  [skip] no 'Game ID' column.")
        return
    df = enrich_df(df, year, api_key, do_weather=do_weather)
    df.to_csv(path, index=False)
    print(f"  ✓ wrote {len(df)} rows.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--file", type=str, default=None,
                    help="Enrich a specific CSV instead of the season's standard files.")
    ap.add_argument("--no-weather", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get("ODDS_API_KEY")
    year = args.year or datetime.now().year

    if args.file:
        enrich_file(args.file, year, api_key, do_weather=not args.no_weather)
        return

    targets = []
    live = os.path.join(DATA_DIR, f"live_schedule_{year}.csv")
    if os.path.exists(live):
        targets.append(live)
    season_glob = os.path.join(
        DATA_DIR, "final_data", f"{year}_final_data",
        f"Season_{year}_Through_Week_*_Final_Data.csv")
    seasons = glob.glob(season_glob)
    if seasons:
        def _wk(p):
            try:
                return int(os.path.basename(p).split("_Week_")[1].split("_Final")[0])
            except (IndexError, ValueError):
                return 0
        targets.append(max(seasons, key=_wk))   # newest cumulative file

    if not targets:
        print(f"No live_schedule or season file found for {year}.")
        return
    for path in targets:
        enrich_file(path, year, api_key, do_weather=not args.no_weather)


if __name__ == "__main__":
    main()
