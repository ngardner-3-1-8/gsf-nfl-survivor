import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from api.models import OptimizeRequest, OptimizeResponse
from api.data_loader import load_current_data
from api.optimizer import run_optimizer
import math
from fastapi.responses import JSONResponse
import glob
import re


def sanitize(obj):
    """Recursively replace nan/inf with None for JSON serialization."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj

# telemetry disabled: FastAPI 0.165.0's native OpenTelemetry layer calls
# opentelemetry's get_logger() with a signature the version installed on Railway
# doesn't accept, throwing a TypeError on EVERY request (500 on all endpoints,
# which the browser surfaces as a CORS error). Turning off tracing/metrics/logs
# skips those code paths entirely. Pair with fastapi==0.165.0 in requirements so
# this kwarg stays valid across rebuilds.
app = FastAPI(
    title="Circa Survivor API",
    version="1.0.0",
    telemetry={"tracing": False, "metrics": False, "logs": False},
)


# Allow requests from local dev and your future GitHub Pages URL
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:3000",
    "https://ngardner-3-1-8.github.io",
    os.environ.get("FRONTEND_URL", ""),
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in ALLOWED_ORIGINS if o],
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Paths — Railway runs from the repo root
DATA_DIR = os.environ.get("DATA_DIR", ".")


@app.on_event("startup")
def _warm_up():
    """Warm the heavy lazy imports and the first data read shortly after boot,
    in a BACKGROUND thread so startup returns immediately.

    Why a thread: the warm-up (importing contest_live_stats, which loads the
    calibrated pick-model weights, + the first load_current_data) is what keeps
    the first page-load burst from racing cold imports and wedging the app. But
    running it synchronously here blocks FastAPI startup, so the app can't pass
    Railway's health check until it finishes — and on a cold instance with the
    now-larger data that could exceed the health-check window, failing the
    deploy in a way a restart only repeats. Spawning a daemon thread lets
    startup return instantly (health check passes right away) while the warm-up
    finishes in the background, before real traffic arrives. Best-effort: every
    failure is logged and nothing here can block or crash boot."""
    import threading

    def _run():
        import importlib
        for mod in ("contest_config", "circa_config", "splash_config",
                    "contest_live_stats", "entry_analytics"):
            try:
                importlib.import_module(mod)
            except Exception as e:  # pragma: no cover - warmup is best-effort
                print(f"[warmup] import {mod} skipped: {e!r}")
        try:
            load_current_data(DATA_DIR)
            print("[warmup] modules + current data preloaded; API warm.")
        except Exception as e:  # pragma: no cover - warmup is best-effort
            print(f"[warmup] load_current_data skipped: {e!r}")

    try:
        threading.Thread(target=_run, name="warmup", daemon=True).start()
    except Exception as e:  # pragma: no cover
        print(f"[warmup] could not start warm-up thread: {e!r}")


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Replace NaN, inf and other non-JSON-compliant values."""
    # Replace inf values first
    df = df.replace([np.inf, -np.inf], None)
    # Convert to object dtype temporarily to handle mixed types
    for col in df.columns:
        df[col] = df[col].where(pd.notnull(df[col]), None)
    return df

def load_historical_data(data_dir: str, year: int):
    """
    Loads the most recent Season_*_Final_Data.csv for a given historical year.
    Returns the DataFrame and metadata.
    """
    final_data_dir = os.path.join(
        data_dir, f"nfl-power-ratings/final_data/{year}_final_data"
    )
    if not os.path.exists(final_data_dir):
        raise FileNotFoundError(f"No final data directory for {year}")

    # Find the file with the highest week number
    files = glob.glob(os.path.join(final_data_dir, f"Season_{year}_Through_Week_*_Final_Data.csv"))
    if not files:
        raise FileNotFoundError(f"No final data files found for {year}")

    def extract_week(path):
        try:
            name = os.path.basename(path)
            return int(name.split("_Week_")[1].split("_Final")[0])
        except (IndexError, ValueError):
            return 0

    latest_file = max(files, key=extract_week)
    latest_week = extract_week(latest_file)

    df = pd.read_csv(latest_file)
    df = df.replace([np.inf, -np.inf], np.nan)
    for col in df.columns:
        df[col] = df[col].where(pd.notnull(df[col]), None)

    return df, latest_week, latest_file


@app.get("/")
def root():
    return {"status": "ok", "message": "Circa Survivor API is running"}


# Which columns feed the schedule tab for each contest. The sim file carries
# every contest's projected pick % (daily_2) and per-model EV (daily_3); this
# maps the SELECTED contest's columns onto the canonical names the schedule
# table reads ('Home/Away Pick %', 'Home/Away Team EV'), so switching contests
# swaps the whole schedule's pick % and EV. ev_tag '' = Circa's own EV columns.
# (home_pick_col, away_pick_col, ev_tag, projection_prefix). The projection
# prefix is what daily_2 uses to namespace a contest's own pool size and team
# availability columns ('' = Circa's un-prefixed canonical columns).
# Repointed to the per-contest 'Predicted {tag}' pick-% columns (the blended
# working value daily_5 writes). _apply_contest_to_schedule copies the selected
# contest's Predicted column onto the canonical 'Home/Away Pick %' the schedule
# table reads; if a file predates these columns (older historical files) the
# copy is skipped and the file's existing values stand.
_CONTEST_SCHEDULE = {
    "circa": ("Predicted Circa Home Pick %", "Predicted Circa Away Pick %", "", ""),
    "big_splash": ("Predicted Big Splash Home Pick %", "Predicted Big Splash Away Pick %",
                   "BigSplash", "Big Splash"),
    "world_championship": ("Predicted World Championship Home Pick %",
                           "Predicted World Championship Away Pick %",
                           "WorldChampionship", "World Championship"),
}


def _apply_contest_to_schedule(df, contest, ev_model="consensus"):
    """Surface the selected contest's pick %, EV, pool size and team
    availability under the canonical column names the schedule table reads
    ('Home/Away Pick %', 'Home/Away Team EV', 'Total Remaining Entries at
    Start of Week', 'Home/Away Team Expected Availability').

    Degrades gracefully: if a contest's columns aren't in this file (e.g. a
    pre-2026 historical file has no Splash columns), the existing (Circa)
    values are left in place. EV shows one model (consensus by default),
    preferring the contest's own EV then the shared Splash EV."""
    key = (contest or "circa").strip().lower()
    if key not in _CONTEST_SCHEDULE:
        key = "circa"
    home_pick, away_pick, ev_tag, prefix = _CONTEST_SCHEDULE[key]
    df = df.copy()

    # Pick % -> canonical Home/Away Pick %
    if home_pick != "Home Pick %" and home_pick in df.columns:
        df["Home Pick %"] = df[home_pick]
    if away_pick != "Away Pick %" and away_pick in df.columns:
        df["Away Pick %"] = df[away_pick]

    # EV (single model) -> Home/Away Team EV, with sensible fallbacks.
    if ev_tag:
        home_candidates = [f"{ev_tag}_{ev_model}_Home_EV", f"Splash_{ev_model}_Home_EV"]
        away_candidates = [f"{ev_tag}_{ev_model}_Away_EV", f"Splash_{ev_model}_Away_EV"]
    else:
        home_candidates = [f"{ev_model}_Home_EV"]
        away_candidates = [f"{ev_model}_Away_EV"]
    for target, candidates in (("Home Team EV", home_candidates),
                               ("Away Team EV", away_candidates)):
        for c in candidates:
            if c in df.columns:
                df[target] = df[c]
                break

    # Pool size + team availability -> canonical columns. daily_2 namespaces a
    # Splash contest's versions with its projection prefix; Circa's are already
    # the canonical names (prefix == '').
    if prefix:
        for src, dst in (
            (f"{prefix} Total Remaining Entries at Start of Week",
             "Total Remaining Entries at Start of Week"),
            (f"{prefix} Home Team Expected Availability",
             "Home Team Expected Availability"),
            (f"{prefix} Away Team Expected Availability",
             "Away Team Expected Availability"),
        ):
            if src in df.columns:
                df[dst] = df[src]
    return df


# Contest -> the prefix daily_2 uses for that contest's per-week flag columns
# ("{prefix} Active / Multi-Pick Week / Picks Required"). None = Circa, which
# has no Splash flags: it uses holiday-aware "Circa Week" labels and never has
# double-pick weeks. NOTE the World Championship's data prefix is "Survivor
# World Championship", not "World Championship".
_CONTEST_FLAG_PREFIX = {
    "circa": None,
    "big_splash": "Big Splash",
    "world_championship": "Survivor World Championship",
}


def _annotate_schedule_weeks(df, contest):
    """Attach the canonical display-week columns the schedule UI reads and,
    for Splash contests, normalize pick % per NFL week to the picks required.

    Adds per row:
      _DisplayWeek   the number the week pills + filtering key off
                     (Circa -> Circa-shifted Week_x; Splash -> raw NFL Week 1-18)
      _WeekLabel     the label shown in the Wk column + pills
                     (Circa -> 'Circa Week' incl. 'Thanksgiving'/'Christmas';
                      Splash -> the NFL week number)
      _DoubleWeek    True on a contest double-pick week (Splash only)
      _PicksRequired 2 on a double week, else 1

    Splash contests use the raw NFL week as their identity. The sim file is
    keyed on the Circa-shifted week (Week_x), which splits NFL weeks 12 and 16
    into two rows apiece (the Thanksgiving / Christmas slates). Keying Splash
    off NFL Week reunites them and keeps the pills at 1-18 instead of 1-20.

    Pick % is then renormalized so each NFL week sums to that week's picks
    required: ~2.0 on a double week (each entry makes two picks) and ~1.0
    otherwise. That both makes the displayed ownership account for double
    weeks and undoes the holiday split, which would otherwise leave an NFL
    week spread across two Week_x rows each normalized to 1.0."""
    key = (contest or "circa").strip().lower()
    if key not in _CONTEST_FLAG_PREFIX:
        key = "circa"
    df = df.copy()
    week_x = "Week_x" if "Week_x" in df.columns else ("Week" if "Week" in df.columns else None)
    nfl_col = "NFL Week" if "NFL Week" in df.columns else week_x
    circa_col = "Circa Week" if "Circa Week" in df.columns else None
    prefix = _CONTEST_FLAG_PREFIX[key]

    if prefix is None:
        # Circa: holiday-aware labels, Week_x identity, no double-pick weeks.
        if week_x:
            df["_DisplayWeek"] = pd.to_numeric(df[week_x], errors="coerce")
            if circa_col:
                df["_WeekLabel"] = df[circa_col].astype(str)
            else:
                df["_WeekLabel"] = df["_DisplayWeek"].astype("Int64").astype(str)
        df["_DoubleWeek"] = False
        df["_PicksRequired"] = 1
        return df

    # Splash: NFL-week identity (1-18), no holiday weeks.
    mp_col = f"{prefix} Multi-Pick Week"
    pr_col = f"{prefix} Picks Required"
    active_col = f"{prefix} Active"
    if nfl_col:
        df["_DisplayWeek"] = pd.to_numeric(df[nfl_col], errors="coerce")
        df["_WeekLabel"] = df["_DisplayWeek"].astype("Int64").astype(str)
    df["_DoubleWeek"] = df[mp_col].fillna(False).astype(bool) if mp_col in df.columns else False
    if pr_col in df.columns:
        df["_PicksRequired"] = pd.to_numeric(df[pr_col], errors="coerce").fillna(1).astype(int)
    else:
        df["_PicksRequired"] = np.where(df["_DoubleWeek"], 2, 1)

    # Only this contest's active regular-season weeks (1-18). Drops pre-start
    # seasons and the NFL playoff weeks (>18) that aren't part of the pool.
    if active_col in df.columns:
        df = df[df[active_col].fillna(False).astype(bool)]
    if "_DisplayWeek" in df.columns:
        df = df[df["_DisplayWeek"].notna() & (df["_DisplayWeek"] <= 18)]

    # Renormalize pick % so each NFL week sums to its picks required.
    for col in ("Home Pick %", "Away Pick %"):
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    if "_DisplayWeek" in df.columns and len(df):
        for wk, idx in df.groupby("_DisplayWeek").groups.items():
            mass = df.loc[idx, "Home Pick %"].sum() + df.loc[idx, "Away Pick %"].sum()
            target = int(df.loc[idx, "_PicksRequired"].iloc[0])
            if mass > 0 and target > 0:
                factor = target / mass
                df.loc[idx, "Home Pick %"] = df.loc[idx, "Home Pick %"] * factor
                df.loc[idx, "Away Pick %"] = df.loc[idx, "Away Pick %"] * factor
    return df


def _schedule_week_options(df):
    """Build the week-pill options from an annotated schedule frame: one entry
    per distinct _DisplayWeek with its label and whether it's a double week."""
    if "_DisplayWeek" not in df.columns:
        return []
    cols = ["_DisplayWeek", "_WeekLabel", "_DoubleWeek"]
    cols = [c for c in cols if c in df.columns]
    seen = df[cols].drop_duplicates(subset="_DisplayWeek")
    opts = []
    for _, r in seen.iterrows():
        w = r["_DisplayWeek"]
        if pd.isna(w):
            continue
        opts.append({
            "week": int(w),
            "label": str(r["_WeekLabel"]) if "_WeekLabel" in seen.columns and pd.notna(r.get("_WeekLabel")) else f"Week {int(w)}",
            "double": bool(r.get("_DoubleWeek", False)),
        })
    return sorted(opts, key=lambda x: x["week"])


@app.get("/api/schedule")
def get_schedule(week: int = Query(None), year: int = Query(None),
                 contest: str = Query("circa")):
    try:
        data = load_current_data(DATA_DIR)
        current_year = data["target_year"]

        if year and year != current_year:
            df, latest_week, source_file = load_historical_data(DATA_DIR, year)
            df = _apply_contest_to_schedule(df, contest)
            df = _annotate_schedule_weeks(df, contest)
            if week is not None and "_DisplayWeek" in df.columns:
                df = df[df["_DisplayWeek"] == week]
            week_options = _schedule_week_options(df)

            result = {
                "upcoming_week": latest_week,
                "target_year": year,
                "source_file": source_file,
                "contest": (contest or "circa").strip().lower(),
                "weeks": [o["week"] for o in week_options],
                "week_options": week_options,
                "total_games": len(df),
                "games": df.to_dict(orient="records"),
                "is_historical": True,
            }
            return JSONResponse(content=sanitize(result))

        # Live logic. Surface the selected contest's pick % / EV before slicing.
        df = clean_df(data["sim_df"])
        df = _apply_contest_to_schedule(df, contest)
        df = _annotate_schedule_weeks(df, contest)
        if week is not None and "_DisplayWeek" in df.columns:
            df = df[df["_DisplayWeek"] == week]
        week_options = _schedule_week_options(df)
        result = {
            "upcoming_week": data["upcoming_week"],
            "target_year": current_year,
            "source_file": data["sim_file"],
            "contest": (contest or "circa").strip().lower(),
            "weeks": [o["week"] for o in week_options],
            "week_options": week_options,
            "total_games": len(df),
            "games": df.to_dict(orient="records"),
            "is_historical": False,
        }
        return JSONResponse(content=sanitize(result))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/ev")
def get_ev(model: str = Query("consensus"), week: int = Query(None)):
    valid_models = ["consensus", "sportsbook", "mp", "gsf", "sim"]
    if model not in valid_models:
        raise HTTPException(status_code=400, detail=f"Invalid model. Choose from: {valid_models}")
    try:
        data = load_current_data(DATA_DIR, model=model)
        df = clean_df(data["ev_df"])
        if week is not None:
            df = df[df["Week_x"] == week]
        result = {
            "model": model,
            "upcoming_week": data["upcoming_week"],
            "target_year": data["target_year"],
            "source_file": data["ev_file"],
            "total_rows": len(df),
            "games": df.to_dict(orient="records"),
        }
        return JSONResponse(content=sanitize(result))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/last-updated")
def get_last_updated():
    try:
        data = load_current_data(DATA_DIR)

        # Sim results timestamp
        sim_path = os.path.join(DATA_DIR, "last_updated.json")
        timestamps = {"sim_updated": "Unknown"}
        if os.path.exists(sim_path):
            with open(sim_path, "r") as f:
                timestamps = json.load(f)

        # MP rankings timestamp
        mp_path = os.path.join(DATA_DIR, "mp_ratings_last_updated.json")
        mp_timestamps = {"mp_updated": "Unknown"}
        if os.path.exists(mp_path):
            with open(mp_path, "r") as f:
                mp_timestamps = json.load(f)

        return {
            **timestamps,
            **mp_timestamps,
            "upcoming_week": data["upcoming_week"],
            "target_year": data["target_year"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/pick-percentages")
def get_pick_percentages():
    try:
        data = load_current_data(DATA_DIR)
        df = data["sim_df"]
        records = []
        for _, row in df.iterrows():
            week = row.get("Week_x") or row.get("Week")
            records.append({
                "week": week,
                "team": row.get("Home Team"),
                "pick_pct": row.get("Home Pick %", 0) or 0,
            })
            records.append({
                "week": week,
                "team": row.get("Away Team"),
                "pick_pct": row.get("Away Pick %", 0) or 0,
            })
        return JSONResponse(content=sanitize({"picks": records}))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/weeks")
def get_available_weeks(year: int = Query(None)):
    try:
        data = load_current_data(DATA_DIR)
        current_year = data["target_year"]

        if year and year != current_year:
            df, latest_week, _ = load_historical_data(DATA_DIR, year)
            week_col = "Week_x" if "Week_x" in df.columns else "Week"
            circa_col = "Circa Week" if "Circa Week" in df.columns else None
            weeks_df = df[[week_col] + ([circa_col] if circa_col else [])].drop_duplicates()
            week_options = []
            for _, row in weeks_df.iterrows():
                w = int(row[week_col])
                label = str(row[circa_col]) if circa_col and pd.notna(row.get(circa_col)) else f"Week {w}"
                week_options.append({"week": w, "label": label})
            return {
                "upcoming_week": latest_week,
                "target_year": year,
                "weeks": sorted(week_options, key=lambda x: x["week"]),
                "is_historical": True,
            }

        # Existing live logic
        df = data["sim_df"]
        upcoming = data["upcoming_week"]
        week_col = "Week_x" if "Week_x" in df.columns else "Week"
        circa_col = "Circa Week" if "Circa Week" in df.columns else None
        weeks_df = df[[week_col] + ([circa_col] if circa_col else [])].drop_duplicates()
        week_options = []
        for _, row in weeks_df.iterrows():
            w = int(row[week_col])
            label = str(row[circa_col]) if circa_col and pd.notna(row.get(circa_col)) else f"Week {w}"
            week_options.append({"week": w, "label": label})
        # The Live Schedule file spans the whole season (completed + future),
        # so sort the pills/selects into week order rather than row order.
        week_options.sort(key=lambda x: x["week"])
        return {
            "upcoming_week": upcoming,
            "target_year": current_year,
            "weeks": week_options,
            "is_historical": False,
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/optimize")
def optimize(request: OptimizeRequest):
    try:
        data = load_current_data(DATA_DIR)
        current_year = data["target_year"]
        target_year = request.year if request.year else current_year

        if target_year == current_year:
            sim_df = data["sim_df"]
        else:
            # Historical: the cumulative season file has ALL weeks' games.
            # (The per-week sim files each hold only a single week.)
            import glob as _glob
            files = _glob.glob(os.path.join(
                DATA_DIR,
                f"nfl-power-ratings/final_data/{target_year}_final_data/"
                f"Season_{target_year}_Through_Week_*_Final_Data.csv"))
            if not files:
                raise FileNotFoundError(f"No season data for {target_year}")
            def wk(p):
                try:
                    return int(os.path.basename(p).split("_Week_")[1].split("_Final")[0])
                except (IndexError, ValueError):
                    return 0
            # Highest-week cumulative file = the full season
            sim_df = pd.read_csv(max(files, key=wk))

        sim_df = _apply_pick_source(sim_df, target_year, request.pick_source,
                                    contest=request.contest)

        # ── Splash contest: NFL weeks (strip Circa holiday-week rows) ──
        if request.contest and request.contest != "circa":
            try:
                import splash_config as _splash
                cfg = _splash.get_contest(request.contest)
            except Exception:
                cfg = None
            if cfg is not None:
                # Splash uses TRUE NFL weeks (1-18), not Circa weeks (1-20 with
                # Thanksgiving/Christmas inserted). daily_2 writes an "NFL Week"
                # column that collapses those insertions. Point the optimizer's
                # week column at it so double-pick weeks and the week range align
                # to NFL weeks, and holiday slates merge into their real week.
                if "NFL Week" in sim_df.columns:
                    sim_df = sim_df.copy()
                    sim_df["Week"] = sim_df["NFL Week"]
                    # Also blank the Circa label so results show the NFL week int
                    if "Circa Week" in sim_df.columns:
                        sim_df["Circa Week"] = sim_df["NFL Week"]
                # Inject the contest's double-pick weeks
                if not request.double_pick_weeks:
                    request.double_pick_weeks = _splash.get_double_pick_weeks(request.contest)
                # Merge the contest's manual pick% overrides (don't clobber
                # any the user already sent)
                overrides = _splash.get_weekly_pick_overrides(request.contest)
                merged = dict(overrides)
                merged.update(request.custom_pick_percentages or {})
                request.custom_pick_percentages = merged

                # Override pick% with Splash pick%, cap by manual availability,
                # and recompute EV from the capped pick%.
                sim_df = _apply_splash_pick_and_availability(sim_df, request.contest)

        result = run_optimizer(sim_df, request)
        # Sanitize NaN/inf → None before JSON encoding (JSON has no NaN, so an
        # unsanitized NaN in any pick field 500s the response).
        payload = result.model_dump() if hasattr(result, "model_dump") else (
            result.dict() if hasattr(result, "dict") else result)
        return JSONResponse(content=sanitize(payload))
    except FileNotFoundError as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")

def _load_season_df(target_year, current_year, data):
    """The full-season wide dataframe for a year (reused by optimize + detail)."""
    if target_year == current_year:
        return data["sim_df"]
    import glob as _glob
    files = _glob.glob(os.path.join(
        DATA_DIR,
        f"nfl-power-ratings/final_data/{target_year}_final_data/"
        f"Season_{target_year}_Through_Week_*_Final_Data.csv"))
    if not files:
        raise FileNotFoundError(f"No season data for {target_year}")
    def wk(p):
        try:
            return int(os.path.basename(p).split("_Week_")[1].split("_Final")[0])
        except (IndexError, ValueError):
            return 0
    return pd.read_csv(max(files, key=wk))


@app.get("/api/game-detail")
def game_detail(team: str, week: int, year: int = 0, contest: str = "circa"):
    """Detailed game card for a single (year, week, team) in the optimizer results.

    Reuses the same season data the optimizer runs on and assembles lines, model
    projections, the bet recommendation + projected game script, derived
    situational spots, and weather. Injuries / opening lines / historical splits
    are null in Phase 1 and the UI shows them as unavailable."""
    try:
        from api.game_detail import build_game_detail
        data = load_current_data(DATA_DIR)
        current_year = data["target_year"]
        target_year = year or current_year
        sim_df = _load_season_df(target_year, current_year, data)
        detail = build_game_detail(sim_df, target_year, week, team, contest=contest)
        if detail is None:
            raise HTTPException(status_code=404,
                                detail=f"No game for {team} in week {week} ({target_year})")
        return JSONResponse(content=sanitize(detail))
    except HTTPException:
        raise
    except FileNotFoundError as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


def _backfill_mp_ratings(df, ratings_dir, week, year):
    """Fill blank MP_Rating from the most recent prior week's blended file.

    Massey-Peabody ratings publish at irregular times during the week, so a
    freshly-built current-week ratings file often has a blank MP_Rating column
    until they drop (GSF / Power Rating is computed in-house and is always
    present). For any team whose current MP is blank, walk back week by week
    and carry forward the newest MP we can find. When anything is carried, the
    MP 'Rank' column is recomputed from the filled ratings so rank and rating
    stay consistent. Returns (df, carried_teams)."""
    carried = set()
    if df is None or "MP_Rating" not in df.columns or not week:
        return df, carried
    df = df.copy()
    # daily_1 may already have carried the whole slate forward and tagged it.
    if "MP Carried" in df.columns and "Team" in df.columns:
        carried |= set(df.loc[df["MP Carried"].astype(bool), "Team"].astype(str))
    df["MP_Rating"] = pd.to_numeric(df["MP_Rating"], errors="coerce")
    missing = df.loc[df["MP_Rating"].isna(), "Team"].astype(str).tolist() \
        if "Team" in df.columns else []
    if not missing:
        if "Team" in df.columns:
            df["MP Carried"] = df["Team"].astype(str).isin(carried)
        return df, carried
    blank_backfilled = False

    for w in range(int(week) - 1, 0, -1):
        if not missing:
            break
        pf = os.path.join(ratings_dir, f"nfl_power_ratings_blended_week_{w}_{year}.csv")
        if not os.path.exists(pf):
            continue
        try:
            pdf = pd.read_csv(pf)
        except Exception:
            continue
        if "MP_Rating" not in pdf.columns or "Team" not in pdf.columns:
            continue
        prior = dict(zip(pdf["Team"].astype(str),
                         pd.to_numeric(pdf["MP_Rating"], errors="coerce")))
        still = []
        for team in missing:
            val = prior.get(team)
            if val is not None and pd.notna(val):
                df.loc[df["Team"].astype(str) == team, "MP_Rating"] = val
                carried.add(team)
                blank_backfilled = True
            else:
                still.append(team)
        missing = still

    # Flag carried rows and, if we filled any BLANKS here, recompute the MP rank
    # from the now-complete ratings so 'Rank' isn't left blank / inconsistent.
    # (When daily_1 already carried the slate, its Rank is already consistent.)
    df["MP Carried"] = df["Team"].astype(str).isin(carried) if "Team" in df.columns else False
    if blank_backfilled and "Rank" in df.columns:
        df["Rank"] = (df["MP_Rating"].rank(ascending=False, method="min")
                      .astype("Int64"))
    return df, carried


@app.get("/api/rankings")
def get_rankings(year: int = Query(None), week: int = Query(None)):
    try:
        data = load_current_data(DATA_DIR)
        current_year = data["target_year"]
        target = year if year else current_year
        upcoming_week = data["upcoming_week"] if target == current_year else None

        ratings_dir = os.path.join(DATA_DIR, "nfl-power-ratings")

        def extract_week(p):
            try:
                return int(os.path.basename(p).split("_week_")[1].split(f"_{target}")[0])
            except Exception:
                return 0

        # If a specific week is requested, load that week's file directly
        if week is not None:
            current_file = os.path.join(
                ratings_dir,
                f"nfl_power_ratings_blended_week_{week}_{target}.csv"
            )
            if not os.path.exists(current_file):
                raise FileNotFoundError(f"No rankings file for {target} week {week}")
            upcoming_week = week
        elif target != current_year:
            files = glob.glob(os.path.join(
                ratings_dir, f"nfl_power_ratings_blended_week_*_{target}.csv"))
            if not files:
                raise FileNotFoundError(f"No rankings file found for {target}")
            current_file = max(files, key=extract_week)
            upcoming_week = extract_week(current_file)
        else:
            current_file = os.path.join(
                ratings_dir,
                f"nfl_power_ratings_blended_week_{upcoming_week}_{target}.csv"
            )
            if not os.path.exists(current_file):
                files = glob.glob(os.path.join(
                    ratings_dir, f"nfl_power_ratings_blended_week_*_{target}.csv"))
                if not files:
                    raise FileNotFoundError(f"No rankings file found for {target}")
                current_file = max(files, key=extract_week)
                upcoming_week = extract_week(current_file)

        df = pd.read_csv(current_file)
        # Carry forward last week's Massey-Peabody ratings for any team whose MP
        # hasn't published yet, so the tab isn't left blank mid-week.
        df, mp_carried_teams = _backfill_mp_ratings(df, ratings_dir, upcoming_week, target)
        df = df.rename(columns={"Power Rating": "GSF Power Rating"})
        if "GSF Power Rating" in df.columns:
            df["GSF Rank"] = df["GSF Power Rating"].rank(ascending=False, method="min").astype("Int64")
        df = clean_df(df)

        preseason_file = os.path.join(ratings_dir, f"nfl_power_ratings_blended_week_1_{target}.csv")
        preseason_data = {}
        if os.path.exists(preseason_file) and current_file != preseason_file:
            pre_df = pd.read_csv(preseason_file)
            pre_df = pre_df.rename(columns={"Power Rating": "GSF Power Rating"})
            for _, row in pre_df.iterrows():
                team = str(row.get("Team", ""))
                preseason_data[team] = {
                    "Preseason GSF Power Rating": row.get("GSF Power Rating"),
                    "Preseason MP Rating": row.get("MP_Rating"),
                    "Preseason Rank": row.get("Rank"),
                }

        records = []
        for _, row in df.iterrows():
            rec = row.to_dict()
            team = str(rec.get("Team", ""))
            rec.update(preseason_data.get(team, {
                "Preseason GSF Power Rating": None,
                "Preseason MP Rating": None,
                "Preseason Rank": None,
            }))
            records.append(rec)

        return JSONResponse(content=sanitize({
            "upcoming_week": upcoming_week,
            "target_year": target,
            "has_preseason": bool(preseason_data),
            "is_historical": target != current_year,
            "mp_carried": bool(mp_carried_teams),
            "mp_carried_teams": sorted(mp_carried_teams),
            "rankings": records,
        }))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/recommended-bets")
def get_recommended_bets(year: int = Query(None)):
    try:
        data = load_current_data(DATA_DIR)
        current_year = data["target_year"]
        is_historical = year and year != current_year

        if is_historical:
            df, latest_week, _ = load_historical_data(DATA_DIR, year)
            upcoming_week = latest_week
        else:
            df = data["sim_df"]
            upcoming_week = data["upcoming_week"]
            year = current_year
            # load_current_data now serves the whole-season Live Schedule, but
            # this tab should only show the UPCOMING + future weeks. We key the
            # cutoff off the NFL week rather than the Circa-shifted Week_x so a
            # holiday week shows WHOLE: e.g. during Christmas the 4 Circa
            # "Christmas" games (Week_x=17) and the other 12 Week-16 games
            # (Week_x=18) share NFL Week 16 and appear together, instead of the
            # tab being pinned to just the 4-game Circa bucket. Completed weeks
            # belong in the Bet History tab, not here.
            if "NFL Week" in df.columns and "Week_x" in df.columns:
                _cur = df[pd.to_numeric(df["Week_x"], errors="coerce") == upcoming_week]
                _upcoming_nfl_week = (
                    pd.to_numeric(_cur["NFL Week"], errors="coerce").min()
                    if not _cur.empty else None
                )
                if _upcoming_nfl_week is not None and not pd.isna(_upcoming_nfl_week):
                    df = df[pd.to_numeric(df["NFL Week"], errors="coerce")
                            >= _upcoming_nfl_week].copy()
                else:
                    df = df[pd.to_numeric(df["Week_x"], errors="coerce") >= upcoming_week].copy()
            elif "Week_x" in df.columns:
                df = df[pd.to_numeric(df["Week_x"], errors="coerce") >= upcoming_week].copy()

        df = df.replace([np.inf, -np.inf], np.nan)

        # Human-facing label for the upcoming week. Because this tab now groups by
        # NFL week (so a holiday week shows whole), label it with the NFL week the
        # cutoff is anchored to — e.g. "Week 16" rather than the Circa "Christmas"
        # bucket. Falls back to the Circa Week value if NFL Week isn't present.
        upcoming_circa_week = None
        if "NFL Week" in df.columns:
            _nw = pd.to_numeric(df["NFL Week"], errors="coerce").min()
            if not pd.isna(_nw):
                upcoming_circa_week = str(int(_nw))
        if upcoming_circa_week is None and "Week_x" in df.columns and "Circa Week" in df.columns:
            _m = df[pd.to_numeric(df["Week_x"], errors="coerce") == upcoming_week]
            if not _m.empty and pd.notna(_m.iloc[0]["Circa Week"]):
                upcoming_circa_week = str(_m.iloc[0]["Circa Week"])

        # Tier function unchanged
        def tier(bet_type, edge_val):
            e = float(edge_val) if edge_val is not None and not pd.isna(edge_val) else None
            if e is None: return None
            if bet_type == "mc_spread":
                if e >= 4.0: return "S"
                if 1.0 <= e < 2.0: return "A"
                if e >= 0 and not (2.0 <= e < 3.0): return "B"
                return None
            if bet_type == "mc_ml":
                if e >= 0.20: return "S"
                if e >= 0.15: return "S"
                if e >= 0.10: return "A"
                if e >= 0.05: return "B"
                return None
            if bet_type == "mc_total":
                if e >= 5.0: return "S"
                if e >= 3.0: return "A"
                if 1.0 <= e < 2.0: return "B"
                return None
            if bet_type == "gsf_spread":
                if 2.0 <= e < 3.0: return "A"
                return None
            if bet_type == "combined_spread":
                if e >= 0: return "A"
            return None

        bets = []
        for _, row in df.iterrows():
            game = {
                "away_team": row.get("Away Team"),
                "home_team": row.get("Home Team"),
                "week": row.get("Week_x") or row.get("Week"),
                "circa_week": row.get("Circa Week"),
                "date": str(row.get("Date_x", "")),
            }

            # Helper to add a bet with optional historical W/L data
            def make_bet(base, bet_label):
                if is_historical:
                    base["win_loss"] = row.get(f"{bet_label} Win/Loss")
                    base["pnl"]      = row.get(f"{bet_label} P/L")
                _attach_details(base)
                return base

            def _num(v):
                try:
                    f = float(v)
                    return None if f != f else round(f, 3)  # NaN-safe
                except (TypeError, ValueError):
                    return None

            def _attach_details(base):
                """Attach sportsbook line + model estimates for this bet type so
                the UI tile can show everything in one place."""
                cat = base.get("bet_type", "")
                pick = str(base.get("pick", ""))
                is_home = pick == str(row.get("Home Team"))
                side = "Home" if is_home else "Away"

                d = {}
                if cat == "Spread":
                    # Current sportsbook spread for the picked side
                    d["sportsbook_line"] = _num(row.get(f"{side} Team Sportsbook Spread"))
                    # Model spreads (picked side sign)
                    d["mp_spread"]  = _num(row.get(f"Massey-Peabody {side} Team Spread"))
                    d["gsf_spread"] = _num(row.get(f"Generic Sports Fan {side} Team Spread"))
                    d["mc_spread"]  = _num(row.get(f"Monte Carlo {side} Team Spread"))
                    d["consensus_spread"] = _num(row.get(f"Consensus {side} Team Spread"))
                    # Sim_Spread_Mean/Median are stored in the HOME team's frame,
                    # unlike the per-side model spreads above. Orient them to the
                    # picked side (negate for an away pick) so all the spread rows
                    # in the card read in the same convention.
                    _smean = _num(row.get("Sim_Spread_Mean"))
                    _smed  = _num(row.get("Sim_Spread_Median"))
                    d["sim_spread_mean"]   = _smean if (is_home or _smean is None) else -_smean
                    d["sim_spread_median"] = _smed  if (is_home or _smed  is None) else -_smed
                elif cat == "Total":
                    d["sportsbook_line"] = _num(row.get("Total Line"))
                    d["mc_total"]        = _num(row.get("Monte Carlo Total"))
                    d["sim_total_mean"]   = _num(row.get("Sim_Total_Mean"))
                    d["sim_total_median"] = _num(row.get("Sim_Total_Median"))
                    d["sim_prob_over"]    = _num(row.get("Sim_Prob_Over"))
                elif cat == "Moneyline":
                    d["sportsbook_line"] = _num(row.get(f"{side} Team Sportsbook Moneyline"))
                    # Implied probabilities from every model
                    d["implied_sportsbook"] = _num(row.get(f"{side} Team Sportsbook Implied Odds to Win"))
                    d["implied_mp"]  = _num(row.get(f"{side} Team Massey-Peabody Implied Odds to Win"))
                    d["implied_gsf"] = _num(row.get(f"{side} Team Generic Sports Fan Implied Odds to Win"))
                    d["implied_consensus"] = _num(row.get(f"Consensus {side} Win Pct"))
                    d["implied_market"] = _num(row.get(f"Market {side} Team Implied Odds"))
                base["details"] = d

            # MC Spread
            mc_spread_bet  = row.get("Monte Carlo Spread Bet")
            mc_spread_edge = row.get("Monte Carlo Spread Edge")
            if mc_spread_bet and not pd.isna(mc_spread_bet) and str(mc_spread_bet).strip():
                t = tier("mc_spread", mc_spread_edge)
                if t:
                    bets.append(make_bet({
                        **game,
                        "bet_type": "Spread", "model": "Monte Carlo",
                        "pick": str(mc_spread_bet),
                        "edge": round(float(mc_spread_edge), 2) if not pd.isna(mc_spread_edge) else None,
                        "tier": t,
                        "unit_wager":  row.get("MC Spread Unit Wager"),
                        "unit_to_win": row.get("MC Spread Unit to Win"),
                        "kelly_wager": row.get("MC Spread Kelly Wager"),
                        "kelly_to_win":row.get("MC Spread Kelly To Win"),
                    }, "Sim Spread"))

            # MC Moneyline
            mc_ml_bet  = row.get("Monte Carlo Moneyline Bet")
            mc_ml_edge = row.get("Monte Carlo Moneyline Edge")
            if mc_ml_bet and not pd.isna(mc_ml_bet) and str(mc_ml_bet).strip():
                t = tier("mc_ml", mc_ml_edge)
                if t:
                    bets.append(make_bet({
                        **game,
                        "bet_type": "Moneyline", "model": "Monte Carlo",
                        "pick": str(mc_ml_bet),
                        "edge": round(float(mc_ml_edge) * 100, 1) if not pd.isna(mc_ml_edge) else None,
                        "edge_unit": "%", "tier": t,
                        "unit_wager":  row.get("MC ML Unit Wager"),
                        "unit_to_win": row.get("MC ML Unit to Win"),
                        "kelly_wager": row.get("MC ML Kelly Wager"),
                        "kelly_to_win":row.get("MC ML Kelly To Win"),
                    }, "Sim Moneyline"))

            # MC Total
            mc_total_bet  = row.get("Monte Carlo Total Bet")
            mc_total_edge = row.get("Monte Carlo Total Edge")
            if mc_total_bet and not pd.isna(mc_total_bet) and str(mc_total_bet).strip():
                t = tier("mc_total", mc_total_edge)
                if t:
                    bets.append(make_bet({
                        **game,
                        "bet_type": "Total", "model": "Monte Carlo",
                        "pick": str(mc_total_bet),
                        "edge": round(float(mc_total_edge), 2) if not pd.isna(mc_total_edge) else None,
                        "tier": t,
                        "unit_wager":  row.get("MC Total Unit Wager"),
                        "unit_to_win": row.get("MC Total Unit to Win"),
                        "kelly_wager": row.get("MC Total Kelly Wager"),
                        "kelly_to_win":row.get("MC Total Kelly To Win"),
                        "direction":   row.get("MC Bet Direction"),
                    }, "Sim Total"))

            # GSF Spread
            gsf_spread_bet  = row.get("GSF Spread Bet")
            gsf_spread_edge = row.get("GSF Spread Edge")
            if gsf_spread_bet and not pd.isna(gsf_spread_bet) and str(gsf_spread_bet).strip():
                t = tier("gsf_spread", gsf_spread_edge)
                if t:
                    bets.append(make_bet({
                        **game,
                        "bet_type": "Spread", "model": "GSF",
                        "pick": str(gsf_spread_bet),
                        "edge": round(float(gsf_spread_edge), 2) if not pd.isna(gsf_spread_edge) else None,
                        "tier": t,
                    }, "GSF Spread"))

            # Model-agreement combos — each fires when every listed model picks
            # the SAME spread side. Pick = the agreed team; edge = the average of
            # the participating models' spread edges (NOT the blended Consensus
            # column). Historical W/L reads one agreeing model's result (they
            # match on agreement). MP-involving combos are 2026+ only, since MP
            # wasn't reliably tracked before then.
            mp_spread_bet  = row.get("Massey-Peabody Spread Bet")
            mp_spread_edge = row.get("Massey-Peabody Spread Edge")

            def _combo_spread(parts, model_label, note, result_label, mp_involved):
                # parts: list of (bet_value, edge_value) for each model in the combo
                picks = [str(b).strip() if b is not None else "" for b, _ in parts]
                if any((not p) or p in ("No Bet", "nan") for p in picks):
                    return
                if len(set(picks)) != 1:
                    return
                if mp_involved and (year is None or int(year) < 2026):
                    return
                edges = [float(e) for _, e in parts if e is not None and not pd.isna(e)]
                if not edges:
                    return
                cedge = sum(edges) / len(edges)
                tt = tier("combined_spread", cedge)
                if not tt:
                    return
                bets.append(make_bet({
                    **game,
                    "bet_type": "Spread", "model": model_label,
                    "pick": picks[0],
                    "edge": round(cedge, 2),
                    "tier": tt, "note": note,
                }, result_label))

            _combo_spread([(mc_spread_bet, mc_spread_edge), (gsf_spread_bet, gsf_spread_edge)],
                          "Combined (MC+GSF)", "MC and GSF agree", "Sim Spread", False)
            _combo_spread([(mc_spread_bet, mc_spread_edge), (mp_spread_bet, mp_spread_edge),
                           (gsf_spread_bet, gsf_spread_edge)],
                          "Combined (MC+MP+GSF)", "MC, MP and GSF agree", "Sim Spread", True)
            _combo_spread([(mc_spread_bet, mc_spread_edge), (mp_spread_bet, mp_spread_edge)],
                          "Combined (MC+MP)", "MC and MP agree", "Sim Spread", True)
            _combo_spread([(mp_spread_bet, mp_spread_edge), (gsf_spread_bet, gsf_spread_edge)],
                          "Combined (MP+GSF)", "MP and GSF agree", "GSF Spread", True)

        tier_order = {"S": 0, "A": 1, "B": 2}
        bets.sort(key=lambda b: (tier_order.get(b["tier"], 9), -(b["edge"] or 0)))

        # Season summary P/L when historical
        season_summary = None
        if is_historical:
            bet_labels = [
                ("GSF Spread", "GSF Spread"),
                ("MP Spread", "MP Spread"),
                ("Sim Spread", "Sim Spread"),
                ("Sim Spread Kelly", "Sim Spread (Kelly)"),
                ("Sim Moneyline", "Sim Moneyline"),
                ("Sim Moneyline Kelly", "Sim Moneyline (Kelly)"),
                ("GSF Moneyline", "GSF Moneyline"),
                ("MP Moneyline", "MP Moneyline"),
                ("Consensus Spread", "Consensus Spread"),
                ("Consensus Moneyline", "Consensus Moneyline"),
                ("Sim Total", "Sim Total"),
                ("Sim Total Kelly", "Sim Total (Kelly)"),
            ]
            season_summary = {}
            for key, col_label in bet_labels:
                wl_col  = f"{col_label} Win/Loss"
                pnl_col = f"{col_label} P/L"
                if wl_col in df.columns:
                    season_summary[key] = {
                        "wins":    int((df[wl_col] == "Win").sum()),
                        "losses":  int((df[wl_col] == "Loss").sum()),
                        "pushes":  int((df[wl_col] == "Push").sum()),
                        "no_bets": int((df[wl_col] == "No Bet").sum()),
                        "total_pl": round(float(df[pnl_col].sum()), 2) if pnl_col in df.columns else 0,
                    }

        return JSONResponse(content=sanitize({
            "upcoming_week": upcoming_week,
            "upcoming_circa_week": upcoming_circa_week,
            "target_year": year,
            "is_historical": is_historical,
            "bets": bets,
            "season_summary": season_summary,
            "counts": {
                "S": sum(1 for b in bets if b["tier"] == "S"),
                "A": sum(1 for b in bets if b["tier"] == "A"),
                "B": sum(1 for b in bets if b["tier"] == "B"),
            }
        }))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


import uuid
from datetime import datetime as dt

BETS_FILE = os.path.join(DATA_DIR, "bets.json")

def load_bets() -> dict:
    if not os.path.exists(BETS_FILE):
        return {}
    with open(BETS_FILE, "r") as f:
        return json.load(f)

def save_bets(bets: dict):
    with open(BETS_FILE, "w") as f:
        json.dump(bets, f, indent=2)

# NOTE: these static /api/bets/... routes MUST be declared before the
# /api/bets/{username} route below. FastAPI matches in definition order, so if
# {username} comes first it swallows "week-range" / "edge-performance" as a
# username and returns {"bets": []} instead of the analysis.
@app.get("/api/bets/week-range")
def get_bet_week_range():
    """Serve the precomputed week-range bet analysis written by
    weekly_10_bet_week_range_analysis.py. Read-only: this is NOT computed on the
    fly. Returns 404 with guidance if the weekly script hasn't produced it yet."""
    path = os.path.join(DATA_DIR, "entry-analytics", "bet_week_range_analysis.json")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail="Week-range analysis not generated yet. Run "
                   "weekly_10_bet_week_range_analysis.py (Weekly 10 workflow).")
    try:
        with open(path) as f:
            payload = json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500,
                            detail=f"Could not read week-range analysis: {e}")
    return JSONResponse(content=sanitize(payload))


@app.get("/api/bets/edge-performance")
def get_bet_edge_performance():
    """Serve the precomputed edge-bucket + model-agreement bet analysis written
    by weekly_11_bet_edge_performance.py. Read-only, NOT computed on page load."""
    path = os.path.join(DATA_DIR, "entry-analytics", "bet_edge_performance.json")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail="Edge-performance analysis not generated yet. Run "
                   "weekly_11_bet_edge_performance.py (Weekly 11 workflow).")
    try:
        with open(path) as f:
            payload = json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500,
                            detail=f"Could not read edge-performance analysis: {e}")
    return JSONResponse(content=sanitize(payload))


@app.get("/api/bets/{username}")
def get_bets(username: str):
    try:
        all_bets = load_bets()
        user_bets = all_bets.get(username, [])
        return JSONResponse(content=sanitize({"bets": user_bets}))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/bets/{username}")
def add_bet(username: str, bet: dict):
    try:
        all_bets = load_bets()
        if username not in all_bets:
            all_bets[username] = []
        new_bet = {
            **bet,
            "id": str(uuid.uuid4()),
            "created_at": dt.utcnow().isoformat(),
            "result": bet.get("result", "pending"),
        }
        all_bets[username].append(new_bet)
        save_bets(all_bets)
        return JSONResponse(content=sanitize({"bet": new_bet}))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.put("/api/bets/{username}/{bet_id}")
def update_bet(username: str, bet_id: str, updates: dict):
    try:
        all_bets = load_bets()
        user_bets = all_bets.get(username, [])
        for i, b in enumerate(user_bets):
            if b["id"] == bet_id:
                user_bets[i] = {**b, **updates}
                all_bets[username] = user_bets
                save_bets(all_bets)
                return JSONResponse(content=sanitize({"bet": user_bets[i]}))
        raise HTTPException(status_code=404, detail="Bet not found")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/bets/{username}/{bet_id}")
def delete_bet(username: str, bet_id: str):
    try:
        all_bets = load_bets()
        user_bets = all_bets.get(username, [])
        all_bets[username] = [b for b in user_bets if b["id"] != bet_id]
        save_bets(all_bets)
        return {"deleted": bet_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/contest/charts")
def get_contest_charts(year: int = Query(None), through_week: int = Query(None),
                       contest: str = Query("circa")):
    """
    Returns:
      availability: [{team, available}] — alive entries that still have each
                    team unused (as of through_week, or the latest week).
      pick_by_week: [{week, KC, BUF, ...}] — actual field pick% per team per
                    completed week.
    """
    try:
        if year is None:
            year = load_current_data(DATA_DIR)["target_year"]

        df = _load_contest_picks_df(contest, year)
        df["Total_Wins"] = pd.to_numeric(
            df["Total_Wins"], errors="coerce").fillna(0).astype(int)
        week_cols = sorted(
            [c for c in df.columns if c.startswith("Week_")],
            key=lambda c: int(c.replace("Week_", "")))
        max_week = len(week_cols)
        cutoff = through_week or max_week

        # Normalize an abbreviation
        VARIANT = {"JAC": "JAX", "LAR": "LA", "GNB": "GB", "KAN": "KC",
                   "NOR": "NO", "SFO": "SF", "TAM": "TB", "LVR": "LV", "WSH": "WAS"}
        def norm(t):
            t = str(t or "").strip().upper()
            return VARIANT.get(t, t)

        ALL = ["ARI","ATL","BAL","BUF","CAR","CHI","CIN","CLE","DAL","DEN","DET",
               "GB","HOU","IND","JAX","KC","LA","LAC","LV","MIA","MIN","NE","NO",
               "NYG","NYJ","PHI","PIT","SEA","SF","TB","TEN","WAS"]

        # ── Availability: alive entries that haven't used each team ──
        alive = df[df["Total_Wins"] >= cutoff - 1] if cutoff else df
        used_counts = {t: 0 for t in ALL}
        n_alive = 0
        for _, row in alive.iterrows():
            n_alive += 1
            for c in week_cols:
                w = int(c.replace("Week_", ""))
                if w >= cutoff:
                    continue
                for p in str(row.get(c) or "").replace("/", ";").replace(",", ";").split(";"):
                    t = norm(p)
                    if t in used_counts:
                        used_counts[t] += 1
        availability = [{"team": t, "available": n_alive - used_counts[t]}
                        for t in ALL]

        # ── Pick% by week: share of that week's pickers on each team ──
        pick_by_week = []
        for c in week_cols:
            w = int(c.replace("Week_", ""))
            if w > cutoff:
                continue
            counts, total = {}, 0
            for _, row in df.iterrows():
                for p in str(row.get(c) or "").replace("/", ";").replace(",", ";").split(";"):
                    t = norm(p)
                    if t in used_counts and t != "":
                        counts[t] = counts.get(t, 0) + 1
                        total += 1
            if total == 0:
                continue
            row_out = {"week": w}
            for t, ct in counts.items():
                row_out[t] = round(ct / total, 4)
            pick_by_week.append(row_out)

        return JSONResponse(content=sanitize({
            "year": year,
            "through_week": cutoff,
            "max_week": max_week,
            "alive_entries": n_alive,
            "availability": availability,
            "pick_by_week": pick_by_week,
        }))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ── Pick-source toggle for the Optimizer / EV Calc ──────────────────────────
# The sim file already holds BOTH the blended model pick% ("Home/Away Pick %")
# and, for completed weeks, the actual pick% can be read from the picks file
# via the historical pipeline. This endpoint lets the frontend request either.
#
# Add `pick_source` to the optimize request handling: when "actual", swap the
# sim file's Home/Away Pick % columns for the ACTUAL pick% (from the season
# final-data file's "Home/Away Actual Pick %" columns) before optimizing.

# Map an API / splash_config contest key to the per-contest projection's
# column prefix + EV tag that daily_2 / daily_3 write. Note the World
# Championship's key differs between the two configs (splash_config calls it
# 'survivor_world_championship'; contest_config's projection prefix is
# 'World Championship'). Any Splash sub-contest NOT in this map (4-for-4,
# High Roller, …) has no dedicated projection and falls back to the shared
# Splash pick%/EV columns.
_SPLASH_PROJECTION_COLS = {
    "big_splash": ("Big Splash", "BigSplash"),
    "survivor_world_championship": ("World Championship", "WorldChampionship"),
}


def _apply_splash_pick_and_availability(sim_df, contest_key):
    """
    Point the optimizer's pick% and EV columns at this Splash contest's
    precomputed values (no live recomputation; mirrors _apply_pick_source).

    Big Splash and the Survivor World Championship each have their OWN
    projected pick% and EV columns — daily_2 projects each contest's crowd and
    daily_3 writes {Tag}_{prefix}_Home/Away_EV. Prefer those. Any other Splash
    sub-contest, or a week where a per-contest column is missing, falls back to
    the shared Splash pick%/EV (the public-feed proxy) exactly as before.
    """
    sim_df = sim_df.copy()

    proj_prefix, ev_tag = _SPLASH_PROJECTION_COLS.get(contest_key, (None, None))

    # 1. Pick % → per-contest projected pick% if present, else shared Splash.
    home_proj = f"Predicted {proj_prefix} Home Pick %" if proj_prefix else None
    away_proj = f"Predicted {proj_prefix} Away Pick %" if proj_prefix else None
    if home_proj and home_proj in sim_df.columns:
        sim_df["Home Pick %"] = sim_df[home_proj].fillna(
            sim_df.get("Home Splash Pick %", sim_df.get("Home Pick %")))
    elif "Home Splash Pick %" in sim_df.columns:
        sim_df["Home Pick %"] = sim_df["Home Splash Pick %"].fillna(sim_df.get("Home Pick %"))
    if away_proj and away_proj in sim_df.columns:
        sim_df["Away Pick %"] = sim_df[away_proj].fillna(
            sim_df.get("Away Splash Pick %", sim_df.get("Away Pick %")))
    elif "Away Splash Pick %" in sim_df.columns:
        sim_df["Away Pick %"] = sim_df["Away Splash Pick %"].fillna(sim_df.get("Away Pick %"))

    # 2. EV columns → per-contest EV if present, else shared Splash EV.
    for prefix in ("consensus", "sportsbook", "mp", "gsf", "sim"):
        for side in ("Home", "Away"):
            base = f"{prefix}_{side}_EV"
            per_contest = f"{ev_tag}_{prefix}_{side}_EV" if ev_tag else None
            shared = f"Splash_{prefix}_{side}_EV"
            if per_contest and per_contest in sim_df.columns and base in sim_df.columns:
                sim_df[base] = sim_df[per_contest].fillna(
                    sim_df[shared] if shared in sim_df.columns else sim_df[base])
            elif shared in sim_df.columns and base in sim_df.columns:
                sim_df[base] = sim_df[shared].fillna(sim_df[base])
    return sim_df


def _apply_pick_source(sim_df, year, pick_source, contest=None):
    """
    pick_source: "model" (default) uses the blended model pick% already in the
    sim file; "actual" overwrites it with the realized pick% from the season
    final-data file (only meaningful for completed weeks — future weeks have no
    actual, so they fall back to the model value).

    contest: when given, prefer that contest's 'Actual {tag} Home/Away Pick %'
    flavor columns; falls back to the legacy generic 'Home/Away Actual Pick %'.
    """
    if pick_source != "actual":
        return sim_df

    import glob as _glob
    fd = _glob.glob(os.path.join(
        DATA_DIR, f"nfl-power-ratings/final_data/{year}_final_data/"
        f"Season_{year}_Through_Week_*_Final_Data.csv"))
    if not fd:
        return sim_df  # no actuals available; keep model values

    def wk(p):
        try:
            return int(os.path.basename(p).split("_Week_")[1].split("_Final")[0])
        except (IndexError, ValueError):
            return 0
    actual_df = pd.read_csv(max(fd, key=wk))

    # Match on team + week; overwrite pick% where an actual exists.
    wcol = "Week_x" if "Week_x" in sim_df.columns else "Week"
    # Prefer the selected contest's Actual flavor columns; fall back to the
    # legacy generic 'Home/Away Actual Pick %'. (splash_config's world-champ key
    # differs from contest_config's, so normalize it before the lookup.)
    from contest_config import flavor_cols as _flavor_cols
    _CC_KEY = {"survivor_world_championship": "world_championship"}
    _ah_col = _aa_col = None
    if contest:
        try:
            _ch, _ca = _flavor_cols("Actual", _CC_KEY.get(
                str(contest).strip().lower(), contest))
            if _ch in actual_df.columns and _ca in actual_df.columns:
                _ah_col, _aa_col = _ch, _ca
        except Exception:
            pass
    if _ah_col is None:
        if "Home Actual Pick %" not in actual_df.columns:
            return sim_df
        _ah_col, _aa_col = "Home Actual Pick %", "Away Actual Pick %"

    # Actual EV column names as written by the backfill / weekly_1
    actual_home_ev = next((c for c in ("Actual Home Team EV", "Home Actual EV")
                           if c in actual_df.columns), None)
    actual_away_ev = next((c for c in ("Actual Away Team EV", "Away Actual EV")
                           if c in actual_df.columns), None)

    key = {}
    awcol = "Week_x" if "Week_x" in actual_df.columns else "Week"
    for _, r in actual_df.iterrows():
        try:
            k = (int(r[awcol]), r["Home Team"], r["Away Team"])
        except (KeyError, ValueError, TypeError):
            continue
        key[k] = {
            "hp": r.get(_ah_col),
            "ap": r.get(_aa_col),
            "hev": r.get(actual_home_ev) if actual_home_ev else None,
            "aev": r.get(actual_away_ev) if actual_away_ev else None,
        }

    # The optimizer selects one of these EV columns by objective. In "actual"
    # mode we overwrite ALL of them with the actual EV, so whichever objective
    # the user picks, it optimizes on what actually happened — not just the
    # pick% (which the optimizer never reads directly for the objective).
    HOME_EV_COLS = ["consensus_Home_EV", "sportsbook_Home_EV", "mp_Home_EV",
                    "gsf_Home_EV", "sim_Home_EV"]
    AWAY_EV_COLS = ["consensus_Away_EV", "sportsbook_Away_EV", "mp_Away_EV",
                    "gsf_Away_EV", "sim_Away_EV"]

    sim_df = sim_df.copy()
    for idx, r in sim_df.iterrows():
        try:
            k = (int(r[wcol]), r["Home Team"], r["Away Team"])
        except (KeyError, ValueError, TypeError):
            continue
        if k not in key:
            continue
        v = key[k]
        if pd.notna(v["hp"]): sim_df.at[idx, "Home Pick %"] = v["hp"]
        if pd.notna(v["ap"]): sim_df.at[idx, "Away Pick %"] = v["ap"]
        if v["hev"] is not None and pd.notna(v["hev"]):
            for c in HOME_EV_COLS:
                if c in sim_df.columns:
                    sim_df.at[idx, c] = v["hev"]
        if v["aev"] is not None and pd.notna(v["aev"]):
            for c in AWAY_EV_COLS:
                if c in sim_df.columns:
                    sim_df.at[idx, c] = v["aev"]
    return sim_df


def _load_contest_picks_df(contest, year):
    """Picks dataframe for a contest, guaranteed to have a Total_Wins column.
    Circa provides it natively; Splash picks (Status + weekly picks, no
    Total_Wins) get it derived -- alive entries survived every completed week,
    and an eliminated entry's last submitted pick marks the week it went out."""
    from contest_config import CONTESTS as _CC
    cc = _CC.get(contest) or _CC["circa"]
    path = os.path.join(DATA_DIR, cc["picks_pattern"].format(year=year))
    if not os.path.exists(path):
        raise FileNotFoundError(f"No pick history for {contest} {year}")
    df = pd.read_csv(path)
    if "Total_Wins" not in df.columns:
        import re as _re
        wk_cols = [c for c in df.columns if _re.fullmatch(r"Week_\d+", c)]
        try:
            completed = max(0, int(load_current_data(DATA_DIR)["upcoming_week"]) - 1)
        except Exception:
            completed = len(wk_cols)
        def _last_pick_week(row):
            last = 0
            for c in wk_cols:
                v = row.get(c)
                if pd.notna(v) and str(v).strip():
                    last = int(c.split("_")[1])
            return last
        if "Status" in df.columns:
            alive = df["Status"].astype(str).str.strip().str.lower().ne("eliminated")
        else:
            alive = pd.Series(True, index=df.index)
        lpw = df.apply(_last_pick_week, axis=1)
        df["Total_Wins"] = [completed if a else max(0, int(w) - 1)
                            for a, w in zip(alive, lpw)]
    return df


@app.get("/api/contest/{year}")
def get_contest_data(year: int, contest: str = Query("circa")):
    try:
        picks_df = _load_contest_picks_df(contest, year)

        # Load current sim data for team strength values
        try:
            sim_data = load_current_data(DATA_DIR)
            sim_df = sim_data["sim_df"]
            upcoming_week = sim_data["upcoming_week"]

            # Build team strength lookup from sim data
            # Key: team abbreviation → {win_pct, ev, pick_pct}
            team_strength = {}
            for _, row in sim_df[sim_df["Week_x"] >= upcoming_week].iterrows():
                for side in [("Away Team", "Consensus Away Win Pct", "consensus_Away_EV", "Away Pick %"),
                             ("Home Team", "Consensus Home Win Pct", "consensus_Home_EV", "Home Pick %")]:
                    team_col, win_col, ev_col, pick_col = side
                    team = str(row.get(team_col, ""))
                    if not team:
                        continue
                    win = float(row.get(win_col, 0) or 0)
                    ev = float(row.get(ev_col, 0) or 0)
                    pick = float(row.get(pick_col, 0) or 0)
                    week = int(row.get("Week_x", 0))
                    if team not in team_strength:
                        team_strength[team] = []
                    team_strength[team].append({
                        "week": week,
                        "win_pct": win,
                        "ev": ev,
                        "pick_pct": pick,
                    })
        except Exception:
            sim_df = None
            upcoming_week = 1
            team_strength = {}

        # All 32 NFL teams
        ALL_TEAMS = {
            "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE",
            "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
            "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG",
            "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS",
        }
        # Handle common abbreviation variants
        ABBR_MAP = {"JAC": "JAX", "LAR": "LA", "GNB": "GB", "KAN": "KC",
                    "NOR": "NO", "SFO": "SF", "TAM": "TB", "LVR": "LV"}

        def normalize(team):
            t = str(team).strip().upper()
            return ABBR_MAP.get(t, t)

        week_cols = [c for c in picks_df.columns if c.startswith("Week_")]
        num_weeks = len(week_cols)
        total_entries = len(picks_df)

        import re
        def get_contestant(name):
            m = re.match(r'^(.+)-(\d+)$', str(name).strip())
            return m.group(1).strip() if m else str(name).strip()

        picks_df["Contestant"] = picks_df["EntryName"].apply(get_contestant)
        picks_df["Total_Wins"] = pd.to_numeric(picks_df["Total_Wins"], errors="coerce").fillna(0).astype(int)

        # ── Survival curve — cap at num_weeks, no week 21 ──
        survival_curve = []
        for week in range(0, num_weeks + 1):  # 0 = before season, 1 through num_weeks
            surviving = int((picks_df["Total_Wins"] >= week).sum())
            eliminated = int((picks_df["Total_Wins"] == week - 1).sum()) if week > 0 else 0
            survival_curve.append({
                "week": week,
                "surviving": surviving,
                "pct_remaining": round(surviving / total_entries * 100, 2),
                "eliminated": eliminated,
                "pct_eliminated": round(eliminated / total_entries * 100, 2),
            })
        # Remove week 0 from display but keep for reference — only send weeks 1+
        survival_curve = [c for c in survival_curve if c["week"] >= 1]

        # ── Weekly pick popularity ──
        from collections import Counter
        weekly_picks = {}
        for col in week_cols:
            week_num = int(col.replace("Week_", ""))
            
            # Only include entries that survived TO this week (were alive to make a pick)
            alive_this_week = picks_df[picks_df["Total_Wins"] >= week_num]
            picks_this_week = alive_this_week[col].dropna()
            picks_this_week = picks_this_week[picks_this_week.str.strip() != ""]
            
            from collections import Counter
            counts = Counter(
                normalize(p)
                for cell in picks_this_week.tolist()
                for p in str(cell).replace("/", ";").replace(",", ";").split(";")
                if p.strip()
            )
            # Total is entries alive that week — not just those who picked
            total_alive = len(alive_this_week)
            
            weekly_picks[week_num] = [
                {
                    "team": t,
                    "count": c,
                    "pct": round(c / total_alive * 100, 2) if total_alive > 0 else 0,
                    "total_alive": total_alive,
                }
                for t, c in counts.most_common(10)
                if t and t != ""  # exclude empty strings
            ]

        # ── Per-entry analysis with remaining teams ──
        def score_remaining_teams(used_teams):
            """
            Given a set of already-used team abbreviations, compute:
            - remaining_teams: list of teams not yet used
            - best_ev_path: sum of top-N future EVs from remaining teams
            - best_win_path: sum of top-N future win_pcts from remaining teams
            - pool_strength: average win_pct of remaining teams across future weeks
            """
            remaining = ALL_TEAMS - used_teams
            future_weeks_remaining = max(0, num_weeks - upcoming_week + 1)

            best_ev = 0.0
            best_win = 0.0
            pool_wins = []

            for team in remaining:
                team_data = team_strength.get(team, [])
                for week_data in team_data:
                    if week_data["week"] >= upcoming_week:
                        best_ev += week_data["ev"]
                        pool_wins.append(week_data["win_pct"])

            # Best EV = if this entry could optimally pick from remaining teams
            # Sort remaining teams by EV for each future week and pick the best
            future_ev_by_week = {}
            future_win_by_week = {}
            for team in remaining:
                for wd in team_strength.get(team, []):
                    w = wd["week"]
                    if w >= upcoming_week:
                        if w not in future_ev_by_week or wd["ev"] > future_ev_by_week[w]["ev"]:
                            future_ev_by_week[w] = {"team": team, "ev": wd["ev"]}
                        if w not in future_win_by_week or wd["win_pct"] > future_win_by_week[w]["win_pct"]:
                            future_win_by_week[w] = {"team": team, "win_pct": wd["win_pct"]}

            # Greedy optimal path — pick best available team each week
            # (teams can't repeat, so we track used teams within the path)
            ev_path_teams = set()
            win_path_teams = set()
            optimal_ev = 0.0
            optimal_win = 0.0

            for w in sorted(future_ev_by_week.keys()):
                # Find best remaining team for EV this week
                candidates = [
                    (t, d) for t, d in [
                        (td["team"], td)
                        for w2, td in future_ev_by_week.items()
                        if w2 == w
                    ]
                    if t not in ev_path_teams
                ]
                # Re-scan all remaining teams for this week
                week_options = [
                    (team, wd["ev"])
                    for team in (remaining - ev_path_teams)
                    for wd in team_strength.get(team, [])
                    if wd["week"] == w
                ]
                if week_options:
                    best_team, best_val = max(week_options, key=lambda x: x[1])
                    optimal_ev += best_val
                    ev_path_teams.add(best_team)

            for w in sorted(future_win_by_week.keys()):
                week_options = [
                    (team, wd["win_pct"])
                    for team in (remaining - win_path_teams)
                    for wd in team_strength.get(team, [])
                    if wd["week"] == w
                ]
                if week_options:
                    best_team, best_val = max(week_options, key=lambda x: x[1])
                    optimal_win += best_val
                    win_path_teams.add(best_team)

            avg_win = sum(pool_wins) / len(pool_wins) if pool_wins else 0

            return {
                "remaining_count": len(remaining),
                "remaining_teams": sorted(remaining),
                "optimal_ev_path": round(optimal_ev, 4),
                "optimal_win_path": round(optimal_win * 100 / max(1, future_weeks_remaining), 2),
                "pool_avg_win_pct": round(avg_win * 100, 2),
            }

        # Only compute for surviving entries (performance)
        entry_stats = []
        surviving_entries = picks_df[picks_df["Total_Wins"] >= upcoming_week - 1]

        for _, row in surviving_entries.iterrows():
            used = set()
            for col in week_cols:
                val = row.get(col, "")
                if val and str(val).strip():
                    for p in str(val).replace("/", ";").replace(",", ";").split(";"):
                        if p.strip():
                            used.add(normalize(p.strip()))

            scores = score_remaining_teams(used) if team_strength else {
                "remaining_count": len(ALL_TEAMS - used),
                "remaining_teams": sorted(ALL_TEAMS - used),
                "optimal_ev_path": 0,
                "optimal_win_path": 0,
                "pool_avg_win_pct": 0,
            }

            entry_stats.append({
                "entry": str(row["EntryName"]),
                "contestant": str(row["Contestant"]),
                "total_wins": int(row["Total_Wins"]),
                "teams_used": sorted(used),
                **scores,
            })

        # Sort by optimal EV path descending
        entry_stats.sort(key=lambda x: -x["optimal_ev_path"])

        # ── Contestant summary with remaining team aggregates ──
        from collections import defaultdict
        contestant_map = defaultdict(list)
        for e in entry_stats:
            contestant_map[e["contestant"]].append(e)

        contestant_stats = []
        for name, entries in contestant_map.items():
            surviving = [e for e in entries if e["total_wins"] >= upcoming_week - 1]
            all_entries = picks_df[picks_df["Contestant"] == name]
            contestant_stats.append({
                "contestant": name,
                "entries": len(all_entries),
                "surviving": len(surviving),
                "max_wins": int(all_entries["Total_Wins"].max()),
                "avg_wins": round(float(all_entries["Total_Wins"].mean()), 1),
                # Best path across all surviving entries
                "best_ev_path": round(max((e["optimal_ev_path"] for e in surviving), default=0), 4),
                "best_win_path": round(max((e["optimal_win_path"] for e in surviving), default=0), 2),
                "avg_remaining_teams": round(
                    sum(e["remaining_count"] for e in surviving) / len(surviving), 1
                ) if surviving else 0,
                "avg_pool_strength": round(
                    sum(e["pool_avg_win_pct"] for e in surviving) / len(surviving), 2
                ) if surviving else 0,
            })
        contestant_stats.sort(key=lambda x: (-x["surviving"], -x["best_ev_path"]))

        # ── Season summary ──
        biggest_elim = max(survival_curve[1:], key=lambda x: x["eliminated"])
        # ── Season summary — ALL contestants, not just survivors ──
        # Parse all contestants from full picks_df (before any filtering)
        all_contestants = picks_df["Contestant"].nunique()
        
        summary = {
            "year": year,
            "total_entries": total_entries,
            "total_contestants": all_contestants,  # ← was len(contestant_stats) which only counted survivors
            "num_weeks": num_weeks,
            "final_survivors": int((picks_df["Total_Wins"] >= num_weeks).sum()),
            "biggest_elimination_week": biggest_elim["week"] - 1,
            "biggest_elimination_pct": biggest_elim["pct_eliminated"],
            "median_survival_week": round(float(picks_df["Total_Wins"].median()), 1),
            "upcoming_week": upcoming_week,
        }


        # ── Full entry list (for the entries view) ──
        all_entries = []
        for _, row in picks_df.iterrows():
            picks_by_week = {}
            for col in week_cols:
                wk = int(col.replace("Week_", ""))
                val = str(row.get(col, "") or "").strip()
                if val:
                    picks_by_week[wk] = normalize(val)
            all_entries.append({
                "entry": str(row["EntryName"]),
                "contestant": str(row["Contestant"]),
                "total_wins": int(row["Total_Wins"]),
                "picks": picks_by_week,
            })
        
        # Add to return value
        return JSONResponse(content=sanitize({
            "summary": summary,
            "survival_curve": survival_curve,
            "weekly_picks": weekly_picks,
            "entry_stats": entry_stats[:500],
            "contestant_stats": contestant_stats[:200],
            "all_entries": all_entries,  # ← new
        }))


    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/contest/years/available")
def get_available_contest_years(contest: str = Query("circa")):
    try:
        import glob
        from contest_config import CONTESTS as _CC
        _cc = _CC.get(contest) or _CC["circa"]
        pattern = os.path.join(DATA_DIR, _cc["picks_pattern"].replace("{year}", "*"))
        files = glob.glob(pattern)
        years = []
        for f in sorted(files):
            base = os.path.basename(f)
            try:
                year = int(base.split("_")[0])
                years.append(year)
            except ValueError:
                pass
        return {"years": sorted(years, reverse=True)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/available-years")
def get_available_years():
    """Returns all years that have historical final data available, plus the current year."""
    try:
        data = load_current_data(DATA_DIR)
        current_year = data["target_year"]

        # Find all years with final data
        pattern = os.path.join(DATA_DIR, "nfl-power-ratings/final_data/*_final_data")
        dirs = glob.glob(pattern)
        historical_years = []
        for d in sorted(dirs):
            try:
                year = int(os.path.basename(d).split("_")[0])
                # Verify at least one final data file exists
                files = glob.glob(os.path.join(d, "Season_*_Final_Data.csv"))
                if files:
                    historical_years.append(year)
            except ValueError:
                pass

        all_years = sorted(set(historical_years + [current_year]), reverse=True)

        return JSONResponse(content=sanitize({
            "current_year": current_year,
            "years": [
                {
                    "year": y,
                    "is_current": y == current_year,
                    "label": f"{y} (Live)" if y == current_year else str(y),
                }
                for y in all_years
            ]
        }))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/betting-history")
def get_betting_history(year: int = Query(None)):
    """
    Aggregates betting performance from historical final data files.
    Returns per-year breakdowns by bet type and by tier, with both
    flat-unit and Kelly P/L. If year is provided, returns just that year;
    otherwise returns all available years plus a combined total.
    """
    try:
        # Determine which years to load
        pattern = os.path.join(DATA_DIR, "nfl-power-ratings/final_data/*_final_data")
        dirs = glob.glob(pattern)
        available_years = []
        for d in sorted(dirs):
            try:
                y = int(os.path.basename(d).split("_")[0])
                files = glob.glob(os.path.join(d, "Season_*_Through_Week_*_Final_Data.csv"))
                if files:
                    available_years.append(y)
            except ValueError:
                pass

        if year:
            years_to_load = [year] if year in available_years else []
        else:
            years_to_load = available_years

        if not years_to_load:
            raise FileNotFoundError("No betting history data found")

        # Bet type definitions: label -> (edge column, model, bet category)
        # Edge column used for tier classification
        bet_definitions = [
            # Spreads
            {"label": "GSF Spread",            "edge_col": "GSF Spread Edge",            "category": "Spread",    "tier_type": "gsf_spread"},
            {"label": "MP Spread",             "edge_col": "Massey-Peabody Spread Edge", "category": "Spread",    "tier_type": "generic_spread"},
            {"label": "Sim Spread",            "edge_col": "Monte Carlo Spread Edge",    "category": "Spread",    "tier_type": "mc_spread"},
            {"label": "Sim Spread (Kelly)",    "edge_col": "Monte Carlo Spread Edge",    "category": "Spread",    "tier_type": "mc_spread"},
            {"label": "Consensus Spread",      "edge_col": "Consensus Spread Edge",      "category": "Spread",    "tier_type": "generic_spread"},
            # Moneylines
            {"label": "GSF Moneyline",         "edge_col": "GSF Moneyline Edge",         "category": "Moneyline", "tier_type": "generic_ml"},
            {"label": "MP Moneyline",          "edge_col": "Massey-Peabody Moneyline Edge","category": "Moneyline","tier_type": "generic_ml"},
            {"label": "Sim Moneyline",         "edge_col": "Monte Carlo Moneyline Edge", "category": "Moneyline", "tier_type": "mc_ml"},
            {"label": "Sim Moneyline (Kelly)", "edge_col": "Monte Carlo Moneyline Edge", "category": "Moneyline", "tier_type": "mc_ml"},
            {"label": "Consensus Moneyline",   "edge_col": "Consensus Moneyline Edge",   "category": "Moneyline", "tier_type": "generic_ml"},
            # Totals
            {"label": "Sim Total",             "edge_col": "Monte Carlo Total Edge",     "category": "Total",     "tier_type": "mc_total"},
            {"label": "Sim Total (Kelly)",     "edge_col": "Monte Carlo Total Edge",     "category": "Total",     "tier_type": "mc_total"},
        ]

        def classify_tier(tier_type, edge_val):
            """Classify a bet into S/A/B using same thresholds as recommended bets."""
            if edge_val is None or pd.isna(edge_val):
                return None
            e = float(edge_val)
            if tier_type == "mc_spread":
                if e >= 4.0: return "S"
                if 1.0 <= e < 2.0: return "A"
                if e >= 0 and not (2.0 <= e < 3.0): return "B"
                return None
            if tier_type == "mc_ml":
                if e >= 0.15: return "S"
                if e >= 0.10: return "A"
                if e >= 0.05: return "B"
                return None
            if tier_type == "mc_total":
                if e >= 5.0: return "S"
                if e >= 3.0: return "A"
                if 1.0 <= e < 2.0: return "B"
                return None
            if tier_type == "gsf_spread":
                if 2.0 <= e < 3.0: return "A"
                return None
            if tier_type in ("generic_spread", "generic_ml"):
                if e >= 4.0: return "S"
                if e >= 2.0: return "A"
                if e >= 0: return "B"
                return None
            return None

        def load_year_data(y):
            ydir = os.path.join(DATA_DIR, f"nfl-power-ratings/final_data/{y}_final_data")
            files = glob.glob(os.path.join(ydir, "Season_*_Through_Week_*_Final_Data.csv"))
            if not files:
                return None
            def wk(p):
                try:
                    return int(os.path.basename(p).split("_Week_")[1].split("_Final")[0])
                except:
                    return 0
            latest = max(files, key=wk)
            return pd.read_csv(latest)

        def summarize(df):
            """Build by-bet-type and by-tier summaries for one dataframe."""
            by_bet_type = {}
            by_tier = {"S": {}, "A": {}, "B": {}}
            # Per category aggregates (Spread/Moneyline/Total)
            by_category = {}

            for bet in bet_definitions:
                label = bet["label"]
                wl_col = f"{label} Win/Loss"
                pnl_col = f"{label} P/L"
                edge_col = bet["edge_col"]

                if wl_col not in df.columns:
                    continue

                is_kelly = "(Kelly)" in label

                # Overall record for this bet type
                wins = int((df[wl_col] == "Win").sum())
                losses = int((df[wl_col] == "Loss").sum())
                pushes = int((df[wl_col] == "Push").sum())
                no_bets = int((df[wl_col] == "No Bet").sum())
                total_pl = float(df[pnl_col].sum()) if pnl_col in df.columns else 0.0
                settled = wins + losses

                by_bet_type[label] = {
                    "category": bet["category"],
                    "is_kelly": is_kelly,
                    "wins": wins,
                    "losses": losses,
                    "pushes": pushes,
                    "no_bets": no_bets,
                    "win_pct": round(wins / settled * 100, 1) if settled > 0 else None,
                    "total_pl": round(total_pl, 2),
                    # ROI on amount RISKED ($110 per bet at -110), so a full-loss
                    # season floors at -100% rather than overshooting it.
                    "roi": round(total_pl / (settled * 110) * 100, 1) if settled > 0 else None,
                }

                # Tier breakdown for this bet type
                if edge_col in df.columns:
                    for _, row in df.iterrows():
                        wl = row.get(wl_col)
                        if wl not in ("Win", "Loss", "Push"):
                            continue
                        tier = classify_tier(bet["tier_type"], row.get(edge_col))
                        if tier is None:
                            continue
                        pnl = float(row.get(pnl_col, 0) or 0)

                        if label not in by_tier[tier]:
                            by_tier[tier][label] = {
                                "category": bet["category"],
                                "is_kelly": is_kelly,
                                "wins": 0, "losses": 0, "pushes": 0, "total_pl": 0.0,
                            }
                        cell = by_tier[tier][label]
                        if wl == "Win": cell["wins"] += 1
                        elif wl == "Loss": cell["losses"] += 1
                        elif wl == "Push": cell["pushes"] += 1
                        cell["total_pl"] += pnl

            # Finalize tier cells with computed pct/roi
            for tier in ("S", "A", "B"):
                for label, cell in by_tier[tier].items():
                    settled = cell["wins"] + cell["losses"]
                    cell["win_pct"] = round(cell["wins"] / settled * 100, 1) if settled > 0 else None
                    cell["roi"] = round(cell["total_pl"] / (settled * 110) * 100, 1) if settled > 0 else None
                    cell["total_pl"] = round(cell["total_pl"], 2)

            return {"by_bet_type": by_bet_type, "by_tier": by_tier}

        # Massey-Peabody wasn't reliably tracked before this season, so drop MP
        # results for earlier years. BOTH the Win/Loss (set to "No Bet") AND the
        # P/L (zeroed) must be cleared — otherwise the lifetime P/L keeps summing
        # every year while the record counts only 2026, which blows ROI past
        # -100%.
        MP_MIN_YEAR = 2026
        MP_WL_COLS = ["MP Spread Win/Loss", "MP Moneyline Win/Loss"]
        MP_PL_COLS = ["MP Spread P/L", "MP Moneyline P/L"]

        # Build per-year (and per-year-per-week) summaries
        year_summaries = {}
        year_week_summaries = {}       # {year: {week: summary}}
        weeks_by_year = {}             # {year: [weeks present]}
        combined_df = pd.DataFrame()
        for y in years_to_load:
            ydf = load_year_data(y)
            if ydf is None:
                continue
            if y < MP_MIN_YEAR:
                for col in MP_WL_COLS:
                    if col in ydf.columns:
                        ydf[col] = "No Bet"
                for col in MP_PL_COLS:
                    if col in ydf.columns:
                        ydf[col] = 0.0
            year_summaries[str(y)] = summarize(ydf)
            # Per-week summaries so the tab can filter finer than a season. Uses
            # the NFL week so holiday/Circa shifts don't split a week.
            wcol = ("NFL Week" if "NFL Week" in ydf.columns else
                    ("Week_x" if "Week_x" in ydf.columns else
                     ("Week" if "Week" in ydf.columns else None)))
            if wcol:
                wk_map, wks = {}, []
                for wk_val, wdf in ydf.groupby(wcol):
                    try:
                        wk_int = int(wk_val)
                    except (TypeError, ValueError):
                        continue
                    wk_map[str(wk_int)] = summarize(wdf)
                    wks.append(wk_int)
                if wk_map:
                    year_week_summaries[str(y)] = wk_map
                    weeks_by_year[str(y)] = sorted(wks)
            combined_df = pd.concat([combined_df, ydf], ignore_index=True)

        # Combined total across all years
        total_summary = summarize(combined_df) if not combined_df.empty else None

        return JSONResponse(content=sanitize({
            "available_years": sorted(years_to_load, reverse=True),
            "by_year": year_summaries,
            "by_year_week": year_week_summaries,
            "weeks_by_year": weeks_by_year,
            "total": total_summary,
        }))

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/betting-history/detail")
def get_betting_history_detail(year: int = Query(None)):
    """
    Row-level bet log for the Bet History tab's "All Bets" view and CSV export.

    One row per (game, market, model) that had a real settled bet, carrying the
    pick, sportsbook line, edge, tier, flat + Kelly wager, flat + Kelly P/L, and
    model-agreement flags (which models / combos picked the SAME side). The real
    models are GSF, MP, MC (Sim) and Consensus (the blend of all three); the
    MC+GSF / MC+MP / MC+MP+GSF combos are agreement flags, not separate bets.
    Wager / Kelly amounts only exist for MC bets; GSF/MP/Consensus are flat
    units. Optional ?year= returns a single season; otherwise every season is
    returned, each row tagged with its year.
    """
    try:
        pattern = os.path.join(DATA_DIR, "nfl-power-ratings/final_data/*_final_data")
        available_years = []
        for d in sorted(glob.glob(pattern)):
            try:
                y = int(os.path.basename(d).split("_")[0])
                if glob.glob(os.path.join(d, "Season_*_Through_Week_*_Final_Data.csv")):
                    available_years.append(y)
            except ValueError:
                pass
        years_to_load = ([year] if year in available_years else []) if year else available_years
        if not years_to_load:
            raise FileNotFoundError("No betting history data found")

        # Full column prefix the pipeline wrote for each model's Bet/Edge cols.
        MODEL_COL = {"GSF": "GSF", "MP": "Massey-Peabody", "MC": "Monte Carlo",
                     "Consensus": "Consensus"}
        # Prefix used in the "{..} Win/Loss" / "{..} P/L" columns (MC -> "Sim").
        WL_PREFIX = {"GSF": "GSF", "MP": "MP", "MC": "Sim", "Consensus": "Consensus"}
        # Which markets each model actually bets.
        MODEL_MARKETS = {"GSF": ["Spread", "Moneyline"],
                         "MP": ["Spread", "Moneyline"],
                         "MC": ["Spread", "Moneyline", "Total"],
                         "Consensus": ["Spread", "Moneyline"]}
        TIER_TYPE = {
            ("GSF", "Spread"): "gsf_spread", ("MP", "Spread"): "generic_spread",
            ("MC", "Spread"): "mc_spread", ("Consensus", "Spread"): "generic_spread",
            ("GSF", "Moneyline"): "generic_ml", ("MP", "Moneyline"): "generic_ml",
            ("MC", "Moneyline"): "mc_ml", ("Consensus", "Moneyline"): "generic_ml",
            ("MC", "Total"): "mc_total",
        }
        # MC wager columns per market (flat unit, Kelly).
        MC_WAGER = {"Spread": ("MC Spread Unit Wager", "MC Spread Kelly Wager"),
                    "Moneyline": ("MC ML Unit Wager", "MC ML Kelly Wager"),
                    "Total": ("MC Total Unit Wager", "MC Total Kelly Wager")}
        FLAT_UNIT = 100.0  # GSF/MP/Consensus are tracked as flat $100 units

        def classify_tier(tier_type, edge_val):
            if edge_val is None or pd.isna(edge_val):
                return None
            e = float(edge_val)
            if tier_type == "mc_spread":
                if e >= 4.0: return "S"
                if 1.0 <= e < 2.0: return "A"
                if e >= 0 and not (2.0 <= e < 3.0): return "B"
                return None
            if tier_type == "mc_ml":
                if e >= 0.15: return "S"
                if e >= 0.10: return "A"
                if e >= 0.05: return "B"
                return None
            if tier_type == "mc_total":
                if e >= 5.0: return "S"
                if e >= 3.0: return "A"
                if 1.0 <= e < 2.0: return "B"
                return None
            if tier_type == "gsf_spread":
                if 2.0 <= e < 3.0: return "A"
                return None
            if tier_type in ("generic_spread", "generic_ml"):
                if e >= 4.0: return "S"
                if e >= 2.0: return "A"
                if e >= 0: return "B"
                return None
            return None

        def val(row, col):
            if col not in row:
                return None
            v = row[col]
            return None if (v is None or (isinstance(v, float) and pd.isna(v)) or
                            (isinstance(v, str) and v.strip() == "")) else v

        def fnum(row, col):
            v = val(row, col)
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        week_col = None  # resolved per-df below

        def line_for(row, model_full, market, pick, home, away):
            """Sportsbook line string for the picked side."""
            if market == "Spread":
                col = "Home Team Sportsbook Spread" if pick == home else "Away Team Sportsbook Spread"
                v = fnum(row, col)
                if v is None:
                    return None
                # The pipeline stores the spread with the FAVORITE as a positive
                # number (a power-margin convention), which is the opposite of
                # the betting line. Negate so the displayed line reads the normal
                # way: a favored pick shows "-8.5", an underdog pick "+8.5".
                return "PK" if v == 0 else f"{-v:+g}"
            if market == "Moneyline":
                col = "Home Team Sportsbook Moneyline" if pick == home else "Away Team Sportsbook Moneyline"
                v = fnum(row, col)
                return (f"{v:+g}" if v is not None else None)
            if market == "Total":
                v = fnum(row, "Total Line")
                return (f"{v:g}" if v is not None else None)
            return None

        def load_year_data(y):
            ydir = os.path.join(DATA_DIR, f"nfl-power-ratings/final_data/{y}_final_data")
            files = glob.glob(os.path.join(ydir, "Season_*_Through_Week_*_Final_Data.csv"))
            if not files:
                return None
            def wk(p):
                try:
                    return int(os.path.basename(p).split("_Week_")[1].split("_Final")[0])
                except Exception:
                    return 0
            return pd.read_csv(max(files, key=wk))

        rows = []
        for y in years_to_load:
            df = load_year_data(y)
            if df is None:
                continue
            wcol = "NFL Week" if "NFL Week" in df.columns else (
                "Week_x" if "Week_x" in df.columns else ("Week" if "Week" in df.columns else None))
            for _, row in df.iterrows():
                home = val(row, "Home Team")
                away = val(row, "Away Team")
                game = f"{away} @ {home}" if home and away else (home or away or "")
                week = val(row, wcol) if wcol else None
                # Per-market model picks, for agreement flags.
                for market in ("Spread", "Moneyline", "Total"):
                    picks = {}
                    for mdl, full in MODEL_COL.items():
                        if market in MODEL_MARKETS[mdl]:
                            picks[mdl] = val(row, f"{full} {market} Bet")
                    for mdl in MODEL_COL:
                        if market not in MODEL_MARKETS[mdl]:
                            continue
                        # MP wasn't reliably tracked before 2026 (see the summary
                        # endpoint's MP_MIN_YEAR guard) — drop those rows.
                        if mdl == "MP" and y < 2026:
                            continue
                        label = f"{WL_PREFIX[mdl]} {market}"
                        wl = val(row, f"{label} Win/Loss")
                        if wl not in ("Win", "Loss", "Push"):
                            continue  # not a real settled bet
                        pick = picks.get(mdl)
                        edge = fnum(row, f"{MODEL_COL[mdl]} {market} Edge")
                        tier = classify_tier(TIER_TYPE.get((mdl, market)), edge)
                        pl = fnum(row, f"{label} P/L")
                        # Wager + Kelly (MC has recorded stakes; others flat).
                        if mdl == "MC":
                            uw, kw = MC_WAGER[market]
                            wager = fnum(row, uw)
                            kelly_wager = fnum(row, kw)
                            k_label = f"Sim {market} (Kelly)"
                            k_wl = val(row, f"{k_label} Win/Loss")
                            kelly_pl = fnum(row, f"{k_label} P/L") if k_wl in ("Win", "Loss", "Push") else None
                        else:
                            wager, kelly_wager, kelly_pl = FLAT_UNIT, None, None
                        # Agreement flags (same side as this row's pick).
                        a_mc = picks.get("MC") is not None and picks.get("MC") == pick
                        a_gsf = picks.get("GSF") is not None and picks.get("GSF") == pick
                        a_mp = picks.get("MP") is not None and picks.get("MP") == pick
                        rows.append({
                            "year": y, "week": week, "game": game,
                            "away_team": away, "home_team": home,
                            "model": mdl, "market": market,
                            "bet": pick, "line": line_for(row, MODEL_COL[mdl], market, pick, home, away),
                            "edge": round(edge, 3) if edge is not None else None,
                            "tier": tier,
                            "wager": wager, "kelly_wager": kelly_wager,
                            "pl": round(pl, 2) if pl is not None else None,
                            "kelly_pl": round(kelly_pl, 2) if kelly_pl is not None else None,
                            "result": wl,
                            "MC": bool(a_mc), "GSF": bool(a_gsf), "MP": bool(a_mp),
                            "MC+GSF": bool(a_mc and a_gsf),
                            "MC+MP": bool(a_mc and a_mp),
                            "MP+GSF": bool(a_mp and a_gsf),
                            "MC+MP+GSF": bool(a_mc and a_mp and a_gsf),
                        })

        return JSONResponse(content=sanitize({
            "available_years": sorted(available_years, reverse=True),
            "count": len(rows),
            "bets": rows,
        }))

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/transactions/years/available")
def get_transaction_years():
    """Returns years that have transaction data available."""
    try:
        pattern = os.path.join(DATA_DIR, "nfl-transactions/*_team_deltas.csv")
        files = glob.glob(pattern)
        years = []
        for f in files:
            try:
                y = int(os.path.basename(f).split("_")[0])
                years.append(y)
            except ValueError:
                pass
        return {"years": sorted(years, reverse=True)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/transactions/{year}")
def get_transactions(year: int):
    """
    Returns the team leaderboard (net point deltas) and the full transaction
    log for a given year.
    """
    try:
        deltas_file = os.path.join(DATA_DIR, f"nfl-transactions/{year}_team_deltas.csv")
        tx_file = os.path.join(DATA_DIR, f"nfl-transactions/{year}_transactions.csv")

        if not os.path.exists(deltas_file):
            raise FileNotFoundError(f"No transaction data for {year}")

        deltas_df = pd.read_csv(deltas_file)
        deltas_df = clean_df(deltas_df)

        transactions = []
        if os.path.exists(tx_file):
            tx_df = pd.read_csv(tx_file)
            tx_df = clean_df(tx_df)
            transactions = tx_df.to_dict(orient="records")

        return JSONResponse(content=sanitize({
            "year": year,
            "leaderboard": deltas_df.to_dict(orient="records"),
            "transactions": transactions,
            "transaction_count": len(transactions),
        }))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/entry-analytics/available")
def get_entry_analytics_available(contest: str = Query("circa")):
    """
    Returns the years and weeks for which entry rankings can be shown, for the
    given contest. A (year, week) is available if either a cached rankings CSV
    exists OR the raw inputs (picks file + a final-data file for that week)
    exist so it can be generated on demand.
    """
    try:
        from contest_config import CONTESTS as _CC
        _cc = _CC.get(contest) or _CC["circa"]
        _ctag = "" if contest == "circa" else f"{contest}_"
        out = {}
        analytics_dir = os.path.join(DATA_DIR, "entry-analytics")
        picks_glob = os.path.join(DATA_DIR, _cc["picks_pattern"].replace("{year}", "*"))
 
        # Years that have a picks file at all
        for pf in glob.glob(picks_glob):
            _m = re.match(r"(\d{4})", os.path.basename(pf))
            if not _m:
                continue
            y = int(_m.group(1))
            # Weeks with a season final-data file (these define scoreable weeks)
            fd = glob.glob(os.path.join(
                DATA_DIR,
                f"nfl-power-ratings/final_data/{y}_final_data/"
                f"Season_{y}_Through_Week_*_Final_Data.csv"))
            weeks = []
            for f in fd:
                try:
                    weeks.append(int(os.path.basename(f).split("_Week_")[1].split("_Final")[0]))
                except (IndexError, ValueError):
                    pass
            # Also include any cached weekly rankings
            for rf in glob.glob(os.path.join(analytics_dir, f"{y}_{_ctag}week_*_entry_rankings.csv")):
                try:
                    weeks.append(int(os.path.basename(rf).split("_week_")[1].split("_entry")[0]))
                except (IndexError, ValueError):
                    pass
            if weeks:
                out[str(y)] = sorted(set(weeks))
        return {"available": out}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.get("/api/entry-analytics")
def get_entry_analytics(year: int = Query(None), week: int = Query(None),
                        contest: str = Query("circa")):
    """
    Returns entry rankings for a given year and week.
      - If year/week omitted → most recent available (current behavior).
      - Cached CSV is served if present.
      - Otherwise rankings are generated on the fly for that historical week
        using the picks file + the season-through-that-week final-data file.
    """
    try:
        from contest_config import CONTESTS as _CC
        _cc = _CC.get(contest) or _CC["circa"]
        _ctag = "" if contest == "circa" else f"{contest}_"
        analytics_dir = os.path.join(DATA_DIR, "entry-analytics")
 
        # Default: current target year, latest available week
        if year is None:
            data = load_current_data(DATA_DIR)
            year = data["target_year"]
 
        # 1. Try a cached rankings file (exact week, else highest week)
        def cached_path(y, w):
            return os.path.join(analytics_dir, f"{y}_{_ctag}week_{w}_entry_rankings.csv")
 
        rank_file = None
        if week is not None and os.path.exists(cached_path(year, week)):
            rank_file = cached_path(year, week)
        elif week is None:
            weekly = glob.glob(os.path.join(analytics_dir, f"{year}_{_ctag}week_*_entry_rankings.csv"))
            if weekly:
                def wk(p):
                    try:
                        return int(os.path.basename(p).split("_week_")[1].split("_entry")[0])
                    except (IndexError, ValueError):
                        return 0
                rank_file = max(weekly, key=wk)
                week = wk(rank_file)
            else:
                preseason = os.path.join(analytics_dir, f"{year}_{_ctag}preseason_entry_rankings.csv")
                if os.path.exists(preseason):
                    rank_file = preseason
                    week = 0
 
        # 2. No cache → generate on the fly for this historical week
        if rank_file is None:
            if week is None:
                raise FileNotFoundError(f"No entry analytics for {year}")
 
            picks_path = os.path.join(DATA_DIR, _cc["picks_pattern"].format(year=year))
            fd = glob.glob(os.path.join(
                DATA_DIR,
                f"nfl-power-ratings/final_data/{year}_final_data/"
                f"Season_{year}_Through_Week_*_Final_Data.csv"))
            if not os.path.exists(picks_path) or not fd:
                raise FileNotFoundError(
                    f"Cannot generate rankings for {year} week {week} — inputs missing")
 
            def wk(p):
                try:
                    return int(os.path.basename(p).split("_Week_")[1].split("_Final")[0])
                except (IndexError, ValueError):
                    return 0
            season_df = pd.read_csv(max(fd, key=wk))
 
            # Generate (cached to disk by run_entry_analytics)
            from entry_analytics import run_entry_analytics
            prior_final = glob.glob(os.path.join(
                DATA_DIR,
                f"nfl-power-ratings/final_data/{year-1}_final_data/"
                f"Season_{year-1}_Through_Week_*_Final_Data.csv"))
            prior_picks = os.path.join(DATA_DIR, _cc["picks_pattern"].format(year=year - 1))
            run_entry_analytics(
                picks_csv_path=picks_path,
                sim_df=season_df,
                upcoming_week=week,
                target_year=year,
                output_dir=analytics_dir,
                prior_picks_csv=prior_picks if os.path.exists(prior_picks) else None,
                prior_season_df=(pd.read_csv(max(prior_final, key=wk)) if prior_final else None),
                contest=contest,
            )
            rank_file = cached_path(year, week)
            if not os.path.exists(rank_file):
                raise FileNotFoundError(f"Generation failed for {year} week {week}")
 
        rankings_df = clean_df(pd.read_csv(rank_file))
        pick_file = rank_file.replace("_entry_rankings.csv", "_predicted_pick_pct.csv")
        predicted_picks = []
        if os.path.exists(pick_file):
            predicted_picks = clean_df(pd.read_csv(pick_file)).to_dict(orient="records")
 
        return JSONResponse(content=sanitize({
            "year": year,
            "week": week,
            "mode": "preseason" if week == 0 else "weekly",
            "entry_count": len(rankings_df),
            "rankings": rankings_df.to_dict(orient="records"),
            "predicted_picks": predicted_picks,
        }))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ── Add to api/main.py ──────────────────────────────────────────────────────

@app.get("/api/entry-analytics/final")
def get_final_results(year: int = Query(...), contest: str = Query("circa")):
    """
    Final results for a completed season: the entries that finished with the
    most wins (Circa's rule — if nobody survives every week, the entries with
    the most wins split the pot), plus their full week-by-week pick history.
    """
    try:
        df = _load_contest_picks_df(contest, year)
        df["Total_Wins"] = pd.to_numeric(
            df["Total_Wins"], errors="coerce").fillna(0).astype(int)

        week_cols = sorted(
            [c for c in df.columns if c.startswith("Week_")],
            key=lambda c: int(c.replace("Week_", "")))

        total_entries = len(df)
        max_wins = int(df["Total_Wins"].max()) if total_entries else 0
        winners_df = df[df["Total_Wins"] == max_wins]

        # Pot / payout (mirrors entry_analytics constants)
        ENTRY_FEE = 1000.0
        pot = total_entries * ENTRY_FEE
        n_winners = len(winners_df)
        payout_each = pot / n_winners if n_winners else 0.0

        # Did anyone survive every scheduled week?
        perfect = max_wins >= len(week_cols)

        winners = []
        for _, row in winners_df.iterrows():
            picks = {}
            for c in week_cols:
                v = str(row.get(c, "") or "").strip()
                if v and v.upper() != "ELIMINATED":
                    picks[c.replace("Week_", "")] = v
            entry = str(row["EntryName"])
            winners.append({
                "entry": entry,
                "contestant": re.sub(r"-\d+$", "", entry),
                "wins": int(row["Total_Wins"]),
                "picks": picks,
                "payout": round(payout_each, 2),
            })
        winners.sort(key=lambda w: w["entry"])

        # Survivor curve: how many entries were still alive entering each week
        survival_curve = []
        for c in week_cols:
            w = int(c.replace("Week_", ""))
            alive = int((df["Total_Wins"] >= w - 1).sum())
            survival_curve.append({"week": w, "alive": alive})

        return JSONResponse(content=sanitize({
            "year": year,
            "total_entries": total_entries,
            "max_wins": max_wins,
            "weeks_in_season": len(week_cols),
            "perfect_season": bool(perfect),
            "winner_count": n_winners,
            "pot": round(pot, 2),
            "payout_each": round(payout_each, 2),
            "winners": winners,
            "survival_curve": survival_curve,
        }))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ── Add to api/main.py ──────────────────────────────────────────────────────
# Supplies data for the two Contest charts. Reads the same picks + sim files
# the rest of the app uses. Works for any year that has a picks file.

@app.get("/api/rankings/weeks/available")
def get_rankings_weeks_available(year: int = Query(...)):
    try:
        ratings_dir = os.path.join(DATA_DIR, "nfl-power-ratings")
        files = glob.glob(os.path.join(
            ratings_dir, f"nfl_power_ratings_blended_week_*_{year}.csv"))
        weeks = set()
        for f in files:
            try:
                weeks.add(int(os.path.basename(f).split("_week_")[1].split(f"_{year}")[0]))
            except (IndexError, ValueError):
                pass
        return {"year": year, "weeks": sorted(weeks)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# In the optimize endpoint, add pick_source to OptimizeRequest (Literal
# ["model","actual"] = "model") and call:
#     sim_df = _apply_pick_source(sim_df, target_year, request.pick_source)
# right after loading sim_df, before running the optimizer.


@app.get("/api/splash/contests")
def get_splash_contests():
    """
    Returns the Splash contests and their current manual config (entries,
    survivors, double-pick weeks) for the Optimizer's Splash sub-tab.
    """
    try:
        import splash_config as _splash
        from contest_live_stats import live_entry_counts
        # Current year + upcoming week so the live counts are point-in-time.
        try:
            _ctx = load_current_data(DATA_DIR)
            _year, _week = _ctx["target_year"], _ctx["upcoming_week"]
        except Exception:
            _year = _week = None
        # splash_config key -> contest_config key (for locating the picks file).
        _SPLASH_TO_CC = {"survivor_world_championship": "world_championship"}
        out = []
        for key, name in _splash.list_contests():
            c = _splash.get_contest(key)
            # Live entry counts from the picks file; fall back to the manual
            # config values when the file isn't available yet.
            _live_total = _live_surv = _as_of = None
            if _year is not None:
                _live_total, _live_surv, _as_of = live_entry_counts(
                    _SPLASH_TO_CC.get(key, key), _year, _week)
            _total = _live_total if _live_total is not None else c.get("total_entries", c.get("entries"))
            _surv = _live_surv if _live_surv is not None else c.get("surviving_entries", c.get("survivors"))
            out.append({
                "key": key,
                "display_name": name,
                # Live counts (auto); entry_fee / total_prize / double-pick weeks
                # remain manual static config below.
                "total_entries": _total,
                "surviving_entries": _surv,
                # Last week the picks file reflects, and an optional explicit
                # final week (set in splash_config when a contest has ended) so
                # the UI can label the count "as of Week N" / "Final · Week N".
                "as_of_week": _as_of,
                "final_week": c.get("final_week"),
                "entry_fee": c.get("entry_fee"),
                "total_prize": c.get("total_prize"),
                "double_pick_weeks": list(c.get("double_pick_weeks", [])),
                "weeks_with_pick_data": sorted(
                    int(w) for w in c.get("weekly_pick_data", {}).keys()),
                "weeks_with_availability": sorted(
                    int(w) for w in c.get("weekly_availability", {}).keys()),
            })
        return {"contests": out}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/circa/contest-stats")
def get_circa_contest_stats():
    """Circa optimizer-tab stats: live total/surviving entries from the picks
    file, with the static entry fee / total prize from circa_config."""
    try:
        from circa_config import get_circa_contest
        from contest_live_stats import live_entry_counts
        c = get_circa_contest()
        try:
            _ctx = load_current_data(DATA_DIR)
            _year, _week = _ctx["target_year"], _ctx["upcoming_week"]
        except Exception:
            _year = _week = None
        _total = _surv = _as_of = None
        if _year is not None:
            _total, _surv, _as_of = live_entry_counts("circa", _year, _week)
        return {
            "key": c["key"],
            "display_name": c["display_name"],
            "total_entries": _total,
            "surviving_entries": _surv,
            "as_of_week": _as_of,
            "final_week": c.get("final_week"),
            "entry_fee": c["entry_fee"],
            "total_prize": c["total_prize"],
            "double_pick_weeks": list(c.get("double_pick_weeks", [])),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/debug-paths")
def debug_paths():
    import os
    base = DATA_DIR
    try:
        nfl_sched_files = os.listdir(os.path.join(base, "nfl-schedules"))
    except:
        nfl_sched_files = "DIRECTORY MISSING"
    return {
        "cwd": os.getcwd(),
        "DATA_DIR": base,
        "nfl_schedules_contents": nfl_sched_files,
        "schedule_2026_exists": os.path.exists(os.path.join(base, "nfl-schedules/schedule_2026.csv")),
        "schedule_2025_exists": os.path.exists(os.path.join(base, "nfl-schedules/schedule_2025.csv")),
    }


# ---------------------------------------------------------------
# Railway startup — reads PORT from environment (Railway sets this)
# Falls back to 8000 for local development
# ---------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("api.main:app", host="0.0.0.0", port=port, reload=False)
