"""Reliability weight for a COMPLETED game, for building ratings / sim pools.

A game played by a team that had little to play for (clinched a bye, clinched a
seed late, or was eliminated) is a distorted read on true strength — starters
rested, effort down — so its final score shouldn't train the power ratings or the
simulation at full weight. This returns a per-game multiplier in (0, 1] to scale
the existing time-decay weight by, applied in daily_1 (ratings) and daily_2 (sim
play pools). It's the completed-game counterpart to motivation.py's forward
adjustment, and uses the fast (magic-number) clinch read so it's cheap to run
over several seasons of play-by-play.
"""

import playoff_standings as ps

# Weight kept for a distorted game (tunable; calibrate from backtest_scorecard
# scenario margins). Lower = trust the game less.
REST_BYE_REL = 0.30      # clinched #1 seed / bye, late
REST_LOCKED_REL = 0.50   # clinched a berth/division by the final weeks (likely rests)
ELIM_REL = 0.60          # eliminated — playing out the string
REST_FROM_WEEK = 17
ELIM_FROM_WEEK = 16

_GAME_REL = {}


def _team_rel(cl, week):
    if cl is None:
        return 1.0
    if week >= REST_FROM_WEEK and cl.get("clinched_bye"):
        return REST_BYE_REL
    if week >= REST_FROM_WEEK and (cl.get("clinched_division") or cl.get("clinched_berth")):
        return REST_LOCKED_REL
    if week >= ELIM_FROM_WEEK and cl.get("eliminated"):
        return ELIM_REL
    return 1.0


def game_reliability(season, week, home, away):
    """Multiplier in (0,1] for a single completed game; 1.0 = fully trusted.
    A game is only as reliable as its less-motivated team."""
    if week < ELIM_FROM_WEEK:
        return 1.0                       # motivation scenarios don't exist this early
    key = (season, week, home, away)
    if key in _GAME_REL:
        return _GAME_REL[key]
    try:
        cl = ps.clinch_status(season, through_week=week - 1, fast=True)
        rel = min(_team_rel(cl.get(home), week), _team_rel(cl.get(away), week))
    except Exception:
        rel = 1.0
    _GAME_REL[key] = rel
    return rel


def reliability_series(pbp):
    """Per-row reliability multiplier for a play-by-play DataFrame. Needs columns
    season, week, home_team, away_team; returns all-ones if they're missing so
    callers can multiply unconditionally."""
    import pandas as pd
    need = {"season", "week", "home_team", "away_team"}
    if not need.issubset(pbp.columns):
        return pd.Series(1.0, index=pbp.index)
    games = pbp[["season", "week", "home_team", "away_team"]].drop_duplicates().copy()
    rels = []
    for _, r in games.iterrows():
        try:
            rels.append(game_reliability(int(r["season"]), int(r["week"]),
                                         str(r["home_team"]), str(r["away_team"])))
        except Exception:
            rels.append(1.0)
    games["_rel"] = rels
    merged = pbp[["season", "week", "home_team", "away_team"]].merge(
        games, on=["season", "week", "home_team", "away_team"], how="left")
    return merged["_rel"].fillna(1.0).set_axis(pbp.index)
