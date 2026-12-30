"""Late-season motivation / rest-starters situational adjustment.

Derived from playoff_standings.clinch_status: a team whose seed is locked (or
that has clinched the #1 seed / first-round bye) has little to play for in the
final weeks and may rest starters, so we downgrade it; an eliminated team is
playing out the string (mild downgrade); a team still fighting for a berth in
the final weeks gets a small must-win nudge.

The adjustment is expressed as the SAME {offense, defense} EPA/play drop shape
the injury model uses (positive = team weakened), split evenly across the two
units since resting starters weakens the whole team, so it folds into daily_2's
existing GSF-rank and Monte-Carlo injection points. Points are converted with
the same league-average plays/game used elsewhere.
"""

import playoff_standings as ps

# Rating-point swings (tunable). Converted to EPA/play via INJ_PLAYS.
REST_BYE_PTS = 2.5        # clinched the #1 seed / bye — nothing left to play for
REST_LOCKED_PTS = 1.5     # seed fully locked (can't move up or down)
ELIMINATED_PTS = 1.0      # eliminated — playing out the string
MUSTWIN_PTS = 0.5         # still alive, must win late (small motivation boost)

REST_FROM_WEEK = 17       # rest/locked effects only apply from this NFL week on
ELIM_FROM_WEEK = 16       # eliminated effect from this week on
INJ_PLAYS = 63            # league-avg plays/game (matches injury/GSF conversion)

_CACHE = {}


def _team_adj(cl, week):
    """(points, reason) for one team given its clinch status entering `week`.
    Positive points = team weakened (rest/eliminated); negative = motivated."""
    rest = cl["clinched_bye"] or (cl["seed_locked"] and cl["clinched_berth"])
    if week >= REST_FROM_WEEK and rest:
        if cl["clinched_bye"]:
            return REST_BYE_PTS, "rest: #1 seed/bye locked"
        return REST_LOCKED_PTS, "rest: seed locked"
    if week >= ELIM_FROM_WEEK and cl["eliminated"]:
        return ELIMINATED_PTS, "eliminated"
    if week >= REST_FROM_WEEK and not cl["clinched_berth"] and not cl["eliminated"]:
        return -MUSTWIN_PTS, "must-win"
    return 0.0, None


def get_motivation_index(year, weeks=None):
    """{(week, team): {offense, defense, net_pts, reason}} for the given upcoming
    weeks (defaults to the remaining weeks of the season). Clinch status for a
    game in week W is computed from results through W-1. Cached per year."""
    if weeks is None:
        _, remaining = ps._load_games(year)
        weeks = sorted({w for (w, _a, _h) in remaining})
    weeks = [w for w in weeks if w >= ELIM_FROM_WEEK]
    key = (year, tuple(weeks))
    if key in _CACHE:
        return _CACHE[key]

    idx = {}
    for wk in weeks:
        try:
            cl = ps.clinch_status(year, through_week=wk - 1)
        except Exception:
            continue
        for team, status in cl.items():
            pts, reason = _team_adj(status, wk)
            if reason is None or pts == 0:
                continue
            epa = pts / INJ_PLAYS
            idx[(wk, team)] = {
                "offense": round(epa / 2, 5), "defense": round(epa / 2, 5),
                "net_pts": pts, "reason": reason, "seed": status.get("seed"),
            }
    _CACHE[key] = idx
    return idx


def lookup(index, week, team):
    rec = index.get((int(week), str(team).strip().upper()))
    if rec is None:
        return {"offense": 0.0, "defense": 0.0, "net_pts": 0.0, "reason": None, "seed": None}
    return rec
