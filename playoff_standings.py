"""NFL standings, full-tiebreaker seeding, and clinch/elimination status.

nflreadpy has no standings or clinch indicator, so we derive everything from
`load_schedules` results + `load_teams` divisions/conferences:

  * win-loss-tie records (overall / division / conference)
  * the full NFL tiebreaker ladder (head-to-head, division %, common games,
    conference %, strength of victory, strength of schedule) for both the
    division ranking and the wild-card / seed ordering
  * conference seeds 1-7 (4 division winners seeded by record+tiebreakers, then
    3 wild cards)
  * clinch status (division / berth / first-round bye / homefield / elimination /
    seed-locked), determined EXACTLY late in the season via a bounded brute force
    over remaining games.

Everything keys on the standard nflreadpy team abbreviations.
"""

import itertools
from collections import defaultdict

import nflreadpy as nfl

# --- bounded brute force: only enumerate remaining-game outcomes when few remain
# (late season). 2^20 ~ 1M scenarios is the ceiling; earlier in the year no team
# has clinched anyway, so we simply report nothing clinched.
CLINCH_MAX_REMAINING = 20

_TEAM_META = None
_RESULTS_CACHE = {}
_CLINCH_CACHE = {}


def _team_meta():
    """{team_abbr: {'conf':.., 'div':..}}."""
    global _TEAM_META
    if _TEAM_META is None:
        t = nfl.load_teams().to_pandas()
        _TEAM_META = {}
        for _, r in t.iterrows():
            ab = str(r["team_abbr"])
            _TEAM_META[ab] = {"conf": r.get("team_conf"), "div": r.get("team_division")}
    return _TEAM_META


def _season_teams(year):
    """The teams that actually appear in this season's schedule (excludes
    load_teams' historical/defunct abbreviations like OAK/SD/STL)."""
    played, remaining = _load_games(year)
    s = set()
    for g in played:
        s.add(g[1]); s.add(g[2])
    for g in remaining:
        s.add(g[1]); s.add(g[2])
    return s


def _load_games(year):
    """Completed regular-season games as (week, away, home, result) tuples, plus
    the full schedule (incl. unplayed) for remaining-game enumeration."""
    if year in _RESULTS_CACHE:
        return _RESULTS_CACHE[year]
    s = nfl.load_schedules(seasons=[year]).to_pandas()
    s = s[s["game_type"] == "REG"] if "game_type" in s.columns else s
    played, remaining = [], []
    for _, r in s.iterrows():
        g = (int(r["week"]), str(r["away_team"]), str(r["home_team"]))
        if r.get("result") is not None and str(r.get("result")) not in ("", "nan"):
            played.append((*g, float(r["result"])))     # result = home_score - away_score
        else:
            remaining.append(g)
    _RESULTS_CACHE[year] = (played, remaining)
    return played, remaining


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
class _Rec:
    __slots__ = ("w", "l", "t", "games")

    def __init__(self):
        self.w = self.l = self.t = 0
        self.games = []          # list of (opp, outcome) outcome in {1,0.5,0}

    @property
    def pct(self):
        n = self.w + self.l + self.t
        return (self.w + 0.5 * self.t) / n if n else 0.0


def _build_records(played, meta, through_week=None):
    """team -> _Rec from the played games (optionally only weeks <= through_week)."""
    rec = defaultdict(_Rec)
    for wk, away, home, res in played:
        if through_week is not None and wk > through_week:
            continue
        if res > 0:            # home win
            ho, ao = 1.0, 0.0
            rec[home].w += 1; rec[away].l += 1
        elif res < 0:          # away win
            ho, ao = 0.0, 1.0
            rec[away].w += 1; rec[home].l += 1
        else:                  # tie
            ho = ao = 0.5
            rec[home].t += 1; rec[away].t += 1
        rec[home].games.append((away, ho))
        rec[away].games.append((home, ao))
    return rec


def _subset_pct(rec, team, opp_filter):
    """Win% for `team` over its games whose opponent passes opp_filter(opp)."""
    gs = [o for (opp, o) in rec[team].games if opp_filter(opp)]
    return (sum(gs) / len(gs)) if gs else 0.0


def _h2h_pct(rec, team, group):
    others = set(group) - {team}
    return _subset_pct(rec, team, lambda o: o in others)


def _common_pct(rec, team, group):
    # opponents faced by EVERY team in the group
    opp_sets = [set(o for (o, _) in rec[m].games) for m in group]
    common = set.intersection(*opp_sets) if opp_sets else set()
    gs = [o for (opp, o) in rec[team].games if opp in common]
    return (sum(gs) / len(gs)) if gs else 0.0, len(gs)


def _sov_sos(rec, team):
    opps = [opp for (opp, _) in rec[team].games]
    beaten = [opp for (opp, o) in rec[team].games if o == 1.0]
    sov = sum(rec[o].pct for o in beaten) / len(beaten) if beaten else 0.0
    sos = sum(rec[o].pct for o in opps) / len(opps) if opps else 0.0
    return sov, sos


# ---------------------------------------------------------------------------
# Tiebreakers
# ---------------------------------------------------------------------------
def _best(group, keyfn):
    """Members of `group` tied for the max of keyfn (within 1e-9)."""
    scored = [(keyfn(m), m) for m in group]
    top = max(s for s, _ in scored)
    return [m for s, m in scored if abs(s - top) < 1e-9]


def _division_order(teams, rec, meta):
    """Rank teams within a single division (best first), full tiebreaker ladder."""
    def pick_top(group):
        if len(group) == 1:
            return group[0]
        # Step 0: raw win% narrows first.
        for step in _DIVISION_LADDER:
            group = _best(group, lambda m, s=step: s(rec, m, group))
            if len(group) == 1:
                return group[0]
        return sorted(group)[0]          # deterministic fallback

    remaining = list(teams)
    order = []
    while remaining:
        # restart the ladder on the reduced group each time (NFL rule)
        top = pick_top(remaining)
        order.append(top)
        remaining.remove(top)
    return order


def _conf_order(candidates, rec, meta, division_rank):
    """Order a set of conference teams (division winners, or wild-card hopefuls)
    best-first using the wild-card ladder, reducing to one team per division."""
    def pick_top(group):
        if len(group) == 1:
            return group[0]
        # Only the highest-ranked team per division is eligible at a time.
        by_div = defaultdict(list)
        for m in group:
            by_div[meta[m]["div"]].append(m)
        eligible = [min(ms, key=lambda m: division_rank[m]) for ms in by_div.values()]
        if len(eligible) == 1:
            return eligible[0]
        g = eligible
        for step in _WILDCARD_LADDER:
            g = _best(g, lambda m, s=step, grp=g: s(rec, m, grp))
            if len(g) == 1:
                return g[0]
        return sorted(g)[0]              # deterministic fallback

    remaining = list(candidates)
    order = []
    while remaining:
        top = pick_top(remaining)
        order.append(top)
        remaining.remove(top)
    return order


# Ladders: each entry is a metric fn(rec, team, group) -> higher is better.
_DIVISION_LADDER = [
    lambda rec, m, g: rec[m].pct,                                  # win%
    lambda rec, m, g: _h2h_pct(rec, m, g),                         # head-to-head
    lambda rec, m, g: _subset_pct(rec, m, lambda o, mm=m: _same_div(o, mm)),  # division %
    lambda rec, m, g: _common_pct(rec, m, g)[0],                   # common games
    lambda rec, m, g: _subset_pct(rec, m, lambda o, mm=m: _same_conf(o, mm)), # conference %
    lambda rec, m, g: _sov_sos(rec, m)[0],                         # strength of victory
    lambda rec, m, g: _sov_sos(rec, m)[1],                         # strength of schedule
]

_WILDCARD_LADDER = [
    lambda rec, m, g: rec[m].pct,                                  # win%
    lambda rec, m, g: _h2h_sweep(rec, m, g),                       # head-to-head sweep
    lambda rec, m, g: _subset_pct(rec, m, lambda o, mm=m: _same_conf(o, mm)),  # conference %
    lambda rec, m, g: (_common_pct(rec, m, g)[0] if _common_pct(rec, m, g)[1] >= 4 else -1),  # common (min 4)
    lambda rec, m, g: _sov_sos(rec, m)[0],                         # strength of victory
    lambda rec, m, g: _sov_sos(rec, m)[1],                         # strength of schedule
]


def _same_div(opp, team):
    m = _team_meta()
    return opp in m and m[opp]["div"] == m[team]["div"]


def _same_conf(opp, team):
    m = _team_meta()
    return opp in m and m[opp]["conf"] == m[team]["conf"]


def _h2h_sweep(rec, team, group):
    """Wild-card head-to-head only applies as a sweep: +1 if team beat all others
    it played in the group, -1 if it lost to all it played, else 0 (neutral)."""
    others = set(group) - {team}
    gs = [o for (opp, o) in rec[team].games if opp in others]
    if not gs:
        return 0.0
    if all(o == 1.0 for o in gs) and len(set(others)) == len([1 for (opp, _) in rec[team].games if opp in others]):
        return 1.0
    if all(o == 0.0 for o in gs):
        return -1.0
    return 0.0


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------
def compute_seeding(year, through_week=None):
    """Return {conf: {'division_winners': [...4 ordered...], 'seeds': [team x7],
    'division_order': {div: [teams]}, 'rec': {team: (w,l,t,pct)}}} for the games
    played through `through_week` (or all completed games)."""
    meta = _team_meta()
    universe = _season_teams(year)
    played, _ = _load_games(year)
    rec = _build_records(played, meta, through_week)
    for tm in universe:
        _ = rec[tm]

    out = {}
    for conf in ("AFC", "NFC"):
        conf_teams = [t for t in universe if meta[t]["conf"] == conf]
        divisions = defaultdict(list)
        for t in conf_teams:
            divisions[meta[t]["div"]].append(t)

        division_order = {d: _division_order(ts, rec, meta) for d, ts in divisions.items()}
        division_rank = {}
        for d, order in division_order.items():
            for i, tm in enumerate(order):
                division_rank[tm] = i
        winners = [order[0] for order in division_order.values()]

        seed_winners = _conf_order(winners, rec, meta, division_rank)          # seeds 1-4
        others = [t for t in conf_teams if t not in winners]
        seed_wc = _conf_order(others, rec, meta, division_rank)[:3]            # seeds 5-7
        seeds = seed_winners + seed_wc

        out[conf] = {
            "division_winners": seed_winners,
            "seeds": seeds,
            "division_order": dict(division_order),
            "rec": {t: (rec[t].w, rec[t].l, rec[t].t, round(rec[t].pct, 4)) for t in conf_teams},
        }
    return out


def _seeds_map(rec, meta, universe):
    """{team: seed} where seed is 1-7 for a conference playoff spot, else 99.
    Mirrors compute_seeding but returns only the seed integers (for scenario
    enumeration in clinch_status)."""
    seeds = {}
    for conf in ("AFC", "NFC"):
        conf_teams = [t for t in universe if meta[t]["conf"] == conf]
        divisions = defaultdict(list)
        for t in conf_teams:
            divisions[meta[t]["div"]].append(t)
        division_order = {d: _division_order(ts, rec, meta) for d, ts in divisions.items()}
        division_rank = {t: i for order in division_order.values() for i, t in enumerate(order)}
        winners = [order[0] for order in division_order.values()]
        ordered = (_conf_order(winners, rec, meta, division_rank)
                   + _conf_order([t for t in conf_teams if t not in winners], rec, meta, division_rank)[:3])
        for t in conf_teams:
            seeds[t] = 99
        for i, t in enumerate(ordered, 1):
            seeds[t] = i
    return seeds


def clinch_status(year, through_week=None, fast=False):
    """Per-team clinch/elimination flags based on games through `through_week`.

    Exact (incl. seed_locked) when few games remain — a bounded brute force over
    remaining win/loss outcomes, which covers the final weeks when rest-starters /
    motivation actually bite. Earlier, when full enumeration is infeasible, falls
    back to conservative record-based magic numbers (clear clinches/eliminations
    only — it never over-claims a clinch).

    Returns {team: {seed, clinched_division, clinched_berth, clinched_bye,
    eliminated, seed_locked, basis}}.
    """
    key = (year, through_week, fast)
    if key in _CLINCH_CACHE:
        return _CLINCH_CACHE[key]

    meta = _team_meta()
    universe = _season_teams(year)
    played, remaining = _load_games(year)
    if through_week is not None:
        extra = [(w, a, h) for (w, a, h, _r) in played if w > through_week]
        played = [(w, a, h, r) for (w, a, h, r) in played if w <= through_week]
        remaining = extra + remaining
    base = _build_records(played, meta)
    for tm in universe:
        _ = base[tm]
    cur = _seeds_map(base, meta, universe)

    res = {t: {"seed": cur[t], "clinched_division": False, "clinched_berth": False,
               "clinched_bye": False, "eliminated": False, "seed_locked": False,
               "basis": None} for t in universe}

    if (not fast) and remaining and len(remaining) <= CLINCH_MAX_REMAINING:
        # Exact: enumerate win/loss for each remaining game (ties omitted — rare,
        # don't change clinch conclusions).
        seeds_seen = {t: set() for t in universe}
        for outcomes in itertools.product((1, -1), repeat=len(remaining)):
            scenario = played + [(w, a, h, 1.0 if o > 0 else -1.0)
                                 for (w, a, h), o in zip(remaining, outcomes)]
            rec = _build_records(scenario, meta)
            for tm in universe:
                _ = rec[tm]
            smap = _seeds_map(rec, meta, universe)
            for t in universe:
                seeds_seen[t].add(smap[t])
        for t in universe:
            ss = seeds_seen[t]
            res[t]["seed_locked"] = (len(ss) == 1)
            res[t]["clinched_berth"] = all(s <= 7 for s in ss)
            res[t]["clinched_division"] = all(s <= 4 for s in ss)
            res[t]["clinched_bye"] = all(s == 1 for s in ss)
            res[t]["eliminated"] = all(s > 7 for s in ss)
            res[t]["basis"] = "exact"
    else:
        # Conservative magic numbers (clear cases only).
        rem_by_team = defaultdict(int)
        for (_w, a, h) in remaining:
            rem_by_team[a] += 1
            rem_by_team[h] += 1
        gmax = {t: base[t].w + rem_by_team.get(t, 0) for t in universe}
        gmin = {t: base[t].w for t in universe}
        for conf in ("AFC", "NFC"):
            ct = [t for t in universe if meta[t]["conf"] == conf]
            for t in ct:
                could_ahead = sum(1 for x in ct if x != t and gmax[x] >= gmin[t])
                guaranteed_ahead = sum(1 for x in ct if x != t and gmin[x] > gmax[t])
                res[t]["clinched_berth"] = could_ahead <= 6
                res[t]["eliminated"] = guaranteed_ahead >= 7
                rivals = [x for x in ct if x != t and meta[x]["div"] == meta[t]["div"]]
                res[t]["clinched_division"] = bool(rivals) and all(gmax[x] < gmin[t] for x in rivals)
                res[t]["clinched_bye"] = all(gmax[x] < gmin[t] for x in ct if x != t)
                res[t]["basis"] = "magic"

    # Enforce logical nesting: a division title (or a bye) implies a berth.
    for t in res:
        if res[t]["clinched_bye"]:
            res[t]["clinched_division"] = True
        if res[t]["clinched_division"]:
            res[t]["clinched_berth"] = True

    _CLINCH_CACHE[key] = res
    return res
