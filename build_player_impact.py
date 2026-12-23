"""
build_player_impact.py — prior-season on/off EPA impact per player, per phase.

Measures how much worse a unit performs per play when a player is OFF the field
vs ON it, using the most recent season with per-play participation data (per-play
participation for a season isn't released until after its Super Bowl, so we use
`current_season - 1`). Controls for garbage time and opponent quality, then
applies Bayesian shrinkage toward a positional prior.

QBs use a quality-aware over-replacement EPA computation instead of on/off (a
starter's off-field sample is too small to be meaningful), so a good QB and a
mediocre one get different values.

Output: nfl-power-ratings/game_detail_cache/player_impact_<season>.csv
Columns: gsis_id, player, position, phase, team (prior-season team), on_n, off_n,
raw_impact, shrunk_impact (POSITIVE = team worse without the player, EPA/play).

Run (static per season):
    python build_player_impact.py              # auto: current_season - 1
    python build_player_impact.py --season 2025
"""
import argparse
import os

import numpy as np
import pandas as pd

CACHE_DIR = os.path.join("nfl-power-ratings", "game_detail_cache")

WP_RANGE = (0.05, 0.95)
MIN_ON = 150
RAW_CLAMP = 0.12

OFF_POS = {"RB", "FB", "HB", "WR", "TE", "T", "G", "C", "OL", "OT", "OG", "LT", "RT", "LG", "RG"}
DEF_POS = {"DE", "DT", "NT", "EDGE", "DL", "OLB", "ILB", "MLB", "LB", "CB", "DB", "S", "FS", "SS", "SAF"}
ST_POS = {"K", "P", "LS", "PK"}

PRIORS = {
    "WR": (0.016, 350), "TE": (0.011, 400), "RB": (0.008, 400), "FB": (0.004, 450),
    "T": (0.013, 400), "G": (0.010, 450), "C": (0.011, 450), "OL": (0.011, 450),
    "EDGE": (0.022, 350), "DE": (0.020, 360), "OLB": (0.018, 380), "DT": (0.013, 400),
    "NT": (0.009, 450), "DL": (0.015, 400), "CB": (0.015, 380), "S": (0.011, 420),
    "FS": (0.011, 420), "SS": (0.011, 420), "ILB": (0.010, 420), "MLB": (0.010, 420),
    "LB": (0.010, 420), "DB": (0.010, 430),
    "K": (0.004, 300), "P": (0.002, 400), "LS": (0.000, 500),
}
DEFAULT_PRIOR = (0.0, 500)

# QB settings: over a 25th-percentile replacement starter, converted from
# per-dropback to per-offensive-play via the league dropback rate.
QB_PRIOR_B = 200          # shrinkage strength (plays) toward replacement
QB_MIN_PLAYS = 100
QB_DROPBACK_RATE = 0.60   # dropbacks as a share of offensive plays


def _default_season():
    try:
        from season_dates import resolve_target_year
        from run_config import as_of_date_str
        return int(resolve_target_year(pd.to_datetime(as_of_date_str()))) - 1
    except Exception:
        from datetime import datetime
        now = datetime.now()
        cur = now.year if now.month >= 6 else now.year - 1
        return cur - 1


def _phase(pos):
    if pos in OFF_POS:
        return "offense"
    if pos in DEF_POS:
        return "defense"
    if pos in ST_POS:
        return "special"
    return None


def _explode(df, col):
    s = df[col].fillna("").astype(str).str.split(";")
    out = df.loc[:, ["_pid_epa", "_team"]].copy()
    out["gsis_id"] = s
    out = out.explode("gsis_id")
    return out[out["gsis_id"].str.len() > 0]


def _qb_rows(pbp, pos_map, name_map):
    """Quality-aware QB impact over a replacement starter (EPA/offensive-play)."""
    db = pbp[pbp["epa"].notna() & pbp["passer_player_id"].notna()]
    g = db.groupby("passer_player_id").agg(
        epa=("epa", "sum"), n=("epa", "count"),
        team=("posteam", lambda s: s.mode().iloc[0] if len(s.mode()) else None))
    qual = g[g["n"] >= 150]
    replacement = float((qual["epa"] / qual["n"]).quantile(0.25)) if len(qual) else -0.05
    rows = []
    for pid, r in g.iterrows():
        if r["n"] < QB_MIN_PLAYS:
            continue
        epa_pp = (r["epa"] + QB_PRIOR_B * replacement) / (r["n"] + QB_PRIOR_B)
        over_repl = epa_pp - replacement
        if over_repl <= 0:
            continue   # below-replacement starter: being out isn't a loss
        rows.append({
            "gsis_id": pid, "player": name_map.get(pid, ""), "position": "QB",
            "phase": "offense", "team": r["team"], "on_n": int(r["n"]), "off_n": 0,
            "raw_impact": round(over_repl, 4),
            "shrunk_impact": round(over_repl * QB_DROPBACK_RATE, 4),  # -> per offensive play
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=None)
    args = ap.parse_args()
    season = args.season or _default_season()
    out_path = os.path.join(CACHE_DIR, f"player_impact_{season}.csv")

    import nflreadpy as nfl
    print(f"Loading {season} pbp + participation…")
    pbp = nfl.load_pbp(seasons=[season]).to_pandas()
    part = nfl.load_participation(seasons=[season]).to_pandas()
    players = nfl.load_players().to_pandas()

    pos_map = players.set_index("gsis_id")["position"].to_dict() if "gsis_id" in players.columns else {}
    name_col = "display_name" if "display_name" in players.columns else "full_name"
    name_map = players.set_index("gsis_id")[name_col].to_dict()

    # QB rows first (uses full pbp before the run/pass + wp filter).
    qb_rows = _qb_rows(pbp[pbp["play_type"].isin(["run", "pass"])], pos_map, name_map)

    # Non-QB on/off.
    m = pbp[pbp["play_type"].isin(["run", "pass"]) & pbp["epa"].notna()].copy()
    if "wp" in m.columns:
        m = m[m["wp"].between(*WP_RANGE)]
    m = m[m["posteam"].notna() & m["defteam"].notna()]
    part = part.rename(columns={"nflverse_game_id": "game_id"})
    m = m.merge(part[["game_id", "play_id", "offense_players", "defense_players"]],
                on=["game_id", "play_id"], how="inner")
    print(f"  {len(m)} competitive plays with participation.")

    league_mean = m["epa"].mean()
    off_base = m.groupby("posteam")["epa"].mean()
    def_base = m.groupby("defteam")["epa"].mean()
    m["adj_off"] = m["epa"] - (m["defteam"].map(def_base) - league_mean)
    m["adj_def"] = m["epa"] - (m["posteam"].map(off_base) - league_mean)

    records = {}

    def _accumulate(players_col, team_col, adj_col, phase, sign):
        sub = m[[players_col, team_col, adj_col]].rename(
            columns={team_col: "_team", adj_col: "_pid_epa"})
        team_tot = sub.groupby("_team")["_pid_epa"].agg(["sum", "count"])
        ex = _explode(sub, players_col)
        on = ex.groupby("gsis_id").agg(on_sum=("_pid_epa", "sum"), on_n=("_pid_epa", "count"),
                                       team=("_team", lambda s: s.mode().iloc[0]))
        for gid, r in on.iterrows():
            team = r["team"]
            if team not in team_tot.index or r["on_n"] < MIN_ON:
                continue
            off_n = team_tot.loc[team, "count"] - r["on_n"]
            off_sum = team_tot.loc[team, "sum"] - r["on_sum"]
            if off_n < 1:
                continue
            raw = sign * (r["on_sum"] / r["on_n"] - off_sum / off_n)
            records[(gid, phase)] = {"gsis_id": gid, "phase": phase, "team": team,
                                     "on_n": int(r["on_n"]), "off_n": int(off_n),
                                     "raw_impact": raw}

    _accumulate("offense_players", "posteam", "adj_off", "offense", +1)
    _accumulate("defense_players", "defteam", "adj_def", "defense", -1)

    rows = []
    for (gid, phase), rec in records.items():
        pos = pos_map.get(gid)
        if pos == "QB" or _phase(pos) != phase:
            continue
        prior_epa, K = PRIORS.get(pos, DEFAULT_PRIOR)
        n_on, n_off = rec["on_n"], rec["off_n"]
        n_eff = (n_on * n_off) / (n_on + n_off)
        raw = max(-RAW_CLAMP, min(RAW_CLAMP, rec["raw_impact"]))
        w = n_eff / (n_eff + K)
        shrunk = w * raw + (1 - w) * prior_epa
        rows.append({"gsis_id": gid, "player": name_map.get(gid, ""), "position": pos,
                     "phase": phase, "team": rec["team"], "on_n": n_on, "off_n": n_off,
                     "raw_impact": round(rec["raw_impact"], 4), "shrunk_impact": round(shrunk, 4)})

    rows.extend(qb_rows)
    out = pd.DataFrame(rows).sort_values("shrunk_impact", ascending=False)
    os.makedirs(CACHE_DIR, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"\n✓ wrote {out_path} — {len(out)} players ({(out.position=='QB').sum()} QBs)")
    print(out.head(6).to_string(index=False))
    print("…")
    print(out[out.position == "QB"].head(6).to_string(index=False))


if __name__ == "__main__":
    main()
