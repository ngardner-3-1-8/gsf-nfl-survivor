"""
build_player_impact.py — 2025 on/off EPA impact per player, per phase.

For every veteran, measures how much worse their unit performs per play when
they're OFF the field vs ON it, using 2025 participation + play-by-play (the most
recent season with per-play participation data; 2026 isn't released until after
the Super Bowl). Controls for garbage time and opponent quality, then applies
Bayesian shrinkage toward a positional prior so small off-field samples don't
blow up. Output: nfl-power-ratings/game_detail_cache/player_impact_2025.csv

Impact sign convention: POSITIVE = the team is worse without the player (its net
EPA/play drops by `shrunk_impact` in that phase). QBs are excluded here — daily_2
already handles QB injuries via the starting_qb mechanism.

Run (static — 2025 is a finished season, so this rarely needs re-running):
    python build_player_impact.py
"""
import os

import numpy as np
import pandas as pd

SEASON = 2025
OUT_PATH = os.path.join("nfl-power-ratings", "game_detail_cache",
                        "player_impact_2025.csv")

# Keep competitive plays only (drop garbage time) via win probability.
WP_RANGE = (0.05, 0.95)
MIN_ON = 150         # a real contributor plays at least this many competitive snaps
RAW_CLAMP = 0.12     # cap raw on/off diffs; anything beyond is small-sample noise

# Position -> phase.
OFF_POS = {"QB", "RB", "FB", "HB", "WR", "TE", "T", "G", "C", "OL", "OT", "OG", "LT", "RT", "LG", "RG"}
DEF_POS = {"DE", "DT", "NT", "EDGE", "DL", "OLB", "ILB", "MLB", "LB", "CB", "DB", "S", "FS", "SS", "SAF"}
ST_POS = {"K", "P", "LS", "PK"}

# Positional priors: (prior EPA/play impact, prior strength in snaps). Higher
# prior strength shrinks small samples harder toward the prior. Tunable.
PRIORS = {
    # Offense
    "WR": (0.016, 350), "TE": (0.011, 400), "RB": (0.008, 400), "FB": (0.004, 450),
    "T": (0.013, 400), "G": (0.010, 450), "C": (0.011, 450), "OL": (0.011, 450),
    # Defense
    "EDGE": (0.022, 350), "DE": (0.020, 360), "OLB": (0.018, 380), "DT": (0.013, 400),
    "NT": (0.009, 450), "DL": (0.015, 400), "CB": (0.015, 380), "S": (0.011, 420),
    "FS": (0.011, 420), "SS": (0.011, 420), "ILB": (0.010, 420), "MLB": (0.010, 420),
    "LB": (0.010, 420), "DB": (0.010, 430),
    # Special teams (minimal)
    "K": (0.004, 300), "P": (0.002, 400), "LS": (0.000, 500),
}
DEFAULT_PRIOR = (0.0, 500)   # depth / unknown -> shrink hard to zero


def _phase(pos):
    if pos in OFF_POS:
        return "offense"
    if pos in DEF_POS:
        return "defense"
    if pos in ST_POS:
        return "special"
    return None


def _prior(pos):
    return PRIORS.get(pos, DEFAULT_PRIOR)


def _load_pandas():
    import nflreadpy as nfl
    pbp = nfl.load_pbp(seasons=[SEASON]).to_pandas()
    part = nfl.load_participation(seasons=[SEASON]).to_pandas()
    players = nfl.load_players().to_pandas()
    return pbp, part, players


def _explode(df, col):
    """Explode a ';'-separated id column into one row per (play, player_id)."""
    s = df[col].fillna("").astype(str).str.split(";")
    out = df.loc[:, ["_pid_epa", "_team"]].copy()
    out["gsis_id"] = s
    out = out.explode("gsis_id")
    out = out[out["gsis_id"].str.len() > 0]
    return out


def main():
    print(f"Loading {SEASON} pbp + participation…")
    pbp, part, players = _load_pandas()

    # Filter to run/pass plays with EPA, drop garbage time.
    pbp = pbp[pbp["play_type"].isin(["run", "pass"]) & pbp["epa"].notna()].copy()
    if "wp" in pbp.columns:
        pbp = pbp[pbp["wp"].between(*WP_RANGE)]
    pbp = pbp[pbp["posteam"].notna() & pbp["defteam"].notna()]

    part = part.rename(columns={"nflverse_game_id": "game_id"})
    m = pbp.merge(part[["game_id", "play_id", "offense_players", "defense_players"]],
                  on=["game_id", "play_id"], how="inner")
    print(f"  {len(m)} competitive plays with participation.")

    # Opponent adjustment: remove the opponent unit's baseline so facing a
    # strong/weak opponent doesn't distort a player's on/off split.
    league_mean = m["epa"].mean()
    off_base = m.groupby("posteam")["epa"].mean()   # a team's offensive baseline
    def_base = m.groupby("defteam")["epa"].mean()   # a team's defensive baseline (epa allowed)
    m["adj_off"] = m["epa"] - (m["defteam"].map(def_base) - league_mean)
    m["adj_def"] = m["epa"] - (m["posteam"].map(off_base) - league_mean)

    # gsis_id -> position / name
    pos_map = players.set_index("gsis_id")["position"].to_dict() if "gsis_id" in players.columns else {}
    name_col = "display_name" if "display_name" in players.columns else (
        "full_name" if "full_name" in players.columns else None)
    name_map = players.set_index("gsis_id")[name_col].to_dict() if name_col else {}

    records = {}

    def _accumulate(players_col, team_col, adj_col, phase, sign):
        """sign=+1 offense (on-off), -1 defense (off-on)."""
        sub = m[[players_col, team_col, adj_col]].rename(
            columns={team_col: "_team", adj_col: "_pid_epa"})
        team_tot = sub.groupby("_team")["_pid_epa"].agg(["sum", "count"])
        ex = _explode(sub.rename(columns={players_col: players_col}), players_col)
        on = ex.groupby("gsis_id").agg(on_sum=("_pid_epa", "sum"),
                                       on_n=("_pid_epa", "count"),
                                       team=("_team", lambda s: s.mode().iloc[0]))
        for gid, r in on.iterrows():
            team = r["team"]
            if team not in team_tot.index:
                continue
            on_n, on_sum = r["on_n"], r["on_sum"]
            off_n = team_tot.loc[team, "count"] - on_n
            off_sum = team_tot.loc[team, "sum"] - on_sum
            if on_n < MIN_ON or off_n < 1:
                continue
            on_mean = on_sum / on_n
            off_mean = off_sum / off_n
            raw = sign * (on_mean - off_mean)   # +: team worse without player
            records[(gid, phase)] = {"gsis_id": gid, "phase": phase,
                                     "on_n": int(on_n), "off_n": int(off_n),
                                     "raw_impact": raw}

    _accumulate("offense_players", "posteam", "adj_off", "offense", +1)
    _accumulate("defense_players", "defteam", "adj_def", "defense", -1)

    # Build output with position, phase filter, and Bayesian shrinkage.
    rows = []
    for (gid, phase), rec in records.items():
        pos = pos_map.get(gid)
        if pos == "QB":
            continue   # QB handled by daily_2's starting_qb mechanism
        if _phase(pos) != phase:
            continue   # only keep a player's natural phase
        prior_epa, K = _prior(pos)
        n_on, n_off = rec["on_n"], rec["off_n"]
        # Effective sample size of an on/off DIFFERENCE. For a starter (on>>off)
        # this ≈ off_n (the limiting sample); for a backup (off>>on) it ≈ on_n.
        n_eff = (n_on * n_off) / (n_on + n_off)
        raw = max(-RAW_CLAMP, min(RAW_CLAMP, rec["raw_impact"]))
        w = n_eff / (n_eff + K)
        shrunk = w * raw + (1 - w) * prior_epa
        rows.append({
            "gsis_id": gid,
            "player": name_map.get(gid, ""),
            "position": pos,
            "phase": phase,
            "on_n": rec["on_n"],
            "off_n": n_off,
            "raw_impact": round(rec["raw_impact"], 4),
            "shrunk_impact": round(shrunk, 4),
        })

    out = pd.DataFrame(rows).sort_values("shrunk_impact", ascending=False)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"\n✓ wrote {OUT_PATH} — {len(out)} players")
    print(out.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
