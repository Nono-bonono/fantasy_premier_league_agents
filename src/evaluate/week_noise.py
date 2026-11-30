"""
week_noise.py - how noisy / upset-heavy was each gameweek? A gauge only; it does not feed any choices.

Created 2026-11-30. Read-only on all existing data; writes one new timestamped CSV.

TWO SCORES PER GAMEWEEK (each model sees only gameweeks < t, as in backtest.py)
1. Match upsets (results), from the Poisson team model's pre-match P(home win / draw / away win):
     surprise  = -log P(actual result)            (70% favourite wins: 0.36; 15% away win: 1.90)
     expected  = entropy of the model's own probabilities (the surprise it expects on average)
     upset_index = sum over matches of (surprise - expected)     > 0: more upsets than the model expected
     upset_z     = upset_index / its standard deviation under the model (~N(0,1) if the model is right)
     n_upsets    = results the model gave under 25%
2. FPL points noise, from m5 (the optimiser's model) vs actual total_points:
     rmse_all    = RMSE over every player with a fixture (single-fixture players only; DGW rows skipped)
     rmse_played = RMSE over players who played (minutes > 0)
     spearman    = rank correlation predicted vs actual (players with an appearance history)
     rmse_ratio  = rmse_all / 2025-26 average     (1.3 = 30% noisier than a normal week)
Percentiles (pct_*) are against the 2025-26 weeks, oriented so HIGH = NOISIER.

USAGE:  python src/evaluate/week_noise.py
OUTPUT: data/reports/week_noise_<date>_<HHMM>.csv  (both seasons, one row per gameweek)
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from models.baseline import predict  # noqa: E402
import models.team_strength as ts  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PROC = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "data", "reports")
MIN_HISTORY = 3
UPSET_P = 0.25
MODEL = "m5_team_model"


def match_upsets(tm, tf_t):
    """One row per match (home side), with the model's probabilities and the actual result."""
    home = tf_t[tf_t.was_home.astype(bool) & tf_t.finished].copy()
    p = ts.predict_fixtures(tm, home)
    probs = p[["p_win", "p_draw", "p_loss"]].to_numpy()
    probs = probs / probs.sum(1, keepdims=True)
    res = np.select([home.team_score.to_numpy() > home.opponent_score.to_numpy(),
                     home.team_score.to_numpy() == home.opponent_score.to_numpy()], [0, 1], 2)
    p_act = probs[np.arange(len(res)), res]
    logp = np.log(probs)
    ent = -(probs * logp).sum(1)
    var = (probs * logp ** 2).sum(1) - ent ** 2
    surprise = -np.log(p_act)
    i = int(np.argmin(p_act)) if len(p_act) else None
    biggest = (f"{home.team.iloc[i]} {int(home.team_score.iloc[i])}-{int(home.opponent_score.iloc[i])} "
               f"{home.opponent.iloc[i]} (p={p_act[i]:.2f})") if i is not None else ""
    idx = (surprise - ent).sum()
    return dict(n_matches=len(res), upset_index=idx, upset_z=idx / np.sqrt(var.sum()) if len(res) else np.nan,
                mean_surprise=surprise.mean(), n_upsets=int((p_act < UPSET_P).sum()), biggest_upset=biggest)


def points_noise(gw, t, team_preds):
    rows = gw[gw.gameweek == t]
    single = rows.groupby("player_id").filter(lambda d: len(d) == 1)
    actual = single[["player_id", "opponent", "was_home", "total_points", "minutes"]]
    pred = predict(gw, t, actual, team_preds=team_preds).merge(
        actual[["player_id", "total_points", "minutes"]], on="player_id")
    err = pred[MODEL] - pred.total_points
    played = pred.minutes > 0
    elig = pred[pred.has_history & (pred.n_apps > 0)]
    return dict(n_players=len(pred), rmse_all=np.sqrt((err ** 2).mean()),
                rmse_played=np.sqrt((err[played] ** 2).mean()),
                spearman=elig[MODEL].rank().corr(elig.total_points.rank()))


def score_season(season):
    if season == "2025-26":
        gw = pd.read_parquet(os.path.join(PROC, "player_gw_2025-26.parquet"))
        tf, prior, carry = ts.last_season_team_fixtures(), None, 0.0
    else:
        gw = pd.read_parquet(os.path.join(PROC, "player_gw.parquet"))
        tf, prior, carry = ts.load_team_fixtures(), ts.last_season_prior(), ts.CARRY
    done = tf[tf.finished].groupby("gameweek").size()
    allg = tf.groupby("gameweek").size()
    last = max(g for g in done.index if done[g] == allg[g] and g <= gw.gameweek.max())
    out = []
    for t in range(MIN_HISTORY + 1, last + 1):
        tm = ts.fit(tf, t, prior=prior, carry=carry)
        tf_t = tf[tf.gameweek == t]
        team_preds = ts.predict_fixtures(tm, tf_t)
        out.append(dict(season=season, gameweek=t, **match_upsets(tm, tf_t), **points_noise(gw, t, team_preds)))
        print(f"  {season} GW{t} done", flush=True)
    return pd.DataFrame(out)


def pct(ref, x, higher_is_noisier=True):
    ref = ref.dropna().to_numpy()
    p = (ref[:, None] < x.to_numpy()[None, :]).mean(0) * 100
    return p if higher_is_noisier else 100 - p


def main():
    df = pd.concat([score_season("2025-26"), score_season("2026-27")], ignore_index=True)
    ref = df[df.season == "2025-26"]
    df["rmse_ratio"] = df.rmse_all / ref.rmse_all.mean()
    df["pct_upset"] = pct(ref.upset_z, df.upset_z)
    df["pct_rmse"] = pct(ref.rmse_all, df.rmse_all)
    df["pct_rank_breakdown"] = pct(ref.spearman, df.spearman, higher_is_noisier=False)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"week_noise_{datetime.now():%Y-%m-%d_%H%M}.csv")
    df.round(3).to_csv(path, index=False)

    cols = ["gameweek", "upset_index", "upset_z", "n_upsets", "rmse_ratio", "spearman",
            "pct_upset", "pct_rmse", "pct_rank_breakdown", "biggest_upset"]
    pd.set_option("display.width", 250)
    print("\n2025-26 reference (mean / sd):")
    print(ref[["upset_z", "n_upsets", "rmse_all", "spearman"]].agg(["mean", "std"]).round(3).to_string())
    print("\nThis season:")
    print(df[df.season == "2026-27"][cols].round(2).to_string(index=False))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
