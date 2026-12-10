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

USAGE:
    python src/evaluate/week_noise.py              # (re)score every finished GW this season
    python src/evaluate/week_noise.py --gw 12      # one gameweek (tuesday.py calls update(gw) itself)
    python src/evaluate/week_noise.py --rebuild-ref
OUTPUT (updated 2026-12-03):
    data/reports/week_noise.csv             one line per gameweek (re-running a GW replaces its line;
                                            scored_at = when it was scored)
    data/reports/week_noise_ref_2025-26.csv 2025-26 per-GW scores, the reference for percentiles
                                            (built once, ~1 min, if missing)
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
    return pd.DataFrame(out)


CURRENT = "2026-27"
REF_PATH = os.path.join(OUT_DIR, "week_noise_ref_2025-26.csv")
LOG_PATH = os.path.join(OUT_DIR, "week_noise.csv")
COLS = ["gameweek", "upset_z", "upset_pct", "n_upsets", "points_err_ratio", "rank_corr", "biggest_upset", "scored_at"]


def load_ref(rebuild=False):
    if rebuild or not os.path.exists(REF_PATH):
        print("Building the 2025-26 reference (one-off, ~1 min) ...")
        os.makedirs(OUT_DIR, exist_ok=True)
        score_season("2025-26").round(4).to_csv(REF_PATH, index=False)
    return pd.read_csv(REF_PATH)


def _load_current():
    gw = pd.read_parquet(os.path.join(PROC, "player_gw.parquet"))
    return gw, ts.load_team_fixtures(), ts.last_season_prior()


def score_gw(t, ref, data=None):
    """One line for gameweek t of this season."""
    gw, tf, prior = data or _load_current()
    tm = ts.fit(tf, t, prior=prior, carry=ts.CARRY)
    tf_t = tf[tf.gameweek == t]
    m = match_upsets(tm, tf_t)
    pn = points_noise(gw, t, ts.predict_fixtures(tm, tf_t))
    return dict(gameweek=t, upset_z=round(m["upset_z"], 2),
                upset_pct=round(float((ref.upset_z < m["upset_z"]).mean() * 100)),
                n_upsets=m["n_upsets"], points_err_ratio=round(pn["rmse_all"] / ref.rmse_all.mean(), 2),
                rank_corr=round(pn["spearman"], 2), biggest_upset=m["biggest_upset"],
                scored_at=datetime.now().strftime("%Y-%m-%d %H:%M"))


def _write(rows):
    old = pd.read_csv(LOG_PATH) if os.path.exists(LOG_PATH) else pd.DataFrame(columns=COLS)
    new = pd.DataFrame(rows)[COLS]
    keep = old[~old.gameweek.isin(new.gameweek)]
    out = (pd.concat([keep, new]) if len(keep) else new).sort_values("gameweek")
    os.makedirs(OUT_DIR, exist_ok=True)
    out.to_csv(LOG_PATH, index=False)


def fmt(r):
    return (f"upset z {r['upset_z']:+.2f} ({r['upset_pct']}th pct vs 2025-26), {r['n_upsets']} upsets, "
            f"points error x{r['points_err_ratio']:.2f}, rank corr {r['rank_corr']:.2f} (normal ~0.57), "
            f"biggest upset {r['biggest_upset']}")


def update(t):
    """Score gameweek t and write/replace its line in week_noise.csv. Returns the line (dict)."""
    row = score_gw(t, load_ref())
    _write([row])
    return row


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int)
    ap.add_argument("--rebuild-ref", action="store_true")
    a = ap.parse_args()
    ref = load_ref(a.rebuild_ref)
    data = _load_current()
    tf = data[1]
    done = tf[tf.finished].groupby("gameweek").size()
    finished = [g for g in done.index if done[g] == (tf.gameweek == g).sum() and g <= data[0].gameweek.max()]
    gws = [a.gw] if a.gw else [g for g in finished if g > MIN_HISTORY]
    rows = [score_gw(t, ref, data) for t in gws]
    _write(rows)
    pd.set_option("display.width", 250)
    print(pd.read_csv(LOG_PATH).to_string(index=False))
    print(f"\nSaved {LOG_PATH}")


if __name__ == "__main__":
    main()
