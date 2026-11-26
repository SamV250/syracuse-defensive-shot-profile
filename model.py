"""Shot-quality model: P(make) from location/type/context + shrunk shooter skill.

Leakage controls (each has a regression test):
  * Shooter skill is computed from TRAINING observations only (leave-own-game-out inside training;
    training-only totals for held-out rows).
  * Court geometry (hoop, arc, corner line -> distance/region features) is RE-FITTED on each training
    split and applied to the held-out rows, so held-out shot locations never inform the calibration.
  * Constant-rate baselines use the training split's make rate only.
  * Chronological blocks are cut on calendar days and asserted strictly: train.day.max() < test.day.min().
Validation schemes: (a) 5-fold CV grouped by game, (b) forward-chaining chronological blocks,
(c) train on 2025-26 / test on 2026-27. Models are trained only on shots NOT defended by Syracuse, so
shots against Syracuse are always out-of-sample.

Run: python3 model.py  -> outputs/model_metrics.csv, calibration*.csv, results.json["model"]
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

import config as C
import features as F
import geometry as G
import results


def make_model():
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=24,
                                          min_samples_leaf=60, l2_regularization=1.0,
                                          random_state=C.RANDOM_SEED)


class SkillTable:
    """Shrunk make-rate per shooter, fitted ONLY on `train`."""

    def __init__(self, train, k=C.SHOOTER_PRIOR_ATTEMPTS):
        self.k, self.p0 = k, float(train.made_i.mean())
        self.tot = train.groupby("shooter_id").made_i.agg(["sum", "count"])
        self.per_game = train.groupby(["shooter_id", "game_id"]).made_i.agg(["sum", "count"])

    def apply(self, df, leave_own_game_out):
        s = df.shooter_id.map(self.tot["sum"]).fillna(0).to_numpy(float)
        c = df.shooter_id.map(self.tot["count"]).fillna(0).to_numpy(float)
        if leave_own_game_out:
            pg = self.per_game.reindex(pd.MultiIndex.from_arrays([df.shooter_id, df.game_id])).fillna(0).to_numpy(float)
            s, c = s - pg[:, 0], c - pg[:, 1]
        return (s + self.k * self.p0) / (c + self.k)


class Fold:
    """Everything learned from one training split: geometry, shooter skill, and the two models."""

    def __init__(self, geo, skill, full, loc, base_rate):
        self.geo, self.skill, self.full, self.loc, self.base_rate = geo, skill, full, loc, base_rate


def fit_fold(train, refit_geometry=True):
    geo = G.fit(train) if refit_geometry else None
    tr = F.relabel(train, geo) if refit_geometry else train
    sk = SkillTable(tr)
    tr = tr.assign(shooter_rate=sk.apply(tr, leave_own_game_out=True))
    full = make_model().fit(tr[F.FULL], tr.made_i)
    loc = make_model().fit(tr[F.LOC], tr.made_i)
    return Fold(geo, sk, full, loc, float(train.made_i.mean()))


def predict(fold, df):
    d = F.relabel(df, fold.geo) if fold.geo is not None else df
    d = d.assign(shooter_rate=fold.skill.apply(d, leave_own_game_out=False))
    return fold.full.predict_proba(d[F.FULL])[:, 1], fold.loc.predict_proba(d[F.LOC])[:, 1]


def grouped_cv(B, extra=None, n_splits=5, refit_geometry=True):
    """Out-of-fold predictions for B (grouped by game). If `extra` is given (e.g. Syracuse-defended shots),
    also returns fold-averaged predictions for it, so both sets use identical models.
    Returns (oof_full, oof_loc, extra_full, extra_loc, oof_const)."""
    oof_full, oof_loc, oof_const = np.zeros(len(B)), np.zeros(len(B)), np.zeros(len(B))
    ex_full = np.zeros(len(extra)) if extra is not None else None
    ex_loc = np.zeros(len(extra)) if extra is not None else None
    for tr, te in GroupKFold(n_splits).split(B, groups=B.game_id):
        assert set(B.game_id.iloc[tr]).isdisjoint(B.game_id.iloc[te])
        fold = fit_fold(B.iloc[tr], refit_geometry)
        oof_full[te], oof_loc[te] = predict(fold, B.iloc[te])
        oof_const[te] = fold.base_rate                       # training-fold make rate only
        if extra is not None:
            a, b = predict(fold, extra)
            ex_full += a / n_splits
            ex_loc += b / n_splits
    return oof_full, oof_loc, ex_full, ex_loc, oof_const


def _metrics(y, p):
    return dict(logloss=log_loss(y, p), brier=brier_score_loss(y, p), auc=roc_auc_score(y, p), n=len(y))


def _const_metrics(y, p):
    return dict(logloss=log_loss(y, p), brier=brier_score_loss(y, p), auc=0.5, n=len(y))


def chronological(B, refit_geometry=True, n_blocks=5):
    """Forward-chaining: train on all earlier blocks, test on the next. Returns y, p_full, p_loc, p_const."""
    blk = F.game_blocks(B, n_blocks).to_numpy()
    ys, pf, pl, pc = [], [], [], []
    for b in range(1, blk.max() + 1):
        tr, te = B[blk < b], B[blk == b]
        assert tr.day.max() < te.day.min(), "chronological split: a training day is not strictly before every test day"
        assert set(tr.game_id).isdisjoint(te.game_id)
        fold = fit_fold(tr, refit_geometry)
        a, l = predict(fold, te)
        ys.append(te.made_i.to_numpy()); pf.append(a); pl.append(l); pc.append(np.full(len(te), fold.base_rate))
    return tuple(map(np.concatenate, (ys, pf, pl, pc)))


def evaluate(B):
    rows, preds = {}, {}
    # (a) grouped random CV (constant baseline is the TRAINING-fold rate)
    of, ol, _, _, oc = grouped_cv(B)
    rows["grouped_cv/constant"] = _const_metrics(B.made_i, oc)
    rows["grouped_cv/location"] = _metrics(B.made_i, ol)
    rows["grouped_cv/location+shooter"] = _metrics(B.made_i, of)
    preds["grouped_cv"] = (B.made_i.to_numpy(), of)
    # (b) forward-chaining, geometry refit on each training span
    y, pf, pl, pc = chronological(B, refit_geometry=True)
    rows["chronological/constant"] = _const_metrics(y, pc)
    rows["chronological/location"] = _metrics(y, pl)
    rows["chronological/location+shooter"] = _metrics(y, pf)
    preds["chronological"] = (y, pf)
    # quantify the remaining transductive preprocessing: same split with geometry fitted on ALL data
    y2, pf2, pl2, _ = chronological(B, refit_geometry=False)
    rows["chronological_global_geometry/location+shooter"] = _metrics(y2, pf2)
    # (c) season split
    tr, te = B[B.season == C.SEASONS[0]], B[B.season == C.SEASONS[1]]
    assert tr.day.max() < te.day.min()
    fold = fit_fold(tr)
    a, l = predict(fold, te)
    rows["season_split/constant"] = _const_metrics(te.made_i, np.full(len(te), fold.base_rate))
    rows["season_split/location"] = _metrics(te.made_i, l)
    rows["season_split/location+shooter"] = _metrics(te.made_i, a)
    preds["season_split"] = (te.made_i.to_numpy(), a)
    return pd.DataFrame(rows).T, preds


def calibration(y, p, bins=10):
    d = pd.DataFrame(dict(y=y, p=p))
    d["bin"] = pd.qcut(d.p, bins, labels=False, duplicates="drop")
    return d.groupby("bin").agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size"))


def main():
    df, geo, gt, meta = F.load_analysis()
    B = df[df.xy_valid & ~df.vs_syr].reset_index(drop=True)   # coordinate-valid venues only
    print(f"baseline FGA (not defended by Syracuse): {len(B)} in {B.game_id.nunique()} games")
    metrics, preds = evaluate(B)
    print(metrics.round(4).to_string())
    C.OUT.mkdir(exist_ok=True)
    metrics.to_csv(C.OUT / "model_metrics.csv")
    for name, (y, p) in preds.items():
        calibration(y, p).to_csv(C.OUT / f"calibration_{name}.csv")
    cal = calibration(*preds["chronological"])
    out = {k: {c: float(v) for c, v in r.items()} for k, r in metrics.to_dict("index").items()}
    out["calibration_chronological_max_abs_gap"] = float((cal.pred - cal.actual).abs().max())
    out["transductive_geometry_logloss_diff"] = float(
        metrics.loc["chronological_global_geometry/location+shooter", "logloss"] - metrics.loc["chronological/location+shooter", "logloss"])
    out["n_baseline_fga"] = int(len(B)); out["n_baseline_games"] = int(B.game_id.nunique())
    results.update("model", out)


if __name__ == "__main__":
    main()
