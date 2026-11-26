"""Expected-points shot model + Syracuse-defense effect.

Baseline model is trained ONLY on shots against non-Syracuse defenses, so any systematic
over/under-performance of shots against Syracuse is the "zone effect" (shot-making) and any
difference in shot mix is the "shot-selection effect".

Run: python3 model.py   -> prints results, writes outputs/*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

SYR = "183"
HOOP = (25.0, 2.75)  # fitted from the three-point arc
K_SHOOTER = 60       # shrinkage prior strength (attempts) for shooter skill
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


def load():
    df = pd.read_parquet("data/shots_acc.parquet")
    extra = Path("data/shots_extra.parquet")
    if extra.exists():  # opponents' other games (fetch_extra.py); disjoint game ids by construction
        e = pd.read_parquet(extra)
        df = pd.concat([df, e[~e.game_id.isin(set(df.game_id))]], ignore_index=True)
    return featurize(df)


def featurize(df):
    df = df[df.x.notna() & (df.x > -1000)]
    df = df[df.type.isin(["JumpShot", "LayUpShot", "DunkShot", "TipShot"])]
    df = df[df.pts_att.isin([2, 3]) & (df.y >= 0) & (df.y < 47) & df.shooter_id.notna()].copy()
    df["made"] = df.made.astype(int)
    dx, dy = df.x - HOOP[0], df.y - HOOP[1]
    df["dist"] = np.hypot(dx, dy)
    df["angle"] = np.degrees(np.arctan2(np.abs(dx), dy.clip(lower=0.01)))
    df["xc"] = (df.x - 25).abs()
    df["corner3"] = ((df.pts_att == 3) & (df.y < 9)).astype(int)
    df["is3"] = (df.pts_att == 3).astype(int)
    df["period"] = df.period.clip(upper=3)
    df["type_code"] = df.type.astype("category").cat.codes
    df["vs_syr"] = (df.def_team_id == SYR)
    df["region"] = np.select(
        [df.dist < 5, (df.dist >= 5) & (df.pts_att == 2) & (df.dist < 11),
         (df.pts_att == 2), df.corner3 == 1],
        ["rim", "paint", "midrange", "corner3"], default="above_break3")
    return df.reset_index(drop=True)


def add_shooter_skill(df, base_mask):
    """Leave-one-game-out shrunk shooter make-rate, from baseline shots only."""
    b = df[base_mask]
    p0 = b.made.mean()
    tot = b.groupby("shooter_id").made.agg(["sum", "count"])
    per_game = b.groupby(["shooter_id", "game_id"]).made.agg(["sum", "count"])
    s = df.shooter_id.map(tot["sum"]).fillna(0).to_numpy(float)
    c = df.shooter_id.map(tot["count"]).fillna(0).to_numpy(float)
    idx = pd.MultiIndex.from_arrays([df.shooter_id, df.game_id])
    pg = per_game.reindex(idx).fillna(0).to_numpy(float)
    s, c = s - pg[:, 0], c - pg[:, 1]
    df["shooter_rate"] = (s + K_SHOOTER * p0) / (c + K_SHOOTER)
    df["shooter_att"] = c
    return df


LOC = ["dist", "angle", "xc", "x", "y", "corner3", "is3", "type_code", "period"]
FULL = LOC + ["shooter_rate"]


def model():
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=24,
                                          min_samples_leaf=60, l2_regularization=1.0,
                                          random_state=0)


def main():
    df = load()
    base = ~df.vs_syr
    df = add_shooter_skill(df, base)
    print(f"shots: {len(df)}  baseline: {base.sum()}  vs Syracuse: {(~base).sum()} "
          f"({df[~base].game_id.nunique()} games)")

    # ---- out-of-fold evaluation on baseline games (grouped by game) ----
    B = df[base].reset_index(drop=True)
    res = {}
    for name, feats in [("constant", None), ("location", LOC), ("location+shooter", FULL)]:
        oof = np.zeros(len(B))
        for tr, te in GroupKFold(5).split(B, groups=B.game_id):
            if feats is None:
                oof[te] = B.made.iloc[tr].mean()
            else:
                m = model().fit(B.loc[tr, feats], B.made.iloc[tr])
                oof[te] = m.predict_proba(B.loc[te, feats])[:, 1]
        res[name] = dict(logloss=log_loss(B.made, oof), brier=brier_score_loss(B.made, oof),
                         auc=roc_auc_score(B.made, oof) if feats else 0.5)
        if name == "location+shooter":
            B["p_oof"] = oof
    print("\nHeld-out game performance (5-fold grouped by game):")
    print(pd.DataFrame(res).T.round(4))
    B["dec"] = pd.qcut(B.p_oof, 10, labels=False, duplicates="drop")
    cal = B.groupby("dec").agg(pred=("p_oof", "mean"), actual=("made", "mean"), n=("made", "size"))
    print("\nCalibration by decile:\n", cal.round(3))
    pd.DataFrame(res).T.to_csv(OUT / "model_metrics.csv")
    cal.to_csv(OUT / "calibration.csv")

    # ---- fit on all baseline, score Syracuse-defended shots ----
    final = model().fit(df.loc[base, FULL], df.loc[base, "made"])
    S = df[~base].copy()
    S["p"] = final.predict_proba(S[FULL])[:, 1]
    # location-only model for the shot-mix decomposition
    loc_only = model().fit(df.loc[base, LOC], df.loc[base, "made"])
    df["p_loc"] = loc_only.predict_proba(df[LOC])[:, 1]
    S["p_loc"] = df.loc[~base, "p_loc"].to_numpy()
    S["xpts"] = S.p * S.pts_att
    S["pts"] = S.made * S.pts_att
    df.loc[base, "p_full_oof"] = B.p_oof.to_numpy()  # B preserves df[base] order
    Bf = df[base].copy()
    Bf["xpts_loc"] = Bf.p_loc * Bf.pts_att
    S["xpts_loc"] = S.p_loc * S.pts_att
    Bf["pts"] = Bf.made * Bf.pts_att
    Bf["xpts"] = Bf.p_full_oof * Bf.pts_att

    # ---- zone effect: bootstrap over games ----
    games = S.game_id.unique()
    g = S.groupby("game_id").agg(n=("made", "size"), pts=("pts", "sum"), xpts=("xpts", "sum"),
                                 xloc=("xpts_loc", "sum"))
    boots = []
    for _ in range(4000):
        samp = g.loc[rng.choice(games, len(games))]
        boots.append((samp.pts.sum() - samp.xpts.sum()) / samp.n.sum())
    eff = (S.pts.sum() - S.xpts.sum()) / len(S)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\n=== Syracuse defense ({len(S)} FGA, {len(games)} games) ===")
    print(f"actual PPS {S.pts.mean():.3f} | expected PPS (shooter-adjusted) {S.xpts.mean():.3f}")
    print(f"shot-making effect: {eff:+.3f} pts/shot  (95% CI {lo:+.3f}, {hi:+.3f})")
    print(f"  = {eff*100:+.1f} pts per 100 FGA")

    # shot-selection effect: expected PPS on location alone vs. baseline average
    sel = S.xpts_loc.mean() - Bf.xpts_loc.mean()
    base_mean = Bf.xpts_loc.mean()
    sboots = []
    for _ in range(4000):
        samp = g.loc[rng.choice(games, len(games))]
        sboots.append(samp.xloc.sum() / samp.n.sum() - base_mean)
    slo, shi = np.percentile(sboots, [2.5, 97.5])
    print(f"shot-selection effect (location mix only): {sel:+.3f} pts/shot "
          f"(95% CI {slo:+.3f}, {shi:+.3f}); Syr opp {S.xpts_loc.mean():.3f} "
          f"vs others {base_mean:.3f}")

    # ---- by region ----
    rows = []
    for r in ["rim", "paint", "midrange", "corner3", "above_break3"]:
        s, b = S[S.region == r], Bf[Bf.region == r]
        rows.append(dict(region=r,
                         share_vs_syr=len(s) / len(S), share_others=len(b) / len(Bf),
                         fg_vs_syr=s.made.mean(), fg_others=b.made.mean(),
                         exp_fg_vs_syr=s.p.mean(), n_syr=len(s)))
    reg = pd.DataFrame(rows).set_index("region")
    print("\nBy region (share of FGA, FG%, model-expected FG% vs Syracuse):\n",
          reg.round(3).to_string())
    reg.to_csv(OUT / "region_summary.csv")

    S.to_parquet(OUT / "syracuse_shots_scored.parquet", index=False)
    g.assign(effect_per_shot=(g.pts - g.xpts) / g.n).to_csv(OUT / "per_game_effect.csv")


if __name__ == "__main__":
    main()
