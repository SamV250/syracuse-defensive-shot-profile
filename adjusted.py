"""Opponent-adjusted Syracuse zone effects via a paired (within-team) comparison.

For every team that faced Syracuse, the counterfactual is that SAME team's shots against all
other defenses. Effects are averaged over Syracuse-faced shots (each team weighted by how many
shots it took against Syracuse), so offensive identity/strength is held fixed.

  shot-selection effect : mean location-xPts/shot vs Syracuse  -  same teams elsewhere
  shot-making effect    : mean (actual - shooter-adjusted expected) pts/shot vs Syracuse
                          minus the same teams' mean elsewhere (out-of-fold)
  adjusted tilt         : region share vs Syracuse / same teams' region share elsewhere

Bootstrap: resample Syracuse games (clusters); team baselines recomputed inside each draw's
weights. Run: python3 adjusted.py  -> prints results, writes outputs/adjusted_*.csv
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import model

MIN_OTHER = 150  # a team needs this many non-Syracuse shots to be used as its own control
REGIONS = ["rim", "paint", "midrange", "corner3", "above_break3"]
rng = np.random.default_rng(2)


def main():
    df = model.load()
    base = ~df.vs_syr
    df = model.add_shooter_skill(df, base)
    B = df[base].reset_index(drop=True)

    # out-of-fold predictions for baseline shots; full-fit predictions for Syracuse-faced shots
    oof_loc, oof_full = np.zeros(len(B)), np.zeros(len(B))
    for tr, te in GroupKFold(5).split(B, groups=B.game_id):
        oof_loc[te] = model.model().fit(B.loc[tr, model.LOC], B.made.iloc[tr]).predict_proba(B.loc[te, model.LOC])[:, 1]
        oof_full[te] = model.model().fit(B.loc[tr, model.FULL], B.made.iloc[tr]).predict_proba(B.loc[te, model.FULL])[:, 1]
    B["p_loc"], B["p_full"] = oof_loc, oof_full
    S = df[~base].copy()
    S["p_loc"] = model.model().fit(B[model.LOC], B.made).predict_proba(S[model.LOC])[:, 1]
    S["p_full"] = model.model().fit(B[model.FULL], B.made).predict_proba(S[model.FULL])[:, 1]
    for d in (B, S):
        d["pts"] = d.made * d.pts_att
        d["xloc"] = d.p_loc * d.pts_att
        d["xfull"] = d.p_full * d.pts_att
        d["make_resid"] = d.pts - d.xfull

    # per-team baselines from their non-Syracuse games
    tb = B.groupby("team_id").agg(n=("pts", "size"), xloc=("xloc", "mean"), resid=("make_resid", "mean"))
    for r in REGIONS:
        tb[f"sh_{r}"] = B[B.region == r].groupby("team_id").size().reindex(tb.index).fillna(0) / tb.n
    ok = tb[tb.n >= MIN_OTHER].index
    S = S[S.team_id.isin(ok)].copy()
    print(f"teams with enough other-game data: {len(ok.intersection(S.team_id.unique()))} "
          f"({len(S)} of the Syracuse-faced shots, {S.game_id.nunique()} games)")

    S = S.join(tb[["xloc", "resid"]].rename(columns={"xloc": "team_xloc", "resid": "team_resid"}), on="team_id")
    for r in REGIONS:
        S[f"cf_{r}"] = S.team_id.map(tb[f"sh_{r}"])
        S[f"is_{r}"] = (S.region == r).astype(float)

    def stats(d):
        n = len(d)
        sel = (d.xloc - d.team_xloc).sum() / n
        mk = (d.make_resid - d.team_resid).sum() / n
        shr = np.array([d[f"is_{r}"].sum() / n for r in REGIONS])
        cf = np.array([d[f"cf_{r}"].mean() for r in REGIONS])
        return sel, mk, shr, cf

    sel, mk, shr, cf = stats(S)
    games = S.game_id.unique()
    by = {g: d for g, d in S.groupby("game_id")}
    boots = []
    for _ in range(3000):
        d = pd.concat([by[g] for g in rng.choice(games, len(games))])
        s_, m_, sh_, cf_ = stats(d)
        boots.append((s_, m_, *(sh_ / cf_)))
    boots = np.array(boots)
    ci = lambda i: np.percentile(boots[:, i], [2.5, 97.5])

    print("\nOpponent-adjusted (paired within team):")
    print(f"  shot-selection effect: {sel:+.3f} pts/shot  95% CI {ci(0)[0]:+.3f}, {ci(0)[1]:+.3f}")
    print(f"  shot-making effect:    {mk:+.3f} pts/shot  95% CI {ci(1)[0]:+.3f}, {ci(1)[1]:+.3f}")
    tilt = shr / cf
    rows = [dict(region=r, share_vs_syr=shr[i], share_same_teams_elsewhere=cf[i], adj_tilt=tilt[i],
                 tilt_lo=ci(2 + i)[0], tilt_hi=ci(2 + i)[1]) for i, r in enumerate(REGIONS)]
    reg = pd.DataFrame(rows).set_index("region")
    print("\nAdjusted tilt by region (share vs Syracuse / same teams elsewhere):")
    print(reg.round(3).to_string())
    reg.to_csv("outputs/adjusted_tilt.csv")
    pd.DataFrame([dict(selection=sel, sel_lo=ci(0)[0], sel_hi=ci(0)[1],
                       making=mk, mk_lo=ci(1)[0], mk_hi=ci(1)[1], n_shots=len(S),
                       n_games=len(games))]).to_csv("outputs/adjusted_effects.csv", index=False)


if __name__ == "__main__":
    main()
