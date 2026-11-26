"""Opponent-adjusted Syracuse defensive shot profile (paired, team-season control).

Question: do opponents take / make different shots against Syracuse than THE SAME TEAM, IN THE SAME
SEASON, takes / makes against everyone else?  (No claim about scheme: the data carries no zone/man label.)

Per Syracuse-faced shot the counterfactual is that team-season's own non-Syracuse record:
  selection effect : model location-xPts of the shot  - team-season mean location-xPts elsewhere
  making effect    : (actual pts - model expected pts incl. shooter skill) - team-season mean residual elsewhere
  tilt (region r)  : share of Syracuse-faced FGA in r / the same teams' share elsewhere (weighted by shots)
  region making    : like making effect within one region (baseline shrunk toward 0, k=25)

Predictions are out-of-fold and use fold-safe shooter skill (model.grouped_cv). Uncertainty is a NESTED
bootstrap: Syracuse games are resampled AND each opponent team-season's baseline games are resampled,
so baseline noise is included. Joint draws of every statistic (incl. all five tilts together) are saved
to outputs/adjusted_tilt_draws.csv so downstream code can propagate the correlation.

Run: python3 adjusted.py
"""
import numpy as np
import pandas as pd

import config as C
import features as F
import model as M
import results

R = C.REGIONS
NR = len(R)
K_REG_RESID = 25
COLS = ["n", "xloc", "resid"] + [f"c_{r}" for r in R] + [f"s_{r}" for r in R]


def scored_tables():
    df, geo, gt, meta = F.load_analysis()
    B = df[~df.vs_syr].reset_index(drop=True)
    S = df[df.vs_syr].reset_index(drop=True)
    of, ol, sf, sl = M.grouped_cv(B, extra=S)
    for d, pf, pl in ((B, of, ol), (S, sf, sl)):
        d["xloc"] = pl * d.pts_att
        d["xfull"] = pf * d.pts_att
        d["resid"] = d.pts - d.xfull
    return df, B, S, geo, meta


def aggregate(d, venue):
    key = d.team_season + (np.where(d.is_home, "_H", "_A") if venue else "")
    a = pd.DataFrame({"key": key, "game_id": d.game_id, "n": 1.0, "xloc": d.xloc, "resid": d.resid})
    for r in R:
        m = (d.region == r).astype(float)
        a[f"c_{r}"] = m
        a[f"s_{r}"] = m * d.resid
    return a.groupby(["key", "game_id"]).sum().reset_index()


def stat_vector(Ssum, Bsum, valid):
    """Ssum/Bsum: (T, 13) summed aggregates per team-season key. Returns [sel, making, tilt*5, regmake*5]."""
    nS = Ssum[:, 0]
    w = nS[valid]
    tot = w.sum()
    mx, mr = Bsum[:, 1] / Bsum[:, 0], Bsum[:, 2] / Bsum[:, 0]
    sel = (Ssum[valid, 1] - nS[valid] * mx[valid]).sum() / tot
    mk = (Ssum[valid, 2] - nS[valid] * mr[valid]).sum() / tot
    shr = Ssum[valid, 3:3 + NR].sum(0) / tot
    cf = (nS[valid, None] * (Bsum[valid, 3:3 + NR] / Bsum[valid, 0:1])).sum(0) / tot
    base_r = Bsum[:, 3 + NR:3 + 2 * NR] / (Bsum[:, 3:3 + NR] + K_REG_RESID)
    num = (Ssum[valid, 3 + NR:3 + 2 * NR] - Ssum[valid, 3:3 + NR] * base_r[valid]).sum(0)
    den = Ssum[valid, 3:3 + NR].sum(0)
    return np.concatenate([[sel, mk], shr / cf, num / den])


def run_spec(Sa, Ba, min_base, rng, nboot, season=None, return_draws=False):
    if season is not None:
        Sa = Sa[Sa.key.str.contains(f"_{season}")]
        Ba = Ba[Ba.key.str.contains(f"_{season}")]
    keys = sorted(set(Sa.key) & set(Ba.key))
    kidx = {k: i for i, k in enumerate(keys)}
    Sa = Sa[Sa.key.isin(kidx)].reset_index(drop=True)
    Ba = Ba[Ba.key.isin(kidx)].reset_index(drop=True)
    T = len(keys)
    SA = Sa[COLS].to_numpy(float)
    s_ts = Sa.key.map(kidx).to_numpy()
    B_by = [Ba.loc[Ba.key == k, COLS].to_numpy(float) for k in keys]
    Bsum = np.vstack([b.sum(0) for b in B_by])
    Ssum = np.vstack([SA[s_ts == i].sum(0) for i in range(T)])
    valid = (Bsum[:, 0] >= min_base) & (Ssum[:, 0] > 0)
    assert valid.any(), "no team-season meets the baseline threshold"
    point = stat_vector(Ssum, Bsum, valid)
    draws = np.empty((nboot, len(point)))
    nS = len(SA)
    for b in range(nboot):
        idx = rng.integers(0, nS, nS)
        Sb = np.zeros((T, SA.shape[1]))
        np.add.at(Sb, s_ts[idx], SA[idx])
        Bb = np.vstack([bb[rng.integers(0, len(bb), len(bb))].sum(0) for bb in B_by])
        draws[b] = stat_vector(Sb, Bb, valid & (Sb[:, 0] > 0))
    info = dict(n_shots=int(Ssum[valid, 0].sum()), n_games=int(Sa[s_ts_valid(s_ts, valid)].game_id.nunique()),
                n_team_seasons=int(valid.sum()), n_team_seasons_dropped=int((~valid).sum()),
                share_of_syr_fga_kept=float(Ssum[valid, 0].sum() / Ssum[:, 0].sum()))
    return point, draws, info


def s_ts_valid(s_ts, valid):
    return valid[s_ts]


def ci(draws, j):
    lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
    return float(lo), float(hi)


def main():
    rng = np.random.default_rng(C.RANDOM_SEED)
    df, B, S, geo, meta = scored_tables()
    pd.concat([B, S])[["game_id", "play_id", "xfull", "xloc"]].to_parquet(C.PROCESSED / "scored_shots.parquet", index=False)
    Sa, Ba = aggregate(S, venue=False), aggregate(B, venue=False)
    SaV, BaV = aggregate(S, venue=True), aggregate(B, venue=True)
    names = ["selection", "making"] + [f"tilt_{r}" for r in R] + [f"making_{r}" for r in R]

    specs = [("main (team-season, all seasons)", Sa, Ba, C.MIN_BASELINE_SHOTS, None)]
    specs += [(f"season {C.SEASON_LABEL[s]} only", Sa, Ba, C.MIN_BASELINE_SHOTS, s) for s in C.SEASONS]
    specs += [(f"min baseline shots = {m}", Sa, Ba, m, None) for m in C.MIN_BASELINE_SENSITIVITY if m != C.MIN_BASELINE_SHOTS]
    specs += [("venue-matched baseline (team-season-home/away)", SaV, BaV, C.MIN_BASELINE_SHOTS, None)]

    rows, main_draws, main_point = [], None, None
    for label, sa, ba, mn, season in specs:
        point, draws, info = run_spec(sa, ba, mn, rng, C.N_BOOT, season)
        row = dict(spec=label, **info)
        for j, nme in enumerate(names):
            lo, hi = ci(draws, j)
            row[nme], row[f"{nme}_lo"], row[f"{nme}_hi"] = float(point[j]), lo, hi
        rows.append(row)
        print(f"{label:52s} sel {point[0]:+.3f} [{row['selection_lo']:+.3f},{row['selection_hi']:+.3f}]  "
              f"make {point[1]:+.3f} [{row['making_lo']:+.3f},{row['making_hi']:+.3f}]  "
              f"n={info['n_shots']} games={info['n_games']} teamseasons={info['n_team_seasons']}", flush=True)
        if main_draws is None:
            main_draws, main_point = draws, point
    eff = pd.DataFrame(rows)
    eff.to_csv(C.OUT / "adjusted_effects.csv", index=False)

    pd.DataFrame(main_draws, columns=names).rename_axis("draw").to_csv(C.OUT / "adjusted_tilt_draws.csv")
    # region table (main spec)
    m = eff.iloc[0]
    S_share = S.region.value_counts(normalize=True).reindex(R)
    B_share = B.region.value_counts(normalize=True).reindex(R)
    reg = pd.DataFrame({
        "share_vs_syracuse": S_share, "share_all_other_defenses": B_share,
        "adj_tilt": [m[f"tilt_{r}"] for r in R], "tilt_lo": [m[f"tilt_{r}_lo"] for r in R],
        "tilt_hi": [m[f"tilt_{r}_hi"] for r in R],
        "making_effect": [m[f"making_{r}"] for r in R], "making_lo": [m[f"making_{r}_lo"] for r in R],
        "making_hi": [m[f"making_{r}_hi"] for r in R],
        "n_syr_fga": S.region.value_counts().reindex(R)})
    reg.index.name = "region"
    # exploratory: bootstrap two-sided p-values for the five region-level making effects, Holm-adjusted
    jm = [names.index(f"making_{r}") for r in R]
    pv = np.array([max(2 * min((main_draws[:, j] <= 0).mean(), (main_draws[:, j] >= 0).mean()), 1 / C.N_BOOT) for j in jm])
    order = np.argsort(pv)
    holm = np.empty(NR)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (NR - rank) * pv[i]))
        holm[i] = run
    reg["making_p_boot"], reg["making_p_holm"] = pv, holm
    reg.to_csv(C.OUT / "adjusted_tilt.csv")

    res = dict(main={k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in m.items()},
               specs=eff.to_dict("records"), n_syr_fga_total=int(len(S)), n_syr_games_total=int(S.game_id.nunique()),
               n_baseline_fga=int(len(B)), geometry=geo)
    results.update("adjusted", res)
    print(reg.round(3).to_string())


if __name__ == "__main__":
    main()
