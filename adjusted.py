"""Opponent-adjusted Syracuse defensive shot profile (paired, team-season control).

Question: do opponents take / make different shots against Syracuse than THE SAME TEAM, IN THE SAME SEASON,
takes / makes against everyone else?  This is an association, not a causal estimate, and the data carry no
zone/man label, so nothing here says WHY a difference exists.

TWO TIERS (a release audit found Syracuse's home arena has non-comparable x,y coordinates, see validate_data):
  Tier 1 (HEADLINE, coordinate-free, all 39 Syracuse-faced games): shot category = three-point attempt /
      layup-dunk-tip / two-point jump shot, from ESPN's shot type and wording only.
        category tilt  : share of Syracuse-faced FGA in a category / the same team-seasons' share elsewhere
        selection      : category-expected points per FGA (league mean points of the category) - same team-season elsewhere
        making         : (actual pts - category-expected pts) - same team-season elsewhere
        ppa            : actual points per FGA - same team-season elsewhere  (= selection + making)
  Tier 2 (EXPLORATORY, coordinates): only games at venues passing the validity gate (the 15 games Syracuse
      played away). Region tilts and model xPts effects; underpowered, never used for scouting.

Uncertainty: NESTED bootstrap. Syracuse GAMES are resampled (shots in a game stay together) AND each opponent
team-season's baseline games are resampled; a sensitivity resamples whole opponent team-seasons. Complete joint draws
(every statistic from the same resample) are saved so downstream code keeps the correlation between categories.

Run: python3 adjusted.py
"""
import numpy as np
import pandas as pd

import config as C
import features as F
import model as M
import results

K_REG_RESID = 25


def cols_for(groups):
    return ["n", "xloc", "resid"] + [f"c_{g}" for g in groups] + [f"s_{g}" for g in groups]


def aggregate(d, venue, groups):
    """Per (team-season[+venue], game) sums. d needs: team_season, is_home, game_id, grp, xloc, resid."""
    key = d.team_season + (np.where(d.is_home, "_H", "_A") if venue else "")
    a = pd.DataFrame({"key": key, "game_id": d.game_id, "n": 1.0, "xloc": d.xloc, "resid": d.resid})
    for g in groups:
        m = (d.grp == g).astype(float)
        a[f"c_{g}"] = m
        a[f"s_{g}"] = m * d.resid
    return a.groupby(["key", "game_id"]).sum().reset_index()


def stat_vector(Ssum, Bsum, valid, nr):
    """Ssum/Bsum: (T, 3+2nr) per team-season sums. Returns [selection, making, ppa, tilt*nr, group-making*nr]."""
    nS = Ssum[:, 0]
    tot = nS[valid].sum()
    mx, mr = Bsum[:, 1] / Bsum[:, 0], Bsum[:, 2] / Bsum[:, 0]
    sel = (Ssum[valid, 1] - nS[valid] * mx[valid]).sum() / tot
    mk = (Ssum[valid, 2] - nS[valid] * mr[valid]).sum() / tot
    shr = Ssum[valid, 3:3 + nr].sum(0) / tot
    cf = (nS[valid, None] * (Bsum[valid, 3:3 + nr] / Bsum[valid, 0:1])).sum(0) / tot
    base_r = Bsum[:, 3 + nr:3 + 2 * nr] / (Bsum[:, 3:3 + nr] + K_REG_RESID)
    num = (Ssum[valid, 3 + nr:3 + 2 * nr] - Ssum[valid, 3:3 + nr] * base_r[valid]).sum(0)
    den = Ssum[valid, 3:3 + nr].sum(0)
    return np.concatenate([[sel, mk, sel + mk], shr / cf, num / den])


def run_spec(Sa, Ba, min_base, rng, nboot, groups, season=None, cluster="game"):
    nr, COLS = len(groups), cols_for(groups)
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
    point = stat_vector(Ssum, Bsum, valid, nr)
    draws = np.empty((nboot, len(point)))
    nS = len(SA)
    for b in range(nboot):
        if cluster == "team_season":
            Sb = Ssum * rng.multinomial(T, np.full(T, 1.0 / T))[:, None]   # whole opponent team-seasons move together
        else:
            idx = rng.integers(0, nS, nS)                                  # resample Syracuse GAMES
            Sb = np.zeros((T, SA.shape[1]))
            np.add.at(Sb, s_ts[idx], SA[idx])
        Bb = np.vstack([bb[rng.integers(0, len(bb), len(bb))].sum(0) for bb in B_by])  # resample baseline games
        draws[b] = stat_vector(Sb, Bb, valid & (Sb[:, 0] > 0), nr)
    info = dict(n_shots=int(Ssum[valid, 0].sum()), n_games=int(Sa[valid[s_ts]].game_id.nunique()),
                n_team_seasons=int(valid.sum()), n_team_seasons_dropped=int((~valid).sum()),
                share_of_syr_fga_kept=float(Ssum[valid, 0].sum() / Ssum[:, 0].sum()))
    return point, draws, info


def ci(draws, j):
    lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
    return float(lo), float(hi)


def names_for(groups):
    return ["selection", "making", "ppa"] + [f"tilt_{g}" for g in groups] + [f"making_{g}" for g in groups]


def holm(p):
    order = np.argsort(p)
    out, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def summarize(label, point, draws, info, groups):
    row = dict(spec=label, **info)
    for j, nme in enumerate(names_for(groups)):
        lo, hi = ci(draws, j)
        row[nme], row[f"{nme}_lo"], row[f"{nme}_hi"] = float(point[j]), lo, hi
    return row


def group_table(S, B, row, groups, label_col, draws, names):
    share_s = S.grp.value_counts(normalize=True).reindex(groups)
    share_b = B.grp.value_counts(normalize=True).reindex(groups)
    t = pd.DataFrame({"share_vs_syracuse": share_s, "share_all_other_defenses": share_b,
                      "adj_tilt": [row[f"tilt_{g}"] for g in groups], "tilt_lo": [row[f"tilt_{g}_lo"] for g in groups],
                      "tilt_hi": [row[f"tilt_{g}_hi"] for g in groups],
                      "making_effect": [row[f"making_{g}"] for g in groups], "making_lo": [row[f"making_{g}_lo"] for g in groups],
                      "making_hi": [row[f"making_{g}_hi"] for g in groups], "n_syr_fga": S.grp.value_counts().reindex(groups)})
    t.index.name = label_col
    jm = [names.index(f"making_{g}") for g in groups]
    pv = np.array([max(2 * min((draws[:, j] <= 0).mean(), (draws[:, j] >= 0).mean()), 1 / len(draws)) for j in jm])
    t["making_p_boot"], t["making_p_holm"] = pv, holm(pv)
    return t


# ------------------------------------------------------------------ tier 1: coordinate-free categories
def tier1(df, rng):
    groups = C.CATS
    B, S = df[~df.vs_syr].copy(), df[df.vs_syr].copy()
    lg = B.groupby("cat").pts.mean()                       # league points per FGA by category (outcome aggregate, descriptive)
    for d in (B, S):
        d["grp"] = d.cat
        d["xloc"] = d.cat.map(lg)
        d["resid"] = d.pts - d.xloc
    MB = C.MIN_BASELINE_SHOTS
    Sa, Ba = aggregate(S, False, groups), aggregate(B, False, groups)
    SaV, BaV = aggregate(S, True, groups), aggregate(B, True, groups)
    Sg, Bg = aggregate(S[~S.garbage], False, groups), aggregate(B[~B.garbage], False, groups)
    S_at, S_hosting = aggregate(S[~S.is_home], True, groups), aggregate(S[S.is_home], True, groups)
    specs = [("main (team-season, all seasons)", Sa, Ba, MB, None, "game")]
    specs += [(f"season {C.SEASON_LABEL[s]} only", Sa, Ba, MB, s, "game") for s in C.SEASONS]
    specs += [(f"min baseline shots = {m}", Sa, Ba, m, None, "game") for m in C.MIN_BASELINE_SENSITIVITY if m != MB]
    specs += [("venue-matched baseline (team-season-home/away)", SaV, BaV, MB, None, "game"),
              ("opponent clusters: resample whole opponent team-seasons", Sa, Ba, MB, None, "team_season"),
              ("opponent AT Syracuse only (vs their own away games)", S_at, BaV, MB, None, "game"),
              ("opponent HOSTING Syracuse only (vs their own home games)", S_hosting, BaV, MB, None, "game"),
              ("garbage time excluded (both sides)", Sg, Bg, MB, None, "game")]
    rows, main_draws, main_point = [], None, None
    for label, sa, ba, mn, season, cl in specs:
        point, draws, info = run_spec(sa, ba, mn, rng, C.N_BOOT, groups, season, cl)
        row = summarize(label, point, draws, info, groups)
        rows.append(row)
        print(f"{label:58s} sel {point[0]:+.3f} mk {point[1]:+.3f} ppa {point[2]:+.3f} [{row['ppa_lo']:+.3f},{row['ppa_hi']:+.3f}] "
              f"tilt3 {row['tilt_three']:.2f} [{row['tilt_three_lo']:.2f},{row['tilt_three_hi']:.2f}] n={info['n_shots']} g={info['n_games']}", flush=True)
        if main_draws is None:
            main_draws, main_point = draws, point
    eff = pd.DataFrame(rows)
    eff.to_csv(C.OUT / "adjusted_effects.csv", index=False)
    names = names_for(groups)
    pd.DataFrame(main_draws, columns=names).rename_axis("draw").to_csv(C.OUT / "adjusted_category_draws.csv")
    m = eff.iloc[0]
    tbl = group_table(S, B, m, groups, "category", main_draws, names)
    tbl.to_csv(C.OUT / "adjusted_tilt.csv")
    # placebo: identical analysis with every other ACC defense as the treated defense
    plc = []
    for tid, tname in C.ACC.items():
        if tid == C.SYRACUSE_ID:
            continue
        SD, BD = B[B.def_team_id == tid], B[B.def_team_id != tid]
        if SD.game_id.nunique() < 10:
            continue
        pt_, _, inf = run_spec(aggregate(SD, False, groups), aggregate(BD, False, groups), MB, rng, 0, groups)
        plc.append(dict(defense=tname, n_shots=inf["n_shots"], n_games=inf["n_games"], selection=pt_[0], making=pt_[1], ppa=pt_[2],
                        tilt_three=pt_[3], tilt_close_type=pt_[4], tilt_jumper2=pt_[5], making_jumper2=pt_[8]))
    plc = pd.DataFrame(plc)
    syr = dict(defense="Syracuse", n_shots=int(m["n_shots"]), n_games=int(m["n_games"]), selection=main_point[0], making=main_point[1],
               ppa=main_point[2], tilt_three=main_point[3], tilt_close_type=main_point[4], tilt_jumper2=main_point[5],
               making_jumper2=main_point[8])
    allp = pd.concat([plc, pd.DataFrame([syr])], ignore_index=True)
    allp["rank_three_low"] = allp.tilt_three.rank(method="min")           # 1 = fewest threes allowed (relative)
    allp["rank_ppa_low"] = allp.ppa.rank(method="min")                    # 1 = lowest actual points per FGA vs own norm
    allp["rank_making_jumper2_low"] = allp.making_jumper2.rank(method="min")
    allp["rank_jumper2_high"] = allp.tilt_jumper2.rank(ascending=False, method="min")
    allp.sort_values("tilt_three").to_csv(C.OUT / "placebo_acc_defenses.csv", index=False)
    sr = allp[allp.defense == "Syracuse"].iloc[0]
    placebo = dict(n_defenses=int(len(allp)), syracuse_rank_three_low=int(sr.rank_three_low), syracuse_rank_ppa_low=int(sr.rank_ppa_low),
                   syracuse_rank_jumper2_high=int(sr.rank_jumper2_high),
                   other_three_min=float(plc.tilt_three.min()), other_three_median=float(plc.tilt_three.median()), other_three_max=float(plc.tilt_three.max()),
                   other_ppa_min=float(plc.ppa.min()), other_ppa_median=float(plc.ppa.median()), other_ppa_sd=float(plc.ppa.std()),
                   other_jumper2_median=float(plc.tilt_jumper2.median()), other_jumper2_max=float(plc.tilt_jumper2.max()),
                   syracuse_rank_making_jumper2_low=int(sr.rank_making_jumper2_low), other_making_jumper2_median=float(plc.making_jumper2.median()),
                   other_making_jumper2_min=float(plc.making_jumper2.min()), other_making_jumper2_sd=float(plc.making_jumper2.std()),
                   syracuse_making_jumper2=float(sr.making_jumper2), syracuse_three=float(sr.tilt_three), syracuse_ppa=float(sr.ppa), syracuse_jumper2=float(sr.tilt_jumper2),
                   n_other_defenses_three_as_low=int((plc.tilt_three <= sr.tilt_three).sum()))
    print("placebo:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in placebo.items()})
    return dict(main={k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in m.items()},
                specs=eff.to_dict("records"), placebo=placebo, league_ppa_by_category={k: float(v) for k, v in lg.items()},
                n_syr_fga_total=int(len(S)), n_syr_games_total=int(S.game_id.nunique()), n_baseline_fga=int(len(B)),
                n_team_seasons_main=int(m["n_team_seasons"]))


# ------------------------------------------------------------------ tier 2: coordinates, valid venues only (exploratory)
def tier2(df, rng):
    groups = C.REGIONS
    V = df[df.xy_valid].reset_index(drop=True)
    B, S = V[~V.vs_syr].copy(), V[V.vs_syr].copy()
    of, ol, sf, sl, _ = M.grouped_cv(B, extra=S)
    for d, pf, pl in ((B, of, ol), (S, sf, sl)):
        d["grp"] = d.region
        d["xloc"] = pl * d.pts_att
        d["xfull"] = pf * d.pts_att
        d["resid"] = d.pts - d.xfull
    pd.concat([B, S])[["game_id", "play_id", "xfull", "xloc"]].to_parquet(C.PROCESSED / "scored_shots.parquet", index=False)
    SaV, BaV = aggregate(S, True, groups), aggregate(B, True, groups)
    Sa, Ba = aggregate(S, False, groups), aggregate(B, False, groups)
    rows, main_draws = [], None
    for label, sa, ba, cl in [("exploratory: valid-venue games only (venue-matched baseline)", SaV, BaV, "game"),
                              ("exploratory: valid-venue games only (all-games baseline)", Sa, Ba, "game"),
                              ("exploratory: valid-venue, opponent clusters", SaV, BaV, "team_season")]:
        point, draws, info = run_spec(sa, ba, C.MIN_BASELINE_SHOTS, rng, C.N_BOOT, groups, None, cl)
        row = summarize(label, point, draws, info, groups)
        rows.append(row)
        print(f"{label:70s} sel {point[0]:+.3f} [{row['selection_lo']:+.3f},{row['selection_hi']:+.3f}] n={info['n_shots']} g={info['n_games']}")
        if main_draws is None:
            main_draws = draws
    eff = pd.DataFrame(rows)
    eff.to_csv(C.OUT / "location_exploratory_effects.csv", index=False)
    tbl = group_table(S, B, eff.iloc[0], groups, "region", main_draws, names_for(groups))
    tbl.to_csv(C.OUT / "location_exploratory_regions.csv")
    return dict(main={k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in eff.iloc[0].items()},
                specs=eff.to_dict("records"), n_syr_fga=int(len(S)), n_syr_games=int(S.game_id.nunique()), n_baseline_fga=int(len(B)))


def main():
    rng = np.random.default_rng(C.RANDOM_SEED)
    df, geo, gt, meta = F.load_analysis()
    r1 = tier1(df, rng)
    r2 = tier2(df, rng)
    r1["geometry"] = geo
    results.update("adjusted", r1)
    results.update("location", r2)
    print(pd.read_csv(C.OUT / "adjusted_tilt.csv").round(3).to_string())
    print(pd.read_csv(C.OUT / "location_exploratory_regions.csv").round(3).to_string())


if __name__ == "__main__":
    main()
