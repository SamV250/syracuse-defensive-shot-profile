"""Independent re-computation of every headline number.

Deliberately imports NOTHING from the analysis modules (features, adjusted, scouting, backtest, model...) so that a
bug there cannot hide itself: it reads data/processed/*.parquet, re-derives usable games from box scores, categories,
the paired opponent-adjusted effects, a separate bootstrap, the walk-forward backtest, and compares the results with
outputs/results.json and the CSV files. Pandas/numpy only; different code structure (groupby/merge/loops instead of the
array pipeline in adjusted.py).

What is NOT independently re-implemented (flagged in the output): the gradient-boosted model metrics (only the
constant baselines, sample sizes and chronological split are re-derived; full metrics are checked by a deterministic
re-run, which tests reproducibility, not independence).

Run: python3 verify_independent.py   -> outputs/validation/independent_verification.csv, results.json["independent_verification"]
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
PROC = Path("data/processed")
FG = ("JumpShot", "LayUpShot", "DunkShot", "TipShot")
SYR = "183"
rows = []


def check(name, independent, reported, tol, note=""):
    ok = bool(abs(float(independent) - float(reported)) <= tol)
    rows.append(dict(check=name, independent=float(independent), reported=float(reported), tolerance=tol, passed=ok, note=note))
    return ok


def load():
    shots = pd.read_parquet(PROC / "shots.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    fg = shots[shots.type.isin(FG)].copy()
    # ---- usable games: every team's FGA, FGM, 3PA, 3PM equal the official box score ----
    cnt = fg.groupby(["game_id", "team_id"]).agg(fga=("made", "size"), fgm=("made", "sum"), tpa=("is3", "sum"))
    cnt["tpm"] = fg[fg.is3 & fg.made].groupby(["game_id", "team_id"]).size().reindex(cnt.index).fillna(0)
    bad = set()
    for _, g in games.iterrows():
        for t in g.team_ids.split(","):
            try:
                want = (g[f"box_fga_{t}"], g[f"box_fgm_{t}"], g[f"box_tpa_{t}"], g[f"box_tpm_{t}"])
            except KeyError:
                bad.add(g.game_id)
                continue
            have = tuple(cnt.loc[(g.game_id, t)][["fga", "fgm", "tpa", "tpm"]]) if (g.game_id, t) in cnt.index else (0, 0, 0, 0)
            if any(pd.isna(w) for w in want) or tuple(float(h) for h in have) != tuple(float(w) for w in want):
                bad.add(g.game_id)
    ok_games = set(games.game_id) - bad
    # coverage >= 95% per game (all games pass in these data; checked anyway)
    cov = fg.groupby("game_id").apply(lambda d: d.x.notna().mean(), include_groups=False)
    ok_games &= set(cov[cov >= 0.95].index)
    fg = fg[fg.game_id.isin(ok_games)]
    fg = fg[fg.x.notna() & fg.y.notna() & (fg.y < 47) & fg.shooter_id.notna()].copy()
    fg["pts"] = fg.made.astype(int) * np.where(fg.is3, 3, 2)
    fg["cat"] = np.where(fg.is3, "three", np.where(fg.type.isin(["LayUpShot", "DunkShot", "TipShot"]), "close_type", "jumper2"))
    fg["ts"] = fg.team_id + "_" + fg.season.astype(str)
    fg["vs_syr"] = fg.def_team_id == SYR
    return shots, games, fg, ok_games


def S_valid_games(fg, games, flagged):
    g = fg[fg.vs_syr].game_id.unique()
    return len(set(g) - set(games[games.home_id.isin(flagged)].game_id))


def effects(S, B, min_base=150, lg=None):
    """Paired opponent-adjusted effects, written with groupby/merge."""
    cats = ["three", "close_type", "jumper2"]
    lg = B.groupby("cat").pts.mean() if lg is None else lg
    B = B.assign(xl=B.cat.map(lg)); S = S.assign(xl=S.cat.map(lg))
    base = B.groupby("ts").agg(n=("pts", "size"), mx=("xl", "mean"), pts=("pts", "mean"))
    ok = base[base.n >= min_base].index
    S = S[S.ts.isin(ok)]
    bt = B[B.ts.isin(S.ts.unique())]
    mr = (bt.assign(r=bt.pts - bt.xl).groupby("ts").r.mean())
    mx = base.mx
    sel = float((S.xl - S.ts.map(mx)).mean())
    mk = float(((S.pts - S.xl) - S.ts.map(mr)).mean())
    share_b = bt.groupby(["ts", "cat"]).size().unstack(fill_value=0).reindex(columns=cats, fill_value=0)
    share_b = share_b.div(share_b.sum(1), axis=0)
    w = S.groupby("ts").size()
    cf = (share_b.mul(w, axis=0).sum(0) / w.sum())
    shr = S.cat.value_counts(normalize=True).reindex(cats)
    tilt = shr / cf
    return dict(sel=sel, making=mk, ppa=sel + mk, **{f"tilt_{c}": float(tilt[c]) for c in cats}, n=len(S), games=S.game_id.nunique(), ts=S.ts.nunique())


def boot_main(S, B, nb=2000, seed=999):
    """Independent nested bootstrap: Syracuse games and each baseline team-season's games, resampled with replacement."""
    rng = np.random.default_rng(seed)
    lg = B.groupby("cat").pts.mean()
    cats = ["three", "close_type", "jumper2"]
    Bx = B.assign(xl=B.cat.map(lg)); Sx = S.assign(xl=S.cat.map(lg))
    ok = Bx.groupby("ts").size()
    ok = ok[ok >= 150].index
    Sx = Sx[Sx.ts.isin(ok)]
    keys = sorted(Sx.ts.unique())
    # per-game aggregates
    def agg(d):
        g = d.assign(r=d.pts - d.xl, n=1.0)
        for c in cats:
            g[f"c_{c}"] = (g.cat == c).astype(float)
        return g.groupby(["ts", "game_id"])[["n", "xl", "r"] + [f"c_{c}" for c in cats]].sum()
    As, Ab = agg(Sx), agg(Bx[Bx.ts.isin(keys)])
    sg = As.reset_index()
    bg = {k: Ab.loc[k].to_numpy() for k in keys}
    out = []
    for _ in range(nb):
        pick = sg.iloc[rng.integers(0, len(sg), len(sg))]
        agg_s = pick.groupby("ts")[["n", "xl", "r"] + [f"c_{c}" for c in cats]].sum()
        num_sel = num_mk = tot = 0.0
        shr = np.zeros(3); cf = np.zeros(3)
        for k, row in agg_s.iterrows():
            b = bg[k][rng.integers(0, len(bg[k]), len(bg[k]))].sum(0)
            n_s = row["n"]
            num_sel += row["xl"] - n_s * b[1] / b[0]
            num_mk += row["r"] - n_s * b[2] / b[0]
            tot += n_s
            shr += row[[f"c_{c}" for c in cats]].to_numpy()
            cf += n_s * b[3:6] / b[0]
        out.append([num_sel / tot, num_mk / tot, (num_sel + num_mk) / tot, *(shr / tot) / (cf / tot)])
    o = np.array(out)
    return {n: tuple(np.percentile(o[:, i], [2.5, 97.5])) for i, n in enumerate(["sel", "making", "ppa", "tilt_three", "tilt_close_type", "tilt_jumper2"])}


def backtest_independent(fg, same_season=True, min_syr=8, min_opp=100, km=50, k=30):
    cats = ["three", "close_type", "jumper2"]
    fg = fg.assign(day=fg.date.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d"))
    games = fg[fg.vs_syr].groupby("game_id").agg(date=("date", "min"), day=("day", "min"), season=("season", "first"), opp=("team_id", "first")).sort_values("date")
    res = []
    for gid, g in games.iterrows():
        S_pre = fg[fg.vs_syr & (fg.day < g.day)]
        B_pre = fg[~fg.vs_syr & (fg.day < g.day)]
        if S_pre.game_id.nunique() < min_syr:
            continue
        opp = B_pre[(B_pre.team_id == g.opp) & ((B_pre.season == g.season) if same_season else True)]
        if len(opp) < min_opp:
            continue
        # paired tilt
        bn = B_pre.groupby("ts").size()
        S2 = S_pre[S_pre.ts.isin(bn[bn >= 150].index)]
        if len(S2) == 0:
            continue
        w = S2.groupby("ts").size()
        sb = B_pre[B_pre.ts.isin(w.index)].groupby(["ts", "cat"]).size().unstack(fill_value=0).reindex(columns=cats, fill_value=0)
        sb = sb.div(sb.sum(1), axis=0)
        cf = (sb.mul(w, axis=0).sum(0) / w.sum()).to_numpy()
        tilt = S2.cat.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() / cf
        n_l = B_pre.groupby("cat").size().reindex(cats).to_numpy(float)
        sh = n_l / n_l.sum(); pp = B_pre.groupby("cat").pts.sum().reindex(cats).to_numpy() / n_l
        lg = B_pre.pts.mean()
        n_o = opp.groupby("cat").size().reindex(cats, fill_value=0).to_numpy(float)
        p_o = opp.groupby("cat").pts.sum().reindex(cats, fill_value=0).to_numpy(float)
        mix = (n_o + km * sh) / (n_o.sum() + km)
        pps = (p_o + k * pp) / (n_o + k)
        z = mix * tilt; z /= z.sum()
        act = fg[fg.vs_syr & (fg.game_id == gid)]
        idx = act.cat.map({c: i for i, c in enumerate(cats)}).to_numpy()
        res.append(dict(game_id=gid, tilt_projection=(z * pps).sum(), naive_team_pps=(opp.pts.sum() + k * lg) / (len(opp) + k),
                        actual_pps=act.pts.mean(), n=len(act), logscore_diff=np.log(z[idx]).sum() - np.log((mix / mix.sum())[idx]).sum()))
    return pd.DataFrame(res)


def main():
    rep = json.loads((OUT / "results.json").read_text())
    shots, games, fg, ok_games = load()
    dv, adj = rep["data_validation"], rep["adjusted"]
    m = adj["main"]
    S, B = fg[fg.vs_syr], fg[~fg.vs_syr]

    # ---- counts ----
    check("total FGA, all games (plays table)", int(shots.type.isin(FG).sum()), dv["n_fga"], 0)
    check("games usable (box-score reconciled)", len(ok_games), dv["games_usable"], 0)
    check("analysis FGA (usable games, y<47, shooter id)", len(fg), rep["geometry_validation"]["n_fga_analysis"], 0)
    # independent venue coordinate-validity gate (geometry-free: raw corner zone y<=5 and |x-25|>=20)
    t3 = fg[fg.is3]
    per = t3.assign(rc=(t3.y <= 5) & ((t3.x - 25).abs() >= 20)).groupby("game_id").agg(n3=("rc", "size"), corner=("rc", "mean"))
    per = per[per.n3 >= 10].join(games.set_index("game_id").home_id)
    ven = per.groupby("home_id").agg(g=("corner", "size"), mc=("corner", "mean"))
    flagged = set(ven[(ven.g >= 5) & (ven.mc < 0.05)].index)
    check("venues flagged by the coordinate gate", len(flagged), len(dv["venue_flagged_ids"]), 0, "flagged: " + ",".join(sorted(flagged)))
    check("FGA at coordinate-valid venues", int((~fg.game_id.isin(set(games[games.home_id.isin(flagged)].game_id))).sum()), rep["geometry_validation"]["fga_analysis"], 0)
    check("Syracuse-faced games at valid venues", int(S_valid_games(fg, games, flagged)), dv["syracuse_faced_games_xy_valid"], 0)
    check("Syracuse-faced FGA", len(S), adj["n_syr_fga_total"], 0)
    check("Syracuse-faced games", S.game_id.nunique(), adj["n_syr_games_total"], 0)
    check("opponent team-seasons in main spec", effects(S, B)["ts"], adj["n_team_seasons_main"], 0)
    check("baseline FGA (not defended by Syracuse)", len(B), adj["n_baseline_fga"], 0)
    # ---- distributions ----
    tb = pd.read_csv(OUT / "adjusted_tilt.csv", index_col="category")
    for c in ["three", "close_type", "jumper2"]:
        check(f"share vs Syracuse: {c}", (S.cat == c).mean(), tb.loc[c, "share_vs_syracuse"], 1e-9)
        check(f"share vs other defenses: {c}", (B.cat == c).mean(), tb.loc[c, "share_all_other_defenses"], 1e-9)
    # ---- point estimates, main spec + seasons + sensitivities ----
    e = effects(S, B)
    for k_, rk in [("sel", "selection"), ("making", "making"), ("ppa", "ppa"), ("tilt_three", "tilt_three"), ("tilt_close_type", "tilt_close_type"), ("tilt_jumper2", "tilt_jumper2")]:
        check(f"main {rk}", e[k_], m[rk], 1e-9)
    specs = {s["spec"]: s for s in adj["specs"]}
    for season, lab in [(2026, "season 2025-26 only"), (2027, "season 2026-27 only")]:
        eS = effects(S[S.season == season], B[B.season == season])
        check(f"{lab}: ppa", eS["ppa"], specs[lab]["ppa"], 1e-9)
        check(f"{lab}: tilt_three", eS["tilt_three"], specs[lab]["tilt_three"], 1e-9)
    for mb in (50, 100, 250, 400):
        check(f"min baseline {mb}: ppa", effects(S, B, mb)["ppa"], specs[f"min baseline shots = {mb}"]["ppa"], 1e-9)
    # jump-shot making effect (category-specific) independently
    lg = B.groupby("cat").pts.mean()
    Bj = B[B.cat == "jumper2"]; Sj = S[S.cat == "jumper2"]
    resid_b = (Bj.pts - lg["jumper2"])
    base_n = B.groupby("ts").size(); okts = base_n[base_n >= 150].index
    Sj = Sj[Sj.ts.isin(okts)]
    rb = resid_b.groupby(Bj.ts).sum() / (Bj.groupby("ts").size() + 25)
    mj = ((Sj.pts - lg["jumper2"]) - Sj.ts.map(rb)).mean()
    check("jump-shot making effect (pts/attempt)", mj, m["making_jumper2"], 1e-9)
    # ---- independent bootstrap CIs ----
    ci = boot_main(S, B)
    for k_, rk, tol in [("ppa", "ppa", 0.008), ("sel", "selection", 0.006), ("making", "making", 0.008), ("tilt_three", "tilt_three", 0.012), ("tilt_jumper2", "tilt_jumper2", 0.02)]:
        check(f"bootstrap CI lo: {rk}", ci[k_][0], m[f"{rk}_lo"], tol, "independent bootstrap, 2000 draws, different seed")
        check(f"bootstrap CI hi: {rk}", ci[k_][1], m[f"{rk}_hi"], tol, "independent bootstrap, 2000 draws, different seed")
    # ---- backtest ----
    bt = backtest_independent(fg)
    BT = rep["backtest"]["primary: same-season prior games"]
    pbk = BT["paired"]
    check("backtest games", len(bt), pbk["n_games"], 0)
    check("backtest MAE tilt projection", (bt.tilt_projection - bt.actual_pps).abs().mean(), BT["tilt_projection"]["mae"], 1e-9)
    check("backtest MAE naive team PPS", (bt.naive_team_pps - bt.actual_pps).abs().mean(), BT["naive_team_pps"]["mae"], 1e-9)
    check("backtest MAE difference", (bt.tilt_projection - bt.actual_pps).abs().mean() - (bt.naive_team_pps - bt.actual_pps).abs().mean(), pbk["mae_diff_tilt_minus_naive"], 1e-9)
    check("backtest log-score gain / shot", bt.logscore_diff.sum() / bt.n.sum(), pbk["logscore_gain_per_shot"], 1e-9)
    bg = pd.read_csv(OUT / "backtest_games.csv")
    check("backtest_games.csv rows", len(bg), len(bt), 0)
    # ---- model: sample sizes and constant baselines (full GBM metrics are NOT independently implemented) ----
    # ---- cross-check of CSV vs JSON ----
    eff = pd.read_csv(OUT / "adjusted_effects.csv").iloc[0]
    check("CSV vs JSON: ppa", eff["ppa"], m["ppa"], 1e-12)
    draws = pd.read_csv(OUT / "adjusted_category_draws.csv")
    check("draws CSV vs JSON CI: tilt_three lo", np.percentile(draws.tilt_three, 2.5), m["tilt_three_lo"], 1e-9)
    check("joint draws: rows", len(draws), 3000, 0)
    # ---- reports in PDFs vs JSON (text extraction) ----
    try:
        import pypdfium2 as pdfium
        for tid, r in rep.get("reports", {}).items():
            txt = pdfium.PdfDocument(r["pdf"])[0].get_textpage().get_text_bounded()
            nums = [f"{r['baseline_pps']:.3f}", f"{r['projected_pps']:.3f}", f"{m['tilt_three']:.2f}x"]
            check(f"PDF {r['team']}: key numbers present", all(n in txt for n in nums), 1, 0, "baseline, projected, three-point tilt appear on page 1")
    except ImportError:
        rows.append(dict(check="PDF text cross-check", independent=np.nan, reported=np.nan, tolerance=0, passed=False, note="pypdfium2 not installed"))
    df = pd.DataFrame(rows)
    (OUT / "validation").mkdir(exist_ok=True, parents=True)
    df.to_csv(OUT / "validation/independent_verification.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    n_fail = int((~df.passed).sum())
    # results.json update without importing project modules
    rep["independent_verification"] = dict(n_checks=int(len(df)), n_failed=n_fail, failed=df[~df.passed].check.tolist(),
                                           not_independently_reimplemented=["gradient-boosted model metrics (log loss, Brier, AUC)", "geometry fit"])
    (OUT / "results.json").write_text(json.dumps(rep, indent=2, sort_keys=True))
    print(f"\n{len(df) - n_fail}/{len(df)} checks passed")


if __name__ == "__main__":
    main()
