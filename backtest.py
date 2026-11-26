"""Walk-forward backtest of the regional-efficiency scouting projection.

For every Syracuse game g (in date order) we use ONLY shots from games dated strictly before g:
  * the opponent's own prior non-Syracuse FGA        (needs >= BACKTEST_MIN_OPP_PRIOR_FGA)
  * the Syracuse tilt from prior Syracuse games      (needs >= BACKTEST_MIN_PRIOR_SYR_GAMES), paired
    against each opponent team-season's prior non-Syracuse shots
  * league region shares / PPS from prior non-Syracuse shots
and compare with what that opponent actually did against Syracuse in g.

Methods (all hyper-parameters fixed in config.py before running; none tuned on this backtest):
  tilt_projection   regional PPS x tilted shot mix                       (the scouting report's number)
  regional_no_tilt  same, but untilted mix                               (isolates the value of the tilt)
  naive_team_pps    opponent's shrunk overall PPS to date                (the standard naive baseline)
  league_pps        league-average PPS to date
Targets: (1) game-level field-goal PPS; (2) shot-mix log score (average log-probability of the realised
shots' regions under the tilted vs untilted mix, a direct test of the tilt).

Run: python3 backtest.py -> outputs/backtest_games.csv, backtest_summary.csv, results.json["backtest"]
"""
import numpy as np
import pandas as pd

import config as C
import features as F
import results
import scouting as SC

R = C.REGIONS


def run(df, same_season_only=False, min_opp=C.BACKTEST_MIN_OPP_PRIOR_FGA, min_syr=C.BACKTEST_MIN_PRIOR_SYR_GAMES):
    S_all = df[df.vs_syr]
    B_all = df[~df.vs_syr]
    games = (S_all.groupby("game_id").agg(date=("date", "min"), season=("season", "first"), opp=("team_id", "first"),
                                          n_teams=("team_id", "nunique")).sort_values("date"))
    assert (games.n_teams == 1).all(), "Syracuse-faced game should have exactly one shooting team"
    rows = []
    for gid, g in games.iterrows():
        S_pre = S_all[S_all.date < g.date]
        B_pre = B_all[B_all.date < g.date]
        assert (S_pre.date < g.date).all() and (B_pre.date < g.date).all()  # no future information
        if S_pre.game_id.nunique() < min_syr:
            continue
        opp_pre = B_pre[(B_pre.team_id == g.opp) & ((B_pre.season == g.season) if same_season_only else True)]
        if len(opp_pre) < min_opp:
            continue
        tilt, _ = SC.paired_tilt(S_pre, B_pre)
        if tilt is None:
            continue
        sh, pps_r, lg = SC.league_tables(B_pre)
        proj = SC.project(opp_pre, tilt, sh, pps_r)
        flat = SC.project(opp_pre, np.ones(len(R)), sh, pps_r)
        act = S_all[S_all.game_id == gid]
        n_r, _ = SC.region_counts(act)
        ridx = act.region.map({r: i for i, r in enumerate(R)}).to_numpy()
        rows.append(dict(
            game_id=gid, date=g.date, season=g.season, opp=g.opp, n_opp_prior_fga=len(opp_pre), n_actual_fga=len(act),
            actual_pps=float(act.pts.mean()),
            tilt_projection=proj["projected_pps"], regional_no_tilt=flat["projected_pps"],
            naive_team_pps=SC.naive_overall_pps(opp_pre, lg), league_pps=lg,
            logscore_tilt=float(np.log(proj["zmix"][ridx]).sum()), logscore_flat=float(np.log(flat["zmix"][ridx]).sum()),
            **{f"actual_share_{r}": n_r[i] / n_r.sum() for i, r in enumerate(R)},
            **{f"tilt_share_{r}": proj["zmix"][i] for i, r in enumerate(R)},
            **{f"flat_share_{r}": flat["zmix"][i] for i, r in enumerate(R)}))
    return pd.DataFrame(rows)


def summarize(bt, rng, nboot=C.N_BOOT):
    methods = ["tilt_projection", "regional_no_tilt", "naive_team_pps", "league_pps"]
    out = {}
    for m in methods:
        e = bt[m] - bt.actual_pps
        out[m] = dict(mae=float(e.abs().mean()), rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()))
    n = len(bt)
    err = {m: (bt[m] - bt.actual_pps).abs().to_numpy() for m in methods}
    sq = {m: ((bt[m] - bt.actual_pps) ** 2).to_numpy() for m in methods}
    n_shots = bt.n_actual_fga.to_numpy()
    dls = (bt.logscore_tilt - bt.logscore_flat).to_numpy()
    d_abs, d_abs_league, d_logs, d_reg = [], [], [], []
    for _ in range(nboot):
        i = rng.integers(0, n, n)
        d_abs.append((err["tilt_projection"][i] - err["naive_team_pps"][i]).mean())
        d_abs_league.append((err["tilt_projection"][i] - err["league_pps"][i]).mean())
        d_reg.append((err["tilt_projection"][i] - err["regional_no_tilt"][i]).mean())
        d_logs.append(dls[i].sum() / n_shots[i].sum())
    ci = lambda d: tuple(float(x) for x in np.percentile(d, [2.5, 97.5]))
    out["paired"] = dict(
        n_games=n, n_shots=int(n_shots.sum()),
        mae_diff_tilt_minus_naive=float(np.mean(err["tilt_projection"] - err["naive_team_pps"])), mae_diff_tilt_minus_naive_ci=ci(d_abs),
        mae_diff_tilt_minus_league=float(np.mean(err["tilt_projection"] - err["league_pps"])), mae_diff_tilt_minus_league_ci=ci(d_abs_league),
        mae_diff_tilt_minus_notilt=float(np.mean(err["tilt_projection"] - err["regional_no_tilt"])), mae_diff_tilt_minus_notilt_ci=ci(d_reg),
        logscore_gain_per_shot=float(dls.sum() / n_shots.sum()), logscore_gain_per_shot_ci=ci(d_logs),
        games_where_tilt_beats_naive=int((err["tilt_projection"] < err["naive_team_pps"]).sum()),
        mean_actual_pps=float(bt.actual_pps.mean()), mean_naive_pps=float(bt.naive_team_pps.mean()),
        mean_tilt_pps=float(bt.tilt_projection.mean()),
        corner3_share_actual=float(bt.actual_share_corner3.mean()), corner3_share_tilt=float(bt.tilt_share_corner3.mean()),
        corner3_share_flat=float(bt.flat_share_corner3.mean()),
        short_two_share_actual=float(bt.actual_share_short_two.mean()), short_two_share_tilt=float(bt.tilt_share_short_two.mean()),
        short_two_share_flat=float(bt.flat_share_short_two.mean()))
    return out


def main():
    rng = np.random.default_rng(C.RANDOM_SEED)
    df, geo, gt, meta = F.load_analysis()
    variants = {"primary (all prior games)": dict(), "same-season prior games only": dict(same_season_only=True),
                "min prior Syracuse games = 5": dict(min_syr=5), "min prior Syracuse games = 12": dict(min_syr=12),
                "min opponent prior FGA = 200": dict(min_opp=200)}
    allres, rows = {}, []
    for name, kw in variants.items():
        bt = run(df, **kw)
        s = summarize(bt, rng)
        allres[name] = s
        if name.startswith("primary"):
            bt.to_csv(C.OUT / "backtest_games.csv", index=False)
        p = s["paired"]
        row = dict(variant=name, n_games=p["n_games"], n_shots=p["n_shots"],
                   mae_tilt=s["tilt_projection"]["mae"], mae_no_tilt=s["regional_no_tilt"]["mae"],
                   mae_naive_team=s["naive_team_pps"]["mae"], mae_league=s["league_pps"]["mae"],
                   rmse_tilt=s["tilt_projection"]["rmse"], rmse_naive_team=s["naive_team_pps"]["rmse"],
                   bias_tilt=s["tilt_projection"]["bias"], bias_naive_team=s["naive_team_pps"]["bias"],
                   mae_diff_vs_naive=p["mae_diff_tilt_minus_naive"], mae_diff_vs_naive_lo=p["mae_diff_tilt_minus_naive_ci"][0],
                   mae_diff_vs_naive_hi=p["mae_diff_tilt_minus_naive_ci"][1],
                   mae_diff_vs_notilt=p["mae_diff_tilt_minus_notilt"],
                   logscore_gain=p["logscore_gain_per_shot"], logscore_gain_lo=p["logscore_gain_per_shot_ci"][0],
                   logscore_gain_hi=p["logscore_gain_per_shot_ci"][1])
        rows.append(row)
        print(f"{name:34s} n={p['n_games']:3d} games | MAE tilt {row['mae_tilt']:.3f} naive {row['mae_naive_team']:.3f} "
              f"league {row['mae_league']:.3f} | tilt-naive {row['mae_diff_vs_naive']:+.3f} "
              f"[{row['mae_diff_vs_naive_lo']:+.3f},{row['mae_diff_vs_naive_hi']:+.3f}] | "
              f"logscore gain/shot {row['logscore_gain']:+.4f} [{row['logscore_gain_lo']:+.4f},{row['logscore_gain_hi']:+.4f}]")
    pd.DataFrame(rows).to_csv(C.OUT / "backtest_summary.csv", index=False)
    results.update("backtest", allres)


if __name__ == "__main__":
    main()
