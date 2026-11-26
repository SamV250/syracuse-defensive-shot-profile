"""Walk-forward backtest of the category-efficiency scouting projection.

For every Syracuse game g (in date order) we use ONLY shots from games on calendar days strictly before g's day
(US/Eastern; same-day games are never used):
  * the opponent's own prior non-Syracuse FGA        (needs >= BACKTEST_MIN_OPP_PRIOR_FGA)
  * the Syracuse tilt from prior Syracuse games      (needs >= BACKTEST_MIN_PRIOR_SYR_GAMES), paired
    against each opponent team-season's prior non-Syracuse shots
  * league category shares / points per FGA from prior non-Syracuse shots
and compare with what that opponent actually did against Syracuse in g. Categories (three / layup-dunk-tip /
two-point jump shot) need no court coordinates, so the backtest is unaffected by the venue-coordinate problem and
needs no geometry calibration (hence no geometry look-ahead is possible).

Primary specification: the opponent's SAME-SEASON prior games. Rationale (basketball, not metrics): college rosters
turn over every year (portal, graduation), so a prior-season record describes a different team; this is also exactly
what report.py does for the live opponent, so the backtest evaluates the deployed method. The pooled-seasons
variant is reported alongside; the choice does not change the conclusions (see docs/RELEASE_AUDIT.md).
Methods (all hyper-parameters fixed in config.py before running; none tuned on this backtest):
  tilt_projection   category points/FGA x tilted shot mix                (the scouting report's number)
  category_no_tilt  same, but untilted mix                               (isolates the value of the tilt)
  naive_team_pps    opponent's shrunk overall points/FGA to date         (the standard naive baseline)
  league_pps        league-average points/FGA to date
Targets (points per FIELD-GOAL ATTEMPT, not per possession): (1) game-level points/FGA; (2) shot-mix log score
(average log-probability of the realised shots' categories under the tilted vs untilted mix, a direct test of the tilt).
Predicting the SHOT MIX and predicting SCORING EFFICIENCY are different tasks and are evaluated separately.

Run: python3 backtest.py -> outputs/backtest_games.csv, backtest_summary.csv, results.json["backtest"]
"""
import numpy as np
import pandas as pd

import config as C
import features as F
import results
import scouting as SC

R = C.CATS


def run(df, same_season_only=True, min_opp=C.BACKTEST_MIN_OPP_PRIOR_FGA, min_syr=C.BACKTEST_MIN_PRIOR_SYR_GAMES):
    games = (df[df.vs_syr].groupby("game_id").agg(date=("date", "min"), day=("day", "min"), season=("season", "first"),
                                                   opp=("team_id", "first"), n_teams=("team_id", "nunique")).sort_values("date"))
    assert (games.n_teams == 1).all(), "Syracuse-faced game should have exactly one shooting team"
    rows = []
    S_all, B_all = df[df.vs_syr], df[~df.vs_syr]
    for gid, g in games.iterrows():
        S_pre = S_all[S_all.day < g.day]
        B_pre = B_all[B_all.day < g.day]
        assert (S_pre.day < g.day).all() and (B_pre.day < g.day).all()  # no same-day or future information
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
        n_r, _ = SC.group_counts(act)
        ridx = act.cat.map({r: i for i, r in enumerate(R)}).to_numpy()
        rows.append(dict(
            game_id=gid, date=g.date, day=g.day, season=g.season, opp=g.opp, n_opp_prior_fga=len(opp_pre), n_actual_fga=len(act),
            actual_pps=float(act.pts.mean()),
            tilt_projection=proj["projected_pps"], category_no_tilt=flat["projected_pps"],
            naive_team_pps=SC.naive_overall_pps(opp_pre, lg), league_pps=lg,
            logscore_tilt=float(np.log(proj["zmix"][ridx]).sum()), logscore_flat=float(np.log(flat["zmix"][ridx]).sum()),
            **{f"actual_share_{r}": n_r[i] / n_r.sum() for i, r in enumerate(R)},
            **{f"tilt_share_{r}": proj["zmix"][i] for i, r in enumerate(R)},
            **{f"flat_share_{r}": flat["zmix"][i] for i, r in enumerate(R)}))
    return pd.DataFrame(rows)


def summarize(bt, rng, nboot=C.N_BOOT):
    methods = ["tilt_projection", "category_no_tilt", "naive_team_pps", "league_pps"]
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
        d_reg.append((err["tilt_projection"][i] - err["category_no_tilt"][i]).mean())
        d_logs.append(dls[i].sum() / n_shots[i].sum())
    ci = lambda d: tuple(float(x) for x in np.percentile(d, [2.5, 97.5]))
    out["paired"] = dict(
        n_games=n, n_shots=int(n_shots.sum()),
        mae_diff_tilt_minus_naive=float(np.mean(err["tilt_projection"] - err["naive_team_pps"])), mae_diff_tilt_minus_naive_ci=ci(d_abs),
        mae_diff_tilt_minus_league=float(np.mean(err["tilt_projection"] - err["league_pps"])), mae_diff_tilt_minus_league_ci=ci(d_abs_league),
        mae_diff_tilt_minus_notilt=float(np.mean(err["tilt_projection"] - err["category_no_tilt"])), mae_diff_tilt_minus_notilt_ci=ci(d_reg),
        logscore_gain_per_shot=float(dls.sum() / n_shots.sum()), logscore_gain_per_shot_ci=ci(d_logs),
        games_where_tilt_beats_naive=int((err["tilt_projection"] < err["naive_team_pps"]).sum()),
        mean_actual_pps=float(bt.actual_pps.mean()), mean_naive_pps=float(bt.naive_team_pps.mean()),
        mean_tilt_pps=float(bt.tilt_projection.mean()),
        three_share_actual=float(bt.actual_share_three.mean()), three_share_tilt=float(bt.tilt_share_three.mean()),
        three_share_flat=float(bt.flat_share_three.mean()),
        jumper2_share_actual=float(bt.actual_share_jumper2.mean()), jumper2_share_tilt=float(bt.tilt_share_jumper2.mean()),
        jumper2_share_flat=float(bt.flat_share_jumper2.mean()))
    return out


def main():
    rng = np.random.default_rng(C.RANDOM_SEED)
    df, geo, gt, meta = F.load_analysis()
    PRIMARY = "primary: same-season prior games"
    variants = {PRIMARY: dict(),
                "pooled prior seasons": dict(same_season_only=False),
                "primary, min prior Syracuse games = 5": dict(min_syr=5),
                "primary, min prior Syracuse games = 12": dict(min_syr=12),
                "primary, min opponent prior FGA = 200": dict(min_opp=200)}
    allres, rows = {}, []
    for name, kw in variants.items():
        bt = run(df, **kw)
        s = summarize(bt, rng)
        allres[name] = s
        if name == PRIMARY:
            bt.to_csv(C.OUT / "backtest_games.csv", index=False)
        p = s["paired"]
        row = dict(variant=name, n_games=p["n_games"], n_shots=p["n_shots"],
                   mae_tilt=s["tilt_projection"]["mae"], mae_no_tilt=s["category_no_tilt"]["mae"],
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
