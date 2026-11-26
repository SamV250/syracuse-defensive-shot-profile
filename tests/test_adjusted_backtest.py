import numpy as np
import pandas as pd

import adjusted as A
import backtest as BT
import config as C
import scouting as SC
from conftest import synth_analysis

G = C.CATS


def test_paired_tilt_recovers_planted_tilt(league):
    t, n = SC.paired_tilt(league[league.vs_syr], league[~league.vs_syr], min_base=100)
    planted = np.array([0.6, 1.0, 1.8])
    base = np.array([0.40, 0.38, 0.22])
    expected = (base * planted / (base * planted).sum()) / base
    assert np.abs(t - expected).max() < 0.2, (t, expected)


def test_no_effect_gives_unit_tilt_and_zero_effects():
    d = synth_analysis(seed=5, tilt=[1, 1, 1])
    S, B = d[d.vs_syr], d[~d.vs_syr]
    t, _ = SC.paired_tilt(S, B, min_base=100)
    assert np.abs(t - 1).max() < 0.2
    rng = np.random.default_rng(0)
    point, draws, info = A.run_spec(A.aggregate(S, False, G), A.aggregate(B, False, G), 100, rng, 200, G)
    assert abs(point[0]) < 0.08 and abs(point[1]) < 0.4          # selection ~ 0 (making is noisier at this size)
    assert draws.shape == (200, 3 + 2 * len(G))                    # selection, making, ppa, 3 tilts, 3 group-making


def test_joint_draws_keep_correlation(league):
    S, B = league[league.vs_syr], league[~league.vs_syr]
    _, draws, _ = A.run_spec(A.aggregate(S, False, G), A.aggregate(B, False, G), 100, np.random.default_rng(1), 400, G)
    tilts = draws[:, 3:3 + len(G)]
    corr = np.corrcoef(tilts.T)
    assert np.abs(corr - np.eye(len(G))).max() > 0.2, "tilts must be jointly correlated because shares sum to 1"


def test_cluster_bootstrap_runs_and_is_not_narrower_than_half_of_game_bootstrap(league):
    S, B = league[league.vs_syr], league[~league.vs_syr]
    Sa, Ba = A.aggregate(S, False, G), A.aggregate(B, False, G)
    _, d_game, _ = A.run_spec(Sa, Ba, 100, np.random.default_rng(2), 300, G, cluster="game")
    _, d_cl, _ = A.run_spec(Sa, Ba, 100, np.random.default_rng(2), 300, G, cluster="team_season")
    assert d_cl.shape == d_game.shape and d_cl[:, 3].std() > 0.5 * d_game[:, 3].std()


def test_backtest_uses_no_future_information():
    d = synth_analysis(seed=7)
    full = BT.run(d, min_syr=4, min_opp=60)
    assert len(full) >= 3
    cut = full.day.iloc[len(full) // 2]
    d2 = d.copy()
    late = d2.day >= cut
    d2.loc[late, "pts"] = 9 - d2.loc[late, "pts"]
    d2.loc[late, "cat"] = "three"
    keep = ["tilt_projection", "category_no_tilt", "naive_team_pps", "league_pps"]
    a = full[full.day < cut][keep].reset_index(drop=True)
    redo = BT.run(d2, min_syr=4, min_opp=60)
    b = redo[redo.day < cut][keep].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_backtest_ignores_same_day_games():
    """REGRESSION: information from a game on the SAME calendar day must not be used (strict day cutoff)."""
    d = synth_analysis(seed=11)
    full = BT.run(d, min_syr=4, min_opp=60)
    g = full.iloc[len(full) // 2]
    # add a fake same-day game by the same opponent with extreme outcomes, dated just before the target game
    fake = d[(d.team_id == g.opp) & (d.day < g.day) & ~d.vs_syr].tail(60).copy()
    fake["day"], fake["date"] = g.day, d[d.game_id == g.game_id].date.iloc[0] - pd.Timedelta(hours=3)
    fake["game_id"], fake["pts"], fake["cat"] = "same_day_fake", 3, "three"
    redo = BT.run(pd.concat([d, fake], ignore_index=True), min_syr=4, min_opp=60)
    a = full[full.game_id == g.game_id].iloc[0]
    b = redo[redo.game_id == g.game_id].iloc[0]
    assert np.isclose(a.tilt_projection, b.tilt_projection) and np.isclose(a.naive_team_pps, b.naive_team_pps)


def test_projection_without_tilt_equals_baseline(league):
    B = league[~league.vs_syr]
    sh, pps, lg = SC.league_tables(B)
    opp = B[B.team_id == "T1"]
    p = SC.project(opp, np.ones(3), sh, pps)
    assert np.isclose(p["projected_pps"], p["baseline_pps"])


def test_shrinkage_pulls_small_samples_to_league(league):
    B = league[~league.vs_syr]
    sh, pps, lg = SC.league_tables(B)
    p = SC.project(B.iloc[:5], np.ones(3), sh, pps)
    assert np.abs(p["mix"] - sh).max() < 0.06 and np.abs(p["pps_r"] - pps).max() < 0.35


def test_holm_adjustment_is_monotone_and_bounded():
    p = np.array([0.001, 0.02, 0.5])
    h = A.holm(p)
    assert (h >= p).all() and h.max() <= 1 and np.isclose(h[0], 0.003)
