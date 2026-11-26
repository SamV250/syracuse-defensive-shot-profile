import numpy as np
import pandas as pd

import adjusted as A
import backtest as BT
import config as C
import scouting as SC
from conftest import synth_analysis

R = C.REGIONS


def test_paired_tilt_recovers_planted_tilt(league):
    t, n = SC.paired_tilt(league[league.vs_syr], league[~league.vs_syr], min_base=100)
    planted = np.array([1.0, 1.4, 1.0, 0.4, 1.0])
    base = np.array([0.33, 0.16, 0.11, 0.09, 0.31])
    expected = (base * planted / (base * planted).sum()) / base
    assert np.abs(t - expected).max() < 0.2, (t, expected)


def test_no_effect_gives_unit_tilt_and_zero_selection():
    d = synth_analysis(seed=5, tilt=[1, 1, 1, 1, 1])
    t, _ = SC.paired_tilt(d[d.vs_syr], d[~d.vs_syr], min_base=100)
    assert np.abs(t - 1).max() < 0.25
    S, B = d[d.vs_syr], d[~d.vs_syr]
    sa, ba = A.aggregate(S, False), A.aggregate(B, False)
    rng = np.random.default_rng(0)
    point, draws, info = A.run_spec(sa, ba, 100, rng, 200)
    assert abs(point[0]) < 0.06                      # selection ~ 0
    assert draws.shape == (200, 2 + 2 * len(R))     # joint draws: sel, making, 5 tilts, 5 region-making


def test_joint_draws_keep_correlation(league):
    S, B = league[league.vs_syr], league[~league.vs_syr]
    rng = np.random.default_rng(1)
    _, draws, _ = A.run_spec(A.aggregate(S, False), A.aggregate(B, False), 100, rng, 400)
    tilts = draws[:, 2:2 + len(R)]
    corr = np.corrcoef(tilts.T)
    assert np.abs(corr - np.eye(len(R))).max() > 0.2, "tilts must be jointly (anti)correlated because shares sum to 1"


def test_backtest_uses_no_future_information():
    d = synth_analysis(seed=7)
    full = BT.run(d, min_syr=4, min_opp=60)
    assert len(full) >= 3
    cut = full.date.iloc[len(full) // 2]
    # wreck everything at or after the cut date: earlier projections must be identical
    d2 = d.copy()
    late = d2.date >= cut
    d2.loc[late, "pts"] = 9 - d2.loc[late, "pts"]
    d2.loc[late, "region"] = "corner3"
    early_a = full[full.date < cut].drop(columns=["actual_pps"]).filter(regex="^(tilt_projection|regional_no_tilt|naive_team_pps|league_pps)$")
    redo = BT.run(d2, min_syr=4, min_opp=60)
    early_b = redo[redo.date < cut].drop(columns=["actual_pps"]).filter(regex="^(tilt_projection|regional_no_tilt|naive_team_pps|league_pps)$")
    pd.testing.assert_frame_equal(early_a.reset_index(drop=True), early_b.reset_index(drop=True))


def test_projection_without_tilt_equals_baseline(league):
    B = league[~league.vs_syr]
    sh, pps, lg = SC.league_tables(B)
    opp = B[B.team_id == "T1"]
    p = SC.project(opp, np.ones(5), sh, pps)
    assert np.isclose(p["projected_pps"], p["baseline_pps"])


def test_shrinkage_pulls_small_samples_to_league(league):
    B = league[~league.vs_syr]
    sh, pps, lg = SC.league_tables(B)
    tiny = B.iloc[:5]
    p = SC.project(tiny, np.ones(5), sh, pps)
    assert np.abs(p["mix"] - sh).max() < 0.06 and np.abs(p["pps_r"] - pps).max() < 0.35
