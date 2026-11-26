"""Regression tests: one per defect found in the release audits. Each would FAIL on the pre-fix code."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import config as C
import features as F
import model as M
import validate_data as V
from conftest import synth_analysis


def _frame(n_games=60, per=40, seed=0, same_day=False):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        day = pd.Timestamp("2025-11-05") + pd.Timedelta(days=(g // 5 if same_day else g))   # 5 games per day if same_day (does not divide the block size)
        for i in range(per):
            rows.append(dict(game_id=f"g{g}", day=day.strftime("%Y-%m-%d"), date=day + pd.Timedelta(hours=14 + g % 5), made_i=int(rng.random() < 0.4),
                             shooter_id=f"s{rng.integers(0, 8)}", dist_ft=rng.uniform(0, 30), angle=rng.uniform(0, 90), xc_ft=rng.uniform(0, 25),
                             x=rng.uniform(0, 50), y=rng.uniform(0, 40), corner3=0, is3_i=int(rng.random() < .4), type_code=1, period=1))
    return pd.DataFrame(rows)


def test_blocks_never_split_a_calendar_day():
    """REGRESSION (same-day leakage): blocks used to be cut by game count, so games on one day could straddle train/test."""
    d = _frame(same_day=True)
    blk = F.game_blocks(d, 5)
    assert (d.assign(b=blk).groupby("day").b.nunique() == 1).all()


def test_blocks_are_ordered_in_time():
    d = _frame(same_day=True)
    s = d.assign(b=F.game_blocks(d, 5)).groupby("b").day.agg(["min", "max"]).sort_index()
    assert (s["max"].shift(1).dropna() < s["min"].iloc[1:]).all()          # strictly earlier days


def test_grouped_cv_constant_baseline_uses_training_fold_only(monkeypatch):
    """REGRESSION: the CV 'constant' baseline used the full-sample make rate (includes the test fold)."""
    d = _frame()
    monkeypatch.setattr(M, "fit_fold", lambda tr, refit_geometry=True: SimpleNamespace(base_rate=float(tr.made_i.mean())))
    monkeypatch.setattr(M, "predict", lambda fold, df: (np.full(len(df), 0.4), np.full(len(df), 0.4)))
    _, _, _, _, oc = M.grouped_cv(d)
    for tr, te in GroupKFold(5).split(d, groups=d.game_id):
        assert np.allclose(oc[te], d.made_i.iloc[tr].mean())
    assert not np.allclose(oc, d.made_i.mean())


def test_fit_fold_refits_geometry_on_training_rows_only(monkeypatch):
    """REGRESSION (transductive geometry): geometry features used to be fitted on ALL data before splitting."""
    d = _frame()
    seen = {}

    def fake_fit(df, **kw):
        seen["index"] = df.index
        return dict(hoop_x=25.0, hoop_y=1.6, arc_radius=22.5, corner_xc=22.0, scale=1.0, break_y=6.0, baseline_y=-3.6)
    monkeypatch.setattr(M.G, "fit", fake_fit)
    monkeypatch.setattr(F, "relabel", lambda df, geo: df)
    train = d[d.day < "2025-12-01"]
    fold = M.fit_fold(train)
    assert seen["index"].equals(train.index), "geometry was not fitted on exactly the training rows"
    assert fold.geo is not None


def test_chronological_split_assertion_is_strict(monkeypatch):
    """Train days must be STRICTLY earlier than test days (was <=, which allowed same-day overlap)."""
    d = _frame(same_day=True).assign(season=2026)
    monkeypatch.setattr(M, "fit_fold", lambda tr, refit_geometry=True: SimpleNamespace(base_rate=0.4))
    monkeypatch.setattr(M, "predict", lambda fold, df: (np.full(len(df), 0.4), np.full(len(df), 0.4)))
    y, pf, pl, pc = M.chronological(d)            # must not raise: blocks are day-aligned
    assert len(y) > 0
    bad = d.copy()
    bad["day"] = "2025-11-05"                      # every game on one day -> blocks cannot be separated
    try:
        M.chronological(bad)
        raised = False
    except (AssertionError, ValueError):
        raised = True
    assert raised


def test_no_outcome_dependent_feature_in_model_inputs():
    """The model must never see columns that exist only because a shot was made/assisted."""
    assert not (set(F.FULL) | set(F.LOC)) & F.FORBIDDEN_FEATURES


def test_game_state_margin_and_garbage_rules():
    d = pd.DataFrame(dict(is_home=[True, True, False, True], home_score=[60, 80, 40, 70], away_score=[40, 55, 60, 70], made=[True, False, True, False],
                          pts_att=[3, 2, 2, 2], clock=["4:00", "9:00", "2:30", "4:00"], period_raw=[2, 2, 2, 1]))
    out = F.add_game_state(d)
    # shooter's margin BEFORE the shot: own score - points just scored (if made) - opponent score
    assert out.margin.tolist() == [(60 - 3) - 40, 80 - 55, (60 - 2) - 40, 70 - 70]
    assert out.garbage.tolist() == [True, True, True, False]           # 2nd-half blowouts only; 1st half never
    assert out.secs_left.tolist() == [240.0, 540.0, 150.0, 1440.0]


def _venue_frame(corner_share_syr, corner_share_other, games_each=6):
    rng = np.random.default_rng(0)
    rows, games = [], []
    for venue, share in (("183", corner_share_syr), ("A", corner_share_other), ("B", corner_share_other)):
        for g in range(games_each):
            gid = f"{venue}{g}"
            games.append(dict(game_id=gid, home_id=venue))
            for i in range(30):
                corner = rng.random() < share
                rows.append(dict(game_id=gid, type="JumpShot", is3=True, x=2.0 if corner else 25.0, y=2.0 if corner else 30.0))
    return pd.DataFrame(rows), pd.DataFrame(games)


def test_venue_gate_flags_only_the_venue_without_corner_threes():
    """REGRESSION (the critical finding): one venue records essentially no corner threes; it must be gated out of location analyses."""
    shots, games = _venue_frame(0.0, 0.2)
    v = V.venue_table(shots, games)
    assert v.flagged.to_dict() == {"183": True, "A": False, "B": False}


def test_venue_gate_does_not_flag_when_all_venues_look_alike():
    shots, games = _venue_frame(0.2, 0.2)
    assert not V.venue_table(shots, games).flagged.any()


def test_manifest_is_deterministic_and_sensitive():
    shots = pd.DataFrame(dict(game_id=["a", "a", "b"], play_id=["1", "2", "1"], team_id="t", type="JumpShot", made=[True, False, True],
                              is3=[False, True, False], x=[1.0, 2.0, 3.0], y=[4.0, 5.0, 6.0]))
    games = pd.DataFrame(dict(game_id=["a", "b"], date=pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True)))
    m1 = V.data_manifest(shots, games)["sha256"]
    assert m1 == V.data_manifest(shots.sample(frac=1, random_state=0), games)["sha256"]       # row order irrelevant
    changed = shots.copy()
    changed.loc[0, "x"] = 1.5
    assert m1 != V.data_manifest(changed, games)["sha256"]                                   # content change detected


def test_category_is_coordinate_free():
    """Headline categories depend only on type/three-point wording, never on x,y (the venue artifact cannot touch them)."""
    d = synth_analysis(seed=2)
    assert set(d.cat) == set(C.CATS)
    shuffled = d.assign(x=d.x.sample(frac=1, random_state=0).to_numpy(), y=d.y.sample(frac=1, random_state=1).to_numpy())
    assert (shuffled.cat == d.cat).all()
