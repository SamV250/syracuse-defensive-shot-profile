"""The statistical-validity tests: shooter skill must never see held-out outcomes, and chronological
splits must never train on the future."""
import numpy as np
import pandas as pd

import features as F
import model as M
from conftest import synth_analysis


def _frame(seed=3):
    d = synth_analysis(seed=seed)
    d["shooter_id"] = d.shooter_id.astype(str)
    return d


def test_skill_table_ignores_held_out_outcomes():
    d = _frame()
    train, test = d[d.date < d.date.median()], d[d.date >= d.date.median()]
    sk = M.SkillTable(train)
    a = sk.apply(test, leave_own_game_out=False)
    flipped = test.assign(made_i=1 - test.made_i)             # change every held-out outcome
    b = M.SkillTable(train).apply(flipped, leave_own_game_out=False)
    assert np.array_equal(a, b), "held-out outcomes influenced shooter skill (leakage)"


def test_skill_table_depends_only_on_training_rows():
    d = _frame()
    train = d[d.date < d.date.median()]
    sk1 = M.SkillTable(train)
    sk2 = M.SkillTable(pd.concat([train, d[d.date >= d.date.median()]]))  # includes test rows
    probe = d.iloc[:200]
    assert not np.allclose(sk1.apply(probe, False), sk2.apply(probe, False)), "probe should differ if test rows are included"


def test_leave_own_game_out_removes_own_game():
    d = _frame()
    sk = M.SkillTable(d)
    row = d.iloc[[500]]
    own = d[(d.shooter_id == row.shooter_id.iloc[0]) & (d.game_id == row.game_id.iloc[0])]
    rest = d[d.shooter_id == row.shooter_id.iloc[0]]
    s, c = rest.made_i.sum() - own.made_i.sum(), len(rest) - len(own)
    expect = (s + sk.k * sk.p0) / (c + sk.k)
    assert np.isclose(sk.apply(row, leave_own_game_out=True)[0], expect)


def test_game_blocks_are_chronological():
    d = _frame()
    blk = F.game_blocks(d)
    first = d.assign(b=blk).groupby("b").date.agg(["min", "max"]).sort_index()
    assert (first["max"].shift(1).dropna() <= first["min"].iloc[1:]).all()
    assert blk.nunique() == 5


def test_unseen_shooter_gets_prior_mean():
    d = _frame()
    sk = M.SkillTable(d)
    ghost = d.iloc[:3].assign(shooter_id="nobody")
    assert np.allclose(sk.apply(ghost, False), sk.p0)
