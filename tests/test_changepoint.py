"""Tests of the within-lot change-point test (week 6, day 18)."""

import numpy as np

from src.features import changepoint as cp


def test_step_is_found_where_the_defect_starts():
    """Clean wafers 0-15, defect from 16 on: the split is at 16."""
    flags = np.array([0] * 16 + [1] * 9, dtype=bool)
    gain, at = cp.change_stat(flags)
    assert at == 16 and gain > 10


def test_a_missed_wafer_barely_changes_the_step():
    """One miss inside the defect block keeps the split and most of the gain."""
    clean = np.array([0] * 16 + [1] * 9, dtype=bool)
    missed = clean.copy()
    missed[20] = False
    g0, _ = cp.change_stat(clean)
    g1, at = cp.change_stat(missed)
    assert at == 16 and g1 > 0.6 * g0


def test_step_beats_random_order():
    """A clean step is rare among random orders; an alternating pattern is not."""
    step = np.array([0] * 16 + [1] * 9, dtype=bool)
    alt = np.array([i % 3 == 0 for i in range(25)])
    p_step = cp.change_pvalue(25, 9, cp.change_stat(step)[0])
    p_alt = cp.change_pvalue(25, int(alt.sum()), cp.change_stat(alt)[0])
    assert p_step < 1e-3 and p_alt > 0.1


def test_trivial_lots_have_p_one():
    """No marked wafer, all marked, or tiny lots: nothing to test."""
    assert cp.change_pvalue(25, 0, 5.0) == 1.0
    assert cp.change_pvalue(25, 25, 5.0) == 1.0
    assert cp.change_pvalue(2, 1, 5.0) == 1.0


def test_gains_are_zero_without_a_split_effect():
    """Equal rates on both sides of every split give no gain."""
    flags = np.array([1, 0, 1, 0], dtype=bool)
    assert np.allclose(cp.gains(flags)[0][[1]], 0.0)
