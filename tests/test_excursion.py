"""Tests of the lot excursion detector (week 6, day 17)."""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

from src.features import excursion as ex


def brute_run_pvalue(n: int, k: int, run: int, gaps: int) -> float:
    """Share of all placements of k marks among n whose best stretch reaches `run`."""
    hits = 0
    for pos in combinations(range(n), k):
        flags = np.zeros(n, dtype=bool)
        flags[list(pos)] = True
        hits += ex.gapped_run(flags, gaps)[0] >= run
    return hits / comb(n, k)


def test_longest_run_length_and_start():
    """Finds the longest block of True and where it starts."""
    assert ex.longest_run(np.array([1, 0, 1, 1, 1, 0, 1, 1], dtype=bool)) == (3, 2)
    assert ex.longest_run(np.zeros(4, dtype=bool)) == (0, -1)


def test_gapped_run_bridges_one_missed_wafer_only():
    """Runs split by one other wafer join; a gap of two does not."""
    flags = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1], dtype=bool)
    assert ex.gapped_run(flags, 1) == (5, [0, 1, 3, 4, 5])
    assert ex.gapped_run(flags, 0) == (3, [3, 4, 5])
    assert ex.gapped_run(np.zeros(3, dtype=bool), 1) == (0, [])


def test_run_pvalue_matches_brute_force():
    """The dynamic programme equals counting every placement, with and without a gap."""
    for n, k, run in ((8, 3, 2), (8, 3, 3), (10, 4, 2), (9, 5, 3), (10, 5, 4)):
        for gaps in (0, 1):
            got = ex.run_pvalue(n, k, run, gaps)
            assert abs(got - brute_run_pvalue(n, k, run, gaps)) < 1e-12


def test_run_pvalue_edge_cases_and_example():
    """Run 1 is certain, a run longer than k impossible, 5 in a row of 25 rare."""
    assert ex.run_pvalue(10, 3, 1) == 1.0
    assert ex.run_pvalue(10, 3, 4) == 0.0
    assert ex.run_pvalue(6, 6, 6) == 1.0
    assert abs(ex.run_pvalue(25, 5, 5, gaps=0) - 21 / comb(25, 5)) < 1e-15
    assert ex.run_pvalue(25, 5, 5, gaps=1) > ex.run_pvalue(25, 5, 5, gaps=0)


def test_rate_pvalue_is_one_for_zero_and_falls_with_k():
    """No wafers of the type: p = 1; more wafers: smaller p."""
    p = ex.rate_pvalue(np.array([0, 1, 3, 10]), np.array([25] * 4), 0.5, 30.0)
    assert p[0] == 1.0 and np.all(np.diff(p) < 0)


def test_fit_recovers_a_known_beta():
    """Lots simulated from Beta(0.5, 20) give back a similar mean and spread."""
    rng = np.random.default_rng(0)
    n = np.full(4000, 25)
    k = rng.binomial(n, rng.beta(0.5, 20.0, size=len(n)))
    a, b = ex.fit_beta_binomial(k, n)
    assert abs(a / (a + b) - 0.5 / 20.5) < 0.005 and 0.3 < a < 0.8


def test_spread_lots_make_the_rate_test_less_alarmed_than_binomial():
    """With clustered lots, 3 of 25 is less surprising than a plain binomial says."""
    a, b = 0.2, 20.0
    beta_p = ex.rate_pvalue(np.array([3]), np.array([25]), a, b)[0]
    binom_p = stats.binom.sf(2, 25, a / (a + b))
    assert beta_p > 5 * binom_p


def test_detect_reports_counts_and_the_run_wafers():
    """Lot A has Center on wafers 1, 3-5; lot B has no defects and no rows."""
    pred = pd.DataFrame(
        {
            "lot_name": ["A"] * 6 + ["B"] * 3,
            "wafer_index": [6, 5, 4, 3, 2, 1, 1, 2, 3],
            "split": ["val"] * 9,
            "pred_name": ["none", "Center", "Center", "Center", "none", "Center"]
            + ["none"] * 3,
        }
    )
    params = {t: (0.5, 20.0) for t in ex.DEFECTS}
    det = ex.detect(pred, params)
    assert det["lot_name"].tolist() == ["A"]
    row = det.iloc[0]
    # wafers 1, 3, 4, 5 are Center: one missed wafer (2) is bridged
    assert row["k"] == 4 and row["n"] == 6 and row["run"] == 4
    assert row["run_wafers"] == [1, 3, 4, 5]
    assert row["run_p"] == ex.run_pvalue(6, 4, 4) and row["rate_p"] < 1


def test_binomial_flags_clustered_lots_that_share_one_rate():
    """Lots that are all-or-nothing look extreme to a one-rate binomial test."""
    counts = pd.DataFrame({t: [0] * 10 for t in ex.DEFECTS})
    counts["Center"] = [0] * 9 + [10]
    counts["n"] = 10
    out = ex.binomial_flagged(counts)
    assert out["0.01"] == 0.1
