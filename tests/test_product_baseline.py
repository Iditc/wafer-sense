"""Tests of the per-product rate baseline (week 6, day 18)."""

import numpy as np
import pandas as pd

from src.features import product_baseline as pb


def test_product_means_shrink_small_products_toward_the_fab_rate():
    """A big product keeps its own rate; a tiny one stays near the fab-wide rate."""
    k = pd.Series([500, 0, 2])
    n = pd.Series([1000, 9000, 10])
    prod = pd.Series(["big", "rest", "tiny"])
    mus, mu = pb.product_means(k, n, prod)
    assert abs(mu - 502 / 10010) < 1e-12
    assert np.isclose(mus["big"], (500 + pb.PRIOR * mu) / (1000 + pb.PRIOR))
    assert mus["big"] > 0.4  # stays close to its own 0.5
    assert abs(mus["tiny"] - mu) < abs(0.2 - mu)


def test_same_count_is_more_surprising_in_a_clean_product():
    """5 of 25 is an alert for a product that rarely shows the type, not for one that often does."""
    base = {
        "Center": {
            "mu": 0.03,
            "mu_product": pd.Series({"clean": 0.005, "busy": 0.2}),
            "kappa": 10.0,
        }
    }
    det = pd.DataFrame(
        {"lot_name": ["a", "b"], "type": ["Center"] * 2, "k": [5, 5], "n": [25, 25]}
    )
    p = pb.rate_pvalues(det, base, pd.Series({"a": "clean", "b": "busy"}))
    assert p[0] < 0.01 < p[1]


def test_injected_lots_use_their_source_lot_product_and_unknown_uses_fab_rate():
    """'lotX|run|...' looks up lotX; a lot with no known product falls back to mu."""
    base = {"Scratch": {"mu": 0.01, "mu_product": pd.Series({"P": 0.01}), "kappa": 5.0}}
    det = pd.DataFrame(
        {
            "lot_name": ["L1|run|Scratch|6|0", "L2"],
            "type": ["Scratch"] * 2,
            "k": [3, 3],
            "n": [25, 25],
        }
    )
    p = pb.rate_pvalues(det, base, pd.Series({"L1": "P"}))
    assert np.isclose(p[0], p[1])


def test_fit_kappa_is_larger_when_lots_agree_with_their_product():
    """Lots close to their product mean give a high concentration; scattered lots a low one."""
    rng = np.random.default_rng(0)
    n = np.full(2000, 25)
    mu = np.full(2000, 0.1)
    tight = rng.binomial(n, rng.beta(0.1 * 50, 0.9 * 50, size=2000))
    loose = rng.binomial(n, rng.beta(0.1 * 1, 0.9 * 1, size=2000))
    assert pb.fit_kappa(tight, n, mu) > 5 * pb.fit_kappa(loose, n, mu)
