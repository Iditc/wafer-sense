"""Tests of the stacked-map test and map-level injection (week 6, day 18)."""

import numpy as np
import pandas as pd

from src.features import excursion_eval_maps as em
from src.features import stacked_map as sm


def lot(n: int = 10, size: int = 16, rate: float = 0.05, seed: int = 0) -> np.ndarray:
    """n square 'wafers' (all dies present) with random failures."""
    rng = np.random.default_rng(seed)
    return np.where(rng.random((n, size, size)) < rate, 2, 1).astype(np.uint8)


def test_same_spot_failing_on_every_wafer_scores_high():
    """One die failing on all wafers is far more surprising than random failures."""
    g = np.ones((16, 16))
    clean, _ = sm.lot_scan(lot(), g)
    hit = lot()
    hit[:, 5, 7] = 2
    top, score = sm.lot_scan(hit, g)
    assert top > clean + 5 and np.unravel_index(score.argmax(), score.shape) == (5, 7)


def test_failure_prone_pixels_need_more_to_be_hot():
    """The same recurrence counts less where pixels fail more often anyway."""
    m = lot()
    m[:, 2, 2] = 2
    plain, _ = sm.lot_scan(m, np.ones((16, 16)))
    g = np.ones((16, 16))
    g[2, 2] = 15.0
    prone, _ = sm.lot_scan(m, g)
    assert prone < plain


def test_pixel_propensity_is_relative_to_the_mean():
    """A pixel failing twice as often as average gets g = 2."""
    maps = np.ones((4, 2, 2), dtype=np.uint8)
    maps[:2, 0, 0] = 2
    maps[0, 1, 1] = 2
    g = sm.pixel_propensity(maps, np.arange(4))
    # pixel (0,0) fails on 2 of 4 wafers, (1,1) on 1 of 4; the mean rate is 3/16
    assert np.isclose(g[0, 0] / g[1, 1], 2.0) and np.isclose(g[0, 0], 0.5 / (3 / 16))


def test_empirical_p_ranks_against_train_lots_of_similar_size():
    """A val lot scoring above every train lot of its size gets the smallest p."""
    scores = pd.DataFrame(
        {
            "split": ["train"] * 4 + ["val"],
            "n": [22, 23, 24, 5, 24],
            "score": [1.0, 2.0, 3.0, 99.0, 10.0],
        }
    )
    p = sm.empirical_p(scores)
    assert p.iloc[4] == 1 / 4 and p.iloc[0] == 1.0


def test_stamp_draws_failures_only_on_chosen_wafers_and_dies():
    """Stamped wafers gain failures inside the stamp; the others stay the same."""
    m = np.ones((5, 8, 8), dtype=np.uint8)
    m[:, 0, 0] = 0  # outside the wafer
    mask = np.zeros((8, 8), dtype=bool)
    mask[:2, :2] = True
    out = em.stamp(m, np.array([1, 3]), mask, np.random.default_rng(0))
    assert np.array_equal(out[[0, 2, 4]], m[[0, 2, 4]])
    assert (out[1] == 2).sum() >= 1 and out[1, 0, 0] == 0
    assert np.all(out[1][~mask] == m[1][~mask])


def test_positions_run_and_spread():
    """A run is m consecutive wafers; spread is m distinct wafers."""
    rng = np.random.default_rng(0)
    run = em.positions(25, 6, "run", rng)
    spread = em.positions(25, 6, "spread", rng)
    assert np.all(np.diff(run) == 1) and len(set(spread)) == 6
