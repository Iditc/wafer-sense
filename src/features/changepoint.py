"""Week 6, day 18 (idea 2): change point inside a lot - did a defect start (or stop) at some wafer?

Lots have no time order between them, but inside a lot wafer_index is an
order. A tool that breaks mid-lot gives a step: few wafers of the type
before wafer j, many after (lot18808: Edge-Loc from wafer 17 to 25).
For each split j the wafers before and after get their own rate; the
statistic is the best log-likelihood gain over one rate for the whole lot
(the CUSUM idea, applied within a lot). Unlike the run test it does not need
an unbroken run, so a wafer the model missed costs little.
p-value: share of random orders of the same k wafers with a gain as large
(Monte Carlo, N_PERM orders per lot size and count, cached).
"""

from functools import cache

import numpy as np

N_PERM = 20_000
SEED = 0


def _loglik(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Binomial log-likelihood at the best rate k / n (0 log 0 = 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n > 0, k / np.maximum(n, 1), 0.0)
        a = np.where(k > 0, k * np.log(np.where(p > 0, p, 1.0)), 0.0)
        b = np.where(n - k > 0, (n - k) * np.log(np.where(p < 1, 1 - p, 1.0)), 0.0)
    return a + b


def gains(flags: np.ndarray) -> np.ndarray:
    """Log-likelihood gain of a split before each position 1..n-1 (rows: sequences)."""
    flags = np.atleast_2d(flags).astype(np.int64)
    n, k = flags.shape[1], flags.sum(axis=1, keepdims=True)
    j = np.arange(1, n)
    before = np.cumsum(flags, axis=1)[:, :-1]
    after = k - before
    whole = _loglik(k, np.full_like(k, n))
    return _loglik(before, j[None]) + _loglik(after, (n - j)[None]) - whole


def change_stat(flags: np.ndarray) -> tuple[float, int]:
    """Best gain of one sequence and the position where the new rate starts."""
    g = gains(flags)[0]
    if len(g) == 0:
        return 0.0, 0
    best = int(np.argmax(g))
    return float(g[best]), best + 1


@cache
def null_gains(n: int, k: int) -> np.ndarray:
    """Sorted best gains of N_PERM random orders of k marked wafers among n."""
    rng = np.random.default_rng(SEED + 1000 * n + k)
    order = np.argsort(rng.random((N_PERM, n)), axis=1)
    flags = np.zeros((N_PERM, n), dtype=np.int8)
    np.put_along_axis(flags, order[:, :k], 1, axis=1)
    return np.sort(gains(flags).max(axis=1))


def change_pvalue(n: int, k: int, stat: float) -> float:
    """Share of random orders with a gain at least `stat` (+1 smoothing)."""
    if k == 0 or k == n or n < 3:
        return 1.0
    ref = null_gains(n, k)
    above = len(ref) - np.searchsorted(ref, stat - 1e-9, side="left")
    return float((above + 1) / (len(ref) + 1))
