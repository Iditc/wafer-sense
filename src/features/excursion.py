"""Week 6, day 17: excursion detector for lots.

An excursion is a fab problem (a tool going bad) that puts one defect pattern
on many wafers of a lot. Two signatures, two tests, per lot and defect type,
all on the frozen model's predictions (lot_predict.py):

RATE test - too many wafers of the type in the lot? (per product: product_baseline.py)
  Lots differ far more than a binomial allows (day 16: 4-16x), so each lot is
  given its own hidden rate drawn from a Beta distribution learned on train
  lots (beta-binomial, maximum likelihood). p = P(at least k of n wafers).

RUN test - the type on consecutive wafers?
  Wafers sorted by wafer_index; L = most wafers of the type inside a stretch
  of the lot with at most GAPS other wafers (GAPS = 1: one wafer the model
  missed does not break a run; day 18). p = chance that the same k wafers,
  placed in random order, give L or more (exact count, dynamic programming).
  It asks how they are arranged, not how many, so it complements the rate
  test. Assumes wafer_index follows processing order.

CHANGE test - did the type start (or stop) at some wafer? See changepoint.py.

Alert when either p-value is below ALERT_P (chosen on day 18 with injected excursions).
Run: python -m src.features.excursion
"""

import json
from functools import cache
from math import comb

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.config import METRICS_DIR, PROCESSED_DIR
from src.data.plot_utils import DEFECTS, display
from src.features.changepoint import change_pvalue, change_stat
from src.features.lot_predict import PREDICTIONS
from src.features.product_baseline import fit as fit_products
from src.features.product_baseline import lot_products, rate_pvalues

DETECTIONS = PROCESSED_DIR / "excursion_val.parquet"
LEVELS = (1e-2, 1e-3, 1e-4)  # p-value levels reported before day 18 picks one
GAPS = 1  # other wafers allowed inside a run
ALERT_P = 10**-2.5  # day 18 operating point: p < 0.003, about 3% of val lots alerted


def lot_counts(pred: pd.DataFrame) -> pd.DataFrame:
    """Per lot: split, wafers, and wafers predicted as each defect type."""
    counts = pd.crosstab(pred["lot_name"], pred["pred_name"]).reindex(
        columns=DEFECTS, fill_value=0
    )
    counts["n"] = pred.groupby("lot_name").size()
    counts["split"] = pred.groupby("lot_name")["split"].first()
    return counts


def fit_beta_binomial(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Maximum-likelihood Beta(a, b) for lot rates, from k of n wafers per lot."""
    p = max(k.sum() / n.sum(), 1e-6)

    def nll(theta: np.ndarray) -> float:
        a, b = np.exp(theta)
        return -float(stats.betabinom.logpmf(k, n, a, b).sum())

    start = np.log([p * 2, (1 - p) * 2])
    res = optimize.minimize(
        nll, start, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3}
    )
    a, b = np.exp(res.x)
    return float(a), float(b)


def rate_pvalue(k: np.ndarray, n: np.ndarray, a: float, b: float) -> np.ndarray:
    """P(X >= k) for X ~ BetaBinomial(n, a, b); 1 when k = 0."""
    return np.where(k > 0, stats.betabinom.sf(k - 1, n, a, b), 1.0)


def longest_run(flags: np.ndarray) -> tuple[int, int]:
    """Length and start position of the longest run of True values."""
    best, best_start, run = 0, -1, 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run > best:
            best, best_start = run, i - run + 1
    return best, best_start


def gapped_run(flags: np.ndarray, gaps: int = GAPS) -> tuple[int, list[int]]:
    """Most True values in a stretch with at most `gaps` False inside, and their positions.

    With gaps = 1 the stretch is one run, or two runs split by a single False.
    """
    runs, i = [], 0
    while i < len(flags):
        if flags[i]:
            j = i
            while j < len(flags) and flags[j]:
                j += 1
            runs.append((i, j))  # [start, end)
            i = j
        else:
            i += 1
    best, pos = 0, []
    for r, (start, end) in enumerate(runs):
        span = [(start, end)]
        if gaps >= 1 and r + 1 < len(runs) and runs[r + 1][0] == end + 1:
            span.append(runs[r + 1])
        hits = sum(e - s for s, e in span)
        if hits > best:
            best, pos = hits, [x for s, e in span for x in range(s, e)]
    return best, pos


@cache
def run_pvalue(n: int, k: int, run: int, gaps: int = GAPS) -> float:
    """Chance that k marked wafers in random order among n reach `run` (see gapped_run).

    Exact: dynamic programming counts the orders whose best stretch stays
    below `run`, tracking the current run (a) and the run just before the
    last single other wafer (b).
    """
    if run <= 0 or k == 0:
        return 1.0
    if run > k:
        return 0.0
    counts = {(0, 0, 0): 1}  # (marks used, a, b) -> number of orders
    for _ in range(n):
        nxt: dict[tuple[int, int, int], int] = {}
        for (used, a, b), c in counts.items():
            if used < k and a + 1 < run and (gaps == 0 or a + 1 + b < run):
                key = (used + 1, a + 1, b)
                nxt[key] = nxt.get(key, 0) + c
            key = (used, 0, a)  # an unmarked wafer: the current run becomes b
            nxt[key] = nxt.get(key, 0) + c
        counts = nxt
    short = sum(c for (used, _, _), c in counts.items() if used == k)
    return 1.0 - short / comb(n, k)


def lot_runs(pred: pd.DataFrame) -> pd.DataFrame:
    """Per lot and type: best (gapped) run and its wafers; best change point and its wafer."""
    rows = []
    for lot, df in pred.sort_values("wafer_index").groupby("lot_name", sort=False):
        names, idx = df["pred_name"].to_numpy(), df["wafer_index"].to_numpy()
        for t in DEFECTS:
            flags = names == t
            if flags.sum() < 2:
                continue
            hits, pos = gapped_run(flags)
            gain, at = change_stat(flags)
            rows.append((lot, t, hits, idx[pos].tolist(), gain, int(idx[at])))
    return pd.DataFrame(
        rows,
        columns=["lot_name", "type", "run", "run_wafers", "change", "change_at"],
    )


def detect(
    pred: pd.DataFrame,
    params: dict[str, tuple[float, float]],
    products: tuple[dict, pd.Series] | None = None,
) -> pd.DataFrame:
    """One row per lot and defect type with k > 0: counts, the tests' p-values, run, change."""
    counts = lot_counts(pred)
    long = counts[DEFECTS].stack().rename("k").reset_index()
    long.columns = ["lot_name", "type", "k"]
    long = long[long["k"] > 0].merge(
        counts[["n"]], left_on="lot_name", right_index=True
    )
    long["rate_p"] = 1.0
    for t, (a, b) in params.items():
        m = long["type"] == t
        long.loc[m, "rate_p"] = rate_pvalue(
            long.loc[m, "k"].to_numpy(), long.loc[m, "n"].to_numpy(), a, b
        )
    long = long.merge(lot_runs(pred), on=["lot_name", "type"], how="left")
    long["run"] = long["run"].fillna(1).astype(int)
    long["run_p"] = [
        run_pvalue(n, k, r) if r >= 2 else 1.0
        for n, k, r in zip(long["n"], long["k"], long["run"])
    ]
    if (
        products is not None
    ):  # per-product baseline (day 18); fab-wide kept for reference
        long["rate_p_fab"] = long["rate_p"]
        long["rate_p"] = rate_pvalues(long, *products)
    long["change"] = long["change"].fillna(0.0)
    long["change_p"] = [
        change_pvalue(n, k, c) if k >= 2 else 1.0
        for n, k, c in zip(long["n"], long["k"], long["change"])
    ]
    return long.reset_index(drop=True)


def flagged(det: pd.DataFrame, n_lots: int) -> dict:
    """Share of lots with at least one alert, per test and p-value level."""
    out = {}
    for test in ("rate_p", "run_p"):
        out[test] = {
            str(lv): round(det.loc[det[test] < lv, "lot_name"].nunique() / n_lots, 4)
            for lv in LEVELS
        }
    return out


def binomial_flagged(counts: pd.DataFrame) -> dict:
    """Share of lots a plain binomial test (one rate for every lot) would flag."""
    pooled = {t: counts[t].sum() / counts["n"].sum() for t in DEFECTS}
    out = {}
    for lv in LEVELS:
        hit = np.zeros(len(counts), dtype=bool)
        for t in DEFECTS:
            k, n = counts[t].to_numpy(), counts["n"].to_numpy()
            hit |= (k > 0) & (stats.binom.sf(k - 1, n, pooled[t]) < lv)
        out[str(lv)] = round(float(hit.mean()), 4)
    return out


def summarize(
    params: dict,
    train_det: pd.DataFrame,
    val_det: pd.DataFrame,
    n_train: int,
    n_val: int,
) -> dict:
    """Fitted Beta per type, how often train and val lots are flagged, top val alerts."""
    cols = ["lot_name", "type", "n", "k", "run", "rate_p", "run_p"]
    return {
        "beta_per_type": {
            display(t): {
                "a": round(a, 4),
                "b": round(b, 2),
                "mean_rate": round(a / (a + b), 5),
            }
            for t, (a, b) in params.items()
        },
        "lots_flagged_train": flagged(train_det, n_train),
        "lots_flagged_val": flagged(val_det, n_val),
        "top_val_rate": val_det.nsmallest(5, "rate_p")[cols].to_dict(orient="records"),
        "top_val_run": val_det.nsmallest(5, "run_p")[cols].to_dict(orient="records"),
    }


def main() -> None:
    """Fit on train lots, run both tests on train (calibration) and val lots, save."""
    pred = pd.read_parquet(
        PREDICTIONS, columns=["lot_name", "wafer_index", "split", "pred_name"]
    )
    counts = lot_counts(pred)
    train_c = counts[counts["split"] == "train"]
    params = {
        t: fit_beta_binomial(train_c[t].to_numpy(), train_c["n"].to_numpy())
        for t in DEFECTS
    }
    product = lot_products()
    products = (fit_products(counts, product), product)
    train_det = detect(pred[pred["split"] == "train"], params, products)
    val_det = detect(pred[pred["split"] == "val"], params, products)
    val_det.to_parquet(DETECTIONS, index=False)
    out = summarize(
        params, train_det, val_det, len(train_c), int((counts["split"] == "val").sum())
    )
    out["binomial_rate_flagged_train"] = binomial_flagged(train_c)
    print(json.dumps(out, indent=2, default=str))
    (METRICS_DIR / "excursion_val.json").write_text(
        json.dumps(out, indent=2, default=str) + "\n"
    )


if __name__ == "__main__":
    main()
