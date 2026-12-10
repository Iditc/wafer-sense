"""Week 6, day 17: excursion detector for lots.

An excursion is a fab problem (a tool going bad) that puts one defect pattern
on many wafers of a lot. Two signatures, two tests, per lot and defect type,
all on the frozen model's predictions (lot_predict.py):

RATE test - too many wafers of the type in the lot?
  Lots differ far more than a binomial allows (day 16: 4-16x), so each lot is
  given its own hidden rate drawn from a Beta distribution learned on train
  lots (beta-binomial, maximum likelihood). p = P(at least k of n wafers).

RUN test - the type on consecutive wafers?
  Wafers sorted by wafer_index; L = longest run of the type. p = chance that
  the same k wafers, placed in random order, give a run of L or longer
  (exact count). It asks how they are arranged, not how many, so it
  complements the rate test. Assumes wafer_index follows processing order.

The alert threshold is chosen on day 18 with injected excursions.
Run: python -m src.features.excursion
"""

import json
from math import comb

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.config import METRICS_DIR, PROCESSED_DIR
from src.data.plot_utils import DEFECTS, display
from src.features.lot_predict import PREDICTIONS

DETECTIONS = PROCESSED_DIR / "excursion_val.parquet"
LEVELS = (1e-2, 1e-3, 1e-4)  # p-value levels reported before day 18 picks one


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


def run_pvalue(n: int, k: int, run: int) -> float:
    """Chance that k marked wafers in random order among n give a run >= `run`.

    Exact: count ways to spread k marks over the n - k + 1 gaps between the
    other wafers with every gap holding fewer than `run` (inclusion-exclusion).
    """
    if run <= 0 or k == 0:
        return 1.0
    if run > k:
        return 0.0
    m = n - k + 1
    short = sum(
        (-1) ** j * comb(m, j) * comb(k - j * run + m - 1, m - 1)
        for j in range(m + 1)
        if k - j * run >= 0
    )
    return 1.0 - short / comb(n, k)


def lot_runs(pred: pd.DataFrame) -> pd.DataFrame:
    """Per lot and defect type: longest run in wafer_index order and its wafer indices."""
    rows = []
    for lot, df in pred.sort_values("wafer_index").groupby("lot_name", sort=False):
        names, idx = df["pred_name"].to_numpy(), df["wafer_index"].to_numpy()
        for t in DEFECTS:
            flags = names == t
            if flags.sum() < 2:
                continue
            length, start = longest_run(flags)
            rows.append((lot, t, length, idx[start : start + length].tolist()))
    return pd.DataFrame(rows, columns=["lot_name", "type", "run", "run_wafers"])


def detect(pred: pd.DataFrame, params: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """One row per lot and defect type with k > 0: counts, both tests' p-values, the run."""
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
    train_det = detect(pred[pred["split"] == "train"], params)
    val_det = detect(pred[pred["split"] == "val"], params)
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
