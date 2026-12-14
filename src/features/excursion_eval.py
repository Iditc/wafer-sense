"""Week 6, day 18: how well does the excursion detector catch excursions?

Real excursions are not labeled, so we make our own (injection):
  1. take QUIET val lots: at least MIN_N wafers and no test below QUIET_P;
  2. replace m of their wafers with a defect type t, in one of two ways:
       spread - m random wafers of the lot  (tests the rate signature)
       run    - m consecutive wafers        (tests the run signature)
     A replaced wafer gets the prediction of a real labeled val wafer of type t,
     so the classifier's misses are included (a donor Scratch wafer the model
     calls O.K. does not count as Scratch);
  3. run the detector; a catch = an alert for type t in that lot.
False alerts are measured on the real val lots: the share of lots with any
alert is what engineers would have to review. The operating point is the
largest p-value level whose alert share stays within ALERT_BUDGET.
Run: python -m src.features.excursion_eval
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import METRICS_DIR
from src.data.plot_utils import DEFECTS, save, setup_style
from src.features import excursion as ex
from src.features.lot_predict import PREDICTIONS

QUIET_P = 0.05
MIN_N = 20
SIZES = (2, 3, 4, 6, 8, 10, 12, 15)  # injected wafers per lot
KINDS = ("spread", "run")
LOTS_PER_CELL = 100
LEVELS = tuple(float(10.0**-x) for x in np.arange(1, 8.5, 0.5))  # 1e-1 ... 1e-8
CURVES = (
    ("spread", 10),
    ("spread", 15),
    ("run", 6),
)  # (kind, m) drawn in the trade-off
BY_TYPE_M = 6
ALERT_BUDGET = 0.035  # chosen 2026-12-10: up to ~3% of lots, i.e. p < 0.003
SEED = 0


def quiet_lots(pred: pd.DataFrame, det: pd.DataFrame) -> np.ndarray:
    """Val lots with at least MIN_N wafers and no p-value below QUIET_P."""
    size = pred.groupby("lot_name").size()
    loud = det.loc[det[["rate_p", "run_p"]].min(axis=1) < QUIET_P, "lot_name"]
    keep = size[(size >= MIN_N) & ~size.index.isin(loud)].index
    return np.sort(keep.to_numpy())


def donor_predictions(pred: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per type, the model's predictions on labeled val wafers of that type."""
    lab = pred[pred["label"].notna()]
    return {t: lab.loc[lab["label"] == t, "pred_name"].to_numpy() for t in DEFECTS}


def inject(
    lot: pd.DataFrame,
    t: str,
    m: int,
    kind: str,
    donors: np.ndarray,
    rng: np.random.Generator,
    name: str,
) -> pd.DataFrame:
    """Copy of one lot (sorted by wafer_index) with m wafers turned into donor wafers of type t."""
    out = lot.sort_values("wafer_index").reset_index(drop=True).copy()
    n = len(out)
    if kind == "run":
        start = int(rng.integers(0, n - m + 1))
        pos = np.arange(start, start + m)
    else:
        pos = rng.choice(n, size=m, replace=False)
    out.loc[pos, "pred_name"] = rng.choice(donors, size=m)
    out["lot_name"] = name
    return out


def build_injected(
    pred: pd.DataFrame, lots: np.ndarray, donors: dict, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All injected lots and the truth table (lot, type, kind, m)."""
    by_lot = {k: v for k, v in pred[pred["lot_name"].isin(lots)].groupby("lot_name")}
    frames, truth = [], []
    for kind in KINDS:
        for t in DEFECTS:
            for m in SIZES:
                for i, lot in enumerate(rng.choice(lots, size=LOTS_PER_CELL)):
                    name = f"{lot}|{kind}|{t}|{m}|{i}"
                    frames.append(inject(by_lot[lot], t, m, kind, donors[t], rng, name))
                    truth.append((name, t, kind, m))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(
        truth, columns=["lot_name", "type", "kind", "m"]
    )


def caught(det: pd.DataFrame, truth: pd.DataFrame, level: float) -> pd.DataFrame:
    """Truth table with, per injected lot, whether each test alerted on the injected type."""
    hits = truth.merge(
        det[["lot_name", "type", "rate_p", "run_p"]],
        on=["lot_name", "type"],
        how="left",
    )
    hits[["rate_p", "run_p"]] = hits[["rate_p", "run_p"]].fillna(1.0)
    hits["by_rate"] = hits["rate_p"] < level
    hits["by_run"] = hits["run_p"] < level
    hits["by_either"] = hits["by_rate"] | hits["by_run"]
    return hits


def alert_share(det: pd.DataFrame, n_lots: int) -> dict[str, dict[str, float]]:
    """Share of real val lots with any alert, per test and p-value level."""
    out = {}
    for lv in LEVELS:
        rate = det.loc[det["rate_p"] < lv, "lot_name"]
        run = det.loc[det["run_p"] < lv, "lot_name"]
        out[f"{lv:.1e}"] = {
            "rate": round(rate.nunique() / n_lots, 4),
            "run": round(run.nunique() / n_lots, 4),
            "either": round(pd.concat([rate, run]).nunique() / n_lots, 4),
        }
    return out


def operating_level(shares: dict[str, dict[str, float]]) -> float:
    """Largest p-value level whose 'either' alert share fits the budget."""
    ok = [float(lv) for lv, s in shares.items() if s["either"] <= ALERT_BUDGET]
    return max(ok) if ok else min(LEVELS)


def detection_table(hits: pd.DataFrame) -> dict:
    """Catch rate per injection kind and size, for each test and both together."""
    g = hits.groupby(["kind", "m"])[["by_rate", "by_run", "by_either"]].mean().round(3)
    return {
        kind: {int(m): row.to_dict() for (k, m), row in g.iterrows() if k == kind}
        for kind in KINDS
    }


def tradeoff(
    val_det: pd.DataFrame, n_lots: int, inj_det: pd.DataFrame, truth: pd.DataFrame
) -> list[dict]:
    """Per p-value level: share of real val lots alerted and share of injected lots caught."""
    shares = alert_share(val_det, n_lots)
    rows = []
    for lv in LEVELS:
        hits = caught(inj_det, truth, lv)
        row = {"level": lv, "alert_share": shares[f"{lv:.1e}"]["either"]}
        for kind, m in CURVES:
            sel = (hits["kind"] == kind) & (hits["m"] == m)
            row[f"{kind}_{m}"] = round(float(hits.loc[sel, "by_either"].mean()), 3)
        rows.append(row)
    return rows


def plot_detection(hits: pd.DataFrame, level: float, curve: list[dict]) -> None:
    """Catch rate vs injected wafers per kind, the alert trade-off, and catch rate by type."""
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(24, 17))
    axes = axes.ravel()
    styles = {
        "by_rate": ("rate test", "#b9ab8c", "s"),
        "by_run": ("run test", "#3b5b92", "^"),
        "by_either": ("either", "#1f4d3a", "o"),
    }
    for ax, kind in zip(axes[:2], KINDS, strict=True):
        g = hits[hits["kind"] == kind].groupby("m")[list(styles)].mean()
        for col, (lab, color, mark) in styles.items():
            ax.plot(g.index, 100 * g[col], marker=mark, color=color, label=lab, lw=2.5)
        ax.set(
            xlabel="Injected wafers in a lot of 20-25",
            ylabel="% of injected lots caught",
            title=f"{kind} injection",
            ylim=(-3, 103),
        )
        ax.grid(alpha=0.3)
    axes[0].legend()
    tr = pd.DataFrame(curve)
    for (kind, m), color in zip(CURVES, ("#b9ab8c", "#7a6a48", "#1f4d3a"), strict=True):
        axes[2].plot(
            100 * tr["alert_share"],
            100 * tr[f"{kind}_{m}"],
            marker="o",
            color=color,
            lw=2.5,
            label=f"{kind}, {m} wafers",
        )
    axes[2].axvline(100 * ALERT_BUDGET, color="#c2185b", ls="--", label="alert budget")
    axes[2].set(
        xscale="log",
        xlabel="% of real val lots alerted (log)",
        ylabel="% of injected lots caught",
        title="Trade-off: alerts vs catches",
        ylim=(-3, 103),
    )
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    by_type = (
        hits[hits["m"] == BY_TYPE_M]
        .groupby(["type", "kind"])["by_either"]
        .mean()
        .unstack()
        .reindex(DEFECTS)
    )
    x = np.arange(len(DEFECTS))
    axes[3].bar(x - 0.2, 100 * by_type["spread"], 0.4, label="spread", color="#b9ab8c")
    axes[3].bar(x + 0.2, 100 * by_type["run"], 0.4, label="run", color="#1f4d3a")
    axes[3].set_xticks(x, DEFECTS, rotation=30, ha="right")
    axes[3].set(
        ylabel="% caught (either test)",
        title=f"By type, {BY_TYPE_M} injected wafers",
        ylim=(0, 103),
    )
    axes[3].legend()
    fig.suptitle(f"Injected excursions on quiet val lots, alert at p < {level:g}")
    fig.tight_layout()
    save(fig, "excursion_detection.png")


def main() -> None:
    """Fit, inject, detect, pick the operating point, save metrics and the figure."""
    pred = pd.read_parquet(
        PREDICTIONS, columns=["lot_name", "wafer_index", "split", "label", "pred_name"]
    )
    counts = ex.lot_counts(pred)
    train_c = counts[counts["split"] == "train"]
    params = {
        t: ex.fit_beta_binomial(train_c[t].to_numpy(), train_c["n"].to_numpy())
        for t in DEFECTS
    }
    val = pred[pred["split"] == "val"]
    val_det = pd.read_parquet(ex.DETECTIONS)
    shares = alert_share(val_det, val["lot_name"].nunique())
    level = operating_level(shares)
    rng = np.random.default_rng(SEED)
    lots = quiet_lots(val, val_det)
    injected, truth = build_injected(val, lots, donor_predictions(val), rng)
    product = ex.lot_products()
    inj_det = ex.detect(injected, params, (ex.fit_products(counts, product), product))
    hits = caught(inj_det, truth, level)
    curve = tradeoff(val_det, val["lot_name"].nunique(), inj_det, truth)
    out = {
        "quiet_lots": len(lots),
        "injected_lots": len(truth),
        "alert_share_val": shares,
        "alert_budget": ALERT_BUDGET,
        "operating_level": level,
        "caught": detection_table(hits),
        "tradeoff": curve,
        f"caught_by_type_m{BY_TYPE_M}_either": hits[hits["m"] == BY_TYPE_M]
        .groupby(["kind", "type"])["by_either"]
        .mean()
        .round(3)
        .unstack()
        .to_dict(),
    }
    print(json.dumps(out, indent=2))
    (METRICS_DIR / "excursion_eval_val.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    plot_detection(hits, level, curve)


if __name__ == "__main__":
    main()
