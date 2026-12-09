"""Week 6, day 16 (part 2): normal per-lot defect rates and yield impact.

Every lot is summarized from the frozen model's predictions (lot_predict.py):
the share of its wafers predicted as each defect type, and its yield
(failing dies / all dies, on the original maps). The BASELINE, what a normal
lot looks like, comes from train lots only; day 17 tests val lots against it.
Two checks shape day 17:
  - dispersion: do lot rates vary more than independent wafers would?
    (ratio > 1 means a plain binomial test would raise too many alerts)
  - label bias: labeled wafers are not a fair sample of the fab.
Run: python -m src.features.lot_stats
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import METRICS_DIR, PROCESSED_DIR
from src.data.plot_utils import CLASSES, DEFECTS, display, save, setup_style
from src.features.lot_predict import PREDICTIONS

LOT_TABLE = PROCESSED_DIR / "lot_table.parquet"
OK = "none"


def lot_table(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per lot: split, wafers, share predicted as each class, yield, dies lost."""
    counts = pd.crosstab(pred["lot_name"], pred["pred_name"]).reindex(
        columns=CLASSES, fill_value=0
    )
    g = pred.groupby("lot_name")
    table = counts.div(counts.sum(axis=1), axis=0)
    table["n_wafers"] = counts.sum(axis=1)
    table["split"] = g["split"].first()
    table["defect_share"] = 1 - table[OK]
    table["dies"] = g["n_dies"].sum()
    table["dies_lost"] = g["n_fail"].sum()
    table["yield"] = 1 - table["dies_lost"] / table["dies"].clip(lower=1)
    return table


def dispersion(rates: pd.Series, n: pd.Series) -> float:
    """Pearson chi-square / df of lot rates around the pooled rate (1 = binomial)."""
    p = float((rates * n).sum() / n.sum())
    if p in (0.0, 1.0) or len(rates) < 2:
        return float("nan")
    return float((n * (rates - p) ** 2).sum() / (p * (1 - p)) / (len(rates) - 1))


def baseline(lots: pd.DataFrame) -> dict:
    """Per defect type: pooled rate, lot-rate quantiles and dispersion, from train lots."""
    train = lots[lots["split"] == "train"]
    out = {}
    for name in DEFECTS:
        r, n = train[name], train["n_wafers"]
        out[display(name)] = {
            "pooled_rate": round(float((r * n).sum() / n.sum()), 5),
            "lot_q50": round(float(r.quantile(0.5)), 4),
            "lot_q95": round(float(r.quantile(0.95)), 4),
            "lot_q99": round(float(r.quantile(0.99)), 4),
            "dispersion": round(dispersion(r, n), 2),
        }
    return out


def yield_summary(pred: pd.DataFrame, lots: pd.DataFrame) -> dict:
    """Yield and dies lost per wafer and per lot (train), overall and by predicted type."""
    tr, lt = pred[pred["split"] == "train"], lots[lots["split"] == "train"]
    wafer_yield = 1 - tr["n_fail"] / tr["n_dies"].clip(lower=1)
    by_type = tr.assign(y=wafer_yield).groupby("pred_name")["y"].mean()
    return {
        "wafer_yield_mean": round(float(wafer_yield.mean()), 4),
        "dies_lost_per_wafer_mean": round(float(tr["n_fail"].mean()), 1),
        "lot_yield_q05_q50_q95": [
            round(float(lt["yield"].quantile(q)), 4) for q in (0.05, 0.5, 0.95)
        ],
        "dies_lost_per_lot_mean": round(float(lt["dies_lost"].mean()), 1),
        "wafer_yield_by_predicted_type": {
            display(k): round(float(v), 4) for k, v in by_type.items()
        },
    }


def label_bias(pred: pd.DataFrame) -> dict:
    """How far labeled wafers are from the whole fab, and how well predictions track labels."""
    tr = pred[pred["split"] == "train"]
    labeled = tr[tr["label"].notna()]
    full = tr.groupby("lot_name")["label"].apply(lambda s: s.notna().all())
    in_full = labeled[labeled["lot_name"].isin(full[full].index)]
    per_lot = in_full.groupby("lot_name").agg(
        by_label=("label", lambda s: (s != OK).mean()),
        by_model=("pred_name", lambda s: (s != OK).mean()),
    )
    return {
        "defect_share_labeled_wafers_by_label": round(
            float((labeled["label"] != OK).mean()), 4
        ),
        "defect_share_all_wafers_by_model": round(
            float((tr["pred_name"] != OK).mean()), 4
        ),
        "fully_labeled_lots": len(per_lot),
        "lot_defect_share_mean_abs_diff": round(
            float((per_lot["by_label"] - per_lot["by_model"]).abs().mean()), 4
        ),
        "lot_defect_share_corr": (
            round(float(per_lot["by_label"].corr(per_lot["by_model"])), 4)
            if len(per_lot) > 1 and per_lot.std().gt(0).all()
            else None
        ),
    }


def labeled_val_f1(pred: pd.DataFrame) -> float:
    """F1 macro of the predictions on labeled val wafers (must match the frozen model)."""
    val = pred[(pred["split"] == "val") & pred["label"].notna()]
    return float(f1_score(val["label"], val["pred_name"], average="macro"))


def plot_baseline(pred: pd.DataFrame, lots: pd.DataFrame) -> None:
    """Left: defect-type share, labeled wafers vs all wafers. Right: lot yield histogram."""
    setup_style()
    tr = pred[pred["split"] == "train"]
    labeled = tr[tr["label"].notna()]
    by_label = (
        labeled["label"].value_counts(normalize=True).reindex(DEFECTS, fill_value=0)
    )
    by_model = (
        tr["pred_name"].value_counts(normalize=True).reindex(DEFECTS, fill_value=0)
    )
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(26, 9))
    pos = np.arange(len(DEFECTS))
    ax0.bar(
        pos - 0.2, 100 * by_label, 0.4, label="labeled wafers (labels)", color="#b9ab8c"
    )
    ax0.bar(pos + 0.2, 100 * by_model, 0.4, label="all wafers (model)", color="#1f4d3a")
    ax0.set_xticks(pos, DEFECTS, rotation=30, ha="right")
    ax0.set(
        ylabel="% of train wafers", title="Defect types: labeled sample vs whole fab"
    )
    ax0.legend()
    lt = lots[lots["split"] == "train"]
    ax1.hist(100 * lt["yield"], bins=50, color="#1f4d3a")
    ax1.set(
        xlabel="Lot yield (% good dies)",
        ylabel="Train lots",
        title="Lot yield, train lots",
    )
    fig.tight_layout()
    save(fig, "lot_baseline.png")


def main() -> None:
    """Build the lot table, the train baseline and the yield summary; save them."""
    pred = pd.read_parquet(PREDICTIONS)
    lots = lot_table(pred)
    lots.to_parquet(LOT_TABLE)
    out = {
        "labeled_val_f1_check": round(labeled_val_f1(pred), 4),
        "n_lots": lots["split"].value_counts().to_dict(),
        "baseline_train": baseline(lots),
        "yield_train": yield_summary(pred, lots),
        "label_bias_train": label_bias(pred),
    }
    print(json.dumps(out, indent=2))
    (METRICS_DIR / "lot_baseline.json").write_text(json.dumps(out, indent=2) + "\n")
    plot_baseline(pred, lots)


if __name__ == "__main__":
    main()
