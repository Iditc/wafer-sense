"""Week 6, day 18: per-product vs fab-wide baseline for the rate test, on val.

Same injected lots as excursion_eval.py (predictions swapped in); the run and
change tests are the same for both, only the rate test's baseline differs.
Run: python -m src.features.product_compare
"""

import json

import numpy as np
import pandas as pd

from src.config import METRICS_DIR
from src.data.plot_utils import DEFECTS, display
from src.features import excursion as ex
from src.features import excursion_eval as ev
from src.features.lot_predict import PREDICTIONS
from src.features.product_baseline import PRIOR, fit, lot_products, rate_pvalues

SEED = 0


def compare(
    val_det: pd.DataFrame, inj_det: pd.DataFrame, truth: pd.DataFrame, n_lots: int
) -> list[dict]:
    """Per level: real val alert share and spread-injection catch rate, fab-wide vs per-product."""
    rows = []
    for lv in ev.LEVELS:
        row = {"level": lv}
        for tag, col in (("fab", "rate_p"), ("product", "rate_p_product")):
            alerted = val_det.loc[
                (val_det[col] < lv)
                | (val_det["run_p"] < lv)
                | (val_det["change_p"] < lv),
                "lot_name",
            ]
            row[f"{tag}_alert_share"] = round(alerted.nunique() / n_lots, 4)
            hits = truth.merge(
                inj_det[["lot_name", "type", col, "run_p", "change_p"]],
                on=["lot_name", "type"],
                how="left",
            ).fillna(1.0)
            caught = (hits[col] < lv) | (hits["run_p"] < lv) | (hits["change_p"] < lv)
            for kind, m in (("spread", 6), ("spread", 10), ("spread", 15), ("run", 6)):
                sel = (hits["kind"] == kind) & (hits["m"] == m)
                row[f"{tag}_{kind}_{m}"] = round(float(caught[sel].mean()), 3)
        rows.append(row)
    return rows


def main() -> None:
    """Fit both baselines on train lots, score real and injected val lots, compare."""
    pred = pd.read_parquet(
        PREDICTIONS, columns=["lot_name", "wafer_index", "split", "label", "pred_name"]
    )
    counts = ex.lot_counts(pred)
    product = lot_products()
    base = fit(counts, product)
    train_c = counts[counts["split"] == "train"]
    params = {
        t: ex.fit_beta_binomial(train_c[t].to_numpy(), train_c["n"].to_numpy())
        for t in DEFECTS
    }
    val = pred[pred["split"] == "val"]
    val_det = pd.read_parquet(ex.DETECTIONS)
    val_det["rate_p"] = val_det[
        "rate_p_fab"
    ]  # detections store the product p as rate_p
    val_det["rate_p_product"] = rate_pvalues(val_det, base, product)
    lots = ev.quiet_lots(val, val_det)
    injected, truth = ev.build_injected(
        val, lots, ev.donor_predictions(val), np.random.default_rng(SEED)
    )
    inj_det = ex.detect(injected, params)
    inj_det["rate_p_product"] = rate_pvalues(inj_det, base, product)
    out = {
        "prior_wafers": PRIOR,
        "kappa_per_type": {display(t): round(b["kappa"], 3) for t, b in base.items()},
        "kappa_fab_wide": {display(t): round(a + b, 3) for t, (a, b) in params.items()},
        "comparison": compare(val_det, inj_det, truth, val["lot_name"].nunique()),
    }
    print(json.dumps(out, indent=2))
    (METRICS_DIR / "product_baseline_val.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
