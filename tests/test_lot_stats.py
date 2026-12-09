"""Tests of all-wafer predictions and lot statistics (week 6, day 16)."""

import numpy as np
import pandas as pd
import torch

from src.features import lot_predict as lp
from src.features import lot_stats as ls
from src.models.cnn import WaferCNN
from src.models.dataset import encode


def preds_frame() -> pd.DataFrame:
    """Two train lots and one val lot with known predictions and die counts."""
    return pd.DataFrame(
        {
            "wafer_id": range(8),
            "lot_name": ["A"] * 4 + ["B"] * 2 + ["V"] * 2,
            "split": ["train"] * 6 + ["val"] * 2,
            "label": ["none", "Center", None, None, "none", "none", None, None],
            "pred_name": [
                "none",
                "Center",
                "Center",
                "none",
                "none",
                "none",
                "Scratch",
                "Scratch",
            ],
            "n_dies": [100] * 8,
            "n_fail": [10, 30, 20, 0, 5, 5, 50, 50],
        }
    )


def test_encode_batch_matches_the_training_encoding():
    """The fast batch encoder gives the same input as the dataset's encode()."""
    maps = np.random.default_rng(0).integers(0, 3, (3, 8, 8)).astype(np.uint8)
    got = lp.encode_batch(maps).numpy()
    assert np.array_equal(got, np.stack([encode(m) for m in maps]))


def test_predict_rows_keeps_row_order_across_batches():
    """Small batches give the same predictions as one big batch."""
    torch.manual_seed(0)
    model = WaferCNN().eval()
    maps = np.random.default_rng(1).integers(0, 3, (7, 64, 64)).astype(np.uint8)
    rows = np.array([0, 2, 3, 5, 6])
    a, pa = lp.predict_rows(model, maps, rows, batch=2)
    b, pb = lp.predict_rows(model, maps, rows, batch=64)
    assert a.tolist() == b.tolist() and np.allclose(pa, pb, atol=1e-5) and len(a) == 5


def test_lot_table_shares_yield_and_dies_lost():
    """Class shares sum to 1; yield and dies lost come from the die counts."""
    lots = ls.lot_table(preds_frame())
    a = lots.loc["A"]
    assert a["n_wafers"] == 4 and a["Center"] == 0.5 and a["defect_share"] == 0.5
    assert a["dies_lost"] == 60 and abs(a["yield"] - 0.85) < 1e-9
    assert np.allclose(lots[ls.CLASSES].sum(axis=1), 1.0)


def test_dispersion_is_zero_for_equal_rates_and_large_for_spread_rates():
    """Lots with the pooled rate give 0; all-or-nothing lots give far more than 1."""
    n = pd.Series([10, 10, 10, 10])
    assert ls.dispersion(pd.Series([0.2] * 4), n) == 0
    assert ls.dispersion(pd.Series([0.0, 0.0, 0.0, 1.0]), n) > 5


def test_baseline_uses_train_lots_only():
    """A val lot full of Scratch does not change the Scratch baseline."""
    base = ls.baseline(ls.lot_table(preds_frame()))
    assert base["Scratch"]["pooled_rate"] == 0
    assert abs(base["Center"]["pooled_rate"] - 2 / 6) < 1e-4


def test_label_bias_compares_labels_and_model_on_full_lots():
    """Lot B is fully labeled; label and model agree there."""
    out = ls.label_bias(preds_frame())
    assert out["fully_labeled_lots"] == 1
    assert out["lot_defect_share_mean_abs_diff"] == 0
    assert abs(out["defect_share_labeled_wafers_by_label"] - 0.25) < 1e-9
