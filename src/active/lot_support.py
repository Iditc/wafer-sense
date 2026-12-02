"""Day 9, third view: what do the wafers next to a suspect in its lot say?

Wafers of one lot go through the same tools one after another, so a defect
pattern often repeats on wafers with nearby indices. For each suspect, the
labeled wafers within WINDOW indices in the same lot (the suspect itself
excluded; fewer at the start or end of a lot) vote for the model's class or
for the given label. This view does not use our model at all.

It checks consistency, not truth: one person probably labeled the whole lot,
so a lot can repeat the same mistake. And O.K. is common (~85% of labels), so
an O.K. neighbor says almost nothing: only neighbors with a defect vote.
A suspect whose model class or label is O.K. can therefore only be backed on
its defect side.
Tiers: strong (lot backs the model), lot_consistent (lot backs the label),
medium (a tie, or fewer than MIN_LABELED labeled neighbors).
"""

import numpy as np
import pandas as pd

from src.config import WAFERS_PARQUET
from src.data.plot_utils import CLASSES

WINDOW = 3
MIN_LABELED = 2
TIERS = ("strong", "medium", "lot_consistent")
OK = CLASSES.index("none")  # O.K. neighbors do not vote


def load_lot_meta() -> pd.DataFrame:
    """Lot, index in lot and class index (-1 = unlabeled) of every wafer, by wafer_id."""
    meta = pd.read_parquet(
        WAFERS_PARQUET, columns=["wafer_id", "lot_name", "wafer_index", "failure_type"]
    )
    index = {c: i for i, c in enumerate(CLASSES)}
    meta["y"] = meta["failure_type"].map(index).fillna(-1).astype(int)
    return meta.set_index("wafer_id")[["lot_name", "wafer_index", "y"]]


def lot_support(
    meta: pd.DataFrame, wafer_id: int, model_class: int, label_class: int
) -> dict:
    """Labeled lot neighbors within WINDOW, and how many back the model or the label."""
    me = meta.loc[wafer_id]
    lot = meta[meta["lot_name"] == me["lot_name"]]
    near = lot[
        ((lot["wafer_index"] - me["wafer_index"]).abs() <= WINDOW)
        & (lot.index != wafer_id)
    ]
    labels = near["y"].to_numpy()
    labels = labels[labels >= 0]
    defects = labels[labels != OK]
    return {
        "lot_labeled": len(labels),
        "lot_defects": len(defects),
        "lot_backs_model": int((defects == model_class).sum()),
        "lot_backs_label": int((defects == label_class).sum()),
    }


def tier(support: dict) -> str:
    """strong, medium or lot_consistent (see the module docstring)."""
    model, label = support["lot_backs_model"], support["lot_backs_label"]
    if support["lot_labeled"] < MIN_LABELED or model == label:
        return "medium"
    return "strong" if model > label else "lot_consistent"


def add_lot_support(
    suspects: list[dict], wafer_ids: np.ndarray, model: np.ndarray, label: np.ndarray
) -> None:
    """Add the lot counts and tier to each suspect record, in place."""
    meta = load_lot_meta()
    for rec, wid, m, lab in zip(suspects, wafer_ids, model, label):
        rec.update(lot_support(meta, int(wid), int(m), int(lab)))
        rec["tier"] = tier(rec)
