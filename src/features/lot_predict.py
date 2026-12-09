"""Week 6, day 16 (part 1): frozen-model predictions and die counts for every wafer.

77% of lots have no labels at all, so lot-level statistics must come from the
model, not from labels. This runs the frozen cnn_cosine on every train and val
wafer (labeled or not) and counts each wafer's dies on its ORIGINAL map
(not the 64x64 copy), so yield numbers are exact.
Test wafers are skipped: the test set stays closed until day 30.
Needs the all-wafer cache: python -m src.data.cache_maps --all
Run: python -m src.features.lot_predict
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from src.config import PROCESSED_DIR, SPLIT_PARQUET, WAFERS_PARQUET
from src.data.cache_maps import load_cache
from src.data.plot_utils import CLASSES
from src.features.frozen import load_frozen_model

PREDICTIONS = PROCESSED_DIR / "predictions_trainval.parquet"
SPLITS = ("train", "val")
BATCH = 2048


def encode_batch(maps: np.ndarray) -> torch.Tensor:
    """0/1/2 maps (N, H, W) to the 2-channel model input: wafer area, defect."""
    return torch.from_numpy(np.stack([maps > 0, maps == 2], axis=1).astype(np.float32))


@torch.no_grad()
def predict_rows(
    model: torch.nn.Module, maps: np.ndarray, rows: np.ndarray, batch: int = BATCH
):
    """Predicted class and its probability for the given (sorted) cache rows, in order."""
    preds, probs = [], []
    for start in range(0, len(rows), batch):
        x = encode_batch(np.asarray(maps[rows[start : start + batch]]))
        p = torch.softmax(model(x), dim=1)
        preds.append(p.argmax(dim=1).numpy())
        probs.append(p.max(dim=1).values.numpy())
        if (start // batch) % 50 == 0:
            print(f"  {start + len(x):,} / {len(rows):,}", flush=True)
    return np.concatenate(preds), np.concatenate(probs)


def die_counts(keep: set[int]) -> pd.DataFrame:
    """Dies and failing dies per wafer, counted on the original maps."""
    out = []
    cols = ["wafer_id", "map_flat"]
    for batch in pq.ParquetFile(WAFERS_PARQUET).iter_batches(20_000, columns=cols):
        df = batch.to_pandas()
        df = df[df["wafer_id"].isin(keep)]
        dies = [np.asarray(m, dtype=np.uint8) for m in df["map_flat"]]
        out.append(
            pd.DataFrame(
                {
                    "wafer_id": df["wafer_id"].to_numpy(),
                    "n_dies": [int((m > 0).sum()) for m in dies],
                    "n_fail": [int((m == 2).sum()) for m in dies],
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def wafer_meta() -> pd.DataFrame:
    """Lot, index in lot, split and label (None = unlabeled) of train and val wafers."""
    meta = pd.read_parquet(
        WAFERS_PARQUET, columns=["wafer_id", "lot_name", "wafer_index", "failure_type"]
    ).merge(
        pd.read_parquet(SPLIT_PARQUET, columns=["wafer_id", "split"]), on="wafer_id"
    )
    return meta[meta["split"].isin(SPLITS)].rename(columns={"failure_type": "label"})


def build_predictions() -> pd.DataFrame:
    """One row per train/val wafer: meta, predicted class and probability, die counts."""
    meta = wafer_meta()
    maps, ids = load_cache(64, "all")
    pos = pd.Series(np.arange(len(ids)), index=ids)
    rows = np.sort(pos.loc[meta["wafer_id"]].to_numpy())
    print(f"Predicting {len(rows):,} wafers on CPU")
    pred, prob = predict_rows(load_frozen_model(), maps, rows)
    preds = pd.DataFrame({"wafer_id": ids[rows], "pred": pred, "prob": prob})
    preds["pred_name"] = [CLASSES[c] for c in preds["pred"]]
    print("Counting dies on the original maps")
    counts = die_counts(set(meta["wafer_id"]))
    out = meta.merge(preds, on="wafer_id").merge(counts, on="wafer_id")
    if len(out) != len(meta):
        raise RuntimeError(f"{len(meta) - len(out)} wafers lost while merging")
    return out


def main() -> None:
    """Build and save the predictions table."""
    out = build_predictions()
    out.to_parquet(PREDICTIONS, index=False)
    print(
        f"Saved {PREDICTIONS.name}: {len(out):,} wafers, {out['lot_name'].nunique():,} lots"
    )


if __name__ == "__main__":
    main()
