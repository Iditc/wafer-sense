"""Day 9: find val wafers whose label is probably wrong.

A val wafer is a suspect when two views agree with each other and disagree
with its label:
  model     - the frozen cnn_cosine predicts another class with probability >= P_MIN
  neighbors - at least AGREE_MIN of its K nearest train wafers carry that same class
Suspect score = model probability x neighbor share (higher = more likely wrong).
A third view, the labels of nearby wafers in the same lot, sorts the suspects
into tiers (see lot_support.py).

Only val is checked: the frozen model was trained on the train labels and has
memorized them, so it would rarely disagree with a train label, right or wrong.
A suspect is a wafer to re-check, not a proven error.
Run: python -m src.active.label_check
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.active.lot_support import TIERS, add_lot_support
from src.config import METRICS_DIR
from src.data.plot_utils import CLASSES, display, draw_map, save, setup_style
from src.features.frozen import load_frozen_embeddings
from src.features.retrieval import split_wafer_ids
from src.features.retrieval_review import split_maps
from src.models.embed_eval import nearest
from src.openset.compare_scores import load_head
from src.openset.scores import logits

K = 5
AGREE_MIN = 4  # of K neighbors
P_MIN = 0.9
N_SHOWN = 24  # suspects drawn in the figure


def predict(x: np.ndarray, head: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Predicted class and its probability from the frozen class head."""
    probs = torch.softmax(torch.from_numpy(logits(x, *head)).double(), dim=1).numpy()
    return probs.argmax(axis=1), probs.max(axis=1)


def neighbor_vote(
    query: np.ndarray, gallery: np.ndarray, gallery_y: np.ndarray, k: int = K
) -> tuple[np.ndarray, np.ndarray]:
    """Most common class among the k nearest gallery wafers, and its share."""
    _, idx = nearest(query, gallery, k)
    counts = np.stack(
        [(gallery_y[idx] == c).sum(axis=1) for c in range(len(CLASSES))], 1
    )
    return counts.argmax(axis=1), counts.max(axis=1) / k


def find_suspects(
    y: np.ndarray,
    pred: np.ndarray,
    prob: np.ndarray,
    vote: np.ndarray,
    share: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rows where model and neighbors agree on another class, ranked by score."""
    flag = (pred != y) & (vote == pred) & (prob >= P_MIN) & (share >= AGREE_MIN / K)
    rows = np.flatnonzero(flag)
    score = prob[rows] * share[rows]
    order = np.argsort(-score, kind="stable")
    return rows[order], score[order]


def share_by_class(y: np.ndarray, suspects: np.ndarray) -> dict[str, dict]:
    """Per labeled class: wafers, suspects and their share."""
    table = {}
    for c, name in enumerate(CLASSES):
        n = int((y == c).sum())
        s = int((y[suspects] == c).sum())
        table[display(name)] = {
            "wafers": n,
            "suspects": s,
            "share": round(s / max(n, 1), 4),
        }
    return table


def plot_suspects(
    rows: np.ndarray, y: np.ndarray, pred: np.ndarray, tiers: list[str]
) -> None:
    """Top suspects: map, given label, the class model and neighbors agree on, tier."""
    setup_style()
    maps, cache_rows = split_maps("val")
    n = min(N_SHOWN, len(rows))
    cols = 6
    n_rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols, figsize=(cols * 4.2, 5.6 * n_rows))
    for ax in axes.flat:
        ax.axis("off")
    for i, (r, t) in enumerate(zip(rows[:n], tiers[:n])):
        title = f"label {display(CLASSES[y[r]])}\n-> {display(CLASSES[pred[r]])}\n[{t}]"
        draw_map(axes.flat[i], maps[cache_rows[r]], title)
    fig.suptitle(
        "Val wafers whose label model and neighbors both reject (top suspects)"
    )
    fig.tight_layout()
    save(fig, "label_check_suspects.png")


def suspect_records(
    rows: np.ndarray,
    score: np.ndarray,
    ids: np.ndarray,
    y: np.ndarray,
    pred: np.ndarray,
) -> list[dict]:
    """One JSON-ready record per suspect, with its lot support and tier."""
    records = [
        {
            "wafer_id": int(ids[r]),
            "label": display(CLASSES[y[r]]),
            "model_and_neighbors": display(CLASSES[pred[r]]),
            "score": round(float(s), 4),
        }
        for r, s in zip(rows, score)
    ]
    add_lot_support(records, ids[rows], pred[rows], y[rows])
    return records


def main() -> None:
    """Score every val wafer, save the ranked list, shares, tiers and the figure."""
    train_x, train_y = load_frozen_embeddings("train")
    val_x, val_y = load_frozen_embeddings("val")
    pred, prob = predict(val_x, load_head("cnn_cosine"))
    vote, share = neighbor_vote(val_x, train_x, train_y)
    rows, score = find_suspects(val_y, pred, prob, vote, share)
    records = suspect_records(rows, score, split_wafer_ids("val"), val_y, pred)
    tiers = [rec["tier"] for rec in records]
    by_tier = {t: tiers.count(t) for t in TIERS}
    print(f"{len(rows)} suspects of {len(val_y):,} val wafers | by tier: {by_tier}")
    out = {
        "split": "val",
        "rule": {"k": K, "agree_min": AGREE_MIN, "p_min": P_MIN},
        "n_wafers": len(val_y),
        "n_suspects": len(rows),
        "share": round(len(rows) / len(val_y), 4),
        "by_class": share_by_class(val_y, rows),
        "by_tier": by_tier,
        "suspects": records,
    }
    (METRICS_DIR / "label_check_val.json").write_text(json.dumps(out, indent=2) + "\n")
    plot_suspects(rows, val_y, pred, tiers)


if __name__ == "__main__":
    main()
