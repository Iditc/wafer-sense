"""Figure for day 17: the wafers of the most suspicious val lots, in wafer order.

Each wafer map is titled with its index and predicted type; wafers of the
alerted type are marked, so the run or the excess is visible at a glance.
Run after excursion.py: python -m src.features.excursion_plot
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.cache_maps import load_cache
from src.data.plot_utils import FONT_SIZE, display, draw_map, save, setup_style
from src.features.excursion import DETECTIONS
from src.features.lot_predict import PREDICTIONS

COLS = 13  # wafers per row: a 25-wafer lot fills two rows


def pick_lots(det: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(lot, type, test) for the strongest rate alert and the strongest run alert."""
    rate = det.nsmallest(1, "rate_p").iloc[0]
    run = det.nsmallest(1, "run_p").iloc[0]
    return [
        (rate["lot_name"], rate["type"], "rate"),
        (run["lot_name"], run["type"], "run"),
    ]


def plot_lots(picks: list[tuple[str, str, str]], det: pd.DataFrame) -> None:
    """Two rows of maps per lot; alerted-type wafers titled in red."""
    setup_style()
    pred = pd.read_parquet(
        PREDICTIONS, columns=["wafer_id", "lot_name", "wafer_index", "pred_name"]
    )
    maps, ids = load_cache(64, "all")
    pos = pd.Series(np.arange(len(ids)), index=ids)
    fig, axes = plt.subplots(
        2 * len(picks), COLS, figsize=(COLS * 2.6, len(picks) * 6.6)
    )
    for ax in axes.flat:
        ax.axis("off")
    for p, (lot, t, test) in enumerate(picks):
        wafers = pred[pred["lot_name"] == lot].sort_values("wafer_index")
        row = det[(det["lot_name"] == lot) & (det["type"] == t)].iloc[0]
        p_value = row["rate_p"] if test == "rate" else row["run_p"]
        for j, w in enumerate(wafers.itertuples()):
            ax = axes[2 * p + j // COLS, j % COLS]
            draw_map(ax, maps[pos[w.wafer_id]])
            hit = w.pred_name == t
            ax.set_title(
                f"#{w.wafer_index}",
                fontsize=FONT_SIZE - 4,
                color="#c2185b" if hit else "#5b665f",
                fontweight="bold" if hit else "normal",
            )
        axes[2 * p, 0].text(
            0,
            1.35,
            f"{lot}: {row['k']} of {row['n']} wafers {display(t)} "
            f"({test} test, p = {p_value:.1e}; longest run {row['run']})",
            transform=axes[2 * p, 0].transAxes,
            fontsize=FONT_SIZE,
            ha="left",
        )
    fig.tight_layout(h_pad=3)
    save(fig, "excursion_examples.png")


def main() -> None:
    """Plot the top rate alert and the top run alert among val lots."""
    det = pd.read_parquet(DETECTIONS)
    plot_lots(pick_lots(det), det)


if __name__ == "__main__":
    main()
