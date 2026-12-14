"""Week 6, day 18 (idea 1): stacked-map test - do dies fail at the SAME spot across a lot?

A tool that goes bad tends to hit the same place on every wafer it touches
(lot20555: a scratch in the same corner on all 13 wafers). Fabs look for this
by stacking a lot's wafer maps. Here, on the 64x64 grid (all wafers of a lot
share one grid):
  1. c_d   = wafers of the lot failing at pixel d;
  2. lam_d = expected count if each wafer's failures fell at random, given
     how often that wafer fails (f_w) and how failure-prone pixel d is in
     general (g_d, learned on train wafers: edges fail more than the centre);
  3. pixel score = -log10 P(Poisson(lam_d) >= c_d); lot score = the highest.
The lot's p-value is how often train lots of similar size score as high
(empirical, so the max over 4096 pixels needs no formula).
It uses the raw maps only: no classifier, so model misses do not matter, and
it says WHERE on the wafer the problem is.
Run: python -m src.features.stacked_map
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import METRICS_DIR, PROCESSED_DIR
from src.data.cache_maps import load_cache
from src.data.plot_utils import FONT_SIZE, save, setup_style
from src.features.lot_predict import PREDICTIONS

PROPENSITY = PROCESSED_DIR / "pixel_propensity.npy"
SCORES = PROCESSED_DIR / "stacked_scores.parquet"
SIZE_BINS = (0, 10, 20, 26)  # lots compared with train lots of a similar size
HOT = 4.0  # pixel score marking a hot pixel in figures and counts
CHUNK = 20_000


def pixel_propensity(maps: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """g_d: fail rate at each pixel (where a die exists) over the mean fail rate."""
    fails = np.zeros(maps.shape[1:], dtype=np.float64)
    present = np.zeros(maps.shape[1:], dtype=np.float64)
    for start in range(0, len(rows), CHUNK):
        m = np.asarray(maps[np.sort(rows[start : start + CHUNK])])
        fails += (m == 2).sum(axis=0)
        present += (m > 0).sum(axis=0)
    rate = np.divide(fails, present, out=np.zeros_like(fails), where=present > 0)
    return rate / (fails.sum() / present.sum())


def lot_scan(m: np.ndarray, g: np.ndarray) -> tuple[float, np.ndarray]:
    """Highest pixel score of one lot's stacked map, and the score map (n x H x W input)."""
    die, fail = m > 0, m == 2
    f = fail.sum(axis=(1, 2)) / np.maximum(die.sum(axis=(1, 2)), 1)
    lam = (die * np.minimum(1.0, f[:, None, None] * g[None])).sum(axis=0)
    count = fail.sum(axis=0)
    score = np.zeros(g.shape)
    test = count >= 2
    if test.any():
        sf = stats.poisson.sf(count[test] - 1, np.maximum(lam[test], 1e-12))
        score[test] = -np.log10(np.maximum(sf, 1e-300))
    return float(score.max()), score


def score_lots(
    pred: pd.DataFrame, maps: np.ndarray, ids: np.ndarray, g: np.ndarray
) -> pd.DataFrame:
    """Score every lot: size, split, top pixel score and number of hot pixels."""
    pos = pd.Series(np.arange(len(ids)), index=ids)
    pred = pred.assign(row=pos.loc[pred["wafer_id"]].to_numpy()).sort_values("row")
    out = []
    for lot, df in pred.groupby("lot_name", sort=False):
        m = np.asarray(maps[df["row"].to_numpy()])
        top, score = lot_scan(m, g)
        out.append((lot, df["split"].iloc[0], len(df), top, int((score > HOT).sum())))
    return pd.DataFrame(out, columns=["lot_name", "split", "n", "score", "n_hot"])


def empirical_p(scores: pd.DataFrame) -> pd.Series:
    """Share of train lots in the same size bin scoring at least as high (+1 smoothing)."""
    size_bin = pd.cut(scores["n"], SIZE_BINS, right=False)
    p = pd.Series(1.0, index=scores.index)
    for b in size_bin.unique():
        here = size_bin == b
        ref = np.sort(
            scores.loc[here & (scores["split"] == "train"), "score"].to_numpy()
        )
        above = len(ref) - np.searchsorted(
            ref, scores.loc[here, "score"].to_numpy(), side="left"
        )
        p[here] = (above + 1) / (len(ref) + 1)
    return p


def plot_top(
    scores: pd.DataFrame,
    pred: pd.DataFrame,
    maps: np.ndarray,
    ids: np.ndarray,
    g: np.ndarray,
    k: int = 4,
) -> None:
    """Stacked failure map and hot pixels of the k most suspicious val lots."""
    setup_style()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    top = scores[scores["split"] == "val"].nsmallest(k, ["p", "n_hot"])
    fig, axes = plt.subplots(2, k, figsize=(k * 5.5, 11))
    for j, row in enumerate(top.itertuples()):
        rows = np.sort(
            pos.loc[pred.loc[pred["lot_name"] == row.lot_name, "wafer_id"]].to_numpy()
        )
        m = np.asarray(maps[rows])
        _, score = lot_scan(m, g)
        axes[0, j].imshow((m == 2).mean(axis=0), cmap="inferno", vmin=0, vmax=1)
        axes[0, j].set_title(
            f"{row.lot_name} ({row.n} wafers)\nshare failing per die",
            fontsize=FONT_SIZE - 2,
        )
        axes[1, j].imshow(
            np.where(m[0] > 0, score, np.nan),
            cmap="viridis",
            vmin=0,
            vmax=max(score.max(), HOT),
        )
        axes[1, j].set_title(
            f"pixel score (max {row.score:.0f})\n{row.n_hot} hot pixels, p = {row.p:.1e}",
            fontsize=FONT_SIZE - 2,
        )
        for ax in axes[:, j]:
            ax.axis("off")
    fig.suptitle("Stacked-map test: dies failing at the same spot across a lot (val)")
    fig.tight_layout()
    save(fig, "stacked_map_top.png")


def main() -> None:
    """Learn pixel propensity on train wafers, score train and val lots, save and plot."""
    pred = pd.read_parquet(PREDICTIONS, columns=["wafer_id", "lot_name", "split"])
    maps, ids = load_cache(64, "all")
    if PROPENSITY.exists():
        g = np.load(PROPENSITY)
    else:
        pos = pd.Series(np.arange(len(ids)), index=ids)
        g = pixel_propensity(
            maps, pos.loc[pred.loc[pred["split"] == "train", "wafer_id"]].to_numpy()
        )
        np.save(PROPENSITY, g)
    scores = score_lots(pred, maps, ids, g)
    scores["p"] = empirical_p(scores)
    scores.to_parquet(SCORES, index=False)
    val = scores[scores["split"] == "val"]
    out = {
        "lots": scores["split"].value_counts().to_dict(),
        "val_alert_share": {
            str(lv): round(float((val["p"] < lv).mean()), 4)
            for lv in (1e-2, 3e-3, 1e-3)
        },
        "top_val": val.nsmallest(5, ["p", "n_hot"]).to_dict(orient="records"),
    }
    print(json.dumps(out, indent=2, default=str))
    (METRICS_DIR / "stacked_map_val.json").write_text(
        json.dumps(out, indent=2, default=str) + "\n"
    )
    plot_top(scores, pred, maps, ids, g)


if __name__ == "__main__":
    main()
