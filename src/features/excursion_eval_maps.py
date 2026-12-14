"""Week 6, day 18 (idea 7): all four lot tests on excursions injected INTO THE MAPS.

The first evaluation (excursion_eval.py) swapped predictions, which cannot
test the stacked-map test (it reads maps, not predictions). Here an
excursion is drawn onto real wafers:
  1. pick a QUIET val lot (MIN_N+ wafers, no test below QUIET_P);
  2. take one real labeled val wafer of type t as a stamp (its failing dies);
  3. stamp m wafers of the lot - spread at random or as a run - keeping each
     stamped die with probability KEEP, so the copies are similar, not identical;
  4. re-run the frozen classifier on the stamped wafers (its misses count);
  5. run the rate, run, change and stacked tests; a catch is an alert for
     type t (rate, run, change) or any stacked alert on the lot.
False alerts: share of real val lots with any alert at the same level.
Run (after excursion.py and stacked_map.py): python -m src.features.excursion_eval_maps
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import METRICS_DIR
from src.data.cache_maps import load_cache
from src.data.plot_utils import CLASSES, DEFECTS, save, setup_style
from src.features import excursion as ex
from src.features import stacked_map as sm
from src.features.frozen import load_frozen_model
from src.features.lot_predict import PREDICTIONS, encode_batch

QUIET_P = 0.05
MIN_N = 20
SIZES = (2, 4, 6, 10, 15)
KINDS = ("spread", "run")
LOTS_PER_CELL = 40
KEEP = 0.8
LEVELS = tuple(float(10.0**-x) for x in np.arange(1, 6.5, 0.5))
ALERT_BUDGET = 0.035  # same budget as chosen on day 18 (about p < 0.003)
TESTS = ("rate", "run", "change", "stacked")
SEED = 0


def stamp(
    m: np.ndarray, pos: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Copy of a lot's maps with the stamp's failing dies drawn onto wafers `pos`."""
    out = m.copy()
    for i in pos:
        hit = mask & (rng.random(mask.shape) < KEEP) & (out[i] > 0)
        out[i][hit] = 2
    return out


def positions(n: int, m: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Wafer positions to stamp: a run of m, or m at random."""
    if kind == "run":
        start = int(rng.integers(0, n - m + 1))
        return np.arange(start, start + m)
    return np.sort(rng.choice(n, size=m, replace=False))


@torch.no_grad()
def classify(model: torch.nn.Module, maps: np.ndarray) -> np.ndarray:
    """Predicted class names for a stack of maps."""
    out = []
    for start in range(0, len(maps), 1024):
        out.append(
            model(encode_batch(maps[start : start + 1024])).argmax(dim=1).numpy()
        )
    return np.array(CLASSES)[np.concatenate(out)] if out else np.array([], dtype=str)


def stacked_p(ref: pd.DataFrame, n: int, score: float) -> float:
    """Empirical p of a stacked score against train lots of a similar size."""
    lo = max(b for b in sm.SIZE_BINS if b <= n)
    hi = min(b for b in sm.SIZE_BINS if b > n)
    s = ref.loc[(ref["n"] >= lo) & (ref["n"] < hi), "score"].to_numpy()
    return float(((s >= score).sum() + 1) / (len(s) + 1))


def build(
    val: pd.DataFrame,
    lots: np.ndarray,
    maps,
    pos: pd.Series,
    ref: pd.DataFrame,
    g: np.ndarray,
    rng: np.random.Generator,
):
    """Inject every (kind, type, m) cell; return the injected predictions and per-lot truth with stacked p."""
    model = load_frozen_model()
    lab = val[val["label"].notna()]
    groups = {
        k: v.sort_values("wafer_index")
        for k, v in val[val["lot_name"].isin(lots)].groupby("lot_name")
    }
    frames, truth = [], []
    for kind in KINDS:
        for t in DEFECTS:
            donors = lab.loc[lab["label"] == t, "wafer_id"].to_numpy()
            for m in SIZES:
                for i, lot in enumerate(rng.choice(lots, size=LOTS_PER_CELL)):
                    df = groups[lot].copy()
                    base = np.asarray(maps[pos.loc[df["wafer_id"]].to_numpy()])
                    mask = np.asarray(maps[pos[rng.choice(donors)]]) == 2
                    where = positions(len(df), m, kind, rng)
                    new = stamp(base, where, mask, rng)
                    df.iloc[where, df.columns.get_loc("pred_name")] = classify(
                        model, new[where]
                    )
                    name = f"{lot}|{kind}|{t}|{m}|{i}"
                    df["lot_name"] = name
                    frames.append(df)
                    score, _ = sm.lot_scan(new, g)
                    truth.append((name, t, kind, m, stacked_p(ref, len(df), score)))
    cols = ["lot_name", "type", "kind", "m", "stacked_p"]
    return pd.concat(frames, ignore_index=True), pd.DataFrame(truth, columns=cols)


def catches(det: pd.DataFrame, truth: pd.DataFrame, level: float) -> pd.DataFrame:
    """Per injected lot: which tests alerted on it (type-matched for the prediction tests)."""
    cols = ["lot_name", "type", "rate_p", "run_p", "change_p"]
    hits = truth.merge(det[cols], on=["lot_name", "type"], how="left").fillna(
        {"rate_p": 1.0, "run_p": 1.0, "change_p": 1.0}
    )
    for test in TESTS:
        hits[test] = hits[f"{test}_p"] < level
    hits["any"] = hits[list(TESTS)].any(axis=1)
    return hits


def real_alert_share(
    det: pd.DataFrame, scores: pd.DataFrame, level: float
) -> dict[str, float]:
    """Share of real val lots alerted by each test and by any test."""
    lots = scores.loc[scores["split"] == "val", ["lot_name", "p"]].set_index(
        "lot_name"
    )["p"]
    flags = pd.DataFrame(index=lots.index)
    for test in ("rate", "run", "change"):
        hit = det.loc[det[f"{test}_p"] < level, "lot_name"].unique()
        flags[test] = flags.index.isin(hit)
    flags["stacked"] = lots < level
    flags["any"] = flags.any(axis=1)
    return flags.mean().round(4).to_dict()


def plot(table: pd.DataFrame, curve: list[dict], level: float) -> None:
    """Catch rate vs stamped wafers per kind and test; alerts-vs-catches trade-off."""
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(33, 9))
    colors = {
        "rate": "#b9ab8c",
        "run": "#3b5b92",
        "change": "#7fa68a",
        "stacked": "#c2185b",
        "any": "#1f4d3a",
    }
    for ax, kind in zip(axes[:2], KINDS, strict=True):
        g = table[table["kind"] == kind].groupby("m")[list(colors)].mean()
        for test, color in colors.items():
            ax.plot(
                g.index,
                100 * g[test],
                marker="o",
                lw=3 if test == "any" else 2,
                color=color,
                label=test,
            )
        ax.set(
            xlabel="Stamped wafers in a lot of 20-25",
            ylabel="% of injected lots caught",
            title=f"{kind} injection",
            ylim=(-3, 103),
        )
        ax.grid(alpha=0.3)
    axes[0].legend()
    tr = pd.DataFrame(curve)
    for key, color in (
        ("spread_6", "#b9ab8c"),
        ("spread_10", "#7a6a48"),
        ("run_6", "#1f4d3a"),
    ):
        axes[2].plot(
            100 * tr["alert_share"],
            100 * tr[key],
            marker="o",
            lw=2.5,
            color=color,
            label=key.replace("_", ", ") + " wafers",
        )
    axes[2].axvline(100 * ALERT_BUDGET, color="#c2185b", ls="--", label="alert budget")
    axes[2].set(
        xscale="log",
        xlabel="% of real val lots alerted (log)",
        ylabel="% caught (any test)",
        title="Trade-off",
        ylim=(-3, 103),
    )
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    fig.suptitle(
        f"Excursions stamped into real wafer maps (val), alert at p < {level:.1g}"
    )
    fig.tight_layout()
    save(fig, "excursion_detection_maps.png")


def main() -> None:
    """Inject into maps, run all four tests, pick the level within budget, save and plot."""
    pred = pd.read_parquet(
        PREDICTIONS,
        columns=["wafer_id", "lot_name", "wafer_index", "split", "label", "pred_name"],
    )
    counts = ex.lot_counts(pred)
    train_c = counts[counts["split"] == "train"]
    params = {
        t: ex.fit_beta_binomial(train_c[t].to_numpy(), train_c["n"].to_numpy())
        for t in DEFECTS
    }
    det, scores, g = (
        pd.read_parquet(ex.DETECTIONS),
        pd.read_parquet(sm.SCORES),
        np.load(sm.PROPENSITY),
    )
    val = pred[pred["split"] == "val"]
    size = val.groupby("lot_name").size()
    loud = set(
        det.loc[det[["rate_p", "run_p", "change_p"]].min(axis=1) < QUIET_P, "lot_name"]
    )
    loud |= set(scores.loc[scores["p"] < QUIET_P, "lot_name"])
    lots = np.sort(size[(size >= MIN_N) & ~size.index.isin(loud)].index.to_numpy())
    maps, ids = load_cache(64, "all")
    pos = pd.Series(np.arange(len(ids)), index=ids)
    ref = scores[scores["split"] == "train"]
    injected, truth = build(val, lots, maps, pos, ref, g, np.random.default_rng(SEED))
    product = ex.lot_products()
    inj_det = ex.detect(injected, params, (ex.fit_products(counts, product), product))
    shares = {lv: real_alert_share(det, scores, lv) for lv in LEVELS}
    level = max(
        [lv for lv, s in shares.items() if s["any"] <= ALERT_BUDGET],
        default=min(LEVELS),
    )
    table = catches(inj_det, truth, level)
    curve = []
    for lv in LEVELS:
        h = catches(inj_det, truth, lv)
        row = {"level": lv, "alert_share": shares[lv]["any"]}
        for kind, m in (("spread", 6), ("spread", 10), ("run", 6)):
            row[f"{kind}_{m}"] = round(
                float(h.loc[(h["kind"] == kind) & (h["m"] == m), "any"].mean()), 3
            )
        curve.append(row)
    out = {
        "quiet_lots": len(lots),
        "injected_lots": len(truth),
        "operating_level": level,
        "real_alert_share": shares[level],
        "caught": table.groupby(["kind", "m"])[[*TESTS, "any"]]
        .mean()
        .round(3)
        .reset_index()
        .to_dict(orient="records"),
        "tradeoff": curve,
    }
    print(json.dumps(out, indent=2))
    (METRICS_DIR / "excursion_eval_maps_val.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    plot(table, curve, level)


if __name__ == "__main__":
    main()
