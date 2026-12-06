"""Week 5, day 15: do the Grad-CAM heatmaps point at dies that really matter?

Deletion test. For each correctly classified val defect wafer:
  1. rank its defective dies by Grad-CAM heat (hottest first);
  2. "repair" the top FRACS of them (defective -> normal die) and measure how
     much the model's probability for the wafer's class drops;
  3. repair the same number of defective dies chosen at random (N_RANDOM draws).
If the heatmap is faithful, repairing the hot dies hurts the score much more
than repairing random ones. Only defective dies are repaired: a normal die is
already "nothing", so heat on it cannot be tested this way.
Run: python -m src.features.faithfulness
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from src.config import METRICS_DIR
from src.data.plot_utils import CLASSES, DEFECTS, save, setup_style
from src.features.explain import grad_cam
from src.features.frozen import load_frozen_model
from src.models.dataset import WaferDataset

FRACS = (0.1, 0.2, 0.3, 0.5)  # share of the wafer's defective dies repaired
N_PER_TYPE = 100  # correctly classified val wafers per defect type (fewer if rare)
N_RANDOM = 3
SEED = 0


def class_prob(model: nn.Module, x: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """Model probability of each wafer's target class."""
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    return probs.gather(1, target[:, None])[:, 0].numpy()


def repair(x: torch.Tensor, dies: np.ndarray) -> torch.Tensor:
    """Copy of one wafer with these flat die positions turned from defective to normal."""
    out = x.clone()
    out[1].view(-1)[torch.from_numpy(dies)] = 0.0
    return out


def hot_order(x: torch.Tensor, cam: np.ndarray) -> np.ndarray:
    """Flat positions of the wafer's defective dies, hottest first."""
    dies = np.flatnonzero(x[1].numpy().ravel() > 0)
    return dies[np.argsort(-cam.ravel()[dies], kind="stable")]


def deletion_drops(
    model: nn.Module,
    x: torch.Tensor,
    target: torch.Tensor,
    rng: np.random.Generator,
    fracs: tuple[float, ...] = FRACS,
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Per fraction: probability drop per wafer for hot dies and for random dies (mean of draws)."""
    cams, _ = grad_cam(model, x, target)
    base = class_prob(model, x, target)
    orders = [hot_order(x[i], cams[i]) for i in range(len(x))]
    out = {}
    for f in fracs:
        n = [min(len(o), max(1, round(f * len(o)))) for o in orders]
        hot = torch.stack([repair(x[i], o[: n[i]]) for i, o in enumerate(orders)])
        rand = []
        for _ in range(N_RANDOM):
            picks = [
                rng.choice(o, size=n[i], replace=False) for i, o in enumerate(orders)
            ]
            batch = torch.stack([repair(x[i], p) for i, p in enumerate(picks)])
            rand.append(class_prob(model, batch, target))
        out[f] = (base - class_prob(model, hot, target), base - np.mean(rand, axis=0))
    return out


def correct_rows(
    data: WaferDataset, model: nn.Module, c: int, rng: np.random.Generator
) -> list[int]:
    """Up to N_PER_TYPE random val wafers of class c that the model gets right."""
    rows = rng.permutation(np.flatnonzero(data.labels == c))
    x = torch.stack([data[int(i)][0] for i in rows])
    with torch.no_grad():
        right = model(x).argmax(dim=1).numpy() == c
    return [int(i) for i in rows[right][:N_PER_TYPE]]


def summarize(drops: dict[float, tuple[np.ndarray, np.ndarray]]) -> dict[str, dict]:
    """Mean drops and the share of wafers where hot dies beat random ones, per fraction."""
    return {
        str(f): {
            "gradcam_drop": round(float(h.mean()), 4),
            "random_drop": round(float(r.mean()), 4),
            "gradcam_wins": round(float((h > r).mean()), 4),
        }
        for f, (h, r) in drops.items()
    }


def plot_curves(per_type: dict[str, dict]) -> None:
    """Mean probability drop vs share of defective dies repaired, one panel per type."""
    setup_style()
    fig, axes = plt.subplots(2, 4, figsize=(26, 12), sharey=True)
    for ax, name in zip(axes.flat, DEFECTS, strict=True):
        res = per_type[name]["by_frac"]
        fr = [100 * float(f) for f in res]
        ax.plot(
            fr,
            [v["gradcam_drop"] for v in res.values()],
            marker="o",
            label="Grad-CAM hot dies",
        )
        ax.plot(
            fr,
            [v["random_drop"] for v in res.values()],
            marker="s",
            ls="--",
            color="gray",
            label="random dies",
        )
        ax.set(
            title=f"{name} (n={per_type[name]['n']})",
            xlabel="% defective dies repaired",
        )
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Drop in class probability")
    axes[0, 0].legend()
    fig.suptitle("Deletion test: repairing the hottest dies vs random dies (val)")
    fig.tight_layout()
    save(fig, "gradcam_faithfulness.png")


def main() -> None:
    """Run the deletion test per defect type, save the metrics and the figure."""
    model, data, rng = (
        load_frozen_model(),
        WaferDataset("val"),
        np.random.default_rng(SEED),
    )
    per_type, pooled = {}, {f: ([], []) for f in FRACS}
    for name in DEFECTS:
        c = CLASSES.index(name)
        rows = correct_rows(data, model, c, rng)
        x = torch.stack([data[i][0] for i in rows])
        drops = deletion_drops(model, x, torch.full((len(rows),), c), rng)
        per_type[name] = {"n": len(rows), "by_frac": summarize(drops)}
        for f, (h, r) in drops.items():
            pooled[f][0].append(h.mean())
            pooled[f][1].append(r.mean())
        print(name, per_type[name])
    macro = {
        str(f): {
            "gradcam_drop": round(float(np.mean(h)), 4),
            "random_drop": round(float(np.mean(r)), 4),
        }
        for f, (h, r) in pooled.items()
    }
    print("macro", macro)
    out = {
        "split": "val",
        "fracs": FRACS,
        "n_random": N_RANDOM,
        "macro": macro,
        "per_type": per_type,
    }
    (METRICS_DIR / "gradcam_faithfulness_val.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    plot_curves(per_type)


if __name__ == "__main__":
    main()
