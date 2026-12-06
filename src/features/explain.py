"""Week 5, day 14: Grad-CAM heatmaps for the frozen model.

Grad-CAM answers "which dies made the model say this class?":
  1. run the wafer through the CNN and keep the last conv layer's output
     (256 feature maps of 8x8, each a detector for some shape);
  2. backpropagate the chosen class score to those maps: the gradient says how
     much each map pushes that class up;
  3. weight each map by its mean gradient, add them up, keep the positive part;
  4. upsample to the 64x64 input, zero it outside the wafer, scale to 0..1.
The result is a heatmap: hot dies are the ones the decision rests on.
It explains the model, not the defect's physical cause. Day 15 checks whether
the hot dies really matter (remove them and see the score drop).
Run: python -m src.features.explain
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data.plot_utils import CLASSES, DEFECTS, FONT_SIZE, draw_map, save, setup_style
from src.features.frozen import load_frozen_model
from src.models.dataset import WaferDataset

N_EXAMPLES = 3  # wafers per defect type in the figure
SEED = 0


def target_layer(model: nn.Module) -> nn.Module:
    """Last ReLU of the last conv block: 256 maps of 8x8, before the final pooling."""
    return model.blocks[-1][-2]


def grad_cam(
    model: nn.Module, x: torch.Tensor, target: torch.Tensor | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Heatmaps (N, H, W) in 0..1 for the target classes (default: predicted), and the targets.

    Works on the frozen model too: gradients flow through the input, not the weights.
    """
    store = {}

    def keep(_module, _inputs, out):
        store["act"] = out
        out.register_hook(lambda grad: store.__setitem__("grad", grad))

    model.eval()
    hook = target_layer(model).register_forward_hook(keep)
    try:
        x = x.clone().requires_grad_(True)
        logits = model(x)
        if target is None:
            target = logits.argmax(dim=1)
        logits.gather(1, target[:, None]).sum().backward()
    finally:
        hook.remove()
    act, grad = store["act"].detach(), store["grad"]
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[
        :, 0
    ]
    cam = cam * (x.detach()[:, 0] > 0)  # channel 0 = wafer area: no heat outside it
    return normalize(cam).numpy(), target.numpy()


def normalize(cam: torch.Tensor) -> torch.Tensor:
    """Scale each heatmap to 0..1 (an all-zero map stays zero)."""
    peak = cam.flatten(1).max(dim=1).values.clamp(min=1e-12)
    return cam / peak[:, None, None]


def pick_examples(
    data: WaferDataset, model: nn.Module, n: int = N_EXAMPLES, seed: int = SEED
) -> dict[str, list[int]]:
    """Per defect type, n random val wafers the model classifies correctly."""
    rng = np.random.default_rng(seed)
    picks = {}
    for name in DEFECTS:
        c = CLASSES.index(name)
        rows = []
        for i in rng.permutation(np.flatnonzero(data.labels == c)):
            x, _ = data[int(i)]
            with torch.no_grad():
                if model(x[None]).argmax(dim=1).item() == c:
                    rows.append(int(i))
            if len(rows) == n:
                break
        picks[name] = rows
    return picks


def to_map(x: torch.Tensor) -> np.ndarray:
    """Back from the 2-channel input to a 0/1/2 map for drawing."""
    return (x[0] + x[1]).numpy()


def draw_heat(ax: plt.Axes, wafer_map: np.ndarray, cam: np.ndarray) -> None:
    """Heatmap over a grey wafer, outside area left blank."""
    ax.imshow(wafer_map > 0, cmap="gray", vmin=0, vmax=1.6, interpolation="nearest")
    heat = np.ma.masked_where(wafer_map == 0, cam)
    ax.imshow(heat, cmap="inferno", vmin=0, vmax=1, alpha=0.75, interpolation="nearest")
    ax.axis("off")


def plot_heatmaps(
    data: WaferDataset, model: nn.Module, picks: dict[str, list[int]]
) -> None:
    """One row per defect type: each example as map, then its Grad-CAM heatmap."""
    setup_style()
    cols = 2 * N_EXAMPLES
    fig, axes = plt.subplots(
        len(DEFECTS), cols, figsize=(cols * 3.6, len(DEFECTS) * 4.0)
    )
    for r, name in enumerate(DEFECTS):
        for ax in axes[r]:
            ax.axis("off")
        if not picks[name]:
            continue
        x = torch.stack([data[i][0] for i in picks[name]])
        cams, _ = grad_cam(model, x)
        for j in range(len(x)):
            wafer = to_map(x[j])
            draw_map(axes[r, 2 * j], wafer, name if j == 0 else None)
            draw_heat(axes[r, 2 * j + 1], wafer, cams[j])
    fig.suptitle(
        "Grad-CAM of the frozen model: map, then the dies its decision rests on",
        fontsize=FONT_SIZE + 4,
    )
    fig.tight_layout()
    save(fig, "gradcam_by_type.png")


def main() -> None:
    """Heatmaps for N_EXAMPLES correctly classified val wafers of every defect type."""
    model = load_frozen_model()
    data = WaferDataset("val")
    picks = pick_examples(data, model)
    print({k: len(v) for k, v in picks.items()})
    plot_heatmaps(data, model, picks)


if __name__ == "__main__":
    main()
