"""Tests of the Grad-CAM deletion test (week 5, day 15)."""

import numpy as np
import torch
from torch import nn

from src.features import faithfulness as fa


def wafer(size: int = 8) -> torch.Tensor:
    """A square 'wafer': every die inside, the left half defective."""
    x = torch.zeros(2, size, size)
    x[0] = 1.0
    x[1, :, : size // 2] = 1.0
    return x


class LeftCornerModel(nn.Module):
    """Class 1 score = number of defective dies in the top-left 4x4 corner."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        score = x[:, 1, :4, :4].sum(dim=(1, 2))
        return torch.stack([torch.zeros_like(score), score / 4], dim=1)


def test_repair_turns_only_the_given_dies_normal():
    """Chosen defective dies become normal; the wafer area and the input are unchanged."""
    x = wafer()
    out = fa.repair(x, np.array([0, 1]))
    assert out[1].view(-1)[:2].tolist() == [0.0, 0.0]
    assert out[1].sum() == x[1].sum() - 2 and torch.equal(out[0], x[0])
    assert x[1].view(-1)[0] == 1.0


def test_hot_order_lists_defective_dies_hottest_first():
    """Only defective dies, ranked by heat."""
    x = wafer(4)  # defective: columns 0-1
    cam = np.zeros((4, 4))
    cam[3, 1], cam[0, 0] = 1.0, 0.5
    order = fa.hot_order(x, cam)
    assert set(order) == set(np.flatnonzero(x[1].numpy().ravel()))
    assert order[:2].tolist() == [13, 0]


def test_hot_dies_the_model_uses_beat_random_dies(monkeypatch):
    """If the heat sits on the dies the model counts, repairing them hurts more."""
    cam = np.zeros((1, 8, 8))
    cam[0, :4, :4] = 1.0  # heat exactly where the model looks

    monkeypatch.setattr(fa, "grad_cam", lambda model, x, target: (cam, target.numpy()))
    drops = fa.deletion_drops(
        LeftCornerModel(),
        wafer()[None],
        torch.tensor([1]),
        np.random.default_rng(0),
        fracs=(0.25,),
    )
    hot, rand = drops[0.25]
    assert hot[0] > rand[0] > 0


def test_summarize_reports_means_and_win_share():
    """Mean drops per method and the share of wafers where Grad-CAM wins."""
    out = fa.summarize({0.1: (np.array([0.5, 0.1]), np.array([0.2, 0.2]))})
    assert out["0.1"] == {"gradcam_drop": 0.3, "random_drop": 0.2, "gradcam_wins": 0.5}
