"""Tests of Grad-CAM (week 5, day 14)."""

import numpy as np
import torch

from src.features import explain as ex
from src.models.cnn import WaferCNN


def wafers(n: int = 2, size: int = 64) -> torch.Tensor:
    """Round wafers with random defective dies, in the 2-channel input format."""
    torch.manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    area = (((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (size / 2 - 2) ** 2).float()
    fail = (torch.rand(n, size, size) < 0.2).float() * area
    return torch.stack([area.expand(n, -1, -1), fail], dim=1)


def model() -> WaferCNN:
    """A small random CNN, frozen like the real one (no weight gradients)."""
    torch.manual_seed(0)
    net = WaferCNN().eval()
    net.requires_grad_(False)
    return net


def test_heatmap_matches_wafer_size_and_stays_in_0_1():
    """One heatmap per wafer, same height and width as the input, values in 0..1."""
    cam, target = ex.grad_cam(model(), wafers(3))
    assert cam.shape == (3, 64, 64) and target.shape == (3,)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6


def test_no_heat_outside_the_wafer():
    """Dies outside the round wafer area get zero heat."""
    x = wafers(2)
    cam, _ = ex.grad_cam(model(), x)
    assert np.all(cam[x[:, 0].numpy() == 0] == 0)


def test_heatmap_changes_with_the_target_class():
    """Explaining another class gives another map."""
    net, x = model(), wafers(1)
    a, _ = ex.grad_cam(net, x, torch.tensor([1]))
    b, _ = ex.grad_cam(net, x, torch.tensor([7]))
    assert not np.allclose(a, b)


def test_default_target_is_the_predicted_class():
    """Without a target, the class with the highest score is explained."""
    net, x = model(), wafers(2)
    _, target = ex.grad_cam(net, x)
    assert target.tolist() == net(x).argmax(dim=1).tolist()


def test_hook_is_removed_and_weights_stay_frozen():
    """The model is left as it was: no hook, no weight gradients."""
    net = model()
    ex.grad_cam(net, wafers(1))
    assert not ex.target_layer(net)._forward_hooks
    assert all(p.grad is None and not p.requires_grad for p in net.parameters())


def test_normalize_keeps_an_all_zero_map_zero():
    """A map with no positive evidence stays zero instead of dividing by zero."""
    out = ex.normalize(torch.stack([torch.zeros(4, 4), torch.full((4, 4), 2.0)]))
    assert torch.all(out[0] == 0) and torch.all(out[1] == 1)


def test_to_map_restores_the_0_1_2_values():
    """Input channels (wafer area, defect) go back to 0 outside, 1 normal, 2 defect."""
    x = torch.tensor([[[0.0, 1.0, 1.0]], [[0.0, 0.0, 1.0]]])
    assert ex.to_map(x).tolist() == [[0.0, 1.0, 2.0]]
