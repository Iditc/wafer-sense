"""Tests of the ArcFace head and loss (week 5, day 11)."""

import torch
import torch.nn.functional as F
from torch import nn

from src.models.arcface import ArcFaceLoss, CosineHead
from src.models.cnn import WaferCNN, load_cnn


def centered_head() -> CosineHead:
    """A 3-class head whose class centers are the first 3 axes."""
    head = CosineHead(dim=4, n_classes=3)
    with torch.no_grad():
        head.weight.copy_(torch.eye(3, 4))
    return head


def test_loss_lower_for_well_separated_classes():
    """Embeddings on their own class axis beat embeddings halfway between classes."""
    head, loss = centered_head(), ArcFaceLoss()
    y = torch.tensor([0, 1, 2])
    separated = torch.eye(3, 4)
    mixed = torch.eye(3, 4) + torch.eye(3, 4).roll(1, dims=0)
    assert loss(head(separated), y) < loss(head(mixed), y)


def test_gradients_finite_even_at_perfect_alignment():
    """cos = 1 exactly would give acos an infinite gradient; the clamp prevents it."""
    head = centered_head()
    emb = torch.eye(3, 4).requires_grad_()
    ArcFaceLoss()(head(emb), torch.tensor([0, 1, 2])).backward()
    assert torch.isfinite(emb.grad).all() and torch.isfinite(head.weight.grad).all()


def test_zero_margin_is_plain_cross_entropy():
    """Without a margin the loss is cross-entropy on the scaled cosines."""
    head = CosineHead(dim=8, n_classes=5)
    logits, y = head(torch.randn(16, 8)), torch.randint(0, 5, (16,))
    got = ArcFaceLoss(margin=0.0)(logits, y)
    assert torch.allclose(got, F.cross_entropy(logits, y), atol=1e-4)


def test_margin_makes_the_task_harder():
    """A margin can only lower the true-class score, so the loss rises."""
    head = CosineHead(dim=8, n_classes=5)
    logits, y = head(torch.randn(16, 8)), torch.randint(0, 5, (16,))
    assert ArcFaceLoss(margin=0.3)(logits, y) > ArcFaceLoss(margin=0.0)(logits, y)


def test_class_weights_are_used():
    """Weighting the only class present scales nothing; weighting others changes the mean."""
    head = CosineHead(dim=8, n_classes=3)
    logits, y = head(torch.randn(6, 8)), torch.tensor([0, 0, 0, 1, 1, 2])
    plain = ArcFaceLoss()(logits, y)
    weighted = ArcFaceLoss(weight=torch.tensor([1.0, 5.0, 1.0]))(logits, y)
    assert not torch.isclose(plain, weighted)


def test_default_cnn_keeps_the_linear_head():
    """The old training path is unchanged: linear head with a bias."""
    model = WaferCNN()
    assert isinstance(model.head, nn.Linear) and "head.bias" in model.state_dict()


def test_cosine_cnn_scores_stay_within_scale():
    """Cosine head output lies in [-scale, scale] and has no bias."""
    model = WaferCNN(head="cosine", scale=30.0).eval()
    out = model(torch.rand(4, 2, 64, 64))
    assert out.shape == (4, 9) and out.abs().max() <= 30.0 + 1e-4
    assert "head.bias" not in model.state_dict()


def test_load_cnn_reads_the_head_type(tmp_path):
    """A saved cosine-head CNN comes back with its head and scale; a linear one too."""
    for head, scale in (("cosine", 16.0), ("linear", 30.0)):
        model = WaferCNN(head=head, scale=scale).eval()
        path = tmp_path / f"{head}.pt"
        torch.save(model.state_dict(), path)
        loaded = load_cnn(path).eval()
        x = torch.rand(2, 2, 64, 64)
        assert type(loaded.head) is type(model.head)
        assert torch.allclose(loaded(x), model(x))
