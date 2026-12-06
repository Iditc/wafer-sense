"""Week 5, day 11: ArcFace, a metric-learning head and loss for the CNN.

The plain head scores a class as weight . embedding + bias, so a wafer only has
to score its class a little higher than the others. ArcFace instead:
  1. normalizes the embedding and each class center to length 1, so a class
     score is the cosine of the angle between them (times SCALE);
  2. in training only, adds an angle MARGIN to the true class before the
     cross-entropy, so a wafer must sit clearly closer to its own center.
Same-class embeddings are pulled into tight groups with clear gaps between
classes: exactly what retrieval, the kNN new-type score and the label check use.
At prediction time there is no margin: the nearest center wins.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

SCALE = 30.0  # cosines lie in [-1, 1]; scaling makes the softmax sharp enough
MARGIN = 0.3  # radians (~17 degrees)
EPS = 1e-6  # keeps acos away from +-1, where its gradient is infinite


class CosineHead(nn.Module):
    """Class scores = SCALE x cosine(embedding, class center); no bias."""

    def __init__(self, dim: int, n_classes: int, scale: float = SCALE):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        self.register_buffer("scale", torch.tensor(scale))  # saved in the checkpoint

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        """Scaled cosine between each embedding and each class center."""
        return self.scale * F.normalize(emb, dim=1) @ F.normalize(self.weight, dim=1).T


class ArcFaceLoss(nn.Module):
    """Cross-entropy after adding an angle margin to the true class.

    Takes the CosineHead output, so the training loop stays unchanged.
    weight: optional class weights, as in the plain loss.
    """

    def __init__(
        self,
        scale: float = SCALE,
        margin: float = MARGIN,
        weight: torch.Tensor | None = None,
    ):
        super().__init__()
        self.scale, self.margin = scale, margin
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Mean loss over the batch."""
        cos = (logits / self.scale).clamp(-1 + EPS, 1 - EPS)
        theta = torch.acos(cos.gather(1, y[:, None]))
        target = torch.cos((theta + self.margin).clamp(max=math.pi))
        adjusted = cos.scatter(1, y[:, None], target)
        return F.cross_entropy(self.scale * adjusted, y, weight=self.weight)
