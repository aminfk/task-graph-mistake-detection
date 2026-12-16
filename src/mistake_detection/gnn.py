"""Graph convolutional network used for comparison (same architecture as the course version)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import Recording
from .detector import Scores
from .matching import MatchConfig, centre, decode, step_texts, unit

DEFAULT_MATCH = MatchConfig()


class GCN(nn.Module):
    """Three graph convolutions, mean pooling over steps, linear classifier."""

    def __init__(self, n_features: int, hidden: int = 64):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(n_features, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)]
        )
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, adjacency, mask):
        for i, layer in enumerate(self.layers):
            x = adjacency @ layer(x)
            if i < 2:
                x = F.relu(x)
        pooled = (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.out(F.dropout(pooled, 0.5, self.training)).squeeze(-1)


def normalised_adjacency(n: int, edges) -> torch.Tensor:
    a = torch.eye(n)
    for before, after in edges:
        a[after, before] = 1
    d = a.sum(1).pow(-0.5)
    return d[:, None] * a * d[None, :]


def to_batch(node_features: list[np.ndarray], edges: list) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad graphs of different sizes into (features, adjacency, mask)."""
    size = max(len(f) for f in node_features)
    x = torch.zeros(len(node_features), size, node_features[0].shape[1])
    a = torch.zeros(len(node_features), size, size)
    mask = torch.zeros(len(node_features), size)
    for i, (f, e) in enumerate(zip(node_features, edges)):
        n = len(f)
        x[i, :n] = torch.as_tensor(np.asarray(f, dtype=np.float32))
        a[i, :n, :n] = normalised_adjacency(n, e)
        mask[i, :n] = 1
    return x, a, mask


def node_features(r: Recording, scores: Scores, config: MatchConfig = DEFAULT_MATCH) -> np.ndarray:
    """Per recipe step: text embedding, matched video embedding, and (done, similarity, duration fit, time)."""
    similarity, duration = scores[r.id]
    matched = decode(similarity, duration, r, config)
    n = len(r.graph.steps)
    extra = np.zeros((n, 4), dtype=np.float32)
    for t, node in enumerate(matched):
        extra[node] = [1, similarity[t, node], duration[t, node], (t + 1) / len(matched)]
    video = np.zeros((n, r.embeddings.shape[1]), dtype=np.float32)
    video[matched] = centre(unit(r.embeddings))
    return np.concatenate([step_texts(r.graph.name), video, extra], axis=1)


def train_gcn(x, a, mask, y, epochs: int = 100, seed: int = 0, batch_size: int = 64, on_epoch=None) -> GCN:
    torch.manual_seed(seed)
    model = GCN(x.shape[-1])
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(y)).split(batch_size):
            optimiser.zero_grad()
            F.binary_cross_entropy_with_logits(model(x[batch], a[batch], mask[batch]), y[batch]).backward()
            optimiser.step()
        if on_epoch:
            on_epoch(epoch, model)
    model.eval()
    return model


@torch.no_grad()
def predict_gcn(model: GCN, x, a, mask) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(x, a, mask)).numpy()
