"""Contrastive adapter: fine-tune the video-text alignment without touching the videos.

Starts from the ridge solution in ``StepScorer`` and trains both projections with an InfoNCE loss:
a segment should be closer to its own step than to the other steps of the same recipe.
Those are the hard negatives that matter, because matching only ever chooses inside one recipe.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import Recording
from .matching import StepScorer, centre, step_texts, unit


class AdapterScorer(StepScorer):
    def __init__(self, epochs: int = 30, lr: float = 1e-4, temperature: float = 0.1, seed: int = 0):
        self.epochs, self.lr, self.temperature, self.seed = epochs, lr, temperature, seed

    def fit(self, train: list[Recording]) -> AdapterScorer:
        super().fit(train)
        torch.manual_seed(self.seed)
        video = [centre(unit(r.embeddings))[r.step_ids >= 0] for r in train]
        target = [r.step_ids[r.step_ids >= 0] for r in train]
        # Text embeddings of every recipe, padded to the longest one.
        names = sorted({r.graph.name for r in train})
        longest = max(len(step_texts(n)) for n in names)
        text = torch.zeros(len(names), longest, step_texts(names[0]).shape[1])
        padding = torch.ones(len(names), longest, dtype=torch.bool)
        for i, n in enumerate(names):
            steps = centre(step_texts(n))
            text[i, : len(steps)], padding[i, : len(steps)] = torch.as_tensor(steps), False
        recipe = torch.tensor([names.index(r.graph.name) for r in train])

        video_map = torch.tensor(self.align, dtype=torch.float32, requires_grad=True)
        text_map = torch.eye(video_map.shape[1], requires_grad=True)
        optimiser = torch.optim.AdamW([video_map, text_map], lr=self.lr, weight_decay=0.01)
        for _ in range(self.epochs):
            for batch in torch.randperm(len(train)).split(16):
                rows = batch.tolist()
                x = torch.as_tensor(np.concatenate([video[i] for i in rows]), dtype=torch.float32)
                y = torch.as_tensor(np.concatenate([target[i] for i in rows]))
                owner = recipe[batch].repeat_interleave(torch.tensor([len(target[i]) for i in rows]))
                projected = F.normalize(F.dropout(x, 0.2) @ video_map, dim=1)
                step = F.normalize(text @ text_map, dim=2)[owner]  # (segments, steps, dim)
                similarity = torch.einsum("sd,snd->sn", projected, step) / self.temperature
                loss = F.cross_entropy(similarity.masked_fill(padding[owner], -torch.inf), y)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
        self.video_map = video_map.detach().numpy()
        self.text_map = text_map.detach().numpy()
        return self

    def similarity(self, r: Recording) -> np.ndarray:
        video = unit(centre(unit(r.embeddings)) @ self.video_map)
        return video @ unit(centre(step_texts(r.graph.name)) @ self.text_map).T
