"""Match each video segment to a step of the recipe.

1. Alignment: a ridge regression maps video embeddings into the text-embedding space.
   It is fitted on other recipes, so it has to generalise to steps it has never seen.
2. Duration: a second ridge regression guesses from a step's text how long it takes
   ("microwave for 2 minutes" is longer than "add salt").
3. Decoding: segments are assigned in time order with a beam search. Choosing a step whose
   prerequisites are not done yet costs ``order_penalty`` per missing prerequisite. The cost
   is soft, so clear visual evidence can still reveal a step done in the wrong order.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from itertools import product

import numpy as np

from .data import DATA_DIR, Recording

ALIGN_RIDGE = 0.3
DURATION_RIDGE = 30.0


@dataclass(frozen=True)
class MatchConfig:
    duration_weight: float = 0.1
    order_penalty: float = 1.0


GRID = [MatchConfig(d, o) for d, o in product((0.0, 0.1, 0.2), (0.3, 1.0))]


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def centre(x: np.ndarray) -> np.ndarray:
    """Remove what a recording's steps have in common (kitchen, recipe), keep the differences."""
    return x - x.mean(axis=0)


@cache
def step_texts(graph_name: str) -> np.ndarray:
    """Unit text embeddings of the recipe steps, in the same order as TaskGraph.steps."""
    raw = json.loads((DATA_DIR / f"captaincook4d/task_graphs/{graph_name}.json").read_text(encoding="utf-8"))
    keys = [k for k in sorted(raw["steps"], key=int) if raw["steps"][k] not in ("START", "END")]
    with np.load(DATA_DIR / "node_text_embeddings.npz") as saved:
        return unit(np.stack([saved[f"{graph_name}_{k}"] for k in keys]).astype(np.float32))


def log_durations(r: Recording) -> np.ndarray:
    return centre(np.log([max(end - start, 1.0) for start, end in r.segments]))


def ridge(x: np.ndarray, y: np.ndarray, strength: float) -> np.ndarray:
    return np.linalg.solve(x.T @ x + strength * np.eye(x.shape[1]), x.T @ y)


class StepScorer:
    """Scores every (segment, recipe step) pair. Needs true step ids of TRAINING recordings only."""

    def fit(self, train: list[Recording]) -> StepScorer:
        video, text, duration = [], [], []
        for r in train:
            known = r.step_ids >= 0
            video.append(centre(unit(r.embeddings))[known])
            text.append(centre(step_texts(r.graph.name))[r.step_ids[known]])
            duration.append(log_durations(r)[known])
        video, text, duration = map(np.concatenate, (video, text, duration))
        self.align = ridge(video, text, ALIGN_RIDGE)
        self.duration = ridge(text, duration, DURATION_RIDGE)
        return self

    def similarity(self, r: Recording) -> np.ndarray:
        """Cosine similarity, shape (n_segments, n_steps)."""
        video = unit(centre(unit(r.embeddings)) @ self.align)
        return video @ unit(centre(step_texts(r.graph.name))).T

    def duration_fit(self, r: Recording) -> np.ndarray:
        """Negative squared error between observed and expected log duration."""
        expected = centre(step_texts(r.graph.name)) @ self.duration
        return -((log_durations(r)[:, None] - expected[None, :]) ** 2)


def beam_decode(
    scores: np.ndarray, precedence: np.ndarray, order_penalty: float, width: int = 100
) -> np.ndarray:
    """Best step for each segment, in time order. A step is reused only once all are used."""
    n_steps = scores.shape[1]
    done = np.zeros((1, n_steps), dtype=bool)
    total = np.zeros(1)
    path = np.zeros((1, 0), dtype=int)
    for row in scores:
        missing = (~done).astype(float) @ precedence.astype(float)
        candidate = total[:, None] + row[None, :] - order_penalty * missing
        if not done[0].all():
            candidate = np.where(done, -np.inf, candidate)
        order = np.argsort(-candidate, axis=None, kind="stable")
        order = order[np.isfinite(candidate.ravel()[order])][: 4 * width]
        beam, step = np.divmod(order, n_steps)
        new_done = done[beam].copy()
        new_done[np.arange(len(step)), step] = True
        # Paths that did the same steps have the same future: keep only the best one.
        _, first = np.unique(np.packbits(new_done, axis=1), axis=0, return_index=True)
        keep = np.sort(first)[:width]
        done, total = new_done[keep], candidate.ravel()[order][keep]
        path = np.concatenate([path[beam[keep]], step[keep][:, None]], axis=1)
    return path[np.argmax(total)]


def decode(similarity: np.ndarray, duration_fit: np.ndarray, r: Recording, config: MatchConfig) -> np.ndarray:
    scores = similarity + config.duration_weight * duration_fit
    return beam_decode(scores, r.graph.precedence, config.order_penalty)


def correct_steps(predicted: np.ndarray, r: Recording) -> tuple[int, int]:
    """(number of correctly matched segments, number of segments with a known step)."""
    known = r.step_ids >= 0
    return int((predicted == r.step_ids)[known].sum()), int(known.sum())


def select_config(train: list[Recording], n_groups: int = 4) -> MatchConfig:
    """Choose the decoding weights by cross-validation over the training recipes."""
    recipes = sorted({r.recipe for r in train}, key=int)
    hits = np.zeros(len(GRID))
    for g in range(n_groups):
        held_out = set(recipes[g::n_groups])
        scorer = StepScorer().fit([r for r in train if r.recipe not in held_out])
        for r in (r for r in train if r.recipe in held_out):
            sim, dur = scorer.similarity(r), scorer.duration_fit(r)
            hits += [correct_steps(decode(sim, dur, r, c), r)[0] for c in GRID]
    return GRID[int(np.argmax(hits))]
