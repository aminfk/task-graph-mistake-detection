"""Explainable mistake detection: reason over many possible matchings, not only the best one.

``explain`` sums over plausible ways to assign segments to recipe steps and returns
  * the probability that each step was skipped,
  * the expected number of out-of-order pairs and the probability that there is at least one.
A logistic regression turns these few numbers into the probability of a mistake.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import ORDER, Recording, TaskGraph
from .evaluation import within_recipe_auc
from .matching import StepScorer

Scores = dict[str, tuple[np.ndarray, np.ndarray]]  # recording id -> (similarity, duration fit)


@dataclass(frozen=True)
class DetectorConfig:
    video_weight: float = 2.0
    duration_weight: float = 1.0
    order_penalty: float = 1.0


GRID = [DetectorConfig(video_weight=v) for v in (1.0, 2.0, 4.0)]
NO_VIDEO = DetectorConfig(video_weight=0.0)


@dataclass(frozen=True)
class Explanation:
    skipped: np.ndarray  # probability per recipe step
    expected_swaps: float
    p_any_swap: float
    excess_swaps: float = 0.0  # expected_swaps minus what the graph alone predicts


def _log(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(x)


def explain(scores: np.ndarray, graph: TaskGraph, order_penalty: float, width: int = 100) -> Explanation:
    """Sum-product beam search over sets of completed steps.

    ``scores`` are log-weights, (n_segments, n_steps). For every set of completed steps we track
    the total weight of the paths reaching it, the weight of paths without any swap, and the
    average number of swaps. A swap is a pair (a, b) done as b then a although a must come first.
    """
    must_precede = graph.precedence.astype(float)
    n_steps = scores.shape[1]
    done = np.zeros((1, n_steps), dtype=bool)
    log_all, log_clean, swaps = np.zeros(1), np.zeros(1), np.zeros(1)
    for row in scores:
        missing = (~done).astype(float) @ must_precede
        new_swaps = done.astype(float) @ must_precede.T  # successors that were already done
        step_score = row[None, :] - order_penalty * missing
        if not done[0].all():
            step_score = np.where(done, -np.inf, step_score)
        all_next = (log_all[:, None] + step_score).ravel()
        clean_next = np.where(new_swaps > 0, -np.inf, log_clean[:, None] + step_score).ravel()
        swaps_next = (swaps[:, None] + new_swaps).ravel()

        order = np.argsort(-all_next)[: 6 * width]
        order = order[np.isfinite(all_next[order])]
        beam, step = np.divmod(order, n_steps)
        new_done = done[beam].copy()
        new_done[np.arange(len(step)), step] = True
        _, first, group = np.unique(
            np.packbits(new_done, axis=1), axis=0, return_index=True, return_inverse=True
        )
        group = group.ravel()
        top = all_next[order].max()
        weight = np.exp(all_next[order] - top)
        total = np.bincount(group, weight)
        clean = np.bincount(group, np.exp(clean_next[order] - top))
        mean_swaps = np.bincount(group, weight * swaps_next[order]) / np.maximum(total, 1e-300)

        keep = np.argsort(-total)[:width]
        done, swaps = new_done[first[keep]], mean_swaps[keep]
        log_all, log_clean = _log(total[keep]), _log(clean[keep])
    p = np.exp(log_all - log_all.max())
    clean_share = np.exp(log_clean - log_all.max()).sum() / p.sum()
    p /= p.sum()
    return Explanation(p @ ~done, float(p @ swaps), float(np.clip(1 - clean_share, 0, 1)))


def explain_recording(r: Recording, scores: Scores, config: DetectorConfig) -> Explanation:
    similarity, duration = scores[r.id]
    weights = config.video_weight * similarity + config.duration_weight * duration
    e = explain(weights, r.graph, config.order_penalty)
    return replace(
        e, excess_swaps=e.expected_swaps - swaps_without_evidence(r.graph, len(r.segments), config)
    )


@cache
def swaps_without_evidence(graph: TaskGraph, n_segments: int, config: DetectorConfig) -> float:
    """Expected swaps if the segments told us nothing.

    Longer recordings and looser graphs leave room for more swaps. Subtracting this reference
    keeps the swap feature about evidence instead of about how many segments there are.
    """
    flat = np.zeros((n_segments, len(graph.steps)))
    return explain(flat, graph, config.order_penalty).expected_swaps


def features(r: Recording, e: Explanation) -> list[float]:
    gap = len(r.graph.steps) - len(r.segments)
    return [float(gap > 0), float(np.clip(gap, -3, 3)), e.excess_swaps]


def out_of_fold_scores(recordings: list[Recording], n_groups: int = 4) -> Scores:
    """Score each recording with a matcher that never saw its recipe."""
    recipes = sorted({r.recipe for r in recordings}, key=int)
    scores: Scores = {}
    for g in range(n_groups):
        held_out = set(recipes[g::n_groups])
        scorer = StepScorer().fit([r for r in recordings if r.recipe not in held_out])
        for r in recordings:
            if r.recipe in held_out:
                scores[r.id] = scorer.similarity(r), scorer.duration_fit(r)
    return scores


class MistakeDetector:
    def __init__(self, grid: list[DetectorConfig] = GRID):
        self.grid = grid

    def fit(self, train: list[Recording], train_scores: Scores) -> MistakeDetector:
        """``train_scores`` must be out-of-fold, so they look like scores for a new recipe."""
        y = np.array([r.has_mistake for r in train])
        recipes = np.array([r.recipe for r in train])
        swapped = np.array([ORDER in r.error_tags for r in train])
        explained = {c: [explain_recording(r, train_scores, c) for r in train] for c in self.grid}

        def order_auc(config: DetectorConfig) -> float:
            return within_recipe_auc(swapped, np.array([e.excess_swaps for e in explained[config]]), recipes)

        self.config = max(self.grid, key=order_auc)
        x = [features(r, e) for r, e in zip(train, explained[self.config])]
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)
        return self

    def predict(self, test: list[Recording], scores: Scores) -> tuple[np.ndarray, list[Explanation]]:
        explanations = [explain_recording(r, scores, self.config) for r in test]
        x = [features(r, e) for r, e in zip(test, explanations)]
        return self.model.predict_proba(x)[:, 1], explanations
