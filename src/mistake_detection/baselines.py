"""Simple reference points. A bigger model is only interesting if it beats these."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Recording, TaskGraph


def majority(train: list[Recording], test: list[Recording]):
    """Always give the most common training label."""
    rate = np.mean([r.has_mistake for r in train])
    return np.full(len(test), rate), np.full(len(test), rate > 0.5)


def segment_count(train: list[Recording], test: list[Recording]):
    """Fewer segments than recipe steps means something was skipped. Sees no video at all."""
    gap = np.array([len(r.graph.steps) - len(r.segments) for r in test], dtype=float)
    return gap, gap > 0


def mean_embedding(train: list[Recording], test: list[Recording]):
    """Logistic regression on the average step embedding. Ignores order and task graph."""

    def pool(recs):
        return np.stack([r.embeddings.mean(axis=0) for r in recs])

    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
    model.fit(pool(train), [r.has_mistake for r in train])
    prob = model.predict_proba(pool(test))[:, 1]
    return prob, prob > 0.5


def graph_violations(step_ids: np.ndarray, graph: TaskGraph) -> tuple[list[int], list[tuple[int, int]]]:
    """Return (skipped steps, out-of-order pairs) for steps listed in time order."""
    first = {}
    for position, node in enumerate(step_ids):
        if node >= 0:
            first.setdefault(int(node), position)
    skipped = [n for n in range(len(graph.steps)) if n not in first]
    before = graph.precedence
    swapped = [(a, b) for a in first for b in first if before[a, b] and first[a] > first[b]]
    return skipped, swapped


def oracle_graph_rules(train: list[Recording], test: list[Recording]):
    """Graph rules with the TRUE step identities: the ceiling for perfect step matching."""
    counts = [graph_violations(r.step_ids, r.graph) for r in test]
    score = np.array([len(s) + len(o) for s, o in counts], dtype=float)
    return score, score > 0
