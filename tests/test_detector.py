import numpy as np
import pytest

from mistake_detection.data import TaskGraph
from mistake_detection.detector import explain

CHAIN = TaskGraph("toy", ("crack", "whisk", "cook"), frozenset({(0, 1), (1, 2)}))


def test_clear_correct_execution():
    e = explain(50 * np.eye(3), CHAIN, 2.0)
    assert e.p_any_swap == pytest.approx(0, abs=1e-6)
    assert e.skipped == pytest.approx([0, 0, 0], abs=1e-6)


def test_clear_swap():
    e = explain(50 * np.eye(3)[[1, 0, 2]], CHAIN, 2.0)
    assert e.p_any_swap == pytest.approx(1, abs=1e-6)
    assert e.expected_swaps == pytest.approx(1, abs=1e-6)


def test_clear_skip_is_named():
    e = explain(50 * np.eye(3)[[0, 2]], CHAIN, 2.0)
    assert e.skipped == pytest.approx([0, 1, 0], abs=1e-6)


def test_matches_brute_force():
    """The beam search must agree with listing every possible assignment."""
    from itertools import permutations

    scores, penalty = np.random.default_rng(0).normal(size=(3, 3)), 0.7
    before = CHAIN.precedence
    total = clean = swaps = 0.0
    for path in permutations(range(3)):
        cost = sum(before[a, node] for t, node in enumerate(path) for a in range(3) if a not in path[:t])
        n_swaps = sum(before[b, a] for i, a in enumerate(path) for b in path[i + 1 :])
        w = np.exp(sum(scores[t, node] for t, node in enumerate(path)) - penalty * cost)
        total, clean, swaps = total + w, clean + w * (n_swaps == 0), swaps + w * n_swaps
    e = explain(scores, CHAIN, penalty)
    assert e.p_any_swap == pytest.approx(1 - clean / total)
    assert e.expected_swaps == pytest.approx(swaps / total)
