import numpy as np
import pytest

pytest.importorskip("torch")
from mistake_detection.adapter import AdapterScorer
from mistake_detection.data import load_recordings
from mistake_detection.matching import StepScorer


@pytest.fixture(scope="module")
def train():
    return [r for r in load_recordings() if r.recipe in {"1", "2", "3"}]


def test_without_training_it_equals_the_ridge_matcher(train):
    adapter, ridge = AdapterScorer(epochs=0).fit(train), StepScorer().fit(train)
    assert np.allclose(adapter.similarity(train[0]), ridge.similarity(train[0]), atol=1e-4)


def test_training_changes_the_scores_and_is_reproducible(train):
    a, b = (AdapterScorer(epochs=2, seed=1).fit(train).similarity(train[0]) for _ in range(2))
    assert np.allclose(a, b, atol=1e-5)
    assert not np.allclose(a, StepScorer().fit(train).similarity(train[0]), atol=1e-4)
    assert a.shape == (len(train[0].segments), len(train[0].graph.steps))
