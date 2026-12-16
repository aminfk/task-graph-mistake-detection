import json
from pathlib import Path

import numpy as np
import pytest

from mistake_detection.baselines import graph_violations
from mistake_detection.data import DATA_DIR, TaskGraph, load_recordings
from mistake_detection.evaluation import recipe_folds, within_recipe_auc

CHAIN = TaskGraph("toy", ("crack", "whisk", "cook"), frozenset({(0, 1), (1, 2)}))


@pytest.fixture(scope="module")
def recordings():
    return load_recordings()


def test_dataset_size(recordings):
    assert len(recordings) == 383
    assert len({r.recipe for r in recordings}) == 24


def test_skipped_steps_never_reach_the_model(recordings):
    """Regression test for the label leak in the first version of this project."""
    for r in recordings:
        assert all(start >= 0 for start, _ in r.segments)
        assert len(r.segments) == len(r.embeddings) == len(r.step_ids)


def test_segments_are_in_time_order(recordings):
    for r in recordings:
        starts = [s for s, _ in r.segments]
        assert starts == sorted(starts)


def test_labels_match_the_dataset_flag(recordings):
    raw = json.loads((Path(DATA_DIR) / "captaincook4d/error_annotations.json").read_text(encoding="utf-8"))
    flags = {x["recording_id"]: x["is_error"] for x in raw}
    assert all(r.has_mistake == flags[r.id] for r in recordings)


def test_no_recipe_is_in_both_train_and_test(recordings):
    tested = []
    for train, test in recipe_folds(recordings):
        assert not {recordings[i].recipe for i in train} & {recordings[i].recipe for i in test}
        tested.extend(test)
    assert sorted(tested) == list(range(len(recordings)))


def test_precedence_is_transitive():
    assert CHAIN.precedence[0, 2]
    assert not CHAIN.precedence[2, 0]


@pytest.mark.parametrize(
    "steps, skipped, swapped",
    [([0, 1, 2], [], []), ([0, 2], [1], []), ([1, 0, 2], [], [(0, 1)]), ([2, 0], [1], [(0, 2)])],
)
def test_graph_violations(steps, skipped, swapped):
    assert graph_violations(np.array(steps), CHAIN) == (skipped, swapped)


def test_auc_only_compares_inside_a_recipe():
    y = np.array([True, False, True, False])
    recipes = np.array(["a", "a", "b", "b"])
    assert within_recipe_auc(y, np.array([2, 1, 12, 11.0]), recipes) == 1.0
    assert within_recipe_auc(y, np.array([1, 1, 5, 5.0]), recipes) == 0.5
