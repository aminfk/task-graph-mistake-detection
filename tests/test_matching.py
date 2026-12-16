import numpy as np
import pytest

from mistake_detection.data import load_recordings
from mistake_detection.matching import StepScorer, beam_decode, step_texts

CHAIN = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]], dtype=bool)  # 0 before 1 before 2


def test_order_rules_break_ties():
    assert beam_decode(np.zeros((3, 3)), CHAIN, 1.0).tolist() == [0, 1, 2]


def test_strong_evidence_can_reveal_a_wrong_order():
    seen = np.eye(3)[[1, 0, 2]]
    assert beam_decode(5 * seen, CHAIN, 1.0).tolist() == [1, 0, 2]
    assert beam_decode(0.1 * seen, CHAIN, 1.0).tolist() == [0, 1, 2]


def test_a_skipped_step_can_be_found():
    seen = np.eye(3)[[0, 2]]
    assert beam_decode(5 * seen, CHAIN, 1.0).tolist() == [0, 2]


def test_more_segments_than_steps():
    assert len(beam_decode(np.zeros((5, 3)), CHAIN, 1.0)) == 5


def test_scores_do_not_use_test_labels():
    """Scrambling the held-out step identities must not change the scores."""
    recordings = load_recordings()
    test = next(r for r in recordings if r.recipe == "1")
    scorer = StepScorer().fit([r for r in recordings if r.recipe in {"2", "3", "4"}])
    before = scorer.similarity(test)
    test.step_ids = test.step_ids[::-1].copy()
    test.has_mistake = not test.has_mistake
    assert scorer.similarity(test) == pytest.approx(before)
    assert before.shape == (len(test.segments), len(step_texts(test.graph.name)))
