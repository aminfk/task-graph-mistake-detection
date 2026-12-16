import json
from pathlib import Path

import pytest

from mistake_detection.data import load_recordings
from mistake_detection.demo import graph_dot, likely_skipped, short_label, swapped_steps, valid_order

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = load_recordings(with_embeddings=False)
GRAPHS = {r.graph.name: r.graph for r in RECORDINGS}


def test_short_label():
    assert short_label("Pour-Pour 1 egg into the cup") == "Pour 1 egg into the cup"
    assert short_label("stir") == "Stir"


@pytest.mark.parametrize("graph", GRAPHS.values(), ids=GRAPHS)
def test_valid_order_breaks_no_rule(graph):
    order = valid_order(graph)
    assert sorted(order) == list(range(len(graph.steps)))
    assert swapped_steps(order, graph) == []
    assert swapped_steps(order[::-1], graph)


def test_number_of_skipped_steps_equals_missing_segments():
    found = json.loads((ROOT / "results/explanations.json").read_text())
    for r in (r for r in RECORDINGS if r.id in found):
        assert len(likely_skipped(r, found[r.id]["p_skipped"])) == max(
            len(r.graph.steps) - len(r.segments), 0
        )


def test_graph_shows_status_in_words():
    dot = graph_dot(GRAPHS["mugcake"], skipped=[0], swaps=[(1, 2)])
    assert dot.count("SKIPPED?") == 1
    assert dot.count("OUT OF ORDER?") == 1


def test_page_runs_without_errors():
    testing = pytest.importorskip("streamlit.testing.v1")
    page = testing.AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=60).run()
    assert not page.exception
    page.toggle[0].set_value(True).run()
    assert not page.exception
