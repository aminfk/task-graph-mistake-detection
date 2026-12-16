"""Logic behind the demo page, kept apart from the page so it can be tested."""

from __future__ import annotations

from textwrap import wrap

import numpy as np

from .baselines import graph_violations
from .data import Recording, TaskGraph

COLOURS = {"done": "#cce3fd", "skipped": "#f6b9b9", "order": "#fbd9a5"}
TAGS = {"skipped": "SKIPPED?", "order": "OUT OF ORDER?"}


def short_label(step: str) -> str:
    """'Pour-Pour 1 egg into the cup' -> 'Pour 1 egg into the cup'."""
    head, dash, rest = step.partition("-")
    text = rest.strip() if dash and rest.strip() and len(head.split()) <= 3 else step.strip()
    return text[:1].upper() + text[1:]


def likely_skipped(r: Recording, p_skipped: list[float]) -> list[int]:
    """If n segments are missing, return the n steps most likely to have been skipped."""
    missing = max(len(r.graph.steps) - len(r.segments), 0)
    return [int(i) for i in np.argsort(-np.array(p_skipped), kind="stable")[:missing]]


def swapped_steps(order: list[int], graph: TaskGraph) -> list[tuple[int, int]]:
    """Pairs (a, b) where a had to come before b but was done after it."""
    return graph_violations(np.array(order, dtype=int), graph)[1]


def valid_order(graph: TaskGraph) -> list[int]:
    """One correct way to cook the recipe."""
    before, order = graph.precedence, []
    while len(order) < len(graph.steps):
        ready = (
            i
            for i in range(len(graph.steps))
            if i not in order and not set(np.flatnonzero(before[:, i])) - set(order)
        )
        order.append(next(ready))
    return order


def graph_dot(graph: TaskGraph, skipped: list[int], swaps: list[tuple[int, int]]) -> str:
    """Graphviz source. Every status has a colour and a word, never colour alone."""
    late = {a for a, _ in swaps}
    lines = [
        "digraph {",
        'bgcolor="transparent"; rankdir=TB; nodesep=0.25; ranksep=0.35;',
        'node [shape=box, style="rounded,filled", penwidth=0, fontname="Helvetica", fontsize=12, fontcolor="#191919"];',
        'edge [color="#8a8a8a", arrowsize=0.7];',
    ]
    for i, step in enumerate(graph.steps):
        status = "skipped" if i in skipped else "order" if i in late else "done"
        text = "\\n".join(
            wrap(short_label(step).replace("\\", "").replace('"', "'"), 28, max_lines=4, placeholder=" …")
        )
        if status in TAGS:
            text = f"{TAGS[status]}\\n{text}"
        lines.append(f'{i} [label="{text}", fillcolor="{COLOURS[status]}"];')
    lines += [f"{a} -> {b};" for a, b in sorted(graph.edges)]
    return "\n".join([*lines, "}"])
