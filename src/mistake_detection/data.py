"""Load CaptainCook4D recordings, task graphs and saved step embeddings.

Design rule: everything a model may look at is in ``Recording.segments`` (time order)
and ``Recording.embeddings``. Labels and step identities are separate fields, used only
for training targets and scoring. Steps that were skipped exist only in the annotations
(start_time = -1), so they never become segments.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SKIPPED = "Missing Step"
ORDER = "Order Error"


def normalise(text: str) -> str:
    """Compare step descriptions without caring about case, spaces or punctuation."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


@dataclass(frozen=True)
class TaskGraph:
    """Recipe steps and 'a must happen before b' edges, without START and END."""

    name: str
    steps: tuple[str, ...]
    edges: frozenset[tuple[int, int]]

    @property
    def precedence(self) -> np.ndarray:
        """Boolean matrix P where P[a, b] means step a must come before step b."""
        n = len(self.steps)
        reach = np.zeros((n, n), dtype=bool)
        for a, b in self.edges:
            reach[a, b] = True
        for k in range(n):  # transitive closure
            reach |= reach[:, [k]] & reach[[k], :]
        return reach


@dataclass
class Recording:
    id: str
    recipe: str
    graph: TaskGraph
    segments: list[tuple[float, float]]  # performed steps only, sorted by start time
    has_mistake: bool
    step_ids: np.ndarray  # true task-graph node per segment, -1 if unknown (scoring only)
    error_tags: frozenset[str] = field(default_factory=frozenset)
    embeddings: np.ndarray | None = None  # (n_segments, 768)

    @property
    def error_group(self) -> str:
        """Which kind of mistake the recording contains, used to break results down."""
        if not self.has_mistake:
            return "correct"
        if SKIPPED in self.error_tags:
            return "skipped"
        return "order" if ORDER in self.error_tags else "execution"


def load_task_graph(path: Path) -> TaskGraph:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    keep = [k for k in sorted(raw["steps"], key=int) if raw["steps"][k] not in ("START", "END")]
    index = {int(k): i for i, k in enumerate(keep)}
    edges = frozenset((index[a], index[b]) for a, b in raw["edges"] if a in index and b in index)
    return TaskGraph(Path(path).stem, tuple(raw["steps"][k] for k in keep), edges)


def performed_steps(step_annotations: list[dict]) -> list[tuple[int, dict]]:
    """Return (annotation index, step) for steps that happened, in time order."""
    done = [(i, s) for i, s in enumerate(step_annotations) if s["start_time"] >= 0]
    return sorted(done, key=lambda pair: pair[1]["start_time"])


def load_recordings(data_dir: Path = DATA_DIR, with_embeddings: bool = True) -> list[Recording]:
    root = Path(data_dir) / "captaincook4d"
    graphs = {p.stem: load_task_graph(p) for p in sorted((root / "task_graphs").glob("*.json"))}
    recipes = json.loads((Path(data_dir) / "recipes.json").read_text(encoding="utf-8"))
    annotations = json.loads((root / "error_annotations.json").read_text(encoding="utf-8"))
    embeddings = np.load(Path(data_dir) / "step_embeddings.npz") if with_embeddings else None

    recordings = []
    for item in annotations:
        rec_id = item["recording_id"]
        if embeddings is not None and rec_id not in embeddings:
            continue
        recipe = rec_id.split("_")[0]
        graph = graphs[recipes[recipe]]
        node_of = {normalise(s): i for i, s in enumerate(graph.steps)}
        steps = [s for _, s in performed_steps(item["step_annotations"])]
        tags = {e["tag"] for s in item["step_annotations"] for e in s.get("errors", [])}
        recordings.append(
            Recording(
                id=rec_id,
                recipe=recipe,
                graph=graph,
                segments=[(s["start_time"], s["end_time"]) for s in steps],
                has_mistake=bool(tags),
                step_ids=np.array([node_of.get(normalise(s["description"]), -1) for s in steps]),
                error_tags=frozenset(tags),
                embeddings=None if embeddings is None else embeddings[rec_id].astype(np.float32),
            )
        )
    return recordings
