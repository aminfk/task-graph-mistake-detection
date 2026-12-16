"""Match segments to recipe steps on held-out recipes, with ablations.

Writes results/matching.csv and results/matches.json (used by the mistake detector and demo).
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mistake_detection.data import load_recordings
from mistake_detection.evaluation import recipe_folds
from mistake_detection.matching import (
    MatchConfig,
    StepScorer,
    beam_decode,
    correct_steps,
    decode,
    select_config,
)


def hungarian(similarity):
    """The original method's decoder: best one-to-one assignment, ignoring order."""
    rows, cols = linear_sum_assignment(-similarity)
    out = np.full(len(similarity), -1)
    out[rows] = cols
    return out


def typical_position(r):
    """No video: compare when a segment happens with where the step sits in the graph."""
    before, after = r.graph.precedence.sum(axis=0), r.graph.precedence.sum(axis=1)
    step_position = (before + 1) / (before + after + 2)
    time_position = (np.arange(len(r.segments)) + 0.5) / len(r.segments)
    return hungarian(-((time_position[:, None] - step_position[None, :]) ** 2))


recordings = load_recordings()
predictions = defaultdict(dict)
similarities, chosen = {}, Counter()
for train_idx, test_idx in recipe_folds(recordings):
    train = [recordings[i] for i in train_idx]
    config = select_config(train)
    chosen[config] += 1
    scorer = StepScorer().fit(train)
    for i in test_idx:
        r = recordings[i]
        sim, dur = scorer.similarity(r), scorer.duration_fit(r)
        similarities[r.id] = sim
        predictions["Task graph only (no video)"][i] = beam_decode(0 * sim, r.graph.precedence, 1.0)
        predictions["Typical step position (no video)"][i] = typical_position(r)
        predictions["Task graph + duration (no video)"][i] = decode(0 * sim, dur, r, config)
        predictions["Video, Hungarian matching"][i] = hungarian(sim)
        predictions["Video + task-graph order"][i] = decode(
            sim, dur, r, MatchConfig(0.0, config.order_penalty)
        )
        predictions["Video + task-graph order + duration"][i] = decode(sim, dur, r, config)

recipes = np.array([r.recipe for r in recordings])
swapped = np.array(["Order Error" in r.error_tags for r in recordings])
chance = sum((r.step_ids >= 0).sum() / len(r.graph.steps) for r in recordings)
known = sum((r.step_ids >= 0).sum() for r in recordings)
rows = [{"method": "Random guess", "accuracy": round(100 * chance / known, 1)}]
rng = np.random.default_rng(0)
for name, predicted in predictions.items():
    hits = np.array([correct_steps(predicted[i], r) for i, r in enumerate(recordings)])
    per_recipe = np.array([hits[recipes == q].sum(axis=0) for q in np.unique(recipes)])
    boot = [per_recipe[rng.integers(24, size=24)].sum(axis=0) for _ in range(2000)]
    low, high = np.percentile([100 * h / n for h, n in boot], [2.5, 97.5])
    pct = lambda mask, hits=hits: round(100 * hits[mask, 0].sum() / hits[mask, 1].sum(), 1)
    rows.append(
        {
            "method": name,
            "accuracy": pct(slice(None)),
            "accuracy_95ci": f"{low:.1f}-{high:.1f}",
            "recordings_in_valid_order": pct(~swapped),
            "recordings_with_order_mistakes": pct(swapped),
        }
    )
table = pd.DataFrame(rows)
table.to_csv(ROOT / "results/matching.csv", index=False)
final = predictions["Video + task-graph order + duration"]
(ROOT / "results/matches.json").write_text(
    json.dumps({r.id: final[i].tolist() for i, r in enumerate(recordings)})
)
print(table.to_string(index=False))
print("Settings chosen per fold:", dict(chosen))
