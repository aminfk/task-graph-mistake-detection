"""Evaluate the baselines on held-out recipes and write results/baselines.csv."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mistake_detection import baselines
from mistake_detection.data import load_recordings
from mistake_detection.evaluation import bootstrap_ci, cross_validate, summarise

METHODS = {
    "Always predict the majority class": baselines.majority,
    "Mean video embedding + logistic regression": baselines.mean_embedding,
    "Segment count vs recipe length (no video)": baselines.segment_count,
    "Task-graph rules with TRUE steps (ceiling)": baselines.oracle_graph_rules,
}

recordings = load_recordings()
rows = []
for name, scorer in METHODS.items():
    scores, preds = cross_validate(recordings, scorer)
    ci = bootstrap_ci(recordings, scores, preds)
    row = {"method": name} | {k: round(100 * v, 1) for k, v in summarise(recordings, scores, preds).items()}
    row |= {f"{k}_95ci": f"{100 * lo:.1f}-{100 * hi:.1f}" for k, (lo, hi) in ci.items()}
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(ROOT / "results/baselines.csv", index=False)
print(table.to_string(index=False))
