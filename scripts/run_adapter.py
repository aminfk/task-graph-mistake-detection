"""Does a contrastive adapter improve step matching on held-out recipes? Needs torch.

Both methods use the same fixed decoding settings. Writes results/adapter.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mistake_detection.adapter import AdapterScorer
from mistake_detection.data import load_recordings
from mistake_detection.evaluation import recipe_folds
from mistake_detection.matching import MatchConfig, StepScorer, correct_steps, decode

SEEDS = 3
recordings = load_recordings()


def run_fold(fold):
    """Correct steps per recording: {(method, decoder): (n_test, n_seeds)}, plus step counts."""
    torch.set_num_threads(1)
    train, test = [recordings[i] for i in fold[0]], [recordings[i] for i in fold[1]]
    models = {
        "Ridge regression": [StepScorer().fit(train)],
        "Contrastive adapter": [AdapterScorer(seed=s).fit(train) for s in range(SEEDS)],
    }
    hits = {}
    for name, scorers in models.items():
        closest, ordered = [], []
        for scorer in scorers:
            sims = [scorer.similarity(r) for r in test]
            closest.append([correct_steps(s.argmax(1), r)[0] for s, r in zip(sims, test)])
            ordered.append(
                [
                    correct_steps(decode(s, scorer.duration_fit(r), r, MatchConfig()), r)[0]
                    for s, r in zip(sims, test)
                ]
            )
        hits[name, "video only"] = np.sum(closest, axis=1).mean()
        hits[name, "video + order + duration"] = np.sum(ordered, axis=1).mean()
    return hits, sum((r.step_ids >= 0).sum() for r in test)


folds = Parallel(n_jobs=2)(delayed(run_fold)(f) for f in recipe_folds(recordings))
steps = np.array([n for _, n in folds])
draws = np.random.default_rng(0).integers(len(folds), size=(2000, len(folds)))
rows = []
for decoder in ("video only", "video + order + duration"):
    ridge, adapter = (
        np.array([h[name, decoder] for h, _ in folds]) for name in ("Ridge regression", "Contrastive adapter")
    )
    gain = 100 * (adapter - ridge)[draws].sum(1) / steps[draws].sum(1)
    low, high = np.percentile(gain, [2.5, 97.5])
    rows.append(
        {
            "decoder": decoder,
            "ridge": round(100 * ridge.sum() / steps.sum(), 1),
            "adapter": round(100 * adapter.sum() / steps.sum(), 1),
            "gain": round(100 * (adapter - ridge).sum() / steps.sum(), 1),
            "gain_95ci": f"{low:.1f} to {high:.1f}",
        }
    )
table = pd.DataFrame(rows)
table.to_csv(ROOT / "results/adapter.csv", index=False)
print(table.to_string(index=False))
