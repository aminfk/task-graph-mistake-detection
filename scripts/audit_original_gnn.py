"""Show why the first version's headline result (75.8% accuracy) was not real.

Retrains the original GNN on its original node features and compares
  * picking the best epoch on the test recipe (original protocol) with using the last epoch,
  * recordings with a skipped step (leaked by the features) with all other mistakes.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mistake_detection.data import load_recordings
from mistake_detection.evaluation import recipe_folds, summarise
from mistake_detection.gnn import predict_gcn, to_batch, train_gcn

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("features", type=Path, help="original updated_task_graph_features.npz")
parser.add_argument("--seeds", type=int, default=5)
args = parser.parse_args()

recordings = load_recordings()
old = np.load(args.features)
# The original graphs also contained START (first node) and END (last node).
graphs = []
for r in recordings:
    n = len(r.graph.steps)
    inner = [(a + 1, b + 1) for a, b in r.graph.edges]
    starts = [(0, s + 1) for s in range(n) if not r.graph.precedence[:, s].any()]
    ends = [(s + 1, n + 1) for s in range(n) if not r.graph.precedence[s].any()]
    graphs.append(inner + starts + ends)
x, a, m = to_batch([old[r.id] for r in recordings], graphs)
y = np.array([r.has_mistake for r in recordings])
target = torch.tensor(y, dtype=torch.float32)

rows = []
for seed in range(args.seeds):
    last, best_accuracy = np.zeros(len(recordings)), []
    for train, test in recipe_folds(recordings):
        seen = []

        def peek(epoch, model, test=test, seen=seen):
            if epoch % 10 == 0:
                seen.append(((predict_gcn(model, x[test], a[test], m[test]) > 0.5) == y[test]).mean())

        model = train_gcn(x[train], a[train], m[train], target[train], seed=seed, on_epoch=peek)
        last[test] = predict_gcn(model, x[test], a[test], m[test])
        best_accuracy.append(max(seen))
    rows.append(
        {"accuracy_best_test_epoch": np.mean(best_accuracy)} | summarise(recordings, last, last > 0.5)
    )
    print(f"seed {seed} done", flush=True)
table = (100 * pd.DataFrame(rows)).agg(["mean", "std"]).round(1)
table.to_csv(ROOT / "results/original_gnn_audit.csv")
print(table.T.to_string())
