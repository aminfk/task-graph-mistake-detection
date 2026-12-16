"""Evaluate the explainable detector (and, with --gnn, a GNN on the same inputs).

Writes results/detection.csv and results/explanations.json.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mistake_detection import baselines
from mistake_detection.data import ORDER, load_recordings
from mistake_detection.detector import NO_VIDEO, MistakeDetector, out_of_fold_scores
from mistake_detection.evaluation import (
    bootstrap_ci,
    cross_validate,
    recipe_folds,
    summarise,
    within_recipe_auc,
)
from mistake_detection.matching import StepScorer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gnn", action="store_true", help="also train the GNN comparison (needs torch)")
parser.add_argument("--seeds", type=int, default=5)
parser.add_argument("--jobs", type=int, default=2)
args = parser.parse_args()

recordings = load_recordings()


def run_fold(fold):
    """Everything for one held-out recipe. Nothing here sees the test recipe's labels."""
    train, test = [recordings[i] for i in fold[0]], [recordings[i] for i in fold[1]]
    scorer = StepScorer().fit(train)
    test_scores = {r.id: (scorer.similarity(r), scorer.duration_fit(r)) for r in test}
    train_scores = out_of_fold_scores(train)
    ours = MistakeDetector().fit(train, train_scores)
    control = MistakeDetector([NO_VIDEO]).fit(train, train_scores)
    out = {"ours": ours.predict(test, test_scores), "control": control.predict(test, test_scores)}
    out["video_weight"] = ours.config.video_weight
    if args.gnn:
        import torch

        from mistake_detection.gnn import node_features, predict_gcn, to_batch, train_gcn

        torch.set_num_threads(1)
        both, scores, k = train + test, train_scores | test_scores, len(train)
        x, a, m = to_batch([node_features(r, scores) for r in both], [r.graph.edges for r in both])
        y = torch.tensor([float(r.has_mistake) for r in train])
        models = [train_gcn(x[:k], a[:k], m[:k], y, seed=s) for s in range(args.seeds)]
        out["gnn"] = [predict_gcn(model, x[k:], a[k:], m[k:]) for model in models]
    return out


results, explanations = {}, {}
for name, scorer in [
    ("Majority class", baselines.majority),
    ("Segment count (no video)", baselines.segment_count),
    ("Mean video embedding", baselines.mean_embedding),
]:
    results[name] = [cross_validate(recordings, scorer)]

n = len(recordings)
full, control, gnn = np.zeros(n), np.zeros(n), np.zeros((args.seeds, n))
swap_score = {"with video": np.zeros(n), "without video": np.zeros(n)}
settings = Counter()
folds = list(recipe_folds(recordings))
for (_, test_idx), out in zip(folds, Parallel(n_jobs=args.jobs)(delayed(run_fold)(f) for f in folds)):
    settings[out["video_weight"]] += 1
    full[test_idx], explained = out["ours"]
    control[test_idx], explained_control = out["control"]
    swap_score["with video"][test_idx] = [e.excess_swaps for e in explained]
    swap_score["without video"][test_idx] = [e.excess_swaps for e in explained_control]
    if args.gnn:
        gnn[:, test_idx] = out["gnn"]
    for i, p, e in zip(test_idx, full[test_idx], explained):
        explanations[recordings[i].id] = {
            "p_mistake": round(float(p), 3),
            "p_any_swap": round(e.p_any_swap, 3),
            "excess_swaps": round(e.excess_swaps, 2),
            "p_skipped": [round(float(s), 3) for s in e.skipped],
        }

results["Graph reasoning without video (control)"] = [(control, control > 0.5)]
if args.gnn:
    results[f"GNN on our matches (mean of {args.seeds} seeds)"] = [(g, g > 0.5) for g in gnn]
results["Explainable detector (ours)"] = [(full, full > 0.5)]
results["Graph rules with TRUE steps (ceiling)"] = [cross_validate(recordings, baselines.oracle_graph_rules)]

rows = []
for name, runs in results.items():
    mean = pd.DataFrame([summarise(recordings, *run) for run in runs]).mean()
    row = {"method": name} | {k: round(100 * v, 1) for k, v in mean.items()}
    if len(runs) == 1:
        ci = bootstrap_ci(recordings, *runs[0])
        row |= {f"{k}_95ci": f"{100 * lo:.1f}-{100 * hi:.1f}" for k, (lo, hi) in ci.items()}
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(ROOT / "results/detection.csv", index=False)
(ROOT / "results/explanations.json").write_text(json.dumps(explanations, indent=0))
print(table.to_string(index=False))
print("Video weight chosen per fold:", dict(settings))

swapped = np.array([ORDER in r.error_tags for r in recordings])
recipes = np.array([r.recipe for r in recordings])
order_rows = []
for name, s in swap_score.items():
    order_rows.append({"swap score": name, "auc": round(100 * within_recipe_auc(swapped, s, recipes), 1)})
rng, gains = np.random.default_rng(0), []
for _ in range(1000):
    draw = rng.choice(np.unique(recipes), 24)
    idx = np.concatenate([np.flatnonzero(recipes == q) for q in draw])
    copy = np.concatenate([np.full((recipes == q).sum(), k) for k, q in enumerate(draw)])
    a, b = (within_recipe_auc(swapped[idx], s[idx], copy) for s in swap_score.values())
    gains.append(100 * (a - b))
low, high = np.percentile(gains, [2.5, 97.5])
order_rows.append(
    {
        "swap score": "gain from video",
        "auc": round(order_rows[0]["auc"] - order_rows[1]["auc"], 1),
        "95ci": f"{low:.1f} to {high:.1f}",
    }
)
pd.DataFrame(order_rows).to_csv(ROOT / "results/order_detection.csv", index=False)
print(pd.DataFrame(order_rows).to_string(index=False))

hits = named = 0
expected = 0.0
for r in recordings:
    gap = len(r.graph.steps) - len(r.segments)
    truly = set(range(len(r.graph.steps))) - set(r.step_ids.tolist())
    if gap > 0 and truly:
        top = np.argsort(explanations[r.id]["p_skipped"])[::-1][:gap]
        hits, named = hits + len(truly & set(top.tolist())), named + len(top)
        expected += len(top) * len(truly) / len(r.graph.steps)
print(f"Named the right skipped step: {hits}/{named} = {hits / named:.1%} (chance {expected / named:.1%})")
