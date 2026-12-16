"""Leave-one-recipe-out evaluation.

Every prediction is made for a recipe that was not in the training data, and nothing
(epoch, threshold, hyper-parameter) is chosen using the held-out recipe.
Positive class = the recording contains a mistake.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .data import Recording

Scorer = Callable[[list[Recording], list[Recording]], tuple[np.ndarray, np.ndarray]]


def recipe_folds(recordings: Sequence[Recording]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    recipes = np.array([r.recipe for r in recordings])
    for recipe in sorted(set(recipes), key=int):
        yield np.flatnonzero(recipes != recipe), np.flatnonzero(recipes == recipe)


def cross_validate(recordings: list[Recording], scorer: Scorer) -> tuple[np.ndarray, np.ndarray]:
    """Run scorer(train, test) -> (scores, predictions) on every held-out recipe."""
    scores = np.zeros(len(recordings))
    preds = np.zeros(len(recordings), dtype=bool)
    for train, test in recipe_folds(recordings):
        s, p = scorer([recordings[i] for i in train], [recordings[i] for i in test])
        scores[test], preds[test] = s, p
    return scores, preds


def within_recipe_auc(y: np.ndarray, scores: np.ndarray, recipes: np.ndarray) -> float:
    """P(a recording with a mistake scores higher than a correct one of the SAME recipe).

    Comparing inside a recipe avoids rewarding a model that only recognises the recipe.
    """
    wins = pairs = 0.0
    for recipe in np.unique(recipes):
        mask = recipes == recipe
        diff = scores[mask & y][:, None] - scores[mask & ~y][None, :]
        wins += (diff > 0).sum() + 0.5 * (diff == 0).sum()
        pairs += diff.size
    return float(wins / pairs) if pairs else float("nan")


def summarise(recordings: list[Recording], scores: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    y = np.array([r.has_mistake for r in recordings])
    recipes = np.array([r.recipe for r in recordings])
    groups = np.array([r.error_group for r in recordings])
    out = {
        "accuracy": accuracy_score(y, preds),
        "balanced_accuracy": (preds[y].mean() + (~preds[~y]).mean()) / 2,
        "f1": f1_score(y, preds, zero_division=0),
        "auc": within_recipe_auc(y, scores, recipes),
    }
    for group in ("skipped", "order", "execution"):
        mask = (groups == group) | (groups == "correct")
        out[f"auc_{group}"] = within_recipe_auc(y[mask], scores[mask], recipes[mask])
    return out


def bootstrap_ci(
    recordings: list[Recording], scores: np.ndarray, preds: np.ndarray, n: int = 1000, seed: int = 0
) -> dict[str, tuple[float, float]]:
    """95% intervals from resampling whole recipes, because recordings of a recipe are related."""
    rng = np.random.default_rng(seed)
    y = np.array([r.has_mistake for r in recordings])
    recipes = np.array([r.recipe for r in recordings])
    blocks = [np.flatnonzero(recipes == r) for r in np.unique(recipes)]
    stats = {"accuracy": [], "auc": []}
    for _ in range(n):
        chosen = rng.integers(len(blocks), size=len(blocks))
        idx = np.concatenate([blocks[c] for c in chosen])
        draw = np.concatenate([np.full(len(blocks[c]), k) for k, c in enumerate(chosen)])
        stats["accuracy"].append((preds[idx] == y[idx]).mean())
        stats["auc"].append(within_recipe_auc(y[idx], scores[idx], draw))
    return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in stats.items()}
