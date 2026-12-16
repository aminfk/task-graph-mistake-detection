"""Draw results/summary.png from the saved result tables. Needs matplotlib."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
HIGHLIGHT, OTHER, INK, MUTED = "#257de0", "#b9b8b2", "#0b0b0b", "#52514e"

matching = pd.read_csv(RESULTS / "matching.csv").set_index("method")
detection = pd.read_csv(RESULTS / "detection.csv").set_index("method")
audit = pd.read_csv(RESULTS / "original_gnn_audit.csv", index_col=0)


def row(table, method, value, label, highlight=False):
    ci = table.loc[method].get(f"{value}_95ci")
    bounds = None if pd.isna(ci) else tuple(float(x) for x in ci.split("-"))
    return label, table.loc[method, value], bounds, highlight


panels = [
    (
        "Which recipe step is this? (% correct)",
        None,
        [
            row(matching, "Random guess", "accuracy", "Random guess"),
            row(matching, "Video, Hungarian matching", "accuracy", "Video only"),
            row(matching, "Task graph + duration (no video)", "accuracy", "Graph + duration, no video"),
            row(
                matching, "Video + task-graph order + duration", "accuracy", "Video + graph + duration", True
            ),
        ],
    ),
    (
        "Was there a mistake? (AUC)",
        50,
        [
            ("Original GNN, tested fairly", audit.loc["mean", "auc"], None, False),
            row(detection, "Segment count (no video)", "auc", "Counting segments"),
            row(detection, "Explainable detector (ours)", "auc", "Explainable detector", True),
            row(detection, "Graph reasoning without video (control)", "auc", "Same detector, no video"),
            row(detection, "Graph rules with TRUE steps (ceiling)", "auc", "Ceiling: true step names"),
        ],
    ),
]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), facecolor="white")
for ax, (title, chance, rows) in zip(axes, panels):
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], height=0.55, color=[HIGHLIGHT if r[3] else OTHER for r in rows])
    for yi, (_, value, bounds, highlight) in zip(y, rows):
        if bounds:
            ax.plot(bounds, [yi, yi], color=INK, lw=1.2)
        ax.text(
            max(value, bounds[1] if bounds else 0) + 1.5,
            yi,
            f"{value:.1f}",
            va="center",
            fontweight="bold" if highlight else "normal",
        )
    if chance:
        ax.axvline(chance, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.text(chance, len(rows) - 0.45, "chance", ha="center", color=MUTED, fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 108)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=16)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
fig.text(0.01, 0.01, "Recipes never seen in training. Black lines: 95% intervals.", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
fig.savefig(RESULTS / "summary.png", dpi=160)
