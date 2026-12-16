"""Build the small files in data/ from the original course outputs (run once).

Drops the embeddings of skipped steps: the old pipeline clamped start_time = -1 to second 0
and embedded that frame, which told the model that a step had been skipped.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mistake_detection.data import performed_steps

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("substep3_dir", type=Path, help="folder with step1_groundtruth_embeddings.npz")
args = parser.parse_args()

old = np.load(args.substep3_dir / "step1_groundtruth_embeddings.npz")
text = np.load(args.substep3_dir / "encoded_task_graph_embeddings.npz")
matches = json.loads((args.substep3_dir / "task_graph_matching_results.json").read_text())
annotations = json.loads((ROOT / "data/captaincook4d/error_annotations.json").read_text(encoding="utf-8"))
original_order = json.loads((args.substep3_dir / "step1_groundtruth_metadata.json").read_text())

clean = {}
for item in annotations:
    rec = item["recording_id"]
    if rec not in old:
        continue
    steps = item["step_annotations"]
    bounds = [tuple(b) for b in original_order[rec]["step_boundaries"]]
    if bounds != [(s["start_time"], s["end_time"]) for s in steps]:
        raise ValueError(f"{rec}: embeddings and annotations are in a different order")
    clean[rec] = old[rec][[i for i, _ in performed_steps(steps)]].astype(np.float16)

np.savez_compressed(ROOT / "data/step_embeddings.npz", **clean)
np.savez_compressed(ROOT / "data/node_text_embeddings.npz", **{k: text[k] for k in text.files})
recipes = {rec.split("_")[0]: m["graph_name"] for rec, m in matches.items()}
(ROOT / "data/recipes.json").write_text(
    json.dumps(dict(sorted(recipes.items(), key=lambda x: int(x[0]))), indent=2)
)
print(f"{len(clean)} recordings, {sum(map(len, clean.values()))} performed steps")
