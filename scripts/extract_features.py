"""Extract one embedding per performed step from the CaptainCook4D videos.

    python scripts/extract_features.py VIDEO_DIR --model openai/clip-vit-large-patch14

Needs torch, transformers and opencv-python, plus the videos named <recording_id>*.mp4.
Writes data/step_embeddings.npz by default, so the other scripts use the new features directly.

Weights are checked: if any parameter is missing from the checkpoint the script stops. The first
version of this project loaded a checkpoint with strict=False, which hides exactly that problem.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, CLIPVisionModelWithProjection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mistake_detection.data import load_recordings


def load_model(name: str) -> CLIPVisionModelWithProjection:
    model, info = CLIPVisionModelWithProjection.from_pretrained(name, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"{name}: weights not fully loaded, missing {sorted(info['missing_keys'])[:5]}")
    return model.eval()


def read_frames(video: cv2.VideoCapture, start: float, end: float, n: int) -> list[np.ndarray]:
    """n RGB frames from the middle of n equal parts of the step."""
    frames = []
    for t in start + (end - start) * (np.arange(n) + 0.5) / n:
        video.set(cv2.CAP_PROP_POS_MSEC, 1000 * float(t))
        ok, frame = video.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return frames


@torch.no_grad()
def embed_step(model, processor, frames: list[np.ndarray], device: str) -> np.ndarray:
    pixels = processor(images=frames, return_tensors="pt")["pixel_values"].to(device)
    features = torch.nn.functional.normalize(model(pixel_values=pixels).image_embeds, dim=-1)
    return features.mean(0).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("--model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--frames", type=int, default=16, help="frames per step")
    parser.add_argument("--output", type=Path, default=ROOT / "data/step_embeddings.npz")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(args.model).to(device), AutoImageProcessor.from_pretrained(args.model)
    output = {}
    for r in load_recordings(with_embeddings=False):
        path = next(iter(sorted(args.video_dir.glob(f"{r.id}[!0-9]*.mp4"))), None)
        if path is None:
            print(f"{r.id}: no video, skipped")
            continue
        video = cv2.VideoCapture(str(path))
        steps = [read_frames(video, start, end, args.frames) for start, end in r.segments]
        video.release()
        if not all(steps):
            print(f"{r.id}: some steps have no readable frames, skipped")
            continue
        output[r.id] = np.stack([embed_step(model, processor, f, device) for f in steps]).astype(np.float16)
        print(f"{r.id}: {len(steps)} steps")
    if not output:
        raise SystemExit("No videos found, nothing written.")
    np.savez_compressed(args.output, **output)


if __name__ == "__main__":
    main()
