# Mistake detection in cooking videos with task graphs

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://task-graph-mistake-detection.streamlit.app/)

Given a first-person video of someone following a recipe, did they make a mistake, and which one?
This project matches each part of the video to a recipe step, then checks the result against the
recipe's **task graph** (which steps must come before which) to find skipped and out-of-order steps.

It uses 383 recordings of 24 recipes from [CaptainCook4D](https://github.com/CaptainCook4D).
Every result below is for **recipes the model never saw in training**.

![Results](results/summary.png)

## Demo

**[Open the live demo](https://task-graph-mistake-detection.streamlit.app/)** to explore every recording, compare the model with the truth, or break a
recipe yourself. To run it on your own computer:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

![Demo: the model finds that a step is missing, and the page shows which steps it matched wrongly](results/demo.png)

## Main findings

1. **Step matching went from chance level to 53.5%.** The first version matched 5.8% of steps correctly
   (random guessing: 6.7%), because video and text were compared through a layer that was never trained.
2. **The detector beats the original graph neural network:** 85.2 vs 73.9 AUC.
3. **Video helps to recognise steps, but not yet to detect mistakes.** Without video, matching drops to
   43.4%, but detection stays the same (86.4 AUC). The useful signals are the number of segments, how
   long steps take, and the rules of the graph.

## Why I rebuilt the first version

The first version, a university group project, reported 75.8% accuracy with a GNN. When I checked it:

| Problem | Evidence | Fix |
|---|---|---|
| The best epoch was chosen on the test recipe | 75.7% falls to 66.8% with the last epoch | Nothing is selected on test data |
| Skipped steps still got a video embedding, which leaked the label | AUC 85.8 with skipped steps, 55.6 for order mistakes | Skipped steps never reach the model; a test checks it |
| Video and text were compared through an untrained layer | 5.8% of steps matched | Alignment learned on the training recipes |
| No simple baseline | Counting segments gives 78.3% | Baselines and a no-video control |

`scripts/audit_original_gnn.py` reproduces the first two rows.

## How it works

```
segments ──► align video with text ──► match steps in order ──► sum over many matchings ──► mistake?
             (ridge regression)        (beam search on graph)   P(skipped), P(out of order)
```

1. **Align.** Ridge regression maps video embeddings into the space of the step descriptions.
   A second one predicts how long a step should take from its text.
2. **Match.** A beam search assigns steps in time order. Doing a step before its prerequisites costs
   points but is allowed, because that is exactly what a mistake looks like.
3. **Reason.** Instead of trusting one matching, the detector sums over many, giving a probability that
   each step was skipped and an expected number of swaps.
4. **Decide.** Logistic regression on three readable numbers.

The models are small on purpose: with 24 recipes, a GNN given the same matches reached only 60.3 AUC.

## Results

**Mistake detection**

| Method | Accuracy | AUC (95% interval) | AUC, order mistakes |
|---|---|---|---|
| Original GNN, tested fairly | 66.8 | 73.9 | 55.6 |
| GNN on the new matches | 54.3 | 60.3 | 62.2 |
| Counting segments | 78.3 | 79.0 (74.3–83.6) | 45.4 |
| **Explainable detector** | 78.6 | 85.2 (81.1–89.4) | 72.8 |
| Same detector without video | 80.7 | 86.4 (82.9–90.1) | 72.8 |
| Ceiling: graph rules with true step names | 85.4 | 91.6 (88.6–94.5) | 98.3 |

AUC compares recordings of the same recipe only, so recognising the recipe earns nothing.

**Step matching and a contrastive adapter.** Fine-tuning the alignment with a contrastive loss helps when
only video is used, but most of the gain disappears once order and duration are added.

| Matching with | Ridge | Adapter | Gain (95% interval) |
|---|---|---|---|
| Video only | 22.9 | 27.9 | +5.0 (3.5 to 6.3) |
| Video + order + duration | 53.4 | 54.2 | +0.8 (−0.5 to 2.1) |

These runs use fixed decoding settings, so the last ridge score differs slightly from the 53.5% above.
"Video only" here takes the most similar step for each segment.

## Limitations

- The start and end of each step come from the annotations. A real system must find them itself.
- Steps done badly (wrong amount, wrong technique) are not detected: AUC is at chance level.
- When a step was skipped, the detector names the right one 30.5% of the time (chance: 20.2%).
- The embeddings come from the first version, whose weights were probably not loaded correctly, so they may
  be plain CLIP features. `scripts/extract_features.py` stops if weights are missing. It has been tested on
  a synthetic clip, not on the real videos, which I no longer have. Better features are the main next step.

## Run it

Python 3.10 or newer, no GPU and no videos needed: the embeddings are included.

```bash
pip install -r requirements.txt
python -m pytest
python scripts/run_baselines.py      # seconds
python scripts/run_matching.py       # a few minutes
python scripts/run_detector.py       # a few minutes
```

With `pip install -e ".[torch]"`: `scripts/run_adapter.py`, and `scripts/run_detector.py --gnn`.

## Project structure

```
src/mistake_detection/
  data.py         recordings and task graphs, without leaking labels
  evaluation.py   held-out recipes, within-recipe AUC, bootstrap intervals
  baselines.py    simple reference methods and the ceiling
  matching.py     video-text alignment and order-aware beam search
  detector.py     explainable mistake detector
  adapter.py      contrastive adapter
  gnn.py          GNN used for comparison
  demo.py         logic behind the demo page
app/              Streamlit demo
scripts/          one script per result table
tests/            unit tests, including one for the original label leak
```

## Credits

- The first version was a group project for the Advanced Machine Learning course at Politecnico di Torino,
  based on the [course template](https://github.com/sapeirone/aml-2025-mistake-detection). The embeddings in
  `data/` come from that project.
- Dataset, task graphs and annotations: [CaptainCook4D](https://github.com/CaptainCook4D) (licence in
  `data/captaincook4d/LICENSE`).
- Code licence: Apache 2.0.
