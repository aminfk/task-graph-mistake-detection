"""Demo page. Run with: streamlit run app/streamlit_app.py"""

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mistake_detection.data import load_recordings
from mistake_detection.demo import graph_dot, likely_skipped, short_label, swapped_steps, valid_order

REPO = "https://github.com/aminfk/task-graph-mistake-detection"
st.set_page_config(page_title="Cooking mistake detection", page_icon="🍳", layout="wide")


@st.cache_data
def load():
    matches = json.loads((ROOT / "results/matches.json").read_text())
    explanations = json.loads((ROOT / "results/explanations.json").read_text())
    recordings = [r for r in load_recordings(with_embeddings=False) if r.id in matches]
    return recordings, matches, explanations


def recipe_name(r) -> str:
    return RECIPE_NAMES.get(r.graph.name, r.graph.name.capitalize())


RECIPE_NAMES = json.loads((ROOT / "app/recipe_names.json").read_text())
recordings, matches, explanations = load()

st.title("🍳 Did the cook make a mistake?")
st.write(
    "Pick a cooking session. The model matches each part of the video to a recipe step, then uses the "
    f"recipe's task graph to look for skipped or out-of-order steps. [Code and method]({REPO})"
)
explore, play = st.tabs(["Explore real recordings", "Try it yourself"])

with explore:
    by_recipe = {}
    for r in recordings:
        by_recipe.setdefault(recipe_name(r), []).append(r)
    names = sorted(by_recipe)
    left, right = st.columns(2)
    name = left.selectbox("Recipe", names, index=names.index("Microwave egg sandwich"))
    options = sorted(by_recipe[name], key=lambda r: int(r.id.split("_")[1]))
    by_id = {r.id: r for r in options}  # ids, because Streamlit compares options with ==
    # Open on the first recording where something seems to be missing: more to look at.
    start_at = next((n for n, r in enumerate(options) if len(r.segments) < len(r.graph.steps)), 0)
    r = by_id[right.selectbox("Recording", list(by_id), start_at, format_func=lambda i: f"Recording {i}")]

    found, matched = explanations[r.id], matches[r.id]
    skipped, swaps = likely_skipped(r, found["p_skipped"]), swapped_steps(matched, r.graph)
    predicted = found["p_mistake"] > 0.5
    a, b, c = st.columns(3)
    a.metric("Chance of a mistake", f"{found['p_mistake']:.0%}")
    b.metric("Steps that seem to be missing", len(skipped))
    c.metric("Pairs that seem out of order", len(swaps))

    show_truth = st.toggle("Compare with the truth", help="Uses the dataset's human annotations.")
    if show_truth:
        truth = "contains a mistake" if r.has_mistake else "has no mistake"
        kinds = f" ({', '.join(sorted(r.error_tags))})" if r.error_tags else ""
        verdict = "The model was right" if predicted == r.has_mistake else "The model was wrong"
        (st.success if predicted == r.has_mistake else st.error)(f"{verdict}: this recording {truth}{kinds}.")

    st.subheader("What happened, according to the model")
    rows = []
    late = {first for first, _ in swaps}
    for n, ((start, end), node, true) in enumerate(zip(r.segments, matched, r.step_ids), 1):
        row = {
            "Matched step": f"{n}. {short_label(r.graph.steps[node])}",
            "start": start / 60,
            "end": end / 60,
            "Status": "Seems out of order" if node in late else "In order",
            "True step": short_label(r.graph.steps[true]) if true >= 0 else "unknown",
        }
        if show_truth:
            row["Status"] = "Correct match" if node == true else "Wrong match"
        rows.append(row)
    table = pd.DataFrame(rows)
    domain = ["Correct match", "Wrong match"] if show_truth else ["In order", "Seems out of order"]
    tooltip = ["Matched step", "Status", alt.Tooltip("start", format=".1f"), alt.Tooltip("end", format=".1f")]
    chart = (
        alt.Chart(table)
        .mark_bar(height=14, cornerRadius=4)
        .encode(
            x=alt.X("start", title="Minutes", axis=alt.Axis(grid=True)),
            x2="end",
            y=alt.Y("Matched step", sort=None, title=None, axis=alt.Axis(labelLimit=380, labelOverlap=False)),
            color=alt.Color(
                "Status",
                scale=alt.Scale(domain=domain, range=["#338ced", "#f47230"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=tooltip + (["True step"] if show_truth else []),
        )
        .properties(height=alt.Step(26))
    )
    st.altair_chart(chart, width="stretch")
    if show_truth:
        right_steps = sum(m == t for m, t in zip(matched, r.step_ids))
        st.caption(f"{right_steps} of {len(matched)} steps matched correctly.")
        st.dataframe(table[["Matched step", "True step", "Status"]], hide_index=True, width="stretch")

    st.subheader("The recipe as a task graph")
    st.caption("An arrow means one step must be finished before the other starts.")
    st.graphviz_chart(graph_dot(r.graph, skipped, swaps), width="content")
    st.info(
        "How far to trust this: on recipes it never saw in training, the model says correctly whether there was "
        "a mistake in 79% of recordings. It matches 53.5% of steps correctly and names the right skipped step about "
        "30% of the time. Start and end times of steps come from the dataset.",
        icon="ℹ️",
    )

with play:
    st.write("Cook a recipe your own way. Skip a step or do one too early, and see which rules you break.")
    graphs = {recipe_name(r): r.graph for r in recordings}
    chosen = st.selectbox("Recipe", sorted(graphs), key="play_recipe", index=sorted(graphs).index("Mug cake"))
    graph = graphs[chosen]
    steps, order = list(range(len(graph.steps))), valid_order(graph)

    def label(i):
        return short_label(graph.steps[i])

    left, right = st.columns(2)
    skip = left.multiselect("Skip these steps", order, format_func=label, key=f"skip_{chosen}")
    early = right.selectbox(
        "Do this step first",
        [None, *order],
        format_func=lambda i: "Keep the normal order" if i is None else label(i),
        key=f"early_{chosen}",
    )
    if early is not None:
        order = [early] + [i for i in order if i != early]
    order = [i for i in order if i not in skip]
    swaps = swapped_steps(order, graph)

    if not skip and not swaps:
        st.success("No rule broken. This is a valid way to cook the recipe.")
    for i in skip:
        st.error(f"Skipped: {label(i)}")
    for before, after in swaps:
        st.warning(f"“{label(after)}” was done before “{label(before)}”.")
    left, right = st.columns([2, 3])
    left.markdown("**Your order**\n\n" + "\n".join(f"{n}. {label(i)}" for n, i in enumerate(order, 1)))
    right.graphviz_chart(graph_dot(graph, skip, swaps).replace("?\\n", "\\n"), width="content")
    st.caption(
        "Here the steps are known, so the rules are exact. With real video the model has to recognise them first."
    )
