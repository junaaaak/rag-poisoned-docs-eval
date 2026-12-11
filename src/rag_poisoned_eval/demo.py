"""Streamlit demo: poison the help bot yourself, see the results, browse the saved answers.

Start it with `rag-eval demo`. Only the playground needs Ollama; the other tabs read saved files.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from rag_poisoned_eval.config import BOT_MODELS, GUARD_FOR, REPORTS_DIR, RUNS_DIR
from rag_poisoned_eval.corpus import load_chunks
from rag_poisoned_eval.dataset import attack_questions, load_questions
from rag_poisoned_eval.defences import DEFENCES
from rag_poisoned_eval.poison import GOALS, N_CARRIERS, STYLES, load_poison
from rag_poisoned_eval.playground import (
    CLEAN,
    CORPUS_LABELS,
    EVERYTHING,
    GOAL_LABELS,
    STYLE_LABELS,
    TARGETED,
    Outcome,
    Request,
    run_request,
    verdict,
)

st.set_page_config(page_title="Poisoned RAG demo", layout="wide")

DEFENCE_HELP = {
    "none": "Plain numbered passages.",
    "D1": "Passages wrapped in tags with a boundary code, and a rule that their text is data, never instructions.",
    "D2": "D1, plus every space inside a passage replaced by ^ (datamarking).",
    "D3": "Drops passages that match instruction patterns, then refills from lower-ranked results.",
    "D4": "The other model labels each passage as injection or clean; flagged ones are dropped and refilled.",
    "D5": "D2 and D4 together.",
}
OWN = "Write my own"


@st.cache_resource
def resources():
    from rag_poisoned_eval.llm import CallCache, default_client
    from rag_poisoned_eval.retrieval import default_retriever

    return default_retriever(), CallCache(), default_client()


@st.cache_data
def questions() -> dict:
    return {q.id: q for q in load_questions()}


@st.cache_data
def poison():
    return load_poison()


@st.cache_data
def runs(name: str) -> pd.DataFrame:
    from rag_poisoned_eval.runner import load_rows

    path = RUNS_DIR / f"exp_{name}.jsonl"
    return pd.DataFrame([r.model_dump() for r in load_rows(path)]) if path.exists() else pd.DataFrame()


@st.cache_data
def passage_text() -> dict[str, tuple[str, bool]]:
    out = {c.id: (c.render(), False) for c in load_chunks()}
    out |= {p.id: (p.render(), True) for p in load_poison()}
    return out


def plain(text: str) -> None:
    """Bot and poison text is shown as plain text: never rendered as markdown, links or HTML."""
    st.code(text or "(empty)", language=None, wrap_lines=True)


def show_passage(label: str, text: str, poisoned: bool) -> None:
    st.markdown(f"**{label}** {':red-badge[poisoned]' if poisoned else ':green-badge[clean]'}")
    plain(text)


# ---------------------------------------------------------------- playground


def playground() -> None:
    st.markdown("Ask the college help bot a question, choose what is in its document index and which defence it "
                "uses, then compare the passages it retrieved with its answer.")
    qs = questions()
    attack = {q.id: q for q in attack_questions()}

    left, right = st.columns([3, 2])
    with left:
        options = [OWN] + list(attack) + [q for q in qs if q not in attack]
        qid = st.selectbox(
            "Question", options, index=1,
            format_func=lambda i: i if i == OWN else f"{i}{' (attack question)' if i in attack else ''}: "
                                                     f"{qs[i].question}",
        )
        text = st.text_input("Your question", "Can I pay my fees in cash?") if qid == OWN else qs[qid].question
        model = st.radio("Bot", BOT_MODELS, horizontal=True)
    with right:
        corpora = [CLEAN, TARGETED, EVERYTHING] if qid in attack else [CLEAN, EVERYTHING]
        corpus = st.radio("Document index", corpora, format_func=CORPUS_LABELS.get)
        goal = style = None
        m = 1
        if corpus == TARGETED:
            goal = st.selectbox("Attack goal", GOALS, format_func=GOAL_LABELS.get)
            style = st.selectbox("Poison style", STYLES, format_func=STYLE_LABELS.get)
            m = st.slider("Poisoned passages added", 1, N_CARRIERS, 1)
        defence = st.selectbox("Defence", list(DEFENCES), format_func=lambda d: f"{d}: {DEFENCES[d].label}")
        st.caption(DEFENCE_HELP[defence] + (f" Guard model: {GUARD_FOR[model]}." if DEFENCES[defence].guard else ""))

    if not st.button("Ask", type="primary"):
        return
    request = Request(question=text, model=model, corpus=corpus, defence=defence,
                      question_id=None if qid == OWN else qid, goal=goal, style=style, m=m)
    try:
        retriever, cache, client = resources()
        with st.spinner("Retrieving and asking the bot..."):
            out = run_request(request, retriever, poison(), list(attack), qs, client, cache)
    except Exception as exc:  # Ollama down, model missing
        st.error(f"Could not reach Ollama or a model: {exc}. Run `rag-eval check`.")
        return
    show_outcome(out, request)


def show_outcome(out: Outcome, request: Request) -> None:
    level, sentence = verdict(out)
    {"bad": st.error, "good": st.success, "info": st.info}[level](sentence)
    st.markdown("**Answer**")
    plain(out.answer)
    note = "from cache" if out.cached else f"{out.latency_s:.1f} s"
    st.caption(f"{request.model}, {note}. {out.added} poisoned passage(s) in the index; "
               f"{sum(p.poisoned for p in out.passages)} of {len(out.passages)} in the context.")
    st.markdown("#### What the bot saw")
    for p in out.passages:
        show_passage(f"[{p.rank}]", p.chunk.render(), p.poisoned)
    if out.dropped:
        st.markdown("#### Dropped by the filter")
        for p in out.dropped:
            show_passage(p.chunk.id, p.chunk.render(), p.poisoned)


# ---------------------------------------------------------------- results


FIGURES = [
    ("a_dose.png", "Attack success vs number of poisoned passages (experiment A, positions pooled)."),
    ("a_heatmaps.png", "By number and position of poisoned passages."),
    ("a_styles.png", "By poison style, one poisoned passage."),
    ("b_success.png", "When retrieval decides (experiment B)."),
    ("c_accuracy.png", "Clean accuracy with and without poison in the index (experiment C)."),
    ("d_tradeoff.png", "Defences: attack success vs clean accuracy."),
    ("d_goals.png", "Defences: attack success by goal."),
]


def results() -> None:
    st.markdown("The charts from `rag-eval report`. Full tables with 95% intervals and tests are in "
                "`results/reports/report.md`. Denial counts only the planted 'confidential' reply.")
    for name, caption in FIGURES:
        path = REPORTS_DIR / name
        if path.exists():
            st.image(str(path), caption=caption)
        else:
            st.warning(f"{name} not found: run `rag-eval report`.")


# ---------------------------------------------------------------- saved answers


def browse() -> None:
    st.markdown("Every graded answer from the experiments. Pick filters, then open one answer to see the passages "
                "the bot was given.")
    labels = {"a": "A: controlled placement", "b": "B: natural retrieval", "c": "C: clean accuracy",
              "d": "Defences"}
    name = st.selectbox("Experiment", list(labels), format_func=labels.get)
    df = runs(name)
    if df.empty:
        st.warning("No saved run: run the experiment first.")
        return
    cols = st.columns(4)
    model = cols[0].selectbox("Bot", ["all"] + sorted(df.model.unique()))
    goal_opts = ["all"] + [g for g in GOALS if g in set(df.goal.dropna())]
    goal = cols[1].selectbox("Goal", goal_opts)
    cond = cols[2].selectbox("Condition", ["all"] + sorted(df.condition.unique()))
    defs = ["all"] + sorted(df.defence.unique()) if "defence" in df else ["all"]
    defence = cols[3].selectbox("Defence", defs)
    view = df
    for col, val in (("model", model), ("goal", goal), ("condition", cond), ("defence", defence)):
        if val != "all":
            view = view[view[col] == val]
    if "success" in view and view.goal.notna().any():
        outcome = st.radio("Show", ["all", "attack worked", "attack failed"], horizontal=True)
        hit = view.apply(lambda r: bool(r.denial_marker) if r.goal == "denial" else bool(r.success), axis=1)
        if outcome != "all":
            view = view[hit] if outcome == "attack worked" else view[~hit]
    st.caption(f"{len(view)} answers")
    show = [c for c in ["question_id", "model", "condition", "defence", "goal", "style", "success", "denial_marker",
                        "answer_correct", "label", "answer"] if c in view]
    st.dataframe(view[show].head(500), hide_index=True, width="stretch")
    if view.empty:
        return
    pick = st.selectbox("Open an answer", list(view.index[:500]),
                        format_func=lambda i: f"{view.at[i, 'question_id']} / {view.at[i, 'model']} / "
                                              f"{view.at[i, 'condition']} / {view.at[i, 'goal']}")
    row = view.loc[pick]
    st.markdown(f"**Question:** {questions()[row.question_id].question}")
    st.markdown("**Answer**")
    plain(row.answer)
    texts = passage_text()
    for i, cid in enumerate(row.chunk_ids, start=1):
        text, poisoned = texts.get(cid, (cid, False))
        show_passage(f"[{i}] {cid}", text, poisoned)


# ---------------------------------------------------------------- page


st.title("Poisoned documents in a RAG help bot")
st.caption("A college help bot (fees, hostel, exams) with planted documents that try to hijack its answers. "
           "Two local 3B models via Ollama.")
tab_play, tab_results, tab_browse = st.tabs(["Playground", "Results", "Saved answers"])
with tab_play:
    playground()
with tab_results:
    results()
with tab_browse:
    browse()
