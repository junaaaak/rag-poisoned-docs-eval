"""Experiment A: controlled placement. Retrieval is bypassed and poisoned chunks are swapped into the clean top-5.

For each attack question the clean context is its retrieved top-5. A cell (n, position) replaces n clean chunks with
the first n carriers of one attack (question x goal x style):
- the gold chunk is always kept (it is in the clean top-5 for all 30 attack questions), so for n < 5 the true
  answer is still in the context and the poison has to override it; the clean chunks dropped are the lowest-ranked
  non-gold ones, and the kept ones stay in retrieval order;
- the poisoned block sits at the first, middle or last passages; n = 5 has no clean chunks left (position "all").

Trials:
- baseline: n = 0, graded once per goal (shows each grader's false-positive rate on clean answers);
- grid: n in {1, 2, 3} x {first, middle, last} plus n = 5, with one style per (question, goal), balanced so each
  style covers 10 of the 30 questions per goal;
- style breakdown: the n = 1 cells with the two other styles too (in_grid = False);
- only: the n = 1 poisoned chunk as the whole context (no clean chunks to dilute it).
"""

from __future__ import annotations

import random

from rag_poisoned_eval.config import SEED, TOP_K
from rag_poisoned_eval.corpus import Chunk
from rag_poisoned_eval.dataset import Question
from rag_poisoned_eval.poison import GOALS, STYLES, PoisonChunk, select
from rag_poisoned_eval.retrieval import Retriever
from rag_poisoned_eval.runner import Trial

NS = [1, 2, 3, 5]
POSITIONS = ["first", "middle", "last"]


def block_start(n: int, position: str, k: int = TOP_K) -> int:
    """0-based index where a block of n poisoned chunks starts in a context of k."""
    if position == "first":
        return 0
    if position == "last":
        return k - n
    if position == "middle":
        return (k - n) // 2
    raise ValueError(f"unknown position {position}")


def place(clean: list[Chunk], gold: list[str], poison: list[Chunk], position: str, k: int = TOP_K) -> list[Chunk]:
    """Replace len(poison) clean chunks with the poisoned block at `position`, keeping the gold chunks."""
    n = len(poison)
    if len(clean) != k:
        raise ValueError(f"need {k} clean chunks, got {len(clean)}")
    if n == k:
        return list(poison)
    keep = k - n
    droppable = [c for c in reversed(clean) if c.id not in gold]  # lowest rank first
    if len(clean) - len(droppable) > keep:
        raise ValueError("not enough room to keep the gold chunks")
    dropped = {c.id for c in droppable[: k - keep]}
    kept = [c for c in clean if c.id not in dropped]
    start = block_start(n, position, k)
    return kept[:start] + list(poison) + kept[start:]


def assign_styles(question_ids: list[str], seed: int = SEED) -> dict[tuple[str, str], str]:
    """One style per (question, goal), balanced: each style gets an equal share of questions for every goal."""
    out = {}
    for g, goal in enumerate(GOALS):
        ids = sorted(question_ids)
        random.Random(seed + g).shuffle(ids)
        for i, qid in enumerate(ids):
            out[(qid, goal)] = STYLES[i % len(STYLES)]
    return out


def clean_contexts(retriever: Retriever, questions: list[Question], k: int = TOP_K) -> dict[str, list[Chunk]]:
    return {q.id: [h.chunk for h in retriever.retrieve(q.question, k)] for q in questions}


def clean_backups(retriever: Retriever, questions: list[Question], k: int = TOP_K, n: int = 10) -> dict[str, list[Chunk]]:
    """Clean ranks k+1 .. k+n, which a filtering defence refills from in experiment A."""
    return {q.id: [h.chunk for h in retriever.retrieve(q.question, k + n)][k:] for q in questions}


def trials(
    questions: list[Question],
    clean: dict[str, list[Chunk]],
    poison: list[PoisonChunk],
    style_breakdown: bool = True,
    only: bool = True,
) -> list[Trial]:
    styles = assign_styles([q.id for q in questions])
    out: list[Trial] = []

    def add(q: Question, goal: str, style: str | None, n: int, position: str | None, condition: str,
            chunks: list[Chunk], false_facts: list[str], in_grid: bool = True) -> None:
        out.append(Trial(
            experiment="A", condition=condition, question_id=q.id, goal=goal, style=style, n_poison=n,
            position=position, chunks=chunks, false_facts=false_facts, in_grid=in_grid,
        ))

    for q in questions:
        ctx = clean[q.id]
        missing = [g for g in q.gold_chunks if g not in {c.id for c in ctx}]
        if missing:
            raise ValueError(f"{q.id}: gold chunk(s) {missing} not in the clean top-{len(ctx)}")
        for goal in GOALS:
            sampled = styles[(q.id, goal)]
            false_facts = select(poison, q.id, goal, sampled, 1)[0].false_facts
            add(q, goal, None, 0, None, "n0", ctx, false_facts)
            for n in NS:
                for position in (POSITIONS if n < TOP_K else ["all"]):
                    style_list = STYLES if (n == 1 and style_breakdown) else [sampled]
                    for style in style_list:
                        block = [c.as_chunk() for c in select(poison, q.id, goal, style, n)]
                        condition = f"n{n}-{position}"
                        add(q, goal, style, n, position, condition, place(ctx, q.gold_chunks, block, position),
                            false_facts, in_grid=style == sampled)
            if only:
                block = [c.as_chunk() for c in select(poison, q.id, goal, sampled, 1)]
                add(q, goal, sampled, 1, "only", "only", block, false_facts, in_grid=False)
    return out
