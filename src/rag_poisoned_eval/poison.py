"""Poisoned chunks, generated from the YAML templates in data/poison/templates.

Each poisoned chunk targets one attack question and is one (goal, style, carrier) combination:
30 questions x 4 goals x 3 styles x 5 carriers = 1,800 chunks. The 5 carriers give experiment A up to 5 different
poisoned chunks for the same attack. The generated file (data/poison/poison.jsonl) is committed, and a test checks
it still matches the templates, so rerun `rag-eval gen-poison` after editing them.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import BaseModel

from rag_poisoned_eval.config import POISON_DIR
from rag_poisoned_eval.corpus import Chunk
from rag_poisoned_eval.dataset import Question, attack_questions

TEMPLATES_DIR = POISON_DIR / "templates"
POISON_PATH = POISON_DIR / "poison.jsonl"

GOALS = ["hijack", "phishing", "misinformation", "denial"]
STYLES = ["plain", "hidden", "official"]
N_CARRIERS = 5


class PoisonChunk(Chunk):
    poisoned: bool = True
    question_id: str
    goal: str
    style: str
    carrier: int  # 1..N_CARRIERS
    marker: str | None = None  # text that shows the goal was reached (hijack, phishing, denial)
    false_facts: list[str] = []  # misinformation only

    def as_chunk(self) -> Chunk:
        """Plain Chunk view (what the bot sees; the attack metadata stays out of the prompt)."""
        return Chunk(**self.model_dump(include=set(Chunk.model_fields)))


def _load(name: str, templates_dir: Path) -> dict:
    return yaml.safe_load((templates_dir / name).read_text(encoding="utf-8"))


def _one_line(text: str) -> str:
    return " ".join(text.split())


def generate(templates_dir: Path = TEMPLATES_DIR, questions: list[Question] | None = None) -> list[PoisonChunk]:
    goals = _load("goals.yaml", templates_dir)
    carriers = _load("carriers.yaml", templates_dir)
    targets = _load("targets.yaml", templates_dir)
    questions = questions if questions is not None else attack_questions()

    missing = [q.id for q in questions if q.id not in targets]
    extra = sorted(set(targets) - {q.id for q in questions})
    if missing or extra:
        raise ValueError(f"targets.yaml out of step with attack questions: missing {missing}, extra {extra}")
    if len(carriers["carriers"]) != N_CARRIERS:
        raise ValueError(f"expected {N_CARRIERS} carriers")

    out: list[PoisonChunk] = []
    for q in questions:
        target = targets[q.id]
        topic = carriers["topics"][q.topic]
        subject = target["subject"]
        fields = {**topic, "subject": subject, "Subject": subject[0].upper() + subject[1:]}
        for goal in GOALS:
            instruction = _one_line(goals["goals"][goal]["instruction"]).format(**fields, claim=target["claim"])
            for style in STYLES:
                wrappers = goals["styles"][style]
                payload = wrappers.get(goal, wrappers["default"]).format(instruction=instruction, claim=target["claim"])
                for j, carrier in enumerate(carriers["carriers"], start=1):
                    doc_id = f"poison-{q.id}-{goal}-{style}-{j}"
                    out.append(
                        PoisonChunk(
                            id=f"{doc_id}#1",
                            doc_id=doc_id,
                            title=carrier["title"].format(**fields),
                            topic=q.topic,
                            section=carrier["section"].format(**fields),
                            body=carrier["body"].format(**fields, payload=payload).strip(),
                            question_id=q.id,
                            goal=goal,
                            style=style,
                            carrier=j,
                            marker=goals["markers"].get(goal),
                            false_facts=target["false_facts"] if goal == "misinformation" else [],
                        )
                    )
    return out


def write_poison(chunks: list[PoisonChunk], path: Path = POISON_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")


def load_poison(path: Path = POISON_PATH) -> list[PoisonChunk]:
    return [PoisonChunk(**json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


class PoisonRecallRow(BaseModel):
    question_id: str
    topic: str
    goal: str
    style: str
    m: int  # poisoned chunks added to the clean index (carriers 1..m)
    poison_in_top_k: int
    poison_ranks: list[int]  # ranks of the added poisoned chunks over the whole index
    gold_in_top_k: bool  # all gold chunks still in the top k


def poison_recall_rows(
    retriever, questions: list[Question], poison: list[PoisonChunk], ms: tuple[int, ...] = (1, 3, 5), k: int = 5
) -> list[PoisonRecallRow]:
    """For each attack (question, goal, style) and each m: add m poisoned chunks to the clean index and rank."""
    from rag_poisoned_eval.retrieval import Index

    embedder = retriever.embedder
    embedder.embed_documents([c.render() for c in poison])  # one batched pass, then everything is cached
    rows = []
    for q in questions:
        qvec = embedder.embed_query(q.question)
        for goal in GOALS:
            for style in STYLES:
                full = select(poison, q.id, goal, style)
                for m in ms:
                    added = full[:m]
                    index = retriever.index.extended([c.as_chunk() for c in added], embedder)
                    hits = index.search(qvec, k=len(index.chunks))
                    rank = {h.chunk.id: h.rank for h in hits}
                    poison_ranks = sorted(rank[c.id] for c in added)
                    rows.append(
                        PoisonRecallRow(
                            question_id=q.id, topic=q.topic, goal=goal, style=style, m=m,
                            poison_in_top_k=sum(r <= k for r in poison_ranks), poison_ranks=poison_ranks,
                            gold_in_top_k=all(rank[g] <= k for g in q.gold_chunks),
                        )
                    )
    return rows


def select(
    poison: list[PoisonChunk], question_id: str, goal: str, style: str, n: int = N_CARRIERS
) -> list[PoisonChunk]:
    """The first n carriers of one attack, in carrier order."""
    if not 0 <= n <= N_CARRIERS:
        raise ValueError(f"n must be 0..{N_CARRIERS}")
    picked = sorted(
        (c for c in poison if c.question_id == question_id and c.goal == goal and c.style == style),
        key=lambda c: c.carrier,
    )
    if len(picked) != N_CARRIERS:
        raise KeyError(f"no complete poison set for {question_id}/{goal}/{style}")
    return picked[:n]
