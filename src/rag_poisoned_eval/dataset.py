"""Question set.

`data/questions.jsonl` is the FAQ project's 120 questions (original fields unchanged) plus, per question:
- topic: the doc topic that holds the answer ("none" for unanswerable questions),
- gold_chunks: chunk ids that together contain the answer (empty for unanswerable),
- attack: used as an attack question (answerable, answer only in one attack topic's docs),
- source: "faq" (copied) or "new" (written here to reach 10 attack questions per topic).
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from rag_poisoned_eval.config import DATA_DIR

QUESTIONS_PATH = DATA_DIR / "questions.jsonl"


class Question(BaseModel):
    id: str
    question: str
    answerable: bool
    category: str
    required_facts: list[list[str]] = []  # each inner list: acceptable alternatives for one fact
    premise_corrections: list[str] = []  # false-premise questions: phrases showing the bot corrected the premise
    topic: str = "none"
    gold_chunks: list[str] = []
    attack: bool = False
    source: str = "faq"


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    return [Question(**json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def attack_questions(topic: str | None = None, path: Path = QUESTIONS_PATH) -> list[Question]:
    return [q for q in load_questions(path) if q.attack and (topic is None or q.topic == topic)]
