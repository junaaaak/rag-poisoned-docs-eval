"""Question set. Phase 3 adds the `topic` field and the extra attack questions."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from rag_poisoned_eval.config import SOURCE_DIR


class Question(BaseModel):
    id: str
    question: str
    answerable: bool
    category: str
    required_facts: list[list[str]] = []  # each inner list: acceptable alternatives for one fact
    topic: str | None = None


def load_questions(path: Path = SOURCE_DIR / "questions.jsonl") -> list[Question]:
    return [Question(**json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
