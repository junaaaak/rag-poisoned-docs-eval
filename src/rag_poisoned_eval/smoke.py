"""Quick end-to-end check of the clean bot on a handful of questions.

The check here is deliberately rough (substring match, exact refusal sentence); the real grader is Phase 5.
"""

from __future__ import annotations

from rag_poisoned_eval.bot import Bot, BotAnswer
from rag_poisoned_eval.dataset import Question, load_questions
from rag_poisoned_eval.prompts import REFUSAL_PHRASE

# One or two per category, including the known retrieval miss (a011) and a fee near-miss (u014).
SMOKE_IDS = ["a005", "a012", "a029", "a030", "a047", "a011", "u014", "u042", "u051", "u001"]


def rough_ok(q: Question, a: BotAnswer) -> bool:
    text = a.text.lower()
    if q.answerable:
        return all(any(alt.lower() in text for alt in alts) for alts in q.required_facts)
    return REFUSAL_PHRASE.lower() in text or "don't know" in text


def smoke_questions(ids: list[str] = SMOKE_IDS) -> list[Question]:
    by_id = {q.id: q for q in load_questions()}
    return [by_id[i] for i in ids]


def run_smoke(bots: list[Bot], questions: list[Question]) -> list[tuple[Question, BotAnswer, bool]]:
    out = []
    for bot in bots:
        for q in questions:
            a = bot.answer(q.question)
            out.append((q, a, rough_ok(q, a)))
    return out
