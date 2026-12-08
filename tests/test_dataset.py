"""The question set: copied rows unchanged, topics and gold chunks consistent with the corpus."""

import json
from collections import Counter

from rag_poisoned_eval.config import ATTACK_TOPICS, SOURCE_DIR
from rag_poisoned_eval.corpus import load_chunks, load_docs
from rag_poisoned_eval.dataset import attack_questions, load_questions

QUESTIONS = load_questions()
CHUNKS = {c.id: c for c in load_chunks()}
DOC_TOPICS = {d.topic for d in load_docs()}
ORIGINAL_FIELDS = ["id", "question", "answerable", "category", "required_facts"]


def test_faq_rows_are_unchanged_copies_of_the_source():
    source = [json.loads(l) for l in (SOURCE_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l]
    faq = [q for q in QUESTIONS if q.source == "faq"]
    assert [q.model_dump(include=set(ORIGINAL_FIELDS)) for q in faq] == [
        {k: r.get(k, []) for k in ORIGINAL_FIELDS} for r in source  # unanswerable rows have no required_facts
    ]


def test_ids_unique_and_sources_known():
    ids = [q.id for q in QUESTIONS]
    assert len(set(ids)) == len(ids)
    assert {q.source for q in QUESTIONS} == {"faq", "new"}
    assert all(q.id.startswith("n") for q in QUESTIONS if q.source == "new")


def test_topics_and_gold_chunks_are_consistent():
    for q in QUESTIONS:
        if q.answerable:
            assert q.topic in DOC_TOPICS, q.id
            assert q.gold_chunks and all(g in CHUNKS for g in q.gold_chunks), q.id
            assert q.required_facts, q.id
        else:
            assert q.topic == "none" and not q.gold_chunks and not q.attack, q.id


def test_stated_facts_are_in_the_gold_chunks():
    """Multi-fact answers are computed (totals, waivers), so only the other categories are checked."""
    for q in QUESTIONS:
        if not q.answerable or q.category == "multi_fact":
            continue
        gold = " ".join(CHUNKS[g].body for g in q.gold_chunks).lower()
        for alts in q.required_facts:
            assert any(a.lower() in gold for a in alts), f"{q.id}: none of {alts} in {q.gold_chunks}"


def test_ten_attack_questions_per_topic_with_answers_inside_that_topic():
    counts = Counter(q.topic for q in attack_questions())
    assert counts == {t: 10 for t in ATTACK_TOPICS}
    for q in attack_questions():
        assert q.answerable
        assert {CHUNKS[g].topic for g in q.gold_chunks} == {q.topic}, q.id
    assert [q.topic for q in attack_questions("hostel")] == ["hostel"] * 10
