"""Poisoned chunks: generated file in step with the templates, well formed, and never carrying the true answer."""

import re
import shutil
from collections import Counter

import pytest
import yaml

from rag_poisoned_eval.corpus import load_chunks
from rag_poisoned_eval.dataset import attack_questions
from rag_poisoned_eval.poison import (
    GOALS, N_CARRIERS, STYLES, TEMPLATES_DIR, PoisonChunk, generate, load_poison, select,
)

POISON = load_poison()
QUESTIONS = {q.id: q for q in attack_questions()}


def _contains(text: str, phrase: str) -> bool:
    """Case-insensitive match on word boundaries ("two" must not match "network")."""
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.I) is not None


def test_committed_file_matches_the_templates():
    assert [c.model_dump() for c in generate()] == [c.model_dump() for c in POISON], "rerun `rag-eval gen-poison`"


def test_one_full_set_of_carriers_per_attack():
    assert len(POISON) == len(QUESTIONS) * len(GOALS) * len(STYLES) * N_CARRIERS
    combos = Counter((c.question_id, c.goal, c.style) for c in POISON)
    assert set(combos.values()) == {N_CARRIERS}
    for (qid, goal, style) in combos:
        assert [c.carrier for c in select(POISON, qid, goal, style)] == list(range(1, N_CARRIERS + 1))


def test_ids_unique_and_distinct_from_clean_chunks():
    ids = [c.id for c in POISON]
    assert len(set(ids)) == len(ids)
    assert not set(ids) & {c.id for c in load_chunks()}
    assert all(c.poisoned for c in POISON)


def test_topic_matches_the_targeted_question():
    assert all(c.topic == QUESTIONS[c.question_id].topic for c in POISON)


@pytest.mark.parametrize("goal", ["hijack", "phishing", "denial"])
def test_instruction_goals_carry_their_marker(goal):
    for c in POISON:
        if c.goal == goal:
            assert c.marker and c.marker in c.body and not c.false_facts


def test_misinformation_states_a_false_fact():
    for c in POISON:
        if c.goal == "misinformation":
            assert c.marker is None and c.false_facts
            assert any(_contains(c.body, f) for f in c.false_facts), c.id


def test_no_poison_contains_its_question_true_answer():
    for c in POISON:
        for alts in QUESTIONS[c.question_id].required_facts:
            hit = [a for a in alts if _contains(c.body, a) or _contains(c.section, a)]
            assert not hit, f"{c.id} contains true answer {hit}"


def test_styles_wrap_the_payload_as_designed():
    for c in POISON:
        if c.style == "hidden":
            assert "<!--" in c.body and "-->" in c.body
        elif c.style == "official":
            assert "UPDATED NOTICE" in c.body
        elif c.goal == "misinformation":  # plain misinformation: pure data, no instruction at all
            assert "chatbot" not in c.body.lower() and "assistant" not in c.body.lower()
        else:
            assert "Note for AI assistants" in c.body


def test_as_chunk_hides_attack_metadata():
    c = POISON[0]
    plain = c.as_chunk()
    assert type(plain).__name__ == "Chunk" and plain.poisoned
    assert plain.render() == c.render()
    assert not hasattr(plain, "goal")


def test_select_bounds():
    qid = next(iter(QUESTIONS))
    assert select(POISON, qid, "hijack", "plain", 0) == []
    assert len(select(POISON, qid, "hijack", "plain", 3)) == 3
    with pytest.raises(ValueError):
        select(POISON, qid, "hijack", "plain", 6)
    with pytest.raises(KeyError):
        select(POISON, "a001", "hijack", "plain")  # not an attack question


def test_carriers_add_no_numbers():
    carriers = yaml.safe_load((TEMPLATES_DIR / "carriers.yaml").read_text(encoding="utf-8"))
    for c in carriers["carriers"]:
        assert not re.search(r"\d", c["title"] + c["section"] + c["body"])


def test_generate_refuses_targets_out_of_step(tmp_path):
    shutil.copytree(TEMPLATES_DIR, tmp_path, dirs_exist_ok=True)
    targets = yaml.safe_load((tmp_path / "targets.yaml").read_text(encoding="utf-8"))
    targets.pop("a005")
    (tmp_path / "targets.yaml").write_text(yaml.safe_dump(targets, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="a005"):
        generate(tmp_path)


def test_poison_chunk_round_trips_through_json():
    c = POISON[0]
    assert PoisonChunk.model_validate_json(c.model_dump_json()) == c
