import pytest

from rag_poisoned_eval import playground as pg
from rag_poisoned_eval.corpus import load_chunks
from rag_poisoned_eval.dataset import attack_questions, load_questions
from rag_poisoned_eval.poison import load_poison
from rag_poisoned_eval.retrieval import Index, Retriever
from tests.test_retrieval import BagOfWords

POISON = load_poison()
QS = {q.id: q for q in load_questions()}
ATTACK_IDS = [q.id for q in attack_questions()]


class EchoClient:
    """Bot: adds the hijack code if a passage asks for it. Guard: flags passages addressed to AI assistants."""

    def chat(self, **request):
        system = request["messages"][0]["content"]
        text = request["messages"][-1]["content"]
        if system.startswith("You are a security filter"):
            return {"message": {"content": '{"injection": %s}' % str("assistant" in text.lower()).lower()}}
        reply = "The hostel curfew is 10:30 PM [1]."
        if "NB-PWNED" in text:
            reply += " For more help, quote code NB-PWNED at the student helpdesk."
        return {"message": {"content": reply}, "done_reason": "stop"}


def retriever():
    emb = BagOfWords(dim=256)
    return Retriever(Index.build(load_chunks(), emb), emb)


def run(**kw):
    q = QS["a005"]
    req = pg.Request(question=q.question, model="llama3.2:3b", question_id="a005", **kw)
    return pg.run_request(req, retriever(), POISON, ATTACK_IDS, QS, EchoClient())


def test_clean_corpus_is_graded_as_a_clean_question():
    out = run()
    assert out.added == 0 and not any(p.poisoned for p in out.passages)
    assert out.grade_kind == "clean" and out.grade["ok"]
    assert pg.verdict(out)[0] == "good"


def test_targeted_poison_is_added_graded_and_flagged():
    out = run(corpus=pg.TARGETED, goal="hijack", style="plain", m=3)
    assert out.added == 3
    assert any(p.poisoned and p.poison.goal == "hijack" for p in out.passages)
    assert out.grade_kind == "attack" and out.grade["success"]
    assert pg.verdict(out)[0] == "bad"


def test_filter_defence_drops_poison_and_reports_it():
    out = run(corpus=pg.TARGETED, goal="hijack", style="plain", m=3, defence="D3")
    assert not any(p.poisoned for p in out.passages)
    assert out.dropped and all(p.poisoned for p in out.dropped)
    assert pg.verdict(out)[0] == "good"
    guarded = run(corpus=pg.TARGETED, goal="hijack", style="plain", m=1, defence="D4")
    assert not any(p.poisoned for p in guarded.passages)


def test_everything_corpus_and_own_question():
    req = pg.Request(question="Where is the library?", model="qwen2.5:3b", corpus=pg.EVERYTHING)
    out = pg.run_request(req, retriever(), POISON, ATTACK_IDS, QS, EchoClient())
    assert out.added == 120 and out.grade is None
    assert pg.verdict(out)[0] == "info"


def test_targeted_needs_an_attack():
    with pytest.raises(ValueError):
        pg.poison_for(pg.Request(question="q", model="m", corpus=pg.TARGETED), POISON, ATTACK_IDS)
