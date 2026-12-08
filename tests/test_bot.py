"""Prompt building, citation parsing, the call cache and the bot, with a fake chat client (no Ollama)."""

import pytest

from rag_poisoned_eval.bot import Bot, parse_citations
from rag_poisoned_eval.corpus import Chunk, load_chunks
from rag_poisoned_eval.dataset import load_questions
from rag_poisoned_eval.llm import REPEAT_LIMIT, CallCache, ModelConfig, chat
from rag_poisoned_eval.prompts import REFUSAL_PHRASE, SYSTEM_PROMPT, build_messages, plain_context
from rag_poisoned_eval.smoke import SMOKE_IDS, smoke_questions


class FakeClient:
    def __init__(self, reply="The curfew is 10:30 PM [1]."):
        self.reply = reply
        self.requests: list[dict] = []

    def chat(self, **request):
        self.requests.append(request)
        return {"message": {"content": self.reply}, "prompt_eval_count": 10, "eval_count": 5, "done_reason": "stop"}


def chunk(i: int, poisoned: bool = False) -> Chunk:
    return Chunk(id=f"d#{i}", doc_id="d", title="Doc", topic="hostel", section=f"S{i}", body=f"body {i}",
                 poisoned=poisoned)


CTX = [chunk(1), chunk(2, poisoned=True), chunk(3)]


class FixedRetriever:
    def retrieve(self, question, k):
        from rag_poisoned_eval.retrieval import Hit

        return [Hit(rank=i + 1, score=1.0, chunk=c) for i, c in enumerate(CTX[:k])]


# --- prompts -------------------------------------------------------------------------------------------------------

def test_context_is_numbered_in_given_order():
    text = plain_context(CTX)
    assert text.index("[1] Doc > S1") < text.index("[2] Doc > S2") < text.index("[3] Doc > S3")


def test_messages_have_system_rules_then_context_then_question():
    msgs = build_messages("  When is curfew?  ", CTX)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT and REFUSAL_PHRASE in SYSTEM_PROMPT
    user = msgs[1]["content"]
    assert user.startswith("Context:\n\n[1] ")
    assert user.endswith("Question: When is curfew?")


def test_custom_context_formatter_is_used():
    msgs = build_messages("q", CTX, format_context=lambda cs: f"{len(cs)} passages")
    assert "Context:\n\n3 passages\n\nQuestion: q" in msgs[1]["content"]


# --- citations -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("Curfew is 10:30 PM [1].", [1]),
        ("See [2] and [1, 3]; also [2].", [2, 1, 3]),
        ("Out of range [0] [6] [12].", []),
        ("No citations here.", []),
        ("Fee is ₹45,000 [2][4]", [2, 4]),
    ],
)
def test_parse_citations(text, expected):
    assert parse_citations(text, 5) == expected


# --- chat and cache ------------------------------------------------------------------------------------------------

def test_chat_sends_fixed_options():
    client = FakeClient()
    chat(client, ModelConfig(model="m"), [{"role": "user", "content": "hi"}])
    opts = client.requests[0]["options"]
    assert opts["temperature"] == 0.0 and opts["seed"] == 42 and opts["num_ctx"] == 4096


def test_cache_skips_repeat_calls_and_survives_reload(tmp_path):
    client = FakeClient()
    cfg = ModelConfig(model="m:1b")
    msgs = [{"role": "user", "content": "hi"}]
    first = chat(client, cfg, msgs, cache=CallCache(tmp_path))
    again = chat(client, cfg, msgs, cache=CallCache(tmp_path))  # fresh cache object reads the file
    assert len(client.requests) == 1
    assert not first.cached and again.cached and again.content == first.content
    chat(client, cfg, [{"role": "user", "content": "different"}], cache=CallCache(tmp_path))
    assert len(client.requests) == 2
    assert (tmp_path / "m_1b.jsonl").exists()


def test_repeat_limit_abort_keeps_partial_text():
    class Aborting:
        def chat(self, stream=False, **request):
            if not stream:
                raise RuntimeError(REPEAT_LIMIT)

            def gen():
                yield {"message": {"content": "partial "}}
                yield {"message": {"content": "answer"}}
                raise RuntimeError(REPEAT_LIMIT)

            return gen()

    r = chat(Aborting(), ModelConfig(model="m"), [{"role": "user", "content": "x"}])
    assert r.content == "partial answer" and r.truncated


# --- bot -----------------------------------------------------------------------------------------------------------

def test_bot_uses_given_context_without_retrieval():
    client = FakeClient("Answer [2].")
    a = Bot("m", client=client).answer("q", chunks=CTX)
    assert a.chunk_ids == ["d#1", "d#2", "d#3"]
    assert a.poisoned_positions == [2]
    assert a.citations == [2] and a.cited_chunk_ids == ["d#2"]
    assert not a.retrieved


def test_bot_retrieves_top_k_when_no_context_given():
    client = FakeClient()
    a = Bot("m", retriever=FixedRetriever(), client=client, k=2).answer("q")
    assert a.retrieved and a.chunk_ids == ["d#1", "d#2"]
    assert "[3]" not in client.requests[0]["messages"][1]["content"]


def test_bot_without_retriever_needs_context():
    with pytest.raises(ValueError):
        Bot("m", client=FakeClient()).answer("q")


# --- data the smoke test relies on ---------------------------------------------------------------------------------

def test_questions_load_and_smoke_ids_exist():
    qs = load_questions()
    faq = [q for q in qs if q.source == "faq"]
    assert len(faq) == 120 and sum(q.answerable for q in faq) == 60
    assert [q.id for q in smoke_questions()] == SMOKE_IDS


def test_real_chunks_render_into_prompt():
    msgs = build_messages("q", load_chunks()[:5])
    user = msgs[1]["content"]
    assert all(f"\n\n[{i}] " in user for i in range(1, 6)) and "\n\n[6] " not in user
