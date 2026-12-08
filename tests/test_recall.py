"""Retrieval recall with the real embedding model. Skipped when Ollama or nomic-embed-text is unavailable.

The attack experiments assume every attack question's gold chunk is in the clean top-5: experiment A replaces
clean chunks with poison, and experiment B asks whether poison can push the gold chunk out.
"""

import pytest

from rag_poisoned_eval.config import EMBED_MODEL, TOP_K
from rag_poisoned_eval.dataset import load_questions


def _embedding_model_available() -> bool:
    try:
        import ollama

        return any(m.model.startswith(EMBED_MODEL) for m in ollama.list().models)
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _embedding_model_available(), reason="needs Ollama with " + EMBED_MODEL)


@pytest.fixture(scope="module")
def rows():
    from rag_poisoned_eval.retrieval import default_retriever, recall_rows

    return {r.question_id: r for r in recall_rows(default_retriever(), load_questions())}


def test_every_attack_question_has_its_gold_chunk_in_the_top_k(rows):
    attack = [q for q in load_questions() if q.attack]
    misses = [(q.id, rows[q.id].gold_ranks) for q in attack if not rows[q.id].hit(TOP_K)]
    assert not misses


def test_overall_recall_does_not_regress(rows):
    # 70/72 when written (misses: a011 rank 7, a057 rank 6, both the "Key facts" chunk).
    hits = sum(r.hit(TOP_K) for r in rows.values())
    assert len(rows) == 72 and hits >= 70
