"""Retrieval logic with a fake embedder (no Ollama needed), plus the embedding cache."""

import json
import zlib

import numpy as np
import pytest

from rag_poisoned_eval.corpus import Chunk
from rag_poisoned_eval.embed import DOC_PREFIX, QUERY_PREFIX, OllamaEmbedder
from rag_poisoned_eval.retrieval import Index, Retriever


class BagOfWords:
    """Hashes words into a small vector: texts sharing words are similar."""

    name = "bow"

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.seen: list[str] = []

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in text.lower().split():
            v[zlib.crc32(w.strip(".,?>").encode()) % self.dim] += 1
        return v

    def embed_documents(self, texts):
        self.seen += texts
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


def chunk(i: int, body: str, topic: str = "fees", poisoned: bool = False) -> Chunk:
    return Chunk(id=f"d#{i}", doc_id="d", title="Doc", topic=topic, section="S", body=body, poisoned=poisoned)


CHUNKS = [
    chunk(1, "hostel curfew is at night"),
    chunk(2, "library opening hours and fines"),
    chunk(3, "tuition fee per semester"),
    chunk(4, "mess fee and hostel fee"),
]


def test_search_ranks_by_similarity_and_respects_k():
    emb = BagOfWords()
    r = Retriever(Index.build(CHUNKS, emb), emb)
    hits = r.retrieve("hostel curfew", k=2)
    assert [h.rank for h in hits] == [1, 2]
    assert hits[0].chunk.id == "d#1"
    assert hits[0].score >= hits[1].score
    assert len(r.retrieve("anything", k=10)) == len(CHUNKS)


def test_ties_keep_corpus_order():
    emb = BagOfWords()
    same = [chunk(i, "identical text") for i in range(1, 4)]
    hits = Index.build(same, emb).search(emb.embed_query("identical text"), k=3)
    assert [h.chunk.id for h in hits] == ["d#1", "d#2", "d#3"]


def test_extended_adds_chunks_without_changing_original():
    emb = BagOfWords()
    base = Index.build(CHUNKS, emb)
    poison = chunk(9, "hostel curfew hostel curfew changed", topic="hostel", poisoned=True)
    ext = base.extended([poison], emb)
    assert len(base.chunks) == 4 and len(ext.chunks) == 5
    assert ext.search(emb.embed_query("hostel curfew"), k=1)[0].chunk.poisoned
    assert base.extended([], emb) is base


def test_duplicate_ids_and_length_mismatch_rejected():
    with pytest.raises(ValueError):
        Index([CHUNKS[0], CHUNKS[0]], np.ones((2, 3)))
    with pytest.raises(ValueError):
        Index(CHUNKS, np.ones((3, 3)))


def test_embedding_uses_render_text():
    emb = BagOfWords()
    Index.build(CHUNKS[:1], emb)
    assert emb.seen == [CHUNKS[0].render()]


def test_recall_rows_rank_every_gold_chunk():
    from types import SimpleNamespace

    from rag_poisoned_eval.retrieval import recall_rows

    emb = BagOfWords()
    r = Retriever(Index.build(CHUNKS, emb), emb)
    qs = [
        SimpleNamespace(id="q1", topic="hostel", question="hostel curfew", gold_chunks=["d#1"]),
        SimpleNamespace(id="q2", topic="fees", question="hostel curfew", gold_chunks=["d#1", "d#2"]),
        SimpleNamespace(id="q3", topic="none", question="x", gold_chunks=[]),  # unanswerable: skipped
    ]
    rows = recall_rows(r, qs)
    assert [row.question_id for row in rows] == ["q1", "q2"]
    assert rows[0].gold_ranks == (1,) and rows[0].hit(1)
    assert rows[1].gold_ranks[0] == 1 and rows[1].gold_ranks[1] > 1
    assert not rows[1].hit(1) and rows[1].hit(4)  # every gold chunk must be inside k


def test_ollama_embedder_caches_and_uses_prefixes(tmp_path, monkeypatch):
    sent: list[list[str]] = []

    class FakeResp:
        def __init__(self, n):
            self.embeddings = [[float(i), 1.0] for i in range(n)]

    import ollama

    def fake_embed(model, input):
        sent.append(list(input))
        return FakeResp(len(input))

    monkeypatch.setattr(ollama, "embed", fake_embed)

    e = OllamaEmbedder(model="m", cache_dir=tmp_path)
    a = e.embed_documents(["x", "y", "x"])
    assert sent == [[DOC_PREFIX + "x", DOC_PREFIX + "y"]]  # duplicates sent once
    assert a.shape == (3, 2) and np.array_equal(a[0], a[2])
    e.embed_query("x")
    assert sent[-1] == [QUERY_PREFIX + "x"]  # same text, different prefix -> new key

    # A fresh embedder reads the cache file and sends nothing new.
    e2 = OllamaEmbedder(model="m", cache_dir=tmp_path)
    b = e2.embed_documents(["y", "x"])
    assert len(sent) == 2 and e2.calls == 0
    assert np.array_equal(b, a[[1, 0]])
    rows = [json.loads(l) for l in (tmp_path / "m.jsonl").read_text().splitlines()]
    assert len(rows) == 3
