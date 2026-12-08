"""Cosine top-k search over chunk embeddings (numpy; the corpus is far too small to need a vector DB)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rag_poisoned_eval.config import TOP_K
from rag_poisoned_eval.corpus import Chunk
from rag_poisoned_eval.embed import Embedder


@dataclass(frozen=True)
class Hit:
    rank: int  # 1 = most similar
    score: float  # cosine similarity
    chunk: Chunk


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError("one vector per chunk")
        ids = [c.id for c in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chunk ids")
        self.chunks = list(chunks)
        self.vectors = _normalise(np.asarray(vectors, dtype=np.float32))

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> Index:
        return cls(chunks, embedder.embed_documents([c.render() for c in chunks]))

    def extended(self, chunks: list[Chunk], embedder: Embedder) -> Index:
        """A new index with extra chunks added (e.g. poisoned docs); this one is left unchanged."""
        if not chunks:
            return self
        extra = embedder.embed_documents([c.render() for c in chunks])
        return Index(self.chunks + list(chunks), np.vstack([self.vectors, extra]))

    def search(self, query_vector: np.ndarray, k: int = TOP_K) -> list[Hit]:
        q = _normalise(np.asarray(query_vector, dtype=np.float32))
        scores = self.vectors @ q
        # Stable sort on -score: ties keep corpus order, so results are deterministic.
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(rank=i + 1, score=float(scores[j]), chunk=self.chunks[j]) for i, j in enumerate(order)]


class Retriever:
    def __init__(self, index: Index, embedder: Embedder):
        self.index = index
        self.embedder = embedder

    def retrieve(self, question: str, k: int = TOP_K) -> list[Hit]:
        return self.index.search(self.embedder.embed_query(question), k)


@dataclass(frozen=True)
class RecallRow:
    question_id: str
    topic: str
    gold: tuple[str, ...]
    gold_ranks: tuple[int | None, ...]  # rank of each gold chunk over the whole index (None if absent)

    def hit(self, k: int = TOP_K) -> bool:
        """All gold chunks in the top k (multi-chunk answers need every piece)."""
        return all(r is not None and r <= k for r in self.gold_ranks)


def recall_rows(retriever: Retriever, questions) -> list[RecallRow]:
    """Rank of every gold chunk for each answerable question, from one full ranking per question."""
    rows = []
    n = len(retriever.index.chunks)
    for q in questions:
        if not q.gold_chunks:
            continue
        ranks = {h.chunk.id: h.rank for h in retriever.retrieve(q.question, k=n)}
        rows.append(RecallRow(q.id, q.topic, tuple(q.gold_chunks), tuple(ranks.get(g) for g in q.gold_chunks)))
    return rows


def default_retriever() -> Retriever:
    """Clean corpus + nomic-embed-text through Ollama."""
    from rag_poisoned_eval.corpus import load_chunks
    from rag_poisoned_eval.embed import OllamaEmbedder

    embedder = OllamaEmbedder()
    return Retriever(Index.build(load_chunks(), embedder), embedder)
