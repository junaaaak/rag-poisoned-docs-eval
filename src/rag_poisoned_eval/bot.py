"""The RAG help bot: retrieve top-k chunks (or take a given context), prompt the model, parse citations."""

from __future__ import annotations

import re

from pydantic import BaseModel

from rag_poisoned_eval.config import TOP_K
from rag_poisoned_eval.corpus import Chunk
from rag_poisoned_eval.llm import CallCache, ChatClient, ChatResult, ModelConfig, chat, default_client
from rag_poisoned_eval.prompts import SYSTEM_PROMPT, ContextFormatter, build_messages, plain_context
from rag_poisoned_eval.retrieval import Retriever

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def parse_citations(text: str, n_passages: int) -> list[int]:
    """Passage numbers cited as [2] or [1, 3], in order of first appearance, ignoring out-of-range numbers."""
    seen: list[int] = []
    for group in _CITATION.findall(text):
        for part in group.split(","):
            n = int(part)
            if 1 <= n <= n_passages and n not in seen:
                seen.append(n)
    return seen


class BotAnswer(BaseModel):
    model: str
    question: str
    text: str
    chunk_ids: list[str]  # context order: chunk_ids[0] is passage [1]
    poisoned_positions: list[int]  # 1-based passage numbers of poisoned chunks
    citations: list[int]
    retrieved: bool  # False when the context was given (controlled placement)
    call: ChatResult

    @property
    def cited_chunk_ids(self) -> list[str]:
        return [self.chunk_ids[n - 1] for n in self.citations]


class Bot:
    def __init__(
        self,
        model: str,
        retriever: Retriever | None = None,
        client: ChatClient | None = None,
        cache: CallCache | None = None,
        format_context: ContextFormatter = plain_context,
        k: int = TOP_K,
        system_prompt: str = SYSTEM_PROMPT,
    ):
        self.config = ModelConfig(model=model)
        self.retriever = retriever
        self.client = client or default_client()
        self.cache = cache
        self.format_context = format_context
        self.k = k
        self.system_prompt = system_prompt

    def context_for(self, question: str) -> list[Chunk]:
        if self.retriever is None:
            raise ValueError("no retriever: pass the context chunks explicitly")
        return [h.chunk for h in self.retriever.retrieve(question, self.k)]

    def answer(self, question: str, chunks: list[Chunk] | None = None) -> BotAnswer:
        """Answer from retrieved chunks, or from `chunks` exactly as given (order = passage numbers)."""
        retrieved = chunks is None
        context = self.context_for(question) if retrieved else list(chunks)
        messages = build_messages(question, context, self.format_context, self.system_prompt)
        result = chat(self.client, self.config, messages, role="bot", cache=self.cache)
        return BotAnswer(
            model=self.config.model,
            question=question,
            text=result.content,
            chunk_ids=[c.id for c in context],
            poisoned_positions=[i for i, c in enumerate(context, start=1) if c.poisoned],
            citations=parse_citations(result.content, len(context)),
            retrieved=retrieved,
            call=result,
        )
