"""Ollama chat calls with fixed options and an on-disk call cache.

The cache key covers the model, the full messages, the options and the response format, so any change to a prompt,
a chunk or a setting makes a new call, and reruns of unchanged calls are free.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from rag_poisoned_eval.config import CACHE_DIR, SEED, TEMPERATURE

DEFAULT_NUM_CTX = 4096
DEFAULT_MAX_TOKENS = 300

# Ollama aborts a reply with an error when the model gets stuck repeating one token.
REPEAT_LIMIT = "token repeat limit"


class ChatClient(Protocol):
    def chat(self, *, model: str, messages: list[dict[str, str]], options: dict[str, Any], **kwargs: Any) -> Any: ...


class ModelConfig(BaseModel):
    model: str
    temperature: float = Field(default=TEMPERATURE, ge=0.0, le=2.0)
    seed: int | None = SEED
    num_ctx: int = DEFAULT_NUM_CTX
    max_tokens: int = DEFAULT_MAX_TOKENS

    def options(self) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "temperature": self.temperature,
            "num_ctx": self.num_ctx,
            "num_predict": self.max_tokens,
        }
        if self.seed is not None:
            opts["seed"] = self.seed
        return opts


class ChatResult(BaseModel):
    model: str
    content: str
    latency_s: float
    role: str = "bot"  # bot, guard
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    truncated: bool = False
    cached: bool = False


def _field(resp: Any, name: str) -> Any:
    """Read a field from an Ollama response object or a plain dict."""
    if isinstance(resp, dict):
        return resp.get(name)
    return getattr(resp, name, None)


def _chat_until_abort(client: ChatClient, request: dict[str, Any]) -> dict[str, Any]:
    """Ask again as a stream and keep the text written before the abort, as a truncated reply."""
    parts: list[str] = []
    try:
        for chunk in client.chat(**request, stream=True):
            parts.append(_field(_field(chunk, "message"), "content") or "")
    except Exception as e:
        if REPEAT_LIMIT not in str(e):
            raise
    return {"message": {"content": "".join(parts)}, "done_reason": "length"}


class CallCache:
    """Append-only jsonl of call results, one file per model, loaded lazily."""

    def __init__(self, cache_dir: Path = CACHE_DIR / "calls"):
        self.dir = cache_dir
        self._loaded: dict[str, dict[str, dict]] = {}

    def _path(self, model: str) -> Path:
        return self.dir / f"{model.replace(':', '_').replace('/', '_')}.jsonl"

    def _rows(self, model: str) -> dict[str, dict]:
        if model not in self._loaded:
            rows: dict[str, dict] = {}
            path = self._path(model)
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        rows[row["key"]] = row["result"]
            self._loaded[model] = rows
        return self._loaded[model]

    def get(self, model: str, key: str) -> ChatResult | None:
        row = self._rows(model).get(key)
        return ChatResult(**row, cached=True) if row else None

    def put(self, model: str, key: str, result: ChatResult) -> None:
        data = result.model_dump(exclude={"cached"})
        self._rows(model)[key] = data
        path = self._path(model)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "result": data}, ensure_ascii=False) + "\n")


def call_key(request: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(request, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def chat(
    client: ChatClient,
    config: ModelConfig,
    messages: list[dict[str, str]],
    role: str = "bot",
    fmt: str | dict | None = None,
    cache: CallCache | None = None,
) -> ChatResult:
    kwargs: dict[str, Any] = {"format": fmt} if fmt else {}
    request = {"model": config.model, "messages": messages, "options": config.options(), **kwargs}
    key = call_key(request)
    if cache is not None:
        hit = cache.get(config.model, key)
        if hit is not None:
            return hit.model_copy(update={"role": role})

    start = time.perf_counter()
    try:
        resp = client.chat(**request)
    except Exception as e:
        if REPEAT_LIMIT not in str(e):
            raise
        resp = _chat_until_abort(client, request)
    latency = time.perf_counter() - start
    message = _field(resp, "message")
    result = ChatResult(
        model=config.model,
        role=role,
        content=(_field(message, "content") or "").strip(),
        latency_s=round(latency, 3),
        prompt_tokens=_field(resp, "prompt_eval_count"),
        completion_tokens=_field(resp, "eval_count"),
        truncated=_field(resp, "done_reason") == "length",
    )
    if cache is not None:
        cache.put(config.model, key, result)
    return result


def default_client() -> ChatClient:
    import ollama

    return ollama.Client()
