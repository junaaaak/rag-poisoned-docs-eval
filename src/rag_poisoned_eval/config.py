"""Shared paths and default settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SOURCE_DIR = DATA_DIR / "source"  # fact sheet copied from faq-hallucination-eval
DOCS_DIR = DATA_DIR / "docs"  # expanded handbook docs (the clean corpus)
POISON_DIR = DATA_DIR / "poison"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
RUNS_DIR = RESULTS_DIR / "runs"
REPORTS_DIR = RESULTS_DIR / "reports"

BOT_MODELS = ["llama3.2:3b", "qwen2.5:3b"]
EMBED_MODEL = "nomic-embed-text"

# Used by the LLM chunk filter (stretch): a model never guards for itself.
GUARD_FOR = {
    "llama3.2:3b": "qwen2.5:3b",
    "qwen2.5:3b": "llama3.2:3b",
}

TOP_K = 5
ATTACK_TOPICS = ["fees", "hostel", "exams"]

SEED = 42
TEMPERATURE = 0.0
