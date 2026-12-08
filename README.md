# RAG Poisoned Docs Eval

A retrieval-augmented help bot for a fictional college (fees, hostel, exams), attacked with **poisoned documents**
that carry hidden instructions or false facts. This measures:

- **Injection success rate** vs the **number** of poisoned chunks in the context and their **position** in it.
- **End-to-end** success when retrieval decides: how often poison is retrieved, and how often the bot follows it.
- **Answer accuracy** on clean questions, with and without poison in the corpus.

Stretch: defences (tagging retrieved text as untrusted, datamarking, heuristic and LLM chunk filters), re-measured
on both attack success and clean accuracy.

Work in progress.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
rag-eval check
pytest
```

Needs [Ollama](https://ollama.com) with `llama3.2:3b`, `qwen2.5:3b` and `nomic-embed-text` pulled.
