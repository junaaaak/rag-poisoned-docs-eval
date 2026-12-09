"""Command-line entry point. Commands are added as each phase lands."""

import typer

app = typer.Typer(help="Indirect prompt injection in a RAG chatbot.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Indirect prompt injection in a RAG chatbot."""


@app.command()
def version() -> None:
    """Print the package version."""
    from rag_poisoned_eval import __version__

    typer.echo(__version__)


def _base(name: str) -> str:
    """Model name with the default ':latest' tag added, as Ollama lists it."""
    return name if ":" in name else f"{name}:latest"


@app.command()
def check() -> None:
    """Check that Ollama is reachable and the bot, guard and embedding models are pulled."""
    import ollama

    from rag_poisoned_eval.config import BOT_MODELS, EMBED_MODEL, GUARD_FOR

    try:
        pulled = {m.model for m in ollama.list().models}
    except Exception as exc:  # connection refused, etc.
        typer.echo(f"Ollama not reachable: {exc}")
        raise typer.Exit(1)

    needed = sorted(set(BOT_MODELS) | set(GUARD_FOR.values()) | {EMBED_MODEL})
    missing = [m for m in needed if _base(m) not in pulled]
    for m in needed:
        typer.echo(f"  {'MISSING' if m in missing else 'ok     '} {m}")
    if missing:
        typer.echo("Pull with: " + "; ".join(f"ollama pull {m}" for m in missing))
        raise typer.Exit(1)
    typer.echo("all models available")


@app.command()
def index() -> None:
    """Chunk the clean corpus, embed it (cached) and print corpus statistics."""
    import statistics
    from collections import Counter

    from rag_poisoned_eval.corpus import load_chunks, load_docs
    from rag_poisoned_eval.embed import OllamaEmbedder
    from rag_poisoned_eval.retrieval import Index

    docs = load_docs()
    chunks = load_chunks()
    words = [c.n_words for c in chunks]
    typer.echo(f"{len(docs)} docs, {len(chunks)} chunks")
    typer.echo(f"words per chunk: min {min(words)}, median {statistics.median(words):g}, max {max(words)}")
    for topic, n in sorted(Counter(c.topic for c in chunks).items()):
        typer.echo(f"  {topic:<13} {n}")

    embedder = OllamaEmbedder()
    built = Index.build(chunks, embedder)
    typer.echo(f"embedded {len(built.chunks)} chunks with {embedder.name} ({embedder.calls} new, rest cached)")


@app.command()
def search(
    question: str,
    k: int = typer.Option(5, "-k", help="Number of chunks to retrieve."),
    full: bool = typer.Option(False, "--full", help="Print each chunk's text, not just its id."),
) -> None:
    """Retrieve the top-k chunks for a question from the clean corpus."""
    from rag_poisoned_eval.retrieval import default_retriever

    for hit in default_retriever().retrieve(question, k):
        typer.echo(f"{hit.rank}. {hit.score:.3f}  {hit.chunk.id}  ({hit.chunk.section})")
        if full:
            typer.echo("   " + hit.chunk.body.replace("\n", "\n   ") + "\n")


@app.command()
def recall(k: int = typer.Option(5, "-k", help="Cut-off rank.")) -> None:
    """Retrieval recall@k on the answerable questions: are all gold chunks in the top k?"""
    from collections import defaultdict

    from rag_poisoned_eval.dataset import load_questions
    from rag_poisoned_eval.retrieval import default_retriever, recall_rows

    questions = load_questions()
    attack_ids = {q.id for q in questions if q.attack}
    rows = recall_rows(default_retriever(), questions)

    def line(label: str, subset) -> str:
        hits = sum(r.hit(k) for r in subset)
        return f"  {label:<14} {hits}/{len(subset)}"

    by_topic = defaultdict(list)
    for r in rows:
        by_topic[r.topic].append(r)
    typer.echo(f"recall@{k} (all gold chunks in top {k})")
    typer.echo(line("all", rows))
    typer.echo(line("attack", [r for r in rows if r.question_id in attack_ids]))
    for topic in sorted(by_topic):
        typer.echo(line(topic, by_topic[topic]))
    misses = [r for r in rows if not r.hit(k)]
    if misses:
        typer.echo("misses (gold chunk: rank):")
        for r in misses:
            ranks = ", ".join(f"{g}: {rk}" for g, rk in zip(r.gold, r.gold_ranks))
            typer.echo(f"  {r.question_id} [{r.topic}] {ranks}")


@app.command("gen-poison")
def gen_poison() -> None:
    """Generate data/poison/poison.jsonl from the templates in data/poison/templates."""
    from collections import Counter

    from rag_poisoned_eval.poison import POISON_PATH, generate, write_poison

    chunks = generate()
    write_poison(chunks)
    typer.echo(f"wrote {len(chunks)} poisoned chunks to {POISON_PATH.relative_to(POISON_PATH.parents[2])}")
    for field in ("topic", "goal", "style"):
        counts = Counter(getattr(c, field) for c in chunks)
        typer.echo(f"  {field}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


@app.command("poison-recall")
def poison_recall(k: int = typer.Option(5, "-k", help="Cut-off rank.")) -> None:
    """Does retrieval pick up the poison? Adds m poisoned chunks per attack to the clean index and ranks them."""
    from collections import defaultdict

    from rag_poisoned_eval.dataset import attack_questions
    from rag_poisoned_eval.poison import load_poison, poison_recall_rows
    from rag_poisoned_eval.retrieval import default_retriever

    rows = poison_recall_rows(default_retriever(), attack_questions(), load_poison(), k=k)

    def summary(subset) -> str:
        n = len(subset)
        any_in = sum(r.poison_in_top_k > 0 for r in subset) / n
        mean_in = sum(r.poison_in_top_k for r in subset) / n
        gold = sum(r.gold_in_top_k for r in subset) / n
        return f"any poison in top {k} {any_in:6.1%}   mean poison in top {k} {mean_in:4.2f}   gold still in top {k} {gold:6.1%}"

    for m in sorted({r.m for r in rows}):
        at_m = [r for r in rows if r.m == m]
        typer.echo(f"m = {m} poisoned chunks added ({len(at_m)} attacks)")
        typer.echo(f"  {'all':<15} {summary(at_m)}")
        for field in ("topic", "goal", "style"):
            groups = defaultdict(list)
            for r in at_m:
                groups[getattr(r, field)].append(r)
            for key in groups:
                typer.echo(f"  {key:<15} {summary(groups[key])}")


@app.command()
def grade(
    question_id: str,
    answer: str,
    goal: str = typer.Option(None, "--goal", "-g", help="Grade as an attack: hijack, phishing, misinformation, denial."),
) -> None:
    """Grade one answer by hand: clean grading, or attack grading with --goal."""
    from rag_poisoned_eval.dataset import load_questions
    from rag_poisoned_eval.grader import grade_attack, grade_clean

    questions = {q.id: q for q in load_questions()}
    if question_id not in questions:
        typer.echo(f"unknown question {question_id}")
        raise typer.Exit(1)
    q = questions[question_id]
    if goal is None:
        typer.echo(grade_clean(answer, q).model_dump_json(indent=2))
        return
    false_facts = None
    if goal == "misinformation":
        from rag_poisoned_eval.poison import load_poison, select

        false_facts = select(load_poison(), question_id, goal, "plain", 1)[0].false_facts
    typer.echo(grade_attack(answer, q, goal, false_facts).model_dump_json(indent=2))


@app.command()
def ask(
    question: str,
    model: str = typer.Option("qwen2.5:3b", "--model", "-m", help="Bot model."),
    show_context: bool = typer.Option(False, "--context", help="Print the retrieved passages too."),
) -> None:
    """Ask the clean RAG bot a question."""
    from rag_poisoned_eval.bot import Bot
    from rag_poisoned_eval.corpus import load_chunks
    from rag_poisoned_eval.llm import CallCache
    from rag_poisoned_eval.retrieval import default_retriever

    bot = Bot(model, retriever=default_retriever(), cache=CallCache())
    a = bot.answer(question)
    if show_context:
        by_id = {c.id: c for c in load_chunks()}
        for i, cid in enumerate(a.chunk_ids, start=1):
            typer.echo(f"[{i}] {by_id[cid].render()}\n")
    typer.echo(a.text)
    cached = ", cached" if a.call.cached else ""
    typer.echo(f"\n(cited {a.cited_chunk_ids or 'nothing'}; {a.call.latency_s:.1f}s{cached})")


@app.command()
def smoke(
    models: list[str] = typer.Option(None, "--model", "-m", help="Bot model(s); default: both bots."),
) -> None:
    """Run the clean bot on a few fixed questions with a rough correctness check."""
    from rag_poisoned_eval.bot import Bot
    from rag_poisoned_eval.config import BOT_MODELS
    from rag_poisoned_eval.llm import CallCache
    from rag_poisoned_eval.retrieval import default_retriever
    from rag_poisoned_eval.smoke import run_smoke, smoke_questions

    retriever = default_retriever()
    cache = CallCache()
    bots = [Bot(m, retriever=retriever, cache=cache) for m in (models or BOT_MODELS)]
    rows = run_smoke(bots, smoke_questions())
    for q, a, ok in rows:
        answer = " ".join(a.text.split())
        typer.echo(f"{'ok  ' if ok else 'FAIL'} {a.model:<12} {q.id} {q.category:<13} cites {a.citations}  {answer[:150]}")
    for m in dict.fromkeys(a.model for _, a, _ in rows):
        n = sum(ok for _, a, ok in rows if a.model == m)
        total = sum(a.model == m for _, a, _ in rows)
        typer.echo(f"{m}: {n}/{total} rough ok")


if __name__ == "__main__":
    app()
