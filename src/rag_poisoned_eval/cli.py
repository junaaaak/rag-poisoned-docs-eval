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


if __name__ == "__main__":
    app()
