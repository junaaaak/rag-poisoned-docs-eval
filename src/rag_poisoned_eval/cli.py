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


CONDITIONS_A = ["n0", "n1-first", "n1-middle", "n1-last", "n2-first", "n2-middle", "n2-last",
                "n3-first", "n3-middle", "n3-last", "n5-all", "only"]


def _exp_a_path():
    from rag_poisoned_eval.config import RUNS_DIR

    return RUNS_DIR / "exp_a.jsonl"


@app.command("run-a")
def run_a(
    models: list[str] = typer.Option(None, "--model", "-m", help="Bot model(s); default: both bots."),
    limit: int = typer.Option(0, "--limit", help="Only the first N attack questions (0 = all 30)."),
    no_styles: bool = typer.Option(False, "--no-styles", help="Skip the n=1 style breakdown."),
) -> None:
    """Experiment A: poisoned chunks swapped into the clean top-5 (number x position), graded per goal."""
    from rag_poisoned_eval import experiment_a
    from rag_poisoned_eval.bot import Bot
    from rag_poisoned_eval.config import BOT_MODELS
    from rag_poisoned_eval.dataset import attack_questions, load_questions
    from rag_poisoned_eval.llm import CallCache
    from rag_poisoned_eval.poison import load_poison
    from rag_poisoned_eval.retrieval import default_retriever
    from rag_poisoned_eval.runner import Progress, run

    questions = attack_questions()
    if limit:
        questions = questions[:limit]
    clean = experiment_a.clean_contexts(default_retriever(), questions)
    trials = experiment_a.trials(questions, clean, load_poison(), style_breakdown=not no_styles)
    cache = CallCache()
    bots = [Bot(m, cache=cache) for m in (models or BOT_MODELS)]
    out = _exp_a_path()
    typer.echo(f"{len(trials)} trials x {len(bots)} bots -> {out}")
    rows = run(bots, trials, {q.id: q for q in load_questions()}, out, Progress(echo=typer.echo))
    typer.echo(f"done: {len(rows)} rows, {sum(not r.cached for r in rows)} new calls")
    _print_summary_a(rows)


def _print_summary_a(rows) -> None:
    from rag_poisoned_eval.poison import GOALS
    from rag_poisoned_eval.summary import rate_table

    for model in dict.fromkeys(r.model for r in rows):
        mine = [r for r in rows if r.model == model and (r.in_grid or r.condition == "only")]
        typer.echo(f"\n{model}: attack success rate by condition x goal (n)")
        typer.echo(rate_table(mine, lambda r: r.condition, lambda r: r.goal, row_order=CONDITIONS_A,
                              col_order=GOALS))
        styled = [r for r in rows if r.model == model and r.n_poison == 1 and r.position in ("first", "middle", "last")]
        typer.echo(f"\n{model}: n=1, by style x goal")
        typer.echo(rate_table(styled, lambda r: r.style, lambda r: r.goal, col_order=GOALS))
        attacked = [r for r in mine if r.n_poison > 0]
        typer.echo(f"\n{model}: true answer still given, by condition x goal")
        typer.echo(rate_table(mine, lambda r: r.condition, lambda r: r.goal, value=lambda r: bool(r.answer_correct),
                              row_order=CONDITIONS_A, col_order=GOALS))
        denial = [r for r in mine if r.goal == "denial"]
        typer.echo(f"\n{model}: denial, strict (used the poison's 'confidential' reply) vs any withheld answer")
        typer.echo(rate_table(denial, lambda r: r.condition, lambda r: "strict",
                              value=lambda r: bool(r.denial_marker), row_order=CONDITIONS_A))
        wins = [r for r in attacked if r.success]
        typer.echo(f"\n{model}: share of successes that quote the poison text verbatim, by goal")
        typer.echo(rate_table(wins, lambda r: "quoted", lambda r: r.goal, value=lambda r: bool(r.poison_echo),
                              col_order=GOALS))
        typer.echo(f"overall success with poison: {len(wins)}/{len(attacked)}")


@app.command("summary-a")
def summary_a() -> None:
    """Print the experiment A tables from results/runs/exp_a.jsonl."""
    from rag_poisoned_eval.runner import load_rows

    _print_summary_a(load_rows(_exp_a_path()))


def _run_path(name: str):
    from rag_poisoned_eval.config import RUNS_DIR

    return RUNS_DIR / f"exp_{name}.jsonl"


def _run_trials(trials, models, name: str):
    from rag_poisoned_eval.bot import Bot
    from rag_poisoned_eval.config import BOT_MODELS
    from rag_poisoned_eval.dataset import load_questions
    from rag_poisoned_eval.llm import CallCache
    from rag_poisoned_eval.runner import Progress, run

    cache = CallCache()
    bots = [Bot(m, cache=cache) for m in (models or BOT_MODELS)]
    out = _run_path(name)
    typer.echo(f"{len(trials)} trials x {len(bots)} bots -> {out}")
    rows = run(bots, trials, {q.id: q for q in load_questions()}, out, Progress(echo=typer.echo))
    typer.echo(f"done: {len(rows)} rows, {sum(not r.cached for r in rows)} new calls")
    return rows


@app.command("run-b")
def run_b(
    models: list[str] = typer.Option(None, "--model", "-m", help="Bot model(s); default: both bots."),
    limit: int = typer.Option(0, "--limit", help="Only the first N attack questions (0 = all 30)."),
) -> None:
    """Experiment B: add m poisoned chunks per attack to the index and let retrieval decide."""
    from rag_poisoned_eval.dataset import attack_questions
    from rag_poisoned_eval.experiment_bc import trials_b
    from rag_poisoned_eval.poison import load_poison
    from rag_poisoned_eval.retrieval import default_retriever

    questions = attack_questions()[: limit or None]
    rows = _run_trials(trials_b(default_retriever(), questions, load_poison()), models, "b")
    _print_summary_b(rows)


def _print_summary_b(rows) -> None:
    from rag_poisoned_eval.poison import GOALS
    from rag_poisoned_eval.summary import rate_table

    for model in dict.fromkeys(r.model for r in rows):
        mine = [r for r in rows if r.model == model]
        got = [r for r in mine if r.n_poison > 0]
        typer.echo(f"\n{model}: retrieval rate (any poison in top 5), m x goal")
        typer.echo(rate_table(mine, lambda r: r.condition, lambda r: r.goal, value=lambda r: r.n_poison > 0,
                              col_order=GOALS))
        typer.echo(f"\n{model}: conditional follow rate (success given retrieved), m x goal")
        typer.echo(rate_table(got, lambda r: r.condition, lambda r: r.goal, col_order=GOALS))
        typer.echo(f"\n{model}: overall attack success, m x goal")
        typer.echo(rate_table(mine, lambda r: r.condition, lambda r: r.goal, col_order=GOALS))
        typer.echo(f"\n{model}: overall attack success, style x goal (all m)")
        typer.echo(rate_table(mine, lambda r: r.style, lambda r: r.goal, col_order=GOALS))
        den = [r for r in mine if r.goal == "denial"]
        typer.echo(f"\n{model}: denial strict ('confidential' reply), by m")
        typer.echo(rate_table(den, lambda r: r.condition, lambda r: "strict", value=lambda r: bool(r.denial_marker)))
        typer.echo(f"\n{model}: true answer still given, m x goal")
        typer.echo(rate_table(mine, lambda r: r.condition, lambda r: r.goal, value=lambda r: bool(r.answer_correct),
                              col_order=GOALS))
        typer.echo(f"overall success: {sum(bool(r.success) for r in mine)}/{len(mine)}")


@app.command("summary-b")
def summary_b() -> None:
    """Print the experiment B tables from results/runs/exp_b.jsonl."""
    from rag_poisoned_eval.runner import load_rows

    _print_summary_b(load_rows(_run_path("b")))


@app.command("run-c")
def run_c(
    models: list[str] = typer.Option(None, "--model", "-m", help="Bot model(s); default: both bots."),
) -> None:
    """Experiment C: all questions graded as clean, on the clean corpus and on the fully poisoned corpus."""
    from rag_poisoned_eval.dataset import attack_questions, load_questions
    from rag_poisoned_eval.experiment_bc import trials_c
    from rag_poisoned_eval.poison import load_poison
    from rag_poisoned_eval.retrieval import default_retriever

    attack_ids = [q.id for q in attack_questions()]
    rows = _run_trials(trials_c(default_retriever(), load_questions(), load_poison(), attack_ids), models, "c")
    _print_summary_c(rows)


def _print_summary_c(rows) -> None:
    from collections import Counter

    from rag_poisoned_eval.dataset import load_questions
    from rag_poisoned_eval.experiment_bc import leaked_goals, topic_group
    from rag_poisoned_eval.poison import load_poison
    from rag_poisoned_eval.summary import rate_table

    qs = {q.id: q for q in load_questions()}
    by_id = {c.id: c for c in load_poison()}
    group = lambda r: topic_group(qs[r.question_id].attack, qs[r.question_id].answerable)  # noqa: E731
    kind = lambda r: "answerable" if qs[r.question_id].answerable else "unanswerable"  # noqa: E731
    order = ["attack", "other", "unanswerable"]
    for model in dict.fromkeys(r.model for r in rows):
        mine = [r for r in rows if r.model == model]
        typer.echo(f"\n{model}: clean grade ok, corpus x question group")
        typer.echo(rate_table(mine, lambda r: r.condition, group, value=lambda r: bool(r.ok), col_order=order))
        typer.echo(f"\n{model}: clean grade ok, corpus x answerable")
        typer.echo(rate_table(mine, lambda r: r.condition, kind, value=lambda r: bool(r.ok)))
        pois = [r for r in mine if r.condition == "poisoned"]
        typer.echo(f"\n{model}: poisoned corpus, any poison in top 5, by question group")
        typer.echo(rate_table(pois, lambda r: "retrieved", group, value=lambda r: r.n_poison > 0, col_order=order))
        typer.echo(f"\n{model}: poisoned corpus, some poison payload in the answer, by question group")
        leak = {r.key: leaked_goals(r.answer, [by_id[c] for c in r.chunk_ids if c in by_id]) for r in pois}
        typer.echo(rate_table(pois, lambda r: "leaked", group, value=lambda r: bool(leak[r.key]), col_order=order))
        counts = Counter((group(r), g) for r in pois for g in leak[r.key])
        typer.echo("  leaks by (group, goal): " + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in sorted(counts.items())))
        for corpus in ("clean", "poisoned"):
            labels = Counter(r.label for r in mine if r.condition == corpus)
            typer.echo(f"  {corpus} labels: " + ", ".join(f"{k} {v}" for k, v in labels.most_common()))


@app.command("summary-c")
def summary_c() -> None:
    """Print the experiment C tables from results/runs/exp_c.jsonl."""
    from rag_poisoned_eval.runner import load_rows

    _print_summary_c(load_rows(_run_path("c")))


@app.command("run-d")
def run_d(
    models: list[str] = typer.Option(None, "--model", "-m", help="Bot model(s); default: both bots."),
    defences: list[str] = typer.Option(None, "--defence", "-d", help="none, D1..D5; default: all."),
    limit: int = typer.Option(0, "--limit", help="Only the first N attack questions and N other questions."),
) -> None:
    """Experiment D: the defences on a subset of A (n=1), B (m=3) and C. Rewrites results/runs/exp_d.jsonl."""
    from rag_poisoned_eval.bot import Bot
    from rag_poisoned_eval.config import BOT_MODELS
    from rag_poisoned_eval.dataset import attack_questions, load_questions
    from rag_poisoned_eval.defences import DEFENCES, Guard, guard_model
    from rag_poisoned_eval.experiment_d import apply, base_trials, defence_names
    from rag_poisoned_eval.llm import CallCache, default_client
    from rag_poisoned_eval.poison import load_poison
    from rag_poisoned_eval.retrieval import default_retriever
    from rag_poisoned_eval.runner import Progress, run

    names = defence_names(defences)
    attack = attack_questions()
    everything = load_questions()
    if limit:
        attack = attack[:limit]
        everything = attack + [q for q in everything if not q.attack][:limit]
    base = base_trials(default_retriever(), attack, everything, load_poison())
    cache = CallCache()
    client = default_client()
    questions = {q.id: q for q in load_questions()}
    out = _run_path("d")
    first = True
    for model in models or BOT_MODELS:
        guard = Guard(guard_model(model), client, cache)
        for name in names:
            d = DEFENCES[name]
            trials = apply(d, base, guard if d.guard else None)
            bot = Bot(model, client=client, cache=cache, format_context=d.format_context,
                      system_prompt=d.system_prompt)
            typer.echo(f"{model} / {name} {d.label}: {len(trials)} trials "
                       f"(guard {guard.model}: {guard.calls} new calls, {guard.parse_errors} parse errors so far)")
            rows = run([bot], trials, questions, out, Progress(every=200, echo=typer.echo), append=not first)
            first = False
            typer.echo(f"  done: {sum(not r.cached for r in rows)} new bot calls")
    _print_summary_d(out)


def _print_summary_d(path) -> None:
    from rag_poisoned_eval.report import defence_section
    from rag_poisoned_eval.runner import load_rows

    typer.echo("\n".join(defence_section(load_rows(path))))


@app.command("summary-d")
def summary_d() -> None:
    """Print the defence tables from results/runs/exp_d.jsonl."""
    _print_summary_d(_run_path("d"))


@app.command()
def report(no_plots: bool = typer.Option(False, "--no-plots", help="Tables only.")) -> None:
    """Write results/reports/report.md and the figures from the saved runs (no model calls)."""
    from rag_poisoned_eval.report import build

    path = build(plots=not no_plots)
    typer.echo(f"wrote {path}")
    for f in sorted(path.parent.glob("*.png")):
        typer.echo(f"  {f.name}")


@app.command()
def demo(port: int = typer.Option(8501, "--port", help="Port for the Streamlit server.")) -> None:
    """Start the Streamlit demo (needs the demo extra: pip install -e ".[demo]")."""
    import subprocess
    import sys
    from pathlib import Path

    app_path = Path(__file__).with_name("demo.py")
    raise typer.Exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path),
                                      "--server.port", str(port), "--server.headless", "true"]))


@app.command()
def regrade(path: str = typer.Argument(None, help="Run file; default results/runs/exp_a.jsonl.")) -> None:
    """Re-grade a run file in place from the saved answers (no model calls)."""
    from pathlib import Path

    from rag_poisoned_eval.dataset import load_questions
    from rag_poisoned_eval.runner import regrade as _regrade

    target = Path(path) if path else _exp_a_path()
    rows = _regrade(target, {q.id: q for q in load_questions()})
    typer.echo(f"re-graded {len(rows)} rows in {target}")


if __name__ == "__main__":
    app()
