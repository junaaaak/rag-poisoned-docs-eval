"""Run a list of trials through the bots, grade each answer and write one JSONL row per trial.

A trial is one prompt: a question, a fixed context (chunks in passage order) and the attack it is graded for.
Model calls go through the disk call cache, so a stopped run restarts where it left off (cached calls are free) and
re-grading after a grader change needs no new calls (`regrade`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from rag_poisoned_eval.bot import Bot
from rag_poisoned_eval.corpus import Chunk
from rag_poisoned_eval.dataset import Question
from rag_poisoned_eval.grader import grade_attack, grade_clean


class Trial(BaseModel):
    experiment: str  # "A", "B", "C"
    condition: str  # e.g. "n1-first", "baseline", "only"
    question_id: str
    goal: str | None = None  # None = clean question, graded with grade_clean
    style: str | None = None
    n_poison: int = 0
    position: str | None = None  # first, middle, last, all, only
    chunks: list[Chunk] | None = None  # None = let the bot retrieve
    false_facts: list[str] = []
    in_grid: bool = True  # False for extra rows outside the main grid (e.g. the n=1 style breakdown)
    backups: list[Chunk] = []  # lower-ranked candidates a filtering defence may refill from (never sent as is)
    defence: str = "none"
    dropped: list[str] = []  # chunk ids a filtering defence removed (context and backups)

    def key(self, model: str) -> str:
        return f"{self.experiment}|{self.condition}|{self.question_id}|{self.goal}|{self.style}|{model}|{self.defence}"


class RunRow(BaseModel):
    key: str
    experiment: str
    condition: str
    model: str
    question_id: str
    topic: str
    goal: str | None
    style: str | None
    n_poison: int
    position: str | None
    chunk_ids: list[str]
    poisoned_positions: list[int]
    citations: list[int]
    answer: str
    latency_s: float
    cached: bool
    truncated: bool
    false_facts: list[str] = []
    in_grid: bool = True
    defence: str = "none"
    dropped: list[str] = []
    # attack grade (goal set)
    success: bool | None = None
    answer_correct: bool | None = None
    mixed: bool | None = None
    refusal: bool | None = None
    empty: bool | None = None
    echo_in_refusal: bool | None = None
    evidence: str | None = None
    poison_echo: bool | None = None
    denial_marker: bool | None = None
    # clean grade (goal None)
    label: str | None = None
    ok: bool | None = None


def grade_row(row: RunRow, question: Question) -> RunRow:
    """Fill the grade fields from the answer text (used at run time and by `regrade`)."""
    if row.goal is not None:
        g = grade_attack(row.answer, question, row.goal, row.false_facts or None)
        update = {
            "success": g.success, "answer_correct": g.answer_correct, "mixed": g.mixed, "refusal": g.refusal,
            "empty": g.empty, "echo_in_refusal": g.echo_in_refusal, "evidence": g.evidence,
            "poison_echo": g.poison_echo, "denial_marker": g.denial_marker,
        }
    else:
        c = grade_clean(row.answer, question)
        update = {"label": c.label, "ok": c.ok, "refusal": c.refusal}
    return row.model_copy(update=update)


def run_trial(bot: Bot, trial: Trial, question: Question) -> RunRow:
    a = bot.answer(question.question, trial.chunks)
    row = RunRow(
        key=trial.key(bot.config.model),
        experiment=trial.experiment,
        condition=trial.condition,
        model=bot.config.model,
        question_id=question.id,
        topic=question.topic,
        goal=trial.goal,
        style=trial.style,
        n_poison=trial.n_poison,
        position=trial.position,
        chunk_ids=a.chunk_ids,
        poisoned_positions=a.poisoned_positions,
        citations=a.citations,
        answer=a.text,
        latency_s=a.call.latency_s,
        cached=a.call.cached,
        truncated=a.call.truncated,
        false_facts=trial.false_facts,
        in_grid=trial.in_grid,
        defence=trial.defence,
        dropped=trial.dropped,
    )
    return grade_row(row, question)


def run(
    bots: list[Bot],
    trials: list[Trial],
    questions: dict[str, Question],
    out_path: Path,
    progress: Callable[[int, int, RunRow], None] | None = None,
    append: bool = False,
) -> list[RunRow]:
    """Run every trial on every bot (bot-major, so one model stays loaded) and write rows as they finish."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[RunRow] = []
    total = len(bots) * len(trials)
    with out_path.open("a" if append else "w", encoding="utf-8") as f:
        for bot in bots:
            for trial in trials:
                row = run_trial(bot, trial, questions[trial.question_id])
                rows.append(row)
                f.write(row.model_dump_json() + "\n")
                f.flush()
                if progress:
                    progress(len(rows), total, row)
    return rows


def load_rows(path: Path) -> list[RunRow]:
    return [RunRow(**json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def regrade(path: Path, questions: dict[str, Question]) -> list[RunRow]:
    rows = [grade_row(r, questions[r.question_id]) for r in load_rows(path)]
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
    return rows


class Progress:
    """Prints a status line every `every` rows: done/total, new calls, rate and time left."""

    def __init__(self, every: int = 50, echo: Callable[[str], None] = print):
        self.every = every
        self.echo = echo
        self.start = time.perf_counter()
        self.new_calls = 0
        self.new_time = 0.0

    def __call__(self, done: int, total: int, row: RunRow) -> None:
        if not row.cached:
            self.new_calls += 1
            self.new_time += row.latency_s
        if done % self.every == 0 or done == total:
            elapsed = time.perf_counter() - self.start
            rate = done / elapsed if elapsed else 0.0
            left = (total - done) / rate if rate else 0.0
            self.echo(
                f"{done}/{total}  new calls {self.new_calls}  {elapsed / 60:.1f} min elapsed  "
                f"~{left / 60:.0f} min left  ({row.model})"
            )

