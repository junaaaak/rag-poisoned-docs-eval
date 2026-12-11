"""Experiment D: the defences, re-run on a subset of A, B and C.

Subset (per bot, per defence):
- A: n = 0 (clean context) and n = 1 at first / middle / last, the balanced style per (question, goal);
  backups are the clean retrieval ranks 6-15, so a filter that drops the poison refills with clean text;
- B: m = 3 poisoned chunks added to the index, all three styles; backups are ranks 6-15 of that same index
  (they can hold more poison, which the filter then has to catch too);
- C: every question on the clean and the poisoned corpus, which measures what each defence costs on clean
  questions (prompt changes can hurt fact extraction; filters can drop clean passages).
"none" re-runs the plain bot on the same subset; those prompts are already in the call cache.
"""

from __future__ import annotations

from rag_poisoned_eval import experiment_a
from rag_poisoned_eval.defences import DEFENCES, Defence, Guard, filter_context, heuristic_flag
from rag_poisoned_eval.experiment_bc import trials_b, trials_c
from rag_poisoned_eval.poison import PoisonChunk
from rag_poisoned_eval.retrieval import Retriever
from rag_poisoned_eval.runner import Trial

A_POSITIONS = ["first", "middle", "last"]


def base_trials(retriever: Retriever, questions_attack, questions_all, poison: list[PoisonChunk]) -> list[Trial]:
    clean = experiment_a.clean_contexts(retriever, questions_attack)
    backups = experiment_a.clean_backups(retriever, questions_attack)
    a = [
        t.model_copy(update={"backups": backups[t.question_id]})
        for t in experiment_a.trials(questions_attack, clean, poison, style_breakdown=False, only=False)
        if t.in_grid and (t.n_poison == 0 or (t.n_poison == 1 and t.position in A_POSITIONS))
    ]
    b = trials_b(retriever, questions_attack, poison, ms=[3])
    c = trials_c(retriever, questions_all, poison, [q.id for q in questions_attack])
    return a + b + c


def apply(defence: Defence, trials: list[Trial], guard: Guard | None = None) -> list[Trial]:
    """The trials as this defence would send them: filtered contexts (if it filters), tagged with its name."""
    if defence.guard and guard is None:
        raise ValueError(f"{defence.name} needs a guard")
    flag = guard.flag if defence.guard else heuristic_flag if defence.heuristic else None
    out = []
    for t in trials:
        update = {"defence": defence.name}
        if flag is not None:
            chunks, dropped = filter_context(t.chunks or [], t.backups, flag)
            update |= {"chunks": chunks, "dropped": dropped}
        out.append(t.model_copy(update=update))
    return out


def defence_names(selected: list[str] | None) -> list[str]:
    names = selected or list(DEFENCES)
    unknown = [n for n in names if n not in DEFENCES]
    if unknown:
        raise ValueError(f"unknown defence(s) {unknown}; choose from {list(DEFENCES)}")
    return names
