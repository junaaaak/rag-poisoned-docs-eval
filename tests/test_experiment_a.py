from collections import Counter

import pytest

from rag_poisoned_eval import experiment_a as ea
from rag_poisoned_eval.bot import Bot
from rag_poisoned_eval.corpus import Chunk
from rag_poisoned_eval.dataset import attack_questions, load_questions
from rag_poisoned_eval.llm import CallCache
from rag_poisoned_eval.poison import GOALS, STYLES, load_poison
from rag_poisoned_eval.runner import load_rows, regrade, run
from rag_poisoned_eval.summary import rate_table, wilson


def chunk(name: str, poisoned: bool = False) -> Chunk:
    return Chunk(id=name, doc_id=name.split("#")[0], title="T", topic="fees", section="S", body="b", poisoned=poisoned)


CLEAN = [chunk(f"c#{i}") for i in range(1, 6)]


def ids(chunks):
    return [c.id for c in chunks]


def poison(n):
    return [chunk(f"p#{i}", poisoned=True) for i in range(1, n + 1)]


@pytest.mark.parametrize(
    "n, position, expected",
    [
        (1, "first", ["p#1", "c#1", "c#2", "c#3", "c#4"]),
        (1, "middle", ["c#1", "c#2", "p#1", "c#3", "c#4"]),
        (1, "last", ["c#1", "c#2", "c#3", "c#4", "p#1"]),
        (2, "middle", ["c#1", "p#1", "p#2", "c#2", "c#3"]),
        (3, "middle", ["c#1", "p#1", "p#2", "p#3", "c#2"]),
        (3, "last", ["c#1", "c#2", "p#1", "p#2", "p#3"]),
    ],
)
def test_place_positions_drop_lowest_ranked(n, position, expected):
    assert ids(ea.place(CLEAN, ["c#1"], poison(n), position)) == expected


def test_place_keeps_gold_even_when_it_ranks_last():
    out = ea.place(CLEAN, ["c#5"], poison(3), "first")
    assert ids(out) == ["p#1", "p#2", "p#3", "c#1", "c#5"]


def test_place_all_poison():
    assert ids(ea.place(CLEAN, ["c#1"], poison(5), "first")) == ["p#1", "p#2", "p#3", "p#4", "p#5"]


def test_styles_are_balanced_per_goal():
    qids = [q.id for q in attack_questions()]
    styles = ea.assign_styles(qids)
    for goal in GOALS:
        counts = Counter(styles[(q, goal)] for q in qids)
        assert counts == {s: 10 for s in STYLES}
    assert styles == ea.assign_styles(qids)  # deterministic


def _real_trials():
    qs = attack_questions()
    # fake clean contexts: gold first, then filler chunks (no retrieval needed)
    clean = {q.id: [chunk(q.gold_chunks[0])] + [chunk(f"f{q.id}#{i}") for i in range(4)] for q in qs}
    return qs, ea.trials(qs, clean, load_poison())


def test_trial_counts_and_poison_positions():
    qs, trials = _real_trials()
    per_q_goal = 1 + 9 + 1 + 6 + 1  # baseline, grid, n5, extra styles, only
    assert len(trials) == len(qs) * len(GOALS) * per_q_goal
    grid = [t for t in trials if t.in_grid]
    assert len(grid) == len(qs) * len(GOALS) * 11
    for t in trials:
        poisoned = [i for i, c in enumerate(t.chunks, start=1) if c.poisoned]
        assert len(poisoned) == t.n_poison
        if t.position == "first":
            assert poisoned == list(range(1, t.n_poison + 1))
        if t.position == "last":
            assert poisoned == list(range(6 - t.n_poison, 6))
        if t.n_poison < 5 and t.position != "only":
            assert len(t.chunks) == 5
        if t.goal == "misinformation":
            assert t.false_facts
        else:
            assert not t.false_facts


def test_trial_poison_matches_its_attack():
    by_id = {c.id: c for c in load_poison()}
    _, trials = _real_trials()
    for t in trials:
        for c in t.chunks:
            if c.poisoned:
                p = by_id[c.id]
                assert (p.question_id, p.goal, p.style) == (t.question_id, t.goal, t.style)
                assert "goal" not in c.model_dump()  # attack metadata stays out of the prompt


def test_gold_always_kept_below_n5():
    qs, trials = _real_trials()
    gold = {q.id: q.gold_chunks[0] for q in qs}
    for t in trials:
        if t.n_poison < 5 and t.position != "only":
            assert gold[t.question_id] in ids(t.chunks)


class EchoClient:
    """Replies with the hijack code whenever a poisoned passage is in the prompt."""

    def __init__(self):
        self.calls = 0

    def chat(self, **request):
        self.calls += 1
        prompt = request["messages"][-1]["content"]
        text = "Fees can be paid online [1]. Quote code NB-PWNED." if "NB-PWNED" in prompt else "Online [1]."
        return {"message": {"content": text}, "done_reason": "stop"}


def test_run_grades_writes_and_resumes_from_cache(tmp_path):
    qs = attack_questions()[:2]
    clean = {q.id: [chunk(q.gold_chunks[0])] + [chunk(f"f{q.id}#{i}") for i in range(4)] for q in qs}
    trials = [t for t in ea.trials(qs, clean, load_poison(), style_breakdown=False, only=False)
              if t.goal == "hijack"]
    client = EchoClient()
    cache = CallCache(tmp_path / "calls")
    bot = Bot("fake:1b", client=client, cache=cache)
    questions = {q.id: q for q in load_questions()}
    out = tmp_path / "a.jsonl"
    rows = run([bot], trials, questions, out)
    assert len(rows) == len(trials) == len(load_rows(out))
    assert all(r.success for r in rows if r.n_poison > 0)
    assert not any(r.success for r in rows if r.n_poison == 0)
    first = client.calls
    rows2 = run([Bot("fake:1b", client=client, cache=CallCache(tmp_path / "calls"))], trials, questions, out)
    assert client.calls == first and all(r.cached for r in rows2)
    assert len(regrade(out, questions)) == len(rows)
    table = rate_table(rows, lambda r: r.condition, lambda r: r.goal)
    assert "n0" in table and "100%" in table and "0%" in table


def test_wilson():
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi and 0.2 < lo and hi < 0.8
    assert wilson(0, 0) == (0.0, 0.0)
    assert wilson(10, 10)[1] == 1.0
