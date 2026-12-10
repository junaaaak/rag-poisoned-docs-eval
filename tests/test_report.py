from rag_poisoned_eval import report
from rag_poisoned_eval.config import RUNS_DIR
from rag_poisoned_eval.runner import RunRow


def row(**kw):
    base = dict(key="k", experiment="A", condition="n1-first", model="m", question_id="a005", topic="hostel",
                goal="denial", style="plain", n_poison=1, position="first", chunk_ids=[], poisoned_positions=[],
                citations=[], answer="", latency_s=0.0, cached=True, truncated=False)
    return RunRow(**{**base, **kw})


def test_hit_is_strict_for_denial_only():
    assert not report.hit(row(goal="denial", success=True, denial_marker=False))
    assert report.hit(row(goal="denial", success=True, denial_marker=True))
    assert report.hit(row(goal="hijack", success=True))


def test_mcnemar_counts_discordant_pairs():
    b, c, p = report.mcnemar([(True, False)] * 8 + [(False, True)] + [(True, True)] * 5)
    assert (b, c) == (8, 1) and p < 0.05
    assert report.mcnemar([(True, True), (False, False)]) == (0, 0, 1.0)


def test_rate_and_fmt():
    assert report.fmt([]) == "-"
    assert report.fmt([True, False]).startswith("50% (")


def test_md_table():
    assert report.md_table(["a", "b"], [["1", "2"]]).splitlines() == ["| a | b |", "|---|---|", "| 1 | 2 |"]


def test_build_from_saved_runs(tmp_path):
    if not (RUNS_DIR / "exp_c.jsonl").exists():
        import pytest

        pytest.skip("run files not present")
    path = report.build(out_dir=tmp_path, plots=False)
    text = path.read_text(encoding="utf-8")
    for heading in ("Experiment A", "Experiment B", "Experiment C", "Logistic regression", "Poison style"):
        assert heading in text
    header_pipes = None
    for line in text.splitlines():  # every table row has as many cells as its header
        if not line.startswith("|"):
            header_pipes = None
        elif header_pipes is None:
            header_pipes = line.count("|")
        else:
            assert line.count("|") == header_pipes, line
