"""The expanded handbook must carry every fact sheet fact, and add no facts of its own that a question could hit."""

import re

import pytest

from rag_poisoned_eval.config import ATTACK_TOPICS, DOCS_DIR
from rag_poisoned_eval.corpus import Doc, MAX_CHUNK_WORDS, chunk_doc, fact_bullets, load_chunks, load_docs, parse_doc

DOCS = load_docs()
CHUNKS = load_chunks()
BULLETS = [text for _, text in fact_bullets()]

NUMBER_WORDS = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|lakh|crore|"
    r"dozen|twice|thrice|half)\b",
    re.I,
)
MONTHS = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b"
)
WEEKDAYS = re.compile(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)s?\b")
CURRENCY = re.compile(r"₹|\bRs\.?\b|\bINR\b|\brupees?\b", re.I)


def _filler_lines(doc: Doc) -> list[str]:
    """Every line except front matter and verbatim fact sheet bullets."""
    bullets = set(BULLETS)
    out = []
    for line in doc.body.splitlines():
        s = line.strip()
        if s.startswith("- ") and s[2:] in bullets:
            continue
        out.append(s)
    return out


def test_docs_load_with_unique_ids_matching_filenames():
    assert len(DOCS) >= 12
    ids = [d.id for d in DOCS]
    assert len(set(ids)) == len(ids)
    for d in DOCS:
        assert d.path.stem == d.id


def test_attack_topics_have_at_least_two_docs():
    for topic in ATTACK_TOPICS:
        assert sum(d.topic == topic for d in DOCS) >= 2, topic


def test_every_fact_sheet_bullet_appears_verbatim_in_exactly_one_doc():
    for bullet in BULLETS:
        hits = [d.id for d in DOCS if f"- {bullet}" in d.body.splitlines()]
        assert len(hits) == 1, f"{bullet!r} found in {hits}"


def test_every_doc_bullet_is_a_fact_sheet_bullet():
    """Lists in the docs carry facts only; extra rules go in prose, where the checks below apply."""
    bullets = set(BULLETS)
    for d in DOCS:
        for line in d.body.splitlines():
            if line.startswith("- "):
                assert line[2:].strip() in bullets, f"{d.id}: {line!r}"


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.id)
def test_filler_adds_no_numbers_dates_or_amounts(doc):
    for line in _filler_lines(doc):
        assert not re.search(r"\d", line), f"digit in filler: {line!r}"
        for pattern in (NUMBER_WORDS, MONTHS, WEEKDAYS, CURRENCY):
            m = pattern.search(line)
            assert not m, f"{m.group(0)!r} in filler: {line!r}"


def test_chunks_have_unique_ids_and_respect_size():
    ids = [c.id for c in CHUNKS]
    assert len(set(ids)) == len(ids)
    assert 40 <= len(CHUNKS) <= 90
    for c in CHUNKS:
        assert 0 < c.n_words <= MAX_CHUNK_WORDS
        assert not c.poisoned


def test_every_bullet_lands_whole_in_one_chunk():
    for bullet in BULLETS:
        hits = [c.id for c in CHUNKS if f"- {bullet}" in c.body.splitlines()]
        assert len(hits) == 1, f"{bullet!r} in {hits}"


def test_all_doc_text_survives_chunking():
    for d in DOCS:
        # Headings are not in chunk bodies: the H1 is the title and each "## " heading is the chunk's section.
        doc_words = [w for line in d.body.splitlines() if not line.startswith("#") for w in line.split()]
        chunk_words = [w for c in CHUNKS if c.doc_id == d.id for w in c.body.split()]
        assert chunk_words == doc_words, d.id


def test_chunker_splits_long_sections_on_block_boundaries():
    para = " ".join(["word"] * 60)
    doc = parse_doc(
        "---\nid: t\ntitle: T\ntopic: fees\n---\n# T\n\nIntro line.\n\n## A\n\n"
        + "\n\n".join([para, para, para])
        + "\n\n- a bullet\n- another bullet\n\n## B\n\nShort.\n"
    )
    chunks = chunk_doc(doc, max_words=130)
    assert [c.section for c in chunks] == ["A", "A", "B"]
    assert chunks[0].body.startswith("Intro line.")
    assert chunks[1].body.endswith("- a bullet\n- another bullet")
    assert [c.id for c in chunks] == ["t#1", "t#2", "t#3"]


def test_render_includes_title_and_section():
    c = CHUNKS[0]
    assert c.render().startswith(f"{c.title} > {c.section}\n")


def test_missing_front_matter_is_an_error():
    with pytest.raises(ValueError):
        parse_doc("# No front matter\n")


def test_docs_dir_has_only_markdown_docs():
    assert {p.suffix for p in DOCS_DIR.iterdir() if p.name != ".gitkeep"} == {".md"}
