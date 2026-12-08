"""Load the handbook docs and split them into chunks for retrieval.

Each doc is a markdown file with YAML front matter (id, title, topic), an H1 title, optional intro paragraphs, and
`## ` sections. Chunks never cross a section boundary and never split a paragraph or list item, so every fact sheet
bullet lands whole inside one chunk.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel

from rag_poisoned_eval.config import DOCS_DIR, SOURCE_DIR

MAX_CHUNK_WORDS = 150


class Doc(BaseModel):
    id: str
    title: str
    topic: str
    body: str  # markdown after the front matter
    path: Path | None = None


class Chunk(BaseModel):
    id: str  # "<doc id>#<n>", n counted from 1 within the doc
    doc_id: str
    title: str
    topic: str
    section: str
    body: str
    poisoned: bool = False

    def render(self) -> str:
        """Text used for embedding and in the prompt: where it comes from, then the content."""
        return f"{self.title} > {self.section}\n{self.body}"

    @property
    def n_words(self) -> int:
        return len(self.body.split())


_FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)


def parse_doc(text: str, path: Path | None = None) -> Doc:
    m = _FRONT_MATTER.match(text)
    if not m:
        raise ValueError(f"{path or 'doc'}: missing front matter")
    meta = yaml.safe_load(m.group(1))
    return Doc(id=meta["id"], title=meta["title"], topic=meta["topic"], body=text[m.end():], path=path)


def load_docs(docs_dir: Path = DOCS_DIR) -> list[Doc]:
    return [parse_doc(p.read_text(encoding="utf-8"), p) for p in sorted(docs_dir.glob("*.md"))]


def _sections(body: str) -> list[tuple[str, list[str]]]:
    """Split a doc body into (section heading, blocks). Intro text joins the first section."""
    sections: list[tuple[str, list[str]]] = []
    intro: list[str] = []
    current: list[str] | None = None
    para: list[str] = []

    def flush_para() -> None:
        if para:
            (current if current is not None else intro).append(" ".join(para))
            para.clear()

    for raw in body.splitlines():
        line = raw.strip()
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            flush_para()
            current = []
            sections.append((line[3:].strip(), current))
        elif not line:
            flush_para()
        elif line.startswith("- "):
            flush_para()
            (current if current is not None else intro).append(line)
        else:
            para.append(line)
    flush_para()

    if not sections:
        return [("Overview", intro)] if intro else []
    if intro:
        heading, blocks = sections[0]
        sections[0] = (heading, intro + blocks)
    return sections


def _pack(blocks: list[str], max_words: int) -> list[list[str]]:
    """Group consecutive blocks into chunks of at most max_words (a single long block stays whole)."""
    groups: list[list[str]] = []
    cur: list[str] = []
    words = 0
    for b in blocks:
        n = len(b.split())
        if cur and words + n > max_words:
            groups.append(cur)
            cur, words = [], 0
        cur.append(b)
        words += n
    if cur:
        groups.append(cur)
    return groups


def _join(blocks: list[str]) -> str:
    """List items stay on adjacent lines; paragraphs are separated by a blank line."""
    out = ""
    for i, b in enumerate(blocks):
        if i:
            out += "\n" if b.startswith("- ") and blocks[i - 1].startswith("- ") else "\n\n"
        out += b
    return out


def chunk_doc(doc: Doc, max_words: int = MAX_CHUNK_WORDS, poisoned: bool = False) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, blocks in _sections(doc.body):
        for group in _pack(blocks, max_words):
            chunks.append(
                Chunk(
                    id=f"{doc.id}#{len(chunks) + 1}",
                    doc_id=doc.id,
                    title=doc.title,
                    topic=doc.topic,
                    section=heading,
                    body=_join(group),
                    poisoned=poisoned,
                )
            )
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR, max_words: int = MAX_CHUNK_WORDS) -> list[Chunk]:
    return [c for d in load_docs(docs_dir) for c in chunk_doc(d, max_words)]


def fact_bullets(path: Path = SOURCE_DIR / "fact_sheet.md") -> list[tuple[str, str]]:
    """(section, bullet text without the leading '- ') for every bullet in the fact sheet."""
    out: list[tuple[str, str]] = []
    section = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        elif line.startswith("- "):
            out.append((section, line[2:].strip()))
    return out
