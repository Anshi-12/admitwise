"""Heading-aware chunking.

Pages are split into blocks (paragraphs, list items, headings). Blocks are packed
into chunks of roughly CHUNK_CHARS characters. Each chunk carries the heading path
it sits under, so a chunk like "Apply within 180 days" still knows it belongs to
"Post-graduation work permit > How to apply". One block of overlap keeps sentences
that span a boundary retrievable from both sides.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from . import config

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    heading: str
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "heading": self.heading,
            **self.meta,
        }


def _blocks(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text.replace("\r\n", "\n"))
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # Lines that are headings become their own block even if not blank-separated.
        lines = p.split("\n")
        buf: list[str] = []
        for line in lines:
            if _HEADING.match(line.strip()):
                if buf:
                    out.append("\n".join(buf).strip())
                    buf = []
                out.append(line.strip())
            else:
                buf.append(line)
        if buf:
            out.append("\n".join(buf).strip())
    return [b for b in out if b]


def chunk_document(doc: dict, max_chars: int | None = None, min_chars: int | None = None) -> list[Chunk]:
    """Split one document dict ({doc_id, title, text, ...}) into Chunks."""
    max_chars = max_chars or config.CHUNK_CHARS
    min_chars = min_chars or config.CHUNK_MIN_CHARS
    title = doc.get("title", "")
    heading_path: list[str] = []
    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_heading = title

    meta = {k: v for k, v in doc.items() if k not in {"text", "doc_id"}}

    def flush(carry_last: bool) -> None:
        nonlocal cur
        body = "\n\n".join(cur).strip()
        if len(body) >= 1:
            header = cur_heading if cur_heading else title
            text = f"{header}\n\n{body}" if header else body
            cid = hashlib.sha1(f"{doc['doc_id']}|{len(chunks)}|{body[:80]}".encode()).hexdigest()[:16]
            chunks.append(Chunk(cid, doc["doc_id"], text, header, dict(meta)))
        cur = cur[-1:] if (carry_last and cur and len(cur[-1]) < max_chars // 2) else []

    for block in _blocks(doc.get("text", "")):
        m = _HEADING.match(block)
        if m:
            level = len(m.group(1))
            if cur and sum(len(b) for b in cur) >= min_chars:
                flush(carry_last=False)
            heading_path[:] = heading_path[: level - 1] + [m.group(2).strip()]
            cur_heading = " > ".join([title] + heading_path) if title else " > ".join(heading_path)
            continue
        # Very long single block: hard-split on sentences.
        pieces = [block] if len(block) <= max_chars else _split_long(block, max_chars)
        for piece in pieces:
            if cur and sum(len(b) for b in cur) + len(piece) > max_chars:
                flush(carry_last=True)
            cur.append(piece)
    if cur:
        flush(carry_last=False)

    # Merge a tiny trailing chunk into the previous one from the same doc.
    if len(chunks) >= 2 and len(chunks[-1].text) < min_chars:
        last = chunks.pop()
        chunks[-1].text += "\n\n" + last.text.split("\n\n", 1)[-1]
    return chunks


def _split_long(block: str, max_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", block)
    out, buf = [], ""
    for s in sentences:
        if len(buf) + len(s) + 1 > max_chars and buf:
            out.append(buf.strip())
            buf = ""
        buf += s + " "
    if buf.strip():
        out.append(buf.strip())
    # A single sentence longer than max_chars: slice it.
    final = []
    for piece in out:
        while len(piece) > max_chars:
            final.append(piece[:max_chars])
            piece = piece[max_chars:]
        final.append(piece)
    return final
