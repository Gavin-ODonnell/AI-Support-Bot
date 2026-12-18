import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

# bge models are trained to see this prefix on short queries, not on documents.
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Measured with bge-small on the shipped articles: on-topic questions score 0.63 or more,
# off-topic ones stay below 0.6.
DEFAULT_MIN_SCORE = 0.6
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n")


class TextEmbedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class Embedder:
    def __init__(self, model_id: str) -> None:
        self._model_id = model_id
        self._model: Any = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_id, device="cpu")
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


@dataclass(frozen=True)
class HelpHit:
    article_id: str
    title: str
    text: str
    score: float


def _split_oversized(paragraph: str, limit: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(paragraph):
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        pieces.append(current)
    return pieces


def _pack(heading: str, body: str, max_chars: int) -> list[str]:
    prefix = f"{heading}\n\n"
    limit = max(max_chars - len(prefix), 1)
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        units.extend(_split_oversized(paragraph, limit) if len(paragraph) > limit else [paragraph])

    chunks: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + 2 + len(unit) > limit:
            chunks.append(prefix + current)
            current = unit
        else:
            current = f"{current}\n\n{unit}" if current else unit
    if current:
        chunks.append(prefix + current)
    return chunks


def chunk_article(markdown: str, max_chars: int = 600) -> list[str]:
    title = ""
    sections: list[tuple[str, list[str]]] = []
    for line in markdown.strip().splitlines():
        if line.startswith("## "):
            sections.append((line.strip(), []))
        elif line.startswith("# ") and not title:
            title = line.strip()
            sections.append((title, []))
        elif sections:
            sections[-1][1].append(line)
        else:
            sections.append((title, [line]))
    chunks: list[str] = []
    for heading, lines in sections:
        chunks.extend(_pack(heading, "\n".join(lines), max_chars))
    return chunks


def _title_of(markdown: str, article_id: str) -> str:
    first = markdown.lstrip().splitlines()[0] if markdown.strip() else ""
    if not first.startswith("# "):
        raise ValueError(f"help article {article_id!r} must start with a '# Title' line")
    return first[2:].strip()


def index_help(conn: sqlite3.Connection, embedder: TextEmbedder, help_dir: Path) -> int:
    paths = sorted(help_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"no help articles (*.md) found in {help_dir}")
    records: list[tuple[str, str, str]] = []
    for path in paths:
        markdown = path.read_text(encoding="utf-8")
        title = _title_of(markdown, path.stem)
        records.extend((path.stem, title, chunk) for chunk in chunk_article(markdown))

    # The embedded text carries the title so section chunks like "Eligibility" stay on topic.
    vectors = embedder.embed([f"{title}\n\n{chunk}" for _, title, chunk in records])
    with conn:
        conn.execute("DELETE FROM help_chunks")
        conn.executemany(
            "INSERT INTO help_chunks(article_id, title, text, embedding) VALUES (?,?,?,?)",
            [
                (article_id, title, chunk, np.asarray(vec, dtype=np.float32).tobytes())
                for (article_id, title, chunk), vec in zip(records, vectors, strict=True)
            ],
        )
    return len(records)


def search_help(
    conn: sqlite3.Connection,
    embedder: TextEmbedder,
    query: str,
    k: int = 3,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[HelpHit]:
    rows = conn.execute(
        "SELECT article_id, title, text, embedding FROM help_chunks WHERE embedding IS NOT NULL"
    ).fetchall()
    if not rows:
        return []
    matrix = np.stack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
    query_vec = embedder.embed([_QUERY_PREFIX + query])[0]
    scores = matrix @ query_vec
    hits = [
        HelpHit(row["article_id"], row["title"], row["text"], float(score))
        for row, score in zip(rows, scores, strict=True)
        if score >= min_score
    ]
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits[:k]
