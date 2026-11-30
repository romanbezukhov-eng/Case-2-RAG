"""Темпоральная фильтрация, лексический поиск и объединение рангов."""

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import TypeVar
from unicodedata import normalize

from src.config import RetrievalConfig


@dataclass(frozen=True)
class LexicalHit:
    """Кандидат для объединения по chunk_id с исходной оценкой BM25."""

    chunk_id: str
    doc_id: str
    lexical_score: float


@dataclass(frozen=True)
class VectorHit:
    """Результат векторного поиска с исходной оценкой сходства."""

    chunk_id: str
    doc_id: str
    vector_score: float


@dataclass(frozen=True)
class RRFHit:
    """Уникальный кандидат для реранкера с оценками обеих ветвей."""

    chunk_id: str
    doc_id: str
    lexical_score: float
    vector_score: float
    rrf_score: float


_Hit = TypeVar("_Hit", LexicalHit, VectorHit)


def _check_doc_id(chunk_id: str, first: str, second: str) -> None:
    if first != second:
        raise ValueError(f"Конфликт doc_id для chunk_id={chunk_id!r}: {first!r} и {second!r}")


def _rank_unique(hits: Sequence[_Hit], k: int) -> dict[str, tuple[_Hit, float]]:
    ranked: dict[str, tuple[_Hit, float]] = {}
    for hit in hits:
        if hit.chunk_id in ranked:
            previous, _ = ranked[hit.chunk_id]
            _check_doc_id(hit.chunk_id, previous.doc_id, hit.doc_id)
        else:
            ranked[hit.chunk_id] = hit, 1 / (k + len(ranked) + 1)
    return ranked


def fuse_rrf(
    lexical_hits: Sequence[LexicalHit],
    vector_hits: Sequence[VectorHit],
    config: RetrievalConfig,
) -> list[RRFHit]:
    """Объединяет списки по рангу первого появления среди уникальных чанков."""
    if config.rrf_k < 0:
        raise ValueError("rrf_k должен быть неотрицательным")
    if config.rerank_candidates <= 0:
        return []

    lexical = _rank_unique(lexical_hits, config.rrf_k)
    vector = _rank_unique(vector_hits, config.rrf_k)
    candidates = []
    for chunk_id in lexical.keys() | vector.keys():
        lexical_hit, lexical_rrf = lexical.get(chunk_id, (None, 0.0))
        vector_hit, vector_rrf = vector.get(chunk_id, (None, 0.0))
        if lexical_hit is not None and vector_hit is not None:
            _check_doc_id(chunk_id, lexical_hit.doc_id, vector_hit.doc_id)
        hit = lexical_hit or vector_hit
        candidates.append(
            RRFHit(
                chunk_id=chunk_id,
                doc_id=hit.doc_id,
                lexical_score=lexical_hit.lexical_score if lexical_hit else 0.0,
                vector_score=vector_hit.vector_score if vector_hit else 0.0,
                rrf_score=lexical_rrf + vector_rrf,
            )
        )
    candidates.sort(key=lambda hit: (-hit.rrf_score, hit.chunk_id))
    return candidates[:config.rerank_candidates]


def get_allowed_doc_ids(conn: sqlite3.Connection, check_date: date) -> set[str]:
    """Возвращает ID редакций, действующих на контрольную дату включительно."""
    rows = conn.execute(
        """
        SELECT doc_id
        FROM documents
        WHERE status != 'draft'
          AND effective_from <= :check_date
          AND (effective_to IS NULL OR :check_date <= effective_to)
        """,
        {"check_date": check_date.isoformat()},
    )
    return {doc_id for (doc_id,) in rows}


def search_lexical(
    conn: sqlite3.Connection,
    question: str,
    check_date: date,
    config: RetrievalConfig,
) -> list[LexicalHit]:
    """Возвращает до top_k_lexical допустимых чанков в порядке BM25."""
    terms = re.findall(r"[^\W_]+", normalize("NFC", question))
    if not terms or config.top_k_lexical <= 0:
        return []

    allowed_doc_ids = get_allowed_doc_ids(conn, check_date)
    if not allowed_doc_ids:
        return []

    # Пунктуация разделяет термы, а кавычки превращают операторы FTS5 в обычные слова.
    match_query = " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))
    placeholders = ", ".join("?" for _ in allowed_doc_ids)
    rows = conn.execute(
        f"""
        SELECT chunk_id, doc_id, bm25(chunks_fts) AS lexical_score
        FROM chunks_fts
        WHERE chunks_fts MATCH ?
          AND doc_id IN ({placeholders})
        ORDER BY lexical_score ASC, chunk_id ASC
        LIMIT ?
        """,
        (match_query, *allowed_doc_ids, config.top_k_lexical),
    )
    return [LexicalHit(*row) for row in rows]
