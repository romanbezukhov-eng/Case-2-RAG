"""Темпоральная фильтрация и гибридный поиск по сборке корпуса."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from unicodedata import normalize

from src.config import RetrievalConfig
from src.contracts import QueryRequest
from src.ingestion.database import FAISS_INDEX_FILENAME, FAISS_MAP_FILENAME, NORMATIVE_DB_FILENAME

if TYPE_CHECKING:
    from src.retrieval.embedder import Embedder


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
    match_query = _prepare_match_query(question)
    if not match_query or config.top_k_lexical <= 0:
        return []
    allowed_doc_ids = get_allowed_doc_ids(conn, check_date)
    return _search_lexical(conn, match_query, allowed_doc_ids, config.top_k_lexical)


def _prepare_match_query(question: str) -> str:
    terms = re.findall(r"[^\W_]+", normalize("NFC", question))
    # Кавычки превращают операторы FTS5 в обычные слова.
    return " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))


def _search_lexical(
    conn: sqlite3.Connection,
    match_query: str,
    allowed_doc_ids: set[str],
    top_k: int,
) -> list[LexicalHit]:
    if not match_query or not allowed_doc_ids or top_k <= 0:
        return []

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
        (match_query, *allowed_doc_ids, top_k),
    )
    return [LexicalHit(*row) for row in rows]


class HybridSearch:
    """Переиспользует эмбеддер и индекс одной неизменяемой версионированной сборки."""

    def __init__(
        self,
        build_dir: str | Path,
        embedder: Embedder,
        config: RetrievalConfig,
    ) -> None:
        from src.retrieval.vector_store import load_faiss_index

        directory = Path(build_dir).resolve()
        db_path = (directory / NORMATIVE_DB_FILENAME).resolve()
        map_path = (directory / FAISS_MAP_FILENAME).resolve()
        index_path = (directory / FAISS_INDEX_FILENAME).resolve()
        if any(path.parent != directory for path in (db_path, map_path, index_path)):
            raise ValueError("SQLite, маппинг и индекс FAISS должны находиться в одном каталоге сборки")
        self._db_uri = db_path.as_uri() + "?mode=ro"
        self._embedder = embedder
        self._config = config
        with closing(sqlite3.connect(self._db_uri, uri=True)) as conn:
            build_id = conn.execute("SELECT value FROM meta WHERE key = 'build_id'").fetchone()
            if build_id != (directory.name,):
                raise ValueError(f"build_id в SQLite не совпадает с каталогом сборки {directory.name!r}")
            chunks = conn.execute("SELECT faiss_id, chunk_id FROM chunks ORDER BY faiss_id").fetchall()

        id_map = json.loads(map_path.read_text(encoding="utf-8"))
        expected_map = {str(position): chunk_id for position, chunk_id in chunks}
        if id_map != expected_map or any(position != i for i, (position, _) in enumerate(chunks)):
            raise ValueError("faiss_id_map.json и позиции faiss_id в SQLite не согласованы")

        self._index = load_faiss_index(index_path)
        if self._index.ntotal != len(chunks):
            raise ValueError("Количество векторов в индексе FAISS не совпадает с количеством чанков SQLite")

    def search_vector(self, request: QueryRequest) -> list[VectorHit]:
        """Выполняет векторный поиск только по чанкам действующих редакций."""
        with closing(sqlite3.connect(self._db_uri, uri=True)) as conn:
            allowed = get_allowed_doc_ids(conn, request.check_date)
            return self._search_vector(conn, request.question, allowed)

    def search(self, request: QueryRequest) -> list[RRFHit]:
        """Возвращает уникальных кандидатов RRF для последующего реранкинга."""
        with closing(sqlite3.connect(self._db_uri, uri=True)) as conn:
            allowed = get_allowed_doc_ids(conn, request.check_date)
            if not allowed:
                return []
            lexical = _search_lexical(
                conn, _prepare_match_query(request.question), allowed, self._config.top_k_lexical
            )
            vector = self._search_vector(conn, request.question, allowed)
        return fuse_rrf(lexical, vector, self._config)

    def _search_vector(
        self, conn: sqlite3.Connection, question: str, allowed_doc_ids: set[str]
    ) -> list[VectorHit]:
        top_k = self._config.top_k_vector
        if not allowed_doc_ids or top_k <= 0:
            return []

        import numpy as np

        from src.retrieval.vector_store import search_faiss

        placeholders = ", ".join("?" for _ in allowed_doc_ids)
        chunks = {
            faiss_id: (chunk_id, doc_id)
            for faiss_id, chunk_id, doc_id in conn.execute(
                f"SELECT faiss_id, chunk_id, doc_id FROM chunks WHERE doc_id IN ({placeholders})",
                tuple(allowed_doc_ids),
            )
        }
        if not chunks:
            return []

        valid_ids = np.fromiter(chunks, dtype=np.int64, count=len(chunks))
        query = self._embedder.encode_query(question)
        results = search_faiss(self._index, query, valid_ids, top_k)
        return [VectorHit(*chunks[faiss_id], score) for faiss_id, score in results]
