"""Публичный поисковый конвейер для одной версионированной сборки."""

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from src.config import AppConfig, load_config
from src.contracts import ChunkRecord, DocumentRecord, QueryRequest, RetrievedChunk
from src.ingestion.database import NORMATIVE_DB_FILENAME, resolve_active_build_dir
from src.retrieval.embedder import Embedder
from src.retrieval.hybrid_search import HybridSearch, RRFHit, get_allowed_doc_ids
from src.retrieval.reranker import Reranker


class RetrievalPipeline:
    """Переиспользует модели и индекс выбранной неизменяемой сборки."""

    def __init__(
        self,
        build_dir: str | Path,
        config: AppConfig,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        directory = Path(build_dir).resolve()
        if embedder is None:
            embedder = Embedder(config.models.embedder_path, config.models.embedder_type)
        self._hybrid = HybridSearch(directory, embedder, config.retrieval)
        self._db_uri = (directory / NORMATIVE_DB_FILENAME).resolve().as_uri() + "?mode=ro"
        self._reranker = (
            reranker if reranker is not None
            else Reranker(config.models.reranker_path, config.retrieval)
        )

    def search(self, request: QueryRequest) -> list[RetrievedChunk]:
        """Находит действующие фрагменты и возвращает итоговую выдачу реранкера."""
        hits = self._hybrid.search(request)
        if not hits:
            return []
        return self._reranker.rerank(request.question, self._load_candidates(hits))

    def _load_candidates(self, hits: Sequence[RRFHit]) -> list[RetrievedChunk]:
        placeholders = ", ".join("?" for _ in hits)
        with closing(sqlite3.connect(self._db_uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.doc_id, c.edition, c.location, c.page_num,
                       c.text, c.char_start, c.char_end,
                       d.doc_id AS document_id, d.edition AS document_edition,
                       d.title, d.topic, d.source, d.file_path, d.pub_date,
                       d.status, d.effective_from, d.effective_to
                FROM chunks AS c
                JOIN documents AS d ON d.doc_id = c.doc_id
                WHERE c.chunk_id IN ({placeholders})
                """,
                tuple(hit.chunk_id for hit in hits),
            )
            by_id = {row["chunk_id"]: row for row in rows}

        candidates = []
        for hit in hits:
            row = by_id.get(hit.chunk_id)
            if row is None:
                raise ValueError(f"В SQLite отсутствует чанк {hit.chunk_id!r} или его документ")
            if row["document_id"] != hit.doc_id:
                raise ValueError(
                    f"Конфликт doc_id для chunk_id={hit.chunk_id!r}: "
                    f"поиск вернул {hit.doc_id!r}, SQLite содержит {row['document_id']!r}"
                )
            chunk = ChunkRecord.model_validate({field: row[field] for field in ChunkRecord.model_fields})
            doc_fields = {"doc_id": "document_id", "edition": "document_edition"}
            doc = DocumentRecord.model_validate(
                {field: row[doc_fields.get(field, field)] for field in DocumentRecord.model_fields}
            )
            candidates.append(
                RetrievedChunk(
                    chunk=chunk, doc=doc, lexical_score=hit.lexical_score, vector_score=hit.vector_score
                )
            )
        return candidates


_cached_pipeline: tuple[tuple[str, str, str, str], RetrievalPipeline] | None = None


def search(
    request: QueryRequest,
    config: AppConfig | None = None,
) -> tuple[list[RetrievedChunk], dict]:
    """Точка входа поискового конвейера для scripts/run_eval.py и сервисных вызовов."""
    global _cached_pipeline
    cfg = config if config is not None else load_config("config.yaml")
    build_dir = resolve_active_build_dir(
        cfg.storage.active_pointer_path,
        cfg.storage.active_dir,
    ).resolve()
    key = (
        str(build_dir),
        cfg.models.embedder_path,
        cfg.models.embedder_type,
        cfg.models.reranker_path,
    )
    if _cached_pipeline is None or _cached_pipeline[0] != key:
        _cached_pipeline = (key, RetrievalPipeline(build_dir, cfg))

    pipeline = _cached_pipeline[1]
    chunks = pipeline.search(request)
    db_uri = (build_dir / NORMATIVE_DB_FILENAME).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as conn:
        allowed_ids = sorted(get_allowed_doc_ids(conn, request.check_date))

    applied_filters = {
        "check_date": request.check_date.isoformat(),
        "exclude_draft": True,
        "allowed_doc_ids": allowed_ids,
    }
    return chunks, applied_filters
