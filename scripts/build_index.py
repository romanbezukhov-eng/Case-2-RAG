"""Скрипт сквозной отказоустойчивой и атомарной пересборки индекса normative-rag.

Запуск из корня репозитория:
    python scripts/build_index.py
    python scripts/build_index.py --config config.yaml

Владелец: Участник 1 (Тимлид / Data & Ingestion Engineer), интеграция FAISS — Участник 2.
Требования: FR-1, FR-2, NFR-2, NFR-4, NFR-5, NFR-6.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

# Обеспечиваем корректный импорт пакета src при прямом запуске python scripts/build_index.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, load_config
from src.contracts import BuildIndexReport, ChunkRecord, DocumentRecord, FileIngestionError
from src.ingestion.chunker import chunk_document
from src.ingestion.database import (
    FAISS_INDEX_FILENAME,
    publish_build_atomically,
    save_build_to_database,
    verify_database,
)
from src.ingestion.parsers import parse_document

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, int, int, str], None]
VectorIndexBuilder = Callable[[list[ChunkRecord], Path, AppConfig], int]


def load_and_validate_registry(registry_path: str | Path) -> list[DocumentRecord]:
    """Читает data/registry.json и валидирует все записи через Pydantic DocumentRecord."""
    path = Path(registry_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл реестра документов не найден: {path}")

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw_data, dict) and "documents" in raw_data:
        items = raw_data["documents"]
    elif isinstance(raw_data, list):
        items = raw_data
    else:
        raise ValueError(
            "registry.json должен содержать JSON-массив записей или объект с ключом 'documents'"
        )

    records: list[DocumentRecord] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        record = DocumentRecord.model_validate(item)
        if record.doc_id in seen_ids:
            raise ValueError(f"Обнаружен дубликат doc_id='{record.doc_id}' в реестре (элемент #{idx})")
        seen_ids.add(record.doc_id)
        records.append(record)

    return records


def _default_vector_builder(
    chunks: list[ChunkRecord],
    staging_build_dir: Path,
    config: AppConfig,
) -> int:
    """Точка интеграции с модулем Участника 2 (src/retrieval/embedder.py и vector_store.py)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    try:
        from src.retrieval.embedder import Embedder  # type: ignore
        from src.retrieval.vector_store import build_and_save_faiss_index  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Модуль векторизации Участника 2 (src.retrieval.embedder / vector_store) "
            "ещё не подключён. Для сборки только SQLite+FTS5 используйте флаг --skip-faiss."
        ) from exc

    embedder = Embedder(
        model_path=config.models.embedder_path,
        embedder_type=config.models.embedder_type,
    )
    embeddings = embedder.encode_passages([chunk.text for chunk in chunks])
    faiss_path = staging_build_dir / FAISS_INDEX_FILENAME
    ntotal = int(build_and_save_faiss_index(embeddings, faiss_path))
    return ntotal


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path)


def _safe_doc_path(raw_docs_dir: Path, relative_file_path: str) -> Path:
    base = raw_docs_dir.resolve()
    candidate = (base / relative_file_path).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError(
            f"Путь документа выходит за пределы raw_docs_dir: {relative_file_path}"
        ) from exc
    return candidate


def _generate_build_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"build_{stamp}_{uuid4().hex[:8]}"


def build_index(
    config_path: str | Path = "config.yaml",
    *,
    base_dir: Optional[str | Path] = None,
    skip_faiss: bool = False,
    vector_builder: Optional[VectorIndexBuilder] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> BuildIndexReport:
    """Выполняет полный цикл отказоустойчивой и атомарной пересборки индекса."""
    started = time.perf_counter()

    # Фиксируем офлайн-переменные окружения до любых обращений к моделям (NFR-4)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    cfg_path = Path(config_path)
    root_dir = Path(base_dir) if base_dir is not None else cfg_path.resolve().parent
    config = load_config(cfg_path)

    def notify(stage: str, current: int, total: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(stage, current, total, message)

    raw_docs_dir = _resolve_path(root_dir, config.corpus.raw_docs_dir)
    registry_path = _resolve_path(root_dir, config.corpus.registry_path)
    staging_root = _resolve_path(root_dir, config.storage.staging_dir)
    builds_root = _resolve_path(root_dir, config.storage.builds_dir)
    active_dir = _resolve_path(root_dir, config.storage.active_dir)
    pointer_path = _resolve_path(root_dir, config.storage.active_pointer_path)

    notify("registry", 0, 1, "Валидация реестра документов...")
    registry_docs = load_and_validate_registry(registry_path)
    total_docs = len(registry_docs)
    notify("registry", 1, 1, f"Валидировано документов в реестре: {total_docs}")

    all_chunks: list[ChunkRecord] = []
    errors: list[FileIngestionError] = []
    indexed_docs_count = 0

    for idx, doc_record in enumerate(registry_docs, start=1):
        notify("ingestion", idx, total_docs, f"Обработка {doc_record.doc_id} ({doc_record.file_path})")
        try:
            doc_path = _safe_doc_path(raw_docs_dir, doc_record.file_path)
            parsed = parse_document(doc_path)
            doc_chunks = chunk_document(
                doc_record,
                parsed,
                chunk_size=config.chunking.chunk_size,
                min_size=config.chunking.min_size,
                max_size=config.chunking.max_size,
                overlap=config.chunking.overlap,
            )
            if not doc_chunks:
                raise ValueError("После чанкинга не получено ни одного фрагмента")
            all_chunks.extend(doc_chunks)
            indexed_docs_count += 1
        except Exception as exc:
            err = FileIngestionError(
                doc_id=doc_record.doc_id,
                file_path=doc_record.file_path,
                error_type=type(exc).__name__,
                message=str(exc),
            )
            errors.append(err)
            logger.error(
                "Ошибка обработки документа doc_id=%s (%s): [%s] %s",
                err.doc_id,
                err.file_path,
                err.error_type,
                err.message,
            )

    if not all_chunks:
        raise RuntimeError(
            "Не удалось проиндексировать ни одного фрагмента текста; "
            f"ошибок парсинга: {len(errors)}"
        )

    build_id = _generate_build_id()
    staging_build_dir = staging_root / build_id
    staging_build_dir.mkdir(parents=True, exist_ok=True)

    try:
        notify("database", 0, 1, "Сохранение SQLite + FTS5 в staging...")
        meta_items: dict[str, Any] = {
            "build_id": build_id,
            "corpus_version": config.corpus.version,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "embedder_type": config.models.embedder_type,
            "embedder_path": config.models.embedder_path,
            "reranker_path": config.models.reranker_path,
            "chunking_config": config.chunking.model_dump(),
            "total_registry_docs": str(total_docs),
            "indexed_docs": str(indexed_docs_count),
            "skipped_docs": str(len(errors)),
            "total_chunks": str(len(all_chunks)),
            "ingestion_errors": [e.model_dump() for e in errors],
        }

        db_path, _ = save_build_to_database(
            build_dir=staging_build_dir,
            documents=registry_docs,
            chunks=all_chunks,
            meta_items=meta_items,
        )
        notify("database", 1, 1, f"Записано чанков в SQLite + FTS5: {len(all_chunks)}")

        faiss_vectors = 0
        if not skip_faiss:
            notify("faiss", 0, 1, "Построение векторного индекса FAISS...")
            builder = vector_builder if vector_builder is not None else _default_vector_builder
            faiss_vectors = int(builder(all_chunks, staging_build_dir, config))
            if faiss_vectors != len(all_chunks) or faiss_vectors <= 0:
                raise RuntimeError(
                    f"Нарушена согласованность FAISS и SQLite: "
                    f"faiss_vectors={faiss_vectors}, chunks={len(all_chunks)}"
                )
            faiss_file = staging_build_dir / FAISS_INDEX_FILENAME
            if not faiss_file.exists():
                raise RuntimeError(f"Файл индекса FAISS не создан по пути: {faiss_file}")
            notify("faiss", 1, 1, f"Построено векторов FAISS: {faiss_vectors}")

        notify("verify", 0, 1, "Проверка целостности сборки перед публикацией...")
        verify_database(db_path, expected_chunks=len(all_chunks))
        notify("verify", 1, 1, "Проверка целостности пройдена")

        notify("publish", 0, 1, "Атомарная публикация staging -> active...")
        final_build_dir = publish_build_atomically(
            staging_build_dir=staging_build_dir,
            builds_dir=builds_root,
            pointer_path=pointer_path,
            build_id=build_id,
            corpus_version=config.corpus.version,
            active_dir=active_dir,
        )
        notify("publish", 1, 1, f"Опубликована сборка {build_id}")
    except Exception:
        # При любом сбое очищаем временный staging, не затрагивая действующий active/
        if staging_build_dir.exists():
            shutil.rmtree(staging_build_dir, ignore_errors=True)
        raise

    duration_ms = int((time.perf_counter() - started) * 1000)
    return BuildIndexReport(
        build_id=build_id,
        corpus_version=config.corpus.version,
        active_build_dir=str(final_build_dir),
        total_registry_docs=total_docs,
        indexed_docs=indexed_docs_count,
        skipped_docs=len(errors),
        total_chunks=len(all_chunks),
        faiss_vectors=faiss_vectors,
        duration_ms=duration_ms,
        errors=errors,
    )


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Воспроизводимая атомарная пересборка корпуса и индексов normative-rag"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Путь к файлу конфигурации (по умолчанию config.yaml)",
    )
    parser.add_argument(
        "--skip-faiss",
        action="store_true",
        help="Собрать только SQLite + FTS5 без построения векторного индекса FAISS",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Подробное логирование",
    )
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose)

    report = build_index(config_path=args.config, skip_faiss=args.skip_faiss)
    print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
