"""Создание и управление локальной БД корпуса SQLite + FTS5 и атомарной публикацией сборок.

Владелец: Участник 1 (Тимлид / Data & Ingestion Engineer).
Требования: FR-2, NFR-2, NFR-6.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.contracts import ChunkRecord, DocumentRecord

logger = logging.getLogger(__name__)

NORMATIVE_DB_FILENAME = "normative.db"
FAISS_INDEX_FILENAME = "index.faiss"
FAISS_MAP_FILENAME = "faiss_id_map.json"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    topic TEXT NOT NULL,
    source TEXT NOT NULL,
    file_path TEXT NOT NULL,
    pub_date TEXT NOT NULL,
    edition TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'draft', 'archived')),
    effective_from TEXT NOT NULL,
    effective_to TEXT
);

CREATE INDEX IF NOT EXISTS idx_documents_temporal
    ON documents (status, effective_from, effective_to);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    edition TEXT NOT NULL,
    location TEXT NOT NULL,
    page_num INTEGER NOT NULL CHECK (page_num >= 1),
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL CHECK (char_start >= 0),
    char_end INTEGER NOT NULL CHECK (char_end > char_start),
    faiss_id INTEGER NOT NULL UNIQUE,
    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
    ON chunks (doc_id);

CREATE INDEX IF NOT EXISTS idx_chunks_faiss_id
    ON chunks (faiss_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    doc_id UNINDEXED,
    text,
    tokenize='unicode61'
);
"""


def create_normative_database(db_path: str | Path) -> sqlite3.Connection:
    """Создаёт БД корпуса normative.db строго в режиме PRAGMA journal_mode=DELETE."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path))
    # Критично для NFR-6 (исключение файловых блокировок WAL на Windows при пересборке из UI)
    mode_row = conn.execute("PRAGMA journal_mode=DELETE;").fetchone()
    if mode_row is None or str(mode_row[0]).lower() != "delete":
        conn.close()
        raise RuntimeError(f"Не удалось перевести SQLite в режим journal_mode=DELETE: получено {mode_row}")

    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def save_build_to_database(
    build_dir: str | Path,
    documents: list[DocumentRecord],
    chunks: list[ChunkRecord],
    meta_items: dict[str, Any],
) -> tuple[Path, dict[str, str]]:
    """Записывает метаданные, документы, чанки, FTS5 и маппинг faiss_id -> chunk_id."""
    target_dir = Path(build_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    db_path = target_dir / NORMATIVE_DB_FILENAME

    if db_path.exists():
        db_path.unlink()

    faiss_id_map: dict[str, str] = {}
    conn = create_normative_database(db_path)
    try:
        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                [
                    (key, value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
                    for key, value in meta_items.items()
                ],
            )

            conn.executemany(
                """
                INSERT INTO documents (
                    doc_id, title, topic, source, file_path,
                    pub_date, edition, status, effective_from, effective_to
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        doc.doc_id,
                        doc.title,
                        doc.topic,
                        doc.source,
                        doc.file_path,
                        doc.pub_date.isoformat(),
                        doc.edition,
                        doc.status,
                        doc.effective_from.isoformat(),
                        doc.effective_to.isoformat() if doc.effective_to else None,
                    )
                    for doc in documents
                ],
            )

            chunk_rows = []
            fts_rows = []
            for faiss_id, chunk in enumerate(chunks):
                faiss_id_map[str(faiss_id)] = chunk.chunk_id
                chunk_rows.append(
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.edition,
                        chunk.location,
                        chunk.page_num,
                        chunk.text,
                        chunk.char_start,
                        chunk.char_end,
                        faiss_id,
                    )
                )
                fts_rows.append((chunk.chunk_id, chunk.doc_id, chunk.text))

            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, edition, location, page_num,
                    text, char_start, char_end, faiss_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )

            conn.executemany(
                "INSERT INTO chunks_fts (chunk_id, doc_id, text) VALUES (?, ?, ?)",
                fts_rows,
            )
    finally:
        conn.close()

    map_path = target_dir / FAISS_MAP_FILENAME
    map_path.write_text(json.dumps(faiss_id_map, ensure_ascii=False, indent=2), encoding="utf-8")

    return db_path, faiss_id_map


def verify_database(
    db_path: str | Path,
    expected_chunks: Optional[int] = None,
) -> dict[str, Any]:
    """Проверяет целостность normative.db перед атомарной публикацией."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл БД не найден: {path}")

    conn = sqlite3.connect(str(path))
    try:
        journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        if journal_mode != "delete":
            raise RuntimeError(f"Ожидался journal_mode='delete', получено '{journal_mode}'")

        docs_count = int(conn.execute("SELECT COUNT(*) FROM documents;").fetchone()[0])
        chunks_count = int(conn.execute("SELECT COUNT(*) FROM chunks;").fetchone()[0])
        fts_count = int(conn.execute("SELECT COUNT(*) FROM chunks_fts;").fetchone()[0])

        if chunks_count <= 0:
            raise RuntimeError("Таблица chunks пуста — публикация пустого индекса запрещена")
        if chunks_count != fts_count:
            raise RuntimeError(
                f"Рассинхронизация chunks ({chunks_count}) и chunks_fts ({fts_count})"
            )
        if expected_chunks is not None and chunks_count != expected_chunks:
            raise RuntimeError(
                f"Ожидалось {expected_chunks} чанков, в БД записано {chunks_count}"
            )

        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='documents';"
            ).fetchall()
        }
        if "idx_documents_temporal" not in indexes:
            raise RuntimeError("Отсутствует составной индекс idx_documents_temporal на таблице documents")

        return {
            "journal_mode": journal_mode,
            "documents_count": docs_count,
            "chunks_count": chunks_count,
            "fts_count": fts_count,
        }
    finally:
        conn.close()


def publish_build_atomically(
    staging_build_dir: str | Path,
    builds_dir: str | Path,
    pointer_path: str | Path,
    build_id: str,
    corpus_version: str,
    active_dir: Optional[str | Path] = None,
) -> Path:
    """Атомарно публикует сборку из staging в версионированный каталог и обновляет active_pointer.json."""
    staging_path = Path(staging_build_dir)
    target_builds_dir = Path(builds_dir)
    target_builds_dir.mkdir(parents=True, exist_ok=True)
    final_build_dir = target_builds_dir / build_id

    if final_build_dir.exists():
        shutil.rmtree(final_build_dir)

    shutil.move(str(staging_path), str(final_build_dir))

    pointer_file = Path(pointer_path)
    pointer_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "build_id": build_id,
        "corpus_version": corpus_version,
        "active_dir": str(final_build_dir.as_posix()),
        "db_path": str((final_build_dir / NORMATIVE_DB_FILENAME).as_posix()),
        "faiss_path": str((final_build_dir / FAISS_INDEX_FILENAME).as_posix()),
        "faiss_map_path": str((final_build_dir / FAISS_MAP_FILENAME).as_posix()),
        "published_at": datetime.now(timezone.utc).isoformat(),
    }

    tmp_pointer = pointer_file.parent / f".{pointer_file.name}.tmp.{os.getpid()}"
    with open(tmp_pointer, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.flush()
        os.fsync(fh.fileno())

    # Атомарная замена указателя на POSIX и Windows
    os.replace(tmp_pointer, pointer_file)

    # Best-effort синхронизация storage/active/ для совместимости с модулями, читающими фиксированный путь
    if active_dir is not None:
        active_path = Path(active_dir)
        try:
            active_path.mkdir(parents=True, exist_ok=True)
            for item in final_build_dir.iterdir():
                if item.is_file():
                    tmp_copy = active_path / f".{item.name}.tmp.{os.getpid()}"
                    shutil.copy2(item, tmp_copy)
                    os.replace(tmp_copy, active_path / item.name)
        except OSError as exc:
            logger.warning(
                "Не удалось синхронизировать зеркало %s (возможно, файл занят UI); "
                "актуальная сборка доступна через %s -> %s: %s",
                active_path,
                pointer_file,
                final_build_dir,
                exc,
            )

    return final_build_dir


def resolve_active_build_dir(
    pointer_path: str | Path = "storage/active_pointer.json",
    fallback_active_dir: str | Path = "storage/active",
) -> Path:
    """Возвращает каталог текущей активной сборки по active_pointer.json (или fallback)."""
    pointer_file = Path(pointer_path)
    if pointer_file.exists():
        data = json.loads(pointer_file.read_text(encoding="utf-8"))
        active_dir = Path(data["active_dir"])
        if active_dir.exists():
            return active_dir
    return Path(fallback_active_dir)


def load_documents_from_db(db_path: str | Path) -> list[DocumentRecord]:
    """Читает реестр документов из normative.db (для вкладки «Реестр документов» в UI)."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT doc_id, title, topic, source, file_path,
                   pub_date, edition, status, effective_from, effective_to
            FROM documents
            ORDER BY doc_id
            """
        ).fetchall()
        return [DocumentRecord.model_validate(dict(row)) for row in rows]
    finally:
        conn.close()


def load_meta_from_db(db_path: str | Path) -> dict[str, str]:
    """Читает метаданные сборки из таблицы meta."""
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT key, value FROM meta ORDER BY key").fetchall()
        return {str(key): str(val) for key, val in rows}
    finally:
        conn.close()
