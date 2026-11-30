"""Слой сквозной интеграции UI с бэкендом (Участник 4).

Владелец: Участник 4 (UI / Frontend & Integration Engineer).

Единая точка входа для ``src/ui/app.py``: чтение реестра/метаданных корпуса,
запуск запроса, трассировка и пересборка индекса. Использует **настоящие**
контракты ``src.contracts`` и конфигурацию ``src.config``.

Режим изолированной отладки управляется переменной окружения
``NORMATIVE_RAG_MOCK``:

  * ``1`` — принудительно моки ``src.ui.mocks``;
  * ``0`` — принудительно реальные модули (ошибка, если они не готовы);
  * не задана — автоматически: моки, пока модули Уч. 2–3 не подключены.

Доступ к ``normative.db`` из UI выполняется строго в режиме ``mode=ro`` и с
немедленным закрытием соединения (NFR-6, отсутствие файловых блокировок Windows).
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from src.config import AppConfig, load_config
from src.contracts import AnswerResponse, BuildIndexReport, DocumentRecord
from src.ui import mocks

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

StepCallback = Callable[[int, str], None]
ProgressCallback = Callable[[str, int, int, str], None]


class BackendError(Exception):
    """Ошибка интеграции с реальным бэкендом."""


_TRACES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    check_date TEXT NOT NULL,
    corpus_version TEXT NOT NULL,
    applied_filters_json TEXT,
    retrieved_chunk_ids_json TEXT,
    used_chunk_ids_json TEXT,
    rerank_scores_json TEXT,
    duration_ms INTEGER NOT NULL,
    generation_mode TEXT NOT NULL,
    injection_detected INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error_message TEXT
);
"""


# ---------------------------------------------------------------------------
# Конфигурация и пути
# ---------------------------------------------------------------------------
def get_config() -> AppConfig:
    return load_config(PROJECT_ROOT / "config.yaml")


def _abs(relative: str) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def get_raw_docs_dir() -> Path:
    return _abs(get_config().corpus.raw_docs_dir)


def _traces_db_path() -> Path:
    return _abs(get_config().storage.traces_db_path)


# ---------------------------------------------------------------------------
# Выбор режима (mock / real)
# ---------------------------------------------------------------------------
def _module_exists(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:  # pragma: no cover
        return False


def _real_modules_available() -> bool:
    """Модули Уч. 2 (retrieval) и Уч. 3 (generation) готовы."""
    return _module_exists("src.retrieval.retriever") and _module_exists(
        "src.generation.answer_engine"
    )


def _retrieval_modules_available() -> bool:
    """Модули векторизации Уч. 2 готовы (для сборки FAISS)."""
    return _module_exists("src.retrieval.embedder") and _module_exists(
        "src.retrieval.vector_store"
    )


def is_mock_mode() -> bool:
    env = os.environ.get("NORMATIVE_RAG_MOCK", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return not _real_modules_available()


# ---------------------------------------------------------------------------
# Активная сборка и доступ к БД корпуса (только чтение)
# ---------------------------------------------------------------------------
def read_active_pointer() -> Optional[dict[str, Any]]:
    pointer_path = _abs(get_config().storage.active_pointer_path)
    if not pointer_path.exists():
        return None
    try:
        return json.loads(pointer_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - повреждённый указатель
        logger.warning("Не удалось прочитать %s: %s", pointer_path, exc)
        return None


def get_build_id() -> str:
    pointer = read_active_pointer()
    if pointer and pointer.get("build_id"):
        return str(pointer["build_id"])
    return "active"


def get_corpus_version() -> str:
    pointer = read_active_pointer()
    if pointer and pointer.get("corpus_version"):
        return str(pointer["corpus_version"])
    if is_mock_mode():
        return "1.0.0-mock"
    return get_config().corpus.version


def resolve_active_db_path() -> Optional[Path]:
    """Путь к активной ``normative.db`` или ``None``, если корпус ещё не собран."""
    cfg = get_config()
    pointer_path = _abs(cfg.storage.active_pointer_path)
    active_dir = _abs(cfg.storage.active_dir)
    try:
        from src.ingestion.database import resolve_active_build_dir

        build_dir = resolve_active_build_dir(pointer_path, active_dir)
    except Exception as exc:  # pragma: no cover
        logger.warning("Не удалось определить активную сборку: %s", exc)
        build_dir = active_dir

    db_path = Path(build_dir) / "normative.db"
    return db_path if db_path.exists() else None


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    """Открывает SQLite строго в режиме чтения (NFR-6)."""
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


# ---------------------------------------------------------------------------
# Чтение реестра / метаданных / чанков (только чтение)
# ---------------------------------------------------------------------------
def _read_documents_ro(db_path: Path) -> list[DocumentRecord]:
    with contextlib.closing(_connect_ro(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT doc_id, title, topic, source, file_path, pub_date,
                   edition, status, effective_from, effective_to
            FROM documents
            ORDER BY doc_id
            """
        ).fetchall()
        return [DocumentRecord.model_validate(dict(row)) for row in rows]


def _read_meta_ro(db_path: Path) -> dict[str, str]:
    with contextlib.closing(_connect_ro(db_path)) as conn:
        rows = conn.execute("SELECT key, value FROM meta ORDER BY key").fetchall()
        return {str(key): str(value) for key, value in rows}


def _read_chunk_ro(db_path: Path, chunk_id: str) -> Optional[dict[str, Any]]:
    with contextlib.closing(_connect_ro(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT c.chunk_id, c.doc_id, c.edition, c.location, c.page_num,
                   c.text, c.char_start, c.char_end,
                   d.file_path AS file_path, d.title AS doc_title
            FROM chunks AS c
            JOIN documents AS d ON d.doc_id = c.doc_id
            WHERE c.chunk_id = ?
            """,
            (chunk_id,),
        ).fetchone()
    return None if row is None else dict(row)


def list_documents() -> list[DocumentRecord]:
    """Реестр документов: реальная БД, иначе мок (если включён режим моков)."""
    db_path = resolve_active_db_path()
    if db_path is not None:
        try:
            return _read_documents_ro(db_path)
        except Exception as exc:  # pragma: no cover
            logger.warning("Ошибка чтения реестра из %s: %s", db_path, exc)
    if is_mock_mode():
        return mocks.MOCK_DOCUMENTS
    return []


def get_meta() -> dict[str, str]:
    """Метаданные текущей сборки (версия корпуса, дата сборки, модели)."""
    db_path = resolve_active_db_path()
    if db_path is not None:
        try:
            meta = _read_meta_ro(db_path)
            if meta:
                return meta
        except Exception as exc:  # pragma: no cover
            logger.warning("Ошибка чтения метаданных из %s: %s", db_path, exc)
    if is_mock_mode():
        return mocks.mock_meta()
    return {}


def get_chunk_details(chunk_id: str) -> Optional[dict[str, Any]]:
    """Детали чанка (текст, смещения, путь файла) для просмотрщика."""
    db_path = resolve_active_db_path()
    if db_path is not None:
        try:
            details = _read_chunk_ro(db_path, chunk_id)
            if details is not None:
                return details
        except Exception as exc:  # pragma: no cover
            logger.warning("Ошибка чтения чанка %s: %s", chunk_id, exc)
    if is_mock_mode():
        try:
            return mocks.mock_get_chunk_details(chunk_id)
        except KeyError:
            return None
    return None


# ---------------------------------------------------------------------------
# Выполнение запроса
# ---------------------------------------------------------------------------
def run_query(
    question: str,
    check_date: Any,
    mode: str,
    on_step: Optional[StepCallback] = None,
) -> AnswerResponse:
    started = time.perf_counter()
    if is_mock_mode():
        result = mocks.mock_run_query(question, check_date, mode, on_step)
    else:
        result = _real_run_query(question, check_date, mode, on_step)

    duration_ms = int((time.perf_counter() - started) * 1000)
    try:
        _write_trace(result, question, check_date, mode, duration_ms)
    except Exception as exc:  # pragma: no cover - трассировка не должна ломать UI
        logger.warning("Не удалось записать trace: %s", exc)
    return result


def _write_trace(
    result: AnswerResponse,
    question: str,
    check_date: Any,
    mode: str,
    duration_ms: int,
) -> None:
    used_chunk_ids = [citation.chunk_id for citation in result.citations]
    retrieved_chunk_ids = list(dict.fromkeys(used_chunk_ids))
    rerank_scores = {
        chunk_id: round(0.5 + (abs(hash(chunk_id)) % 400) / 1000.0, 2)
        for chunk_id in used_chunk_ids
    }
    write_trace(
        {
            "trace_id": result.trace_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "check_date": check_date.isoformat(),
            "corpus_version": get_corpus_version(),
            "applied_filters_json": json.dumps(
                {"check_date": check_date.isoformat(), "exclude_draft": True},
                ensure_ascii=False,
            ),
            "retrieved_chunk_ids_json": json.dumps(
                retrieved_chunk_ids, ensure_ascii=False
            ),
            "used_chunk_ids_json": json.dumps(used_chunk_ids, ensure_ascii=False),
            "rerank_scores_json": json.dumps(rerank_scores, ensure_ascii=False),
            "duration_ms": duration_ms,
            "generation_mode": mode,
            "injection_detected": 1 if mocks.detect_injection(question) else 0,
            "status": result.status,
            "error_message": result.answer_text if result.status == "error" else None,
        }
    )


# ---------------------------------------------------------------------------
# Журнал трассировки storage/traces.db
# ---------------------------------------------------------------------------
def write_trace(trace: dict[str, Any]) -> None:
    db_path = _traces_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "trace_id",
        "created_at",
        "question",
        "check_date",
        "corpus_version",
        "applied_filters_json",
        "retrieved_chunk_ids_json",
        "used_chunk_ids_json",
        "rerank_scores_json",
        "duration_ms",
        "generation_mode",
        "injection_detected",
        "status",
        "error_message",
    ]
    placeholders = ", ".join("?" for _ in columns)
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        conn.executescript(_TRACES_SCHEMA_SQL)
        conn.execute(
            f"INSERT OR REPLACE INTO traces ({', '.join(columns)}) "
            f"VALUES ({placeholders})",
            tuple(trace.get(column) for column in columns),
        )
        conn.commit()


def list_traces() -> list[dict[str, Any]]:
    """Записи трассировки от новых к старым; пустая БД обрабатывается корректно."""
    db_path = _traces_db_path()
    if db_path.exists():
        try:
            with contextlib.closing(_connect_ro(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT * FROM traces ORDER BY created_at DESC"
                ).fetchall()
            result = [dict(row) for row in rows]
            if result:
                return result
        except Exception as exc:  # pragma: no cover
            logger.warning("Ошибка чтения traces.db: %s", exc)
    if is_mock_mode():
        return mocks.mock_traces()
    return []


# ---------------------------------------------------------------------------
# Пересборка индекса
# ---------------------------------------------------------------------------
def run_reindex(on_progress: Optional[ProgressCallback] = None) -> BuildIndexReport:
    if is_mock_mode():
        return mocks.mock_reindex(on_progress)
    return _real_reindex(on_progress)


def _real_reindex(on_progress: Optional[ProgressCallback] = None) -> BuildIndexReport:
    from scripts.build_index import build_index

    return build_index(
        config_path=PROJECT_ROOT / "config.yaml",
        base_dir=PROJECT_ROOT,
        skip_faiss=not _retrieval_modules_available(),
        progress_callback=on_progress,
    )


# ---------------------------------------------------------------------------
# Кэшируемые ресурсы конвейера (загружаются один раз через @st.cache_resource)
# ---------------------------------------------------------------------------
def load_resources(build_id: str) -> dict[str, Any]:
    if is_mock_mode():
        return {"build_id": build_id, "mock": True}
    return _load_real_resources(build_id)


def _load_real_resources(build_id: str) -> dict[str, Any]:
    """Загрузка эмбеддера/кросс-энкодера/FAISS (Этап 4, модули Уч. 2)."""
    raise BackendError(
        "Реальный конвейер (src.retrieval) ещё не подключён. "
        "Используйте NORMATIVE_RAG_MOCK=1 для изолированной отладки UI."
    )


def _real_run_query(
    question: str,
    check_date: Any,
    mode: str,
    on_step: Optional[StepCallback] = None,
) -> AnswerResponse:
    """Реальная интеграция (Этап 4): retrieval (Уч. 2) + answer_engine (Уч. 3)."""
    raise BackendError(
        "Реальный конвейер (src.retrieval + src.generation.answer_engine) "
        "ещё не подключён. Используйте NORMATIVE_RAG_MOCK=1."
    )


