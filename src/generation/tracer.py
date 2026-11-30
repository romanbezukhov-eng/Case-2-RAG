"""Автономный журнал трассировки запросов storage/traces.db (FR-9).

Владелец: Участник 3.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

DEFAULT_TRACES_DB_PATH = "storage/traces.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    check_date TEXT NOT NULL,
    corpus_version TEXT NOT NULL,
    applied_filters_json TEXT NOT NULL,
    retrieved_chunk_ids_json TEXT NOT NULL,
    used_chunk_ids_json TEXT NOT NULL,
    rerank_scores_json TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    generation_mode TEXT NOT NULL,
    injection_detected INTEGER NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_status ON traces (status);
CREATE INDEX IF NOT EXISTS idx_traces_check_date ON traces (check_date);
CREATE INDEX IF NOT EXISTS idx_traces_created_at ON traces (created_at);
"""

_JSON_FIELDS = {
    "applied_filters_json": "applied_filters",
    "retrieved_chunk_ids_json": "retrieved_chunk_ids",
    "used_chunk_ids_json": "used_chunk_ids",
    "rerank_scores_json": "rerank_scores",
}


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


class Tracer:
    """Запись и чтение трассировок. Каждое обращение использует собственное соединение SQLite."""

    def __init__(self, db_path: Union[str, Path] = DEFAULT_TRACES_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._ensure_schema()

    @staticmethod
    def new_trace_id() -> str:
        return str(uuid.uuid4())

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA_SQL)
            conn.commit()

    def record(
        self,
        *,
        trace_id: str,
        question: str,
        check_date: Union[date, str],
        corpus_version: str,
        applied_filters: Optional[dict] = None,
        retrieved_chunk_ids: Optional[list[str]] = None,
        used_chunk_ids: Optional[list[str]] = None,
        rerank_scores: Optional[Union[dict, list]] = None,
        duration_ms: int = 0,
        generation_mode: str = "router_short_circuit",
        injection_detected: bool = False,
        status: str = "error",
        error_message: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> bool:
        """Вставляет запись (все 14 полей). Не бросает исключений: возвращает False при сбое записи."""
        check_date_str = check_date.isoformat() if isinstance(check_date, date) else str(check_date)
        row = (
            trace_id,
            created_at or datetime.now(timezone.utc).isoformat(),
            question,
            check_date_str,
            str(corpus_version),
            _dumps(applied_filters or {}),
            _dumps(retrieved_chunk_ids or []),
            _dumps(used_chunk_ids or []),
            _dumps(rerank_scores if rerank_scores is not None else {}),
            int(duration_ms),
            generation_mode,
            1 if injection_detected else 0,
            status,
            error_message,
        )
        try:
            with closing(self._connect()) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO traces (trace_id, created_at, question, check_date, corpus_version, "
                    "applied_filters_json, retrieved_chunk_ids_json, used_chunk_ids_json, rerank_scores_json, "
                    "duration_ms, generation_mode, injection_detected, status, error_message) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    row,
                )
                conn.commit()
            return True
        except Exception:  # запись журнала не должна ронять конвейер
            logger.exception("Не удалось записать трассировку %s", trace_id)
            return False

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["injection_detected"] = bool(data["injection_detected"])
        for raw_key, parsed_key in _JSON_FIELDS.items():
            try:
                data[parsed_key] = json.loads(data[raw_key])
            except (TypeError, ValueError):
                data[parsed_key] = None
        return data

    def query_traces(
        self,
        status: Optional[str] = None,
        check_date: Optional[Union[date, str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM traces"
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if check_date:
            clauses.append("check_date = ?")
            params.append(check_date.isoformat() if isinstance(check_date, date) else str(check_date))
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([int(limit), int(offset)])
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_trace_by_id(self, trace_id: str) -> Optional[dict[str, Any]]:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
        return self._row_to_dict(row) if row else None
