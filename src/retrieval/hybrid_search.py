"""Темпоральная фильтрация документов перед поиском (FR-3)."""

import sqlite3
from datetime import date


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
