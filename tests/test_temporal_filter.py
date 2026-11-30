"""Проверки темпоральной фильтрации на схеме БД корпуса."""

import sqlite3
from contextlib import closing
from datetime import date

import pytest

from src.contracts import DocumentRecord
from src.ingestion.database import SCHEMA_SQL
from src.retrieval.hybrid_search import get_allowed_doc_ids


@pytest.fixture
def corpus_db():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(SCHEMA_SQL)
        old_edition = DocumentRecord(
            doc_id="instruction_old",
            title="Инструкция Банка России",
            topic="liquidity_risk",
            source="Банк России",
            file_path="instruction_old.pdf",
            pub_date=date(2022, 12, 1),
            edition="Редакция 2023 года",
            status="archived",
            effective_from=date(2023, 1, 1),
            effective_to=date(2025, 12, 31),
        )
        new_edition = DocumentRecord(
            doc_id="instruction_new",
            title=old_edition.title,
            topic=old_edition.topic,
            source=old_edition.source,
            file_path="instruction_new.pdf",
            pub_date=date(2025, 10, 1),
            edition="Редакция 2026 года",
            status="active",
            effective_from=date(2026, 1, 1),
        )
        draft = new_edition.model_copy(
            update={"doc_id": "instruction_draft", "status": "draft"},
        )
        conn.executemany(
            """
            INSERT INTO documents (
                doc_id, title, topic, source, file_path,
                pub_date, edition, status, effective_from, effective_to
            ) VALUES (
                :doc_id, :title, :topic, :source, :file_path,
                :pub_date, :edition, :status, :effective_from, :effective_to
            )
            """,
            [doc.model_dump(mode="json") for doc in (old_edition, new_edition, draft)],
        )
        yield conn


@pytest.mark.parametrize(
    ("check_date", "expected_ids"),
    [
        pytest.param(date(2023, 5, 1), {"instruction_old"}, id="archived-edition"),
        pytest.param(date(2026, 5, 1), {"instruction_new"}, id="new-edition-without-draft"),
        pytest.param(date(2025, 11, 1), {"instruction_old"}, id="published-but-not-effective"),
        pytest.param(date(2023, 1, 1), {"instruction_old"}, id="inclusive-start"),
        pytest.param(date(2025, 12, 31), {"instruction_old"}, id="inclusive-end"),
        pytest.param(date(2026, 1, 1), {"instruction_new"}, id="first-day-of-new-edition"),
        pytest.param(date(2100, 1, 1), {"instruction_new"}, id="no-end-date"),
        pytest.param(date(2022, 12, 31), set(), id="no-matches"),
    ],
)
def test_get_allowed_doc_ids(
    corpus_db: sqlite3.Connection, check_date: date, expected_ids: set[str]
) -> None:
    assert get_allowed_doc_ids(corpus_db, check_date) == expected_ids
