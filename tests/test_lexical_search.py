"""Проверки лексического поиска на схеме БД корпуса."""

import sqlite3
from contextlib import closing
from datetime import date

import pytest

from src.config import RetrievalConfig
from src.ingestion.database import SCHEMA_SQL
from src.retrieval.hybrid_search import search_lexical


CHECK_DATE = date(2026, 5, 1)


@pytest.fixture
def corpus_db():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.executemany(
            """
            INSERT INTO documents (
                doc_id, title, topic, source, file_path, pub_date, edition,
                status, effective_from, effective_to
            ) VALUES (?, 'Инструкция', 'Риски', 'Банк России', 'test.pdf',
                      '2022-01-01', 'Редакция', ?, ?, ?)
            """,
            [
                ("current", "active", "2026-01-01", None),
                ("archive", "archived", "2023-01-01", "2025-12-31"),
                ("future", "active", "2027-01-01", None),
                ("draft", "draft", "2026-01-01", None),
            ],
        )
        conn.executemany(
            "INSERT INTO chunks_fts (chunk_id, doc_id, text) VALUES (?, ?, ?)",
            [
                ("strong", "current", "ликвидность ликвидность ликвидность"),
                ("weak", "current", "ликвидность банка оценивается по нормативам"),
                ("rate", "current", "процентная ставка"),
                ("operator", "current", "Сокращение NEAR"),
                ("archive", "archive", "ликвидность"),
                ("future", "future", "ликвидность"),
                ("draft", "draft", "ликвидность"),
            ],
        )
        yield conn


def test_russian_text_and_bm25_order(corpus_db):
    hits = search_lexical(corpus_db, "ЛИКВИДНОСТЬ", CHECK_DATE, RetrievalConfig())
    assert [hit.chunk_id for hit in hits] == ["strong", "weak"]
    assert {hit.doc_id for hit in hits} == {"current"}
    assert hits[0].lexical_score < hits[1].lexical_score < 0


def test_terms_are_combined_with_or(corpus_db):
    hits = search_lexical(corpus_db, "ликвидность ставка", CHECK_DATE, RetrievalConfig())
    assert {hit.chunk_id for hit in hits} == {"strong", "weak", "rate"}


def test_document_filter_is_applied_before_configured_limit(corpus_db):
    # Для терма «нормативам» добавляем более релевантные совпадения во все
    # исключаемые редакции и проверяем их BM25 непосредственно в SQLite.
    corpus_db.executemany(
        "INSERT INTO chunks_fts VALUES (?, ?, ?)",
        [(doc, doc, "нормативам") for doc in ("archive", "future", "draft")],
    )
    unrestricted = corpus_db.execute(
        """
        SELECT doc_id, bm25(chunks_fts)
        FROM chunks_fts
        WHERE chunks_fts MATCH ?
        ORDER BY 2
        """,
        ("нормативам",),
    ).fetchall()
    assert {doc_id for doc_id, _ in unrestricted[:3]} == {"archive", "future", "draft"}
    assert unrestricted[2][1] < unrestricted[3][1]

    config = RetrievalConfig(top_k_lexical=1)
    hits = search_lexical(corpus_db, "нормативам", CHECK_DATE, config)
    assert [hit.chunk_id for hit in hits] == ["weak"]
    hits = search_lexical(corpus_db, "ликвидность", CHECK_DATE, config)
    assert [hit.chunk_id for hit in hits] == ["strong"]


def test_archived_edition_is_searchable_on_historical_date(corpus_db):
    hits = search_lexical(corpus_db, "ликвидность", date(2025, 5, 1), RetrievalConfig())
    assert [hit.doc_id for hit in hits] == ["archive"]


@pytest.mark.parametrize("question", ["", "  ", '*"():+-^', "несовпадение"])
def test_empty_result(corpus_db, question):
    assert search_lexical(corpus_db, question, CHECK_DATE, RetrievalConfig()) == []


def test_no_allowed_documents(corpus_db):
    assert search_lexical(corpus_db, "ликвидность", date(2022, 1, 1), RetrievalConfig()) == []


def test_fts_syntax_is_treated_as_literal_terms(corpus_db):
    question = 'NEAR("ликвидность"*, ^ставка) NOT text:(несовпадение) OR AND'
    hits = search_lexical(corpus_db, question, CHECK_DATE, RetrievalConfig())
    assert {hit.chunk_id for hit in hits} == {"strong", "weak", "rate", "operator"}
    assert search_lexical(corpus_db, "ликвид*", CHECK_DATE, RetrievalConfig()) == []


def test_decomposed_cyrillic_query_is_normalized(corpus_db):
    corpus_db.execute(
        "INSERT INTO chunks_fts VALUES (?, ?, ?)", ("iodine", "current", "йод")
    )
    hits = search_lexical(corpus_db, "и\u0306од", CHECK_DATE, RetrievalConfig())
    assert [hit.chunk_id for hit in hits] == ["iodine"]
