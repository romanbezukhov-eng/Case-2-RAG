"""Сквозные проверки retrieval с настоящими SQLite и FAISS."""

import sqlite3
from contextlib import closing
from datetime import date
from unittest.mock import Mock

import numpy as np
import pytest

from src.config import AppConfig, RetrievalConfig
from src.contracts import QueryRequest, RetrievedChunk
from src.ingestion.database import FAISS_INDEX_FILENAME, NORMATIVE_DB_FILENAME
from src.retrieval import vector_store
from src.retrieval.embedder import Embedder
from src.retrieval.pipeline import RetrievalPipeline
from src.retrieval.reranker import Reranker
from tests.test_hybrid_search import build_dir


CURRENT_DATE = date(2026, 5, 1)


@pytest.fixture
def embedder():
    mock = Mock(spec=Embedder)
    mock.encode_query.return_value = np.array([1, 0], dtype=np.float32)
    return mock


@pytest.fixture
def reranker():
    return Mock(spec=Reranker)


def test_complete_pipeline_two_dates_and_reused_components(build_dir, embedder, reranker, monkeypatch):
    config = AppConfig(retrieval=RetrievalConfig(top_k_final=1))
    loader = Mock(wraps=vector_store.load_faiss_index)
    monkeypatch.setattr(vector_store, "load_faiss_index", loader)
    pipeline = RetrievalPipeline(build_dir, config, embedder=embedder, reranker=reranker)

    def rank(question, candidates):
        scores = {"rate-chunk": 0.9, "current-chunk": 0.7, "archive-chunk": 0.6}
        ranked = sorted(candidates, key=lambda item: -scores[item.chunk.chunk_id])
        return [
            item.model_copy(update={"rerank_score": scores[item.chunk.chunk_id]})
            for item in ranked[:config.retrieval.top_k_final]
        ]

    reranker.rerank.side_effect = rank
    question = "ликвидность"
    [result] = pipeline.search(QueryRequest(question=question, check_date=CURRENT_DATE))
    [historical] = pipeline.search(QueryRequest(question=question, check_date=date(2025, 5, 1)))
    assert result.chunk.chunk_id == "rate-chunk" and result.rerank_score == 0.9
    assert (historical.chunk.chunk_id, historical.doc.status) == ("archive-chunk", "archived")
    assert historical.doc.effective_to == date(2025, 12, 31)
    assert historical.chunk.text == "ликвидность"

    rerank_question, candidates = reranker.rerank.call_args_list[0].args
    assert rerank_question == question
    assert [item.chunk.chunk_id for item in candidates] == ["current-chunk", "rate-chunk"]
    first, second = candidates
    assert first.chunk.doc_id == first.doc.doc_id == second.doc.doc_id == "current"
    assert (first.chunk.text, first.chunk.location, first.chunk.page_num) == ("ликвидность", "стр. 1", 1)
    assert (first.doc.title, first.doc.file_path, first.doc.edition) == ("Инструкция", "test.txt", "current")
    assert first.doc.effective_from == date(2026, 1, 1)
    with closing(sqlite3.connect(build_dir / NORMATIVE_DB_FILENAME)) as conn:
        (bm25,) = conn.execute(
            """
            SELECT bm25(chunks_fts) FROM chunks_fts
            WHERE chunks_fts MATCH ? AND chunk_id = ?
            """,
            (question, first.chunk.chunk_id),
        ).fetchone()
    assert first.lexical_score == bm25
    assert first.vector_score == pytest.approx(0.6)
    assert second.lexical_score == second.vector_score == 0.0
    assert isinstance(result, RetrievedChunk)
    assert RetrievedChunk.model_validate(result.model_dump()) == result
    loader.assert_called_once_with(build_dir / FAISS_INDEX_FILENAME)
    assert embedder.encode_query.call_count == reranker.rerank.call_count == 2


def test_empty_result_skips_both_models(build_dir, embedder, reranker):
    pipeline = RetrievalPipeline(build_dir, AppConfig(), embedder=embedder, reranker=reranker)
    assert pipeline.search(QueryRequest(question="ликвидность", check_date=date(2022, 1, 1))) == []
    embedder.encode_query.assert_not_called()
    reranker.rerank.assert_not_called()


@pytest.mark.parametrize(
    ("chunk_id", "message"),
    [
        ("archive-chunk", "Конфликт doc_id"),
        ("missing-chunk", "В SQLite отсутствует чанк"),
    ],
)
def test_inconsistent_fts_identifiers_raise_before_reranking(build_dir, embedder, reranker, chunk_id, message):
    with closing(sqlite3.connect(build_dir / NORMATIVE_DB_FILENAME)) as conn, conn:
        conn.execute(
            "INSERT INTO chunks_fts (chunk_id, doc_id, text) VALUES (?, ?, ?)",
            (chunk_id, "current", "капитал"),
        )
    pipeline = RetrievalPipeline(
        build_dir, AppConfig(), embedder=embedder, reranker=reranker
    )
    with pytest.raises(ValueError, match=message):
        pipeline.search(QueryRequest(question="капитал", check_date=CURRENT_DATE))
    reranker.rerank.assert_not_called()


def test_inconsistent_index_raises_during_construction(build_dir, embedder, reranker):
    vector_store.build_and_save_faiss_index(
        np.eye(2, dtype=np.float32), build_dir / FAISS_INDEX_FILENAME
    )
    with pytest.raises(ValueError, match="Количество векторов"):
        RetrievalPipeline(build_dir, AppConfig(), embedder=embedder, reranker=reranker)
