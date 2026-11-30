"""Интеграция SQLite, FAISS и RRF на временной опубликованной сборке."""

import json
from datetime import date
from unittest.mock import Mock

import numpy as np
import pytest

from src.config import RetrievalConfig
from src.contracts import ChunkRecord, DocumentRecord, QueryRequest
from src.ingestion.database import (
    FAISS_INDEX_FILENAME,
    FAISS_MAP_FILENAME,
    publish_build_atomically,
    resolve_active_build_dir,
    save_build_to_database,
)
from src.retrieval.hybrid_search import HybridSearch
from src.retrieval.vector_store import build_and_save_faiss_index


CURRENT_DATE = date(2026, 5, 1)


@pytest.fixture
def build_dir(tmp_path):
    documents = [
        DocumentRecord(
            doc_id=doc_id, title="Инструкция", topic="Риски", source="Банк России",
            file_path="test.txt", pub_date=date(2022, 1, 1), edition=doc_id,
            status=status, effective_from=start, effective_to=end,
        )
        for doc_id, status, start, end in [
            ("archive", "archived", date(2023, 1, 1), date(2025, 12, 31)),
            ("current", "active", date(2026, 1, 1), None),
            ("future", "active", date(2027, 1, 1), None),
            ("draft", "draft", date(2026, 1, 1), None),
        ]
    ]
    chunks = [
        ChunkRecord(
            chunk_id=chunk_id, doc_id=doc_id, edition=doc_id, location="стр. 1",
            page_num=1, text=text, char_start=0, char_end=len(text),
        )
        for chunk_id, doc_id, text in [
            ("archive-chunk", "archive", "ликвидность"),
            ("rate-chunk", "current", "ставка"),
            ("future-chunk", "future", "ликвидность"),
            ("current-chunk", "current", "ликвидность"),
            ("draft-chunk", "draft", "ликвидность"),
        ]
    ]
    build_id = "test-build"
    staging = tmp_path / "staging" / build_id
    pointer = tmp_path / "active_pointer.json"
    save_build_to_database(staging, documents, chunks, {"build_id": build_id})
    vectors = np.array([[1, 0], [0, 1], [1, 0], [0.6, 0.8], [1, 0]], dtype=np.float32)
    build_and_save_faiss_index(vectors, staging / FAISS_INDEX_FILENAME)
    published = publish_build_atomically(staging, tmp_path / "builds", pointer, build_id, "1")
    assert resolve_active_build_dir(pointer) == published
    return published


@pytest.fixture
def embedder():
    return Mock(**{"encode_query.return_value": np.array([1, 0], dtype=np.float32)})


def test_vector_prefilter_and_faiss_id_mapping(build_dir, embedder):
    search = HybridSearch(build_dir, embedder, RetrievalConfig(top_k_vector=1))
    hits = search.search_vector(QueryRequest(question="ликвидность", check_date=CURRENT_DATE))
    [hit] = hits
    assert (hit.chunk_id, hit.doc_id) == ("current-chunk", "current")
    assert hit.vector_score == pytest.approx(0.6)
    embedder.encode_query.assert_called_once_with("ликвидность")


def test_rrf_and_two_dates_reuse_loaded_index(build_dir, embedder, monkeypatch):
    from src.retrieval import vector_store

    loader = Mock(wraps=vector_store.load_faiss_index)
    monkeypatch.setattr(vector_store, "load_faiss_index", loader)
    search = HybridSearch(build_dir, embedder, RetrievalConfig())
    current = search.search(QueryRequest(question="ликвидность", check_date=CURRENT_DATE))
    historical = search.search(QueryRequest(question="ликвидность", check_date=date(2025, 5, 1)))

    assert [(hit.chunk_id, hit.doc_id) for hit in current] == [
        ("current-chunk", "current"), ("rate-chunk", "current"),
    ]
    assert current[0].rrf_score == 2 / 61
    assert current[0].lexical_score < 0
    assert current[0].vector_score == pytest.approx(0.6)
    assert current[1].rrf_score == 1 / 62 and current[1].lexical_score == 0
    assert [hit.chunk_id for hit in historical] == ["archive-chunk"]
    assert historical[0].rrf_score == 2 / 61
    loader.assert_called_once_with(build_dir / FAISS_INDEX_FILENAME)
    assert embedder.encode_query.call_count == 2


def test_no_lexical_matches_preserves_vector_results(build_dir, embedder):
    search = HybridSearch(build_dir, embedder, RetrievalConfig(top_k_vector=1))
    [hit] = search.search(QueryRequest(question="несовпадение", check_date=CURRENT_DATE))
    assert hit.chunk_id == "current-chunk"
    assert hit.lexical_score == 0.0 and hit.rrf_score == 1 / 61


def test_lexical_results_when_vector_branch_is_disabled(build_dir, embedder):
    search = HybridSearch(build_dir, embedder, RetrievalConfig(top_k_vector=0))
    [hit] = search.search(QueryRequest(question="ликвидность", check_date=CURRENT_DATE))
    assert hit.chunk_id == "current-chunk"
    assert hit.vector_score == 0.0 and hit.rrf_score == 1 / 61
    embedder.encode_query.assert_not_called()


def test_no_allowed_documents_skip_embedding(build_dir, embedder):
    search = HybridSearch(build_dir, embedder, RetrievalConfig())
    request = QueryRequest(question="ликвидность", check_date=date(2022, 5, 1))
    assert search.search(request) == search.search_vector(request) == []
    embedder.encode_query.assert_not_called()


def test_incompatible_query_dimension_is_reported(build_dir, embedder):
    embedder.encode_query.return_value = np.array([1, 0, 0], dtype=np.float32)
    search = HybridSearch(build_dir, embedder, RetrievalConfig())
    with pytest.raises(ValueError, match="размерности 2"):
        search.search(QueryRequest(question="ликвидность", check_date=CURRENT_DATE))


def test_index_count_must_match_sqlite(build_dir, embedder):
    build_and_save_faiss_index(np.eye(2, dtype=np.float32), build_dir / FAISS_INDEX_FILENAME)
    with pytest.raises(ValueError, match="Количество векторов"):
        HybridSearch(build_dir, embedder, RetrievalConfig())
    embedder.encode_query.assert_not_called()


def test_mapping_must_match_sqlite_even_when_count_matches(build_dir, embedder):
    path = build_dir / FAISS_MAP_FILENAME
    mapping = json.loads(path.read_text(encoding="utf-8"))
    mapping["0"], mapping["1"] = mapping["1"], mapping["0"]
    path.write_text(json.dumps(mapping), encoding="utf-8")
    with pytest.raises(ValueError, match="faiss_id_map.json"):
        HybridSearch(build_dir, embedder, RetrievalConfig())


def test_db_build_id_must_match_directory(build_dir, embedder):
    other_dir = build_dir.rename(build_dir.with_name("other-build"))
    with pytest.raises(ValueError, match="build_id"):
        HybridSearch(other_dir, embedder, RetrievalConfig())


def test_index_from_another_directory_is_rejected(build_dir, embedder, tmp_path):
    path = build_dir / FAISS_INDEX_FILENAME
    foreign = path.rename(tmp_path / FAISS_INDEX_FILENAME)
    path.symlink_to(foreign)
    with pytest.raises(ValueError, match="в одном каталоге сборки"):
        HybridSearch(build_dir, embedder, RetrievalConfig())
