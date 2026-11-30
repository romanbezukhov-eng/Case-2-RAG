"""Проверки FAISS и соответствия позиций векторов данным ingestion."""

import json
import sqlite3
from contextlib import closing
from datetime import date

import faiss
import numpy as np
import pytest

from src.contracts import ChunkRecord, DocumentRecord
from src.ingestion.database import FAISS_INDEX_FILENAME, FAISS_MAP_FILENAME, save_build_to_database
from src.retrieval.vector_store import build_and_save_faiss_index, load_faiss_index, search_faiss


@pytest.fixture
def embeddings():
    return np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)


@pytest.fixture
def index(tmp_path, embeddings):
    path = tmp_path / FAISS_INDEX_FILENAME
    assert build_and_save_faiss_index(embeddings, path) == 3
    return load_faiss_index(path)


def test_index_preserves_vector_positions_and_search_order(index, embeddings):
    assert isinstance(index, faiss.IndexFlatIP)
    np.testing.assert_array_equal(index.reconstruct_n(), embeddings)
    hits = search_faiss(index, embeddings[0], np.array([2, 0, 1], dtype=np.int64), 3)
    assert [i for i, _ in hits] == [0, 1, 2]
    assert [score for _, score in hits] == pytest.approx([1.0, 0.6, 0.0])


def test_filter_applies_before_top_k_and_drops_missing_ids(index, embeddings):
    allowed = np.array([1], dtype=np.int64)
    for top_k in (1, 3):
        hits = search_faiss(index, embeddings[:1], allowed, top_k)
        assert [i for i, _ in hits] == [1]
        assert hits[0][1] == pytest.approx(0.6)


def test_empty_allowed_ids_skip_faiss(index, embeddings, monkeypatch):
    def unexpected_search(*args, **kwargs):
        pytest.fail("При пустом наборе ID вызван FAISS")

    monkeypatch.setattr(index, "search", unexpected_search)
    assert search_faiss(index, embeddings[0], np.array([], dtype=np.int64), 3) == []


def test_selector_failure_does_not_fall_back_to_unfiltered_search(index, embeddings, monkeypatch):
    def broken_selector(*args, **kwargs):
        raise RuntimeError("selector failed")

    def unexpected_search(*args, **kwargs):
        pytest.fail("После ошибки селектора вызван поиск")

    monkeypatch.setattr(faiss, "IDSelectorBatch", broken_selector)
    monkeypatch.setattr(index, "search", unexpected_search)
    with pytest.raises(RuntimeError, match="selector failed"):
        search_faiss(index, embeddings[0], np.array([1], dtype=np.int64), 1)


@pytest.mark.parametrize(
    ("vectors", "error", "message"),
    [
        (np.array([[1, 0]], dtype=np.float64), TypeError, "float32"),
        (np.array([1, 0], dtype=np.float32), ValueError, "формы"),
        (np.empty((0, 2), dtype=np.float32), ValueError, "непустая"),
        (np.empty((1, 0), dtype=np.float32), ValueError, "непустая"),
        (np.array([[np.nan, 0]], dtype=np.float32), ValueError, "конечные"),
        (np.array([[np.inf, 0]], dtype=np.float32), ValueError, "конечные"),
        (np.array([[0, 0]], dtype=np.float32), ValueError, "L2"),
        (np.array([[2, 0]], dtype=np.float32), ValueError, "L2"),
    ],
)
def test_invalid_embeddings_are_rejected(tmp_path, vectors, error, message):
    path = tmp_path / FAISS_INDEX_FILENAME
    with pytest.raises(error, match=message):
        build_and_save_faiss_index(vectors, path)
    assert not path.exists()


@pytest.mark.parametrize("query", [np.array([1, 0, 0], dtype=np.float32), np.eye(2, dtype=np.float32)])
def test_invalid_query_shape_is_rejected(index, query):
    with pytest.raises(ValueError, match="один вектор запроса размерности 2"):
        search_faiss(index, query, np.array([0], dtype=np.int64), 1)


@pytest.mark.parametrize("bad_id", [-1, 3])
def test_out_of_range_id_is_rejected(index, embeddings, bad_id):
    with pytest.raises(ValueError, match="вне диапазона"):
        search_faiss(index, embeddings[0], np.array([bad_id], dtype=np.int64), 1)


def test_load_rejects_other_index_types(tmp_path):
    path = tmp_path / FAISS_INDEX_FILENAME
    faiss.write_index(faiss.IndexFlatL2(2), str(path))
    with pytest.raises(ValueError, match="IndexFlatIP"):
        load_faiss_index(path)


def test_saved_index_positions_match_database_and_json(tmp_path, embeddings):
    document = DocumentRecord(
        doc_id="doc", title="Инструкция", topic="Риски", source="Банк России",
        file_path="test.pdf", pub_date=date(2025, 1, 1), edition="Первая",
        status="active", effective_from=date(2025, 1, 1),
    )
    chunk_ids = ["chunk-c", "chunk-a", "chunk-b"]
    chunks = [
        ChunkRecord(
            chunk_id=chunk_id, doc_id=document.doc_id, edition=document.edition,
            location="стр. 1", page_num=1, text=chunk_id, char_start=0, char_end=len(chunk_id),
        )
        for chunk_id in chunk_ids
    ]
    staging = tmp_path / "staging"
    db_path, _ = save_build_to_database(staging, [document], chunks, {})
    path = staging / FAISS_INDEX_FILENAME
    assert build_and_save_faiss_index(embeddings, path) == len(chunks)

    stored_map = json.loads((staging / FAISS_MAP_FILENAME).read_text(encoding="utf-8"))
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute("SELECT faiss_id, chunk_id FROM chunks ORDER BY faiss_id").fetchall()
    assert rows == list(enumerate(chunk_ids))
    assert stored_map == {str(i): chunk_id for i, chunk_id in rows}

    restored = load_faiss_index(path)
    for i, chunk_id in rows:
        [(found_id, score)] = search_faiss(restored, embeddings[i], np.arange(3, dtype=np.int64), 1)
        assert found_id == i
        assert stored_map[str(found_id)] == chunk_id
        assert score == pytest.approx(1.0)
