"""Проверки локального эмбеддера без установки ML-библиотек."""

import builtins
import os
import sys
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.build_index import _default_vector_builder
from src.config import AppConfig, ModelsConfig
from src.contracts import ChunkRecord
from src.retrieval.embedder import Embedder
from src.retrieval.vector_store import load_faiss_index, search_faiss


@pytest.fixture
def model_path(tmp_path):
    path = tmp_path / "checkpoint"
    path.mkdir()
    (path / "model.safetensors").touch()
    return path


@pytest.fixture
def loader(monkeypatch):
    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = Mock()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    return module.SentenceTransformer


@pytest.mark.parametrize(
    ("embedder_type", "dimension", "passage_prefix", "query_prefix"),
    [("e5", 384, "passage: ", "query: "), ("rubert", 312, "", "")],
)
def test_local_loading_prefixes_and_normalized_ordered_batches(
    monkeypatch, model_path, loader, embedder_type, dimension, passage_prefix, query_prefix
):
    original_import = builtins.__import__

    def check_offline_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            assert os.environ["HF_HUB_OFFLINE"] == "1"
            assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", check_offline_import)
    encode = loader.return_value.encode
    encode.side_effect = lambda texts, **kwargs: 7.0 * np.eye(len(texts), dimension)
    embedder = Embedder(model_path, embedder_type, batch_size=2)
    loader.assert_called_once_with(str(model_path.resolve()), device="cpu", local_files_only=True)

    passages = ["Третий текст", "Первый", "Второй"]
    result = embedder.encode_passages(passages)
    encode.assert_called_once_with(
        [passage_prefix + text for text in passages],
        batch_size=2,
        convert_to_numpy=True,
        normalize_embeddings=True,
        prompt="",
    )
    assert result.shape == (3, dimension)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result.argmax(axis=1), [0, 1, 2])
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1)

    query = embedder.encode_query("Какой норматив?")
    assert encode.call_args.args == ([query_prefix + "Какой норматив?"],)
    assert query.shape == (dimension,)
    assert query.dtype == np.float32
    assert np.linalg.norm(query) == pytest.approx(1)
    loader.assert_called_once()


def test_empty_batch_and_invalid_inputs_skip_inference(model_path, loader):
    embedder = Embedder(model_path, "e5")
    result = embedder.encode_passages([])
    assert result.shape == (0, 384) and result.dtype == np.float32
    with pytest.raises(TypeError, match="последовательностью"):
        embedder.encode_passages("Отдельная строка")
    for invalid in (" ", None, 1):
        with pytest.raises(ValueError, match="непустой строкой"):
            embedder.encode_passages(["Документ", invalid])
        with pytest.raises(ValueError, match="непустой строкой"):
            embedder.encode_query(invalid)
    loader.return_value.encode.assert_not_called()


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        (np.ones((1, 312)), "форм"),
        (np.ones((2, 384)), "форм"),
        (np.ones(384), "форм"),
        (np.full((1, 384), np.nan), "конечных"),
        (np.full((1, 384), np.inf), "конечных"),
        (np.ones((1, 384), dtype=complex), "вещественных"),
        (np.zeros((1, 384)), "ненулевыми"),
    ],
)
def test_invalid_model_outputs(model_path, loader, vectors, message):
    loader.return_value.encode.return_value = vectors
    with pytest.raises(ValueError, match=message):
        Embedder(model_path, "e5").encode_query("Запрос")


def test_missing_or_empty_model_directory_is_reported(tmp_path, loader):
    for path in (tmp_path / "missing", tmp_path):
        with pytest.raises(FileNotFoundError, match="Локальные файлы модели отсутствуют"):
            Embedder(path, "e5")
    loader.assert_not_called()


def test_failed_local_load_reports_path_without_retry(model_path, loader):
    loader.side_effect = OSError("отсутствуют веса")
    with pytest.raises(RuntimeError, match="checkpoint.*отсутствуют веса"):
        Embedder(model_path, "rubert")
    loader.assert_called_once()


def test_missing_sentence_transformers_is_reported_at_construction(model_path, loader, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="требуется установленный Sentence Transformers"):
        Embedder(model_path, "e5")


@pytest.mark.parametrize("options", [{"embedder_type": "unknown"}, {"batch_size": 0}])
def test_invalid_settings(model_path, loader, options):
    with pytest.raises(ValueError):
        Embedder(model_path=model_path, **({"embedder_type": "e5"} | options))
    loader.assert_not_called()


def test_build_index_and_vector_store_integration(tmp_path, model_path, loader):
    loader.return_value.encode.side_effect = lambda texts, **kwargs: 3.0 * np.eye(len(texts), 384)
    chunk = ChunkRecord(
        chunk_id="chunk", doc_id="doc", edition="Первая", location="стр. 1",
        page_num=1, text="Норматив", char_start=0, char_end=8,
    )
    config = AppConfig(models=ModelsConfig(embedder_path=str(model_path), embedder_type="e5"))
    assert _default_vector_builder([chunk], tmp_path, config) == 1

    index = load_faiss_index(tmp_path / "index.faiss")
    query = Embedder(model_path, "e5").encode_query("Запрос")
    assert search_faiss(index, query, np.array([0], dtype=np.int64), 2) == [(0, 1.0)]
