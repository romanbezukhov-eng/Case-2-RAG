"""Проверки FR-6 с мок-моделью CrossEncoder."""

import builtins
import os
import sys
from datetime import date
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest

from src.config import ModelsConfig, RetrievalConfig
from src.contracts import ChunkRecord, DocumentRecord, RetrievedChunk
from src.retrieval.reranker import Reranker


@pytest.fixture
def model_path(tmp_path):
    path = tmp_path / ModelsConfig().reranker_path
    path.mkdir(parents=True)
    (path / "model.safetensors").touch()
    return path


@pytest.fixture
def loader(monkeypatch):
    module = ModuleType("sentence_transformers")
    module.CrossEncoder = Mock()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    return module.CrossEncoder


@pytest.fixture
def candidates():
    doc = DocumentRecord(
        doc_id="doc", title="Инструкция", topic="Ликвидность", source="Банк России",
        file_path="test.txt", pub_date=date(2025, 1, 1), edition="Первая",
        status="active", effective_from=date(2025, 2, 1),
    )
    return [
        RetrievedChunk(
            doc=doc,
            chunk=ChunkRecord(
                chunk_id=chunk_id, doc_id=doc.doc_id, edition=doc.edition, location="п. 1",
                page_num=1, text=f"Текст {chunk_id}", char_start=10, char_end=17,
            ),
            lexical_score=-0.1 * i,
            vector_score=0.1 * i,
        )
        for i, chunk_id in enumerate("fdbcae", start=1)
    ]


def test_local_load_batches_raw_logits_and_reuses_model(monkeypatch, model_path, loader, candidates):
    original_import = builtins.__import__

    def check_offline_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            assert os.environ["HF_HUB_OFFLINE"] == "1"
            assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", check_offline_import)
    raw_logits = np.array([-1000.0, 0.0, 0.5, 2.0, 2.0, 1000.0])
    predict = loader.return_value.predict

    def predict_with_activation(pairs, *, activation_fn, **kwargs):
        activated = activation_fn(raw_logits)
        np.testing.assert_array_equal(activated, raw_logits)
        return activated

    predict.side_effect = predict_with_activation
    reranker = Reranker(model_path, RetrievalConfig(), batch_size=2)
    loader.assert_called_once_with(
        str(model_path.resolve()), device="cpu", local_files_only=True, max_length=512
    )
    with np.errstate(over="raise"):
        result = reranker.rerank("Какая норма?", candidates)

    assert predict.call_args.args == ([("Какая норма?", hit.chunk.text) for hit in candidates],)
    assert predict.call_args.kwargs["batch_size"] == 2
    assert predict.call_args.kwargs["apply_softmax"] is False
    assert predict.call_args.kwargs["convert_to_numpy"] is True
    assert [hit.chunk.chunk_id for hit in result] == list("eacbd")
    assert [hit.rerank_score for hit in result] == pytest.approx(
        [1.0, 0.88079707798, 0.88079707798, 0.62245933120, 0.5]
    )
    original = {hit.chunk.chunk_id: hit for hit in candidates}
    for hit in result:
        assert isinstance(hit, RetrievedChunk)
        assert RetrievedChunk.model_validate(hit.model_dump()) == hit
        assert hit.model_dump(exclude={"rerank_score"}) == original[hit.chunk.chunk_id].model_dump(
            exclude={"rerank_score"}
        )
    assert all(hit.rerank_score == 0.0 for hit in candidates)
    assert reranker.rerank("Другой вопрос?", candidates) == result
    assert predict.call_count == 2
    loader.assert_called_once()


def test_single_column_output_extremes_and_configured_limit(model_path, loader, candidates):
    loader.return_value.predict.return_value = np.array([[-1000.0], [1000.0]])
    reranker = Reranker(model_path, RetrievalConfig(top_k_final=2))
    with np.errstate(over="raise"):
        assert [hit.rerank_score for hit in reranker.rerank("Вопрос?", candidates[:2])] == [1.0, 0.0]


def test_empty_list_skips_inference(model_path, loader):
    assert Reranker(model_path, RetrievalConfig()).rerank("Вопрос?", []) == []
    loader.return_value.predict.assert_not_called()


@pytest.mark.parametrize(
    ("logits", "message"),
    [
        (0.0, "форма"),
        ([0.0, 1.0], "форма"),
        ([[0.0, 1.0]], "форма"),
        ([float("nan")], "конечными"),
        ([float("inf")], "конечными"),
        (["0.0"], "вещественными"),
        ([1j], "вещественными"),
    ],
)
def test_invalid_model_predictions(model_path, loader, candidates, logits, message):
    loader.return_value.predict.return_value = logits
    with pytest.raises(ValueError, match=message):
        Reranker(model_path, RetrievalConfig()).rerank("Вопрос?", candidates[:1])


def test_missing_local_weights(tmp_path, loader):
    for path in (tmp_path, tmp_path / "missing"):
        with pytest.raises(FileNotFoundError, match="Локальные файлы реранкера отсутствуют"):
            Reranker(path, RetrievalConfig())
    loader.assert_not_called()


def test_local_load_error_reports_path_and_cause(model_path, loader):
    loader.side_effect = OSError("не найдены веса")
    with pytest.raises(RuntimeError, match="mMiniLM.*не найдены веса"):
        Reranker(model_path, RetrievalConfig())
    loader.assert_called_once()


def test_inference_error_propagates(model_path, loader, candidates):
    loader.return_value.predict.side_effect = RuntimeError("inference failed")
    with pytest.raises(RuntimeError, match="inference failed"):
        Reranker(model_path, RetrievalConfig()).rerank("Вопрос?", candidates[:1])
