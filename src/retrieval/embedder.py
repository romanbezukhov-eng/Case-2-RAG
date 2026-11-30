"""Локальная векторизация документов и запросов на CPU."""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray


_DIMENSIONS = {"e5": 384, "rubert": 312}


class Embedder:
    """Загружает одну локальную модель и переиспользует её для векторизации."""

    def __init__(
        self,
        model_path: str | Path,
        embedder_type: Literal["e5", "rubert"],
        *,
        batch_size: int = 32,
    ) -> None:
        if embedder_type not in _DIMENSIONS:
            raise ValueError(f"Неизвестный тип эмбеддера: {embedder_type!r}")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size должен быть положительным целым числом")
        if isinstance(model_path, str) and not model_path.strip():
            raise ValueError("Укажите путь к локальной директории модели")
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir() or not any(path.iterdir()):
            raise FileNotFoundError(f"Локальные файлы модели отсутствуют: {path}")

        self._dimension = _DIMENSIONS[embedder_type]
        self._batch_size = batch_size
        self._passage_prefix = "passage: " if embedder_type == "e5" else ""
        self._query_prefix = "query: " if embedder_type == "e5" else ""

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Для загрузки эмбеддера требуется установленный Sentence Transformers") from exc

        try:
            self._model = SentenceTransformer(str(path), device="cpu", local_files_only=True)
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f"Не удалось загрузить локальную модель из {path}: {exc}") from exc

    def encode_passages(self, passages: Sequence[str]) -> NDArray[np.float32]:
        """Возвращает матрицу (число фрагментов, размерность) в исходном порядке."""
        if not isinstance(passages, Sequence) or isinstance(passages, (str, bytes, bytearray)):
            raise TypeError("passages должен быть последовательностью строк")
        return self._encode(passages, self._passage_prefix)

    def encode_query(self, question: str) -> NDArray[np.float32]:
        """Возвращает одномерный вектор запроса."""
        return self._encode((question,), self._query_prefix)[0]

    def _encode(self, texts: Sequence[str], prefix: str) -> NDArray[np.float32]:
        prepared = []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Каждый текст для векторизации должен быть непустой строкой")
            prepared.append(prefix + text)
        if not prepared:
            return np.empty((0, self._dimension), dtype=np.float32)

        vectors = np.asarray(
            self._model.encode(
                prepared,
                batch_size=self._batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                prompt="",
            )
        )
        expected_shape = (len(prepared), self._dimension)
        if vectors.shape != expected_shape:
            raise ValueError(f"Ожидалась форма эмбеддингов {expected_shape}, получена {vectors.shape}")
        if vectors.dtype.kind not in "fiu" or not np.isfinite(vectors).all():
            raise ValueError("Эмбеддинги должны состоять из конечных вещественных чисел")

        vectors = vectors.astype(np.float64, copy=False)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("L2-нормы эмбеддингов должны быть конечными и ненулевыми")
        return np.ascontiguousarray(vectors / norms, dtype=np.float32)
