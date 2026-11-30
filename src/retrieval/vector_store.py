"""Хранение нормализованных векторов и поиск по разрешённым ID в FAISS."""

from pathlib import Path

import faiss
import numpy as np
from numpy.typing import NDArray


def _validate_vectors(vectors: NDArray[np.float32]) -> None:
    if not isinstance(vectors, np.ndarray) or vectors.dtype != np.float32:
        raise TypeError("Векторы должны быть массивом NumPy с dtype float32")
    if vectors.ndim != 2 or not all(vectors.shape):
        raise ValueError("Ожидается непустая матрица векторов формы (n, dim)")
    if not np.isfinite(vectors).all():
        raise ValueError("Векторы должны содержать только конечные числа")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    if not np.allclose(norms, 1.0, rtol=0, atol=1e-5):
        raise ValueError("Каждый вектор должен быть L2-нормализован")


def build_and_save_faiss_index(
    embeddings: NDArray[np.float32], faiss_path: str | Path
) -> int:
    """Записывает IndexFlatIP по заданному пути и возвращает число векторов.

    Строка i должна соответствовать чанку с faiss_id=i в сборке ingestion.
    """
    _validate_vectors(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(faiss_path))
    return int(index.ntotal)


def load_faiss_index(faiss_path: str | Path) -> faiss.IndexFlatIP:
    """Загружает доверенный файл индекса из выбранной сборки."""
    index = faiss.read_index(str(faiss_path))
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError("Ожидается индекс FAISS типа IndexFlatIP")
    return index


def search_faiss(
    index: faiss.IndexFlatIP,
    query: NDArray[np.float32],
    valid_ids: NDArray[np.int64],
    top_k: int,
) -> list[tuple[int, float]]:
    """Ищет один запрос и возвращает пары (faiss_id, cosine similarity)."""
    if not isinstance(valid_ids, np.ndarray) or valid_ids.dtype != np.int64:
        raise TypeError("valid_ids должен быть массивом NumPy с dtype int64")
    if valid_ids.ndim != 1:
        raise ValueError("valid_ids должен быть одномерным массивом")
    if valid_ids.size == 0 or top_k <= 0:
        return []
    if valid_ids.min() < 0 or valid_ids.max() >= index.ntotal:
        raise ValueError("valid_ids содержит идентификатор вне диапазона индекса")

    if isinstance(query, np.ndarray) and query.ndim == 1:
        query = query.reshape(1, -1)
    _validate_vectors(query)
    if query.shape != (1, index.d):
        raise ValueError(f"Ожидается один вектор запроса размерности {index.d}")

    selector = faiss.IDSelectorBatch(np.ascontiguousarray(valid_ids))
    params = faiss.SearchParameters(sel=selector)
    scores, ids = index.search(query, top_k, params=params)
    return [(int(i), float(score)) for i, score in zip(ids[0], scores[0]) if i != -1]
