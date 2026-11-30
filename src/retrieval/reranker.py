"""Локальный реранкинг кандидатов с помощью CrossEncoder (FR-6)."""

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.config import RetrievalConfig
from src.contracts import RetrievedChunk


class Reranker:
    """Оценивает пары вопрос–фрагмент локальной моделью mMARCO на CPU."""

    def __init__(
        self,
        model_path: str | Path,
        config: RetrievalConfig,
        *,
        batch_size: int = 16,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size должен быть положительным целым числом")
        if isinstance(model_path, str) and not model_path.strip():
            raise ValueError("Укажите путь к локальной директории реранкера")
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir() or not any(path.iterdir()):
            raise FileNotFoundError(f"Локальные файлы реранкера отсутствуют: {path}")

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError("Для загрузки реранкера требуется установленный Sentence Transformers") from exc

        try:
            self._model = CrossEncoder(str(path), device="cpu", local_files_only=True, max_length=512)
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f"Не удалось загрузить локальный реранкер из {path}: {exc}") from exc
        self._config = config
        self._batch_size = batch_size

    def rerank(self, question: str, candidates: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        """Возвращает копии кандидатов с итоговыми оценками в порядке убывания."""
        top_k = self._config.top_k_final
        if not candidates or top_k <= 0:
            return []

        pairs = [(question, candidate.chunk.text) for candidate in candidates]
        logits = np.asarray(
            self._model.predict(
                pairs,
                batch_size=self._batch_size,
                activation_fn=lambda values: values,
                apply_softmax=False,
                convert_to_numpy=True,
            )
        )
        count = len(pairs)
        if logits.shape not in ((count,), (count, 1)):
            raise ValueError(f"Ожидалось по одному логиту на каждую из {count} пар, получена форма {logits.shape}")
        if logits.dtype.kind not in "fiu" or not np.isfinite(logits).all():
            raise ValueError("Логиты CrossEncoder должны быть конечными вещественными числами")

        values = logits.reshape(-1).astype(np.float64)
        exp = np.exp(-np.abs(values))
        scores = np.where(values >= 0, 1.0 / (1.0 + exp), exp / (1.0 + exp))
        ranked = [
            candidate.model_copy(update={"rerank_score": float(score)})
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        ranked.sort(key=lambda candidate: (-candidate.rerank_score, candidate.chunk.chunk_id))
        return ranked[:top_k]
