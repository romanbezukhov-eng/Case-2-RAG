"""Единые Pydantic-контракты обмена данными между модулями системы normative-rag.

Владелец: Участник 1 (Тимлид / Data & Ingestion Engineer).
Все изменения контрактов допускаются только через согласованный Pull Request.
"""

from __future__ import annotations

from datetime import date
from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DocumentRecord(BaseModel):
    """Карточка нормативного документа / редакции из data/registry.json."""

    model_config = ConfigDict(str_strip_whitespace=True)

    doc_id: str = Field(..., min_length=1, description="Уникальный идентификатор редакции")
    title: str = Field(..., min_length=1, description="Полное официальное название документа")
    topic: str = Field(..., min_length=1, description="Тематическая категория (liquidity_risk, irrbb и т.п.)")
    source: str = Field(..., min_length=1, description="Орган-издатель (например, Банк России)")
    file_path: str = Field(..., min_length=1, description="Относительный путь внутри data/raw_docs/")
    pub_date: date = Field(..., description="Дата официального опубликования (не для фильтра периода действия)")
    edition: str = Field(..., min_length=1, description="Наименование редакции")
    status: Literal["active", "draft", "archived"] = Field(
        ...,
        description="Статус редакции; draft жёстко исключается из выдачи",
    )
    effective_from: date = Field(..., description="Дата вступления редакции в силу (YYYY-MM-DD)")
    effective_to: Optional[date] = Field(
        default=None,
        description="Дата окончания действия редакции (None для бессрочной)",
    )

    @field_validator("file_path")
    @classmethod
    def validate_relative_file_path(cls, value: str) -> str:
        """Запрещает абсолютные пути и выход за пределы data/raw_docs/."""
        normalized = value.replace("\\", "/")
        posix_path = PurePosixPath(normalized)
        win_path = PureWindowsPath(value)
        if posix_path.is_absolute() or win_path.is_absolute() or ".." in posix_path.parts:
            raise ValueError("file_path должен быть безопасным относительным путём внутри data/raw_docs/")
        return normalized

    @model_validator(mode="after")
    def validate_effective_dates(self) -> DocumentRecord:
        """Проверяет корректность интервала действия редакции."""
        if self.effective_to is not None and self.effective_to < self.effective_from:
            raise ValueError(
                f"effective_to ({self.effective_to}) не может быть раньше effective_from ({self.effective_from})"
            )
        return self


class ChunkRecord(BaseModel):
    """Фрагмент (чанк) текста нормативного документа с привязкой к первоисточнику."""

    chunk_id: str = Field(..., min_length=1, description="Детерминированный ID, напр. {doc_id}_p{page_num}_c{seq}")
    doc_id: str = Field(..., min_length=1, description="Внешний ключ к DocumentRecord.doc_id")
    edition: str = Field(..., min_length=1, description="Денормализованная строка редакции")
    location: str = Field(..., min_length=1, description="Структурная привязка (напр. стр. 4, п. 2.3)")
    page_num: int = Field(..., ge=1, description="Номер страницы или логической секции (>= 1)")
    text: str = Field(..., min_length=1, description="Непустой текст фрагмента (целевой диапазон 500–800 символов)")
    char_start: int = Field(..., ge=0, description="Начальное смещение символов в странице/секции")
    char_end: int = Field(..., gt=0, description="Конечное смещение символов в странице/секции")

    @field_validator("text")
    @classmethod
    def validate_non_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Текст фрагмента не может быть пустым или состоять только из пробелов")
        return value

    @model_validator(mode="after")
    def validate_char_offsets(self) -> ChunkRecord:
        if self.char_start >= self.char_end:
            raise ValueError(
                f"Некорректные смещения символов: char_start ({self.char_start}) >= char_end ({self.char_end})"
            )
        return self


class QueryRequest(BaseModel):
    """Пользовательский запрос на поиск по нормативному корпусу."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=1, description="Непустой запрос на русском языке")
    check_date: date = Field(
        default_factory=date.today,
        description="Контрольная дата проверки действующих норм (YYYY-MM-DD)",
    )


class RetrievedChunk(BaseModel):
    """Найденный и переранжированный фрагмент документа."""

    chunk: ChunkRecord
    doc: DocumentRecord
    lexical_score: float = Field(default=0.0, description="Скор/вклад FTS5 (0.0, если найден только векторно)")
    vector_score: float = Field(default=0.0, description="Косинусное сходство FAISS (0.0, если найден только лексически)")
    rerank_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Скор кросс-энкодера после сигмоиды в диапазоне [0.0, 1.0]",
    )


class Citation(BaseModel):
    """Подтверждённая цитата первоисточника в ответе системы."""

    chunk_id: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=1)
    doc_title: str = Field(..., min_length=1)
    edition: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    file_path: str = Field(..., min_length=1)
    page_num: int = Field(..., ge=1)


class AnswerResponse(BaseModel):
    """Итоговый структурированный ответ системы для отображения в UI и записи в traces."""

    status: Literal["ok", "clarification_needed", "no_evidence", "conflict", "error"]
    answer_text: str = Field(..., min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    clarification_question: Optional[str] = None
    missing_info: Optional[str] = None
    trace_id: str = Field(..., min_length=1, description="UUID записи в журнале traces")


class FileIngestionError(BaseModel):
    """Запись об ошибке парсинга/загрузки отдельного файла корпуса."""

    doc_id: str
    file_path: str
    error_type: str
    message: str


class BuildIndexReport(BaseModel):
    """Итоговый отчёт о сборке и публикации индекса (для CLI и вкладки UI)."""

    build_id: str
    corpus_version: str
    active_build_dir: str
    total_registry_docs: int
    indexed_docs: int
    skipped_docs: int
    total_chunks: int
    faiss_vectors: int
    duration_ms: int
    errors: list[FileIngestionError] = Field(default_factory=list)
