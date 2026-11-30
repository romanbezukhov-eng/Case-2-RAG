"""Загрузка и валидация единой конфигурации системы из config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - fallback для минимальных окружений без PyYAML
    yaml = None


class CorpusConfig(BaseModel):
    version: str = "1.0.0"
    raw_docs_dir: str = "data/raw_docs"
    registry_path: str = "data/registry.json"


class StorageConfig(BaseModel):
    root_dir: str = "storage"
    staging_dir: str = "storage/staging"
    builds_dir: str = "storage/builds"
    active_dir: str = "storage/active"
    active_pointer_path: str = "storage/active_pointer.json"
    traces_db_path: str = "storage/traces.db"


class ChunkingConfig(BaseModel):
    chunk_size: int = Field(default=700, ge=100)
    min_size: int = Field(default=500, ge=50)
    max_size: int = Field(default=800, ge=100)
    overlap: int = Field(default=100, ge=0)


class ModelsConfig(BaseModel):
    embedder_path: str = "models/checkpoints/intfloat_multilingual-e5-small"
    embedder_type: Literal["e5", "rubert"] = "e5"
    reranker_path: str = "models/checkpoints/cross-encoder_mmarco-mMiniLMv2-L12-H384-v1"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:9b"
    ollama_num_ctx: int = 4096
    ollama_num_predict: int = 400
    ollama_temperature: float = 0.1
    ollama_top_p: float = 0.9
    ollama_think: bool = False
    ollama_timeout_s: int = 140


class RetrievalConfig(BaseModel):
    top_k_lexical: int = 20
    top_k_vector: int = 20
    rrf_k: int = 60
    rerank_candidates: int = 20
    top_k_final: int = 5


class ThresholdsConfig(BaseModel):
    min_rerank_score_ok: float = 0.45
    min_rerank_score_clarify: float = 0.25
    topic_dispersion_threshold: float = 0.65
    conflict_detection_enabled: bool = True


class AppConfig(BaseModel):
    corpus: CorpusConfig = Field(default_factory=CorpusConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)


def _parse_scalar(raw: str) -> Any:
    """Преобразует скалярное значение YAML без внешних зависимостей."""
    value = raw.strip()
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _strip_inline_comment(line: str) -> str:
    """Удаляет inline-комментарий #, не затрагивая строки в кавычках."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _fallback_yaml_load(text: str) -> dict[str, Any]:
    """Минимальный парсер двухуровневого YAML (для запуска без PyYAML)."""
    result: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None

    for raw_line in text.splitlines():
        cleaned = _strip_inline_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.strip()
        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()

        if indent == 0:
            if val == "":
                section: dict[str, Any] = {}
                result[key] = section
                current_section = section
            else:
                result[key] = _parse_scalar(val)
                current_section = None
        elif current_section is not None:
            current_section[key] = _parse_scalar(val)

    return result


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    """Загружает и валидирует config.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {path}")

    raw_text = path.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(raw_text) or {}
    else:
        data = _fallback_yaml_load(raw_text)

    return AppConfig.model_validate(data)
