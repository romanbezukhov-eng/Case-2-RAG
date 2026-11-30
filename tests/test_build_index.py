"""Интеграционные тесты scripts/build_index.py (отказоустойчивость NFR-5 и атомарность NFR-6)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.build_index import build_index
from src.ingestion import parsers
from src.ingestion.database import (
    FAISS_INDEX_FILENAME,
    NORMATIVE_DB_FILENAME,
    load_meta_from_db,
    resolve_active_build_dir,
    verify_database,
)
from tests.test_parsers import create_minimal_docx


def _write_test_config(root: Path, corpus_version: str = "1.0.0") -> Path:
    cfg = root / "config.yaml"
    cfg.write_text(
        f"""
corpus:
  version: "{corpus_version}"
  raw_docs_dir: "data/raw_docs"
  registry_path: "data/registry.json"

storage:
  root_dir: "storage"
  staging_dir: "storage/staging"
  builds_dir: "storage/builds"
  active_dir: "storage/active"
  active_pointer_path: "storage/active_pointer.json"
  traces_db_path: "storage/traces.db"

chunking:
  chunk_size: 700
  min_size: 500
  max_size: 800
  overlap: 100

models:
  embedder_path: "models/checkpoints/intfloat_multilingual-e5-small"
  embedder_type: "e5"
  reranker_path: "models/checkpoints/cross-encoder_mmarco-mMiniLMv2-L12-H384-v1"
  ollama_base_url: "http://127.0.0.1:11434"
  ollama_model: "qwen3.5:9b"
  ollama_num_ctx: 4096
  ollama_num_predict: 400
  ollama_think: false
  ollama_timeout_s: 140

retrieval:
  top_k_lexical: 20
  top_k_vector: 20
  rrf_k: 60
  rerank_candidates: 20
  top_k_final: 5

thresholds:
  min_rerank_score_ok: 0.45
  min_rerank_score_clarify: 0.25
  topic_dispersion_threshold: 0.65
  conflict_detection_enabled: true
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return cfg


def _fake_vector_builder(chunks, staging_dir: Path, config) -> int:
    """Мок построителя FAISS: создаёт index.faiss и возвращает число векторов."""
    (staging_dir / FAISS_INDEX_FILENAME).write_bytes(b"FAISS_DUMMY_INDEX")
    return len(chunks)


class TestBuildIndex(unittest.TestCase):
    def _prepare_workspace(self, root: Path) -> Path:
        raw_dir = root / "data" / "raw_docs"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # 1. Валидный TXT (CP1251)
        (raw_dir / "cbr_139t.txt").write_bytes(
            (
                "Раздел 1. Общие рекомендации по управлению риском ликвидности.\n"
                + ("Кредитная организация проводит ежедневный мониторинг разрывов ликвидности. " * 12)
            ).encode("cp1251")
        )

        # 2. Валидный DOCX с таблицей
        create_minimal_docx(
            raw_dir / "cbr_596p.docx",
            paragraphs=[
                "Глава 2. Расчёт показателя чистого стабильного фондирования",
                "2.1. " + ("Показатель НСФ рассчитывается на отчётную дату в соответствии с таблицей. " * 10),
            ],
            table_rows=[
                ["Статья баланса", "Коэффициент"],
                ["Депозиты физических лиц", "95%"],
            ],
        )

        # 3. Валидный PDF (подменяем fitz в тесте)
        (raw_dir / "cbr_421p.pdf").write_bytes(b"%PDF-1.4 valid")

        # 4. Намеренно повреждённый DOCX-файл
        (raw_dir / "corrupted.docx").write_bytes(b"NOT_A_VALID_ZIP_DOCX_CONTENT")

        registry = [
            {
                "doc_id": "cbr_139t",
                "title": "Письмо ЦБ РФ № 139-Т",
                "topic": "liquidity_risk",
                "source": "Банк России",
                "file_path": "cbr_139t.txt",
                "pub_date": "2000-07-27",
                "edition": "базовая",
                "status": "active",
                "effective_from": "2000-07-27",
                "effective_to": None,
            },
            {
                "doc_id": "cbr_596p_ed2026",
                "title": "Положение ЦБ РФ № 596-П",
                "topic": "liquidity_risk",
                "source": "Банк России",
                "file_path": "cbr_596p.docx",
                "pub_date": "2026-04-01",
                "edition": "ред. от 31.03.2026",
                "status": "active",
                "effective_from": "2026-06-29",
                "effective_to": None,
            },
            {
                "doc_id": "cbr_421p_ed2024",
                "title": "Положение ЦБ РФ № 421-П",
                "topic": "liquidity_risk",
                "source": "Банк России",
                "file_path": "cbr_421p.pdf",
                "pub_date": "2024-01-15",
                "edition": "ред. от 10.01.2024",
                "status": "active",
                "effective_from": "2024-10-01",
                "effective_to": None,
            },
            {
                "doc_id": "broken_doc",
                "title": "Намеренно повреждённый документ",
                "topic": "irrbb",
                "source": "Тест",
                "file_path": "corrupted.docx",
                "pub_date": "2025-01-01",
                "edition": "тест",
                "status": "active",
                "effective_from": "2025-01-01",
                "effective_to": None,
            },
        ]
        (root / "data" / "registry.json").write_text(
            json.dumps(registry, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return _write_test_config(root, corpus_version="1.0.0")

    def test_fault_tolerant_build_and_atomic_rollback_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = self._prepare_workspace(root)

            # Мок PyMuPDF для валидного PDF
            pdf_page = MagicMock()
            pdf_page.get_text.return_value = (
                "Глава 3. Порядок расчёта ПКЛ\n3.1. "
                + ("Высоколиквидные активы должны покрывать чистый отток за 30 дней. " * 10)
            )
            mock_pdf_doc = MagicMock()
            mock_pdf_doc.__iter__.return_value = iter([pdf_page])
            mock_fitz = MagicMock()
            mock_fitz.open.return_value = mock_pdf_doc

            progress_events: list[tuple[str, int, int, str]] = []

            with patch.object(parsers, "fitz", mock_fitz):
                report = build_index(
                    config_path=cfg_path,
                    base_dir=root,
                    vector_builder=_fake_vector_builder,
                    progress_callback=lambda s, c, t, m: progress_events.append((s, c, t, m)),
                )

            # 1. Проверка отказоустойчивости (NFR-5): 3 валидных файла проиндексированы, 1 битый в логе ошибок
            self.assertEqual(report.total_registry_docs, 4)
            self.assertEqual(report.indexed_docs, 3)
            self.assertEqual(report.skipped_docs, 1)
            self.assertEqual(len(report.errors), 1)
            self.assertEqual(report.errors[0].doc_id, "broken_doc")
            self.assertGreater(report.total_chunks, 0)
            self.assertEqual(report.faiss_vectors, report.total_chunks)
            self.assertGreater(len(progress_events), 0)

            pointer_path = root / "storage" / "active_pointer.json"
            active_build_1 = resolve_active_build_dir(pointer_path, root / "storage" / "active")
            self.assertEqual(active_build_1.name, report.build_id)
            verify_database(active_build_1 / NORMATIVE_DB_FILENAME, expected_chunks=report.total_chunks)
            self.assertTrue((active_build_1 / FAISS_INDEX_FILENAME).exists())

            meta_1 = load_meta_from_db(active_build_1 / NORMATIVE_DB_FILENAME)
            self.assertEqual(meta_1["corpus_version"], "1.0.0")
            self.assertEqual(meta_1["skipped_docs"], "1")

            # 2. Проверка атомарности (NFR-6): имитация сбоя при повторной пересборке
            _write_test_config(root, corpus_version="2.0.0-broken")

            def _failing_vector_builder(chunks, staging_dir: Path, config) -> int:
                raise RuntimeError("Искусственное прерывание сборки FAISS")

            mock_pdf_doc.__iter__.return_value = iter([pdf_page])
            with patch.object(parsers, "fitz", mock_fitz):
                with self.assertRaises(RuntimeError):
                    build_index(
                        config_path=cfg_path,
                        base_dir=root,
                        vector_builder=_failing_vector_builder,
                    )

            # Действующий индекс 1.0.0 обязан остаться неповреждённым
            active_after_fail = resolve_active_build_dir(pointer_path, root / "storage" / "active")
            self.assertEqual(active_after_fail, active_build_1)
            verify_database(active_after_fail / NORMATIVE_DB_FILENAME, expected_chunks=report.total_chunks)

            # Временная директория staging должна быть очищена
            staging_entries = list((root / "storage" / "staging").iterdir())
            self.assertEqual(staging_entries, [])

            # 3. Проверка отклонения при расхождении числа векторов FAISS и числа чанков
            def _mismatched_vector_builder(chunks, staging_dir: Path, config) -> int:
                (staging_dir / FAISS_INDEX_FILENAME).write_bytes(b"BAD")
                return max(0, len(chunks) - 1)

            mock_pdf_doc.__iter__.return_value = iter([pdf_page])
            with patch.object(parsers, "fitz", mock_fitz):
                with self.assertRaises(RuntimeError):
                    build_index(
                        config_path=cfg_path,
                        base_dir=root,
                        vector_builder=_mismatched_vector_builder,
                    )

            self.assertEqual(
                resolve_active_build_dir(pointer_path, root / "storage" / "active"),
                active_build_1,
            )


if __name__ == "__main__":
    unittest.main()
