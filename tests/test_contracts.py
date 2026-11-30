"""Модульные тесты единых Pydantic-контрактов (src/contracts.py) и config.yaml."""

from __future__ import annotations

import unittest
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from src.config import load_config
from src.contracts import (
    AnswerResponse,
    ChunkRecord,
    Citation,
    DocumentRecord,
    QueryRequest,
    RetrievedChunk,
)


class TestContracts(unittest.TestCase):
    def _sample_doc(self, **overrides) -> DocumentRecord:
        data = {
            "doc_id": "cbr_421p_ed2024",
            "title": "Положение Банка России № 421-П",
            "topic": "liquidity_risk",
            "source": "Банк России",
            "file_path": "cbr_421p_ed2024.pdf",
            "pub_date": "2024-01-15",
            "edition": "ред. от 10.01.2024",
            "status": "active",
            "effective_from": "2024-10-01",
            "effective_to": None,
        }
        data.update(overrides)
        return DocumentRecord(**data)

    def test_document_record_valid(self) -> None:
        doc = self._sample_doc(effective_to="2025-12-31")
        self.assertEqual(doc.doc_id, "cbr_421p_ed2024")
        self.assertEqual(doc.effective_from, date(2024, 10, 1))
        self.assertEqual(doc.effective_to, date(2025, 12, 31))

    def test_document_record_rejects_invalid_date_range(self) -> None:
        with self.assertRaises(ValidationError):
            self._sample_doc(effective_from="2025-01-01", effective_to="2024-12-31")

    def test_document_record_rejects_invalid_status(self) -> None:
        with self.assertRaises(ValidationError):
            self._sample_doc(status="deleted")

    def test_document_record_rejects_path_traversal(self) -> None:
        with self.assertRaises(ValidationError):
            self._sample_doc(file_path="../secret.txt")
        with self.assertRaises(ValidationError):
            self._sample_doc(file_path="/etc/passwd")

    def test_chunk_record_validation(self) -> None:
        chunk = ChunkRecord(
            chunk_id="cbr_421p_ed2024_p4_c1",
            doc_id="cbr_421p_ed2024",
            edition="ред. от 10.01.2024",
            location="стр. 4, п. 2.3",
            page_num=4,
            text="Норматив краткосрочной ликвидности рассчитывается ежедневно.",
            char_start=0,
            char_end=60,
        )
        self.assertEqual(chunk.page_num, 4)

        with self.assertRaises(ValidationError):
            ChunkRecord(
                chunk_id="c1",
                doc_id="d1",
                edition="ed1",
                location="стр. 1",
                page_num=0,
                text="Текст",
                char_start=0,
                char_end=5,
            )

        with self.assertRaises(ValidationError):
            ChunkRecord(
                chunk_id="c1",
                doc_id="d1",
                edition="ed1",
                location="стр. 1",
                page_num=1,
                text="Текст",
                char_start=10,
                char_end=10,
            )

    def test_query_retrieved_and_answer_models(self) -> None:
        req = QueryRequest(question="Какой норматив Н26 действует?")
        self.assertEqual(req.check_date, date.today())

        doc = self._sample_doc()
        chunk = ChunkRecord(
            chunk_id="cbr_421p_ed2024_p1_c1",
            doc_id=doc.doc_id,
            edition=doc.edition,
            location="стр. 1",
            page_num=1,
            text="Пример текста нормы.",
            char_start=0,
            char_end=20,
        )
        ret = RetrievedChunk(chunk=chunk, doc=doc, lexical_score=0.5, vector_score=0.82, rerank_score=0.91)
        self.assertAlmostEqual(ret.rerank_score, 0.91)

        citation = Citation(
            chunk_id=chunk.chunk_id,
            quote=chunk.text,
            doc_title=doc.title,
            edition=doc.edition,
            location=chunk.location,
            file_path=doc.file_path,
            page_num=chunk.page_num,
        )
        ans = AnswerResponse(
            status="ok",
            answer_text="Ответ с подтверждённой цитатой.",
            citations=[citation],
            trace_id="00000000-0000-0000-0000-000000000001",
        )
        self.assertEqual(ans.status, "ok")
        self.assertEqual(len(ans.citations), 1)

    def test_load_project_config_yaml(self) -> None:
        cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
        cfg = load_config(cfg_path)
        self.assertEqual(cfg.chunking.min_size, 500)
        self.assertEqual(cfg.chunking.max_size, 800)
        self.assertEqual(cfg.chunking.overlap, 100)
        self.assertEqual(cfg.retrieval.rrf_k, 60)
        self.assertEqual(cfg.models.ollama_num_ctx, 4096)
        self.assertEqual(cfg.models.ollama_num_predict, 400)


if __name__ == "__main__":
    unittest.main()
