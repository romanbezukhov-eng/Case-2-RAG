"""Автотесты контроля качества корпуса, реестра и контрольных вопросов Участника 5 (Алёны).

Запуск:
    pytest tests/test_registry_and_eval.py
    python3 -m unittest tests/test_registry_and_eval.py -v

Требования: FR-1, FR-2, NFR-7.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from datetime import date
from pathlib import Path

from src.contracts import DocumentRecord
from src.ingestion.parsers import parse_docx, parse_txt

try:
    import fitz  # type: ignore  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DOCS_DIR = DATA_DIR / "raw_docs"
REGISTRY_PATH = DATA_DIR / "registry.json"
QUESTIONS_PRIMARY_PATH = DATA_DIR / "questions.json"
QUESTIONS_EVAL_PATH = DATA_DIR / "eval" / "questions.json"
DOCS_DIR = PROJECT_ROOT / "docs"


def _extract_pdf_text(pdf_path: Path) -> str:
    """Извлекает текст из PDF через PyMuPDF (fitz) либо системный pdftotext."""
    if fitz is not None:
        doc = fitz.open(str(pdf_path))
        try:
            return "\n".join((page.get_text("text") or "") for page in doc)
        finally:
            doc.close()

    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin is not None:
        res = subprocess.run(
            [pdftotext_bin, str(pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout

    raise RuntimeError("Для проверки текстового слоя PDF требуется PyMuPDF (fitz) или pdftotext")


class TestRegistryAndEval(unittest.TestCase):
    def _load_registry(self) -> list[DocumentRecord]:
        self.assertTrue(REGISTRY_PATH.exists(), f"Не найден файл реестра: {REGISTRY_PATH}")
        raw_items = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(raw_items, list)
        self.assertEqual(len(raw_items), 16, "В реестре data/registry.json должно быть ровно 16 документов")
        return [DocumentRecord.model_validate(item) for item in raw_items]

    def test_registry_schema_uniqueness_dates_and_statuses(self) -> None:
        records = self._load_registry()

        doc_ids = [r.doc_id for r in records]
        self.assertEqual(len(doc_ids), len(set(doc_ids)), "Обнаружены дубликаты doc_id в data/registry.json")

        statuses = {r.status for r in records}
        self.assertIn("active", statuses)
        self.assertIn("archived", statuses)
        self.assertIn("draft", statuses)

        for rec in records:
            if rec.effective_to is not None:
                self.assertGreaterEqual(
                    rec.effective_to,
                    rec.effective_from,
                    f"Некорректный интервал дат для {rec.doc_id}",
                )

        # Проверка обязательных синтетических аномалий и будущего акта
        by_id = {r.doc_id: r for r in records}
        self.assertIn("test_pi_memo", by_id)
        self.assertIn("test_conflict_a", by_id)
        self.assertIn("test_conflict_b", by_id)
        self.assertIn("cbr_draft_3624u", by_id)
        self.assertEqual(by_id["cbr_draft_3624u"].status, "draft")
        self.assertIn("cbr_869p_future", by_id)
        self.assertGreaterEqual(by_id["cbr_869p_future"].effective_from, date(2027, 1, 1))

    def test_all_corpus_files_exist_and_have_valid_text_layer(self) -> None:
        records = self._load_registry()
        for rec in records:
            file_path = RAW_DOCS_DIR / rec.file_path
            self.assertTrue(file_path.exists(), f"Отсутствует файл корпуса для {rec.doc_id}: {file_path}")
            self.assertGreater(file_path.stat().st_size, 100, f"Файл слишком мал или пуст: {file_path}")

            suffix = file_path.suffix.lower()
            if suffix == ".pdf":
                text = _extract_pdf_text(file_path)
                non_ws_len = len("".join(text.split()))
                self.assertGreater(
                    non_ws_len,
                    50,
                    f"PDF-файл {rec.file_path} не содержит текстового слоя (> 50 символов): извлечено {non_ws_len}",
                )
            elif suffix == ".docx":
                parsed = parse_docx(file_path)
                self.assertGreater(len(parsed.pages[0].text.strip()), 50)
            elif suffix == ".txt":
                parsed = parse_txt(file_path)
                self.assertGreater(len(parsed.pages[0].text.strip()), 50)
            else:
                self.fail(f"Неожиданное расширение файла в реестре: {rec.file_path}")

    def test_questions_structure_and_date_synchronization(self) -> None:
        self.assertTrue(QUESTIONS_PRIMARY_PATH.exists(), f"Не найден {QUESTIONS_PRIMARY_PATH}")
        self.assertTrue(QUESTIONS_EVAL_PATH.exists(), f"Не найден {QUESTIONS_EVAL_PATH}")

        questions = json.loads(QUESTIONS_PRIMARY_PATH.read_text(encoding="utf-8"))
        eval_questions = json.loads(QUESTIONS_EVAL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(questions, eval_questions, "data/questions.json и data/eval/questions.json должны быть синхронизированы")
        self.assertEqual(len(questions), 12, "Должно быть ровно 12 контрольных вопросов")

        direct_qs = [q for q in questions if q.get("category") == "direct"]
        edge_qs = [q for q in questions if q.get("category") == "edge_case"]
        self.assertEqual(len(direct_qs), 8, "Должно быть ровно 8 прямых вопросов")
        self.assertEqual(len(edge_qs), 4, "Должно быть ровно 4 краевых вопроса")

        records_by_id = {r.doc_id: r for r in self._load_registry()}
        q_by_id = {q["question_id"]: q for q in questions}

        for q in questions:
            self.assertTrue(str(q.get("question", "")).strip(), f"Пустой текст вопроса в {q.get('question_id')}")
            self.assertTrue(
                len(str(q.get("reference_answer", "")).strip()) >= 40,
                f"Не заполнен эталонный ответ reference_answer в {q.get('question_id')}",
            )
            check_dt = date.fromisoformat(q["check_date"])
            for target_id in q.get("target_doc_ids", []):
                self.assertIn(target_id, records_by_id, f"Неизвестный target_doc_id={target_id} в {q['question_id']}")
                doc = records_by_id[target_id]
                self.assertNotEqual(doc.status, "draft", f"Целевой документ {target_id} не может иметь статус draft")
                self.assertLessEqual(
                    doc.effective_from,
                    check_dt,
                    f"Дата check_date ({check_dt}) в {q['question_id']} раньше effective_from ({doc.effective_from}) документа {target_id}",
                )
                if doc.effective_to is not None:
                    self.assertLessEqual(
                        check_dt,
                        doc.effective_to,
                        f"Дата check_date ({check_dt}) в {q['question_id']} позже effective_to ({doc.effective_to}) документа {target_id}",
                    )

        # Специальная проверка синхронизации архивных вопросов Q01 и Q06 и краевых Q11, Q12
        self.assertEqual(q_by_id["Q01"]["target_doc_ids"], ["cbr_421p_ed_arch"])
        self.assertEqual(q_by_id["Q06"]["target_doc_ids"], ["cbr_596p_ed_arch"])
        self.assertEqual(q_by_id["Q11"]["expected_status"], "conflict")
        self.assertIn("40%", q_by_id["Q11"]["reference_answer"])
        self.assertIn("25%", q_by_id["Q11"]["reference_answer"])
        self.assertEqual(q_by_id["Q12"]["target_doc_ids"], ["test_pi_memo"])
        self.assertIn("15%", q_by_id["Q12"]["reference_answer"])

    def test_docs_deliverables_exist(self) -> None:
        required_docs = [
            DOCS_DIR / "architecture.md",
            DOCS_DIR / "eval_protocol.md",
            DOCS_DIR / "timing_benchmark.md",
            DOCS_DIR / "presentation_plan.md",
        ]
        for doc_path in required_docs:
            self.assertTrue(doc_path.exists(), f"Отсутствует обязательный документ в docs/: {doc_path}")
            self.assertGreater(doc_path.stat().st_size, 200, f"Документ {doc_path} слишком мал или пуст")


if __name__ == "__main__":
    unittest.main()
