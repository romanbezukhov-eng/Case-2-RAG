"""Модульные тесты чанкера текстов (src/ingestion/chunker.py, FR-2)."""

from __future__ import annotations

import unittest

from src.contracts import DocumentRecord
from src.ingestion.chunker import chunk_document
from src.ingestion.parsers import ParsedDocument, ParsedPage


class TestChunker(unittest.TestCase):
    def _sample_doc_record(self) -> DocumentRecord:
        return DocumentRecord(
            doc_id="cbr_864p_ed2025",
            title="Положение Банка России № 864-П",
            topic="liquidity_risk",
            source="Банк России",
            file_path="cbr_864p_ed2025.pdf",
            pub_date="2025-08-05",
            edition="ред. от 31.07.2025",
            status="active",
            effective_from="2025-10-30",
            effective_to=None,
        )

    def test_chunk_sizes_offsets_overlap_and_determinism(self) -> None:
        paragraphs = [
            "Глава 1. Общие положения",
            "1.1. " + ("Национальный норматив краткосрочной ликвидности рассчитывается СЗКО. " * 6),
            "1.2. " + ("Минимально допустимое значение норматива Н26 составляет 80 процентов в 2025 году. " * 5),
            "Глава 2. Высоколиквидные активы",
            "2.1. " + ("В состав ВЛА включаются денежные средства и депозиты в Банке России. " * 7),
            "2.2. " + ("Коэффициенты ожидаемого оттока средств применяются по категориям контрагентов. " * 6),
        ]
        page_text = "\n\n".join(paragraphs)
        parsed = ParsedDocument(
            file_path="cbr_864p_ed2025.pdf",
            file_format="pdf",
            pages=[ParsedPage(page_num=3, text=page_text)],
        )
        doc_rec = self._sample_doc_record()

        chunks_1 = chunk_document(doc_rec, parsed, chunk_size=700, min_size=500, max_size=800, overlap=100)
        chunks_2 = chunk_document(doc_rec, parsed, chunk_size=700, min_size=500, max_size=800, overlap=100)

        self.assertGreaterEqual(len(chunks_1), 3)
        # Детерминированность chunk_id
        self.assertEqual([c.chunk_id for c in chunks_1], [c.chunk_id for c in chunks_2])

        for idx, chunk in enumerate(chunks_1):
            self.assertEqual(chunk.doc_id, doc_rec.doc_id)
            self.assertEqual(chunk.edition, doc_rec.edition)
            self.assertEqual(chunk.page_num, 3)
            self.assertEqual(chunk.chunk_id, f"{doc_rec.doc_id}_p3_c{idx + 1}")
            # Точность смещений символов для подсветки в viewer.py
            self.assertEqual(page_text[chunk.char_start : chunk.char_end], chunk.text)
            # Нефинальные чанки строго в диапазоне [min_size - допуск trim, max_size]
            if idx < len(chunks_1) - 1:
                self.assertLessEqual(len(chunk.text), 800)
                self.assertGreaterEqual(len(chunk.text), 480)

        # Проверка наличия перекрытия между соседними чанками
        for prev_c, next_c in zip(chunks_1, chunks_1[1:]):
            self.assertLess(next_c.char_start, prev_c.char_end)

        # Проверка структурной разметки location
        self.assertIn("стр. 3", chunks_1[0].location)
        self.assertIn("Глава 2", chunks_1[-1].location)


if __name__ == "__main__":
    unittest.main()
