"""Модульные тесты парсеров PDF/DOCX/TXT и распознавания структуры location (FR-1)."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ingestion import parsers
from src.ingestion.parsers import (
    LocationTracker,
    ScannedPDFError,
    UnsupportedFormatError,
    parse_document,
    parse_docx,
    parse_pdf,
    parse_txt,
)


def create_minimal_docx(path: Path, paragraphs: list[str], table_rows: list[list[str]]) -> None:
    """Создаёт валидный минимальный DOCX с абзацами и таблицей без внешних зависимостей."""
    p_xml = "".join(
        f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in paragraphs
    )
    tr_xml = ""
    for row in table_rows:
        cells = "".join(
            f"<w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>" for cell in row
        )
        tr_xml += f"<w:tr>{cells}</w:tr>"
    tbl_xml = f"<w:tbl>{tr_xml}</w:tbl>" if table_rows else ""

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}{tbl_xml}</w:body>"
        "</w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("word/document.xml", document_xml)


class TestParsers(unittest.TestCase):
    def test_parse_txt_utf8_and_cp1251(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            utf8_file = tmp_dir / "utf8.txt"
            utf8_file.write_text("Раздел 1\nНорматив ликвидности Н26.", encoding="utf-8")
            parsed_utf8 = parse_txt(utf8_file)
            self.assertEqual(parsed_utf8.file_format, "txt")
            self.assertEqual(len(parsed_utf8.pages), 1)
            self.assertIn("Норматив ликвидности Н26", parsed_utf8.pages[0].text)

            cp1251_file = tmp_dir / "cp1251.txt"
            cp1251_file.write_bytes("Письмо ЦБ РФ № 139-Т о риске ликвидности.".encode("cp1251"))
            parsed_cp = parse_txt(cp1251_file)
            self.assertIn("Письмо ЦБ РФ № 139-Т", parsed_cp.pages[0].text)

    def test_parse_docx_extracts_paragraphs_and_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docx_path = Path(tmp) / "cbr_596p.docx"
            create_minimal_docx(
                docx_path,
                paragraphs=["Глава 2. Расчёт показателя НСФ", "2.1. Коэффициенты приведены в таблице."],
                table_rows=[
                    ["Категория пассивов", "Коэффициент стабильности"],
                    ["Стабильные депозиты физлиц", "95%"],
                ],
            )
            parsed = parse_docx(docx_path)
            self.assertEqual(parsed.file_format, "docx")
            text = parsed.pages[0].text
            self.assertIn("Глава 2. Расчёт показателя НСФ", text)
            self.assertIn("Стабильные депозиты физлиц | 95%", text)

    def test_parse_pdf_text_layer_and_scanned_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "cbr_421p.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 dummy")

            # 1. PDF с текстовым слоем
            page1 = MagicMock()
            page1.get_text.return_value = "Глава 1\n1.1. Общие положения ПКЛ."
            page2 = MagicMock()
            page2.get_text.return_value = "Глава 2\n2.3. Коэффициенты оттока."
            mock_doc = MagicMock()
            mock_doc.__iter__.return_value = iter([page1, page2])

            mock_fitz = MagicMock()
            mock_fitz.open.return_value = mock_doc

            with patch.object(parsers, "fitz", mock_fitz):
                parsed = parse_pdf(pdf_path)
                self.assertEqual(parsed.file_format, "pdf")
                self.assertEqual(len(parsed.pages), 2)
                self.assertEqual(parsed.pages[0].page_num, 1)
                self.assertEqual(parsed.pages[1].page_num, 2)
                mock_doc.close.assert_called_once()

            # 2. Скан-PDF без текстового слоя (0 символов)
            empty_page = MagicMock()
            empty_page.get_text.return_value = "   \n\t  "
            mock_scan_doc = MagicMock()
            mock_scan_doc.__iter__.return_value = iter([empty_page])
            mock_fitz.open.return_value = mock_scan_doc

            with patch.object(parsers, "fitz", mock_fitz):
                with self.assertRaises(ScannedPDFError):
                    parse_pdf(pdf_path)

    def test_unsupported_format_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "archive.xlsx"
            bad_path.write_text("dummy", encoding="utf-8")
            with self.assertRaises(UnsupportedFormatError):
                parse_document(bad_path)

    def test_location_tracker_hierarchy(self) -> None:
        tracker = LocationTracker(include_page=True)
        tracker.update_from_line("Раздел 3. Порядок расчёта")
        tracker.update_from_line("Глава 2. Оценка активов")
        tracker.update_from_line("2.3.1. Высоколиквидные активы включают...")
        self.assertEqual(tracker.format_location(12), "стр. 12, Раздел 3, Глава 2, п. 2.3.1")

        # Смена главы сбрасывает пункт
        tracker.update_from_line("Глава 3. Стресс-тестирование")
        self.assertEqual(tracker.format_location(15), "стр. 15, Раздел 3, Глава 3")

        # Приложение сбрасывает раздел и главу
        tracker.update_from_line("Приложение 1")
        tracker.update_from_line("п. 4.2 Таблица коэффициентов")
        self.assertEqual(tracker.format_location(20), "стр. 20, Приложение 1, п. 4.2")


if __name__ == "__main__":
    unittest.main()
