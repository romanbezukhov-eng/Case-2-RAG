"""Парсеры нормативных документов (PDF, DOCX, TXT) и распознавание структуры (location).

Владелец: Участник 1 (Тимлид / Data & Ingestion Engineer).
Требования: FR-1, NFR-5.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    import fitz  # type: ignore  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None

try:
    import docx as python_docx  # type: ignore
except ImportError:  # pragma: no cover
    python_docx = None


class DocumentParseError(Exception):
    """Базовая ошибка парсинга документа."""


class ScannedPDFError(DocumentParseError):
    """PDF не содержит текстового слоя (нераспознанный скан, OCR вне контура)."""


class UnsupportedFormatError(DocumentParseError):
    """Формат файла не поддерживается подсистемой загрузки."""


@dataclass(frozen=True)
class ParsedPage:
    """Извлечённая страница (PDF) или логическая секция (DOCX/TXT)."""

    page_num: int
    text: str


@dataclass(frozen=True)
class ParsedDocument:
    """Результат парсинга одного документа."""

    file_path: str
    file_format: str
    pages: list[ParsedPage]


# Регулярные выражения для распознавания иерархии нормативных актов Банка России
_RE_APPENDIX = re.compile(
    r"^\s*Приложение\s*(?:№\s*)?([0-9IVXLCDM]+(?:\.[0-9]+)?)\b",
    re.IGNORECASE,
)
_RE_SECTION = re.compile(
    r"^\s*Раздел\s+([0-9IVXLCDM]+(?:\.[0-9]+)?)\b",
    re.IGNORECASE,
)
_RE_CHAPTER = re.compile(
    r"^\s*Глава\s+([0-9IVXLCDM]+(?:\.[0-9]+)?)\b",
    re.IGNORECASE,
)
_RE_ARTICLE = re.compile(
    r"^\s*Статья\s+([0-9]+(?:\.[0-9]+)*)\b",
    re.IGNORECASE,
)
_RE_POINT_EXPLICIT = re.compile(
    r"^\s*(?:п\.|пункт|пп\.|подпункт)\s*([0-9]+(?:\.[0-9]+)*)\b",
    re.IGNORECASE,
)
_RE_POINT_NUMBERED = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)+)\.(?:\s|$)",
)


class LocationTracker:
    """Поддерживает текущий структурный контекст нормативного документа."""

    def __init__(self, include_page: bool = True) -> None:
        self.include_page = include_page
        self.appendix: Optional[str] = None
        self.section: Optional[str] = None
        self.chapter: Optional[str] = None
        self.article: Optional[str] = None
        self.point: Optional[str] = None

    def update_from_line(self, line: str) -> None:
        """Обновляет активный структурный заголовок, если строка содержит маркер."""
        stripped = line.strip()
        if not stripped:
            return

        if m := _RE_APPENDIX.match(stripped):
            self.appendix = f"Приложение {m.group(1)}"
            self.section = None
            self.chapter = None
            self.article = None
            self.point = None
            return

        if m := _RE_SECTION.match(stripped):
            self.section = f"Раздел {m.group(1)}"
            self.chapter = None
            self.article = None
            self.point = None
            return

        if m := _RE_CHAPTER.match(stripped):
            self.chapter = f"Глава {m.group(1)}"
            self.article = None
            self.point = None
            return

        if m := _RE_ARTICLE.match(stripped):
            self.article = f"Статья {m.group(1)}"
            self.point = None
            return

        if m := _RE_POINT_EXPLICIT.match(stripped):
            self.point = f"п. {m.group(1)}"
            return

        if m := _RE_POINT_NUMBERED.match(stripped):
            self.point = f"п. {m.group(1)}"

    def update_from_text(self, text: str) -> None:
        """Последовательно обновляет контекст по всем строкам фрагмента."""
        for line in text.splitlines():
            self.update_from_line(line)

    def format_location(self, page_num: int) -> str:
        """Формирует человекочитаемую строку location (напр. 'стр. 12, Глава 2, п. 2.3')."""
        parts: list[str] = []
        if self.include_page:
            parts.append(f"стр. {page_num}")
        if self.appendix:
            parts.append(self.appendix)
        if self.section:
            parts.append(self.section)
        if self.chapter:
            parts.append(self.chapter)
        if self.article:
            parts.append(self.article)
        if self.point:
            parts.append(self.point)

        if not parts:
            return f"раздел {page_num}"
        return ", ".join(parts)


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_pdf(path: Path) -> ParsedDocument:
    """Постранично извлекает текст из PDF с помощью PyMuPDF (fitz)."""
    if fitz is None:
        raise DocumentParseError("Библиотека PyMuPDF (fitz) не установлена в текущем окружении")

    pages: list[ParsedPage] = []
    total_non_ws_chars = 0

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise DocumentParseError(f"Не удалось открыть PDF {path}: {exc}") from exc

    try:
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            text = _normalize_newlines(raw_text).strip()
            total_non_ws_chars += len("".join(text.split()))
            if text:
                pages.append(ParsedPage(page_num=idx, text=text))
    except Exception as exc:
        raise DocumentParseError(f"Ошибка чтения страниц PDF {path}: {exc}") from exc
    finally:
        doc.close()

    if total_non_ws_chars == 0:
        raise ScannedPDFError(
            f"PDF-документ не содержит текстового слоя (извлечено 0 символов, нераспознанный скан): {path}"
        )

    return ParsedDocument(file_path=str(path), file_format="pdf", pages=pages)


def _parse_docx_with_python_docx(path: Path) -> str:
    """Извлекает абзацы и таблицы DOCX в точном порядке следования элементов."""
    from docx.oxml.table import CT_Tbl  # type: ignore
    from docx.oxml.text.paragraph import CT_P  # type: ignore
    from docx.table import Table  # type: ignore
    from docx.text.paragraph import Paragraph  # type: ignore

    doc = python_docx.Document(str(path))
    blocks: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para_text = Paragraph(child, doc).text.strip()
            if para_text:
                blocks.append(para_text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            for row in table.rows:
                cells: list[str] = []
                prev_text: Optional[str] = None
                for cell in row.cells:
                    cell_text = " ".join(cell.text.split())
                    if cell_text and cell_text != prev_text:
                        cells.append(cell_text)
                        prev_text = cell_text
                if cells:
                    blocks.append(" | ".join(cells))

    return "\n".join(blocks)


def _parse_docx_stdlib_xml(path: Path) -> str:
    """Резервный парсер DOCX (абзацы + таблицы) через стандартный zipfile/ElementTree."""
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    try:
        with zipfile.ZipFile(path) as archive:
            xml_bytes = archive.read("word/document.xml")
    except Exception as exc:
        raise DocumentParseError(f"Не удалось прочитать DOCX-архив {path}: {exc}") from exc

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise DocumentParseError(f"Повреждённый XML в DOCX {path}: {exc}") from exc

    body = root.find(f"{w_ns}body")
    if body is None:
        return ""

    blocks: list[str] = []
    for child in list(body):
        if child.tag == f"{w_ns}p":
            para_text = "".join(t.text for t in child.iter(f"{w_ns}t") if t.text).strip()
            if para_text:
                blocks.append(para_text)
        elif child.tag == f"{w_ns}tbl":
            for tr in child.findall(f"{w_ns}tr"):
                cells: list[str] = []
                for tc in tr.findall(f"{w_ns}tc"):
                    cell_parts = [
                        "".join(t.text for t in p.iter(f"{w_ns}t") if t.text).strip()
                        for p in tc.findall(f"{w_ns}p")
                    ]
                    cell_text = " ".join(part for part in cell_parts if part)
                    if cell_text:
                        cells.append(cell_text)
                if cells:
                    blocks.append(" | ".join(cells))

    return "\n".join(blocks)


def parse_docx(path: Path) -> ParsedDocument:
    """Извлекает текст абзацев и таблиц из DOCX."""
    try:
        if python_docx is not None:
            text = _parse_docx_with_python_docx(path)
        else:
            text = _parse_docx_stdlib_xml(path)
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError(f"Ошибка парсинга DOCX {path}: {exc}") from exc

    normalized = _normalize_newlines(text).strip()
    if not normalized:
        raise DocumentParseError(f"DOCX-документ не содержит текста: {path}")

    return ParsedDocument(
        file_path=str(path),
        file_format="docx",
        pages=[ParsedPage(page_num=1, text=normalized)],
    )


def parse_txt(path: Path) -> ParsedDocument:
    """Читает TXT в UTF-8 (включая UTF-8-BOM) с резервным декодированием CP1251."""
    try:
        raw_bytes = path.read_bytes()
    except Exception as exc:
        raise DocumentParseError(f"Не удалось прочитать TXT {path}: {exc}") from exc

    text: Optional[str] = None
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise DocumentParseError(
            f"Не удалось декодировать TXT {path} в кодировках UTF-8 и CP1251"
        )

    normalized = _normalize_newlines(text).strip()
    if not normalized:
        raise DocumentParseError(f"TXT-файл пуст: {path}")

    return ParsedDocument(
        file_path=str(path),
        file_format="txt",
        pages=[ParsedPage(page_num=1, text=normalized)],
    )


def parse_document(path: str | Path) -> ParsedDocument:
    """Определяет формат по расширению и запускает соответствующий парсер."""
    file_path = Path(path)
    if not file_path.exists():
        raise DocumentParseError(f"Файл не найден: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(file_path)
    if suffix == ".docx":
        return parse_docx(file_path)
    if suffix == ".txt":
        return parse_txt(file_path)

    raise UnsupportedFormatError(f"Неподдерживаемый формат файла '{suffix}': {file_path}")
