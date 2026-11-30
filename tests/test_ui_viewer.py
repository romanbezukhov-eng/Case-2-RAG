"""Тесты просмотрщика первоисточников (Stage 4, FR-7 / NFR-8).

Проверяются:
  * защита от Path Traversal;
  * локализация цитаты (find_span) и подсветка <mark>;
  * рендер PDF-страницы в PNG с защитой от выхода за пределы страниц;
  * извлечение текста TXT (UTF-8 + CP1251) и DOCX.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ui.viewer import (
    PathTraversalError,
    extract_text_by_format,
    find_span,
    highlight_context_html,
    render_pdf_page_png,
    resolve_document_path,
)


# ---------------------------------------------------------------------------
# Path Traversal
# ---------------------------------------------------------------------------
def test_resolve_relative_path_ok(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    resolved = resolve_document_path("sub/doc.txt", tmp_path)
    assert resolved == (tmp_path / "sub" / "doc.txt").resolve()


def test_resolve_simple_traversal_blocked(tmp_path: Path) -> None:
    with pytest.raises(PathTraversalError):
        resolve_document_path("../secret.txt", tmp_path)


def test_resolve_nested_traversal_blocked(tmp_path: Path) -> None:
    with pytest.raises(PathTraversalError):
        resolve_document_path("sub/../../secret.txt", tmp_path)


def test_resolve_absolute_path_blocked(tmp_path: Path) -> None:
    with pytest.raises(PathTraversalError):
        resolve_document_path(str(tmp_path / "x.txt"), tmp_path)


# ---------------------------------------------------------------------------
# find_span
# ---------------------------------------------------------------------------
def test_find_span_exact_match() -> None:
    text = "Начало текста. Минимально допустимое значение. Конец."
    quote = "Минимально допустимое значение"
    span = find_span(text, quote)
    assert span is not None
    assert text[span[0] : span[1]] == quote


def test_find_span_prefers_char_offsets() -> None:
    text = "A" * 50 + "целевая цитата" + "B" * 50
    span = find_span(text, "целевая цитата", 40, 70)
    assert span is not None
    assert text[span[0] : span[1]] == "целевая цитата"


def test_find_span_normalized_whitespace_fallback() -> None:
    text = "Перенос строки\nвнутри цитаты здесь."
    quote = "строки внутри цитаты"
    span = find_span(text, quote)
    assert span is not None
    assert "строки" in text[span[0] : span[1]]


def test_find_span_not_found_returns_none() -> None:
    assert find_span("abc", "xyz") is None


def test_find_span_falls_back_to_char_span() -> None:
    text = "x" * 100
    span = find_span(text, "нет такой цитаты", 10, 50)
    assert span == (10, 50)


# ---------------------------------------------------------------------------
# highlight_context_html
# ---------------------------------------------------------------------------
def test_highlight_escapes_html_and_marks() -> None:
    text = "полезный <контекст> и цитата здесь"
    start = text.find("цитата")
    out = highlight_context_html(text, start, start + len("цитата"))
    assert "<mark>цитата</mark>" in out
    assert "&lt;контекст&gt;" in out


def test_highlight_adds_ellipsis_at_edges() -> None:
    text = "A" * 1000 + "цитата" + "B" * 1000
    out = highlight_context_html(text, 1000, 1006, window=10)
    assert out.startswith("…")
    assert out.endswith("…")


# ---------------------------------------------------------------------------
# PDF (требует PyMuPDF)
# ---------------------------------------------------------------------------
def test_render_pdf_page_png_and_clamp(tmp_path: Path) -> None:
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "sample.pdf"

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Минимально допустимое значение норматива Н26.")
    document.save(str(pdf_path))
    document.close()

    png, page_no, total = render_pdf_page_png(pdf_path, 1, "норматива Н26")
    assert total == 1
    assert page_no == 1
    assert isinstance(png, bytes) and png[:8] == b"\x89PNG\r\n\x1a\n"

    # выход за пределы страниц должен клампиться
    _, page_no, _ = render_pdf_page_png(pdf_path, 99, "норматива Н26")
    assert page_no == 1


# ---------------------------------------------------------------------------
# TXT / DOCX
# ---------------------------------------------------------------------------
def test_extract_txt_utf8(tmp_path: Path) -> None:
    path = tmp_path / "d.txt"
    path.write_text("Строка 1\nСтрока 2 с цитатой.", encoding="utf-8")
    text = extract_text_by_format(path)
    assert "Строка 2" in text


def test_extract_txt_cp1251_fallback(tmp_path: Path) -> None:
    path = tmp_path / "d.txt"
    path.write_bytes("Текст в cp1251 с кириллицей".encode("cp1251"))
    text = extract_text_by_format(path)
    assert "кириллицей" in text


def test_extract_docx(tmp_path: Path) -> None:
    pytest.importorskip("docx")
    import docx

    path = tmp_path / "d.docx"
    document = docx.Document()
    document.add_paragraph("Абзац один")
    document.add_paragraph("Абзац два с таблицей")
    document.save(str(path))

    text = extract_text_by_format(path)
    assert "Абзац один" in text
    assert "Абзац два" in text
