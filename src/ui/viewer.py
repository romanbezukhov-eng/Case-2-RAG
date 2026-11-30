"""Просмотрщик цитат и первоисточников в один клик (FR-7, NFR-8).

Владелец: Участник 4 (UI / Frontend & Integration Engineer).

Чистые функции (без Streamlit) вынесены в начало модуля, чтобы их можно было
импортировать и тестировать без установки UI-зависимостей. Функции рендера
импортируют ``streamlit`` лениво внутри себя.
"""

from __future__ import annotations

import html
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional


class PathTraversalError(Exception):
    """Попытка открыть файл вне каталога первоисточников data/raw_docs/."""


def resolve_document_path(file_path: str, raw_docs_dir: str | Path) -> Path:
    """Безопасно резолвит относительный путь файла внутри ``raw_docs_dir``.

    Защита от Path Traversal: абсолютные пути и ``..`` за пределы каталога
    блокируются с ``PathTraversalError``.
    """
    base = Path(raw_docs_dir).resolve()
    candidate_path = Path(file_path)

    if candidate_path.is_absolute():
        raise PathTraversalError(f"Абсолютный путь запрещён: {file_path}")

    # На Windows также ловим попытку задать диск (например, "C:foo") через drive.
    if candidate_path.drive:
        raise PathTraversalError(f"Путь с именем диска запрещён: {file_path}")

    candidate = (base / candidate_path).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise PathTraversalError(
            f"Путь выходит за пределы каталога первоисточников: {file_path}"
        ) from exc
    return candidate


def find_span(
    text: str,
    quote: str,
    char_start: Optional[int] = None,
    char_end: Optional[int] = None,
) -> Optional[tuple[int, int]]:
    """Локализует цитату ``quote`` в ``text`` и возвращает границы (start, end).

    Приоритет:
      1) поиск цитаты внутри диапазона ``char_start..char_end`` (смещения чанка);
      2) поиск цитаты по всему тексту;
      3) fallback на весь диапазон ``char_start..char_end``;
      4) ``None``.

    Поиск устойчив к переносам строк/пробелам (нормализация) и сокращению до
    первых 6–10 слов цитаты.
    """

    def _collapse(source: str) -> tuple[str, list[int]]:
        """Схлопывает пробельные серии в один пробел и возвращает карту позиций."""
        chars: list[str] = []
        pos_map: list[int] = []
        i = 0
        n = len(source)
        while i < n:
            if source[i].isspace():
                j = i
                while j < n and source[j].isspace():
                    j += 1
                if chars and j < n:
                    chars.append(" ")
                    pos_map.append(i)
                i = j
            else:
                chars.append(source[i])
                pos_map.append(i)
                i += 1
        return "".join(chars), pos_map

    def _search(region_start: int, region_end: int) -> Optional[tuple[int, int]]:
        window = text[region_start:region_end]
        idx = window.find(quote)
        if idx >= 0:
            return region_start + idx, region_start + idx + len(quote)

        norm_window, pos_map = _collapse(window)
        norm_quote = " ".join(quote.split())
        if norm_quote:
            idx = norm_window.find(norm_quote)
            if idx >= 0:
                start = region_start + pos_map[idx]
                last = idx + len(norm_quote) - 1
                end = region_start + pos_map[last] + 1
                return start, end

            words = norm_quote.split()
            for n in range(min(8, len(words)), 1, -1):
                fragment = " ".join(words[:n])
                idx = norm_window.find(fragment)
                if idx >= 0:
                    start = region_start + pos_map[idx]
                    last = idx + len(fragment) - 1
                    end = region_start + pos_map[last] + 1
                    return start, end
        return None

    has_valid_span = (
        char_start is not None
        and char_end is not None
        and 0 <= char_start < char_end <= len(text)
    )

    if has_valid_span:
        found = _search(char_start, char_end)
        if found is not None:
            return found

    found = _search(0, len(text))
    if found is not None:
        return found

    if has_valid_span:
        return char_start, char_end
    return None


def highlight_context_html(
    text: str,
    start: int,
    end: int,
    window: int = 600,
) -> str:
    """Возвращает HTML с контекстным окном ±``window`` символов и подсветкой <mark>."""
    start = max(0, int(start))
    end = min(len(text), int(end))
    if start >= end:
        start = 0
        end = min(len(text), window)

    ctx_start = max(0, start - window)
    ctx_end = min(len(text), end + window)

    before = html.escape(text[ctx_start:start])
    matched = html.escape(text[start:end])
    after = html.escape(text[end:ctx_end])

    prefix = "…" if ctx_start > 0 else ""
    suffix = "…" if ctx_end < len(text) else ""
    return f"{prefix}{before}<mark>{matched}</mark>{after}{suffix}"


def extract_text_by_format(path: str | Path) -> str:
    """Извлекает полный текст DOCX/TXT (переиспользует парсеры Участника 1)."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix == ".docx":
        from src.ingestion.parsers import parse_docx

        return parse_docx(file_path).pages[0].text

    if suffix == ".txt":
        from src.ingestion.parsers import parse_txt

        return parse_txt(file_path).pages[0].text

    raise ValueError(f"Формат «{suffix}» не поддерживается для текстового просмотра")


def _load_fitz():
    """Ленивая загрузка PyMuPDF (не обязательна для импорта модуля)."""
    try:
        import fitz  # type: ignore
    except ImportError as exc:  # pragma: no cover - окружение без PyMuPDF
        raise RuntimeError("Библиотека PyMuPDF (fitz) не установлена") from exc
    return fitz


def _search_quote_rects(page, quote: str) -> list:
    """Ищет цитату на странице PDF с умным fallback (нормализация / первые слова)."""
    rects = page.search_for(quote)
    if rects:
        return rects

    norm = " ".join(quote.split())
    if norm and norm != quote:
        rects = page.search_for(norm)
        if rects:
            return rects

    words = norm.split()
    for n in range(min(8, len(words)), 2, -1):
        fragment = " ".join(words[:n])
        rects = page.search_for(fragment)
        if rects:
            return rects
    return []


def render_pdf_page_png(
    pdf_path: str | Path,
    page_num: int,
    quote: str,
    dpi: int = 150,
) -> tuple[bytes, int, int]:
    """Рендерит страницу PDF в PNG с временной подсветкой цитаты (без записи на диск).

    Возвращает ``(png_bytes, отображаемая_страница, всего_страниц)``.
    """
    fitz = _load_fitz()
    document = fitz.open(str(pdf_path))
    try:
        total = document.page_count
        if total == 0:
            raise ValueError("PDF не содержит страниц")
        index = min(max(int(page_num) - 1, 0), total - 1)
        page = document.load_page(index)

        rects = _search_quote_rects(page, quote)
        if rects:
            try:
                quads = [fitz.Quad(rect) for rect in rects]
                page.add_highlight_annot(quads)
            except Exception:
                # Подсветка не должна блокировать отображение страницы.
                pass

        pixmap = page.get_pixmap(dpi=dpi)
        return pixmap.tobytes("png"), index + 1, total
    finally:
        document.close()


def open_file_in_os(path: str | Path) -> None:
    """Открывает исходный файл средствами ОС (Windows/macOS/Linux)."""
    target = str(path)
    if sys.platform.startswith("win"):
        os.startfile(target)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])
    else:
        subprocess.Popen(["xdg-open", target])


# ---------------------------------------------------------------------------
# Рендер-функции (streamlit импортируется лениво).
# ---------------------------------------------------------------------------
def render_citations(
    citations: list[Any],
    chunk_details_by_id: dict[str, dict[str, Any]],
    raw_docs_dir: str | Path,
) -> None:
    """Карточки цитат под ответом + кнопка «Открыть фрагмент»."""
    import streamlit as st

    if not citations:
        return

    st.markdown("#### Первоисточники")
    for index, citation in enumerate(citations):
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"**{html.escape(citation.doc_title)}**")
                st.caption(
                    f"{html.escape(citation.edition)} · "
                    f"{html.escape(citation.location)} · стр. {citation.page_num}"
                )
                st.markdown(
                    f"<blockquote>{html.escape(citation.quote)}</blockquote>",
                    unsafe_allow_html=True,
                )
            with right:
                clicked = st.button(
                    "Открыть фрагмент",
                    key=f"open_{citation.chunk_id}_{index}",
                )

        if clicked:
            st.session_state["open_citation_chunk_id"] = citation.chunk_id

        if st.session_state.get("open_citation_chunk_id") == citation.chunk_id:
            details = chunk_details_by_id.get(citation.chunk_id)
            render_source(citation, details, raw_docs_dir)


def render_source(
    citation: Any,
    chunk_details: Optional[dict[str, Any]],
    raw_docs_dir: str | Path,
) -> None:
    """Встроенный просмотрщик первоисточника для одной цитаты."""
    import streamlit as st

    file_path = (chunk_details or {}).get("file_path") or citation.file_path
    try:
        resolved = resolve_document_path(file_path, raw_docs_dir)
    except PathTraversalError as exc:
        st.error(f"Заблокирован небезопасный путь: {exc}")
        return

    if not resolved.exists():
        st.info(
            f"Файл первоисточника не найден в корпусе: `{file_path}` "
            "(ожидается после загрузки data/raw_docs/)."
        )
        return

    suffix = resolved.suffix.lower()
    if suffix == ".pdf":
        _render_pdf_source(st, resolved, citation)
    elif suffix in (".docx", ".txt"):
        _render_text_source(st, resolved, citation, chunk_details)
    else:
        st.warning(f"Неподдерживаемый формат файла: {suffix}")
        return

    _render_open_button(st, resolved, citation)


def _render_pdf_source(st, resolved: Path, citation: Any) -> None:
    try:
        png_bytes, page_no, total = render_pdf_page_png(
            resolved, citation.page_num, citation.quote
        )
    except Exception as exc:
        st.error(f"Не удалось отрендерить страницу PDF: {exc}")
        return
    st.image(png_bytes, caption=f"Стр. {page_no} из {total} · {citation.location}")


def _render_text_source(
    st,
    resolved: Path,
    citation: Any,
    chunk_details: Optional[dict[str, Any]],
) -> None:
    try:
        text = extract_text_by_format(resolved)
    except Exception as exc:
        st.error(f"Не удалось извлечь текст документа: {exc}")
        return

    start = (chunk_details or {}).get("char_start")
    end = (chunk_details or {}).get("char_end")
    span = find_span(text, citation.quote, start, end)

    if span is None:
        st.warning("Не удалось точно локализовать цитату; показан фрагмент начала документа.")
        snippet = text[:1200]
        st.markdown(
            f"<pre style='white-space:pre-wrap'>{html.escape(snippet)}</pre>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            highlight_context_html(text, span[0], span[1]),
            unsafe_allow_html=True,
        )

    st.caption(f"стр. {citation.page_num} · {citation.location}")


def _render_open_button(st, resolved: Path, citation: Any) -> None:
    if st.button("Открыть файл в системе", key=f"osopen_{citation.chunk_id}"):
        try:
            open_file_in_os(resolved)
            st.toast("Файл открыт во внешнем приложении")
        except Exception as exc:
            st.error(f"Не удалось открыть файл: {exc}")


