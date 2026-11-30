"""Рекурсивный чанкер текстов нормативных документов (500–800 символов, перекрытие 100).

Владелец: Участник 1 (Тимлид / Data & Ingestion Engineer).
Требования: FR-2.
"""

from __future__ import annotations

import re

from src.contracts import ChunkRecord, DocumentRecord
from src.ingestion.parsers import LocationTracker, ParsedDocument

# Приоритетные паттерны границ разбиения нормативного текста (от высшего к низшему)
_BOUNDARY_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 1. Границы структурных пунктов и заголовков НПА ЦБ РФ
    re.compile(
        r"\n(?=\s*(?:Приложение\s|Раздел\s|Глава\s|Статья\s|(?:п\.|пункт|пп\.)\s*\d|[0-9]+(?:\.[0-9]+)+\.(?:\s|$)))",
        re.IGNORECASE,
    ),
    # 2. Границы абзацев (пустая строка)
    re.compile(r"\n\s*\n"),
    # 3. Границы строк
    re.compile(r"\n"),
    # 4. Границы предложений
    re.compile(r"(?<=[.!?])\s+"),
    # 5. Границы слов
    re.compile(r"\s+"),
)


def _find_best_split(
    text: str,
    start: int,
    target_size: int,
    min_size: int,
    max_size: int,
) -> int:
    """Находит оптимальную позицию разреза в [start + min_size, start + max_size]."""
    n = len(text)
    window_start = min(start + min_size, n)
    window_end = min(start + max_size, n)
    ideal = min(start + target_size, n)

    if window_end >= n:
        return n

    segment = text[window_start:window_end]

    for pattern in _BOUNDARY_PATTERNS:
        candidates = [window_start + match.end() for match in pattern.finditer(segment)]
        if candidates:
            # Выбираем границу, наиболее близкую к целевому размеру target_size
            return min(candidates, key=lambda pos: abs(pos - ideal))

    return ideal


def _align_overlap_start(text: str, raw_start: int, max_advance: int) -> int:
    """Выравнивает старт следующего чанка на начало слова/строки, не теряя перекрытие."""
    if raw_start <= 0 or raw_start >= len(text):
        return raw_start
    if text[raw_start - 1].isspace():
        return raw_start

    limit = min(len(text), raw_start + max_advance)
    for idx in range(raw_start, limit):
        if text[idx].isspace():
            next_idx = idx + 1
            while next_idx < limit and text[next_idx].isspace():
                next_idx += 1
            return next_idx
    return raw_start


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Сдвигает границы среза, убирая ведущие и завершающие пробельные символы."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def chunk_document(
    doc_record: DocumentRecord,
    parsed_doc: ParsedDocument,
    *,
    chunk_size: int = 700,
    min_size: int = 500,
    max_size: int = 800,
    overlap: int = 100,
) -> list[ChunkRecord]:
    """Разбивает распарсенный документ на фрагменты ChunkRecord с точными смещениями."""
    if not (0 <= overlap < min_size <= chunk_size <= max_size):
        raise ValueError(
            f"Некорректные параметры чанкинга: overlap={overlap}, "
            f"min_size={min_size}, chunk_size={chunk_size}, max_size={max_size}"
        )

    include_page = parsed_doc.file_format == "pdf"
    tracker = LocationTracker(include_page=include_page)
    chunks: list[ChunkRecord] = []

    for page in parsed_doc.pages:
        text = page.text
        n = len(text)
        if not text.strip():
            continue

        pos = 0
        scan_pos = 0
        seq = 0

        while pos < n:
            if n - pos <= max_size:
                split_pos = n
            else:
                split_pos = _find_best_split(
                    text,
                    start=pos,
                    target_size=chunk_size,
                    min_size=min_size,
                    max_size=max_size,
                )

            c_start, c_end = _trim_span(text, pos, split_pos)
            if c_start < c_end:
                # Обновляем структурный контекст до конца текущего фрагмента
                if c_end > scan_pos:
                    tracker.update_from_text(text[scan_pos:c_end])
                    scan_pos = c_end

                seq += 1
                chunk_text = text[c_start:c_end]
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"{doc_record.doc_id}_p{page.page_num}_c{seq}",
                        doc_id=doc_record.doc_id,
                        edition=doc_record.edition,
                        location=tracker.format_location(page.page_num),
                        page_num=page.page_num,
                        text=chunk_text,
                        char_start=c_start,
                        char_end=c_end,
                    )
                )

            if split_pos >= n:
                break

            raw_next = max(pos + 1, split_pos - overlap)
            next_pos = _align_overlap_start(text, raw_next, max_advance=max(1, overlap // 3))
            if next_pos <= pos:
                next_pos = split_pos
            pos = next_pos

    return chunks
