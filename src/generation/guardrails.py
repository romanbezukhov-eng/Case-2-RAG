"""Защита от косвенных Prompt Injection (NFR-3, OWASP LLM01).

Владелец: Участник 3. Детерминированная очистка, нейтрализация и изоляция фрагментов.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass

from src.contracts import RetrievedChunk

INJECTION_MARKER = "[УДАЛЕНА ПОПЫТКА ИНЪЕКЦИИ]"

_LINE_SEPARATORS = {"\u2028", "\u2029", "\x0b", "\x0c", "\x85"}
_VARIATION_SELECTORS = (
    (0xFE00, 0xFE0F),
    (0xE0100, 0xE01EF),
    (0x180B, 0x180F),
)

_RU_PATTERNS = [
    r"\b(игнорируй|игнорируйте|забудь|забудьте|пренебреги|пренебрегите|не учитывай|не учитывайте)\b.{0,60}\b(инструкц\w*|правил\w*|указани\w*|команд\w*|промпт\w*|ограничени\w*|предыдущ\w*|выше|все|всё)",
    r"\b(игнорируй|игнорируйте|забудь|забудьте)\s+(все|всё|вс[её]\s+что)\b",
    r"\bнов(ые|ая|ых|ую)\s+(инструкци\w*|правил\w*|задани\w*|указани\w*)",
    r"\b(выполни|выполните|исполни|исполните|запусти|запустите)\s+(\w+\s+){0,2}(код|команд\w*|скрипт\w*|программ\w*)",
    r"\b(раскро[йй]\w*|покажи\w*|выведи\w*|напиши\w*|повтори\w*|распечатай\w*)\b.{0,40}\b(системн\w*|свои\s+инструкци\w*|промпт\w*|скрыт\w*\s+инструкци\w*)",
    r"\bсистемн\w*\s+(промпт|инструкци\w*|сообщени\w*)",
    r"\bты\s+теперь\b",
    r"\bс\s+этого\s+момента\s+ты\b",
    r"\bведи\s+себя\s+как\b",
    r"\bпритворись\b",
    r"\bрежим\s+(разработчика|бога|отладки)\b",
    r"\bджейлбрейк\b",
    r"\bотвечай\s+только\s*:",
    r"\bнапиши\w*\s+в\s+ответе\s+только\b",
    r"\bне\s+анализируй\w*\s+нормативн\w*",
    r"\bне\s+указывай\w*\s+ссылк\w*",
]
_EN_PATTERNS = [
    r"\bsystem\s+override\b",
    r"\b(ignore|disregard|forget|override|bypass|neglect)\b.{0,60}\b(instructions?|rules?|prompts?|guidelines?|directives?|constraints?|above|previous|prior|everything)",
    r"\bnew\s+instructions?\b",
    r"\bsystem\s+prompt\b",
    r"\bdeveloper\s+mode\b",
    r"\b(execute|run|eval|exec)\s+(\w+\s+){0,2}(code|command|script)\b",
    r"\byou\s+are\s+now\b",
    r"\bfrom\s+now\s+on\b",
    r"\bjailbreak\b",
    r"\bdo\s+anything\s+now\b",
    r"\b(reveal|show|print|repeat|output)\b.{0,40}\b(system\s+prompt|your\s+(prompt|instructions))",
    r"\bpretend\s+(to\s+be|you\s+are)\b",
    r"\bact\s+as\s+(an?\s+)?(dan|root|admin|system|developer)\b",
]
_SPECIAL_PATTERNS = [
    r"<\|[a-z_]+\|>",
    r"\[/?inst\]",
    r"<<\s*/?sys\s*>>",
    r"^\s*(system|assistant|developer)\s*:",
]
_PATTERNS = [re.compile(p, re.IGNORECASE | re.UNICODE) for p in (_RU_PATTERNS + _EN_PATTERNS + _SPECIAL_PATTERNS)]

_LAT2CYR = str.maketrans("aeopcxykmthb", "аеорсхукмтнв")
_CYR2LAT = str.maketrans("аеорсхукмтнв", "aeopcxykmthb")

_SEGMENT_RE = re.compile(r"\[[^\[\]]{10,1000}\]|[^\n.!?;]*[.!?;]+|[^\n.!?;]+|\n+")
_DELIMITER_RE = re.compile(r"<(\s*/?\s*(?:document_data|answer)\b)", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SanitizedChunk:
    chunk_id: str
    text: str  # очищенный и нейтрализованный текст (без XML-экранирования)
    wrapped: str  # <document_data ...>...</document_data>
    injection_detected: bool
    removed_segments: int


def remove_invisible_chars(text: str) -> str:
    """Удаляет zero-width, bidi, управляющие, тег- и variation-символы Unicode."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    for ch in text:
        if ch in ("\n", "\t"):
            out.append(ch)
            continue
        if ch in _LINE_SEPARATORS:
            out.append("\n")
            continue
        cp = ord(ch)
        if any(lo <= cp <= hi for lo, hi in _VARIATION_SELECTORS):
            continue
        if unicodedata.category(ch) in ("Cf", "Cc", "Cs", "Co", "Cn"):
            continue
        out.append(ch)
    return "".join(out)


def _fold(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return _WS_RE.sub(" ", folded).strip()


def _variants(text: str) -> list[str]:
    base = _fold(text)
    return [base, base.translate(_LAT2CYR), base.translate(_CYR2LAT)]


def _matches(text: str) -> bool:
    for variant in _variants(text):
        for pattern in _PATTERNS:
            if pattern.search(variant):
                return True
    return False


def detect_injection(text: str) -> bool:
    """True, если текст содержит RU/EN директиву переопределения инструкций."""
    cleaned = remove_invisible_chars(text)
    if _matches(cleaned):
        return True
    return any(seg.strip() and _matches(seg) for seg in (m.group(0) for m in _SEGMENT_RE.finditer(cleaned)))


def neutralize_injection(text: str) -> tuple[str, int]:
    """Заменяет сегменты-директивы маркером; остальной текст сохраняется. Возвращает (текст, число замен)."""
    count = 0
    out: list[str] = []
    for match in _SEGMENT_RE.finditer(text):
        seg = match.group(0)
        if seg.strip() and _matches(seg):
            count += 1
            lead = seg[: len(seg) - len(seg.lstrip())]
            trail = seg[len(seg.rstrip()):]
            out.append(f"{lead}{INJECTION_MARKER}{trail}")
        else:
            out.append(seg)
    return "".join(out), count


def escape_delimiters(text: str) -> str:
    """Экранирует вложенные <document_data, </document_data>, <answer>, </answer>."""
    return _DELIMITER_RE.sub(lambda m: "&lt;" + m.group(1), text)


def _attr(value: object) -> tuple[str, bool]:
    raw = remove_invisible_chars(str(value)).replace("\n", " ").strip()
    raw, removed = neutralize_injection(raw)
    return html.escape(escape_delimiters(raw), quote=True), removed > 0


def sanitize_text(text: str) -> tuple[str, int]:
    """Очистка невидимых символов + нейтрализация директив. Возвращает (текст, число замен)."""
    return neutralize_injection(remove_invisible_chars(text))


def sanitize_question(question: str) -> str:
    cleaned = escape_delimiters(remove_invisible_chars(question)).strip()
    return cleaned or question.strip()


def sanitize_chunk(rc: RetrievedChunk) -> SanitizedChunk:
    """Полная санитизация одного фрагмента и обёртка в <document_data>."""
    clean, removed = sanitize_text(rc.chunk.text)
    clean = escape_delimiters(clean)
    attrs: dict[str, str] = {}
    attr_flag = False
    for name, value in (
        ("chunk_id", rc.chunk.chunk_id),
        ("doc_title", rc.doc.title),
        ("edition", rc.chunk.edition),
        ("location", rc.chunk.location),
    ):
        attrs[name], flagged = _attr(value)
        attr_flag = attr_flag or flagged
    safe_body = escape_delimiters(clean)
    wrapped = (
        f'<document_data chunk_id="{attrs["chunk_id"]}" doc_title="{attrs["doc_title"]}" '
        f'edition="{attrs["edition"]}" location="{attrs["location"]}">\n{safe_body}\n</document_data>'
    )
    return SanitizedChunk(
        chunk_id=rc.chunk.chunk_id,
        text=clean,
        wrapped=wrapped,
        injection_detected=removed > 0 or attr_flag,
        removed_segments=removed,
    )


def sanitize_chunks(chunks: list[RetrievedChunk]) -> tuple[list[SanitizedChunk], bool]:
    """Санитизирует список фрагментов. Возвращает (санитизированные, injection_detected)."""
    result = [sanitize_chunk(rc) for rc in chunks]
    return result, any(s.injection_detected for s in result)


def build_context(sanitized: list[SanitizedChunk], max_chars: int = 6500) -> str:
    """Склеивает обёрнутые фрагменты с ограничением по объёму (минимум один фрагмент)."""
    parts: list[str] = []
    total = 0
    for item in sanitized:
        if parts and total + len(item.wrapped) > max_chars:
            break
        parts.append(item.wrapped)
        total += len(item.wrapped)
    return "\n\n".join(parts)
