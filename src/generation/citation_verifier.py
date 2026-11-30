"""Детерминированная верификация цитат [chunk_id] (FR-7, NFR-7).

Владелец: Участник 3.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from src.contracts import Citation, RetrievedChunk

_BRACKET_RE = re.compile(r"\[([^\[\]\n]{1,400})\]")
_PREFIX_RE = re.compile(r"^(?:chunk_id|chunk|id)\s*[:=]\s*", re.IGNORECASE)
_ID_LIKE_RE = re.compile(r"[\w.\-:]{3,}", re.UNICODE)
_MAX_QUOTE_CHARS = 1200


@dataclass
class VerificationResult:
    answer_text: str
    citations: list[Citation]
    valid_ids: list[str]
    rejected_ids: list[str]
    supplemented: bool = False
    extra: dict = field(default_factory=dict)


def _split_tokens(content: str) -> list[str]:
    tokens = []
    for tok in re.split(r"[,;]\s*", content):
        tok = _PREFIX_RE.sub("", tok.strip()).strip(" «»\"'`")
        if tok:
            tokens.append(tok)
    return tokens


def _looks_like_chunk_id(token: str) -> bool:
    if not _ID_LIKE_RE.fullmatch(token):
        return False
    return "_" in token or ":" in token or bool(re.search(r"\w-\w", token))


def extract_chunk_refs(text: str) -> list[str]:
    """Все токены в [...], похожие на chunk_id, в порядке появления (без дублей)."""
    seen: dict[str, None] = {}
    for m in _BRACKET_RE.finditer(text or ""):
        for tok in _split_tokens(m.group(1)):
            if _ID_LIKE_RE.fullmatch(tok):
                seen.setdefault(tok, None)
    return list(seen)


def _clean_text(text: str, valid: set[str], known_ids: set[str]) -> tuple[str, list[str]]:
    rejected: list[str] = []

    def repl(m: re.Match) -> str:
        tokens = _split_tokens(m.group(1))
        kept: list[str] = []
        changed = False
        for tok in tokens:
            if tok in valid:
                kept.append(tok)
            elif tok in known_ids or _looks_like_chunk_id(tok):
                rejected.append(tok)
                changed = True
            else:
                kept.append(tok)
        if not changed:
            return m.group(0)
        return f"[{', '.join(kept)}]" if kept else ""

    cleaned = _BRACKET_RE.sub(repl, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip(), rejected


def build_citation(rc: RetrievedChunk, quote: Optional[str] = None) -> Optional[Citation]:
    text = (quote if quote is not None else rc.chunk.text) or ""
    text = text.strip()
    if not text:
        return None
    if len(text) > _MAX_QUOTE_CHARS:
        text = text[:_MAX_QUOTE_CHARS].rstrip() + "…"
    return Citation(
        chunk_id=rc.chunk.chunk_id,
        quote=text,
        doc_title=rc.doc.title,
        edition=rc.doc.edition,
        location=rc.chunk.location,
        file_path=rc.doc.file_path,
        page_num=rc.chunk.page_num,
    )


def _pick_supplement(chunks: list[RetrievedChunk], limit: int, distinct_docs: bool) -> list[RetrievedChunk]:
    ranked = sorted(chunks, key=lambda r: r.rerank_score, reverse=True)
    picked: list[RetrievedChunk] = []
    seen_docs: set[str] = set()
    for rc in ranked:
        if distinct_docs and rc.doc.doc_id in seen_docs:
            continue
        picked.append(rc)
        seen_docs.add(rc.doc.doc_id)
        if len(picked) >= limit:
            break
    return picked


def verify_citations(
    answer_text: str,
    retrieved_chunks: list[RetrievedChunk],
    *,
    status: str = "ok",
    supplement: bool = True,
    max_supplement: int = 2,
    text_overrides: Optional[dict[str, str]] = None,
) -> VerificationResult:
    """Оставляет только chunk_id из выдачи поиска и собирает полные Citation.

    Для статусов, отличных от ok/conflict, цитаты не формируются.
    При supplement=True и отсутствии валидных цитат в ok/conflict ответ дополняется
    подтверждёнными цитатами из топ-фрагментов.
    """
    overrides = text_overrides or {}
    by_id: dict[str, RetrievedChunk] = {}
    for rc in retrieved_chunks:
        by_id.setdefault(rc.chunk.chunk_id, rc)
    known = set(by_id)

    refs = extract_chunk_refs(answer_text)
    valid_ids = [r for r in refs if r in by_id]
    cleaned, rejected = _clean_text(answer_text, set(valid_ids), known)

    if status not in ("ok", "conflict"):
        return VerificationResult(cleaned, [], [], sorted(set(rejected)))

    citations: list[Citation] = []
    final_ids: list[str] = []
    for cid in valid_ids:
        c = build_citation(by_id[cid], overrides.get(cid))
        if c is not None:
            citations.append(c)
            final_ids.append(cid)

    supplemented = False
    if not citations and supplement and retrieved_chunks:
        for rc in _pick_supplement(retrieved_chunks, max(1, max_supplement), distinct_docs=(status == "conflict")):
            c = build_citation(rc, overrides.get(rc.chunk.chunk_id))
            if c is not None:
                citations.append(c)
                final_ids.append(rc.chunk.chunk_id)
        if citations:
            supplemented = True
            tail = " ".join(f"[{cid}]" for cid in final_ids)
            cleaned = f"{cleaned}\n\nИсточники: {tail}".strip()

    return VerificationResult(cleaned, citations, final_ids, sorted(set(rejected)), supplemented)
