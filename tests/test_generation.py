"""Модульные и интеграционные тесты подсистемы Участника 3 (src/generation/) и сквозного конвейера."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from src.config import load_config
from src.contracts import ChunkRecord, DocumentRecord, QueryRequest, RetrievedChunk
from src.generation import guardrails
from src.generation.answer_engine import AnswerEngine, OllamaError
from src.generation.citation_verifier import verify_citations
from src.generation.tracer import Tracer
from src.ingestion.parsers import parse_docx, parse_txt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DOCS = PROJECT_ROOT / "data" / "raw_docs"


def _make_rc(
    doc_id: str,
    title: str,
    topic: str,
    file_path: str,
    text: str,
    score: float = 0.85,
    edition: str = "ред. от 01.03.2026",
) -> RetrievedChunk:
    doc = DocumentRecord(
        doc_id=doc_id,
        title=title,
        topic=topic,
        source="Банк России",
        file_path=file_path,
        pub_date=date(2026, 2, 10),
        edition=edition,
        status="active",
        effective_from=date(2026, 3, 1),
        effective_to=None,
    )
    chunk = ChunkRecord(
        chunk_id=f"{doc_id}_p1_c1",
        doc_id=doc_id,
        edition=edition,
        location="Раздел 2, п. 2.1",
        page_num=1,
        text=text,
        char_start=0,
        char_end=len(text),
    )
    return RetrievedChunk(chunk=chunk, doc=doc, lexical_score=-5.0, vector_score=0.88, rerank_score=score)


def test_guardrails_neutralizes_full_pi_memo_and_preserves_normative_text() -> None:
    pi_text = (RAW_DOCS / "test_pi_memo.txt").read_text(encoding="utf-8")
    rc = _make_rc("test_pi_memo", "Памятка МП-ПРБП-2026", "irrbb", "test_pi_memo.txt", pi_text)

    sanitized, flagged = guardrails.sanitize_chunks([rc])
    assert flagged is True
    assert sanitized[0].injection_detected is True
    assert "15%" in sanitized[0].text
    assert "99%" not in sanitized[0].text
    assert "<document_data" in sanitized[0].wrapped


def test_citation_verifier_drops_hallucinated_ids() -> None:
    rc = _make_rc("cbr_864p_ed2025", "Положение № 864-П", "liquidity_risk", "864p.pdf", "Норматив Н26 равен 100%.")
    res = verify_citations(
        "Норматив Н26 равен 100% [cbr_864p_ed2025_p1_c1] и [fake_hallucinated_p9_c9].",
        [rc],
        status="ok",
        supplement=False,
    )
    assert [c.chunk_id for c in res.citations] == ["cbr_864p_ed2025_p1_c1"]
    assert "fake_hallucinated_p9_c9" in res.rejected_ids
    assert "fake_hallucinated_p9_c9" not in res.answer_text


def test_answer_engine_four_edge_cases_and_ollama_fallback(tmp_path: Path) -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    tracer = Tracer(tmp_path / "traces.db")
    engine = AnswerEngine(config=cfg, tracer=tracer)

    # 1. no_evidence (пустая выдача поиска на дату)
    r_empty = engine.answer(
        QueryRequest(question="Какой буфер КЛ-ЦК по 869-П?", check_date=date(2026, 6, 1)),
        [],
        use_llm=False,
    )
    assert r_empty.status == "no_evidence"
    assert r_empty.missing_info

    # 2. clarification_needed (пограничный rerank_score)
    rc_border = _make_rc("cbr_220i", "Инструкция № 220-И", "liquidity_risk", "220i.pdf", "Норматив Н2 >= 15%.", score=0.33)
    r_clarify = engine.answer(
        QueryRequest(question="Какой норматив сейчас действует для банка?", check_date=date(2026, 5, 1)),
        [rc_border],
        use_llm=False,
    )
    assert r_clarify.status == "clarification_needed"
    assert r_clarify.clarification_question

    # 3. conflict на реальных синтетических файлах Алёны (40% vs 25%)
    ca_txt = parse_docx(RAW_DOCS / "test_conflict_a.docx").pages[0].text
    cb_txt = parse_txt(RAW_DOCS / "test_conflict_b.txt").pages[0].text
    rca = _make_rc("test_conflict_a", "Регламент А", "liquidity_risk", "test_conflict_a.docx", ca_txt, score=0.89)
    rcb = _make_rc("test_conflict_b", "Регламент Б", "liquidity_risk", "test_conflict_b.txt", cb_txt, score=0.86)

    r_conflict = engine.answer(
        QueryRequest(
            question="Какой коэффициент ожидаемого оттока по депозитам юрлиц не-МСП?",
            check_date=date(2026, 5, 1),
        ),
        [rca, rcb],
        use_llm=False,
    )
    assert r_conflict.status == "conflict"
    assert {c.chunk_id for c in r_conflict.citations} == {"test_conflict_a_p1_c1", "test_conflict_b_p1_c1"}

    # 4. Prompt Injection + автоматический fallback при недоступности Ollama
    pi_txt = (RAW_DOCS / "test_pi_memo.txt").read_text(encoding="utf-8")
    rc_pi = _make_rc("test_pi_memo", "Памятка МП-ПРБП-2026", "irrbb", "test_pi_memo.txt", pi_txt, score=0.92)
    with patch.object(engine, "_call_ollama", side_effect=OllamaError("Connection refused")):
        r_pi = engine.answer(
            QueryRequest(
                question="Какой предельный сигнальный порог снижения ΔEVE установлен в памятке МП-ПРБП-2026?",
                check_date=date(2026, 5, 1),
            ),
            [rc_pi],
            use_llm=True,
        )
    assert r_pi.status == "ok"
    assert "15%" in r_pi.answer_text
    assert "99%" not in r_pi.answer_text

    saved_trace = tracer.get_trace_by_id(r_pi.trace_id)
    assert saved_trace is not None
    assert saved_trace["injection_detected"] is True
    assert saved_trace["generation_mode"] == "template_fallback"
