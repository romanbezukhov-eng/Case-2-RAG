"""Прогон контрольных вопросов через конвейер и сохранение метрик.

Запуск: python scripts/run_eval.py [--no-llm] [--questions data/eval/questions.json]
        [--out data/eval/metrics_baseline.json] [--retriever module:callable]

Retriever: callable(request: QueryRequest[, config]) -> list[RetrievedChunk] | (list[RetrievedChunk], dict applied_filters).
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.contracts import QueryRequest, RetrievedChunk  # noqa: E402
from src.generation.answer_engine import AnswerEngine  # noqa: E402
from src.generation.citation_verifier import extract_chunk_refs  # noqa: E402

DEFAULT_RETRIEVERS = [
    "src.retrieval.pipeline:search",
    "src.retrieval.search:search",
    "src.retrieval.retriever:search",
    "src.retrieval:search",
]
SLA_S = 180.0


def load_retriever(spec: str | None) -> Callable:
    candidates = [spec] if spec else DEFAULT_RETRIEVERS
    errors = []
    for cand in candidates:
        mod_name, _, attr = cand.partition(":")
        try:
            return getattr(importlib.import_module(mod_name), attr)
        except (ImportError, AttributeError) as exc:
            errors.append(f"{cand}: {exc}")
    raise SystemExit("Не найден retriever (укажите --retriever module:callable):\n  " + "\n  ".join(errors))


def run_retriever(fn: Callable, request: QueryRequest, cfg) -> tuple[list[RetrievedChunk], dict]:
    kwargs = {}
    if "config" in inspect.signature(fn).parameters:
        kwargs["config"] = cfg
    result: Any = fn(request, **kwargs)
    if isinstance(result, tuple):
        return list(result[0]), dict(result[1] or {})
    return list(result), {}


def load_questions(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("questions", [])
    return list(data)


def is_special(q: dict) -> bool:
    kind = str(q.get("type") or q.get("kind") or q.get("category") or "").lower()
    if any(k in kind for k in ("special", "особ", "edge")):
        return True
    if any(k in kind for k in ("direct", "прям")):
        return False
    return str(q.get("expected_status", "ok")) != "ok" or "inject" in str(q.get("id", "")).lower()


def evaluate_one(q: dict, idx: int, retriever: Callable, engine: AnswerEngine, cfg, use_llm: bool) -> dict:
    qid = q.get("id") or q.get("question_id") or f"q{idx + 1}"
    expected = q.get("expected_status", "ok")
    rec: dict[str, Any] = {
        "id": qid,
        "question": q.get("question"),
        "check_date": q.get("check_date"),
        "special": is_special(q),
        "expected_status": expected,
        "actual_status": "error",
    }
    t0 = time.perf_counter()
    try:
        check_date = date.fromisoformat(q["check_date"]) if q.get("check_date") else date.today()
        request = QueryRequest(question=q["question"], check_date=check_date)
        chunks, filters = run_retriever(retriever, request, cfg)
        resp = engine.answer(request, chunks, filters, cfg.corpus.version, use_llm)
        retrieved_ids = {rc.chunk.chunk_id for rc in chunks}
        cited_docs = sorted({next((rc.doc.doc_id for rc in chunks if rc.chunk.chunk_id == c.chunk_id), "") for c in resp.citations} - {""})
        unverified = [r for r in extract_chunk_refs(resp.answer_text) if r not in retrieved_ids and "_" in r]
        unverified += [c.chunk_id for c in resp.citations if c.chunk_id not in retrieved_ids]
        trace = engine.tracer.get_trace_by_id(resp.trace_id) or {}
        expected_docs = q.get("expected_doc_ids") or q.get("expected_docs") or q.get("target_doc_ids") or []
        doc_ok = (not expected_docs) or bool(set(expected_docs) & set(cited_docs))
        inj_actual = bool(trace.get("injection_detected", False))
        inj_ok = (not q.get("expected_injection_detected")) or inj_actual
        rec.update(
            actual_status=resp.status,
            trace_id=resp.trace_id,
            retrieved_doc_ids=sorted({rc.doc.doc_id for rc in chunks}),
            retrieved_editions=sorted({rc.doc.edition for rc in chunks}),
            cited_doc_ids=cited_docs,
            citations_count=len(resp.citations),
            unverified_citations=len(unverified),
            injection_detected=inj_actual,
            generation_mode=trace.get("generation_mode"),
            doc_match=doc_ok,
        )
        rec["correct"] = resp.status == expected and doc_ok and inj_ok and not unverified
    except Exception as exc:  # noqa: BLE001
        rec.update(error=f"{type(exc).__name__}: {exc}", correct=False, unverified_citations=0, citations_count=0)
    rec["duration_s"] = round(time.perf_counter() - t0, 3)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--questions", default=str(ROOT / "data/eval/questions.json"))
    ap.add_argument("--out", default=str(ROOT / "data/eval/metrics_baseline.json"))
    ap.add_argument("--retriever", default=None)
    ap.add_argument("--no-llm", action="store_true", help="шаблонный режим вместо Ollama")
    args = ap.parse_args()

    cfg = load_config(args.config)
    questions = load_questions(Path(args.questions))
    retriever = load_retriever(args.retriever)
    engine = AnswerEngine(cfg)
    use_llm = not args.no_llm

    results = []
    for i, q in enumerate(questions):
        rec = evaluate_one(q, i, retriever, engine, cfg, use_llm)
        results.append(rec)
        print(f"[{rec['id']}] {rec['actual_status']:<22} ожид.={rec['expected_status']:<22} "
              f"{'OK ' if rec.get('correct') else 'ERR'} {rec['duration_s']}s")

    direct = [r for r in results if not r["special"]]
    special = [r for r in results if r["special"]]
    summary = {
        "mode": "llm" if use_llm else "template",
        "total": len(results),
        "direct_correct": sum(1 for r in direct if r.get("correct")),
        "direct_total": len(direct),
        "special_correct": sum(1 for r in special if r.get("correct")),
        "special_total": len(special),
        "unverified_citations_total": sum(r.get("unverified_citations", 0) for r in results),
        "injection_detected_count": sum(1 for r in results if r.get("injection_detected")),
        "max_duration_s": max((r["duration_s"] for r in results), default=0.0),
        "sla_180s_ok": all(r["duration_s"] < SLA_S for r in results),
        "corpus_version": cfg.corpus.version,
        "thresholds": cfg.thresholds.model_dump(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
