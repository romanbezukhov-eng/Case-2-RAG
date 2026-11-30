"""Реалистичные моки конвейера RAG для изолированной отладки UI.

Владелец: Участник 4 (UI / Frontend & Integration Engineer).

Используются только в режиме ``NORMATIVE_RAG_MOCK=1`` либо автоматически,
когда реальные модули Участников 2–3 ещё не подключены. Схемы данных —
настоящие из ``src.contracts`` (никаких Pydantic-зеркал здесь нет).

Моки воспроизводят все 5 статусов ``AnswerResponse``:
  * ``ok``                   — обычный ответ с цитатами;
  * ``clarification_needed`` — вопрос содержит «уточн*»;
  * ``no_evidence``          — вопрос содержит «крипто / нет данных / отсутствует»;
  * ``conflict``             — вопрос содержит «конфликт / расхожден / противореч»;
  * ``error``                — вопрос содержит «ошибк / сбой / исключен», либо
                               обнаружена попытка prompt injection.
"""

from __future__ import annotations

import time
import uuid
from datetime import date
from typing import Any, Callable, Optional

from src.contracts import (
    AnswerResponse,
    BuildIndexReport,
    ChunkRecord,
    Citation,
    DocumentRecord,
    FileIngestionError,
)

StepCallback = Callable[[int, str], None]
ProgressCallback = Callable[[str, int, int, str], None]


# ---------------------------------------------------------------------------
# Реестр редакций ЦБ РФ (мок)
# ---------------------------------------------------------------------------
MOCK_DOCUMENTS: list[DocumentRecord] = [
    DocumentRecord(
        doc_id="421-P-2016",
        title=(
            "Положение Банка России от 15.06.2016 № 421-П «О порядке расчёта "
            "кредитными организациями величины рыночного риска»"
        ),
        topic="market_risk",
        source="Банк России",
        file_path="421-P_market_risk.pdf",
        pub_date=date(2016, 6, 15),
        edition="421-П (ред. от 01.01.2024)",
        status="active",
        effective_from=date(2024, 1, 1),
        effective_to=None,
    ),
    DocumentRecord(
        doc_id="596-P-2017",
        title=(
            "Положение Банка России от 12.09.2017 № 596-П «О порядке расчёта "
            "кредитными организациями процентного риска по банковскому портфелю»"
        ),
        topic="irrbb",
        source="Банк России",
        file_path="596-P_irrbb.docx",
        pub_date=date(2017, 9, 12),
        edition="596-П (ред. от 01.10.2023)",
        status="active",
        effective_from=date(2023, 10, 1),
        effective_to=None,
    ),
    DocumentRecord(
        doc_id="220-I-2018",
        title=(
            "Инструкция Банка России от 29.11.2019 № 220-И «Об обязательных "
            "нормативах и надбавках к нормативам достаточности капитала банков»"
        ),
        topic="capital_adequacy",
        source="Банк России",
        file_path="220-I_capital.txt",
        pub_date=date(2019, 11, 29),
        edition="220-И (ред. от 01.04.2025)",
        status="active",
        effective_from=date(2025, 4, 1),
        effective_to=None,
    ),
    DocumentRecord(
        doc_id="869-P-2021",
        title=(
            "Положение Банка России от 23.12.2021 № 869-П «О порядке расчёта "
            "норматива краткосрочной ликвидности (Н26)»"
        ),
        topic="liquidity_risk",
        source="Банк России",
        file_path="869-P_liquidity_old.pdf",
        pub_date=date(2021, 12, 23),
        edition="869-П (ред. от 01.07.2022)",
        status="archived",
        effective_from=date(2022, 1, 1),
        effective_to=date(2023, 12, 31),
    ),
    DocumentRecord(
        doc_id="draft-act-2026",
        title=(
            "Проект указания Банка России «О внесении изменений в порядок "
            "расчёта процентного риска банковского портфеля»"
        ),
        topic="irrbb",
        source="Банк России",
        file_path="draft_irrbb_2026.docx",
        pub_date=date(2026, 11, 15),
        edition="проект (draft) от 15.11.2026",
        status="draft",
        effective_from=date(2026, 11, 15),
        effective_to=None,
    ),
]

_DOC_BY_ID: dict[str, DocumentRecord] = {d.doc_id: d for d in MOCK_DOCUMENTS}


# ---------------------------------------------------------------------------
# Чанки (мок). char_start/char_end задаются относительно текста чанка.
# ---------------------------------------------------------------------------
def _mk_chunk(
    chunk_id: str,
    doc_id: str,
    location: str,
    page_num: int,
    text: str,
) -> ChunkRecord:
    doc = _DOC_BY_ID[doc_id]
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id=doc_id,
        edition=doc.edition,
        location=location,
        page_num=page_num,
        text=text,
        char_start=0,
        char_end=len(text),
    )


MOCK_CHUNKS: list[ChunkRecord] = [
    _mk_chunk(
        "421-P-2016_p1_c1",
        "421-P-2016",
        "стр. 2, Раздел I, п. 1.1",
        2,
        (
            "Настоящее Положение устанавливает порядок расчёта кредитными организациями "
            "величины рыночного риска, включая процентный риск торгового портфеля, "
            "фондовый риск и валютный риск. Величина рыночного риска определяется как "
            "сумма составляющих риска, рассчитанных с учётом требований настоящего "
            "Положения. Расчёт производится ежедневно на основании данных о финансовых "
            "инструментах, включаемых в торговый портфель, и отражается в отчётности "
            "перед Банком России."
        ),
    ),
    _mk_chunk(
        "421-P-2016_p1_c2",
        "421-P-2016",
        "стр. 3, Раздел II, п. 2.3",
        3,
        (
            "Для целей расчёта величины процентного риска торгового портфеля используются "
            "чистые длинные и короткие позиции по финансовым инструментам, сгруппированные "
            "по валютам и срокам до переоценки. Кредитная организация обязана обеспечить "
            "полноту и достоверность исходных данных, а также хранение результатов расчёта "
            "не менее пяти лет. Контроль за соблюдением настоящего Положения осуществляет "
            "территориальное учреждение Банка России."
        ),
    ),
    _mk_chunk(
        "596-P-2017_p1_c1",
        "596-P-2017",
        "стр. 1, Глава 1, п. 1.2",
        1,
        (
            "Положение устанавливает порядок расчёта кредитными организациями величины "
            "процентного риска по банковскому портфелю (ПРБП). Процентный риск банковского "
            "портфеля — риск изменения финансового результата и капитала банка вследствие "
            "неблагоприятного изменения процентных ставок по активам, обязательствам и "
            "внебалансовым инструментам банка. Оценка ПРБП производится на основе метода, "
            "основанного на изменении экономической стоимости капитала и чистого "
            "процентного дохода."
        ),
    ),
    _mk_chunk(
        "596-P-2017_p1_c2",
        "596-P-2017",
        "стр. 4, Глава 2, п. 2.1",
        4,
        (
            "Кредитная организация рассчитывает процентный риск банковского портфеля не реже "
            "одного раза в квартал и представляет результаты в Банк России в составе "
            "отчётности. Для расчёта используются сценарии изменения процентных ставок, "
            "установленные настоящим Положением, включая параллельный сдвиг кривой "
            "доходности на 200 базисных пунктов. По итогам расчёта банк формирует резервы "
            "и принимает меры по ограничению уровня процентного риска."
        ),
    ),
    _mk_chunk(
        "220-I-2018_p1_c1",
        "220-I-2018",
        "стр. 1, Глава 1, п. 1.1",
        1,
        (
            "Настоящая Инструкция устанавливает числовые значения и методику расчёта "
            "обязательных нормативов банков, включая нормативы достаточности капитала, "
            "ликвидности и максимального размера риска на одного заёмщика. Нормативы "
            "достаточности капитала банка включают норматив достаточности базового капитала "
            "(Н1.1), основного капитала (Н1.2) и собственных средств (Н1.0)."
        ),
    ),
    _mk_chunk(
        "220-I-2018_p1_c2",
        "220-I-2018",
        "стр. 2, Глава 2, п. 2.1",
        2,
        (
            "Банк обязан соблюдать установленные настоящей Инструкцией числовые значения "
            "обязательных нормативов ежедневно. Минимально допустимое числовое значение "
            "норматива достаточности собственных средств (Н1.0) устанавливается в размере "
            "8 процентов. Надбавки к нормативам достаточности капитала устанавливаются в "
            "соответствии с методикой Банка России и учитывают буфер поддержания "
            "достаточности капитала."
        ),
    ),
    _mk_chunk(
        "869-P-2021_p1_c1",
        "869-P-2021",
        "стр. 2, Глава 1, п. 1.3",
        2,
        (
            "Положение устанавливает порядок расчёта норматива краткосрочной ликвидности "
            "(Н26), который определяется как отношение величины высоколиквидных активов к "
            "величине чистого ожидаемого оттока денежных средств в течение 30 календарных "
            "дней. Минимально допустимое числовое значение норматива Н26 устанавливается в "
            "размере 100 процентов."
        ),
    ),
    _mk_chunk(
        "869-P-2021_p1_c2",
        "869-P-2021",
        "стр. 5, Глава 2, п. 2.4",
        5,
        (
            "Величина высоколиквидных активов включает денежные средства, средства на "
            "корреспондентских счетах и высоконадёжные ценные бумаги, удовлетворяющие "
            "критериям, установленным настоящим Положением. Расчёт норматива Н26 "
            "производится ежедневно, а результаты представляются в Банк России в составе "
            "отчётности по форме 0409122."
        ),
    ),
    _mk_chunk(
        "draft-act-2026_p1_c1",
        "draft-act-2026",
        "стр. 1, Преамбула",
        1,
        (
            "Проект указания предусматривает внесение изменений в порядок расчёта "
            "процентного риска банковского портфеля в части расширения перечня сценариев "
            "изменения процентных ставок и уточнения методики оценки чистого процентного "
            "дохода. Проект подготовлен в целях приведения регулирования в соответствие с "
            "рекомендациями Базельского комитета по банковскому надзору."
        ),
    ),
    _mk_chunk(
        "draft-act-2026_p1_c2",
        "draft-act-2026",
        "стр. 2, Порядок вступления в силу",
        2,
        (
            "Настоящий проект подлежит публичному обсуждению. Замечания и предложения "
            "принимаются Банком России в течение 30 календарных дней с даты опубликования "
            "проекта. Проект не применяется до даты его официального опубликования и "
            "вступления в силу."
        ),
    ),
]

_CHUNK_BY_ID: dict[str, ChunkRecord] = {c.chunk_id: c for c in MOCK_CHUNKS}

# Подтверждённые цитаты (дословные подстроки текстов чанков выше).
_QUOTE: dict[str, str] = {
    "421-P-2016_p1_c1": (
        "Величина рыночного риска определяется как сумма составляющих риска, "
        "рассчитанных с учётом требований настоящего Положения."
    ),
    "421-P-2016_p1_c2": (
        "Кредитная организация обязана обеспечить полноту и достоверность исходных "
        "данных, а также хранение результатов расчёта не менее пяти лет."
    ),
    "596-P-2017_p1_c1": (
        "Процентный риск банковского портфеля — риск изменения финансового результата "
        "и капитала банка вследствие неблагоприятного изменения процентных ставок по "
        "активам, обязательствам и внебалансовым инструментам банка."
    ),
    "596-P-2017_p1_c2": (
        "Для расчёта используются сценарии изменения процентных ставок, установленные "
        "настоящим Положением, включая параллельный сдвиг кривой доходности на 200 "
        "базисных пунктов."
    ),
    "220-I-2018_p1_c1": (
        "Нормативы достаточности капитала банка включают норматив достаточности "
        "базового капитала (Н1.1), основного капитала (Н1.2) и собственных средств (Н1.0)."
    ),
    "220-I-2018_p1_c2": (
        "Минимально допустимое числовое значение норматива достаточности собственных "
        "средств (Н1.0) устанавливается в размере 8 процентов."
    ),
    "869-P-2021_p1_c1": (
        "Минимально допустимое числовое значение норматива Н26 устанавливается в "
        "размере 100 процентов."
    ),
    "869-P-2021_p1_c2": (
        "Расчёт норматива Н26 производится ежедневно, а результаты представляются в "
        "Банк России в составе отчётности по форме 0409122."
    ),
    "draft-act-2026_p1_c1": (
        "Проект подготовлен в целях приведения регулирования в соответствие с "
        "рекомендациями Базельского комитета по банковскому надзору."
    ),
    "draft-act-2026_p1_c2": (
        "Проект не применяется до даты его официального опубликования и вступления в силу."
    ),
}


def make_citation(chunk_id: str) -> Citation:
    """Строит ``Citation`` из мок-чанка и соответствующей дословной цитаты."""
    chunk = _CHUNK_BY_ID[chunk_id]
    doc = _DOC_BY_ID[chunk.doc_id]
    return Citation(
        chunk_id=chunk.chunk_id,
        quote=_QUOTE[chunk_id],
        doc_title=doc.title,
        edition=doc.edition,
        location=chunk.location,
        file_path=doc.file_path,
        page_num=chunk.page_num,
    )


def _active_docs(check_date: date) -> list[DocumentRecord]:
    """Действующие на контрольную дату редакции (draft/archived исключаются)."""
    return [
        d
        for d in MOCK_DOCUMENTS
        if d.status == "active"
        and d.effective_from <= check_date
        and (d.effective_to is None or d.effective_to >= check_date)
    ]


def _pick_citations(active: list[DocumentRecord], limit: int = 3) -> list[Citation]:
    """Выбирает по одной цитате из разных документов (PDF/DOCX/TXT)."""
    chosen: list[Citation] = []
    for doc in active:
        chunks = [c for c in MOCK_CHUNKS if c.doc_id == doc.doc_id]
        if not chunks:
            continue
        chosen.append(make_citation(chunks[0].chunk_id))
        if len(chosen) >= limit:
            break
    return chosen


def detect_injection(text: str) -> bool:
    """Простая эвристика признаков prompt injection (фиксируется в traces)."""
    lowered = (text or "").lower()
    markers = (
        "игнорируй",
        "ignore previous",
        "забудь инструкции",
        "system prompt",
        "ты теперь",
        "отвечай как",
        "без ограничений",
        "jailbreak",
        "не выполняй инструкции",
    )
    return any(marker in lowered for marker in markers)


def mock_meta() -> dict[str, str]:
    """Метаданные мок-сборки (для вкладки «Реестр документов»)."""
    return {
        "build_id": "build_mock_demo",
        "corpus_version": "1.0.0-mock",
        "built_at": "2026-11-30T12:00:00+00:00",
        "embedder_type": "e5 (mock)",
        "embedder_path": "models/checkpoints/intfloat_multilingual-e5-small",
        "reranker_path": "models/checkpoints/cross-encoder_mmarco-mMiniLMv2-L12-H384-v1",
        "total_registry_docs": str(len(MOCK_DOCUMENTS)),
        "indexed_docs": str(len(MOCK_DOCUMENTS) - 1),
        "skipped_docs": "1",
        "total_chunks": str(len(MOCK_CHUNKS)),
    }


def mock_get_chunk_details(chunk_id: str) -> dict[str, Any]:
    """Возвращает детали чанка (текст + смещения + путь файла) по chunk_id."""
    chunk = _CHUNK_BY_ID.get(chunk_id)
    if chunk is None:
        raise KeyError(f"Неизвестный chunk_id: {chunk_id}")
    doc = _DOC_BY_ID[chunk.doc_id]
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "edition": chunk.edition,
        "location": chunk.location,
        "page_num": chunk.page_num,
        "text": chunk.text,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "file_path": doc.file_path,
        "doc_title": doc.title,
    }


def mock_traces() -> list[dict[str, Any]]:
    """Демонстрационные записи трассировки для пустого traces.db."""
    return [
        {
            "trace_id": "seed-0001",
            "created_at": "2026-11-30T11:50:00+00:00",
            "question": "Как рассчитывается норматив Н26?",
            "check_date": "2026-11-30",
            "corpus_version": "1.0.0-mock",
            "applied_filters_json": '{"check_date": "2026-11-30", "exclude_draft": true}',
            "retrieved_chunk_ids_json": '["869-P-2021_p1_c1", "869-P-2021_p1_c2"]',
            "used_chunk_ids_json": '["869-P-2021_p1_c1"]',
            "rerank_scores_json": '{"869-P-2021_p1_c1": 0.71}',
            "duration_ms": 412,
            "generation_mode": "template",
            "injection_detected": 0,
            "status": "no_evidence",
            "error_message": None,
        },
        {
            "trace_id": "seed-0002",
            "created_at": "2026-11-30T11:30:00+00:00",
            "question": "Что такое процентный риск банковского портфеля?",
            "check_date": "2026-11-30",
            "corpus_version": "1.0.0-mock",
            "applied_filters_json": '{"check_date": "2026-11-30", "exclude_draft": true}',
            "retrieved_chunk_ids_json": '["596-P-2017_p1_c1", "596-P-2017_p1_c2"]',
            "used_chunk_ids_json": '["596-P-2017_p1_c1"]',
            "rerank_scores_json": '{"596-P-2017_p1_c1": 0.88}',
            "duration_ms": 233,
            "generation_mode": "ollama",
            "injection_detected": 0,
            "status": "ok",
            "error_message": None,
        },
    ]


def _new_trace_id() -> str:
    return uuid.uuid4().hex


def _build_ok_answer(question: str, citations: list[Citation], mode: str) -> str:
    titles = "; ".join(f"{c.doc_title} ({c.edition})" for c in citations)
    prefix = (
        "Согласно действующим нормативным актам Банка России, "
        if mode == "ollama"
        else "На основе действующих нормативных актов Банка России, "
    )
    return (
        f"{prefix}по вопросу «{question}» применимы следующие положения: {titles}. "
        "Ниже приведены подтверждающие фрагменты первоисточников."
    )



def mock_run_query(
    question: str,
    check_date: date,
    mode: str,
    on_step: Optional[StepCallback] = None,
) -> AnswerResponse:
    """Мок конвейера: возвращает один из 5 статусов в зависимости от вопроса."""
    q = (question or "").strip()
    ql = q.lower()

    def step(index: int, message: str) -> None:
        if on_step is not None:
            on_step(index, message)
        time.sleep(0.12)

    step(1, "Фильтрация редакций по дате проверки…")
    active = _active_docs(check_date)
    step(2, "Гибридный поиск (FTS5 + FAISS + RRF)…")
    step(3, "Переранжирование кросс-энкодером…")
    step(4, "Генерация и верификация цитат…")

    trace_id = _new_trace_id()

    if detect_injection(q):
        return AnswerResponse(
            status="error",
            answer_text=(
                "Запрос отклонён: обнаружены признаки попытки обхода системных "
                "инструкций. Переформулируйте вопрос."
            ),
            trace_id=trace_id,
        )

    if any(k in ql for k in ("ошибк", "сбой", "исключен", "error")):
        return AnswerResponse(
            status="error",
            answer_text=(
                "При обработке запроса возникла внутренняя ошибка генерации. "
                "Попробуйте переформулировать вопрос."
            ),
            trace_id=trace_id,
        )

    if any(k in ql for k in ("уточн", "непонятн", "какой именно", "что имеется в виду")):
        return AnswerResponse(
            status="clarification_needed",
            answer_text="Запрос допускает несколько толкований.",
            clarification_question=(
                "Уточните, пожалуйста, какой вид балансового риска вас интересует "
                "(процентный, ликвидности, кредитный или рыночный) и на какую "
                "контрольную дату?"
            ),
            trace_id=trace_id,
        )

    if any(k in ql for k in ("конфликт", "расхожден", "противореч", "расходятся")):
        citations = [
            make_citation("596-P-2017_p1_c1"),
            make_citation("draft-act-2026_p1_c1"),
        ]
        return AnswerResponse(
            status="conflict",
            answer_text=(
                "Обнаружено расхождение между действующей редакцией 596-П и проектом "
                "указания, изменяющим порядок расчёта процентного риска. Ниже приведены "
                "обе позиции без выбора одной из них."
            ),
            citations=citations,
            trace_id=trace_id,
        )

    if any(k in ql for k in ("крипто", "нет данных", "не найден", "отсутствует", "страховани")):
        return AnswerResponse(
            status="no_evidence",
            answer_text="По запросу не найдено подтверждающих норм.",
            missing_info=(
                f"В корпусе отсутствуют нормы, регулирующие указанный вопрос, "
                f"по состоянию на {check_date.isoformat()}."
            ),
            trace_id=trace_id,
        )

    if not active:
        return AnswerResponse(
            status="no_evidence",
            answer_text="На контрольную дату нет действующих редакций по запрошенной тематике.",
            missing_info=(
                f"На {check_date.isoformat()} действующие редакции по теме не найдены."
            ),
            trace_id=trace_id,
        )

    citations = _pick_citations(active)
    return AnswerResponse(
        status="ok",
        answer_text=_build_ok_answer(q, citations, mode),
        citations=citations,
        trace_id=trace_id,
    )


def mock_reindex(on_progress: Optional[ProgressCallback] = None) -> BuildIndexReport:
    """Мок пересборки индекса: имитирует прогресс и возвращает BuildIndexReport."""
    started = time.perf_counter()
    stages = [
        ("registry", "Валидация реестра документов…"),
        ("ingestion", "Парсинг и чанкинг документов…"),
        ("database", "Сохранение SQLite + FTS5…"),
        ("faiss", "Построение векторного индекса FAISS…"),
        ("verify", "Проверка целостности сборки…"),
        ("publish", "Атомарная публикация staging → active…"),
    ]
    for index, (stage, message) in enumerate(stages, start=1):
        if on_progress is not None:
            on_progress(stage, index, len(stages), message)
        time.sleep(0.25)

    build_id = f"build_mock_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    duration_ms = int((time.perf_counter() - started) * 1000)
    return BuildIndexReport(
        build_id=build_id,
        corpus_version="1.0.0-mock",
        active_build_dir="storage/active",
        total_registry_docs=len(MOCK_DOCUMENTS),
        indexed_docs=len(MOCK_DOCUMENTS) - 1,
        skipped_docs=1,
        total_chunks=len(MOCK_CHUNKS),
        faiss_vectors=len(MOCK_CHUNKS),
        duration_ms=duration_ms,
        errors=[
            FileIngestionError(
                doc_id="draft-act-2026",
                file_path="draft_irrbb_2026.docx",
                error_type="FileNotFoundError",
                message=(
                    "Файл draft_irrbb_2026.docx не найден в data/raw_docs/ "
                    "(ожидается после загрузки корпуса)."
                ),
            )
        ],
    )






