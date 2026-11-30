# Архитектура системы «Нормативный RAG по документам о балансовых рисках» (`normative-rag`)

**Ответственные за артефакт:** Участник 5 — Алёна (Аналитик / Корпус / QA) совместно с Участником 1 — Максимом (Тимлид / Data & Ingestion)

---

## 1. Двухконтурная схема компонентов и распределение 5 ролей

Система функционирует в полностью изолированном (Air-Gapped) офлайн-контуре на CPU (SLA $\le 180$ с на запрос) и разделена на **контур офлайн-индексации**, **локальное версионируемое хранилище** и **контур обработки запроса**, а также **контур валидации и контроля качества (QA)**. Все модули обмениваются данными исключительно через единые Pydantic-схемы [`src/contracts.py`](file:///home/maksim/Case-2-RAG/src/contracts.py).

```mermaid
flowchart TD
    subgraph IDX["1. Контур офлайн-индексации (Ingestion Pipeline)"]
        C5["Корпус ЦБ РФ: 16 файлов в data/raw_docs/ и data/registry.json (Уч. 5 — Алёна)"]
        P1["Парсинг PDF (fitz), DOCX (таблицы), TXT (UTF-8/CP1251) и regex location (Уч. 1 — Максим)"]
        CH1["Рекурсивный чанкер 500–800 симв., overlap 100, char_start..char_end (Уч. 1 — Максим)"]
        ST1["Сборка в storage/staging/: normative.db (DELETE mode + FTS5) и index.faiss (Уч. 1 — Максим, Уч. 2 — Артём)"]
        PUB["Валидация FAISS.ntotal == chunks > 0 и атомарный os.replace(active_pointer.json) (Уч. 1 — Максим)"]
        C5 --> P1 --> CH1 --> ST1 --> PUB
    end

    subgraph STORE["2. Локальное хранилище и модели (автономный контур)"]
        DB["SQLite + FTS5 unicode61 (normative.db: meta, documents, chunks, chunks_fts)"]
        FAISS["Векторный индекс FAISS IndexFlatIP (index.faiss + faiss_id_map.json)"]
        MDL["Локальные веса models/: Ollama qwen3.5:9b (Q4_K_M) + E5-small / ruBERT-tiny2 + mMARCO Cross-Encoder (Уч. 3 — Роман)"]
        TR["Автономная БД аудита (storage/traces.db: таблица traces) (Уч. 3 — Роман)"]
    end

    subgraph QRY["3. Контур обработки запроса на CPU (SLA <= 180 с)"]
        UI["Главный экран Streamlit app.py: вопрос, check_date, выбор режима LLM / Шаблон (Уч. 4 — Александр)"]
        TF["Темпоральный фильтр FR-3: status != draft AND effective_from <= check_date <= effective_to (Уч. 2 — Артём)"]
        HYB["Гибридный поиск: FTS5 bm25() + FAISS IDSelectorBatch -> RRF (k=60) и дедупликация (Уч. 2 — Артём)"]
        RR["Cross-Encoder Reranker: топ-20 -> сигмоида [0, 1] -> топ-5 RetrievedChunk (Уч. 2 — Артём)"]
        GRD["guardrails.py (OWASP LLM01): очистка zero-width, санитизация инъекций, теги document_data (Уч. 3 — Роман)"]
        ENG["answer_engine.py: роутер 4 особых случаев + Ollama qwen3.5:9b (think=false) / Шаблонный fallback (Уч. 3 — Роман)"]
        VER["citation_verifier.py + tracer.py: проверка [chunk_id] по выдаче и запись в traces.db (Уч. 3 — Роман)"]
        VW["viewer.py: карточки 5 статусов и открытие страницы PDF / фрагмента DOCX, TXT в 1 клик (Уч. 4 — Александр)"]
        UI --> TF --> HYB --> RR --> GRD --> ENG --> VER --> VW --> UI
    end

    subgraph QA["4. Контур валидации, хронометража и приёмки"]
        PYT["pytest tests/test_registry_and_eval.py: проверка 16 файлов, текстового слоя PDF > 50 симв. и 12 вопросов (Уч. 5 — Алёна)"]
        EVL["scripts/run_eval.py: прогон Q01–Q12 и калибровка порогов rerank_score (Уч. 3 — Роман, Уч. 5 — Алёна)"]
        REP["docs/: eval_protocol.md, timing_benchmark.md, presentation_plan.md (Уч. 5 — Алёна)"]
        PYT --> C5
        VER --> TR --> EVL --> REP
    end

    PUB --> DB
    PUB --> FAISS
    TF <--> DB
    HYB <--> DB
    HYB <--> FAISS
    MDL -.-> HYB
    MDL -.-> RR
    MDL -.-> ENG
```

---

## 2. Спецификация слоёв и ключевых архитектурных решений

| Слой / Подсистема | Модули и артефакты | Ключевые инженерные решения | Ответственный |
|---|---|---|---|
| **Корпус и реестр редакций** | `data/raw_docs/` (16 файлов), `data/registry.json`, `data/questions.json` | 12 реальных актов ЦБ РФ (PDF с текстовым слоем, DOCX с таблицами) + 4 синтетических файла аномалий (`test_pi_memo.txt`, `test_conflict_a.docx`, `test_conflict_b.txt`, `cbr_draft_3624u.docx`); явное разделение `pub_date` и `effective_from` / `effective_to`. | **Уч. 5 — Алёна** |
| **Загрузка, чанкинг и атомарная сборка** | `src/contracts.py`, `src/ingestion/` (`parsers.py`, `chunker.py`, `database.py`), `scripts/build_index.py` | Пофайловый `try/except` и детектирование скан-PDF; обход абзацев и таблиц DOCX; чанки 500–800 симв. (перекрытие 100) с точными `char_start..char_end`; SQLite в режиме `PRAGMA journal_mode=DELETE` и публикация через `os.replace(active_pointer.json)`. | **Уч. 1 — Максим** |
| **Темпоральный и гибридный поиск** | `src/retrieval/` (`embedder.py`, `vector_store.py`, `hybrid_search.py`, `reranker.py`) | Предфильтрация документов до поиска (`status != 'draft'`); FTS5 (`bm25()`, `unicode61`) + FAISS (`IndexFlatIP`, `IDSelectorBatch`) с префиксами `"query: "` / `"passage: "` у `multilingual-e5-small` (или `rubert-tiny2`); слияние RRF (`k = 60`) и реранкинг `mmarco-mMiniLMv2` с сигмоидой в `[0, 1]`. | **Уч. 2 — Артём** |
| **Модели, защита, генерация и аудит** | `models/`, `scripts/import_models.py`, `src/generation/` (`guardrails.py`, `answer_engine.py`, `citation_verifier.py`, `tracer.py`), `storage/traces.db` | Локальная модель `qwen3.5:9b` (`Q4_K_M`, `num_ctx: 4096`, `num_predict: 400`, `think: false`, таймаут 140 с) + шаблонный fallback (~2 с); защита OWASP LLM01 (`<document_data>`); роутинг 4 особых случаев (`no_evidence`, `clarification_needed`, `conflict`, Prompt Injection); верификация `[chunk_id]`; журнал `traces.db`. | **Уч. 3 — Роман** |
| **Интерфейс и просмотрщик цитат** | `src/ui/` (`app.py`, `viewer.py`), `README.md` | Кэширование моделей и индексов через `@st.cache_resource`; визуализация 5 статусов `AnswerResponse.status`; открытие процитированной страницы PDF (рендер PyMuPDF с подсветкой) или окна DOCX/TXT в 1 клик; вкладки «Трассировка» и «Реестр документов». | **Уч. 4 — Александр** |
