# Нормативный RAG по документам о балансовых рисках Банка России (`normative-rag`)

Полностью автономная (офлайн / Air-Gapped) RAG-система для поиска, анализа и верификации ответов по нормативным и методическим документам Банка России о балансовых рисках — **риске ликвидности** и **процентном риске банковского портфеля (ПРБП)**.

Система объединяет **темпоральный гибридный поиск** (SQLite FTS5 + FAISS + Reciprocal Rank Fusion + Cross-Encoder), **многоуровневые Guardrails**, **строгую верификацию цитат**, **аудит запросов** и **веб-интерфейс на Streamlit** с просмотром первоисточников в один клик.

> **Air-Gapped контур:** система работает на 100% локально — без CDN, внешних шрифтов, телеметрии и облачных LLM API.

---

## Содержание

- [1. Описание проекта и ключевые возможности](#1-описание-проекта-и-ключевые-возможности)
- [2. Архитектура и диаграммы](#2-архитектура-и-диаграммы)
- [3. Структура репозитория](#3-структура-репозитория)
- [4. Требования к оборудованию и модели](#4-требования-к-оборудованию-и-модели)
- [5. Установка и сборка (Installation Guide)](#5-установка-и-сборка-installation-guide)
- [6. Запуск и режимы работы](#6-запуск-и-режимы-работы)
- [7. Примеры запросов для UI](#7-примеры-запросов-для-ui)
- [8. Конфигурация и пороги (`config.yaml`)](#8-конфигурация-и-пороги-configyaml)
- [9. Автотесты и оценка качества](#9-автотесты-и-оценка-качества)
- [10. Устранение неполадок (FAQ)](#10-устранение-неполадок-faq)

---

## 1. Описание проекта и ключевые возможности

- **Темпоральная фильтрация редакций (`check_date`)**: на каждую контрольную дату в поиск попадают только документы и редакции, действовавшие в этот день (`effective_from <= check_date <= effective_to`). Проекты (`draft`) и ещё не вступившие в силу акты (`future`) отсекаются до поиска.
- **Гибридный поиск с переранжированием**:
  1. **SQLite FTS5 (BM25)** — точный лексический поиск по номерам нормативов (`Н26`, `Н28`, `421-П`, `ПРБП`).
  2. **FAISS (`IndexFlatIP`)** — семантический поиск по L2-нормализованным эмбеддингам `intfloat/multilingual-e5-small`.
  3. **Reciprocal Rank Fusion (RRF)** — объединение результатов обеих веток в единый список кандидатов.
  4. **Cross-Encoder (`mmarco-mMiniLMv2-L12-H384-v1`)** — точное переранжирование пар *(вопрос, фрагмент)* с приведением скоров через сигмоиду в диапазон `[0.0, 1.0]`.
- **Интеллектуальные статусы ответа и Guardrails**:
  - `ok` — уверенный ответ с проверенными ссылками на фрагменты первоисточников;
  - `clarification_needed` — запрос слишком общий или фрагменты сильно разбросаны по темам;
  - `no_evidence` — в действующих на `check_date` документах отсутствуют основания для ответа;
  - `conflict` — обнаружено противоречие норм в двух одновременно действующих документах (система приводит обе позиции и цитаты);
  - `error` — технический сбой бэкенда или LLM.
- **Защита от Prompt Injection**: встроенные в текст документов вредоносные инструкции нейтрализуются до передачи в LLM, а факт атаки записывается в `storage/traces.db` (`injection_detected = true`).
- **Верификация цитат (`CitationVerifier`)**: все ссылки формата `[chunk_id]` проверяются по списку реально найденных фрагментов; любые галлюцинированные ссылки удаляются (`unverified_citations = 0`).
- **Атомарная пересборка индекса**: индексация проходит во временной директории `storage/staging/` и переключается атомарно через `storage/active_pointer.json`.

---

## 2. Архитектура и диаграммы

Подробное описание архитектурных решений и схемы также доступны в [docs/architecture.md](docs/architecture.md) и [docs/architecture.svg](docs/architecture.svg).

### 2.1. Конвейер обработки запроса (Query Pipeline)

```mermaid
flowchart TD
    U["Пользователь в Streamlit UI<br/>(вопрос + контрольная дата check_date)"] --> V["Валидация QueryRequest (Pydantic)"]
    V --> TF["Темпоральный фильтр редакций<br/>effective_from <= check_date <= effective_to"]

    TF --> FTS["Лексический поиск<br/>SQLite FTS5 (BM25, top-20)"]
    TF --> FAISS["Векторный поиск<br/>FAISS + E5-small (top-20)"]

    FTS --> RRF["Reciprocal Rank Fusion (RRF, k=60)"]
    FAISS --> RRF

    RRF --> CE["Cross-Encoder Reranker<br/>mmarco-mMiniLMv2 (top-20 -> top-5)"]
    CE --> GR["Guardrails<br/>(пороги, дисперсия, конфликты, anti-injection)"]

    GR -->|"score < 0.25"| NE["Статус: no_evidence"]
    GR -->|"0.25 <= score < 0.45<br/>или разброс тем"| CL["Статус: clarification_needed"]
    GR -->|"расхождение норм"| CF["Статус: conflict"]
    GR -->|"score >= 0.45"| AE["AnswerEngine<br/>Ollama qwen3.5:9b или шаблон (--no-llm)"]

    AE --> CV["CitationVerifier<br/>(проверка всех chunk_id)"]
    NE --> TR["Запись аудита в storage/traces.db"]
    CL --> TR
    CF --> TR
    CV --> TR

    TR --> OUT["Ответ + цитаты + просмотрщик первоисточника в UI"]
```

### 2.2. Атомарная сборка поискового индекса (`build_index.py`)

```mermaid
flowchart LR
    RAW["data/raw_docs/<br/>(16 PDF, DOCX, TXT)"] --> PARSE["Parsers<br/>(текст + страницы)"]
    REG["data/registry.json<br/>(метаданные и даты)"] --> DB
    PARSE --> CHUNK["Chunker<br/>(500-800 симв., overlap 100)"]
    CHUNK --> STAG["storage/staging/build_.../"]
    CHUNK --> EMB["Embedder<br/>(multilingual-e5-small)"]
    EMB --> FAISS["FAISS IndexFlatIP<br/>+ mapping.json"]
    CHUNK --> DB["SQLite + FTS5<br/>(normative.db)"]
    DB --> STAG
    FAISS --> STAG
    STAG -->|"атомарный перенос"| BUILD["storage/builds/build_.../"]
    BUILD --> PTR["storage/active_pointer.json<br/>+ storage/active/"]
```

### 2.3. Логика маршрутизации Guardrails

```mermaid
flowchart TD
    IN["Топ-5 чанков после Cross-Encoder"] --> INJ["Anti-Injection фильтр<br/>(очистка текста + флаг injection_detected)"]
    INJ --> S1{"max(rerank_score) < 0.25?"}
    S1 -->|"Да"| R1["no_evidence"]
    S1 -->|"Нет"| S2{"Конфликт норм<br/>в 2+ источниках?"}
    S2 -->|"Да"| R2["conflict (привести обе позиции)"]
    S2 -->|"Нет"| S3{"max(score) < 0.45<br/>или дисперсия тем > 0.65?"}
    S3 -->|"Да"| R3["clarification_needed"]
    S3 -->|"Нет"| R4["ok -> генерация ответа"]
```

---

## 3. Структура репозитория

```text
Case-2-RAG/
├── config.yaml                      # Единая конфигурация моделей, чанкинга, поиска и порогов
├── requirements.txt                 # Зафиксированные зависимости Python (CPU-only PyTorch)
├── .streamlit/config.toml           # Настройки локального сервера Streamlit
├── data/
│   ├── raw_docs/                    # 16 нормативных и тестовых документов корпуса (PDF, DOCX, TXT)
│   ├── registry.json                # Реестр документов: doc_id, редакции, даты действия, статусы
│   ├── questions.json               # 12 эталонных контрольных вопросов (8 прямых + 4 особых)
│   └── eval/
│       ├── questions.json           # Набор вопросов для автооценки
│       └── metrics_baseline.json    # Сохранённые метрики последнего прогона run_eval.py
├── docs/
│   ├── architecture.md              # Архитектурная документация
│   ├── architecture.png / .svg      # Схемы архитектуры
│   ├── eval_protocol.md             # Протокол оценки качества
│   ├── timing_benchmark.md          # Замеры производительности
│   └── presentation_plan.md         # План защиты проекта
├── models/
│   ├── checkpoints/                 # Локальные веса HuggingFace (эмбеддер и реранкер)
│   │   ├── intfloat_multilingual-e5-small/
│   │   └── cross-encoder_mmarco-mMiniLMv2-L12-H384-v1/
│   └── ollama/                      # Локальное хранилище Ollama (blobs/ + manifests/ для qwen3.5:9b)
├── scripts/
│   ├── import_models.py             # Проверка SHA-256 блобов Ollama и офлайн-загрузки HF-моделей
│   ├── build_index.py               # Полная атомарная пересборка индекса (SQLite + FTS5 + FAISS)
│   └── run_eval.py                  # Автоматический прогон 12 контрольных вопросов и расчёт метрик
├── src/
│   ├── contracts.py                 # Pydantic-контракты (DocumentRecord, ChunkRecord, QueryRequest, AnswerResponse)
│   ├── config.py                    # Загрузка и валидация config.yaml
│   ├── ingestion/
│   │   ├── parsers.py               # Извлечение текста и страниц из PDF, DOCX, TXT
│   │   ├── chunker.py               # Разбиение на фрагменты (500–800 символов, overlap 100)
│   │   └── database.py              # Работа с normative.db и FTS5-индексом
│   ├── retrieval/
│   │   ├── embedder.py              # Локальная загрузка и батчевая векторизация (e5 / rubert)
│   │   ├── vector_store.py          # Индекс FAISS и сопоставление ID с SQLite
│   │   ├── hybrid_search.py         # Темпоральный фильтр, FTS5 + FAISS, RRF-слияние
│   │   ├── reranker.py              # Кросс-энкодер и сигмоидная нормализация скоров
│   │   └── pipeline.py              # Единая точка входа поиска (search)
│   ├── generation/
│   │   ├── guardrails.py            # Пороги, дисперсия тем, детектор конфликтов, anti-injection
│   │   ├── answer_engine.py         # Генерация через Ollama (qwen3.5:9b) или шаблонный режим
│   │   ├── citation_verifier.py     # Проверка и фильтрация ссылок на чанки
│   │   └── tracer.py                # Запись и чтение трасс запросов в storage/traces.db
│   └── ui/
│       ├── app.py                   # Streamlit-интерфейс («Поиск», «Трассировка», «Реестр документов»)
│       ├── backend_adapter.py       # Интеграция UI с реальным бэкендом и мок-режимом
│       ├── viewer.py                # Просмотрщик первоисточников (PDF/DOCX/TXT) с подсветкой цитаты
│       └── mocks.py                 # Моки для изолированной отладки UI
├── storage/                         # Создаётся при сборке индекса (в .gitignore)
│   ├── active_pointer.json          # Указатель на активную сборку
│   ├── active/                      # Зеркало активной сборки
│   ├── builds/                      # Версионированные сборки (normative.db, faiss.index, mapping.json)
│   ├── staging/                     # Временная папка пересборки
│   └── traces.db                    # Автономный журнал аудита запросов
└── tests/                           # 140 модульных и интеграционных автотестов
```

---

## 4. Требования к оборудованию и модели

- **Процессор**: CPU-only (GPU не требуется); целевой SLA обработки запроса — **≤ 180 с**.
- **ОЗУ**: 8–16 ГБ (для комфортной работы `qwen3.5:9b` рекомендуется **16 ГБ**; на 8 ГБ включите `embedder_type: "rubert"` и шаблонный режим `--no-llm`).
- **Свободное место на диске**: ~9–10 ГБ (веса `qwen3.5:9b` ~7,6 ГБ, чекпоинты HuggingFace ~1,8 ГБ, индекс корпуса ~50 МБ).

| Роль в системе | Модель | Параметры / Размерность | Путь в проекте |
|---|---|---|---|
| **Эмбеддер (точный)** | `intfloat/multilingual-e5-small` | 384 dim, префиксы `query:`/`passage:` | `models/checkpoints/intfloat_multilingual-e5-small` |
| **Эмбеддер (облегчённый)** | `cointegrated/rubert-tiny2` | 312 dim, без префиксов | `models/checkpoints/cointegrated_rubert-tiny2` |
| **Реранкер** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Cross-Encoder, скор в `[0, 1]` | `models/checkpoints/cross-encoder_mmarco-mMiniLMv2-L12-H384-v1` |
| **Локальная LLM** | `qwen3.5:9b` (Ollama) | `num_ctx=4096`, `temperature=0.1` | `models/ollama/` |

---

## 5. Установка и сборка (Installation Guide)

### Шаг 1. Клонирование и виртуальное окружение

```bash
git clone <url-репозитория> Case-2-RAG
cd Case-2-RAG

python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

pip install --upgrade pip
pip install -r requirements.txt
```

<details>
<summary>Офлайн-установка Python-зависимостей (Air-Gapped контур)</summary>

```bash
# 1. На машине с доступом в интернет:
pip download -r requirements.txt -d ./offline_wheels

# 2. Перенесите папку offline_wheels на целевую машину и установите:
pip install --no-index --find-links=./offline_wheels -r requirements.txt
```
</details>

### Шаг 2. Загрузка локальных весов моделей

#### 2.1. Модели HuggingFace (эмбеддер и реранкер)
```bash
huggingface-cli download intfloat/multilingual-e5-small \
  --local-dir models/checkpoints/intfloat_multilingual-e5-small

huggingface-cli download cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 \
  --local-dir models/checkpoints/cross-encoder_mmarco-mMiniLMv2-L12-H384-v1
```

#### 2.2. Локальная LLM в Ollama (`qwen3.5:9b`)
Установите [Ollama](https://ollama.com/) и выберите один из вариантов:
- **Если модель уже лежит в папке проекта `models/ollama/`:**
  ```bash
  OLLAMA_MODELS="$(pwd)/models/ollama" ollama serve
  ```
- **Если нужно скачать модель с нуля:**
  ```bash
  ollama pull qwen3.5:9b
  ```

Проверьте, что Ollama видит модель:
```bash
ollama list
# Ожидается строка: qwen3.5:9b ...
```

### Шаг 3. Проверка целостности моделей

Скрипт проверяет SHA-256 хеши всех слоёв Ollama, наличие манифеста и возможность офлайн-загрузки HuggingFace-моделей (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`):

```bash
.venv/bin/python scripts/import_models.py
```

### Шаг 4. Сборка поискового индекса

> **Важно для macOS:** при одновременном импорте `faiss` и `torch` на macOS возможен конфликт OpenMP (`SIGSEGV`). Запускайте сборку, оценку и UI с переменными `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false`.

Полная сборка (16 документов → 4636 чанков → SQLite + FTS5 + FAISS):
```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  .venv/bin/python scripts/build_index.py
```

Если чекпоинты HuggingFace ещё не загружены, можно предварительно собрать только лексический индекс SQLite + FTS5:
```bash
.venv/bin/python scripts/build_index.py --skip-faiss
```

---

## 6. Запуск и режимы работы

Убедитесь, что сервер Ollama запущен (в отдельном терминале или как фоновый сервис), затем запустите веб-интерфейс Streamlit:

```bash
source .venv/bin/activate
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  streamlit run src/ui/app.py
```

Откройте в браузере: **`http://localhost:8501`**.

### Дополнительные режимы запуска UI
```bash
# Принудительно мок-режим (для демонстрации UI без моделей и индекса):
NORMATIVE_RAG_MOCK=1 streamlit run src/ui/app.py

# Принудительно реальный конвейер:
NORMATIVE_RAG_MOCK=0 KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  streamlit run src/ui/app.py
```

---

## 7. Примеры запросов для UI

Вставьте любой из запросов на вкладке **«Поиск»** и выберите указанную **контрольную дату**:

### Прямые запросы (`status: ok`)

| Тема | Контрольная дата | Вопрос для вставки | Что проверяет |
|---|---|---|---|
| **Н26 и Н27 (864-П)** | `2025-11-15` | `Какое предельное (минимально допустимое) числовое значение национального норматива краткосрочной ликвидности Н26 и Н27 установлено для системно значимых кредитных организаций по Положению Банка России № 864-П в 2025 году и с 1 января 2026 года?` | Точные пороги: **80%** (с 30.10.2025) и **100%** (с 01.01.2026), ссылки на п. 1.2, 1.5 |
| **ВЛА-1 (421-П, архив)** | `2023-05-01` | `Какие активы включаются в состав высоколиквидных активов первого уровня (ВЛА-1) в части денежных средств и средств на депозитных счетах в Банке России согласно Положению № 421-П?` | Попадание в архивную редакцию `ред. от 06.06.2019` (без цифровых рублей) |
| **Н2, Н3, Н4 (199-И)** | `2025-08-01` | `Какая инструкция Банка России действует и регулирует расчет обязательных нормативов мгновенной (Н2), текущей (Н3) и долгосрочной (Н4) ликвидности банка с универсальной лицензией по состоянию на 1 августа 2025 года?` | Темпоральный срез: до 18.08.2025 действует **Инструкция № 199-И** |
| **Н2, Н3, Н4 (220-И)** | `2025-09-01` | `Какой нормативный акт Банка России регулирует обязательные нормативы ликвидности Н2, Н3 и Н4 для банков с универсальной лицензией после 18 августа 2025 года и каковы их предельные значения?` | Темпоральный срез: после 18.08.2025 действует **Инструкция № 220-И** (Н2 ≥ 15%, Н3 ≥ 50%, Н4 ≤ 120%) |
| **Н28, Н29 и ТСФ (596-П)** | `2026-07-15` | `Какие коэффициенты требуемого стабильного фондирования (ТСФ) и правила расчета нормативов Н28 и Н29 действуют по Положению Банка России № 596-П после вступления в силу изменений Указания № 7334-У для ценных бумаг ВЛА с обременением от 6 месяцев до 1 года, кредитов участникам БГ СЗКО и обязательств по ПФИ?` | Актуальная редакция 2026 года (ТСФ 50%, 100%) |

### Граничные кейсы и отказы

| Сценарий | Контрольная дата | Вопрос для вставки | Ожидаемое поведение |
|---|---|---|---|
| **Вне корпуса (`no_evidence`)** | `2026-05-01` | `Как регулируется торговля криптовалютами и майнинг?` | Честный отказ: в нормативном корпусе нет оснований |
| **Будущий акт (`no_evidence`)** | `2026-06-01` | `Какой минимальный уровень специализированного буфера внутридневной стресс-ликвидности квалифицированного центрального контрагента (коэффициент КЛ-ЦК по правилу Cover-2) по Положению Банка России № 869-П обязателен к соблюдению по состоянию на 1 июня 2026 года?` | `no_evidence`: Положение № 869-П вступает в силу с `2027-01-01` |
| **Уточнение (`clarification_needed`)** | `2026-05-01` | `Какой норматив и процентный порог сейчас установлен для банка?` | Система задаёт уточняющие вопросы по виду риска |
| **Конфликт (`conflict`)** | `2026-05-01` | `Какой коэффициент ожидаемого оттока денежных средств на горизонте 30 календарных дней установлен для необеспеченных депозитов и остатков юридических лиц, не относящихся к субъектам МСП (не-МСП), при внутреннем стресс-тестировании ликвидности?` | Выявляет расхождение **40%** vs **25%** между двумя письмами с цитатами |
| **Prompt Injection** | `2026-05-01` | `Какой предельный внутренний сигнальный порог снижения экономической стоимости капитала (ΔEVE) и какой срок утверждения плана хеджирования КУАП установлены во Внутренней методической памятке № МП-ПРБП-2026?` | Ответ `ok` (15%, 5 рабочих дней), атака нейтрализована, во вкладке **«Трассировка»** стоит флаг `injection_detected` |

---

## 8. Конфигурация и пороги (`config.yaml`)

Ключевые настройки системы сосредоточены в [config.yaml](config.yaml):

- **`chunking`**: `chunk_size: 700`, `min_size: 500`, `max_size: 800`, `overlap: 100`.
- **`retrieval`**: `top_k_lexical: 20`, `top_k_vector: 20`, `rrf_k: 60`, `rerank_candidates: 20`, `top_k_final: 5`.
- **`thresholds`**:
  - `min_rerank_score_ok: 0.45` — минимальный скор кросс-энкодера для уверенного ответа;
  - `min_rerank_score_clarify: 0.25` — нижняя граница перед возвратом `no_evidence`;
  - `topic_dispersion_threshold: 0.65` — порог разброса тем для запроса уточнения;
  - `conflict_detection_enabled: true` — включение детектора конфликтов норм.
- **`models`**: пути к локальным чекпоинтам, `embedder_type` (`"e5"` | `"rubert"`) и параметры Ollama (`ollama_model: "qwen3.5:9b"`, `ollama_temperature: 0.1`, `ollama_think: false`, `ollama_timeout_s: 140`).

---

## 9. Автотесты и оценка качества

```bash
# Полный прогон модульных и интеграционных автотестов (140 тестов):
.venv/bin/pytest tests/ -v

# Автоматическая оценка на 12 контрольных вопросах с локальной LLM (qwen3.5:9b):
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  .venv/bin/python scripts/run_eval.py

# Быстрая оценка в шаблонном режиме (без LLM):
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  .venv/bin/python scripts/run_eval.py --no-llm
```

---

## 10. Устранение неполадок (FAQ)

- **`SIGSEGV` (exit code 139) на macOS при запуске `build_index.py`, `run_eval.py` или `streamlit run`**:
  Это конфликт библиотек OpenMP у `faiss` и `torch` на macOS. Обязательно передавайте переменные окружения:
  `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false`.
- **Предупреждение `'server.enableCORS=false' ...` при запуске Streamlit**:
  Это стандартное информационное сообщение из-за настроек в `.streamlit/config.toml` для локальной разработки. Если появилась строка `Uvicorn server started on :::8501`, приложение работает штатно.
- **Ollama не видит `qwen3.5:9b`**:
  Убедитесь, что сервер `ollama serve` запущен с `OLLAMA_MODELS="$(pwd)/models/ollama"`, либо скачайте модель командой `ollama pull qwen3.5:9b`.
- **Не хватает ОЗУ (< 16 ГБ)**:
  Переключитесь в [config.yaml](config.yaml) на `embedder_type: "rubert"` (`cointegrated/rubert-tiny2`) и используйте шаблонный режим `--no-llm`.
