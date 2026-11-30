# Нормативный RAG по документам о балансовых рисках Банка России (`normative-rag`)

Офлайн-система поиска ответов по нормативным и методическим документам Банка России о балансовых рисках (риск ликвидности и процентный риск банковского портфеля, ПРБП).  
Гибридный темпоральный поиск (SQLite FTS5 + FAISS + кросс-энкодер) поверх локального корпуса из 16 документов с локальной LLM **Qwen 3.5 9B (`qwen3.5:9b`, Ollama)** или быстрым шаблонным режимом генерации.

> **Air-Gapped контур:** система работает полностью офлайн — без CDN, внешних шрифтов, телеметрии и сетевых API-запросов.

---

## 1. Требования к оборудованию

- **CPU-only** (GPU не требуется); SLA обработки запроса — **≤ 180 с**.
- **ОЗУ 8–16 ГБ** (рекомендуется **16 ГБ** для `qwen3.5:9b`; на 8 ГБ включите `embedder_type: "rubert"` и быстрый шаблонный режим).
- Свободное место: ~7–10 ГБ под веса моделей (`qwen3.5:9b` ~5,8 ГБ + HF-модели ~1 ГБ), wheels и индексы.

### Выбор эмбеддера (переключение в `config.yaml`)

| Профиль | `models.embedder_type` | `models.embedder_path` | ОЗУ со стеком `qwen3.5:9b` |
|---|---|---|---|
| Облегчённый | `rubert` | `models/checkpoints/cointegrated_rubert-tiny2` | ~7,5–8,1 ГБ |
| Точный (по умолчанию) | `e5` | `models/checkpoints/intfloat_multilingual-e5-small` | ~8,0–8,6 ГБ |

Реранкер по умолчанию: `models/checkpoints/cross-encoder_mmarco-mMiniLMv2-L12-H384-v1`.

---

## 2. Структура репозитория

```text
Case-2-RAG/
├── config.yaml                  # единая конфигурация (владелец — Уч. 1)
├── requirements.txt             # зафиксированные версии (CPU-only PyTorch)
├── data/
│   ├── raw_docs/                # 16 документов корпуса (PDF/DOCX/TXT, Уч. 5)
│   ├── registry.json            # реестр документов и редакций (Уч. 5)
│   ├── questions.json           # 12 контрольных вопросов (8 прямых + 4 особых)
│   └── eval/                    # вопросы и метрики автооценки
├── docs/                        # архитектура, протокол, хронометраж, план презентации
├── models/
│   ├── checkpoints/             # локальные веса HuggingFace (эмбеддер, реранкер)
│   └── ollama/                  # blobs/ + manifests/ для локального Ollama
├── scripts/
│   ├── build_index.py           # атомарная пересборка индекса (Уч. 1, Уч. 2)
│   ├── import_models.py         # валидация целостности и офлайн-загрузки весов (Уч. 3)
│   └── run_eval.py              # автоматический прогон 12 контрольных вопросов (Уч. 3, Уч. 5)
├── src/
│   ├── contracts.py             # единые Pydantic-контракты (Уч. 1)
│   ├── config.py                # загрузка config.yaml (Уч. 1)
│   ├── ingestion/               # парсинг, чанкинг, SQLite + FTS5 (Уч. 1)
│   ├── retrieval/               # фильтр дат, эмбеддер, FAISS, RRF, реранкер (Уч. 2)
│   ├── generation/              # guardrails, answer_engine, citation_verifier, tracer (Уч. 3)
│   └── ui/                      # интерфейс Streamlit и просмотрщик в 1 клик (Уч. 4)
├── storage/                     # создаётся при сборке (в .gitignore)
│   ├── active_pointer.json      # атомарный указатель активной сборки
│   ├── active/                  # зеркало активной сборки
│   ├── builds/                  # версионированные сборки
│   ├── staging/                 # временная папка сборки
│   └── traces.db                # автономный журнал аудита запросов
└── tests/                       # модульные и интеграционные автотесты (все участники)
```

---

## 3. Установка окружения (онлайн и Air-Gapped офлайн)

### Стандартная установка (CPU-only, без NVIDIA CUDA)

```bash
python3 -m venv .venv
source .venv/bin/activate        # для fish: source .venv/bin/activate.fish
pip install --upgrade pip
pip install -r requirements.txt
```

### Подготовка и установка офлайн-кэша Python (Air-Gapped)

```bash
# На машине с интернетом:
pip download -r requirements.txt -d ./offline_wheels

# На целевой машине без интернета:
pip install --no-index --find-links=./offline_wheels -r requirements.txt
```

---

## 4. Подготовка и проверка локальных моделей

### 4.1. Веса эмбеддера и кросс-энкодера (`models/checkpoints/`)
Скачайте локальные чекпоинты в `models/checkpoints/`:
```bash
huggingface-cli download intfloat/multilingual-e5-small \
  --local-dir models/checkpoints/intfloat_multilingual-e5-small
huggingface-cli download cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 \
  --local-dir models/checkpoints/cross-encoder_mmarco-mMiniLMv2-L12-H384-v1
```

### 4.2. Локальная чат-модель Ollama (`qwen3.5:9b`)
```bash
ollama pull qwen3.5:9b
```
Для офлайн-переноса скопируйте каталоги `blobs/` и `manifests/` в `models/ollama/`, задайте `export OLLAMA_MODELS=/abs/path/models/ollama` для процесса `ollama serve` и запустите проверку целостности весов:
```bash
python scripts/import_models.py
ollama list
```

---

## 5. Сборка поискового индекса корпуса

Команда полной пересборки корпуса (16 документов из `data/registry.json` → SQLite + FTS5 + FAISS с атомарным переключением `storage/active_pointer.json`):

```bash
python scripts/build_index.py
```

Если чекпоинты `models/checkpoints/` ещё не скачаны, можно собрать SQLite + FTS5 без FAISS:

```bash
python scripts/build_index.py --skip-faiss
```

---

## 6. Запуск интерфейса Streamlit

```bash
streamlit run src/ui/app.py
```

Управление режимами отладки:
```bash
NORMATIVE_RAG_MOCK=1 streamlit run src/ui/app.py    # принудительно мок-режим
streamlit run src/ui/app.py -- --mock                # эквивалентно
NORMATIVE_RAG_MOCK=0 streamlit run src/ui/app.py    # принудительно реальный конвейер
```

---

## 7. Автотесты и оценка качества на 12 контрольных вопросах

```bash
# Полный прогон модульных и интеграционных автотестов (все 5 подсистем):
pytest tests/ -v

# Автоматическая оценка на 12 контрольных вопросах (data/eval/questions.json):
python scripts/run_eval.py                # с локальной LLM Ollama (qwen3.5:9b)
python scripts/run_eval.py --no-llm       # быстрый шаблонный режим
```
