# Интеграция retrieval

```python
class RetrievalPipeline:
    def __init__(
        self,
        build_dir: str | Path,
        config: AppConfig,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None: ...

    def search(self, request: QueryRequest) -> list[RetrievedChunk]: ...
```

Пример из корня проекта для уже опубликованной сборки:

```python
from datetime import date

from src.config import load_config
from src.contracts import QueryRequest
from src.ingestion.database import resolve_active_build_dir
from src.retrieval.pipeline import RetrievalPipeline

config = load_config()
build_dir = resolve_active_build_dir(
    config.storage.active_pointer_path,
    config.storage.active_dir,
)
pipeline = RetrievalPipeline(build_dir, config)
hits = pipeline.search(
    QueryRequest(question="Как рассчитывается норматив ликвидности?", check_date=date(2026, 5, 1))
)
```

## Участник №1 — сборка

Публикуйте `normative.db`, `faiss_id_map.json` и `index.faiss` вместе через существующий сборщик. Порядок чанков при векторизации должен совпадать с порядком `faiss_id` в SQLite и маппинге. `meta.build_id` в SQLite должен совпадать с именем версионированной директории. Для retrieval нужен полный набор артефактов из `storage/builds/<build_id>`. Если resolver вернул резервный `storage/active`, считайте версионированную сборку недоступной.

## Участник №3 — модели и генерация

Нужны Python 3.10+, SQLite с FTS5, Pydantic v2, NumPy, FAISS CPU и для реального инференса CPU-сборка PyTorch и Sentence Transformers по согласованным зависимостям проекта. Стандартная загрузка использует локальные каталоги `config.models.embedder_path` и `config.models.reranker_path` и офлайн-режим. Относительные пути к моделям считаются от рабочей директории процесса. Эмбеддер при запросе должен совпадать с эмбеддером сборки. При смене эмбеддера пересоберите индекс.

Для генерации используйте исходные поля `hit.chunk` и `hit.doc` и оценки `lexical_score`, `vector_score`, `rerank_score`. Результат отсортирован по убыванию `rerank_score` и ограничен `config.retrieval.top_k_final`, по умолчанию пятью фрагментами. `[]` означает отсутствие кандидатов. Ошибки SQLite, FAISS, загрузки или инференса модели и ошибки валидации передаются вызывающему коду. Обрабатывайте их как сбой поиска отдельно от пустой выдачи.

## Участник №4 — переиспользование и смена сборки

Кэшируйте `RetrievalPipeline` по разрешённому версионированному пути и используемой конфигурации. В Streamlit для этого подходит `st.cache_resource`. При обновлении `active_pointer.json` снова разрешите путь и создайте новый экземпляр для новой сборки. Дайте текущим запросам завершиться на старом экземпляре и сохраняйте его каталог до их завершения. Одинаковый экземпляр переиспользует индекс и обе модели между запросами.

В тестах можно передать моки через `embedder=` и `reranker=`. SQLite и FAISS при этом используются по обычному пути. Формат FAISS не содержит идентификатора сборки или контрольной суммы, поэтому используйте только доверенные неизменяемые каталоги. Реранкер ограничивает пару 512 токенами. Скорость на реальном корпусе и моделях нужно измерить отдельно.
