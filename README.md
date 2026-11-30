# Case-2-RAG

## Установка локальных моделей

Модели не хранятся в репозитории (объём ~6 ГБ для Ollama и ~1 ГБ для HF-чекпоинтов).

1. Установить Ollama и загрузить модель:
   ```bash
   ollama pull qwen3.5:9b
   ```
2. Скачать чекпоинты эмбеддера и реранкера в `models/checkpoints/`:
   - `intfloat/multilingual-e5-small`
   - `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
3. Проверить окружение:
   ```bash
   python scripts/import_models.py --skip-hash
   ```

Если Ollama запущен с нестандартным каталогом моделей, задайте переменную `OLLAMA_MODELS` до `ollama serve`.