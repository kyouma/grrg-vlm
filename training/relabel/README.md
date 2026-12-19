# Текстовая псевдоразметка PadChest

`prep_relabel.py` формирует входные исследования, `relabel.py` получает ответы Qwen через vLLM, `relabel_prompts.py` содержит инструкции и парсер, `build_synth.py` собирает обучающий набор.

Команды ниже выполняются на узле из каталога `training/`. Входы и результаты находятся в `work/relabel/`; сервер использует отдельный контейнер, клиент — отдельное CPU-окружение.

## Подготовка клиента и модели

```bash
python3.10 -m venv .venvs/relabel
.venvs/relabel/bin/pip install -r requirements-relabel.txt
mkdir -p work/logs work/relabel
```

Для текстовой разметки используется Qwen3.8-27B. Подготовьте локальный HF-каталог модели в `models/qwen/`, содержащий веса, конфигурацию и токенизатор. Для сервера используется образ `vllm/vllm-openai:v0.31.0-cu129`. Образ можно заранее получить командой `docker pull vllm/vllm-openai:v0.31.0-cu129`.

## Сервер vLLM

Выберите выделенные GPU. `serve.py` проверяет их наличие, использование памяти и загрузку перед запуском. Сервер публикуется на loopback-интерфейсе узла; модель монтируется read-only.

```bash
python relabel/serve.py --model models/qwen --gpus 0,1 --dry-run
nohup timeout --signal=TERM --kill-after=60s 12h \
  python relabel/serve.py --model models/qwen --gpus 0,1 \
  > work/logs/qwen-server.log 2>&1 &
SERVER_JOB=$!
echo "PID: $SERVER_JOB"
ps -p "$SERVER_JOB" -o pid,pgid,user,args
tail -f work/logs/qwen-server.log
```

Дождитесь готовности API `http://127.0.0.1:8000/v1/models`. Сервер запускается с именем контейнера `cxr-qwen`, именем модели API `m`, контекстом 32768 токенов, tensor parallel по числу указанных GPU и долей памяти 0.90. `--port`, `--name`, `--max-model-len`, `--gpu-memory-utilization` и `--image` переопределяют эти настройки.

Для завершения работы собственного сервера:

```bash
docker stop cxr-qwen
```

Остановите сервер после текстовой генерации перед следующими GPU-стадиями обучения или локализации.

## Входы и демонстрации

- `items_new.jsonl`: исходные исследования PadChest вне PadChest-GR и его validation/test-пациентов.
- `items_gr.jsonl`: исследования PadChest-GR с полем `split` и эталонными находками `gold`.
- `labels.json`: словари меток и правила отбора.

Для демонстраций используется только `split=train`. `Cover(pool)(item, k=16)` подбирает до двух похожих исследований для каждой исходной фразы и дополняет их study-level kNN до 16. Само исследование и повторы исключаются. Демонстрации с покрытием фраз располагаются ближе к запросу.

Диалог: `SYSTEM`, пары `query(example)` / `answer(example)`, затем `query(item)`. Ответ — JSON со списком `findings`, полями `labels`, `es`, `en`. `parse(content, item)` проверяет метки и возвращает находки с признаком `abnormal` и список ошибок.

## Генерация

Сначала выполните проверку входов и малый запуск в отдельный файл:

```bash
.venvs/relabel/bin/python relabel/relabel.py \
  --items work/relabel/items_new.jsonl --fewshot-items work/relabel/items_gr.jsonl \
  --output work/relabel/smoke.jsonl --limit 4 --dry-run
.venvs/relabel/bin/python relabel/relabel.py \
  --items work/relabel/items_new.jsonl --fewshot-items work/relabel/items_gr.jsonl \
  --output work/relabel/smoke.jsonl --limit 4 --concurrency 2
```

После проверки результатов малого запуска выполните полную генерацию с выбранным бюджетом времени:

```bash
nohup timeout --signal=TERM --kill-after=60s 12h \
  .venvs/relabel/bin/python relabel/relabel.py \
  --items work/relabel/items_new.jsonl --fewshot-items work/relabel/items_gr.jsonl \
  --output work/relabel/results.jsonl > work/logs/qwen-generation.log 2>&1 &
JOB=$!
echo "PID: $JOB"
ps -p "$JOB" -o pid,pgid,user,args
tail -f work/logs/qwen-generation.log
```

Для остановки после проверки PID используйте `kill -TERM "$JOB"`.

Параметры запросов: temperature 0.7, top_p 0.8, top_k 20, min_p 0.0, `enable_thinking=false`. Seed определяется идентификатором исследования и номером попытки. `--fewshot` задаёт число демонстраций (по умолчанию 16), `--attempts` — число попыток получить корректный ответ (3), `--max-tokens` — максимум новых токенов (16384), `--concurrency` — число параллельных запросов (128), `--timeout` — тайм-аут запроса в секундах (3600). `--url` и `--model` задают API и имя модели. `--split` выбирает часть входа, `--limit` ограничивает число исследований.

Прогресс включает число обработанных, принятых, отклонённых и неуспешных запросов, elapsed и ETA. При временных ошибках сети, 429 или 5xx исследование остаётся ожидающим, а процесс возвращает ненулевой код. Постоянная ошибка запроса останавливает запуск; диагностика содержит класс ошибки и доступный HTTP-статус без содержимого запроса или ответа. Продолжение:

```bash
.venvs/relabel/bin/python relabel/relabel.py \
  --items work/relabel/items_new.jsonl --fewshot-items work/relabel/items_gr.jsonl \
  --output work/relabel/results.jsonl --resume
```

`--resume` проверяет идентичность входов, кода и параметров запросов; готовые исследования (включая `valid=false`) пропускаются. Для `--resume --dry-run` выполняются те же проверки без изменений на диске. При продолжении недописанная последняя запись отбрасывается, полноценная запись без завершающего перевода строки сохраняется. Повреждение других строк или дубликаты блокируют продолжение. Число одновременных запросов можно менять. Внутренний кеш продолжения находится в `.relabel-cache/` рядом с результатом; `--work-dir` задаёт другой каталог кеша. Один выходной файл обрабатывается одним процессом.

## Файл результатов и сборка

UTF-8 JSONL, одна запись для каждого выбранного `study_id`. Синтетический пример схемы:

```json
{"study_id":"synthetic-example","valid":true,"findings":[{"labels":["cardiomegaly"],"abnormal":true,"es":"Cardiomegalia.","en":"Cardiomegaly."}]}
```

Для принятого результата `valid=true`, находки содержат непустые испанские и английские тексты, метки соответствуют исходному исследованию. Для нормальных формулировок используются `labels=[]` и `abnormal=false`. После исчерпания попыток некорректный ответ сохраняется с `valid=false`.

Сборщик проверяет точное покрытие входа, уникальность исследований и изображений, булевый `valid`, формат находок и покрытие меток. Разные находки могут иметь одинаковую метку; обработка повторов соответствует `parse`. Принятые результаты преобразуются в `grounded_reports_synth.json` и `master_table_synth.csv`.

```bash
python relabel/build_synth.py --relabel RESULTS_JSONL --items ITEMS_JSONL \
  --csv PADCHEST_METADATA_CSV --gr PADCHEST_GR_DIRECTORY --out OUTPUT_DIRECTORY
```
