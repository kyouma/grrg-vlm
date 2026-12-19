# Обучение диагностической VLM

CLI-скрипты подготовки PadChest-GR, текстовой псевдоразметки Qwen, обучения MedGemma, получения псевдорамок, двухэтапного дообучения, оценки и экспорта модели. Генератор и запуск сервера vLLM описаны в [relabel/README.md](relabel/README.md).

## Окружение и данные

Linux, Python 3.10, NVIDIA GPU и Docker с NVIDIA Container Toolkit. Зависимости обучения и оценки зафиксированы в `requirements.txt`, `requirements-evaluation.txt` и Dockerfile. Для CPU-тестов используется `requirements-cpu.txt`. Команды сборки выполняются из каталога с этим README.

```bash
docker build -t cxr-diagnosis-training .
mkdir -p work models datasets
```

Подготовьте локальную базовую модель `google/medgemma-1.5-4b-it` в `models/medgemma-1.5-4b-it/`, PadChest-GR в `datasets/padchest-gr/` и PadChest в `datasets/padchest/`. Условия сторонних компонентов приведены в [NOTICE.md](NOTICE.md).

PadChest-GR содержит `master_table.csv`, `grounded_reports_20240819.json` и `PadChest_GR/`. PadChest содержит `meta/PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv` и `images/<ImageDir>/<ImageID>`.

Для явной подготовки моделей оценки используйте контейнер с доступом к сети и записываемым рабочим каталогом:

```bash
docker run --rm --network bridge --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work/code:ro" -v "$PWD/work:/work/job:rw" \
  -w /work/code cxr-diagnosis-training \
  python download_assets.py --group evaluation --cache-dir /work/job/cache
```

`download_assets.py --group base --output MODEL_DIRECTORY --revision REVISION` загружает базовую модель в новый каталог в окружении с доступом к Hugging Face. Вместо `REVISION` можно указать фиксированную ревизию модели.

Рабочий контейнер для обучения и оценки:

```bash
docker run --rm -it --network none --gpus '"device=0,1,2,3"' --shm-size=16g \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e OMP_NUM_THREADS=2 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/work/code:ro" -v "$PWD/work:/work/job:rw" \
  -v "$PWD/models:/models:ro" -v "$PWD/datasets:/datasets:ro" \
  -w /work/code cxr-diagnosis-training bash
```

Выберите выделенные физические GPU в `--gpus`. Следующие команды выполняются внутри рабочего контейнера:

```bash
BASE=/models/medgemma-1.5-4b-it
GR=/datasets/padchest-gr
PC=/datasets/padchest
W=/work/job
```

## Подготовка PadChest-GR

```bash
D="$W/data/padchest_gr_1024"
python prep_padchest.py --src "$GR" --out "$D" --workers 8
python validate_data.py --gr-data "$D"
```

Скрипт сохраняет split и обе разметки рамок. Изображения нормализуются в uint8, дополняются нулями до центрированного квадрата и масштабируются до 1024×1024. При обучении используется размер 896×896. В `annotations.jsonl` поля `boxes` и `extra_boxes` содержат нормированные xyxy дополненного квадрата, `boxes_orig` — нормированные xyxy исходного снимка. Валидатор проверяет геометрию, уникальность исследований и разделение пациентов между train, validation и test.

## Стадии обучения

| Стадия | Начальные веса | Данные train | Эпохи | LR | GPU по умолчанию |
|---|---|---|---:|---:|---:|
| `teacher` | Базовая MedGemma | PadChest-GR | 5 | 1e-5 | 2 |
| `s1` | Базовая MedGemma | Синтетическая разметка | 2 | 1e-5 | 4 |
| `s2` | Последний чекпоинт S1 | PadChest-GR | 3 | 5e-6 | 4 |

На всех стадиях выполняется полное дообучение в задачах GRG и PG. Для исследования создаётся один GRG-пример и по одному PG-примеру для каждой находки с рамками. Loss считается по токенам ответа. Используются FSDP, BF16-вычисления, FP32-веса, batch 4 на GPU и эффективный batch 32, cosine LR, warmup 5%, weight decay 0.01, gradient clipping 1.0, seed 42. Вероятность выбора второй врачебной разметки — 0.3. LM attention — SDPA, vision attention — FlashAttention 2.

`--gpus` задаёт 2, 4 или 8 процессов. `--vision-attn sdpa` выбирает SDPA для визуального кодировщика. Выходной каталог должен быть новым или пустым.

Сначала проверьте параметры и выполните два шага оптимизатора на малом наборе в отдельном каталоге:

```bash
python run_stage.py --stage teacher --base-model "$BASE" --gr-data "$D" \
  --output "$W/smoke/teacher" --dry-run
python run_stage.py --stage teacher --base-model "$BASE" --gr-data "$D" \
  --output "$W/smoke/teacher" --smoke
```

Перед полной стадией проверьте loss и сохранённые файлы малого запуска. Аналогичные проверки выполняются для S1/S2 с соответствующими входами.

Полные задачи запускайте в фоне с выбранным бюджетом времени. Пример для учителя:

```bash
mkdir -p "$W/logs"
nohup timeout --signal=TERM --kill-after=60s 12h \
  python run_stage.py --stage teacher --base-model "$BASE" --gr-data "$D" \
  --output "$W/runs/teacher" > "$W/logs/teacher.log" 2>&1 &
JOB=$!
echo "PID: $JOB"
ps -p "$JOB" -o pid,pgid,user,args
tail -f "$W/logs/teacher.log"
```

Лог содержит номер шага, elapsed и ETA. Для остановки после проверки PID используйте `kill -TERM "$JOB"`. Бюджет следующих стадий выбирайте по скорости малого запуска. Для генерации сначала используйте `--limit 4` и отдельный выход, затем полный запуск с логом и ограничением времени.

## Текстовая псевдоразметка

```bash
python relabel/prep_relabel.py \
  --csv "$PC/meta/PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv" \
  --gr "$GR" --out "$W/relabel"
```

Получаются `items_gr.jsonl`, `items_new.jsonl` и `labels.json`. На узле, из каталога `training/`, запустите сервер Qwen и клиент по инструкции [relabel/README.md](relabel/README.md). Клиент читает `work/relabel/items_new.jsonl` и `work/relabel/items_gr.jsonl`, результат сохраняет в `work/relabel/results.jsonl`. В рабочем контейнере этот результат доступен как `$W/relabel/results.jsonl`. Пул демонстраций `Cover` выбирается только из train. После генерации остановите сервер Qwen перед следующими GPU-стадиями.

```bash
python relabel/build_synth.py --relabel "$W/relabel/results.jsonl" \
  --items "$W/relabel/items_new.jsonl" \
  --csv "$PC/meta/PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv" \
  --gr "$GR" --out "$W/relabel/padchest_synth"
```

Сборщик проверяет точное покрытие входных исследований, уникальность ID, метки и тексты находок. Для каждого входа требуется результат с булевым `valid`. Записи `valid=false` учитываются как обработанные и исключаются из обучающего набора.

## Псевдорамки и двухэтапное дообучение

```bash
python synth_prep.py images --synth "$W/relabel/padchest_synth" \
  --src "$PC/images" --gr "$GR" --gr_ann "$D/annotations.jsonl" \
  --out "$W/data/padchest_synth_896" --workers 8

A=$(find "$W/runs/teacher" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)
python generate.py --ckpt "$A" --processor "$BASE" \
  --data "$W/data/padchest_synth_896" --task pg --split train \
  --out "$W/predictions/teacher_pg.jsonl"
python synth_prep.py pseudo --data "$W/data" --preds "$W/predictions/teacher_pg.jsonl"
python validate_data.py --gr-data "$D" --synth-data "$W/data/padchest_synth_s1"

python run_stage.py --stage s1 --base-model "$BASE" --gr-data "$D" \
  --synth-data "$W/data/padchest_synth_s1" --output "$W/runs/s1"
S1=$(find "$W/runs/s1" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)
python run_stage.py --stage s2 --base-model "$BASE" --gr-data "$D" \
  --s1-checkpoint "$S1" --output "$W/runs/s2"
```

Команды полных стадий приведены для запуска через фоновую обвязку выше. S1 сохраняет последний чекпоинт, S2 — чекпоинты всех эпох. `synth_prep.py pseudo` использует `padchest_synth_896` под `--data` и создаёт `padchest_synth_s1` с annotations и ссылкой на изображения. Проверяются пересечения synth/GR по исследованию и изображению, а также с пациентами GR validation/test.

`generate.py --shard I --nshard N` разделяет генерацию между процессами с отдельными выходами. Для оценки объедините все N непересекающихся шардов.

## Валидация и выбор чекпоинта

Оцените все чекпоинты S2 на полном PadChest-GR validation. Для каждого задайте `CKPT` путём чекпоинта, а `P` — отдельным каталогом его предсказаний:

```bash
python generate.py --ckpt "$CKPT" --processor "$BASE" --data "$D" \
  --task grg --split validation --out "$P/grg_validation.jsonl"
python generate.py --ckpt "$CKPT" --processor "$BASE" --data "$D" \
  --task pg --split validation --out "$P/pg_validation.jsonl"
python metrics_mg15.py --data "$D" --master "$GR/master_table.csv" \
  --pred_dir "$P" --split validation --dedup --cache-dir "$W/cache"
```

`--pred_dir` принимает один или несколько каталогов с выходами `generate.py`; в каждый записывается отдельный JSON метрик. Метрики: CXRFEScore, CheXbert F1, union-IoU, PG IoU, box P/R/F1. Сопоставление рамок сначала максимизирует число пар с IoU ≥ 0.5, затем их суммарный IoU. Точные повторы рамки внутри одной фразы удаляются при `--dedup`. `--no_text` выполняет отдельную оценку рамок на CPU.

Для каждого чекпоинта добавьте `--candidate CHECKPOINT=METRICS_JSON` в команду выбора:

```bash
python select_checkpoint.py --expected-images 455 \
  --candidate "$CKPT=$P/metrics_validation.json" --output "$W/selection.json"
```

Критерий — среднее CXRFEScore и box F1@0.5. Все кандидаты оцениваются на одной полной validation-выборке. При равенстве выбирается первый перечисленный кандидат; перечисляйте их по порядку эпох. Test используется после выбора модели для итоговой оценки.

## Экспорт

Задайте `CKPT` путём выбранного чекпоинта:

```bash
python export_vlm.py --ckpt "$CKPT" --base "$BASE" --out "$W/export/medgemma-cxr"
```

Экспорт формирует BF16 HF-каталог с весами, конфигурацией, процессором и токенизатором. Укажите его путь в поле `checkpoint` конфигурации диагностического CLI.

## CPU-тесты

Лёгкий профиль проверяет подготовку, форматы, имитацию API, метрики рамок и выбор чекпоинта без Torch:

```bash
python3.10 -m venv .venvs/cpu
.venvs/cpu/bin/pip install -r requirements-cpu.txt -r requirements-relabel.txt
.venvs/cpu/bin/python -B -m pytest -p no:cacheprovider tests -q -m 'not full_cpu'
```

Для полной проверки добавьте CPU-сборку Torch и safetensors и запустите все тесты. Проверки коллатора и экспорта BF16 обязательны в этом профиле; веса модели не нужны. Тест многопроцессной подготовки изображений выполняется на Linux.

```bash
.venvs/cpu/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
.venvs/cpu/bin/pip install safetensors==0.6.2
.venvs/cpu/bin/python -B -m pytest -p no:cacheprovider tests -q
```
