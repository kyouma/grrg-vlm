# diagnosis

Диагностический анализ одиночной рентгенограммы грудной клетки: англоязычные находки, типы, локализация, рамки и поддержка. Используется дообученная MedGemma 1.5. Необязательный дополнительный вход — английский текст предыдущего исследования.

## Настройка

Для инференса: Linux, NVIDIA GPU, Docker и NVIDIA Container Toolkit. Для CPU-примеров и тестов: [uv](https://docs.astral.sh/uv/).

```bash
bash scripts/setup_envs.sh --cpu
bash scripts/setup_envs.sh --gpu
cp configs/default.json configs/local.json
```

CPU-зависимости устанавливаются в `.venvs/cpu/`. GPU-команда собирает изолированный образ `cxr-diagnosis-runtime`; исходники и веса в него не включаются. Зависимости зафиксированы в `requirements/cpu.txt` и Dockerfile. Повторная установка поверх существующего окружения запрещена.

Поместите **дообученный** чекпоинт в `models/medgemma-cxr/` либо задайте его локальный путь в `checkpoint`. Каталог должен содержать веса, конфигурацию, токенизатор и процессор. Базовая архитектура — `google/medgemma-1.5-4b-it`.

```bash
.venvs/cpu/bin/python scripts/prepare_models.py --check --config configs/local.json
```

## Применение

Вход — одиночная рентгенограмма в формате PNG, JPEG или DICOM с прямой проекцией PA/AP. Все относительные пути в конфиге разрешаются от каталога конфига; остальные CLI-пути — от рабочего каталога.

Пример запуска с локальными весами и снимком `work/images/chest.png`:

```bash
mkdir -p work/images outputs
docker run --rm --network none --gpus 'device=0' --shm-size=8g \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e CUDA_VISIBLE_DEVICES=0 \
  -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -v "$PWD:/app:ro" -v "$PWD/work:/inputs:ro" -v "$PWD/outputs:/outputs:rw" -w /app \
  cxr-diagnosis-runtime /app/diagnosis.py --config /app/configs/local.json \
  --image /inputs/images/chest.png --output /outputs/findings.json
```

`device=0` — пример выбора физической GPU: замените индекс на нужный. Внутри контейнера видна только выбранная карта. При готовом совместимом окружении скрипт вызывается напрямую:

```bash
CUDA_VISIBLE_DEVICES=0 python diagnosis.py --config configs/local.json \
  --image work/images/chest.png --history work/history.txt --output outputs/findings.json
```

`--history` необязателен. Для `work/history.txt` в Docker используйте `--history /inputs/history.txt`. Исторический текст размещается в отдельном блоке инструкции; модель оценивает текущий снимок. Текст не обрезается: превышение токенного бюджета возвращает ошибку. Инференс не загружает файлы из сети. Существующий результат заменяется только при `--overwrite`.

## Метод и результат

Квадратное дополнение изображения и преобразование 1024→896 повторяют подготовку модели. Формируются один жадный и 16 сэмплированных ответов. Типизированные находки сопоставляются по общим типам и совместимым сторонам; нетипизированные — по значимым словам и сторонам. Если в жадном ответе нет ни одной непустой метки, результат не записывается. Жадная находка сохраняется от 2/16 голосов, отсутствующая добавляется от 8/16. Нормальные формулировки не голосуют. Геометрия выбранного представителя переносится целиком, без усреднения рамок.

`findings.json` содержит:
- `image_size`: `[ширина, высота]`;
- `findings`: `id`, `text_en`, `kind`, все `categories`, `localization`, `support`, `boxes`.

Рамки имеют порядок `[x0,y0,x1,y1]` в исходных пикселях. Поддержка не фильтрует диагностические рамки: порог отображения применяется отдельно при визуализации. Нетипизированные находки сохраняются.

В `configs/rules.json` — 9 целевых и 10 дополнительных категорий для совместной работы с русским отчётом. Отдельный профиль `configs/rules24.json` задаёт 24 диагностические группы: выберите его в поле `rules`. Для каждого профиля используются соответствующие коды категорий.

## Синтетический пример и тесты

Готовые синтетические файлы находятся в `examples/generated/`. Их можно независимо создать в новом каталоге:

```bash
.venvs/cpu/bin/python examples/make_example.py --output outputs/synthetic
.venvs/cpu/bin/python diagnosis.py --image examples/generated/image.png \
  --answers examples/generated/answers.json --output outputs/example_findings.json
.venvs/cpu/bin/python -B -m pytest -p no:cacheprovider tests -q
```

`--answers` обрабатывает один жадный и ровно 16 сохранённых ответов. Этот режим используется для проверки обработки результатов и выбирается отдельно от `--history`. Пример содержит синтетические фразы и геометрию.

Следующий этап использует исходный снимок и полученный JSON. Визуализатор пишет `overview.jpg` и `overview.json`; русский отчёт принимает диагностический JSON и `overview.json`.

- [Формат обмена](docs/FORMAT.md)
- [Параметры](docs/PARAMETERS.md)
- `python diagnosis.py --help`
