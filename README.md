# BlackLotus

Антифрод-проект команды IQcoldы. Конкурсный вариант объединяет Isolation Forest и автоэнкодер с историей операций.

## Быстрый запуск

Откройте [ноутбук ансамбля в Colab](https://colab.research.google.com/github/mote4ka/reu-0/blob/weak-label-boosting/notebooks/blacklotus_submission.ipynb) и выберите «Выполнить всё». Ноутбук установит зависимости, сформирует прогноз и побайтно сверит его с конкурсным CSV.

Локальный запуск из корня проекта в окружении Python 3.12 или новее

```sh
python3 -m pip install -r requirements.txt
python3 -m blacklotus.combined_model
```

Локальная команда пишет прогноз в `outputs/submission_combined.csv` и выводит порог и нагрузку на очередь.

## Где что лежит

| Путь | Содержимое |
|---|---|
| [`notebooks/`](notebooks/) | Ноутбуки ансамбля, бустинга, системы правил и первого автоэнкодера |
| [`blacklotus/`](blacklotus/) | Модели, обработка данных, ETL и временная проверка |
| [`participants/`](participants/README.md) | Исходные операции, скоры вендора и жалобы |
| [`docs/`](docs/) | ТЗ, архитектура, результаты и инструкции |
| [`tests/`](tests/) | Проверки времени, дублей и ETL |
| [`requirements.txt`](requirements.txt) | Зависимости конкурсной модели. Дополнения для ETL и первого автоэнкодера лежат в [`requirements/`](requirements/) |
| [`submission.csv`](submission.csv) | Конкурсный эталон с прогнозом для каждой строки теста |
| `outputs/` | Локальные прогнозы, отчёты и снимки Parquet |

## Материалы

- [ТЗ кейса](docs/Кейс5_MLOps_антифрод_BlackLotus.docx) требует `requirements.txt` и запуск ноутбука на бесплатном Colab за 30 минут. Жюри может повторить запуск обычным `pip`. В активном локальном окружении можно использовать `uv pip install -r requirements.txt`.
- [Модели и команды запуска](docs/models.md), [аудит бустинга](docs/model-review.md) и [подготовка данных в Parquet](docs/etl.md).
- [Архитектура](docs/architecture.md) и [материалы второго чекпоинта](docs/checkpoint-2.md).
- [Приоритетная очередь аналитиков](docs/analyst-queue.md) с дневной квотой, сравнением на одной неделе и разбором перегрузки.
