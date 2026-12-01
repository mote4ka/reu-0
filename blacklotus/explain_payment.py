"""Показать по record_id, как приоритетная очередь обработала платёж."""

import argparse
import csv
from pathlib import Path

from .baseline import CARD_CHANNELS, REVIEW_LIMIT
from .paths import OUTPUTS_DIR
from .review_queue import Status


REASONS = {
    Status.BELOW: "Оценка ниже обычного порога. Платёж прошёл без проверки.",
    Status.ADMITTED: "Оценка достигла действующего порога. Операция передана на проверку.",
    Status.RESERVED: "Ожидалось больше кандидатов, чем оставалось мест. Оценка ниже повышенного порога. Платёж прошёл без проверки.",
    Status.OVER_LIMIT: "Оценка достигла обычного порога, но все места на сегодня уже заняты. Платёж прошёл без проверки.",
}


def display_scores(row):
    values = [float(row[key]) for key in ("score", "normal_threshold", "applied_priority_threshold")]
    for digits in (5, 8, 17):
        labels = [format(value, f".{digits}g") for value in values]
        if len(set(labels)) == len(set(values)):
            return labels


def explain(row):
    score, normal, applied = display_scores(row)
    lines = [f"Запись {row['record_id']} поступила {row['received_msk']}."]
    if row["duplicate"] == "1":
        lines.append(f"Повтор операции {row['canonical_id']} от {row['original_received_msk']}. "
                     "Показано первоначальное решение. Повторное место в очереди не расходуется.")
    amount = f"{float(row['amount_rub']):,.2f} ₽".replace(",", " ") if row["amount_rub"] else "нет данных"
    share = f"{float(row['balance_share']):.1%}" if row["balance_share"] else "нет данных"
    lines.extend([
        f"Сумма {amount}. Доля баланса отправителя — {share}.",
        f"Предыдущих операций отправителя за 15 минут — {row['sender_operations_15m'] or 'нет данных'}.",
    ])
    if row.get("model"):
        lines.append(f"Модель — {row['model']}.")
    if row["model_uses_vendor"] == "0":
        lines.append("Модель обучена и работает без оценки вендора.")
    elif row["vendor_score_at_arrival"]:
        lines.append(f"Доступная оценка вендора — {row['vendor_score_at_arrival']} "
                     f"от {row['vendor_scored_msk']}.")
    elif row["channel"] not in CARD_CHANNELS and row["channel"]:
        lines.append(f"Для канала {row['channel']} модель не использует оценку вендора.")
    else:
        lines.append("В момент решения доступной оценки вендора не было.")
    lines.extend([
        f"Оценка модели {score}. Обычный порог {normal}. "
        f"Действующий порог {applied}.",
        f"Свободных мест до решения — {row['priority_places_before']} из {REVIEW_LIMIT}. "
        f"Прогноз числа кандидатов до конца суток — {row['expected_after']}.",
        REASONS[Status(row["priority_status"])],
    ])
    return "\n".join(lines)


def find_payment(directory, record_id):
    for period in ("test", "validation"):
        path = directory / f"{period}_decisions.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if "model_uses_vendor" not in (reader.fieldnames or []):
                raise ValueError(f"Для {path.name} нужен новый отчёт validate_review_queue.")
            for row in reader:
                if row["record_id"] == record_id:
                    return row
    raise ValueError(f"Запись {record_id} отсутствует в тестовом и контрольном периодах отчёта.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record_id")
    parser.add_argument("--report-dir", type=Path, default=OUTPUTS_DIR / "analyst-queue")
    args = parser.parse_args()
    try:
        print(explain(find_payment(args.report_dir, args.record_id)))
    except FileNotFoundError as error:
        parser.exit(1, f"Не найден журнал {error.filename}. Запустите blacklotus.validate_review_queue.\n")
    except ValueError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
