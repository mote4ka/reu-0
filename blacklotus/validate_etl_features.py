"""Compare extra categories from the ETL snapshot on temporal validation weeks."""

import argparse
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from .baseline import canonical_decisions, link_complaint_rows, moscow_day
from .checkpoint2_analysis import simulate_queue
from .compare_models import FOLD_DAYS, FOLLOW_UP, complaints_at_budget, threshold_for_budget
from .contextual_velocity import contextual_percentiles
from .etl_blacklotus import read_prepared
from .optimize_blacklotus import MODEL_FEATURE_COLUMNS, WEAK_VENDOR, known_training_feedback, weak_scores
from .paths import OUTPUTS_DIR
from .relationship_features import RelationshipHistory
from .velocity import SenderVelocity


BASE = "Текущий бустинг"
CATEGORY = "Категория продавца и тип операции"
VARIANTS = {
    BASE: (),
    CATEGORY: (0, 1),
    "Семейство ОС": (2,),
    "Валюта и статусы разбора": (3, 4, 5),
}
LIMIT = 40
VELOCITY = "Всплеск активности отправителя"
CONTEXTUAL = "Эмпирический процентиль активности"
PAIR = "Новизна пары отправитель–получатель"
INBOUND = "Новые отправители получателю за 15 минут"
RELATIONSHIPS = "Категория, тип и признаки связи"


def validation_start(train_end, end_date, weeks):
    """Keep the entire follow-up horizon within the observed data."""
    mature_end = moscow_day(train_end - FOLLOW_UP)
    if weeks < 1:
        raise ValueError("Число недель должно быть положительным")
    if end_date is None:
        end_date = mature_end
    elif end_date > mature_end:
        raise ValueError(f"До {end_date} не хватает полного окна жалоб. Последняя допустимая граница {mature_end}")
    return end_date - timedelta(days=weeks * FOLD_DAYS)


def usable_columns(train):
    """The histogram binning step needs at least one observation per column."""
    available = np.isfinite(train).any(axis=0)
    if not available.any():
        raise ValueError("В обучающей части нет ни одного доступного признака")
    return available


def compare(directory, *, include_velocity=False, include_contextual=False, include_relationships=False,
            end_date=None, weeks=3):
    records, matrices, complaints = read_prepared(directory)
    train = canonical_decisions(records["train"])
    base = matrices["train"][WEAK_VENDOR]
    numeric_variants = {}
    if include_velocity:
        history = SenderVelocity()
        signal = np.asarray([
            history.observe(decision.operation.sender, decision.operation.event_at)
            for decision in train
        ])
        numeric_variants[VELOCITY] = np.column_stack((base, signal))
    if include_contextual:
        recent_counts = base[:, MODEL_FEATURE_COLUMNS.index("sender_operations_5m")]
        context = contextual_percentiles(train, recent_counts)
        numeric_variants[CONTEXTUAL] = np.column_stack((base, context))
    if include_relationships:
        history = RelationshipHistory()
        relationships = np.asarray([history.observe(decision.operation) for decision in train])
        numeric_variants[PAIR] = np.column_stack((base, relationships[:, :2]))
        numeric_variants[INBOUND] = np.column_stack((base, relationships[:, 2:]))
        numeric_variants[RELATIONSHIPS] = np.column_stack((base, relationships))
    with duckdb.connect() as con:
        rows = con.execute("""
            SELECT record_id, coalesce(merchant_category, ''), coalesce(transaction_type, ''),
                   coalesce(split_part(device_os, ' ', 1), ''), event_time_status, city_status, coalesce(currency, '')
            FROM read_parquet(?) WHERE split = 'train' AND NOT duplicate ORDER BY source_row
        """, [str(directory / "operations.parquet")]).fetchall()
    if [row[0] for row in rows] != [d.operation.record_id for d in train]:
        raise ValueError("Категории и признаки пришли в разном порядке")
    categories = np.asarray([row[1:] for row in rows])
    days = np.asarray([moscow_day(d.operation.received_at).toordinal() for d in train])
    train_end = records["train"][-1].received_at
    links, _ = link_complaint_rows(complaints, train, train_end, follow_up=FOLLOW_UP)
    claimed = np.asarray([d.operation.record_id in links for d in train])
    first_day = validation_start(train_end, end_date, weeks)
    variants = VARIANTS | dict.fromkeys(numeric_variants, ())
    if include_relationships:
        variants[RELATIONSHIPS] = variants[CATEGORY]
    detailed_variants = set()
    if include_contextual:
        detailed_variants.update((BASE, VELOCITY, CONTEXTUAL))
    if include_relationships:
        detailed_variants.update((BASE, CATEGORY, PAIR, INBOUND, RELATIONSHIPS))
    total = {variant: Counter() for variant in variants}

    print("Период\tВариант\tЖалоб в top-40\tЖалоб в очереди\tПроверок\tЖалоб в периоде")
    with threadpool_limits(limits=1):
        for week in range(weeks):
            start = first_day + timedelta(days=week * FOLD_DAYS)
            boundaries = (start - timedelta(days=FOLD_DAYS), start, start + timedelta(days=FOLD_DAYS))
            fit_end, calibration_end, validation_end = np.searchsorted(days, [day.toordinal() for day in boundaries])
            if not 0 < fit_end < calibration_end < validation_end:
                raise ValueError("Недостаточно данных до и после калибровки")
            calibration = slice(fit_end, calibration_end)
            evaluation = slice(calibration_end, validation_end)
            mature, labels = known_training_feedback(train, complaints, fit_end)

            for name, matrix in numeric_variants.items():
                coverage = np.isfinite(matrix[evaluation, base.shape[1]:]).mean(axis=0)
                print(f"# {start} · {name} · покрытие " + " / ".join(f"{value:.1%}" for value in coverage))

            for name, columns in variants.items():
                matrix = numeric_variants.get(name, base)
                if columns:
                    selected = categories[:, columns]
                    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                    encoder.fit(selected[:mature])
                    matrix = np.column_stack((matrix, encoder.transform(selected)))
                observed = usable_columns(matrix[:mature])
                if not observed.all():
                    print(f"# {start} · {name} · пустых при обучении признаков исключено: {(~observed).sum()}")
                reference, scores = weak_scores(
                    matrix[:mature, observed], labels, matrix[calibration, observed], matrix[evaluation, observed]
                )
                threshold = threshold_for_budget(reference, len(set(days[calibration])), limit=LIMIT)
                daily = simulate_queue(train[evaluation], scores, threshold, LIMIT, links)
                queue = sum(daily.values(), Counter())
                top, _ = complaints_at_budget(scores, days[evaluation], claimed[evaluation], LIMIT)
                counts = dict(top=top, found=queue["admitted_with_complaint"], reviewed=queue["admitted"],
                              complaints=int(np.count_nonzero(claimed[evaluation])))
                total[name].update(counts)
                print(start, name, *counts.values(), sep="\t", flush=True)
                if name in detailed_variants:
                    for day, daily_counts in sorted(daily.items()):
                        print("День", day, name, daily_counts["admitted"],
                              daily_counts["admitted_with_complaint"], sep="\t")

    for name, counts in total.items():
        print("Все недели", name, *counts.values(), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etl-dir", type=Path, default=OUTPUTS_DIR / "etl")
    parser.add_argument("--velocity", action="store_true", help="сравнить признак всплеска активности")
    parser.add_argument("--contextual", action="store_true", help="сравнить пуассоновский и контекстный признаки")
    parser.add_argument("--relationships", action="store_true", help="проверить признаки связи отправителя и получателя")
    parser.add_argument("--end-date", type=date.fromisoformat, help="конец проверки по Москве, не включая эту дату")
    parser.add_argument("--weeks", type=int, default=3, help="число недель до конца проверки")
    args = parser.parse_args()
    try:
        compare(args.etl_dir, include_velocity=args.velocity or args.contextual, include_contextual=args.contextual,
                include_relationships=args.relationships, end_date=args.end_date, weeks=args.weeks)
    except ValueError as exc:
        parser.error(str(exc))
