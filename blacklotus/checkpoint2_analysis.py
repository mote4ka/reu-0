"""Evaluate two history features and audit the submitted BlackLotus ensemble."""

import argparse
from bisect import bisect_left, insort_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from operator import attrgetter
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import (
    MSK, REVIEW_LIMIT, Replay, canonical_decisions, daily_reviews, link_complaints,
    moscow_day, read_rows, text_key,
)
from .compare_models import (
    ENSEMBLE_WEIGHTS, FOLD_DAYS, FOLLOW_UP, FOREST, SHARED_AUTOENCODER,
    autoencoder_anomalies, blend_scores, collect_model_data, complaints_at_budget,
    rarity, threshold_for_budget,
)
from .isolation_forest import isolation_anomalies
from .paths import DATA_DIR, PROJECT_ROOT


HISTORY_WINDOW = timedelta(days=30)
MIN_AMOUNTS = 3
THRESHOLDS = (1.35, 1.45, 1.55, 1.65)
BUDGETS = (REVIEW_LIMIT, 20)
BASELINE = "Isolation Forest"
AMOUNT = "+ сумма к медиане"
DEVICE = "+ известное устройство"


@dataclass(frozen=True, slots=True)
class SenderEvent:
    event_at: datetime
    amount: float | None
    device: str


by_event_time = attrgetter("event_at")


def observe_sender(operation, device, history):
    """Use a trailing event-time window over operations already received."""
    if not operation.sender:
        return None, None

    previous = history[operation.sender]
    end = bisect_left(previous, operation.event_at, key=by_event_time)
    start = bisect_left(previous, operation.event_at - HISTORY_WINDOW, hi=end, key=by_event_time)
    window = previous[start:end]
    amounts = [event.amount for event in window if event.amount is not None]
    known_devices = {event.device for event in window if event.device}
    amount_ratio = None
    if operation.amount_rub is not None and len(amounts) >= MIN_AMOUNTS:
        amount_ratio = operation.amount_rub / median(amounts)
    seen_device = int(device in known_devices) if device and known_devices else None
    insort_right(previous, SenderEvent(operation.event_at, operation.amount_rub, device), key=by_event_time)
    return amount_ratio, seen_device


def history_features(path, decisions):
    replay = Replay({})
    audit = Counter()
    history = defaultdict(list)
    result = []
    for row in read_rows(path):
        record = replay.process(row, audit)
        operation = record.decision.operation
        if record.record_id == operation.record_id:
            result.append((operation.record_id, observe_sender(operation, text_key(row["device_id_sender"]), history)))
    if [key for key, _ in result] != [d.operation.record_id for d in decisions]:
        raise ValueError("Строки новых признаков разошлись с каноническими операциями")
    matrix = np.asarray([pair for _, pair in result], dtype=float)
    matrix[~np.isfinite(matrix)] = np.nan
    return matrix


def ensemble_scores(forest, autoencoder):
    raw = {FOREST: forest, SHARED_AUTOENCODER: autoencoder}
    calibration = {name: rarity(reference, reference) for name, (reference, _) in raw.items()}
    evaluation = {name: rarity(reference, current) for name, (reference, current) in raw.items()}
    return blend_scores(calibration, ENSEMBLE_WEIGHTS), blend_scores(evaluation, ENSEMBLE_WEIGHTS), evaluation


def simulate_queue(decisions, scores, threshold, limit, complained=frozenset()):
    marked = [replace(decision, score=int(score >= threshold))
              for decision, score in zip(decisions, scores, strict=True)]
    return daily_reviews(marked, threshold=1, limit=limit, complained_ids=complained)


def validate(train, features, history, complained, train_end):
    dates = np.array([moscow_day(d.operation.received_at).toordinal() for d in train])
    last_date = moscow_day(train_end - FOLLOW_UP)
    first_date = last_date - timedelta(days=3 * FOLD_DAYS)
    known_complaints = np.array([d.operation.record_id in complained for d in train])
    forest_variants = {
        BASELINE: features[FOREST],
        AMOUNT: np.column_stack((features[FOREST], history[:, 0])),
        DEVICE: np.column_stack((features[FOREST], history[:, 1])),
    }
    combined_totals = defaultdict(Counter)
    columns = ("candidates", "admitted", "overflow", "admitted_with_complaint")
    print("Период\tЛимит\tПризнаки Isolation Forest\tTop-k с жалобами\tПринято\tС жалобами\tЖалоб в периоде")
    for i in range(3):
        start = first_date + timedelta(days=i * FOLD_DAYS)
        stop = start + timedelta(days=FOLD_DAYS)
        cuts = ((start - timedelta(days=FOLD_DAYS)).toordinal(), start.toordinal(), stop.toordinal())
        fit_end, calibration_end, validation_end = np.searchsorted(dates, cuts)
        if not 0 < fit_end < calibration_end < validation_end:
            raise ValueError("Недостаточно данных до и после границы калибровки")
        fit, calibrate, validation = slice(0, fit_end), slice(fit_end, calibration_end), slice(calibration_end, validation_end)
        calibration_days = len(set(dates[calibrate]))
        validation_dates = dates[validation]
        targets = train[validation]
        positives = known_complaints[validation]
        scores_by_variant = {
            name: isolation_anomalies(matrix[fit], matrix[calibrate], matrix[validation])
            for name, matrix in forest_variants.items()
        }
        for limit in BUDGETS:
            for name, (calibration, scores) in scores_by_variant.items():
                threshold = threshold_for_budget(calibration, calibration_days, limit=limit)
                queue = simulate_queue(targets, scores, threshold, limit, complained)
                totals = sum(queue.values(), Counter())
                top, _ = complaints_at_budget(scores, validation_dates, positives, limit)
                print(start, limit, name, top, totals["admitted"], totals["admitted_with_complaint"],
                      np.count_nonzero(positives), sep="\t")

        matrix = features[SHARED_AUTOENCODER]
        autoencoder = autoencoder_anomalies(matrix[fit], matrix[calibrate], matrix[validation])
        calibration, ensemble, _ = ensemble_scores(scores_by_variant[BASELINE], autoencoder)
        for threshold in (*THRESHOLDS, "из предшествующей недели"):
            cutoff = threshold if isinstance(threshold, float) else threshold_for_budget(calibration, calibration_days)
            queue = simulate_queue(targets, ensemble, cutoff, REVIEW_LIMIT, complained)
            combined_totals[threshold].update(sum(queue.values(), Counter()))

    print("\nПороги ансамбля на временной проверке · лимит 40 за московские сутки")
    print("Порог\tКандидаты\tПринято\tСверх лимита\tПринято с жалобой")
    for threshold, counts in combined_totals.items():
        print(threshold, *(counts[column] for column in columns), sep="\t")


def test_summary(train, train_features, test_records, test_features, expected_path):
    train_dates = [moscow_day(d.operation.received_at) for d in train]
    test = canonical_decisions(test_records)
    if not test:
        raise ValueError("В тесте нужны новые операции для разбора очереди")
    cutoff_date = train_dates[-1] - timedelta(days=FOLD_DAYS - 1)
    split = bisect_left(train_dates, cutoff_date)
    fit, calibrate = slice(0, split), slice(split, None)
    train_ids = {d.operation.record_id: i for i, d in enumerate(train)}
    cross_boundary = sorted({train_ids[r.decision.operation.record_id] for r in test_records
                             if r.decision.operation.record_id in train_ids})
    targets = test + [train[i] for i in cross_boundary]
    distributions = {}
    for name, model in ((FOREST, isolation_anomalies), (SHARED_AUTOENCODER, autoencoder_anomalies)):
        matrix = train_features[name]
        operations = np.vstack((test_features[name], matrix[cross_boundary]))
        distributions[name] = model(matrix[fit], matrix[calibrate], operations)

    calibration, scores, components = ensemble_scores(distributions[FOREST], distributions[SHARED_AUTOENCODER])
    threshold = threshold_for_budget(calibration, len(set(train_dates[calibrate])))
    flags = {d.operation.record_id: str(int(score >= threshold)) for d, score in zip(targets, scores, strict=True)}
    actual = [(r.record_id, flags[r.decision.operation.record_id]) for r in test_records]
    expected = [(row["record_id"], row["is_fraud"]) for row in read_rows(expected_path)]
    if actual != expected:
        raise ValueError("Прогноз ансамбля разошёлся с конкурсным CSV")
    print(f"\nКонкурсный CSV сверён · {len(actual):,} строк · {sum(int(flag) for _, flag in actual):,} меток 1")
    print("Пороги ансамбля на тесте · лимит 40 за московские сутки")
    print("Порог\tКандидаты\tПринято\tСверх лимита")
    submitted_queue = None
    for cutoff in sorted((*THRESHOLDS, threshold)):
        queue = simulate_queue(test, scores[:len(test)], cutoff, REVIEW_LIMIT)
        counts = sum(queue.values(), Counter())
        print(f"{cutoff:.9f}", counts["candidates"], counts["admitted"], counts["overflow"], sep="\t")
        if cutoff == threshold:
            submitted_queue = queue

    peak = max(submitted_queue, key=lambda day: submitted_queue[day]["candidates"])
    candidates = [i for i, decision in enumerate(test)
                  if moscow_day(decision.operation.received_at) == peak and scores[i] >= threshold]
    admitted = candidates[:REVIEW_LIMIT]
    example = max(admitted, key=scores.__getitem__)
    op = test[example].operation
    print(f"\nПиковый день {peak} · {len(candidates)} кандидатов · очередь {len(admitted)}")
    print(f"Последнее место занято в {test[admitted[-1]].operation.received_at.astimezone(MSK):%H:%M:%S} МСК")
    if len(candidates) > REVIEW_LIMIT:
        first_overflow = test[candidates[REVIEW_LIMIT]].operation.received_at.astimezone(MSK)
        print(f"Первое превышение в {first_overflow:%H:%M:%S} МСК")
    print(f"Пример {op.record_id} · {op.received_at.astimezone(MSK):%H:%M:%S} МСК · место {admitted.index(example) + 1}")
    print("Признаки IF (₽, операции 5м, операции 60м, доля баланса, неактивность, отправители):",
          test_features[FOREST][example])
    print(f"Редкость IF {components[FOREST][example]:.6f} · AE {components[SHARED_AUTOENCODER][example]:.6f} · "
          f"ансамбль {scores[example]:.6f} · порог {threshold:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--submission", type=Path, default=PROJECT_ROOT / "docs" / "results" / "ensemble-submission.csv")
    args = parser.parse_args()
    replay = Replay({})
    train_path = args.data_dir / "train.csv"
    train_records, train_features = collect_model_data(train_path, replay)
    train = canonical_decisions(train_records)
    if not train:
        raise ValueError("train.csv пуст")
    complained, _ = link_complaints(args.data_dir / "complaints.csv", train, replay.last_arrival, follow_up=FOLLOW_UP)
    history = history_features(train_path, train)
    print("Новые признаки доступны:", np.count_nonzero(np.isfinite(history), axis=0).tolist(), "из", len(train))
    with threadpool_limits(limits=1, user_api="blas"):
        validate(train, train_features, history, complained, replay.last_arrival)
        test_records, test_features = collect_model_data(args.data_dir / "test.csv", replay)
        test_summary(train, train_features, test_records, test_features, args.submission)


if __name__ == "__main__":
    main()
