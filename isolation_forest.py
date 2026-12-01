"""Run the six-feature Isolation Forest experiment on the BlackLotus data."""

import argparse
import csv
from collections import Counter
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from baseline import (
    WINDOW_60M,
    Replay,
    canonical_decisions,
    choose_threshold,
    daily_reviews,
    history_window,
    link_complaints,
    load_vendor,
    moscow_day,
    number,
    read_rows,
)


WINDOW_5M = timedelta(minutes=5)
DEFAULT_THRESHOLD = 97.0


def operation_features(row, replay, decision):
    op = decision.operation
    # history_window excludes the current event timestamp, even after insertion.
    sends = replay.senders.get(op.sender, ())
    inactive_days = number(row["receiver_last_activity_days"])
    return (
        op.amount_rub,
        len(history_window(sends, op.event_at, WINDOW_5M)) if op.sender else None,
        len(history_window(sends, op.event_at, WINDOW_60M)) if op.sender else None,
        op.balance_share,
        inactive_days if inactive_days is not None and inactive_days >= 0 else None,
        decision.features.recipient_senders_60m if op.receiver else None,
    )


def collect_features(path, replay, vectors):
    audit = Counter()
    records = []
    for row in read_rows(path):
        record = replay.process(row, audit)
        records.append(record)
        decision = record.decision
        op = decision.operation
        if record.record_id != op.record_id:
            continue  # Duplicates use the original vector, including across files.

        vectors[op.record_id] = operation_features(row, replay, decision)
    return records


def feature_matrix(decisions, vectors):
    values = np.array([vectors[d.operation.record_id] for d in decisions], dtype=float)
    values[~np.isfinite(values)] = np.nan
    return values


def fit_isolation_scorer(train):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train = imputer.fit_transform(train)
    model = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(train)

    def score(values):
        return -model.score_samples(imputer.transform(values))
    return score


def isolation_anomalies(train, calibration, operations):
    score = fit_isolation_scorer(train)
    return score(calibration), score(operations)


def fit_and_score(history, operations):
    split = int(len(history) * 0.8)
    if not 0 < split < len(history):
        raise ValueError("Нужны отдельные операции для обучения и калибровки")

    calibration, anomaly = isolation_anomalies(history[:split], history[split:], operations)
    sorted_calibration = np.sort(calibration)
    ranks = np.searchsorted(sorted_calibration, anomaly, side="right")
    return 100.0 * ranks / len(sorted_calibration), anomaly


def report_flags(label, decisions, flags, complaints=None):
    count = int(np.count_nonzero(flags))
    print(f"{label} — {count:,} из {len(decisions):,} уникальных операций")
    if complaints is not None:
        found = sum(d.operation.record_id in complaints for d, flag in zip(decisions, flags) if flag)
        print(f"Операции с жалобами среди отмеченных — {found} из {len(complaints)}")
    review_rows = [replace(d, score=int(flag)) for d, flag in zip(decisions, flags)]
    reviews = daily_reviews(review_rows, threshold=1)
    admitted = sum(day["admitted"] for day in reviews.values())
    overflow = sum(day["overflow"] for day in reviews.values())
    peak = max(day["candidates"] for day in reviews.values())
    print(f"В очередь — {admitted:,}. Сверх лимита — {overflow:,}. Пик за сутки — {peak:,}")


def write_predictions(path, records, positive_ids):
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                prefix=f".{path.name}.", delete=False) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("record_id", "is_fraud"))
            writer.writerows((r.record_id, int(r.decision.operation.record_id in positive_ids))
                             for r in records)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project_dir / "participants")
    parser.add_argument("--output", type=Path, default=project_dir / "submission_iforest.csv")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 100:
        parser.error("--threshold должен быть от 0 до 100")

    # Vendor scores are used by the rules comparator only.
    replay = Replay(load_vendor(args.data_dir / "vendor_scores.csv"))
    vectors = {}
    train_records = collect_features(args.data_dir / "train.csv", replay, vectors)
    test_records = collect_features(args.data_dir / "test.csv", replay, vectors)
    train = canonical_decisions(train_records)
    test = canonical_decisions(test_records)
    train_days = sorted({moscow_day(d.operation.received_at) for d in train})
    if len(train_days) < 2 or not test:
        parser.error("Нужны минимум две московские даты train и непустой test")

    validation_start = train_days[-max(1, len(train_days) // 5)]
    split = next(i for i, d in enumerate(train) if moscow_day(d.operation.received_at) >= validation_start)
    validation = train[split:]
    train_matrix = feature_matrix(train, vectors)
    val_scores, val_anomaly = fit_and_score(train_matrix[:split], train_matrix[split:])
    complaints, _ = link_complaints(args.data_dir / "complaints.csv", train, train_records[-1].received_at)
    val_complaints = complaints.intersection(d.operation.record_id for d in validation)
    print(f"Временная валидация с {validation_start} по Москве")
    report_flags(f"Isolation Forest, порог {args.threshold:g}", validation,
                 val_scores >= args.threshold, val_complaints)

    rule_threshold = choose_threshold(train[:split])
    rule_flags = [d.score >= rule_threshold for d in validation]
    report_flags(f"Текущие правила, порог {rule_threshold}", validation, rule_flags, val_complaints)
    budget = sum(rule_flags)
    highest = np.argsort(-val_anomaly, kind="stable")[:budget]
    found = sum(validation[i].operation.record_id in val_complaints for i in highest)
    print(f"Isolation Forest при том же отборе ({budget:,}) — {found} из {len(val_complaints)} с жалобами")

    test_scores, _ = fit_and_score(train_matrix, feature_matrix(test, vectors))
    test_flags = test_scores >= args.threshold
    report_flags(f"Isolation Forest на тесте, порог {args.threshold:g}", test, test_flags)
    positive_ids = {d.operation.record_id for d, flag in zip(test, test_flags) if flag}
    write_predictions(args.output, test_records, positive_ids)
    positives = sum(r.decision.operation.record_id in positive_ids for r in test_records)
    print(f"В {args.output} записано {len(test_records):,} прогнозов, положительных — {positives:,}")


if __name__ == "__main__":
    main()
