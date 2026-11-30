"""Compare BlackLotus models on the same chronological folds and review budget."""

import argparse
import math
import re
import warnings
from bisect import bisect_left, insort_right
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from baseline import (
    EXPECTED_FRAUD_RATE, MSK, REVIEW_LIMIT, Replay, canonical_decisions, currency_code,
    daily_reviews, link_complaints, load_vendor, number, read_rows,
)
from isolation_forest import isolation_anomalies, operation_features


FOLD_DAYS = 7
FOLLOW_UP = timedelta(days=3)
SENDER_AMOUNT_WINDOW = timedelta(days=30)
MIN_SENDER_AMOUNTS = 3
LEPRIDUDE_RATES = {"RUB": 1, "РУБ": 1, "₽": 1, "643": 1, "USD": 82, "EUR": 95}
LEPRIDUDE_NUMBER = re.compile(r"[^0-9.\-]")
RULES = "Правила"
FOREST = "Isolation Forest"
FOREST_WITH_SENDER_AMOUNT = "Isolation Forest + медиана суммы отправителя"
AUTOENCODER = "Автоэнкодер Lepridude"
SHARED_AUTOENCODER = "Автоэнкодер с общей очисткой и историей"
ORIGINAL_MODELS = (RULES, FOREST, AUTOENCODER)
SUBMISSION_ENSEMBLE = "IF 80% + AE с историей 20%"
ENSEMBLE_WEIGHTS = {FOREST: 0.8, SHARED_AUTOENCODER: 0.2}

BLENDS = {
    "IF 80% + AE Lepridude 20%": {FOREST: 0.8, AUTOENCODER: 0.2},
    "IF 50% + AE Lepridude 50%": {FOREST: 0.5, AUTOENCODER: 0.5},
    SUBMISSION_ENSEMBLE: ENSEMBLE_WEIGHTS,
    "IF 50% + AE с историей 50%": {FOREST: 0.5, SHARED_AUTOENCODER: 0.5},
    "IF 80% + правила 20%": {FOREST: 0.8, RULES: 0.2},
    "IF 75% + AE с историей 15% + правила 10%": {FOREST: 0.75, SHARED_AUTOENCODER: 0.15, RULES: 0.1},
}


def legacy_number(text):
    token = LEPRIDUDE_NUMBER.sub("", text.replace(",", "."))
    try:
        return float(token)
    except ValueError:
        return np.nan


def positive_or_nan(value):
    return value if value is not None and value > 0 else np.nan


def autoencoder_row(amount, balance, currency_missing, ages, hour):
    sender_age, receiver_age, inactive = ages
    share = min(amount / balance, 10) if balance > 0 else np.nan
    angle = 2 * np.pi * hour / 24
    return (
        math.log1p(amount), math.log1p(balance), share,
        math.log1p(sender_age), math.log1p(receiver_age), math.log1p(inactive),
        math.sin(angle), math.cos(angle),
        math.isnan(amount), currency_missing, math.isnan(sender_age),
        math.isnan(receiver_age), math.isnan(inactive), math.isnan(balance),
    )


def autoencoder_context(row, op):
    ages = tuple(legacy_number(row[key]) for key in (
        "sender_account_age_days", "receiver_account_age_days", "receiver_last_activity_days",
    ))
    ages = tuple(value if value >= 0 else np.nan for value in ages)
    return ages, op.received_at.astimezone(MSK).hour


def legacy_autoencoder_features(row, context):
    ages, hour = context
    rate = LEPRIDUDE_RATES.get(row["currency"].strip().upper(), np.nan)
    return autoencoder_row(
        positive_or_nan(legacy_number(row["amount"])) * rate,
        positive_or_nan(legacy_number(row["sender_balance_before"])) * rate,
        math.isnan(rate), ages, hour,
    )


def shared_autoencoder_features(row, op, forest, context):
    ages, hour = context
    return autoencoder_row(
        positive_or_nan(op.amount_rub), positive_or_nan(number(row["sender_balance_before"])),
        currency_code(row["currency"], row["amount"]) is None, ages, hour,
    ) + (forest[1], forest[2], forest[5])


def observe_sender_amount(history, operation):
    """Score against known earlier events, then remember this operation's amount."""
    amount = operation.amount_rub
    if amount is None or amount <= 0 or not math.isfinite(amount):
        return np.nan
    event_at = operation.event_at
    start = bisect_left(history, (event_at - SENDER_AMOUNT_WINDOW,))
    stop = bisect_left(history, (event_at,))
    ratio = np.nan
    if stop - start >= MIN_SENDER_AMOUNTS:
        ratio = amount / median(previous_amount for _, previous_amount in history[start:stop])
    insort_right(history, (event_at, amount))
    return ratio


def collect_model_data(path, replay, *, include_reference=False, include_sender_amount=False):
    audit = Counter()
    records = []
    models = ORIGINAL_MODELS + (SHARED_AUTOENCODER,) if include_reference else (FOREST, SHARED_AUTOENCODER)
    features = {name: [] for name in models}
    if include_sender_amount:
        features[FOREST_WITH_SENDER_AMOUNT] = []
        sender_amounts = defaultdict(list)
    for row in read_rows(path):
        record = replay.process(row, audit)
        records.append(record)
        decision = record.decision
        op = decision.operation
        if record.record_id != op.record_id:
            continue
        forest = operation_features(row, replay, decision)
        context = autoencoder_context(row, op)
        features[FOREST].append(forest)
        features[SHARED_AUTOENCODER].append(shared_autoencoder_features(row, op, forest, context))
        if include_sender_amount:
            ratio = observe_sender_amount(sender_amounts[op.sender], op) if op.sender else np.nan
            features[FOREST_WITH_SENDER_AMOUNT].append(forest + (ratio,))
        if include_reference:
            features[RULES].append(decision.score)
            features[AUTOENCODER].append(legacy_autoencoder_features(row, context))
    matrices = {name: np.asarray(values, dtype=float) for name, values in features.items()}
    for matrix in matrices.values():
        matrix[~np.isfinite(matrix)] = np.nan
    return records, matrices


def autoencoder_anomalies(train, calibration, operations):
    preprocess = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RobustScaler())
    train_scaled = np.clip(preprocess.fit_transform(train), -10, 10)
    calibration_scaled = np.clip(preprocess.transform(calibration), -10, 10)
    operations_scaled = np.clip(preprocess.transform(operations), -10, 10)
    model = MLPRegressor(hidden_layer_sizes=(10, 4, 10), activation="relu", solver="adam",
                         max_iter=50, batch_size=512, random_state=42, early_stopping=False, tol=0.0001)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        model.fit(train_scaled, train_scaled)
    calibration_error = np.mean((calibration_scaled - model.predict(calibration_scaled)) ** 2, axis=1)
    operation_error = np.mean((operations_scaled - model.predict(operations_scaled)) ** 2, axis=1)
    return calibration_error, operation_error


def rarity(calibration, scores):
    """Equalize score scales by the frequency of equally extreme calibration values."""
    calibration = np.sort(calibration)
    rank = np.searchsorted(calibration, scores, side="right")
    frequency = (len(calibration) + 1 - rank) / (len(calibration) + 1)
    return -np.log10(frequency)


def blend_scores(scores, weights):
    return sum(weight * scores[name] for name, weight in weights.items())


def threshold_for_budget(scores, days, limit=REVIEW_LIMIT):
    target = min(math.floor(EXPECTED_FRAUD_RATE * len(scores)), limit * days)
    boundary = np.sort(scores)[-target - 1]
    # Exclude ties at the cutoff so the calibration count stays within the target.
    return np.nextafter(boundary, np.inf)


def score_distributions(matrices, fit, calibrate, validate):
    rule_scores = matrices[RULES]
    distributions = {RULES: (rule_scores[calibrate], rule_scores[validate])}
    for name, fit_model in ((FOREST, isolation_anomalies),
                            (AUTOENCODER, autoencoder_anomalies),
                            (SHARED_AUTOENCODER, autoencoder_anomalies)):
        matrix = matrices[name]
        distributions[name] = fit_model(matrix[fit], matrix[calibrate], matrix[validate])
    if FOREST_WITH_SENDER_AMOUNT in matrices:
        extended = matrices[FOREST_WITH_SENDER_AMOUNT]
        distributions[FOREST_WITH_SENDER_AMOUNT] = isolation_anomalies(
            extended[fit], extended[calibrate], extended[validate]
        )
    calibration_rarity = {
        name: rarity(calibration, calibration) for name, (calibration, _) in distributions.items()
    }
    validation_rarity = {
        name: rarity(calibration, values) for name, (calibration, values) in distributions.items()
    }
    for blend, weights in BLENDS.items():
        distributions[blend] = (
            blend_scores(calibration_rarity, weights), blend_scores(validation_rarity, weights)
        )
    return distributions


def complaints_at_budget(scores, days, complaints, budget):
    hit_count = reviewed = 0
    for day in np.unique(days):
        indices = np.flatnonzero(days == day)
        chosen = indices[np.argsort(-scores[indices], kind="stable")[:budget]]
        hit_count += np.count_nonzero(complaints[chosen])
        reviewed += len(chosen)
    return hit_count, reviewed


def compare(data_dir, budget, *, include_sender_amount=False):
    replay = Replay(load_vendor(data_dir / "vendor_scores.csv"))
    records, matrices = collect_model_data(
        data_dir / "train.csv", replay, include_reference=True, include_sender_amount=include_sender_amount
    )
    decisions, train_end = canonical_decisions(records), replay.last_arrival
    if train_end is None:
        raise ValueError("train.csv пуст")
    complained, _ = link_complaints(data_dir / "complaints.csv", decisions, train_end, follow_up=FOLLOW_UP)
    complaints = np.array([d.operation.record_id in complained for d in decisions], dtype=bool)
    days = np.array([d.operation.received_at.astimezone(MSK).date().toordinal() for d in decisions])
    end_day = (train_end - FOLLOW_UP).astimezone(MSK).date()
    first_day = end_day - timedelta(days=3 * FOLD_DAYS)
    hits = {name: [] for name in tuple(matrices) + tuple(BLENDS)}
    reviewed_per_fold = []
    complaints_per_fold = []
    queue_models = (FOREST, SHARED_AUTOENCODER, SUBMISSION_ENSEMBLE)
    if include_sender_amount:
        queue_models += (FOREST_WITH_SENDER_AMOUNT,)
    queue_summary = {name: Counter() for name in queue_models}
    queue_rows = []

    print(f"Бюджет сравнения: {budget} уникальных операций на каждые московские сутки", flush=True)
    for i in range(3):
        start = first_day + timedelta(days=i * FOLD_DAYS)
        stop = start + timedelta(days=FOLD_DAYS)
        cuts = ((start - timedelta(days=FOLD_DAYS)).toordinal(), start.toordinal(), stop.toordinal())
        fit_end, cal_end, val_end = np.searchsorted(days, cuts)
        if not 0 < fit_end < cal_end < val_end:
            raise ValueError("Недостаточно дат для временной проверки и калибровки")
        validation = slice(cal_end, val_end)
        print(f"Период {start} — {stop - timedelta(days=1)} · обучение: {fit_end:,} · "
              f"калибровка: {cal_end - fit_end:,} · проверка: {val_end - cal_end:,}", flush=True)
        if include_sender_amount:
            ratios = matrices[FOREST_WITH_SENDER_AMOUNT][validation, -1]
            count = np.count_nonzero(np.isfinite(ratios))
            print(f"Признак суммы доступен для {count:,} из {len(ratios):,} операций ({count / len(ratios):.1%})")
        calibration = slice(fit_end, cal_end)
        distributions = score_distributions(matrices, slice(0, fit_end), calibration, validation)
        for model, (_, values) in distributions.items():
            count, reviewed = complaints_at_budget(values, days[validation], complaints[validation], budget)
            hits[model].append(count)
        reviewed_per_fold.append(reviewed)
        complaints_per_fold.append(int(np.count_nonzero(complaints[validation])))

        calibration_days = len(set(days[calibration]))
        for model in queue_models:
            calibration_scores, validation_scores = distributions[model]
            cutoff = threshold_for_budget(calibration_scores, calibration_days, limit=budget)
            candidates = [
                replace(decision, score=int(value >= cutoff))
                for decision, value in zip(decisions[validation], validation_scores, strict=True)
            ]
            queue = daily_reviews(candidates, threshold=1, limit=budget, complained_ids=complained)
            totals = sum(queue.values(), Counter())
            queue_summary[model].update(totals)
            queue_rows.append((start, model, cutoff, totals, complaints_per_fold[-1]))

    best_original = max(ORIGINAL_MODELS, key=lambda name: sum(hits[name][:2]))
    with_autoencoder = (SHARED_AUTOENCODER,) + tuple(
        name for name, weights in BLENDS.items() if AUTOENCODER in weights or SHARED_AUTOENCODER in weights
    )
    best_combined = max(with_autoencoder, key=lambda name: sum(hits[name][:2]))
    print(f"\nПроверок по периодам: {reviewed_per_fold} · операций с жалобами: {complaints_per_fold}")
    print("Модель\tПервый\tВторой\tФинальный\tВсего")
    for name, counts in hits.items():
        print(name, *counts, sum(counts), sep="\t")
    print("\nВыбраны по первым двум периодам и проверены на третьем")
    print(f"Исходная модель — {best_original}: {hits[best_original][-1]} из {complaints_per_fold[-1]}")
    print(f"Объединение веток — {best_combined}: {hits[best_combined][-1]} из {complaints_per_fold[-1]}")

    print("\nОчередь в порядке поступления. Порог рассчитан на предыдущей неделе.")
    print("Начало\tМодель\tПорог\tКандидаты\tНа проверку\tСверх лимита\tЖалобы среди принятых")
    for start, model, cutoff, totals, complaint_count in queue_rows:
        print(start, model, f"{cutoff:.6f}", totals["candidates"], totals["admitted"],
              totals["overflow"], f'{totals["admitted_with_complaint"]} из {complaint_count}', sep="\t")
    print("\nИтоги потоковой проверки")
    for model, totals in queue_summary.items():
        print(f'{model} — {totals["admitted_with_complaint"]} из {sum(complaints_per_fold)} '
              f'операций с жалобами, {totals["admitted"]} проверок, {totals["overflow"]} сверх лимита')


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project_dir / "participants")
    parser.add_argument("--budget", type=int, default=REVIEW_LIMIT)
    parser.add_argument(
        "--sender-amount-experiment", action="store_true",
        help="сравнить Isolation Forest с отношением суммы к медиане отправителя",
    )
    args = parser.parse_args()
    if not 0 < args.budget <= REVIEW_LIMIT:
        parser.error(f"--budget должен быть от 1 до {REVIEW_LIMIT}")
    compare(args.data_dir, args.budget, include_sender_amount=args.sender_amount_experiment)


if __name__ == "__main__":
    main()
