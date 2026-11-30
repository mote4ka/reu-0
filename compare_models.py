"""Compare BlackLotus models on the same chronological folds and review budget."""

import argparse
import math
import re
import warnings
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from baseline import (
    MSK, REVIEW_LIMIT, Replay, canonical_decisions, currency_code, link_complaints,
    load_vendor, number, read_rows,
)
from isolation_forest import isolation_anomalies, operation_features


FOLD_DAYS = 7
FOLLOW_UP = timedelta(days=3)
LEPRIDUDE_RATES = {"RUB": 1, "РУБ": 1, "₽": 1, "643": 1, "USD": 82, "EUR": 95}
LEPRIDUDE_NUMBER = re.compile(r"[^0-9.\-]")
RULES = "Правила"
FOREST = "Isolation Forest"
AUTOENCODER = "Автоэнкодер Lepridude"
SHARED_AUTOENCODER = "Автоэнкодер с общей очисткой и историей"
ORIGINAL_MODELS = (RULES, FOREST, AUTOENCODER)
ENSEMBLE_WEIGHTS = {FOREST: 0.8, SHARED_AUTOENCODER: 0.2}

BLENDS = {
    "IF 80% + AE Lepridude 20%": {FOREST: 0.8, AUTOENCODER: 0.2},
    "IF 50% + AE Lepridude 50%": {FOREST: 0.5, AUTOENCODER: 0.5},
    "IF 80% + AE с историей 20%": ENSEMBLE_WEIGHTS,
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


def collect_model_data(path, replay, *, include_reference=False):
    audit = Counter()
    records = []
    models = ORIGINAL_MODELS + (SHARED_AUTOENCODER,) if include_reference else (FOREST, SHARED_AUTOENCODER)
    features = {name: [] for name in models}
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


def rank_scores(matrices, fit, calibrate, validate):
    rule_scores = matrices[RULES]
    distributions = {RULES: (rule_scores[calibrate], rule_scores[validate])}
    for name, fit_model in ((FOREST, isolation_anomalies),
                            (AUTOENCODER, autoencoder_anomalies),
                            (SHARED_AUTOENCODER, autoencoder_anomalies)):
        matrix = matrices[name]
        distributions[name] = fit_model(matrix[fit], matrix[calibrate], matrix[validate])
    scores = {name: values for name, (_, values) in distributions.items()}
    comparable = {name: rarity(calibration, values) for name, (calibration, values) in distributions.items()}
    for blend, weights in BLENDS.items():
        scores[blend] = blend_scores(comparable, weights)
    return scores


def complaints_at_budget(scores, days, complaints, budget):
    hit_count = reviewed = 0
    for day in np.unique(days):
        indices = np.flatnonzero(days == day)
        chosen = indices[np.argsort(-scores[indices], kind="stable")[:budget]]
        hit_count += np.count_nonzero(complaints[chosen])
        reviewed += len(chosen)
    return hit_count, reviewed


def compare(data_dir, budget):
    replay = Replay(load_vendor(data_dir / "vendor_scores.csv"))
    records, matrices = collect_model_data(data_dir / "train.csv", replay, include_reference=True)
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
        scores = rank_scores(matrices, slice(0, fit_end), slice(fit_end, cal_end), validation)
        for model, values in scores.items():
            count, reviewed = complaints_at_budget(values, days[validation], complaints[validation], budget)
            hits[model].append(count)
        reviewed_per_fold.append(reviewed)
        complaints_per_fold.append(int(np.count_nonzero(complaints[validation])))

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


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project_dir / "participants")
    parser.add_argument("--budget", type=int, default=REVIEW_LIMIT)
    args = parser.parse_args()
    if not 0 < args.budget <= REVIEW_LIMIT:
        parser.error(f"--budget должен быть от 1 до {REVIEW_LIMIT}")
    compare(args.data_dir, args.budget)


if __name__ == "__main__":
    main()
