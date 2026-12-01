"""Train the BlackLotus ensemble and generate predictions for the supplied test CSV."""

import argparse
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np

from baseline import (
    Replay, canonical_decisions, daily_reviews, moscow_day,
)
from compare_models import (
    ENSEMBLE_WEIGHTS, FOLD_DAYS, FOREST, SHARED_AUTOENCODER, autoencoder_anomalies,
    blend_scores, collect_model_data, rarity, threshold_for_budget,
)
from isolation_forest import isolation_anomalies, write_predictions


def score_ensemble(features, fit, calibration, evaluation):
    comparable_calibration = {}
    comparable_evaluation = {}
    for name, model in ((FOREST, isolation_anomalies), (SHARED_AUTOENCODER, autoencoder_anomalies)):
        matrix = features[name]
        reference, scores = model(matrix[fit], matrix[calibration], evaluation[name])
        comparable_calibration[name] = rarity(reference, reference)
        comparable_evaluation[name] = rarity(reference, scores)
    return (blend_scores(comparable_calibration, ENSEMBLE_WEIGHTS),
            blend_scores(comparable_evaluation, ENSEMBLE_WEIGHTS))


def generate_submission(data_dir, output):
    replay = Replay({})
    train_records, train_features = collect_model_data(data_dir / "train.csv", replay)
    if not train_records:
        raise ValueError("train.csv пуст")
    train = canonical_decisions(train_records)
    train_days = [moscow_day(decision.operation.received_at) for decision in train]
    calibration_start = train_days[-1] - timedelta(days=FOLD_DAYS - 1)
    split = sum(day < calibration_start for day in train_days)
    if not 0 < split < len(train):
        raise ValueError("Нужны отдельные периоды обучения и калибровки")

    test_records, test_features = collect_model_data(data_dir / "test.csv", replay)
    if not test_records:
        raise ValueError("test.csv пуст")
    test = canonical_decisions(test_records)
    # Score earlier fingerprints only when those operations reappear in the test log.
    first_seen_in_train = {r.decision.operation.record_id for r in test_records}
    history_indices = [i for i, d in enumerate(train) if d.operation.record_id in first_seen_in_train]
    targets = test + [train[i] for i in history_indices]

    evaluation = {}
    for name in (FOREST, SHARED_AUTOENCODER):
        earlier = train_features[name][history_indices]
        evaluation[name] = np.vstack((test_features[name], earlier)) if test else earlier
    calibration, scores = score_ensemble(train_features, slice(0, split), slice(split, None), evaluation)
    threshold = threshold_for_budget(calibration, len(set(train_days[split:])))
    positives = {d.operation.record_id for d, score in zip(targets, scores, strict=True) if score >= threshold}
    write_predictions(output, test_records, positives)

    review_candidates = [replace(d, score=int(d.operation.record_id in positives)) for d in test]
    daily = daily_reviews(review_candidates, threshold=1)
    print(f"Уникальных операций · обучение {split:,} · калибровка {len(calibration):,} с {calibration_start} МСК")
    print(f"Порог {threshold:.6f} · кандидатов в калибровке {np.count_nonzero(calibration >= threshold):,}")
    print("Дата МСК", "Кандидатов", "В очередь", "Сверх лимита", sep="\t")
    for day, counts in daily.items():
        print(day, counts["candidates"], counts["admitted"], counts["overflow"], sep="\t")
    admitted = sum(counts["admitted"] for counts in daily.values())
    overflow = sum(counts["overflow"] for counts in daily.values())
    print(f"В очередь {admitted:,} · сверх суточных лимитов {overflow:,}")
    print("Сценарный эффект при полном предотвращении ущерба")
    for fraud_share in (0.10, 0.20, 0.30):
        effect = admitted * (fraud_share * 40_000 - (1 - fraud_share) * 10_000)
        print(f"  {fraud_share:.0%} фрода среди проверенных · {effect:+,.0f} ₽")
    print(f"Кандидатов в тесте {len(positives):,} из {len(targets):,} уникальных операций")
    positive_rows = sum(r.decision.operation.record_id in positives for r in test_records)
    print(f"{output.name} · строк {len(test_records):,} · единиц {positive_rows:,}")


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project_dir / "participants")
    parser.add_argument("--output", type=Path, default=project_dir / "submission_combined.csv")
    args = parser.parse_args()
    generate_submission(args.data_dir, args.output)


if __name__ == "__main__":
    main()
