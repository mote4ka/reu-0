"""Compare recipient and transfer-chain features on historical weeks and synthetic streams."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import average_precision_score, f1_score
from threadpoolctl import threadpool_limits

from .baseline import REVIEW_LIMIT, Replay, canonical_decisions, load_vendor, moscow_day, read_rows
from .behavior_features import BehaviorHistory
from .benchmark_spend_inbound import FIXTURE_FILES, metrics, sha256
from .checkpoint2_analysis import simulate_queue
from .compare_models import FOLD_DAYS, FOLLOW_UP, complaints_at_budget, threshold_for_budget
from .isolation_forest import write_predictions
from .optimize_blacklotus import (
    WEAK_VENDOR, ExtendedHistory, candidate_calibration, known_training_feedback, read_features, weak_scores,
)
from .paths import DATA_DIR, OUTPUTS_DIR
from .relationship_features import RELATIONSHIP_GROUPS, RelationshipHistory
from .validate_behavior_features import TOTALS, validate
from .validate_review_queue import WEEK, known_complaints, midnight
from .velocity import SenderVelocity


VARIANTS = {
    "poisson": (),
    "spend_inbound": ("spend_inbound",),
    "pair": ("pair",),
    "first_senders": ("first_senders",),
    "chain": ("chain",),
    "pair_first_chain": tuple(RELATIONSHIP_GROUPS),
    "spend_inbound_pair_first_chain": ("spend_inbound", *RELATIONSHIP_GROUPS),
}


class ModelInputs:
    def __init__(self):
        self.velocity = SenderVelocity()
        self.behavior = BehaviorHistory()
        self.relationship = RelationshipHistory()

    def matrices(self, operations, base):
        poisson = []
        groups = defaultdict(list)
        for decision in operations:
            op = decision.operation
            poisson.append(self.velocity.observe(op.sender, op.event_at))
            groups["spend_inbound"].append(self.behavior.spending(op) + self.behavior.recipient_activity(op))
            for name, values in zip(RELATIONSHIP_GROUPS, self.relationship.observe(op), strict=True):
                groups[name].append(values)
        baseline = np.column_stack((base, poisson))
        return {name: np.column_stack((baseline, *(groups[group] for group in selected)))
                for name, selected in VARIANTS.items()}


def chain_flags(matrix):
    sources, minutes, ratio, _ = matrix[:, -len(RELATIONSHIP_GROUPS["chain"]):].T
    return {
        "two_hops": sources > 0,
        "fast_similar_amount": (sources > 0) & (minutes <= 5) & (ratio >= 0.8) & (ratio <= 1.2),
    }


def historical(data, output, weeks):
    replay = Replay(load_vendor(data / "vendor_scores.csv"))
    records, features = read_features(data / "train.csv", replay, ExtendedHistory())
    train = canonical_decisions(records)
    days = [moscow_day(d.operation.received_at) for d in train]
    stop = moscow_day(records[-1].received_at - FOLLOW_UP)
    start = stop - weeks * WEEK
    inputs = ModelInputs().matrices(train, features[WEAK_VENDOR])
    complaints = list(read_rows(data / "complaints.csv"))
    report = validate(records, train, days, complaints, inputs, None, None, start, stop)
    totals = defaultdict(Counter)
    for row in report:
        totals[row["variant"]].update({name: row[name] for name in TOTALS})
    with (output / "weekly.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=report[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    for name, counts in totals.items():
        print(f"history {name} · {counts['fifo_complaints']} / {counts['fifo_reviews']} · "
              f"top-40 {counts['top40_complaints']}", flush=True)
    checked = np.array([start <= day < stop for day in days])
    added = inputs["pair_first_chain"][:, inputs["poisson"].shape[1]:]
    signals = {
        feature: int(np.isfinite(values[checked]).sum())
        for feature, values in zip(sum(RELATIONSHIP_GROUPS.values(), ()), added.T, strict=True)
    }
    linked = known_complaints(train, complaints, midnight(stop) + FOLLOW_UP)
    truth = np.array([d.operation.record_id in linked for d in train])
    detected = {name: dict(operations=int((checked & flags).sum()), complaints=int((checked & flags & truth).sum()))
                for name, flags in chain_flags(inputs["chain"]).items()}
    return dict(start=str(start), stop_exclusive=str(stop), totals=totals, available=signals, chain_detection=detected)


def synthetic(data, fixture, output):
    vendor = load_vendor(data / "vendor_scores.csv")
    synthetic_vendor = load_vendor(fixture / "vendor_scores.csv")
    if vendor.keys() & synthetic_vendor.keys():
        raise ValueError("ID вендора из синтетики пересеклись с историческими ID")
    replay = Replay(vendor | synthetic_vendor)
    history, features = ExtendedHistory(), ModelInputs()
    train_records, raw_train = read_features(data / "train.csv", replay, history)
    train = canonical_decisions(train_records)
    train_inputs = features.matrices(train, raw_train[WEAK_VENDOR])
    records, raw_test = read_features(fixture / "test.csv", replay, history)
    test = canonical_decisions(records)
    test_inputs = features.matrices(test, raw_test[WEAK_VENDOR])
    calibration, days = candidate_calibration(train)
    mature, y = known_training_feedback(train, data / "complaints.csv", calibration.start)
    predictions = {}
    with threadpool_limits(limits=1):
        for variant, matrix in train_inputs.items():
            observed = np.isfinite(matrix[:mature]).any(axis=0)
            reference, scores = weak_scores(matrix[:mature, observed], y, matrix[calibration, observed],
                                            test_inputs[variant][:, observed])
            threshold = float(threshold_for_budget(reference, days))
            chosen = {d.operation.record_id for d, score in zip(test, scores, strict=True) if score >= threshold}
            target = output / fixture.name / f"{variant}.csv"
            write_predictions(target, records, chosen)
            predictions[variant] = (target, scores, threshold)

    answers = list(read_rows(fixture / "answers.csv"))
    originals = [row for row in answers if row["record_id"] == row["canonical_record_id"]]
    if [row["record_id"] for row in originals] != [d.operation.record_id for d in test]:
        raise ValueError("Разметка синтетического теста расходится с каноническими операциями")
    truth = np.array([int(row["is_fraud"]) for row in originals])
    scenarios = np.array([row["scenario"] for row in originals])
    linked = {row["record_id"] for row in originals if row["is_fraud"] == "1"}
    dates = np.array([moscow_day(d.operation.received_at).toordinal() for d in test])
    chain_detection = {}
    for mode, flags in chain_flags(test_inputs["chain"]).items():
        chain_detection[mode] = {
            name: dict(rows=int(mask.sum()), flagged=int((flags & mask).sum()))
            for name in ("fraud_chain", "legit_chain") for mask in (scenarios == name,)
        }
    results = {}
    for variant, (path, scores, threshold) in predictions.items():
        flags = scores >= threshold
        values = metrics(path, answers, records)
        if not np.isclose(values["unique"]["f1"], f1_score(truth, flags)):
            raise RuntimeError(f"F1 выгрузки и прямого расчёта расходятся для {variant}")
        queue = sum(simulate_queue(test, scores, threshold, REVIEW_LIMIT, linked).values(), Counter())
        found, checked = complaints_at_budget(scores, dates, truth, REVIEW_LIMIT)
        results[variant] = {
            **values, "threshold": threshold, "average_precision": float(average_precision_score(truth, scores)),
            "fifo": dict(found=queue["admitted_with_complaint"], checked=queue["admitted"]),
            "top40": dict(found=int(found), checked=int(checked)),
            "scenarios": {
                name: dict(rows=int(mask.sum()), flagged=int((mask & flags).sum()), fraud=int(truth[mask].sum()))
                for name in sorted(set(scenarios)) for mask in (scenarios == name,)
            },
        }
        print(f"{fixture.name} · {variant} · F1 {values['unique']['f1']:.4f} · "
              f"FIFO {queue['admitted_with_complaint']} / {queue['admitted']}", flush=True)
    return dict(models=results, chain_detection=chain_detection,
                inputs_sha256={name: sha256(fixture / name) for name in FIXTURE_FILES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--fixture-dir", type=Path, action="append", default=[])
    parser.add_argument("--weeks", type=int, default=5, help="0 запускает только синтетический тест")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "recipient-chain")
    args = parser.parse_args()
    if args.weeks < 0 or not (args.weeks or args.fixture_dir):
        parser.error("Укажите исторические недели или синтетические потоки")
    if len(set(fixture.name for fixture in args.fixture_dir)) != len(args.fixture_dir):
        parser.error("Папкам синтетических потоков нужны разные имена")
    if args.output_dir.exists():
        parser.error(f"Выберите свободный каталог. Уже существует {args.output_dir}")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".recipient-chain-", dir=args.output_dir.parent) as temp:
        staged = Path(temp) / "report"
        staged.mkdir()
        report = {"limit": REVIEW_LIMIT, "synthetic": {}}
        if args.weeks:
            report["historical"] = historical(args.data_dir, staged, args.weeks)
        for fixture in args.fixture_dir:
            report["synthetic"][fixture.name] = synthetic(args.data_dir, fixture, staged)
        report["case_sha256"] = {
            filename: sha256(args.data_dir / filename) for filename in ("train.csv", "complaints.csv", "vendor_scores.csv")
        }
        (staged / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        staged.rename(args.output_dir)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
