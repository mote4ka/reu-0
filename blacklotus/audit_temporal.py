"""Compare historical feature vectors with and without access to the future files."""

import argparse
import csv
import json
from datetime import timedelta
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from baseline import Replay as EnsembleReplay, canonical_decisions, moscow_day
from combined_model import score_ensemble
from compare_models import FOLD_DAYS, collect_model_data, threshold_for_budget
from .baseline import Replay, load_vendor, parse_complaint_time, read_rows
from .optimize_blacklotus import ExtendedHistory, known_training_feedback, read_features
from .paths import DATA_DIR


def calculate(train, test, vendor):
    ensemble_replay = EnsembleReplay({})
    weak_replay = Replay(vendor)
    history = ExtendedHistory()
    output = {}
    for split, path in (("train", train), ("test", test)):
        if path is not None:
            ensemble_records, ensemble = collect_model_data(path, ensemble_replay)
            weak_records, boosting = read_features(path, weak_replay, history)
            if signature(ensemble_records) != signature(weak_records):
                raise AssertionError(f"Разные канонические операции в ансамбле и бустинге: {split}")
            output[split] = weak_records, {"ensemble": ensemble, "boosting": boosting}
    return output


def signature(records):
    return [(r.record_id, r.decision.operation.record_id) for r in records]


def check_prefix(full, prefix):
    full_rows, full_groups = full
    earlier, groups = prefix
    if signature(earlier) != signature(full_rows[:len(earlier)]):
        raise AssertionError("Будущие операции изменили канонические идентификаторы")
    checked = 0
    for group, matrices in groups.items():
        for name, matrix in matrices.items():
            np.testing.assert_array_equal(matrix, full_groups[group][name][:len(matrix)],
                                          err_msg=f"Будущие данные изменили входы {group}/{name}")
            checked += matrix.size
    return dict(deliveries=len(earlier), checked_feature_values=checked)


def write_prefix(source, target, size):
    with source.open(encoding="utf-8-sig", newline="") as stream, target.open("w", encoding="utf-8", newline="") as out:
        csv.writer(out).writerows(islice(csv.reader(stream), size + 1))


def check_predictions(training, full_test, test_prefix):
    records, models = training
    days = [moscow_day(d.operation.received_at) for d in canonical_decisions(records)]
    start = days[-1] - timedelta(days=FOLD_DAYS - 1)
    cut = sum(day < start for day in days)
    prefix = test_prefix[1]["ensemble"]
    full = full_test[1]["ensemble"]
    evaluation = {name: np.vstack((full[name][:len(values)], values)) for name, values in prefix.items()}
    with threadpool_limits(limits=1):
        reference, scores = score_ensemble(models["ensemble"], slice(0, cut), slice(cut, None), evaluation)
    threshold = threshold_for_budget(reference, len(set(days[cut:])))
    before, after = np.split(scores, 2)
    np.testing.assert_array_equal(before, after)
    return dict(equal_scores=len(before), positive_labels=int(np.count_nonzero(before >= threshold)))


def audit(data_dir):
    train, test = data_dir / "train.csv", data_dir / "test.csv"
    vendor = load_vendor(data_dir / "vendor_scores.csv")
    full = calculate(train, test, vendor)
    counts = {}
    with TemporaryDirectory() as folder:
        prefix = Path(folder) / "prefix.csv"
        for split, input_path, size in (("train", train, 40_000), ("test", test, 1_000)):
            original_rows = full[split][0]
            actual_size = min(size, len(original_rows) // 2)
            if actual_size <= 0:
                raise ValueError(f"Слишком мало строк для проверки префикса {split}")
            write_prefix(input_path, prefix, actual_size)
            cutoff = original_rows[actual_size - 1].received_at
            vendor_at_cutoff = {key: [reply for reply in replies if reply[0] <= cutoff]
                                for key, replies in vendor.items()}
            limited = calculate(prefix if split == "train" else train,
                                prefix if split == "test" else None, vendor_at_cutoff)
            counts[split] = {**check_prefix(full[split], limited[split]), "cutoff": cutoff.isoformat(),
                             "future_vendor_rows_removed": sum(map(len, vendor.values())) -
                             sum(map(len, vendor_at_cutoff.values()))}

    predictions = check_predictions(full["train"], full["test"], limited["test"])
    records = full["train"][0]
    canonical = [r.decision for r in records if r.record_id == r.decision.operation.record_id]
    # Repeat labeling with and without complaints which were unavailable at each historical fit.
    complaints = list(read_rows(data_dir / "complaints.csv"))
    label_checks = []
    for split in (len(canonical) // 2, 3 * len(canonical) // 4):
        cutoff = canonical[split].operation.received_at
        known = []
        for complaint in complaints:
            try:
                created = parse_complaint_time(complaint["created_at_msk"])
            except ValueError:
                continue
            if created <= cutoff:
                known.append(complaint)
        size, labels = known_training_feedback(canonical, complaints, split)
        prefix_size, prefix_labels = known_training_feedback(canonical, known, split)
        np.testing.assert_equal(size, prefix_size)
        np.testing.assert_array_equal(labels, prefix_labels)
        label_checks.append(dict(cutoff=cutoff.isoformat(), mature_operations=size,
                                 linked_complaints=int(labels.sum()), removed_rows=len(complaints) - len(known)))
    return dict(prefixes=counts, predictions=predictions, training_label_checks=label_checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    print(json.dumps(audit(args.data_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
