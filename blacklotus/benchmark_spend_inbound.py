"""Compare the two Poisson submissions on fixed, labeled synthetic streams."""

import argparse
import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path

from .baseline import Replay, load_vendor, read_rows
from .optimize_blacklotus import ExtendedHistory, read_features
from .paths import DATA_DIR, OUTPUTS_DIR
from .weak_label_submission import predict_splits


FIXTURE_FILES = ("test.csv", "answers.csv", "vendor_scores.csv")


def metrics(path, answers, records):
    pairs = Counter()
    unique = Counter()
    canonical = {}
    for prediction, answer, record in zip(read_rows(path), answers, records, strict=True):
        key = record.decision.operation.record_id
        if (prediction["record_id"] != record.record_id or answer["record_id"] != record.record_id
                or answer["canonical_record_id"] != key
                or prediction["is_fraud"] not in ("0", "1") or answer["is_fraud"] not in ("0", "1")):
            raise ValueError(f"Ответ, прогноз и запись расходятся на {record.record_id}")
        pair = int(answer["is_fraud"]), int(prediction["is_fraud"])
        if record.record_id == key:
            canonical[key] = pair
            unique[pair] += 1
        elif canonical.get(key) != pair:
            raise ValueError(f"Дубль {record.record_id} расходится с оригиналом")
        pairs[pair] += 1

    def describe(counts):
        tp, fp, fn, tn = (counts[k] for k in ((1, 1), (0, 1), (1, 0), (0, 0)))
        return {
            "rows": tp + fp + fn + tn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        }

    return {"all_rows": describe(pairs), "unique": describe(unique)}


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def compare(data_dir, fixture, output_dir):
    vendor = load_vendor(data_dir / "vendor_scores.csv")
    synthetic_vendor = load_vendor(fixture / "vendor_scores.csv")
    if vendor.keys() & synthetic_vendor.keys():
        raise ValueError("ID вендора из синтетики пересеклись с историческими ID")
    replay, history = Replay(vendor | synthetic_vendor), ExtendedHistory()
    records, matrices = {}, {}
    for split, source in (("train", data_dir), ("test", fixture)):
        records[split], matrices[split] = read_features(source / f"{split}.csv", replay, history)

    predictions = {}
    for variant, with_spend_inbound in (("poisson", False), ("poisson_spend_inbound", True)):
        path = output_dir / fixture.name / f"{variant}.csv"
        predict_splits(path, records, matrices, data_dir / "complaints.csv",
                       use_vendor=True, with_poisson=True, with_spend_inbound=with_spend_inbound)
        predictions[variant] = path

    # Open the labels only after both submissions and their thresholds are fixed.
    answers = list(read_rows(fixture / "answers.csv"))
    return {
        "inputs_sha256": {name: sha256(fixture / name) for name in FIXTURE_FILES},
        "models": {variant: {**metrics(path, answers, records["test"]), "sha256": sha256(path)}
                   for variant, path in predictions.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--fixture-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "poisson-spend-inbound" / "synthetic")
    args = parser.parse_args()
    if len({path.name for path in args.fixture_dir}) != len(args.fixture_dir):
        parser.error("Папкам синтетических потоков нужны разные имена")
    result = {fixture.name: compare(args.data_dir, fixture, args.output_dir) for fixture in args.fixture_dir}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for fixture, report in result.items():
        for variant, values in report["models"].items():
            print(f"{fixture} · {variant} · F1 {values['all_rows']['f1']:.4f}")


if __name__ == "__main__":
    main()
