"""Train the candidate on past complaints and export its predictions."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from baseline import Replay, canonical_decisions, load_vendor
from optimize_blacklotus import ExtendedHistory, WEAK_HISTORY, WEAK_VENDOR, predict_candidate, read_features


PROJECT = Path(__file__).resolve().parent
INPUTS = ("train.csv", "test.csv", "complaints.csv", "vendor_scores.csv")


def generate_weak_submission(data_dir, output, *, use_vendor=True):
    protected = {PROJECT / "submission.csv", data_dir.parent / "submission.csv"}
    protected.update(data_dir / name for name in INPUTS)
    if output.resolve() in {path.resolve() for path in protected}:
        raise ValueError("Сохраните кандидат в отдельный CSV, чтобы сохранить исходные данные и файл ансамбля")

    vendor = load_vendor(data_dir / "vendor_scores.csv") if use_vendor else {}
    replay = Replay(vendor)
    history = ExtendedHistory()
    train_records, train_features = read_features(data_dir / "train.csv", replay, history)
    test_records, test_features = read_features(data_dir / "test.csv", replay, history)
    output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        predict_candidate(output, WEAK_VENDOR if use_vendor else WEAK_HISTORY, canonical_decisions(train_records),
                          train_features, test_records, test_features, data_dir / "complaints.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "participants")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--without-vendor", action="store_true", help="Обучить и запустить модель на собственных признаках")
    args = parser.parse_args()
    name = "submission_without_vendor.csv" if args.without_vendor else "submission_candidate.csv"
    generate_weak_submission(args.data_dir, args.output or PROJECT / "outputs" / name,
                             use_vendor=not args.without_vendor)


if __name__ == "__main__":
    main()
