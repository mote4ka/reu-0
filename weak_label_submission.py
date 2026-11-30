"""Train the candidate on past complaints and export its predictions."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from baseline import Replay, canonical_decisions, load_vendor
from optimize_blacklotus import ExtendedHistory, WEAK_HISTORY, WEAK_VENDOR, predict_candidate, read_features


PROJECT = Path(__file__).resolve().parent
INPUTS = ("train.csv", "test.csv", "complaints.csv", "vendor_scores.csv")


def protect_output(output, protected):
    protected = {*protected, PROJECT / "submission.csv", *(PROJECT / "participants" / name for name in INPUTS)}
    if output.resolve() in {path.resolve() for path in protected}:
        raise ValueError("Сохраните кандидат в отдельный CSV, чтобы сохранить исходные данные и файл ансамбля")


def generate_weak_submission(data_dir, output, *, use_vendor=True):
    protect_output(output, [data_dir.parent / "submission.csv", *(data_dir / name for name in INPUTS)])
    vendor = load_vendor(data_dir / "vendor_scores.csv") if use_vendor else {}
    replay = Replay(vendor)
    history = ExtendedHistory()
    train_records, train_features = read_features(data_dir / "train.csv", replay, history)
    test_records, test_features = read_features(data_dir / "test.csv", replay, history)
    output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        predict_candidate(output, WEAK_VENDOR if use_vendor else WEAK_HISTORY, canonical_decisions(train_records),
                          train_features, test_records, test_features, data_dir / "complaints.csv")


def generate_prepared_submission(etl_dir, output, *, use_vendor=True):
    from etl_blacklotus import read_prepared

    protect_output(output, [etl_dir / "manifest.json", *etl_dir.glob("*.parquet")])
    records, matrices, complaints = read_prepared(etl_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        predict_candidate(output, WEAK_VENDOR if use_vendor else WEAK_HISTORY, canonical_decisions(records["train"]),
                          matrices["train"], records["test"], matrices["test"], complaints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data-dir", type=Path)
    inputs.add_argument("--etl-dir", type=Path, help="Прочитать проверенный снимок Parquet")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--without-vendor", action="store_true", help="Обучить и запустить модель на собственных признаках")
    args = parser.parse_args()
    if args.etl_dir:
        name = "submission_etl_without_vendor.csv" if args.without_vendor else "submission_etl.csv"
        generate_prepared_submission(args.etl_dir, args.output or PROJECT / "outputs" / name,
                                     use_vendor=not args.without_vendor)
    else:
        name = "submission_without_vendor.csv" if args.without_vendor else "submission_candidate.csv"
        generate_weak_submission(args.data_dir or PROJECT / "participants", args.output or PROJECT / "outputs" / name,
                                 use_vendor=not args.without_vendor)


if __name__ == "__main__":
    main()
