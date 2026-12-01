"""Train the candidate on past complaints and export its predictions."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import Replay, canonical_decisions, load_vendor
from .optimize_blacklotus import ExtendedHistory, WEAK_HISTORY, WEAK_VENDOR, predict_candidate, read_features
from .paths import DATA_DIR, OUTPUTS_DIR, PROJECT_ROOT
from .velocity import SenderVelocity


INPUTS = ("train.csv", "test.csv", "complaints.csv", "vendor_scores.csv")


def protect_output(output, protected):
    protected = {*protected, PROJECT_ROOT / "submission.csv", *(DATA_DIR / name for name in INPUTS)}
    if output.resolve() in {path.resolve() for path in protected}:
        raise ValueError("Сохраните кандидат в отдельный CSV, чтобы сохранить исходные данные и файл ансамбля")


def predict_splits(output, records, matrices, complaints, *, use_vendor, with_poisson):
    train = canonical_decisions(records["train"])
    test_records = records["test"]
    model = WEAK_VENDOR if use_vendor else WEAK_HISTORY
    inputs = {split: {model: matrices[split][model]} for split in ("train", "test")}
    if with_poisson:
        history = SenderVelocity()
        # Continue the same history across the split. Duplicates inherit their original vector.
        for split, decisions in (("train", train), ("test", canonical_decisions(test_records))):
            velocity = [history.observe(d.operation.sender, d.operation.event_at) for d in decisions]
            inputs[split][model] = np.column_stack((inputs[split][model], velocity))
        print("Бустинг с пуассоновским признаком всплеска активности")
    with threadpool_limits(limits=1):
        predict_candidate(output, model, train, inputs["train"], test_records, inputs["test"], complaints)


def generate_weak_submission(data_dir, output, *, use_vendor=True, with_poisson=False):
    protect_output(output, [data_dir.parent / "submission.csv", *(data_dir / name for name in INPUTS)])
    vendor = load_vendor(data_dir / "vendor_scores.csv") if use_vendor else {}
    replay = Replay(vendor)
    history = ExtendedHistory()
    records, matrices = {}, {}
    for split in ("train", "test"):
        records[split], matrices[split] = read_features(data_dir / f"{split}.csv", replay, history)
    predict_splits(output, records, matrices, data_dir / "complaints.csv",
                   use_vendor=use_vendor, with_poisson=with_poisson)


def generate_prepared_submission(etl_dir, output, *, use_vendor=True, with_poisson=False):
    from .etl_blacklotus import read_prepared

    protect_output(output, [etl_dir / "manifest.json", *etl_dir.glob("*.parquet")])
    records, matrices, complaints = read_prepared(etl_dir)
    predict_splits(output, records, matrices, complaints, use_vendor=use_vendor, with_poisson=with_poisson)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data-dir", type=Path)
    inputs.add_argument("--etl-dir", type=Path, help="Прочитать проверенный снимок Parquet")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--without-vendor", action="store_true", help="Обучить и запустить модель на собственных признаках")
    parser.add_argument("--with-poisson", action="store_true", help="Добавить пуассоновский признак всплеска активности")
    args = parser.parse_args()
    options = dict(use_vendor=not args.without_vendor, with_poisson=args.with_poisson)
    if args.with_poisson and args.output is None:
        variant = "poisson-without-vendor" if args.without_vendor else "poisson"
        args.output = OUTPUTS_DIR / variant / "submission.csv"
    if args.etl_dir:
        name = "submission_etl_without_vendor.csv" if args.without_vendor else "submission_etl.csv"
        generate_prepared_submission(args.etl_dir, args.output or OUTPUTS_DIR / name, **options)
    else:
        name = "submission_without_vendor.csv" if args.without_vendor else "submission_candidate.csv"
        generate_weak_submission(args.data_dir or DATA_DIR, args.output or OUTPUTS_DIR / name, **options)


if __name__ == "__main__":
    main()
