"""Train the candidate on past complaints and export its predictions."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import Replay, canonical_decisions, load_vendor
from .optimize_blacklotus import ExtendedHistory, WEAK_HISTORY, WEAK_VENDOR, predict_candidate, read_features
from .paths import DATA_DIR, OUTPUTS_DIR, PROJECT_ROOT


INPUTS = ("train.csv", "test.csv", "complaints.csv", "vendor_scores.csv")


def protect_output(output, protected):
    protected = {*protected, PROJECT_ROOT / "submission.csv", *(DATA_DIR / name for name in INPUTS)}
    if output.resolve() in {path.resolve() for path in protected}:
        raise ValueError("Сохраните кандидат в отдельный CSV, чтобы сохранить исходные данные и файл ансамбля")


def generate_weak_submission(data_dir, output, *, use_vendor=True):
    protect_output(output, [data_dir.parent / "submission.csv", *(data_dir / name for name in INPUTS)])
    vendor = load_vendor(data_dir / "vendor_scores.csv") if use_vendor else {}
    replay = Replay(vendor)
    history = ExtendedHistory()
    train_records, train_features = read_features(data_dir / "train.csv", replay, history)
    test_records, test_features = read_features(data_dir / "test.csv", replay, history)
    with threadpool_limits(limits=1):
        predict_candidate(output, WEAK_VENDOR if use_vendor else WEAK_HISTORY, canonical_decisions(train_records),
                          train_features, test_records, test_features, data_dir / "complaints.csv")


def prepared_categories(etl_dir, records):
    import duckdb

    matrices = []
    with duckdb.connect() as con:
        for split in ("train", "test"):
            rows = con.execute("""
                SELECT record_id, coalesce(merchant_category, ''), coalesce(transaction_type, '')
                FROM read_parquet(?) WHERE split = ? AND NOT duplicate ORDER BY source_row
            """, [str(etl_dir / "operations.parquet"), split]).fetchall()
            expected = [decision.operation.record_id for decision in canonical_decisions(records[split])]
            if [row[0] for row in rows] != expected:
                raise ValueError(f"Категории в {split} не совпадают с порядком канонических операций")
            matrices.append(np.asarray([row[1:] for row in rows], dtype=str).reshape(-1, 2))
    return tuple(matrices)


def generate_prepared_submission(etl_dir, output, *, use_vendor=True, with_categories=False):
    from .etl_blacklotus import read_prepared

    protected = [etl_dir / "manifest.json", *etl_dir.glob("*.parquet")]
    if with_categories:
        protected.extend(OUTPUTS_DIR / name for name in ("submission_candidate.csv", "submission_etl.csv"))
    protect_output(output, protected)
    records, matrices, complaints = read_prepared(etl_dir)
    categories = prepared_categories(etl_dir, records) if with_categories else None
    with threadpool_limits(limits=1):
        predict_candidate(output, WEAK_VENDOR if use_vendor else WEAK_HISTORY, canonical_decisions(records["train"]),
                          matrices["train"], records["test"], matrices["test"], complaints, categories=categories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data-dir", type=Path)
    inputs.add_argument("--etl-dir", type=Path, help="Прочитать проверенный снимок Parquet")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--without-vendor", action="store_true", help="Обучить и запустить модель на собственных признаках")
    parser.add_argument("--with-categories", action="store_true", help="Добавить категорию продавца и тип операции из Parquet")
    args = parser.parse_args()
    if args.with_categories and (not args.etl_dir or args.without_vendor):
        parser.error("--with-categories требует --etl-dir и текущий вариант бустинга с вендором")
    if args.etl_dir:
        if args.with_categories:
            name = "submission_category_candidate.csv"
        else:
            name = "submission_etl_without_vendor.csv" if args.without_vendor else "submission_etl.csv"
        generate_prepared_submission(args.etl_dir, args.output or OUTPUTS_DIR / name,
                                     use_vendor=not args.without_vendor, with_categories=args.with_categories)
    else:
        name = "submission_without_vendor.csv" if args.without_vendor else "submission_candidate.csv"
        generate_weak_submission(args.data_dir or DATA_DIR, args.output or OUTPUTS_DIR / name,
                                 use_vendor=not args.without_vendor)


if __name__ == "__main__":
    main()
