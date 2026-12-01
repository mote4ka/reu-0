"""Train the candidate on past complaints and export its predictions."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import Replay, canonical_decisions, load_vendor
from .behavior_features import BehaviorHistory, SPEND_INBOUND_FEATURES
from .optimize_blacklotus import ExtendedHistory, WEAK_HISTORY, WEAK_VENDOR, predict_candidate, read_features
from .paths import DATA_DIR, OUTPUTS_DIR, PROJECT_ROOT
from .velocity import SenderVelocity


INPUTS = ("train.csv", "test.csv", "complaints.csv", "vendor_scores.csv")
SPLITS = ("train", "test")


def protect_output(output, protected):
    protected = {*protected, PROJECT_ROOT / "submission.csv", *(DATA_DIR / name for name in INPUTS)}
    if output.resolve() in {path.resolve() for path in protected}:
        raise ValueError("Укажите отдельный выходной CSV, чтобы сохранить исходные данные и эталонную выгрузку")


def raw_categories(records):
    values = []
    for decision in canonical_decisions(records):
        _, _, _, operation_type, _, _, merchant = decision.operation.identity_fields
        values.append((merchant, operation_type))
    return np.asarray(values, dtype=str).reshape(-1, 2)


def prepared_categories(etl_dir, records):
    import duckdb

    matrices = []
    with duckdb.connect() as con:
        for split in SPLITS:
            rows = con.execute("""
                SELECT record_id, coalesce(merchant_category, ''), coalesce(transaction_type, '')
                FROM read_parquet(?) WHERE split = ? AND NOT duplicate ORDER BY source_row
            """, [str(etl_dir / "operations.parquet"), split]).fetchall()
            expected = [d.operation.record_id for d in canonical_decisions(records[split])]
            if [row[0] for row in rows] != expected:
                raise ValueError(f"Категории в {split} не совпадают с порядком канонических операций")
            matrices.append(np.asarray([row[1:] for row in rows], dtype=str).reshape(-1, 2))
    return tuple(matrices)


def input_matrix(decisions, base, velocity, behavior):
    operations = [d.operation for d in decisions]
    columns = [base]
    if velocity is not None:
        columns.append([velocity.observe(op.sender, op.event_at) for op in operations])
    if behavior is not None:
        signals = [behavior.spending(op) + behavior.recipient_activity(op) for op in operations]
        columns.append(np.asarray(signals, dtype=float).reshape(len(operations), len(SPEND_INBOUND_FEATURES)))
    return np.column_stack(columns)


def predict_splits(output, records, matrices, complaints, *,
                   use_vendor, with_poisson, with_spend_inbound=False, categories=None):
    train = canonical_decisions(records["train"])
    test_records = records["test"]
    model = WEAK_VENDOR if use_vendor else WEAK_HISTORY
    inputs = {split: {model: matrices[split][model]} for split in SPLITS}
    if with_poisson or with_spend_inbound:
        velocity = SenderVelocity() if with_poisson else None
        behavior = BehaviorHistory() if with_spend_inbound else None
        # Continue the same history across the split. Duplicates inherit their original vector.
        for split, decisions in (("train", train), ("test", canonical_decisions(test_records))):
            inputs[split][model] = input_matrix(decisions, inputs[split][model], velocity, behavior)
    if with_poisson:
        print("Бустинг с пуассоновским признаком всплеска активности")
    if with_spend_inbound:
        print("Добавлены суммы списаний за 5 и 60 минут и всплеск входящих платежей")
    if categories is not None:
        print("Добавлены категория продавца и тип операции")
    with threadpool_limits(limits=1):
        predict_candidate(output, model, train, inputs["train"], test_records, inputs["test"], complaints,
                          categories=categories)


def generate_weak_submission(data_dir, output, *, use_vendor=True, with_poisson=False,
                             with_spend_inbound=False, with_categories=False):
    protect_output(output, [data_dir.parent / "submission.csv", *(data_dir / name for name in INPUTS)])
    vendor = load_vendor(data_dir / "vendor_scores.csv") if use_vendor else {}
    replay = Replay(vendor)
    history = ExtendedHistory()
    records, matrices = {}, {}
    for split in SPLITS:
        records[split], matrices[split] = read_features(data_dir / f"{split}.csv", replay, history)
    categories = tuple(raw_categories(records[split]) for split in SPLITS) if with_categories else None
    predict_splits(output, records, matrices, data_dir / "complaints.csv",
                   use_vendor=use_vendor, with_poisson=with_poisson,
                   with_spend_inbound=with_spend_inbound, categories=categories)


def generate_prepared_submission(etl_dir, output, *, use_vendor=True, with_poisson=False,
                                 with_spend_inbound=False, with_categories=False):
    from .etl_blacklotus import read_prepared

    protect_output(output, [etl_dir / "manifest.json", *etl_dir.glob("*.parquet")])
    records, matrices, complaints = read_prepared(etl_dir)
    categories = prepared_categories(etl_dir, records) if with_categories else None
    predict_splits(output, records, matrices, complaints, use_vendor=use_vendor, with_poisson=with_poisson,
                   with_spend_inbound=with_spend_inbound, categories=categories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data-dir", type=Path)
    inputs.add_argument("--etl-dir", type=Path, help="Прочитать проверенный снимок Parquet")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--without-vendor", action="store_true", help="Обучить и запустить модель на собственных признаках")
    parser.add_argument("--with-poisson", action="store_true", help="Добавить пуассоновский признак всплеска активности")
    parser.add_argument("--with-spend-inbound", action="store_true",
                        help="Добавить суммы списаний за 5 и 60 минут и всплеск входящих")
    parser.add_argument("--with-categories", action="store_true", help="Добавить категорию продавца и тип операции")
    args = parser.parse_args()
    options = dict(use_vendor=not args.without_vendor, with_poisson=args.with_poisson,
                   with_spend_inbound=args.with_spend_inbound, with_categories=args.with_categories)
    if args.output is None and (args.with_poisson or args.with_spend_inbound or args.with_categories):
        parts = ["poisson" if args.with_poisson else "boosting"]
        if args.with_spend_inbound:
            parts.append("spend-inbound")
        if args.with_categories:
            parts.append("categories")
        if args.without_vendor:
            parts.append("without-vendor")
        args.output = OUTPUTS_DIR / "-".join(parts) / "submission.csv"
    if args.etl_dir:
        name = "submission_etl_without_vendor.csv" if args.without_vendor else "submission_etl.csv"
        generate_prepared_submission(args.etl_dir, args.output or OUTPUTS_DIR / name, **options)
    else:
        name = "submission_without_vendor.csv" if args.without_vendor else "submission_candidate.csv"
        generate_weak_submission(args.data_dir or DATA_DIR, args.output or OUTPUTS_DIR / name, **options)


if __name__ == "__main__":
    main()
