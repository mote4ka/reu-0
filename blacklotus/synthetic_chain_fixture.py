"""Extend an existing BlackLotus fixture with labelled two-hop transfer scenarios."""

import argparse
import csv
import json
import shutil
from collections import Counter
from datetime import timedelta
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from .baseline import clean_operation, number, read_rows
from .benchmark_spend_inbound import FIXTURE_FILES, sha256
from .relationship_features import is_transfer


CHAINS_PER_CLASS = 60


def build_payments(rows, seed):
    rng = Random(seed)
    audit = Counter()
    profiles = {}
    originals = []
    seen = set()
    first, last = None, None
    for row in rows:
        op = clean_operation(row, audit)
        first = first or op.received_at
        last = op.received_at
        originals.append((op.received_at, row))
        if op.transaction_id in seen:
            continue
        seen.add(op.transaction_id)
        balance = number(row["sender_balance_before"])
        if (is_transfer(op) and op.amount_rub is not None and balance is not None
                and 0 < op.amount_rub <= balance):
            profiles.setdefault(op.sender, []).append((row, op.amount_rub, balance))

    kinds = [False, True] * CHAINS_PER_CLASS
    rng.shuffle(kinds)
    customers = iter(rng.sample(sorted(profiles), 3 * len(kinds)))
    added = []
    for i, fraud in enumerate(kinds, 1):
        source, middle, receiver = next(customers), next(customers), next(customers)
        first_row, amount, balance = rng.choice(profiles[source])
        second_row, _, previous_balance = rng.choice(profiles[middle])
        delay = rng.randint(30, 360) if fraud else rng.randint(60, 1320)
        fraction = rng.uniform(0.8, 1.05) if fraud else rng.uniform(0.4, 1.5)
        onward = min(previous_balance + amount, amount * fraction)
        at = first + timedelta(seconds=rng.randrange(60, int((last - first).total_seconds()) - 1320))
        for leg, template, to, value, available, when, scenario, label in (
            (1, first_row, middle, amount, balance, at, "chain_funding", 0),
            (2, second_row, receiver, onward, previous_balance + amount, at + timedelta(seconds=delay),
             "fraud_chain" if fraud else "legit_chain", int(fraud)),
        ):
            key = f"chain-sim-{seed}-{i:04d}-{leg}"
            timestamp = when.isoformat(timespec="milliseconds")
            row = dict(template, record_id=key, transaction_id=key, receiver_id=to,
                       timestamp=timestamp, ingestion_time=timestamp, currency="RUB",
                       amount=f"{value:.2f}", sender_balance_before=f"{available:.2f}")
            originals.append((when, row))
            added.append(dict(record_id=key, is_fraud=str(label), scenario=scenario, canonical_record_id=key))
    return originals, added


def build_fixture(source, output, seed):
    rows = list(read_rows(source / "test.csv"))
    answers = {row["record_id"]: row for row in read_rows(source / "answers.csv")}
    if [row["record_id"] for row in rows] != list(answers):
        raise ValueError("Исходные операции и метки разошлись")
    payments, new_answers = build_payments(rows, seed)
    answers.update((row["record_id"], row) for row in new_answers)
    if len(answers) != len(payments):
        raise ValueError("ID сценария цепочки пересеклись с исходным потоком")
    payments.sort(key=lambda payment: payment[0])

    # Keep offsets monotone within each partition after interleaving the synthetic records.
    offsets = {}
    for row in rows:
        partition = row["kafka_partition"]
        offsets.setdefault(partition, int(row["kafka_offset"]))
    with (output / "test.csv").open("w", newline="", encoding="utf-8") as file, (
        output / "answers.csv"
    ).open("w", newline="", encoding="utf-8") as labelled:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        labels = csv.DictWriter(labelled, fieldnames=new_answers[0].keys(), lineterminator="\n")
        writer.writeheader()
        labels.writeheader()
        for _, row in payments:
            partition = row["kafka_partition"]
            writer.writerow(dict(row, kafka_offset=offsets[partition]))
            labels.writerow(answers[row["record_id"]])
            offsets[partition] += 1
    shutil.copyfile(source / "vendor_scores.csv", output / "vendor_scores.csv")
    metadata = dict(
        seed=seed, rows=len(payments), added_rows=len(new_answers), fraud_chains=CHAINS_PER_CLASS,
        legitimate_chains=CHAINS_PER_CLASS, sha256={name: sha256(output / name) for name in FIXTURE_FILES},
    )
    (output / "fixture.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Выберите свободный каталог. Уже существует {args.output_dir}")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".chain-fixture-", dir=args.output_dir.parent) as temp:
        staged = Path(temp) / "fixture"
        staged.mkdir()
        build_fixture(args.source, staged, args.seed)
        staged.rename(args.output_dir)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
