"""Extract the case CSVs, build typed Parquet tables, and validate a snapshot."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

from .baseline import (
    CARD_CHANNELS, CITY_ALIASES, MSK, RUB_RATES, RUBLE_SUFFIX, TYPES, Decision, Features, Operation, Replay,
    ScoredRecord, clean_operation, currency_code, parse_vendor_row, party_id, text_key,
)
from .isolation_forest import operation_features
from .optimize_blacklotus import MODEL_FEATURE_COLUMNS, WEAK_HISTORY, WEAK_VENDOR, ExtendedHistory, known_ip
from .paths import DATA_DIR, OUTPUTS_DIR, PROJECT_ROOT


SCHEMA_VERSION = 1
INPUT_FILES = ("train.csv", "test.csv", "vendor_scores.csv", "complaints.csv")
TRANSFORM_FILES = (
    "blacklotus/etl_blacklotus.py", "blacklotus/baseline.py", "blacklotus/isolation_forest.py",
    "blacklotus/optimize_blacklotus.py", "blacklotus/checkpoint2_analysis.py", "blacklotus/paths.py",
    "requirements.txt", "requirements/etl.txt",
)
CITY_CATALOG = frozenset(CITY_ALIASES.values())
MONEY = "DECIMAL(24,6)"
MONEY_LIMIT = Decimal("1e18")
MONEY_SCALE = Decimal("0.000001")
FLAG_VALUES = {
    **dict.fromkeys(("1", "1.0", "да", "true", "yes"), True),
    **dict.fromkeys(("0", "0.0", "нет", "false", "no"), False),
}

OPERATION_COLUMNS = {
    "record_id", "kafka_partition", "kafka_offset", "ingestion_time", "transaction_id", "timestamp",
    "sender_id", "receiver_id", "channel", "transaction_type", "merchant_category", "geolocation", "amount",
    "currency", "sender_balance_before", "device_id_sender", "ip_address_sender", "sender_account_age_days",
    "receiver_account_age_days", "receiver_last_activity_days", "device_os", "previous_fraud_for_sender",
}
VENDOR_COLUMNS = {"transaction_id", "vendor_score", "model_version", "scored_at"}
COMPLAINT_COLUMNS = {
    "complaint_id", "created_at_msk", "client_id", "transaction_id", "operation_date", "amount_claimed", "complaint_type",
}

SCHEMAS = {
    "operations": (
        ("split", "VARCHAR"), ("source_row", "BIGINT"), ("record_id", "VARCHAR"),
        ("kafka_partition", "INTEGER"), ("kafka_offset", "BIGINT"),
        ("canonical_record_id", "VARCHAR"), ("transaction_id", "VARCHAR"),
        ("received_at", "TIMESTAMPTZ"), ("event_at", "TIMESTAMPTZ"), ("event_time_status", "VARCHAR"),
        ("timestamp_raw", "VARCHAR"), ("sender_id", "VARCHAR"), ("receiver_id", "VARCHAR"),
        ("channel", "VARCHAR"), ("transaction_type", "VARCHAR"), ("city_raw", "VARCHAR"),
        ("city", "VARCHAR"), ("city_status", "VARCHAR"), ("amount_raw", "VARCHAR"),
        ("currency_raw", "VARCHAR"), ("currency", "VARCHAR"), ("amount", MONEY),
        ("amount_rub", MONEY), ("balance_before_raw", "VARCHAR"), ("balance_before", MONEY),
        ("device_id", "VARCHAR"), ("sender_ip", "VARCHAR"),
        ("device_os_raw", "VARCHAR"), ("device_os", "VARCHAR"), ("merchant_category", "VARCHAR"),
        ("previous_fraud_raw", "VARCHAR"), ("previous_fraud", "BOOLEAN"),
        ("duplicate", "BOOLEAN"), ("duplicate_amount_disagrees", "BOOLEAN"),
        ("duplicate_time_disagrees", "BOOLEAN"), ("transaction_id_collision", "BOOLEAN"),
    ),
    "features": (
        ("record_id", "VARCHAR"), ("rule_score", "INTEGER"),
        *((name, "DOUBLE") for name in MODEL_FEATURE_COLUMNS),
        ("vendor_score", "DOUBLE"), ("vendor_scored_at", "TIMESTAMPTZ"), ("vendor_version", "VARCHAR"),
    ),
    "vendor_scores": (
        ("source_row", "BIGINT"), ("transaction_id", "VARCHAR"), ("vendor_score", "DOUBLE"),
        ("vendor_score_raw", "VARCHAR"), ("model_version", "VARCHAR"), ("scored_at", "TIMESTAMPTZ"),
        ("scored_at_raw", "VARCHAR"), ("status", "VARCHAR"),
    ),
    "complaints": (
        ("source_row", "BIGINT"), ("complaint_id", "VARCHAR"), ("transaction_id", "VARCHAR"),
        ("client_id", "VARCHAR"), ("created_at", "TIMESTAMPTZ"), ("created_at_raw", "VARCHAR"),
        ("operation_date", "DATE"), ("operation_date_raw", "VARCHAR"), ("amount_claimed", MONEY),
        ("complaint_type", "VARCHAR"), ("status", "VARCHAR"),
    ),
}


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def snapshot_files(root, files):
    return {name: {"sha256": sha256(root / name), "bytes": (root / name).stat().st_size} for name in files}


def sql_path(path):
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def read_source(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        missing = required.difference(fields)
        if missing or len(fields) != len(set(fields)):
            raise ValueError(f"{path.name} · некорректный заголовок, отсутствуют поля {sorted(missing)}")
        for i, row in enumerate(reader, start=1):
            if None in row or None in row.values():
                raise ValueError(f"{path.name} · неправильное число полей в записи {i}")
            yield i, row


def bounded_money(value):
    if not value.is_finite() or value.copy_abs() >= MONEY_LIMIT:
        return None
    rounded = value.quantize(MONEY_SCALE, rounding=ROUND_HALF_EVEN)
    return rounded if rounded.copy_abs() < MONEY_LIMIT else None


def decimal_money(raw):
    token = "".join(RUBLE_SUFFIX.sub("", raw.strip()).split()).replace(",", ".")
    try:
        return bounded_money(Decimal(token))
    except InvalidOperation:
        return None


def write_vendor(path, writer):
    lookup = defaultdict(list)
    counts = Counter()
    for i, row in read_source(path, VENDOR_COLUMNS):
        key, score, scored_at, version, status = parse_vendor_row(row)
        if status == "ok":
            lookup[key].append((scored_at, score, version))
        counts[status] += 1
        writer.writerow((i, key or None, score, row["vendor_score"], version, scored_at, row["scored_at"], status))

    for replies in lookup.values():
        replies.sort()
    return lookup, dict(counts)


def write_complaints(path, writer):
    counts = Counter()
    for i, row in read_source(path, COMPLAINT_COLUMNS):
        key = text_key(row["transaction_id"])
        try:
            created_at = datetime.fromisoformat(row["created_at_msk"]).replace(tzinfo=MSK)
        except ValueError:
            created_at = None
        try:
            event_date = datetime.strptime(row["operation_date"], "%d.%m.%Y").date()
        except ValueError:
            event_date = None
        status = "ok"
        if created_at is None:
            status = "invalid_created_at"
        elif not key:
            status = "missing_key"
        elif event_date is None:
            status = "invalid_operation_date"
        counts[status] += 1
        writer.writerow((i, row["complaint_id"], key or None, party_id(row["client_id"]) or None,
                         created_at, row["created_at_msk"], event_date, row["operation_date"],
                         decimal_money(row["amount_claimed"]), row["complaint_type"], status))
    return dict(counts)


def write_operations(path, split, replay, history, writers):
    audit = Counter()
    for i, row in read_source(path, OPERATION_COLUMNS):
        try:
            partition, offset = int(row["kafka_partition"]), int(row["kafka_offset"])
            if partition < 0 or offset < 0 or row["record_id"] != f"p{partition}-{offset}":
                raise ValueError("record_id расходится с координатами Kafka")
            op = clean_operation(row, audit)
            collisions_before = audit["transaction_id_collisions"]
            record = replay.process_operation(op, audit)
        except ValueError as error:
            raise ValueError(f"{path.name} · запись {i} · {error}") from error
        decision = record.decision
        canonical = decision.operation
        duplicate = op.record_id != canonical.record_id
        amount_diff = duplicate and op.amount_rub != canonical.amount_rub
        time_diff = duplicate and op.event_at != canonical.event_at
        audit["records"] += 1
        audit["duplicate_amount_disagrees"] += amount_diff
        audit["duplicate_time_disagrees"] += time_diff

        city_key = text_key(row["geolocation"])
        city = op.city if op.city in CITY_CATALOG else None
        if city is None:
            city_status = "unknown" if city_key else "missing"
        else:
            city_status = "alias" if city != city_key else "canonical"
        audit[f"city_{city_status}"] += 1
        currency = currency_code(row["currency"], row["amount"])
        amount = decimal_money(row["amount"])
        amount_rub = bounded_money(amount * RUB_RATES[currency]) if amount is not None and currency else None
        os_raw = row["device_os"]
        os_name = " ".join(text_key(os_raw).split())
        if os_name == "iphone os" or os_name.startswith("iphone os "):
            os_name = "ios" + os_name.removeprefix("iphone os")
        prior_fraud_raw = row["previous_fraud_for_sender"]
        prior_fraud = FLAG_VALUES.get(text_key(prior_fraud_raw))
        audit["previous_fraud_unavailable"] += prior_fraud is None
        writers["operations"].writerow((
            split, i, op.record_id, partition, offset, canonical.record_id, op.transaction_id or None,
            op.received_at, op.event_at, op.event_time_status, row["timestamp"], op.sender or None,
            op.receiver or None, op.channel, TYPES.get(text_key(row["transaction_type"])),
            row["geolocation"], city, city_status, row["amount"], row["currency"], currency,
            amount, amount_rub, row["sender_balance_before"], decimal_money(row["sender_balance_before"]),
            text_key(row["device_id_sender"]) or None, known_ip(row["ip_address_sender"]) or None,
            os_raw, os_name or None, text_key(row["merchant_category"]) or None, prior_fraud_raw, prior_fraud,
            duplicate, amount_diff, time_diff, collisions_before != audit["transaction_id_collisions"],
        ))
        if not duplicate:
            forest = operation_features(row, replay, decision)
            signals = forest + history.observe(row, replay, decision)
            if len(signals) != len(MODEL_FEATURE_COLUMNS):
                raise ValueError("Количество значений признаков разошлось со схемой")
            f = decision.features
            writers["features"].writerow((op.record_id, decision.score, *signals,
                                          f.vendor_score, f.vendor_scored_at, f.vendor_version))
            audit["feature_rows"] += 1

    if not audit["records"]:
        raise ValueError(f"Нет операций в {path.name}")
    return dict(audit)


def extract(data_dir, staging):
    with ExitStack() as stack:
        writers = {}
        for name, schema in SCHEMAS.items():
            stream = stack.enter_context((staging / f"{name}.csv").open("w", encoding="utf-8", newline=""))
            writer = csv.writer(stream)
            writer.writerow([column for column, _ in schema])
            writers[name] = writer
        vendor, vendor_quality = write_vendor(data_dir / "vendor_scores.csv", writers["vendor_scores"])
        complaints_quality = write_complaints(data_dir / "complaints.csv", writers["complaints"])
        replay, history = Replay(vendor), ExtendedHistory()
        return {
            "vendor_scores": vendor_quality, "complaints": complaints_quality,
            **{split: write_operations(data_dir / f"{split}.csv", split, replay, history, writers)
               for split in ("train", "test")},
        }


def load_and_validate(staging, output, quality):
    with duckdb.connect() as connection:
        connection.execute("SET TimeZone = 'UTC'")
        for name, schema in SCHEMAS.items():
            columns = ", ".join(f"{column} {kind}" for column, kind in schema)
            connection.execute(f"CREATE TABLE {name} ({columns})")
            source = sql_path(staging / f"{name}.csv")
            connection.execute(f"COPY {name} FROM {source} (FORMAT CSV, HEADER TRUE)")
        rows = {name: connection.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in SCHEMAS}
        actual_splits = dict(connection.execute("SELECT split, count(*) FROM operations GROUP BY split").fetchall())
        expected_splits = {name: quality[name]["records"] for name in ("train", "test")}
        if actual_splits != expected_splits or rows["features"] != sum(quality[s]["feature_rows"] for s in expected_splits):
            raise ValueError("Число записей Parquet разошлось с исходными операциями")
        for name in ("vendor_scores", "complaints"):
            if rows[name] != sum(quality[name].values()):
                raise ValueError(f"Число записей в {name} разошлось с источником")
        if rows["operations"] != connection.execute("SELECT count(DISTINCT record_id) FROM operations").fetchone()[0]:
            raise ValueError("record_id должен быть уникален")
        if rows["features"] != connection.execute("SELECT count(DISTINCT record_id) FROM features").fetchone()[0]:
            raise ValueError("В таблице признаков есть повтор record_id")
        card_channels = ", ".join(f"'{name}'" for name in sorted(CARD_CHANNELS))
        checks = (
            ("Канонический record_id отсутствует или указывает в будущее", """
                SELECT count(*) FROM operations o LEFT JOIN operations c ON c.record_id = o.canonical_record_id
                WHERE c.record_id IS NULL OR c.duplicate OR c.received_at > o.received_at
                    OR o.event_at > o.received_at OR c.transaction_id IS DISTINCT FROM o.transaction_id
                    OR (c.split = 'test' AND o.split = 'train')
                    OR (c.split = o.split AND c.source_row > o.source_row)
            """),
            ("Признаки должны быть только у канонической операции", """
                SELECT count(*) FROM operations o FULL JOIN features f USING (record_id)
                WHERE o.record_id IS NULL OR (o.duplicate AND f.record_id IS NOT NULL)
                    OR (NOT o.duplicate AND f.record_id IS NULL)
            """),
            ("Скор вендора не соответствует доступному ответу по операции", f"""
                SELECT count(*) FROM features f JOIN operations o USING (record_id)
                WHERE (f.vendor_score IS NULL) != (f.vendor_scored_at IS NULL)
                    OR f.vendor_score IS NOT NULL AND (
                        o.channel NOT IN ({card_channels}) OR o.transaction_id_collision OR f.vendor_scored_at > o.received_at
                        OR NOT EXISTS (
                            SELECT 1 FROM vendor_scores v
                            WHERE v.status = 'ok' AND v.transaction_id = o.transaction_id
                                AND v.scored_at = f.vendor_scored_at AND v.vendor_score = f.vendor_score
                                AND v.model_version IS NOT DISTINCT FROM f.vendor_version
                        )
                    )
            """),
        )
        for message, query in checks:
            if connection.execute(query).fetchone()[0]:
                raise ValueError(message)
        for name in SCHEMAS:
            target = sql_path(output / f"{name}.parquet")
            connection.execute(f"COPY {name} TO {target} (FORMAT PARQUET, COMPRESSION ZSTD)")
            if connection.execute(f"SELECT count(*) FROM read_parquet({target})").fetchone()[0] != rows[name]:
                raise ValueError(f"Проверка чтения Parquet не прошла для {name}")
        return rows


def read_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != SCHEMA_VERSION or manifest["model_features"] != list(MODEL_FEATURE_COLUMNS):
        raise ValueError("Версия схемы Parquet не соответствует текущему коду")
    actual = snapshot_files(directory, (f"{name}.parquet" for name in SCHEMAS))
    if actual != manifest["outputs"]:
        raise ValueError("Файлы Parquet изменились после завершения ETL")
    return manifest


def build_snapshot(data_dir, output):
    sources = snapshot_files(data_dir, INPUT_FILES)
    transforms = snapshot_files(PROJECT_ROOT, TRANSFORM_FILES)
    if output.exists():
        manifest = read_manifest(output)
        if manifest["inputs"] == sources and manifest["transforms"] == transforms:
            return manifest
        raise ValueError("Папка уже содержит другой снимок. Укажите новый --output-dir")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".blacklotus-etl-", dir=output.parent) as temp:
        staging = Path(temp)
        ready = staging / "ready"
        ready.mkdir()
        quality = extract(data_dir, staging)
        rows = load_and_validate(staging, ready, quality)
        if snapshot_files(data_dir, INPUT_FILES) != sources or snapshot_files(PROJECT_ROOT, TRANSFORM_FILES) != transforms:
            raise ValueError("Входные данные или код изменились во время ETL. Повторите запуск")
        manifest = {
            "schema_version": SCHEMA_VERSION, "model_features": list(MODEL_FEATURE_COLUMNS),
            "duckdb_version": duckdb.__version__, "inputs": sources, "transforms": transforms,
            "rows": rows, "quality": quality,
            "outputs": snapshot_files(ready, (f"{name}.parquet" for name in SCHEMAS)),
        }
        (ready / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            ready.rename(output)
        except OSError:
            if not output.exists():
                raise
            winner = read_manifest(output)
            if winner["inputs"] != sources or winner["transforms"] != transforms:
                raise ValueError("Другой процесс уже записал снимок с иными входными данными") from None
            return winner
    return manifest


def read_prepared(directory):
    """Restore scoring inputs for the weak-label models in the original replay order."""
    read_manifest(directory)
    ops = sql_path(directory / "operations.parquet")
    features = sql_path(directory / "features.parquet")
    feedback = sql_path(directory / "complaints.parquet")
    model_columns = ", ".join(f"f.{field}" for field in MODEL_FEATURE_COLUMNS)
    records = {"train": [], "test": []}
    rows = {"train": [], "test": []}
    by_id = {}
    with duckdb.connect() as connection:
        connection.execute("SET TimeZone = 'UTC'")
        query = f"""
            SELECT o.split, o.record_id, o.canonical_record_id,
                   o.received_at AT TIME ZONE 'UTC', o.event_at AT TIME ZONE 'UTC',
                   o.transaction_id, o.sender_id, o.receiver_id, o.city, o.channel, o.event_time_status,
                   f.rule_score, f.city_switch_15m, f.sender_operations_15m, f.receiver_senders_60m,
                   f.balance_share, f.vendor_score, f.vendor_scored_at AT TIME ZONE 'UTC', f.vendor_version,
                   {model_columns}
            FROM read_parquet({ops}) o LEFT JOIN read_parquet({features}) f USING (record_id)
            ORDER BY CASE o.split WHEN 'train' THEN 0 ELSE 1 END, o.source_row
        """
        for row in connection.execute(query).fetchall():
            (split, record_id, canonical, received_at, event_at, tx, sender, receiver, city, channel, time_status,
             rule, city_switch, sender_15, sender_count, share, vendor, scored_at, version, *signals) = row
            received_at = received_at.replace(tzinfo=timezone.utc)
            if record_id == canonical:
                op = Operation(record_id, tx or "", received_at, event_at.replace(tzinfo=timezone.utc),
                               sender or "", receiver or "", city or "", channel or "", signals[0], share, (), time_status)
                model_features = Features(int(sender_15 or 0), int(sender_count or 0), share, bool(city_switch), vendor,
                                          scored_at.replace(tzinfo=timezone.utc) if scored_at else None, version)
                by_id[canonical] = Decision(op, model_features, rule)
                rows[split].append((*signals, vendor))
            records[split].append(ScoredRecord(record_id, received_at, by_id[canonical]))
        found = connection.execute(f"""
            SELECT transaction_id, client_id, created_at AT TIME ZONE 'UTC', operation_date, complaint_type
            FROM read_parquet({feedback}) WHERE status IN ('ok', 'invalid_operation_date') ORDER BY source_row
        """).fetchall()
    complaints = [{"transaction_id": tx, "client_id": sender or "",
                   "created_at_msk": created.replace(tzinfo=timezone.utc).astimezone(MSK).isoformat(sep=" "),
                   "operation_date": event_date.strftime("%d.%m.%Y") if event_date else "",
                   "complaint_type": kind or ""}
                  for tx, sender, created, event_date, kind in found]
    matrices = {}
    for split, values in rows.items():
        matrix = np.asarray(values, dtype=float).reshape(-1, len(MODEL_FEATURE_COLUMNS) + 1)
        matrix[~np.isfinite(matrix)] = np.nan
        matrices[split] = {WEAK_HISTORY: matrix[:, :-1], WEAK_VENDOR: matrix}
    return records, matrices, complaints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "etl")
    args = parser.parse_args()
    manifest = build_snapshot(args.data_dir, args.output_dir)
    print(f"Снимок {args.output_dir.resolve()}")
    for name, count in manifest["rows"].items():
        print(f"{name}.parquet · {count:,} строк")


if __name__ == "__main__":
    main()
