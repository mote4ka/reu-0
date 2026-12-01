import csv
import unittest
from decimal import Decimal
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.test_checkpoint2_analysis import operation


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@unittest.skipUnless(find_spec("duckdb"), "Install requirements/etl.txt to test the Parquet snapshot")
class SnapshotTest(unittest.TestCase):
    def test_round_trip_preserves_duplicates_and_only_available_vendor_inputs(self):
        import duckdb

        from blacklotus.etl_blacklotus import build_snapshot, read_prepared
        from blacklotus.optimize_blacklotus import WEAK_VENDOR

        original = {**operation("p0-1", "00:00", "01:00", "1 000,12 руб", "dev-a"),
                    "kafka_partition": 0, "kafka_offset": 1, "transaction_id": "op1", "channel": "pos",
                    "currency": "643", "device_os": "iPhone OS 18", "previous_fraud_for_sender": "нет"}
        duplicate = {**original, "record_id": "p0-2", "kafka_offset": 2, "amount": "2000",
                     "timestamp": "битое", "ingestion_time": "2026-09-01T10:02:00Z"}
        later = {**original, "record_id": "p0-3", "kafka_offset": 3, "transaction_id": "op2",
                 "geolocation": "Моск", "ingestion_time": "2026-09-01T10:03:00Z"}
        vendor = {"transaction_id": "op1", "vendor_score": "0.2", "model_version": "early",
                  "scored_at": "2026-09-01T10:00:30Z"}
        late_vendor = {**vendor, "vendor_score": "0.9", "model_version": "late", "scored_at": "2026-09-01T10:02:00Z"}
        complaint = {"complaint_id": "c1", "transaction_id": "op1", "client_id": "U_000001",
                     "created_at_msk": "2026-09-02T11:00:00+00:00", "operation_date": "01.09.2026",
                     "amount_claimed": "1 000,12", "complaint_type": "не совершал операцию"}

        with TemporaryDirectory() as temporary:
            data = Path(temporary)
            write_rows(data / "train.csv", [original, duplicate])
            write_rows(data / "test.csv", [later])
            write_rows(data / "vendor_scores.csv", [vendor, late_vendor])
            write_rows(data / "complaints.csv", [complaint])
            snapshot = data / "snapshot"
            manifest = build_snapshot(data, snapshot)
            self.assertEqual(manifest, build_snapshot(data, snapshot))
            self.assertEqual(manifest["rows"], {"operations": 3, "features": 2, "vendor_scores": 2, "complaints": 1})

            with duckdb.connect() as con:
                result = con.execute("""
                    SELECT canonical_record_id, amount_rub, event_time_status, duplicate_amount_disagrees,
                           duplicate_time_disagrees, city, city_status, device_os, previous_fraud
                    FROM read_parquet(?) ORDER BY kafka_offset
                """, [str(snapshot / "operations.parquet")]).fetchall()
            self.assertEqual(result, [
                ("p0-1", Decimal("1000.12"), "parsed", False, False, "москва", "canonical", "ios 18", False),
                ("p0-1", Decimal("2000"), "unparsed", True, True, "москва", "canonical", "ios 18", False),
                ("p0-3", Decimal("1000.12"), "parsed", False, False, None, "unknown", "ios 18", False),
            ])

            records, matrices, complaints = read_prepared(snapshot)
            self.assertIs(records["train"][0].decision, records["train"][1].decision)
            self.assertEqual(records["train"][0].decision.features.vendor_version, "early")
            self.assertEqual(matrices["train"][WEAK_VENDOR][0, -1], 0.2)
            self.assertEqual(complaints[0]["created_at_msk"], "2026-09-02 14:00:00+03:00")

            with (snapshot / "complaints.parquet").open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "изменились"):
                read_prepared(snapshot)
