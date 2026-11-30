import csv
import math
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from baseline import Replay
from compare_models import FOREST_WITH_SENDER_AMOUNT, collect_model_data, observe_sender_amount


class SenderAmountExperimentTest(unittest.TestCase):
    def test_window_excludes_old_and_simultaneous_events(self):
        now = datetime(2026, 10, 1, tzinfo=timezone.utc)
        history = [
            (now - timedelta(days=31), 10_000),
            (now - timedelta(days=30), 100),
            (now - timedelta(days=2), 200),
            (now - timedelta(days=1), 300),
            (now, 20_000),
        ]
        self.assertEqual(observe_sender_amount(history, SimpleNamespace(event_at=now, amount_rub=600)), 3)
        self.assertEqual(len(history), 6)

    def test_late_event_and_duplicate_across_replayed_records(self):
        base = datetime(2026, 10, 1, tzinfo=timezone.utc)

        def record(record_id, event_day, arrival_day, amount, transaction_id=None):
            return {
                "record_id": record_id,
                "transaction_id": transaction_id or f"tx-{record_id}",
                "timestamp": (base + timedelta(days=event_day)).isoformat(),
                "ingestion_time": (base + timedelta(days=arrival_day)).isoformat(),
                "amount": str(amount),
                "sender_id": "U_1",
                "receiver_id": "U_2",
                "geolocation": "Москва",
                "transaction_type": "перевод",
                "channel": "mobile_app",
                "currency": "RUB",
                "sender_balance_before": "5000",
                "device_id_sender": "device",
                "merchant_category": "",
                "sender_account_age_days": "",
                "receiver_account_age_days": "",
                "receiver_last_activity_days": "",
            }

        rows = [
            record("a", 1, 1, 100),
            record("b", 2, 2, 200),
            record("b-repeat", 2, 3, 900, transaction_id="tx-b"),
            record("c", 4, 4, 300),
            record("late", 3, 5, 600),
            record("d", 6, 6, 1000),
        ]
        with TemporaryDirectory() as directory:
            source = Path(directory) / "operations.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            records, matrices = collect_model_data(source, Replay({}), include_sender_amount=True)

        self.assertEqual(records[2].decision.operation.record_id, "b")
        ratios = matrices[FOREST_WITH_SENDER_AMOUNT][:, -1]
        self.assertEqual(len(ratios), 5)
        self.assertTrue(math.isnan(ratios[3]))
        self.assertEqual(ratios[4], 4)


if __name__ == "__main__":
    unittest.main()
