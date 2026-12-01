import csv
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from blacklotus.baseline import Replay, canonical_decisions, utc_iso
from blacklotus.checkpoint2_analysis import history_features
from blacklotus.compare_models import collect_model_data
from blacklotus.optimize_blacklotus import ExtendedHistory, WEAK_HISTORY, WEAK_VENDOR, known_training_feedback, read_features


def operation(record, event_time, received_time, amount, device):
    return {
        "record_id": record,
        "transaction_id": record,
        "timestamp": f"2026-09-01T10:{event_time}Z",
        "ingestion_time": f"2026-09-01T10:{received_time}Z",
        "amount": str(amount),
        "currency": "RUB",
        "sender_id": "U_000001",
        "receiver_id": "U_000002",
        "sender_balance_before": "100000",
        "device_id_sender": device,
        "ip_address_sender": "192.0.2.1",
        "geolocation": "Москва",
        "channel": "mobile",
        "transaction_type": "transfer",
        "merchant_category": "",
        "sender_account_age_days": "100",
        "receiver_account_age_days": "200",
        "receiver_last_activity_days": "1",
    }


class CheckpointHistoryTest(unittest.TestCase):
    def test_features_use_only_received_earlier_events(self):
        original = [
            operation("r1", "00:00", "00:00", 100, "dev-a"),
            operation("r2", "01:00", "01:00", 200, "dev-a"),
            operation("r3", "02:00", "02:00", 300, "dev-a"),
            operation("r4", "05:00", "05:00", 10000, "dev-b"),
            operation("r5", "03:00", "06:00", 600, "dev-b"),
        ]
        late = operation("r6", "02:30", "07:00", 10000, "dev-b")
        duplicate = {**original[4], "record_id": "r7", "ingestion_time": "2026-09-01T10:08:00Z"}
        next_event = operation("r8", "06:00", "09:00", 900, "dev-b")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"

            def calculate(rows):
                with path.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
                records, matrices = collect_model_data(path, Replay({}))
                return matrices, history_features(path, canonical_decisions(records))

            first, signals = calculate(original)
            extended, new_signals = calculate(original + [late, duplicate, next_event])

        np.testing.assert_equal(signals[-1], [3, 0])
        np.testing.assert_equal(new_signals[:len(original)], signals)
        self.assertEqual(len(new_signals), len(original) + 2)
        np.testing.assert_equal(new_signals[-1], [2, 1])
        for model in first:
            np.testing.assert_equal(extended[model][:len(original)], first[model])

    def test_candidate_ignores_vendor_reply_arriving_after_the_decision(self):
        row = {**operation("r1", "00:00", "01:00", 600, "dev-a"), "channel": "pos"}
        known = (utc_iso("2026-09-01T10:00:30Z"), 0.2, "v2.4")
        late = (utc_iso("2026-09-01T10:02:00Z"), 0.9, "v3.0")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow(row)
            _, reference = read_features(path, Replay({"r1": [known]}), ExtendedHistory())
            _, with_late = read_features(path, Replay({"r1": [known, late]}), ExtendedHistory())
            _, late_only = read_features(path, Replay({"r1": [late]}), ExtendedHistory())

        np.testing.assert_equal(with_late[WEAK_VENDOR], reference[WEAK_VENDOR])
        np.testing.assert_equal(late_only[WEAK_HISTORY], reference[WEAK_HISTORY])
        self.assertEqual(reference[WEAK_VENDOR][0, -1], 0.2)
        self.assertTrue(np.isnan(late_only[WEAK_VENDOR][0, -1]))

    def test_training_feedback_requires_a_mature_operation_and_a_timely_complaint(self):
        replay = Replay({})
        audit = Counter()
        decisions = []
        for i, day in enumerate((1, 2, 6, 7), start=1):
            instant = f"2026-09-{day:02d}T10:00:00Z"
            row = {**operation(f"r{i}", "00:00", "00:00", 600, "dev-a"),
                   "timestamp": instant, "ingestion_time": instant}
            decisions.append(replay.process(row, audit).decision)

        with TemporaryDirectory() as directory:
            complaints = Path(directory) / "complaints.csv"
            complaints.write_text(
                "transaction_id,created_at_msk,client_id,operation_date\n"
                "r1,2026-09-02 14:00,U_000001,01.09.2026\n"
                "r2,2026-09-06 14:00,U_000001,02.09.2026\n"
                "r3,2026-09-06 16:00,U_000001,06.09.2026\n",
                encoding="utf-8",
            )
            eligible, labels = known_training_feedback(decisions, complaints, fit_end=3)

        self.assertEqual(eligible, 2)
        np.testing.assert_equal(labels, [True, False])


class ComplaintMatchingTest(unittest.TestCase):
    def test_single_match_still_checks_date_and_timezone(self):
        from blacklotus.baseline import link_complaint_rows

        decision = Replay({}).process(operation("x", "00", "01", 100, "device"), Counter()).decision
        valid = {"transaction_id": "x", "client_id": "U_000001", "operation_date": "01.09.2026",
                 "created_at_msk": "2026-09-02T10:00:00+00:00"}
        wrong_date = dict(valid, operation_date="15.08.2026")
        early = utc_iso("2026-09-02T08:00:00Z")
        late = utc_iso("2026-09-02T12:00:00Z")
        self.assertEqual(link_complaint_rows([wrong_date], [decision], late)[0], set())
        self.assertEqual(link_complaint_rows([valid], [decision], early)[0], set())
        self.assertEqual(link_complaint_rows([valid], [decision], late)[0], {"x"})


if __name__ == "__main__":
    unittest.main()
