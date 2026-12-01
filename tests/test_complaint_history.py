import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from blacklotus.baseline import match_complaint_rows
from blacklotus.complaint_history import STRONG, receiver_history


def decision(record_id, instant, *, client="u_000001"):
    return SimpleNamespace(operation=SimpleNamespace(
        record_id=record_id, transaction_id="abc", sender=client, receiver="u_000003",
        event_at=instant, received_at=instant,
    ))


class ComplaintHistoryTest(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 9, 5, 10, tzinfo=timezone.utc)

    def test_strict_match_rejects_wrong_client_date_and_ambiguity(self):
        records = [decision("a", self.now - timedelta(days=1))]
        row = dict(transaction_id=" ABC ", client_id="U_000001",
                   created_at_msk="2026-09-05T13:00:00+03:00", operation_date="04.09.2026",
                   complaint_type="Не совершал операцию")
        matched, _ = match_complaint_rows([row], records, self.now, strict=True)
        self.assertEqual(matched[0][0].record_id, "a")
        self.assertIn(matched[0][3], STRONG)
        for field, bad in (("client_id", "U_000002"), ("operation_date", "03.09.2026")):
            matched, _ = match_complaint_rows([{**row, field: bad}], records, self.now, strict=True)
            self.assertEqual(matched, [])
        records.append(decision("b", self.now - timedelta(days=1, hours=1)))
        matched, audit = match_complaint_rows([row], records, self.now, strict=True)
        self.assertEqual(matched, [])
        self.assertEqual(audit["ambiguous_complaints"], 1)

    def test_history_uses_distinct_clients_and_only_earlier_reports(self):
        op = decision("old", self.now - timedelta(days=10)).operation
        reports = [
            (op, self.now - timedelta(days=8), "old", "не совершал операцию"),
            (op, self.now - timedelta(days=7), "one", "перевёл под давлением"),
            (op, self.now - timedelta(days=1), "one", "двойное списание"),
            (op, self.now - timedelta(seconds=1), "two", "не помню операцию"),
            (op, self.now, "three", "не совершал операцию"),
            (op, self.now + timedelta(seconds=1), "four", "не совершал операцию"),
        ]
        np.testing.assert_array_equal(receiver_history([decision("new", self.now)], reports), [[2, 1]])
