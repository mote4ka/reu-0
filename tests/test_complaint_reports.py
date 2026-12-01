import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from blacklotus.complaint_risk import fit_calibrator
from blacklotus.double_charge_audit import Payment, audit_pairs


START = datetime(2026, 9, 1, tzinfo=timezone.utc)


def payment(minutes, transaction_id, receiver="shop", currency="RUB"):
    op = SimpleNamespace(event_at=START + timedelta(minutes=minutes), transaction_id=transaction_id,
                         sender="sender", receiver=receiver, identity_fields=("", "", "", "payment"))
    return Payment(op, currency, 100.)


class ComplaintReportTests(unittest.TestCase):
    def test_first_leg_and_late_record_cannot_use_an_unseen_partner(self):
        online, either = audit_pairs([payment(30, "first"), payment(5, "late")])
        self.assertEqual(either["payee_1pct_24h_two_ids"], {0, 1})
        self.assertEqual(online["payee_1pct_24h_two_ids"], set())
        online, either = audit_pairs([payment(5, "first"), payment(30, "second")])
        self.assertEqual(either["exact_1h"], {0, 1})
        self.assertEqual(online["exact_1h"], {1})

    def test_tied_time_prior_arrival_and_transaction_id_collisions(self):
        for second_id, expected in (("t2", {1}), ("t1", set()), ("", set())):
            online, _ = audit_pairs([payment(0, "t1"), payment(0, second_id)])
            self.assertEqual(online["payee_1pct_24h_two_ids"], expected)

    def test_receiver_and_currency_controls(self):
        online, _ = audit_pairs([payment(0, "t1"), payment(30, "t2", receiver="other")])
        self.assertEqual(online["payee_1pct_24h"], set())
        self.assertEqual(online["sender_1pct_24h"], {1})
        online, _ = audit_pairs([payment(0, "t1"), payment(30, "t2", currency="USD")])
        self.assertEqual(online["sender_1pct_24h"], set())

    def test_changing_immature_outcomes_does_not_change_fit(self):
        previous = [SimpleNamespace(operation=SimpleNamespace(received_at=START + timedelta(days=i),
                                                              record_id=str(i))) for i in range(7)]
        scores = np.linspace(.05, .6, 7)
        cutoff = START + timedelta(days=7)
        early, labels = fit_calibrator(previous, scores, {"1", "3"}, cutoff)
        late, _ = fit_calibrator(previous, scores, {"1", "3", "4", "5", "6"}, cutoff)
        self.assertEqual(len(labels), 4)
        np.testing.assert_array_equal(early.coef_, late.coef_)
        np.testing.assert_array_equal(early.intercept_, late.intercept_)
