import math
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from blacklotus.baseline import ScoredRecord
from blacklotus.behavior_features import BehaviorHistory
from blacklotus.optimize_blacklotus import WEAK_VENDOR
from blacklotus.weak_label_submission import predict_splits


NOW = datetime(2026, 10, 1, tzinfo=timezone.utc)


def payment(minutes=0, *, sender="u_000001", amount=10, record_id=""):
    return SimpleNamespace(
        event_at=NOW + timedelta(minutes=minutes), sender=sender, receiver="u_000002",
        amount_rub=amount, balance_share=amount / 100, record_id=record_id,
    )


class BehaviorHistoryTest(unittest.TestCase):
    def test_spending_ignores_seen_later_events_and_uses_both_windows(self):
        history = BehaviorHistory()
        for event in (payment(-65), payment(-30, amount=20), payment(-2, amount=30), payment(2, amount=50)):
            history.spending(event)
        history.spending(payment(-1, sender="u_000003", amount=70))
        short, long = history.spending(payment())
        self.assertAlmostEqual(short, 0.4)
        self.assertAlmostEqual(long, 0.6)

    def test_incoming_counts_distinct_senders_in_known_history(self):
        history = BehaviorHistory()
        for minute in (-180, -150, -120, -20, -10):
            history.recipient_activity(payment(minute))
        history.recipient_activity(payment(1, sender="u_000004"))
        expected, burst = history.recipient_activity(payment())
        self.assertAlmostEqual(expected, 3 / 26)
        self.assertAlmostEqual(burst, math.log1p(1 / expected))

    def test_candidate_carries_history_across_the_split_without_counting_a_duplicate(self):
        first = payment(-2, amount=30, record_id="train")
        latest = payment(record_id="test")
        original, current = SimpleNamespace(operation=first), SimpleNamespace(operation=latest)
        records = {
            "train": [ScoredRecord("train", first.event_at, original)],
            "test": [ScoredRecord("duplicate", NOW - timedelta(minutes=1), original),
                     ScoredRecord("test", NOW, current)],
        }
        inputs = {split: {WEAK_VENDOR: np.zeros((1, 1))} for split in records}
        with patch("blacklotus.weak_label_submission.predict_candidate") as predict:
            predict_splits(Path("candidate.csv"), records, inputs, [], use_vendor=True, with_poisson=True,
                           with_spend_inbound=True)

        matrix = predict.call_args.args[5][WEAK_VENDOR]
        self.assertEqual(matrix.shape, (1, 6))
        np.testing.assert_allclose(matrix[0, 2:4], [0.4, 0.4])
