import math
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from blacklotus.contextual_velocity import contextual_percentiles


def decision(timestamp, sender="a", channel="web"):
    return SimpleNamespace(operation=SimpleNamespace(
        received_at=timestamp, sender=sender, channel=channel,
    ))


class ContextualVelocityTest(unittest.TestCase):
    def setUp(self):
        self.monday = datetime(2026, 10, 5, 9, tzinfo=timezone.utc)

    def test_only_completed_days_and_comparable_channels_are_used(self):
        next_day = self.monday + timedelta(days=1)
        decisions = [
            decision(self.monday),
            decision(next_day, "b"),
            decision(next_day, "b"),
            decision(next_day, "b", "api"),
        ]
        scores = contextual_percentiles(decisions, [1, 2, 2, 2])
        self.assertTrue(math.isnan(scores[0]))
        self.assertAlmostEqual(scores[1], 2 / 3)
        self.assertEqual(scores[1], scores[2])
        self.assertTrue(math.isnan(scores[3]))

    def test_old_days_expire_after_window(self):
        decisions = [decision(self.monday), decision(self.monday + timedelta(days=28)),
                     decision(self.monday + timedelta(days=57))]
        scores = contextual_percentiles(decisions, [0, 1, 1])
        self.assertGreater(scores[1], 0.5)
        self.assertTrue(math.isnan(scores[2]))


if __name__ == "__main__":
    unittest.main()
