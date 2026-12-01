import math
import unittest
from datetime import datetime, timedelta, timezone

from blacklotus.velocity import SenderVelocity


class SenderVelocityTest(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)

    def history(self, sender="a"):
        feature = SenderVelocity()
        for days in (3, 2, 1):
            feature.observe(sender, self.now - timedelta(days=days))
        return feature

    def test_baseline_excludes_recent_activity(self):
        idle = self.history()
        burst = self.history()
        expected = 4 * timedelta(minutes=5) / timedelta(days=4, minutes=-5)
        self.assertAlmostEqual(idle.observe("a", self.now), -math.sqrt(2 * expected))
        for minutes in (3, 2, 1):
            burst.observe("a", self.now - timedelta(minutes=minutes))
        deviance = 2 * (3 * math.log(3 / expected) - 3 + expected)
        self.assertAlmostEqual(burst.observe("a", self.now), math.sqrt(deviance))

    def test_observed_future_events_excluded_for_late_or_tied_record(self):
        feature = self.history()
        control = self.history()
        feature.observe("a", self.now)
        feature.observe("a", self.now + timedelta(minutes=1))
        self.assertEqual(feature.observe("a", self.now), control.observe("a", self.now))

    def test_sparse_and_unknown_history_is_missing(self):
        feature = SenderVelocity()
        self.assertTrue(math.isnan(feature.observe("", self.now)))
        self.assertTrue(math.isnan(feature.observe("a", self.now)))
        self.assertTrue(math.isnan(feature.observe("b", self.now)))


if __name__ == "__main__":
    unittest.main()


class SparseVelocityTest(unittest.TestCase):
    def test_first_operation_uses_prior_without_looking_ahead(self):
        now = datetime(2026, 10, 1, 12, tzinfo=timezone.utc)
        model = SenderVelocity(min_older_events=0)
        prior_mean = timedelta(minutes=5) / timedelta(days=1)
        self.assertAlmostEqual(model.observe("a", now), -math.sqrt(2 * prior_mean))
        burst = model.observe("a", now + timedelta(minutes=1))
        self.assertGreater(burst, 0)
        self.assertTrue(math.isnan(model.observe("", now)))

    def test_default_output_preserves_original_formula(self):
        now = datetime(2026, 10, 1, 12, tzinfo=timezone.utc)
        old = SenderVelocity()
        sparse = SenderVelocity(min_older_events=0)
        for days in (3, 2, 1):
            old.observe("a", now - timedelta(days=days))
            sparse.observe("a", now - timedelta(days=days))
        self.assertEqual(old.observe("a", now), sparse.observe("a", now))
