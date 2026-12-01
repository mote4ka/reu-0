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

    def test_hourly_score_uses_hourly_expectation_and_excludes_the_whole_hour_from_history(self):
        hour = timedelta(hours=1)
        velocity = SenderVelocity(hour)
        for days in (3, 2, 1):
            velocity.observe("a", self.now - timedelta(days=days))
        for minutes in (60, 35, 10, 0, -5):
            velocity.observe("a", self.now - timedelta(minutes=minutes))
        expected = 4 * hour / (timedelta(days=4) - hour)
        score, sparse = velocity.observe_scores("a", self.now)
        self.assertAlmostEqual(score, math.sqrt(2 * (3 * math.log(3 / expected) - 3 + expected)))
        self.assertTrue(math.isnan(sparse))

    def test_hourly_sparse_score_uses_events_outside_the_hour_for_personal_baseline(self):
        velocity = SenderVelocity(timedelta(hours=1))
        for minutes in (40, 30, 20):
            velocity.observe("a", self.now - timedelta(minutes=minutes))
        personal, sparse = velocity.observe_scores("a", self.now)
        self.assertTrue(math.isnan(personal))
        expected = 1 / 24
        self.assertAlmostEqual(sparse, math.sqrt(2 * (3 * math.log(3 / expected) - 3 + expected)))

    def test_sparse_and_unknown_history_is_missing(self):
        feature = SenderVelocity()
        self.assertTrue(math.isnan(feature.observe("", self.now)))
        self.assertTrue(math.isnan(feature.observe("a", self.now)))
        self.assertTrue(math.isnan(feature.observe("b", self.now)))

    def test_sparse_start_is_scored_and_a_second_payment_is_visible(self):
        velocity = SenderVelocity()
        for value in velocity.observe_scores("", self.now):
            self.assertTrue(math.isnan(value))
        personal, first = velocity.observe_scores("a", self.now)
        expected = 5 / (24 * 60)
        self.assertTrue(math.isnan(personal))
        self.assertAlmostEqual(first, -math.sqrt(2 * expected))
        _, second = velocity.observe_scores("a", self.now + timedelta(minutes=1))
        self.assertAlmostEqual(second, math.sqrt(2 * (math.log(1 / expected) - 1 + expected)))

    def test_sparse_to_personal_uses_three_events_outside_the_recent_window(self):
        for count in (1, 2, 3):
            velocity = SenderVelocity()
            for days_ago in range(count, 0, -1):
                velocity.observe_scores("a", self.now - timedelta(days=days_ago))
            older, sparse = velocity.observe_scores("a", self.now)
            expected = (count + 1) * timedelta(minutes=5) / timedelta(days=count+1, minutes=-5)
            result = older if count == 3 else sparse
            self.assertAlmostEqual(result, -math.sqrt(2 * expected))
            self.assertTrue(math.isnan(sparse if count == 3 else older))

    def test_sparse_deviance_excludes_future_tied_and_expired_counts(self):
        velocity = SenderVelocity()
        velocity.observe_scores("a", self.now + timedelta(minutes=10))
        velocity.observe_scores("a", self.now)
        self.assertEqual(velocity.observe_scores("a", self.now)[1],
                         SenderVelocity().observe_scores("a", self.now)[1])
        velocity.observe_scores("a", self.now - timedelta(days=29))
        # With one expired event we have a fully observed 28-day history and zero older events in it.
        expected = timedelta(minutes=5) / timedelta(days=29, minutes=-5)
        self.assertAlmostEqual(velocity.observe_scores("a", self.now)[1], -math.sqrt(2 * expected))


if __name__ == "__main__":
    unittest.main()
