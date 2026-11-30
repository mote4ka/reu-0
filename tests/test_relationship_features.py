import math
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from blacklotus.relationship_features import RelationshipHistory


class RelationshipHistoryTest(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
        self.history = RelationshipHistory()

    def observe(self, sender, recipient, offset=timedelta(), share=0.8):
        return self.history.observe(SimpleNamespace(
            sender=sender, receiver=recipient, event_at=self.now + offset, balance_share=share,
        ))

    def test_short_history_and_new_recipient(self):
        first = self.observe("u_a", "u_b", timedelta(days=-5))
        self.assertTrue(math.isnan(first[0]))
        self.assertEqual(self.observe("u_a", "u_b", timedelta(days=-4))[:2], (0, 0))
        self.observe("u_a", "ext_c", timedelta(days=-3))
        self.assertEqual(self.observe("u_a", "u_d", share=1.2)[:2], (1, 1))
        self.assertTrue(math.isnan(self.observe("u_a", "m_10")[0]))
        self.assertTrue(math.isnan(self.observe("u_a", "u_a")[0]))

    def test_late_event_does_not_count_an_already_received_later_event(self):
        for day in (3, 2, 1):
            self.observe("u_a", "u_old", timedelta(days=-day))
        self.observe("u_a", "u_new")
        late = self.observe("u_a", "u_new", timedelta(minutes=-1))
        self.assertEqual(late[:2], (1, 0.8))
        self.assertEqual(self.observe("u_a", "u_new", timedelta(minutes=1))[:2], (0, 0))

    def test_inbound_window_counts_distinct_senders_evaluated_against_older_history(self):
        self.observe("u_a", "ext_c", timedelta(days=-1))
        self.observe("u_a", "ext_c", timedelta(minutes=-10))
        self.observe("u_b", "ext_c", timedelta(minutes=-15))
        self.observe("u_b", "ext_c", timedelta(minutes=-5))
        self.observe("u_tied", "ext_c")
        self.assertEqual(self.observe("u_d", "ext_c")[2:], (1, 0.5))

    def test_pair_history_expires_after_thirty_days(self):
        self.observe("u_a", "u_b", timedelta(days=-31))
        for day in (3, 2, 1):
            self.observe("u_a", "u_c", timedelta(days=-day))
        result = self.observe("u_a", "u_b", share=None)
        self.assertEqual(result[0], 1)
        self.assertTrue(math.isnan(result[1]))
        self.assertEqual(result[2], 0)
        self.assertTrue(math.isnan(result[3]))


if __name__ == "__main__":
    unittest.main()
