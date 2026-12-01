import math
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from blacklotus.behavior_features import BehaviorHistory


NOW = datetime(2026, 10, 1, tzinfo=timezone.utc)


def payment(minutes=0, *, sender="u_000001", receiver="u_000002", channel="mobile_app", amount=10, balance=100):
    return SimpleNamespace(
        event_at=NOW + timedelta(minutes=minutes), sender=sender, receiver=receiver, channel=channel,
        amount_rub=amount, balance_share=amount / balance, city="москва",
    )


class BehaviorHistoryTest(unittest.TestCase):
    def test_spending_uses_both_windows_and_ignores_seen_later_events(self):
        history = BehaviorHistory()
        for event in (payment(-65), payment(-30, amount=20), payment(-2, amount=30), payment(2, amount=50)):
            history.observe(event)
        history.observe(payment(-1, sender="u_000003", amount=70))
        short, long = history.observe(payment())[0]
        self.assertAlmostEqual(short, 0.4)
        self.assertAlmostEqual(long, 0.6)

    def test_venue_is_personal_and_requires_three_earlier_amounts(self):
        history = BehaviorHistory()
        for minute, amount in ((-40, 10), (-20, 20), (3, 80)):
            history.observe(payment(minute, receiver="m_4", channel="pos", amount=amount))
        history.observe(payment(-10, receiver="m_5", channel="pos"))
        visits, channel, relative = history.observe(payment(receiver="m_4", channel="pos", amount=40))[1][:3]
        self.assertEqual((visits, channel), (2, 3))
        self.assertTrue(math.isnan(relative))
        self.assertEqual(history.observe(payment(1, receiver="m_4", channel="pos", amount=60))[1][:3], (3, 4, 3.0))
        visits, channel, relative = history.observe(
            payment(1, sender="u_000003", receiver="m_4", channel="pos")
        )[1][:3]
        self.assertEqual((visits, channel), (0, 0))
        self.assertTrue(math.isnan(relative))

    def test_venue_group_provides_context_for_an_unseen_merchant(self):
        history = BehaviorHistory()
        for i, minute in enumerate((-40, -30, -20)):
            history.observe(payment(minute, receiver=f"m_{i}", channel="pos", amount=25), "продукты")
        venue = history.observe(payment(receiver="m_4", channel="pos", amount=50), "продукты")[1]
        self.assertEqual(venue[:2], (0, 3))
        self.assertTrue(math.isnan(venue[2]))
        self.assertEqual(venue[3:], (3, 2.0, 2.0))

    def test_incoming_counts_distinct_senders_in_known_history(self):
        history = BehaviorHistory()
        for minute in (-180, -150, -120):
            history.observe(payment(minute))
        history.observe(payment(-20))
        history.observe(payment(-10))
        history.observe(payment(1, sender="u_000004"))
        expected, burst = history.observe(payment())[2]
        self.assertAlmostEqual(expected, 3 / 26)
        self.assertAlmostEqual(burst, math.log1p(1 / expected))


if __name__ == "__main__":
    unittest.main()
