import math
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from blacklotus.payment_context import PaymentContext


class PaymentContextTest(unittest.TestCase):
    def test_future_ties_expired_and_other_senders_do_not_enter_profile(self):
        state = PaymentContext()
        origin = datetime(2026, 9, 1, tzinfo=timezone.utc)
        raw = dict(currency="643", amount="100", sender_balance_before="200",
                   device_os="Android", payment_comment=" За кофе ")

        def observe(minutes, city, sender="a"):
            op = SimpleNamespace(event_at=origin + timedelta(minutes=minutes), sender=sender,
                                 receiver="ext_abc", channel="web", city=city)
            return state.observe(op, raw)

        first, cats = observe(-45_000, "a")
        self.assertTrue(math.isnan(first[-1]))
        self.assertEqual(cats, ("RUB", "android", "a", "ext", "за кофе"))
        observe(5, "a")
        observe(20, "b")  # Received already, but has a later event timestamp.
        observe(10, "b")
        observe(9, "b", sender="other")
        current, _ = observe(10, "a")
        self.assertEqual(current[-3:], [math.log1p(300), 1.0, 1.0])
