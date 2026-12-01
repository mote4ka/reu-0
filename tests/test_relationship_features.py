import math
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from blacklotus.relationship_features import RelationshipHistory


START = datetime(2026, 9, 1, tzinfo=timezone.utc)


def payment(sender, receiver, minutes=0, amount=1000, kind="transfer"):
    return SimpleNamespace(sender=sender, receiver=receiver, event_at=START + timedelta(minutes=minutes),
                           amount_rub=amount, identity_fields=(None, None, None, kind))


class RelationshipTests(unittest.TestCase):
    def test_pair_novelty_uses_known_30_day_history(self):
        state = RelationshipHistory()
        self.assertTrue(math.isnan(state.observe(payment("u_a", "u_b", 0))[0][4]))
        for minutes in (1, 2):
            state.observe(payment("u_a", "m_store", minutes, kind="purchase"))
        first = state.observe(payment("u_a", "u_c", 3))[0]
        self.assertEqual((first[0], first[2], first[4]), (0, 3, 1))
        repeat = state.observe(payment("u_a", "u_c", 63))[0]
        self.assertEqual((repeat[0], repeat[1], repeat[4]), (1, 1, 0))
        stale = state.observe(payment("u_a", "u_c", 31 * 1440))[0]
        self.assertEqual(stale[0], 0)
        self.assertTrue(math.isnan(stale[4]))

    def test_counts_only_distinct_payers_absent_from_older_window(self):
        state = RelationshipHistory()
        for sender, minutes in (("u_a", 1), ("u_b", 2), ("u_a", 3), ("u_c", 100), ("u_c", 101), ("u_a", 102)):
            state.observe(payment(sender, "u_sink", minutes))
        _, inbound, _ = state.observe(payment("u_d", "u_sink", 108))
        self.assertEqual(inbound[0], 1)
        self.assertGreater(inbound[1], 0)
        self.assertAlmostEqual(inbound[2], math.log1p(1 / inbound[1]))

    def test_chain_excludes_return_payments_and_timestamps_at_or_after_current(self):
        state = RelationshipHistory()
        for sender, minutes, amount in (("u_a", 0, 1000), ("u_c", 1, 900),
                                         ("u_d", 5, 800), ("u_e", 6, 700)):
            state.observe(payment(sender, "u_b", minutes, amount))
        _, _, chain = state.observe(payment("u_b", "u_c", 5, 975))
        self.assertEqual(chain[:2], (1, 5))
        self.assertAlmostEqual(chain[2], 0.975)
        self.assertAlmostEqual(chain[3], abs(math.log(0.975)))
        self.assertEqual(state.observe(payment("u_b", "u_c", 40))[2][0], 0)

    def test_chain_does_not_depend_on_an_event_received_later(self):
        state = RelationshipHistory()
        self.assertEqual(state.observe(payment("u_b", "u_c", 10))[2][0], 0)
        state.observe(payment("u_a", "u_b", 3))
        self.assertEqual(state.observe(payment("u_b", "u_d", 11))[2][:2], (1, 8))
