import unittest
from datetime import datetime, time, timedelta, timezone

from blacklotus.review_queue import AnalystQueue, Arrival, LoadForecast, Policy, Status, replay


START = datetime(2026, 10, 15, 6, tzinfo=timezone.utc)  # 09:00 MSK
QUIET = LoadForecast(((),) * 7)


def event(key, minutes, score, *, original=None, start=START):
    return Arrival(key, original or key, start + timedelta(minutes=minutes), score)


class AnalystQueueTest(unittest.TestCase):
    def test_strict_admission_and_audit_overflow(self):
        forecast = LoadForecast(((time(12), time(18), time(21)),) * 7)
        queue = AnalystQueue(Policy(0.6, 0.8, forecast), limit=2)
        first = queue.offer(event("ordinary", 0, 0.6))
        self.assertEqual((first.status, first.places_before, first.expected_after),
                         (Status.RESERVED, 2, 3))
        self.assertEqual(queue.offer(event("strict", 1, 0.8)).status, Status.ADMITTED)
        self.assertEqual(queue.offer(event("almost", 2, 0.79)).status, Status.RESERVED)
        last = queue.offer(event("last", 3, 0.99))
        self.assertEqual((last.status, last.places_before, last.payment_action),
                         (Status.ADMITTED, 1, "hold_for_review"))
        full = queue.offer(event("over", 4, 1.0))
        self.assertEqual((full.status, full.places_before, full.payment_action), (Status.OVER_LIMIT, 0, "pass"))
        self.assertEqual(queue.offer(event("low", 5, 0.2)).status, Status.BELOW)
        self.assertIs(queue.offer(event("over-copy", 6, 0.4, original="over")), full)
        self.assertIs(queue.offer(event("ordinary-copy", 7, 0.99, original="ordinary")), first)

    def test_limits_reset_at_moscow_midnight_and_duplicates_keep_original_decision(self):
        start = datetime(2026, 10, 15, 20, 59, tzinfo=timezone.utc)
        rows = [event("original", 0, 0.7, start=start), event("second", 0, 0.9, start=start),
                event("copy", 1, 0.7, original="original", start=start), event("new-day", 1, 0.6, start=start)]
        for strict in (None, 0.8):
            with self.subTest(strict=strict):
                result = replay(rows, Policy(0.6, strict, QUIET), limit=1)
                self.assertEqual(set(result.decisions), {"original", "second", "new-day"})
                self.assertEqual(result.decisions["second"].status, Status.OVER_LIMIT)
                self.assertEqual(result.decisions["new-day"].places_before, 1)
                self.assertEqual([r.rank for r in result.reviews.values()], [1, 1])
                self.assertEqual([r.taken_at.day for r in result.reviews.values()], [15, 16])

    def test_dispatch_prioritizes_only_pending_cases_and_preserves_arrival_order_for_ties(self):
        rows = [event("z", 0, 0.2), event("y", 1, 0.9), event("a", 1, 0.9), event("later", 61, 1.0)]
        priority = replay(rows, Policy(0.1, 0.8, QUIET))
        self.assertEqual(list(priority.reviews), ["y", "a", "z", "later"])
        self.assertEqual(list(replay(rows, Policy(0.1, None, QUIET)).reviews), ["z", "y", "a", "later"])
        prefix = replay(rows[:3], Policy(0.1, 0.8, QUIET))
        for key in prefix.decisions:
            self.assertEqual(prefix.decisions[key], priority.decisions[key])
            self.assertEqual(prefix.reviews[key], priority.reviews[key])

        queue = AnalystQueue(Policy(0.1, 0.8, QUIET), limit=1)
        first = queue.offer(rows[0])
        self.assertIs(queue.take_next(START), first)
        self.assertIsNone(queue.take_next(START))
        self.assertEqual(queue.offer(rows[1]).status, Status.OVER_LIMIT)

    def test_forecast_uses_only_later_local_times_and_counts_empty_days(self):
        forecast = LoadForecast(((), (time(12), time(13)), (time(12), time(18), time(19))))
        self.assertEqual(forecast.expected_after(time(11)), 2)
        self.assertEqual(forecast.expected_after(time(12)), 1)
        self.assertEqual(forecast.expected_after(time(19)), 0)
        # With one place and exactly one expected candidate the ordinary threshold applies.
        queue = AnalystQueue(Policy(0.6, 0.8, forecast), limit=1)
        accepted = queue.offer(event("equal", 180, 0.6))
        self.assertEqual(accepted.status, Status.ADMITTED)

    def test_an_unclaimed_item_or_a_duplicate_does_not_spend_tomorrows_quota(self):
        queue = AnalystQueue(Policy(0.5, 0.8, QUIET), limit=1)
        original = queue.offer(event("old", 0, 0.7))
        tomorrow = START + timedelta(days=1)
        self.assertIsNone(queue.take_next(tomorrow))
        self.assertEqual(queue.unclaimed_at_close, {"old"})
        self.assertIs(queue.offer(event("copy", 0, 0.7, original="old", start=tomorrow)), original)
        self.assertEqual(queue.offer(event("new", 1, 0.5, start=tomorrow)).status, Status.ADMITTED)
        self.assertIs(queue.offer(event("old", 0, 0.7)), original)

    def test_midday_recalibration_preserves_bookings_and_existing_waitlist(self):
        opening = Policy(0.7, 0.8, QUIET)
        updated = Policy(0.3, 0.5, QUIET)
        rows = [event("early", 0, 0.9), event("early-low", 0, 0.4), event("first-test", 1, 0.95),
                event("copy", 2, 0.9, original="early"), event("over", 2, 1.0)]
        result = replay(rows, opening, limit=2, switch_on=("first-test", updated))
        self.assertEqual(result.decisions["first-test"].places_before, 1)
        self.assertEqual(result.decisions["first-test"].threshold, 0.3)
        self.assertEqual(result.decisions["early-low"].status, Status.BELOW)
        self.assertEqual(result.decisions["over"].status, Status.OVER_LIMIT)
        self.assertEqual(list(result.reviews), ["first-test", "early"])

    def test_orphan_and_out_of_order_arrival_cannot_charge_a_place(self):
        queue = AnalystQueue(Policy(0.5, 0.8, QUIET), limit=2)
        with self.assertRaises(ValueError):
            queue.offer(event("orphan", 3, 0.7, original="missing"))
        queue.offer(event("first", 2, 0.9))
        with self.assertRaises(ValueError):
            queue.offer(event("late", 1, 0.9))
        self.assertEqual(queue.offer(event("second", 2, 0.9)).places_before, 1)


class PersistentQueueTest(unittest.TestCase):
    def test_restart_preserves_quota_and_retry_of_claim(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from blacklotus.persistent_queue import PersistentAnalystQueue

        policy = Policy(0.6, None, QUIET)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "queue.sqlite"
            first = PersistentAnalystQueue(path, policy, limit=1)
            arrival = event("first", 0, 0.9)
            original = first.offer(arrival)
            claimed_at = START + timedelta(minutes=1)
            self.assertEqual(first.take_next(claimed_at, request_id="claim-1"), original)

            restarted = PersistentAnalystQueue(path, policy, limit=1)
            self.assertEqual(restarted.offer(arrival), original)
            self.assertEqual(restarted.take_next(claimed_at, request_id="claim-1"), original)
            self.assertEqual(restarted.offer(event("second", 2, 0.8)).status, Status.OVER_LIMIT)
            self.assertIsNone(first.take_next(START + timedelta(minutes=3), request_id="claim-2"))
            tomorrow = event("third", 4, 0.8, start=START + timedelta(days=1))
            self.assertEqual(first.offer(tomorrow).status, Status.ADMITTED)
            self.assertEqual(restarted.offer(tomorrow).places_before, 1)
