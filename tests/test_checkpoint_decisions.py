import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np

from blacklotus.baseline import MSK
from blacklotus.checkpoint_decisions import Scenario, arrival_delays, economic_selection, outage_drill
from blacklotus.review_queue import LoadForecast
from blacklotus.validate_review_queue import Calibration


class CheckpointDecisionsTest(unittest.TestCase):
    def test_cost_of_a_hold_and_break_even(self):
        certain = Scenario(1, 0, 0.5, review_cost=100)
        self.assertEqual(certain.amounts(3, 1),
                         dict(avoided_rub=20000, delay_rub=20000, service_rub=300, net_rub=-300))
        self.assertEqual(Scenario(1, 0, 1).amounts(5, 1)["net_rub"], 0)
        self.assertEqual(certain.amounts(0, 0)["net_rub"], 0)
        with self.assertRaises(ValueError):
            certain.amounts(1, 2)

    def test_target_is_frozen_before_gap_and_control_outcomes(self):
        rows = [dict(start=week, target=target, reviewed=20, complaints=0)
                for week in ("A", "B", "C", "D", "E") for target in (10, 20, 40)]
        for r in rows:
            if r["start"] in ("A", "B", "C") and r["target"] in (10, 20):
                r["complaints"] = 20
            if r["start"] in ("D", "E") and r["target"] == 40:
                r["complaints"] = 20
        outcome = economic_selection(rows)
        self.assertEqual(outcome["scenarios"]["middle"]["selected_target"], 10)
        for r in rows:
            if r["start"] in ("A", "B", "C"):
                r["complaints"] = 0
        self.assertEqual(economic_selection(rows)["scenarios"]["middle"]["selected_target"], 0)

    def test_outage_and_recovery_use_one_quota_and_deduplicate_retries(self):
        start = datetime(2026, 10, 15, 8, 59, tzinfo=MSK)
        # 38 places used before the outage. Rules spend both remaining places.
        timeline = [(0, .9, 0)] * 38 + [(1, .1, 2), (180, .1, 2), (181, .9, 0)]
        decisions = []
        scores = []
        for index, (minutes, score, rule) in enumerate(timeline):
            op = SimpleNamespace(record_id=str(index), received_at=start + timedelta(minutes=minutes))
            decisions.append(SimpleNamespace(operation=op, score=rule))
            scores.append(score)
        calibration = Calibration(.6, np.array([.8]), LoadForecast(((),) * 7))
        result = outage_drill(decisions, scores, calibration, 2, start.date(), {"38", "40"})
        self.assertEqual(result["normal"]["reviewed"], 39)
        self.assertEqual(result["outage"]["reviewed"], 40)
        self.assertEqual(result["outage"]["over_limit"], 1)
        self.assertEqual(result["outage"]["fallback_reviewed"], 2)
        self.assertEqual(result["outage"]["duplicate_retries"], 41)
        self.assertEqual((result["added"], result["replaced"]), (2, 1))

    def test_missing_event_time_does_not_count_as_zero_lag(self):
        now = datetime(2026, 10, 15, 10, tzinfo=MSK)
        rows = [SimpleNamespace(operation=SimpleNamespace(
            event_time_status=status, event_at=now - timedelta(seconds=seconds), received_at=now))
            for status, seconds in (("future", 0), ("unparsed", 0), ("parsed", 3601))]
        self.assertEqual(arrival_delays(rows),
                         dict(unique=3, valid_timestamps=1, invalid_or_future=2, p95_seconds=3601,
                              over_5_minutes=1, over_1_hour=1))
