import unittest
from datetime import date, timedelta
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

@unittest.skipUnless(find_spec("duckdb"), "Install requirements/etl.txt to test queue reports")
class QueueSelectionTest(unittest.TestCase):
    def test_fifo_is_eligible_and_a_cost_scenario_can_change_selection(self):
        from blacklotus.validate_review_queue import midnight, select_strictness

        end = date(2026, 10, 3)
        period = SimpleNamespace(
            stop=end, simulate=lambda quantile: SimpleNamespace(reviews={"a", "b"} if quantile is None else {"a"}),
        )
        cutoff = midnight(end) + timedelta(days=3)
        with patch("blacklotus.validate_review_queue.known_complaints", return_value={"a"}):
            self.assertIsNone(select_strictness([period], [], [], cutoff)[0])
            self.assertEqual(select_strictness([period], [], [], cutoff, 0.1)[0], 0.25)

    def test_first_test_day_uses_a_past_only_model_until_handover(self):
        import numpy as np

        from blacklotus.validate_review_queue import midnight, score_period

        start = date(2026, 10, 12)
        days = [date(2026, 10, day) for day in range(1, 15)]
        days.insert(12, start)
        canonical = [SimpleNamespace(operation=SimpleNamespace(
            record_id=str(i), received_at=midnight(day) + timedelta(minutes=i),
        )) for i, day in enumerate(days)]
        records = [SimpleNamespace(record_id=d.operation.record_id,
                                   received_at=d.operation.received_at, decision=d) for d in canonical]
        calls = []

        def scorer(fit, reference, evaluation):
            calls.append((fit, reference.stop))
            scores = np.full(evaluation.stop - evaluation.start, 0.2 if reference.stop == 11 else 0.9)
            return np.zeros(reference.stop - reference.start), scores

        period = score_period(records, canonical, days, scorer, start, start + timedelta(days=2),
                              train_count=12, split_at=12)
        self.assertEqual(calls, [(5, 12), (4, 11)])
        self.assertEqual(period.switch_id, "12")
        self.assertEqual([arrival.score for arrival in period.arrivals], [0.2, 0.9, 0.9])
        self.assertEqual(period.submission_scores["11"], 0.9)
