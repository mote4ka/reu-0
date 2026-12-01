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
