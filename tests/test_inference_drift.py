import unittest

import numpy as np

from blacklotus.inference import FEATURES, drift


class DriftTest(unittest.TestCase):
    def test_stable_window_and_changed_amount_or_missingness(self):
        reference = np.tile(np.arange(500, dtype=float)[:, None], (1, len(FEATURES)))
        self.assertEqual(drift(reference, reference[:50])["status"], "insufficient_data")
        self.assertEqual(drift(reference, reference)["status"], "ok")
        for replacement in (10000, np.nan):
            current = reference.copy()
            current[:, 0] = replacement
            report = drift(reference, current)
            self.assertEqual(report["status"], "drift")
            self.assertEqual([item["feature"] for item in report["alerts"]], [FEATURES[0]])
