import unittest
from datetime import date, datetime, timezone

import numpy as np

from blacklotus.validate_etl_features import usable_columns, validation_start


class TemporalValidationWindowTest(unittest.TestCase):
    def setUp(self):
        self.train_end = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)

    def test_default_preserves_the_original_three_weeks(self):
        self.assertEqual(validation_start(self.train_end, None, 3), date(2026, 9, 26))

    def test_explicit_boundary_selects_two_earlier_weeks(self):
        self.assertEqual(validation_start(self.train_end, date(2026, 9, 26), 2), date(2026, 9, 12))

    def test_rejects_days_without_the_full_follow_up(self):
        with self.assertRaisesRegex(ValueError, "не хватает полного окна жалоб"):
            validation_start(self.train_end, date(2026, 10, 18), 1)
        with self.assertRaisesRegex(ValueError, "положительным"):
            validation_start(self.train_end, None, 0)

    def test_feature_seen_only_after_training_is_excluded(self):
        values = np.array([[1, np.nan, 0], [np.nan, np.nan, 1], [4, 2, 1]])
        keep = usable_columns(values[:2])
        np.testing.assert_array_equal(keep, [True, False, True])
        np.testing.assert_array_equal(values[2:, keep], [[4, 1]])


if __name__ == "__main__":
    unittest.main()
