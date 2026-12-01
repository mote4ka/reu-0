import unittest

import numpy as np

from blacklotus.multilayer import aggregate, encoded


class MultilayerTests(unittest.TestCase):
    def test_control_categories_do_not_enter_training_vocabulary(self):
        values = np.asarray([["old"], ["old"], ["new"]])
        np.testing.assert_array_equal(encoded(values, 2, 3), [[1], [1], [0]])

    def test_pooled_proxy_f1_counts_all_flags_before_manual_quota(self):
        base = dict(unique=100, flagged=10, complaints=7, hit=3, denials=4, denial_hit=2,
                    checks=6, reviewed_complaints=1, denial_ap=.2)
        total = aggregate([base, {**base, "flagged": 2, "denial_hit": 1, "hit": 1, "checks": 2}])
        self.assertAlmostEqual(total["denial_f1"], 6 / (12 + 8))
        self.assertAlmostEqual(total["complaint_f1"], 8 / (12 + 14))
