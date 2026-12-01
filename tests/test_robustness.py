import unittest

import numpy as np

from blacklotus.robustness import channel_score


class ChannelCalibrationTest(unittest.TestCase):
    def test_unseen_channel_keeps_global_rank_and_ties_are_equal(self):
        from blacklotus.compare_models import rarity

        reference = np.array([.1, .2, .2, .3])
        channels = np.array(["pos"] * 4)
        values = np.array([.2, .2])
        actual = channel_score(reference, values, channels, np.array(["unknown", "pos"]))
        expected = rarity(reference, values)
        np.testing.assert_equal(actual, expected)
