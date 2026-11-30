import unittest

import numpy as np

from blacklotus.optimize_blacklotus import fit_category_encoder


class CategoryCandidateTest(unittest.TestCase):
    def test_unknown_categories_keep_the_training_columns(self):
        fit = [["books", "payment"], ["books", "transfer"], ["food", "payment"]]
        encoder = fit_category_encoder(fit)
        np.testing.assert_array_equal(
            encoder.transform([["new_category", "payment"], ["books", "unknown"]]),
            [[0, 0, 1, 0], [1, 0, 0, 0]],
        )
        self.assertEqual(list(encoder.categories_[0]), ["books", "food"])


if __name__ == "__main__":
    unittest.main()
