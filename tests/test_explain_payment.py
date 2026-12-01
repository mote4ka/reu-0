import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from blacklotus.explain_payment import display_scores, explain, find_payment


class PaymentJournalTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            record_id="copy", canonical_id="original", duplicate="1", received_msk="10:02",
            original_received_msk="10:00", amount_rub="", balance_share="0", sender_operations_15m="0",
            model_uses_vendor="1", vendor_score_at_arrival="", vendor_scored_msk="", channel="pos",
            score="0.5", normal_threshold="0.4", applied_priority_threshold="0.6",
            priority_places_before="5", expected_after="8", priority_status="skipped_under_load",
        )

    def test_explanation_preserves_missing_values_zeros_and_original_decision(self):
        explanation = explain(self.row)
        for phrase in ("Повтор операции original от 10:00", "Сумма нет данных", "0.0%",
                       "за 15 минут — 0", "доступной оценки вендора не было", "ниже повышенного порога"):
            self.assertIn(phrase, explanation)
        self.assertIn("работает без оценки", explain(dict(self.row, model_uses_vendor="0")))
        self.assertIn("оценка вендора — 0", explain(dict(self.row, vendor_score_at_arrival="0", vendor_scored_msk="09:59")))

    def test_distinct_scores_do_not_round_to_same_threshold(self):
        score, normal, applied = display_scores(dict(self.row, score="0.39999999999999",
                                                     normal_threshold="0.4", applied_priority_threshold="0.4"))
        self.assertLess(float(score), float(normal))
        self.assertEqual(normal, applied)

    def test_lookup_uses_exact_delivery_id_across_periods(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            for split in ("test", "validation"):
                with (directory / f"{split}_decisions.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=self.row)
                    writer.writeheader()
                    if split == "validation":
                        writer.writerow(self.row)
            self.assertEqual(find_payment(directory, "copy"), self.row)
            with self.assertRaisesRegex(ValueError, "отсутствует"):
                find_payment(directory, "original")
