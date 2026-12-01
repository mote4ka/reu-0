"""Compare the calibration rate and the sparse-sender Poisson feature independently."""

import argparse
import csv
from bisect import bisect_left
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import EXPECTED_FRAUD_RATE, moscow_day, read_rows
from .compare_models import FOLLOW_UP, threshold_for_budget
from .multilayer import COLD_TARGET_RATE, aggregate, evaluate, fold_scores, load_data
from .optimize_blacklotus import EXPLICIT_DENIAL
from .paths import DATA_DIR, OUTPUTS_DIR
from .validate_review_queue import WEEK, calibrate, known_complaints, midnight


MODELS = ("hist_context", "hist_context_cold")
RATES = (EXPECTED_FRAUD_RATE, COLD_TARGET_RATE)


def study(data_dir, output):
    data = load_data(data_dir)
    complaints = list(read_rows(data_dir / "complaints.csv"))
    denials = [row for row in complaints if row["complaint_type"] in EXPLICIT_DENIAL]
    dates = [moscow_day(d.operation.received_at) for d in data.decisions]
    stop = moscow_day(data.train_end - FOLLOW_UP)
    rows = []
    for offset in (5, 4, 2, 1):
        start = stop - offset * WEEK
        fit, cut, end = [bisect_left(dates, d) for d in (start - WEEK, start, start + WEEK)]
        if not 0 < fit < cut < end:
            raise ValueError(f"Недостаточно данных до и после {start}")
        previous, period = data.decisions[fit:cut], data.decisions[cut:end]
        scores = fold_scores(data, complaints, fit, cut, np.arange(cut, end), MODELS)
        as_of = midnight(start + WEEK) + FOLLOW_UP
        linked, denied = [known_complaints(data.decisions, records, as_of) for records in (complaints, denials)]
        sparse = np.isfinite(data.sparse_velocity[cut:end])
        ids = [d.operation.record_id for d in period]
        sparse_denials = sparse & np.array([key in denied for key in ids])
        sparse_complaints = sparse & np.array([key in linked for key in ids])
        unknown_sender = sum(not d.operation.sender for d in period)
        for model, (reference, values) in scores.items():
            for rate in RATES:
                threshold = threshold_for_budget(reference, WEEK.days, target_rate=rate)
                calibration = calibrate(previous, reference, start, threshold)
                metrics, _ = evaluate(period, values, previous, reference, start, linked, denied,
                                      calibration=calibration)
                flagged = values >= threshold
                rows.append(dict(start=str(start), split="development" if offset >= 4 else "control",
                                 model=model, rate=rate, **metrics, unknown_sender=unknown_sender,
                                 sparse=int(sparse.sum()), sparse_flagged=int((sparse & flagged).sum()),
                                 sparse_denials=int(sparse_denials.sum()),
                                 sparse_denial_hit=int((sparse_denials & flagged).sum()),
                                 sparse_complaints=int(sparse_complaints.sum()),
                                 sparse_hit=int((sparse_complaints & flagged).sum())))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "weekly.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for split in ("development", "control"):
        for model in MODELS:
            for rate in RATES:
                selection = [r for r in rows if (r["split"], r["model"], r["rate"]) == (split, model, rate)]
                totals = aggregate(selection)
                print(split, model, rate, f"denial F1 {totals['denial_f1']:.4f}",
                      f"queue {totals['reviewed_complaints']}/{totals['checks']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "cold-start")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        study(args.data_dir, args.output_dir)
