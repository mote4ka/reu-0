"""Compare five-minute and hourly sender velocity under the checkpoint review policy."""

import argparse
import csv
from bisect import bisect_left
from datetime import timedelta
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import moscow_day, read_rows
from .compare_models import FOLLOW_UP, threshold_for_budget
from .multilayer import COLD_TARGET_RATE, aggregate, evaluate, fold_scores, load_data
from .optimize_blacklotus import EXPLICIT_DENIAL
from .paths import DATA_DIR, OUTPUTS_DIR
from .validate_review_queue import WEEK, calibrate, known_complaints, midnight


MODEL = "hist_context_cold"
WINDOWS = {"5m": (5,), "60m": (60,), "5m+60m": (5, 60)}


def study(data_dir, output):
    complaints = list(read_rows(data_dir / "complaints.csv"))
    denials = [row for row in complaints if row["complaint_type"] in EXPLICIT_DENIAL]
    baseline_flags = {}
    rows = []
    for window, minutes in WINDOWS.items():
        print(f"Scoring {window}", flush=True)
        data = load_data(data_dir, poisson_windows=[timedelta(minutes=m) for m in minutes])
        days = [moscow_day(d.operation.received_at) for d in data.decisions]
        stop = moscow_day(data.train_end - FOLLOW_UP)
        for offset in (5, 4, 2, 1):
            start = stop - offset * WEEK
            fit, cut, end = [bisect_left(days, day) for day in (start - WEEK, start, start + WEEK)]
            if not 0 < fit < cut < end:
                raise ValueError(f"Insufficient chronological coverage around {start}")
            reference, scores = fold_scores(data, complaints, fit, cut, np.arange(cut, end), [MODEL])[MODEL]
            threshold = threshold_for_budget(reference, WEEK.days, target_rate=COLD_TARGET_RATE)
            past, period = data.decisions[fit:cut], data.decisions[cut:end]
            calibration = calibrate(past, reference, start, threshold)
            as_of = midnight(start + WEEK) + FOLLOW_UP
            linked, denied = (known_complaints(data.decisions, records, as_of) for records in (complaints, denials))
            metrics, _ = evaluate(period, scores, past, reference, start, linked, denied, calibration=calibration)
            flags = {d.operation.record_id for d, score in zip(period, scores, strict=True) if score >= threshold}
            if window == "5m":
                baseline_flags[start] = flags
            added, removed = flags - baseline_flags[start], baseline_flags[start] - flags
            rows.append(dict(start=str(start), split="development" if offset >= 4 else "control",
                             window=window, **metrics, added_vs_5m=len(added), removed_vs_5m=len(removed),
                             denials_added=len(added & denied), denials_removed=len(removed & denied)))

    output.mkdir(parents=True, exist_ok=True)
    with (output / "weekly.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for split in ("development", "control"):
        for window in WINDOWS:
            totals = aggregate([r for r in rows if (r["split"], r["window"]) == (split, window)])
            print(split, window, f"denial F1 {totals['denial_f1']:.4f}",
                  f"queue {totals['reviewed_complaints']}/{totals['checks']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "poisson-windows")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        study(args.data_dir, args.output_dir)
