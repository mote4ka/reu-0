"""Compare behavior features and channel policies on the same BlackLotus weeks."""

import argparse
import csv
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import timedelta
from itertools import combinations
from pathlib import Path

import duckdb
import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import REVIEW_LIMIT, canonical_decisions, moscow_day
from .behavior_features import FEATURE_GROUPS, VENUE_ID_FEATURES, BehaviorHistory
from .checkpoint2_analysis import simulate_queue
from .compare_models import FOLD_DAYS, FOLLOW_UP, complaints_at_budget, threshold_for_budget
from .etl_blacklotus import read_prepared, sha256
from .optimize_blacklotus import WEAK_VENDOR, known_training_feedback, weak_scores
from .paths import OUTPUTS_DIR
from .review_queue import Arrival, replay
from .validate_review_queue import WEEK, calibrate, calendar_days, known_complaints, midnight
from .velocity import SenderVelocity


DISCOUNT = 0.8
STRICT_QUANTILE = 0.25
DISCOUNTS = {
    "atm_discount": ("atm",),
    "pos_discount": ("pos",),
    "atm_pos_discount": ("atm", "pos"),
}
TOTALS = ("operations", "complaints", "top40_complaints", "top40_reviewed",
          "fifo_candidates", "fifo_reviews", "fifo_complaints", "fifo_overflow")


def is_p2p(operation, kind):
    return (kind == "transfer" and bool(operation.sender) and operation.receiver.startswith(("u_", "ext_"))
            and operation.sender != operation.receiver)


def model_inputs(directory, train, base):
    with duckdb.connect() as connection:
        rows = connection.execute("""
            SELECT record_id, transaction_type, merchant_category FROM read_parquet(?)
            WHERE split = 'train' AND NOT duplicate ORDER BY source_row
        """, [str(directory / "operations.parquet")]).fetchall()
    operations = [d.operation for d in train]
    if [row[0] for row in rows] != [operation.record_id for operation in operations]:
        raise ValueError("Типы операций и признаки пришли в разном порядке")
    p2p = np.asarray([is_p2p(op, row[1]) for op, row in zip(operations, rows, strict=True)])
    channels = np.asarray([op.channel for op in operations])

    velocity = SenderVelocity()
    poisson = [velocity.observe(op.sender, op.event_at) for op in operations]
    baseline = np.column_stack((base, poisson))
    history = BehaviorHistory()
    by_group = defaultdict(list)
    for operation, row in zip(operations, rows, strict=True):
        for name, signals in zip(FEATURE_GROUPS, history.observe(operation, row[2]), strict=True):
            by_group[name].append(signals)
    groups = {name: np.asarray(values) for name, values in by_group.items()}

    inputs = {
        "poisson": baseline,
        "p2p_feature": np.column_stack((baseline, p2p)),
        "venue_id": np.column_stack((baseline, groups["venue"][:, :len(VENUE_ID_FEATURES)])),
    }
    for size in range(1, len(groups) + 1):
        for selected in combinations(groups, size):
            inputs["_".join(selected)] = np.column_stack((baseline, *(groups[name] for name in selected)))
    return inputs, p2p, channels, groups


def validate(records, train, days, complaints, inputs, p2p, channels, start, stop):
    report = []
    discount = {}
    if channels is not None:
        discount = {name: np.where(np.isin(channels, channel_names), DISCOUNT, 1.0)
                    for name, channel_names in DISCOUNTS.items()}
    with threadpool_limits(limits=1):
        for first in range((stop - start).days // FOLD_DAYS):
            week = start + first * WEEK
            week_end = week + WEEK
            fit, cut, end = [bisect_left(days, day) for day in (week - WEEK, week, week_end)]
            if not 0 < fit < cut < end:
                raise ValueError(f"Недостаточно данных до и после калибровки для недели с {week}")
            maturity, labels = known_training_feedback(train, complaints, fit)
            calibration = slice(fit, cut)
            evaluation = slice(cut, end)
            linked = known_complaints(train, complaints, midnight(week_end) + FOLLOW_UP)
            period = train[evaluation]
            actual = np.asarray([d.operation.record_id in linked for d in period])
            order = np.asarray([day.toordinal() for day in days[evaluation]])

            results = {}
            for name, values in inputs.items():
                observed = np.isfinite(values[:maturity]).any(axis=0)
                matrix = values if observed.all() else values[:, observed]
                results[name] = weak_scores(matrix[:maturity], labels, matrix[calibration], matrix[evaluation])
            ref, scores = results["poisson"]
            for name, factor in discount.items():
                results[name] = ref * factor[calibration], scores * factor[evaluation]
            if p2p is not None:
                results["p2p_rule"] = p2p[calibration].astype(float), p2p[evaluation].astype(float)

            for name, (reference, values) in results.items():
                threshold = (1.0 if name == "p2p_rule"
                             else threshold_for_budget(reference, FOLD_DAYS, limit=REVIEW_LIMIT))
                fifo = sum(simulate_queue(period, values, threshold, REVIEW_LIMIT, linked).values(), Counter())
                top, top_checked = complaints_at_budget(values, order, actual, REVIEW_LIMIT)
                row = dict(
                    start_msk=str(week), stop_exclusive_msk=str(week_end), variant=name, threshold=float(threshold),
                    operations=len(period), complaints=int(actual.sum()), top40_complaints=int(top),
                    top40_reviewed=int(top_checked), fifo_candidates=fifo["candidates"],
                    fifo_reviews=fifo["admitted"], fifo_complaints=fifo["admitted_with_complaint"],
                    fifo_overflow=fifo["overflow"], priority_reviews=None, priority_complaints=None,
                )
                if week_end == stop and name != "p2p_rule":
                    by_id = {d.operation.record_id: float(value) for d, value in zip(period, values, strict=True)}
                    arrivals = [Arrival(r.record_id, r.decision.operation.record_id, r.received_at,
                                        by_id[r.decision.operation.record_id])
                                for r in records if r.decision.operation.record_id in by_id]
                    policy = calibrate(train[calibration], reference, week, threshold).policy(STRICT_QUANTILE)
                    reviewed = replay(arrivals, policy).reviews
                    row.update(priority_reviews=len(reviewed), priority_complaints=len(linked & reviewed.keys()))
                report.append(row)
    return report


def summarize(report, start, stop, train, days, complaints, p2p, channels, groups):
    totals = defaultdict(Counter)
    for row in report:
        totals[row["variant"]].update({name: row[name] for name in TOTALS})

    window = slice(bisect_left(days, start), bisect_left(days, stop))
    linked = known_complaints(train, complaints, midnight(stop) + FOLLOW_UP)
    actual = np.asarray([d.operation.record_id in linked for d in train[window]])
    masks = {channel: channels[window] == channel for channel in sorted(set(channels[window]))}
    masks["p2p"] = p2p[window]
    channel_counts = {channel: dict(operations=int(mask.sum()), complaints=int(actual[mask].sum()))
                      for channel, mask in masks.items()}
    daily = Counter(day for day, match in zip(days[window], masks["p2p"], strict=True) if match)
    counts = [daily[day] for day in calendar_days(start, stop)]
    return {
        "start_msk": str(start), "stop_exclusive_msk": str(stop), "daily_review_limit": REVIEW_LIMIT,
        "last_week_strict_quantile": STRICT_QUANTILE, "channel_score_multiplier": DISCOUNT,
        "totals": {name: dict(counts) for name, counts in totals.items()},
        "channels": channel_counts,
        "p2p_daily": dict(minimum=min(counts), maximum=max(counts), mean=sum(counts) / len(counts)),
        "feature_coverage": {feature: int(coverage) for group, values in groups.items()
                             for feature, coverage in
                             zip(FEATURE_GROUPS[group], np.isfinite(values[window]).sum(axis=0), strict=True)},
        "repeated_venue_visits": {
            channel: int(((channels[window] == channel) & (groups["venue"][window, 0] > 0)).sum())
            for channel in ("pos", "atm")
        },
    }


def compare(directory, output_dir, weeks=5):
    records, matrices, complaints = read_prepared(directory)
    train = canonical_decisions(records["train"])
    days = [moscow_day(d.operation.received_at) for d in train]
    stop = moscow_day(records["train"][-1].received_at - FOLLOW_UP)
    start = stop - weeks * WEEK
    inputs, p2p, channels, groups = model_inputs(directory, train, matrices["train"][WEAK_VENDOR])
    report = validate(records["train"], train, days, complaints, inputs, p2p, channels, start, stop)
    result = summarize(report, start, stop, train, days, complaints, p2p, channels, groups)
    result["training_inputs"] = sha256(directory / "manifest.json")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "weekly.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=report[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etl-dir", type=Path, default=OUTPUTS_DIR / "etl")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "behavior-risk")
    parser.add_argument("--weeks", type=int, default=5)
    args = parser.parse_args()
    if args.weeks < 1:
        parser.error("--weeks должен быть положительным")
    result = compare(args.etl_dir, args.output_dir, args.weeks)
    print("Вариант\tЖалоб в топ-40\tЖалоб в очереди\tПроверок")
    for variant, values in result["totals"].items():
        print(variant, values["top40_complaints"], values["fifo_complaints"], values["fifo_reviews"], sep="\t")


if __name__ == "__main__":
    main()
