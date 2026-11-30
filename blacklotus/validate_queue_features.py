"""Replay four boosting variants from the velocity experiment through both queues."""

import argparse
from bisect import bisect_left
from pathlib import Path

import duckdb
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from .baseline import REVIEW_LIMIT, canonical_decisions, moscow_day
from .checkpoint2_analysis import simulate_queue
from .compare_models import FOLLOW_UP
from .etl_blacklotus import read_prepared
from .optimize_blacklotus import MODEL_FEATURE_COLUMNS, WEAK_VENDOR, known_training_feedback
from .paths import OUTPUTS_DIR
from .validate_review_queue import WEEK, daily_rows, known_complaints, midnight, score_period, write_rows


def model_inputs(directory, train, base, mature):
    # Both functions come from the companion feature experiment. Import after selecting its checkout.
    from .contextual_velocity import contextual_percentiles
    from .velocity import SenderVelocity

    yield "base", base
    history = SenderVelocity()
    poisson = [history.observe(d.operation.sender, d.operation.event_at) for d in train]
    yield "poisson", np.column_stack((base, poisson))
    recent = base[:, MODEL_FEATURE_COLUMNS.index("sender_operations_5m")]
    yield "context", np.column_stack((base, contextual_percentiles(train, recent)))

    with duckdb.connect() as connection:
        rows = connection.execute("""
            SELECT record_id, coalesce(merchant_category, ''), coalesce(transaction_type, '')
            FROM read_parquet(?) WHERE split = 'train' AND NOT duplicate ORDER BY source_row
        """, [str(directory / "operations.parquet")]).fetchall()
    if [row[0] for row in rows] != [d.operation.record_id for d in train]:
        raise ValueError("Категории и оценки относятся к разным операциям")
    categories = np.asarray([row[1:] for row in rows])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(categories[:mature])
    yield "category_type", np.column_stack((base, encoder.transform(categories)))


def compare(directory, output_dir):
    records, matrices, complaints = read_prepared(directory)
    raw = records["train"]
    train = canonical_decisions(raw)
    days = [moscow_day(d.operation.received_at) for d in train]
    stop = moscow_day(raw[-1].received_at - FOLLOW_UP)
    start = stop - WEEK
    fit = bisect_left(days, start - WEEK)
    mature, _ = known_training_feedback(train, complaints, fit)
    quantile = 0.25  # Selected on the two earlier periods of the baseline queue experiment.
    summaries, days_by_model = [], []
    with threadpool_limits(limits=1):
        for model, matrix in model_inputs(directory, train, matrices["train"][WEAK_VENDOR], mature):
            period = score_period(raw, train, days, matrix, complaints, start, stop)
            fifo, priority = period.simulate(), period.simulate(quantile)
            linked = known_complaints(train, complaints, midnight(stop) + FOLLOW_UP)
            daily = daily_rows(period, {"fifo": fifo, "priority": priority}, linked, {})
            normal = period.calibration.normal
            reference = simulate_queue(period.originals, period.scores, normal, REVIEW_LIMIT, linked)
            for row in daily:
                if row["policy"] == "fifo":
                    control = reference.get(row["day_msk"], {})
                    for column, control_key in (("candidates", "candidates"), ("reviewed", "admitted"),
                                                ("reviewed_with_complaint", "admitted_with_complaint")):
                        if row[column] != control.get(control_key, 0):
                            raise ValueError(f"{model}, {row['day_msk']}: расхождение с исходной очередью")
                days_by_model.append({"model": model, **row})

            old, new = fifo.reviews.keys(), priority.reviews.keys()
            summaries.append(dict(
                model=model, start_msk=start, stop_exclusive_msk=stop, strict_quantile=quantile,
                normal_threshold=normal, strict_threshold=period.calibration.policy(quantile).strict,
                unique_with_complaint=len(linked.intersection(fifo.decisions)),
                fifo_reviewed=len(old), fifo_with_complaint=len(linked & old),
                priority_reviewed=len(new), priority_with_complaint=len(linked & new),
                reviewed_by_both=len(old & new), fifo_only=len(old - new), priority_only=len(new - old),
                complaints_lost=len(linked & (old - new)), complaints_gained=len(linked & (new - old)),
            ))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(output_dir / "model_summary.csv", summaries)
    write_rows(output_dir / "model_daily.csv", days_by_model)


if __name__ == "__main__":
    import blacklotus

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-repo", type=Path, required=True, help="Каталог ветки Lepridude-velocity-feature")
    parser.add_argument("--etl-dir", type=Path, default=OUTPUTS_DIR / "etl")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "queue-features")
    args = parser.parse_args()
    feature_package = args.feature_repo.resolve() / "blacklotus"
    if not all((feature_package / name).is_file() for name in ("velocity.py", "contextual_velocity.py")):
        parser.error("В указанном каталоге отсутствуют модули признаков ветки Lepridude-velocity-feature")
    blacklotus.__path__.append(str(feature_package))
    compare(args.etl_dir, args.output_dir)
