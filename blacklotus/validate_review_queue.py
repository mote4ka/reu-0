"""Replay the same boosting scores through FIFO and priority review queues."""

import argparse
import csv
import json
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import Decision, MSK, REVIEW_LIMIT, canonical_decisions, link_complaint_rows, moscow_day
from .checkpoint2_analysis import simulate_queue
from .compare_models import FOLD_DAYS, FOLLOW_UP, threshold_for_budget
from .etl_blacklotus import read_prepared, sha256
from .optimize_blacklotus import WEAK_HISTORY, WEAK_VENDOR, known_training_feedback, weak_scores
from .paths import OUTPUTS_DIR
from .review_queue import Arrival, LoadForecast, Policy, Status, replay


DAY = timedelta(days=1)
WEEK = timedelta(days=FOLD_DAYS)
STRICT_QUANTILES = (0.25, 0.50, 0.75)
REVIEW_GROUPS = {(True, True): "both", (True, False): "fifo_only",
                 (False, True): "priority_only", (False, False): "neither"}


def calendar_days(start, stop):
    return [start + i * DAY for i in range((stop - start).days)]


def midnight(day):
    return datetime.combine(day, time.min, tzinfo=MSK)


@dataclass(slots=True)
class Calibration:
    normal: float
    candidates: np.ndarray
    forecast: LoadForecast

    def policy(self, quantile=None):
        strict = None
        if quantile is not None:
            strict = (float(np.quantile(self.candidates, quantile, method="higher"))
                      if len(self.candidates) else self.normal)
            strict = max(strict, float(np.nextafter(self.normal, np.inf)))
        return Policy(self.normal, strict, self.forecast)


def calibrate(previous_week, reference, start, normal):
    times = {day: [] for day in calendar_days(start - WEEK, start)}
    for decision, score in zip(previous_week, reference, strict=True):
        if score >= normal:
            local = decision.operation.received_at.astimezone(MSK)
            times[local.date()].append(local.time())
    forecast = LoadForecast(tuple(tuple(entries) for entries in times.values()))
    return Calibration(float(normal), reference[reference >= normal], forecast)


@dataclass(slots=True)
class Period:
    start: date
    stop: date
    calibration: Calibration
    originals: list[Decision]
    scores: np.ndarray
    arrivals: list[Arrival]
    opening: Calibration | None = None
    switch_id: str | None = None

    def simulate(self, quantile=None):
        policy = self.calibration.policy(quantile)
        if self.opening is None:
            return replay(self.arrivals, policy)
        return replay(self.arrivals, self.opening.policy(quantile), switch_on=(self.switch_id, policy))


def score_period(records, canonical, days, matrix, complaints, start, stop, *, train_count=None, split_at=None):
    """Share one fit and one set of scores between policies, including any intraday train/test handover."""
    cal_start = start - WEEK
    history, first, end = (bisect_left(days, day) for day in (cal_start, start, stop))
    if days[0] >= cal_start or not 0 < history < first < end:
        raise ValueError(f"Недостаточно данных до и после калибровки для периода {start}")
    fit, reference_end = history, first
    if train_count is not None:
        if not 0 < train_count <= end:
            raise ValueError("Граница train/test выходит за пределы данных для скоринга")
        # Match predict_candidate's exact training split and ordinary threshold, including the partial final train day.
        fit = bisect_left(days, days[train_count - 1] - timedelta(days=FOLD_DAYS - 1))
        reference_end = train_count
    reference_start = min(history, fit)
    mature, labels = known_training_feedback(canonical, complaints, fit)
    reference, scores = weak_scores(matrix[:mature], labels, matrix[reference_start:reference_end], matrix[first:end])
    week_scores = reference[history - reference_start:first - reference_start]
    reference_days = FOLD_DAYS if train_count is None else len(set(days[fit:reference_end]))
    normal = threshold_for_budget(reference[fit - reference_start:], reference_days)
    previous_week = canonical[history:first]
    calibration = calibrate(previous_week, week_scores, start, normal)
    originals = canonical[first:end]
    score_by_id = {d.operation.record_id: float(score) for d, score in zip(originals, scores, strict=True)}
    # Cohorts belong to the first arrival. A copy on a later day inherits the original decision.
    arrivals = []
    switch_id = None
    for i, record in enumerate(records):
        key = record.decision.operation.record_id
        if key in score_by_id:
            if split_at is not None and i >= split_at and switch_id is None:
                switch_id = record.record_id
            arrivals.append(Arrival(record.record_id, key, record.received_at, score_by_id[key]))
    opening = None
    if train_count is not None and first < train_count:
        # Until the first test delivery, the bookings must reflect only the information available that morning.
        morning_normal = threshold_for_budget(week_scores, FOLD_DAYS)
        opening = calibrate(previous_week, week_scores, start, morning_normal)
        if switch_id is None:
            calibration, opening = opening, None
    return Period(start, stop, calibration, originals, scores, arrivals, opening, switch_id)


def known_complaints(canonical, rows, cutoff):
    end = bisect_left(canonical, cutoff, key=lambda decision: decision.operation.received_at)
    return link_complaint_rows(rows, canonical[:end], cutoff, follow_up=FOLLOW_UP)[0]


def select_strictness(periods, canonical, complaints, cutoff):
    if any(midnight(p.stop) + FOLLOW_UP > cutoff for p in periods):
        raise ValueError("Окно жалоб для выбора строгого порога ещё открыто")
    # Freeze all simulated choices before looking up the historical outcomes.
    variants = {q: [p.simulate(q) for p in periods] for q in (None, *STRICT_QUANTILES)}
    linked = known_complaints(canonical, complaints, cutoff)
    results = []
    for quantile, runs in variants.items():
        reviewed = sum(len(run.reviews) for run in runs)
        hits = sum(len(linked.intersection(run.reviews)) for run in runs)
        results.append(dict(quantile=quantile, reviewed=reviewed, with_complaint=hits))
    best = max((row for row in results if row["quantile"] is not None),
               key=lambda row: (row["with_complaint"], row["reviewed"], -row["quantile"]))
    return best["quantile"], results


def daily_rows(period, results, linked, split_by_id):
    rows = []
    for name, result in results.items():
        counts = {day: Counter() for day in calendar_days(period.start, period.stop)}
        exhausted = {}
        for key, decision in result.decisions.items():
            arrival = decision.original
            day = moscow_day(arrival.received_at)
            day_counts = counts[day]
            day_counts["unique"] += 1
            day_counts[decision.status] += 1
            if linked is not None and key in linked:
                day_counts["complaints"] += 1
                day_counts["reviewed_with_complaint"] += key in result.reviews
            if key in result.reviews:
                day_counts["reviewed"] += 1
                if decision.places_before == 1:
                    exhausted[day] = arrival.received_at.astimezone(MSK).isoformat()
                if linked is None and split_by_id[key] == "train":
                    day_counts["warmup_reviewed"] += 1
        for day, c in counts.items():
            if not c["reviewed"] == c[Status.ADMITTED] <= REVIEW_LIMIT:
                raise ValueError(f"{day} · число выданных проверок расходится с приёмом в очередь или квотой")
            rows.append(dict(
                day_msk=day, policy=name, unique_operations=c["unique"], candidates=c["unique"] - c[Status.BELOW],
                reviewed=c["reviewed"], unused=REVIEW_LIMIT - c["reviewed"],
                skipped_under_load=c[Status.RESERVED], over_limit=c[Status.OVER_LIMIT],
                complaints_total=c["complaints"] if linked is not None else None,
                reviewed_with_complaint=c["reviewed_with_complaint"] if linked is not None else None,
                quota_exhausted_msk=exhausted.get(day), warmup_reviewed=c["warmup_reviewed"],
            ))
    return sorted(rows, key=lambda row: (row["day_msk"], row["policy"]))


def detail_rows(period, fifo, priority, linked, split_by_id, *, use_vendor):
    originals = {d.operation.record_id: d for d in period.originals}
    for arrival in period.arrivals:
        key = arrival.canonical_id
        original = originals[key]
        op, features = original.operation, original.features
        before, after = fifo.decisions[key], priority.decisions[key]
        old, new = fifo.reviews.get(key), priority.reviews.get(key)
        yield dict(
            split=split_by_id[arrival.record_id], record_id=arrival.record_id, canonical_id=key,
            received_msk=arrival.received_at.astimezone(MSK).isoformat(),
            original_received_msk=after.original.received_at.astimezone(MSK).isoformat(),
            duplicate=int(key != arrival.record_id), score=arrival.score, normal_threshold=before.threshold,
            amount_rub=op.amount_rub, balance_share=features.balance_share,
            sender_operations_15m=features.sender_15m if op.sender else None, channel=op.channel,
            model_uses_vendor=int(use_vendor), vendor_score_at_arrival=features.vendor_score,
            vendor_scored_msk=(features.vendor_scored_at.astimezone(MSK).isoformat()
                               if features.vendor_scored_at else None),
            fifo_status=before.status, priority_status=after.status,
            fifo_payment_action=before.payment_action, priority_payment_action=after.payment_action,
            review_group=REVIEW_GROUPS[old is not None, new is not None],
            fifo_places_before=before.places_before, priority_places_before=after.places_before,
            expected_after=after.expected_after, applied_priority_threshold=after.threshold,
            fifo_review_rank=old.rank if old else None, priority_review_rank=new.rank if new else None,
            fifo_taken_msk=old.taken_at.isoformat() if old else None,
            priority_taken_msk=new.taken_at.isoformat() if new else None,
            linked_complaint=int(key in linked) if linked is not None else None,
        )


def write_rows(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def report_period(directory, name, period, quantile, results, linked, split_by_id, *, use_vendor):
    daily = daily_rows(period, results, linked, split_by_id)
    fifo_rows = [row for row in daily if row["policy"] == "fifo"]
    # Check against the original daily_reviews, independently of our replay's individual decisions.
    thresholds = np.full(len(period.scores), period.calibration.normal)
    if period.opening is not None:
        morning = [split_by_id[d.operation.record_id] == "train" for d in period.originals]
        thresholds[morning] = period.opening.normal
    control = simulate_queue(period.originals, period.scores >= thresholds, 1, REVIEW_LIMIT, linked or set())
    for row in fifo_rows:
        old = control.get(row["day_msk"], Counter())
        for field, expected in (("admitted", "reviewed"), ("candidates", "candidates"), ("overflow", "over_limit")):
            if old[field] != row[expected]:
                raise ValueError(f"Расхождение с контрольной очередью {row['day_msk']} · {field}")
        if linked is not None and old["admitted_with_complaint"] != row["reviewed_with_complaint"]:
            raise ValueError("Расхождение по жалобам в контрольной очереди")

    peak = max(fifo_rows, key=lambda row: row["candidates"])["day_msk"]
    write_rows(directory / f"{name}_daily.csv", daily)
    details = detail_rows(period, results["fifo"], results["priority"], linked, split_by_id, use_vendor=use_vendor)
    first = next(details)
    with (
        (directory / f"{name}_decisions.csv").open("w", encoding="utf-8", newline="") as full,
        (directory / f"{name}_peak.csv").open("w", encoding="utf-8", newline="") as sample,
    ):
        full_writer = csv.DictWriter(full, fieldnames=first.keys())
        sample_writer = csv.DictWriter(sample, fieldnames=first.keys())
        full_writer.writeheader()
        sample_writer.writeheader()
        for row in chain((first,), details):
            full_writer.writerow(row)
            if (not row["duplicate"] and row["fifo_status"] != Status.BELOW
                    and moscow_day(results["fifo"].decisions[row["canonical_id"]].original.received_at) == peak):
                sample_writer.writerow(row)

    for policy in results:
        subset = [row for row in daily if row["policy"] == policy]
        reviewed = sum(r["reviewed"] for r in subset)
        hits = sum(r["reviewed_with_complaint"] for r in subset) if linked is not None else "—"
        print(f"{name} · {policy} · проверок {reviewed} · с жалобой {hits}")
    return dict(
        start=str(period.start), stop_exclusive=str(period.stop), forecast_history_start=str(period.start - WEEK),
        normal=period.calibration.normal, strict=period.calibration.policy(quantile).strict, peak_day=str(peak),
        opening_normal=period.opening.normal if period.opening else None,
        opening_strict=period.opening.policy(quantile).strict if period.opening else None,
        switch_record_id=period.switch_id,
        median_remaining_at_local_hour={f"{h:02d}:00": period.calibration.forecast.expected_after(time(h))
                                        for h in range(24)},
    )


def compare(etl_dir, output_dir, *, use_vendor=True):
    model = WEAK_VENDOR if use_vendor else WEAK_HISTORY
    splits, matrices, complaints = read_prepared(etl_dir)
    records = splits["train"] + splits["test"]
    canonical = canonical_decisions(records)
    days = [moscow_day(d.operation.received_at) for d in canonical]
    matrix = np.vstack((matrices["train"][model], matrices["test"][model]))
    split_by_id = {record.record_id: split for split, rows in splits.items() for record in rows}

    def period(start, stop, *, test_stream=False):
        return score_period(records, canonical, days, matrix, complaints, start, stop,
                            train_count=len(matrices["train"][model]) if test_stream else None,
                            split_at=len(splits["train"]) if test_stream else None)

    train_end = splits["train"][-1].received_at
    holdout_stop = moscow_day(train_end - FOLLOW_UP)
    holdout_start = holdout_stop - WEEK
    dev_stop = holdout_start - FOLLOW_UP
    first_test = splits["test"][0].received_at
    test_end = splits["test"][-1].received_at
    with threadpool_limits(limits=1):
        dev = [period(dev_stop - 2 * WEEK, dev_stop - WEEK), period(dev_stop - WEEK, dev_stop)]
        quantile, candidates = select_strictness(dev, canonical, complaints, midnight(holdout_start))
        validation = period(holdout_start, holdout_stop)
        test = period(moscow_day(first_test), moscow_day(test_end) + DAY, test_stream=True)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".review-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "report"
        staging.mkdir()
        metadata = dict(
            model=model, limit=REVIEW_LIMIT, timezone="Europe/Moscow", strict_quantile=quantile, tuning=candidates,
            tuning_periods=[[str(p.start), str(p.stop)] for p in dev],
            tuning_feedback_cutoff=midnight(holdout_start).isoformat(),
            validation_feedback_cutoff=(midnight(holdout_stop) + FOLLOW_UP).isoformat(),
            first_test_received_msk=first_test.astimezone(MSK).isoformat(),
            last_test_received_msk=test_end.astimezone(MSK).isoformat(),
            etl_manifest_sha256=sha256(etl_dir / "manifest.json"),
        )
        for name, data in (("validation", validation), ("test", test)):
            results = {"fifo": data.simulate(), "priority": data.simulate(quantile)}
            linked = None
            if name == "validation":
                linked = known_complaints(canonical, complaints, midnight(holdout_stop) + FOLLOW_UP)
            metadata[name] = report_period(staging, name, data, quantile, results, linked, split_by_id, use_vendor=use_vendor)
        manifest = staging / "experiment.json"
        metadata["files"] = {p.name: sha256(p) for p in sorted(staging.glob("*.csv"))}
        manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            staging.rename(output_dir)
        except OSError:
            if not output_dir.is_dir():
                raise
            existing = output_dir / manifest.name
            if not existing.is_file() or existing.read_bytes() != manifest.read_bytes():
                raise FileExistsError("В папке уже есть другой результат. Укажите новый --output-dir") from None
            for name, digest in metadata["files"].items():
                if sha256(output_dir / name) != digest:
                    raise ValueError(f"Контрольная сумма сохранённого {name} изменилась") from None
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etl-dir", type=Path, default=OUTPUTS_DIR / "etl")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "analyst-queue")
    parser.add_argument("--without-vendor", action="store_true", help="Обучить и проверить модель на собственных признаках")
    args = parser.parse_args()
    compare(args.etl_dir, args.output_dir, use_vendor=not args.without_vendor)
