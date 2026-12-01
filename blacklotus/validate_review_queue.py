"""Compare FIFO and priority review using the same model scores."""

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

from combined_model import score_ensemble
from compare_models import collect_model_data

from .baseline import Decision, MSK, REVIEW_LIMIT, Replay, canonical_decisions, link_complaint_rows, moscow_day
from .checkpoint2_analysis import simulate_queue
from .compare_models import FOLD_DAYS, FOLLOW_UP, threshold_for_budget
from .etl_blacklotus import read_manifest, read_prepared, sha256, snapshot_files
from .optimize_blacklotus import WEAK_HISTORY, WEAK_VENDOR, known_training_feedback, weak_scores
from .paths import DATA_DIR, OUTPUTS_DIR
from .review_queue import Arrival, LoadForecast, Policy, Status, replay


DAY = timedelta(days=1)
WEEK = timedelta(days=FOLD_DAYS)
STRICT_QUANTILES = (0.25, 0.50, 0.75)
ENSEMBLE = "Ансамбль 80/20"
SCENARIOS = (0.0, 0.10, 0.20)
MISSED_FRAUD_COST = 40_000
FALSE_HOLD_COST = 10_000
REVIEW_GROUPS = {(True, True): "both", (True, False): "fifo_only",
                 (False, True): "priority_only", (False, False): "neither"}


class InsufficientFeedback(ValueError):
    """A historical model could not have been trained by its cutoff."""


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
    submission_scores: dict[str, float] | None = None

    def simulate(self, quantile=None):
        policy = self.calibration.policy(quantile)
        if self.opening is None:
            return replay(self.arrivals, policy)
        return replay(self.arrivals, self.opening.policy(quantile), switch_on=(self.switch_id, policy))


def score_period(records, canonical, days, scorer, start, stop, *, train_count=None, split_at=None):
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
    reference, scores = scorer(fit, slice(reference_start, reference_end), slice(first, end))
    reference_days = FOLD_DAYS if train_count is None else len(set(days[fit:reference_end]))
    normal = threshold_for_budget(reference[fit - reference_start:], reference_days)
    previous_week = canonical[history:first]
    week_scores = reference[history - reference_start:first - reference_start]
    calibration = calibrate(previous_week, week_scores, start, normal)
    originals = canonical[first:end]
    keys = [d.operation.record_id for d in originals]
    submission_scores = dict(zip(keys, map(float, scores), strict=True)) if train_count is not None else None
    opening = None
    if train_count is not None and first < train_count:
        # Before the first test delivery, both the scores and threshold must be causal.
        opening_reference, opening_scores = scorer(history, slice(history, first), slice(first, train_count))
        opening = calibrate(previous_week, opening_reference, start,
                            threshold_for_budget(opening_reference, FOLD_DAYS))
        scores = np.concatenate((opening_scores, scores[train_count - first:]))

    score_by_id = dict(zip(keys, map(float, scores), strict=True))
    arrivals = []
    switch_id = None
    for i, record in enumerate(records):
        key = record.decision.operation.record_id
        if key in score_by_id:
            if split_at is not None and i >= split_at and switch_id is None:
                switch_id = record.record_id
            arrivals.append(Arrival(record.record_id, key, record.received_at, score_by_id[key]))
    if opening is not None and switch_id is None:
        calibration, opening = opening, None
    return Period(start, stop, calibration, originals, scores, arrivals, opening, switch_id, submission_scores)


def known_complaints(canonical, rows, cutoff):
    end = bisect_left(canonical, cutoff, key=lambda decision: decision.operation.received_at)
    return link_complaint_rows(rows, canonical[:end], cutoff, follow_up=FOLLOW_UP)[0]


def net_value(reviewed, with_complaint, assumed_unreported):
    fraud = with_complaint + (reviewed - with_complaint) * assumed_unreported
    return round(fraud * MISSED_FRAUD_COST - (reviewed - fraud) * FALSE_HOLD_COST, 2)


def summarize_reviews(runs, linked):
    reviewed = sum(len(run.reviews) for run in runs)
    hits = sum(len(linked.intersection(run.reviews)) for run in runs)
    values = {str(rate): net_value(reviewed, hits, rate) for rate in SCENARIOS}
    return dict(reviewed=reviewed, with_complaint=hits, scenario_value_rub=values)


def select_strictness(periods, canonical, complaints, cutoff, assumed_unreported=None):
    if not periods:
        return None, []
    if any(midnight(p.stop) + FOLLOW_UP > cutoff for p in periods):
        raise ValueError("Окно жалоб для выбора строгого порога ещё открыто")
    # Freeze all simulated choices before looking up the historical outcomes.
    variants = {q: [p.simulate(q) for p in periods] for q in (None, *STRICT_QUANTILES)}
    linked = known_complaints(canonical, complaints, cutoff)
    results = [dict(quantile=q, **summarize_reviews(runs, linked)) for q, runs in variants.items()]
    if assumed_unreported is None:
        best = max(results, key=lambda row: row["with_complaint"])
    else:
        best = max(results, key=lambda row: (
            row["scenario_value_rub"][str(assumed_unreported)], row["with_complaint"],
        ))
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


def detail_rows(period, fifo, priority, linked, split_by_id, *, model):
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
            model=model, above_normal_threshold=int(arrival.score >= before.threshold),
            submission_is_fraud=(int(period.submission_scores[key] >= period.calibration.normal)
                                 if model == ENSEMBLE and split_by_id[arrival.record_id] == "test" else None),
            model_uses_vendor=int(model == WEAK_VENDOR), vendor_score_at_arrival=features.vendor_score,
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


def report_period(directory, name, period, quantile, results, linked, split_by_id, *, model):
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
    details = detail_rows(period, results["fifo"], results["priority"], linked, split_by_id, model=model)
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


def compare(etl_dir, output_dir, *, model=ENSEMBLE, data_dir=DATA_DIR, assumed_unreported=None,
            training_follow_up=FOLLOW_UP, unlabeled_weight=1.0):
    splits, matrices, complaints = read_prepared(etl_dir)
    records = splits["train"] + splits["test"]
    canonical = canonical_decisions(records)
    days = [moscow_day(d.operation.received_at) for d in canonical]
    split_by_id = {record.record_id: split for split, rows in splits.items() for record in rows}

    if model == ENSEMBLE:
        filenames = ("train.csv", "test.csv")
        manifest = read_manifest(etl_dir)
        if snapshot_files(data_dir, filenames) != {name: manifest["inputs"][name] for name in filenames}:
            raise ValueError("train.csv и test.csv должны совпадать с входами снимка ETL")
        source_replay = Replay({})
        _, train_features = collect_model_data(data_dir / "train.csv", source_replay)
        _, test_features = collect_model_data(data_dir / "test.csv", source_replay)
        features = {name: np.vstack((train_features[name], test_features[name])) for name in train_features}

        def scorer(fit, reference, evaluation):
            earlier = slice(reference.start, fit)
            inputs = {name: np.concatenate((matrix[earlier], matrix[evaluation])) for name, matrix in features.items()}
            ref, values = score_ensemble(features, slice(0, fit), slice(fit, reference.stop), inputs)
            before_fit = fit - reference.start
            # The morning threshold can need scores for an extra day before the submission reference.
            return np.concatenate((values[:before_fit], ref)), values[before_fit:]

    else:
        matrix = np.vstack((matrices["train"][model], matrices["test"][model]))

        def scorer(fit, reference, evaluation):
            mature, labels = known_training_feedback(canonical, complaints, fit, follow_up=training_follow_up)
            if not labels.any() or labels.all():
                raise InsufficientFeedback(f"На {days[fit]} недостаточно известных жалоб для обучения")
            return weak_scores(matrix[:mature], labels, matrix[reference], matrix[evaluation],
                               unlabeled_weight=unlabeled_weight)

    def period(start, stop, *, test_stream=False):
        return score_period(records, canonical, days, scorer, start, stop,
                            train_count=len(matrices["train"][WEAK_HISTORY]) if test_stream else None,
                            split_at=len(splits["train"]) if test_stream else None)

    train_end = splits["train"][-1].received_at
    holdout_stop = moscow_day(train_end - FOLLOW_UP)
    first_test = splits["test"][0].received_at
    test_end = splits["test"][-1].received_at
    weekly = []
    with threadpool_limits(limits=1):
        for offset in (2, 1, 0):
            stop = holdout_stop - offset * WEEK
            start = stop - WEEK
            dev_stop = start - FOLLOW_UP
            dev = []
            for dev_start in (dev_stop - 2 * WEEK, dev_stop - WEEK):
                try:
                    dev.append(period(dev_start, dev_start + WEEK))
                except InsufficientFeedback as error:
                    print(f"Калибровка {dev_start} пропущена. {error}")
            quantile, candidates = select_strictness(dev, canonical, complaints, midnight(start), assumed_unreported)
            validation = period(start, stop)
            linked = known_complaints(canonical, complaints, midnight(stop) + FOLLOW_UP)
            validation_results = {"fifo": validation.simulate(), "priority": validation.simulate(quantile)}
            for policy, run in validation_results.items():
                by_day = Counter(moscow_day(run.decisions[key].original.received_at) for key in run.reviews)
                statuses = Counter(decision.status for decision in run.decisions.values())
                total_complaints = sum(d.operation.record_id in linked for d in validation.originals)
                weekly.append(dict(start=start, stop_exclusive=stop, policy=policy,
                                   strict_quantile=quantile if policy == "priority" else None, tuning_weeks=len(dev),
                                   total_complaints=total_complaints,
                                   peak_daily_reviews=max(by_day.values(), default=0),
                                   over_limit=statuses[Status.OVER_LIMIT], reserved=statuses[Status.RESERVED],
                                   **summarize_reviews([run], linked)))
        test = period(moscow_day(first_test), moscow_day(test_end) + DAY, test_stream=True)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".review-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "report"
        staging.mkdir()
        metadata = dict(
            model=model, limit=REVIEW_LIMIT, timezone="Europe/Moscow", strict_quantile=quantile, tuning=candidates,
            tuning_periods=[[str(p.start), str(p.stop)] for p in dev],
            tuning_feedback_cutoff=midnight(validation.start).isoformat(),
            assumed_unreported=assumed_unreported, missed_fraud_cost_rub=MISSED_FRAUD_COST,
            false_hold_cost_rub=FALSE_HOLD_COST,
            training_follow_up_hours=training_follow_up.total_seconds() / 3600 if model != ENSEMBLE else None,
            unlabeled_weight=unlabeled_weight if model != ENSEMBLE else None,
            validation_feedback_cutoff=(midnight(holdout_stop) + FOLLOW_UP).isoformat(),
            first_test_received_msk=first_test.astimezone(MSK).isoformat(),
            last_test_received_msk=test_end.astimezone(MSK).isoformat(),
            etl_manifest_sha256=sha256(etl_dir / "manifest.json"),
        )
        write_rows(staging / "weekly.csv", (
            {**{key: value for key, value in row.items() if key != "scenario_value_rub"},
             **{f"net_rub_at_{rate}": value for rate, value in row["scenario_value_rub"].items()}}
            for row in weekly
        ))
        metadata["validation"] = report_period(staging, "validation", validation, quantile,
                                               validation_results, linked, split_by_id, model=model)
        test_results = {"fifo": test.simulate(), "priority": test.simulate(quantile)}
        metadata["test"] = report_period(staging, "test", test, quantile, test_results, None, split_by_id, model=model)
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
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--boosting", action="store_true", help="Проверить бустинг с оценкой вендора")
    models.add_argument("--without-vendor", action="store_true", help="Проверить бустинг на собственных признаках")
    parser.add_argument("--assumed-unreported", type=float, choices=SCENARIOS,
                        help="Выбирать политику по сценарию ожидаемых потерь")
    parser.add_argument("--training-follow-up-hours", type=int, choices=(24, 48, 72), default=72)
    parser.add_argument("--unlabeled-weight", type=float, choices=(0.25, 0.5, 1.0), default=1.0)
    args = parser.parse_args()
    model = WEAK_VENDOR if args.boosting else WEAK_HISTORY if args.without_vendor else ENSEMBLE
    if model == ENSEMBLE and (args.training_follow_up_hours != 72 or args.unlabeled_weight != 1.0):
        parser.error("Окно обучения и вес неразмеченных доступны для бустинга")
    compare(args.etl_dir, args.output_dir, model=model, data_dir=args.data_dir,
            assumed_unreported=args.assumed_unreported, training_follow_up=timedelta(hours=args.training_follow_up_hours),
            unlabeled_weight=args.unlabeled_weight)
