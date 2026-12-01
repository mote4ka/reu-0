"""Replay the checkpoint candidate to measure the cost of review and a scoring outage."""

import argparse
import csv
import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from .baseline import MSK, REVIEW_LIMIT, Replay, canonical_decisions, choose_threshold, load_vendor, moscow_day, read_rows
from .behavior_features import BehaviorHistory
from .compare_models import FOLLOW_UP, threshold_for_budget
from .optimize_blacklotus import WEAK_VENDOR, ExtendedHistory, known_training_feedback, read_features, weak_scores
from .paths import DATA_DIR, OUTPUTS_DIR
from .review_queue import AnalystQueue, Arrival, Policy, Status
from .validate_review_queue import WEEK, Period, calibrate, daily_rows, known_complaints, midnight
from .velocity import SenderVelocity
from .weak_label_submission import input_matrix, raw_categories


LOSS = 40_000
DELAY = 10_000
TARGETS = (10, 20, 40)


@dataclass(frozen=True)
class Scenario:
    fraud_with_complaint: float
    fraud_without_complaint: float
    prevented_share: float
    review_cost: float = 0

    def __post_init__(self):
        if not all(0 <= p <= 1 for p in (self.fraud_with_complaint, self.fraud_without_complaint,
                                          self.prevented_share)) or not 0 <= self.review_cost < math.inf:
            raise ValueError("Вероятности и предотвращённая доля должны быть в [0,1], стоимость неотрицательной")

    def amounts(self, reviewed, linked):
        if not 0 <= linked <= reviewed:
            raise ValueError("Количество жалоб превышает число проверок")
        fraud = linked * self.fraud_with_complaint + (reviewed - linked) * self.fraud_without_complaint
        avoided = fraud * LOSS * self.prevented_share
        delay = (reviewed - fraud) * DELAY
        service = reviewed * self.review_cost
        return dict(avoided_rub=round(avoided, 2), delay_rub=round(delay, 2), service_rub=round(service, 2),
                    net_rub=round(avoided - delay - service, 2))


SCENARIOS = {
    "low": Scenario(0.50, 0.01, 0.50),
    "middle": Scenario(0.80, 0.04, 1.00),
    "high": Scenario(1.00, 0.10, 1.00),
}


def outage_drill(originals, scores, calibration, rule_threshold, day, linked):
    """Compare admissions when the scorer is unavailable from 09:00 to 12:00 MSK."""
    forecast = calibration.forecast
    normal = calibration.policy(0.25)
    fallback = Policy(rule_threshold, None, forecast)
    stats = {}
    for mode in ("normal", "outage"):
        queue = AnalystQueue(normal)
        fallback_count = fallback_reviewed = retries = 0
        reviewed = []
        exhausted = None
        for decision, score in zip(originals, scores, strict=True):
            op = decision.operation
            local = op.received_at.astimezone(MSK)
            if local.date() != day:
                continue
            use_rules = mode == "outage" and 9 <= local.hour < 12
            queue.policy = fallback if use_rules else normal
            value = decision.score if use_rules else float(score)
            arrival = Arrival(op.record_id, op.record_id, op.received_at, value)
            admission = queue.offer(arrival)
            fallback_count += int(use_rules)
            if admission.status == Status.ADMITTED:
                reviewed.append(op.record_id)
                fallback_reviewed += int(use_rules)
                queue.take_next(op.received_at)
                if len(reviewed) == REVIEW_LIMIT:
                    exhausted = local.isoformat()
            # Redelivery includes an independently received Kafka row for the same payment.
            retry = Arrival("retry-" + op.record_id, op.record_id, op.received_at, value)
            if queue.offer(retry) is not admission:
                raise AssertionError("Повтор изменил сохранённое решение")
            retries += 1
        if not queue.decisions or len(reviewed) > REVIEW_LIMIT:
            raise ValueError("День проверки пуст или превышена квота")
        stats[mode] = dict(payments=len(queue.decisions), reviewed=len(reviewed),
                           over_limit=sum(d.status == Status.OVER_LIMIT for d in queue.decisions.values()),
                           reserved=sum(d.status == Status.RESERVED for d in queue.decisions.values()),
                           duplicate_retries=retries, linked_reviews=len(linked.intersection(reviewed)),
                           fallback_payments=fallback_count, fallback_reviewed=fallback_reviewed,
                           quota_exhausted=exhausted, reviewed_ids=set(reviewed))
    before = stats["normal"].pop("reviewed_ids")
    after = stats["outage"].pop("reviewed_ids")
    return dict(day=str(day), during_msk="09:00–12:00", rule_threshold=rule_threshold,
                normal_threshold=normal.normal, strict_threshold=normal.strict,
                replaced=len(before - after), added=len(after - before), **stats)


def arrival_delays(decisions):
    seconds = []
    for decision in decisions:
        op = decision.operation
        if op.event_time_status == "parsed":
            seconds.append((op.received_at - op.event_at).total_seconds())
    return dict(unique=len(decisions), valid_timestamps=len(seconds),
                invalid_or_future=len(decisions) - len(seconds),
                p95_seconds=round(float(np.quantile(seconds, .95)), 2) if seconds else None,
                over_5_minutes=sum(t > 300 for t in seconds), over_1_hour=sum(t > 3600 for t in seconds))


def backtest(data):
    replay_state = Replay(load_vendor(data / "vendor_scores.csv"))
    records, matrices = read_features(data / "train.csv", replay_state, ExtendedHistory())
    train = canonical_decisions(records)
    x = input_matrix(train, matrices[WEAK_VENDOR], SenderVelocity(), BehaviorHistory())
    categories = raw_categories(records)
    days = [moscow_day(d.operation.received_at) for d in train]
    stop = moscow_day(records[-1].received_at - FOLLOW_UP)
    complaints = list(read_rows(data / "complaints.csv"))
    rows = []
    daily = []
    for offset in range(5, 0, -1):
        start = stop - offset * WEEK
        fit, cut, end = [bisect_left(days, day) for day in (start - WEEK, start, start + WEEK)]
        if not 0 < fit < cut < end:
            raise ValueError("Для прогона нужны пять недель проверки и ранняя история")
        mature, y = known_training_feedback(train, complaints, fit)
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(categories[:mature])
        values = np.column_stack((x[:end], encoder.transform(categories[:end])))
        observed = np.isfinite(values[:mature]).any(axis=0)
        ref, scores = weak_scores(values[:mature, observed], y, values[fit:cut, observed], values[cut:end, observed])
        period = train[cut:end]
        arrivals = [Arrival(d.operation.record_id, d.operation.record_id, d.operation.received_at, float(s))
                    for d, s in zip(period, scores, strict=True)]
        linked = known_complaints(train, complaints, midnight(start + WEEK) + FOLLOW_UP)
        for target in TARGETS:
            threshold = threshold_for_budget(ref, WEEK.days, limit=target)
            calibration = calibrate(train[fit:cut], ref, start, threshold)
            window = Period(start, start + WEEK, calibration, period, scores, arrivals)
            runs = daily_rows(window, {target: window.simulate(0.25)}, linked, {})
            daily.extend(dict(day=r["day_msk"], target=target, unique=r["unique_operations"],
                              candidates=r["candidates"], reviewed=r["reviewed"], reserved=r["skipped_under_load"],
                              over_limit=r["over_limit"], linked=r["reviewed_with_complaint"],
                              quota_exhausted=r["quota_exhausted_msk"]) for r in runs)
            rows.append(dict(start=str(start), target=target, normal=threshold, strict=calibration.policy(0.25).strict,
                             candidates=sum(r["candidates"] for r in runs), reviewed=sum(r["reviewed"] for r in runs),
                             reserved=sum(r["skipped_under_load"] for r in runs),
                             over_limit=sum(r["over_limit"] for r in runs),
                             complaints=sum(r["reviewed_with_complaint"] for r in runs),
                             max_daily=max(r["reviewed"] for r in runs)))
            if offset == 1 and target == REVIEW_LIMIT:
                drill = outage_drill(period, scores, calibration, choose_threshold(train[fit:cut]),
                                     start + timedelta(days=5), linked)
    return rows, daily, drill, arrival_delays(period)


def project_totals(scenario, period, target):
    reviews = sum(r["reviewed"] for r in period if r["target"] == target)
    linked = sum(r["complaints"] for r in period if r["target"] == target)
    return dict(reviewed=reviews, linked=linked, **scenario.amounts(reviews, linked))


def economic_selection(rows):
    weeks = sorted({row["start"] for row in rows})
    # Outcomes of week four have not matured when week five begins.
    development = [r for r in rows if r["start"] in weeks[:3]]
    control = [r for r in rows if r["start"] == weeks[-1]]
    evaluations = {}
    for name, scenario in SCENARIOS.items():
        alternatives = [dict(target=target, development=project_totals(scenario, development, target),
                             control=project_totals(scenario, control, target)) for target in (0, *TARGETS)]
        selected = max(alternatives, key=lambda a: (a["development"]["net_rub"], -a["target"]))
        evaluations[name] = dict(assumptions=vars(scenario), selected_target=selected["target"],
                                 alternatives=alternatives)
    return dict(development_weeks=weeks[:3], gap_week=weeks[-2], control_week=weeks[-1], scenarios=evaluations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "checkpoint-decisions")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        weeks, daily, drill, delays = backtest(args.data_dir)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temp:
        staged = Path(temp) / "report"
        staged.mkdir()
        for name, records in (("thresholds.csv", weeks), ("daily.csv", daily)):
            with (staged / name).open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=records[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
        report = dict(loss_rub=LOSS, honest_delay_rub=DELAY, daily_limit=REVIEW_LIMIT,
                      economics=economic_selection(weeks), outage=drill, control_week_arrival_delays=delays)
        (staged / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.output_dir.exists():
            for expected in staged.iterdir():
                saved = args.output_dir / expected.name
                if not saved.is_file() or saved.read_bytes() != expected.read_bytes():
                    parser.error(f"Результаты отличаются от {saved}. Укажите новый --output-dir.")
        else:
            staged.rename(args.output_dir)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
