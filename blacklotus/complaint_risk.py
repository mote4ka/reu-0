"""Out-of-time calibration for the probability of a linked complaint within 72 hours."""

import argparse
import csv
from bisect import bisect_left
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .baseline import moscow_day, read_rows
from .compare_models import FOLLOW_UP, threshold_for_budget
from .multilayer import COLD_TARGET_RATE, fold_scores, load_data, submission_split
from .paths import DATA_DIR, OUTPUTS_DIR
from .review_queue import Arrival, replay
from .validate_review_queue import WEEK, calibrate, known_complaints, midnight


MODEL = "hist_context_cold"
BANDS = (0., .001, .005, .01, .05, .2, np.inf)


def log_odds(scores):
    p = np.clip(scores, 1e-12, 1 - 1e-12)
    return (np.log(p) - np.log1p(-p)).reshape(-1, 1)


def complaint_labels(decisions, linked):
    return np.array([d.operation.record_id in linked for d in decisions], dtype=bool)


def fit_calibrator(previous, reference, known_at_cutoff, cutoff):
    mature = bisect_left(previous, cutoff - FOLLOW_UP, key=lambda d: d.operation.received_at)
    y = complaint_labels(previous[:mature], known_at_cutoff)
    if not len(y) or y.all() or not y.any():
        raise ValueError(f"Недостаточно дозревших наблюдений двух классов перед {cutoff}")
    model = LogisticRegression(C=1., max_iter=500).fit(log_odds(reference[:mature]), y)
    return model, y


def summarize(raw, probability, labels, mask, prior):
    p, score, y = probability[mask], raw[mask], labels[mask]
    return dict(operations=len(y), raw_expected=float(score.sum()), expected=float(p.sum()),
                observed=int(y.sum()), raw_brier=float(np.mean((score - y) ** 2)) if len(y) else None,
                brier=float(np.mean((p - y) ** 2)) if len(y) else None,
                prior_brier=float(np.mean((prior - y) ** 2)) if len(y) else None)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(data_dir, output):
    data = load_data(data_dir, include_test=True)
    train = data.decisions[:data.train_count]
    complaints = list(read_rows(data_dir / "complaints.csv"))
    dates = [moscow_day(d.operation.received_at) for d in train]
    stop = moscow_day(data.train_end - FOLLOW_UP)
    weekly, bands = [], []
    for offset in (5, 4, 2, 1):
        start = stop - offset * WEEK
        fit, cut, end = [bisect_left(dates, d) for d in (start - WEEK, start, start + WEEK)]
        if not 0 < fit < cut < end:
            raise ValueError(f"Недостаточно данных до {start}")
        previous, current = train[fit:cut], train[cut:end]
        ref, raw = fold_scores(data, complaints, fit, cut, np.arange(cut, end), [MODEL])[MODEL]
        as_of = midnight(start)
        model, past_labels = fit_calibrator(previous, ref, known_complaints(train, complaints, as_of), as_of)
        p = model.predict_proba(log_odds(raw))[:, 1]
        normal = threshold_for_budget(ref, WEEK.days, target_rate=COLD_TARGET_RATE)
        candidates = raw >= normal
        queue_policy = calibrate(previous, ref, start, normal).policy(.25)
        arrivals = [Arrival(d.operation.record_id, d.operation.record_id, d.operation.received_at, float(s))
                    for d, s in zip(current, raw, strict=True)]
        reviewed = replay(arrivals, queue_policy).reviews
        # Join the validation outcomes only after computing the probabilities and the actual queue.
        labels = complaint_labels(current, known_complaints(train, complaints, midnight(start + WEEK) + FOLLOW_UP))
        converted = threshold_for_budget(model.predict_proba(log_odds(ref))[:, 1], WEEK.days,
                                         target_rate=COLD_TARGET_RATE)
        meta = dict(start=str(start), calibration_size=len(past_labels), calibration_cases=int(past_labels.sum()),
                    slope=float(model.coef_[0, 0]), intercept=float(model.intercept_[0]),
                    changed_candidate_flags=int(np.count_nonzero(candidates != (p >= converted))))
        for name, mask in (("all", np.ones(len(raw), dtype=bool)), ("candidate", candidates),
                           ("review", complaint_labels(current, reviewed))):
            weekly.append(dict(**meta, group=name, **summarize(raw, p, labels, mask, past_labels.mean())))
        for lo, hi in zip(BANDS, BANDS[1:]):
            bands.append(dict(start=str(start), lower=lo, upper=min(hi, 1.),
                              **summarize(raw, p, labels, (p >= lo) & (p < hi), past_labels.mean())))

    fit, cut, evaluation, _, cal_days = submission_split(data)
    ref, raw = fold_scores(data, complaints, fit, cut, evaluation, [MODEL])[MODEL]
    model, matured = fit_calibrator(train[fit:cut], ref, known_complaints(train, complaints, data.train_end),
                                    data.train_end)
    p = model.predict_proba(log_odds(raw))[:, 1]
    flags = raw >= threshold_for_budget(ref, cal_days, target_rate=COLD_TARGET_RATE)
    # Forecast only on first-time decisions. A redelivery of a train payment has no new complaint window.
    new = evaluation >= cut
    test_dates = np.array([moscow_day(data.decisions[i].operation.received_at) for i in evaluation])
    forecast = []
    for day in sorted(set(test_dates[new])):
        for group, mask in (("all", new & (test_dates == day)), ("candidate", new & (test_dates == day) & flags)):
            forecast.append(dict(day=str(day), group=group, operations=int(mask.sum()),
                                 raw_expected=float(raw[mask].sum()), expected=float(p[mask].sum()),
                                 calibration_size=len(matured), calibration_cases=int(matured.sum())))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("weekly", weekly), ("bands", bands), ("test_forecast", forecast)):
        write_rows(output / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "complaint-risk")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data_dir, args.output_dir)
