"""Replay a September model and weekly updates on identical October payments."""

import argparse
import csv
import json
from bisect import bisect_left
from collections import Counter
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import CARD_CHANNELS, MSK, moscow_day, read_rows
from .compare_models import FOLLOW_UP, threshold_for_budget
from .multilayer import aggregate, evaluate, fold_scores, load_data, submission_split
from .optimize_blacklotus import EXPLICIT_DENIAL, MODEL_FEATURE_COLUMNS, known_training_feedback
from .paths import DATA_DIR, OUTPUTS_DIR
from .validate_review_queue import WEEK, calibrate, known_complaints, midnight


def monitor_stream(decisions):
    """Track only vendor responses the scorer could use; report partial boundary days too."""
    days = {}
    first_seen = {}
    for d in decisions:
        op, f = d.operation, d.features
        day = moscow_day(op.received_at)
        if day not in days:
            days[day] = dict(channels=Counter(), scores=[], versions=Counter())
        state = days[day]
        state["channels"][op.channel] += 1
        if f.vendor_score is not None and op.channel in CARD_CHANNELS:
            state["scores"].append(f.vendor_score)
            version = f.vendor_version or "unknown"
            state["versions"][version] += 1
            first_seen.setdefault(version, op.received_at.astimezone(MSK).isoformat())
    daily = []
    for day, state in days.items():
        channels = state["channels"]
        cards = sum(channels[c] for c in CARD_CHANNELS)
        scores = state["scores"]
        prev = Counter()
        for offset in range(1, 8):
            old = days.get(day - timedelta(days=offset))
            if old:
                prev.update(old["channels"])
        tv = None
        if day - WEEK > min(days) and prev.total():
            tv = .5 * sum(abs(channels[c] / channels.total() - prev[c] / prev.total()) for c in channels | prev)
        daily.append(dict(day=str(day), unique=channels.total(), cards=cards, scored_cards=len(scores),
                          vendor_coverage=len(scores) / cards if cards else None,
                          vendor_median=float(np.median(scores)) if scores else None,
                          vendor_versions=json.dumps(state["versions"], sort_keys=True),
                          channel_total_variation_vs_prior_7d=tv))
    return daily, first_seen


def vendor_shadow(data, complaints):
    """Keep the live model and its threshold fixed; hide previously unseen vendor versions on evaluation only."""
    fit, cut, evaluation, _, cal_days = submission_split(data)
    mature, _ = known_training_feedback(data.decisions, complaints, fit)
    versions = [d.features.vendor_version for d in data.decisions]
    known = {version for version in versions[:mature] if version}
    unseen = np.array([bool(versions[i]) and versions[i] not in known for i in evaluation])
    # Score the affected records a second time in one call, keeping fit and calibration identical.
    both = np.concatenate((evaluation, evaluation[unseen]))
    hide = np.arange(len(both)) >= len(evaluation)
    ref, scores = fold_scores(data, complaints, fit, cut, both, ["hist_context"], mask_vendor=hide)["hist_context"]
    threshold = threshold_for_budget(ref, cal_days)
    primary = scores[:len(evaluation)] >= threshold
    masked = primary.copy()
    masked[unseen] = scores[len(evaluation):] >= threshold
    return dict(training_versions=sorted(known), training_unique=mature,
                training_scored=sum(d.features.vendor_score is not None for d in data.decisions[:mature]),
                threshold=float(threshold), unique_test=len(evaluation),
                with_unseen_score=int(unseen.sum()), primary_flags=int(primary.sum()), shadow_flags=int(masked.sum()),
                added=int(np.count_nonzero(masked & ~primary)), removed=int(np.count_nonzero(primary & ~masked)))


def audit(data_dir, output_dir):
    data = load_data(data_dir, include_test=True)
    train = data.decisions[:data.train_count]
    days = [moscow_day(d.operation.received_at) for d in train]
    stop = moscow_day(data.train_end - FOLLOW_UP)
    first_control = stop - 2 * WEEK
    frozen_start = first_control - WEEK
    def index(day):
        return bisect_left(days, day)

    early, deploy, end = map(index, (frozen_start - WEEK, frozen_start, stop))
    if not 0 < early < deploy < index(first_control) < end:
        raise ValueError("Для сравнения нужны три полные недели и более ранняя история")
    complaints = list(read_rows(data_dir / "complaints.csv"))
    denials = [row for row in complaints if row["complaint_type"] in EXPLICIT_DENIAL]
    frozen_ref, frozen_scores = fold_scores(data, complaints, early, deploy, np.arange(deploy, end),
                                           ["hist_context"])["hist_context"]
    frozen_policy = calibrate(train[early:deploy], frozen_ref, frozen_start, threshold_for_budget(frozen_ref, 7))
    vendor_scores = np.asarray([d.features.vendor_score for d in data.decisions], dtype=float)
    column = len(MODEL_FEATURE_COLUMNS)
    np.testing.assert_equal(data.numeric[:, column], vendor_scores)
    bank_only = replace(data, numeric=data.numeric.copy())
    bank_only.numeric[:, column] = np.nan  # fold_scores drops an entirely missing training column before fit.
    vendor_only = np.nan_to_num(vendor_scores, nan=-1.)  # Below every valid score (0 to 1).
    weeks = []
    vendor_weeks = []
    for start in (first_control, first_control + WEEK):
        fit, cut, last = map(index, (start - WEEK, start, start + WEEK))
        prev = train[fit:cut]
        ref = frozen_scores[fit-deploy:cut-deploy]
        fixed = frozen_scores[cut-deploy:last-deploy]
        new_ref, updated = fold_scores(data, complaints, fit, cut, np.arange(cut, last),
                                       ["hist_context"])["hist_context"]
        linked, denied = (known_complaints(train, records, midnight(start + WEEK) + FOLLOW_UP)
                          for records in (complaints, denials))
        variants = (("frozen", ref, fixed, frozen_policy), ("weekly_calibration", ref, fixed, None),
                    ("weekly_refit", new_ref, updated, None))
        for name, reference, scores, policy in variants:
            metrics, _ = evaluate(train[cut:last], scores, prev, reference, start, linked, denied, calibration=policy)
            weeks.append(dict(start=str(start), policy=name, **metrics))
        bank_ref, bank_scores = fold_scores(bank_only, complaints, fit, cut, np.arange(cut, last),
                                            ["hist_context"])["hist_context"]
        for label, reference, scores in (("vendor_only", vendor_only[fit:cut], vendor_only[cut:last]),
                                         ("bank_only", bank_ref, bank_scores), ("bank_and_vendor", new_ref, updated)):
            metrics, _ = evaluate(train[cut:last], scores, prev, reference, start, linked, denied)
            vendor_weeks.append(dict(start=str(start), model=label, **metrics))
    totals = {name: aggregate([r for r in weeks if r["policy"] == name]) for name, *_ in variants}
    vendor_totals = {name: aggregate([r for r in vendor_weeks if r["model"] == name])
                     for name in ("vendor_only", "bank_only", "bank_and_vendor")}
    daily, first_seen = monitor_stream(data.decisions)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("weekly", weeks), ("stream_daily", daily), ("vendor_ablation", vendor_weeks)):
        with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    report = dict(frozen_deployment=str(frozen_start), control_start=str(first_control),
                  control_end_exclusive=str(stop), first_observed_vendor_versions=first_seen, totals=totals,
                  vendor_ablation=vendor_totals, unseen_vendor_shadow=vendor_shadow(data, complaints))
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "context-drift")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(audit(args.data_dir, args.output_dir), indent=2))
