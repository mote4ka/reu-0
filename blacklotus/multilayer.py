"""Fit the checkpoint model and controlled challengers on strictly chronological splits."""

import argparse
import csv
import json
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from .baseline import EXPECTED_FRAUD_RATE, Replay, canonical_decisions, load_vendor, moscow_day, read_rows
from .behavior_features import BehaviorHistory
from .compare_models import FOLLOW_UP, rarity, threshold_for_budget
from .isolation_forest import write_predictions
from .optimize_blacklotus import EXPLICIT_DENIAL, MODEL_FEATURE_COLUMNS, WEAK_VENDOR, ExtendedHistory, known_training_feedback, read_features, weak_scores
from .paths import DATA_DIR, OUTPUTS_DIR
from .payment_context import PaymentContext
from .relationship_features import RelationshipHistory
from .review_queue import Arrival, replay
from .validate_review_queue import WEEK, calibrate, known_complaints, midnight
from .velocity import RECENT_WINDOW, SenderVelocity
from .weak_label_submission import INPUTS, input_matrix, protect_output, raw_categories


MODELS = {
    "checkpoint": ("base", "hist"),
    "cat_base": ("base", "cat"),
    "hist_graph": ("graph", "hist"),
    "hist_context": ("context", "hist"),
    "hist_context_cold": ("context_cold", "hist"),
    "hist_all": ("all", "hist"),
    "cat_all": ("all", "cat"),
    "cat_no_comment": ("no_comment", "cat"),
}
BLEND = "blend_checkpoint_cat"
# The original eight-way benchmark is retained for comparison with the published report.
VARIANTS = (*(name for name in MODELS if name != "hist_context_cold"), BLEND)
COLD_TARGET_RATE = .02


@dataclass
class Data:
    decisions: list
    numeric: np.ndarray
    categories: np.ndarray
    context: np.ndarray
    context_categories: np.ndarray
    graph: np.ndarray
    sparse_velocity: np.ndarray
    train_count: int
    test_records: list
    train_end: datetime


def load_data(data_dir, include_test=False, *, poisson_windows=(RECENT_WINDOW,)):
    """Keep personal and sparse-history scores separate for each requested window."""
    velocities = [SenderVelocity(window) for window in poisson_windows]
    if not velocities:
        raise ValueError("At least one Poisson window is required.")
    replay_state = Replay(load_vendor(data_dir / "vendor_scores.csv"))
    history, behavior = ExtendedHistory(), BehaviorHistory()
    context, graph = PaymentContext(), RelationshipHistory()
    decisions, numeric, categories = [], [], []
    context_values, extra_categories, graph_values, sparse_velocity = [], [], [], []
    test_records = []
    for split in (("train", "test") if include_test else ("train",)):
        file = data_dir / f"{split}.csv"
        records, matrices = read_features(file, replay_state, history)
        originals = canonical_decisions(records)
        speeds = [np.asarray([v.observe_scores(d.operation.sender, d.operation.event_at)
                              for d in originals], dtype=float).reshape(-1, 2) for v in velocities]
        bank = np.column_stack([matrices[WEAK_VENDOR], *(values[:, 0] for values in speeds)])
        numeric.append(input_matrix(originals, bank, None, behavior))
        sparse_columns = [values[:, 1] for values in speeds]
        sparse_velocity.append(sparse_columns[0] if len(speeds) == 1 else np.column_stack(sparse_columns))
        categories.append(raw_categories(records))
        decisions.extend(originals)
        for raw, record in zip(read_rows(file), records, strict=True):
            op = record.decision.operation
            if record.record_id == op.record_id:
                values, cats = context.observe(op, raw)
                context_values.append(values)
                extra_categories.append(cats)
                pair, senders, chain = graph.observe(op)
                graph_values.append(pair + senders + chain)
        if split == "train":
            train_count = len(originals)
            train_end = records[-1].received_at
        else:
            test_records = records
    return Data(decisions, np.vstack(numeric), np.vstack(categories), np.asarray(context_values),
                np.asarray(extra_categories), np.asarray(graph_values), np.concatenate(sparse_velocity),
                train_count, test_records, train_end)


def encoded(values, mature, end, **options):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, **options)
    encoder.fit(values[:mature])
    return encoder.transform(values[:end])


def fold_scores(data, complaints, fit, cut, evaluation, variants, *, mask_vendor=None):
    mature, y = known_training_feedback(data.decisions, complaints, fit)
    end = max(cut, int(np.max(evaluation)) + 1)
    base = np.column_stack((data.numeric[:end], encoded(data.categories, mature, end)))
    families = {MODELS[v][0] for v in variants if v in MODELS}
    if BLEND in variants:
        families.update(("base", "all"))
    blocks = {"base": base}
    if "graph" in families:
        blocks["graph"] = np.column_stack((base, data.graph[:end]))
    if families.intersection(("all", "context", "context_cold", "no_comment")):
        extra = data.context_categories
        # Bound vocabulary separately for each field. No IDs or future vocabulary enter the model.
        meta = encoded(extra[:, :-1], mature, end, min_frequency=5, max_categories=64)
        context = np.column_stack((base, data.context[:end], meta))
        if "no_comment" in families:
            blocks["no_comment"] = np.column_stack((context, data.graph[:end]))
        if families.intersection(("all", "context", "context_cold")):
            comment = encoded(extra[:, -1:], mature, end, min_frequency=5, max_categories=64)
            blocks["context"] = np.column_stack((context, comment))
            if "context_cold" in families:
                blocks["context_cold"] = np.column_stack((blocks["context"], data.sparse_velocity[:end]))
            if "all" in families:
                blocks["all"] = np.column_stack((blocks["context"], data.graph[:end]))
    results = {}
    needed = set(variants)
    if BLEND in needed:
        needed.update(("checkpoint", "cat_all"))
    for name, (family, learner) in MODELS.items():
        if name not in needed:
            continue
        x = blocks[family]
        observed = np.isfinite(x[:mature]).any(axis=0)
        examples = x[evaluation]  # Advanced indexing copies rows, including train-origin redeliveries.
        if mask_vendor is not None:
            examples[mask_vendor, len(MODEL_FEATURE_COLUMNS)] = np.nan
        examples = examples[:, observed]
        x = x[:, observed]
        if learner == "hist":
            results[name] = weak_scores(x[:mature], y, x[fit:cut], examples)
        else:
            from catboost import CatBoostClassifier

            model = CatBoostClassifier(iterations=350, depth=5, learning_rate=.055, l2_leaf_reg=6,
                                       random_seed=42, thread_count=2, verbose=False, allow_writing_files=False)
            weights = np.where(y, np.sqrt(np.count_nonzero(~y) / np.count_nonzero(y)), 1.0)
            model.fit(x[:mature], y.astype(int), sample_weight=weights)
            results[name] = (model.predict_proba(x[fit:cut])[:, 1], model.predict_proba(examples)[:, 1])
    if BLEND in variants:
        hr, hs = results["checkpoint"]
        cr, cs = results["cat_all"]
        results[BLEND] = ((rarity(hr, hr) + rarity(cr, cr)) / 2, (rarity(hr, hs) + rarity(cr, cs)) / 2)
    return {name: results[name] for name in variants}


def evaluate(period, scores, previous, reference, start, linked, denied, *, calibration=None):
    if calibration is None:
        calibration = calibrate(previous, reference, start, threshold_for_budget(reference, WEEK.days))
    threshold = calibration.normal
    arrivals = [Arrival(d.operation.record_id, d.operation.record_id, d.operation.received_at, float(s))
                for d, s in zip(period, scores, strict=True)]
    queue = replay(arrivals, calibration.policy(.25))
    flags = scores >= threshold
    ids = [row.record_id for row in arrivals]
    complaint = np.array([key in linked for key in ids])
    denial = np.array([key in denied for key in ids])
    weekly = dict(unique=len(ids), flagged=int(flags.sum()), complaints=int(complaint.sum()),
                hit=int((flags & complaint).sum()), denials=int(denial.sum()), denial_hit=int((flags & denial).sum()),
                denial_ap=float(average_precision_score(denial, scores)) if denial.any() else None,
                checks=len(queue.reviews), reviewed_complaints=len(linked.intersection(queue.reviews)),
                threshold=float(threshold))
    days = np.array([moscow_day(a.received_at) for a in arrivals])
    daily = []
    for day in sorted(set(days)):
        mask = days == day
        daily.append(dict(day=str(day), flagged=int(flags[mask].sum()), denials=int(denial[mask].sum()),
                          denial_hit=int((flags[mask] & denial[mask]).sum())))
    return weekly, daily


def aggregate(rows):
    fields = ("unique", "flagged", "complaints", "hit", "denials", "denial_hit", "checks", "reviewed_complaints")
    total = {field: sum(row[field] for row in rows) for field in fields}
    for label, hits, positives in (("complaint", "hit", "complaints"), ("denial", "denial_hit", "denials")):
        denom = total["flagged"] + total[positives]
        total[f"{label}_f1"] = 2 * total[hits] / denom if denom else 0
    aps = [row["denial_ap"] for row in rows if row["denial_ap"] is not None]
    total["mean_weekly_denial_ap"] = float(np.mean(aps)) if aps else 0
    return total


def paired_daily_deltas(rows):
    """Descriptive uncertainty from resampling the same Moscow dates for every model."""
    days = sorted({row["day"] for row in rows})
    samples = np.random.default_rng(42).integers(len(days), size=(10000, len(days)))
    scores = {}
    for model in VARIANTS:
        by_day = {r["day"]: r for r in rows if r["model"] == model}
        counts = np.asarray([[by_day[d][k] for k in ("denial_hit", "denials", "flagged")] for d in days])
        hits, denials, flags = counts[samples].sum(axis=1).T
        scores[model] = np.divide(2 * hits, denials + flags, out=np.zeros(len(hits)), where=denials + flags > 0)
    return {m: np.quantile(s - scores["checkpoint"], [.025, .975]).tolist() for m, s in scores.items()}


def benchmark(data_dir, output):
    data = load_data(data_dir)
    complaints = list(read_rows(data_dir / "complaints.csv"))
    denial_rows = [r for r in complaints if r["complaint_type"] in EXPLICIT_DENIAL]
    days = [moscow_day(d.operation.received_at) for d in data.decisions]
    stop = moscow_day(data.train_end - FOLLOW_UP)
    rows = []
    control_days = []
    for offset in range(5, 0, -1):
        start = stop - offset * WEEK
        fit, cut, end = (bisect_left(days, day) for day in (start - WEEK, start, start + WEEK))
        if not 0 < fit < cut < end:
            raise ValueError("Для временной проверки требуется пять недель и предшествующая история")
        # Week three is an embargo between selection and control. Its outcomes never select the candidate.
        split = "development" if offset >= 4 else "embargo" if offset == 3 else "control"
        print(start, split, flush=True)
        scores = fold_scores(data, complaints, fit, cut, np.arange(cut, end), VARIANTS)
        as_of = midnight(start + WEEK) + FOLLOW_UP
        linked, denied = (known_complaints(data.decisions, records, as_of) for records in (complaints, denial_rows))
        for name, (ref, values) in scores.items():
            metrics, daily = evaluate(data.decisions[cut:end], values, data.decisions[fit:cut], ref, start, linked, denied)
            rows.append(dict(start=str(start), split=split, model=name, **metrics))
            if split == "control":
                control_days.extend(dict(model=name, **day) for day in daily)
    totals = {split: {m: aggregate([r for r in rows if r["model"] == m and r["split"] == split])
                      for m in VARIANTS} for split in ("development", "control")}
    development = totals["development"]
    selected = max((m for m in VARIANTS if m != "checkpoint"),
                   key=lambda m: (development[m]["denial_f1"], development[m]["mean_weekly_denial_ap"]))
    output.mkdir(parents=True, exist_ok=True)
    for filename, observations in (("weekly.csv", rows), ("control_days.csv", control_days)):
        with (output / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=observations[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(observations)
    report = dict(selected_challenger=selected, **totals, paired_control_denial_f1_delta=paired_daily_deltas(control_days))
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Selected on development:", selected)


def submission_split(data):
    cut = data.train_count
    train_days = [moscow_day(d.operation.received_at) for d in data.decisions[:cut]]
    fit = bisect_left(train_days, train_days[-1] - timedelta(days=WEEK.days - 1))
    # Include any canonical train records redelivered in test, as in the checkpoint exporter.
    index = {d.operation.record_id: i for i, d in enumerate(data.decisions)}
    original_ids = list(dict.fromkeys(r.decision.operation.record_id for r in data.test_records))
    evaluation = np.array([index[key] for key in original_ids])
    return fit, cut, evaluation, original_ids, len(set(train_days[fit:]))


def export(data_dir, output, model, target_rate=None):
    if target_rate is None:
        target_rate = COLD_TARGET_RATE if model == "hist_context_cold" else EXPECTED_FRAUD_RATE
    if not 0 < target_rate < 1:
        raise ValueError("Доля кандидатов должна быть строго между 0 и 1")
    protect_output(output, [data_dir.parent / "submission.csv", *(data_dir / name for name in INPUTS)])
    data = load_data(data_dir, include_test=True)
    fit, cut, evaluation, original_ids, cal_days = submission_split(data)
    complaints = list(read_rows(data_dir / "complaints.csv"))
    ref, scores = fold_scores(data, complaints, fit, cut, evaluation, [model])[model]
    threshold = threshold_for_budget(ref, cal_days, target_rate=target_rate)
    positive = {key for key, s in zip(original_ids, scores, strict=True) if s >= threshold}
    write_predictions(output, data.test_records, positive)
    print(model, "target rate", target_rate, "threshold", threshold, "rows", len(data.test_records),
          "unique flagged", len(positive), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    bench = subs.add_parser("benchmark")
    bench.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "multilayer")
    pred = subs.add_parser("export")
    pred.add_argument("--model", choices=(*MODELS, BLEND), default="hist_context_cold")
    pred.add_argument("--target-rate", type=float, help="Доля кандидатов на калибровке, например 0.02")
    pred.add_argument("--output", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.command == "benchmark":
            benchmark(args.data_dir, args.output_dir)
        else:
            export(args.data_dir, args.output or OUTPUTS_DIR / args.model / "submission.csv", args.model, args.target_rate)


if __name__ == "__main__":
    main()
