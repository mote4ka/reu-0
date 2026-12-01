"""Evaluate fixed risk rankers on controlled scenarios, then export a separate candidate."""

import argparse
import csv
import json
import math
from collections import Counter
from datetime import timedelta
from hashlib import file_digest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from .baseline import Replay, canonical_decisions, load_vendor, moscow_day, read_rows
from .compare_models import FOLD_DAYS, rarity, threshold_for_budget
from .isolation_forest import isolation_anomalies, write_predictions
from .optimize_blacklotus import ExtendedHistory, WEAK_VENDOR, known_training_feedback, read_features, weak_scores
from .paths import DATA_DIR, OUTPUTS_DIR
from .velocity import SenderVelocity

def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


VARIANTS = ("boosting", "channel_shrinkage", "forest_15", "forest_30")
SEEDS = (42017, 81031, 172039)
SPARSE_SEEDS = (42017, 441091, 783157)
CHANNELS = ("mobile_app", "web", "atm", "pos", "api")
SCENARIOS = (
    ("ordinary", 0, 1), ("large_purchase", 0, 1), ("legit_series", 0, 4),
    ("fraud_normal_looking", 1, 1), ("account_drain", 1, 1), ("fraud_series", 1, 4),
)


def feature_inputs(data, target, velocity=None):
    vendor = load_vendor(data / "vendor_scores.csv")
    replay, history = Replay(vendor), ExtendedHistory()
    records, features = {}, {}
    velocity = velocity or SenderVelocity()
    for split, path in (("train", data / "train.csv"), ("test", target)):
        records[split], matrices = read_features(path, replay, history)
        decisions = canonical_decisions(records[split])
        feature = [velocity.observe(d.operation.sender, d.operation.event_at) for d in decisions]
        features[split] = np.column_stack((matrices[WEAK_VENDOR], feature))
    return records, features


def channel_score(reference, scores, reference_channels, channels, strength=500):
    """Shrink channel-specific ranks toward the global rank on small cohorts."""
    global_rank = rarity(reference, scores)
    result = global_rank.copy()
    for channel in CHANNELS:
        calibration = reference[reference_channels == channel]
        if not len(calibration):
            continue
        mask = channels == channel
        weight = len(calibration) / (len(calibration) + strength)
        result[mask] = (1 - weight) * global_rank[mask] + weight * rarity(calibration, scores[mask])
    return result


def fit_variants(train, x, target, target_x, complaints, *, sparse=False):
    days = [moscow_day(d.operation.received_at) for d in train]
    cut = next(i for i, day in enumerate(days) if day >= days[-1] - timedelta(days=FOLD_DAYS - 1))
    mature, labels = known_training_feedback(train, complaints, cut)
    ref, scores = weak_scores(x[:mature], labels, x[cut:], target_x)
    forest_ref, forest = isolation_anomalies(x[:cut, :6], x[cut:, :6], target_x[:, :6])
    reference_channels = np.asarray([d.operation.channel for d in train[cut:]])
    channels = np.asarray([d.operation.channel for d in target])
    boost_rank, forest_rank = rarity(ref, ref), rarity(forest_ref, forest_ref)
    eval_rank, eval_forest = rarity(ref, scores), rarity(forest_ref, forest)
    results = {
        "boosting": (ref, scores),
        "channel_shrinkage": (
            channel_score(ref, ref, reference_channels, reference_channels),
            channel_score(ref, scores, reference_channels, channels),
        ),
    }
    for name, weight in (("forest_15", .15), ("forest_30", .30)):
        results[name] = ((1 - weight) * boost_rank + weight * forest_rank,
                         (1 - weight) * eval_rank + weight * eval_forest)
    if sparse:
        # Capacity thresholds still come solely from the historical calibration week.
        base_threshold = float(threshold_for_budget(ref, len(set(days[cut:]))))
        return {"sparse": (scores, base_threshold),
                "sparse_threshold_90": (scores, base_threshold * .90)}
    return {name: (values, float(threshold_for_budget(calibration, len(set(days[cut:])))))
            for name, (calibration, values) in results.items()}


def fixture(data, output, seed, sessions=600):
    """Construct labeled hypotheses, including indistinguishable ordinary payments.

    These labels describe generated scenarios only. Labels are never model inputs.
    Each sender has one session, so event order and within-session history are causal.
    """
    rng = Random(seed)
    replay = Replay({})
    candidates = {}
    rows = list(read_rows(data / "train.csv"))
    for row in rows:
        record = replay.process(row, Counter())
        op = record.decision.operation
        if (record.record_id == op.record_id and op.sender and op.amount_rub
                and math.isfinite(op.amount_rub) and 100 <= op.amount_rub <= 100000):
            candidates[op.sender] = (row, op.amount_rub)
    population = sorted(candidates)
    if sessions > len(population):
        raise ValueError("Недостаточно уникальных профилей для сценариев")
    first = replay.last_arrival + timedelta(minutes=1)
    sampled = rng.sample(population, sessions)
    created = []
    # Balanced scenario counts. This stress mix deliberately differs from bank prevalence.
    for i, sender in enumerate(sampled):
        source, usual = candidates[sender]
        scenario, label, count = SCENARIOS[i % len(SCENARIOS)]
        at = first + timedelta(seconds=rng.randrange(86400))
        channel = source["channel"]
        if scenario == "large_purchase":
            channel = rng.choice(("pos", "api"))
        for j in range(count):
            # Ordinary and normal-looking fraud share the same observable distribution.
            amount = usual * rng.uniform(.7, 1.3)
            balance = max(usual * rng.uniform(3, 15), amount)
            device = source["device_id_sender"]
            ip = source["ip_address_sender"]
            if scenario == "large_purchase":
                amount = usual * rng.uniform(4, 10)
                balance = amount / rng.uniform(.2, .95)
            if scenario == "account_drain":
                amount = usual * rng.uniform(4, 10)
                balance = amount / rng.uniform(.85, 1)
                device, ip = f"device-{seed}-{i}", "203.0.113.8"
            if scenario == "fraud_series":
                amount = usual * rng.uniform(2, 5)
                balance = amount / rng.uniform(.3, .95)
                device, ip = f"device-{seed}-{i}", "203.0.113.8"
            instant = at + timedelta(seconds=j * 40)
            key = f"sim-{seed}-{i}-{j}"
            row = dict(source, record_id=key, transaction_id=key, channel=channel,
                       ingestion_time=instant.isoformat(), timestamp=instant.isoformat(),
                       sender_balance_before=f"{balance:.2f}", amount=f"{amount:.2f}", currency="RUB",
                       device_id_sender=device, ip_address_sender=ip)
            created.append((instant, row, dict(record_id=key, is_fraud=label, scenario=scenario)))
    created.sort(key=lambda event: event[0])
    for filename, values in (("test.csv", [r for _, r, _ in created]), ("answers.csv", [a for _, _, a in created])):
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=values[0].keys())
            writer.writeheader()
            writer.writerows(values)


def metrics(truth, scores, threshold, scenarios):
    selected = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(truth, selected, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(truth, selected, labels=[0, 1]).ravel()
    scenario_results = {}
    for scenario in sorted(set(scenarios)):
        mask = scenarios == scenario
        scenario_results[scenario] = dict(rows=int(mask.sum()), selected=int(selected[mask].sum()))
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), f1=float(f1),
                precision=float(precision), recall=float(recall), average_precision=float(average_precision_score(truth, scores)),
                alert_rate=float(selected.mean()), scenario_counts=scenario_results)


def run(data, output, *, sparse=False):
    output.mkdir(parents=True, exist_ok=False)
    selected = None
    seeds = SPARSE_SEEDS if sparse else SEEDS
    reports = {}
    with threadpool_limits(limits=1), TemporaryDirectory() as directory:
        for seed in seeds:
            folder = Path(directory) / str(seed)
            folder.mkdir()
            fixture(data, folder, seed)
            records, inputs = feature_inputs(data, folder / "test.csv")
            train, target = (canonical_decisions(records[s]) for s in ("train", "test"))
            scores = fit_variants(train, inputs["train"], target, inputs["test"], data / "complaints.csv")
            if sparse:
                _, sparse_inputs = feature_inputs(data, folder / "test.csv",
                                                               SenderVelocity(min_older_events=0))
                extras = fit_variants(train, sparse_inputs["train"], target, sparse_inputs["test"],
                                      data / "complaints.csv", sparse=True)
                scores = {"boosting": scores["boosting"], **extras}
            # Predictions and thresholds are fixed before opening the fixture answers.
            answers = list(read_rows(folder / "answers.csv"))
            if [r["record_id"] for r in answers] != [d.operation.record_id for d in target]:
                raise ValueError("Порядок тестовых операций и ответов разошёлся")
            y = np.asarray([int(r["is_fraud"]) for r in answers])
            scenarios = np.asarray([r["scenario"] for r in answers])
            reports[str(seed)] = {name: metrics(y, values, threshold, scenarios)
                                  for name, (values, threshold) in scores.items()}
            if selected is None:
                selected = max(scores, key=lambda name: reports[str(seed)][name]["f1"])
            print(seed, {name: round(values["f1"], 4) for name, values in reports[str(seed)].items()}, flush=True)
    # Two untouched seeds must each beat the baseline before the challenger is accepted.
    accepted = selected != "boosting" and all(
        reports[str(seed)][selected]["f1"] > reports[str(seed)]["boosting"]["f1"] for seed in seeds[1:])
    winner = selected if accepted else "boosting"
    records, inputs = feature_inputs(data, data / "test.csv")
    train, test = (canonical_decisions(records[s]) for s in ("train", "test"))
    # Include train originals that reappear in test so every delivery receives its original vector.
    indices = {d.operation.record_id: i for i, d in enumerate(train)}
    inherited = sorted({indices[r.decision.operation.record_id] for r in records["test"]
                        if r.decision.operation.record_id in indices})
    targets = test + [train[i] for i in inherited]
    evaluation = np.vstack((inputs["test"], inputs["train"][inherited]))
    scores = fit_variants(train, inputs["train"], targets, evaluation, data / "complaints.csv")
    if winner.startswith("sparse"):
        _, sparse_inputs = feature_inputs(data, data / "test.csv", SenderVelocity(min_older_events=0))
        sparse_eval = np.vstack((sparse_inputs["test"], sparse_inputs["train"][inherited]))
        scores.update(fit_variants(train, sparse_inputs["train"], targets, sparse_eval,
                                   data / "complaints.csv", sparse=True))
    reference_path = data.parent / "submission.csv"
    baseline_scores, baseline_threshold = scores["boosting"]
    baseline_flags = {d.operation.record_id: int(value >= baseline_threshold)
                      for d, value in zip(targets, baseline_scores, strict=True)}
    reference = list(read_rows(reference_path))
    actual = [(r.record_id, str(baseline_flags[r.decision.operation.record_id])) for r in records["test"]]
    if actual != [(r["record_id"], r["is_fraud"]) for r in reference]:
        raise ValueError("Baseline predictions differ from the checked-in submission")
    exports = {}
    for name in sorted({"boosting", winner}):
        values, threshold = scores[name]
        flags = {d.operation.record_id for d, value in zip(targets, values, strict=True) if value >= threshold}
        path = output / f"{name}.csv"
        write_predictions(path, records["test"], flags)
        exports[name] = dict(positive_rows=sum(r.decision.operation.record_id in flags for r in records["test"]),
                             threshold=threshold, sha256=sha256(path))
    report = dict(seeds=seeds, development_seed=seeds[0], baseline_exact_match=True, selected_on_development=selected,
                  accepted_on_both_holdouts=accepted, export_variant=winner,
                  warning="Synthetic scenario scores do not estimate competition F1 or real fraud probability.",
                  exports=exports, source_revision="e2c7312d9f2148c0a1e0dbdfac12898283a740bd",
                  inputs_sha256={name: sha256(data / name) for name in
                                 ("train.csv", "test.csv", "complaints.csv", "vendor_scores.csv")},
                  models=reports)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "robustness")
    parser.add_argument("--sparse", action="store_true", help="Compare sparse-history velocity on fresh holdout seeds")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, sparse=args.sparse)


if __name__ == "__main__":
    main()
