"""Summarize chronological queue backtests under explicit economic assumptions."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .validate_review_queue import FALSE_HOLD_COST, MISSED_FRAUD_COST, REVIEW_LIMIT


def summarize(directory):
    manifest = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
    with (directory / "weekly.csv").open(encoding="utf-8", newline="") as stream:
        policies = defaultdict(list)
        for row in csv.DictReader(stream):
            policies[row["policy"]].append(row)

    for policy, weeks in policies.items():
        totals = {key: sum(int(w[key]) for w in weeks) for key in
                  ("reviewed", "with_complaint", "total_complaints", "over_limit", "reserved")}
        reviewed, hits, complaints = (totals[key] for key in ("reviewed", "with_complaint", "total_complaints"))
        peak = max(int(w["peak_daily_reviews"]) for w in weeks)
        if peak > REVIEW_LIMIT:
            raise ValueError(f"{directory}: превышена суточная квота")
        # Expected incremental net value versus letting every transaction through.
        scenarios = {}
        assumptions = (("base", 1.0, 0.0, 1.0), ("unreported_10pct", 1.0, 0.10, 1.0),
                       ("stress", 0.80, 0.05, 0.50))
        for name, p_complaint, p_unreported, prevention in assumptions:
            fraud = hits * p_complaint + (reviewed - hits) * p_unreported
            net = prevention * MISSED_FRAUD_COST * fraud - FALSE_HOLD_COST * (reviewed - fraud)
            scenarios[name] = dict(complaint_fraud_share=p_complaint, other_fraud_share=p_unreported,
                                   prevention=prevention, net_rub=round(net, 2))
        yield dict(model=manifest["model"], policy=policy, weeks=len(weeks), **totals,
                   linked_complaints_missed=complaints - hits, peak_daily_reviews=peak,
                   review_complaint_rate=round(hits / reviewed, 4) if reviewed else None,
                   linked_complaint_recall=round(hits / complaints, 4) if complaints else None,
                   scenarios=scenarios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    full = [row for folder in args.reports for row in summarize(folder)]
    print(json.dumps(full, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
