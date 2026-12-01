"""Price historical review decisions under the checkpoint's common cost scenarios."""

import argparse
import csv
import json
import sys

from .checkpoint_decisions import SCENARIOS
from .paths import PROJECT_ROOT


def price_control():
    """Compare the released model policies on the two October control weeks."""
    root = PROJECT_ROOT / "docs" / "results"
    models = (
        ("checkpoint", "multilayer", None),
        ("hist_context", "cold-start", "0.025"),
        ("hist_context_cold", "cold-start", "0.02"),
    )
    weeks = ["2026-10-03", "2026-10-10"]
    populations = None
    fields = ["model", "reviews", "linked", "missed_linked", "scenario",
              "avoided_rub", "delay_rub", "service_rub", "net_rub"]
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for model, report, rate in models:
        with (root / report / "weekly.csv").open(encoding="utf-8", newline="") as file:
            rows = sorted((r for r in csv.DictReader(file) if r["split"] == "control"
                           and r["model"] == model and r.get("rate") == rate), key=lambda r: r["start"])
        if [r["start"] for r in rows] != weeks:
            raise ValueError(f"Missing or duplicated control weeks for {model}")
        observed = [(int(r["unique"]), int(r["complaints"])) for r in rows]
        if populations is not None and observed != populations:
            raise ValueError(f"Different control populations for {model}")
        populations = observed
        reviews = sum(int(r["checks"]) for r in rows)
        linked = sum(int(r["reviewed_complaints"]) for r in rows)
        for name, scenario in SCENARIOS.items():
            writer.writerow(dict(model=model, reviews=reviews, linked=linked,
                                 missed_linked=sum(n for _, n in observed) - linked,
                                 scenario=name, **scenario.amounts(reviews, linked)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true", help="Price the three checkpoint versions on October 3–16")
    if parser.parse_args().control:
        price_control()
        return
    source = PROJECT_ROOT / "docs" / "results" / "checkpoint-2-preview-comparison.json"
    comparison = json.loads(source.read_text(encoding="utf-8"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["linking", "model", "queue", "reviewed", "linked", "missed_linked",
                     *(f"net_rub_{name}" for name in SCENARIOS)])
    for linking in ("current", "date_checked"):
        totals = comparison[f"temporal_{linking}_linking"]["totals"]
        for model, counts in totals.items():
            for queue in ("fifo", "priority"):
                reviewed = counts[f"{queue}_checked"]
                linked = counts[queue]
                net = [scenario.amounts(reviewed, linked)["net_rub"] for scenario in SCENARIOS.values()]
                writer.writerow([linking, model, queue, reviewed, linked, counts["complaints"] - linked, *net])


if __name__ == "__main__":
    main()
