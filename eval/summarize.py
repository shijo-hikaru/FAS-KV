"""Aggregate kvpress ``metrics.json`` files into one table.

Each run directory is named ``<dataset>__<data_dir>__<model>__<press>__<ratio>[...]``.
LongBench runs report one scalar score per task (``data_dir``); RULER runs report
``{task: {"string_match": score}}`` and are averaged over tasks; Needle-in-a-Haystack
runs are averaged over their reported metrics.

    python eval/summarize.py results
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def leaf_mean(value) -> float:
    if isinstance(value, dict):
        leaves = [leaf_mean(v) for v in value.values()]
        return sum(leaves) / len(leaves)
    return float(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    args = parser.parse_args()

    table = defaultdict(dict)  # (dataset, model, press, ratio) -> {data_dir: score}
    for metrics_file in sorted(Path(args.root).rglob("metrics.json")):
        run_dir = next((p for p in metrics_file.parents if p.name.count("__") >= 4), None)
        if run_dir is None:
            continue
        dataset, data_dir, model, press, ratio = run_dir.name.split("__")[:5]
        metrics = json.loads(metrics_file.read_text())
        if dataset == "longbench":  # one task per run (data_dir); score is a scalar
            table[(dataset, model, press, ratio)][data_dir] = leaf_mean(metrics)
        elif dataset == "longbench-v2":  # accuracy over all 503 questions (fraction -> %); the other keys are
            # per-difficulty / per-length breakdowns and must not be averaged in
            table[(f"{dataset}-{data_dir}", model, press, ratio)][data_dir] = 100 * float(metrics["average"])
        else:
            table[(f"{dataset}-{data_dir}", model, press, ratio)][data_dir] = leaf_mean(metrics)

    print(f"{'benchmark':<18} {'model':<34} {'press':<28} {'ratio':>5} {'n':>3} {'mean':>7}")
    for (dataset, model, press, ratio), scores in sorted(table.items()):
        mean = sum(scores.values()) / len(scores)
        print(f"{dataset:<18} {model:<34} {press:<28} {ratio:>5} {len(scores):>3} {mean:7.2f}")


if __name__ == "__main__":
    main()
