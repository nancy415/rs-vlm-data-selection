"""Prepare the four 9B/4K component ablation subsets from the scored pool."""

import argparse
import io
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import fixed_tier_sampling as balanced
from select_training_subsets import atomic_write_json, atomic_write_jsonl, read_jsonl


def select_balanced(pool, budget, use_gate):
    eligible_indices, captured = set(), {}
    gate = balanced.gate_reason

    def record_gate(row, args):
        reason = gate(row, args) if use_gate else None
        if reason is None:
            eligible_indices.add(row["_source_index"])
        return reason

    with (
        patch.object(sys, "argv", [balanced.__file__, "--target-count", str(budget)]),
        patch.object(balanced, "read_jsonl", return_value=pool),
        patch.object(balanced, "gate_reason", side_effect=record_gate),
        patch.object(balanced, "atomic_write_jsonl", side_effect=lambda _, rows: captured.update(rows=list(rows))),
        patch.object(balanced, "atomic_write_json"),
        redirect_stdout(io.StringIO()),
    ):
        balanced.main()
    return captured["rows"], eligible_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-count", type=int, default=4000)
    parser.add_argument("--random-seed", type=int, default=20260813)
    args = parser.parse_args()

    pool = read_jsonl(args.input)
    full, eligible = select_balanced(pool, args.target_count, True)
    stratified, _ = select_balanced(pool, args.target_count, False)
    random_order = list(pool)
    random.Random(args.random_seed).shuffle(random_order)
    groups = {
        "random": random_order[:args.target_count],
        "gate_only": [row for row in random_order if row["_source_index"] in eligible][:args.target_count],
        "stratified_only": stratified,
        "full": full,
    }
    if any(len(rows) != args.target_count for rows in groups.values()):
        raise ValueError("Insufficient records for the requested ablation budget")
    report = {}
    for name, rows in groups.items():
        ordered = sorted(rows, key=lambda row: row["_source_index"])
        atomic_write_jsonl(args.output_dir / f"{name}.jsonl", ordered)
        report[name] = {"samples": len(rows), "below_gate": sum(row["_source_index"] not in eligible for row in rows)}
    atomic_write_json(args.output_dir / "selection_report.json", report)
    print(f"Wrote {len(groups)} subsets of {args.target_count} records to {args.output_dir}")


if __name__ == "__main__":
    main()
