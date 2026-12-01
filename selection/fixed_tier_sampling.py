#!/usr/bin/env python3
"""Select a reproducible 4K GeoChat training subset from scored JSONL.

The selector uses the judge as a quality gate and difficulty stratifier. It
does not perform a global quality Top-K, because that removes valid hard
examples and changes the open-set (None) distribution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


DEFAULT_INPUT = "geochat_quality_scored_gpt56.jsonl"
DEFAULT_OUTPUT = "runs/ablation/full.jsonl"
DEFAULT_REPORT = "runs/ablation/fixed_tier_sampling_report.json"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"line {line_no}: expected an object")
            rows.append(value)
    return rows


def atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def nested_number(evaluation: Mapping[str, Any], path: str) -> float:
    value: Any = evaluation
    for part in path.split("."):
        value = value[part]
    return float(value)


def get_evaluation(row: Mapping[str, Any]) -> Mapping[str, Any]:
    evaluation = row.get("remote_sensing_quality_evaluation")
    if not isinstance(evaluation, Mapping):
        raise ValueError("missing remote_sensing_quality_evaluation")
    return evaluation


def source_class(row: Mapping[str, Any]) -> str:
    images = row.get("images")
    if isinstance(images, str):
        images = [images]
    if not isinstance(images, Sequence) or not images:
        raise ValueError("missing images")
    image_ref = str(images[0]).replace("\\", "/")
    parts = [part for part in image_ref.split("/") if part]
    if len(parts) < 2:
        raise ValueError(f"cannot infer class from image path: {image_ref}")
    return parts[-2].casefold()


def assistant_answer(row: Mapping[str, Any]) -> str:
    conversations = row.get("conversations")
    if not isinstance(conversations, Sequence):
        raise ValueError("missing conversations")
    for turn in reversed(conversations):
        if isinstance(turn, Mapping) and str(turn.get("from", "")).casefold() in {"gpt", "assistant"}:
            return str(turn.get("value", "")).strip().casefold()
    raise ValueError("missing assistant answer")


def answer_bucket(row: Mapping[str, Any]) -> str:
    answer = assistant_answer(row)
    normalized = re.sub(r"[^a-z]+", " ", answer).strip()
    return "none" if normalized in {"none", "none of the above"} else "positive"


def stable_rng(seed: int, key: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def largest_remainder_quotas(
    weights: Mapping[str, float], total: int, capacities: Mapping[str, int] | None = None
) -> Dict[str, int]:
    if total < 0:
        raise ValueError("total must be non-negative")
    weight_sum = sum(max(0.0, float(value)) for value in weights.values())
    if weight_sum <= 0:
        raise ValueError("weights must contain a positive value")
    ideals = {key: total * max(0.0, float(value)) / weight_sum for key, value in weights.items()}
    quotas = {key: min(int(math.floor(value)), int(capacities.get(key, 0))) if capacities else int(math.floor(value))
              for key, value in ideals.items()}
    remaining = total - sum(quotas.values())
    order = sorted(
        ideals,
        key=lambda key: (ideals[key] - math.floor(ideals[key]), str(key)),
        reverse=True,
    )
    while remaining > 0:
        progressed = False
        for key in order:
            if capacities is not None and quotas[key] >= int(capacities.get(key, 0)):
                continue
            quotas[key] += 1
            remaining -= 1
            progressed = True
            if remaining == 0:
                break
        if not progressed:
            raise ValueError("cannot satisfy quota with available candidates")
    return quotas


def quality_band(row: Mapping[str, Any], anchor_score: float, regular_score: float) -> str:
    total = nested_number(get_evaluation(row), "overall.total_score")
    if total >= anchor_score:
        return "anchor"
    if total >= regular_score:
        return "regular"
    return "hard"


def gate_reason(row: Mapping[str, Any], args: argparse.Namespace) -> str | None:
    try:
        evaluation = get_evaluation(row)
        if evaluation.get("quality_complete") is not True:
            return "quality_incomplete"
        if evaluation.get("judge_parse_ok") is not True:
            return "judge_parse_failed"
        if evaluation.get("image_quality", {}).get("image_visible_to_judge") is not True:
            return "image_not_visible"
        limits = {
            "image": ("image_quality.overall_score", args.min_image),
            "text": ("text_quality.overall_score", args.min_text),
            "alignment": ("image_text_alignment.overall_score", args.min_alignment),
            "answer": ("answer_quality.overall_score", args.min_answer),
            "compositional": ("compositional_value.overall_score", args.min_compositional),
            "overall": ("overall.total_score", args.min_overall),
        }
        for name, (path, minimum) in limits.items():
            if nested_number(evaluation, path) < minimum:
                return f"{name}_below_{minimum:g}"
    except (KeyError, TypeError, ValueError):
        return "invalid_score_schema"
    return None


def select_from_bucket(
    rows: Sequence[Dict[str, Any]],
    target: int,
    seed: int,
    bucket_key: str,
    anchor_score: float,
    regular_score: float,
    hard_fraction: float,
    regular_fraction: float,
) -> Tuple[List[Dict[str, Any]], Counter]:
    if target > len(rows):
        raise ValueError(f"bucket {bucket_key} has {len(rows)} eligible rows, needs {target}")
    bands: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        bands[quality_band(row, anchor_score, regular_score)].append(row)
    desired = {
        "hard": int(math.floor(target * hard_fraction)),
        "regular": int(math.floor(target * regular_fraction)),
    }
    desired["anchor"] = target - desired["hard"] - desired["regular"]
    capacities = {band: len(bands.get(band, [])) for band in ("hard", "regular", "anchor")}
    counts = largest_remainder_quotas(desired, target, capacities)
    selected: List[Dict[str, Any]] = []
    selected_ids: set[int] = set()
    band_counts: Counter = Counter()
    for band in ("hard", "regular", "anchor"):
        pool = list(bands.get(band, []))
        rng = stable_rng(seed, f"{bucket_key}|{band}")
        rng.shuffle(pool)
        take = min(counts.get(band, 0), len(pool))
        selected.extend(pool[:take])
        selected_ids.update(id(row) for row in pool[:take])
        band_counts[band] += take
    if len(selected) < target:
        remainder = [row for row in rows if id(row) not in selected_ids]
        stable_rng(seed, f"{bucket_key}|fallback").shuffle(remainder)
        selected.extend(remainder[: target - len(selected)])
        band_counts["fallback"] += target - sum(band_counts.values())
    return selected, band_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a distribution-preserving 4K GeoChat training subset.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--target-count", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--min-image", type=float, default=5.0)
    parser.add_argument("--min-text", type=float, default=8.0)
    parser.add_argument("--min-alignment", type=float, default=7.0)
    parser.add_argument("--min-answer", type=float, default=7.0)
    parser.add_argument("--min-compositional", type=float, default=5.0)
    parser.add_argument("--min-overall", type=float, default=7.5)
    parser.add_argument("--anchor-score", type=float, default=9.7)
    parser.add_argument("--regular-score", type=float, default=8.5)
    parser.add_argument("--hard-fraction", type=float, default=0.25)
    parser.add_argument("--regular-fraction", type=float, default=0.55)
    args = parser.parse_args()
    if args.target_count <= 0:
        raise ValueError("target-count must be positive")
    if args.hard_fraction < 0 or args.regular_fraction < 0 or args.hard_fraction + args.regular_fraction > 1:
        raise ValueError("band fractions must be non-negative and sum to at most 1")

    rows = read_jsonl(Path(args.input))
    if len({row.get("_source_index") for row in rows}) != len(rows):
        raise ValueError("duplicate or missing _source_index in input")
    classes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    rejected: Counter = Counter()
    for row in rows:
        cls = source_class(row)
        reason = gate_reason(row, args)
        if reason is None:
            classes[cls].append(row)
        else:
            rejected[reason] += 1
    all_classes = sorted({source_class(row) for row in rows})
    if args.target_count < len(all_classes):
        raise ValueError("target-count is smaller than the number of source classes")
    class_sizes = Counter(source_class(row) for row in rows)
    class_quotas = largest_remainder_quotas(class_sizes, args.target_count)

    full_none = Counter()
    eligible_none = Counter()
    for row in rows:
        cls = source_class(row)
        if answer_bucket(row) == "none":
            full_none[cls] += 1
    for cls, bucket_rows in classes.items():
        eligible_none[cls] = sum(answer_bucket(row) == "none" for row in bucket_rows)
    target_none_total = round(args.target_count * sum(full_none.values()) / len(rows))
    none_quotas = largest_remainder_quotas(
        {cls: class_quotas[cls] * full_none[cls] / class_sizes[cls] for cls in all_classes},
        target_none_total,
        eligible_none,
    )

    selected: List[Dict[str, Any]] = []
    band_report: Counter = Counter()
    class_report: Dict[str, Any] = {}
    for cls in all_classes:
        rows_by_answer = defaultdict(list)
        for row in classes.get(cls, []):
            rows_by_answer[answer_bucket(row)].append(row)
        targets = {"none": none_quotas[cls], "positive": class_quotas[cls] - none_quotas[cls]}
        class_report[cls] = {
            "source_count": class_sizes[cls],
            "eligible_count": len(classes.get(cls, [])),
            "target_count": class_quotas[cls],
            "none_source_count": full_none[cls],
            "none_target_count": targets["none"],
        }
        for kind, target in targets.items():
            picked, bands = select_from_bucket(
                rows_by_answer[kind], target, args.seed, f"{cls}|{kind}",
                args.anchor_score, args.regular_score, args.hard_fraction, args.regular_fraction,
            )
            selected.extend(picked)
            for band, count in bands.items():
                band_report[band] += count

    selected.sort(key=lambda row: int(row["_source_index"]))
    if len(selected) != args.target_count:
        raise AssertionError(f"selected {len(selected)} rows, expected {args.target_count}")
    selected_ids = {row["_source_index"] for row in selected}
    report = {
        "input": str(Path(args.input)),
        "output": str(Path(args.output)),
        "target_count": args.target_count,
        "seed": args.seed,
        "method": "quality_gate_then_source_class_and_none_stratified_band_sampling",
        "thresholds": {
            "image": args.min_image, "text": args.min_text, "alignment": args.min_alignment,
            "answer": args.min_answer, "compositional": args.min_compositional, "overall": args.min_overall,
        },
        "bands": {"hard_below_regular": args.hard_fraction, "regular": args.regular_fraction, "anchor": 1 - args.hard_fraction - args.regular_fraction},
        "input_count": len(rows),
        "eligible_count": sum(len(values) for values in classes.values()),
        "rejected_by_gate": dict(rejected),
        "selected_count": len(selected),
        "selected_none_count": sum(answer_bucket(row) == "none" for row in selected),
        "selected_source_indices_unique": len(selected_ids) == len(selected),
        "selected_bands": dict(band_report),
        "class_report": class_report,
        "warning": "This is a score-only selection; downstream training ablation is still required.",
    }
    atomic_write_jsonl(Path(args.output), selected)
    atomic_write_json(Path(args.report), report)
    print(json.dumps({
        "input_count": len(rows), "eligible_count": report["eligible_count"],
        "selected_count": len(selected), "selected_none_count": report["selected_none_count"],
        "rejected_by_gate": dict(rejected), "selected_bands": dict(band_report),
        "output": args.output, "report": args.report,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
