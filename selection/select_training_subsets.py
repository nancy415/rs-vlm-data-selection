#!/usr/bin/env python3
"""Create distribution-preserving GeoChat 4K/15K training subsets.

Scores are used as a conservative gate for positive classification examples.
Valid open-set ``None`` examples are protected separately because their low
image score does not imply an invalid label. Quotas follow the original pool
over class, answer type, option-count bucket, and score band; final order is
shuffled for training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


DEFAULT_INPUT = "geochat_quality_scored_gpt56.jsonl"
DEFAULT_SEED = 20260813


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"line {line_no}: expected a JSON object")
            rows.append(value)
    return rows


def atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def evaluation(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("remote_sensing_quality_evaluation")
    if not isinstance(value, Mapping):
        raise ValueError("missing remote_sensing_quality_evaluation")
    return value


def number(row: Mapping[str, Any], path: str) -> float:
    value: Any = evaluation(row)
    for part in path.split("."):
        value = value[part]
    return float(value)


def source_class(row: Mapping[str, Any]) -> str:
    images = row.get("images")
    if isinstance(images, str):
        images = [images]
    if not isinstance(images, Sequence) or not images:
        raise ValueError("missing images")
    parts = [part for part in str(images[0]).replace("\\", "/").split("/") if part]
    if len(parts) < 2:
        raise ValueError(f"cannot infer source class from {images[0]!r}")
    return parts[-2].casefold()


def answer(row: Mapping[str, Any]) -> str:
    conversations = row.get("conversations")
    if not isinstance(conversations, Sequence):
        raise ValueError("missing conversations")
    for turn in reversed(conversations):
        if isinstance(turn, Mapping) and str(turn.get("from", "")).casefold() in {"gpt", "assistant"}:
            return str(turn.get("value", "")).strip().casefold()
    raise ValueError("missing assistant answer")


def answer_type(row: Mapping[str, Any]) -> str:
    value = re.sub(r"[^a-z]+", " ", answer(row)).strip()
    return "none" if value in {"none", "none of the above"} else "positive"


def option_bucket(row: Mapping[str, Any]) -> str:
    prompt = str((row.get("conversations") or [{}])[0].get("value", ""))
    match = re.search(r"Classes:\s*(.*?)\s*\.\s*Answer", prompt, re.IGNORECASE | re.DOTALL)
    count = len([item for item in match.group(1).split(",") if item.strip()]) if match else 0
    return "small" if count <= 10 else "medium" if count <= 25 else "large"


def score_band(row: Mapping[str, Any]) -> str:
    value = number(row, "overall.total_score")
    if value < 7.5:
        return "hard"
    if value < 8.5:
        return "regular"
    if value < 9.7:
        return "high"
    return "anchor"


def valid_structure(row: Mapping[str, Any]) -> bool:
    value = evaluation(row)
    return (
        value.get("quality_complete") is True
        and value.get("judge_parse_ok") is True
        and value.get("image_quality", {}).get("image_visible_to_judge") is True
    )


def positive_gate(row: Mapping[str, Any]) -> str | None:
    if not valid_structure(row):
        return "invalid_judge_or_image"
    checks = {
        "image": ("image_quality.overall_score", 3.0),
        "text": ("text_quality.overall_score", 7.0),
        "alignment": ("image_text_alignment.overall_score", 5.0),
        "answer": ("answer_quality.overall_score", 5.0),
        "compositional": ("compositional_value.overall_score", 3.0),
        "overall": ("overall.total_score", 5.0),
    }
    for label, (path, threshold) in checks.items():
        if number(row, path) < threshold:
            return f"{label}_below_{threshold:g}"
    return None


def stable_key(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{seed}|{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def allocate(weights: Mapping[Tuple[str, ...], float], capacities: Mapping[Tuple[str, ...], int], total: int) -> Dict[Tuple[str, ...], int]:
    available = {key: int(capacities.get(key, 0)) for key in weights if int(capacities.get(key, 0)) > 0}
    if total > sum(available.values()):
        raise ValueError(f"cannot allocate {total}; only {sum(available.values())} candidates")
    if not available:
        return {}
    quotas = {key: 0 for key in available}
    remaining = total
    # Iterative proportional allocation redistributes quota from absent/short strata.
    while remaining:
        weight_sum = sum(max(0.0, float(weights[key])) for key in available if quotas[key] < available[key])
        if weight_sum <= 0:
            keys = [key for key in available if quotas[key] < available[key]]
            for key in keys[:remaining]:
                quotas[key] += 1
            break
        ideals = {key: remaining * max(0.0, float(weights[key])) / weight_sum for key in available if quotas[key] < available[key]}
        additions = {key: min(available[key] - quotas[key], int(math.floor(value))) for key, value in ideals.items()}
        added = sum(additions.values())
        for key, count in additions.items():
            quotas[key] += count
        remaining -= added
        if not remaining:
            break
        order = sorted(
            (key for key in ideals if quotas[key] < available[key]),
            key=lambda key: (ideals[key] - math.floor(ideals[key]), available[key] - quotas[key], key),
            reverse=True,
        )
        for key in order:
            if not remaining:
                break
            quotas[key] += 1
            remaining -= 1
    return quotas


def select_subset(rows: List[Dict[str, Any]], target: int, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if target <= 0 or target > len(rows):
        raise ValueError(f"target must be in [1, {len(rows)}]")
    full_classes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    eligible_classes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    full_by_class_kind: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    eligible_by_class_kind: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    rejected = Counter()
    for row in rows:
        cls = source_class(row)
        kind = answer_type(row)
        full_classes[cls].append(row)
        full_by_class_kind[(cls, kind)].append(row)
        if kind == "none":
            if valid_structure(row):
                eligible_classes[cls].append(row)
                eligible_by_class_kind[(cls, kind)].append(row)
            else:
                rejected["none_invalid_structure"] += 1
        else:
            reason = positive_gate(row)
            if reason is None:
                eligible_classes[cls].append(row)
                eligible_by_class_kind[(cls, kind)].append(row)
            else:
                rejected[reason] += 1

    # First preserve the class distribution. This prevents classes with more
    # low-scoring images from losing their quota at 15K.
    class_keys = [(cls,) for cls in full_classes]
    class_quota = allocate(
        {key: len(full_classes[key[0]]) for key in class_keys},
        {key: len(eligible_classes.get(key[0], [])) for key in class_keys},
        target,
    )
    full_none = sum(1 for row in rows if answer_type(row) == "none")
    target_none = round(target * full_none / len(rows))
    none_quota = allocate(
        {key: len(full_by_class_kind[(key[0], "none")]) for key in class_keys},
        {key: len(eligible_by_class_kind.get((key[0], "none"), [])) for key in class_keys},
        target_none,
    )

    selected: List[Dict[str, Any]] = []
    selection_band_counts = Counter()
    for class_key, class_count in class_quota.items():
        cls = class_key[0]
        class_none_count = none_quota.get(class_key, 0)
        for kind, kind_count in (("none", class_none_count), ("positive", class_count - class_none_count)):
            full_pool = full_by_class_kind[(cls, kind)]
            eligible_pool = eligible_by_class_kind.get((cls, kind), [])
            strata_full: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
            strata_eligible: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
            for row in full_pool:
                strata_full[(option_bucket(row), score_band(row))].append(row)
            for row in eligible_pool:
                strata_eligible[(option_bucket(row), score_band(row))].append(row)
            stratum_quota = allocate(
                {key: len(value) for key, value in strata_full.items()},
                {key: len(value) for key, value in strata_eligible.items()},
                kind_count,
            )
            for stratum, count in stratum_quota.items():
                pool = list(strata_eligible[stratum])
                pool.sort(key=lambda row: stable_key(seed, f"{cls}|{kind}|{stratum}|{row['_source_index']}"))
                picked = pool[:count]
                selected.extend(picked)
                selection_band_counts.update(score_band(row) for row in picked)
    if len(selected) != target:
        raise AssertionError(f"selected {len(selected)} rows instead of {target}")
    # Training order must be shuffled; source-index order would create class blocks.
    selected.sort(key=lambda row: stable_key(seed + 1, str(row["_source_index"])))
    selected_ids = {row["_source_index"] for row in selected}
    report = {
        "input_count": len(rows),
        "target_count": target,
        "selected_count": len(selected),
        "seed": seed,
        "method": "conservative_positive_gate_plus_original_strata_proportional_sampling",
        "positive_gate": {
            "image": 3.0, "text": 7.0, "alignment": 5.0,
            "answer": 5.0, "compositional": 3.0, "overall": 5.0,
        },
        "none_policy": "preserve valid structurally complete None examples without score gate",
        "eligible_count": sum(len(group) for group in eligible_classes.values()),
        "rejected_by_gate": dict(rejected),
        "selected_source_indices_unique": len(selected_ids) == len(selected),
        "selected_none_count": sum(answer_type(row) == "none" for row in selected),
        "selected_class_quota_range": [min(Counter(source_class(row) for row in selected).values()), max(Counter(source_class(row) for row in selected).values())],
        "selected_score_band_counts": dict(selection_band_counts),
        "selected_distribution": {
            "class": dict(Counter(source_class(row) for row in selected)),
            "answer_type": dict(Counter(answer_type(row) for row in selected)),
            "option_bucket": dict(Counter(option_bucket(row) for row in selected)),
            "score_band": dict(Counter(score_band(row) for row in selected)),
        },
        "source_distribution": {
            "class": dict(Counter(source_class(row) for row in rows)),
            "answer_type": dict(Counter(answer_type(row) for row in rows)),
            "option_bucket": dict(Counter(option_bucket(row) for row in rows)),
            "score_band": dict(Counter(score_band(row) for row in rows)),
        },
        "warning": "Selection quality must be verified with matched random baselines and repeated downstream seeds.",
    }
    return selected, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Select GeoChat training subsets with distribution-preserving quotas.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--targets", default="4000,15000")
    parser.add_argument("--prefix", default="quality_train")
    args = parser.parse_args()
    rows = read_jsonl(Path(args.input))
    if len({row.get("_source_index") for row in rows}) != len(rows):
        raise ValueError("input _source_index values are not unique")
    for value in args.targets.split(","):
        target = int(value.strip())
        # Reuse the same within-stratum order so smaller targets are strict
        # subsets of larger targets, which makes data-size curves interpretable.
        selected, report = select_subset(rows, target, args.seed)
        output = Path(f"{args.prefix}{target}.jsonl")
        report_path = Path(f"{args.prefix}{target}_report.json")
        atomic_write_jsonl(output, selected)
        atomic_write_json(report_path, report)
        print(json.dumps({"output": str(output), "report": str(report_path), "summary": {
            "input": report["input_count"], "eligible": report["eligible_count"],
            "selected": report["selected_count"], "none": report["selected_none_count"],
            "rejected": report["rejected_by_gate"], "distribution": report["selected_distribution"],
        }}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
