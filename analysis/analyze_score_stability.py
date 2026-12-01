"""Calculate mean absolute pairwise score differences across three rounds."""

import argparse
import json
import math
import statistics
from itertools import combinations
from pathlib import Path


DIMENSIONS = (
    "image_quality", "text_quality", "image_text_alignment", "answer_quality", "compositional_value",
)


def load_round(path):
    rows = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            index = row["_source_index"]
            if type(index) is not int or index in rows:
                raise ValueError(f"Invalid or duplicate source index at {path}:{line_number}")
            rows[index] = row
    return rows


def extract_scores(row):
    evaluation = row["remote_sensing_quality_evaluation"]
    if evaluation.get("quality_complete") is not True or evaluation.get("judge_parse_ok") is not True:
        raise ValueError(f"Incomplete scoring record: {row['_source_index']}")
    scores = {}
    for dimension in DIMENSIONS:
        score = evaluation[dimension]["overall_score"]
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 10:
            raise ValueError(f"Invalid {dimension} score: {row['_source_index']}")
        scores[dimension] = score
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round1", type=Path, required=True)
    parser.add_argument("--round2", type=Path, required=True)
    parser.add_argument("--round3", type=Path, required=True)
    args = parser.parse_args()

    rounds = [load_round(path) for path in (args.round1, args.round2, args.round3)]
    common_ids = sorted(set.intersection(*(set(round_) for round_ in rounds)))
    if not common_ids:
        raise ValueError("No common samples across the three rounds")

    differences = {dimension: [] for dimension in DIMENSIONS}
    for index in common_ids:
        rows = [round_[index] for round_ in rounds]
        for row in rows[1:]:
            if any(row.get(key) != rows[0].get(key) for key in ("conversations", "images", "image")):
                raise ValueError(f"Input mismatch across rounds: {index}")
        scores = [extract_scores(row) for row in rows]
        for dimension in DIMENSIONS:
            pairs = combinations((round_[dimension] for round_ in scores), 2)
            differences[dimension].append(statistics.fmean(abs(a - b) for a, b in pairs))

    means = {dimension: statistics.fmean(values) for dimension, values in differences.items()}
    print(json.dumps({"sample_count": len(common_ids), "mean_absolute_pairwise_difference": means}, indent=2))


if __name__ == "__main__":
    main()
