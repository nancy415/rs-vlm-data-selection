"""Draw a fixed sample for repeated quality scoring."""

import argparse
import json
import math
import random
from pathlib import Path

from score_sample_quality import get_image_path, load_sample_indices, pool_fingerprint


def group_scores(baseline, data):
    by_class = {}
    seen = set()
    with baseline.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            index, score = row["_source_index"], float(row["quality_score"])
            if type(index) is not int or not 0 <= index < len(data) or not math.isfinite(score):
                raise ValueError(f"Invalid baseline score at {baseline}:{line_number}")
            if index in seen:
                continue
            image = get_image_path(data[index])
            if get_image_path(row) not in ("", image):
                raise ValueError(f"Image path mismatch at source index {index}")
            seen.add(index)
            scene = Path(image).parent.name
            by_class.setdefault(scene, []).append((score, index))
    return by_class


def draw_indices(by_class, per_tier, seed):
    rng = random.Random(seed)
    selected = []
    for scene, entries in sorted(by_class.items()):
        # Randomize ties before sorting, as in the original stability draw.
        rng.shuffle(entries)
        entries.sort(key=lambda pair: pair[0])
        n = len(entries)
        tiers = (entries[:n // 3], entries[n // 3:2 * n // 3], entries[2 * n // 3:])
        for tier in tiers:
            if len(tier) < per_tier:
                raise ValueError(f"Too few records in a score tier for {scene}")
            selected.extend(index for _, index in rng.sample(tier, per_tier))
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-per-class", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.sample_per_class <= 0 or args.sample_per_class % 3:
        parser.error("--sample-per-class must be a positive multiple of three")

    data = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Expected an array of input records")
    if args.output.exists():
        count = len(load_sample_indices(args.output, data))
        print(f"Reusing the fixed sample of {count} records in {args.output}")
        return

    by_class = group_scores(args.baseline, data)
    if len(by_class) != 45:
        raise ValueError(f"Expected 45 scored scene categories, found {len(by_class)}")
    indices = draw_indices(by_class, args.sample_per_class // 3, args.seed)
    manifest = {
        "source_size": len(data), "source_fingerprint": pool_fingerprint(data),
        "seed": args.seed, "sample_per_class": args.sample_per_class, "indices": indices,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    print(f"Wrote a fixed sample of {len(indices)} records to {args.output}")


if __name__ == "__main__":
    main()
