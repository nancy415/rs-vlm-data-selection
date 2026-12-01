"""Extract the NWPU-RESISC45 scene classification records from GeoChat-Instruct."""

import argparse
import json
from collections import Counter
from pathlib import Path, PurePosixPath

from select_training_subsets import atomic_write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--nwpu-images", type=Path, required=True, help="Directory containing the 45 class folders")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.nwpu_images.resolve(strict=True)
    with args.annotations.open(encoding="utf-8") as handle:
        annotations = json.load(handle)

    selected, seen = [], set()
    classes = Counter()
    for item in annotations:
        images = item.get("images") or item.get("image") or []
        if isinstance(images, str):
            images = [images]
        turns = item.get("conversations") or []
        if len(images) != 1 or len(turns) != 2:
            continue
        prompt = turns[0].get("value", "").replace("<image>", "").strip()
        if not prompt.startswith("Classify the given image in one of the following classes."):
            continue
        parts = PurePosixPath(images[0].replace("\\", "/")).parts
        if len(parts) < 3 or parts[-3].casefold() != "nwpu-resisc45":
            continue
        category, filename = parts[-2:]
        image = (root / category / filename).resolve(strict=True)
        if not image.is_file() or not image.is_relative_to(root):
            raise ValueError(f"Expected an image inside {root}: {image}")
        if image in seen:
            raise ValueError(f"Multiple scene-classification records for {category}/{filename}")
        seen.add(image)
        selected.append({"images": [str(image)], "conversations": turns})
        classes[category.casefold()] += 1

    if len(classes) != 45 or set(classes.values()) != {700}:
        raise ValueError(f"Expected 45 classes with 700 records each, got {len(classes)} classes and {len(selected)} records")
    atomic_write_json(args.output, selected)
    print(f"Wrote {len(selected)} candidates from {len(classes)} source classes to {args.output}")


if __name__ == "__main__":
    main()
