"""Prepare a LLaMA-Factory ShareGPT dataset and LoRA SFT configuration."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Hugging Face model identifier or local model path")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    data_dir = run / "data"
    cfg = json.loads(Path(__file__).with_name("sft_lora_options.json").read_text(encoding="utf-8"))
    with args.selected.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError("Selection is empty")

    for row in records:
        images, turns = row["images"], row["conversations"]
        if len(images) != turns[0]["value"].count("<image>") or not all(Path(path).is_file() for path in images):
            raise ValueError(f"Missing image or image marker at source index {row.get('_source_index')}")
        row["images"] = [str(Path(path).resolve()) for path in images]

    data_dir.mkdir(parents=True, exist_ok=False)
    with (data_dir / "selected.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        for row in records:
            record = {"images": row["images"], "conversations": row["conversations"]}
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    dataset_info = {
        "selected": {
            "file_name": "selected.jsonl", "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
        }
    }
    (data_dir / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2) + "\n", encoding="utf-8")
    model = Path(args.model).expanduser()
    cfg.update(model_name_or_path=str(model.resolve()) if model.is_dir() else args.model,
               dataset="selected", dataset_dir=str(data_dir), output_dir=str(run / "adapter"))
    # JSON syntax is a subset of YAML. The extension selects the YAML loader in LLaMA-Factory.
    config = run / "train.yaml"
    config.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} records\nRun: llamafactory-cli train \"{config}\"")


if __name__ == "__main__":
    main()
