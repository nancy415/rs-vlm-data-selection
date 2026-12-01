# Quality-Aware and Distribution-Preserving Data Selection for Remote Sensing Vision-Language Models

Source code and configuration for the paper's candidate-pool extraction, five-dimensional quality scoring, training-subset selection, LoRA fine-tuning, benchmark evaluation, component ablation, and repeated-scoring analysis. Run the commands from the repository root with locally obtained data and checkpoints.

## 1. Extract and score the candidate pool

Use Python 3.12. Obtain [GeoChat-Instruct](https://github.com/mbzuai-oryx/GeoChat/blob/main/docs/Data.md) and extract the NWPU-RESISC45 image folders. The extractor preserves the original scene-classification questions and reference answers.

```bash
python -m pip install -r requirements.txt
python selection/prepare_candidate_pool.py \
  --annotations data/GeoChat_Instruct.json \
  --nwpu-images data/NWPU-RESISC45 \
  --output runs/candidate_pool.json
```

Set `INFERAI_API_KEY` in your local environment and provide the URL and model identifier for a compatible Responses API. The quality scorer returns image quality, instruction quality, image–text–label alignment, reference-answer correctness, and training utility. It computes the overall score with weights of 0.10, 0.05, 0.30, 0.45, and 0.10, respectively.

```bash
python scoring/score_sample_quality.py \
  --input runs/candidate_pool.json \
  --output runs/scores.jsonl --errors runs/scoring_errors.jsonl \
  --base-url "$INFERAI_BASE_URL" --model "$INFERAI_MODEL"
```

Keep the input order and output paths fixed when resuming a scoring run.

## 2. Select training subsets

```bash
python selection/select_training_subsets.py \
  --input runs/scores.jsonl --targets 4000,15000 \
  --seed 20260813 --prefix runs/quality_train
```

The selector uses the paper's quality gate and proportional allocation across scene categories, answer types, candidate-set sizes, and score tiers. It allocates quotas separately for valid `None` records. The command creates `runs/quality_train4000.jsonl`, `runs/quality_train15000.jsonl`, and local selection reports. Change `--targets` to generate subsets for other budgets in the training-size experiment.

## 3. Fine-tune with LoRA

Install [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) with the `qwen3_5_nothink` template. Prepare one training directory per model and budget.

```bash
python training/prepare_sft.py --selected runs/quality_train4000.jsonl \
  --model Qwen/Qwen3.5-9B --run-dir runs/qwen9b_4k
llamafactory-cli train runs/qwen9b_4k/train.yaml
```

Use `Qwen/Qwen3.5-35B-A3B` for the 35B runs. The [training settings](training/sft_lora_options.json) specify BF16 LoRA, rank 8, batch size 2, gradient accumulation 8, a 4,096-token sequence limit, and three epochs.

## 4. Evaluate on AID, UC Merced, and RSVQA-LRBEN

Obtain [AID](https://captain-whu.github.io/BED4RS/), [UC Merced](https://vision.ucmerced.edu/datasets/), and [RSVQA-LRBEN](https://rsvqa.sylvainlobry.com/) from their providers. Set up a compatible CUDA, PyTorch, Transformers, and vLLM environment. The AID and UC Merced JSONL inputs contain `image`, `text` with the candidate classes, and `ground_truth`.

```bash
python evaluation/aid_9b.py --input data/aid.jsonl \
  --base-model models/Qwen3.5-9B --adapter runs/qwen9b_4k/adapter \
  --output runs/aid_qwen9b_4k.jsonl
```

Choose the corresponding AID or UC Merced script for the model size. The RSVQA-LRBEN scripts take a local image root and test JSONL with the image, question, reference answer, and question type. Run `python evaluation/lrben_35b_merged.py --help` for the checkpoint and dataset arguments.

## 5. Run the component ablation

```bash
python selection/prepare_component_ablation.py \
  --input runs/scores.jsonl --output-dir runs/ablation
```

This prepares the four subsets for the 9B, 4K ablation: random, quality gate only, stratified sampling only, and both components. The stratified ablation groups use the fixed tier quotas from that experiment. Run the LoRA setup and the AID and UC Merced evaluators on each group with the same training settings.

## 6. Measure repeated-scoring stability

Draw a fixed sample from the initial quality scores. Each scene category contributes the same number of samples from each of its three score tiers.

```bash
python scoring/prepare_stability_sample.py \
  --input runs/candidate_pool.json --baseline runs/scores.jsonl \
  --output runs/stability_sample.json

for round in 2 3; do
  python scoring/score_sample_quality.py --input runs/candidate_pool.json \
    --sample-file runs/stability_sample.json --output "runs/scores_round${round}.jsonl" \
    --errors "runs/errors_round${round}.jsonl" \
    --base-url "$INFERAI_BASE_URL" --model "$INFERAI_MODEL"
done

python analysis/analyze_score_stability.py --round1 runs/scores.jsonl \
  --round2 runs/scores_round2.jsonl --round3 runs/scores_round3.jsonl
```

The analysis matches source indices and calculates the mean absolute difference between the three round pairs for each scoring dimension.
