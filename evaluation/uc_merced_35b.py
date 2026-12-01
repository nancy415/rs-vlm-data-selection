# -*- coding: utf-8 -*-
"""
基础模型 + LoRA 动态加载评测

评测流程：
1. 只加载一次基础模型，并开启 vLLM 动态 LoRA 支持；
2. 使用“基础模型 + LoRA checkpoint”对遥感图片进行分类；
3. 复用同一个已经加载的 vLLM 实例，但第二阶段不传 lora_request，
   因而使用纯基础模型判断 predicted_category 与 ground_truth 是否一致；
4. 基础模型只允许输出：
      A：预测类别与 ground_truth 一致；
      B：预测类别与 ground_truth 不一致；
5. 准确率 = A 的数量 / 有效样本总数。
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


# =========================
# 配置区域
# =========================

INPUT_FILE = None
OUTPUT_FILE = None

# LoRA 训练时所使用的基础模型。
BASE_MODEL_PATH = None


# 改成需要评测的 LoRA checkpoint 路径。
# LORA_MODEL_PATH = (
# )
LORA_MODEL_PATH = None

# 每次提交给 vLLM 的请求数量。显存不足时可改为 32 或 16。
INFERENCE_BATCH_SIZE = 64

MAX_MODEL_LEN = 8192
CLASSIFICATION_MAX_TOKENS = 64
JUDGE_MAX_TOKENS = 8
ENABLE_THINKING = False

# 必须不小于 adapter_config.json 中的 r。
MAX_LORA_RANK = 64

# 前多少条样本打印详细结果。
PRINT_FIRST_N = 10


# =========================
# 通用工具
# =========================


def iter_batches(items: List[Any], batch_size: int):
    """按固定大小切分列表。"""
    if batch_size <= 0:
        raise ValueError("INFERENCE_BATCH_SIZE 必须大于 0。")

    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def resolve_image_path(image_path: str) -> str:
    """解析软链接并返回图片真实路径。"""
    return os.path.realpath(os.path.abspath(image_path))


def load_image(image_path: str) -> Image.Image:
    """读取图片并复制为独立的 RGB 图像，避免文件句柄未关闭。"""
    with Image.open(image_path) as image:
        return image.convert("RGB").copy()


def apply_chat_template(
    messages: List[Dict[str, Any]],
    processor: Optional[Any],
    tokenizer: Any,
) -> str:
    """统一调用 processor/tokenizer 的聊天模板。"""
    template_owner = processor if processor is not None else tokenizer

    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }

    # 某些 tokenizer 不接受 enable_thinking，因此做一次兼容回退。
    try:
        return template_owner.apply_chat_template(
            messages,
            enable_thinking=ENABLE_THINKING,
            **kwargs,
        )
    except TypeError:
        return template_owner.apply_chat_template(messages, **kwargs)


def parse_response(
    raw_content: str,
    enable_thinking: bool = False,
) -> Tuple[str, bool]:
    """移除显式思考内容并返回最终答案。"""
    raw_content = raw_content or ""

    if not enable_thinking:
        return raw_content.strip(), True

    if "</think>" in raw_content:
        content = raw_content.split("</think>", 1)[-1].strip()
        return content, True

    return raw_content.strip(), False


def parse_judge_label(raw_content: str) -> str:
    """
    将基础模型判定结果规范为 A、B 或 INVALID。

    Prompt 已要求模型只输出 A/B；这里额外容错以下输出：
    - A
    - A.
    - Answer: A
    - The answer is B
    """
    text = (raw_content or "").strip().upper()

    if not text:
        return "INVALID"

    # 最理想情况：只输出 A 或 B，允许末尾少量标点。
    compact = re.sub(r"[\s\.,!?:;\-]+", "", text)
    if compact == "A":
        return "A"
    if compact == "B":
        return "B"

    # 容错提取独立的 A/B，但如果同时出现 A 和 B，则视为无效。
    labels = re.findall(r"(?<![A-Z])([AB])(?![A-Z])", text)
    unique_labels = set(labels)

    if unique_labels == {"A"}:
        return "A"
    if unique_labels == {"B"}:
        return "B"

    return "INVALID"


# =========================
# 构造第一阶段：图片分类输入
# =========================


def build_classification_input(
    entry: Dict[str, Any],
    processor: Optional[Any],
    tokenizer: Any,
) -> Dict[str, Any]:
    """为基础模型 + LoRA 构造图像分类输入。"""
    image_path = resolve_image_path(entry["image"])
    image = load_image(image_path)

    question = str(entry.get("text", "")).strip()

    if not question:
        question = (
            "Classify the scene category of this remote sensing image. "
            "Answer with only the category name."
        )

    question += (
        "\nReturn exactly one category name from the provided class list. "
        "Do not explain, do not analyze, and do not output any other text."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                },
                {
                    "type": "text",
                    "text": question,
                },
            ],
        }
    ]

    prompt = apply_chat_template(messages, processor, tokenizer)

    return {
        "prompt": prompt,
        "multi_modal_data": {
            "image": image,
        },
    }


# =========================
# 构造第二阶段：纯基础模型判断输入
# =========================


def build_judge_input(
    predicted_category: str,
    ground_truth: str,
    processor: Optional[Any],
    tokenizer: Any,
) -> Dict[str, str]:
    """
    构造文本判断请求。

    注意：调用 llm.generate 时不传 lora_request，
    所以这一阶段使用同一个 vLLM 实例中的纯基础模型。
    """
    judge_prompt = f"""You are a strict category-answer equivalence judge.

Compare the predicted category with the ground-truth category.

Rules:
1. Output exactly A if they refer to the same scene category.
2. Output exactly B if they refer to different scene categories.
3. Ignore only capitalization, surrounding punctuation, and harmless formatting differences.
4. Do not infer that two genuinely different categories are equivalent.
5. Output one character only: A or B. Do not explain.

Ground truth: {json.dumps(str(ground_truth), ensure_ascii=False)}
Prediction: {json.dumps(str(predicted_category), ensure_ascii=False)}
"""

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": judge_prompt,
                }
            ],
        }
    ]

    prompt = apply_chat_template(messages, processor, tokenizer)
    return {"prompt": prompt}


# =========================
# 数据读取
# =========================


def load_valid_entries() -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """读取 JSONL，并只保留图片存在且 ground_truth 非空的有效样本。"""
    entries: List[Dict[str, Any]] = []

    stats = {
        "empty_line": 0,
        "invalid_json": 0,
        "missing_image_field": 0,
        "missing_image_file": 0,
        "missing_ground_truth": 0,
    }

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line_id, line in enumerate(
            tqdm(f, desc="Loading evaluation data"),
            start=1,
        ):
            line = line.strip()

            if not line:
                stats["empty_line"] += 1
                continue

            try:
                entry = json.loads(line)
            except Exception as exc:
                print(f"[跳过] 第 {line_id} 行 JSON 解析失败：{exc}")
                stats["invalid_json"] += 1
                continue

            if not isinstance(entry, dict):
                print(f"[跳过] 第 {line_id} 行不是 JSON object")
                stats["invalid_json"] += 1
                continue

            image_value = entry.get("image")
            if not image_value:
                print(f"[跳过] 第 {line_id} 行缺少 image 字段")
                stats["missing_image_field"] += 1
                continue

            image_path = resolve_image_path(str(image_value))
            if not os.path.isfile(image_path):
                print(
                    f"[跳过] 图片不存在：原路径={image_value}，"
                    f"实际路径={image_path}"
                )
                stats["missing_image_file"] += 1
                continue

            ground_truth = str(entry.get("ground_truth", "")).strip()
            if not ground_truth:
                print(f"[跳过] 第 {line_id} 行缺少有效 ground_truth")
                stats["missing_ground_truth"] += 1
                continue

            # 记录源文件行号，便于排查，但不修改原 entry。
            wrapped_entry = entry.copy()
            wrapped_entry["_source_line_id"] = line_id
            entries.append(wrapped_entry)

    return entries, stats


# =========================
# 两阶段批量推理
# =========================


def run_lora_classification(
    llm: LLM,
    entries: List[Dict[str, Any]],
    processor: Optional[Any],
    tokenizer: Any,
    lora_request: LoRARequest,
    sampling_params: SamplingParams,
) -> List[Dict[str, Any]]:
    """第一阶段：基础模型 + LoRA 对图片分类。"""
    predictions: List[Dict[str, Any]] = []

    progress = tqdm(total=len(entries), desc="Stage 1/2 LoRA classification")

    for entry_batch in iter_batches(entries, INFERENCE_BATCH_SIZE):
        request_batch = [
            build_classification_input(entry, processor, tokenizer)
            for entry in entry_batch
        ]

        # 传入 lora_request：当前批次使用基础模型 + LoRA。
        outputs = llm.generate(
            request_batch,
            sampling_params,
            lora_request=lora_request,
            use_tqdm=False,
        )

        if len(outputs) != len(entry_batch):
            raise RuntimeError(
                "LoRA 分类输出数量与输入数量不一致："
                f"input={len(entry_batch)}, output={len(outputs)}"
            )

        for output in outputs:
            raw_text = output.outputs[0].text.strip()
            parsed_answer, is_complete = parse_response(
                raw_text,
                enable_thinking=ENABLE_THINKING,
            )

            predictions.append(
                {
                    "classification_raw_output": raw_text,
                    "predicted_category": parsed_answer,
                    "classification_is_complete": is_complete,
                }
            )

        progress.update(len(entry_batch))

    progress.close()
    return predictions


def run_base_model_judging(
    llm: LLM,
    entries: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
    processor: Optional[Any],
    tokenizer: Any,
    sampling_params: SamplingParams,
) -> List[Dict[str, Any]]:
    """第二阶段：同一个 vLLM 实例中的纯基础模型输出 A/B。"""
    if len(entries) != len(predictions):
        raise ValueError("entries 与 predictions 数量不一致。")

    paired_items = list(zip(entries, predictions))
    judgments: List[Dict[str, Any]] = []

    progress = tqdm(total=len(paired_items), desc="Stage 2/2 Base-model judging")

    for paired_batch in iter_batches(paired_items, INFERENCE_BATCH_SIZE):
        request_batch = []

        for entry, prediction in paired_batch:
            request_batch.append(
                build_judge_input(
                    predicted_category=prediction["predicted_category"],
                    ground_truth=str(entry.get("ground_truth", "")),
                    processor=processor,
                    tokenizer=tokenizer,
                )
            )

        # 关键：这里故意不传 lora_request。
        # 因此复用同一个已加载的 llm，但使用纯基础模型进行 A/B 判断。
        outputs = llm.generate(
            request_batch,
            sampling_params,
            use_tqdm=False,
        )

        if len(outputs) != len(paired_batch):
            raise RuntimeError(
                "基础模型判断输出数量与输入数量不一致："
                f"input={len(paired_batch)}, output={len(outputs)}"
            )

        for output in outputs:
            raw_text = output.outputs[0].text.strip()
            parsed_text, is_complete = parse_response(
                raw_text,
                enable_thinking=ENABLE_THINKING,
            )
            judge_label = parse_judge_label(parsed_text)

            judgments.append(
                {
                    "judge_raw_output": raw_text,
                    "judge_parsed_output": parsed_text,
                    "judge_label": judge_label,
                    "judge_is_complete": is_complete,
                }
            )

        progress.update(len(paired_batch))

    progress.close()
    return judgments


# =========================
# 主程序
# =========================


def main() -> None:
    # ---------- 路径检查 ----------
    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(f"评测文件不存在：{INPUT_FILE}")

    if not os.path.isdir(BASE_MODEL_PATH):
        raise FileNotFoundError(f"基础模型不存在：{BASE_MODEL_PATH}")

    if not os.path.isdir(LORA_MODEL_PATH):
        raise FileNotFoundError(f"LoRA checkpoint 不存在：{LORA_MODEL_PATH}")

    # ---------- Processor / tokenizer ----------
    print("正在加载基础模型的 processor / tokenizer...")

    try:
        processor = AutoProcessor.from_pretrained(
            BASE_MODEL_PATH,
            trust_remote_code=True,
        )
        tokenizer = processor.tokenizer
        print("AutoProcessor 加载成功")

    except Exception as exc:
        print(f"AutoProcessor 加载失败，改用 AutoTokenizer：{exc}")
        processor = None
        tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL_PATH,
            use_fast=True,
            trust_remote_code=True,
        )

    # ---------- 两套生成参数 ----------
    classification_sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=CLASSIFICATION_MAX_TOKENS,
    )

    judge_sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=JUDGE_MAX_TOKENS,
    )

    # ---------- 只加载一次基础模型 ----------
    print("正在加载 vLLM 基础模型，并开启动态 LoRA 支持...")

    llm = LLM(
        model=BASE_MODEL_PATH,
        max_model_len=MAX_MODEL_LEN,
        tensor_parallel_size=1,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=0.9,
        enforce_eager=True,
        disable_log_stats=True,

        # 第一阶段需要动态加载 LoRA。
        enable_lora=True,
        max_loras=1,
        max_lora_rank=MAX_LORA_RANK,
    )

    lora_request = LoRARequest(
        "uc_scene_classification_lora",  # LoRA 名称
        1,                               # LoRA ID
        LORA_MODEL_PATH,                 # checkpoint 路径
    )

    print(f"基础模型：{BASE_MODEL_PATH}")
    print(f"LoRA checkpoint：{LORA_MODEL_PATH}")
    print(f"评测数据：{INPUT_FILE}")
    print(f"推理 batch size：{INFERENCE_BATCH_SIZE}")

    # ---------- 加载有效样本 ----------
    entries, load_stats = load_valid_entries()

    if not entries:
        raise RuntimeError(
            "没有读取到有效样本。请检查 JSONL、图片路径和 ground_truth。"
        )

    print(f"有效样本总数：{len(entries)}")
    print(f"空行数量：{load_stats['empty_line']}")
    print(f"JSON/格式无效数量：{load_stats['invalid_json']}")
    print(f"缺少 image 字段数量：{load_stats['missing_image_field']}")
    print(f"图片文件缺失数量：{load_stats['missing_image_file']}")
    print(f"缺少 ground_truth 数量：{load_stats['missing_ground_truth']}")

    # ---------- 第一阶段：基础模型 + LoRA 分类 ----------
    print("\n开始第一阶段：基础模型 + LoRA 对图片分类...")
    predictions = run_lora_classification(
        llm=llm,
        entries=entries,
        processor=processor,
        tokenizer=tokenizer,
        lora_request=lora_request,
        sampling_params=classification_sampling_params,
    )

    # ---------- 第二阶段：同一个纯基础模型判断 A/B ----------
    print("\n开始第二阶段：复用同一基础模型进行 A/B 判断...")
    judgments = run_base_model_judging(
        llm=llm,
        entries=entries,
        predictions=predictions,
        processor=processor,
        tokenizer=tokenizer,
        sampling_params=judge_sampling_params,
    )

    if not (len(entries) == len(predictions) == len(judgments)):
        raise RuntimeError(
            "样本、分类结果和判断结果数量不一致："
            f"entries={len(entries)}, "
            f"predictions={len(predictions)}, "
            f"judgments={len(judgments)}"
        )

    # ---------- 保存与统计 ----------
    a_count = 0
    b_count = 0
    invalid_judge_count = 0
    valid_sample_count = len(entries)

    print("\n两阶段推理完成，开始保存结果...")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:
        iterator = zip(entries, predictions, judgments)

        for i, (entry, prediction, judgment) in enumerate(
            tqdm(
                iterator,
                total=valid_sample_count,
                desc="Saving results",
            )
        ):
            judge_label = judgment["judge_label"]

            if judge_label == "A":
                a_count += 1
            elif judge_label == "B":
                b_count += 1
            else:
                # INVALID 不算 A，所以会自然降低最终准确率。
                invalid_judge_count += 1

            is_correct = judge_label == "A"

            result = entry.copy()
            source_line_id = result.pop("_source_line_id", None)

            result.update(prediction)
            result.update(judgment)

            result["is_correct"] = is_correct
            result["source_line_id"] = source_line_id
            result["base_model_path"] = BASE_MODEL_PATH
            result["lora_model_path"] = LORA_MODEL_PATH
            result["classification_used_lora"] = True
            result["judge_used_lora"] = False

            outfile.write(json.dumps(result, ensure_ascii=False) + "\n")

            if i < PRINT_FIRST_N:
                print("-" * 80)
                print(f"Sample: {i}")
                print(f"Source line: {source_line_id}")
                print(f"Image: {entry.get('image', '')}")
                print(f"Question: {entry.get('text', '')}")
                print(f"Ground truth: {entry.get('ground_truth', '')}")
                print(
                    "LoRA classification raw output: "
                    f"{prediction['classification_raw_output']}"
                )
                print(
                    "Predicted category: "
                    f"{prediction['predicted_category']}"
                )
                print(
                    "Base-model judge raw output: "
                    f"{judgment['judge_raw_output']}"
                )
                print(f"Judge label: {judge_label}")
                print(f"Correct: {is_correct}")

    # 严格按照用户要求：A 的数量 / 有效样本总数。
    accuracy = a_count / valid_sample_count if valid_sample_count else 0.0

    print("\n评测完成！")
    print(f"输出文件：{OUTPUT_FILE}")
    print(f"有效样本总数：{valid_sample_count}")
    print(f"A（一致）数量：{a_count}")
    print(f"B（不一致）数量：{b_count}")
    print(f"无效 Judge 输出数量：{invalid_judge_count}")
    print(
        f"准确率：{accuracy:.2%} "
        f"({a_count}/{valid_sample_count})"
    )


if __name__ == "__main__":
    from benchmark_cli import configure

    configure(globals(), {'INPUT_FILE': 'input', 'OUTPUT_FILE': 'output', 'BASE_MODEL_PATH': 'base-model', 'LORA_MODEL_PATH': 'adapter'})
    main()
