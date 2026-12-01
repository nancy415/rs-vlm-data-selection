import os
import json
import re

from PIL import Image
from transformers import AutoProcessor, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from tqdm import tqdm


# =========================
# 配置区域
# =========================

INPUT_FILE = None
OUTPUT_FILE = None

# LoRA 训练时使用的原始基础模型
BASE_MODEL_PATH = None

# 生成 merged_4 时使用的 LoRA checkpoint
# 必须将 checkpoint-XXX 改成实际编号
LORA_MODEL_PATH = None

MAX_MODEL_LEN = 8192

# 分类任务只需要输出类别名称
MAX_TOKENS = 64

# 关闭思考过程，避免输出大段分析
ENABLE_THINKING = False

# 必须不小于 adapter_config.json 中的 r
MAX_LORA_RANK = 64


# =========================
# 文本处理
# =========================

def clean_text(text):
    text = str(text).strip()

    # 移除可能残留的思考内容
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    text = text.lower().strip()

    # 删除常见的回答前缀
    text = re.sub(
        r"^(final\s+answer|answer|category|class)\s*[:：]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # 统一标点和空格
    text = re.sub(r"[^\w\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def parse_response(raw_content, enable_thinking=False):
    raw_content = raw_content or ""

    if not enable_thinking:
        return raw_content.strip(), True

    if "</think>" in raw_content:
        answer = raw_content.split("</think>", 1)[-1].strip()
        return answer, True

    return raw_content.strip(), False


def check_correctness(ground_truth, model_response):
    """
    分类任务采用清洗后的严格比较。
    """
    answer = clean_text(ground_truth)
    response = clean_text(model_response)

    if not answer or not response:
        return False

    return answer == response


# =========================
# 图片处理
# =========================

def resolve_image_path(image_path):
    """
    将软链接路径解析为实际路径。
    """
    return os.path.realpath(
        os.path.abspath(image_path)
    )


def load_image(image_path):
    with Image.open(image_path) as image:
        return image.convert("RGB")


# =========================
# 构造 vLLM 输入
# =========================

def build_vllm_input(entry, processor, tokenizer):
    image_path = resolve_image_path(entry["image"])
    image = load_image(image_path)

    question = entry.get("text", "").strip()

    if not question:
        question = (
            "Classify the scene category of this remote sensing image."
        )

    # 强化输出格式限制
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

    if processor is not None:
        prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=ENABLE_THINKING,
        )
    else:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=ENABLE_THINKING,
        )

    return {
        "prompt": prompt,
        "multi_modal_data": {
            "image": image,
        },
    }


# =========================
# 主程序
# =========================

def main():
    # ---------- 路径检查 ----------

    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(
            f"UC 评测数据不存在：{INPUT_FILE}"
        )

    if not os.path.isdir(BASE_MODEL_PATH):
        raise FileNotFoundError(
            f"基础模型不存在：{BASE_MODEL_PATH}"
        )

    if not os.path.isdir(LORA_MODEL_PATH):
        raise FileNotFoundError(
            f"LoRA checkpoint 不存在：{LORA_MODEL_PATH}\n"
            "请将 checkpoint-XXX 修改为实际 checkpoint 编号。"
        )

    # ---------- 加载 processor / tokenizer ----------

    print("正在加载基础模型的 processor / tokenizer...")

    try:
        processor = AutoProcessor.from_pretrained(
            BASE_MODEL_PATH,
            trust_remote_code=True,
        )

        tokenizer = processor.tokenizer
        print("AutoProcessor 加载成功")

    except Exception as e:
        print(
            f"AutoProcessor 加载失败，"
            f"改用 AutoTokenizer：{e}"
        )

        processor = None

        tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL_PATH,
            use_fast=True,
            trust_remote_code=True,
        )

    # ---------- 生成参数 ----------

    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=MAX_TOKENS,
    )

    # ---------- 加载基础模型并开启 LoRA ----------

    print("正在加载 vLLM 基础模型并开启 LoRA...")

    llm = LLM(
        model=BASE_MODEL_PATH,
        max_model_len=MAX_MODEL_LEN,
        tensor_parallel_size=1,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=0.9,
        enforce_eager=True,
        disable_log_stats=True,

        # 动态 LoRA 必须开启
        enable_lora=True,
        max_loras=1,
        max_lora_rank=MAX_LORA_RANK,
    )

    # ---------- 创建 LoRA 请求 ----------

    lora_request = LoRARequest(
        "aid_lora_4",       # LoRA 名称
        1,                  # LoRA ID
        LORA_MODEL_PATH,    # LoRA checkpoint 路径
    )

    print(f"基础模型：{BASE_MODEL_PATH}")
    print(f"LoRA checkpoint：{LORA_MODEL_PATH}")
    print(f"UC 评测数据：{INPUT_FILE}")
    print(f"Thinking 模式：{ENABLE_THINKING}")

    # ---------- 读取 UC 数据 ----------

    entries = []
    test_prompts = []

    missing_image_count = 0
    invalid_entry_count = 0

    print("正在读取 UC 数据集...")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line_id, line in enumerate(
            tqdm(f, desc="Loading UC data"),
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                entry = json.loads(line)

            except Exception as e:
                print(
                    f"[跳过] 第 {line_id} 行 "
                    f"JSON 解析失败：{e}"
                )
                invalid_entry_count += 1
                continue

            if "image" not in entry:
                print(
                    f"[跳过] 第 {line_id} 行缺少 image 字段"
                )
                invalid_entry_count += 1
                continue

            original_path = entry["image"]
            image_path = resolve_image_path(original_path)

            if not os.path.isfile(image_path):
                print(
                    "[跳过] 图片不存在："
                    f"原路径={original_path}，"
                    f"实际路径={image_path}"
                )
                missing_image_count += 1
                continue

            try:
                vllm_input = build_vllm_input(
                    entry,
                    processor,
                    tokenizer,
                )

            except Exception as e:
                print(
                    f"[跳过] 第 {line_id} 条样本"
                    f"构造输入失败：{e}"
                )
                invalid_entry_count += 1
                continue

            entries.append(entry)
            test_prompts.append(vllm_input)

    if not test_prompts:
        raise RuntimeError(
            "没有成功读取到任何有效 UC 样本，"
            "请检查输入文件和图片路径。"
        )

    print(f"成功读取样本数量：{len(test_prompts)}")
    print(f"图片缺失数量：{missing_image_count}")
    print(f"无效样本数量：{invalid_entry_count}")
    print("开始使用基础模型 + LoRA 推理...")

    # ---------- 动态 LoRA 推理 ----------

    outputs = llm.generate(
        test_prompts,
        sampling_params,
        lora_request=lora_request,
    )

    # ---------- 保存结果 ----------

    correct_entries = 0
    total_entries = len(entries)

    print("推理完成，开始保存结果...")

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as outfile:

        for i, (entry, output) in enumerate(
            tqdm(
                zip(entries, outputs),
                total=total_entries,
                desc="Saving results",
            )
        ):
            raw_text = output.outputs[0].text.strip()

            parsed_answer, is_complete = parse_response(
                raw_text,
                enable_thinking=ENABLE_THINKING,
            )

            ground_truth = entry.get(
                "ground_truth",
                "",
            )

            if ENABLE_THINKING and not is_complete:
                is_correct = False
            else:
                is_correct = check_correctness(
                    ground_truth,
                    parsed_answer,
                )

            if is_correct:
                correct_entries += 1

            result = entry.copy()

            result["model_raw_output"] = raw_text
            result["model_answer"] = parsed_answer
            result["is_correct"] = is_correct
            result["is_truncated"] = not is_complete

            result["base_model_path"] = BASE_MODEL_PATH
            result["lora_model_path"] = LORA_MODEL_PATH

            outfile.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                )
                + "\n"
            )

            if i < 10:
                print("-" * 80)
                print(f"Sample: {i}")
                print(f"Image: {entry.get('image', '')}")
                print(f"Question: {entry.get('text', '')}")
                print(f"Ground truth: {ground_truth}")
                print(f"Model raw output: {raw_text}")
                print(f"Model answer: {parsed_answer}")
                print(f"Correct: {is_correct}")

    accuracy = (
        correct_entries / total_entries
        if total_entries > 0
        else 0
    )

    print("\n评测完成！")
    print(f"输出文件：{OUTPUT_FILE}")
    print(
        f"正确率：{accuracy:.2%} "
        f"({correct_entries}/{total_entries})"
    )


if __name__ == "__main__":
    from benchmark_cli import configure

    configure(globals(), {'INPUT_FILE': 'input', 'OUTPUT_FILE': 'output', 'BASE_MODEL_PATH': 'base-model', 'LORA_MODEL_PATH': 'adapter'})
    main()
