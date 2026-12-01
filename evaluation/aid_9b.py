# 基础模型 + LoRA 动态加载评测
# LoRA checkpoint: checkpoint-750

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

# LoRA 训练时使用的基础模型
BASE_MODEL_PATH = None

# LoRA checkpoint
LORA_MODEL_PATH = None

MAX_MODEL_LEN = 8192

# 分类任务只需要输出类别名称
MAX_TOKENS = 32

# 关闭思考过程
ENABLE_THINKING = False

GPU_MEMORY_UTILIZATION = 0.9

# 0 表示评测全部样本
# 首次试跑时可改成 10
TEST_LIMIT = 0


# =========================
# 文本处理
# =========================

def clean_text(text):
    """
    对标准答案和模型答案进行统一清洗。
    """
    text = str(text or "").strip()

    # 删除完整的 <think>...</think> 内容
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # 如果仍存在 </think>，只保留其后的最终答案
    if "</think>" in text.lower():
        text = re.split(
            r"</think>",
            text,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[-1]

    text = text.lower().strip()

    # 删除常见答案前缀
    text = re.sub(
        r"^(final\s+answer|answer|category|class|prediction)"
        r"\s*[:：]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # 统一横杠、下划线、标点和空格
    text = text.replace("-", " ")
    text = text.replace("_", " ")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def parse_response(raw_content):
    """
    从模型原始输出中提取最终答案。
    """
    raw_content = str(raw_content or "").strip()

    if "</think>" in raw_content.lower():
        raw_content = re.split(
            r"</think>",
            raw_content,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[-1].strip()

    return raw_content


def check_correctness(ground_truth, model_response):
    """
    严格分类准确率：
    清洗后的预测类别必须和标准类别完全一致。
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
    转换为绝对路径并解析软链接。
    """
    return os.path.realpath(
        os.path.abspath(image_path)
    )


def load_image(image_path):
    """
    加载图片并转为 RGB。
    """
    with Image.open(image_path) as image:
        return image.convert("RGB")


# =========================
# 构造 vLLM 输入
# =========================

def build_vllm_input(entry, processor, tokenizer):
    image_path = resolve_image_path(entry["image"])
    image = load_image(image_path)

    question = str(entry.get("text", "")).strip()

    if not question:
        question = (
            "Classify the scene category of this remote sensing image."
        )

    # 强制模型只输出一个类别名称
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

    template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": ENABLE_THINKING,
    }

    if processor is not None:
        prompt = processor.apply_chat_template(
            messages,
            **template_kwargs,
        )
    else:
        prompt = tokenizer.apply_chat_template(
            messages,
            **template_kwargs,
        )

    return {
        "prompt": prompt,
        "multi_modal_data": {
            "image": image,
        },
    }


# =========================
# 读取 LoRA 配置
# =========================

def read_lora_config(lora_path):
    """
    从 adapter_config.json 中读取：
    1. LoRA rank
    2. LoRA 对应的基础模型路径
    """
    config_path = os.path.join(
        lora_path,
        "adapter_config.json",
    )

    if not os.path.isfile(config_path):
        print(
            f"[警告] 未找到 adapter_config.json：{config_path}"
        )
        return 64, ""

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    rank = int(config.get("r", 64))

    adapter_base_model = str(
        config.get("base_model_name_or_path", "")
    )

    return rank, adapter_base_model


# =========================
# 主程序
# =========================

def main():
    # ---------- 路径检查 ----------

    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(
            f"评测数据不存在：{INPUT_FILE}"
        )

    if not os.path.isdir(BASE_MODEL_PATH):
        raise FileNotFoundError(
            f"基础模型不存在：{BASE_MODEL_PATH}"
        )

    if not os.path.isdir(LORA_MODEL_PATH):
        raise FileNotFoundError(
            f"LoRA checkpoint 不存在：{LORA_MODEL_PATH}"
        )

    # ---------- 读取 LoRA 配置 ----------

    lora_rank, adapter_base_model = read_lora_config(
        LORA_MODEL_PATH
    )

    print(f"基础模型路径：{BASE_MODEL_PATH}")
    print(f"LoRA checkpoint：{LORA_MODEL_PATH}")
    print(f"LoRA rank：{lora_rank}")

    if adapter_base_model:
        print(
            "adapter_config 中记录的基础模型："
            f"{adapter_base_model}"
        )

    # ---------- 加载 processor / tokenizer ----------

    print("正在加载基础模型的 processor / tokenizer...")

    try:
        processor = AutoProcessor.from_pretrained(
            BASE_MODEL_PATH,
            trust_remote_code=True,
        )

        tokenizer = getattr(
            processor,
            "tokenizer",
            None,
        )

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(
                BASE_MODEL_PATH,
                use_fast=True,
                trust_remote_code=True,
            )

        print("AutoProcessor 加载成功")

    except Exception as error:
        print(
            "AutoProcessor 加载失败，"
            f"改用 AutoTokenizer：{error}"
        )

        processor = None

        tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL_PATH,
            use_fast=True,
            trust_remote_code=True,
        )

    # ---------- 生成参数 ----------

    sampling_params = SamplingParams(
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        top_p=1.0,
    )

    # ---------- 加载基础模型并启用 LoRA ----------

    print("正在加载 vLLM base model + LoRA...")

    llm = LLM(
        model=BASE_MODEL_PATH,
        max_model_len=MAX_MODEL_LEN,
        tensor_parallel_size=1,
        trust_remote_code=True,

        # 动态加载 LoRA
        enable_lora=True,
        max_loras=1,
        max_lora_rank=max(64, lora_rank),

        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enforce_eager=True,
        disable_log_stats=True,
    )

    lora_request = LoRARequest(
        "aid_lora_4",
        1,
        LORA_MODEL_PATH,
    )

    # ---------- 读取评测数据 ----------

    datas = []
    test_prompts = []

    missing_image_count = 0
    invalid_sample_count = 0

    print(f"正在读取 AID 数据集：{INPUT_FILE}")

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line_id, line in enumerate(
            tqdm(file, desc="Loading AID data"),
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                data = json.loads(line)

            except Exception as error:
                print(
                    f"[跳过] 第 {line_id} 行 "
                    f"JSON 解析失败：{error}"
                )
                invalid_sample_count += 1
                continue

            if "image" not in data:
                print(
                    f"[跳过] 第 {line_id} 行缺少 image 字段"
                )
                invalid_sample_count += 1
                continue

            original_image_path = data["image"]

            image_path = resolve_image_path(
                original_image_path
            )

            if not os.path.isfile(image_path):
                print(
                    "[跳过] 图片不存在："
                    f"原路径={original_image_path}，"
                    f"实际路径={image_path}"
                )
                missing_image_count += 1
                continue

            try:
                vllm_input = build_vllm_input(
                    data,
                    processor,
                    tokenizer,
                )

            except Exception as error:
                print(
                    f"[跳过] 第 {line_id} 条样本"
                    f"构造输入失败：{error}"
                )
                invalid_sample_count += 1
                continue

            datas.append(data)
            test_prompts.append(vllm_input)

            if TEST_LIMIT > 0 and len(datas) >= TEST_LIMIT:
                break

    if not test_prompts:
        raise RuntimeError(
            "没有成功读取到任何有效样本，"
            "请检查输入文件和图片路径。"
        )

    print(f"成功读取样本数量：{len(test_prompts)}")
    print(f"图片缺失数量：{missing_image_count}")
    print(f"无效样本数量：{invalid_sample_count}")
    print("开始使用基础模型 + LoRA 推理...")

    # ---------- 动态 LoRA 推理 ----------

    outputs = llm.generate(
        test_prompts,
        sampling_params,
        lora_request=lora_request,
    )

    # ---------- 保存结果 ----------

    correct_num = 0
    stop_num = 0
    truncated_num = 0
    other_finish_num = 0

    total_num = len(datas)

    print("推理完成，开始保存结果...")

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as outfile:

        for idx, (data, output) in enumerate(
            tqdm(
                zip(datas, outputs),
                total=total_num,
                desc="Saving results",
            )
        ):
            generation = output.outputs[0]

            raw_response = generation.text.strip()

            parsed_response = parse_response(
                raw_response
            )

            finish_reason = getattr(
                generation,
                "finish_reason",
                None,
            )

            is_truncated = finish_reason == "length"

            if finish_reason == "stop":
                stop_num += 1
            elif finish_reason == "length":
                truncated_num += 1
            else:
                other_finish_num += 1

            ground_truth = data.get(
                "ground_truth",
                "",
            )

            # 达到 max_tokens 被截断的答案不判为正确
            if is_truncated:
                is_correct = False
            else:
                is_correct = check_correctness(
                    ground_truth,
                    parsed_response,
                )

            if is_correct:
                correct_num += 1

            result = data.copy()

            result["model_raw_output"] = raw_response
            result["model_answer"] = parsed_response
            result["is_correct"] = is_correct

            result["finish_reason"] = finish_reason
            result["is_truncated"] = is_truncated

            result["base_model_path"] = BASE_MODEL_PATH
            result["lora_model_path"] = LORA_MODEL_PATH
            result["model_type"] = "base_plus_lora"

            outfile.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                )
                + "\n"
            )

            if idx < 10:
                print("-" * 80)
                print(f"Sample: {idx}")
                print(f"Image: {data.get('image', '')}")
                print(f"GT: {ground_truth}")
                print(f"Pred: {parsed_response}")
                print(
                    f"Cleaned GT: "
                    f"{clean_text(ground_truth)}"
                )
                print(
                    f"Cleaned Pred: "
                    f"{clean_text(parsed_response)}"
                )
                print(f"Finish reason: {finish_reason}")
                print(f"Truncated: {is_truncated}")
                print(f"Correct: {is_correct}")

    accuracy = (
        correct_num / total_num
        if total_num > 0
        else 0
    )

    stop_ratio = (
        stop_num / total_num
        if total_num > 0
        else 0
    )

    print("\n评测完成！")
    print(f"输出文件：{OUTPUT_FILE}")

    print(
        f'正常停止数量：{stop_num}/{total_num} '
        f"({stop_ratio:.2%})"
    )

    print(f"截断样本数：{truncated_num}")
    print(f"其他结束原因数量：{other_finish_num}")

    print(
        f"准确率：{accuracy:.2%} "
        f"({correct_num}/{total_num})"
    )


if __name__ == "__main__":
    from benchmark_cli import configure

    configure(globals(), {'INPUT_FILE': 'input', 'OUTPUT_FILE': 'output', 'BASE_MODEL_PATH': 'base-model', 'LORA_MODEL_PATH': 'adapter'})
    main()
