#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Score GeoChat scene-classification samples on five quality dimensions."""

import argparse
import base64
import concurrent.futures as futures
import hashlib
import json
import mimetypes
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm


DEFAULT_BASE_URL = os.environ.get("INFERAI_BASE_URL", "https://api.inferaiapi.com/v1")
DEFAULT_MODEL = os.environ.get("INFERAI_MODEL", "gpt-5.6-sol")

_thread_local = threading.local()


def get_session(pool_size: int) -> requests.Session:
    """Each worker thread keeps one persistent HTTP session."""
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=pool_size,
            pool_maxsize=pool_size,
            max_retries=0,
            pool_block=False,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _thread_local.session = session
    return session


def clamp_score(value: Any) -> float:
    try:
        x = float(value)
    except Exception:
        raise ValueError(f"评分不是数字: {value!r}")
    return round(max(0.0, min(10.0, x)), 4)


def get_prompt_answer(item: Dict[str, Any]) -> Tuple[str, str]:
    human_text = ""
    gpt_text = ""

    for turn in item.get("conversations", []):
        role = str(turn.get("from", turn.get("role", ""))).lower()
        value = str(turn.get("value", turn.get("content", "")) or "")

        if role in {"human", "user"}:
            human_text = value
        elif role in {"gpt", "assistant"}:
            gpt_text = value.strip()

    return human_text, gpt_text


def get_image_path(item: Dict[str, Any]) -> str:
    images = item.get("images", item.get("image"))
    if isinstance(images, list):
        return str(images[0]) if images else ""
    return str(images or "")


def pool_fingerprint(data) -> str:
    fingerprint = hashlib.sha256()
    for item in data:
        fingerprint.update(get_image_path(item).encode("utf-8"))
        fingerprint.update(b"\n")
    return fingerprint.hexdigest()


def load_sample_indices(path: Path, data) -> set[int]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    indices = manifest.get("indices")
    if not isinstance(indices, list) or not indices or any(
        type(index) is not int or not 0 <= index < len(data) for index in indices
    ):
        raise ValueError(f"Invalid source indices in {path}")
    if len(indices) != len(set(indices)):
        raise ValueError(f"Duplicate source indices in {path}")
    if manifest.get("source_size") != len(data) or manifest.get("source_fingerprint") != pool_fingerprint(data):
        raise ValueError(f"Sample manifest does not match the input dataset: {path}")
    return set(indices)


def image_to_data_url(image_path: str) -> str:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"图像不存在: {image_path}")

    mime_type, _ = mimetypes.guess_type(str(path))
    if not mime_type:
        mime_type = "image/jpeg"

    with path.open("rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")

    return f"data:{mime_type};base64,{encoded}"


def build_judge_prompt(human_prompt: str, reference_answer: str) -> str:
    """
    Short prompt: preserve the same five quality dimensions needed by the
    downstream filter, but remove verbose explanations and free-form reason.
    """
    clean_prompt = human_prompt.replace("<image>", "").strip()

    return (
        "Judge this remote-sensing classification training sample from the ACTUAL image. "
        "Do not use the filename/path as evidence. Score 0-10:\n"
        "i=image visual quality; "
        "t=instruction/text quality; "
        "a=image-text-label alignment; "
        "ans=visual correctness of the reference answer (most important); "
        "c=training usefulness/ambiguity.\n"
        f"Instruction:\n{clean_prompt}\n"
        f"Reference answer: {reference_answer}\n"
        'Return ONLY compact JSON exactly like: {"i":9,"t":10,"a":9,"ans":10,"c":8}'
    )


def extract_response_text(data: Dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]

    pieces = []
    for output_item in data.get("output", []) or []:
        if not isinstance(output_item, dict):
            continue
        for content in output_item.get("content", []) or []:
            if not isinstance(content, dict):
                continue
            if content.get("type") in {"output_text", "text"}:
                text = content.get("text")
                if isinstance(text, str):
                    pieces.append(text)

    if pieces:
        return "\n".join(pieces)

    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, str):
            return content

    raise ValueError(f"无法从 API 返回中提取文本。返回字段: {list(data.keys())}")


def parse_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"模型没有返回可解析 JSON: {text[:500]}")

    obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise ValueError("模型返回 JSON 顶层不是对象")
    return obj


def normalize_judge_result(raw: Dict[str, Any]) -> Dict[str, Any]:
    # Accept compact keys and old verbose keys, so the parser is robust.
    image_score = clamp_score(raw.get("i", raw.get("image_score")))
    text_score = clamp_score(raw.get("t", raw.get("text_score")))
    alignment_score = clamp_score(raw.get("a", raw.get("alignment_score")))
    answer_score = clamp_score(raw.get("ans", raw.get("answer_score")))
    compositional_score = clamp_score(raw.get("c", raw.get("compositional_score")))

    # For this training-data task safety is not used for ranking; keep it local.
    safety_score = 10.0

    total_score = round(
        image_score * 0.10
        + text_score * 0.05
        + alignment_score * 0.30
        + answer_score * 0.45
        + compositional_score * 0.10,
        4,
    )

    passes_threshold = (
        image_score >= 7.0
        and text_score >= 7.0
        and (image_score + text_score) / 2 >= 7.5
        and alignment_score >= 7.5
        and answer_score >= 8.0
        and compositional_score >= 5.0
    )

    return {
        "task_label": "scene_classification",
        "quality_complete": True,
        "judge_parse_ok": True,
        "image_quality": {
            "overall_score": image_score,
            "image_visible_to_judge": True,
        },
        "text_quality": {
            "overall_score": text_score,
        },
        "image_text_alignment": {
            "overall_score": alignment_score,
        },
        "answer_quality": {
            "overall_score": answer_score,
        },
        "compositional_value": {
            "overall_score": compositional_score,
        },
        "safety": {
            "overall_score": safety_score,
        },
        "overall": {
            "total_score": total_score,
            "passes_threshold": passes_threshold,
            "recommended_action": "keep" if passes_threshold else "review",
            "risk_level": "low",
        },
    }


def call_responses_api(
    base_url: str,
    api_key: str,
    model: str,
    image_data_url: str,
    judge_prompt: str,
    timeout: int,
    max_retries: int,
    image_detail: str,
    max_output_tokens: int,
    pool_size: int,
    reasoning_effort: str,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/responses"

    payload: Dict[str, Any] = {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": judge_prompt},
                    {
                        "type": "input_image",
                        "image_url": image_data_url,
                        "detail": image_detail,
                    },
                ],
            }
        ],
        "max_output_tokens": max_output_tokens,
    }

    # Optional: some Responses-compatible relays/models support this.
    # Disabled by default. If your relay returns HTTP 400, omit this flag.
    if reasoning_effort != "off":
        payload["reasoning"] = {"effort": reasoning_effort}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Connection": "keep-alive",
    }

    session = get_session(pool_size)
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            response = session.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            )

            if response.status_code >= 400:
                body = response.text[:1000]
                raise RuntimeError(f"HTTP {response.status_code}: {body}")

            return response.json()

        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            time.sleep(min(2 ** attempt * 2, 20))

    raise RuntimeError(f"API 调用失败: {last_error}")


def score_one(
    index: int,
    item: Dict[str, Any],
    args: argparse.Namespace,
    api_key: str,
) -> Tuple[int, Dict[str, Any]]:
    human_prompt, reference_answer = get_prompt_answer(item)
    image_path = get_image_path(item)

    if not human_prompt:
        raise ValueError("缺少 human/user prompt")
    if not reference_answer:
        raise ValueError("缺少 gpt/assistant reference answer")
    if not image_path:
        raise ValueError("缺少 images/image 路径")

    image_data_url = image_to_data_url(image_path)
    judge_prompt = build_judge_prompt(human_prompt, reference_answer)

    raw_response = call_responses_api(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        image_data_url=image_data_url,
        judge_prompt=judge_prompt,
        timeout=args.timeout,
        max_retries=args.max_retries,
        image_detail=args.image_detail,
        max_output_tokens=args.max_output_tokens,
        pool_size=max(8, args.workers * 2),
        reasoning_effort=args.reasoning_effort,
    )

    response_text = extract_response_text(raw_response)
    raw_scores = parse_json_object(response_text)
    evaluation = normalize_judge_result(raw_scores)

    scored_item = dict(item)
    scored_item["_source_index"] = index
    scored_item["remote_sensing_quality_evaluation"] = evaluation
    scored_item["quality_score"] = evaluation["overall"]["total_score"]

    return index, scored_item


def load_completed_indices(output_path: Path) -> set[int]:
    completed = set()

    if not output_path.exists():
        return completed

    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                idx = obj.get("_source_index")
                if isinstance(idx, int):
                    completed.add(idx)
            except Exception:
                continue

    return completed


def iter_bounded_results(
    executor: futures.ThreadPoolExecutor,
    pending: list[Tuple[int, Dict[str, Any]]],
    args: argparse.Namespace,
    api_key: str,
    max_inflight: int,
) -> Iterable[Tuple[int, Dict[str, Any], Any]]:
    """
    Keep only max_inflight tasks submitted at once.
    Yields (index, original_item, future).
    """
    iterator = iter(pending)
    inflight: Dict[futures.Future, Tuple[int, Dict[str, Any]]] = {}

    def submit_one(pair: Tuple[int, Dict[str, Any]]) -> None:
        idx, item = pair
        fut = executor.submit(score_one, idx, item, args, api_key)
        inflight[fut] = (idx, item)

    for _ in range(min(max_inflight, len(pending))):
        try:
            submit_one(next(iterator))
        except StopIteration:
            break

    while inflight:
        done, _ = futures.wait(
            inflight,
            return_when=futures.FIRST_COMPLETED,
        )

        for fut in done:
            idx, item = inflight.pop(fut)
            yield idx, item, fut

            try:
                submit_one(next(iterator))
            except StopIteration:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--input",
        default="runs/candidate_pool.json",
    )
    parser.add_argument(
        "--output",
        default="runs/scores.jsonl",
    )
    parser.add_argument(
        "--errors",
        default="runs/scoring_errors.jsonl",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sample-file", type=Path, help="Score only the fixed indices in this manifest")

    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)

    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=3)

    parser.add_argument(
        "--image-detail",
        choices=["low", "high", "auto"],
        default="auto",
        help="Input image detail sent to the evaluator.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=300,
        help="Maximum number of output tokens per request.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["off", "low", "medium", "high"],
        default="off",
        help="如果 relay 支持 Responses reasoning，可尝试 low；HTTP 400 时改回 off。",
    )
    parser.add_argument(
        "--max-inflight",
        type=int,
        default=0,
        help="同时提交的 future 数；0 时自动使用 workers*4。",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=20,
        help="每成功/失败多少条 flush 一次文件。",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="从头重新跑并覆盖已有输出。",
    )

    args = parser.parse_args()

    api_key = os.environ.get("INFERAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "没有检测到 INFERAI_API_KEY。请先 export INFERAI_API_KEY='你的key'"
        )

    input_path = Path(args.input)
    output_path = Path(args.output)
    errors_path = Path(args.errors)

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("输入 JSON 顶层必须是 list")

    selected = load_sample_indices(args.sample_file, data) if args.sample_file else None
    if args.no_resume:
        if output_path.exists():
            output_path.unlink()
        if errors_path.exists():
            errors_path.unlink()
        completed = set()
    else:
        completed = load_completed_indices(output_path)
        if selected is not None and not completed <= selected:
            raise ValueError("Existing output includes indices outside the sample. Choose a separate output file.")

    pending = [(idx, item) for idx, item in enumerate(data)
               if idx not in completed and (selected is None or idx in selected)]

    if args.limit > 0:
        pending = pending[: args.limit]

    max_inflight = args.max_inflight or max(args.workers * 4, args.workers)

    print(f"输入样本总数: {len(data)}")
    print(f"已完成样本数: {len(completed)}")
    print(f"本次待处理: {len(pending)}")
    print(f"模型: {args.model}")
    print(f"Base URL: {args.base_url}")
    print(f"并发数: {args.workers}")
    print(f"Image detail: {args.image_detail}")
    print(f"Max output tokens: {args.max_output_tokens}")
    print(f"Reasoning effort: {args.reasoning_effort}")
    print(f"Max inflight: {max_inflight}")
    print(f"输出: {output_path}")

    if not pending:
        print("没有待处理样本。")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    errors_path.parent.mkdir(parents=True, exist_ok=True)

    success = 0
    failed = 0
    since_flush = 0

    with output_path.open("a", encoding="utf-8", buffering=1024 * 1024) as out_f, \
         errors_path.open("a", encoding="utf-8", buffering=1024 * 1024) as err_f, \
         futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:

        with tqdm(total=len(pending), desc="Scoring", unit="sample") as pbar:
            for idx, item, fut in iter_bounded_results(
                executor=executor,
                pending=pending,
                args=args,
                api_key=api_key,
                max_inflight=max_inflight,
            ):
                try:
                    _, scored_item = fut.result()
                    out_f.write(json.dumps(scored_item, ensure_ascii=False) + "\n")
                    success += 1

                except Exception as exc:
                    err_f.write(
                        json.dumps(
                            {
                                "_source_index": idx,
                                "image": get_image_path(item),
                                "error": str(exc),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    failed += 1

                since_flush += 1
                if since_flush >= args.flush_every:
                    out_f.flush()
                    err_f.flush()
                    since_flush = 0

                pbar.update(1)

        out_f.flush()
        err_f.flush()

    print()
    print(f"本次成功: {success}")
    print(f"本次失败: {failed}")
    print(f"评分输出: {output_path}")
    print(f"错误日志: {errors_path}")


if __name__ == "__main__":
    main()
