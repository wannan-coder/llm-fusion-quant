"""
LongBench 任务级评测核心模块。

相对 PPL 评测的优势
-------------------
PPL 是间接的 token-level 不确定性指标，无法回答"模型在真实任务上还能不能正常工作"。
LongBench 让模型根据长上下文回答问题，评估生成答案的 F1 / accuracy。
**这是论文最强的质量证据**。

支持的任务（subset of LongBench v1，QA + 长摘要类型）
----------------------------------------------------
- `qasper`           : 学术论文 QA，avg ~3.6k token，F1 metric
- `multifieldqa_en`  : 多领域 QA，avg ~4.5k token，F1 metric
- `narrativeqa`      : 长故事 QA，avg ~18k token，F1 metric（仅 Qwen2 ctx ≥ 32k 推荐）

其他任务（GovReport / HotpotQA 等）可通过 add_task 扩展。

接入 KV 量化
-----------
通过 `cache_factory` 参数，与 eval/autoregressive_ppl.py 同协议。
- DynamicCache (FP16 KV)
- KIVIStyleQuantizedKVCache (Fused INT2 v2)
- AdaptiveKIVIStyleQuantizedKVCache (Fused Adaptive v2)
- HQQ QuantizedCache（可选）

用法
----
通过 `evaluate_longbench(model, tokenizer, cache_factory, task_name, ...)` 调用。
返回 {f1: float, em: float, n: int, examples: [...]} 等。
"""

from __future__ import annotations

import logging
import re
import string
import time
from collections import Counter
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LongBench 各任务的 prompt 模板（与官方 config.json 对齐，简化版本）
# ---------------------------------------------------------------------------

PROMPT_TEMPLATES = {
    "qasper":
        "You are given a scientific article and a question. Answer the question as concisely as you can, "
        "using a single phrase or sentence if possible. If the question cannot be answered based on the "
        "information in the article, write \"unanswerable\". If the question is a yes/no question, "
        "answer \"yes\", \"no\", or \"unanswerable\".\n\n"
        "Article: {context}\n\n"
        "Question: {input}\n\n"
        "Answer:",
    "multifieldqa_en":
        "Read the following text and answer briefly.\n\n"
        "{context}\n\n"
        "Now, answer the following question based on the above text, only give me the answer and do not "
        "output any other words.\n\n"
        "Question: {input}\n"
        "Answer:",
    "narrativeqa":
        "You are given a story, which can be either a novel or a movie script, and a question. Answer the "
        "question as concisely as you can, using a single phrase if possible. Do not provide any explanation.\n\n"
        "Story: {context}\n\n"
        "Now, answer the question based on the story as concisely as you can, using a single phrase if "
        "possible. Do not provide any explanation.\n\n"
        "Question: {input}\n\n"
        "Answer:",
}

MAX_GEN_LEN = {
    "qasper":          128,
    "multifieldqa_en": 64,
    "narrativeqa":     128,
}


# ---------------------------------------------------------------------------
# F1 metric（LongBench 官方算法的简化版，仅英文）
# ---------------------------------------------------------------------------

def _normalize_answer(s: str) -> str:
    """Lower text, remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def _f1_score(prediction: str, ground_truth: str) -> float:
    """Token-level F1（LongBench 官方算法，移植）。"""
    prediction_tokens = _normalize_answer(prediction).split()
    ground_truth_tokens = _normalize_answer(ground_truth).split()
    if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
        return 1.0 if prediction_tokens == ground_truth_tokens else 0.0
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    p = 1.0 * num_same / len(prediction_tokens)
    r = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * p * r) / (p + r)


def _em_score(prediction: str, ground_truth: str) -> float:
    """Exact match。"""
    return 1.0 if _normalize_answer(prediction) == _normalize_answer(ground_truth) else 0.0


def _best_score(prediction: str, ground_truths: list, scorer) -> float:
    """对多个 ground truth 取最高分。"""
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    return max(scorer(prediction, gt) for gt in ground_truths)


# ---------------------------------------------------------------------------
# 数据集加载
# ---------------------------------------------------------------------------

_LONGBENCH_DATA_DIR = None


def _ensure_longbench_data():
    """下载并解压 LongBench data.zip。返回解压后的 data/ 路径。

    datasets >= 3.x 不再支持 script-based dataset，所以绕开 datasets.load_dataset，
    直接从 HuggingFace Hub 下载 data.zip 并解压到本地缓存。
    """
    global _LONGBENCH_DATA_DIR
    if _LONGBENCH_DATA_DIR is not None:
        return _LONGBENCH_DATA_DIR
    import os
    import zipfile
    from huggingface_hub import hf_hub_download

    cache_root = os.environ.get(
        "HF_DATASETS_CACHE",
        "/home/wangqizhu/research/adaptive_kv_quant/datasets_cache",
    )
    extract_dir = os.path.join(cache_root, "longbench_extracted")
    if not os.path.exists(os.path.join(extract_dir, "data")):
        logger.info("  下载 LongBench data.zip ...")
        zip_path = hf_hub_download(
            "THUDM/LongBench", "data.zip",
            repo_type="dataset",
            cache_dir=os.path.join(cache_root, "longbench_zip"),
        )
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_dir)
        logger.info(f"  已解压到 {extract_dir}")
    _LONGBENCH_DATA_DIR = os.path.join(extract_dir, "data")
    return _LONGBENCH_DATA_DIR


def load_longbench_task(task_name: str, n_samples: int = 20):
    """
    从本地 LongBench 数据加载子集（首次调用会自动从 HF 下载并解压 data.zip）。

    返回 list of dict，每个 dict 含 "context", "input", "answers"。
    """
    import json
    import os

    data_dir = _ensure_longbench_data()
    jsonl_path = os.path.join(data_dir, f"{task_name}.jsonl")
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"LongBench task {task_name} not found at {jsonl_path}")

    logger.info(f"  加载 LongBench/{task_name} 从 {jsonl_path}")
    samples = []
    with open(jsonl_path) as f:
        for i, line in enumerate(f):
            if i >= n_samples:
                break
            e = json.loads(line)
            samples.append({
                "context": e["context"],
                "input":   e["input"],
                "answers": e["answers"],
                "length":  e.get("length", -1),
            })
    logger.info(f"  共 {len(samples)} 个样本")
    return samples


# ---------------------------------------------------------------------------
# 单 example 推理
# ---------------------------------------------------------------------------

def _truncate_context(context: str, tokenizer, max_input_tokens: int) -> str:
    """如果 context token 数超 max_input_tokens，从中间截断，保留首尾。"""
    ids = tokenizer.encode(context, add_special_tokens=False)
    if len(ids) <= max_input_tokens:
        return context
    half = max_input_tokens // 2
    truncated = ids[:half] + ids[-half:]
    return tokenizer.decode(truncated, skip_special_tokens=True)


def evaluate_longbench(
    model,
    tokenizer,
    cache_factory: Callable,
    task_name: str,
    n_samples: int = 20,
    max_input_tokens: int = 6000,
    max_gen_tokens: Optional[int] = None,
    device=None,
    label: str = "longbench",
    log_interval: int = 5,
) -> dict:
    """
    在 LongBench 子集上评估模型 + KV 量化配置。

    参数
    ----
    model            : transformers PreTrainedModel
    tokenizer        : 对应 tokenizer
    cache_factory    : callable() -> Cache 实例（每个 example 创建一个新 cache）
    task_name        : "qasper" / "multifieldqa_en" / "narrativeqa"
    n_samples        : 要评测的样本数
    max_input_tokens : prompt 最大 token 数（context 太长时按此截断）
    max_gen_tokens   : 生成长度上限（None 时按 task 默认）
    device           : torch device（None 时自动取 model device）
    label            : 日志标签

    返回
    ----
    dict {
      "task":            str,
      "n_samples":       int,
      "f1":              float (mean across samples),
      "em":              float (mean),
      "elapsed_sec":     float,
      "examples":        list[dict] (per-sample prediction + scores),
    }
    """
    if task_name not in PROMPT_TEMPLATES:
        raise ValueError(f"Unsupported task: {task_name}")
    if device is None:
        device = next(model.parameters()).device
    if max_gen_tokens is None:
        max_gen_tokens = MAX_GEN_LEN[task_name]

    samples = load_longbench_task(task_name, n_samples=n_samples)
    template = PROMPT_TEMPLATES[task_name]

    f1_scores = []
    em_scores = []
    examples = []
    t0 = time.perf_counter()

    for idx, s in enumerate(samples):
        context = _truncate_context(s["context"], tokenizer, max_input_tokens)
        prompt = template.format(context=context, input=s["input"])
        input_ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True).to(device)

        if input_ids.shape[1] > max_input_tokens + 200:  # 如果 prompt 模板加 question 后超限
            # 进一步截断 context
            tighten = max_input_tokens - (input_ids.shape[1] - max_input_tokens)
            context = _truncate_context(s["context"], tokenizer, max(tighten, 500))
            prompt = template.format(context=context, input=s["input"])
            input_ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True).to(device)

        cache = cache_factory()
        try:
            with torch.no_grad():
                out_ids = model.generate(
                    input_ids,
                    past_key_values=cache,
                    max_new_tokens=max_gen_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=getattr(model.config, "eos_token_id", 0),
                )
            pred_ids = out_ids[0, input_ids.shape[1]:].tolist()
            prediction = tokenizer.decode(pred_ids, skip_special_tokens=True).strip()
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.warning(f"  [{label}] sample {idx} OOM, skipping")
                torch.cuda.empty_cache()
                continue
            raise
        finally:
            del cache

        f1 = _best_score(prediction, s["answers"], _f1_score)
        em = _best_score(prediction, s["answers"], _em_score)
        f1_scores.append(f1)
        em_scores.append(em)
        examples.append({
            "idx": idx,
            "input_token_count": input_ids.shape[1],
            "context_length": s.get("length", -1),
            "question": s["input"][:200],
            "gold_answers": s["answers"],
            "prediction": prediction[:300],
            "f1": round(f1, 4),
            "em": round(em, 4),
        })

        if (idx + 1) % log_interval == 0 or idx == len(samples) - 1:
            elapsed = time.perf_counter() - t0
            eta = elapsed / (idx + 1) * (len(samples) - idx - 1)
            logger.info(
                f"  [{label}] {idx+1}/{len(samples)}  running_F1={sum(f1_scores)/len(f1_scores):.4f}  "
                f"elapsed={elapsed:.0f}s  eta={eta:.0f}s"
            )

    elapsed = time.perf_counter() - t0
    return {
        "task":          task_name,
        "n_samples":     len(f1_scores),
        "f1":            round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else 0.0,
        "em":            round(sum(em_scores) / len(em_scores), 4) if em_scores else 0.0,
        "elapsed_sec":   round(elapsed, 1),
        "examples":      examples,
    }
