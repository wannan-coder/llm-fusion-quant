"""
Needle-in-a-Haystack (NIAH) 评测核心模块。

为什么换 NIAH 替代 LongBench F1
------------------------------
LongBench F1 在 n=20 上噪声大（std ~0.05–0.10），3 模型 × 2 任务的结果不一致。
NIAH 用二元 accuracy 指标，**直接测试 KV cache 长距离检索能力** —— 这正是 KV 量化
最可能破坏的能力。Adaptive 用 INT4 救敏感层应该能更好保留长距离信息。

任务设计
--------
1. 在长 haystack 文本中插入"针"句：`"The magic number is 8472. Remember it well."`
2. 在文末问：`"What is the magic number?"`
3. 检查模型生成的答案是否包含目标字符串（如 "8472"）→ 二元 accuracy

3 种 needle（避免模型记忆）：
- 数字 needle：magic number 8472
- 密码 needle：secret password purple-elephant
- 代码 needle：hidden code XYZ-1234

扫描维度
--------
- ctx_length：context 总长度（1024 / 2048 / 4096 / 8192 ...）
- needle_depth：针在 haystack 中的位置，{10%, 25%, 50%, 75%, 90%}
- KV config：FP16 / Fused INT2 / Fused Adaptive（外部传入 cache_factory）
- needles：3 种 needle 各跑 1 次，accuracy = 命中数 / 3

接口
----
通过 `evaluate_niah(model, tokenizer, cache_factory, ...)` 调用。

输出 dict 形如：
{
  "config_label":    str,
  "ctx_lengths":     list[int],
  "needle_depths":   list[float],
  "needles":         list[dict],  // 用了哪些 needles
  "accuracy_grid":   {ctx: {depth: accuracy}},  // 二维 accuracy 网格
  "per_trial":       list[dict],  // 每次 generation 的明细
  "elapsed_sec":     float,
}
"""

from __future__ import annotations

import logging
import random
import time
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)


# 3 个标准 needle（论文复现 Greg Kamradt 风格）
NEEDLES = [
    {
        "needle":   " The magic number is 8472. Remember the magic number well.",
        "question": "What is the magic number mentioned in the text?",
        "answer":   "8472",
    },
    {
        "needle":   " The secret password for the lab is purple-elephant. Keep it safe.",
        "question": "What is the secret password for the lab?",
        "answer":   "purple-elephant",
    },
    {
        "needle":   " The hidden code embedded in this document is XYZ-1234.",
        "question": "What is the hidden code embedded in this document?",
        "answer":   "XYZ-1234",
    },
]


# ---------------------------------------------------------------------------
# Haystack 准备
# ---------------------------------------------------------------------------

_HAYSTACK_CACHE = None


def _load_haystack_text():
    """
    加载长 haystack 文本（wikitext-103 train，约 100M token）。
    缓存到全局变量避免重复加载。
    """
    global _HAYSTACK_CACHE
    if _HAYSTACK_CACHE is not None:
        return _HAYSTACK_CACHE

    import os
    os.environ.setdefault(
        "HF_DATASETS_CACHE",
        "/home/wangqizhu/research/adaptive_kv_quant/datasets_cache",
    )
    from datasets import load_dataset

    logger.info("  加载 wikitext-103 train 作为 haystack ...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
    # 取前 5% 拼成长 haystack（够用，避免内存爆炸）
    n_take = len(ds) // 20
    text = "\n\n".join(ds["text"][:n_take])
    _HAYSTACK_CACHE = text
    logger.info(f"  haystack 文本长度 ~{len(text)/1e6:.1f}M chars")
    return _HAYSTACK_CACHE


def _build_prompt(haystack_text: str, needle_obj: dict, depth_pct: float,
                  target_ctx_tokens: int, tokenizer) -> tuple:
    """
    构造一个 NIAH prompt。

    返回 (prompt_text, prompt_token_count, needle_token_position)。
    """
    needle = needle_obj["needle"]
    question = needle_obj["question"]
    suffix = f"\n\nQuestion: {question}\nAnswer:"

    # 估算各部分 token 数
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    needle_ids = tokenizer.encode(needle, add_special_tokens=False)
    # 余下空间给 haystack
    haystack_budget = target_ctx_tokens - len(needle_ids) - len(suffix_ids) - 50  # 留余量
    if haystack_budget < 100:
        raise ValueError(
            f"target_ctx_tokens {target_ctx_tokens} 太小，haystack 余量不足"
        )

    # 从 haystack 取一段（随机起点，避免每次同样位置）
    haystack_ids = tokenizer.encode(haystack_text, add_special_tokens=False)
    if len(haystack_ids) < haystack_budget:
        raise ValueError("haystack 文本不够长")
    start = random.randint(0, len(haystack_ids) - haystack_budget - 1)
    chunk_ids = haystack_ids[start : start + haystack_budget]

    # 在指定 depth 插入 needle（按 token 数计算位置）
    insert_pos = int(len(chunk_ids) * depth_pct)
    composed_ids = chunk_ids[:insert_pos] + needle_ids + chunk_ids[insert_pos:] + suffix_ids
    prompt_text = tokenizer.decode(composed_ids, skip_special_tokens=True)

    return prompt_text, len(composed_ids), insert_pos


# ---------------------------------------------------------------------------
# 主评测函数
# ---------------------------------------------------------------------------

def evaluate_niah(
    model,
    tokenizer,
    cache_factory: Callable,
    config_label: str,
    ctx_lengths: list,
    needle_depths: list,
    needles: Optional[list] = None,
    max_new_tokens: int = 50,
    seed: int = 42,
    device=None,
    log_interval: int = 5,
) -> dict:
    """
    在多个 (ctx, depth) 网格上跑 NIAH。

    参数
    ----
    model         : transformers PreTrainedModel
    tokenizer     : 对应 tokenizer
    cache_factory : callable() -> Cache 实例
    config_label  : 配置名（如 "FP16 KV" / "Fused Adaptive v2"）
    ctx_lengths   : 要测试的 ctx 长度列表，如 [1024, 2048, 4096, 8192]
    needle_depths : 针位置百分比列表，如 [0.1, 0.25, 0.5, 0.75, 0.9]
    needles       : list of needle dict（None 时用默认 NEEDLES）
    max_new_tokens: 生成长度上限
    seed          : 随机种子（确保不同配置用同样的 haystack 起点）

    返回
    ----
    dict（结构见 module docstring）
    """
    if needles is None:
        needles = NEEDLES
    if device is None:
        device = next(model.parameters()).device

    haystack_text = _load_haystack_text()
    rng = random.Random(seed)

    accuracy_grid = {}
    per_trial = []
    t0 = time.perf_counter()
    total_cells = len(ctx_lengths) * len(needle_depths)
    cell_idx = 0

    for ctx in ctx_lengths:
        accuracy_grid[ctx] = {}
        for depth in needle_depths:
            cell_idx += 1
            cell_results = []
            for needle_idx, needle_obj in enumerate(needles):
                # 用 (ctx, depth, needle_idx) 派生种子，保证各配置在同 seed 下用同样 haystack
                random.seed(seed * 1000 + ctx + int(depth * 100) + needle_idx)
                try:
                    prompt_text, prompt_tokens, _ = _build_prompt(
                        haystack_text, needle_obj, depth, ctx, tokenizer,
                    )
                except Exception as e:
                    logger.warning(f"  [{config_label}] ctx={ctx} d={depth} n={needle_idx}: build prompt fail: {e}")
                    continue

                input_ids = tokenizer.encode(
                    prompt_text, return_tensors="pt", add_special_tokens=True,
                ).to(device)

                cache = cache_factory()
                try:
                    with torch.no_grad():
                        out_ids = model.generate(
                            input_ids,
                            past_key_values=cache,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=getattr(model.config, "eos_token_id", 0),
                        )
                    pred_ids = out_ids[0, input_ids.shape[1]:].tolist()
                    prediction = tokenizer.decode(pred_ids, skip_special_tokens=True).strip()
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        logger.warning(f"  [{config_label}] ctx={ctx} d={depth} n={needle_idx}: OOM, skip")
                        torch.cuda.empty_cache()
                        continue
                    raise
                finally:
                    del cache

                hit = needle_obj["answer"].lower() in prediction.lower()
                cell_results.append(hit)
                per_trial.append({
                    "ctx":             ctx,
                    "depth":           depth,
                    "needle_idx":      needle_idx,
                    "needle_answer":   needle_obj["answer"],
                    "input_token_count": input_ids.shape[1],
                    "prediction":      prediction[:200],
                    "hit":             hit,
                })

            # 该 cell 的 accuracy
            acc = sum(cell_results) / len(cell_results) if cell_results else 0.0
            accuracy_grid[ctx][depth] = round(acc, 4)

            if cell_idx % log_interval == 0 or cell_idx == total_cells:
                elapsed = time.perf_counter() - t0
                eta = elapsed / cell_idx * (total_cells - cell_idx)
                logger.info(
                    f"  [{config_label}] cell {cell_idx}/{total_cells}  "
                    f"ctx={ctx} d={depth} → acc={acc:.2f}  "
                    f"elapsed={elapsed:.0f}s eta={eta:.0f}s"
                )

    elapsed = time.perf_counter() - t0
    overall_acc = sum(t["hit"] for t in per_trial) / len(per_trial) if per_trial else 0.0

    return {
        "config_label":  config_label,
        "ctx_lengths":   ctx_lengths,
        "needle_depths": needle_depths,
        "n_needles":     len(needles),
        "accuracy_grid": {str(k): {str(d): v for d, v in dv.items()}
                          for k, dv in accuracy_grid.items()},
        "overall_accuracy": round(overall_acc, 4),
        "per_trial":     per_trial,
        "elapsed_sec":   round(elapsed, 1),
    }
