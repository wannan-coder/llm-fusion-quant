"""
自回归 PPL with KV cache —— 真正能测 KV 量化质量影响的 PPL 协议。

为什么不能用 eval/run_ppl.py
----------------------------
该文件做 chunked teacher-forcing：一次 model.forward(chunk) 处理整个 chunk。
forward 内部 K/V 是从输入临时算的，**不经过 past_key_values cache**，所以无论
KV cache 配置成什么，loss 都一样。这是 P5D-001 标记的问题。

本模块协议
----------
对每个 wikitext chunk（长度 = prefix_len + eval_len）：
  1. 用 quant cache 做 prefill：model.forward(prefix, past_key_values=cache)
     → cache 内部存了 prefix 的 K/V（量化版）
  2. 取 prefill 输出最后位置的 logits，预测下一个 token chunk[prefix_len]
     → 计算 NLL_0
  3. 逐 token 前向 eval_len-1 次：每次喂入上一个 ground-truth token，cache 中
     attention 用历史量化 K + 新 token 的 FP16 K/V，得到下一位置的 logits
     → 计算 NLL_i
  4. 平均所有 NLL，exp 得到 PPL

物理意义：每一步 attention 都依赖量化的历史 K/V，量化噪声直接影响下一 token 预测分布。
PPL 越低 = 在 KV 量化扰动下仍能准确预测真实文本 = KV 量化策略越好。

使用
----
通过 `compute_autoregressive_ppl(model, cache_factory, samples, ...)` 调用。
cache_factory 是 callable() → 全新 Cache 实例（每个 chunk 一个新 cache）。
"""

from __future__ import annotations

import logging
import math
import time

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def compute_autoregressive_ppl(
    model,
    cache_factory,
    samples: list,
    prefix_len: int,
    eval_len: int,
    device,
    log_interval: int = 5,
    label: str = "ppl",
) -> dict:
    """
    自回归 PPL。

    参数
    ----
    model         : 已加载到 GPU 的模型（FP16 / AWQ）
    cache_factory : callable() -> Cache 实例（DynamicCache / QuantizedCache /
                    KIVIStyleQuantizedKVCache 等），每个 chunk 创建新实例
    samples       : list[list[int]]，每个 sample 是长 prefix_len + eval_len 的 token id 序列
    prefix_len    : 用作 prefill 的 token 数
    eval_len      : 在 prefill 之后逐 token 计算 NLL 的 token 数
    device        : torch device
    log_interval  : 每多少个 sample 打印一次进度
    label         : 日志中的方法名

    返回
    ----
    dict {
      "ppl"            : float, exp(mean nll)
      "mean_nll"       : float
      "n_samples"      : int
      "n_tokens"       : int  (= n_samples * eval_len)
      "per_sample_ppls": list[float]
      "elapsed_sec"    : float
    }
    """
    total_nll = 0.0
    total_tokens = 0
    per_sample_ppls = []
    t0 = time.perf_counter()

    for s_idx, chunk in enumerate(samples):
        cache = cache_factory()
        full_ids = torch.tensor(chunk, dtype=torch.long, device=device)
        prefix_ids = full_ids[:prefix_len].unsqueeze(0)   # [1, prefix_len]

        # --- 1. Prefill ---
        with torch.no_grad():
            out = model(prefix_ids, past_key_values=cache, use_cache=True)
        # 取最后位置的 logits 用于预测 chunk[prefix_len]
        prev_logits = out.logits[0, -1]   # [vocab]
        # 释放中间 tensor
        del out

        # --- 2. 逐 token 前向 + 计算 NLL ---
        sample_nll = 0.0
        for i in range(eval_len):
            target_token = int(chunk[prefix_len + i].item() if isinstance(chunk[prefix_len + i], torch.Tensor)
                               else chunk[prefix_len + i])
            nll = -F.log_softmax(prev_logits.float(), dim=-1)[target_token].item()
            sample_nll += nll

            # 准备下一步前向（除了最后一步，不需要再前向）
            if i < eval_len - 1:
                input_id = torch.tensor([[target_token]], dtype=torch.long, device=device)
                with torch.no_grad():
                    out = model(input_id, past_key_values=cache, use_cache=True)
                prev_logits = out.logits[0, -1]
                del out

        per_sample_ppls.append(round(math.exp(sample_nll / eval_len), 4))
        total_nll += sample_nll
        total_tokens += eval_len

        # 释放 cache 显存
        del cache
        torch.cuda.empty_cache()

        if (s_idx + 1) % log_interval == 0 or s_idx == len(samples) - 1:
            running_ppl = math.exp(total_nll / total_tokens)
            elapsed = time.perf_counter() - t0
            eta = elapsed / (s_idx + 1) * (len(samples) - s_idx - 1)
            logger.info(
                f"  [{label}] {s_idx+1}/{len(samples)}  running_PPL={running_ppl:.4f}  "
                f"elapsed={elapsed:.0f}s  eta={eta:.0f}s"
            )

    elapsed = time.perf_counter() - t0
    overall_ppl = math.exp(total_nll / total_tokens) if total_tokens > 0 else float("inf")
    return {
        "ppl": round(overall_ppl, 4),
        "mean_nll": round(total_nll / total_tokens, 6),
        "n_samples": len(samples),
        "n_tokens": total_tokens,
        "per_sample_ppls": per_sample_ppls,
        "elapsed_sec": round(elapsed, 1),
    }
