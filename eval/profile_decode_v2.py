"""
Phase 6A.5 Profiler v2 — 单卡严格基准测量。

相对 eval/profile_memory.py 的修复
----------------------------------
1. 单卡断言：torch.cuda.device_count() 必须 == 1（通过 CUDA_VISIBLE_DEVICES 控制）。
   旧版在多卡环境下 sum 所有卡的 max_memory_allocated → 量化模型分片到多卡时虚高。
2. 强制等长 decode：使用 min_new_tokens=max_new_tokens 屏蔽 EOS，确保所有配置在
   完全相同的 decode step 数下计时（旧版 EOS 提前触发导致 tps 在更短窗口上估计，方差大）。
3. 完整统计量：每档 ctx 报告 mean / std / p50 / p95（n_runs ≥ 3）。
4. 每次 generate 单独清零峰值显存：peak_memory_mb 反映"单次 decode 真实峰值"，
   而不是 n_runs 累积或 warmup 残留。

不做的事
--------
- 不改 prefill / TTFT 测量逻辑（融合 KV kernel 不影响 prefill）。
- 不与 vLLM 后端对比。
"""

from __future__ import annotations

import gc
import logging
import statistics
import time
from typing import Optional

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 多样化提示文本（与 profile_memory.py 一致，保证可比）
# ---------------------------------------------------------------------------

_PROFILING_SENTENCES = [
    "Scientists study the universe to understand physical laws governing matter and energy. ",
    "The development of programming languages transformed how humans interact with computers. ",
    "Global temperatures have risen significantly since the industrial revolution began. ",
    "Neural networks learn hierarchical representations through multiple layers of computation. ",
    "Historical civilizations built complex societies with agriculture, writing, and trade. ",
    "The human immune system defends against pathogens through innate and adaptive responses. ",
    "Economic theories attempt to explain how markets allocate resources among participants. ",
    "Renewable energy sources like solar and wind power are expanding rapidly worldwide. ",
    "Deep sea ecosystems host unique organisms adapted to extreme pressure and darkness. ",
    "Philosophers have debated the nature of consciousness and free will for centuries. ",
    "Modern medicine relies on evidence-based practices developed through clinical trials. ",
    "The internet has fundamentally changed communication, commerce, and access to information. ",
]
_PROFILING_BASE = "".join(_PROFILING_SENTENCES)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _make_input(tokenizer, length: int, device: torch.device, batch_size: int = 1):
    sample_ids = tokenizer.encode(_PROFILING_BASE, add_special_tokens=False)
    if not sample_ids:
        sample_ids = [1]
    repeated = (sample_ids * ((length // len(sample_ids)) + 1))[:length]
    input_ids = torch.tensor([repeated] * batch_size, dtype=torch.long, device=device)
    attention_mask = torch.ones((batch_size, length), dtype=torch.long, device=device)
    return input_ids, attention_mask


def _stats(values: list) -> dict:
    """返回 mean / std / p50 / p95。values 长度 ≥ 3 才有意义。"""
    if not values:
        return {"mean": None, "std": None, "p50": None, "p95": None, "n": 0}
    vs = sorted(values)
    n = len(vs)
    p50 = vs[n // 2]
    p95 = vs[min(n - 1, int(0.95 * n))]
    mean = sum(vs) / n
    std = statistics.stdev(vs) if n > 1 else 0.0
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "n": n,
    }


def assert_single_gpu():
    """断言当前进程只看到 1 张 GPU。否则峰值显存测量不可信。"""
    if not torch.cuda.is_available():
        raise RuntimeError("没有可用 GPU")
    n = torch.cuda.device_count()
    if n != 1:
        raise RuntimeError(
            f"profile_decode_v2 要求单卡环境，当前 device_count={n}。"
            f"请用 CUDA_VISIBLE_DEVICES=<gpu_id> python ... 运行。"
        )


def profile_decode_v2(
    model,
    tokenizer,
    context_lengths: list,
    generation_length: int = 128,
    batch_size: int = 1,
    n_warmup: int = 2,
    n_runs: int = 5,
    force_min_new_tokens: bool = True,
    dump_first_generation: bool = False,
) -> dict:
    """
    单卡严格 decode 基准。

    参数
    ----
    model              : 已加载到 cuda:0 的模型（FP16 / AWQ / 量化 KV 等）
    tokenizer          : 对应 tokenizer
    context_lengths    : prompt token 数列表
    generation_length  : 每次 decode 生成 token 数（强制等长时即实际 token 数）
    batch_size         : batch 大小
    n_warmup           : 预热轮数（不计入统计）
    n_runs             : 正式测量轮数，建议 ≥ 5 才有 std
    force_min_new_tokens : True 时设 min_new_tokens=generation_length，屏蔽 EOS
    dump_first_generation : True 时返回第一轮生成的 token id（用于事后做 oracle PPL）

    返回
    ----
    dict, key=str(ctx)，value 包含：
        status, batch_size, generation_length,
        ttft_ms        : {mean, std, p50, p95, n}
        decode_tps     : {mean, std, p50, p95, n}
        decode_ms_per_token : {mean, std, p50, p95, n}
        peak_memory_mb : {mean, std, p50, p95, n}   # 每次 generate 独立测量取均值
        actual_new_tokens : 平均实际 decode 步数（强制等长时 == generation_length）
        sample_generation : list[int]  (仅 dump_first_generation=True)
    """
    assert_single_gpu()
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError(f"模型必须在 cuda 上，当前 device={device}")

    results = {}

    for ctx_len in context_lengths:
        logger.info(f"\n{'='*60}")
        logger.info(f"ctx={ctx_len}  bs={batch_size}  gen={generation_length}")
        logger.info(f"{'='*60}")
        entry = {
            "status": "ok",
            "batch_size": batch_size,
            "generation_length": generation_length,
            "force_min_new_tokens": force_min_new_tokens,
        }

        try:
            input_ids, attention_mask = _make_input(tokenizer, ctx_len, device, batch_size)
            gen_kwargs = dict(
                attention_mask=attention_mask,
                max_new_tokens=generation_length,
                do_sample=False,
                use_cache=True,
            )
            if force_min_new_tokens:
                gen_kwargs["min_new_tokens"] = generation_length

            # ---------- TTFT (prefill) ----------
            for _ in range(n_warmup):
                with torch.no_grad():
                    _ = model(input_ids, attention_mask=attention_mask)
            _sync()

            ttft_times = []
            for _ in range(n_runs):
                _sync()
                t0 = time.perf_counter()
                with torch.no_grad():
                    _ = model(input_ids, attention_mask=attention_mask)
                _sync()
                ttft_times.append((time.perf_counter() - t0) * 1000)
            entry["ttft_ms"] = _stats(ttft_times)
            logger.info(f"  TTFT mean={entry['ttft_ms']['mean']:.2f} ms ± {entry['ttft_ms']['std']:.2f}")

            # ---------- generate warmup ----------
            for _ in range(n_warmup):
                with torch.no_grad():
                    _ = model.generate(input_ids, **gen_kwargs)
            _sync()
            gc.collect()
            torch.cuda.empty_cache()

            # ---------- generate runs ----------
            gen_times = []
            peak_mems = []
            actual_tokens = []
            sample_seq = None
            for run_idx in range(n_runs):
                # 每次 generate 前清零峰值，单独测量本轮峰值
                torch.cuda.reset_peak_memory_stats(0)
                _sync()
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = model.generate(input_ids, **gen_kwargs)
                _sync()
                dt = time.perf_counter() - t0
                new_toks = out.shape[1] - input_ids.shape[1]
                gen_times.append(dt)
                actual_tokens.append(new_toks)
                peak_mems.append(torch.cuda.max_memory_allocated(0) / 1024**2)
                if dump_first_generation and run_idx == 0:
                    sample_seq = out[0, input_ids.shape[1]:].tolist()

            avg_actual = sum(actual_tokens) / len(actual_tokens)
            tps_per_run = [batch_size * a / t for a, t in zip(actual_tokens, gen_times)]
            ms_per_token_per_run = [(t / a) * 1000 for a, t in zip(actual_tokens, gen_times)]

            entry["decode_tps"] = _stats(tps_per_run)
            entry["decode_ms_per_token"] = _stats(ms_per_token_per_run)
            entry["peak_memory_mb"] = _stats(peak_mems)
            entry["actual_new_tokens"] = round(avg_actual, 1)

            if force_min_new_tokens and avg_actual < generation_length - 0.5:
                logger.warning(
                    f"  ⚠ 强制等长失效：实际生成 {avg_actual:.1f} < {generation_length}"
                )

            if sample_seq is not None:
                entry["sample_generation"] = sample_seq

            logger.info(
                f"  tps    mean={entry['decode_tps']['mean']:.2f} ± {entry['decode_tps']['std']:.2f}  "
                f"(p50={entry['decode_tps']['p50']:.2f}, p95={entry['decode_tps']['p95']:.2f})"
            )
            logger.info(
                f"  ms/tok mean={entry['decode_ms_per_token']['mean']:.2f} ± {entry['decode_ms_per_token']['std']:.2f}"
            )
            logger.info(
                f"  peak   mean={entry['peak_memory_mb']['mean']:.1f} MB ± {entry['peak_memory_mb']['std']:.1f}  "
                f"(actual_new_tokens={entry['actual_new_tokens']})"
            )

        except RuntimeError as e:
            msg = str(e).lower()
            if "out of memory" in msg:
                logger.warning(f"  OOM @ ctx={ctx_len}")
                entry["status"] = "oom"
                entry["error"] = str(e)[:200]
                torch.cuda.empty_cache()
            else:
                logger.error(f"  ERR @ ctx={ctx_len}: {e}")
                entry["status"] = "error"
                entry["error"] = str(e)[:200]
        finally:
            torch.cuda.empty_cache()

        results[str(ctx_len)] = entry

    return results
