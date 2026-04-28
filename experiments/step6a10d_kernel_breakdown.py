"""
Phase 6A.10d：Kernel time breakdown（PLAN_v2 Exp-D，机制解释）。

测量 decode 单步中各阶段耗时占比，对比：
  - HQQ axis=1 baseline
  - Fused INT2 v2
  - Fused Adaptive v2

通过 monkey-patch 量化 / 反量化函数加 CUDA event 计时，输出：
  t_pack_us, t_unpack_us, t_attention_us, t_other_us per decode step

不能直接 instrument PyTorch attention，所以先做"端到端 wall time + cache 操作 wall time"
两层分解 —— attention 时间 = end2end - cache 时间。

输出：results/phase6a10_planv2_overnight_<ts>/kernel_breakdown_<model>/
  breakdown.json
  comparison.md
  RESULTS_README.md
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
from datetime import datetime

import torch
from transformers import AutoTokenizer

_PROJECT_ROOT = "/home/wangqizhu/research/adaptive_kv_quant"
sys.path.insert(0, _PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def assert_single_gpu():
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"必须单卡，当前 device_count={torch.cuda.device_count()}")


def load_awq(model_path):
    from awq import AutoAWQForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        model_path, fuse_layers=False, device_map={"": 0}, trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def make_input(tokenizer, length, device):
    text = ("The development of programming languages transformed how humans interact with computers. "
            "Scientists study the universe to understand physical laws. ") * 200
    ids = tokenizer.encode(text, add_special_tokens=False)[:length]
    return torch.tensor([ids], dtype=torch.long, device=device)


class TimingHook:
    """通过 monkey-patch quantize/dequantize 函数累计时间（CUDA event）。"""

    def __init__(self):
        self.t_quantize_ns = 0
        self.t_dequantize_ns = 0
        self.n_quantize_calls = 0
        self.n_dequantize_calls = 0

    def reset(self):
        self.t_quantize_ns = 0
        self.t_dequantize_ns = 0
        self.n_quantize_calls = 0
        self.n_dequantize_calls = 0

    def patch_v2(self):
        """Patch v2 quantize/dequantize 函数。"""
        from quantization.kivi import fused_attention_v2 as fav2
        self._orig_q_per_ch = fav2.quantize_k_per_channel
        self._orig_dq_per_ch = fav2.dequantize_k_per_channel
        self._orig_q_per_tk = fav2.quantize_v_per_token
        self._orig_dq_per_tk = fav2.dequantize_v_per_token

        def time_q_per_ch(*a, **kw):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            out = self._orig_q_per_ch(*a, **kw)
            torch.cuda.synchronize()
            self.t_quantize_ns += time.perf_counter_ns() - t0
            self.n_quantize_calls += 1
            return out

        def time_dq_per_ch(*a, **kw):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            out = self._orig_dq_per_ch(*a, **kw)
            torch.cuda.synchronize()
            self.t_dequantize_ns += time.perf_counter_ns() - t0
            self.n_dequantize_calls += 1
            return out

        def time_q_per_tk(*a, **kw):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            out = self._orig_q_per_tk(*a, **kw)
            torch.cuda.synchronize()
            self.t_quantize_ns += time.perf_counter_ns() - t0
            self.n_quantize_calls += 1
            return out

        def time_dq_per_tk(*a, **kw):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            out = self._orig_dq_per_tk(*a, **kw)
            torch.cuda.synchronize()
            self.t_dequantize_ns += time.perf_counter_ns() - t0
            self.n_dequantize_calls += 1
            return out

        # 同时也要 patch class 内部的引用（cache 类直接调函数名）
        import quantization.kivi.fused_attention_v2 as mod
        mod.quantize_k_per_channel = time_q_per_ch
        mod.dequantize_k_per_channel = time_dq_per_ch
        mod.quantize_v_per_token = time_q_per_tk
        mod.dequantize_v_per_token = time_dq_per_tk

    def unpatch_v2(self):
        import quantization.kivi.fused_attention_v2 as mod
        mod.quantize_k_per_channel = self._orig_q_per_ch
        mod.dequantize_k_per_channel = self._orig_dq_per_ch
        mod.quantize_v_per_token = self._orig_q_per_tk
        mod.dequantize_v_per_token = self._orig_dq_per_tk


def run_one_config(model, tokenizer, ctx_len, gen_len, label, cache_factory, hook=None):
    device = next(model.parameters()).device
    input_ids = make_input(tokenizer, ctx_len, device)

    # warmup
    with torch.no_grad():
        _ = model.generate(input_ids, past_key_values=cache_factory(),
                           max_new_tokens=8, min_new_tokens=8,
                           do_sample=False, use_cache=True)
    torch.cuda.synchronize()

    if hook:
        hook.reset()
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    with torch.no_grad():
        out = model.generate(input_ids, past_key_values=cache_factory(),
                             max_new_tokens=gen_len, min_new_tokens=gen_len,
                             do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    total_ns = time.perf_counter_ns() - t0
    actual_gen = out.shape[1] - input_ids.shape[1]

    res = {
        "label": label,
        "ctx_len": ctx_len,
        "gen_len": actual_gen,
        "total_ms": total_ns / 1e6,
        "ms_per_token": (total_ns / 1e6) / actual_gen,
        "tps": actual_gen / (total_ns / 1e9),
    }
    if hook:
        # quantize/dequantize 时间是累计的（所有层 × 所有 step）
        res["t_quantize_ms"] = hook.t_quantize_ns / 1e6
        res["t_dequantize_ms"] = hook.t_dequantize_ns / 1e6
        res["n_quantize_calls"] = hook.n_quantize_calls
        res["n_dequantize_calls"] = hook.n_dequantize_calls
        # attention + other = 总时间 - cache 操作时间
        cache_total_ms = (hook.t_quantize_ns + hook.t_dequantize_ns) / 1e6
        res["t_attention_other_ms"] = res["total_ms"] - cache_total_ms
        res["pct_quantize"] = hook.t_quantize_ns / total_ns * 100
        res["pct_dequantize"] = hook.t_dequantize_ns / total_ns * 100
        res["pct_attention_other"] = res["t_attention_other_ms"] / res["total_ms"] * 100
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--awq_model", required=True)
    parser.add_argument("--precision_map_file", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--ctx_lens", default="2048,8192")
    parser.add_argument("--gen_len", type=int, default=64)
    parser.add_argument("--n_runs", type=int, default=3)
    parser.add_argument("--model_label", default="qwen2-7b")
    args = parser.parse_args()

    assert_single_gpu()
    os.makedirs(args.out_dir, exist_ok=True)

    ctx_lens = [int(x) for x in args.ctx_lens.split(",")]
    with open(args.precision_map_file) as f:
        raw = json.load(f)
    precision_map = {int(k): int(v) for k, v in raw.items()}

    logger.info(f"[breakdown] 加载 {args.awq_model}")
    model, tokenizer = load_awq(args.awq_model)

    from quantization.kivi.cache import build_kv_quant_cache
    from quantization.kivi.fused_attention_v2 import (
        KIVIStyleQuantizedKVCache, AdaptiveKIVIStyleQuantizedKVCache,
    )

    hook = TimingHook()

    all_results = {}
    for ctx in ctx_lens:
        logger.info(f"\n[breakdown] ctx={ctx}, gen={args.gen_len}, n_runs={args.n_runs}")
        ctx_results = []

        # 1) HQQ axis=1（无 hook）
        logger.info(f"  [HQQ axis=1]")
        for run_i in range(args.n_runs):
            r = run_one_config(model, tokenizer, ctx, args.gen_len,
                               f"HQQ axis=1 (run {run_i})",
                               lambda: build_kv_quant_cache(model.config,
                                   {"backend": "hqq", "nbits": 2, "axis_key": 1, "axis_value": 1,
                                    "q_group_size": 64, "residual_length": 128}))
            ctx_results.append({"config": "hqq_axis1", **r})

        # 2) Fused INT2 v2（带 hook）
        logger.info(f"  [Fused INT2 v2]")
        hook.patch_v2()
        try:
            for run_i in range(args.n_runs):
                r = run_one_config(model, tokenizer, ctx, args.gen_len,
                                   f"Fused INT2 v2 (run {run_i})",
                                   lambda: KIVIStyleQuantizedKVCache(
                                       nbits=2, group_size=64, residual_length=128),
                                   hook=hook)
                ctx_results.append({"config": "fused_int2_v2", **r})
        finally:
            hook.unpatch_v2()

        # 3) Fused Adaptive v2（带 hook）
        logger.info(f"  [Fused Adaptive v2]")
        hook.patch_v2()
        try:
            for run_i in range(args.n_runs):
                r = run_one_config(model, tokenizer, ctx, args.gen_len,
                                   f"Fused Adaptive v2 (run {run_i})",
                                   lambda: AdaptiveKIVIStyleQuantizedKVCache(
                                       precision_map=precision_map, default_nbits=2,
                                       group_size=64, residual_length=128),
                                   hook=hook)
                ctx_results.append({"config": "fused_adaptive_v2", **r})
        finally:
            hook.unpatch_v2()

        all_results[str(ctx)] = ctx_results

    with open(f"{args.out_dir}/breakdown.json", "w") as f:
        json.dump({"model": args.model_label, "gen_len": args.gen_len,
                   "n_runs": args.n_runs, "results": all_results}, f, indent=2)

    # 聚合 + 出表
    def agg(rows, key):
        vals = [r[key] for r in rows if key in r]
        return sum(vals)/len(vals) if vals else None

    lines = [
        f"# Phase 6A.10d Kernel Time Breakdown ({args.model_label})",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 协议：每 config × ctx 跑 {args.n_runs} 次 generate gen_len={args.gen_len}，",
        f"> Fused 路径用 monkey-patch 累计 quantize/dequantize CUDA wall time",
        "",
    ]
    for ctx in ctx_lens:
        rows = all_results[str(ctx)]
        lines.append(f"## ctx = {ctx}")
        lines.append("")
        lines.append("| 配置 | tps mean | ms/tok mean | quantize ms | dequantize ms | attention+其他 ms | %量化 | %反量化 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for cfg in ["hqq_axis1", "fused_int2_v2", "fused_adaptive_v2"]:
            crows = [r for r in rows if r["config"] == cfg]
            if not crows: continue
            tps = agg(crows, "tps")
            mst = agg(crows, "ms_per_token")
            tq  = agg(crows, "t_quantize_ms")
            tdq = agg(crows, "t_dequantize_ms")
            tao = agg(crows, "t_attention_other_ms")
            pq  = agg(crows, "pct_quantize")
            pdq = agg(crows, "pct_dequantize")
            row = [cfg, f"{tps:.2f}" if tps else "—", f"{mst:.2f}" if mst else "—"]
            row += [f"{tq:.1f}" if tq else "(unmeasured)",
                    f"{tdq:.1f}" if tdq else "(unmeasured)",
                    f"{tao:.1f}" if tao else "(unmeasured)",
                    f"{pq:.1f}%" if pq else "—",
                    f"{pdq:.1f}%" if pdq else "—"]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        lines += [
            "**说明**：",
            "- HQQ baseline 不能用 monkey-patch（HQQ 内部走 transformers QuantizedCache 的 _quantize/_dequantize），所以 quantize/dequantize 列为空",
            "- Fused 路径的 quantize 主要发生在 prefill + 残差满后重新量化；dequantize 每个 decode step 都走",
            "- attention+其他 = total - quantize - dequantize（包括 model.forward 的全部其他开销）",
            "",
        ]

    with open(f"{args.out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    # README
    readme = f"""# Phase 6A.10d 结果说明：Kernel Time Breakdown ({args.model_label})

## 作用

PLAN_v2 Exp-D：解释 "Fused 比 HQQ +17% tps" 的来源。
通过 monkey-patch v2 的 quantize/dequantize 函数，累计 CUDA wall time，
得到每个 decode 阶段的时间占比。

## 文件清单

| 文件 | 内容 |
|---|---|
| `comparison.md` | 主表：tps / ms/tok / quantize / dequantize / attention+其他 时间分解 |
| `breakdown.json` | 全数值（per-run）|
| `RESULTS_README.md` | 本文件 |

## 局限

- HQQ baseline 没分解（它内部不走我们的 patch 点），只有 fused 配置有详细分解
- 这个测量是 wall time（含 CUDA sync 开销），不是纯 GPU kernel 时间，但对比有效
- attention 时间是 total - cache 时间，包含了 forward 的所有其他开销
"""
    with open(f"{args.out_dir}/RESULTS_README.md", "w") as f:
        f.write(readme)
    logger.info(f"[breakdown] 完成: {args.out_dir}/")


if __name__ == "__main__":
    main()
