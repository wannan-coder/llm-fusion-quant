"""
Phase 6A.5：单卡严格基准（修复 Phase 6A 测量缺陷）

修复点
------
1. 强制单卡：脚本入口断言 device_count==1（通过 CUDA_VISIBLE_DEVICES 控制）。
2. 强制等长 decode：min_new_tokens=max_new_tokens=128，屏蔽 EOS。
3. n_runs=5，报告 mean / std / p50 / p95。
4. 每次 generate 前 reset_peak_memory_stats(0)，peak 反映单次真实峰值。
5. 可选：dump 首轮生成 token id 到 sample_generations.json，供 step5d 做 oracle PPL。

对比配置（4 个）
---------------
1. AWQ + HQQ QuantizedCache (KV2)        — Phase 4/5 baseline
2. AWQ + Fused INT2  (Triton)            — Phase 6A 主路径
3. AWQ + Fused Adaptive 2.5-bit (Triton) — Phase 6A 主路径
4. AWQ + FP16 KV (DynamicCache)          — 短上下文上限参考

输出
----
results/phase6a5_singlecard_fixed_qwen2-7b_<timestamp>/
  benchmark_awq_hqq.json
  benchmark_awq_fused_int2.json
  benchmark_awq_fused_adaptive.json
  benchmark_awq_fp16kv.json
  sample_generations.json   (若 --dump_generations)
  summary.json
  comparison.md

用法
----
  cd ~/research/adaptive_kv_quant && source venv/bin/activate
  CUDA_VISIBLE_DEVICES=0 python experiments/step6a5_singlecard_fixed.py \\
      --precision_map_file results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json \\
      --dump_generations
"""

import argparse
import gc
import json
import logging
import os
import sys
from datetime import datetime

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.profile_decode_v2 import profile_decode_v2, assert_single_gpu

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s %(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"  保存: {path}")


def load_awq(model_path: str):
    """单卡加载 AWQ 模型到 cuda:0。不使用 device_map='auto'，避免分片。"""
    from awq import AutoAWQForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        model_path,
        fuse_layers=False,
        device_map={"": 0},                # 全部放到当前可见的 GPU 0
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def load_fp16(model_path: str):
    from transformers import AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def free_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def build_comparison_md(summary: dict, out_path: str):
    """生成对比 markdown：每个 ctx 一个表格，包含 tps mean±std / ms/tok / peak_mem。"""
    cfg_order = [
        ("awq_fp16kv",          "AWQ + FP16 KV"),
        ("awq_hqq",             "AWQ + HQQ KV2 (baseline)"),
        ("awq_fused_int2",      "AWQ + Fused INT2"),
        ("awq_fused_adaptive",  "AWQ + Fused Adaptive 2.5-bit"),
    ]
    ctxs = sorted({k for r in summary.values() for k in r.keys() if k.isdigit()}, key=int)

    lines = [
        "# Phase 6A.5 单卡修复结果",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 模型：Qwen2-7B (AWQ W4A16) | 硬件：单卡 RTX 4090",
        f"> 修复点：单卡 / min_new_tokens 强制等长 / n_runs=5 mean±std / 单次 reset peak",
        "",
    ]

    for ctx in ctxs:
        lines += [f"## ctx = {ctx}", "", "| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |", "| --- | --- | --- | --- | --- |"]
        for key, label in cfg_order:
            if key not in summary:
                continue
            entry = summary[key].get(ctx, {})
            if entry.get("status") == "oom":
                lines.append(f"| {label} | OOM | — | — | — |")
                continue
            if entry.get("status") != "ok":
                lines.append(f"| {label} | ERR | — | — | — |")
                continue
            tps = entry["decode_tps"]
            mst = entry["decode_ms_per_token"]
            mem = entry["peak_memory_mb"]
            lines.append(
                f"| {label} | {tps['mean']:.2f} ± {tps['std']:.2f} "
                f"(p50 {tps['p50']:.2f}) | {mst['mean']:.2f} | {mem['mean']:.1f} | "
                f"{entry['actual_new_tokens']} |"
            )
        lines.append("")

    # vs HQQ baseline
    if "awq_hqq" in summary:
        lines += ["---", "", "## 相对 HQQ KV2 baseline 的提升", ""]
        lines += ["| ctx | Fused INT2 tps gain | Fused Adaptive tps gain | Fused Adaptive vs Fused INT2 (系统开销差) |", "| --- | --- | --- | --- |"]
        for ctx in ctxs:
            base = summary["awq_hqq"].get(ctx, {}).get("decode_tps", {}).get("mean")
            f2   = summary.get("awq_fused_int2", {}).get(ctx, {}).get("decode_tps", {}).get("mean")
            fa   = summary.get("awq_fused_adaptive", {}).get(ctx, {}).get("decode_tps", {}).get("mean")
            row = [f"ctx={ctx}"]
            row.append(f"{(f2/base - 1)*100:+.1f}%" if (base and f2) else "—")
            row.append(f"{(fa/base - 1)*100:+.1f}%" if (base and fa) else "—")
            row.append(f"{(fa/f2 - 1)*100:+.1f}%" if (f2 and fa) else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"  对比文档: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--awq_model",  default="models/qwen2-7b-awq")
    parser.add_argument("--fp16_model", default="Qwen/Qwen2-7B-Instruct")
    parser.add_argument("--precision_map_file", required=True,
                        help="Phase 5A 输出的精度映射 JSON")
    parser.add_argument("--ctx_lengths", default="512,2048,4096,8192")
    parser.add_argument("--gen_length",  type=int, default=128)
    parser.add_argument("--n_warmup",    type=int, default=2)
    parser.add_argument("--n_runs",      type=int, default=5)
    parser.add_argument("--batch_size",  type=int, default=1)
    parser.add_argument("--skip_fp16",   action="store_true",
                        help="跳过 FP16 KV（长 ctx 会 OOM，可只测短 ctx 时关掉）")
    parser.add_argument("--skip_hqq",    action="store_true")
    parser.add_argument("--skip_fused_int2", action="store_true")
    parser.add_argument("--skip_fused_adaptive", action="store_true")
    parser.add_argument("--dump_generations", action="store_true",
                        help="dump 首轮生成 token id 供事后 oracle PPL")
    parser.add_argument("--quick", action="store_true",
                        help="冒烟：n_runs=3, ctx=[512,2048]")
    args = parser.parse_args()

    if args.quick:
        args.n_runs = 3
        args.ctx_lengths = "512,2048"

    assert_single_gpu()
    ctx_lengths = [int(c) for c in args.ctx_lengths.split(",")]

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = f"results/phase6a5_singlecard_fixed_qwen2-7b_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"输出目录: {out_dir}")
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}  (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')})")

    prof_kwargs = dict(
        context_lengths=ctx_lengths,
        generation_length=args.gen_length,
        batch_size=args.batch_size,
        n_warmup=args.n_warmup,
        n_runs=args.n_runs,
        force_min_new_tokens=True,
        dump_first_generation=args.dump_generations,
    )

    summary = {}
    sample_gens = {}

    def _strip_samples(res):
        """从 result 中抽走 sample_generation，避免污染 benchmark JSON。"""
        out = {}
        samples = {}
        for ctx, e in res.items():
            ec = dict(e)
            if "sample_generation" in ec:
                samples[ctx] = ec.pop("sample_generation")
            out[ctx] = ec
        return out, samples

    # --- 1. AWQ + HQQ KV2 ---
    if not args.skip_hqq:
        logger.info("\n" + "="*60 + "\n[1/4] AWQ + HQQ QuantizedCache (KV2)\n" + "="*60)
        model, tok = load_awq(args.awq_model)
        from quantization.kivi.patch import patch_model_for_kv_quant
        patch_model_for_kv_quant(model, {"backend": "hqq", "nbits": 2,
                                          "group_size": 64, "residual_length": 128})
        r = profile_decode_v2(model, tok, **prof_kwargs)
        r_clean, samp = _strip_samples(r)
        save_json(r_clean, f"{out_dir}/benchmark_awq_hqq.json")
        if samp: sample_gens["awq_hqq"] = samp
        summary["awq_hqq"] = r_clean
        free_model(model)

    # --- 2. AWQ + Fused INT2 ---
    if not args.skip_fused_int2:
        logger.info("\n" + "="*60 + "\n[2/4] AWQ + Fused INT2 (Triton)\n" + "="*60)
        model, tok = load_awq(args.awq_model)
        from quantization.kivi.patch import patch_model_for_fused_kv
        patch_model_for_fused_kv(model, nbits=2, group_size=64, residual_length=128)
        r = profile_decode_v2(model, tok, **prof_kwargs)
        r_clean, samp = _strip_samples(r)
        save_json(r_clean, f"{out_dir}/benchmark_awq_fused_int2.json")
        if samp: sample_gens["awq_fused_int2"] = samp
        summary["awq_fused_int2"] = r_clean
        free_model(model)

    # --- 3. AWQ + Fused Adaptive 2.5-bit ---
    if not args.skip_fused_adaptive:
        logger.info("\n" + "="*60 + "\n[3/4] AWQ + Fused Adaptive 2.5-bit (Triton)\n" + "="*60)
        with open(args.precision_map_file) as f:
            raw = json.load(f)
        precision_map = {int(k): int(v) for k, v in raw.items()}
        model, tok = load_awq(args.awq_model)
        from quantization.kivi.patch import patch_model_for_adaptive_fused_kv
        patch_model_for_adaptive_fused_kv(
            model, precision_map=precision_map,
            group_size=64, residual_length=128, default_nbits=2,
        )
        r = profile_decode_v2(model, tok, **prof_kwargs)
        r_clean, samp = _strip_samples(r)
        save_json(r_clean, f"{out_dir}/benchmark_awq_fused_adaptive.json")
        if samp: sample_gens["awq_fused_adaptive"] = samp
        summary["awq_fused_adaptive"] = r_clean
        free_model(model)

    # --- 4. AWQ + FP16 KV (参考点) ---
    if not args.skip_fp16:
        logger.info("\n" + "="*60 + "\n[4/4] AWQ + FP16 KV (DynamicCache)\n" + "="*60)
        model, tok = load_awq(args.awq_model)
        # 不 patch KV cache —— 默认就是 FP16 DynamicCache
        r = profile_decode_v2(model, tok, **prof_kwargs)
        r_clean, samp = _strip_samples(r)
        save_json(r_clean, f"{out_dir}/benchmark_awq_fp16kv.json")
        if samp: sample_gens["awq_fp16kv"] = samp
        summary["awq_fp16kv"] = r_clean
        free_model(model)

    # --- 汇总 ---
    save_json(summary, f"{out_dir}/summary.json")
    if sample_gens:
        save_json(sample_gens, f"{out_dir}/sample_generations.json")
    build_comparison_md(summary, f"{out_dir}/comparison.md")

    logger.info(f"\n✓ 完成：{out_dir}/")


if __name__ == "__main__":
    main()
