"""
Phase 6A.5b：单卡严格基准（v2 KIVI fused + 双 HQQ baseline）

与 6A.5 (`step6a5_singlecard_fixed.py`) 的差异
------------------------------------------------
1. **Fused 配置切到 v2**（`patch_model_for_fused_kv_v2` / `_adaptive_v2`）
   v1 的 K 量化布局错了（详见 docs/phase6a6_quality_collapse.md），
   论文必须用 v2 数据画 Pareto 才自洽。
2. **HQQ baseline 加双对照**：
   - `awq_hqq_kv2_axis0`：旧 axis_key=0 / axis_value=0（与 6A.5 一致，回归测试）
   - `awq_hqq_kv2_kivi`：KIVI 标准 axis_key=-2 / axis_value=-1，properly-configured baseline
3. 测量协议保持不变（min_new_tokens 强制等长 / n_runs=5 / mean±std / 单次 reset peak）

对比配置（5 个）
---------------
1. AWQ + FP16 KV (DynamicCache)          — 上界参考
2. AWQ + HQQ KV2 axis=0                  — 旧 baseline，回归对照
3. AWQ + HQQ KV2 KIVI (axis_key=-2)      — properly-configured baseline，论文公平对照
4. AWQ + Fused INT2 v2                   — 本论文 kernel
5. AWQ + Fused Adaptive 2.5-bit v2       — 本论文方法

输出
----
results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_<timestamp>/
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


def build_comparison_md(summary: dict, out_path: str, model_label: str = "Qwen2-7B"):
    """生成对比 markdown：每个 ctx 一个表格，包含 tps mean±std / ms/tok / peak_mem。"""
    cfg_order = [
        ("awq_fp16kv",            "AWQ + FP16 KV"),
        ("awq_hqq_kv2_axis0",     "AWQ + HQQ KV2 (axis=0, 旧 baseline)"),
        ("awq_hqq_kv2_axis1",     "AWQ + HQQ KV2 (axis_key=1, V-style for both)"),
        ("awq_fused_int2_v2",     "AWQ + Fused INT2 v2"),
        ("awq_fused_adaptive_v2", "AWQ + Fused Adaptive 2.5-bit v2"),
    ]
    ctxs = sorted({k for r in summary.values() for k in r.keys() if k.isdigit()}, key=int)

    lines = [
        "# Phase 6A.5b 单卡 v2 + KIVI HQQ 系统对照",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 模型：{model_label} (AWQ W4A16) | 硬件：单卡 RTX 4090",
        f"> Fused 配置：v2 KIVI K-per-channel | HQQ：axis=0（旧）vs axis_key=-2（KIVI 标准）双对照",
        f"> 测量协议：min_new_tokens 强制等长 / n_runs=5 mean±std / 每次 generate 前 reset peak",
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

    # 主线对比 1：Fused vs HQQ axis=1（V-style baseline）
    if "awq_hqq_kv2_axis1" in summary:
        lines += ["---", "", "## 主线对照：Fused v2 vs HQQ axis=1（V-style baseline）", ""]
        lines += ["| ctx | Fused INT2 v2 vs HQQ axis=1 tps | Fused Adaptive v2 vs HQQ axis=1 tps | Adaptive vs Fused INT2 v2 (系统差) |",
                  "| --- | --- | --- | --- |"]
        for ctx in ctxs:
            base = summary["awq_hqq_kv2_axis1"].get(ctx, {}).get("decode_tps", {}).get("mean")
            f2   = summary.get("awq_fused_int2_v2", {}).get(ctx, {}).get("decode_tps", {}).get("mean")
            fa   = summary.get("awq_fused_adaptive_v2", {}).get(ctx, {}).get("decode_tps", {}).get("mean")
            row = [f"ctx={ctx}"]
            row.append(f"{(f2/base - 1)*100:+.1f}%" if (base and f2) else "—")
            row.append(f"{(fa/base - 1)*100:+.1f}%" if (base and fa) else "—")
            row.append(f"{(fa/f2 - 1)*100:+.1f}%" if (f2 and fa) else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # 副线对比：Fused vs HQQ axis=0（旧 baseline，回归测试）
    if "awq_hqq_kv2_axis0" in summary:
        lines += ["## 副线对照：Fused v2 vs HQQ axis=0（旧 baseline，与 6A.5 比较）", ""]
        lines += ["| ctx | Fused INT2 v2 vs HQQ axis=0 tps | Fused Adaptive v2 vs HQQ axis=0 tps |",
                  "| --- | --- | --- |"]
        for ctx in ctxs:
            base = summary["awq_hqq_kv2_axis0"].get(ctx, {}).get("decode_tps", {}).get("mean")
            f2   = summary.get("awq_fused_int2_v2", {}).get(ctx, {}).get("decode_tps", {}).get("mean")
            fa   = summary.get("awq_fused_adaptive_v2", {}).get(ctx, {}).get("decode_tps", {}).get("mean")
            row = [f"ctx={ctx}"]
            row.append(f"{(f2/base - 1)*100:+.1f}%" if (base and f2) else "—")
            row.append(f"{(fa/base - 1)*100:+.1f}%" if (base and fa) else "—")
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
    parser.add_argument("--skip_hqq_axis0", action="store_true",
                        help="跳过旧 axis=0 HQQ baseline（节省时间）")
    parser.add_argument("--skip_hqq_kivi",  action="store_true",
                        help="跳过 KIVI 标准 axis HQQ baseline")
    parser.add_argument("--skip_fused_int2", action="store_true")
    parser.add_argument("--skip_fused_adaptive", action="store_true")
    parser.add_argument("--dump_generations", action="store_true",
                        help="dump 首轮生成 token id 供事后 oracle PPL")
    parser.add_argument("--quick", action="store_true",
                        help="冒烟：n_runs=3, ctx=[512,2048]")
    parser.add_argument("--model_label", default="Qwen2-7B",
                        help="结果 markdown 中显示的模型名（如 Llama-2-7B / Llama-3-8B）")
    parser.add_argument("--out_dir", default=None,
                        help="覆盖默认输出目录路径（默认自动按时间戳命名）")
    args = parser.parse_args()

    if args.quick:
        args.n_runs = 3
        args.ctx_lengths = "512,2048"

    assert_single_gpu()
    ctx_lengths = [int(c) for c in args.ctx_lengths.split(",")]

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    if args.out_dir:
        out_dir = args.out_dir
    else:
        slug = args.model_label.lower().replace(" ", "-").replace("/", "-")
        out_dir = f"results/phase6a5b_singlecard_v2_kivihqq_{slug}_{ts}"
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

    def _run_config(label: str, key: str, patch_fn):
        """通用：加载模型 → patch（可为 None） → 跑 profile → save → free。"""
        logger.info("\n" + "="*60 + f"\n[{label}]\n" + "="*60)
        model, tok = load_awq(args.awq_model)
        if patch_fn is not None:
            patch_fn(model)
        r = profile_decode_v2(model, tok, **prof_kwargs)
        r_clean, samp = _strip_samples(r)
        save_json(r_clean, f"{out_dir}/benchmark_{key}.json")
        if samp:
            sample_gens[key] = samp
        summary[key] = r_clean
        free_model(model)

    # --- 1. AWQ + FP16 KV ---
    if not args.skip_fp16:
        _run_config("1/5 AWQ + FP16 KV (DynamicCache)", "awq_fp16kv", patch_fn=None)

    # --- 2. AWQ + HQQ KV2 axis=0（旧 baseline） ---
    if not args.skip_hqq_axis0:
        from quantization.kivi.patch import patch_model_for_kv_quant
        _run_config(
            "2/5 AWQ + HQQ KV2 (axis_key=0, axis_value=0, 旧 baseline)",
            "awq_hqq_kv2_axis0",
            patch_fn=lambda m: patch_model_for_kv_quant(m, {
                "backend": "hqq", "nbits": 2,
                "axis_key": 0, "axis_value": 0,
                "q_group_size": 64, "residual_length": 128,
            }),
        )

    # --- 3. AWQ + HQQ KV2 axis=1（HQQ 另一可选，V-style for both） ---
    if not args.skip_hqq_kivi:
        from quantization.kivi.patch import patch_model_for_kv_quant
        _run_config(
            "3/5 AWQ + HQQ KV2 (axis_key=1, axis_value=1, V-style)",
            "awq_hqq_kv2_axis1",
            patch_fn=lambda m: patch_model_for_kv_quant(m, {
                "backend": "hqq", "nbits": 2,
                "axis_key": 1, "axis_value": 1,
                "q_group_size": 64, "residual_length": 128,
            }),
        )

    # --- 4. AWQ + Fused INT2 v2 ---
    if not args.skip_fused_int2:
        from quantization.kivi.patch import patch_model_for_fused_kv_v2
        _run_config(
            "4/5 AWQ + Fused INT2 v2 (KIVI K-per-channel)",
            "awq_fused_int2_v2",
            patch_fn=lambda m: patch_model_for_fused_kv_v2(m, nbits=2, group_size=64, residual_length=128),
        )

    # --- 5. AWQ + Fused Adaptive 2.5-bit v2 ---
    if not args.skip_fused_adaptive:
        with open(args.precision_map_file) as f:
            raw = json.load(f)
        precision_map = {int(k): int(v) for k, v in raw.items()}
        from quantization.kivi.patch import patch_model_for_adaptive_fused_kv_v2
        _run_config(
            "5/5 AWQ + Fused Adaptive 2.5-bit v2",
            "awq_fused_adaptive_v2",
            patch_fn=lambda m: patch_model_for_adaptive_fused_kv_v2(
                m, precision_map=precision_map,
                group_size=64, residual_length=128, default_nbits=2,
            ),
        )

    # --- 汇总 ---
    save_json(summary, f"{out_dir}/summary.json")
    if sample_gens:
        save_json(sample_gens, f"{out_dir}/sample_generations.json")
    build_comparison_md(summary, f"{out_dir}/comparison.md", model_label=args.model_label)

    logger.info(f"\n✓ 完成：{out_dir}/")


if __name__ == "__main__":
    main()
