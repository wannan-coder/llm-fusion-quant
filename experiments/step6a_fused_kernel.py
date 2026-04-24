"""
Step 6A：Triton Fused KV Kernel Benchmark

对比以下 4 种配置在 HF 路径下的 decode 吞吐（tokens/s）：
  1. FP16 HF              ：标准 DynamicCache，基准线
  2. AWQ + QuantizedCache ：HQQ 后端（Phase 4/5 当前实现）
  3. AWQ + Fused INT2     ：Triton kernel SimpleQuantizedKVCache（均匀 INT2）
  4. AWQ + Adaptive Fused ：Triton kernel AdaptiveSimpleQuantizedKVCache（混合 2.5 bit）

目标
----
验证 Triton fused kernel 是否消除了 QuantizedCache Python 层开销（约 −17%），
使 AWQ + KV 量化的 decode 速度接近 AWQ HF 基线。

输出
----
results/fused_kernel_qwen2-7b_single_YYYYMMDD_HHMM/
  benchmark_fp16.json           — 配置 1 数据
  benchmark_awq_hqq.json        — 配置 2 数据
  benchmark_awq_fused_int2.json — 配置 3 数据
  benchmark_awq_adaptive.json   — 配置 4 数据（若提供 precision_map 则跑）
  summary.json                  — 4 路汇总
  comparison_phase6a.md         — 可读的 markdown 对比表

用法
----
  cd ~/research/adaptive_kv_quant && source venv/bin/activate

  # 完整 4 路对比（推荐）
  python experiments/step6a_fused_kernel.py \\
      --precision_map_file results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json

  # 仅测 Fused INT2 vs QuantizedCache（快速验证）
  python experiments/step6a_fused_kernel.py --skip_fp16 --skip_adaptive

  # 快速冒烟（缩短 warmup 和 runs）
  python experiments/step6a_fused_kernel.py --quick

注意
----
- 每种配置重新加载模型，避免 cache 状态污染
- AWQ 模型路径默认：models/qwen2-7b-awq/
- FP16 模型路径默认：Qwen/Qwen2-7B-Instruct（HF Hub / 本地缓存）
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
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.profile_memory import profile_memory_and_latency
from utils.gpu_utils import get_max_memory

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s %(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"保存: {path}")


def load_model_fp16(model_path: str, reserve_gb: float = 3.0):
    logger.info(f"[FP16] 加载模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map="auto",
        max_memory=get_max_memory(reserve_gb=reserve_gb),
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def load_model_awq(model_path: str, reserve_gb: float = 3.0):
    logger.info(f"[AWQ] 加载模型: {model_path}")
    from awq import AutoAWQForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        model_path,
        fuse_layers=False,
        device_map="auto",
        max_memory=get_max_memory(reserve_gb=reserve_gb),
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def free_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 生成 Markdown 对比表
# ---------------------------------------------------------------------------

def build_comparison_md(results: dict, out_path: str):
    """从 summary.json 结构生成可读的对比 Markdown。"""
    ctxs = sorted({k for r in results.values() for k in r.keys() if k.isdigit()}, key=int)
    lines = [
        "# Phase 6A 结果：Triton Fused KV Kernel vs QuantizedCache 对比",
        "",
        f"> 实验日期：{datetime.now().strftime('%Y-%m-%d')}",
        "> 模型：Qwen2-7B（AWQ W4A16 权重，单卡 RTX 4090）",
        "> 指标：decode tokens/s（↑ 越高越好）",
        "",
        "---",
        "",
        "## Decode 吞吐（tokens/s）",
        "",
    ]

    # 表头
    header = "| 配置 | " + " | ".join(f"ctx={c}" for c in ctxs) + " |"
    sep    = "| --- | " + " | ".join("---" for _ in ctxs) + " |"
    lines += [header, sep]

    cfg_labels = {
        "fp16":        "FP16 HF（DynamicCache）",
        "awq_hqq":     "AWQ + QuantizedCache（HQQ Python）",
        "awq_fused_int2": "AWQ + Fused INT2（Triton）",
        "awq_adaptive": "AWQ + Adaptive Fused（Triton 2.5 bit）",
    }
    for key, label in cfg_labels.items():
        if key not in results:
            continue
        r = results[key]
        cells = []
        for c in ctxs:
            entry = r.get(c, {})
            if entry.get("status") == "oom":
                cells.append("OOM")
            elif entry.get("status") == "error":
                cells.append("ERR")
            else:
                tps = entry.get("decode_tokens_per_sec", "N/A")
                cells.append(f"{tps:.1f}" if isinstance(tps, float) else str(tps))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    # 速度提升 vs HQQ baseline
    lines += ["", "---", "", "## Fused Kernel 速度提升（vs QuantizedCache HQQ）", ""]
    if "awq_hqq" in results:
        hqq_r = results["awq_hqq"]
        for key, label in [("awq_fused_int2", "Fused INT2"), ("awq_adaptive", "Adaptive Fused")]:
            if key not in results:
                continue
            r = results[key]
            ratios = []
            for c in ctxs:
                base = hqq_r.get(c, {}).get("decode_tokens_per_sec")
                cur  = r.get(c, {}).get("decode_tokens_per_sec")
                if base and cur:
                    ratios.append(f"ctx={c}: {cur/base:.2f}×")
            lines.append(f"**{label}**: " + "  ".join(ratios) if ratios else f"**{label}**: 无数据")

    lines += [
        "",
        "---",
        "",
        "## 关键文件",
        "",
        "| 文件 | 内容 |",
        "| --- | --- |",
        "| `quantization/kivi/fused_attention.py` | Triton pack/unpack kernel + SimpleQuantizedKVCache |",
        "| `quantization/kivi/patch.py` | patch_model_for_fused_kv / patch_model_for_adaptive_fused_kv |",
        "| `experiments/step6a_fused_kernel.py` | 本 benchmark 脚本 |",
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"对比文档: {out_path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 6A Fused Kernel Benchmark")
    parser.add_argument("--fp16_model",   default="Qwen/Qwen2-7B-Instruct")
    parser.add_argument("--awq_model",    default="models/qwen2-7b-awq")
    parser.add_argument("--precision_map_file", default=None,
                        help="精度分配 JSON 文件（Phase 5A 输出，用于 adaptive fused 测试）")
    parser.add_argument("--ctx_lengths",  default="512,4096,8192",
                        help="逗号分隔的 context length 列表")
    parser.add_argument("--gen_length",   type=int, default=128)
    parser.add_argument("--n_warmup",     type=int, default=3)
    parser.add_argument("--n_runs",       type=int, default=10)
    parser.add_argument("--batch_size",   type=int, default=1)
    parser.add_argument("--reserve_gb",   type=float, default=3.0)
    parser.add_argument("--skip_fp16",    action="store_true")
    parser.add_argument("--skip_hqq",     action="store_true")
    parser.add_argument("--skip_fused",   action="store_true")
    parser.add_argument("--skip_adaptive", action="store_true")
    parser.add_argument("--quick",        action="store_true",
                        help="快速模式：n_warmup=1, n_runs=3, ctx=[512,4096]")
    args = parser.parse_args()

    if args.quick:
        args.n_warmup = 1
        args.n_runs   = 3
        if args.ctx_lengths == "512,4096,8192":
            args.ctx_lengths = "512,4096"

    ctx_lengths = [int(c) for c in args.ctx_lengths.split(",")]
    prof_kwargs = dict(
        context_lengths=ctx_lengths,
        generation_length=args.gen_length,
        n_warmup=args.n_warmup,
        n_runs=args.n_runs,
        batch_size=args.batch_size,
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = f"results/fused_kernel_qwen2-7b_single_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"输出目录: {out_dir}")

    summary = {}

    # ----------------------------------------------------------------
    # 配置 1：FP16 HF（DynamicCache）
    # ----------------------------------------------------------------
    if not args.skip_fp16:
        logger.info("\n" + "="*60)
        logger.info("配置 1/4：FP16 HF（DynamicCache）")
        logger.info("="*60)
        model, tokenizer = load_model_fp16(args.fp16_model, args.reserve_gb)
        r = profile_memory_and_latency(model, tokenizer, **prof_kwargs)
        save_json(r, f"{out_dir}/benchmark_fp16.json")
        summary["fp16"] = r
        free_model(model)

    # ----------------------------------------------------------------
    # 配置 2：AWQ + QuantizedCache（HQQ 后端，当前 baseline）
    # ----------------------------------------------------------------
    if not args.skip_hqq:
        logger.info("\n" + "="*60)
        logger.info("配置 2/4：AWQ + QuantizedCache（HQQ Python）")
        logger.info("="*60)
        model, tokenizer = load_model_awq(args.awq_model, args.reserve_gb)
        from quantization.kivi.patch import patch_model_for_kv_quant
        kv_cfg = {"backend": "hqq", "nbits": 2, "group_size": 64, "residual_length": 128}
        patch_model_for_kv_quant(model, kv_cfg)
        r = profile_memory_and_latency(model, tokenizer, **prof_kwargs)
        save_json(r, f"{out_dir}/benchmark_awq_hqq.json")
        summary["awq_hqq"] = r
        free_model(model)

    # ----------------------------------------------------------------
    # 配置 3：AWQ + SimpleQuantizedKVCache（Triton INT2，均匀）
    # ----------------------------------------------------------------
    if not args.skip_fused:
        logger.info("\n" + "="*60)
        logger.info("配置 3/4：AWQ + Fused INT2（Triton kernel）")
        logger.info("="*60)
        model, tokenizer = load_model_awq(args.awq_model, args.reserve_gb)
        from quantization.kivi.patch import patch_model_for_fused_kv
        patch_model_for_fused_kv(model, nbits=2, group_size=64, residual_length=128)
        r = profile_memory_and_latency(model, tokenizer, **prof_kwargs)
        save_json(r, f"{out_dir}/benchmark_awq_fused_int2.json")
        summary["awq_fused_int2"] = r
        free_model(model)

    # ----------------------------------------------------------------
    # 配置 4：AWQ + AdaptiveSimpleQuantizedKVCache（Triton 2.5 bit）
    # ----------------------------------------------------------------
    if not args.skip_adaptive and args.precision_map_file:
        logger.info("\n" + "="*60)
        logger.info("配置 4/4：AWQ + Adaptive Fused（Triton 2.5 bit）")
        logger.info("="*60)
        with open(args.precision_map_file) as f:
            raw = json.load(f)
        # JSON key 可能是字符串，转为 int
        precision_map = {int(k): int(v) for k, v in raw.items()}
        model, tokenizer = load_model_awq(args.awq_model, args.reserve_gb)
        from quantization.kivi.patch import patch_model_for_adaptive_fused_kv
        patch_model_for_adaptive_fused_kv(model, precision_map=precision_map,
                                           group_size=64, residual_length=128, default_nbits=2)
        r = profile_memory_and_latency(model, tokenizer, **prof_kwargs)
        save_json(r, f"{out_dir}/benchmark_awq_adaptive.json")
        summary["awq_adaptive"] = r
        free_model(model)
    elif not args.skip_adaptive and not args.precision_map_file:
        logger.info("跳过配置 4（未提供 --precision_map_file）")

    # ----------------------------------------------------------------
    # 汇总
    # ----------------------------------------------------------------
    save_json(summary, f"{out_dir}/summary.json")
    build_comparison_md(summary, f"{out_dir}/comparison_phase6a.md")

    # 控制台打印关键数字
    logger.info("\n" + "="*60)
    logger.info("decode tokens/s 汇总")
    logger.info("="*60)
    cfg_labels = {
        "fp16":          "FP16 HF      ",
        "awq_hqq":       "AWQ+HQQ      ",
        "awq_fused_int2":"AWQ+Fused INT2",
        "awq_adaptive":  "AWQ+Adaptive  ",
    }
    for key, label in cfg_labels.items():
        if key not in summary:
            continue
        r = summary[key]
        row = []
        for c in ctx_lengths:
            entry = r.get(str(c), {})
            s = entry.get("status", "?")
            if s == "oom":
                row.append(f"ctx={c}: OOM")
            elif s == "ok":
                tps = entry.get("decode_tokens_per_sec", "?")
                row.append(f"ctx={c}: {tps:.1f} tps")
            else:
                row.append(f"ctx={c}: {s}")
        logger.info(f"  {label} | " + "  ".join(row))

    logger.info(f"\n结果保存至: {out_dir}/")


if __name__ == "__main__":
    main()
