"""
Phase 6A.14c：Qwen2-7B 长 ctx NIAH 扩展（16K + 32K）。

为什么要补这个
-------------
Phase 6A.14 主 NIAH 在 ctx ≤ 8K 上看到三配置都 ≥95% accuracy，区分度低。
理论上 ctx 越长，KV cache 越大，量化误差累积越多，**INT2 应在长 ctx 下掉线，
Adaptive 因 INT4 救敏感层应保留更多 retrieval 能力**。

仅 Qwen2-7B 支持长 ctx（max_pos=128K）；Llama-2-7B max_pos=4K, Llama-3-8B max_pos=8K
物理上不能扩。

设计
----
- 模型：Qwen2-7B（仅）
- ctx ∈ {16384, 32768}
- depth ∈ {0.1, 0.25, 0.5, 0.75, 0.9}
- 3 needles per cell
- 3 KV configs：FP16 KV / Fused INT2 v2 / Fused Adaptive v2
- 总 trial：2 × 5 × 3 × 3 = 90 trial

时间预估
--------
- ctx=16K trial：~30s（prefill 长 + generate 50 token）
- ctx=32K trial：~60s
- 平均 45s × 90 trial = 67.5 min ≈ 1.1 hour
- 加 3 次模型加载 + dataset 已缓存 → 总 ~1.3 hour

输出
----
results/phase6a14c_niah_longctx_qwen2_<ts>/
  qwen2-7b/<config>_results.json  per-config 详细
  all_results.json
  comparison.md
  RESULTS_OVERVIEW.md             auto-generated
  heatmaps/                       由 step6a14_niah_plot.py 生成（Qwen2 only）
"""

import argparse
import gc
import json
import logging
import os
import sys
from datetime import datetime

import torch
from transformers import AutoTokenizer, DynamicCache

_PROJECT_ROOT = "/home/wangqizhu/research/adaptive_kv_quant"
sys.path.insert(0, _PROJECT_ROOT)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))

from eval.needle_in_haystack import evaluate_niah

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def load_awq(model_path: str):
    from awq import AutoAWQForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        model_path, fuse_layers=False, device_map={"": 0}, trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def free_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--awq_model", default="models/qwen2-7b-awq")
    parser.add_argument("--pmap",
                        default="results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json")
    parser.add_argument("--ctx_lengths", default="16384,32768")
    parser.add_argument("--depths", default="0.1,0.25,0.5,0.75,0.9")
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"必须单卡（CUDA_VISIBLE_DEVICES=0），当前 {torch.cuda.device_count()}")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6a14c_niah_longctx_qwen2_{ts}"
    model_dir = f"{out_dir}/qwen2-7b"
    os.makedirs(model_dir, exist_ok=True)
    logger.info(f"输出目录: {out_dir}")

    ctx_lengths = [int(c) for c in args.ctx_lengths.split(",")]
    depths = [float(d) for d in args.depths.split(",")]

    # 加载 precision map
    with open(args.pmap) as f:
        raw = json.load(f)
    precision_map = {int(k): int(v) for k, v in raw.items()}

    # 加载模型
    logger.info(f"\n{'='*70}\n加载 Qwen2-7B: {args.awq_model}\n{'='*70}")
    model, tokenizer = load_awq(args.awq_model)

    from quantization.kivi.fused_attention_v2 import (
        KIVIStyleQuantizedKVCache, AdaptiveKIVIStyleQuantizedKVCache,
    )

    configs = [
        ("awq_fp16kv", "FP16 KV", lambda: DynamicCache()),
        ("awq_fused_int2_v2", "Fused INT2 v2",
            lambda: KIVIStyleQuantizedKVCache(nbits=2, group_size=64, residual_length=128)),
        ("awq_fused_adaptive_v2", "Fused Adaptive v2",
            lambda: AdaptiveKIVIStyleQuantizedKVCache(
                precision_map=precision_map, default_nbits=2,
                group_size=64, residual_length=128)),
    ]

    all_results = {"Qwen2-7B": {}}

    for cfg_key, cfg_label, cache_factory in configs:
        logger.info(f"\n--- Qwen2-7B | {cfg_label} ---")
        gc.collect(); torch.cuda.empty_cache()
        try:
            res = evaluate_niah(
                model, tokenizer, cache_factory,
                config_label=f"Qwen2-7B/{cfg_label}",
                ctx_lengths=ctx_lengths,
                needle_depths=depths,
                seed=42,
                max_new_tokens=50,
            )
            res["config"] = cfg_key
            res["model"] = "Qwen2-7B"
            all_results["Qwen2-7B"][cfg_key] = res
            with open(f"{model_dir}/{cfg_key}_results.json", "w") as f:
                json.dump(res, f, indent=2)
            logger.info(f"  → overall_accuracy = {res['overall_accuracy']:.4f}  "
                        f"({res['elapsed_sec']}s)")
        except Exception as e:
            logger.error(f"  ❌ {cfg_label} failed: {e}")
            all_results["Qwen2-7B"][cfg_key] = {"config": cfg_key, "error": str(e)[:300]}

    free_model(model)

    # 保存全局
    with open(f"{out_dir}/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # 生成对比 markdown
    lines = [
        "# Phase 6A.14c Qwen2-7B 长 ctx NIAH",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 模型：Qwen2-7B（max_pos=131072 支持长 ctx）",
        f"> ctx_lengths：{ctx_lengths} | depths：{depths} | 3 needles per cell",
        "",
        "## 整体 accuracy",
        "",
        "| 配置 | overall accuracy | 耗时 |",
        "| --- | --- | --- |",
    ]
    for cfg_key, cfg_label in [("awq_fp16kv", "FP16 KV"),
                                ("awq_fused_int2_v2", "Fused INT2 v2"),
                                ("awq_fused_adaptive_v2", "Fused Adaptive v2")]:
        r = all_results["Qwen2-7B"].get(cfg_key, {})
        acc = r.get("overall_accuracy")
        elapsed = r.get("elapsed_sec")
        if isinstance(acc, float):
            lines.append(f"| {cfg_label} | {acc:.4f} | {elapsed}s |")
        else:
            lines.append(f"| {cfg_label} | ERR | — |")
    lines.append("")

    # 按 ctx 拆分
    lines.append("## 按 ctx 长度的 accuracy（depth 平均）")
    lines.append("")
    header = "| 配置 | " + " | ".join(f"ctx={c}" for c in ctx_lengths) + " |"
    sep = "| --- | " + " | ".join("---" for _ in ctx_lengths) + " |"
    lines += [header, sep]
    for cfg_key, cfg_label in [("awq_fp16kv", "FP16 KV"),
                                ("awq_fused_int2_v2", "Fused INT2 v2"),
                                ("awq_fused_adaptive_v2", "Fused Adaptive v2")]:
        r = all_results["Qwen2-7B"].get(cfg_key, {})
        grid = r.get("accuracy_grid", {})
        row = [cfg_label]
        for c in ctx_lengths:
            cell = grid.get(str(c), {})
            if not cell:
                row.append("—")
            else:
                avg = sum(cell.values()) / len(cell)
                row.append(f"{avg:.3f}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # Adaptive vs INT2 cell-wise 差异
    lines += ["## Adaptive vs Fused INT2 v2 per-cell 差异（关键对比）", ""]
    int2_grid = all_results["Qwen2-7B"].get("awq_fused_int2_v2", {}).get("accuracy_grid", {})
    adp_grid = all_results["Qwen2-7B"].get("awq_fused_adaptive_v2", {}).get("accuracy_grid", {})
    for c in ctx_lengths:
        lines.append(f"### ctx = {c}")
        lines.append("")
        lines.append("| depth | INT2 acc | Adaptive acc | Δ |")
        lines.append("| --- | --- | --- | --- |")
        for d in depths:
            int2_v = int2_grid.get(str(c), {}).get(str(d))
            adp_v = adp_grid.get(str(c), {}).get(str(d))
            if int2_v is not None and adp_v is not None:
                delta = adp_v - int2_v
                marker = " 🟢" if delta > 0 else (" 🔴" if delta < 0 else "")
                lines.append(f"| {d} | {int2_v:.3f} | {adp_v:.3f} | {delta:+.3f}{marker} |")
            else:
                lines.append(f"| {d} | — | — | — |")
        lines.append("")

    with open(f"{out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    logger.info(f"\n✓ 完成：{out_dir}/")


if __name__ == "__main__":
    main()
