"""
Phase 6A.14：Needle-in-a-Haystack 评测（替代 LongBench F1 任务级证据）。

设计
----
3 模型 × 3 KV 配置 × ctx × depth 网格 = 大量 trial。
模型 ctx 范围按 max_position 限制：
  Qwen2-7B   max_pos=131072  → ctx ∈ {1024, 2048, 4096, 8192}
  Llama-2-7B max_pos=4096    → ctx ∈ {1024, 2048, 3500}（避超 4k）
  Llama-3-8B max_pos=8192    → ctx ∈ {1024, 2048, 4096, 7000}

depth 5 个：{0.1, 0.25, 0.5, 0.75, 0.9}
3 needle / cell

总 trial：
  Qwen2:  4 ctx × 5 depth × 3 needles × 3 configs = 180
  Llama2: 3 ctx × 5 depth × 3 needles × 3 configs = 135
  Llama3: 4 ctx × 5 depth × 3 needles × 3 configs = 180
  共 ~500 trial × ~5–10s = ~1 hour

输出
----
results/phase6a14_niah_<ts>/
  <model_label>/<config_key>_results.json
  comparison.md
  RESULTS_OVERVIEW.md
  heatmaps/                  （后续 plot 脚本生成）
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


MODEL_CFGS = {
    "qwen2-7b": dict(
        label="Qwen2-7B",
        awq_path="models/qwen2-7b-awq",
        pmap="results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json",
        ctx_lengths=[1024, 2048, 4096, 8192],
    ),
    "llama-2-7b": dict(
        label="Llama-2-7B",
        awq_path="models/llama-2-7b-awq",
        pmap="results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/sensitivity/precision_map_2p5bit.json",
        ctx_lengths=[1024, 2048, 3500],   # max_pos=4096 限制
    ),
    "llama-3-8b": dict(
        label="Llama-3-8B",
        awq_path="models/llama-3-8b-awq",
        pmap="results/phase6a10_planv2_overnight_20260424_1844/llama-3-8b/sensitivity/precision_map_2p5bit.json",
        ctx_lengths=[1024, 2048, 4096, 7000],   # max_pos=8192
    ),
}

DEFAULT_DEPTHS = [0.1, 0.25, 0.5, 0.75, 0.9]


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
    parser.add_argument("--models", default="qwen2-7b,llama-2-7b,llama-3-8b")
    parser.add_argument("--depths", default="0.1,0.25,0.5,0.75,0.9")
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"必须单卡（CUDA_VISIBLE_DEVICES=0），当前 {torch.cuda.device_count()}")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6a14_niah_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"输出目录: {out_dir}")

    models = args.models.split(",")
    depths = [float(d) for d in args.depths.split(",")]

    all_results = {}  # {model_label: {config_key: result}}

    for model_key in models:
        cfg = MODEL_CFGS[model_key]
        model_label = cfg["label"]
        ctx_lengths = cfg["ctx_lengths"]

        # 加载 precision_map
        with open(cfg["pmap"]) as f:
            raw = json.load(f)
        precision_map = {int(k): int(v) for k, v in raw.items()}

        logger.info(f"\n{'='*70}\n加载 {model_label}\n{'='*70}")
        model, tokenizer = load_awq(cfg["awq_path"])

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

        all_results[model_label] = {}
        model_dir = f"{out_dir}/{model_key}"
        os.makedirs(model_dir, exist_ok=True)

        for cfg_key, cfg_label, cache_factory in configs:
            logger.info(f"\n--- {model_label} | {cfg_label} ---")
            gc.collect(); torch.cuda.empty_cache()
            try:
                res = evaluate_niah(
                    model, tokenizer, cache_factory,
                    config_label=f"{model_label}/{cfg_label}",
                    ctx_lengths=ctx_lengths,
                    needle_depths=depths,
                    seed=42,
                )
                res["config"] = cfg_key
                res["model"] = model_label
                all_results[model_label][cfg_key] = res
                with open(f"{model_dir}/{cfg_key}_results.json", "w") as f:
                    json.dump(res, f, indent=2)
                logger.info(f"  → overall_accuracy = {res['overall_accuracy']:.4f}  "
                            f"({res['elapsed_sec']}s)")
            except Exception as e:
                logger.error(f"  ❌ {cfg_label} failed: {e}")
                all_results[model_label][cfg_key] = {
                    "config": cfg_key, "error": str(e)[:300]
                }

        free_model(model)

    # 全局保存
    with open(f"{out_dir}/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # 对比 markdown
    lines = [
        "# Phase 6A.14 Needle-in-a-Haystack 任务级评测",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 模型：{', '.join(MODEL_CFGS[m]['label'] for m in models)}",
        f"> needle depths：{depths}",
        "> 协议：每 (ctx, depth) cell 跑 3 个 needle，accuracy = 命中率",
        "",
        "## 整体 accuracy（全 ctx × depth × 3 needles 平均）",
        "",
        "| 模型 | FP16 KV | Fused INT2 v2 | Fused Adaptive v2 | Δ Adaptive vs INT2 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for m in models:
        ml = MODEL_CFGS[m]["label"]
        row = [ml]
        accs = []
        for c in ["awq_fp16kv", "awq_fused_int2_v2", "awq_fused_adaptive_v2"]:
            r = all_results.get(ml, {}).get(c, {})
            acc = r.get("overall_accuracy")
            row.append(f"{acc:.4f}" if isinstance(acc, float) else "ERR")
            accs.append(acc)
        int2_acc = accs[1]
        adp_acc = accs[2]
        if isinstance(int2_acc, float) and isinstance(adp_acc, float):
            delta = adp_acc - int2_acc
            row.append(f"{delta:+.4f} ({(delta/int2_acc*100 if int2_acc > 0 else 0):+.1f}%)")
        else:
            row.append("—")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # 各模型 per-ctx accuracy（depth 平均）
    lines.append("## 按 ctx 长度的 accuracy（depth 平均）")
    lines.append("")
    for m in models:
        ml = MODEL_CFGS[m]["label"]
        lines.append(f"### {ml}")
        lines.append("")
        ctx_lengths = MODEL_CFGS[m]["ctx_lengths"]
        header = "| 配置 | " + " | ".join(f"ctx={c}" for c in ctx_lengths) + " |"
        sep = "| --- | " + " | ".join("---" for _ in ctx_lengths) + " |"
        lines += [header, sep]
        for cfg_key, cfg_label in [("awq_fp16kv", "FP16 KV"),
                                    ("awq_fused_int2_v2", "Fused INT2 v2"),
                                    ("awq_fused_adaptive_v2", "Fused Adaptive v2")]:
            r = all_results.get(ml, {}).get(cfg_key, {})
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

    with open(f"{out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    logger.info(f"\n✓ 完成：{out_dir}/")


if __name__ == "__main__":
    main()
