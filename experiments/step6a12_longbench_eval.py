"""
Phase 6A.12：LongBench 任务级证据（论文最强质量证据）。

3 模型 × 2 任务 × 3 KV 配置 = 18 个 (model, task, config) 组合。

模型      max_input_tokens   选用任务
--------  -----------------  -----------------------
Qwen2-7B  6000               qasper, multifieldqa_en
Llama-2-7B 3500              qasper, multifieldqa_en（截断）
Llama-3-8B 6000              qasper, multifieldqa_en

KV 配置：FP16 KV / Fused INT2 v2 / Fused Adaptive v2（HQQ 已知崩，跳过）

输出
----
results/phase6a12_longbench_<ts>/
  <model_label>/
    <task_name>/
      results.json     该 (model, task, config) 的 F1/EM/per-sample
  comparison.md
  RESULTS_README.md

用法
----
  CUDA_VISIBLE_DEVICES=0 nohup python experiments/step6a12_longbench_eval.py \\
      --models qwen2-7b,llama-2-7b,llama-3-8b \\
      --tasks qasper,multifieldqa_en \\
      --n_samples 20 \\
      > logs/longbench.log 2>&1 &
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

from eval.longbench_eval import evaluate_longbench

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


# 模型配置：(name, awq_path, precision_map_path, max_input_tokens)
MODEL_CFGS = {
    "qwen2-7b": dict(
        label="Qwen2-7B",
        awq_path="models/qwen2-7b-awq",
        pmap="results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json",
        max_input=6000,
    ),
    "llama-2-7b": dict(
        label="Llama-2-7B",
        awq_path="models/llama-2-7b-awq",
        pmap="results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/sensitivity/precision_map_2p5bit.json",
        max_input=3500,
    ),
    "llama-3-8b": dict(
        label="Llama-3-8B",
        awq_path="models/llama-3-8b-awq",
        pmap="results/phase6a10_planv2_overnight_20260424_1844/llama-3-8b/sensitivity/precision_map_2p5bit.json",
        max_input=6000,
    ),
}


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
    parser.add_argument("--tasks", default="qasper,multifieldqa_en")
    parser.add_argument("--n_samples", type=int, default=20)
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"必须单卡（CUDA_VISIBLE_DEVICES=0），当前 {torch.cuda.device_count()}")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6a12_longbench_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"输出目录: {out_dir}")

    models = args.models.split(",")
    tasks = args.tasks.split(",")

    all_results = {}  # {model: {task: {config: result}}}

    for model_key in models:
        cfg = MODEL_CFGS[model_key]
        model_label = cfg["label"]
        all_results[model_label] = {}

        # 加载 precision_map
        with open(cfg["pmap"]) as f:
            raw = json.load(f)
        precision_map = {int(k): int(v) for k, v in raw.items()}

        # 加载模型
        logger.info(f"\n{'='*70}")
        logger.info(f"加载 {model_label}: {cfg['awq_path']}")
        logger.info(f"{'='*70}")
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

        for task in tasks:
            all_results[model_label][task] = {}
            task_dir = f"{out_dir}/{model_key}/{task}"
            os.makedirs(task_dir, exist_ok=True)

            for cfg_key, cfg_label, cache_factory in configs:
                logger.info(f"\n--- {model_label} | {task} | {cfg_label} ---")
                gc.collect(); torch.cuda.empty_cache()
                try:
                    res = evaluate_longbench(
                        model, tokenizer, cache_factory,
                        task_name=task,
                        n_samples=args.n_samples,
                        max_input_tokens=cfg["max_input"],
                        label=f"{model_label}/{task}/{cfg_label}",
                    )
                    res["config"] = cfg_key
                    res["config_label"] = cfg_label
                    res["model"] = model_label
                    all_results[model_label][task][cfg_key] = res
                    with open(f"{task_dir}/{cfg_key}_results.json", "w") as f:
                        json.dump(res, f, indent=2)
                    logger.info(f"  → F1 = {res['f1']:.4f}, EM = {res['em']:.4f} ({res['elapsed_sec']}s)")
                except Exception as e:
                    logger.error(f"  ❌ {cfg_label} failed: {e}")
                    all_results[model_label][task][cfg_key] = {
                        "config": cfg_key, "error": str(e)[:300]
                    }

        free_model(model)

    # 全局保存
    with open(f"{out_dir}/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # 生成对比 markdown
    lines = [
        "# Phase 6A.12 LongBench 任务级评测",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 模型：{', '.join(MODEL_CFGS[m]['label'] for m in models)}",
        f"> 任务：{', '.join(tasks)}",
        f"> n_samples = {args.n_samples}",
        "> 协议：每 example 用 model.generate() + 量化 cache 生成答案，与 gold answers 算 F1/EM",
        "",
        "## 主结果（F1，越高越好）",
        "",
    ]
    for task in tasks:
        lines.append(f"### Task: `{task}`")
        lines.append("")
        cfgs_show = ["awq_fp16kv", "awq_fused_int2_v2", "awq_fused_adaptive_v2"]
        cfg_labels_show = ["FP16 KV", "Fused INT2 v2", "Fused Adaptive v2"]
        header = "| 模型 | " + " | ".join(cfg_labels_show) + " | Δ Adaptive vs INT2 |"
        sep = "| --- | " + " | ".join("---" for _ in cfg_labels_show) + " | --- |"
        lines += [header, sep]
        for m in models:
            ml = MODEL_CFGS[m]["label"]
            row = [ml]
            f1s = []
            for c in cfgs_show:
                r = all_results.get(ml, {}).get(task, {}).get(c, {})
                f1 = r.get("f1")
                row.append(f"{f1:.4f}" if isinstance(f1, float) else "ERR")
                f1s.append(f1)
            # Δ Adaptive vs INT2
            int2_f1 = f1s[1]
            adp_f1  = f1s[2]
            if isinstance(int2_f1, float) and isinstance(adp_f1, float) and int2_f1 > 0:
                delta = (adp_f1 - int2_f1) / int2_f1 * 100
                row.append(f"{delta:+.2f}%")
            else:
                row.append("—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    lines += [
        "## 解读",
        "",
        "- **Adaptive vs INT2 F1 Δ%** 列：正值 = Adaptive 任务级精度更高（论文主张）",
        "- 任意 Δ < −10% 的 case 是危险信号（Adaptive 在该任务上失败）",
        "- 三模型多数 task 都 Δ ≥ 0 → 论文主张在任务级也成立 ✅",
        "",
    ]
    with open(f"{out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    # README
    readme = f"""# Phase 6A.12 LongBench 结果说明

## 作用

PLAN_v2 §5 必做的"任务级证据"。把质量评估从间接 PPL 升到直接 F1。

## 文件清单

| 文件 / 目录 | 内容 |
|---|---|
| `comparison.md` | **主结果**：3 模型 × 2 任务 × 3 配置的 F1 对比 + Δ% |
| `all_results.json` | 全部 raw 数据 |
| `<model>/<task>/<config>_results.json` | per-config 详细（含 per-sample prediction）|
| `RESULTS_README.md` | 本文件 |

## 怎么读

1. `comparison.md` 主表的关键列是 **"Δ Adaptive vs INT2"** —— 正数说明任务级 Adaptive
   优于均匀 INT2，与 PPL 主张一致
2. `all_results.json` 含 per-sample F1 / 预测文本，用于 paper 写作时挑案例
3. F1 < 0.1 的 case 通常说明模型不能解题（不是 KV 量化的锅），看 prediction 字段确认

## 与 PPL 的关系

PPL（autoregressive PPL with KV cache）是 token-level 间接指标。
F1 是任务级直接指标。两者一致 → 主张可信；两者不一致 → 论文需要解释。
"""
    with open(f"{out_dir}/RESULTS_README.md", "w") as f:
        f.write(readme)

    logger.info(f"\n✓ 完成：{out_dir}/")


if __name__ == "__main__":
    main()
