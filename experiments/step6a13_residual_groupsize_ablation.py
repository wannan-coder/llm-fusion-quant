"""
Phase 6A.13：Residual window + Group size 消融（PLAN_v2 Exp-E + Exp-F）。

固定 Adaptive 2.5-bit 配置，扫描两个超参：
  - residual_length r ∈ {0, 64, 128, 256}  ：FP16 残差窗口大小
  - group_size      g ∈ {32, 64, 128}       ：量化分组大小

每个超参独立扫描（不交叉），用 autoregressive PPL with KV cache 评测，
3 模型对比。

预期：
  - residual_length: 太小（r=0）质量差；太大（r=256）显存涨；中间最优
  - group_size: 越小（g=32）质量更好但 scale/zero 存储开销大；g=128 反之

输出
----
results/phase6a13_residual_groupsize_<ts>/
  residual/<model_label>/results.json
  groupsize/<model_label>/results.json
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
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))

from datasets import load_dataset
from eval.autoregressive_ppl import compute_autoregressive_ppl

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


MODEL_CFGS = {
    "qwen2-7b": dict(
        label="Qwen2-7B",
        awq_path="models/qwen2-7b-awq",
        pmap="results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json",
    ),
    "llama-2-7b": dict(
        label="Llama-2-7B",
        awq_path="models/llama-2-7b-awq",
        pmap="results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/sensitivity/precision_map_2p5bit.json",
    ),
    "llama-3-8b": dict(
        label="Llama-3-8B",
        awq_path="models/llama-3-8b-awq",
        pmap="results/phase6a10_planv2_overnight_20260424_1844/llama-3-8b/sensitivity/precision_map_2p5bit.json",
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


def load_eval_samples(tokenizer, n_samples, prefix_len, eval_len):
    chunk_size = prefix_len + eval_len
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    all_ids = tokenizer.encode(text, add_special_tokens=False)
    samples = []
    for i in range(0, len(all_ids) - chunk_size + 1, chunk_size):
        chunk = all_ids[i:i+chunk_size]
        if len(chunk) == chunk_size:
            samples.append(chunk)
        if len(samples) >= n_samples:
            break
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="qwen2-7b,llama-2-7b,llama-3-8b")
    parser.add_argument("--residual_values", default="0,64,128,256")
    parser.add_argument("--groupsize_values", default="32,64,128")
    parser.add_argument("--prefix_len", type=int, default=1024)
    parser.add_argument("--eval_len", type=int, default=128)
    parser.add_argument("--n_samples", type=int, default=15)
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"必须单卡（CUDA_VISIBLE_DEVICES=0），当前 {torch.cuda.device_count()}")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6a13_residual_groupsize_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(f"{out_dir}/residual", exist_ok=True)
    os.makedirs(f"{out_dir}/groupsize", exist_ok=True)
    logger.info(f"输出目录: {out_dir}")

    models = args.models.split(",")
    rs = [int(x) for x in args.residual_values.split(",")]
    gs = [int(x) for x in args.groupsize_values.split(",")]

    all_results = {"residual": {}, "groupsize": {}}

    for model_key in models:
        cfg = MODEL_CFGS[model_key]
        model_label = cfg["label"]
        with open(cfg["pmap"]) as f:
            raw = json.load(f)
        precision_map = {int(k): int(v) for k, v in raw.items()}

        logger.info(f"\n{'='*70}\n加载 {model_label}\n{'='*70}")
        model, tokenizer = load_awq(cfg["awq_path"])
        device = next(model.parameters()).device
        samples = load_eval_samples(tokenizer, args.n_samples, args.prefix_len, args.eval_len)

        from quantization.kivi.fused_attention_v2 import AdaptiveKIVIStyleQuantizedKVCache

        # ---------- Residual length 扫描（固定 group_size=64）----------
        os.makedirs(f"{out_dir}/residual/{model_key}", exist_ok=True)
        all_results["residual"][model_label] = {}
        for r in rs:
            logger.info(f"\n[residual scan] {model_label}  r={r}")
            gc.collect(); torch.cuda.empty_cache()
            t0 = time.perf_counter()
            try:
                cf = lambda r_val=r: AdaptiveKIVIStyleQuantizedKVCache(
                    precision_map=precision_map, default_nbits=2,
                    group_size=64, residual_length=r_val,
                )
                res = compute_autoregressive_ppl(
                    model, cf, samples,
                    prefix_len=args.prefix_len, eval_len=args.eval_len,
                    device=device, label=f"{model_label}/r={r}",
                )
                res["residual_length"] = r
                res["group_size"] = 64
                all_results["residual"][model_label][str(r)] = res
                with open(f"{out_dir}/residual/{model_key}/r{r}.json", "w") as f:
                    json.dump(res, f, indent=2)
                logger.info(f"  → r={r}: PPL = {res['ppl']:.4f} ({res['elapsed_sec']}s)")
            except Exception as e:
                logger.error(f"  ❌ r={r} failed: {e}")
                all_results["residual"][model_label][str(r)] = {"error": str(e)[:300]}

        # ---------- Group size 扫描（固定 residual_length=128）----------
        os.makedirs(f"{out_dir}/groupsize/{model_key}", exist_ok=True)
        all_results["groupsize"][model_label] = {}
        for g in gs:
            logger.info(f"\n[groupsize scan] {model_label}  g={g}")
            gc.collect(); torch.cuda.empty_cache()
            try:
                cf = lambda g_val=g: AdaptiveKIVIStyleQuantizedKVCache(
                    precision_map=precision_map, default_nbits=2,
                    group_size=g_val, residual_length=128,
                )
                res = compute_autoregressive_ppl(
                    model, cf, samples,
                    prefix_len=args.prefix_len, eval_len=args.eval_len,
                    device=device, label=f"{model_label}/g={g}",
                )
                res["residual_length"] = 128
                res["group_size"] = g
                all_results["groupsize"][model_label][str(g)] = res
                with open(f"{out_dir}/groupsize/{model_key}/g{g}.json", "w") as f:
                    json.dump(res, f, indent=2)
                logger.info(f"  → g={g}: PPL = {res['ppl']:.4f} ({res['elapsed_sec']}s)")
            except Exception as e:
                logger.error(f"  ❌ g={g} failed: {e}")
                all_results["groupsize"][model_label][str(g)] = {"error": str(e)[:300]}

        del model
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()

    # 保存全数据
    with open(f"{out_dir}/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # 对比 markdown
    lines = [
        "# Phase 6A.13 Residual + Group size 消融",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 配置：Adaptive 2.5-bit + 自回归 PPL with KV cache",
        f"> n_samples={args.n_samples}, prefix={args.prefix_len}, eval={args.eval_len}",
        "",
        "## 1. Residual length 扫描（固定 group_size=64）",
        "",
    ]
    header = "| 模型 | " + " | ".join(f"r={r}" for r in rs) + " | 最优 r |"
    sep = "| --- | " + " | ".join("---" for _ in rs) + " | --- |"
    lines += [header, sep]
    for m in models:
        ml = MODEL_CFGS[m]["label"]
        row = [ml]
        ppls = []
        for r in rs:
            entry = all_results["residual"][ml].get(str(r), {})
            ppl = entry.get("ppl")
            row.append(f"{ppl:.4f}" if isinstance(ppl, float) else "ERR")
            ppls.append((r, ppl) if isinstance(ppl, float) else None)
        valid = [p for p in ppls if p is not None]
        if valid:
            best_r = min(valid, key=lambda x: x[1])[0]
            row.append(str(best_r))
        else:
            row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## 2. Group size 扫描（固定 residual_length=128）", ""]
    header = "| 模型 | " + " | ".join(f"g={g}" for g in gs) + " | 最优 g |"
    sep = "| --- | " + " | ".join("---" for _ in gs) + " | --- |"
    lines += [header, sep]
    for m in models:
        ml = MODEL_CFGS[m]["label"]
        row = [ml]
        ppls = []
        for g in gs:
            entry = all_results["groupsize"][ml].get(str(g), {})
            ppl = entry.get("ppl")
            row.append(f"{ppl:.4f}" if isinstance(ppl, float) else "ERR")
            ppls.append((g, ppl) if isinstance(ppl, float) else None)
        valid = [p for p in ppls if p is not None]
        if valid:
            best_g = min(valid, key=lambda x: x[1])[0]
            row.append(str(best_g))
        else:
            row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## 解读",
        "",
        "**Residual length:**",
        "- r=0：完全无 FP16 残差，所有 token 立刻量化 → 最严苛精度场景",
        "- r=64/128/256：保留最近 r 个 FP16 token，量化误差不影响近期 attention",
        "- 理论上 r 越大质量越好，但残差买内存（per-token 多保 4 bytes × ctx）",
        "- 论文卖点：找出 PPL 边际收益拐点（KIVI 默认 r=128 是否最优？）",
        "",
        "**Group size:**",
        "- g=32：组小 → 每组 scale 更精确，但 scale/zero 存储开销 2× （vs g=64）",
        "- g=128：组大 → scale 包含更多 outlier 影响，质量略降",
        "- 论文卖点：g=64 是否质量与开销折中？",
        "",
    ]
    with open(f"{out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    # README
    readme = f"""# Phase 6A.13 Residual + Group size 消融结果说明

## 作用

PLAN_v2 Exp-E（residual window）+ Exp-F（group size）。验证 KIVI 默认超参
（r=128, g=64）在我们的 Adaptive 框架下是否仍是最优，或需要重调。

## 文件清单

| 文件 / 目录 | 内容 |
|---|---|
| `comparison.md` | **主结果**：两个消融的 PPL 对比表 + 解读 |
| `all_results.json` | 全部 raw 数据 |
| `residual/<model>/r<N>.json` | per-(model, r) 详细 |
| `groupsize/<model>/g<N>.json` | per-(model, g) 详细 |

## 怎么读

1. `comparison.md` 主表"最优 r" / "最优 g" 列：
   - 如果 3 模型最优都是 r=128, g=64 → 论文写"沿用 KIVI 默认"
   - 如果有偏离 → 论文要解释（敏感度分布差异等）

2. 边际收益：相邻档位 PPL 差距 < 0.5%（噪声水平）→ 该参数不敏感
"""
    with open(f"{out_dir}/RESULTS_README.md", "w") as f:
        f.write(readme)

    logger.info(f"\n✓ 完成：{out_dir}/")


if __name__ == "__main__":
    main()
