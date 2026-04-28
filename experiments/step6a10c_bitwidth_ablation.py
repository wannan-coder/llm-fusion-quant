"""
Phase 6A.10c：Adaptive 位宽消融（PLAN_v2 Exp-G）。

用 Phase 5A 的敏感度排序，按 INT4 层数 {0, 4, 7, 12} 生成 4 个不同的 precision_map，
对每个跑自回归 PPL，得到 "平均位宽 vs PPL" 曲线。

成功证据形态：随 INT4 层数增加，PPL 单调下降，且收益逐渐递减（饱和）。
论文中可写："7 层 INT4 是 quality / cost 的最佳折中点"（如果数据支持）。

输出：results/phase6a10_planv2_overnight_<ts>/bitwidth_ablation_<model>/
  ablation_results.json
  comparison.md
  precision_maps/         不同 INT4 层数的 map JSON
  RESULTS_README.md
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

from datasets import load_dataset
from eval.autoregressive_ppl import compute_autoregressive_ppl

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


def build_precision_map(sensitivity_data: dict, n_int4_layers: int, total_layers: int) -> dict:
    """
    根据敏感度排序，取 top n_int4_layers 个层用 INT4，其余 INT2。
    sensitivity_data: dict[int, float]，{layer_idx: sensitivity_ratio}（高的先要 INT4）
    """
    sorted_layers = sorted(sensitivity_data.items(), key=lambda kv: -kv[1])
    int4_layers = set(int(l) for l, _ in sorted_layers[:n_int4_layers])
    return {i: (4 if i in int4_layers else 2) for i in range(total_layers)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--awq_model", required=True)
    parser.add_argument("--sensitivity_file", required=True,
                        help="Phase 5A 输出的 sensitivity.json（含 per-layer ratio）")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--int4_counts", default="0,4,7,12",
                        help="逗号分隔的 INT4 层数列表")
    parser.add_argument("--total_layers", type=int, default=28,
                        help="模型总层数（Qwen2-7B=28，Llama2-7B=32，Llama-3-8B=32）")
    parser.add_argument("--prefix_len", type=int, default=1024)
    parser.add_argument("--eval_len", type=int, default=128)
    parser.add_argument("--n_samples", type=int, default=15)
    parser.add_argument("--model_label", default="qwen2-7b")
    args = parser.parse_args()

    assert_single_gpu()
    os.makedirs(args.out_dir, exist_ok=True)
    pmap_dir = f"{args.out_dir}/precision_maps"
    os.makedirs(pmap_dir, exist_ok=True)

    int4_counts = [int(x) for x in args.int4_counts.split(",")]

    with open(args.sensitivity_file) as f:
        sens_raw = json.load(f)
    # 兼容 step5a_kv_sensitivity.py 输出格式：可能是 {layer_idx: {sensitivity_ratio: ...}} 或扁平
    if isinstance(next(iter(sens_raw.values())), dict):
        sensitivity = {int(k): v.get("sensitivity_ratio", v.get("ratio", 0))
                       for k, v in sens_raw.items() if str(k).isdigit() or isinstance(k, int)}
    else:
        sensitivity = {int(k): float(v) for k, v in sens_raw.items()}
    logger.info(f"[ablation] 敏感度数据：{len(sensitivity)} 层，top 3 ratio: "
                f"{sorted(sensitivity.values(), reverse=True)[:3]}")

    logger.info(f"[ablation] 加载模型 {args.awq_model}")
    model, tokenizer = load_awq(args.awq_model)
    device = next(model.parameters()).device
    samples = load_eval_samples(tokenizer, args.n_samples, args.prefix_len, args.eval_len)

    from quantization.kivi.fused_attention_v2 import (
        KIVIStyleQuantizedKVCache, AdaptiveKIVIStyleQuantizedKVCache,
    )

    results = []
    # FP16 KV 上界参考
    logger.info("\n[ablation] 跑 FP16 KV 上界参考")
    res = compute_autoregressive_ppl(
        model, lambda: DynamicCache(), samples,
        prefix_len=args.prefix_len, eval_len=args.eval_len,
        device=device, label="FP16 KV",
    )
    results.append({"int4_count": -1, "label": "FP16 KV (reference)",
                    "avg_bit": 16.0, "ppl": res["ppl"], "n_tokens": res["n_tokens"]})
    logger.info(f"  FP16 KV PPL = {res['ppl']:.4f}")

    for n4 in int4_counts:
        logger.info(f"\n[ablation] INT4 层数 = {n4}")
        pmap = build_precision_map(sensitivity, n4, args.total_layers)
        avg_bit = sum(pmap.values()) / len(pmap)
        with open(f"{pmap_dir}/precision_map_int4_{n4}layers.json", "w") as f:
            json.dump({str(k): v for k, v in pmap.items()}, f, indent=2)
        logger.info(f"  precision_map: {n4}/{args.total_layers} INT4, 平均 {avg_bit:.3f} bit")

        if n4 == 0:
            cf = lambda: KIVIStyleQuantizedKVCache(nbits=2, group_size=64, residual_length=128)
            label = "Pure INT2 (uniform)"
        else:
            cf = lambda pm=pmap: AdaptiveKIVIStyleQuantizedKVCache(
                precision_map=pm, default_nbits=2,
                group_size=64, residual_length=128,
            )
            label = f"Adaptive {n4}-INT4 ({avg_bit:.2f}-bit)"

        gc.collect(); torch.cuda.empty_cache()
        try:
            res = compute_autoregressive_ppl(
                model, cf, samples,
                prefix_len=args.prefix_len, eval_len=args.eval_len,
                device=device, label=label,
            )
            results.append({
                "int4_count": n4, "label": label, "avg_bit": avg_bit,
                "ppl": res["ppl"], "mean_nll": res["mean_nll"],
                "n_tokens": res["n_tokens"], "elapsed_sec": res["elapsed_sec"],
                "per_sample_ppls": res["per_sample_ppls"],
            })
            logger.info(f"  → PPL = {res['ppl']:.4f}")
        except Exception as e:
            logger.error(f"  ❌ 失败: {e}")
            results.append({"int4_count": n4, "label": label, "avg_bit": avg_bit,
                            "error": str(e)[:300]})

    with open(f"{args.out_dir}/ablation_results.json", "w") as f:
        json.dump({"model": args.model_label, "prefix_len": args.prefix_len,
                   "eval_len": args.eval_len, "n_samples": args.n_samples,
                   "results": results}, f, indent=2)

    # 对比 markdown
    lines = [
        f"# Phase 6A.10c Adaptive 位宽消融（{args.model_label}）",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 模型：{args.model_label} | prefix={args.prefix_len}, eval={args.eval_len}, n={args.n_samples}",
        f"> 协议：自回归 PPL with KV cache（Phase 6A.8b 同协议）",
        "",
        "## 结果",
        "",
        "| INT4 层数 | 平均 bit | PPL | vs FP16 (Δ%) | vs Pure INT2 (Δ%) |",
        "| --- | --- | --- | --- | --- |",
    ]
    fp16_ppl = next((r["ppl"] for r in results if r["int4_count"] == -1), None)
    int2_ppl = next((r["ppl"] for r in results if r["int4_count"] == 0), None)
    for r in results:
        if "ppl" not in r:
            lines.append(f"| {r['int4_count']} | {r['avg_bit']:.2f} | ERR | — | — |")
            continue
        d_fp16 = f"{(r['ppl']/fp16_ppl - 1)*100:+.2f}%" if fp16_ppl else "—"
        d_int2 = f"{(r['ppl']/int2_ppl - 1)*100:+.2f}%" if int2_ppl else "—"
        lines.append(f"| {r['int4_count']} | {r['avg_bit']:.2f} | {r['ppl']:.4f} | {d_fp16} | {d_int2} |")
    lines.append("")
    lines += [
        "## 解读",
        "",
        "- 单调下降 = 更多 INT4 层 → 更低 PPL（量化误差减少）",
        "- 收益递减 = 边际效用变小 → 可找出性价比拐点",
        "- vs Pure INT2 (Δ%) 应为负值，绝对值越大说明 Adaptive 收益越大",
        "",
    ]
    with open(f"{args.out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    # RESULTS_README
    readme = f"""# Phase 6A.10c 结果说明：Adaptive 位宽消融 ({args.model_label})

## 作用

PLAN_v2 Exp-G：扫描 INT4 层数 {{ {", ".join(map(str, int4_counts))} }}，
按 Phase 5A 的敏感度排序选 top-N 层用 INT4，其余 INT2。验证：
1. PPL 是否随 INT4 层数单调下降（应该是）
2. 是否存在饱和点（平均 bit 增加但 PPL 改善变小）
3. 论文中"7 层 INT4"是否是性价比最佳选择

## 文件清单

| 文件 | 内容 |
|---|---|
| `comparison.md` | 主结果表 + 趋势解读 |
| `ablation_results.json` | 全数值（含 per_sample_ppls）|
| `precision_maps/precision_map_int4_<N>layers.json` | 4 种 precision_map 各自 |
| `RESULTS_README.md` | 本文件 |
"""
    with open(f"{args.out_dir}/RESULTS_README.md", "w") as f:
        f.write(readme)
    logger.info(f"[ablation] 完成: {args.out_dir}/")


if __name__ == "__main__":
    main()
