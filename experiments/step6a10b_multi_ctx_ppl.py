"""
Phase 6A.10b：多 ctx 自回归 PPL 扫描（PLAN_v2 Exp-B 质量侧）。

对每个 (prefix_len, eval_len) 组合，在 5 个配置下跑自回归 PPL。
默认扫描 ctx ∈ {512, 1024, 2048, 4096, 8192} → eval_len = 128 固定。

输出：results/phase6a10_planv2_overnight_<ts>/multi_ctx_ppl_<model>/
  ppl_results.json     每个 (ctx, config) 的 PPL
  comparison.md        多 ctx 对比表
  RESULTS_README.md    说明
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

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s %(levelname)s] %(message)s",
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--awq_model", required=True)
    parser.add_argument("--precision_map_file", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--prefix_lens", default="512,1024,2048,4096",
                        help="逗号分隔的 prefix_len 列表")
    parser.add_argument("--eval_len", type=int, default=128)
    parser.add_argument("--n_samples", type=int, default=10,
                        help="每个 ctx 的样本数（节省时间默认 10）")
    parser.add_argument("--model_label", default="qwen2-7b",
                        help="结果中显示的模型名")
    args = parser.parse_args()

    assert_single_gpu()
    os.makedirs(args.out_dir, exist_ok=True)

    prefix_lens = [int(x) for x in args.prefix_lens.split(",")]
    with open(args.precision_map_file) as f:
        raw = json.load(f)
    precision_map = {int(k): int(v) for k, v in raw.items()}
    avg_bit = sum(precision_map.values()) / len(precision_map)
    logger.info(f"[multi_ctx_ppl] precision_map: {len(precision_map)} 层, 平均 {avg_bit:.2f} bit")

    logger.info(f"[multi_ctx_ppl] 加载模型: {args.awq_model}")
    model, tokenizer = load_awq(args.awq_model)
    device = next(model.parameters()).device

    from quantization.kivi.cache import build_kv_quant_cache
    from quantization.kivi.fused_attention_v2 import (
        KIVIStyleQuantizedKVCache, AdaptiveKIVIStyleQuantizedKVCache,
    )
    configs = [
        ("awq_fp16kv", "FP16 KV", lambda: DynamicCache()),
        ("awq_hqq_kv2_axis1", "HQQ axis=1",
            lambda: build_kv_quant_cache(model.config,
                {"backend": "hqq", "nbits": 2, "axis_key": 1, "axis_value": 1,
                 "q_group_size": 64, "residual_length": 128})),
        ("awq_fused_int2_v2", "Fused INT2 v2",
            lambda: KIVIStyleQuantizedKVCache(nbits=2, group_size=64, residual_length=128)),
        ("awq_fused_adaptive_v2", "Fused Adaptive v2",
            lambda: AdaptiveKIVIStyleQuantizedKVCache(
                precision_map=precision_map, default_nbits=2,
                group_size=64, residual_length=128)),
    ]

    results = {}  # {prefix_len: {config: ppl_dict}}
    for plen in prefix_lens:
        logger.info(f"\n{'='*60}\n[ctx={plen}]\n{'='*60}")
        try:
            samples = load_eval_samples(tokenizer, args.n_samples, plen, args.eval_len)
        except Exception as e:
            logger.error(f"  采样失败 ctx={plen}: {e}")
            results[str(plen)] = {"error": str(e)[:200]}
            continue
        if len(samples) < args.n_samples:
            logger.warning(f"  ctx={plen} 只采到 {len(samples)} 样本（< {args.n_samples}）")

        ctx_results = {}
        for key, label, cf in configs:
            logger.info(f"  [ctx={plen}] {label}")
            gc.collect(); torch.cuda.empty_cache()
            try:
                res = compute_autoregressive_ppl(
                    model, cf, samples,
                    prefix_len=plen, eval_len=args.eval_len,
                    device=device, label=f"{label}/ctx{plen}",
                )
                res["config"] = key
                res["prefix_len"] = plen
                ctx_results[key] = res
                logger.info(f"    → PPL = {res['ppl']}  ({res['n_tokens']} tokens, {res['elapsed_sec']}s)")
            except Exception as e:
                logger.error(f"    ❌ {label} 失败: {e}")
                ctx_results[key] = {"error": str(e)[:300], "config": key}
        results[str(plen)] = ctx_results

    # 保存
    with open(f"{args.out_dir}/ppl_results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"[multi_ctx_ppl] ppl_results.json 已保存")

    # 对比 markdown
    lines = [
        f"# Phase 6A.10b 多 ctx 自回归 PPL（{args.model_label}）",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 模型：{args.model_label} | 单卡 | wikitext-2 test",
        f"> n_samples={args.n_samples}, eval_len={args.eval_len}",
        "",
        "## PPL 矩阵",
        "",
    ]
    cfg_keys = [k for k, _, _ in configs]
    cfg_labels = {k: l for k, l, _ in configs}
    header = "| ctx (prefix_len) | " + " | ".join(cfg_labels[k] for k in cfg_keys) + " |"
    sep    = "| --- | " + " | ".join("---" for _ in cfg_keys) + " |"
    lines += [header, sep]
    for plen in prefix_lens:
        row = [str(plen)]
        for k in cfg_keys:
            entry = results.get(str(plen), {}).get(k, {})
            ppl = entry.get("ppl", "ERR")
            row.append(f"{ppl:.3f}" if isinstance(ppl, float) else str(ppl))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # Adaptive vs INT2 trend
    lines += ["## Adaptive vs Fused INT2 v2（关键对比）", "",
              "| ctx | Fused INT2 PPL | Fused Adaptive PPL | Δ% (Adaptive lower better) |",
              "| --- | --- | --- | --- |"]
    for plen in prefix_lens:
        f2 = results.get(str(plen), {}).get("awq_fused_int2_v2", {}).get("ppl")
        fa = results.get(str(plen), {}).get("awq_fused_adaptive_v2", {}).get("ppl")
        if isinstance(f2, float) and isinstance(fa, float):
            delta = (fa/f2 - 1) * 100
            lines.append(f"| {plen} | {f2:.3f} | {fa:.3f} | {delta:+.2f}% |")
        else:
            lines.append(f"| {plen} | — | — | — |")
    lines.append("")

    with open(f"{args.out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    # RESULTS_README
    readme = f"""# Phase 6A.10b 结果说明：多 ctx 自回归 PPL ({args.model_label})

## 作用

PLAN_v2 Exp-B 质量侧扩展：6A.8b 只测了 prefix=1024 一个点的 PPL，本目录扫描
prefix_len ∈ {{ {", ".join(map(str, prefix_lens))} }}，eval_len = {args.eval_len}。

## 文件清单

| 文件 | 内容 |
|---|---|
| `comparison.md` | PPL 矩阵 + Adaptive vs Fused INT2 v2 关键对比 |
| `ppl_results.json` | {{prefix_len: {{config: ppl_dict}}}} 全数值 |
| `RESULTS_README.md` | 本文件 |

## 主张验证

如果 "Adaptive vs Fused INT2 (Δ%)" 在不同 ctx 下保持负值，说明 Adaptive 优势
**不依赖于上下文长度**，方法可推广到长上下文场景。
"""
    with open(f"{args.out_dir}/RESULTS_README.md", "w") as f:
        f.write(readme)
    logger.info(f"[multi_ctx_ppl] 完成: {args.out_dir}/")


if __name__ == "__main__":
    main()
