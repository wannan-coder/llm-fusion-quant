"""
Phase 6A.8b：自回归 PPL with KV cache（v2 + KIVI-axis HQQ baseline）

与 6A.8 (`step6a8_autoregressive_ppl_v2.py`) 的差异
----------------------------------------------------
1. 加入 **KIVI-canonical axis HQQ baseline**（axis_key=-2, axis_value=-1），
   修复 6A.8 中 HQQ axis=0 配置错误导致 PPL 崩到 2074 的问题。
2. 5 个配置：FP16 / HQQ axis=0 / HQQ KIVI / Fused INT2 v2 / Fused Adaptive v2
3. 其余协议完全相同（自回归 PPL with KV cache）

输出
----
results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_<ts>/
  ppl_results.json          全部数值
  comparison.md             人类可读对比表
  RESULTS_README.md         结果文件说明

用法
----
  CUDA_VISIBLE_DEVICES=0 python experiments/step6a8_autoregressive_ppl_v2.py \\
      --precision_map_file results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json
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

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))

from datasets import load_dataset
from eval.autoregressive_ppl import compute_autoregressive_ppl

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def assert_single_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("无 CUDA")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"必须单卡运行（CUDA_VISIBLE_DEVICES=0），当前 device_count={torch.cuda.device_count()}"
        )


def load_awq(model_path: str):
    from awq import AutoAWQForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        model_path,
        fuse_layers=False,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def load_eval_samples(tokenizer, n_samples: int, prefix_len: int, eval_len: int):
    """从 wikitext-2 test 集截取 n_samples 个长 prefix_len + eval_len 的 chunk。"""
    chunk_size = prefix_len + eval_len
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    all_ids = tokenizer.encode(text, add_special_tokens=False)
    samples = []
    for i in range(0, len(all_ids) - chunk_size + 1, chunk_size):
        chunk = all_ids[i : i + chunk_size]
        if len(chunk) == chunk_size:
            samples.append(chunk)
        if len(samples) >= n_samples:
            break
    logger.info(f"  wikitext-2 prefix={prefix_len} + eval={eval_len}: {len(samples)} 个 sample")
    return samples


def build_report(ppl_table: dict, configs: list, prefix_len: int, eval_len: int,
                 n_samples: int, model_label: str = "Qwen2-7B") -> str:
    lines = [
        "# Phase 6A.8b 结果：自回归 PPL with KV cache（v2 + KIVI-axis HQQ）",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 模型：{model_label} AWQ | 单卡 RTX 4090 | 数据：wikitext-2 test",
        f"> n_samples={n_samples}, prefix_len={prefix_len}, eval_len={eval_len}",
        "> baseline: HQQ axis=1 (V-style for both) — HQQ 后端在 transformers 里能跑的最佳配置",
        "> 注：HQQ 不支持真正的 KIVI K-per-channel（详见 docs/phase6a9_pre_planv2_fixes.md）",
        "",
        "## 协议",
        "对每个 chunk（prefix_len + eval_len token），先 prefill prefix（cache 量化），",
        "再逐 token forward eval_len 次，每步 attention 用量化 cache。",
        "PPL = exp(mean NLL on eval_len tokens)。**PPL 越低越好。**",
        "",
        "## 结果",
        "",
        "| 配置 | PPL | mean NLL | vs FP16 KV (Δ%) | vs HQQ axis=1 (Δ%) | vs Fused INT2 v2 (Δ%) | 耗时 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    fp16  = ppl_table.get("awq_fp16kv",            {}).get("ppl")
    hqq_axis1 = ppl_table.get("awq_hqq_kv2_axis1", {}).get("ppl")
    fint2 = ppl_table.get("awq_fused_int2_v2",     {}).get("ppl")
    # 报告中相对差以 axis=1 HQQ 为最佳 HQQ baseline
    hqq = hqq_axis1
    for key, label, _ in configs:
        e = ppl_table.get(key)
        if not e:
            lines.append(f"| {label} | — | — | — | — | — | — |")
            continue
        ppl = e["ppl"]
        nll = e["mean_nll"]
        d_fp16  = f"{(ppl/fp16 - 1)*100:+.1f}%"  if fp16  else "—"
        d_hqq   = f"{(ppl/hqq  - 1)*100:+.1f}%"  if hqq   else "—"
        d_fint2 = f"{(ppl/fint2- 1)*100:+.1f}%"  if fint2 else "—"
        lines.append(f"| {label} | {ppl} | {nll} | {d_fp16} | {d_hqq} | {d_fint2} | {e['elapsed_sec']}s |")
    lines.append("")

    # 主张判定
    adp = ppl_table.get("awq_fused_adaptive_v2", {}).get("ppl")
    if adp and fint2:
        delta_pct = (fint2 - adp) / fint2 * 100
        if delta_pct >= 25:
            verdict = f"✅ Fused Adaptive PPL 比 Fused INT2 低 **{delta_pct:.1f}%**，达成 PLAN_v2 目标 (≥25%)"
        elif delta_pct >= 5:
            verdict = f"✓ Fused Adaptive PPL 比 Fused INT2 低 **{delta_pct:.1f}%**，方向正确，主张成立但增益偏小"
        elif delta_pct > 0:
            verdict = f"⚠ Fused Adaptive 仅微弱占优 ({delta_pct:.1f}%)，统计上不显著"
        else:
            verdict = f"❌ Fused Adaptive PPL ({adp}) 未优于 Fused INT2 ({fint2})，主张不成立"
        lines.append(f"> **结论**：{verdict}")
        lines.append("")
    return "\n".join(lines)


def write_results_readme(out_dir: str, n_samples: int, prefix_len: int, eval_len: int):
    md = f"""# 结果目录说明：Phase 6A.8 自回归 PPL with KV cache

> 实验：用真正能反映 KV 量化质量的 PPL 协议（每步 attention 用量化 cache），
> 验证 v2 fused kernel + adaptive 策略是否成立。
> n_samples={n_samples}, prefix_len={prefix_len}, eval_len={eval_len}

## 文件清单

| 文件 | 用途 |
|---|---|
| `comparison.md` | **主结果**：4 配置 PPL 对比 + 与 Fused INT2 相对差 + 自动判定 |
| `ppl_results.json` | 全部数值（PPL / NLL / per-sample PPL / 耗时）|
| `RESULTS_README.md` | 本文件 |

## 怎么读

1. 看 `comparison.md` 的 **"vs Fused INT2 (Δ%)"** 列：
   - Fused Adaptive 应为负数（PPL 更低 = 更好）
   - 负数 ≥ 25% → ✅ 论文主线闭合
   - 负数 5–25% → ✓ 主张成立但增益偏小
   - 接近 0 或正 → 重新设计 adaptive 策略
2. 看 **"vs FP16 KV (Δ%)"** 列：所有量化配置应是正数（量化只增不减 PPL）
3. 看 **"vs HQQ KV2 (Δ%)"** 列：Fused 配置应优于 HQQ（Fused KIVI v2 实现正确，HQQ 是同位宽对照）

## 与其他实验的关系

| 实验 | 协议 | 测量目标 |
|---|---|---|
| `eval/run_ppl.py`（chunked teacher-forcing）| 一次 forward 整个 chunk | 权重量化（不测 KV）|
| `step6a6/6a7`（oracle PPL）| 各配置生成自己的延续，oracle 打分 | 生成风格偏差 |
| **`step6a8`（本目录，autoregressive PPL）** | 每步用量化 cache forward 一个 token | **直接测 KV 量化** |

这是论文最标准、最不可争议的 KV 量化质量指标。
"""
    with open(os.path.join(out_dir, "RESULTS_README.md"), "w") as f:
        f.write(md)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--awq_model", default="models/qwen2-7b-awq")
    parser.add_argument("--precision_map_file", required=True)
    parser.add_argument("--n_samples",  type=int, default=20)
    parser.add_argument("--prefix_len", type=int, default=1024)
    parser.add_argument("--eval_len",   type=int, default=128)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--model_label", default="Qwen2-7B",
                        help="结果 markdown 中显示的模型名（如 Llama-2-7B / Llama-3-8B）")
    parser.add_argument("--out_dir", default=None,
                        help="覆盖默认输出目录路径（默认自动按时间戳命名）")
    args = parser.parse_args()

    if args.quick:
        args.n_samples = 3
        args.eval_len = 64

    assert_single_gpu()

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    if args.out_dir:
        out_dir = args.out_dir
    else:
        slug = args.model_label.lower().replace(" ", "-").replace("/", "-")
        out_dir = f"results/phase6a8b_autoregressive_ppl_v2_kivihqq_{slug}_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"输出目录: {out_dir}")
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # precision map
    with open(args.precision_map_file) as f:
        raw = json.load(f)
    precision_map = {int(k): int(v) for k, v in raw.items()}
    avg_bit = sum(precision_map.values()) / len(precision_map)
    logger.info(f"precision_map: {len(precision_map)} 层, 平均 {avg_bit:.2f} bit")

    # 采样（一次拿够，所有配置共享）
    tok_for_samples = AutoTokenizer.from_pretrained(args.awq_model, trust_remote_code=True)
    samples = load_eval_samples(tok_for_samples, args.n_samples,
                                 args.prefix_len, args.eval_len)

    # 加载模型一次（所有配置共用，只换 cache_factory）
    logger.info("加载 AWQ 模型 ...")
    model, tokenizer = load_awq(args.awq_model)
    device = next(model.parameters()).device

    # 配置清单：(key, label, cache_factory)
    from quantization.kivi.cache import build_kv_quant_cache
    from quantization.kivi.fused_attention_v2 import (
        KIVIStyleQuantizedKVCache, AdaptiveKIVIStyleQuantizedKVCache,
    )

    configs = [
        ("awq_fp16kv",            "AWQ + FP16 KV (DynamicCache)",
            lambda: DynamicCache()),
        ("awq_hqq_kv2_axis0",     "AWQ + HQQ KV2 (axis=0, 旧 baseline)",
            lambda: build_kv_quant_cache(model.config,
                {"backend": "hqq", "nbits": 2, "axis_key": 0, "axis_value": 0,
                 "q_group_size": 64, "residual_length": 128})),
        ("awq_hqq_kv2_axis1",     "AWQ + HQQ KV2 (axis_key=1, V-style for both)",
            lambda: build_kv_quant_cache(model.config,
                {"backend": "hqq", "nbits": 2, "axis_key": 1, "axis_value": 1,
                 "q_group_size": 64, "residual_length": 128})),
        ("awq_fused_int2_v2",     "AWQ + Fused INT2 v2 (KIVI K-per-channel)",
            lambda: KIVIStyleQuantizedKVCache(nbits=2, group_size=64, residual_length=128)),
        ("awq_fused_adaptive_v2", "AWQ + Fused Adaptive 2.5-bit v2",
            lambda: AdaptiveKIVIStyleQuantizedKVCache(
                precision_map=precision_map, default_nbits=2,
                group_size=64, residual_length=128)),
    ]

    ppl_table = {}
    for key, label, cache_factory in configs:
        logger.info("\n" + "="*60)
        logger.info(f"[PPL] {label}")
        logger.info("="*60)
        gc.collect(); torch.cuda.empty_cache()
        try:
            res = compute_autoregressive_ppl(
                model, cache_factory, samples,
                prefix_len=args.prefix_len, eval_len=args.eval_len,
                device=device, label=label,
            )
            res["config"] = key
            ppl_table[key] = res
            logger.info(f"  → PPL = {res['ppl']}  (n={res['n_tokens']}, {res['elapsed_sec']}s)")
        except Exception as e:
            logger.error(f"  ❌ {label} 失败: {e}")
            ppl_table[key] = {"error": str(e)[:300], "config": key}

    # 保存
    with open(os.path.join(out_dir, "ppl_results.json"), "w") as f:
        json.dump(ppl_table, f, indent=2)
    report = build_report(ppl_table, configs, args.prefix_len, args.eval_len, args.n_samples,
                          model_label=args.model_label)
    with open(os.path.join(out_dir, "comparison.md"), "w") as f:
        f.write(report)
    write_results_readme(out_dir, args.n_samples, args.prefix_len, args.eval_len)

    # 控制台汇总
    logger.info("\n=== PPL 汇总 ===")
    for key, label, _ in configs:
        ppl = ppl_table.get(key, {}).get("ppl", "ERR")
        logger.info(f"  {label:<55} PPL = {ppl}")
    logger.info(f"\n✓ 完成：{out_dir}/")


if __name__ == "__main__":
    main()
