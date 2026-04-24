"""
Phase 6A.7：Fused KIVI v2 的 Oracle PPL 评测（验证 K-per-channel 修复）

与 6A.6 的差异
-------------
6A.6 用的是 v1 fused kernel（K/V 都沿 head_dim 分组），导致 K 离群通道污染同组
正常通道，PPL=1094 vs HQQ KV2=30，质量塌陷（详见 docs/phase6a6_quality_collapse.md）。

本阶段切到 v2（KIVIStyleQuantizedKVCache，K-per-channel + V-per-token）：
  - 同样 4 配置（FP16 KV / HQQ KV2 / Fused INT2 v2 / Fused Adaptive v2）
  - 同样 wikitext-2 prompts、强制等长 generation
  - 验证 v2 PPL 显著低于 v1，且 Adaptive 优于均匀 INT2

成功标准
--------
1. Fused INT2 v2 PPL ≤ HQQ KV2 PPL × 1.5（不再塌陷）
2. Fused Adaptive v2 PPL < Fused INT2 v2 PPL（INT4 层带来质量增益）
3. 配合 Phase 6A.5 系统数据，构成 PLAN_v2 Exp-A 证据闭环

目的
----
Phase 6A.5 已经证明了"系统侧"主张：Fused Adaptive 与 Fused INT2 的 tps/mem 差距 ≤2.1%。
本阶段要补"质量侧"证据：在与 6A.5 完全一致的 4 个配置下，用 oracle PPL 量化生成质量，
确认 Fused Adaptive 在质量上显著优于 Fused INT2 → 完整闭合"系统对等 + 质量更优"主张。

与 step5d_gen_quality.py 的差异
--------------------------------
1. 包含 **Fused** 配置（Fused INT2 / Fused Adaptive），不只是 HQQ 路径。
2. 强制 **单卡**（CUDA_VISIBLE_DEVICES=0）以与 6A.5 系统数据可对照。
3. min_new_tokens=gen_len 强制等长生成，与 6A.5 measurement 协议一致。
4. 模型 4 次重复加载（每个 fused 配置一次，因为 patch 是粘性的）→ 加 oracle 1 次 = 5 次。

评分约定
--------
- Generator：AWQ Qwen2-7B + 各种 KV cache 配置
- Oracle：AWQ Qwen2-7B + DynamicCache（FP16 KV，无量化）
- 即 "AWQ-as-oracle"：固定权重侧，单独测 KV 量化引入的分布偏移
- 此约定与 step5d 一致，差异完全归因于 KV 量化策略

输出
----
results/phase6a6_fused_oracle_ppl_qwen2-7b_<ts>/
  generations/
    awq_fp16kv_ctx{N}.json         — 各配置生成的 token id（n_samples × gen_len）
    awq_hqq_kv2_ctx{N}.json
    awq_fused_int2_ctx{N}.json
    awq_fused_adaptive_ctx{N}.json
  oracle_scores.json                — 各配置 × ctx 的 oracle PPL（mean / per-sample）
  comparison.md                     — 人类可读对比报告
  RESULTS_README.md                 — 结果文件用途说明（自动生成）

用法
----
  CUDA_VISIBLE_DEVICES=0 python experiments/step6a6_fused_oracle_ppl.py \\
      --precision_map_file results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json \\
      --n_samples 20 --context_lengths 2048 8192
"""

import argparse
import gc
import json
import logging
import math
import os
import sys
import time
from datetime import datetime

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))

from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 单卡断言 + 模型加载
# ---------------------------------------------------------------------------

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


def free_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------

def load_eval_samples(tokenizer, n_samples: int, context_len: int, gen_len: int):
    """从 wikitext-2 test 集截取 n_samples 个 context_len token 的 chunk。"""
    chunk_size = context_len + gen_len
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    all_ids = tokenizer.encode(text, add_special_tokens=False)
    samples = []
    for i in range(0, len(all_ids) - chunk_size + 1, chunk_size):
        chunk = all_ids[i : i + chunk_size]
        if len(chunk) == chunk_size:
            samples.append(chunk[:context_len])
        if len(samples) >= n_samples:
            break
    logger.info(f"  wikitext-2 ctx={context_len}: 取 {len(samples)} 个样本")
    return samples


# ---------------------------------------------------------------------------
# 生成（强制等长）
# ---------------------------------------------------------------------------

def generate_for_config(model, samples: list, gen_len: int, device, label: str) -> list:
    """对每个样本调用 model.generate() 强制生成 gen_len 个 token。"""
    out = []
    eos_count = 0
    t0 = time.perf_counter()
    for i, ctx_ids in enumerate(samples):
        input_ids = torch.tensor([ctx_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            res = model.generate(
                input_ids,
                max_new_tokens=gen_len,
                min_new_tokens=gen_len,           # 强制等长
                do_sample=False,
                use_cache=True,
                pad_token_id=getattr(model.config, "eos_token_id", 0),
            )
        gen = res[0, len(ctx_ids):].tolist()
        if len(gen) < gen_len:
            eos_count += 1
        out.append(gen)
        if (i + 1) % 5 == 0 or i == len(samples) - 1:
            avg_len = sum(len(g) for g in out) / len(out)
            logger.info(f"  [{label}] {i+1}/{len(samples)}  avg_gen_len={avg_len:.1f}")
    logger.info(f"  [{label}] 耗时 {time.perf_counter() - t0:.1f}s  EOS_short={eos_count}")
    return out


# ---------------------------------------------------------------------------
# Oracle 评分
# ---------------------------------------------------------------------------

def score_with_oracle(oracle_model, samples: list, generations: list, device) -> dict:
    """用 oracle 模型对 (ctx + gen) 序列做 teacher-forcing，取 gen 部分 NLL。"""
    total_nll = 0.0
    total_tokens = 0
    per_sample_ppls = []
    t0 = time.perf_counter()

    for ctx, gen in zip(samples, generations):
        if len(gen) == 0:
            per_sample_ppls.append(float("inf"))
            continue
        ctx_len = len(ctx)
        gen_len = len(gen)
        full_ids = torch.tensor([ctx + gen], dtype=torch.long, device=device)
        with torch.no_grad():
            out = oracle_model(full_ids, use_cache=False)
        logits = out.logits[0]

        sample_nll = 0.0
        for j, tid in enumerate(gen):
            pos = ctx_len + j - 1
            nll = -F.log_softmax(logits[pos].float(), dim=-1)[tid].item()
            sample_nll += nll

        per_sample_ppls.append(round(math.exp(sample_nll / gen_len), 4))
        total_nll += sample_nll
        total_tokens += gen_len
        del full_ids, out, logits
        torch.cuda.empty_cache()

    overall_ppl = math.exp(total_nll / total_tokens) if total_tokens > 0 else float("inf")
    return {
        "oracle_ppl": round(overall_ppl, 4),
        "n_samples": len(samples),
        "total_tokens": total_tokens,
        "per_sample_ppls": per_sample_ppls,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------

def build_report(scores: dict, ctx_lengths: list, n_samples: int, gen_len: int) -> str:
    cfg_order = [
        ("awq_fp16kv",         "AWQ + FP16 KV (oracle 自身 ≈ 下界)"),
        ("awq_hqq_kv2",        "AWQ + HQQ KV2 (Phase 4 baseline)"),
        ("awq_fused_int2",     "AWQ + Fused INT2 v2 (KIVI K-per-channel)"),
        ("awq_fused_adaptive", "AWQ + Fused Adaptive 2.5-bit v2 (本论文方法)"),
    ]
    lines = [
        "# Phase 6A.7 结果：Fused KIVI v2 的 Oracle PPL 评测",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 模型：Qwen2-7B AWQ | 单卡 RTX 4090 | 数据：wikitext-2 test",
        f"> n_samples={n_samples}  gen_len={gen_len}  强制 min_new_tokens=gen_len",
        "",
        "## 评分约定",
        "- **Generator**：AWQ + 各种 KV cache 配置（4 个）",
        "- **Oracle**：AWQ + DynamicCache（FP16 KV，无 KV 量化）",
        "- Oracle PPL 越低 → 生成 token 越接近 AWQ 自然分布 → KV 量化噪声越小",
        "",
    ]

    for ctx in ctx_lengths:
        lines.append(f"## context = {ctx}")
        lines.append("")
        lines.append("| 配置 | Oracle PPL | vs FP16 KV (Δ) | vs HQQ KV2 (Δ%) | vs Fused INT2 (Δ%) |")
        lines.append("| --- | --- | --- | --- | --- |")
        fp16_ppl = scores.get("awq_fp16kv", {}).get(str(ctx), {}).get("oracle_ppl")
        hqq_ppl  = scores.get("awq_hqq_kv2", {}).get(str(ctx), {}).get("oracle_ppl")
        f2_ppl   = scores.get("awq_fused_int2", {}).get(str(ctx), {}).get("oracle_ppl")
        for key, label in cfg_order:
            entry = scores.get(key, {}).get(str(ctx))
            if not entry:
                lines.append(f"| {label} | — | — | — | — |")
                continue
            ppl = entry["oracle_ppl"]
            d_fp16 = f"{ppl - fp16_ppl:+.3f}" if fp16_ppl else "—"
            d_hqq  = f"{(ppl/hqq_ppl - 1)*100:+.1f}%" if hqq_ppl else "—"
            d_f2   = f"{(ppl/f2_ppl  - 1)*100:+.1f}%" if f2_ppl else "—"
            lines.append(f"| {label} | {ppl} | {d_fp16} | {d_hqq} | {d_f2} |")
        lines.append("")

        # 关键判断：Fused Adaptive vs Fused INT2
        adp = scores.get("awq_fused_adaptive", {}).get(str(ctx), {}).get("oracle_ppl")
        f2  = f2_ppl
        if adp and f2:
            delta_pct = (f2 - adp) / f2 * 100
            if delta_pct >= 25:
                verdict = f"✅ Fused Adaptive PPL 比 Fused INT2 低 **{delta_pct:.1f}%**，达成 PLAN_v2 目标 (≥25%)"
            elif delta_pct >= 10:
                verdict = f"⚠ Fused Adaptive PPL 比 Fused INT2 低 {delta_pct:.1f}%，方向正确但未达 25% 目标"
            elif delta_pct > 0:
                verdict = f"⚠ Fused Adaptive 仅微弱占优 ({delta_pct:.1f}%)，主张需要更多证据"
            else:
                verdict = f"❌ Fused Adaptive PPL ({adp}) 未优于 Fused INT2 ({f2})，主张不成立"
            lines.append(f"> **结论 ctx={ctx}**：{verdict}")
            lines.append("")

    return "\n".join(lines)


def write_results_readme(out_dir: str, ctx_lengths: list, n_samples: int, gen_len: int):
    """在结果目录写一个 README，说明每个文件的用途。"""
    md = f"""# 结果目录说明：Phase 6A.6 Fused Oracle PPL

> 实验：在与 Phase 6A.5 完全一致的 4 配置下，量化"质量侧"差距。
> ctx_lengths = {ctx_lengths} | n_samples = {n_samples} | gen_len = {gen_len}

## 文件清单

| 文件 / 目录 | 用途 |
|---|---|
| `comparison.md` | **主结果**：4 配置的 Oracle PPL 对比，含与 Fused INT2 的相对差 |
| `oracle_scores.json` | 全部数值结果（mean PPL + per-sample PPL + 耗时）|
| `generations/awq_<config>_ctx<N>.json` | 各配置实际生成的 token id（每个 entry 是 list[int]，长度=gen_len）|
| `RESULTS_README.md` | 本文件 |

## 怎么读这个结果

1. 看 `comparison.md` 里每个 ctx 表格最后一行的 **结论**：
   - ✅：Fused Adaptive 比 Fused INT2 PPL 显著低（≥25%）→ **PLAN_v2 主线闭合**
   - ⚠：方向正确但未达 25%，仍可写论文，结论需弱化
   - ❌：Adaptive 不优于 INT2 → 方法重新设计

2. 关键一列是 **vs Fused INT2 (Δ%)**：负值越大越好。
   - 这一列直接对应论文主张："相近系统开销下，自适应支持更激进低比特"

3. **vs FP16 KV (Δ)**：与不量化 KV 的差距，看量化引入的总损失。

4. **vs HQQ KV2 (Δ%)**：与旧 baseline 的相对差，确认 Fused 路径质量与 HQQ 路径相当
   （二者本质都是均匀 INT2，PPL 应接近；Fused 的优势在系统侧）。

## 与其他实验的对照

| 实验 | 数据 | 关系 |
|---|---|---|
| Phase 6A.5 (`phase6a5_singlecard_fixed_*`)  | tps / mem / latency | 系统侧证据 |
| **Phase 6A.6（本目录）** | Oracle PPL | 质量侧证据 |
| 二者结合 | (tps, PPL) Pareto 点 | PLAN_v2 Exp-A 主图 |

两个实验用相同的模型（AWQ Qwen2-7B）、相同的单卡、相同的强制等长生成协议，
配置定义 1:1 对应。可以把 6A.5 的 tps 直接配对 6A.6 的 PPL 画 Pareto 散点图。
"""
    with open(os.path.join(out_dir, "RESULTS_README.md"), "w") as f:
        f.write(md)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--awq_model", default="models/qwen2-7b-awq")
    parser.add_argument("--precision_map_file", required=True)
    parser.add_argument("--n_samples",  type=int, default=20)
    parser.add_argument("--gen_len",    type=int, default=128)
    parser.add_argument("--context_lengths", type=int, nargs="+", default=[2048, 8192])
    parser.add_argument("--quick", action="store_true",
                        help="冒烟：n_samples=3, ctx=[2048]")
    args = parser.parse_args()

    if args.quick:
        args.n_samples = 3
        args.context_lengths = [2048]

    assert_single_gpu()

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = f"results/phase6a7_kivi_v2_oracle_ppl_qwen2-7b_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    gen_dir = os.path.join(out_dir, "generations")
    os.makedirs(gen_dir, exist_ok=True)
    logger.info(f"输出目录: {out_dir}")
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # 加载 precision map
    with open(args.precision_map_file) as f:
        raw = json.load(f)
    precision_map = {int(k): int(v) for k, v in raw.items()}
    n4 = sum(1 for v in precision_map.values() if v == 4)
    avg_bit = sum(precision_map.values()) / len(precision_map)
    logger.info(f"precision_map: {len(precision_map)} 层, INT4={n4}, 平均 {avg_bit:.2f} bit")

    # 一次性准备样本（同一份给所有配置，确保可比）
    tokenizer_for_samples = AutoTokenizer.from_pretrained(args.awq_model, trust_remote_code=True)
    samples_per_ctx = {}
    for ctx in args.context_lengths:
        samples_per_ctx[ctx] = load_eval_samples(tokenizer_for_samples, args.n_samples, ctx, args.gen_len)

    # 配置列表（顺序与 step6a5 一致）
    configs = [
        ("awq_fp16kv",         "FP16 KV",            "no_patch"),
        ("awq_hqq_kv2",        "HQQ KV2",            "hqq_kv2"),
        ("awq_fused_int2",     "Fused INT2",         "fused_int2"),
        ("awq_fused_adaptive", "Fused Adaptive 2.5", "fused_adaptive"),
    ]

    # ===== Phase 1: 各配置生成样本 =====
    all_generations = {}   # {key: {ctx: list[list[int]]}}
    for key, label, mode in configs:
        logger.info("\n" + "="*60)
        logger.info(f"[GEN] {label}")
        logger.info("="*60)
        model, tokenizer = load_awq(args.awq_model)
        device = next(model.parameters()).device

        if mode == "hqq_kv2":
            from quantization.kivi.patch import patch_model_for_kv_quant
            patch_model_for_kv_quant(model, {"backend": "hqq", "nbits": 2,
                                              "group_size": 64, "residual_length": 128})
        elif mode == "fused_int2":
            from quantization.kivi.patch import patch_model_for_fused_kv_v2
            patch_model_for_fused_kv_v2(model, nbits=2, group_size=64, residual_length=128)
        elif mode == "fused_adaptive":
            from quantization.kivi.patch import patch_model_for_adaptive_fused_kv_v2
            patch_model_for_adaptive_fused_kv_v2(
                model, precision_map=precision_map,
                group_size=64, residual_length=128, default_nbits=2,
            )
        # mode == "no_patch": FP16 KV 直接用 DynamicCache（model.generate 默认）

        per_ctx_gen = {}
        for ctx in args.context_lengths:
            logger.info(f"  --- ctx={ctx} ---")
            gens = generate_for_config(model, samples_per_ctx[ctx], args.gen_len, device, f"{label}/ctx{ctx}")
            per_ctx_gen[ctx] = gens
            with open(os.path.join(gen_dir, f"{key}_ctx{ctx}.json"), "w") as f:
                json.dump(gens, f)
        all_generations[key] = per_ctx_gen
        free_model(model)

    # ===== Phase 2: Oracle 评分（AWQ unpatched + DynamicCache）=====
    logger.info("\n" + "="*60)
    logger.info("[ORACLE] 加载未 patch 的 AWQ 作为 oracle (= awq_fp16kv 配置)")
    logger.info("="*60)
    oracle, _ = load_awq(args.awq_model)
    device = next(oracle.parameters()).device

    scores = {}  # {key: {str(ctx): score_dict}}
    for key, label, _ in configs:
        scores[key] = {}
        for ctx in args.context_lengths:
            logger.info(f"\n  [SCORE] {label}  ctx={ctx}")
            sc = score_with_oracle(oracle, samples_per_ctx[ctx], all_generations[key][ctx], device)
            sc["config"] = key
            sc["context_len"] = ctx
            scores[key][str(ctx)] = sc
            logger.info(f"    oracle_ppl = {sc['oracle_ppl']}  ({sc['total_tokens']} tokens, {sc['elapsed_sec']}s)")
    free_model(oracle)

    # ===== Phase 3: 保存 + 报告 =====
    with open(os.path.join(out_dir, "oracle_scores.json"), "w") as f:
        json.dump(scores, f, indent=2)
    report = build_report(scores, args.context_lengths, args.n_samples, args.gen_len)
    with open(os.path.join(out_dir, "comparison.md"), "w") as f:
        f.write(report)
    write_results_readme(out_dir, args.context_lengths, args.n_samples, args.gen_len)

    logger.info(f"\n✓ 完成：{out_dir}/")
    # 控制台打印关键结论
    logger.info("\n=== Oracle PPL 汇总 ===")
    for ctx in args.context_lengths:
        line = f"ctx={ctx}: "
        for key, label, _ in configs:
            ppl = scores[key].get(str(ctx), {}).get("oracle_ppl", "?")
            line += f"{label}={ppl}  "
        logger.info("  " + line)


if __name__ == "__main__":
    main()
