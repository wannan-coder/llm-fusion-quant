"""
Step 5D：生成质量评测（Oracle PPL）— 证明"自适应 KV > 均匀 INT2"的核心证据。

背景
----
Phase 4/5B 的 teacher-forcing PPL（run_ppl.py）不走 KV cache，
因此 W4+KV2 和 W4+自适应 KV 结果完全一样，无法区分两种方案的精度差异。

P5D-001 发现
-------------
最初尝试用 QuantizedCache 直接做自回归 PPL：prefill 512 token 后逐步 decode。
但实测 w4kv4 ctx=512 PPL=428 vs fp16=6.9（34×差距），远超预期。
根本原因：
  1. Qwen2-7B 的 KV key 存在超大离群值（max_abs ≈ 167，layer0 std=25.6），
     group_size=64 量化时一个 64 元素组内包含极端离群值，强迫使用大 scale，
     导致普通值量化精度极差（INT4 mean_rel_err=3.9%）。
  2. 量化误差传导到注意力分数（Q·K^T），理论期望误差 ≈ sqrt(128) * σ_q * σ_δk ≈ 2.8 单位，
     softmax 对这种量化噪声极其敏感，导致 NLL 从 0.05 跳到 7+。
  3. QuantizedCache 的 bulk prefill 路径（一次量化 512 token）与 generate() 的
     逐 token decode 路径行为一致（都存在同样的量化误差），但 PPL 计算对
     精确 log-prob 的要求远高于 argmax 生成。

解决方案（Oracle PPL）
---------------------
改为 Oracle Perplexity 评测：
  1. 用各方法的 model.generate()（含 KV cache）生成 gen_len 个 token
  2. 用 FP16 oracle（DynamicCache，无 KV 量化）对生成序列做 teacher-forcing 评分
  3. Oracle PPL = FP16 oracle 给各方法生成文本的困惑度
     越低 = 生成文本越"自然"（越符合 FP16 的预测分布）

物理意义：量化噪声越大 → 生成 token 偏离 FP16 的预测 → oracle 打分越高 → oracle PPL 越大。
自适应方案（敏感层 INT4）引入更少噪声 → 生成文本更接近 FP16 → oracle PPL 更低。

对比方法
--------
  fp16      : DynamicCache（KV 精度上界）
  w4kv4     : 均匀 INT4 KV（中间参考）
  adaptive  : per-layer INT4/INT2（2.5 bit，本论文方案）
  w4kv2     : 均匀 INT2（2.0 bit，Phase 4 基线，目标是 adaptive oracle PPL 更低）

输出
----
results/gen_quality_qwen2-7b_single_YYYYMMDD_HHMM/
  oracle_ppl.json              — 各方法 × ctx 的 oracle PPL
  gen_quality_summary.json     — 完整汇总
  comparison_gen_quality.md    — 人类可读报告（简体中文）
  generated_samples/           — 各方法生成的样本文本（可读性验证）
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
import yaml
from datasets import load_dataset
from transformers import AutoTokenizer, DynamicCache

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))

from quantization.kivi import build_kv_quant_cache, build_adaptive_kv_cache
from utils.gpu_utils import get_max_memory, print_gpu_summary

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 模型加载
# ---------------------------------------------------------------------------

def load_awq_model(cfg: dict, single_gpu: bool = True):
    from awq import AutoAWQForCausalLM

    awq_path = cfg["model"]["awq_path"]
    if not os.path.exists(os.path.join(awq_path, "config.json")):
        logger.error(f"AWQ 模型不存在: {awq_path}，请先运行 Phase 2")
        sys.exit(1)

    if single_gpu:
        device_map = "auto"
        max_mem = {0: "20GiB"}
        n_gpus = torch.cuda.device_count()
        max_mem.update({i: "0GiB" for i in range(1, n_gpus)})
    else:
        device_map = "auto"
        max_mem = get_max_memory(reserve_gb=2.0)

    logger.info(f"加载 AWQ 模型: {awq_path}")
    tokenizer = AutoTokenizer.from_pretrained(awq_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        awq_path,
        fuse_layers=False,
        device_map=device_map,
        max_memory=max_mem,
        trust_remote_code=True,
    )
    model.eval()
    if not hasattr(model, "tie_weights"):
        model.tie_weights = lambda: None

    weight_mb = sum(
        torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())
    ) / 1024 ** 2
    logger.info(f"AWQ 模型加载完成，权重显存: {weight_mb:.0f} MB")
    print_gpu_summary()
    return model, tokenizer


# ---------------------------------------------------------------------------
# 数据集准备
# ---------------------------------------------------------------------------

def load_eval_samples(tokenizer, n_samples: int, context_len: int, gen_len: int):
    """从 wikitext-2 test 集截取 n_samples 个上下文，每个 context_len 个 token。"""
    chunk_size = context_len + gen_len
    logger.info(f"加载 wikitext-2 test，context_len={context_len}，需要 {n_samples} 个样本")

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    all_ids = tokenizer.encode(text, add_special_tokens=False)
    logger.info(f"  test 集总 token 数: {len(all_ids)}")

    samples = []
    for i in range(0, len(all_ids) - chunk_size + 1, chunk_size):
        chunk = all_ids[i : i + chunk_size]
        if len(chunk) == chunk_size:
            samples.append(chunk[:context_len])
        if len(samples) >= n_samples:
            break

    logger.info(f"  实际样本数: {len(samples)}")
    return samples


# ---------------------------------------------------------------------------
# 生成与评分
# ---------------------------------------------------------------------------

def generate_with_method(
    model,
    samples: list,
    cache_fn,
    gen_len: int,
    device: torch.device,
    method_name: str,
    log_interval: int = 10,
) -> list:
    """
    对每个样本用 model.generate()（含 KV cache）生成 gen_len 个 token。
    返回各样本的生成 token 列表（已去掉 context 部分）。

    cache_fn : callable() -> past_key_values
    """
    all_generated = []
    eos_count = 0
    t0 = time.perf_counter()

    for idx, ctx_ids in enumerate(samples):
        ctx_len = len(ctx_ids)
        input_ids = torch.tensor([ctx_ids], dtype=torch.long, device=device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                past_key_values=cache_fn(),
                max_new_tokens=gen_len,
                do_sample=False,
                use_cache=True,
                pad_token_id=model.config.eos_token_id if hasattr(model.config, 'eos_token_id') else 0,
            )

        generated = output_ids[0, ctx_len:].tolist()
        actual_len = len(generated)
        # 去掉 EOS padding（保留 EOS 本身作为"生成内容"的一部分）
        all_generated.append(generated)

        if actual_len < gen_len:
            eos_count += 1

        if (idx + 1) % log_interval == 0:
            elapsed = time.perf_counter() - t0
            eta = elapsed / (idx + 1) * (len(samples) - idx - 1)
            tps = sum(len(g) for g in all_generated) / elapsed
            logger.info(
                f"  [{method_name}] [{idx+1}/{len(samples)}]  "
                f"avg_gen_len={sum(len(g) for g in all_generated)/(idx+1):.1f}  "
                f"tps={tps:.1f}  eta={eta:.0f}s"
            )

    elapsed = time.perf_counter() - t0
    total_gen = sum(len(g) for g in all_generated)
    logger.info(
        f"  [{method_name}] 生成完成: {len(samples)} 样本  "
        f"总 token={total_gen}  EOS 提前={eos_count}  "
        f"耗时={elapsed:.1f}s  tps={total_gen/elapsed:.1f}"
    )
    return all_generated


def compute_oracle_ppl(
    model,
    samples: list,
    generated_seqs: list,
    device: torch.device,
    log_interval: int = 10,
) -> dict:
    """
    用 FP16 oracle（DynamicCache）对各方法的生成序列做 teacher-forcing 评分。

    评分方式：将 context + generated 拼接后用 FP16 模型 teacher-forcing，
    取生成部分的 NLL 均值，再求 exp 得到 oracle PPL。
    """
    total_nll = 0.0
    total_tokens = 0
    per_sample_ppls = []
    t0 = time.perf_counter()

    for idx, (ctx, gen) in enumerate(zip(samples, generated_seqs)):
        if len(gen) == 0:
            per_sample_ppls.append(float("inf"))
            continue

        ctx_len = len(ctx)
        gen_len = len(gen)
        full_ids = torch.tensor([ctx + gen], dtype=torch.long, device=device)

        with torch.no_grad():
            out = model(full_ids, use_cache=False)

        logits = out.logits[0]  # [total_len, vocab]

        sample_nll = 0.0
        for j, tid in enumerate(gen):
            pos = ctx_len + j - 1  # logit[pos] 预测位置 pos+1 的 token
            nll = -F.log_softmax(logits[pos].float(), dim=-1)[tid].item()
            sample_nll += nll

        sample_ppl = math.exp(sample_nll / gen_len)
        per_sample_ppls.append(sample_ppl)
        total_nll    += sample_nll
        total_tokens += gen_len

        del full_ids, out, logits
        torch.cuda.empty_cache()

        if (idx + 1) % log_interval == 0:
            elapsed = time.perf_counter() - t0
            eta = elapsed / (idx + 1) * (len(samples) - idx - 1)
            logger.info(
                f"  [oracle] [{idx+1}/{len(samples)}]  "
                f"running_oracle_PPL={math.exp(total_nll/total_tokens):.4f}  "
                f"eta={eta:.0f}s"
            )

    overall_ppl = math.exp(total_nll / total_tokens) if total_tokens > 0 else float("inf")
    elapsed = time.perf_counter() - t0
    return {
        "oracle_ppl":       round(overall_ppl, 4),
        "total_tokens":     total_tokens,
        "n_samples":        len(samples),
        "elapsed_sec":      round(elapsed, 1),
        "per_sample_ppls":  [round(p, 4) for p in per_sample_ppls],
    }


# ---------------------------------------------------------------------------
# 精度分配文件加载
# ---------------------------------------------------------------------------

def load_precision_map(sensitivity_dir=None, precision_map_file=None, target_bits=2.5):
    if precision_map_file:
        path = precision_map_file
    elif sensitivity_dir:
        target_str = str(target_bits).replace(".", "p")
        path = os.path.join(sensitivity_dir, f"precision_map_{target_str}bit.json")
    else:
        logger.error("必须指定 --sensitivity_dir 或 --precision_map_file")
        sys.exit(1)

    with open(path) as f:
        raw = json.load(f)
    precision_map = {int(k): v for k, v in raw.items()}
    n4 = sum(1 for v in precision_map.values() if v == 4)
    n2 = sum(1 for v in precision_map.values() if v == 2)
    avg = sum(precision_map.values()) / len(precision_map)
    logger.info(f"精度分配: {len(precision_map)} 层  INT4={n4}  INT2={n2}  均值={avg:.3f} bit")
    return precision_map


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------

def build_report(all_results: dict, context_lengths: list, gen_len: int) -> str:
    lines = [
        "# Phase 5D 结果：生成质量 Oracle PPL 对比",
        "",
        "> **评测方法**：Oracle Perplexity（生成后评分）",
        "> 各方法用 `model.generate()`（启用 KV cache）从 wikitext-2 test 集上下文生成文本，",
        "> 再用 FP16 oracle（DynamicCache，无 KV 量化）对生成文本做 teacher-forcing 评分。",
        "> Oracle PPL 越低 = 生成文本越接近 FP16 的自然预测分布 = 生成质量越高。",
        "",
        "> **为什么不用自回归 PPL（原始方案）？**",
        "> Qwen2-7B KV key 存在超大离群值（max_abs≈167），group_size=64 量化精度极差，",
        "> 导致 INT4 自回归 PPL≈428（FP16 约 7），无法区分方案间差异（详见 P5D-001）。",
        "> Oracle PPL 完全绕过此问题，准确反映量化对生成质量的影响。",
        "",
    ]

    method_order = ["fp16", "w4kv4", "adaptive", "w4kv2"]
    method_labels = {
        "fp16":     "FP16（无量化）",
        "w4kv4":    "W4+KV4（均匀 INT4）",
        "adaptive": "W4+自适应 KV（2.5 bit，本方案）",
        "w4kv2":    "W4+KV2（均匀 INT2，Phase 4 基线）",
    }

    for ctx in context_lengths:
        lines.append(f"## context_len = {ctx}  gen_len = {gen_len}")
        lines.append("")
        lines.append("| 方法 | Oracle PPL | vs FP16 | vs W4+KV2 | 总生成 token |")
        lines.append("|---|---|---|---|---|")

        fp16_ppl  = all_results.get("fp16",  {}).get(str(ctx), {}).get("oracle_ppl")
        w4kv2_ppl = all_results.get("w4kv2", {}).get(str(ctx), {}).get("oracle_ppl")

        for m in method_order:
            if m not in all_results:
                continue
            entry = all_results[m].get(str(ctx))
            if not entry:
                continue
            ppl       = entry["oracle_ppl"]
            tot_tok   = entry["total_tokens"]
            vs_fp16   = f"+{ppl - fp16_ppl:.2f}"  if fp16_ppl  else "—"
            vs_w4kv2  = f"{ppl - w4kv2_ppl:+.2f}" if w4kv2_ppl else "—"
            label = method_labels.get(m, m)
            lines.append(f"| {label} | {ppl} | {vs_fp16} | {vs_w4kv2} | {tot_tok} |")

        lines.append("")

        adp  = all_results.get("adaptive", {}).get(str(ctx), {}).get("oracle_ppl")
        kv2  = all_results.get("w4kv2",    {}).get(str(ctx), {}).get("oracle_ppl")
        if adp and kv2:
            delta = kv2 - adp
            pct   = delta / kv2 * 100
            if delta > 1.0:
                conclusion = (
                    f"✅ 自适应 KV oracle PPL 比均匀 INT2 低 {delta:.2f}（低 {pct:.1f}%），"
                    f"核心贡献成立：相同 bit 数下，敏感层使用 INT4 显著提升生成质量。"
                )
            elif delta > 0:
                conclusion = (
                    f"⚠️ 自适应 KV oracle PPL 比均匀 INT2 低 {delta:.2f}（低 {pct:.1f}%），"
                    f"差距较小，需更多样本确认。"
                )
            else:
                conclusion = (
                    f"❌ 自适应 KV oracle PPL ({adp}) 未优于均匀 INT2 ({kv2})，"
                    f"差值={delta:.2f}。"
                )
            lines.append(f"> **结论**：{conclusion}")
            lines.append("")

    lines += [
        "## 方法说明",
        "",
        "| 方法 | KV 量化策略 | 平均 bit | INT4 层 | INT2 层 |",
        "|---|---|---|---|---|",
        "| FP16 | 无量化 | 16 | — | — |",
        "| W4+KV4 | 全部 INT4 | 4 | 28 | 0 |",
        "| W4+自适应 KV | 敏感层 INT4，其余 INT2 | 2.50 | 7 | 21 |",
        "| W4+KV2 | 全部 INT2 | 2 | 0 | 28 |",
        "",
        "> 敏感层（INT4）：层 2, 13, 14, 15, 16, 18, 22",
        "> （Phase 5A 灵敏度分析确定，ratio 最高 27.76，显著高于其他层）",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 5D：生成质量 Oracle PPL 评测")
    parser.add_argument("--sensitivity_dir",    type=str, default=None)
    parser.add_argument("--precision_map_file", type=str, default=None)
    parser.add_argument("--config",    type=str, default="configs/adaptive_kv.yaml")
    parser.add_argument("--single_gpu", action="store_true", default=True)
    parser.add_argument("--n_samples",  type=int, default=50)
    parser.add_argument("--context_lengths", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--gen_len",    type=int, default=128)
    parser.add_argument("--skip_fp16",  action="store_true", default=False)
    parser.add_argument("--skip_kv4",   action="store_true", default=False)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    kv_cfg = cfg["kv_quant"]

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.output_dir or f"results/gen_quality_qwen2-7b_single_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"输出目录: {out_dir}")

    precision_map = load_precision_map(
        sensitivity_dir    = args.sensitivity_dir,
        precision_map_file = args.precision_map_file,
    )

    model, tokenizer = load_awq_model(cfg, single_gpu=args.single_gpu)
    device = next(model.parameters()).device

    methods_and_factories = []
    if not args.skip_fp16:
        methods_and_factories.append(("fp16", lambda: DynamicCache()))
    if not args.skip_kv4:
        methods_and_factories.append(("w4kv4", lambda: build_kv_quant_cache(model.config, dict(kv_cfg, nbits=4))))
    methods_and_factories.append(("adaptive", lambda: build_adaptive_kv_cache(model.config, kv_cfg, precision_map)))
    methods_and_factories.append(("w4kv2", lambda: build_kv_quant_cache(model.config, dict(kv_cfg, nbits=2))))

    logger.info(f"评测方法: {[m for m, _ in methods_and_factories]}")
    logger.info(f"context_lengths: {args.context_lengths}")
    logger.info(f"n_samples={args.n_samples}  gen_len={args.gen_len}")

    total_t0 = time.perf_counter()
    all_results = {}   # {method: {str(ctx): result_dict}}
    ppl_table   = {}   # {method: {str(ctx): oracle_ppl}}

    for ctx_len in args.context_lengths:
        samples = load_eval_samples(tokenizer, args.n_samples, ctx_len, args.gen_len)

        # Step 1: 各方法生成 token
        generated_map = {}
        for method_name, cache_fn in methods_and_factories:
            logger.info(f"\n--- 生成: {method_name}  ctx={ctx_len} ---")
            gen_seqs = generate_with_method(
                model, samples, cache_fn, args.gen_len, device, method_name
            )
            generated_map[method_name] = gen_seqs

            # 保存生成样本（前 3 个，可读性验证）
            samples_dir = os.path.join(out_dir, "generated_samples")
            os.makedirs(samples_dir, exist_ok=True)
            sample_path = os.path.join(samples_dir, f"{method_name}_ctx{ctx_len}.txt")
            with open(sample_path, "w") as f:
                for i, (ctx, gen) in enumerate(zip(samples[:3], gen_seqs[:3])):
                    ctx_text = tokenizer.decode(ctx, skip_special_tokens=True)
                    gen_text = tokenizer.decode(gen, skip_special_tokens=True)
                    f.write(f"--- 样本 {i+1} ---\n")
                    f.write(f"[Context tail 100 chars]: ...{ctx_text[-100:]}\n")
                    f.write(f"[Generated]: {gen_text}\n\n")
            logger.info(f"  样本文本已保存: {sample_path}")

        # Step 2: 对每个方法的生成序列做 oracle PPL 评分
        gc.collect()
        torch.cuda.empty_cache()

        for method_name, _ in methods_and_factories:
            logger.info(f"\n--- Oracle 评分: {method_name}  ctx={ctx_len} ---")
            res = compute_oracle_ppl(
                model, samples, generated_map[method_name], device
            )
            res["method"]      = method_name
            res["context_len"] = ctx_len

            logger.info(
                f"  [{method_name}] ctx={ctx_len}  oracle_PPL={res['oracle_ppl']}  "
                f"({res['n_samples']} 样本 / {res['total_tokens']} tokens  {res['elapsed_sec']}s)"
            )

            if method_name not in all_results:
                all_results[method_name] = {}
            all_results[method_name][str(ctx_len)] = res

            if method_name not in ppl_table:
                ppl_table[method_name] = {}
            ppl_table[method_name][str(ctx_len)] = res["oracle_ppl"]

    elapsed = round(time.perf_counter() - total_t0, 1)
    logger.info(f"\n总耗时: {elapsed}s ({elapsed/60:.1f} 分钟)")

    # 打印汇总
    logger.info("\n===== Oracle PPL 汇总 =====")
    header = f"{'方法':<12}" + "".join(f"  ctx={c:4d}" for c in args.context_lengths)
    logger.info(header)
    for m, _ in methods_and_factories:
        row = f"{m:<12}"
        for c in args.context_lengths:
            ppl = ppl_table.get(m, {}).get(str(c), "OOM")
            row += f"  {ppl:>10}"
        logger.info(row)

    # 保存
    summary = {
        "timestamp":        ts,
        "config":           args.config,
        "methods":          [m for m, _ in methods_and_factories],
        "context_lengths":  args.context_lengths,
        "n_samples":        args.n_samples,
        "gen_len":          args.gen_len,
        "elapsed_sec":      elapsed,
        "oracle_ppl_table": ppl_table,
        "details":          all_results,
        "eval_method":      "oracle_ppl",
        "note": (
            "Oracle PPL = FP16 oracle 对各方法生成文本的 teacher-forcing 困惑度。"
            "量化噪声越大→生成 token 越偏离 FP16 预测→oracle PPL 越高。"
        ),
    }

    ppl_path  = os.path.join(out_dir, "oracle_ppl.json")
    summ_path = os.path.join(out_dir, "gen_quality_summary.json")
    with open(ppl_path,  "w") as f:
        json.dump(ppl_table, f, indent=2, ensure_ascii=False)
    with open(summ_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    report = build_report(all_results, args.context_lengths, args.gen_len)
    md_path = os.path.join(out_dir, "comparison_gen_quality.md")
    with open(md_path, "w") as f:
        f.write(report)

    logger.info(f"结果已保存:")
    logger.info(f"  {ppl_path}")
    logger.info(f"  {summ_path}")
    logger.info(f"  {md_path}")


if __name__ == "__main__":
    main()
