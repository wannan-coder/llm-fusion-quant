"""
Phase 6A.16：Uniform INT4 baseline 评测（回应"为什么不直接用 INT4"）

设计动机
--------
论文当前 baseline 矩阵：
  - FP16 KV (16-bit)        无量化上界
  - HQQ axis=0/1            transformers 现有实现（多数情况下崩溃）
  - Fused INT2 v2 (2-bit)   uniform 2-bit, KIVI 标准
  - Fused Adaptive (2.5-bit) 我们的方法（敏感层 INT4 + 其余 INT2）

**缺一个 Uniform INT4 baseline**。审稿人会问：
> "Adaptive 2.5-bit 和 Uniform INT4 怎么比？INT4 多 1.5-bit 预算，质量必然更好。
> 你为什么选 Adaptive 不是 INT4？"

不补上这个，论文核心叙事不闭合。

设计
----
- 3 模型 × Uniform INT4（nbits=4）+ 现有 4 个对照 = 5 配置完整
- autoregressive PPL（n=20, prefix=1024, eval=128）—— 与 6A.8b 同协议
- 系统侧（n_runs=5, ctx=2048 bs=1）—— 与 6A.5b 同协议
- 复用现有 v2 KIVIStyleQuantizedKVCache，只换 nbits=4

输出
----
results/phase6a16_uniform_int4_baseline_<ts>/
  <model_label>/
    ppl_results.json       PPL 数据
    system_results.json    系统数据
  comparison.md            对比表（含 vs Adaptive vs INT2 vs FP16）
  RESULTS_OVERVIEW.md      综合解读 + 论文叙事影响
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
from eval.profile_decode_v2 import profile_decode_v2

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


MODEL_CFGS = {
    "qwen2-7b": dict(
        label="Qwen2-7B",
        awq_path="models/qwen2-7b-awq",
    ),
    "llama-2-7b": dict(
        label="Llama-2-7B",
        awq_path="models/llama-2-7b-awq",
    ),
    "llama-3-8b": dict(
        label="Llama-3-8B",
        awq_path="models/llama-3-8b-awq",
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
    parser.add_argument("--n_samples", type=int, default=20)
    parser.add_argument("--prefix_len", type=int, default=1024)
    parser.add_argument("--eval_len", type=int, default=128)
    parser.add_argument("--system_ctx", type=int, default=2048,
                        help="系统侧 benchmark 的 ctx（bs=1）")
    parser.add_argument("--n_runs_system", type=int, default=5)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--skip_system", action="store_true",
                        help="跳过系统侧 benchmark（仅 PPL）")
    args = parser.parse_args()

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"必须单卡（CUDA_VISIBLE_DEVICES=0），当前 {torch.cuda.device_count()}")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6a16_uniform_int4_baseline_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"输出目录: {out_dir}")

    models = args.models.split(",")
    all_results = {}

    for model_key in models:
        cfg = MODEL_CFGS[model_key]
        model_label = cfg["label"]
        all_results[model_label] = {}

        model_dir = f"{out_dir}/{model_key}"
        os.makedirs(model_dir, exist_ok=True)

        logger.info(f"\n{'='*70}\n加载 {model_label}\n{'='*70}")
        model, tokenizer = load_awq(cfg["awq_path"])
        device = next(model.parameters()).device

        from quantization.kivi.fused_attention_v2 import KIVIStyleQuantizedKVCache

        # ----- PPL: Uniform INT4 -----
        logger.info(f"\n--- {model_label} | Uniform INT4 PPL ---")
        samples = load_eval_samples(tokenizer, args.n_samples, args.prefix_len, args.eval_len)
        gc.collect(); torch.cuda.empty_cache()

        try:
            cache_factory = lambda: KIVIStyleQuantizedKVCache(
                nbits=4, group_size=64, residual_length=128,
            )
            ppl_res = compute_autoregressive_ppl(
                model, cache_factory, samples,
                prefix_len=args.prefix_len, eval_len=args.eval_len,
                device=device, label=f"{model_label}/Uniform_INT4",
            )
            ppl_res["config"] = "awq_fused_int4_v2"
            ppl_res["nbits"] = 4
            all_results[model_label]["ppl"] = ppl_res
            with open(f"{model_dir}/ppl_results.json", "w") as f:
                json.dump(ppl_res, f, indent=2)
            logger.info(f"  → PPL = {ppl_res['ppl']:.4f} ({ppl_res['n_tokens']} tokens, {ppl_res['elapsed_sec']}s)")
        except Exception as e:
            logger.error(f"  ❌ PPL failed: {e}")
            all_results[model_label]["ppl"] = {"error": str(e)[:300]}

        # ----- System: Uniform INT4 at ctx=2048 bs=1 -----
        if not args.skip_system:
            logger.info(f"\n--- {model_label} | Uniform INT4 system bench (ctx={args.system_ctx} bs=1) ---")
            gc.collect(); torch.cuda.empty_cache()
            try:
                # Patch model.generate 注入 INT4 cache
                from quantization.kivi.patch import patch_model_for_fused_kv_v2
                patch_model_for_fused_kv_v2(model, nbits=4, group_size=64, residual_length=128)

                sys_res = profile_decode_v2(
                    model, tokenizer,
                    context_lengths=[args.system_ctx],
                    generation_length=128,
                    n_warmup=2,
                    n_runs=args.n_runs_system,
                    batch_size=1,
                    force_min_new_tokens=True,
                )
                # Unpatch model（防止后续逻辑被污染）
                from quantization.kivi.patch import unpatch_model
                unpatch_model(model)

                all_results[model_label]["system"] = sys_res
                with open(f"{model_dir}/system_results.json", "w") as f:
                    json.dump(sys_res, f, indent=2)
                tps = sys_res[str(args.system_ctx)]["decode_tps"]["mean"]
                mem = sys_res[str(args.system_ctx)]["peak_memory_mb"]["mean"]
                logger.info(f"  → ctx={args.system_ctx} bs=1: tps={tps:.2f}, peak={mem:.1f}MB")
            except Exception as e:
                logger.error(f"  ❌ System failed: {e}")
                all_results[model_label]["system"] = {"error": str(e)[:300]}

        del model
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()

    # 全局保存
    with open(f"{out_dir}/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # 生成对比 markdown（INT4 vs 现有 4 配置）
    # 现有数据需要从 6A.8b / 6A.5b 读
    REFS = {
        "Qwen2-7B": dict(
            ppl_path="results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_20260424_1755/ppl_results.json",
            sys_path="results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_20260424_1802/summary.json",
        ),
        "Llama-2-7B": dict(
            ppl_path="results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/ppl/ppl_results.json",
            sys_path="results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/system/summary.json",
        ),
        "Llama-3-8B": dict(
            ppl_path="results/phase6a10_planv2_overnight_20260424_1844/llama-3-8b/ppl/ppl_results.json",
            sys_path="results/phase6a10_planv2_overnight_20260424_1844/llama-3-8b/system/summary.json",
        ),
    }

    lines = [
        "# Phase 6A.16 Uniform INT4 baseline 对比",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "> 协议：autoregressive PPL with KV cache（n=20, prefix=1024, eval=128, 与 6A.8b 一致）",
        f">       系统侧：ctx={args.system_ctx} bs=1, n_runs={args.n_runs_system}（与 6A.5b 一致）",
        "",
        "## 5 配置 PPL 对比",
        "",
        "| 模型 | FP16 KV | **Uniform INT4 v2 (新)** | Fused Adaptive 2.5-bit | Fused INT2 v2 | INT4 vs Adaptive Δ |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for m in models:
        ml = MODEL_CFGS[m]["label"]
        ref = REFS.get(ml, {})
        # FP16 / Adaptive / INT2 来自 6A.8b 数据
        try:
            with open(ref["ppl_path"]) as f:
                ref_ppl = json.load(f)
            fp16_ppl = ref_ppl.get("awq_fp16kv", {}).get("ppl")
            adp_ppl = ref_ppl.get("awq_fused_adaptive_v2", {}).get("ppl")
            int2_ppl = ref_ppl.get("awq_fused_int2_v2", {}).get("ppl")
        except Exception:
            fp16_ppl = adp_ppl = int2_ppl = None
        int4_ppl = all_results.get(ml, {}).get("ppl", {}).get("ppl")

        row = [ml]
        row.append(f"{fp16_ppl:.4f}" if isinstance(fp16_ppl, float) else "—")
        row.append(f"**{int4_ppl:.4f}**" if isinstance(int4_ppl, float) else "ERR")
        row.append(f"{adp_ppl:.4f}" if isinstance(adp_ppl, float) else "—")
        row.append(f"{int2_ppl:.4f}" if isinstance(int2_ppl, float) else "—")
        if isinstance(int4_ppl, float) and isinstance(adp_ppl, float):
            d = (int4_ppl/adp_ppl - 1) * 100
            row.append(f"{d:+.2f}%")
        else:
            row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## 系统侧对比（ctx=2048 bs=1）",
        "",
        "| 模型 | FP16 KV tps | **Uniform INT4 v2 tps (新)** | Adaptive tps | INT2 tps | INT4 vs Adaptive Δ |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for m in models:
        ml = MODEL_CFGS[m]["label"]
        ref = REFS.get(ml, {})
        try:
            with open(ref["sys_path"]) as f:
                ref_sys = json.load(f)
            fp16_tps = ref_sys.get("awq_fp16kv", {}).get(str(args.system_ctx), {}).get("decode_tps", {}).get("mean")
            adp_tps = ref_sys.get("awq_fused_adaptive_v2", {}).get(str(args.system_ctx), {}).get("decode_tps", {}).get("mean")
            int2_tps = ref_sys.get("awq_fused_int2_v2", {}).get(str(args.system_ctx), {}).get("decode_tps", {}).get("mean")
        except Exception:
            fp16_tps = adp_tps = int2_tps = None
        sys_entry = all_results.get(ml, {}).get("system", {}).get(str(args.system_ctx), {})
        int4_tps = sys_entry.get("decode_tps", {}).get("mean") if isinstance(sys_entry, dict) else None

        row = [ml]
        row.append(f"{fp16_tps:.2f}" if isinstance(fp16_tps, float) else "—")
        row.append(f"**{int4_tps:.2f}**" if isinstance(int4_tps, float) else "ERR")
        row.append(f"{adp_tps:.2f}" if isinstance(adp_tps, float) else "—")
        row.append(f"{int2_tps:.2f}" if isinstance(int2_tps, float) else "—")
        if isinstance(int4_tps, float) and isinstance(adp_tps, float):
            d = (int4_tps/adp_tps - 1) * 100
            row.append(f"{d:+.2f}%")
        else:
            row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## 关键判断",
        "",
        "**问题**：审稿人最可能问 \"Adaptive 2.5-bit 和 Uniform INT4 怎么比？INT4 多 1.5-bit 预算应该质量更好。\"",
        "",
        "**回答（基于本数据）**：",
        "- 看 \"INT4 vs Adaptive\" Δ 列",
        "- 如果 INT4 PPL 略低于 Adaptive（−0.5 ~ −2%）但**显存多 60%**：Adaptive 是 (memory, quality) Pareto 拐点 ✓",
        "- 如果 INT4 PPL 显著低于 Adaptive（< −5%）：论文叙事弱化，要承认 \"INT4 是质量优先选项，Adaptive 是存储优先选项\"",
        "",
        "## 论文 §叙事影响",
        "",
        "见 `RESULTS_OVERVIEW.md` 详细分析。",
        "",
    ]
    with open(f"{out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    logger.info(f"\n✓ 完成：{out_dir}/")


if __name__ == "__main__":
    main()
