"""
Step 5C：扩展场景验证 — batch > 1 / ctx > 8K。

核心动机
--------
Phase 3–5B 的 batch=1 场景是"KV 量化最不利"的场景：
  - 权重占 ~88% 总显存（14.2 GB / 16.1 GB @ ctx=8192）
  - KV cache 占比 ~10%，量化收益上限低（节省 2–3%）

真正体现 KV 量化价值的场景：
  - batch=8, ctx=4096：KV cache 占比升至 ~50%，FP16 OOM，INT2 可运行
  - batch=1, ctx=32768：FP16 KV cache 本身就 >14 GB（OOM），INT2 ~0.9 GB（可运行）

本脚本测量 W4+AdaptiveKV / W4+KV2 / FP16 在
(batch_size × context_length) 网格上的 OOM 边界、显存和速度，
建立"KV 量化在高 batch / 长 ctx 下的价值"证据。

测试矩阵（默认）
--------------
  batch_sizes     : [1, 2, 4, 8]
  context_lengths : [512, 2048, 4096, 8192, 16384, 32768]

方法
----
  adaptive  : W4（AWQ）+ AdaptiveQuantizedCache（per-layer 2.5 bit）
  w4kv2     : W4（AWQ）+ QuantizedCache（均匀 INT2）
  fp16      : FP16 模型（OOM 边界参考）

输出
----
results/extended_eval_qwen2-7b_single_YYYYMMDD_HHMM/
  adaptive/profile_batch{B}.json   — 每 batch 一个文件
  w4kv2/profile_batch{B}.json
  fp16/profile_batch{B}.json
  extended_summary.json            — 聚合所有方法/batch/ctx 的结果 + OOM 边界图
  comparison_extended.json         — 跨方法对比（显存节省率、速度比）

前提
----
  - models/qwen2-7b-awq/ 已存在（AWQ 量化，Phase 2）
  - models/qwen2-7b/ 已存在（FP16，若测 --include_fp16）
  - Step 5A 已完成（precision_map 文件，若测 --include_adaptive）
  - pip install hqq==0.2.8.post1  autoawq  （已安装）

用法
----
    cd ~/research/adaptive_kv_quant && source venv/bin/activate
    mkdir -p logs

    # 完整测试（adaptive + w4kv2 + fp16，约 60–90 分钟）
    nohup python experiments/step5c_extended_eval.py --single_gpu \\
        --sensitivity_dir results/sensitivity_qwen2-7b_single_20260422_1433 \\
        --include_fp16 \\
        > logs/extended_eval_single.log 2>&1 & echo "PID: $!"

    # 只测 adaptive + w4kv2（约 40 分钟，跳过 FP16 OOM 测试）
    nohup python experiments/step5c_extended_eval.py --single_gpu \\
        --sensitivity_dir results/sensitivity_qwen2-7b_single_20260422_1433 \\
        > logs/extended_eval_single.log 2>&1 & echo "PID: $!"

    # 快速验证（只测 batch=[1,4,8]，ctx=[4096,8192]）
    python experiments/step5c_extended_eval.py --single_gpu \\
        --sensitivity_dir results/sensitivity_qwen2-7b_single_20260422_1433 \\
        --batch_sizes 1 4 8 --context_lengths 4096 8192 --n_runs 3 --n_warmup 1
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import torch
import yaml
from awq import AutoAWQForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, _PROJECT_ROOT)
from utils.gpu_utils import get_max_memory, print_gpu_summary
from utils.run_utils  import make_run_dir
from eval.profile_memory import profile_memory_and_latency
from quantization.kivi   import (
    patch_model_for_kv_quant, patch_model_for_adaptive_kv_quant, unpatch_model
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s %(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_json(data, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"已保存: {path}")


def load_precision_map(sensitivity_dir: str = None, precision_map_file: str = None,
                       target_bits: float = 2.5) -> dict:
    if precision_map_file:
        path = precision_map_file
    elif sensitivity_dir:
        target_str = str(target_bits).replace(".", "p")
        path = os.path.join(sensitivity_dir, f"precision_map_{target_str}bit.json")
    else:
        logger.error("adaptive 方法需要 --sensitivity_dir 或 --precision_map_file")
        sys.exit(1)
    if not os.path.exists(path):
        logger.error(f"精度分配文件不存在: {path}，请先运行 step5a_kv_sensitivity.py")
        sys.exit(1)
    with open(path) as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def load_awq_model(cfg: dict, single_gpu: bool = False):
    awq_path = cfg["model"]["awq_path"]
    if not os.path.exists(os.path.join(awq_path, "config.json")):
        logger.error(f"AWQ 模型不存在: {awq_path}")
        sys.exit(1)
    if single_gpu:
        n_gpus = torch.cuda.device_count()
        max_mem = {0: "22GiB"}
        max_mem.update({i: "0GiB" for i in range(1, n_gpus)})
    else:
        max_mem = get_max_memory(reserve_gb=2.0)
    tokenizer = AutoTokenizer.from_pretrained(awq_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        awq_path, fuse_layers=False,
        device_map="auto", max_memory=max_mem, trust_remote_code=True,
    )
    model.eval()
    if not hasattr(model, "device"):
        model.device = next(model.parameters()).device
    if not hasattr(model, "dtype"):
        model.dtype = next(model.parameters()).dtype
    if not hasattr(model, "tie_weights"):
        model.tie_weights = lambda: None
    weight_mb = sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1024**2
    logger.info(f"AWQ 模型加载完成  权重显存: {weight_mb:.0f} MB")
    return model, tokenizer, round(weight_mb, 1)


def load_fp16_model(cfg: dict, single_gpu: bool = False):
    fp16_path = cfg["model"]["fp16_path"]
    if not os.path.exists(os.path.join(fp16_path, "config.json")):
        logger.error(f"FP16 模型不存在: {fp16_path}")
        sys.exit(1)
    if single_gpu:
        n_gpus = torch.cuda.device_count()
        max_mem = {0: "22GiB"}
        max_mem.update({i: "0GiB" for i in range(1, n_gpus)})
    else:
        max_mem = get_max_memory(reserve_gb=2.0)
    dtype = getattr(torch, cfg["model"].get("dtype", "float16"))
    tokenizer = AutoTokenizer.from_pretrained(fp16_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        fp16_path, torch_dtype=dtype,
        device_map="auto", max_memory=max_mem, trust_remote_code=True,
    )
    model.eval()
    weight_mb = sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1024**2
    logger.info(f"FP16 模型加载完成  权重显存: {weight_mb:.0f} MB")
    return model, tokenizer, round(weight_mb, 1)


def release_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("模型已释放")


def run_batch_profiling(
    model, tokenizer,
    batch_sizes: list,
    context_lengths: list,
    n_warmup: int,
    n_runs: int,
    generation_length: int,
) -> dict:
    """
    在 (batch_size × context_length) 网格上运行 profiling。

    返回 dict：{batch_size: {ctx: metrics_or_oom_entry}}
    """
    results = {}
    for bs in batch_sizes:
        logger.info(f"\n{'*'*60}")
        logger.info(f"  batch_size = {bs}")
        logger.info(f"{'*'*60}")
        bs_results = profile_memory_and_latency(
            model, tokenizer,
            context_lengths=context_lengths,
            generation_length=generation_length,
            n_warmup=n_warmup,
            n_runs=n_runs,
            batch_size=bs,
        )
        results[str(bs)] = bs_results
        # 若某 ctx 已 OOM，更大 ctx 必然 OOM，直接跳过
        for ctx in context_lengths:
            if bs_results.get(str(ctx), {}).get("status") == "oom":
                logger.warning(f"  batch={bs} ctx={ctx} OOM，跳过更大 ctx")
                remaining = [c for c in context_lengths if c > ctx]
                for c in remaining:
                    results[str(bs)][str(c)] = {"status": "oom_skipped"}
                break
    return results


def build_oom_boundary(batch_results: dict, context_lengths: list) -> dict:
    """
    从 profiling 结果中提取 OOM 边界：
    每个 batch size 下，最大可用 context_length（OOM 之前的最后一个 OK 档位）。
    """
    boundary = {}
    for bs_str, ctx_results in batch_results.items():
        max_ok_ctx = 0
        for ctx in sorted(context_lengths):
            status = ctx_results.get(str(ctx), {}).get("status", "oom")
            if status == "ok":
                max_ok_ctx = ctx
            else:
                break
        boundary[bs_str] = max_ok_ctx
    return boundary


def build_comparison(all_results: dict, context_lengths: list) -> dict:
    """
    生成 adaptive vs w4kv2 vs fp16 的显存和速度对比表。
    按 (batch, ctx) 组织。
    """
    cmp = {}
    methods = list(all_results.keys())
    for bs_str in sorted({bs for m in all_results.values() for bs in m.keys()},
                         key=lambda x: int(x)):
        for ctx in context_lengths:
            key = f"batch{bs_str}_ctx{ctx}"
            entry = {"batch_size": int(bs_str), "context_length": ctx}
            for method in methods:
                m_result = all_results.get(method, {}).get(bs_str, {}).get(str(ctx), {})
                if m_result.get("status") == "ok":
                    entry[method] = {
                        "peak_mem_mb":    m_result.get("peak_memory_mb"),
                        "tokens_per_sec": m_result.get("decode_tokens_per_sec"),
                        "ttft_ms":        m_result.get("ttft_ms"),
                    }
                else:
                    entry[method] = {"status": m_result.get("status", "not_tested")}

            # 显存节省率（adaptive vs fp16）
            a_mem = entry.get("adaptive", {}).get("peak_mem_mb")
            f_mem = entry.get("fp16", {}).get("peak_mem_mb")
            if a_mem and f_mem:
                entry["adaptive_vs_fp16_mem_pct"] = round((1 - a_mem / f_mem) * 100, 1)

            # 速度对比（adaptive vs fp16）
            a_tps = entry.get("adaptive", {}).get("tokens_per_sec")
            f_tps = entry.get("fp16", {}).get("tokens_per_sec")
            if a_tps and f_tps:
                entry["adaptive_tps_ratio_vs_fp16"] = round(a_tps / f_tps, 3)

            cmp[key] = entry
    return cmp


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 5C: 扩展场景 profiling（batch>1 / ctx>8K）")
    parser.add_argument("--config",             type=str,   default="configs/adaptive_kv.yaml")
    parser.add_argument("--sensitivity_dir",    type=str,   default=None,
                        help="Step 5A 输出目录（adaptive 方法必须）")
    parser.add_argument("--precision_map_file", type=str,   default=None,
                        help="直接指定精度分配文件（优先于 sensitivity_dir）")
    parser.add_argument("--batch_sizes",        type=int,   nargs="+", default=[1, 2, 4, 8],
                        help="要测试的 batch size 列表")
    parser.add_argument("--context_lengths",    type=int,   nargs="+",
                        default=[512, 2048, 4096, 8192, 16384, 32768],
                        help="要测试的 context length 列表")
    parser.add_argument("--generation_length",  type=int,   default=64,
                        help="生成 token 数（扩展测试用较短值节省时间，默认 64）")
    parser.add_argument("--n_warmup",           type=int,   default=2)
    parser.add_argument("--n_runs",             type=int,   default=5)
    parser.add_argument("--include_fp16",       action="store_true",
                        help="同时测 FP16 模型（OOM 边界参考，需要 FP16 模型路径）")
    parser.add_argument("--skip_adaptive",      action="store_true",
                        help="跳过 adaptive 方法，只测 w4kv2（+ 可选 fp16）")
    parser.add_argument("--skip_w4kv2",         action="store_true",
                        help="跳过 w4kv2，只测 adaptive（+ 可选 fp16）")
    parser.add_argument("--single_gpu",         action="store_true")
    parser.add_argument("--output_dir",         type=str,   default=None)
    args = parser.parse_args()

    cfg      = load_config(args.config)
    kv_cfg   = cfg["kv_quant"]
    gpu_mode = "single" if args.single_gpu else "multi"

    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = make_run_dir("extended_eval_qwen2-7b", gpu_mode=gpu_mode)

    logger.info(f"输出目录:       {out_dir}")
    logger.info(f"batch_sizes:    {args.batch_sizes}")
    logger.info(f"context_lengths:{args.context_lengths}")
    logger.info(f"generation_len: {args.generation_length}")

    # 精度分配（adaptive 方法用）
    layer_precision_map = None
    if not args.skip_adaptive:
        layer_precision_map = load_precision_map(
            sensitivity_dir    = args.sensitivity_dir,
            precision_map_file = args.precision_map_file,
            target_bits        = kv_cfg.get("target_bits", 2.5),
        )
        n_int4 = sum(1 for v in layer_precision_map.values() if v == 4)
        n_int2 = sum(1 for v in layer_precision_map.values() if v == 2)
        logger.info(f"精度分配:       {n_int4}×INT4 + {n_int2}×INT2")

    all_results = {}
    total_start = time.time()

    # ------------------------------------------------------------------ #
    # 1. W4 + AdaptiveQuantizedCache
    # ------------------------------------------------------------------ #
    if not args.skip_adaptive:
        logger.info("\n" + "=" * 60)
        logger.info("[ 方法 1/3 ] W4 + 自适应 KV（2.5 bit）")
        logger.info("=" * 60)
        try:
            model, tokenizer, weight_mb = load_awq_model(cfg, single_gpu=args.single_gpu)
            patch_model_for_adaptive_kv_quant(model, kv_cfg, layer_precision_map)
            print_gpu_summary()

            adaptive_results = run_batch_profiling(
                model, tokenizer,
                batch_sizes=args.batch_sizes,
                context_lengths=args.context_lengths,
                n_warmup=args.n_warmup,
                n_runs=args.n_runs,
                generation_length=args.generation_length,
            )
            unpatch_model(model)
            all_results["adaptive"] = adaptive_results

            for bs, bs_res in adaptive_results.items():
                save_json(bs_res, f"{out_dir}/adaptive/profile_batch{bs}.json")
        except Exception as e:
            logger.error(f"Adaptive 测试失败: {e}", exc_info=True)
            all_results["adaptive"] = {"error": str(e)}
        finally:
            if "model" in dir():
                release_model(model)
                del model

    # ------------------------------------------------------------------ #
    # 2. W4 + QuantizedCache（均匀 INT2）
    # ------------------------------------------------------------------ #
    if not args.skip_w4kv2:
        logger.info("\n" + "=" * 60)
        logger.info("[ 方法 2/3 ] W4 + 均匀 KV INT2（Phase 4 基线）")
        logger.info("=" * 60)
        try:
            model, tokenizer, weight_mb = load_awq_model(cfg, single_gpu=args.single_gpu)

            # 构造均匀 INT2 的 kv_cfg（nbits 固定为 nbits_low=2）
            kv_cfg_int2 = dict(kv_cfg)
            kv_cfg_int2["nbits"] = kv_cfg.get("nbits_low", 2)
            patch_model_for_kv_quant(model, kv_cfg_int2)
            print_gpu_summary()

            w4kv2_results = run_batch_profiling(
                model, tokenizer,
                batch_sizes=args.batch_sizes,
                context_lengths=args.context_lengths,
                n_warmup=args.n_warmup,
                n_runs=args.n_runs,
                generation_length=args.generation_length,
            )
            unpatch_model(model)
            all_results["w4kv2"] = w4kv2_results

            for bs, bs_res in w4kv2_results.items():
                save_json(bs_res, f"{out_dir}/w4kv2/profile_batch{bs}.json")
        except Exception as e:
            logger.error(f"W4+KV2 测试失败: {e}", exc_info=True)
            all_results["w4kv2"] = {"error": str(e)}
        finally:
            if "model" in dir():
                release_model(model)
                del model

    # ------------------------------------------------------------------ #
    # 3. FP16（OOM 边界参考）
    # ------------------------------------------------------------------ #
    if args.include_fp16:
        logger.info("\n" + "=" * 60)
        logger.info("[ 方法 3/3 ] FP16（OOM 边界参考）")
        logger.info("  注：高 batch / 长 ctx 下预期 OOM，记录边界即可")
        logger.info("=" * 60)
        try:
            model, tokenizer, weight_mb = load_fp16_model(cfg, single_gpu=args.single_gpu)
            print_gpu_summary()

            fp16_results = run_batch_profiling(
                model, tokenizer,
                batch_sizes=args.batch_sizes,
                context_lengths=args.context_lengths,
                n_warmup=args.n_warmup,
                n_runs=args.n_runs,
                generation_length=args.generation_length,
            )
            all_results["fp16"] = fp16_results

            for bs, bs_res in fp16_results.items():
                save_json(bs_res, f"{out_dir}/fp16/profile_batch{bs}.json")
        except Exception as e:
            logger.error(f"FP16 测试失败: {e}", exc_info=True)
            all_results["fp16"] = {"error": str(e)}
        finally:
            if "model" in dir():
                release_model(model)
                del model

    # ------------------------------------------------------------------ #
    # 聚合结果 + OOM 边界 + 对比
    # ------------------------------------------------------------------ #
    elapsed = round(time.time() - total_start, 2)

    # OOM 边界图
    oom_boundaries = {}
    for method, method_res in all_results.items():
        if isinstance(method_res, dict) and "error" not in method_res:
            oom_boundaries[method] = build_oom_boundary(method_res, args.context_lengths)

    summary = {
        "config":           args.config,
        "gpu_mode":         gpu_mode,
        "batch_sizes":      args.batch_sizes,
        "context_lengths":  args.context_lengths,
        "generation_length":args.generation_length,
        "methods_tested":   list(all_results.keys()),
        "oom_boundaries":   oom_boundaries,
        "results":          all_results,
        "elapsed_sec":      elapsed,
    }
    save_json(summary, f"{out_dir}/extended_summary.json")

    comparison = build_comparison(all_results, args.context_lengths)
    save_json(comparison, f"{out_dir}/comparison_extended.json")

    # ------------------------------------------------------------------ #
    # 打印摘要
    # ------------------------------------------------------------------ #
    logger.info("\n" + "=" * 60)
    logger.info("全部完成！")
    logger.info(f"  运行时长: {elapsed:.0f}s ({elapsed/60:.1f} 分钟)")
    logger.info(f"  输出目录: {out_dir}")

    if oom_boundaries:
        logger.info("\n  --- OOM 边界（max context_length @ batch_size before OOM）---")
        for method, boundary in oom_boundaries.items():
            logger.info(f"  {method:<12}: {boundary}")

    logger.info("\n  --- 显存 (MB) @ batch=8 ---")
    for method, method_res in all_results.items():
        if not isinstance(method_res, dict) or "error" in method_res:
            continue
        bs8 = method_res.get("8", {})
        for ctx in args.context_lengths:
            entry = bs8.get(str(ctx), {})
            if entry.get("status") == "ok":
                logger.info(
                    f"  {method:<12} ctx={ctx:>6}  "
                    f"mem={entry.get('peak_memory_mb',0):>7.0f}MB  "
                    f"tps={entry.get('decode_tokens_per_sec',0):>6.1f}"
                )
            elif entry.get("status") in ("oom", "oom_skipped"):
                logger.info(f"  {method:<12} ctx={ctx:>6}  OOM")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
