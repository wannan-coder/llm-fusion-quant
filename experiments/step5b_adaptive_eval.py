"""
Step 5B：自适应 Per-layer KV Cache 评测（AWQ 模型 + AdaptiveQuantizedCache）。

加载 Step 5A 输出的精度分配文件，在 AWQ 量化模型上注入 AdaptiveQuantizedCache，
敏感层使用 INT4、鲁棒层使用 INT2（目标平均 2.5 bit），运行完整评测。

与 Phase 4 的核心区别
--------------------
Phase 4：所有层 INT2（2.0 bit 均匀量化）
Phase 5B：按灵敏度分配 7×INT4 + 21×INT2（2.5 bit 均匀分配，精度更好）

预期改善
--------
- PPL：略低于 Phase 4（均匀 INT2），因为敏感层 KV 误差减小
  注：teacher-forcing PPL 不走 KV cache，与 Phase 4 基本相同
- Profiling：显存比 Phase 4 略增（部分层 INT4 替代 INT2）
- 精度任务（零样本）：自回归生成更稳定（目标任务上体现）

输出
----
results/adaptive_kv_qwen2-7b_single_YYYYMMDD_HHMM/
  ppl/qwen2-7b-awq_ppl.json
  zeroshot/qwen2-7b-awq_zeroshot.json
  latency/qwen2-7b-awq_profile.json
  adaptive_summary.json           — 本次实验汇总
  comparison.json                 — vs FP16 / AWQ / KV2 / W4KV2 多路对比

前提
----
  - 已运行 Step 5A 并获得 sensitivity_dir（含 precision_map_2.5bit.json）
  - models/qwen2-7b-awq/ 已量化完成（Phase 2 产出）
  - pip install hqq==0.2.8.post1  autoawq  （已安装）

用法
----
    cd ~/research/adaptive_kv_quant && source venv/bin/activate
    mkdir -p logs

    # 完整评测（推荐，约 40–60 分钟）
    nohup python experiments/step5b_adaptive_eval.py --single_gpu \\
        --sensitivity_dir results/sensitivity_qwen2-7b_single_YYYYMMDD_HHMM \\
        > logs/adaptive_eval_single.log 2>&1 & echo "PID: $!"

    # 仅 profiling（快速验证 AdaptiveQuantizedCache 在 AWQ 模型上是否正常）
    python experiments/step5b_adaptive_eval.py --single_gpu \\
        --sensitivity_dir results/sensitivity_qwen2-7b_single_YYYYMMDD_HHMM \\
        --only_profile

    # 直接指定精度分配文件（跳过 sensitivity_dir 自动推断）
    python experiments/step5b_adaptive_eval.py --single_gpu \\
        --precision_map_file path/to/precision_map_2.5bit.json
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
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))

import torch
import yaml
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

sys.path.insert(0, _PROJECT_ROOT)
from utils.gpu_utils import get_max_memory, print_gpu_summary
from utils.run_utils  import make_run_dir
from eval.run_ppl        import compute_ppl
from eval.profile_memory import profile_memory_and_latency
from eval.run_zeroshot   import run_zeroshot
from quantization.kivi   import patch_model_for_adaptive_kv_quant, unpatch_model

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


def save_json(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"已保存: {path}")


def load_precision_map(sensitivity_dir: str = None, precision_map_file: str = None,
                       target_bits: float = 2.5) -> dict:
    """
    加载 Step 5A 输出的精度分配文件。

    JSON 文件的 key 是字符串（JSON 标准），返回时转换为 int。

    参数
    ----
    sensitivity_dir   : Step 5A 输出目录，自动推断 precision_map_{target_bits}bit.json
    precision_map_file: 直接指定精度分配文件路径（优先）
    target_bits       : 目标比特数，用于构造文件名（默认 2.5）
    """
    if precision_map_file:
        path = precision_map_file
    elif sensitivity_dir:
        target_str = str(target_bits).replace(".", "p")
        path = os.path.join(sensitivity_dir, f"precision_map_{target_str}bit.json")
    else:
        logger.error("必须指定 --sensitivity_dir 或 --precision_map_file")
        sys.exit(1)

    if not os.path.exists(path):
        logger.error(f"精度分配文件不存在: {path}")
        logger.error("请先运行 Step 5A:")
        logger.error("  python experiments/step5a_kv_sensitivity.py --single_gpu")
        sys.exit(1)

    with open(path) as f:
        raw = json.load(f)

    precision_map = {int(k): v for k, v in raw.items()}
    n_int4 = sum(1 for v in precision_map.values() if v == 4)
    n_int2 = sum(1 for v in precision_map.values() if v == 2)
    avg    = sum(precision_map.values()) / len(precision_map) if precision_map else 0
    logger.info(f"精度分配文件: {path}")
    logger.info(f"  层数: {len(precision_map)}  INT4: {n_int4}  INT2: {n_int2}  均值: {avg:.3f} bit")
    return precision_map


def load_awq_model(cfg: dict, single_gpu: bool = False):
    """
    加载 AWQ 量化模型（fuse_layers=False）。

    返回
    ----
    (model, tokenizer, weight_mem_mb)
    """
    awq_path = cfg["model"]["awq_path"]

    if not os.path.exists(os.path.join(awq_path, "config.json")):
        logger.error(f"AWQ 模型不存在: {awq_path}")
        logger.error("请先运行 Phase 2 量化：")
        logger.error("  python quantization/awq_quantize.py --config configs/awq.yaml")
        sys.exit(1)

    if single_gpu:
        n_gpus = torch.cuda.device_count()
        max_mem = {0: "20GiB"}
        max_mem.update({i: "0GiB" for i in range(1, n_gpus)})
        device_map = "auto"
        logger.info(f"加载 AWQ 模型（单卡 GPU 0）: {awq_path}")
    else:
        device_map = "auto"
        max_mem    = get_max_memory(reserve_gb=2.0)
        logger.info(f"加载 AWQ 模型（多卡）: {awq_path}")

    tokenizer = AutoTokenizer.from_pretrained(awq_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        awq_path,
        fuse_layers=False,
        device_map=device_map,
        max_memory=max_mem,
        trust_remote_code=True,
    )
    model.eval()

    if not hasattr(model, "device"):
        model.device = next(model.parameters()).device
    if not hasattr(model, "dtype"):
        model.dtype = next(model.parameters()).dtype
    if not hasattr(model, "tie_weights"):
        model.tie_weights = lambda: None

    weight_mem_mb = sum(
        torch.cuda.memory_allocated(i)
        for i in range(torch.cuda.device_count())
    ) / 1024 ** 2
    logger.info(f"AWQ 模型加载完成，权重显存: {weight_mem_mb:.0f} MB ({weight_mem_mb/1024:.2f} GB)")
    print_gpu_summary()

    return model, tokenizer, round(weight_mem_mb, 1)


def release_model(model):
    del model
    torch.cuda.empty_cache()
    logger.info("模型已释放，显存已清理")


def load_summary(result_dir: str, summary_filename: str) -> dict:
    path = os.path.join(result_dir, summary_filename)
    if not result_dir or not os.path.exists(path):
        if result_dir:
            logger.warning(f"找不到汇总文件: {path}，跳过此对比项")
        return {}
    with open(path) as f:
        return json.load(f)


def build_comparison(adaptive_summary: dict,
                     fp16_summary: dict,
                     awq_summary: dict,
                     kv2_summary: dict,
                     w4kv2_summary: dict) -> dict:
    """
    生成自适应 KV vs FP16 / AWQ / KV2 / W4+KV2 五路对比。

    重点关注：
    - PPL：teacher-forcing，自适应 KV 不影响（预期 ≈ AWQ PPL）
    - 显存：介于 W4+KV2（INT2）和 W4+KV4（INT4）之间
    - 速度：与 W4+KV2 基本相同（INT4 dequant 开销比 INT2 略高，差异 <5%）
    """
    def _get_ppl(s):   return s.get("ppl", "N/A")
    def _get_zs(s, t):
        zs = s.get("zeroshot", {})
        if isinstance(zs, dict): return zs.get(t, "N/A")
        return "N/A"
    def _get_prof(s, ctx, key):
        p = s.get("profiling", {})
        if not isinstance(p, dict): return "N/A"
        return p.get(str(ctx), {}).get(key, "N/A")

    cmp = {}

    # --- PPL ---
    fp16_ppl     = _get_ppl(fp16_summary)
    awq_ppl      = _get_ppl(awq_summary)
    kv2_ppl      = _get_ppl(kv2_summary)
    w4kv2_ppl    = _get_ppl(w4kv2_summary)
    adaptive_ppl = _get_ppl(adaptive_summary)
    cmp["ppl"] = {
        "fp16": fp16_ppl, "awq_only": awq_ppl,
        "kv2_only": kv2_ppl, "w4kv2": w4kv2_ppl, "adaptive_kv": adaptive_ppl,
    }
    if all(isinstance(v, float) for v in [fp16_ppl, adaptive_ppl]):
        cmp["ppl"]["delta_vs_fp16"] = round(adaptive_ppl - fp16_ppl, 4)
    if all(isinstance(v, float) for v in [awq_ppl, adaptive_ppl]):
        cmp["ppl"]["delta_vs_awq"]  = round(adaptive_ppl - awq_ppl,  4)
    cmp["ppl"]["_note"] = (
        "PPL 使用 teacher-forcing，不走 KV cache。"
        "自适应 KV PPL 应与 AWQ-only 基本相同（主要由 W4 权重量化决定）。"
    )

    # --- 零样本 ---
    cmp["zeroshot"] = {}
    for task in ["piqa", "hellaswag", "lambada_openai", "winogrande"]:
        e = {
            "fp16":        _get_zs(fp16_summary,     task),
            "awq_only":    _get_zs(awq_summary,      task),
            "kv2_only":    _get_zs(kv2_summary,      task),
            "w4kv2":       _get_zs(w4kv2_summary,    task),
            "adaptive_kv": _get_zs(adaptive_summary, task),
        }
        fp16_acc     = e["fp16"]
        adaptive_acc = e["adaptive_kv"]
        if isinstance(fp16_acc, float) and isinstance(adaptive_acc, float):
            e["delta_vs_fp16"] = round(adaptive_acc - fp16_acc, 4)
        awq_acc = e["awq_only"]
        if isinstance(awq_acc, float) and isinstance(adaptive_acc, float):
            e["delta_vs_awq"]  = round(adaptive_acc - awq_acc, 4)
        cmp["zeroshot"][task] = e

    # --- Profiling ---
    cmp["profiling"] = {}
    for ctx in [512, 2048, 4096, 8192]:
        entry = {}
        for metric, key in [
            ("ttft_ms",        "ttft_ms"),
            ("tokens_per_sec", "decode_tokens_per_sec"),
            ("peak_mem_mb",    "peak_memory_mb"),
        ]:
            fp16_val     = _get_prof(fp16_summary,     ctx, key)
            awq_val      = _get_prof(awq_summary,      ctx, key)
            kv2_val      = _get_prof(kv2_summary,      ctx, key)
            w4kv2_val    = _get_prof(w4kv2_summary,    ctx, key)
            adaptive_val = _get_prof(adaptive_summary, ctx, key)
            e = {
                "fp16": fp16_val, "awq_only": awq_val,
                "kv2_only": kv2_val, "w4kv2": w4kv2_val, "adaptive_kv": adaptive_val,
            }
            if isinstance(fp16_val, (int, float)) and isinstance(adaptive_val, (int, float)):
                if metric == "tokens_per_sec":
                    e["speedup_vs_fp16"] = round(adaptive_val / fp16_val, 3) if fp16_val else "N/A"
                elif metric == "peak_mem_mb":
                    e["reduction_vs_fp16_pct"] = round((1 - adaptive_val / fp16_val) * 100, 1)
            if isinstance(w4kv2_val, (int, float)) and isinstance(adaptive_val, (int, float)):
                if metric == "peak_mem_mb":
                    e["delta_vs_w4kv2_mb"] = round(adaptive_val - w4kv2_val, 1)
                if metric == "tokens_per_sec":
                    e["tps_ratio_vs_w4kv2"] = round(adaptive_val / w4kv2_val, 3) if w4kv2_val else "N/A"
            entry[metric] = e
        cmp["profiling"][f"ctx_{ctx}"] = entry

    return cmp


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 5B: 自适应 Per-layer KV Cache 评测")
    parser.add_argument("--config",             type=str,   default="configs/adaptive_kv.yaml")
    parser.add_argument("--sensitivity_dir",    type=str,   default=None,
                        help="Step 5A 输出目录（含 precision_map_*.json）")
    parser.add_argument("--precision_map_file", type=str,   default=None,
                        help="直接指定精度分配 JSON 文件路径（优先于 sensitivity_dir）")
    parser.add_argument("--skip_ppl",           action="store_true")
    parser.add_argument("--skip_zeroshot",      action="store_true")
    parser.add_argument("--skip_profile",       action="store_true")
    parser.add_argument("--only_profile",       action="store_true",
                        help="仅跑 profiling（快速验证 AdaptiveQuantizedCache 是否正常）")
    parser.add_argument("--single_gpu",         action="store_true",
                        help="单卡模式（cuda:0）。AWQ ~5.2 GB，单卡即可。")
    parser.add_argument("--output_dir",         type=str,   default=None)
    parser.add_argument("--fp16_results_dir",   type=str,   default=None)
    parser.add_argument("--awq_results_dir",    type=str,   default=None)
    parser.add_argument("--kv2_results_dir",    type=str,   default=None)
    parser.add_argument("--w4kv2_results_dir",  type=str,   default=None)
    args = parser.parse_args()

    if args.only_profile:
        args.skip_ppl      = True
        args.skip_zeroshot = True

    cfg      = load_config(args.config)
    kv_cfg   = cfg["kv_quant"]
    gpu_mode = "single" if args.single_gpu else "multi"
    awq_path = cfg["model"]["awq_path"]
    model_name = cfg["model"].get("name", "qwen2-7b-awq")

    target_bits = kv_cfg.get("target_bits", 2.5)

    # 加载精度分配
    layer_precision_map = load_precision_map(
        sensitivity_dir    = args.sensitivity_dir,
        precision_map_file = args.precision_map_file,
        target_bits        = target_bits,
    )

    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = make_run_dir("adaptive_kv_qwen2-7b", gpu_mode=gpu_mode)

    n_int4 = sum(1 for v in layer_precision_map.values() if v == 4)
    n_int2 = sum(1 for v in layer_precision_map.values() if v == 2)
    avg_bits = sum(layer_precision_map.values()) / len(layer_precision_map)

    logger.info(f"输出目录:     {out_dir}")
    logger.info(f"精度分配:     {n_int4}×INT4 + {n_int2}×INT2 → 均值 {avg_bits:.3f} bit")
    logger.info(f"KV 配置:     backend={kv_cfg.get('backend','hqq')}, "
                f"axis={kv_cfg.get('axis_key',0)}, group={kv_cfg.get('q_group_size',64)}, "
                f"residual={kv_cfg.get('residual_length',128)}")

    summary = {
        "model":             model_name,
        "config":            args.config,
        "awq_path":          awq_path,
        "kv_cfg":            kv_cfg,
        "gpu_mode":          gpu_mode,
        "n_int4":            n_int4,
        "n_int2":            n_int2,
        "actual_avg_bits":   round(avg_bits, 4),
        "target_bits":       target_bits,
        "precision_source":  args.precision_map_file or args.sensitivity_dir,
        "output_dir":        out_dir,
    }

    _ppl_file      = f"{out_dir}/ppl/{model_name}_ppl.json"
    _profile_file  = f"{out_dir}/latency/{model_name}_profile.json"
    _zeroshot_file = f"{out_dir}/zeroshot/{model_name}_zeroshot.json"

    total_start = time.time()

    # ------------------------------------------------------------------ #
    # 1. WikiText-2 PPL（AWQ 模型，teacher-forcing）
    # ------------------------------------------------------------------ #
    if not args.skip_ppl:
        logger.info("\n" + "=" * 60)
        logger.info("[ 1/3 ] WikiText-2 Perplexity（AWQ 模型，teacher-forcing）")
        logger.info("  注：PPL 由 W4 权重量化决定，KV 量化不影响 teacher-forcing")
        logger.info("=" * 60)
        try:
            model, tokenizer, weight_mem_mb = load_awq_model(cfg, single_gpu=args.single_gpu)
            summary["weight_mem_mb"] = weight_mem_mb

            ppl_cfg = cfg["evaluation"]["ppl"]
            ppl_result = compute_ppl(
                model, tokenizer,
                seq_len=ppl_cfg["seq_len"],
                stride=ppl_cfg["stride"],
                dataset_name=ppl_cfg["dataset"],
                dataset_subset=ppl_cfg["subset"],
                dataset_split=ppl_cfg["split"],
            )
            ppl_result["_note"] = (
                "AWQ 模型 teacher-forcing PPL。自适应 KV 不参与 teacher-forcing，"
                "数字应与 Phase 4 W4+KV2 基本相同（约 7.34）。"
            )
            save_json(ppl_result, _ppl_file)
            summary["ppl"] = ppl_result["ppl"]
            logger.info(f"PPL = {ppl_result['ppl']}")
        except Exception as e:
            logger.error(f"PPL 评测失败: {e}", exc_info=True)
            summary["ppl"] = f"ERROR: {e}"
        finally:
            if "model" in dir():
                release_model(model)
                del model
            gc.collect()
    else:
        logger.info("跳过 PPL 评测")

    # ------------------------------------------------------------------ #
    # 2. 零样本任务
    # ------------------------------------------------------------------ #
    if not args.skip_zeroshot:
        logger.info("\n" + "=" * 60)
        logger.info("[ 2/3 ] 零样本任务评测（AWQ 模型，lm_eval teacher-forcing）")
        logger.info("=" * 60)
        try:
            model_zs, tokenizer_zs, _ = load_awq_model(cfg, single_gpu=args.single_gpu)
            zs_cfg = cfg["evaluation"]["zeroshot"]
            zs_result = run_zeroshot(
                model_path=awq_path,
                tasks=zs_cfg["tasks"],
                num_fewshot=zs_cfg["num_fewshot"],
                batch_size=zs_cfg["batch_size"],
                dtype=cfg["model"]["dtype"],
                reserve_gb=2.0,
                pretrained_model=model_zs,
                pretrained_tokenizer=tokenizer_zs,
            )
            save_json(zs_result, _zeroshot_file)
            summary["zeroshot"] = {
                t: v.get("acc_norm", v.get("acc", "N/A"))
                for t, v in zs_result.items()
                if not t.startswith("_")
            }
        except Exception as e:
            logger.error(f"零样本评测失败: {e}", exc_info=True)
            summary["zeroshot"] = f"ERROR: {e}"
        finally:
            if "model_zs" in dir():
                release_model(model_zs)
                del model_zs
            gc.collect()
    else:
        logger.info("跳过零样本评测")

    # ------------------------------------------------------------------ #
    # 3. 延迟与显存 Profiling（AWQ + AdaptiveQuantizedCache）
    # ------------------------------------------------------------------ #
    if not args.skip_profile:
        logger.info("\n" + "=" * 60)
        logger.info("[ 3/3 ] 延迟与显存 Profiling（AWQ + 自适应 KV Cache）")
        logger.info(f"  精度分布: {n_int4}×INT4 + {n_int2}×INT2 → 均值 {avg_bits:.3f} bit")
        logger.info("=" * 60)
        prof_cfg = cfg["evaluation"]["profiling"]
        try:
            model, tokenizer, weight_mem_mb = load_awq_model(cfg, single_gpu=args.single_gpu)
            summary["weight_mem_mb"] = weight_mem_mb

            logger.info("[AdaptiveKV] patch model.generate() → AdaptiveQuantizedCache")
            patch_model_for_adaptive_kv_quant(model, kv_cfg, layer_precision_map)

            profile_result = profile_memory_and_latency(
                model, tokenizer,
                context_lengths=prof_cfg["context_lengths"],
                generation_length=prof_cfg["generation_length"],
                n_warmup=prof_cfg["n_warmup"],
                n_runs=prof_cfg["n_runs"],
                batch_size=prof_cfg["batch_size"],
            )
            unpatch_model(model)
            save_json(profile_result, _profile_file)
            summary["profiling"] = profile_result
        except Exception as e:
            logger.error(f"Profiling 失败: {e}", exc_info=True)
            summary["profiling"] = f"ERROR: {e}"
        finally:
            if "model" in dir():
                release_model(model)
                del model
            gc.collect()
    else:
        logger.info("跳过 Profiling")

    # ------------------------------------------------------------------ #
    # 汇总 + 五路对比
    # ------------------------------------------------------------------ #
    summary["total_elapsed_sec"] = round(time.time() - total_start, 2)
    save_json(summary, f"{out_dir}/adaptive_summary.json")

    fp16_dir  = args.fp16_results_dir  or "results/fp16_qwen2-7b_single_20260422_0947"
    awq_dir   = args.awq_results_dir   or "results/awq_w4g128_single_20260418_1248"
    kv2_dir   = args.kv2_results_dir   or "results/kv2_qwen2-7b_single_20260422_0949"
    w4kv2_dir = args.w4kv2_results_dir or "results/w4kv2_naive_qwen2-7b_single_20260422_1052"

    fp16_summary  = load_summary(fp16_dir,  "baseline_summary.json")
    awq_summary   = load_summary(awq_dir,   "awq_summary.json")
    kv2_summary   = load_summary(kv2_dir,   "kv2_summary.json")
    w4kv2_summary = load_summary(w4kv2_dir, "w4kv2_summary.json")

    if any([fp16_summary, awq_summary, kv2_summary, w4kv2_summary]):
        comparison = build_comparison(summary, fp16_summary, awq_summary,
                                       kv2_summary, w4kv2_summary)
        save_json(comparison, f"{out_dir}/comparison.json")

    # 打印最终结果
    logger.info("\n" + "=" * 60)
    logger.info("全部完成！")
    if isinstance(summary.get("ppl"), float):
        logger.info(f"  PPL                   : {summary['ppl']}")
    if isinstance(summary.get("zeroshot"), dict):
        for task, acc in summary["zeroshot"].items():
            logger.info(f"  {task:<24}: {acc}")
    if isinstance(summary.get("profiling"), dict):
        for ctx, m in summary["profiling"].items():
            if isinstance(m, dict) and m.get("status") == "ok":
                logger.info(
                    f"  ctx={ctx:>5} tok  "
                    f"TTFT={m['ttft_ms']:>7.1f}ms  "
                    f"tps={m['decode_tokens_per_sec']:>7.1f}  "
                    f"mem={m['peak_memory_mb']:>7.0f}MB"
                )

    if fp16_summary and isinstance(summary.get("profiling"), dict):
        logger.info("\n  --- 自适应 KV vs FP16 显存/速度对比 ---")
        fp16_prof    = fp16_summary.get("profiling", {})
        adaptive_prof = summary.get("profiling", {})
        w4kv2_prof   = w4kv2_summary.get("profiling", {}) if w4kv2_summary else {}
        for ctx in ["512", "2048", "4096", "8192"]:
            fp16_mem     = fp16_prof.get(ctx,    {}).get("peak_memory_mb", None)
            w4kv2_mem    = w4kv2_prof.get(ctx,   {}).get("peak_memory_mb", None)
            adaptive_mem = adaptive_prof.get(ctx, {}).get("peak_memory_mb", None)
            fp16_tps     = fp16_prof.get(ctx,    {}).get("decode_tokens_per_sec", None)
            adaptive_tps = adaptive_prof.get(ctx, {}).get("decode_tokens_per_sec", None)
            if fp16_mem and adaptive_mem:
                mem_save  = (1 - adaptive_mem / fp16_mem) * 100
                w4kv2_note = f"  W4KV2_mem={w4kv2_mem:.0f}MB" if w4kv2_mem else ""
                tps_note  = f"tps {fp16_tps:.1f}→{adaptive_tps:.1f}" if fp16_tps and adaptive_tps else ""
                logger.info(
                    f"  ctx={ctx:>5} tok  "
                    f"FP16={fp16_mem:>7.0f}MB  Adaptive={adaptive_mem:>7.0f}MB  "
                    f"节省={mem_save:.1f}%{w4kv2_note}  {tps_note}"
                )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
