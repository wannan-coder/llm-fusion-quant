"""
Step 4：W4A16（AWQ）+ KV Cache INT2 朴素叠加基线。

在 AWQ 量化模型（W4A16）上注入 QuantizedCache（HQQ 后端，INT2），运行与阶段一–三完全对齐的
3 项评测，建立"两种量化方式朴素叠加、无 kernel 融合"的基线。

与 Phase 3 的核心区别
--------------------
1. 模型：加载 AWQ 量化模型（AutoAWQForCausalLM，weights INT4，~5.2 GB）而非 FP16 模型。
2. PPL / Zero-shot：AWQ 权重量化影响 forward pass（teacher-forcing），故精度会反映 W4 损失（PPL ≈ 7.34）。
   KV 量化不参与 teacher-forcing，故 PPL 数字与 Phase 2 AWQ 应基本一致。
3. Profiling：同时注入 KV2 patch，测量"W4 权重 + INT2 KV cache"叠加后的显存和速度。
4. 对比基线扩展为三路：FP16、AWQ-only、KV2-only（FP16+KV2），以及本阶段的 W4+KV2。

评测指标
--------
1. WikiText-2 PPL      — 预期 ≈7.34（与 Phase 2 AWQ 相同）
2. 零样本任务 × 4      — piqa / hellaswag / lambada_openai / winogrande
3. 延迟与显存 Profiling — ctx ∈ {512, 2048, 4096, 8192}
   重点：
   - 权重从 14.2 GB → 5.2 GB 后，KV cache 占比从 ~10% 升至 ~24%，显存节省更显著
   - HF 路径双重反量化（W4 GEMV + KV2 dequant），decode tps 预计比 FP16 慢 30–40%

前提
----
  - models/qwen2-7b-awq/ 已量化完成（Phase 2 产出）
  - pip install hqq==0.2.8.post1  （已安装）
  - pip install autoawq            （已安装）

用法
----
    cd ~/research/adaptive_kv_quant && source venv/bin/activate
    mkdir -p logs

    # 单卡完整评测（推荐，约 30–60 分钟，含 ctx=8192）
    nohup python experiments/step4_w4kv2_naive.py --single_gpu \\
        --fp16_results_dir results/fp16_qwen2-7b_single_20260422_0947 \\
        --awq_results_dir  results/awq_w4g128_single_20260418_1248 \\
        --kv2_results_dir  results/kv2_qwen2-7b_single_20260422_0949 \\
        > logs/w4kv2_single.log 2>&1 & echo "PID: $!"

    # 仅跑 profiling（快速验证 KV 量化在 AWQ 模型上是否正常工作）
    python experiments/step4_w4kv2_naive.py --single_gpu --only_profile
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
from quantization.kivi   import patch_model_for_kv_quant, unpatch_model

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


def load_awq_model(cfg: dict, single_gpu: bool = False):
    """
    加载 AWQ 量化模型（fuse_layers=False，与 Phase 2 评测保持一致）。

    返回
    ----
    (model, tokenizer, weight_mem_mb)
    """
    awq_path = cfg["model"]["awq_path"]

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
        fuse_layers=False,      # Phase 2 已验证：fuse_layers=True 会反量化回 FP16，反而占用 ~15.7 GB
        device_map=device_map,
        max_memory=max_mem,
        trust_remote_code=True,
    )
    model.eval()

    # lm_eval HFLM 所需属性
    if not hasattr(model, "device"):
        model.device = next(model.parameters()).device
    if not hasattr(model, "dtype"):
        model.dtype = next(model.parameters()).dtype
    if not hasattr(model, "tie_weights"):
        model.tie_weights = lambda: None

    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    logger.info(f"模型加载完成，参数量: {n_params:.2f}B（含 scale/zero_point）")
    print_gpu_summary()

    weight_mem_mb = sum(
        torch.cuda.memory_allocated(i)
        for i in range(torch.cuda.device_count())
    ) / 1024 ** 2
    logger.info(f"权重显存: {weight_mem_mb:.0f} MB ({weight_mem_mb/1024:.2f} GB)")

    return model, tokenizer, round(weight_mem_mb, 1)


def release_model(model):
    del model
    torch.cuda.empty_cache()
    logger.info("模型已释放，显存已清理")


def load_summary(result_dir: str, summary_filename: str) -> dict:
    """加载已有评测结果的汇总 JSON，供对比使用。"""
    path = os.path.join(result_dir, summary_filename)
    if not result_dir or not os.path.exists(path):
        if result_dir:
            logger.warning(f"找不到汇总文件: {path}，跳过此对比项")
        return {}
    with open(path) as f:
        return json.load(f)


def build_comparison(w4kv2_summary: dict,
                     fp16_summary: dict,
                     awq_summary: dict,
                     kv2_summary: dict) -> dict:
    """
    生成 W4+KV2 vs FP16 / AWQ-only / KV2-only 三路对比表。

    参数
    ----
    w4kv2_summary : 本次实验结果（AWQ 模型 + KV2 cache）
    fp16_summary  : FP16 基线（Phase 1 / Phase 3 补充）
    awq_summary   : AWQ-only 基线（Phase 2）
    kv2_summary   : KV2-only 基线（Phase 3，FP16 模型 + KV2）
    """
    def _get_ppl(s):   return s.get("ppl", "N/A")
    def _get_zs(s, t): return s.get("zeroshot", {}).get(t, "N/A") if isinstance(s.get("zeroshot"), dict) else "N/A"
    def _get_prof(s, ctx, key):
        p = s.get("profiling", {})
        if not isinstance(p, dict): return "N/A"
        return p.get(str(ctx), {}).get(key, "N/A")

    cmp = {}

    # --- PPL ---
    fp16_ppl   = _get_ppl(fp16_summary)
    awq_ppl    = _get_ppl(awq_summary)
    kv2_ppl    = _get_ppl(kv2_summary)
    w4kv2_ppl  = _get_ppl(w4kv2_summary)
    cmp["ppl"] = {"fp16": fp16_ppl, "awq_only": awq_ppl, "kv2_only": kv2_ppl, "w4kv2": w4kv2_ppl}
    if all(isinstance(v, float) for v in [fp16_ppl, w4kv2_ppl]):
        cmp["ppl"]["delta_vs_fp16"] = round(w4kv2_ppl - fp16_ppl, 4)
    if all(isinstance(v, float) for v in [awq_ppl, w4kv2_ppl]):
        cmp["ppl"]["delta_vs_awq"]  = round(w4kv2_ppl - awq_ppl,  4)
    cmp["ppl"]["_note"] = (
        "PPL 使用 teacher-forcing（不走 KV cache）。"
        "W4+KV2 的 PPL 由 AWQ 权重量化决定，预期与 AWQ-only 基本相同（约 7.34）。"
    )

    # --- 零样本 ---
    cmp["zeroshot"] = {}
    for task in ["piqa", "hellaswag", "lambada_openai", "winogrande"]:
        fp16_acc  = _get_zs(fp16_summary,  task)
        awq_acc   = _get_zs(awq_summary,   task)
        kv2_acc   = _get_zs(kv2_summary,   task)
        w4kv2_acc = _get_zs(w4kv2_summary, task)
        entry = {"fp16": fp16_acc, "awq_only": awq_acc, "kv2_only": kv2_acc, "w4kv2": w4kv2_acc}
        if isinstance(fp16_acc, float) and isinstance(w4kv2_acc, float):
            entry["delta_vs_fp16"] = round(w4kv2_acc - fp16_acc, 4)
        cmp["zeroshot"][task] = entry

    # --- Profiling ---
    cmp["profiling"] = {}
    for ctx in [512, 2048, 4096, 8192]:
        entry = {}
        for metric, key in [
            ("ttft_ms",       "ttft_ms"),
            ("tokens_per_sec","decode_tokens_per_sec"),
            ("peak_mem_mb",   "peak_memory_mb"),
        ]:
            fp16_val  = _get_prof(fp16_summary,  ctx, key)
            awq_val   = _get_prof(awq_summary,   ctx, key)
            kv2_val   = _get_prof(kv2_summary,   ctx, key)
            w4kv2_val = _get_prof(w4kv2_summary, ctx, key)
            e = {"fp16": fp16_val, "awq_only": awq_val, "kv2_only": kv2_val, "w4kv2": w4kv2_val}
            if isinstance(fp16_val, (int, float)) and isinstance(w4kv2_val, (int, float)):
                if metric == "tokens_per_sec":
                    e["speedup_vs_fp16"] = round(w4kv2_val / fp16_val, 3) if fp16_val else "N/A"
                elif metric == "peak_mem_mb":
                    e["reduction_vs_fp16_pct"] = round((1 - w4kv2_val / fp16_val) * 100, 1)
            if isinstance(awq_val, (int, float)) and isinstance(w4kv2_val, (int, float)):
                if metric == "peak_mem_mb":
                    e["reduction_vs_awq_pct"] = round((1 - w4kv2_val / awq_val) * 100, 1)
            entry[metric] = e
        cmp["profiling"][f"ctx_{ctx}"] = entry

    return cmp


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 4: W4A16（AWQ）+ KV Cache INT2 朴素叠加")
    parser.add_argument("--config",           type=str, default="configs/w4kv2.yaml")
    parser.add_argument("--skip_ppl",         action="store_true")
    parser.add_argument("--skip_zeroshot",    action="store_true")
    parser.add_argument("--skip_profile",     action="store_true")
    parser.add_argument("--only_profile",     action="store_true",
                        help="仅跑 profiling（快速验证 AWQ + KV2 是否正常工作）")
    parser.add_argument("--single_gpu",       action="store_true",
                        help="单卡模式（cuda:0）。AWQ ~5.2 GB，KV cache 可忽略，单卡即可。")
    parser.add_argument("--output_dir",       type=str, default=None)
    parser.add_argument("--fp16_results_dir", type=str, default=None,
                        help="FP16 基线目录，默认使用 results/fp16_qwen2-7b_single_20260422_0947")
    parser.add_argument("--awq_results_dir",  type=str, default=None,
                        help="AWQ-only 基线目录，默认使用 results/awq_w4g128_single_20260418_1248")
    parser.add_argument("--kv2_results_dir",  type=str, default=None,
                        help="KV2-only 基线目录，默认使用 results/kv2_qwen2-7b_single_20260422_0949")
    args = parser.parse_args()

    if args.only_profile:
        args.skip_ppl = True
        args.skip_zeroshot = True

    cfg        = load_config(args.config)
    model_name = cfg["model"]["name"]    # "qwen2-7b-awq"
    kv_cfg     = cfg["kv_quant"]
    gpu_mode   = "single" if args.single_gpu else "multi"

    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = make_run_dir("w4kv2_naive_qwen2-7b", gpu_mode=gpu_mode)

    logger.info(f"输出目录: {out_dir}  GPU 模式: {gpu_mode}")
    logger.info(f"KV 量化配置: {kv_cfg}")

    awq_path = cfg["model"]["awq_path"]
    if not os.path.exists(os.path.join(awq_path, "config.json")):
        logger.error(f"AWQ 模型不存在: {awq_path}")
        logger.error("请先运行量化脚本（Phase 2）：")
        logger.error("  python quantization/awq_quantize.py --config configs/awq.yaml")
        sys.exit(1)

    summary = {
        "model":      model_name,
        "config":     args.config,
        "awq_path":   awq_path,
        "kv_cfg":     kv_cfg,
        "gpu_mode":   gpu_mode,
        "output_dir": out_dir,
    }

    _ppl_file      = f"{out_dir}/ppl/{model_name}_ppl.json"
    _profile_file  = f"{out_dir}/latency/{model_name}_profile.json"
    _zeroshot_file = f"{out_dir}/zeroshot/{model_name}_zeroshot.json"

    if args.skip_ppl and os.path.exists(_ppl_file):
        with open(_ppl_file) as _f:
            summary["ppl"] = json.load(_f).get("ppl")
        logger.info(f"从已有文件读取 PPL: {summary['ppl']}")
    if args.skip_profile and os.path.exists(_profile_file):
        with open(_profile_file) as _f:
            summary["profiling"] = json.load(_f)
        logger.info("从已有文件读取 profiling 结果")
    if args.skip_zeroshot and os.path.exists(_zeroshot_file):
        with open(_zeroshot_file) as _f:
            zs = json.load(_f)
            summary["zeroshot"] = {
                t: v.get("acc_norm", v.get("acc", "N/A"))
                for t, v in zs.items() if not t.startswith("_")
            }
        logger.info("从已有文件读取 zeroshot 结果")

    total_start = time.time()

    # ------------------------------------------------------------------ #
    # 1. WikiText-2 PPL（AWQ 模型，teacher-forcing）
    #    KV 量化不参与 teacher-forcing，PPL 主要反映 AWQ 权重量化误差（≈7.34）。
    # ------------------------------------------------------------------ #
    if not args.skip_ppl:
        logger.info("\n" + "=" * 60)
        logger.info("[ 1/3 ] WikiText-2 Perplexity（AWQ 模型，teacher-forcing）")
        logger.info("  注：PPL 由 W4 权重量化决定（预期 ≈7.34），KV 量化不影响 teacher-forcing")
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
            ppl_result["_note"] = "AWQ 模型 teacher-forcing PPL，KV 量化不参与，数字应与 Phase 2 AWQ-only 基本相同"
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
    # 2. 零样本任务（AWQ 模型，teacher-forcing logits）
    #    同 PPL，lm_eval 不走 generate()，KV 量化不影响。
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
    # 3. 延迟与显存 Profiling（AWQ 模型 + KV2 patch）
    #    patch_model_for_kv_quant 将 model.generate() 替换为注入 QuantizedCache 的版本。
    #    AWQ 模型权重 ~5.2 GB（比 FP16 少 9 GB），KV cache 占比从 10% 升至 ~24%，
    #    KV 量化的显存节省效益在此更显著。
    #    decode 速度：双重反量化（W4 GEMV + KV2 dequant）预计比 FP16 慢 30–40%（HF 路径）。
    # ------------------------------------------------------------------ #
    if not args.skip_profile:
        logger.info("\n" + "=" * 60)
        logger.info("[ 3/3 ] 延迟与显存 Profiling（AWQ + KV INT2，含 ctx=8192）")
        logger.info("=" * 60)
        prof_cfg = cfg["evaluation"]["profiling"]
        try:
            model, tokenizer, weight_mem_mb = load_awq_model(cfg, single_gpu=args.single_gpu)
            summary["weight_mem_mb"] = weight_mem_mb

            logger.info("[W4KV2] patch model.generate() → QuantizedCache（在 AWQ 模型上）")
            patch_model_for_kv_quant(model, kv_cfg)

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
    # 汇总 + 三路对比（vs FP16 / vs AWQ-only / vs KV2-only）
    # ------------------------------------------------------------------ #
    summary["total_elapsed_sec"] = round(time.time() - total_start, 2)
    save_json(summary, f"{out_dir}/w4kv2_summary.json")

    fp16_dir = args.fp16_results_dir or "results/fp16_qwen2-7b_single_20260422_0947"
    awq_dir  = args.awq_results_dir  or "results/awq_w4g128_single_20260418_1248"
    kv2_dir  = args.kv2_results_dir  or "results/kv2_qwen2-7b_single_20260422_0949"

    fp16_summary = load_summary(fp16_dir, "baseline_summary.json")
    awq_summary  = load_summary(awq_dir,  "awq_summary.json")
    kv2_summary  = load_summary(kv2_dir,  "kv2_summary.json")

    if fp16_summary or awq_summary or kv2_summary:
        comparison = build_comparison(summary, fp16_summary, awq_summary, kv2_summary)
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
        logger.info("\n  --- W4+KV2 vs FP16 显存/速度对比 ---")
        fp16_prof   = fp16_summary.get("profiling", {})
        w4kv2_prof  = summary.get("profiling", {})
        awq_prof    = awq_summary.get("profiling", {}) if awq_summary else {}
        for ctx in ["512", "2048", "4096", "8192"]:
            fp16_mem   = fp16_prof.get(ctx, {}).get("peak_memory_mb", None)
            awq_mem    = awq_prof.get(ctx, {}).get("peak_memory_mb", None)
            w4kv2_mem  = w4kv2_prof.get(ctx, {}).get("peak_memory_mb", None)
            fp16_tps   = fp16_prof.get(ctx, {}).get("decode_tokens_per_sec", None)
            w4kv2_tps  = w4kv2_prof.get(ctx, {}).get("decode_tokens_per_sec", None)
            if fp16_mem and w4kv2_mem:
                mem_save = (1 - w4kv2_mem / fp16_mem) * 100
                tps_note = f"tps {fp16_tps:.1f}→{w4kv2_tps:.1f}" if fp16_tps and w4kv2_tps else ""
                awq_note = f"  AWQ_mem={awq_mem:.0f}MB" if awq_mem else ""
                logger.info(
                    f"  ctx={ctx:>5} tok  "
                    f"FP16={fp16_mem:>7.0f}MB  W4KV2={w4kv2_mem:>7.0f}MB  "
                    f"节省={mem_save:.1f}%{awq_note}  {tps_note}"
                )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
