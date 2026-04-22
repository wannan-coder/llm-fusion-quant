"""
Step 3：KV Cache INT2 量化基线（KIVI 风格）。

在 FP16 模型上注入 QuantizedCache（HQQ 后端，INT2），运行与阶段一完全对齐的 3 项评测，
验证 KV 量化对精度和显存/延迟的影响。

评测指标
--------
1. WikiText-2 PPL      — 精度损失核心指标
2. 零样本任务 × 4      — piqa / hellaswag / lambada_openai / winogrande
3. 延迟与显存 Profiling — ctx ∈ {512, 2048, 4096, 8192}（新增 8192，KV 收益在长上下文才显现）

重要说明：PPL 使用 teacher-forcing（逐 chunk forward，不走 generate()），
          KV 量化不参与 PPL forward，因此 PPL 数字与 FP16 几乎相同。
          KV 量化效果主要体现在 profiling 的显存占用（尤其 ctx=8192）和 decode 速度。

前提
----
  - models/qwen2-7b/ 已下载完整
  - pip install hqq==0.2.8.post1  （已安装）
  - transformers >= 5.5.0          （内置 QuantizedCache）

用法
----
    cd ~/research/adaptive_kv_quant && source venv/bin/activate
    mkdir -p logs

    # 单卡完整评测（推荐，约 30–60 分钟，含 ctx=8192）
    nohup python experiments/step3_kv_quant.py --single_gpu \\
        > logs/kv2_single.log 2>&1 & echo "PID: $!"

    # 跳过 lm_eval（仅 PPL + profiling，约 20 分钟）
    python experiments/step3_kv_quant.py --single_gpu --skip_zeroshot

    # 仅跑 profiling（快速验证 KV 量化是否正常工作）
    python experiments/step3_kv_quant.py --single_gpu --only_profile

    # 与指定的 FP16 基线对比
    python experiments/step3_kv_quant.py --single_gpu \\
        --fp16_results_dir results/fp16_qwen2-7b_single_20260421_1313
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
from transformers import AutoModelForCausalLM, AutoTokenizer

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
# 工具
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_json(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"已保存: {path}")


def load_fp16_model(cfg: dict, reserve_gb: float = 3.0, single_gpu: bool = False):
    """
    加载 FP16 模型，用于 KV 量化实验。

    返回
    ----
    (model, tokenizer, weight_mem_mb)
    """
    model_path = cfg["model"]["path"]
    dtype_map  = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype      = dtype_map[cfg["model"]["dtype"]]

    if single_gpu:
        device_map = "cuda:0"
        max_mem    = None
        logger.info(f"加载 FP16 模型（单卡模式）: {model_path}")
    else:
        device_map = "auto"
        max_mem    = get_max_memory(reserve_gb=reserve_gb)
        logger.info(f"加载 FP16 模型（多卡模式）: {model_path}  max_memory={max_mem}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map=device_map,
        max_memory=max_mem,
        trust_remote_code=True,
    )
    model.eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    logger.info(f"模型加载完成，参数量: {n_params:.2f}B")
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


def load_fp16_baseline(fp16_dir: str) -> dict:
    summary_path = os.path.join(fp16_dir, "baseline_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            return json.load(f)
    logger.warning(f"找不到 FP16 基线汇总: {summary_path}，跳过对比")
    return {}


def build_comparison(kv2_summary: dict, fp16_summary: dict) -> dict:
    """生成 KV2 vs FP16 对比表。"""
    cmp = {}

    cmp["ppl"] = {
        "fp16": fp16_summary.get("ppl", "N/A"),
        "kv2":  kv2_summary.get("ppl",  "N/A"),
        "_note": "PPL 使用 teacher-forcing，不经过 KV cache，数字应与 FP16 几乎相同",
    }
    if isinstance(cmp["ppl"]["fp16"], float) and isinstance(cmp["ppl"]["kv2"], float):
        cmp["ppl"]["delta"] = round(cmp["ppl"]["kv2"] - cmp["ppl"]["fp16"], 4)

    cmp["zeroshot"] = {}
    fp16_zs = fp16_summary.get("zeroshot", {})
    kv2_zs  = kv2_summary.get("zeroshot",  {})
    if not isinstance(fp16_zs, dict): fp16_zs = {}
    if not isinstance(kv2_zs,  dict): kv2_zs  = {}
    for task in ["piqa", "hellaswag", "lambada_openai", "winogrande"]:
        fp16_acc = fp16_zs.get(task, "N/A")
        kv2_acc  = kv2_zs.get(task,  "N/A")
        entry = {"fp16": fp16_acc, "kv2": kv2_acc}
        if isinstance(fp16_acc, float) and isinstance(kv2_acc, float):
            entry["delta"] = round(kv2_acc - fp16_acc, 4)
        cmp["zeroshot"][task] = entry

    cmp["profiling"] = {}
    fp16_prof = fp16_summary.get("profiling", {})
    kv2_prof  = kv2_summary.get("profiling", {})
    if not isinstance(fp16_prof, dict): fp16_prof = {}
    if not isinstance(kv2_prof,  dict): kv2_prof  = {}
    for ctx in ["512", "2048", "4096", "8192"]:
        fp16_m = fp16_prof.get(ctx, {})
        kv2_m  = kv2_prof.get(ctx,  {})
        entry  = {}
        for metric, key in [("ttft_ms", "ttft_ms"),
                             ("tokens_per_sec", "decode_tokens_per_sec"),
                             ("peak_mem_mb", "peak_memory_mb")]:
            f = fp16_m.get(key, "N/A")
            k = kv2_m.get(key,  "N/A")
            e = {"fp16": f, "kv2": k}
            if isinstance(f, (int, float)) and isinstance(k, (int, float)):
                if metric == "tokens_per_sec":
                    e["speedup"] = round(k / f, 3) if f else "N/A"
                elif metric == "peak_mem_mb":
                    e["reduction_pct"] = round((1 - k / f) * 100, 1) if f else "N/A"
                else:
                    e["delta"] = round(k - f, 2)
            entry[metric] = e
        cmp["profiling"][f"ctx_{ctx}"] = entry

    return cmp


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 3: KV Cache INT2 量化基线（KIVI）")
    parser.add_argument("--config",          type=str,   default="configs/kv_quant.yaml")
    parser.add_argument("--reserve_gb",      type=float, default=3.0)
    parser.add_argument("--skip_ppl",        action="store_true")
    parser.add_argument("--skip_zeroshot",   action="store_true")
    parser.add_argument("--skip_profile",    action="store_true")
    parser.add_argument("--only_profile",    action="store_true",
                        help="仅跑 profiling（快速验证 KV 量化是否正常工作）")
    parser.add_argument("--single_gpu",      action="store_true",
                        help="使用单卡（cuda:0）运行，推荐（FP16 Qwen2-7B ~14.5GB < 23.5GB）")
    parser.add_argument("--output_dir",      type=str,   default=None)
    parser.add_argument("--fp16_results_dir",type=str,   default=None,
                        help="FP16 基线结果目录，用于生成对比表。"
                             "如：results/fp16_qwen2-7b_single_20260421_1313")
    args = parser.parse_args()

    if args.only_profile:
        args.skip_ppl = True
        args.skip_zeroshot = True

    cfg        = load_config(args.config)
    model_name = cfg["model"]["name"]
    kv_cfg     = cfg["kv_quant"]
    gpu_mode   = "single" if args.single_gpu else "multi"

    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = make_run_dir(f"kv2_{model_name}", gpu_mode=gpu_mode)

    logger.info(f"输出目录: {out_dir}  GPU 模式: {gpu_mode}")
    logger.info(f"KV 量化配置: {kv_cfg}")

    model_path = cfg["model"]["path"]
    if not os.path.exists(os.path.join(model_path, "config.json")):
        logger.error(f"FP16 模型不存在: {model_path}")
        logger.error("请先下载模型到 models/qwen2-7b/")
        sys.exit(1)

    summary = {
        "model":      model_name,
        "config":     args.config,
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
        logger.info(f"从已有文件读取 profiling 结果")
    if args.skip_zeroshot and os.path.exists(_zeroshot_file):
        with open(_zeroshot_file) as _f:
            zs = json.load(_f)
            summary["zeroshot"] = {
                t: v.get("acc_norm", v.get("acc", "N/A"))
                for t, v in zs.items() if not t.startswith("_")
            }
        logger.info(f"从已有文件读取 zeroshot 结果")

    total_start = time.time()

    # ------------------------------------------------------------------ #
    # 1. WikiText-2 PPL
    #    注意：teacher-forcing 不走 KV cache，PPL 与 FP16 应几乎相同。
    #    此阶段主要确认模型正常加载，也用于对比表格完整性。
    # ------------------------------------------------------------------ #
    if not args.skip_ppl:
        logger.info("\n" + "=" * 60)
        logger.info("[ 1/3 ] WikiText-2 Perplexity（FP16 模型，teacher-forcing）")
        logger.info("  注：KV 量化不参与 teacher-forcing PPL，数字应与 FP16 基线一致")
        logger.info("=" * 60)
        try:
            model, tokenizer, weight_mem_mb = load_fp16_model(
                cfg, reserve_gb=args.reserve_gb, single_gpu=args.single_gpu
            )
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
            ppl_result["_note"] = "teacher-forcing，不经过 KV cache，与 FP16 基线相同"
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
    #    同 PPL，lm_eval 使用 teacher-forcing logits，不走 generate()，
    #    KV 量化不影响。主要确认模型行为正常。
    # ------------------------------------------------------------------ #
    if not args.skip_zeroshot:
        logger.info("\n" + "=" * 60)
        logger.info("[ 2/3 ] 零样本任务评测（FP16 模型，lm_eval teacher-forcing）")
        logger.info("=" * 60)
        try:
            model_zs, tokenizer_zs, _ = load_fp16_model(
                cfg, reserve_gb=args.reserve_gb, single_gpu=args.single_gpu
            )
            zs_cfg = cfg["evaluation"]["zeroshot"]
            zs_result = run_zeroshot(
                model_path=model_path,
                tasks=zs_cfg["tasks"],
                num_fewshot=zs_cfg["num_fewshot"],
                batch_size=zs_cfg["batch_size"],
                dtype=cfg["model"]["dtype"],
                reserve_gb=args.reserve_gb,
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
    # 3. 延迟与显存 Profiling
    #    patch_model_for_kv_quant 将 model.generate() 替换为注入 QuantizedCache 版本，
    #    profile_memory_and_latency 内部调用 model.generate()，因此自动使用 KV2 cache。
    #    重点观察 ctx=8192 的显存节省（KV cache 在长上下文才成为主导）。
    # ------------------------------------------------------------------ #
    if not args.skip_profile:
        logger.info("\n" + "=" * 60)
        logger.info("[ 3/3 ] 延迟与显存 Profiling（KV INT2，含 ctx=8192）")
        logger.info("=" * 60)
        prof_cfg = cfg["evaluation"]["profiling"]
        try:
            model, tokenizer, weight_mem_mb = load_fp16_model(
                cfg, reserve_gb=args.reserve_gb, single_gpu=args.single_gpu
            )
            summary["weight_mem_mb"] = weight_mem_mb

            logger.info("[KVQuant] patch model.generate() → QuantizedCache")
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
    # 汇总 + 与 FP16 基线对比
    # ------------------------------------------------------------------ #
    summary["total_elapsed_sec"] = round(time.time() - total_start, 2)
    save_json(summary, f"{out_dir}/kv2_summary.json")

    fp16_dir = args.fp16_results_dir or "./results"
    fp16_summary = load_fp16_baseline(fp16_dir)
    if fp16_summary:
        comparison = build_comparison(summary, fp16_summary)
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
        logger.info("\n  --- KV2 vs FP16 显存对比 ---")
        fp16_prof = fp16_summary.get("profiling", {})
        kv2_prof  = summary.get("profiling", {})
        for ctx in ["512", "2048", "4096", "8192"]:
            fp16_mem = fp16_prof.get(ctx, {}).get("peak_memory_mb", None)
            kv2_mem  = kv2_prof.get(ctx,  {}).get("peak_memory_mb", None)
            if fp16_mem and kv2_mem:
                reduction = (1 - kv2_mem / fp16_mem) * 100
                logger.info(
                    f"  ctx={ctx:>5} tok  "
                    f"FP16={fp16_mem:>7.0f}MB  "
                    f"KV2={kv2_mem:>7.0f}MB  "
                    f"节省={reduction:.1f}%"
                )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
