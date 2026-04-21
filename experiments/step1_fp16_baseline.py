"""
Step 1：建立 FP16 基线。

依次运行：
    1. WikiText-2 PPL
    2. 零样本任务（piqa / hellaswag / lambada_openai / winogrande）
    3. 延迟与显存 Profiling

结果目录默认按时间戳自动命名（不覆盖历史结果）：
    单卡：results/fp16_qwen2-7b_single_YYYYMMDD_HHMM/
    多卡：results/fp16_qwen2-7b_multi_YYYYMMDD_HHMM/

用法：
    cd ~/research/adaptive_kv_quant && source venv/bin/activate

    # 单卡运行（推荐，与 AWQ 单卡结果配套对比）
    nohup python experiments/step1_fp16_baseline.py --single_gpu \\
        > logs/fp16_single.log 2>&1 & echo "PID: $!"

    # 多卡运行（旧行为，兼容保留）
    python experiments/step1_fp16_baseline.py

    # 跳过 lm_eval（最耗时的阶段）
    python experiments/step1_fp16_baseline.py --single_gpu --skip_zeroshot

    # 手动指定输出目录（覆盖自动命名）
    python experiments/step1_fp16_baseline.py --single_gpu --output_dir results/fp16_single_test
"""

import argparse
import json
import logging
import os
import sys
import time

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.gpu_utils import get_max_memory, print_gpu_summary
from utils.run_utils  import make_run_dir
from eval.run_ppl        import compute_ppl
from eval.profile_memory import profile_memory_and_latency
from eval.profile_vllm   import profile_vllm
from eval.run_zeroshot   import run_zeroshot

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


def load_model(cfg: dict, reserve_gb: float = 3.0, single_gpu: bool = False):
    """
    加载模型。
    single_gpu=True 时使用 cuda:0，适合模型能放入单卡的场景（Qwen2-7B FP16 ~14.5GB < 23.5GB）。
    single_gpu=False 时使用 device_map="auto" 多卡分布（旧行为）。
    返回 (model, tokenizer)。
    """
    model_path = cfg["model"]["path"]
    dtype_map   = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype       = dtype_map[cfg["model"]["dtype"]]

    if single_gpu:
        device_map = "cuda:0"
        max_mem    = None
        logger.info(f"加载模型（单卡模式）: {model_path}  dtype={cfg['model']['dtype']}")
    else:
        device_map = "auto"
        max_mem    = get_max_memory(reserve_gb=reserve_gb)
        logger.info(f"加载模型（多卡模式）: {model_path}  dtype={cfg['model']['dtype']}")
        logger.info(f"max_memory 配置: {max_mem}")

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
    return model, tokenizer


def release_model(model):
    """释放模型显存。"""
    del model
    torch.cuda.empty_cache()
    logger.info("模型已释放，显存已清理")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 1: FP16 基线评测")
    parser.add_argument("--config",        type=str,   default="configs/baseline.yaml")
    parser.add_argument("--reserve_gb",    type=float, default=3.0,
                        help="每张 GPU 预留的显存缓冲 (GB)，防止 OOM，默认 3.0")
    parser.add_argument("--skip_ppl",      action="store_true")
    parser.add_argument("--skip_zeroshot", action="store_true")
    parser.add_argument("--skip_profile",  action="store_true")
    parser.add_argument("--only_profile",  action="store_true")
    parser.add_argument("--single_gpu",    action="store_true",
                        help="使用单卡（cuda:0）运行，适合 Qwen2-7B FP16（~14.5GB < 23.5GB 单卡容量）。"
                             "单卡模式下无 PCIe 通信开销，decode 速度更快，是 AWQ 单卡的配套基线。")
    parser.add_argument("--output_dir",    type=str, default=None,
                        help="手动指定输出目录（覆盖自动命名）。不填则自动生成带时间戳的目录，"
                             "格式：results/fp16_<model>_<single|multi>[_vllm]_YYYYMMDD_HHMM")
    parser.add_argument("--use_vllm",      action="store_true",
                        help="Profiling 阶段改用 vLLM 引擎（其余阶段 PPL/零样本不变）。"
                             "vLLM 对 FP16 使用 cuBLAS + PagedAttention，"
                             "结果目录自动加 _vllm 后缀以与 HF 结果区分。")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90,
                        help="vLLM KV cache 预留比例，仅 --use_vllm 时生效，默认 0.90")
    args = parser.parse_args()

    if args.only_profile:
        args.skip_ppl = True
        args.skip_zeroshot = True

    cfg        = load_config(args.config)
    model_name = cfg["model"]["name"]
    gpu_mode   = "single" if args.single_gpu else "multi"
    backend    = "vllm" if args.use_vllm else "hf"

    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = make_run_dir(f"fp16_{model_name}", gpu_mode=gpu_mode, backend=backend)

    logger.info(f"输出目录: {out_dir}  GPU 模式: {gpu_mode}")

    summary = {
        "model":      model_name,
        "config":     args.config,
        "gpu_mode":   gpu_mode,
        "backend":    backend,
        "output_dir": out_dir,
        "reserve_gb": args.reserve_gb,
    }
    total_start = time.time()

    # ------------------------------------------------------------------ #
    # 1. WikiText-2 PPL
    # ------------------------------------------------------------------ #
    if not args.skip_ppl:
        logger.info("\n" + "="*60)
        logger.info("[ 1/3 ] WikiText-2 Perplexity")
        logger.info("="*60)
        try:
            model, tokenizer = load_model(cfg, args.reserve_gb, single_gpu=args.single_gpu)
            ppl_cfg = cfg["evaluation"]["ppl"]
            ppl_result = compute_ppl(
                model, tokenizer,
                seq_len=ppl_cfg["seq_len"],
                stride=ppl_cfg["stride"],
                dataset_name=ppl_cfg["dataset"],
                dataset_subset=ppl_cfg["subset"],
                dataset_split=ppl_cfg["split"],
            )
            save_json(ppl_result, f"{out_dir}/ppl/{model_name}_fp16_ppl.json")
            summary["ppl"] = ppl_result["ppl"]
            logger.info(f"PPL = {ppl_result['ppl']}")
        except Exception as e:
            logger.error(f"PPL 评测失败: {e}")
            summary["ppl"] = f"ERROR: {e}"
        finally:
            if "model" in dir():
                release_model(model)
    else:
        logger.info("跳过 PPL 评测")

    # ------------------------------------------------------------------ #
    # 2. 零样本任务（lm_eval 内部自己加载模型）
    # ------------------------------------------------------------------ #
    if not args.skip_zeroshot:
        logger.info("\n" + "="*60)
        logger.info("[ 2/3 ] 零样本任务评测（lm_eval）")
        logger.info("="*60)
        try:
            zs_cfg = cfg["evaluation"]["zeroshot"]
            # lm_eval 使用 model_args 字符串加载，通过 max_memory 参数传入显存限制
            max_mem = get_max_memory(reserve_gb=args.reserve_gb)
            # 转成 lm_eval model_args 格式：key=val,key=val
            # max_memory 需要序列化为字符串
            import json as _json
            max_mem_str = _json.dumps(max_mem).replace('"', "'")
            model_args = (
                f"pretrained={cfg['model']['path']},"
                f"dtype={cfg['model']['dtype']},"
                f"trust_remote_code=True,"
                f"max_memory={max_mem_str}"
            )
            zs_result = run_zeroshot(
                model_path=cfg["model"]["path"],
                tasks=zs_cfg["tasks"],
                num_fewshot=zs_cfg["num_fewshot"],
                batch_size=zs_cfg["batch_size"],
                dtype=cfg["model"]["dtype"],
                reserve_gb=args.reserve_gb,
            )
            save_json(zs_result, f"{out_dir}/zeroshot/{model_name}_fp16_zeroshot.json")
            summary["zeroshot"] = {
                t: v.get("acc_norm", v.get("acc", "N/A"))
                for t, v in zs_result.items()
                if not t.startswith("_")
            }
        except Exception as e:
            logger.error(f"零样本评测失败: {e}")
            summary["zeroshot"] = f"ERROR: {e}"
        finally:
            torch.cuda.empty_cache()
    else:
        logger.info("跳过零样本评测")

    # ------------------------------------------------------------------ #
    # 3. Profiling
    # ------------------------------------------------------------------ #
    if not args.skip_profile:
        logger.info("\n" + "="*60)
        logger.info(f"[ 3/3 ] 延迟与显存 Profiling（backend={backend}）")
        logger.info("="*60)
        prof_cfg = cfg["evaluation"]["profiling"]
        try:
            if args.use_vllm:
                logger.info("使用 vLLM 引擎 profiling（FP16 + PagedAttention）")
                profile_result = profile_vllm(
                    model_path=cfg["model"]["path"],
                    dtype=cfg["model"]["dtype"],
                    tensor_parallel_size=1 if args.single_gpu else torch.cuda.device_count(),
                    context_lengths=prof_cfg["context_lengths"],
                    generation_length=prof_cfg["generation_length"],
                    n_warmup=prof_cfg["n_warmup"],
                    n_runs=prof_cfg["n_runs"],
                    gpu_memory_utilization=args.gpu_memory_utilization,
                )
            else:
                model, tokenizer = load_model(cfg, args.reserve_gb, single_gpu=args.single_gpu)
                profile_result = profile_memory_and_latency(
                    model, tokenizer,
                    context_lengths=prof_cfg["context_lengths"],
                    generation_length=prof_cfg["generation_length"],
                    n_warmup=prof_cfg["n_warmup"],
                    n_runs=prof_cfg["n_runs"],
                    batch_size=prof_cfg["batch_size"],
                )
                release_model(model)
            save_json(profile_result, f"{out_dir}/latency/{model_name}_fp16_profile.json")
            summary["profiling"] = profile_result
        except Exception as e:
            logger.error(f"Profiling 失败: {e}", exc_info=True)
            summary["profiling"] = f"ERROR: {e}"
    else:
        logger.info("跳过 Profiling")

    # ------------------------------------------------------------------ #
    # 汇总
    # ------------------------------------------------------------------ #
    summary["total_elapsed_sec"] = round(time.time() - total_start, 2)
    save_json(summary, f"{out_dir}/baseline_summary.json")

    logger.info("\n" + "="*60)
    logger.info("全部完成！")
    if isinstance(summary.get("ppl"), float):
        logger.info(f"  PPL                : {summary['ppl']}")
    if isinstance(summary.get("zeroshot"), dict):
        for task, acc in summary["zeroshot"].items():
            logger.info(f"  {task:<22}: {acc}")
    if isinstance(summary.get("profiling"), dict):
        for ctx, m in summary["profiling"].items():
            if not isinstance(m, dict):
                continue
            if m.get("status") == "ok":
                logger.info(
                    f"  ctx={ctx:>5} tok  "
                    f"TTFT={m['ttft_ms']:>7.1f}ms  "
                    f"tps={m['decode_tokens_per_sec']:>6.1f}  "
                    f"mem={m['peak_memory_mb']:>7.0f}MB"
                )
            else:
                logger.info(f"  ctx={ctx:>5} tok  [{m['status'].upper()}]")
    logger.info("="*60)


if __name__ == "__main__":
    main()
