"""
Step 2：AWQ W4A16 量化模型评测。

加载量化好的 AWQ 模型，运行与 Phase 1 完全相同的 14 个指标，
并生成与 FP16 基线的对比表。

前提：
  1. 已运行 quantization/awq_quantize.py 完成量化
  2. models/qwen2-7b-awq/ 目录存在且完整

结果目录默认按时间戳自动命名（不覆盖历史结果）：
    单卡：results/awq_w4g128_single_YYYYMMDD_HHMM/
    多卡：results/awq_w4g128_multi_YYYYMMDD_HHMM/

用法：
    cd ~/research/adaptive_kv_quant && source venv/bin/activate
    mkdir -p logs

    # 单卡完整评测（推荐，约 30–60 分钟）
    nohup python experiments/step2_awq_eval.py --single_gpu \\
        > logs/awq_single.log 2>&1 & echo "PID: $!"

    # 跳过 lm_eval（节省时间，只跑 PPL + profiling）
    python experiments/step2_awq_eval.py --single_gpu --skip_zeroshot

    # 与指定的 FP16 基线对比（默认用 ./results/baseline_summary.json）
    python experiments/step2_awq_eval.py --single_gpu \\
        --fp16_results_dir results/fp16_qwen2-7b_single_20260418_1430
"""

import argparse
import json
import logging
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

# 数据集缓存重定向到项目目录内 —— 在 import datasets / lm_eval 之前设置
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


def load_awq_model(cfg: dict, fuse_layers: bool = False, reserve_gb: float = 2.0,
                   single_gpu: bool = False):
    """
    加载 AWQ 量化模型。

    参数
    ----
    fuse_layers : bool
        True：启用 AWQ kernel 融合（仅对单卡 profiling 有正向收益）。
        False：不融合（PPL、zero-shot 及多卡场景均应关闭）。
    reserve_gb : float
        多卡模式下每张 GPU 预留显存（单卡模式忽略此参数）。
    single_gpu : bool
        True：cuda:0 单卡加载（AWQ 模型 ~5.3 GB，远小于 23.5 GB）。
        False：device_map="auto" 多卡分布（旧行为）。

    返回
    ----
    (model, tokenizer, weight_mem_mb)
    """
    awq_path = cfg["model"]["awq_path"]

    if single_gpu:
        # AutoAWQ from_quantized 内部调用 load_checkpoint_and_dispatch，不接受 "cuda:0"，
        # 须用 "auto" + max_memory 限制只开放 GPU 0，强制整个模型落在单卡上
        device_map = "auto"
        n_gpus = torch.cuda.device_count()
        max_mem = {0: "20GiB"}
        max_mem.update({i: "0GiB" for i in range(1, n_gpus)})
        logger.info(f"加载 AWQ 模型（单卡模式，GPU 0 only）: {awq_path}")
    else:
        device_map = "auto"
        max_mem    = get_max_memory(reserve_gb=reserve_gb)
        logger.info(f"加载 AWQ 模型（多卡模式）: {awq_path}")

    logger.info(f"fuse_layers={fuse_layers}, device_map={device_map}")

    tokenizer = AutoTokenizer.from_pretrained(awq_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        awq_path,
        fuse_layers=fuse_layers,
        device_map=device_map,
        max_memory=max_mem,
        trust_remote_code=True,
    )
    model.eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    logger.info(f"模型加载完成，参数量: {n_params:.2f}B（含 scale/zero_point）")

    # AutoAWQForCausalLM 不继承自 transformers.PreTrainedModel，
    # 缺少 lm_eval HFLM 所需的若干属性和方法，手动补丁。
    # （lm_eval HFLM 会依次访问 .device、.config、.tie_weights() 等）
    if not hasattr(model, "device"):
        model.device = next(model.parameters()).device
    if not hasattr(model, "dtype"):
        model.dtype = next(model.parameters()).dtype
    if not hasattr(model, "tie_weights"):
        model.tie_weights = lambda: None  # no-op，AWQ 模型无需绑定 embedding 权重

    # 记录加载后的权重显存（不含任何推理缓存）
    weight_mem_mb = sum(
        torch.cuda.memory_allocated(i)
        for i in range(torch.cuda.device_count())
    ) / 1024**2
    gpu_count = 1 if single_gpu else torch.cuda.device_count()
    logger.info(f"权重显存（{gpu_count} 卡合计）: {weight_mem_mb:.0f} MB ({weight_mem_mb/1024:.2f} GB)")
    logger.info("GPU 状态：")
    print_gpu_summary()

    return model, tokenizer, round(weight_mem_mb, 1)


def release_model(model):
    del model
    torch.cuda.empty_cache()
    logger.info("模型已释放，显存已清理")


def load_fp16_baseline(fp16_dir: str) -> dict:
    """
    加载 Phase 1 FP16 基线的汇总 JSON，用于生成对比表。
    若文件不存在，返回空 dict（对比表将显示 N/A）。
    """
    summary_path = os.path.join(fp16_dir, "baseline_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            return json.load(f)
    logger.warning(f"找不到 FP16 基线汇总: {summary_path}，跳过对比")
    return {}


def build_comparison(awq_summary: dict, fp16_summary: dict) -> dict:
    """
    生成 AWQ vs FP16 对比表，方便直接填论文。
    """
    cmp = {}

    # PPL
    cmp["ppl"] = {
        "fp16": fp16_summary.get("ppl", "N/A"),
        "awq":  awq_summary.get("ppl",  "N/A"),
    }
    if isinstance(cmp["ppl"]["fp16"], float) and isinstance(cmp["ppl"]["awq"], float):
        cmp["ppl"]["delta"] = round(cmp["ppl"]["awq"] - cmp["ppl"]["fp16"], 4)

    # 零样本准确率（容错：zeroshot 字段可能因评测失败而为错误字符串）
    cmp["zeroshot"] = {}
    fp16_zs = fp16_summary.get("zeroshot", {})
    awq_zs  = awq_summary.get("zeroshot",  {})
    if not isinstance(fp16_zs, dict): fp16_zs = {}
    if not isinstance(awq_zs,  dict): awq_zs  = {}
    for task in ["piqa", "hellaswag", "lambada_openai", "winogrande"]:
        fp16_acc = fp16_zs.get(task, "N/A")
        awq_acc  = awq_zs.get(task,  "N/A")
        entry = {"fp16": fp16_acc, "awq": awq_acc}
        if isinstance(fp16_acc, float) and isinstance(awq_acc, float):
            entry["delta"] = round(awq_acc - fp16_acc, 4)
        cmp["zeroshot"][task] = entry

    # 延迟/显存（三档 context）
    cmp["profiling"] = {}
    fp16_prof = fp16_summary.get("profiling", {})
    awq_prof  = awq_summary.get("profiling",  {})
    for ctx in ["512", "2048", "4096"]:
        fp16_m = fp16_prof.get(ctx, {})
        awq_m  = awq_prof.get(ctx,  {})
        entry = {}
        for metric, key in [("ttft_ms", "ttft_ms"),
                             ("tokens_per_sec", "decode_tokens_per_sec"),
                             ("peak_mem_mb", "peak_memory_mb")]:
            f = fp16_m.get(key, "N/A")
            a = awq_m.get(key,  "N/A")
            e = {"fp16": f, "awq": a}
            if isinstance(f, (int, float)) and isinstance(a, (int, float)):
                if metric == "tokens_per_sec":
                    e["speedup"] = round(a / f, 3) if f else "N/A"
                elif metric == "peak_mem_mb":
                    e["reduction_pct"] = round((1 - a / f) * 100, 1) if f else "N/A"
                else:
                    e["delta"] = round(a - f, 2)
            entry[metric] = e
        cmp["profiling"][f"ctx_{ctx}"] = entry

    return cmp


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 2: AWQ W4A16 模型评测")
    parser.add_argument("--config",         type=str,   default="configs/awq.yaml")
    parser.add_argument("--reserve_gb",     type=float, default=2.0,
                        help="每张 GPU 预留显存缓冲 (GB)，AWQ 模型小，默认 2.0 已够")
    parser.add_argument("--skip_ppl",       action="store_true")
    parser.add_argument("--skip_zeroshot",  action="store_true")
    parser.add_argument("--skip_profile",   action="store_true")
    parser.add_argument("--only_profile",   action="store_true")
    parser.add_argument("--single_gpu",     action="store_true",
                        help="使用单卡（cuda:0）运行。AWQ 模型 ~5.3GB，单卡即可容纳，"
                             "且 INT4 GEMV kernel 在单卡下有 2–3× 速度优势。")
    parser.add_argument("--output_dir",     type=str, default=None,
                        help="手动指定输出目录（覆盖自动命名）。不填则自动生成带时间戳的目录，"
                             "格式：results/awq_w<bits>g<group>_<single|multi>_YYYYMMDD_HHMM")
    parser.add_argument("--fp16_results_dir", type=str, default=None,
                        help="FP16 基线结果目录，用于生成对比表。"
                             "默认：config 中的 fp16_results_dir（./results）。"
                             "单卡对比时指定单卡 FP16 目录，"
                             "如 --fp16_results_dir results/fp16_qwen2-7b_single_20260418_1430")
    parser.add_argument("--fuse_layers_profiling", action="store_true",
                        help="Profiling 阶段启用 fuse_layers=True（默认 False）。"
                             "注意：autoawq 0.2.9 的 fuse_layers=True 会将 INT4 权重在加载时"
                             "反量化为 FP16（内存从 ~5.3GB 膨胀至 ~15.7GB），"
                             "消除显存带宽优势，实测 decode 速度反而不如 FP16。"
                             "建议保持默认 False，使用真正的 INT4 GEMM kernel 测速。")
    parser.add_argument("--use_vllm",      action="store_true",
                        help="Profiling 阶段改用 vLLM 引擎（其余阶段 PPL/零样本不变）。"
                             "vLLM 自动检测 config.json 中的 quantization_config，"
                             "在 RTX 4090 上为 AWQ W4A16 选择 Marlin kernel（比 AutoAWQ GEMM 快 2–4×）。"
                             "结果目录自动加 _vllm 后缀。")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90,
                        help="vLLM KV cache 预留比例，仅 --use_vllm 时生效，默认 0.90")
    args = parser.parse_args()

    if args.only_profile:
        args.skip_ppl = True
        args.skip_zeroshot = True

    cfg        = load_config(args.config)
    model_name = cfg["model"]["name"]        # "qwen2-7b-awq"
    gpu_mode   = "single" if args.single_gpu else "multi"
    backend    = "vllm" if args.use_vllm else "hf"
    q          = cfg["quantization"]

    if args.output_dir:
        out_dir = args.output_dir
    else:
        # 自动生成：results/awq_w4g128_single_20260418_1430
        #          results/awq_w4g128_single_vllm_20260418_1430（vLLM 模式）
        quant_tag = f"w{q['bits']}g{q['group_size']}"
        out_dir   = make_run_dir(f"awq_{quant_tag}", gpu_mode=gpu_mode, backend=backend)

    logger.info(f"输出目录: {out_dir}  GPU 模式: {gpu_mode}")
    awq_path   = cfg["model"]["awq_path"]

    # 检查量化模型是否存在
    if not os.path.exists(os.path.join(awq_path, "config.json")):
        logger.error(f"AWQ 模型不存在: {awq_path}")
        logger.error("请先运行量化脚本：")
        logger.error("  python quantization/awq_quantize.py --config configs/awq.yaml")
        sys.exit(1)

    # 从已有结果文件预填充 summary（避免 --skip_xxx 导致部分字段丢失）
    summary = {
        "model":      model_name,
        "config":     args.config,
        "awq_path":   awq_path,
        "gpu_mode":   gpu_mode,
        "backend":    backend,
        "output_dir": out_dir,
        "reserve_gb": args.reserve_gb,
    }
    _ppl_file      = f"{out_dir}/ppl/{model_name}_ppl.json"
    _profile_file  = f"{out_dir}/latency/{model_name}_profile.json"
    _zeroshot_file = f"{out_dir}/zeroshot/{model_name}_zeroshot.json"
    if args.skip_ppl and os.path.exists(_ppl_file):
        with open(_ppl_file) as _f:
            summary["ppl"] = json.load(_f).get("ppl")
        logger.info(f"从已有文件读取 PPL: {summary['ppl']} ({_ppl_file})")
    if args.skip_profile and os.path.exists(_profile_file):
        with open(_profile_file) as _f:
            summary["profiling"] = json.load(_f)
        logger.info(f"从已有文件读取 profiling 结果 ({_profile_file})")
    if args.skip_zeroshot and os.path.exists(_zeroshot_file):
        with open(_zeroshot_file) as _f:
            zs = json.load(_f)
            summary["zeroshot"] = {
                t: v.get("acc_norm", v.get("acc", "N/A"))
                for t, v in zs.items() if not t.startswith("_")
            }
        logger.info(f"从已有文件读取 zeroshot 结果 ({_zeroshot_file})")
    total_start = time.time()

    # ------------------------------------------------------------------ #
    # 1. WikiText-2 PPL
    # ------------------------------------------------------------------ #
    if not args.skip_ppl:
        logger.info("\n" + "=" * 60)
        logger.info("[ 1/3 ] WikiText-2 Perplexity（AWQ 模型）")
        logger.info("=" * 60)
        try:
            # PPL 用 fuse_layers=False：保证 forward 语义与 transformers 一致
            model, tokenizer, weight_mem_mb = load_awq_model(
                cfg, fuse_layers=False, reserve_gb=args.reserve_gb,
                single_gpu=args.single_gpu,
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
            save_json(ppl_result, f"{out_dir}/ppl/{model_name}_ppl.json")
            summary["ppl"] = ppl_result["ppl"]
            logger.info(f"PPL = {ppl_result['ppl']}")
        except Exception as e:
            logger.error(f"PPL 评测失败: {e}", exc_info=True)
            summary["ppl"] = f"ERROR: {e}"
        finally:
            if "model" in dir():
                release_model(model)
    else:
        logger.info("跳过 PPL 评测")

    # ------------------------------------------------------------------ #
    # 2. 零样本任务
    # ------------------------------------------------------------------ #
    # 注意：transformers 5.5.0 加载 AWQ 模型需要 gptqmodel，而不是 autoawq。
    # 解决方案：用 AutoAWQForCausalLM.from_quantized 预加载模型，
    #           再将模型对象传给 lm_eval 的 HFLM 接口（run_zeroshot 的 pretrained_model 参数），
    #           绕过 transformers 内部的 AWQ 加载路径。
    # ------------------------------------------------------------------ #
    if not args.skip_zeroshot:
        logger.info("\n" + "=" * 60)
        logger.info("[ 2/3 ] 零样本任务评测（预加载 AWQ 模型 → lm_eval HFLM）")
        logger.info("=" * 60)
        logger.info("使用预加载模型方式：绕过 transformers 5.5.0 对 AWQ 模型要求 gptqmodel 的限制")
        try:
            # 零样本评测用 fuse_layers=False（lm_eval 计算 logits 时需要标准 forward 语义）
            model_zs, tokenizer_zs, _ = load_awq_model(
                cfg, fuse_layers=False, reserve_gb=args.reserve_gb,
                single_gpu=args.single_gpu,
            )
            zs_cfg = cfg["evaluation"]["zeroshot"]
            zs_result = run_zeroshot(
                model_path=awq_path,
                tasks=zs_cfg["tasks"],
                num_fewshot=zs_cfg["num_fewshot"],
                batch_size=zs_cfg["batch_size"],
                dtype=cfg["model"]["dtype"],
                reserve_gb=args.reserve_gb,
                pretrained_model=model_zs,        # 预加载模型，绕过 transformers AWQ 路径
                pretrained_tokenizer=tokenizer_zs,
            )
            save_json(zs_result, f"{out_dir}/zeroshot/{model_name}_zeroshot.json")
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
            torch.cuda.empty_cache()
    else:
        logger.info("跳过零样本评测")

    # ------------------------------------------------------------------ #
    # 3. 延迟与显存 Profiling
    # ------------------------------------------------------------------ #
    if not args.skip_profile:
        logger.info("\n" + "=" * 60)
        logger.info(f"[ 3/3 ] 延迟与显存 Profiling（AWQ 模型，backend={backend}）")
        logger.info("=" * 60)
        prof_cfg = cfg["evaluation"]["profiling"]
        try:
            if args.use_vllm:
                # vLLM 自动从 config.json 检测 quantization_config，
                # 在 RTX 4090（Ada）上自动选择 AWQ Marlin kernel
                logger.info("使用 vLLM 引擎 profiling（AWQ + Marlin kernel）")
                profile_result = profile_vllm(
                    model_path=cfg["model"]["awq_path"],
                    dtype=cfg["model"]["dtype"],
                    tensor_parallel_size=1 if args.single_gpu else torch.cuda.device_count(),
                    context_lengths=prof_cfg["context_lengths"],
                    generation_length=prof_cfg["generation_length"],
                    n_warmup=prof_cfg["n_warmup"],
                    n_runs=prof_cfg["n_runs"],
                    gpu_memory_utilization=args.gpu_memory_utilization,
                )
            else:
                # AutoAWQ HF 后端（on-the-fly GEMM 反量化，比 FP16 慢，见 docs/awq_single_gpu_notes.md 问题 D）
                prof_fuse = args.fuse_layers_profiling
                logger.info(f"使用 AutoAWQ HF 后端 profiling（fuse_layers={prof_fuse}）")
                model, tokenizer, weight_mem_mb = load_awq_model(
                    cfg, fuse_layers=prof_fuse, reserve_gb=args.reserve_gb,
                    single_gpu=args.single_gpu,
                )
                summary["weight_mem_mb"] = weight_mem_mb
                profile_result = profile_memory_and_latency(
                    model, tokenizer,
                    context_lengths=prof_cfg["context_lengths"],
                    generation_length=prof_cfg["generation_length"],
                    n_warmup=prof_cfg["n_warmup"],
                    n_runs=prof_cfg["n_runs"],
                    batch_size=prof_cfg["batch_size"],
                )
                release_model(model)
            save_json(profile_result, f"{out_dir}/latency/{model_name}_profile.json")
            summary["profiling"] = profile_result
        except Exception as e:
            logger.error(f"Profiling 失败: {e}", exc_info=True)
            summary["profiling"] = f"ERROR: {e}"
    else:
        logger.info("跳过 Profiling")

    # ------------------------------------------------------------------ #
    # 汇总 + 与 FP16 基线对比
    # ------------------------------------------------------------------ #
    summary["total_elapsed_sec"] = round(time.time() - total_start, 2)
    save_json(summary, f"{out_dir}/awq_summary.json")

    fp16_dir = args.fp16_results_dir or cfg.get("fp16_results_dir", "./results")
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
        logger.info("\n  --- tokens/s 与 FP16 基线对比 ---")
        fp16_prof = fp16_summary.get("profiling", {})
        awq_prof  = summary.get("profiling", {})
        for ctx in ["512", "2048", "4096"]:
            fp16_tps = fp16_prof.get(ctx, {}).get("decode_tokens_per_sec", None)
            awq_tps  = awq_prof.get(ctx,  {}).get("decode_tokens_per_sec", None)
            if fp16_tps and awq_tps:
                speedup = awq_tps / fp16_tps
                logger.info(
                    f"  ctx={ctx:>5} tok  "
                    f"FP16={fp16_tps:>6.1f} tps  "
                    f"AWQ={awq_tps:>6.1f} tps  "
                    f"speedup={speedup:.2f}×"
                )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
