"""
Step 5A：Per-layer KV Cache 量化灵敏度分析。

基于 FP16 模型在 wikitext-2 校准集上，计算每个 transformer 层的 KV cache 量化灵敏度：
对 k_proj / v_proj 输出做 INT2 与 INT4 量化，记录重建误差比（sensitivity_ratio）。
sensitivity_ratio 越大 → 该层越敏感 → 应分配更高精度（INT4）。

输出
----
results/sensitivity_qwen2-7b_single_YYYYMMDD_HHMM/
  sensitivity.json             — per-layer {k/v_mse_int2/4, sensitivity_ratio}
  precision_map_2.5bit.json   — {layer_idx: nbits} 精度分配结果（target 2.5-bit）
  sensitivity_summary.json    — 实验摘要（配置、运行时长、top INT4 层）

前提
----
  - models/qwen2-7b/ 已存在（FP16 模型，用于干净的灵敏度信号）
  - pip install hqq==0.2.8.post1  （已安装）

用法
----
    cd ~/research/adaptive_kv_quant && source venv/bin/activate
    mkdir -p logs

    # 完整分析（约 20–30 分钟，128 样本 × 512 token × 28 层）
    nohup python experiments/step5a_kv_sensitivity.py --single_gpu \\
        > logs/sensitivity_single.log 2>&1 & echo "PID: $!"

    # 快速验证（16 样本，约 3 分钟）
    python experiments/step5a_kv_sensitivity.py --single_gpu --num_samples 16

    # 指定目标比特数（默认 2.5）
    python experiments/step5a_kv_sensitivity.py --single_gpu --target_bits 3.0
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
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, _PROJECT_ROOT)
from utils.gpu_utils import print_gpu_summary
from utils.run_utils  import make_run_dir
from quantization.kivi import run_sensitivity_analysis, assign_precision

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


def load_fp16_model(cfg: dict, single_gpu: bool = False):
    """
    加载 FP16 模型用于灵敏度分析。

    使用 FP16 而非 AWQ 的原因：避免权重量化误差污染 KV cache 灵敏度信号。
    若用 AWQ 模型，k_proj/v_proj 输出已受 W4 量化影响，
    测出的灵敏度混合了权重误差和 KV 量化误差，难以分离。

    返回
    ----
    (model, tokenizer)
    """
    fp16_path = cfg["model"]["fp16_path"]

    if not os.path.exists(os.path.join(fp16_path, "config.json")):
        logger.error(f"FP16 模型不存在: {fp16_path}")
        logger.error("请先准备 FP16 模型，或从 HuggingFace 下载：")
        logger.error("  huggingface-cli download Qwen/Qwen2-7B --local-dir models/qwen2-7b")
        sys.exit(1)

    dtype = getattr(torch, cfg["model"].get("dtype", "float16"))

    if single_gpu:
        n_gpus = torch.cuda.device_count()
        max_mem = {0: "20GiB"}
        max_mem.update({i: "0GiB" for i in range(1, n_gpus)})
        device_map = "auto"
        logger.info(f"加载 FP16 模型（单卡 GPU 0）: {fp16_path}")
    else:
        device_map = "auto"
        max_mem = None
        logger.info(f"加载 FP16 模型（多卡）: {fp16_path}")

    tokenizer = AutoTokenizer.from_pretrained(fp16_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        fp16_path,
        torch_dtype=dtype,
        device_map=device_map,
        max_memory=max_mem,
        trust_remote_code=True,
    )
    model.eval()

    vram = sum(
        torch.cuda.memory_allocated(i)
        for i in range(torch.cuda.device_count())
    ) / 1024 ** 2
    logger.info(f"模型加载完成，权重显存: {vram:.0f} MB ({vram/1024:.2f} GB)")
    print_gpu_summary()

    return model, tokenizer


def load_calib_texts(cfg: dict, num_samples: int, seq_len: int) -> list:
    """
    加载 wikitext-2 训练集文本，用于校准灵敏度分析。

    确保校准集不与 PPL 评测的 test 集重叠（split=train）。

    返回
    ----
    list[str]，足够覆盖 num_samples × seq_len tokens 的文本
    """
    sens_cfg = cfg["sensitivity"]
    dataset_name = sens_cfg.get("dataset",  "wikitext")
    subset       = sens_cfg.get("subset",   "wikitext-2-raw-v1")
    split        = sens_cfg.get("split",    "train")

    logger.info(f"加载校准数据集: {dataset_name}/{subset} [{split}]")
    ds = load_dataset(dataset_name, subset, split=split, trust_remote_code=True)

    # 取非空文本
    texts = [t for t in ds["text"] if len(t.strip()) > 50]
    logger.info(f"可用文本: {len(texts)} 条  (需要覆盖 {num_samples}×{seq_len} token)")
    return texts


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 5A: Per-layer KV Cache 量化灵敏度分析")
    parser.add_argument("--config",      type=str,   default="configs/adaptive_kv.yaml")
    parser.add_argument("--num_samples", type=int,   default=None,
                        help="校准样本数，默认使用 config 中的值（128）")
    parser.add_argument("--seq_len",     type=int,   default=None,
                        help="每样本 token 数，默认使用 config 中的值（512）")
    parser.add_argument("--target_bits", type=float, default=None,
                        help="精度分配目标比特数，默认使用 config 中的值（2.5）")
    parser.add_argument("--single_gpu",  action="store_true",
                        help="单卡模式（cuda:0）。FP16 ~14.2 GB，需 24GB GPU。")
    parser.add_argument("--output_dir",  type=str,   default=None)
    args = parser.parse_args()

    cfg        = load_config(args.config)
    sens_cfg   = cfg["sensitivity"]
    kv_cfg     = cfg["kv_quant"]
    gpu_mode   = "single" if args.single_gpu else "multi"

    num_samples = args.num_samples or sens_cfg.get("num_samples", 128)
    seq_len     = args.seq_len     or sens_cfg.get("seq_len",     512)
    target_bits = args.target_bits or kv_cfg.get("target_bits",  2.5)
    nbits_low   = kv_cfg.get("nbits_low",  2)
    nbits_high  = kv_cfg.get("nbits_high", 4)
    axis        = kv_cfg.get("axis_key",   0)
    group_size  = kv_cfg.get("q_group_size", 64)

    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = make_run_dir("sensitivity_qwen2-7b", gpu_mode=gpu_mode)

    logger.info(f"输出目录:    {out_dir}")
    logger.info(f"校准配置:    {num_samples} 样本 × {seq_len} token")
    logger.info(f"精度目标:    {target_bits:.1f} bit  "
                f"(INT{nbits_low} + INT{nbits_high}，axis={axis}，group={group_size})")

    total_start = time.time()

    # ------------------------------------------------------------------ #
    # 1. 加载 FP16 模型 + 校准数据
    # ------------------------------------------------------------------ #
    model, tokenizer = load_fp16_model(cfg, single_gpu=args.single_gpu)
    calib_texts = load_calib_texts(cfg, num_samples=num_samples, seq_len=seq_len)

    # ------------------------------------------------------------------ #
    # 2. 灵敏度分析
    # ------------------------------------------------------------------ #
    logger.info("\n" + "=" * 60)
    logger.info("[ 1/2 ] Per-layer KV Cache 灵敏度分析")
    logger.info("  策略：在 FP16 模型上对 k_proj/v_proj 输出做 INT2/INT4 量化，")
    logger.info("         在 hook 内即时计算 MSE，避免缓存大张量。")
    logger.info("=" * 60)

    try:
        sensitivity = run_sensitivity_analysis(
            model, tokenizer, calib_texts,
            num_samples=num_samples,
            seq_len=seq_len,
            axis=axis,
            group_size=group_size,
        )
        save_json(sensitivity, f"{out_dir}/sensitivity.json")
    except Exception as e:
        logger.error(f"灵敏度分析失败: {e}", exc_info=True)
        sys.exit(1)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("FP16 模型已释放")

    # ------------------------------------------------------------------ #
    # 3. 精度分配
    # ------------------------------------------------------------------ #
    logger.info("\n" + "=" * 60)
    logger.info(f"[ 2/2 ] 精度分配（target={target_bits} bit）")
    logger.info("=" * 60)

    layer_precision_map = assign_precision(
        sensitivity,
        target_bits=target_bits,
        nbits_low=nbits_low,
        nbits_high=nbits_high,
    )

    # 确保 key 为 int（JSON 序列化会变成 str，后续加载需要注意）
    precision_map_serializable = {str(k): v for k, v in layer_precision_map.items()}
    target_str = str(target_bits).replace(".", "p")
    save_json(precision_map_serializable, f"{out_dir}/precision_map_{target_str}bit.json")

    # ------------------------------------------------------------------ #
    # 4. 汇总
    # ------------------------------------------------------------------ #
    n_layers = len(sensitivity)
    int4_layers = sorted(k for k, v in layer_precision_map.items() if v == nbits_high)
    int2_layers = sorted(k for k, v in layer_precision_map.items() if v == nbits_low)
    actual_avg  = sum(layer_precision_map.values()) / n_layers

    ratios_sorted = sorted(
        [(i, sensitivity[i]["sensitivity_ratio"]) for i in sensitivity],
        key=lambda x: x[1], reverse=True
    )
    top5  = [(i, round(r, 3)) for i, r in ratios_sorted[:5]]
    bot5  = [(i, round(r, 3)) for i, r in ratios_sorted[-5:]]

    elapsed = round(time.time() - total_start, 2)
    summary = {
        "model":           cfg["model"]["fp16_path"],
        "config":          args.config,
        "gpu_mode":        gpu_mode,
        "num_samples":     num_samples,
        "seq_len":         seq_len,
        "axis":            axis,
        "group_size":      group_size,
        "target_bits":     target_bits,
        "nbits_low":       nbits_low,
        "nbits_high":      nbits_high,
        "n_layers":        n_layers,
        "n_int4":          len(int4_layers),
        "n_int2":          len(int2_layers),
        "actual_avg_bits": round(actual_avg, 4),
        "int4_layers":     int4_layers,
        "int2_layers":     int2_layers,
        "top5_sensitive":  top5,
        "bot5_robust":     bot5,
        "output_dir":      out_dir,
        "elapsed_sec":     elapsed,
    }
    save_json(summary, f"{out_dir}/sensitivity_summary.json")

    # ------------------------------------------------------------------ #
    # 打印摘要
    # ------------------------------------------------------------------ #
    logger.info("\n" + "=" * 60)
    logger.info("灵敏度分析完成！")
    logger.info(f"  总层数:       {n_layers}")
    logger.info(f"  INT{nbits_high} 层（敏感）:  {len(int4_layers)} 层  → {int4_layers}")
    logger.info(f"  INT{nbits_low} 层（鲁棒）:  {len(int2_layers)} 层")
    logger.info(f"  实际均值:     {actual_avg:.4f} bit  (目标 {target_bits} bit)")
    logger.info(f"  最敏感 5 层:  {top5}")
    logger.info(f"  最鲁棒 5 层:  {bot5}")
    logger.info(f"  运行时长:     {elapsed:.0f}s")
    logger.info(f"  输出目录:     {out_dir}")
    logger.info(f"  精度分配文件: {out_dir}/precision_map_{target_str}bit.json")
    logger.info("=" * 60)
    logger.info("下一步：使用精度分配文件运行 Step 5B 自适应 KV 评测：")
    logger.info(
        f"  python experiments/step5b_adaptive_eval.py --single_gpu "
        f"--sensitivity_dir {out_dir}"
    )


if __name__ == "__main__":
    main()
