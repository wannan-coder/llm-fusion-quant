"""
AWQ W4A16 离线量化脚本。

功能：
  1. 从 FP16 模型路径加载原始模型
  2. 用 WikiText-2 train 集（128 条）作为校准数据统计激活分布
  3. 执行 AWQ 逐层量化（bits=4, group_size=128, zero_point=True）
  4. 保存量化模型到 models/qwen2-7b-awq/
  5. 记录全程耗时、显存用量等信息到 results/awq/quantize_info.json

用法（建议后台运行，约 25–50 分钟）：
    cd ~/research/adaptive_kv_quant && source venv/bin/activate
    mkdir -p logs
    nohup python quantization/awq_quantize.py --config configs/awq.yaml \\
        > logs/awq_quantize.log 2>&1 &
    tail -f logs/awq_quantize.log   # 实时查看进度

注意：
  - 量化过程是破坏性操作，但只写入 awq_path，不修改 fp16_path（原模型只读）
  - 若 awq_path 已存在且包含完整模型文件，脚本默认跳过量化（--force 强制重新量化）
  - 量化峰值显存约 14–16 GB（与 FP16 模型相同），4× RTX 4090 无压力
"""

import argparse
import json
import logging
import os
import sys
import time
import warnings

# 屏蔽 AutoAWQ 弃用警告（功能正常，只是作者宣布停止维护）
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 数据集缓存重定向到项目目录内 —— 必须在 import datasets 之前设置
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))

import torch
import yaml
from datasets import load_dataset
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

sys.path.insert(0, _PROJECT_ROOT)
from utils.gpu_utils import get_max_memory, print_gpu_summary

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s %(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 校准数据加载
# ---------------------------------------------------------------------------

def load_calib_data(cfg: dict, tokenizer) -> list:
    """
    从 WikiText-2 train split 加载 calib_n_samples 条校准文本。

    AutoAWQ 的 model.quantize() 接受 List[str] 作为 calib_data。
    每条文本会被 tokenizer 截断到 calib_seq_len tokens。

    WikiText-2 train split 是标准校准选择：
    - 与 PPL 评测的 test split 不重叠，无"数据泄露"
    - AWQ 对校准数据不敏感，128 条已足够稳定
    """
    q_cfg = cfg["quantization"]
    dataset_name   = q_cfg["calib_dataset"]
    dataset_subset = q_cfg["calib_subset"]
    dataset_split  = q_cfg["calib_split"]
    n_samples      = q_cfg["calib_n_samples"]
    seq_len        = q_cfg["calib_seq_len"]

    logger.info(f"加载校准数据: {dataset_name}/{dataset_subset} split={dataset_split}")
    # trust_remote_code 在 datasets >= 3.x 中不再被 wikitext 等官方数据集支持（会报警告）
    # 本地已缓存，HF_DATASETS_CACHE 已设置，直接加载
    ds = load_dataset(dataset_name, dataset_subset, split=dataset_split)

    # 过滤空行，取前 n_samples 条非空文本
    texts = [t.strip() for t in ds["text"] if len(t.strip()) > 20]
    texts = texts[:n_samples]

    logger.info(f"校准样本数: {len(texts)}，每条截断至 {seq_len} tokens")
    logger.info(f"示例文本（前 80 字符）: {texts[0][:80]!r}...")
    return texts


# ---------------------------------------------------------------------------
# 量化主函数
# ---------------------------------------------------------------------------

def run_quantization(cfg: dict, force: bool = False) -> dict:
    """
    执行 AWQ 量化并保存模型。

    返回量化信息 dict，包含耗时、显存、模型路径等，供写入 JSON。
    """
    fp16_path = cfg["model"]["fp16_path"]
    awq_path  = cfg["model"]["awq_path"]
    q_cfg     = cfg["quantization"]

    # ------------------------------------------------------------------
    # 检查量化结果是否已存在
    # ------------------------------------------------------------------
    config_file = os.path.join(awq_path, "config.json")
    if os.path.exists(config_file) and not force:
        logger.info(f"[SKIP] AWQ 模型已存在: {awq_path}")
        logger.info("[SKIP] 如需重新量化，使用 --force 参数")
        # 仍然返回模型大小信息
        disk_mb = _get_dir_size_mb(awq_path)
        return {"status": "skipped", "awq_path": awq_path, "disk_size_mb": round(disk_mb, 1)}

    os.makedirs(awq_path, exist_ok=True)
    info = {"status": "ok", "awq_path": awq_path}
    total_start = time.time()

    # ------------------------------------------------------------------
    # 1. 加载 FP16 原始模型
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info(f"[ 1/4 ] 加载 FP16 模型: {fp16_path}")
    logger.info("=" * 60)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(fp16_path, trust_remote_code=True)

    # AWQ 的 from_pretrained 与 transformers 的接口类似
    # 量化阶段不需要 max_memory 限制，让模型尽量放在 GPU 上（更快）
    model = AutoAWQForCausalLM.from_pretrained(
        fp16_path,
        device_map="auto",
        trust_remote_code=True,
        # safetensors=True 自动检测
    )

    info["model_load_sec"] = round(time.time() - t0, 1)
    logger.info(f"模型加载完成，耗时 {info['model_load_sec']}s")
    logger.info("加载后 GPU 状态：")
    print_gpu_summary()

    # 记录 FP16 模型在 GPU 上占用的权重显存
    info["fp16_weight_mem_mb"] = round(
        sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1024**2,
        1
    )
    logger.info(f"FP16 权重显存（4 卡合计）: {info['fp16_weight_mem_mb']:.0f} MB")

    # ------------------------------------------------------------------
    # 2. 加载校准数据
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("[ 2/4 ] 加载校准数据")
    logger.info("=" * 60)
    t0 = time.time()
    calib_data = load_calib_data(cfg, tokenizer)
    info["calib_load_sec"] = round(time.time() - t0, 1)

    # ------------------------------------------------------------------
    # 3. 执行量化
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("[ 3/4 ] 执行 AWQ 量化（逐层搜索 scale，可能需要 25–50 分钟）")
    logger.info("=" * 60)
    logger.info(
        f"量化参数: bits={q_cfg['bits']}, group_size={q_cfg['group_size']}, "
        f"zero_point={q_cfg['zero_point']}, version={q_cfg['version']!r}"
    )

    quant_config = {
        "zero_point": q_cfg["zero_point"],
        "q_group_size": q_cfg["group_size"],
        "w_bit": q_cfg["bits"],
        "version": q_cfg["version"],
    }

    t0 = time.time()
    # 进度会通过 tqdm 直接打印到 stdout/stderr
    model.quantize(
        tokenizer,
        quant_config=quant_config,
        calib_data=calib_data,
    )
    info["quantize_sec"] = round(time.time() - t0, 1)
    logger.info(f"量化完成，耗时 {info['quantize_sec']}s（{info['quantize_sec']/60:.1f} 分钟）")

    # ------------------------------------------------------------------
    # 4. 保存量化模型
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info(f"[ 4/4 ] 保存量化模型到: {awq_path}")
    logger.info("=" * 60)
    t0 = time.time()
    model.save_quantized(awq_path)
    tokenizer.save_pretrained(awq_path)
    info["save_sec"] = round(time.time() - t0, 1)

    # 记录保存后模型大小
    disk_mb = _get_dir_size_mb(awq_path)
    info["disk_size_mb"] = round(disk_mb, 1)
    logger.info(f"保存完成，耗时 {info['save_sec']}s，磁盘大小 {disk_mb:.0f} MB ({disk_mb/1024:.2f} GB)")

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    info["total_sec"] = round(time.time() - total_start, 1)
    info["quant_config"] = quant_config
    logger.info(f"\n量化流程总耗时: {info['total_sec']}s（{info['total_sec']/60:.1f} 分钟）")

    return info


def _get_dir_size_mb(path: str) -> float:
    """递归计算目录下所有文件的总大小（MB）。"""
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for fname in filenames:
            total += os.path.getsize(os.path.join(dirpath, fname))
    return total / 1024**2


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="AWQ W4A16 离线量化")
    parser.add_argument("--config",   type=str,  default="configs/awq.yaml",
                        help="实验配置文件路径")
    parser.add_argument("--force",    action="store_true",
                        help="即使 AWQ 模型已存在也重新量化（覆盖）")
    parser.add_argument("--output",   type=str,  default=None,
                        help="量化信息 JSON 保存路径，默认 results/awq/quantize_info.json")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    logger.info("=" * 60)
    logger.info("AWQ W4A16 量化脚本启动")
    logger.info(f"配置文件  : {args.config}")
    logger.info(f"FP16 路径 : {cfg['model']['fp16_path']}")
    logger.info(f"AWQ 路径  : {cfg['model']['awq_path']}")
    logger.info("=" * 60)

    info = run_quantization(cfg, force=args.force)

    # 保存量化信息
    out_path = args.output or os.path.join(cfg["output_dir"], "quantize_info.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    logger.info(f"量化信息已保存到: {out_path}")

    if info["status"] == "ok":
        logger.info("\n下一步：运行评测脚本")
        logger.info("  python experiments/step2_awq_eval.py --config configs/awq.yaml")


if __name__ == "__main__":
    main()
