"""
零样本任务准确率评估模块（基于 lm_eval 0.4.x）。

用法（通常由 step1_fp16_baseline.py 调用，也可单独运行）：
    python eval/run_zeroshot.py --model_path ./models/qwen2-7b --config configs/baseline.yaml
"""

import argparse
import json
import os
import sys
import time

import yaml

# 将数据集缓存重定向到项目目录内（datasets_cache/），lm_eval 内部加载数据集时也会使用该路径
# 必须在 import lm_eval 之前设置，否则 lm_eval 启动时已固化默认路径
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))

import lm_eval
from lm_eval.utils import make_table
from lm_eval.models.huggingface import HFLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.gpu_utils import get_max_memory


# ---------------------------------------------------------------------------
# 核心函数
# ---------------------------------------------------------------------------

def run_zeroshot(
    model_path: str,
    tasks: list,
    num_fewshot: int = 0,
    batch_size: int = 4,
    dtype: str = "float16",
    device: str = "cuda",
    reserve_gb: float = 3.0,
    pretrained_model=None,
    pretrained_tokenizer=None,
) -> dict:
    """
    使用 lm_eval 在指定零样本任务上评测模型。

    两种使用方式：
    1. 传路径（默认）：lm_eval 内部用 transformers 加载模型（适用于 FP16 等标准模型）
    2. 传预加载模型（pretrained_model + pretrained_tokenizer）：跳过 transformers 加载路径，
       直接将已加载的模型对象（如 AutoAWQ 量化模型）传入 lm_eval 的 HFLM 接口。
       transformers 5.5.0 加载 AWQ 模型需要 gptqmodel，用此方式可绕过该依赖。

    参数
    ----
    model_path           : 模型本地路径（传路径模式使用）
    tasks                : 任务名列表，如 ["piqa", "hellaswag", "lambada_openai", "winogrande"]
    num_fewshot          : few-shot 数量，0 表示零样本
    batch_size           : 推理 batch size（内存不足时可调小）
    dtype                : 推理精度，"float16" 或 "bfloat16"
    device               : "cuda" 或 "cpu"
    pretrained_model     : 可选，已加载的模型对象（绕过 transformers 加载 AWQ 模型的问题）
    pretrained_tokenizer : 可选，与 pretrained_model 配套的 tokenizer

    返回
    ----
    dict，key 为任务名，value 为该任务的指标 dict。例如：
        {
            "piqa":          {"acc": 0.7956, "acc_norm": 0.8012},
            "hellaswag":     {"acc": 0.5901, "acc_norm": 0.7723},
            "lambada_openai":{"acc": 0.7012, "perplexity": 5.43},
            "winogrande":    {"acc": 0.6890},
        }
    """
    print(f"[ZeroShot] 开始评测: {tasks}，num_fewshot={num_fewshot}, batch_size={batch_size}")
    start = time.time()

    if pretrained_model is not None:
        # 预加载模型模式：绕过 transformers 的 AWQ 加载路径
        # lm_eval HFLM 支持直接接收 transformers.PreTrainedModel 对象
        print("[ZeroShot] 使用预加载模型（绕过 transformers AWQ 加载路径）")
        lm_obj = HFLM(
            pretrained=pretrained_model,
            tokenizer=pretrained_tokenizer,
            batch_size=batch_size,
        )
        results = lm_eval.simple_evaluate(
            model=lm_obj,
            tasks=tasks,
            num_fewshot=num_fewshot,
            log_samples=False,
        )
    else:
        # 路径模式：lm_eval 内部用 transformers 加载（适用于 FP16 等标准模型）
        # 注意：lm_eval model_args 用逗号分隔 key=value，不能内嵌含逗号的 JSON。
        # 对 7B 规模模型（~14GB），单张 24GB 显卡放得下，使用 device_map=auto 即可。
        get_max_memory(reserve_gb=reserve_gb)  # 日志记录显存状态
        model_args = (
            f"pretrained={model_path},"
            f"dtype={dtype},"
            f"trust_remote_code=True,"
            f"device_map=auto"
        )
        results = lm_eval.simple_evaluate(
            model="hf",
            model_args=model_args,
            tasks=tasks,
            num_fewshot=num_fewshot,
            batch_size=batch_size,
            log_samples=False,
        )

    elapsed = time.time() - start
    print(f"[ZeroShot] 完成，耗时 {elapsed:.1f}s")
    print(make_table(results))

    # 提取每个任务的主要指标，过滤掉 lm_eval 内部的 stderr/alias 字段
    summary = {}
    for task_name, metrics in results["results"].items():
        clean = {}
        for k, v in metrics.items():
            # 跳过 stderr 和 alias 字段
            if "stderr" in k or k == "alias":
                continue
            # lm_eval 0.4.x 的 key 格式是 "acc,none" / "acc_norm,none"，去掉后缀
            clean_key = k.replace(",none", "")
            clean[clean_key] = round(v, 6) if isinstance(v, float) else v
        summary[task_name] = clean

    summary["_elapsed_sec"] = round(elapsed, 2)
    return summary


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="零样本任务准确率评估")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--output", type=str, default=None,
                        help="结果保存路径（JSON），默认 results/zeroshot/<model_name>_zeroshot.json")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    zs_cfg = cfg["evaluation"]["zeroshot"]

    result = run_zeroshot(
        model_path=args.model_path,
        tasks=zs_cfg["tasks"],
        num_fewshot=zs_cfg["num_fewshot"],
        batch_size=zs_cfg["batch_size"],
        dtype=cfg["model"]["dtype"],
    )

    model_name = os.path.basename(args.model_path.rstrip("/"))
    out_path = args.output or f"results/zeroshot/{model_name}_zeroshot.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[ZeroShot] 结果已保存到 {out_path}")


if __name__ == "__main__":
    main()
