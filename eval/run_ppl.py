"""
WikiText-2 Perplexity 评估模块。

用法（通常由 step1_fp16_baseline.py 调用，也可单独运行）：
    python eval/run_ppl.py --model_path ./models/qwen2-7b --config configs/baseline.yaml
"""

import argparse
import json
import logging
import math
import os
import sys
import time

import torch
import yaml

# 将数据集缓存重定向到项目目录内（datasets_cache/），方便打包迁移
# 若外部已设置 HF_DATASETS_CACHE，则保持用户设定，不覆盖
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))

from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.gpu_utils import get_max_memory, is_oom_error, get_memory_snapshot

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 核心函数
# ---------------------------------------------------------------------------

def compute_ppl(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    seq_len: int = 2048,
    stride: int = 2048,
    dataset_name: str = "wikitext",
    dataset_subset: str = "wikitext-2-raw-v1",
    dataset_split: str = "test",
) -> dict:
    """
    计算模型在 WikiText-2 test 集上的 Perplexity。

    参数
    ----
    model          : 已加载到 device 的 CausalLM 模型
    tokenizer      : 对应 tokenizer
    seq_len        : 每个 chunk 的 token 长度，建议 2048（对齐 GPTQ 论文）
    stride         : 滑动步长，等于 seq_len 时为非重叠分段
    dataset_*      : HuggingFace datasets 参数

    返回
    ----
    dict，包含：
        ppl              : float，最终 perplexity
        nll              : float，平均负对数似然
        n_tokens         : int，参与计算的 token 总数
        n_chunks         : int，有效 chunk 数
        skipped_chunks   : int，因 OOM 跳过的 chunk 数
        elapsed_sec      : float，耗时
        memory_snapshot  : dict，计算结束时的显存快照
    """
    logger.info(f"加载数据集 {dataset_name}/{dataset_subset} split={dataset_split} ...")
    # trust_remote_code 在 datasets >= 3.x 中不再被 wikitext 等官方数据集支持
    dataset = load_dataset(dataset_name, dataset_subset, split=dataset_split)
    text = "\n\n".join(dataset["text"])

    logger.info("tokenizing ...")
    encodings = tokenizer(text, return_tensors="pt")
    input_ids: torch.Tensor = encodings.input_ids  # [1, total_tokens]
    total_tokens = input_ids.shape[1]
    logger.info(f"总 token 数: {total_tokens:,}")

    device = next(model.parameters()).device

    nlls = []
    n_tokens_list = []
    skipped = 0
    start = time.time()

    positions = list(range(0, total_tokens - 1, stride))
    for begin in tqdm(positions, desc="PPL chunks"):
        end = min(begin + seq_len, total_tokens)
        chunk = input_ids[:, begin:end].to(device)

        # stride < seq_len 时，只计算新出现的 target_len 个 token 的 loss
        target_len = min(end - begin, stride) if stride < seq_len else end - begin
        labels = chunk.clone()
        labels[:, :-target_len] = -100  # 重叠区域不计 loss

        try:
            with torch.no_grad():
                out = model(chunk, labels=labels)
            nll_sum = out.loss.item() * target_len
            nlls.append(nll_sum)
            n_tokens_list.append(target_len)

        except RuntimeError as e:
            if is_oom_error(e):
                logger.warning(f"OOM at chunk begin={begin}, 跳过此 chunk")
                torch.cuda.empty_cache()
                skipped += 1
                continue
            raise  # 非 OOM 错误直接抛出

        finally:
            del chunk, labels
            # 不在这里 empty_cache()，否则极大降低速度
            # 只在 OOM 时才 empty_cache

    elapsed = time.time() - start

    if not nlls:
        raise RuntimeError("所有 chunk 均因 OOM 被跳过，无法计算 PPL。请减小 seq_len 或 reserve_gb。")

    n_tokens = sum(n_tokens_list)
    mean_nll = sum(nlls) / n_tokens
    ppl = math.exp(mean_nll)

    logger.info(
        f"PPL = {ppl:.4f}  NLL={mean_nll:.4f}  "
        f"tokens={n_tokens:,}  chunks={len(nlls)}  "
        f"skipped={skipped}  elapsed={elapsed:.1f}s"
    )

    return {
        "ppl": round(ppl, 4),
        "nll": round(mean_nll, 6),
        "n_tokens": n_tokens,
        "n_chunks": len(nlls),
        "skipped_chunks": skipped,
        "elapsed_sec": round(elapsed, 2),
        "memory_snapshot": get_memory_snapshot(),
    }


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="WikiText-2 PPL 评估")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--config",     type=str, default="configs/baseline.yaml")
    parser.add_argument("--output",     type=str, default=None)
    parser.add_argument("--reserve_gb", type=float, default=3.0,
                        help="每张 GPU 预留的空闲显存 (GB)，防止 OOM，默认 3.0")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    ppl_cfg = cfg["evaluation"]["ppl"]

    logger.info(f"加载模型: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        max_memory=get_max_memory(reserve_gb=args.reserve_gb),
        trust_remote_code=True,
    )
    model.eval()

    result = compute_ppl(
        model, tokenizer,
        seq_len=ppl_cfg["seq_len"],
        stride=ppl_cfg["stride"],
        dataset_name=ppl_cfg["dataset"],
        dataset_subset=ppl_cfg["subset"],
        dataset_split=ppl_cfg["split"],
    )

    model_name = os.path.basename(args.model_path.rstrip("/"))
    out_path = args.output or f"results/ppl/{model_name}_ppl.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"结果已保存到 {out_path}")


if __name__ == "__main__":
    main()
