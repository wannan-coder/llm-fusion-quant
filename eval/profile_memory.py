"""
推理延迟与显存 Profiling 模块。

测量指标：
  - TTFT (ms)       : prefill 单次 forward 耗时
  - tokens/s        : decode 阶段吞吐量
  - peak_memory_mb  : generate 过程中的显存峰值

用法（通常由 step1_fp16_baseline.py 调用，也可单独运行）：
    python eval/profile_memory.py --model_path ./models/qwen2-7b --config configs/baseline.yaml
"""

import argparse
import gc
import json
import logging
import os
import sys
import time

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.gpu_utils import get_max_memory, is_oom_error

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# 多样化 profiling 提示文本：覆盖不同领域，避免模型在超长 context 下预测到 EOS。
# 单句约 80 token，循环拼接后形成自然流动的长文本，在 ctx=16384/32768 下也能正常生成。
_PROFILING_SENTENCES = [
    "Scientists study the universe to understand physical laws governing matter and energy. ",
    "The development of programming languages transformed how humans interact with computers. ",
    "Global temperatures have risen significantly since the industrial revolution began. ",
    "Neural networks learn hierarchical representations through multiple layers of computation. ",
    "Historical civilizations built complex societies with agriculture, writing, and trade. ",
    "The human immune system defends against pathogens through innate and adaptive responses. ",
    "Economic theories attempt to explain how markets allocate resources among participants. ",
    "Renewable energy sources like solar and wind power are expanding rapidly worldwide. ",
    "Deep sea ecosystems host unique organisms adapted to extreme pressure and darkness. ",
    "Philosophers have debated the nature of consciousness and free will for centuries. ",
    "Modern medicine relies on evidence-based practices developed through clinical trials. ",
    "The internet has fundamentally changed communication, commerce, and access to information. ",
]
_PROFILING_BASE = "".join(_PROFILING_SENTENCES)


def _make_input(tokenizer, length: int, device: torch.device, batch_size: int = 1):
    """
    生成长度为 length 的虚拟 input_ids + attention_mask，支持 batch_size > 1。

    使用多样化句子循环填充，覆盖不同领域话题，避免模型在超长 context（>8K token）
    下将重复文本误判为序列结束而提前生成 EOS token。
    """
    sample_ids = tokenizer.encode(_PROFILING_BASE, add_special_tokens=False)
    if not sample_ids:
        eos = tokenizer.eos_token_id or 0
        sample_ids = [1 if eos != 1 else 2]
    repeated = (sample_ids * ((length // len(sample_ids)) + 1))[:length]
    input_ids      = torch.tensor([repeated] * batch_size, dtype=torch.long, device=device)
    attention_mask = torch.ones((batch_size, length), dtype=torch.long, device=device)
    return input_ids, attention_mask


def _trim_mean(values: list, trim: float = 0.1) -> float:
    """去掉首尾各 trim 比例的极值后取均值，减少噪声。"""
    n = len(values)
    k = max(1, int(n * trim))
    trimmed = sorted(values)[k:-k] if n > 2 * k else values
    return sum(trimmed) / len(trimmed)


# ---------------------------------------------------------------------------
# 核心函数
# ---------------------------------------------------------------------------

def profile_memory_and_latency(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    context_lengths: list = None,
    generation_length: int = 128,
    n_warmup: int = 3,
    n_runs: int = 10,
    batch_size: int = 1,
) -> dict:
    """
    在多种上下文长度下测量 TTFT、tokens/s 和峰值显存。
    每档 context_length 独立测量，若 OOM 则跳过并记录错误，不影响其他档位。

    参数
    ----
    model            : 已加载到 device 的模型（FP16 / 量化版均可）
    tokenizer        : 对应 tokenizer
    context_lengths  : 要测试的 prompt token 数，如 [512, 2048, 4096]
    generation_length: decode 阶段生成的新 token 数（影响 tokens/s 计算）
    n_warmup         : 预热次数（不计入统计，排除 CUDA kernel 编译开销）
    n_runs           : 正式测量次数，取去头尾均值
    batch_size       : 批大小，支持 > 1（用于高并发场景验证）。
                       tokens/s 按总吞吐计算（batch_size × tokens_per_req / time）。

    返回
    ----
    dict，key 为 str(context_length)，value 为指标 dict：
        {
          "512": {
              "ttft_ms": 45.2,
              "decode_tokens_per_sec": 38.1,
              "peak_memory_mb": 14823.4,
              "status": "ok"           # 或 "oom" / "error"
          },
          ...
        }
    """
    if context_lengths is None:
        context_lengths = [512, 2048, 4096]

    device = next(model.parameters()).device
    results = {}

    for ctx_len in context_lengths:
        logger.info(f"\n{'='*50}")
        logger.info(f"context_length = {ctx_len}  batch_size = {batch_size}")
        logger.info(f"{'='*50}")
        entry = {"status": "ok", "batch_size": batch_size}

        try:
            input_ids, attention_mask = _make_input(tokenizer, ctx_len, device, batch_size)

            # ---- 预热（forward） ----
            logger.info(f"  预热 forward × {n_warmup} ...")
            for _ in range(n_warmup):
                with torch.no_grad():
                    _ = model(input_ids, attention_mask=attention_mask)
            _sync()

            # ---- 测量 TTFT（forward） ----
            ttft_times = []
            for _ in range(n_runs):
                _sync()
                t0 = time.perf_counter()
                with torch.no_grad():
                    _ = model(input_ids, attention_mask=attention_mask)
                _sync()
                ttft_times.append((time.perf_counter() - t0) * 1000)

            entry["ttft_ms"] = round(_trim_mean(ttft_times), 2)
            logger.info(f"  TTFT = {entry['ttft_ms']} ms")

            # ---- 预热（generate） ----
            logger.info(f"  预热 generate × {n_warmup} ...")
            for _ in range(n_warmup):
                with torch.no_grad():
                    _ = model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=generation_length,
                        do_sample=False,
                        use_cache=True,
                    )
            _sync()

            # ---- 测量 generate（tokens/s + 峰值显存） ----
            # 先 GC + 清理显存碎片，再重置峰值统计，确保 peak_memory 不含 warmup 残留。
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            gen_times = []
            actual_tokens_list = []
            for _ in range(n_runs):
                _sync()
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=generation_length,
                        do_sample=False,
                        use_cache=True,
                    )
                _sync()
                gen_times.append(time.perf_counter() - t0)
                # 记录实际生成的 token 数（可能因 EOS 而少于 generation_length）
                actual_tokens_list.append(out.shape[1] - input_ids.shape[1])

            # 汇总所有 GPU 的峰值显存（model 可能分布在多卡上）
            peak_bytes = sum(
                torch.cuda.max_memory_allocated(i)
                for i in range(torch.cuda.device_count())
            )
            avg_gen_sec = _trim_mean(gen_times)
            avg_actual_tokens = sum(actual_tokens_list) / len(actual_tokens_list)

            # tokens/s 按总吞吐计算（batch_size × 每请求实际 token 数 / 时间）
            entry["decode_tokens_per_sec"] = round(batch_size * avg_actual_tokens / avg_gen_sec, 2)
            entry["tokens_per_req"]        = round(avg_actual_tokens)
            entry["actual_new_tokens"]     = round(avg_actual_tokens)
            entry["peak_memory_mb"]        = round(peak_bytes / 1024**2, 1)

            if avg_actual_tokens < generation_length * 0.9:
                logger.warning(
                    f"  实际生成 {avg_actual_tokens:.0f} tokens（< {generation_length}），"
                    f"可能因 EOS 提前结束，tokens/s 已按实际值修正"
                )

            logger.info(
                f"  tokens/s = {entry['decode_tokens_per_sec']}  "
                f"actual_tokens = {entry['actual_new_tokens']}  "
                f"peak_mem = {entry['peak_memory_mb']} MB"
            )

        except RuntimeError as e:
            if is_oom_error(e):
                logger.warning(f"  OOM on ctx_len={ctx_len}，跳过此档位")
                entry["status"] = "oom"
                entry["error"]  = str(e)[:200]
                torch.cuda.empty_cache()
            else:
                logger.error(f"  非 OOM 错误: {e}")
                entry["status"] = "error"
                entry["error"]  = str(e)[:200]

        finally:
            # 清理本轮临时 tensor，为下一档位腾空间
            torch.cuda.empty_cache()

        results[str(ctx_len)] = entry

    return results


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="推理延迟与显存 Profiling")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--config",     type=str, default="configs/baseline.yaml")
    parser.add_argument("--output",     type=str, default=None)
    parser.add_argument("--reserve_gb", type=float, default=3.0)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    prof_cfg = cfg["evaluation"]["profiling"]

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

    result = profile_memory_and_latency(
        model, tokenizer,
        context_lengths=prof_cfg["context_lengths"],
        generation_length=prof_cfg["generation_length"],
        n_warmup=prof_cfg["n_warmup"],
        n_runs=prof_cfg["n_runs"],
        batch_size=prof_cfg["batch_size"],
    )

    model_name = os.path.basename(args.model_path.rstrip("/"))
    out_path = args.output or f"results/latency/{model_name}_profile.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"结果已保存到 {out_path}")


if __name__ == "__main__":
    main()
