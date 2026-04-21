"""
vLLM 推理延迟与显存 Profiling 模块。

输出格式与 profile_memory.py 完全兼容，可直接替换用于对比。

与 HuggingFace profile_memory.py 的关键差异
--------------------------------------------
- FP16   : vLLM 使用 cuBLAS + PagedAttention，内存管理由 vLLM 负责
- AWQ    : vLLM 自动检测 config.json 中的 quantization_config，
           在 Ada/Ampere GPU（RTX 4090）上自动切换为 Marlin kernel，
           比 AutoAWQ 的 WQLinear_GEMM kernel 快 2–4×
- 模型加载: vLLM 在内部完成，不需要外部传入 model 对象
- TTFT   : 通过 RequestOutput.metrics 的 first_token_latency 获取（engine 侧精确计时）
- 内存   : vLLM 预分配 KV cache，peak_memory_mb 反映 model + KV cache 合计峰值

用法（通常由 step1_fp16_baseline.py / step2_awq_eval.py 调用）
--------------------------------------------------------------
    # FP16
    from eval.profile_vllm import profile_vllm
    result = profile_vllm(
        model_path="./models/qwen2-7b",
        dtype="float16",
        context_lengths=[512, 2048, 4096],
        generation_length=128,
    )

    # AWQ（vLLM 自动检测 quantization_config，无需额外参数）
    result = profile_vllm(
        model_path="./models/qwen2-7b-awq",
        dtype="float16",
        context_lengths=[512, 2048, 4096],
        generation_length=128,
    )

    # 独立命令行
    python eval/profile_vllm.py \\
        --model_path ./models/qwen2-7b \\
        --config configs/baseline.yaml \\
        --output results/latency/fp16_vllm_profile.json
"""

import argparse
import json
import logging
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _make_prompt_ids(tokenizer, length: int) -> list[int]:
    """
    构造 dummy prompt。用真实文本重复填充，避免 pad/EOS token 导致模型提前输出 EOS。
    Qwen2 等模型的 pad_token_id == eos_token_id，若直接用 pad_id 填充，
    prefill 结束后模型会立即预测 EOS，只生成 1–6 个 token（Problem E）。
    """
    sample_ids = tokenizer.encode(
        "The quick brown fox jumps over the lazy dog. ",
        add_special_tokens=False,
    )
    if not sample_ids:
        # 回退：用第一个非特殊 token
        eos = tokenizer.eos_token_id or 0
        sample_ids = [1 if eos != 1 else 2]
    repeated = (sample_ids * ((length // len(sample_ids)) + 1))[:length]
    return repeated


def _trim_mean(values: list, trim: float = 0.1) -> float:
    n = len(values)
    k = max(1, int(n * trim))
    trimmed = sorted(values)[k:-k] if n > 2 * k else values
    return sum(trimmed) / len(trimmed)


def _process_gpu_memory_mb() -> float:
    """
    读取当前进程在所有 GPU 上的实际显存占用（MB）。
    使用 pynvml 而非 torch.cuda.max_memory_allocated，因为 vLLM 的 KV cache
    通过 cudaMalloc 直接分配，绕过 PyTorch allocator，torch 侧看不到这部分显存。
    若 pynvml 不可用，回退到 torch.cuda.memory_reserved（不含 KV cache，仅供参考）。
    """
    try:
        import pynvml
        pynvml.nvmlInit()
        # vLLM 0.19.1 的 EngineCore 在子进程运行，需要统计 GPU 上所有进程的合计
        total_mb = 0.0
        for i in range(torch.cuda.device_count()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                total_mb += proc.usedGpuMemory / 1024 ** 2
        return total_mb
    except Exception:
        # 回退：torch 侧 reserved（包含 PyTorch 内存池，但不含 vLLM KV cache）
        return sum(
            torch.cuda.memory_reserved(i)
            for i in range(torch.cuda.device_count())
        ) / 1024 ** 2


# ---------------------------------------------------------------------------
# 核心函数
# ---------------------------------------------------------------------------

def profile_vllm(
    model_path: str,
    dtype: str = "float16",
    tensor_parallel_size: int = 1,
    context_lengths: list = None,
    generation_length: int = 128,
    n_warmup: int = 3,
    n_runs: int = 10,
    gpu_memory_utilization: float = 0.90,
    trust_remote_code: bool = True,
    enforce_eager: bool = False,
) -> dict:
    """
    用 vLLM 引擎测量 TTFT、tokens/s 和峰值显存。

    vLLM 自动从模型 config.json 的 quantization_config 字段检测量化类型，
    并在 Ada/Ampere GPU 上为 AWQ 选择 Marlin kernel。

    参数
    ----
    model_path            : 模型本地路径（FP16 或 AWQ 模型目录均可）
    dtype                 : 计算精度，默认 "float16"
    tensor_parallel_size  : 张量并行数，单卡填 1
    context_lengths       : prompt token 数列表，如 [512, 2048, 4096]
    generation_length     : decode 阶段生成 token 数
    n_warmup              : 预热次数
    n_runs                : 正式测量次数
    gpu_memory_utilization: vLLM KV cache 预留比例（0–1），默认 0.90
    trust_remote_code     : 是否允许自定义模型代码
    enforce_eager         : True = 禁用 CUDA graph（调试用，会减慢速度）

    返回
    ----
    dict，key 为 str(context_length)，附加 "_backend" 和 "_vllm_version" 元字段：
        {
          "512": {
              "status": "ok",
              "ttft_ms": 12.3,
              "decode_tokens_per_sec": 178.4,
              "actual_new_tokens": 128,
              "peak_memory_mb": 6234.5,
          },
          "_backend": "vllm",
          "_vllm_version": "0.19.1",
        }
    """
    try:
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        import vllm
        vllm_version = vllm.__version__
    except ImportError as e:
        raise RuntimeError(
            "vLLM 未安装。请运行：pip install vllm"
        ) from e

    if context_lengths is None:
        context_lengths = [512, 2048, 4096]

    max_ctx = max(context_lengths) + generation_length + 64  # 留余量

    logger.info(f"[vLLM] 初始化引擎: {model_path}")
    logger.info(f"[vLLM] dtype={dtype}, tp={tensor_parallel_size}, "
                f"gpu_mem_util={gpu_memory_utilization}, max_model_len={max_ctx}")

    llm = LLM(
        model=model_path,
        dtype=dtype,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_ctx,
        trust_remote_code=trust_remote_code,
        enforce_eager=enforce_eager,
    )

    tokenizer = llm.get_tokenizer()

    # 引擎初始化完成后：记录权重 + KV cache 预分配后的总显存
    # pynvml 读取进程级显存，涵盖 vLLM 通过 cudaMalloc 分配的 KV cache
    init_total_memory_mb = _process_gpu_memory_mb()
    # torch 侧只含权重（KV cache 由 vLLM 直接 cudaMalloc，torch 看不到）
    weight_memory_mb = sum(
        torch.cuda.memory_allocated(i)
        for i in range(torch.cuda.device_count())
    ) / 1024 ** 2
    logger.info(
        f"[vLLM] 初始化后显存: 权重 {weight_memory_mb:.0f} MB  "
        f"进程总占用 {init_total_memory_mb:.0f} MB（含 KV cache）"
    )

    results: dict = {
        "_weight_memory_mb": round(weight_memory_mb, 1),
        "_init_total_memory_mb": round(init_total_memory_mb, 1),
    }

    for ctx_len in context_lengths:
        logger.info(f"\n{'='*50}")
        logger.info(f"[vLLM] context_length = {ctx_len}")
        logger.info(f"{'='*50}")
        entry = {"status": "ok"}

        try:
            prompt_ids = _make_prompt_ids(tokenizer, ctx_len)
            prompt = [TokensPrompt(prompt_token_ids=prompt_ids)]

            sp_one   = SamplingParams(max_tokens=1,                 temperature=0.0)
            sp_full  = SamplingParams(max_tokens=generation_length, temperature=0.0)

            # ---- 预热 ----
            logger.info(f"  预热 × {n_warmup} ...")
            for _ in range(n_warmup):
                llm.generate(prompt, sp_full, use_tqdm=False)

            # ---- TTFT：生成 1 token，从 metrics 读取精确值 ----
            ttft_list: list[float] = []
            for _ in range(n_runs):
                outputs = llm.generate(prompt, sp_one, use_tqdm=False)
                out = outputs[0]
                # metrics.first_token_latency 由 vLLM engine 侧计时（秒）
                if out.metrics and hasattr(out.metrics, "first_token_latency") \
                        and out.metrics.first_token_latency is not None:
                    ttft_list.append(out.metrics.first_token_latency * 1000)
                else:
                    # 回退到 wall-clock（metrics 字段缺失时）
                    t0 = time.perf_counter()
                    llm.generate(prompt, sp_one, use_tqdm=False)
                    ttft_list.append((time.perf_counter() - t0) * 1000)
                    break  # 回退路径只跑一次，后续用 wall-clock 补满

            # 若部分用了回退路径，补足 n_runs 个 wall-clock 测量
            while len(ttft_list) < n_runs:
                t0 = time.perf_counter()
                llm.generate(prompt, sp_one, use_tqdm=False)
                ttft_list.append((time.perf_counter() - t0) * 1000)

            entry["ttft_ms"] = round(_trim_mean(ttft_list), 2)
            logger.info(f"  TTFT = {entry['ttft_ms']} ms")

            # ---- decode tps：生成 generation_length tokens ----
            torch.cuda.reset_peak_memory_stats()
            gen_times: list[float] = []
            actual_tokens_list: list[int] = []

            for _ in range(n_runs):
                t0 = time.perf_counter()
                outputs = llm.generate(prompt, sp_full, use_tqdm=False)
                elapsed = time.perf_counter() - t0
                gen_times.append(elapsed)
                actual_tokens_list.append(len(outputs[0].outputs[0].token_ids))

            # pynvml 读取进程级显存峰值（含 KV cache 实际使用量）
            peak_mb = _process_gpu_memory_mb()
            avg_elapsed   = _trim_mean(gen_times)
            avg_tokens     = sum(actual_tokens_list) / len(actual_tokens_list)
            ttft_s         = entry["ttft_ms"] / 1000.0

            # decode-only tps：扣除 TTFT 后计算纯 decode 速度
            decode_elapsed = max(avg_elapsed - ttft_s, 1e-6)
            entry["decode_tokens_per_sec"] = round(avg_tokens / decode_elapsed, 2)
            entry["actual_new_tokens"]     = round(avg_tokens)
            entry["peak_memory_mb"]        = round(peak_mb, 1)

            if avg_tokens < generation_length * 0.9:
                logger.warning(
                    f"  实际生成 {avg_tokens:.0f} tokens < {generation_length}，"
                    f"可能提前结束（EOS 或 max_model_len 限制）"
                )

            logger.info(
                f"  tps={entry['decode_tokens_per_sec']}  "
                f"tokens={entry['actual_new_tokens']}  "
                f"peak_mem={entry['peak_memory_mb']} MB"
            )

        except Exception as e:
            logger.error(f"  ctx_len={ctx_len} 失败: {e}", exc_info=True)
            entry["status"] = "error"
            entry["error"]  = str(e)[:300]

        results[str(ctx_len)] = entry

    results["_backend"]      = "vllm"
    results["_vllm_version"] = vllm_version
    return results


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="vLLM 推理延迟与显存 Profiling")
    parser.add_argument("--model_path",            type=str,   required=True)
    parser.add_argument("--config",                type=str,   default="configs/baseline.yaml")
    parser.add_argument("--output",                type=str,   default=None)
    parser.add_argument("--gpu_memory_utilization",type=float, default=0.90)
    parser.add_argument("--tensor_parallel_size",  type=int,   default=1)
    parser.add_argument("--enforce_eager",         action="store_true",
                        help="禁用 CUDA graph（调试用）")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    prof_cfg = cfg["evaluation"]["profiling"]

    result = profile_vllm(
        model_path=args.model_path,
        dtype=cfg["model"]["dtype"],
        tensor_parallel_size=args.tensor_parallel_size,
        context_lengths=prof_cfg["context_lengths"],
        generation_length=prof_cfg["generation_length"],
        n_warmup=prof_cfg["n_warmup"],
        n_runs=prof_cfg["n_runs"],
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    model_name = os.path.basename(args.model_path.rstrip("/"))
    out_path = args.output or f"results/latency/{model_name}_vllm_profile.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info(f"结果已保存到 {out_path}")


if __name__ == "__main__":
    main()
