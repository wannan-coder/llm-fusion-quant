"""
快速测量 vLLM 初始化后的进程级显存（权重 + KV cache）。
使用 pynvml 读取实际进程占用，不依赖 torch allocator。

用法:
    python scripts/measure_vllm_memory.py --model_path ./models/qwen2-7b
    python scripts/measure_vllm_memory.py --model_path ./models/qwen2-7b-awq
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def measure(model_path: str, gpu_memory_utilization: float = 0.90):
    import pynvml
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from transformers import AutoTokenizer

    pynvml.nvmlInit()
    pid = os.getpid()

    def process_gpu_mb():
        # vLLM 0.19.1 的 EngineCore 在子进程运行，需要统计 GPU 上所有进程的合计
        total = 0.0
        for i in range(torch.cuda.device_count()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            for proc in procs:
                total += proc.usedGpuMemory / 1024**2
        return total

    print(f"\n{'='*60}")
    print(f"Model: {model_path}")
    print(f"gpu_memory_utilization: {gpu_memory_utilization}")
    print(f"{'='*60}")

    baseline_mb = process_gpu_mb()
    print(f"Before LLM init: {baseline_mb:.0f} MB (CUDA context)")

    llm = LLM(
        model=model_path,
        dtype="float16",
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=4352,
        trust_remote_code=True,
    )

    after_init_mb = process_gpu_mb()
    weight_mb = sum(
        torch.cuda.memory_allocated(i)
        for i in range(torch.cuda.device_count())
    ) / 1024**2

    print(f"After LLM init:  {after_init_mb:.0f} MB (process total via pynvml)")
    print(f"  torch.cuda.memory_allocated (weights only): {weight_mb:.0f} MB")
    print(f"  KV cache + overhead: {after_init_mb - weight_mb:.0f} MB")
    print(f"  Delta vs baseline: {after_init_mb - baseline_mb:.0f} MB")

    # 跑一次 generate 看推理时显存是否变化
    tokenizer = llm.get_tokenizer()
    sample_ids = tokenizer.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    repeated = (sample_ids * 300)[:512]
    prompt = [TokensPrompt(prompt_token_ids=repeated)]
    sp = SamplingParams(max_tokens=128, temperature=0.0)

    llm.generate(prompt, sp, use_tqdm=False)  # warmup
    during_gen_mb = process_gpu_mb()
    print(f"During generate: {during_gen_mb:.0f} MB")

    print(f"\nSummary:")
    print(f"  weight_memory_mb   = {weight_mb:.1f}")
    print(f"  init_total_mb      = {after_init_mb:.1f}")
    print(f"  during_generate_mb = {during_gen_mb:.1f}")
    print(f"  kv_cache_mb        = {after_init_mb - weight_mb:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    args = parser.parse_args()
    measure(args.model_path, args.gpu_memory_utilization)
