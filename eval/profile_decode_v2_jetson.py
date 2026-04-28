"""
profile_decode_v2 的 Jetson 适配版

与原版 (eval/profile_decode_v2.py) 的差异：
1. 集成 PowerMonitor 在 decode runs 期间采集功率 / 能耗
2. 加 energy_per_token_mJ 字段（每 token 平均能耗，毫焦耳）
3. 加 thermal_throttled 检测（SOC/GPU 温度超过 85°C 标记）
4. 兼容 unified memory：默认仍用 torch.cuda.max_memory_allocated（与 4090 数据可比），
   可选 use_psutil_memory=True 取系统级 RSS（unified memory 真实占用）
5. mock_power 参数：云上 smoke test 用，强制走 mock 模式

返回新增字段
------------
power_W:                {mean, p50, p95, max}
energy_per_token_mJ:    每 token 平均能耗（毫焦耳）
total_energy_J:         decode runs 总能耗
thermal_throttled:      bool
power_mode:             "tegrastats" | "mock"
"""

import gc
import logging
import time
from typing import Optional

import torch

from eval.profile_decode_v2 import (
    _make_input,
    _stats,
    _sync,
    assert_single_gpu,
)
from eval.power_monitor import PowerMonitor

logger = logging.getLogger(__name__)


def profile_decode_v2_jetson(
    model,
    tokenizer,
    context_lengths: list,
    generation_length: int = 128,
    batch_size: int = 1,
    n_warmup: int = 2,
    n_runs: int = 5,
    force_min_new_tokens: bool = True,
    dump_first_generation: bool = False,
    mock_power: Optional[bool] = None,
    power_interval_ms: int = 100,
    thermal_threshold_C: float = 85.0,
    use_psutil_memory: bool = False,
) -> dict:
    """
    Jetson 单卡严格 decode 基准（含功率 / 能耗）。

    新增参数（vs profile_decode_v2）
    --------------------------------
    mock_power           : True 强制 mock；False 强制真实；None auto（云上 smoke 默认 mock）
    power_interval_ms    : tegrastats 采样间隔
    thermal_threshold_C  : 热降频检测阈值
    use_psutil_memory    : True 用 psutil RSS（unified memory 真实占用）；
                           False 用 torch.cuda.max_memory_allocated（与 4090 数据可比）

    返回
    ----
    dict, key=str(ctx)，value 含原版所有字段 + 新增 power 字段。
    """
    assert_single_gpu()
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError(f"模型必须在 cuda 上，当前 device={device}")

    if use_psutil_memory:
        try:
            import psutil
            _proc = psutil.Process()
        except ImportError:
            logger.warning("psutil 未装，回退到 torch.cuda.max_memory_allocated")
            use_psutil_memory = False

    results = {}

    for ctx_len in context_lengths:
        logger.info(f"\n{'='*60}")
        logger.info(f"[Jetson] ctx={ctx_len}  bs={batch_size}  gen={generation_length}")
        logger.info(f"{'='*60}")
        entry = {
            "status": "ok",
            "batch_size": batch_size,
            "generation_length": generation_length,
            "force_min_new_tokens": force_min_new_tokens,
        }

        try:
            input_ids, attention_mask = _make_input(tokenizer, ctx_len, device, batch_size)
            gen_kwargs = dict(
                attention_mask=attention_mask,
                max_new_tokens=generation_length,
                do_sample=False,
                use_cache=True,
            )
            if force_min_new_tokens:
                gen_kwargs["min_new_tokens"] = generation_length

            # ---------- TTFT (prefill) ----------
            for _ in range(n_warmup):
                with torch.no_grad():
                    _ = model(input_ids, attention_mask=attention_mask)
            _sync()

            ttft_times = []
            for _ in range(n_runs):
                _sync()
                t0 = time.perf_counter()
                with torch.no_grad():
                    _ = model(input_ids, attention_mask=attention_mask)
                _sync()
                ttft_times.append((time.perf_counter() - t0) * 1000)
            entry["ttft_ms"] = _stats(ttft_times)
            logger.info(f"  TTFT mean={entry['ttft_ms']['mean']:.2f} ms ± {entry['ttft_ms']['std']:.2f}")

            # ---------- generate warmup ----------
            for _ in range(n_warmup):
                with torch.no_grad():
                    _ = model.generate(input_ids, **gen_kwargs)
            _sync()
            gc.collect()
            torch.cuda.empty_cache()

            # ---------- generate runs（含 power 监控） ----------
            gen_times = []
            peak_mems = []
            actual_tokens = []
            sample_seq = None

            with PowerMonitor(
                interval_ms=power_interval_ms,
                mock=mock_power,
                thermal_throttle_threshold_C=thermal_threshold_C,
            ) as pm:
                for run_idx in range(n_runs):
                    torch.cuda.reset_peak_memory_stats(0)
                    _sync()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        out = model.generate(input_ids, **gen_kwargs)
                    _sync()
                    dt = time.perf_counter() - t0
                    new_toks = out.shape[1] - input_ids.shape[1]
                    gen_times.append(dt)
                    actual_tokens.append(new_toks)

                    if use_psutil_memory:
                        peak_mems.append(_proc.memory_info().rss / 1024**2)
                    else:
                        peak_mems.append(torch.cuda.max_memory_allocated(0) / 1024**2)

                    if dump_first_generation and run_idx == 0:
                        sample_seq = out[0, input_ids.shape[1]:].tolist()

            power_metrics = pm.metrics_dict()

            avg_actual = sum(actual_tokens) / len(actual_tokens)
            tps_per_run = [batch_size * a / t for a, t in zip(actual_tokens, gen_times)]
            ms_per_token_per_run = [(t / a) * 1000 for a, t in zip(actual_tokens, gen_times)]
            total_tokens = sum(batch_size * a for a in actual_tokens)

            entry["decode_tps"] = _stats(tps_per_run)
            entry["decode_ms_per_token"] = _stats(ms_per_token_per_run)
            entry["peak_memory_mb"] = _stats(peak_mems)
            entry["actual_new_tokens"] = round(avg_actual, 1)

            # ----- 新增 power / energy 字段 -----
            entry["power_W"] = {
                "mean": power_metrics["mean_power_W"],
                "p50": power_metrics["p50_power_W"],
                "p95": power_metrics["p95_power_W"],
                "max": power_metrics["max_power_W"],
                "n": power_metrics["n_samples"],
            }
            entry["total_energy_J"] = power_metrics["total_energy_J"]
            entry["energy_per_token_mJ"] = (
                round(power_metrics["total_energy_J"] / total_tokens * 1000, 3)
                if total_tokens > 0 else 0.0
            )
            entry["thermal_throttled"] = power_metrics["thermal_throttled"]
            entry["max_soc_temp_C"] = power_metrics["max_soc_temp_C"]
            entry["max_gpu_temp_C"] = power_metrics["max_gpu_temp_C"]
            entry["power_mode"] = power_metrics["mode"]

            if force_min_new_tokens and avg_actual < generation_length - 0.5:
                logger.warning(
                    f"  ⚠ 强制等长失效：实际生成 {avg_actual:.1f} < {generation_length}"
                )

            if sample_seq is not None:
                entry["sample_generation"] = sample_seq

            logger.info(
                f"  tps    mean={entry['decode_tps']['mean']:.2f} ± {entry['decode_tps']['std']:.2f}"
            )
            logger.info(
                f"  power  mean={entry['power_W']['mean']:.2f} W  energy/tok={entry['energy_per_token_mJ']:.2f} mJ  total={entry['total_energy_J']:.1f} J"
            )
            logger.info(
                f"  peak   mean={entry['peak_memory_mb']['mean']:.1f} MB  thermal={entry['thermal_throttled']} (mode={entry['power_mode']})"
            )

        except RuntimeError as e:
            msg = str(e).lower()
            if "out of memory" in msg:
                logger.warning(f"  OOM @ ctx={ctx_len}")
                entry["status"] = "oom"
                entry["error"] = str(e)[:300]
                torch.cuda.empty_cache()
            else:
                logger.error(f"  ERR @ ctx={ctx_len}: {e}")
                entry["status"] = "error"
                entry["error"] = str(e)[:300]
        finally:
            torch.cuda.empty_cache()

        results[str(ctx_len)] = entry

    return results
