"""
Phase 6B Stage 4：OOM 边界二分搜索

设计动机
--------
找到每配置在 Jetson 64GB 上的 max_ctx（bs=1）。回答 "Adaptive 比 FP16 能跑多长 ctx"
这个论文叙事。

输入
----
- 模型：Llama-2-7B
- bs：1（边界场景下 bs>1 几乎都 OOM）
- 5 配置

策略
----
对每配置二分搜索 max_ctx：
1. 起点 ctx=2048（必通）
2. 翻倍直到 OOM：4096, 8192, ..., 找到第一个 OOM 的 ctx_oom
3. 二分 [ctx_oom/2, ctx_oom] 找精确边界
4. 报告 max_ctx + KV memory 解析值

每次 cell 用 subprocess cold-start。

输出
----
results/phase6b4_oom_boundary_<ts>/
├── max_ctx.md                  最终 max_ctx 表
├── all_attempts.json           所有二分尝试 raw
├── status.md                   进度
└── llama-2-7b/
    └── <config>__bs1_ctx<X>.json
"""

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
from datetime import datetime

_PROJECT_ROOT = "/home/wangqizhu/research/adaptive_kv_quant"
sys.path.insert(0, _PROJECT_ROOT)

from experiments.jetson.step6b1_jetson_grid import (
    MODEL_CFGS,
    CONFIGS,
    CONFIG_LABELS,
    CONFIG_NBITS,
    estimate_kv_memory_gb,
    _worker_run_cell,
    append_status,
)


logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def run_one_cell(spawn, model_key, config_key, ctx, bs,
                 gen_length, n_runs, n_warmup, mock_power, model_dir):
    """跑一个 cell，返回 ('ok' | 'oom' | 'error', tps, peak_mb)。"""
    cell_id = f"{config_key}__bs{bs}_ctx{ctx}"
    cell_out = f"{model_dir}/{cell_id}.json"

    p = spawn.Process(
        target=_worker_run_cell,
        args=(model_key, config_key, ctx, bs,
              gen_length, n_runs, n_warmup, mock_power, cell_out),
    )
    p.start()
    p.join()

    try:
        with open(cell_out) as f:
            cell_data = json.load(f)
    except FileNotFoundError:
        return "crashed", 0, 0

    if "error" in cell_data:
        return "error", 0, 0

    res = cell_data.get("result", {}).get(str(ctx), {})
    if res.get("status") == "ok":
        tps = res.get("decode_tps", {}).get("mean", 0)
        peak = res.get("peak_memory_mb", {}).get("mean", 0)
        return "ok", tps, peak
    elif res.get("status") == "oom":
        return "oom", 0, 0
    else:
        return "error", 0, 0


def find_max_ctx(spawn, model_key, config_key, model_dir, status_path,
                 gen_length, n_runs, n_warmup, mock_power, max_kv_gb,
                 ctx_start=2048, ctx_max=131072):
    """二分搜索某配置的 max_ctx（bs=1）。

    Stage A：从 ctx_start 翻倍找第一个 OOM
    Stage B：二分 [ctx_ok, ctx_oom] 找精确边界
    """
    logger.info(f"\n{'='*70}\n[{config_key}] 找 max_ctx\n{'='*70}")
    attempts = []

    # Stage A：翻倍找第一个 OOM
    ctx = ctx_start
    last_ok_ctx = None
    first_oom_ctx = None
    while ctx <= ctx_max:
        # 内存预测
        kv_gb = estimate_kv_memory_gb(model_key, config_key, ctx, 1)
        if kv_gb > max_kv_gb:
            logger.info(f"  ctx={ctx}: pred OOM (KV={kv_gb:.1f} GB), stop scan")
            first_oom_ctx = ctx
            attempts.append({"ctx": ctx, "status": "skip_pred_oom", "kv_gb": kv_gb})
            append_status(status_path,
                          f"  - {config_key} ctx={ctx} → SKIP-PRED-OOM (KV={kv_gb:.1f} GB)")
            break

        status, tps, peak = run_one_cell(
            spawn, model_key, config_key, ctx, 1,
            gen_length, n_runs, n_warmup, mock_power, model_dir,
        )
        attempts.append({"ctx": ctx, "status": status, "tps": tps, "peak_mb": peak,
                         "kv_gb": kv_gb})
        append_status(status_path,
                      f"  - {config_key} ctx={ctx} → {status} (kv={kv_gb:.1f}GB peak={peak:.0f}MB tps={tps:.1f})")
        logger.info(f"  ctx={ctx}: {status}, peak={peak:.0f} MB")

        if status == "ok":
            last_ok_ctx = ctx
            ctx *= 2
        elif status == "oom":
            first_oom_ctx = ctx
            break
        else:
            logger.warning(f"  ctx={ctx}: {status}, stop")
            break

    if last_ok_ctx is None:
        return None, attempts

    if first_oom_ctx is None:
        # 没碰到 OOM，max_ctx = last_ok_ctx
        return last_ok_ctx, attempts

    # Stage B：二分 [last_ok_ctx, first_oom_ctx]
    lo, hi = last_ok_ctx, first_oom_ctx
    while hi - lo > 2048:  # 精度 2K
        mid = (lo + hi) // 2
        # 对齐到 1024 倍数
        mid = (mid // 1024) * 1024
        if mid <= lo or mid >= hi:
            break

        kv_gb = estimate_kv_memory_gb(model_key, config_key, mid, 1)
        status, tps, peak = run_one_cell(
            spawn, model_key, config_key, mid, 1,
            gen_length, n_runs, n_warmup, mock_power, model_dir,
        )
        attempts.append({"ctx": mid, "status": status, "tps": tps, "peak_mb": peak,
                         "kv_gb": kv_gb})
        append_status(status_path,
                      f"  - {config_key} ctx={mid} (binary) → {status}")
        logger.info(f"  binary ctx={mid}: {status}")

        if status == "ok":
            lo = mid
        else:
            hi = mid

    return lo, attempts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama-2-7b")
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--gen_length", type=int, default=64,
                        help="OOM 边界探测用更短 gen_length 加速")
    parser.add_argument("--n_runs", type=int, default=2,
                        help="每点只跑 2 次足够确定能否运行")
    parser.add_argument("--n_warmup", type=int, default=1)
    parser.add_argument("--ctx_start", type=int, default=2048)
    parser.add_argument("--ctx_max", type=int, default=131072)
    parser.add_argument("--max_kv_gb", type=float, default=55.0,
                        help="高于此 KV 大小不再尝试（节省时间）")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--mock_power", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6b4_oom_boundary_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    model_dir = f"{out_dir}/{args.model}"
    os.makedirs(model_dir, exist_ok=True)

    if args.smoke:
        configs = ["awq_fused_int2_v2"]
        ctx_start, ctx_max = 2048, 8192  # 云上 smoke 用小范围
        mock_power = True
        logger.info("🧪 smoke：INT2 only, ctx 2K-8K, mock power")
    else:
        configs = args.configs.split(",")
        ctx_start, ctx_max = args.ctx_start, args.ctx_max
        mock_power = args.mock_power if args.mock_power else None

    status_path = f"{out_dir}/status.md"
    with open(status_path, "w") as f:
        f.write(f"# Phase 6B Stage 4 OOM Boundary Search\n\n")
        f.write(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Model: {args.model}, bs={args.bs}\n")
        f.write(f"ctx 范围: {ctx_start} - {ctx_max}\n\n")
        f.write("## 进度\n\n")

    spawn = mp.get_context("spawn")
    max_ctx_results = {}

    for config_key in configs:
        if args.model == "qwen2-7b" and config_key == "awq_hqq_int2":
            max_ctx_results[config_key] = {"max_ctx": None, "attempts": [], "skipped": "HQQ Qwen2"}
            append_status(status_path, f"- {config_key}: SKIP (HQQ Qwen2)")
            continue

        append_status(status_path, f"- {config_key}: 开始搜索...")
        max_ctx, attempts = find_max_ctx(
            spawn, args.model, config_key, model_dir, status_path,
            args.gen_length, args.n_runs, args.n_warmup, mock_power, args.max_kv_gb,
            ctx_start, ctx_max,
        )

        kv_gb_at_max = estimate_kv_memory_gb(args.model, config_key, max_ctx or 0, args.bs) if max_ctx else 0
        max_ctx_results[config_key] = {
            "max_ctx": max_ctx,
            "kv_gb_at_max": round(kv_gb_at_max, 2),
            "attempts": attempts,
        }

        append_status(status_path,
                      f"  → max_ctx = {max_ctx} (KV {kv_gb_at_max:.1f} GB)")
        logger.info(f"  ✓ {config_key} max_ctx = {max_ctx} (KV {kv_gb_at_max:.1f} GB)")

        # 增量保存
        with open(f"{out_dir}/all_attempts.json", "w") as f:
            json.dump(max_ctx_results, f, indent=2)

    # 写最终表
    write_max_ctx_md(args.model, args.bs, max_ctx_results, f"{out_dir}/max_ctx.md")
    append_status(status_path, f"\n## 完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\nALL DONE\n")
    logger.info(f"\n✓ 完成：{out_dir}/")


def write_max_ctx_md(model_key, bs, results, out_path):
    ml = MODEL_CFGS[model_key]["label"]
    lines = [
        f"# Phase 6B Stage 4 max_ctx Table — {ml}, bs={bs}",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## 各配置 max_ctx",
        "",
        "| Config | max_ctx | KV @ max_ctx | KV bits/elem |",
        "| --- | --- | --- | --- |",
    ]
    for c in CONFIGS:
        if c not in results:
            continue
        r = results[c]
        if r.get("skipped"):
            lines.append(f"| {CONFIG_LABELS.get(c, c)} | SKIP ({r['skipped']}) | — | — |")
            continue
        max_ctx = r.get("max_ctx")
        kv_gb = r.get("kv_gb_at_max", 0)
        nbits = CONFIG_NBITS[c]
        if max_ctx is not None:
            lines.append(f"| {CONFIG_LABELS.get(c, c)} | **{max_ctx:,}** | {kv_gb:.1f} GB | {nbits} |")
        else:
            lines.append(f"| {CONFIG_LABELS.get(c, c)} | 未找到 OK 点 | — | {nbits} |")

    lines += [
        "",
        "## 论文用法",
        "",
        "> \"Figure X shows the maximum context length achievable on Jetson AGX Orin",
        "> 64GB at batch=1 across 5 KV configurations. FP16 KV is limited to ~X tokens",
        "> while our Adaptive 2.5-bit reaches ~Y tokens, an Z× expansion of the",
        "> deployable context window.\"",
        "",
        "## 二分搜索详情",
        "",
        "见 `all_attempts.json`，每配置含完整尝试序列。",
        "",
    ]
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
