"""
Phase 6B Stage 2：Jetson 长 ctx push（Jetson 独家场景）

设计动机
--------
利用 Jetson 64GB 统一内存跑 4090 跑不动的 ctx：
- 4090 上 Llama-2 ctx=8192 bs=1 FP16 KV = 16 GB（接近 24 GB 上限）
- 4090 上 Llama-2 ctx=32K bs=1 FP16 KV = 64 GB → OOM
- Jetson 上 Llama-2 ctx=32K bs=1 FP16 KV = 64 GB → 接近上限但可能 OK
- Jetson 上 Llama-2 ctx=64K bs=1 FP16 KV = 128 GB → 必 OOM
- Jetson 上 Llama-2 ctx=64K bs=1 INT2 = 8 GB → 应 OK

实验范围
--------
- 仅 Llama-2-7B（用支持长 ctx 的版本，max_position ≥ 32K）
- ctx ∈ {16384, 32768, 65536}
- bs = 1（长 ctx 单 batch 是边缘部署典型场景）
- 5 配置（FP16 ctx=64K 大概率 OOM 是数据点）

关键设计
--------
1. **subprocess cold-start per cell**（沿用 6A.17b/6B.1 模式）
2. **跑前内存预测器** + **渐进顺序**（先 16K → 32K → 64K，OOM 后跳过更大 ctx）
3. **per-config OOM 跟踪**：某配置在 ctx=X 失败，则 ctx > X 全部跳过
4. 集成 PowerMonitor

输出
----
results/phase6b2_long_ctx_push_<ts>/
├── all_results.json
├── comparison.md                与 4090 跑得动的 ctx=8192 对比 + 长 ctx 数据
├── status.md
├── RESULTS_OVERVIEW.md         (人工)
├── llama-2-7b/
│   └── <config>__bs1_ctx<X>.json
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama-2-7b",
                        help="单模型；需支持长 ctx（max_position ≥ 32K）")
    parser.add_argument("--ctx", default="16384,32768,65536",
                        help="长 ctx 列表，逗号分隔")
    parser.add_argument("--bs", type=int, default=1,
                        help="长 ctx 上 bs=1 是典型场景；bs>1 大概率 OOM")
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--n_runs", type=int, default=3,
                        help="长 ctx 跑得慢，n_runs 减到 3（vs Stage 1 的 5）")
    parser.add_argument("--n_warmup", type=int, default=1)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--mock_power", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max_kv_gb", type=float, default=50.0,
                        help="预测 KV memory 超过此值的 cell 跳过")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6b2_long_ctx_push_{ts}"
    os.makedirs(out_dir, exist_ok=True)

    if args.smoke:
        configs = ["awq_fused_int2_v2"]
        ctx_list = [4096]  # 云上 smoke 用小 ctx
        n_runs = 2
        mock_power = True
        logger.info("🧪 smoke：INT2 only × ctx=4096 × bs=1 × n_runs=2 × mock")
    else:
        configs = args.configs.split(",")
        ctx_list = sorted([int(x) for x in args.ctx.split(",")])  # 升序
        n_runs = args.n_runs
        mock_power = args.mock_power if args.mock_power else None

    logger.info(f"输出目录: {out_dir}")
    logger.info(f"Model: {args.model}  bs={args.bs}")
    logger.info(f"ctx 列表（渐进升序）: {ctx_list}")
    logger.info(f"Configs: {configs}")

    status_path = f"{out_dir}/status.md"
    with open(status_path, "w") as f:
        f.write(f"# Phase 6B Stage 2 长 ctx push 进度\n\n")
        f.write(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Model: {args.model}, bs={args.bs}\n")
        f.write(f"ctx 渐进顺序: {ctx_list}\n\n")
        f.write("## 进度\n\n")

    model_dir = f"{out_dir}/{args.model}"
    os.makedirs(model_dir, exist_ok=True)

    spawn = mp.get_context("spawn")
    all_results = {}

    # per-config OOM 跟踪：一旦 ctx=X 失败，更大 ctx 跳过
    config_oom_at_ctx = {c: None for c in configs}

    # 渐进顺序：外层 ctx 升序，内层 config（FP16 先跑，最容易 OOM）
    config_order = ["awq_fp16kv", "awq_hqq_int2", "awq_fused_int4_v2",
                    "awq_fused_adaptive_v2", "awq_fused_int2_v2"]
    config_order = [c for c in config_order if c in configs]

    for ctx in ctx_list:
        for config_key in config_order:
            cell_id = f"{config_key}__bs{args.bs}_ctx{ctx}"
            cell_out = f"{model_dir}/{cell_id}.json"

            # 跳过：之前 ctx 已 OOM
            if config_oom_at_ctx[config_key] is not None and ctx > config_oom_at_ctx[config_key]:
                cell_data = {"skipped": f"OOM at ctx={config_oom_at_ctx[config_key]}, skip larger"}
                all_results[cell_id] = cell_data
                with open(cell_out, "w") as f:
                    json.dump(cell_data, f, indent=2)
                append_status(status_path,
                              f"- [{datetime.now().strftime('%H:%M:%S')}] {cell_id} → SKIP-PREV-OOM")
                continue

            # OOM 预判
            kv_gb = estimate_kv_memory_gb(args.model, config_key, ctx, args.bs)
            if kv_gb > args.max_kv_gb:
                cell_data = {"skipped": f"predicted OOM (KV={kv_gb:.1f} GB)"}
                all_results[cell_id] = cell_data
                with open(cell_out, "w") as f:
                    json.dump(cell_data, f, indent=2)
                append_status(status_path,
                              f"- [{datetime.now().strftime('%H:%M:%S')}] {cell_id} → SKIP-PRED-OOM (KV={kv_gb:.1f} GB)")
                config_oom_at_ctx[config_key] = ctx
                continue

            # Qwen2 + HQQ 已知崩溃
            if args.model == "qwen2-7b" and config_key == "awq_hqq_int2":
                cell_data = {"skipped": "HQQ Qwen2 已知崩溃"}
                all_results[cell_id] = cell_data
                with open(cell_out, "w") as f:
                    json.dump(cell_data, f, indent=2)
                append_status(status_path,
                              f"- [{datetime.now().strftime('%H:%M:%S')}] {cell_id} → SKIP-HQQ-Qwen2")
                continue

            t0 = datetime.now()
            logger.info(f"\n{'='*70}\n[{cell_id}] cold-start (KV est={kv_gb:.1f} GB)\n{'='*70}")

            p = spawn.Process(
                target=_worker_run_cell,
                args=(args.model, config_key, ctx, args.bs,
                      args.gen_length, n_runs, args.n_warmup, mock_power, cell_out),
            )
            p.start()
            p.join()
            elapsed = (datetime.now() - t0).total_seconds()

            try:
                with open(cell_out) as f:
                    cell_data = json.load(f)
            except FileNotFoundError:
                cell_data = {"error": "subprocess crashed"}

            all_results[cell_id] = cell_data

            if "error" in cell_data:
                status = f"ERR ({cell_data['error'][:60]})"
            else:
                res = cell_data.get("result", {}).get(str(ctx), {})
                if res.get("status") == "ok":
                    tps = res.get("decode_tps", {}).get("mean", 0)
                    pwr = res.get("power_W", {}).get("mean", 0)
                    ept = res.get("energy_per_token_mJ", 0)
                    peak = res.get("peak_memory_mb", {}).get("mean", 0)
                    status = f"OK tps={tps:.2f} pwr={pwr:.1f}W ept={ept:.1f}mJ peak={peak:.0f}MB"
                elif res.get("status") == "oom":
                    status = "OOM"
                    config_oom_at_ctx[config_key] = ctx  # 记下，跳过更大 ctx
                else:
                    status = f"UNKNOWN ({res})"

            append_status(status_path,
                          f"- [{datetime.now().strftime('%H:%M:%S')}] {cell_id} → {status} ({elapsed:.0f}s)")
            logger.info(f"  → {status} ({elapsed:.0f}s)")

            # 增量保存
            with open(f"{out_dir}/all_results.json", "w") as f:
                json.dump(all_results, f, indent=2)

    # comparison.md
    build_long_ctx_comparison_md(args.model, configs, ctx_list, args.bs, all_results, out_dir)

    append_status(status_path, f"\n## 完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\nALL DONE\n")
    logger.info(f"\n✓ 完成：{out_dir}/")


def build_long_ctx_comparison_md(model_key, configs, ctx_list, bs, all_results, out_dir):
    ml = MODEL_CFGS[model_key]["label"]
    lines = [
        f"# Phase 6B Stage 2 Long Ctx Push — {ml}",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> Jetson AGX Orin 64GB，bs={bs}",
        "",
        "## tps × ctx 矩阵",
        "",
        "| Config | " + " | ".join(f"ctx={c}" for c in ctx_list) + " |",
        "| --- | " + " | ".join(["---"] * len(ctx_list)) + " |",
    ]
    for c in configs:
        row = [c]
        for ctx in ctx_list:
            cell_id = f"{c}__bs{bs}_ctx{ctx}"
            cell = all_results.get(cell_id, {})
            if "skipped" in cell:
                row.append("SKIP")
            elif "error" in cell:
                row.append("ERR")
            else:
                res = cell.get("result", {}).get(str(ctx), {})
                if res.get("status") == "ok":
                    tps = res.get("decode_tps", {}).get("mean", 0)
                    row.append(f"{tps:.2f}")
                elif res.get("status") == "oom":
                    row.append("OOM")
                else:
                    row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## peak memory × ctx 矩阵 (MB)", "",
              "| Config | " + " | ".join(f"ctx={c}" for c in ctx_list) + " |",
              "| --- | " + " | ".join(["---"] * len(ctx_list)) + " |"]
    for c in configs:
        row = [c]
        for ctx in ctx_list:
            cell_id = f"{c}__bs{bs}_ctx{ctx}"
            cell = all_results.get(cell_id, {})
            if "skipped" in cell or "error" in cell:
                row.append("—")
            else:
                res = cell.get("result", {}).get(str(ctx), {})
                if res.get("status") == "ok":
                    peak = res.get("peak_memory_mb", {}).get("mean", 0)
                    row.append(f"{peak:.0f}")
                else:
                    row.append("OOM")
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## energy/token × ctx 矩阵 (mJ)", "",
              "| Config | " + " | ".join(f"ctx={c}" for c in ctx_list) + " |",
              "| --- | " + " | ".join(["---"] * len(ctx_list)) + " |"]
    for c in configs:
        row = [c]
        for ctx in ctx_list:
            cell_id = f"{c}__bs{bs}_ctx{ctx}"
            cell = all_results.get(cell_id, {})
            if "skipped" in cell or "error" in cell:
                row.append("—")
            else:
                res = cell.get("result", {}).get(str(ctx), {})
                if res.get("status") == "ok":
                    ept = res.get("energy_per_token_mJ", 0)
                    row.append(f"{ept:.1f}")
                else:
                    row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## 解读",
        "",
        "- **长 ctx 上 nbits 影响放大**：随 ctx 增加，KV memory 主导带宽，低 nbits tps 优势浮现",
        "- **FP16 KV 在 ctx=64K 大概率 OOM**（解析 32 GB KV，加模型/激活逼近 50 GB）",
        "- **能效随 ctx 单调上升**（每 token 要读更多历史 KV）",
        "",
        "详见 `RESULTS_OVERVIEW.md` 综合解读。",
        "",
    ]

    with open(f"{out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
