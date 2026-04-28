"""
Phase 6A.17b：OOM 边界 cells subprocess cold-start 重跑（修复 fragmentation 污染）

设计动机
--------
Phase 6A.17 在 Llama-2-7B (ctx=8192, batch=4) 上观察到 INT2/INT4 OOM 而 Adaptive
跑通的反常现象，理论上 INT2 应该最省 KV 内存。归因于 PyTorch caching allocator
跨配置 fragmentation 污染（详见 docs/phase6a17b_oom_fragmentation_fix.md）。

修复策略
--------
每个 (model, config, ctx, bs) cell 在**独立 Python 子进程**内跑：
  - 子进程 spawn 出来后从干净 CUDA context 开始
  - 跑完 cell，dump json，子进程退出
  - 主进程开下一个子进程
  - CUDA 显存被驱动彻底回收，无跨配置 fragmentation

输入
----
| 参数 | 默认 | 说明 |
| --- | --- | --- |
| --model | llama-2-7b | 仅修复 Llama-2 OOM 边界 |
| --ctx | 8192 | OOM 边界 ctx |
| --bs | 4 | OOM 边界 bs |
| --configs | 5 个全跑 | 可裁剪 |
| --n_runs | 5 | 与 6A.17 一致 |
| --n_warmup | 2 | 与 6A.17 一致 |
| --gen_length | 128 | |
| --out_dir | （None 自动按时间戳）| |

输出
----
results/phase6a17b_oom_boundary_rerun_<ts>/
├── all_results.json        合并 5 个 cell 的 dict
├── comparison.md           与原 6A.17 对比
├── status.md               进度
├── awq_fp16kv.json         单 cell raw（含 stats）
├── awq_hqq_int2.json
├── awq_fused_int4_v2.json
├── awq_fused_adaptive_v2.json
└── awq_fused_int2_v2.json

设计决策
--------
1. 用 multiprocessing spawn context（fresh interpreter，不复制父进程显存状态）
2. 子进程通过 stdout/stderr 写日志，结果通过 dump json 文件传回主进程
3. 子进程退出码 0=ok，1=error（含 OOM）
4. 主进程读取 json 汇总
"""

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = "/home/wangqizhu/research/adaptive_kv_quant"
sys.path.insert(0, _PROJECT_ROOT)

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


MODEL_CFGS = {
    "qwen2-7b": dict(
        label="Qwen2-7B",
        awq_path="models/qwen2-7b-awq",
        precision_map="results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json",
    ),
    "llama-2-7b": dict(
        label="Llama-2-7B",
        awq_path="models/llama-2-7b-awq",
        precision_map="results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/sensitivity/precision_map_2p5bit.json",
    ),
    "llama-3-8b": dict(
        label="Llama-3-8B",
        awq_path="models/llama-3-8b-awq",
        precision_map="results/phase6a10_planv2_overnight_20260424_1844/llama-3-8b/sensitivity/precision_map_2p5bit.json",
    ),
}


def _worker_run_cell(model_key, config_key, ctx, bs, gen_length, n_runs, n_warmup, out_path):
    """子进程入口：load model → patch → run cell → dump json → exit。"""
    # 子进程内独立 import（避免 fork 复制父进程显存状态）
    import sys
    sys.path.insert(0, "/home/wangqizhu/research/adaptive_kv_quant")
    os.environ.setdefault("HF_DATASETS_CACHE", "/home/wangqizhu/research/adaptive_kv_quant/datasets_cache")
    import json as _json
    import gc
    import logging as _logging
    import torch
    from transformers import AutoTokenizer
    from awq import AutoAWQForCausalLM
    from eval.profile_decode_v2 import profile_decode_v2

    _logging.basicConfig(level=_logging.INFO,
                         format="[%(asctime)s WORKER] %(message)s",
                         datefmt="%H:%M:%S")
    _logger = _logging.getLogger(__name__)

    _logger.info(f"=== START cell: model={model_key} config={config_key} ctx={ctx} bs={bs} ===")

    cfg = MODEL_CFGS[model_key]
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg["awq_path"], trust_remote_code=True)
        model = AutoAWQForCausalLM.from_quantized(
            cfg["awq_path"], fuse_layers=False, device_map={"": 0}, trust_remote_code=True,
        )
        model.eval()

        # Patch
        if config_key == "awq_fp16kv":
            pass  # DynamicCache by default
        elif config_key == "awq_hqq_int2":
            from quantization.kivi.patch import patch_model_for_kv_quant
            patch_model_for_kv_quant(model, {
                "backend": "hqq", "nbits": 2,
                "axis_key": 0, "axis_value": 0,
                "q_group_size": 64, "residual_length": 128,
            })
        elif config_key == "awq_fused_int4_v2":
            from quantization.kivi.patch import patch_model_for_fused_kv_v2
            patch_model_for_fused_kv_v2(model, nbits=4, group_size=64, residual_length=128)
        elif config_key == "awq_fused_int2_v2":
            from quantization.kivi.patch import patch_model_for_fused_kv_v2
            patch_model_for_fused_kv_v2(model, nbits=2, group_size=64, residual_length=128)
        elif config_key == "awq_fused_adaptive_v2":
            with open(cfg["precision_map"]) as f:
                raw = _json.load(f)
            precision_map = {int(k): int(v) for k, v in raw.items()}
            from quantization.kivi.patch import patch_model_for_adaptive_fused_kv_v2
            patch_model_for_adaptive_fused_kv_v2(
                model, precision_map=precision_map,
                group_size=64, residual_length=128, default_nbits=2,
            )
        else:
            raise ValueError(f"Unknown config {config_key}")

        # Run profile_decode_v2 with single (ctx, bs)
        torch.cuda.empty_cache()
        res = profile_decode_v2(
            model, tokenizer,
            context_lengths=[ctx],
            generation_length=gen_length,
            batch_size=bs,
            n_warmup=n_warmup,
            n_runs=n_runs,
            force_min_new_tokens=True,
            dump_first_generation=False,
        )
        # 抽走 sample_generation
        cleaned = {}
        for c, e in res.items():
            ec = dict(e)
            ec.pop("sample_generation", None)
            cleaned[str(c)] = ec

        out = {
            "model_key": model_key,
            "config_key": config_key,
            "ctx": ctx,
            "bs": bs,
            "result": cleaned,
        }
        with open(out_path, "w") as f:
            _json.dump(out, f, indent=2)
        _logger.info(f"=== END cell OK: dumped to {out_path} ===")
        sys.exit(0)
    except Exception as e:
        _logger.error(f"=== END cell ERROR: {e} ===")
        out = {
            "model_key": model_key,
            "config_key": config_key,
            "ctx": ctx,
            "bs": bs,
            "error": str(e)[:500],
        }
        with open(out_path, "w") as f:
            _json.dump(out, f, indent=2)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama-2-7b",
                        help="Model key (only Llama-2 needs OOM rerun)")
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--configs",
                        default="awq_fp16kv,awq_hqq_int2,awq_fused_int4_v2,awq_fused_adaptive_v2,awq_fused_int2_v2")
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--n_runs", type=int, default=5)
    parser.add_argument("--n_warmup", type=int, default=2)
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6a17b_oom_boundary_rerun_{ts}"
    os.makedirs(out_dir, exist_ok=True)

    configs = args.configs.split(",")
    logger.info(f"输出目录: {out_dir}")
    logger.info(f"重跑：{args.model} (ctx={args.ctx}, bs={args.bs}) × {len(configs)} configs")
    logger.info(f"每配置 cold-start 子进程，消除 fragmentation")

    status_path = f"{out_dir}/status.md"
    with open(status_path, "w") as f:
        f.write(f"# Phase 6A.17b OOM boundary rerun\n\n")
        f.write(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"修复目标：{MODEL_CFGS[args.model]['label']} (ctx={args.ctx}, bs={args.bs})\n\n")
        f.write(f"策略：subprocess cold-start per config（消除 PyTorch allocator fragmentation）\n\n")
        f.write("## 进度\n\n")

    # spawn context（不 fork，避免父进程显存状态被复制）
    spawn = mp.get_context("spawn")

    all_results = {}

    for config_key in configs:
        # 跳过 Qwen2-HQQ
        if args.model == "qwen2-7b" and config_key == "awq_hqq_int2":
            with open(status_path, "a") as f:
                f.write(f"- [{datetime.now().strftime('%H:%M:%S')}] {config_key} → SKIP (HQQ Qwen2 已知崩溃)\n")
            continue

        cell_out = f"{out_dir}/{config_key}.json"
        t0 = datetime.now()
        logger.info(f"\n{'='*70}\n[{config_key}] cold-start subprocess\n{'='*70}")

        p = spawn.Process(
            target=_worker_run_cell,
            args=(args.model, config_key, args.ctx, args.bs,
                  args.gen_length, args.n_runs, args.n_warmup, cell_out),
        )
        p.start()
        p.join()
        exit_code = p.exitcode

        elapsed = (datetime.now() - t0).total_seconds()

        # 读子进程 dump
        try:
            with open(cell_out) as f:
                cell_data = json.load(f)
        except FileNotFoundError:
            cell_data = {"error": "subprocess crashed without dumping json"}

        all_results[config_key] = cell_data

        # 状态
        if "error" in cell_data:
            status = f"ERROR ({cell_data['error'][:60]})"
        else:
            res = cell_data.get("result", {})
            ctx_entry = res.get(str(args.ctx), {})
            if isinstance(ctx_entry, dict) and ctx_entry.get("status") == "ok":
                tps = ctx_entry.get("decode_tps", {}).get("mean", 0)
                peak = ctx_entry.get("peak_memory_mb", {}).get("mean", 0)
                status = f"OK tps={tps:.2f}, peak={peak:.0f}MB"
            elif isinstance(ctx_entry, dict) and ctx_entry.get("status") == "error":
                err_str = ctx_entry.get("error", "")
                status = "OOM" if "out of memory" in err_str.lower() else f"ERR ({err_str[:60]})"
            else:
                status = "UNKNOWN"

        with open(status_path, "a") as f:
            f.write(f"- [{datetime.now().strftime('%H:%M:%S')}] {config_key} → {status} ({elapsed:.0f}s)\n")
        logger.info(f"  {config_key} → {status} ({elapsed:.0f}s)")

        # 增量保存全局
        with open(f"{out_dir}/all_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

    # 生成 comparison.md（与原 6A.17 数据对比）
    build_comparison_md(args.model, args.ctx, args.bs, configs, all_results, out_dir)

    with open(status_path, "a") as f:
        f.write(f"\n## 完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("ALL DONE\n")

    logger.info(f"\n✓ 完成：{out_dir}/")


def build_comparison_md(model_key, ctx, bs, configs, all_results, out_dir):
    """生成 6A.17b vs 6A.17 原数据对比表。"""
    ml = MODEL_CFGS[model_key]["label"]
    lines = [
        f"# Phase 6A.17b vs 6A.17 OOM 边界对比（{ml}, ctx={ctx}, bs={bs}）",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 修复策略：subprocess cold-start per config",
        "",
        "## tps 对比",
        "",
        "| Config | 6A.17 (污染同进程) | **6A.17b (cold-start)** | Δ |",
        "| --- | --- | --- | --- |",
    ]

    # 加载 6A.17 数据
    try:
        with open("results/phase6a17_system_full_grid_20260428_1557/all_results.json") as f:
            ref = json.load(f)
    except Exception:
        ref = {}

    for c in configs:
        # 6A.17b 数据
        cell_data = all_results.get(c, {})
        if "error" in cell_data:
            new_status = "ERR"
        else:
            ctx_entry = cell_data.get("result", {}).get(str(ctx), {})
            if isinstance(ctx_entry, dict) and ctx_entry.get("status") == "ok":
                new_tps = ctx_entry.get("decode_tps", {}).get("mean")
                new_status = f"**{new_tps:.2f} tps**" if new_tps else "OK"
            elif isinstance(ctx_entry, dict) and ctx_entry.get("status") == "error":
                err = ctx_entry.get("error", "")
                new_status = "OOM" if "out of memory" in err.lower() else "ERR"
            else:
                new_status = "—"

        # 6A.17 原数据
        ref_cell = ref.get(ml, {}).get(c, {})
        ref_ctx_entry = ref_cell.get(str(bs), {}).get(str(ctx), {}) if isinstance(ref_cell, dict) else {}
        if isinstance(ref_ctx_entry, dict) and ref_ctx_entry.get("status") == "ok":
            ref_tps = ref_ctx_entry.get("decode_tps", {}).get("mean")
            ref_status = f"{ref_tps:.2f} tps" if ref_tps else "OK"
        elif isinstance(ref_ctx_entry, dict) and ref_ctx_entry.get("status") == "error":
            ref_status = "OOM"
        elif "skipped" in ref_cell:
            ref_status = "SKIP"
        else:
            ref_status = "—"

        # Δ
        delta = ""
        if "OOM" in str(ref_status) and "tps" in str(new_status):
            delta = "**fixed (OOM → OK)**"
        elif "tps" in str(ref_status) and "tps" in str(new_status):
            delta = "已 OK，复测"
        elif "OOM" in str(ref_status) and "OOM" in str(new_status):
            delta = "真 OOM"
        else:
            delta = "—"

        lines.append(f"| {c} | {ref_status} | {new_status} | {delta} |")

    lines += [
        "",
        "## 解读",
        "",
        "- **fixed (OOM → OK)** 列说明 fragmentation 是真因",
        "- **真 OOM** 说明该配置确实超显存（FP16 KV 在 ctx=8192 bs=4 下理论 17 GB KV cache，必 OOM）",
        "- 详细分析见 [`docs/phase6a17b_oom_fragmentation_fix.md`](../../docs/phase6a17b_oom_fragmentation_fix.md)",
        "",
    ]

    with open(f"{out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
