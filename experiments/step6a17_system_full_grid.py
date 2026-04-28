"""
Phase 6A.17：系统侧完整 (ctx, bs) grid（5 配置 × 3 模型 × 6 cells）

设计动机
--------
论文 §System Performance 章节需要 3 个表/图：

1. **Table 2**：sub-FP16 KV 量化在系统侧无明显代价
   - 对比维度：FP16 / INT4 / Adaptive 2.5 / INT2（同 Triton 后端，只差 nbits）
   - 结论："tps 三者持平，区别只在 PPL 和 KV memory"

2. **Table 3**：vs HQQ Python baseline 的真正速度优势
   - 对比维度：HQQ Python（旧 baseline）vs Triton（ours）
   - 结论：long ctx + 大 batch 时 Triton 显著 +%

3. **Table 4 / Figure**：KV memory 在 long ctx + 大 batch 下的真实价值
   - 对比维度：(ctx, bs) ∈ {2048,4096,8192} × {1,4} sweep
   - 结论：随 ctx/bs 增大，低 nbits 的 tps/memory 优势浮现，OOM 边界拉宽

之前 Phase 6A.5b/6A.10/6A.11 数据**部分覆盖**但来自不同 run（时间噪声不一致），
INT4 数据**只在 ctx=2048 bs=1**（6A.16）。本 phase 一次性跑全 grid，给论文一个
干净的、同一 run 内的 90-cell 系统数据集。

输入
----
- 3 模型 AWQ W4A16 权重（models/{qwen2-7b,llama-2-7b,llama-3-8b}-awq）
- 3 模型 Adaptive precision_map（results/sensitivity_*/precision_map_2p5bit.json）

输出
----
results/phase6a17_system_full_grid_<ts>/
├── all_results.json                整 dump
├── comparison.md                   多 table 自动生成
├── status.md                       进度（每完成一个 cell 写一行）
├── qwen2-7b/
│   ├── awq_fp16kv.json
│   ├── awq_hqq_int2.json           Qwen2 上跳过（已知崩溃）
│   ├── awq_fused_int4_v2.json      新
│   ├── awq_fused_adaptive_v2.json
│   └── awq_fused_int2_v2.json
├── llama-2-7b/
└── llama-3-8b/

每个 <config>.json 结构：
{
  "1": {                            # bs=1
    "2048": { decode_tps, ttft_ms, peak_memory_mb, ... },
    "4096": ...,
    "8192": ...,
  },
  "4": {                            # bs=4
    "2048": ...,
    ...
  }
}

设计决策
--------
1. **每 (model, config) 重新 load model**：完全状态隔离，避免 patch/unpatch 残留
   代价：3×5=15 次模型加载 ≈ 7-8 min，可接受
2. **HQQ on Qwen2 跳过**：已知崩溃（docs/phase6a9_pre_planv2_fixes.md），
   预期跑会失败浪费时间
3. **OOM 自动捕获**：profile_decode_v2 内置 try/except，OOM cell 写 status=error
4. **进度可见**：status.md 每完成一个 (model, config, ctx, bs) 写一行
"""

import argparse
import gc
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import torch

_PROJECT_ROOT = "/home/wangqizhu/research/adaptive_kv_quant"
sys.path.insert(0, _PROJECT_ROOT)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))

from transformers import AutoTokenizer
from eval.profile_decode_v2 import profile_decode_v2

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

# 5 个 config + Qwen2 跳过 HQQ
CONFIGS = [
    "awq_fp16kv",          # 1: FP16 KV (DynamicCache, 上界)
    "awq_hqq_int2",        # 2: HQQ Python KV2 axis=0（旧 baseline，Qwen2 上跳过）
    "awq_fused_int4_v2",   # 3: Triton INT4 (新，本 phase 主新数据)
    "awq_fused_adaptive_v2", # 4: Triton Adaptive 2.5-bit (ours)
    "awq_fused_int2_v2",   # 5: Triton INT2 (同后端 nbits 对照)
]

CONFIG_LABELS = {
    "awq_fp16kv":            "FP16 KV (DynamicCache)",
    "awq_hqq_int2":          "HQQ Python INT2 (axis=0)",
    "awq_fused_int4_v2":     "Triton INT4 v2 (new)",
    "awq_fused_adaptive_v2": "Triton Adaptive 2.5-bit v2 (ours)",
    "awq_fused_int2_v2":     "Triton INT2 v2",
}


def load_awq(model_path: str):
    from awq import AutoAWQForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        model_path, fuse_layers=False, device_map={"": 0}, trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def free_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def patch_for_config(model, config_key: str, model_key: str):
    """Apply the chosen KV configuration via in-place model patching."""
    if config_key == "awq_fp16kv":
        return  # No patch needed; uses DynamicCache by default

    if config_key == "awq_hqq_int2":
        from quantization.kivi.patch import patch_model_for_kv_quant
        patch_model_for_kv_quant(model, {
            "backend": "hqq", "nbits": 2,
            "axis_key": 0, "axis_value": 0,
            "q_group_size": 64, "residual_length": 128,
        })
        return

    if config_key == "awq_fused_int4_v2":
        from quantization.kivi.patch import patch_model_for_fused_kv_v2
        patch_model_for_fused_kv_v2(model, nbits=4, group_size=64, residual_length=128)
        return

    if config_key == "awq_fused_int2_v2":
        from quantization.kivi.patch import patch_model_for_fused_kv_v2
        patch_model_for_fused_kv_v2(model, nbits=2, group_size=64, residual_length=128)
        return

    if config_key == "awq_fused_adaptive_v2":
        pmap_path = MODEL_CFGS[model_key]["precision_map"]
        with open(pmap_path) as f:
            raw = json.load(f)
        precision_map = {int(k): int(v) for k, v in raw.items()}
        from quantization.kivi.patch import patch_model_for_adaptive_fused_kv_v2
        patch_model_for_adaptive_fused_kv_v2(
            model, precision_map=precision_map,
            group_size=64, residual_length=128, default_nbits=2,
        )
        return

    raise ValueError(f"Unknown config: {config_key}")


def append_status(status_path: str, line: str):
    """Append progress line to status.md."""
    with open(status_path, "a") as f:
        f.write(line + "\n")


def run_grid_for_config(model, tokenizer, ctx_list, bs_list, gen_length, n_runs, n_warmup):
    """对一个 (model, config) 跑 (ctx × bs) 全 grid，返回 dict[bs][ctx] = entry。"""
    out = {}
    for bs in bs_list:
        bs_str = str(bs)
        torch.cuda.empty_cache()
        try:
            res = profile_decode_v2(
                model, tokenizer,
                context_lengths=ctx_list,
                generation_length=gen_length,
                batch_size=bs,
                n_warmup=n_warmup,
                n_runs=n_runs,
                force_min_new_tokens=True,
                dump_first_generation=False,
            )
            # 抽走 sample_generation 字段
            cleaned = {}
            for ctx, e in res.items():
                ec = dict(e)
                ec.pop("sample_generation", None)
                cleaned[str(ctx)] = ec
            out[bs_str] = cleaned
        except Exception as e:
            logger.error(f"  ❌ batch_size={bs} grid failed wholesale: {e}")
            out[bs_str] = {"error": str(e)[:300]}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="qwen2-7b,llama-2-7b,llama-3-8b")
    parser.add_argument("--ctx", default="2048,4096,8192",
                        help="Context lengths comma-separated")
    parser.add_argument("--bs", default="1,4",
                        help="Batch sizes comma-separated")
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--n_runs", type=int, default=5)
    parser.add_argument("--n_warmup", type=int, default=2)
    parser.add_argument("--configs", default=",".join(CONFIGS),
                        help="Configs to run (comma-separated)")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: 1 model × 1 ctx × 1 bs × 1 config")
    args = parser.parse_args()

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"必须单卡（CUDA_VISIBLE_DEVICES=0），当前 {torch.cuda.device_count()}")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6a17_system_full_grid_{ts}"
    os.makedirs(out_dir, exist_ok=True)

    if args.smoke:
        models = ["qwen2-7b"]
        ctx_list = [2048]
        bs_list = [1]
        configs = ["awq_fused_int4_v2"]
        logger.info("🧪 Smoke mode: qwen2-7b × ctx=2048 × bs=1 × INT4 only")
    else:
        models = args.models.split(",")
        ctx_list = [int(x) for x in args.ctx.split(",")]
        bs_list = [int(x) for x in args.bs.split(",")]
        configs = args.configs.split(",")

    logger.info(f"输出目录: {out_dir}")
    logger.info(f"Models: {models}")
    logger.info(f"Configs: {configs}")
    logger.info(f"ctx × bs grid: {ctx_list} × {bs_list}")

    status_path = f"{out_dir}/status.md"
    with open(status_path, "w") as f:
        f.write(f"# Phase 6A.17 system full grid 进度\n\n")
        f.write(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Grid: {len(models)} models × {len(configs)} configs × {len(ctx_list)} ctx × {len(bs_list)} bs\n\n")
        f.write("## 进度\n\n")

    all_results = {}

    for model_key in models:
        cfg = MODEL_CFGS[model_key]
        model_label = cfg["label"]
        all_results[model_label] = {}

        model_dir = f"{out_dir}/{model_key}"
        os.makedirs(model_dir, exist_ok=True)

        for config_key in configs:
            # Qwen2 跳过 HQQ（已知崩溃）
            if model_key == "qwen2-7b" and config_key == "awq_hqq_int2":
                logger.info(f"⏭ 跳过 {model_label} × {config_key}（已知 HQQ 崩溃 on Qwen2）")
                all_results[model_label][config_key] = {"skipped": "HQQ崩溃 on Qwen2"}
                with open(f"{model_dir}/{config_key}.json", "w") as f:
                    json.dump({"skipped": "HQQ崩溃 on Qwen2"}, f, indent=2)
                append_status(status_path,
                              f"- [{datetime.now().strftime('%H:%M:%S')}] {model_label} × {config_key} → SKIP (HQQ Qwen2)")
                continue

            t0 = datetime.now()
            logger.info(f"\n{'='*70}\n[{model_label}] [{config_key}] 加载与 patch\n{'='*70}")
            try:
                model, tokenizer = load_awq(cfg["awq_path"])
                patch_for_config(model, config_key, model_key)
            except Exception as e:
                logger.error(f"  ❌ Load+patch failed: {e}")
                all_results[model_label][config_key] = {"error_load": str(e)[:300]}
                with open(f"{model_dir}/{config_key}.json", "w") as f:
                    json.dump({"error_load": str(e)[:300]}, f, indent=2)
                append_status(status_path,
                              f"- [{datetime.now().strftime('%H:%M:%S')}] {model_label} × {config_key} → ERROR (load)")
                continue

            grid_res = run_grid_for_config(
                model, tokenizer, ctx_list, bs_list,
                gen_length=args.gen_length,
                n_runs=args.n_runs,
                n_warmup=args.n_warmup,
            )

            all_results[model_label][config_key] = grid_res
            with open(f"{model_dir}/{config_key}.json", "w") as f:
                json.dump(grid_res, f, indent=2)

            free_model(model)

            elapsed = (datetime.now() - t0).total_seconds()
            ok_cells = sum(
                1 for bs in grid_res
                if isinstance(grid_res[bs], dict) and "error" not in grid_res[bs]
                for ctx in grid_res[bs]
                if isinstance(grid_res[bs][ctx], dict) and grid_res[bs][ctx].get("status") == "ok"
            )
            total_cells = len(ctx_list) * len(bs_list)
            append_status(status_path,
                          f"- [{datetime.now().strftime('%H:%M:%S')}] {model_label} × {config_key} → DONE ({ok_cells}/{total_cells} ok) {elapsed:.0f}s")
            logger.info(f"  ✓ ok_cells={ok_cells}/{total_cells}  elapsed={elapsed:.0f}s")

            # 增量保存全局
            with open(f"{out_dir}/all_results.json", "w") as f:
                json.dump(all_results, f, indent=2)

    # 生成 comparison.md
    build_comparison_md(all_results, ctx_list, bs_list, configs, models, f"{out_dir}/comparison.md")

    append_status(status_path, f"\n## 完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    append_status(status_path, "ALL DONE")
    logger.info(f"\n✓ 完成：{out_dir}/")


def build_comparison_md(all_results, ctx_list, bs_list, configs, models, out_path):
    """生成多 table 对比 markdown：
    - Table A：每 (ctx, bs) 一张 5 配置 × 3 模型 tps 对比
    - Table B：每模型一张 5 配置 × 6 (ctx, bs) tps 矩阵
    - Table C：vs HQQ Python tps 加速比（仅 Llama-2/3）
    """
    lines = [
        "# Phase 6A.17 系统侧完整 grid 对比",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> Grid：{len(models)} 模型 × {len(configs)} 配置 × {len(ctx_list)} ctx × {len(bs_list)} bs",
        f"> 协议：force_min_new_tokens=True, n_runs=5, gen_length=128",
        "",
        "---",
        "",
        "## Table A — 每 (ctx, bs) 切片：5 配置 × 3 模型 decode tps",
        "",
    ]
    for bs in bs_list:
        for ctx in ctx_list:
            lines += [
                f"### bs={bs}, ctx={ctx}",
                "",
                "| 模型 | " + " | ".join(CONFIG_LABELS.get(c, c) for c in configs) + " |",
                "| --- | " + " | ".join(["---"] * len(configs)) + " |",
            ]
            for model_key in models:
                ml = MODEL_CFGS[model_key]["label"]
                row = [ml]
                for c in configs:
                    cell = all_results.get(ml, {}).get(c, {})
                    if isinstance(cell, dict) and "skipped" in cell:
                        row.append("SKIP")
                        continue
                    if isinstance(cell, dict) and "error_load" in cell:
                        row.append("LOAD-ERR")
                        continue
                    bs_entry = cell.get(str(bs), {}) if isinstance(cell, dict) else {}
                    ctx_entry = bs_entry.get(str(ctx), {}) if isinstance(bs_entry, dict) else {}
                    if not isinstance(ctx_entry, dict):
                        row.append("—")
                        continue
                    if ctx_entry.get("status") == "ok":
                        tps = ctx_entry.get("decode_tps", {}).get("mean")
                        row.append(f"{tps:.2f}" if isinstance(tps, (int, float)) else "—")
                    elif ctx_entry.get("status") == "error":
                        row.append("OOM" if "out of memory" in ctx_entry.get("error", "").lower() else "ERR")
                    else:
                        row.append("—")
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

    # Table B：每模型一张 tps × (ctx, bs) 矩阵
    lines += ["---", "", "## Table B — 每模型 tps × (ctx, bs) 矩阵", ""]
    for model_key in models:
        ml = MODEL_CFGS[model_key]["label"]
        lines += [f"### {ml}", ""]
        # 构造 6 列：(ctx, bs)
        cell_cols = [f"ctx={c}|bs={b}" for b in bs_list for c in ctx_list]
        lines += [
            "| Config | " + " | ".join(cell_cols) + " |",
            "| --- | " + " | ".join(["---"] * len(cell_cols)) + " |",
        ]
        for c in configs:
            row = [CONFIG_LABELS.get(c, c)]
            cell = all_results.get(ml, {}).get(c, {})
            if isinstance(cell, dict) and ("skipped" in cell or "error_load" in cell):
                row += ["—"] * len(cell_cols)
            else:
                for bs in bs_list:
                    for ctx in ctx_list:
                        bs_entry = cell.get(str(bs), {}) if isinstance(cell, dict) else {}
                        ctx_entry = bs_entry.get(str(ctx), {}) if isinstance(bs_entry, dict) else {}
                        if isinstance(ctx_entry, dict) and ctx_entry.get("status") == "ok":
                            tps = ctx_entry.get("decode_tps", {}).get("mean")
                            row.append(f"{tps:.2f}" if isinstance(tps, (int, float)) else "—")
                        elif isinstance(ctx_entry, dict) and ctx_entry.get("status") == "error":
                            row.append("OOM" if "out of memory" in ctx_entry.get("error", "").lower() else "ERR")
                        else:
                            row.append("—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # Table C：vs HQQ tps 加速比（仅 Llama-2/3）
    lines += ["---", "", "## Table C — vs HQQ Python baseline tps 加速比（Llama-2/3）", ""]
    lines += [
        "| 模型 | (ctx, bs) | HQQ Python | Triton INT4 | Triton Adaptive | Triton INT2 | INT2 vs HQQ |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model_key in ["llama-2-7b", "llama-3-8b"]:
        if model_key not in models:
            continue
        ml = MODEL_CFGS[model_key]["label"]
        for bs in bs_list:
            for ctx in ctx_list:
                row = [ml, f"({ctx}, {bs})"]

                def _get_tps(c):
                    cell = all_results.get(ml, {}).get(c, {})
                    bs_entry = cell.get(str(bs), {}) if isinstance(cell, dict) else {}
                    ctx_entry = bs_entry.get(str(ctx), {}) if isinstance(bs_entry, dict) else {}
                    if isinstance(ctx_entry, dict) and ctx_entry.get("status") == "ok":
                        return ctx_entry.get("decode_tps", {}).get("mean")
                    return None

                hqq_tps = _get_tps("awq_hqq_int2")
                int4_tps = _get_tps("awq_fused_int4_v2")
                adp_tps = _get_tps("awq_fused_adaptive_v2")
                int2_tps = _get_tps("awq_fused_int2_v2")

                row.append(f"{hqq_tps:.2f}" if isinstance(hqq_tps, (int, float)) else "—")
                row.append(f"{int4_tps:.2f}" if isinstance(int4_tps, (int, float)) else "—")
                row.append(f"{adp_tps:.2f}" if isinstance(adp_tps, (int, float)) else "—")
                row.append(f"{int2_tps:.2f}" if isinstance(int2_tps, (int, float)) else "—")
                if isinstance(hqq_tps, (int, float)) and isinstance(int2_tps, (int, float)) and hqq_tps > 0:
                    row.append(f"{(int2_tps/hqq_tps - 1)*100:+.1f}%")
                else:
                    row.append("—")
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    lines += [
        "---",
        "",
        "## 解读建议",
        "",
        "- **Table A**：固定 (ctx, bs) 后看 5 配置 tps —— sub-FP16 量化方案 tps 应基本持平",
        "- **Table B**：固定模型后看 (ctx, bs) 扩张 —— 长 ctx + 大 bs 时低 nbits 的内存优势浮现（可能体现为 OOM/不 OOM）",
        "- **Table C**：vs HQQ 加速比 —— Triton 后端比 Python HQQ 显著 +%（论文最强单点 +95.5%）",
        "",
        "详见 `RESULTS_OVERVIEW.md` 综合解读。",
        "",
    ]

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
