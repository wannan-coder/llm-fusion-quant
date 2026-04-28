"""
Phase 6A.17b：corrected OOM map 图

合并 Phase 6A.17 主 grid 数据 + 6A.17b cold-start 修正数据，
对 Llama-2 ctx=8192 bs=4 的 5 个 cell 用 6A.17b 数据替换原 6A.17 的污染数据。

输入：
  - results/phase6a17_system_full_grid_20260428_1557/all_results.json
  - results/phase6a17b_oom_boundary_rerun_gpu1_20260428_2014/all_results.json

输出：
  results/phase6a17b_oom_boundary_rerun_gpu1_<ts>/figures/
    fig_oom_map_corrected.{png,pdf}        修正后的 OOM map
    fig_speedup_corrected.{png,pdf}        修正后的 vs HQQ heatmap
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


CONFIG_ORDER = ["awq_fp16kv", "awq_hqq_int2", "awq_fused_int4_v2", "awq_fused_adaptive_v2", "awq_fused_int2_v2"]
CONFIG_LABEL = {
    "awq_fp16kv":            "FP16 KV",
    "awq_hqq_int2":          "HQQ Python INT2",
    "awq_fused_int4_v2":     "Triton INT4",
    "awq_fused_adaptive_v2": "Triton Adaptive 2.5b (ours)",
    "awq_fused_int2_v2":     "Triton INT2",
}
MODEL_LABELS = {
    "qwen2-7b": "Qwen2-7B",
    "llama-2-7b": "Llama-2-7B",
    "llama-3-8b": "Llama-3-8B",
}


def load_main_grid(path):
    with open(path) as f:
        return json.load(f)


def load_rerun(path):
    """Load 6A.17b cold-start data and reformat to match main grid structure.

    Returns dict[model_label][config_key][bs_str][ctx_str] = entry
    """
    with open(path) as f:
        rerun = json.load(f)
    out = {}
    for c, cell_data in rerun.items():
        if "error" in cell_data:
            continue
        model_label = MODEL_LABELS.get(cell_data["model_key"])
        if not model_label:
            continue
        bs = str(cell_data["bs"])
        ctx = str(cell_data["ctx"])
        out.setdefault(model_label, {}).setdefault(c, {}).setdefault(bs, {})[ctx] = cell_data["result"][ctx]
    return out


def merge(main, override):
    """Override main grid cells with rerun data."""
    out = json.loads(json.dumps(main))  # deep copy
    for ml, cfgs in override.items():
        for c, by_bs in cfgs.items():
            for bs, by_ctx in by_bs.items():
                for ctx, entry in by_ctx.items():
                    out.setdefault(ml, {}).setdefault(c, {}).setdefault(bs, {})[ctx] = entry
    return out


def get_tps(data, ml, c, ctx, bs):
    cell = data.get(ml, {}).get(c, {})
    if not isinstance(cell, dict) or "skipped" in cell or "error_load" in cell:
        return None
    bs_entry = cell.get(str(bs), {})
    ctx_entry = bs_entry.get(str(ctx), {}) if isinstance(bs_entry, dict) else {}
    if isinstance(ctx_entry, dict) and ctx_entry.get("status") == "ok":
        return ctx_entry.get("decode_tps", {}).get("mean")
    return None


def fig_oom_map_corrected(data, models, ctx_list, bs_list, out_dir):
    fig, axes = plt.subplots(1, len(models), figsize=(5*len(models), 4.5))
    if len(models) == 1:
        axes = [axes]

    cell_labels = [f"({ctx},{bs})" for bs in bs_list for ctx in ctx_list]

    for ax, model_key in zip(axes, models):
        model_label = MODEL_LABELS[model_key]
        # 0=OOM, 1=OK, 2=SKIP
        mat = np.full((len(CONFIG_ORDER), len(cell_labels)), -1.0)
        for i, c in enumerate(CONFIG_ORDER):
            cell = data.get(model_label, {}).get(c, {})
            if isinstance(cell, dict) and "skipped" in cell:
                mat[i, :] = 2
                continue
            j = 0
            for bs in bs_list:
                for ctx in ctx_list:
                    bs_entry = cell.get(str(bs), {}) if isinstance(cell, dict) else {}
                    ctx_entry = bs_entry.get(str(ctx), {}) if isinstance(bs_entry, dict) else {}
                    if isinstance(ctx_entry, dict) and ctx_entry.get("status") == "ok":
                        mat[i, j] = 1
                    else:
                        mat[i, j] = 0
                    j += 1

        cmap = ListedColormap(["#d62728", "#2ca02c", "#aaaaaa"])
        ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=2)
        ax.set_xticks(range(len(cell_labels)))
        ax.set_xticklabels(cell_labels, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(CONFIG_ORDER)))
        ax.set_yticklabels([CONFIG_LABEL[c] for c in CONFIG_ORDER], fontsize=9)
        ax.set_title(f"{model_label}\n(corrected with 6A.17b cold-start)", fontsize=11)

        for i, c in enumerate(CONFIG_ORDER):
            j = 0
            for bs in bs_list:
                for ctx in ctx_list:
                    if mat[i, j] == 1:
                        tps = get_tps(data, model_label, c, ctx, bs)
                        if tps is not None:
                            ax.text(j, i, f"{tps:.0f}", ha="center", va="center",
                                    color="white", fontsize=8, fontweight="bold")
                    elif mat[i, j] == 0:
                        ax.text(j, i, "OOM", ha="center", va="center",
                                color="white", fontsize=8)
                    else:
                        ax.text(j, i, "SKIP", ha="center", va="center",
                                color="white", fontsize=7)
                    j += 1

    fig.suptitle("Corrected OOM Boundary Map (post-fragmentation fix on Llama-2 ctx=8192 bs=4)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/fig_oom_map_corrected.{ext}",
                    dpi=200 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def fig_speedup_corrected(data, models, ctx_list, bs_list, out_dir):
    triton_configs = ["awq_fused_int4_v2", "awq_fused_adaptive_v2", "awq_fused_int2_v2"]
    plot_models = [m for m in models if m != "qwen2-7b"]

    fig, axes = plt.subplots(1, len(plot_models), figsize=(5*len(plot_models), 4))
    if len(plot_models) == 1:
        axes = [axes]

    for ax, model_key in zip(axes, plot_models):
        model_label = MODEL_LABELS[model_key]
        cells = []
        row_labels = []
        for bs in bs_list:
            for ctx in ctx_list:
                row_labels.append(f"({ctx},{bs})")
                hqq_tps = get_tps(data, model_label, "awq_hqq_int2", ctx, bs)
                row = []
                for c in triton_configs:
                    triton_tps = get_tps(data, model_label, c, ctx, bs)
                    if hqq_tps and triton_tps:
                        row.append((triton_tps / hqq_tps - 1) * 100)
                    else:
                        row.append(np.nan)
                cells.append(row)
        cells = np.array(cells)

        im = ax.imshow(cells, cmap="RdYlGn", aspect="auto", vmin=-10, vmax=100)
        ax.set_xticks(range(len(triton_configs)))
        ax.set_xticklabels([CONFIG_LABEL[c].replace("Triton ", "") for c in triton_configs],
                           rotation=20, ha="right", fontsize=9)
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=9)
        ax.set_title(f"{model_label}\n(corrected, vs HQQ baseline)", fontsize=11)

        for i in range(cells.shape[0]):
            for j in range(cells.shape[1]):
                v = cells[i, j]
                if np.isnan(v):
                    txt = "—"
                else:
                    txt = f"{v:+.0f}%"
                ax.text(j, i, txt, ha="center", va="center",
                        color="black" if not np.isnan(v) and abs(v) < 60 else "white",
                        fontsize=9)

        plt.colorbar(im, ax=ax, label="Δ tps %")

    fig.suptitle("Corrected Speed-up vs HQQ Baseline (Llama-2 ctx=8192 bs=4 cells refilled)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/fig_speedup_corrected.{ext}",
                    dpi=200 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir",
                        default="results/phase6a17_system_full_grid_20260428_1557")
    parser.add_argument("--rerun_dir",
                        default="results/phase6a17b_oom_boundary_rerun_gpu1_20260428_2014")
    args = parser.parse_args()

    main = load_main_grid(f"{args.main_dir}/all_results.json")
    override = load_rerun(f"{args.rerun_dir}/all_results.json")
    merged = merge(main, override)

    out_dir = f"{args.rerun_dir}/figures"
    os.makedirs(out_dir, exist_ok=True)

    # 也保存 merged 数据备查
    with open(f"{args.rerun_dir}/all_results_merged.json", "w") as f:
        json.dump(merged, f, indent=2)

    models = ["qwen2-7b", "llama-2-7b", "llama-3-8b"]
    ctx_list = [2048, 4096, 8192]
    bs_list = [1, 4]

    print(f"生成 corrected 图表 → {out_dir}/")
    fig_oom_map_corrected(merged, models, ctx_list, bs_list, out_dir)
    print(f"  ✓ fig_oom_map_corrected.{{png,pdf}}")
    fig_speedup_corrected(merged, models, ctx_list, bs_list, out_dir)
    print(f"  ✓ fig_speedup_corrected.{{png,pdf}}")


if __name__ == "__main__":
    main()
