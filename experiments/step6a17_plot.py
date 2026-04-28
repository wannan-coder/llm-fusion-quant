"""
Phase 6A.17 figure 生成脚本

输入：
  results/phase6a17_system_full_grid_<ts>/all_results.json

输出（PNG + PDF 双格式）：
  <out>/figures/
    fig1_tps_vs_ctx_3models.{png,pdf}      主图：3 模型 × 2 bs panel × tps vs ctx
    fig2_speedup_vs_hqq.{png,pdf}          vs HQQ 加速比 heatmap（Llama-2/3）
    fig3_oom_map.{png,pdf}                 OOM map（哪些 cell 跑通了）

设计：
- 论文用图字体 ≥10pt；PDF 矢量优先
- 颜色：FP16 灰，HQQ 红，INT4 蓝，Adaptive 绿（强调），INT2 橙
- 不显示 SKIP cell 上的标记
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


CONFIG_ORDER = ["awq_fp16kv", "awq_hqq_int2", "awq_fused_int4_v2", "awq_fused_adaptive_v2", "awq_fused_int2_v2"]
CONFIG_LABEL = {
    "awq_fp16kv":            "FP16 KV",
    "awq_hqq_int2":          "HQQ Python INT2",
    "awq_fused_int4_v2":     "Triton INT4 (new)",
    "awq_fused_adaptive_v2": "Triton Adaptive 2.5b (ours)",
    "awq_fused_int2_v2":     "Triton INT2",
}
CONFIG_COLOR = {
    "awq_fp16kv":            "#888888",
    "awq_hqq_int2":          "#d62728",
    "awq_fused_int4_v2":     "#1f77b4",
    "awq_fused_adaptive_v2": "#2ca02c",
    "awq_fused_int2_v2":     "#ff7f0e",
}
CONFIG_LINESTYLE = {
    "awq_fp16kv":            "--",
    "awq_hqq_int2":          ":",
    "awq_fused_int4_v2":     "-",
    "awq_fused_adaptive_v2": "-",
    "awq_fused_int2_v2":     "-",
}
CONFIG_LINEWIDTH = {
    "awq_fp16kv":            1.5,
    "awq_hqq_int2":          1.5,
    "awq_fused_int4_v2":     2.0,
    "awq_fused_adaptive_v2": 2.5,
    "awq_fused_int2_v2":     2.0,
}
CONFIG_MARKER = {
    "awq_fp16kv":            "x",
    "awq_hqq_int2":          "v",
    "awq_fused_int4_v2":     "s",
    "awq_fused_adaptive_v2": "D",
    "awq_fused_int2_v2":     "o",
}


def get_tps(all_results, model_label, config_key, ctx, bs):
    cell = all_results.get(model_label, {}).get(config_key, {})
    if not isinstance(cell, dict) or "skipped" in cell or "error_load" in cell:
        return None
    bs_entry = cell.get(str(bs), {})
    ctx_entry = bs_entry.get(str(ctx), {}) if isinstance(bs_entry, dict) else {}
    if isinstance(ctx_entry, dict) and ctx_entry.get("status") == "ok":
        return ctx_entry.get("decode_tps", {}).get("mean")
    return None


def fig1_tps_vs_ctx(all_results, models, ctx_list, bs_list, out_dir):
    """3 行（模型）× 2 列（bs）面板，每个 panel 显示 5 配置 tps vs ctx 折线。"""
    fig, axes = plt.subplots(len(models), len(bs_list),
                             figsize=(5*len(bs_list), 3*len(models)),
                             sharex=True)
    if len(models) == 1:
        axes = [axes]
    if len(bs_list) == 1:
        axes = [[ax] for ax in axes]

    for i, model_key in enumerate(models):
        model_label = MODEL_LABELS[model_key]
        for j, bs in enumerate(bs_list):
            ax = axes[i][j]
            for config in CONFIG_ORDER:
                ys = [get_tps(all_results, model_label, config, ctx, bs) for ctx in ctx_list]
                xs_valid = [c for c, y in zip(ctx_list, ys) if y is not None]
                ys_valid = [y for y in ys if y is not None]
                if not ys_valid:
                    continue
                ax.plot(xs_valid, ys_valid,
                        marker=CONFIG_MARKER[config],
                        color=CONFIG_COLOR[config],
                        linestyle=CONFIG_LINESTYLE[config],
                        linewidth=CONFIG_LINEWIDTH[config],
                        label=CONFIG_LABEL[config] if i == 0 and j == 0 else None,
                        markersize=7, alpha=0.9)

            ax.set_title(f"{model_label}  bs={bs}", fontsize=11)
            if j == 0:
                ax.set_ylabel("decode tps", fontsize=10)
            if i == len(models) - 1:
                ax.set_xlabel("context length", fontsize=10)
            ax.set_xticks(ctx_list)
            ax.set_xticklabels([f"{c//1024}K" for c in ctx_list])
            ax.grid(alpha=0.3)

    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=5, fontsize=9, frameon=False)
    fig.suptitle("Decode Throughput vs Context Length (5 KV Configs × 3 Models × 2 Batch Sizes)",
                 fontsize=12, y=1.06)
    fig.tight_layout(rect=[0, 0, 1, 1.0])
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/fig1_tps_vs_ctx_3models.{ext}",
                    dpi=200 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def fig2_speedup_vs_hqq(all_results, models, ctx_list, bs_list, out_dir):
    """heatmap: 行=(ctx, bs)，列=(Triton config)，cell=tps Δ% vs HQQ。
    仅 Llama-2 / Llama-3。
    """
    triton_configs = ["awq_fused_int4_v2", "awq_fused_adaptive_v2", "awq_fused_int2_v2"]
    plot_models = [m for m in models if m != "qwen2-7b"]

    fig, axes = plt.subplots(1, len(plot_models),
                             figsize=(5*len(plot_models), 4))
    if len(plot_models) == 1:
        axes = [axes]

    for ax, model_key in zip(axes, plot_models):
        model_label = MODEL_LABELS[model_key]
        cells = []
        row_labels = []
        for bs in bs_list:
            for ctx in ctx_list:
                row_labels.append(f"({ctx},{bs})")
                hqq_tps = get_tps(all_results, model_label, "awq_hqq_int2", ctx, bs)
                row = []
                for c in triton_configs:
                    triton_tps = get_tps(all_results, model_label, c, ctx, bs)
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
        ax.set_title(f"{model_label}\n(tps Δ% vs HQQ baseline)", fontsize=11)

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

    fig.suptitle("Speed-up vs HQQ Python Baseline (Triton Backend Wins Across All Cells)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/fig2_speedup_vs_hqq.{ext}",
                    dpi=200 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def fig3_oom_map(all_results, models, ctx_list, bs_list, out_dir):
    """5 配置 × 6 (ctx,bs) × 3 模型 grid。每 cell 显示 OK/OOM/SKIP。"""
    fig, axes = plt.subplots(1, len(models), figsize=(5*len(models), 4.5))
    if len(models) == 1:
        axes = [axes]

    cell_labels = [f"({ctx},{bs})" for bs in bs_list for ctx in ctx_list]

    for ax, model_key in zip(axes, models):
        model_label = MODEL_LABELS[model_key]
        # 矩阵：行=config, 列=(ctx, bs)
        # 0=OOM, 1=OK, 2=SKIP
        mat = np.full((len(CONFIG_ORDER), len(cell_labels)), -1.0)
        for i, c in enumerate(CONFIG_ORDER):
            cell = all_results.get(model_label, {}).get(c, {})
            if isinstance(cell, dict) and "skipped" in cell:
                mat[i, :] = 2
                continue
            if isinstance(cell, dict) and "error_load" in cell:
                mat[i, :] = 0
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

        # color: 0=red(OOM), 1=green(OK), 2=gray(SKIP)
        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(["#d62728", "#2ca02c", "#aaaaaa"])
        ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=2)
        ax.set_xticks(range(len(cell_labels)))
        ax.set_xticklabels(cell_labels, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(CONFIG_ORDER)))
        ax.set_yticklabels([CONFIG_LABEL[c] for c in CONFIG_ORDER], fontsize=9)
        ax.set_title(f"{model_label}\n(green=OK, red=OOM, gray=SKIP)", fontsize=11)

        # Annotate tps on OK cells
        for i, c in enumerate(CONFIG_ORDER):
            j = 0
            for bs in bs_list:
                for ctx in ctx_list:
                    if mat[i, j] == 1:
                        tps = get_tps(all_results, model_label, c, ctx, bs)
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

    fig.suptitle("OOM Boundary Map: KV Configs × (ctx, bs) × Models",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/fig3_oom_map.{ext}",
                    dpi=200 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


MODEL_LABELS = {
    "qwen2-7b": "Qwen2-7B",
    "llama-2-7b": "Llama-2-7B",
    "llama-3-8b": "Llama-3-8B",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True,
                        help="Phase 6A.17 输出目录（含 all_results.json）")
    parser.add_argument("--ctx", default="2048,4096,8192")
    parser.add_argument("--bs", default="1,4")
    parser.add_argument("--models", default="qwen2-7b,llama-2-7b,llama-3-8b")
    args = parser.parse_args()

    all_results_path = f"{args.results_dir}/all_results.json"
    with open(all_results_path) as f:
        all_results = json.load(f)

    out_dir = f"{args.results_dir}/figures"
    os.makedirs(out_dir, exist_ok=True)

    ctx_list = [int(x) for x in args.ctx.split(",")]
    bs_list = [int(x) for x in args.bs.split(",")]
    models = args.models.split(",")

    print(f"生成图表 → {out_dir}/")
    fig1_tps_vs_ctx(all_results, models, ctx_list, bs_list, out_dir)
    print(f"  ✓ fig1_tps_vs_ctx_3models.{{png,pdf}}")

    fig2_speedup_vs_hqq(all_results, models, ctx_list, bs_list, out_dir)
    print(f"  ✓ fig2_speedup_vs_hqq.{{png,pdf}}")

    fig3_oom_map(all_results, models, ctx_list, bs_list, out_dir)
    print(f"  ✓ fig3_oom_map.{{png,pdf}}")


if __name__ == "__main__":
    main()
