"""
Phase 6A.14b：NIAH heatmap 绘图。

读 phase6a14_niah_<ts>/all_results.json，生成 3 模型 × 3 配置 = 9 panel grid 热图：
  X 轴 ctx 长度
  Y 轴 needle depth (%)
  颜色 accuracy（0=红，1=绿）

输出
----
<niah_dir>/heatmaps/
  niah_grid_3models.{png,pdf}      9-panel 主图
  niah_per_model_<model>.{png,pdf} 单模型 3 配置（可选）
  README.md                          说明
"""

import argparse
import json
import os


def setup_thesis_style(plt):
    plt.rcParams.update({
        "font.family":        "serif",
        "font.serif":         ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "font.size":          10,
        "axes.labelsize":     11,
        "axes.titlesize":     11,
        "xtick.labelsize":    9,
        "ytick.labelsize":    9,
        "legend.fontsize":    9,
        "savefig.bbox":       "tight",
        "savefig.dpi":        300,
        "pdf.fonttype":       42,
        "ps.fonttype":        42,
    })


def plot_grid(all_results: dict, out_prefix: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    setup_thesis_style(plt)

    models = list(all_results.keys())
    configs = [
        ("awq_fp16kv", "FP16 KV"),
        ("awq_fused_int2_v2", "Fused INT2 v2"),
        ("awq_fused_adaptive_v2", "Fused Adaptive v2"),
    ]
    n_rows = len(models)
    n_cols = len(configs)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, n_rows * 3.0))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for r, model in enumerate(models):
        for c, (cfg_key, cfg_label) in enumerate(configs):
            ax = axes[r, c]
            entry = all_results[model].get(cfg_key, {})
            grid = entry.get("accuracy_grid", {})
            if not grid:
                ax.text(0.5, 0.5, "(no data)", transform=ax.transAxes,
                        ha="center", va="center", color="gray")
                ax.set_axis_off()
                continue

            # 构 matrix（depth × ctx）
            ctxs = sorted([int(k) for k in grid.keys()])
            depths = sorted([float(d) for d in grid[str(ctxs[0])].keys()])
            mat = np.zeros((len(depths), len(ctxs)))
            for ci, ctx in enumerate(ctxs):
                for di, dep in enumerate(depths):
                    mat[di, ci] = grid[str(ctx)].get(str(dep), 0.0)

            im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto",
                           interpolation="nearest")
            ax.set_xticks(range(len(ctxs)))
            ax.set_xticklabels([str(c) for c in ctxs])
            ax.set_yticks(range(len(depths)))
            ax.set_yticklabels([f"{int(d*100)}%" for d in depths])
            if r == n_rows - 1:
                ax.set_xlabel("Context length", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{model}\nNeedle depth", fontsize=10, fontweight="bold")
            if r == 0:
                ax.set_title(cfg_label, fontsize=11, pad=8)

            # 在每个格子内标 accuracy 数字
            for ci in range(len(ctxs)):
                for di in range(len(depths)):
                    val = mat[di, ci]
                    color = "white" if val < 0.4 or val > 0.7 else "black"
                    ax.text(ci, di, f"{val:.2f}", ha="center", va="center",
                            fontsize=8, color=color, fontweight="bold")

    # 共享 colorbar
    fig.subplots_adjust(right=0.92)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.018, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Accuracy", fontsize=10)

    plt.suptitle("Needle-in-a-Haystack: 3 models × 3 KV configs",
                 fontsize=12, fontweight="bold", y=0.995)

    for ext in ("png", "pdf"):
        plt.savefig(f"{out_prefix}.{ext}")
        print(f"  [niah_grid] {out_prefix}.{ext}")
    plt.close(fig)


def plot_per_model(all_results: dict, out_dir: str):
    """每个模型单独 1 行 × 3 配置的图（更紧凑）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    setup_thesis_style(plt)

    configs = [
        ("awq_fp16kv", "FP16 KV"),
        ("awq_fused_int2_v2", "Fused INT2 v2"),
        ("awq_fused_adaptive_v2", "Fused Adaptive v2"),
    ]
    for model, cfg_data in all_results.items():
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        slug = model.lower().replace(" ", "-")
        for c, (cfg_key, cfg_label) in enumerate(configs):
            ax = axes[c]
            entry = cfg_data.get(cfg_key, {})
            grid = entry.get("accuracy_grid", {})
            if not grid:
                ax.text(0.5, 0.5, "(no data)", transform=ax.transAxes,
                        ha="center", va="center", color="gray")
                ax.set_axis_off(); continue
            ctxs = sorted([int(k) for k in grid.keys()])
            depths = sorted([float(d) for d in grid[str(ctxs[0])].keys()])
            mat = np.zeros((len(depths), len(ctxs)))
            for ci, ctx in enumerate(ctxs):
                for di, dep in enumerate(depths):
                    mat[di, ci] = grid[str(ctx)].get(str(dep), 0.0)
            im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto",
                           interpolation="nearest")
            ax.set_xticks(range(len(ctxs)))
            ax.set_xticklabels([str(c) for c in ctxs])
            ax.set_yticks(range(len(depths)))
            ax.set_yticklabels([f"{int(d*100)}%" for d in depths])
            ax.set_xlabel("Context length")
            if c == 0:
                ax.set_ylabel("Needle depth")
            ax.set_title(cfg_label, pad=8)
            for ci in range(len(ctxs)):
                for di in range(len(depths)):
                    val = mat[di, ci]
                    color = "white" if val < 0.4 or val > 0.7 else "black"
                    ax.text(ci, di, f"{val:.2f}", ha="center", va="center",
                            fontsize=8, color=color, fontweight="bold")
        plt.suptitle(model, fontsize=12, fontweight="bold")
        plt.tight_layout()
        for ext in ("png", "pdf"):
            plt.savefig(f"{out_dir}/niah_per_model_{slug}.{ext}")
            print(f"  [per_model] {out_dir}/niah_per_model_{slug}.{ext}")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--niah_dir", required=True,
                        help="phase6a14_niah_<ts> 目录")
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or f"{args.niah_dir}/heatmaps"
    os.makedirs(out_dir, exist_ok=True)

    with open(f"{args.niah_dir}/all_results.json") as f:
        all_results = json.load(f)

    plot_grid(all_results, f"{out_dir}/niah_grid_3models")
    plot_per_model(all_results, out_dir)
    print(f"\n✓ heatmaps: {out_dir}/")


if __name__ == "__main__":
    main()
