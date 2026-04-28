"""
Phase 6A.14 配套：NIAH 结果热图生成（学位论文级排版）。

读取 step6a14_niah.py 的输出，生成：
- 每模型一张 3-panel 热图（每 panel 一个配置）
- 三模型组合大图（3 行 × 3 列 = 9 panel）
- accuracy 差值热图（Adaptive vs INT2 的 cell-wise Δaccuracy）

排版参考 v4 Pareto plot 的 thesis 标准：DejaVu Serif、12.5pt、300 DPI、PDF 矢量。

输出
----
<niah_dir>/heatmaps/
  heatmap_grid_3models.{png,pdf}            主图：3 行 × 3 列
  heatmap_diff_adaptive_vs_int2.{png,pdf}   差值图：Adaptive − INT2 accuracy
  heatmap_per_model_<model>.{png,pdf}       每模型独立 3-panel
"""

import argparse
import json
import os


CONFIG_ORDER = [
    ("awq_fp16kv", "FP16 KV"),
    ("awq_fused_int2_v2", "Fused INT2 v2"),
    ("awq_fused_adaptive_v2", "Fused Adaptive v2"),
]


def setup_thesis_style(plt):
    plt.rcParams.update({
        "font.family":        "serif",
        "font.serif":         ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "font.size":          11,
        "axes.labelsize":     12.5,
        "axes.titlesize":     12,
        "xtick.labelsize":    10,
        "ytick.labelsize":    10,
        "legend.fontsize":    10.5,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.linewidth":     0.9,
        "savefig.bbox":       "tight",
        "savefig.dpi":        300,
        "pdf.fonttype":       42,
        "ps.fonttype":        42,
    })


def grid_to_matrix(grid: dict, ctx_lengths: list, depths: list):
    """
    把 nested dict accuracy_grid 转成 2D numpy array：
      行 = depths（从浅到深），列 = ctx_lengths（从短到长）。
    """
    import numpy as np
    M = np.full((len(depths), len(ctx_lengths)), np.nan)
    for j, c in enumerate(ctx_lengths):
        cell_dict = grid.get(str(c), {})
        for i, d in enumerate(depths):
            v = cell_dict.get(str(d))
            if v is not None:
                M[i, j] = v
    return M


def plot_heatmap_grid(all_results: dict, out_path: str, models: list,
                       depths: list, model_ctx_map: dict):
    """3 行 × 3 列大图。每行一模型，每列一配置。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    setup_thesis_style(plt)

    n_rows = len(models)
    n_cols = len(CONFIG_ORDER)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 4.0 * n_rows),
                             squeeze=False)

    for row_idx, m in enumerate(models):
        ml = m  # 注意此处是 label（已经是 "Qwen2-7B" 等）
        ctx_lengths = model_ctx_map[ml]
        for col_idx, (cfg_key, cfg_label) in enumerate(CONFIG_ORDER):
            ax = axes[row_idx, col_idx]
            r = all_results.get(ml, {}).get(cfg_key, {})
            grid = r.get("accuracy_grid", {})
            M = grid_to_matrix(grid, ctx_lengths, depths)
            overall = r.get("overall_accuracy")

            im = ax.imshow(M, vmin=0.0, vmax=1.0, aspect="auto",
                           cmap="RdYlGn", interpolation="nearest")
            # cell 中标注数值
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if not np.isnan(M[i, j]):
                        color = "white" if M[i, j] < 0.4 else "black"
                        ax.text(j, i, f"{M[i,j]:.2f}",
                                ha="center", va="center", fontsize=9, color=color)

            ax.set_xticks(range(len(ctx_lengths)))
            ax.set_xticklabels(ctx_lengths, fontsize=9)
            ax.set_yticks(range(len(depths)))
            ax.set_yticklabels([f"{int(d*100)}%" for d in depths], fontsize=9)

            title = f"{cfg_label}"
            if isinstance(overall, float):
                title += f"  (overall {overall:.2f})"
            ax.set_title(title, fontsize=11)

            if col_idx == 0:
                ax.set_ylabel(f"{ml}\n\nNeedle depth", fontsize=11)
            if row_idx == n_rows - 1:
                ax.set_xlabel("Context length", fontsize=11)

    # 共享 colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Accuracy")

    plt.tight_layout(rect=[0, 0, 0.91, 1])
    for ext in ("png", "pdf"):
        plt.savefig(f"{out_path}.{ext}")
        print(f"  [grid] {out_path}.{ext}")
    plt.close(fig)


def plot_diff_heatmap(all_results: dict, out_path: str, models: list,
                       depths: list, model_ctx_map: dict):
    """Adaptive 减 INT2 的 accuracy 差值热图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    setup_thesis_style(plt)

    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4),
                             squeeze=False)

    for col_idx, m in enumerate(models):
        ml = m
        ctx_lengths = model_ctx_map[ml]
        ax = axes[0, col_idx]
        r_int2 = all_results.get(ml, {}).get("awq_fused_int2_v2", {})
        r_adp  = all_results.get(ml, {}).get("awq_fused_adaptive_v2", {})
        M_int2 = grid_to_matrix(r_int2.get("accuracy_grid", {}), ctx_lengths, depths)
        M_adp  = grid_to_matrix(r_adp.get("accuracy_grid", {}),  ctx_lengths, depths)
        D = M_adp - M_int2

        im = ax.imshow(D, vmin=-0.5, vmax=0.5, aspect="auto",
                       cmap="RdBu_r", interpolation="nearest")
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                if not np.isnan(D[i, j]):
                    color = "white" if abs(D[i,j]) > 0.3 else "black"
                    ax.text(j, i, f"{D[i,j]:+.2f}",
                            ha="center", va="center", fontsize=9, color=color)

        ax.set_xticks(range(len(ctx_lengths)))
        ax.set_xticklabels(ctx_lengths, fontsize=9)
        ax.set_yticks(range(len(depths)))
        ax.set_yticklabels([f"{int(d*100)}%" for d in depths], fontsize=9)
        ax.set_title(ml, fontsize=12)
        if col_idx == 0:
            ax.set_ylabel("Needle depth", fontsize=11)
        ax.set_xlabel("Context length", fontsize=11)

    fig.suptitle("Adaptive − INT2 accuracy (red = Adaptive better)",
                 fontsize=13, y=1.02)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Δ accuracy")
    plt.tight_layout(rect=[0, 0, 0.91, 1])
    for ext in ("png", "pdf"):
        plt.savefig(f"{out_path}.{ext}")
        print(f"  [diff] {out_path}.{ext}")
    plt.close(fig)


def plot_per_model(all_results: dict, out_dir: str, models: list,
                    depths: list, model_ctx_map: dict):
    """每模型一张 3-panel 独立图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    setup_thesis_style(plt)

    for m in models:
        ml = m
        ctx_lengths = model_ctx_map[ml]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

        for col_idx, (cfg_key, cfg_label) in enumerate(CONFIG_ORDER):
            ax = axes[col_idx]
            r = all_results.get(ml, {}).get(cfg_key, {})
            grid = r.get("accuracy_grid", {})
            M = grid_to_matrix(grid, ctx_lengths, depths)
            overall = r.get("overall_accuracy")

            im = ax.imshow(M, vmin=0.0, vmax=1.0, aspect="auto",
                           cmap="RdYlGn", interpolation="nearest")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if not np.isnan(M[i, j]):
                        color = "white" if M[i, j] < 0.4 else "black"
                        ax.text(j, i, f"{M[i,j]:.2f}",
                                ha="center", va="center", fontsize=9, color=color)
            ax.set_xticks(range(len(ctx_lengths)))
            ax.set_xticklabels(ctx_lengths)
            ax.set_yticks(range(len(depths)))
            ax.set_yticklabels([f"{int(d*100)}%" for d in depths])
            title = f"{cfg_label}"
            if isinstance(overall, float):
                title += f"  (overall {overall:.2f})"
            ax.set_title(title)
            if col_idx == 0:
                ax.set_ylabel("Needle depth")
            ax.set_xlabel("Context length")

        fig.suptitle(f"NIAH accuracy: {ml}", fontsize=13, y=1.04)
        cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        fig.colorbar(im, cax=cbar_ax, label="Accuracy")
        plt.tight_layout(rect=[0, 0, 0.91, 1])

        slug = ml.lower().replace(" ", "-")
        out_path = f"{out_dir}/heatmap_per_model_{slug}"
        for ext in ("png", "pdf"):
            plt.savefig(f"{out_path}.{ext}")
            print(f"  [per-model] {out_path}.{ext}")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--niah_dir", required=True,
                        help="results/phase6a14_niah_*")
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.niah_dir, "heatmaps")
    os.makedirs(out_dir, exist_ok=True)

    with open(f"{args.niah_dir}/all_results.json") as f:
        all_results = json.load(f)

    models = list(all_results.keys())
    # 各模型的 ctx_lengths 不同，从结果中读出
    model_ctx_map = {}
    depths_set = set()
    for m in models:
        for cfg_key, _ in CONFIG_ORDER:
            r = all_results.get(m, {}).get(cfg_key, {})
            ctxs = r.get("ctx_lengths")
            ds = r.get("needle_depths")
            if ctxs and ds:
                model_ctx_map[m] = ctxs
                depths_set.update(ds)
                break
    depths = sorted(depths_set)

    print("Generating heatmaps ...")
    plot_heatmap_grid(all_results, f"{out_dir}/heatmap_grid_3models",
                       models, depths, model_ctx_map)
    plot_diff_heatmap(all_results, f"{out_dir}/heatmap_diff_adaptive_vs_int2",
                       models, depths, model_ctx_map)
    plot_per_model(all_results, out_dir, models, depths, model_ctx_map)
    print(f"\n✓ heatmaps: {out_dir}/")


if __name__ == "__main__":
    main()
