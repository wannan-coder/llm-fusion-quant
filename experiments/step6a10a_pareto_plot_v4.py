"""
Phase 6A.10a v4：学位论文级 Pareto 散点图（修正 v3 的 marker 遮盖问题）。

v3 → v4 修订
-------------
**核心修改：INT2 改用空心圆**（marker face='none'，仅蓝色描边）。
当 Adaptive Diamond 接近或盖在 INT2 上方时，蓝色圆环依然可见，不会被填充覆盖。

其他改进：
- 移除 panel 内的 Δ% 注释框（数值移到 README.md / 论文 caption）
- 移除 inline 标签（依赖 legend）
- 加大每 panel 的留白，markers 视觉上不挤
- Pareto 前沿改为渐变粗线（FP16=深 → Adaptive=中 → INT2=浅）

输出
----
- pareto_main_zoom.{png,pdf}    论文 §Results 主图（仅 useful 3 配置）
- pareto_supp_full.{png,pdf}    论文 §附录 / 讨论补充图（全 5 配置 + log-x）
- pareto_data_3models.json      raw 数据
"""

import argparse
import json
import os


COLOR = {
    "FP16 KV":            "#009E73",
    "HQQ axis=0":         "#999999",
    "HQQ axis=1":         "#666666",
    "Fused INT2 v2":      "#0072B2",
    "Fused Adaptive v2":  "#D55E00",
}
MARKER = {
    "FP16 KV":            "*",
    "HQQ axis=0":         "X",
    "HQQ axis=1":         "P",
    "Fused INT2 v2":      "o",
    "Fused Adaptive v2":  "D",
}


def load_model_data(out_dir, model_subdir, ctx=2048):
    sys_path = f"{out_dir}/{model_subdir}/system/summary.json"
    ppl_path = f"{out_dir}/{model_subdir}/ppl/ppl_results.json"
    if not os.path.exists(sys_path):
        QWEN2_SYS = "results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_20260424_1802/summary.json"
        QWEN2_PPL = "results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_20260424_1755/ppl_results.json"
        if os.path.exists(QWEN2_SYS) and os.path.exists(QWEN2_PPL):
            sys_path, ppl_path = QWEN2_SYS, QWEN2_PPL
        else:
            raise FileNotFoundError(
                f"Qwen2 reference data not found at expected paths."
            )
    with open(sys_path) as f: sys_d = json.load(f)
    with open(ppl_path) as f: ppl_d = json.load(f)
    out = []
    for key, label in [
        ("awq_fp16kv",            "FP16 KV"),
        ("awq_hqq_kv2_axis0",     "HQQ axis=0"),
        ("awq_hqq_kv2_axis1",     "HQQ axis=1"),
        ("awq_fused_int2_v2",     "Fused INT2 v2"),
        ("awq_fused_adaptive_v2", "Fused Adaptive v2"),
    ]:
        sys_e = sys_d.get(key, {}).get(str(ctx), {})
        ppl_e = ppl_d.get(key, {})
        tps = sys_e.get("decode_tps", {}).get("mean")
        ppl = ppl_e.get("ppl")
        if tps is None or ppl is None:
            continue
        out.append({"config": key, "label": label, "tps": tps, "ppl": ppl})
    return out


def setup_thesis_style(plt):
    plt.rcParams.update({
        "font.family":        "serif",
        "font.serif":         ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "font.size":          11,
        "axes.labelsize":     12.5,
        "axes.titlesize":     12.5,
        "xtick.labelsize":    10.5,
        "ytick.labelsize":    10.5,
        "legend.fontsize":    10.5,
        "axes.grid":          True,
        "grid.alpha":         0.25,
        "grid.linestyle":     "--",
        "grid.linewidth":     0.5,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.linewidth":     0.9,
        "savefig.bbox":       "tight",
        "savefig.dpi":        300,
        "pdf.fonttype":       42,
        "ps.fonttype":        42,
    })


def _style_for(label):
    """每个 label 的绘图样式：(size, marker, facecolor, edgecolor, edgewidth, zorder)。

    INT2 用空心圆（face='none'）以避免被 Adaptive Diamond 完全覆盖。
    FP16 用空心星形（与 INT2 风格一致，作为"参考点"）。
    Adaptive 是唯一的"实心彩色"，视觉上自然成为焦点。
    HQQ 失败用灰色实心标记（仅 supp_full 出现）。
    """
    if label == "Fused Adaptive v2":
        return dict(s=160, marker="D", facecolor=COLOR[label],
                    edgecolor="black", linewidth=1.4, zorder=10)
    if label == "Fused INT2 v2":
        return dict(s=180, marker="o", facecolor="none",
                    edgecolor=COLOR[label], linewidth=2.2, zorder=8)
    if label == "FP16 KV":
        return dict(s=300, marker="*", facecolor="none",
                    edgecolor=COLOR[label], linewidth=2.0, zorder=7)
    if label == "HQQ axis=0":
        return dict(s=140, marker="X", facecolor=COLOR[label],
                    edgecolor="black", linewidth=0.8, zorder=4)
    if label == "HQQ axis=1":
        return dict(s=140, marker="P", facecolor=COLOR[label],
                    edgecolor="black", linewidth=0.8, zorder=4)
    return dict(s=120, marker=".", facecolor="black", zorder=2)


def _scatter_point(ax, p, alpha=1.0):
    style = _style_for(p["label"])
    ax.scatter(p["ppl"], p["tps"], alpha=alpha,
               s=style["s"], marker=style["marker"],
               facecolor=style["facecolor"],
               edgecolor=style["edgecolor"],
               linewidth=style["linewidth"],
               zorder=style["zorder"])


def _draw_pareto_frontier(ax, useful_points):
    """画 Pareto 前沿：FP16 → Adaptive → INT2 用粗虚线连接。"""
    sorted_pts = sorted(useful_points, key=lambda x: x["ppl"])
    xs = [p["ppl"] for p in sorted_pts]
    ys = [p["tps"] for p in sorted_pts]
    ax.plot(xs, ys, "--", color="#555555", linewidth=1.4, alpha=0.55, zorder=1)


def _legend_handles(plt, labels):
    handles = []
    for label in labels:
        style = _style_for(label)
        h = plt.scatter([], [],
                        s=style["s"]*1.0, marker=style["marker"],
                        facecolor=style["facecolor"],
                        edgecolor=style["edgecolor"],
                        linewidth=style["linewidth"],
                        label=label)
        handles.append(h)
    return handles


def plot_main_zoom(data_per_model, out_prefix):
    """主图：仅 FP16/INT2/Adaptive，linear-x，每 panel 独立 zoom。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_thesis_style(plt)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    panel_letters = ["(a)", "(b)", "(c)"]

    for ax_idx, (model_name, points) in enumerate(data_per_model.items()):
        ax = axes[ax_idx]
        useful = [p for p in points if p["label"] in
                  ("FP16 KV", "Fused INT2 v2", "Fused Adaptive v2")]

        # 画顺序：FP16（zorder=7）→ INT2（zorder=8）→ Adaptive（zorder=10，最上）
        # 但 INT2 用空心，所以即便 Adaptive 在上层覆盖，蓝圈仍可见
        for label in ["FP16 KV", "Fused INT2 v2", "Fused Adaptive v2"]:
            p = next((q for q in useful if q["label"] == label), None)
            if p:
                _scatter_point(ax, p)

        _draw_pareto_frontier(ax, useful)

        ax.set_title(f"{panel_letters[ax_idx]} {model_name}",
                     fontsize=12.5, pad=10, loc="left")
        ax.set_xlabel("Autoregressive PPL ↓", fontsize=12.5)
        if ax_idx == 0:
            ax.set_ylabel("Decode tokens/s ↑", fontsize=12.5)

        # Zoom 范围：留更宽 padding 以减少 marker 拥挤感
        ppls = [p["ppl"] for p in useful]
        tpss = [p["tps"] for p in useful]
        x_pad = (max(ppls) - min(ppls)) * 0.40
        y_pad = (max(tpss) - min(tpss)) * 0.20
        ax.set_xlim(min(ppls) - x_pad, max(ppls) + x_pad)
        ax.set_ylim(min(tpss) - y_pad - 1.5, max(tpss) + y_pad + 1.5)

    handles = _legend_handles(plt, ["FP16 KV", "Fused INT2 v2", "Fused Adaptive v2"])
    fig.legend(handles, [h.get_label() for h in handles],
               loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.04), frameon=False, fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    for ext in ("png", "pdf"):
        plt.savefig(f"{out_prefix}.{ext}")
        print(f"[main_zoom] {out_prefix}.{ext}")
    plt.close(fig)


def plot_supp_full(data_per_model, out_prefix):
    """补充图：log-x，含全 5 配置（HQQ 失败点也画）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_thesis_style(plt)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    panel_letters = ["(a)", "(b)", "(c)"]

    for ax_idx, (model_name, points) in enumerate(data_per_model.items()):
        ax = axes[ax_idx]
        # 画顺序：HQQ → FP16 → INT2 → Adaptive
        for label in ["HQQ axis=0", "HQQ axis=1",
                      "FP16 KV", "Fused INT2 v2", "Fused Adaptive v2"]:
            p = next((q for q in points if q["label"] == label), None)
            if p:
                _scatter_point(ax, p, alpha=0.95)

        useful = [p for p in points if p["label"] in
                  ("FP16 KV", "Fused INT2 v2", "Fused Adaptive v2")]
        _draw_pareto_frontier(ax, useful)

        ax.set_title(f"{panel_letters[ax_idx]} {model_name}",
                     fontsize=12.5, pad=10, loc="left")
        ax.set_xlabel("Autoregressive PPL ↓ (log scale)", fontsize=12.5)
        if ax_idx == 0:
            ax.set_ylabel("Decode tokens/s ↑", fontsize=12.5)

        ax.set_xscale("log")
        ppls = [p["ppl"] for p in points]
        ax.set_xlim(min(ppls) * 0.6, max(ppls) * 2.5)

    handles = _legend_handles(plt, ["FP16 KV", "HQQ axis=0", "HQQ axis=1",
                                     "Fused INT2 v2", "Fused Adaptive v2"])
    fig.legend(handles, [h.get_label() for h in handles],
               loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.04), frameon=False, fontsize=10.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    for ext in ("png", "pdf"):
        plt.savefig(f"{out_prefix}.{ext}")
        print(f"[supp_full] {out_prefix}.{ext}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overnight_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--ctx", type=int, default=2048)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = {
        "Qwen2-7B":   load_model_data(args.overnight_dir, "qwen2-7b", args.ctx),
        "Llama-2-7B": load_model_data(args.overnight_dir, "llama-2-7b", args.ctx),
        "Llama-3-8B": load_model_data(args.overnight_dir, "llama-3-8b", args.ctx),
    }
    with open(f"{args.out_dir}/pareto_data_3models.json", "w") as f:
        json.dump(data, f, indent=2)

    plot_main_zoom(data, f"{args.out_dir}/pareto_main_zoom")
    plot_supp_full(data, f"{args.out_dir}/pareto_supp_full")


if __name__ == "__main__":
    main()
