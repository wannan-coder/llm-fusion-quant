"""
Phase 6A.10a v2：学位论文级 Pareto 散点图（3 模型 × ctx=2048 × bs=1）。

修订动机
--------
v1 单图把 PPL 截断到 100，HQQ 失败点被压缩成"(broken)"标注，丢失定量信息。
v2 改为 3-panel（每模型一个）+ log scale x 轴，让 5.3 和 50000 同框可读，
所有 5 配置的真实数值都能展示，无遮盖。

输出
----
两张图：
- pareto_3models_full.png/pdf  ：log-x 全量图（含 HQQ 失败点，证明对照完整性）
- pareto_3models_zoom.png/pdf  ：linear-x zoom 图（FP16/INT2/Adaptive 三点 Pareto 严格支配的清晰证据）

学位论文级排版
--------------
- DejaVu Serif（系统通用 serif）
- 13pt axis label / 10pt tick / 9pt legend
- 300 DPI 输出 + PDF 矢量
- 子图共享 y 轴标签（论文版面节省）
- 配色 colorblind-safe（Wong 7-color 子集）
- Pareto 前沿用虚线连接 FP16 → Adaptive → INT2
"""

import argparse
import json
import os
import sys


# 学位论文配色（Wong 2011 colorblind-safe）
COLOR = {
    "FP16 KV":            "#009E73",  # 绿
    "HQQ axis=0":         "#999999",  # 灰
    "HQQ axis=1":         "#666666",  # 深灰
    "Fused INT2 v2":      "#0072B2",  # 蓝
    "Fused Adaptive v2":  "#D55E00",  # 红橙（核心，强调）
}
MARKER = {
    "FP16 KV":            "*",
    "HQQ axis=0":         "X",
    "HQQ axis=1":         "P",
    "Fused INT2 v2":      "o",
    "Fused Adaptive v2":  "D",
}
SIZE_DEFAULT = 110
SIZE_HIGHLIGHT = 200   # Adaptive 用更大


def load_model_data(out_dir: str, model_subdir: str, ctx: int = 2048):
    """从 system + ppl 两个 JSON 抽 5 配置的 (tps, ppl, peak_mb)。"""
    sys_path = f"{out_dir}/{model_subdir}/system/summary.json"
    ppl_path = f"{out_dir}/{model_subdir}/ppl/ppl_results.json"
    if not os.path.exists(sys_path):
        # Qwen2 用根目录的 6A.5b/6A.8b 数据
        import glob
        sys_path = sorted(glob.glob(f"results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_*/summary.json"))[-1]
        ppl_path = sorted(glob.glob(f"results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_*/ppl_results.json"))[-1]
    with open(sys_path) as f:
        sys_d = json.load(f)
    with open(ppl_path) as f:
        ppl_d = json.load(f)
    out = []
    cfg_labels = [
        ("awq_fp16kv",            "FP16 KV"),
        ("awq_hqq_kv2_axis0",     "HQQ axis=0"),
        ("awq_hqq_kv2_axis1",     "HQQ axis=1"),
        ("awq_fused_int2_v2",     "Fused INT2 v2"),
        ("awq_fused_adaptive_v2", "Fused Adaptive v2"),
    ]
    for key, label in cfg_labels:
        sys_e = sys_d.get(key, {}).get(str(ctx), {})
        ppl_e = ppl_d.get(key, {})
        tps = sys_e.get("decode_tps", {}).get("mean")
        ppl = ppl_e.get("ppl")
        if tps is None or ppl is None:
            continue
        out.append({
            "config": key, "label": label,
            "tps": tps, "ppl": ppl,
        })
    return out


def setup_thesis_style(plt):
    """学位论文级排版：serif 字体 + 大字号。"""
    plt.rcParams.update({
        "font.family":      "serif",
        "font.serif":       ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "font.size":        11,
        "axes.labelsize":   13,
        "axes.titlesize":   12,
        "xtick.labelsize":  10,
        "ytick.labelsize":  10,
        "legend.fontsize":  9,
        "axes.grid":        True,
        "grid.alpha":       0.3,
        "grid.linestyle":   "--",
        "grid.linewidth":   0.5,
        "axes.spines.top":  False,
        "axes.spines.right": False,
        "axes.linewidth":   0.8,
        "lines.markersize": 9,
        "savefig.bbox":     "tight",
        "savefig.dpi":      300,
        "pdf.fonttype":     42,   # 嵌入字体（论文打印用）
        "ps.fonttype":      42,
    })


def plot_3panel(data_per_model: dict, out_prefix: str, mode: str = "log",
                 figsize=(13, 4.2)):
    """
    画 3-panel 图。

    mode = "log"  : log-x，含 HQQ 失败点
    mode = "zoom" : linear-x，仅 FP16/INT2/Adaptive（裁掉 HQQ 失败点）
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_thesis_style(plt)

    fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=False)

    for ax_idx, (model_name, points) in enumerate(data_per_model.items()):
        ax = axes[ax_idx]

        for p in points:
            label = p["label"]
            if mode == "zoom" and "HQQ" in label and p["ppl"] > 50:
                continue
            color = COLOR.get(label, "black")
            marker = MARKER.get(label, ".")
            size = SIZE_HIGHLIGHT if "Adaptive" in label else SIZE_DEFAULT
            edgewidth = 1.5 if "Adaptive" in label else 1.0
            ax.scatter(
                p["ppl"], p["tps"],
                s=size, c=color, marker=marker,
                edgecolors="black", linewidth=edgewidth,
                zorder=10 if "Adaptive" in label else 5,
            )

        # Pareto frontier dashed line：FP16 → Adaptive → INT2
        # （PPL 升序：FP16 < Adaptive < INT2）
        frontier = sorted([p for p in points if p["label"] in
                           ("FP16 KV", "Fused INT2 v2", "Fused Adaptive v2")],
                          key=lambda x: x["ppl"])
        if len(frontier) >= 2:
            xs = [p["ppl"] for p in frontier]
            ys = [p["tps"] for p in frontier]
            ax.plot(xs, ys, "--", color="#888888", linewidth=1.2, alpha=0.6, zorder=1)

        # 标 Δ%（Adaptive vs INT2）
        adp = next((p for p in points if p["label"] == "Fused Adaptive v2"), None)
        f2  = next((p for p in points if p["label"] == "Fused INT2 v2"), None)
        if adp and f2:
            d_ppl = (adp["ppl"]/f2["ppl"] - 1) * 100
            d_tps = (adp["tps"]/f2["tps"] - 1) * 100
            ax.annotate(
                f"Adaptive vs INT2:\nPPL {d_ppl:+.1f}% | tps {d_tps:+.1f}%",
                xy=(adp["ppl"], adp["tps"]),
                xytext=(0.55, 0.05) if mode == "log" else (0.55, 0.05),
                textcoords="axes fraction",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                          edgecolor=COLOR["Fused Adaptive v2"], linewidth=1.0),
            )

        ax.set_title(model_name, fontsize=12, pad=10)
        ax.set_xlabel("Autoregressive PPL ↓", fontsize=12)
        if ax_idx == 0:
            ax.set_ylabel("Decode tokens/s ↑", fontsize=12)

        if mode == "log":
            ax.set_xscale("log")
            # x 轴范围：从最小 PPL 到 100000
            xmin = min(p["ppl"] for p in points) * 0.85
            xmax = max(p["ppl"] for p in points) * 1.5
            ax.set_xlim(xmin, xmax)
        else:
            # zoom 模式：仅 useful points 范围 + 5% padding
            useful = [p for p in points if "HQQ" not in p["label"] or p["ppl"] < 50]
            if useful:
                xmin = min(p["ppl"] for p in useful)
                xmax = max(p["ppl"] for p in useful)
                pad = (xmax - xmin) * 0.15
                ax.set_xlim(xmin - pad, xmax + pad)

    # 共享 legend
    handles, labels = [], []
    for label, color in COLOR.items():
        if mode == "zoom" and "HQQ" in label and any(
            p["ppl"] > 50 for points in data_per_model.values() for p in points if p["label"] == label
        ):
            continue
        marker = MARKER[label]
        size_pts = 12 if "Adaptive" in label else 9
        h = plt.scatter([], [], s=size_pts*size_pts*1.5,
                        c=color, marker=marker,
                        edgecolors="black", linewidth=1.0, label=label)
        handles.append(h)
        labels.append(label)
    fig.legend(handles, labels, loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.04), frameon=False, fontsize=10)

    # 紧凑布局
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    for ext in ("png", "pdf"):
        path = f"{out_prefix}.{ext}"
        plt.savefig(path)
        print(f"[Pareto v2] {mode}-mode: {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overnight_dir", required=True,
                        help="Overnight 目录，e.g. results/phase6a10_planv2_overnight_20260424_1844")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--ctx", type=int, default=2048)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    data = {
        "Qwen2-7B":   load_model_data(args.overnight_dir, "qwen2-7b", args.ctx),
        "Llama-2-7B": load_model_data(args.overnight_dir, "llama-2-7b", args.ctx),
        "Llama-3-8B": load_model_data(args.overnight_dir, "llama-3-8b", args.ctx),
    }

    # dump 数据（debug + 论文 supp）
    with open(f"{args.out_dir}/pareto_data_3models.json", "w") as f:
        json.dump(data, f, indent=2)
    print(f"[Pareto v2] data: {args.out_dir}/pareto_data_3models.json")

    # log-x 全量图（含 HQQ 失败点）
    plot_3panel(data, f"{args.out_dir}/pareto_3models_full",
                mode="log", figsize=(13.5, 4.5))

    # linear-x zoom 图（仅 useful points）
    plot_3panel(data, f"{args.out_dir}/pareto_3models_zoom",
                mode="zoom", figsize=(13.5, 4.5))


if __name__ == "__main__":
    main()
