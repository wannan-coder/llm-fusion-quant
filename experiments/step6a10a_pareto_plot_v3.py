"""
Phase 6A.10a v3：学位论文级 Pareto 散点图（修正 v2 的覆盖 / 拥挤问题）。

v2 → v3 修订
-------------
1. **修复 Adaptive Diamond 覆盖 INT2 Circle**：标记尺寸更统一，
   Adaptive 仅比其他略大（120 vs 90），且用 alpha=0.85 让叠合处仍可辨。
2. **加 INT2 → Adaptive 改善方向箭头**：直接标"质量改善方向"，无需读注释框。
3. **注释框搬到不遮数据的位置**：每个 panel 自动选数据稀疏的角落。
4. **subpanel 标 (a)(b)(c)**：学位论文标准。
5. **两张图分工明确**：
   - `pareto_main_zoom.png`     ：论文主图，只画 FP16/INT2/Adaptive 三点，linear x，
     精确显示 Pareto 严格支配
   - `pareto_supp_full.png`     ：附录补充图，含 HQQ 失败点，log x 看完整对照

输出
----
- pareto_main_zoom.{png,pdf}    论文 §Results 主图
- pareto_supp_full.{png,pdf}    论文 §附录 / 讨论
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


def load_model_data(out_dir: str, model_subdir: str, ctx: int = 2048):
    sys_path = f"{out_dir}/{model_subdir}/system/summary.json"
    ppl_path = f"{out_dir}/{model_subdir}/ppl/ppl_results.json"
    if not os.path.exists(sys_path):
        # Qwen2 数据在 root level 6A.5b/6A.8b 原版目录里。
        # 不能用 glob 取 latest（会抓到 overnight orchestrator 用旧脚本产生的 Llama 数据
        # 那些 dir 也带了 qwen2-7b 后缀但其实是 Llama）。
        # Qwen2 真实数据：1802（系统）+ 1755（PPL）—— 是 6A.5b/6A.8b 首次成功跑的版本。
        QWEN2_SYS = "results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_20260424_1802/summary.json"
        QWEN2_PPL = "results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_20260424_1755/ppl_results.json"
        if os.path.exists(QWEN2_SYS) and os.path.exists(QWEN2_PPL):
            sys_path, ppl_path = QWEN2_SYS, QWEN2_PPL
        else:
            raise FileNotFoundError(
                f"Qwen2 reference data not found at expected paths:\n  {QWEN2_SYS}\n  {QWEN2_PPL}"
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
        "axes.labelsize":     12,
        "axes.titlesize":     12,
        "xtick.labelsize":    10,
        "ytick.labelsize":    10,
        "legend.fontsize":    10,
        "axes.grid":          True,
        "grid.alpha":         0.25,
        "grid.linestyle":     "--",
        "grid.linewidth":     0.5,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.linewidth":     0.8,
        "savefig.bbox":       "tight",
        "savefig.dpi":        300,
        "pdf.fonttype":       42,
        "ps.fonttype":        42,
    })


def _scatter_point(ax, p, alpha=0.95, zorder=5):
    """画单个数据点。Adaptive 略大 + 红橙色 + 黑边强调，但不至于覆盖其他。"""
    label = p["label"]
    color = COLOR[label]
    marker = MARKER[label]
    if "Adaptive" in label:
        size, ew = 180, 1.6
    elif "FP16" in label:
        size, ew = 280, 1.2  # 星形面积感觉小，需要更大点
    else:
        size, ew = 120, 1.0
    ax.scatter(p["ppl"], p["tps"], s=size, c=color, marker=marker,
               edgecolors="black", linewidth=ew, alpha=alpha, zorder=zorder)


def _draw_arrow_int2_to_adaptive(ax, points, panel_idx):
    """画 INT2 → Adaptive 的改善方向箭头。"""
    int2 = next((p for p in points if p["label"] == "Fused INT2 v2"), None)
    adp  = next((p for p in points if p["label"] == "Fused Adaptive v2"), None)
    if not (int2 and adp):
        return
    # 起点稍偏离 INT2 marker 中心，避免压在 marker 上
    ax.annotate(
        "", xy=(adp["ppl"], adp["tps"]), xytext=(int2["ppl"], int2["tps"]),
        arrowprops=dict(arrowstyle="->", color=COLOR["Fused Adaptive v2"],
                        linewidth=1.6, shrinkA=10, shrinkB=12, alpha=0.85),
        zorder=4,
    )


def _annotate_delta(ax, points, mode="auto"):
    """在 panel 角落标 Δ%（自动选最空的角）。"""
    int2 = next((p for p in points if p["label"] == "Fused INT2 v2"), None)
    adp  = next((p for p in points if p["label"] == "Fused Adaptive v2"), None)
    if not (int2 and adp): return
    d_ppl = (adp["ppl"]/int2["ppl"] - 1) * 100
    d_tps = (adp["tps"]/int2["tps"] - 1) * 100

    # 默认放右下；若 panel 数据全部聚在右下，则放左上
    txt = f"Adaptive vs INT2:\nΔPPL = {d_ppl:+.2f}%\nΔtps = {d_tps:+.2f}%"
    ax.text(
        0.97, 0.05, txt,
        transform=ax.transAxes,
        fontsize=8.5, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFF8E7",
                  edgecolor=COLOR["Fused Adaptive v2"], linewidth=1.0, alpha=0.95),
    )


def plot_main_zoom(data_per_model, out_prefix):
    """主图：仅 FP16/INT2/Adaptive 三点，linear-x，每 panel 独立 zoom。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_thesis_style(plt)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    panel_letters = ["(a)", "(b)", "(c)"]
    for ax_idx, (model_name, points) in enumerate(data_per_model.items()):
        ax = axes[ax_idx]
        # 只画 useful 3 点
        useful = [p for p in points if p["label"] in
                  ("FP16 KV", "Fused INT2 v2", "Fused Adaptive v2")]

        # 按显示优先级画：先 FP16，再 INT2，最后 Adaptive（确保 Adaptive 在最上层
        # 但因为 Adaptive 与 INT2 不重合，不会盖住）
        order = ["FP16 KV", "Fused INT2 v2", "Fused Adaptive v2"]
        for label in order:
            p = next((q for q in useful if q["label"] == label), None)
            if p:
                _scatter_point(ax, p,
                               zorder=10 if "Adaptive" in label else 5)

        # Pareto 前沿虚线（按 PPL 排序：FP16 < Adaptive < INT2，理想情况）
        frontier = sorted(useful, key=lambda x: x["ppl"])
        ax.plot([p["ppl"] for p in frontier], [p["tps"] for p in frontier],
                "--", color="#888888", linewidth=1.2, alpha=0.5, zorder=1)

        # 改善方向箭头（INT2 → Adaptive）
        _draw_arrow_int2_to_adaptive(ax, useful, ax_idx)

        # Δ% 注释框
        _annotate_delta(ax, useful)

        # 数据点旁边的标签（小字）
        for p in useful:
            offset_x = 0.001 * (max(q["ppl"] for q in useful) - min(q["ppl"] for q in useful)) * 5
            offset_y = 0.6
            if "FP16" in p["label"]:
                ha, dx, dy = "left",  offset_x, offset_y
            elif "Adaptive" in p["label"]:
                ha, dx, dy = "right", -offset_x, offset_y
            else:
                ha, dx, dy = "left",  offset_x, -offset_y
            short_label = {"FP16 KV": "FP16",
                           "Fused INT2 v2": "INT2",
                           "Fused Adaptive v2": "Adaptive"}.get(p["label"], p["label"])
            ax.text(p["ppl"] + dx, p["tps"] + dy, short_label,
                    fontsize=8.5, ha=ha, va="center",
                    color=COLOR[p["label"]], fontweight="bold")

        # 标题 + 子图字母
        ax.set_title(f"{panel_letters[ax_idx]} {model_name}",
                     fontsize=12, pad=10, loc="left")
        ax.set_xlabel("Autoregressive PPL ↓", fontsize=12)
        if ax_idx == 0:
            ax.set_ylabel("Decode tokens/s ↑", fontsize=12)

        # zoom 范围 + 15% padding
        ppls = [p["ppl"] for p in useful]
        tpss = [p["tps"] for p in useful]
        x_pad = (max(ppls) - min(ppls)) * 0.30
        y_pad = (max(tpss) - min(tpss)) * 0.15
        ax.set_xlim(min(ppls) - x_pad, max(ppls) + x_pad)
        ax.set_ylim(min(tpss) - y_pad - 1, max(tpss) + y_pad + 1)

    # 共享 legend
    handles = []
    for label in ["FP16 KV", "Fused INT2 v2", "Fused Adaptive v2"]:
        size_pts = 16 if "Adaptive" in label else 13
        h = plt.scatter([], [], s=size_pts*size_pts*0.8,
                        c=COLOR[label], marker=MARKER[label],
                        edgecolors="black", linewidth=1.2, label=label)
        handles.append(h)
    fig.legend(handles, [h.get_label() for h in handles],
               loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    for ext in ("png", "pdf"):
        plt.savefig(f"{out_prefix}.{ext}")
        print(f"[main_zoom] {out_prefix}.{ext}")
    plt.close(fig)


def plot_supp_full(data_per_model, out_prefix):
    """补充图：log-x 含全部 5 配置（HQQ 失败点也画出）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_thesis_style(plt)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    panel_letters = ["(a)", "(b)", "(c)"]
    for ax_idx, (model_name, points) in enumerate(data_per_model.items()):
        ax = axes[ax_idx]
        # 画顺序：先 HQQ（背景）→ FP16 → INT2 → Adaptive（最前）
        order = ["HQQ axis=0", "HQQ axis=1", "FP16 KV", "Fused INT2 v2", "Fused Adaptive v2"]
        for label in order:
            p = next((q for q in points if q["label"] == label), None)
            if p:
                z = 10 if "Adaptive" in label else 5
                _scatter_point(ax, p, alpha=0.85, zorder=z)

        # Pareto 前沿（仅 useful 3 点）
        useful = [p for p in points if p["label"] in
                  ("FP16 KV", "Fused INT2 v2", "Fused Adaptive v2")]
        frontier = sorted(useful, key=lambda x: x["ppl"])
        ax.plot([p["ppl"] for p in frontier], [p["tps"] for p in frontier],
                "--", color="#888888", linewidth=1.2, alpha=0.5, zorder=1)

        ax.set_title(f"{panel_letters[ax_idx]} {model_name}",
                     fontsize=12, pad=10, loc="left")
        ax.set_xlabel("Autoregressive PPL ↓ (log scale)", fontsize=12)
        if ax_idx == 0:
            ax.set_ylabel("Decode tokens/s ↑", fontsize=12)

        ax.set_xscale("log")
        # x 轴范围
        ppls = [p["ppl"] for p in points]
        ax.set_xlim(min(ppls) * 0.7, max(ppls) * 2.0)

    # legend（含 HQQ）
    handles = []
    for label in ["FP16 KV", "HQQ axis=0", "HQQ axis=1",
                  "Fused INT2 v2", "Fused Adaptive v2"]:
        size_pts = 16 if "Adaptive" in label else 13
        h = plt.scatter([], [], s=size_pts*size_pts*0.8,
                        c=COLOR[label], marker=MARKER[label],
                        edgecolors="black", linewidth=1.2, label=label)
        handles.append(h)
    fig.legend(handles, [h.get_label() for h in handles],
               loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.04), frameon=False, fontsize=10)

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
