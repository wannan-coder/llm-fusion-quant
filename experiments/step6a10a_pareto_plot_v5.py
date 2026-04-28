"""
Phase 6A.10a v5：跨 ctx × bs 多配置 Pareto 散点图集合。

v4 → v5
--------
v4 仅支持单个 (ctx, bs) 配置（默认 ctx=2048, bs=1）。
v5 扩展为：
  - 多 (ctx, bs) 组合，bs=1 数据从 overnight orchestrator 取，bs>1 数据从
    `phase6a11_p0_p1_*/bs_scan/<model>_bs<N>` 取
  - 每个 (ctx, bs) 组合生成 3-panel 主图 + 3-panel supp 补充图

PPL 数据
--------
PPL 与 batch 无关（per-token NLL 不依赖 batch），且我们的自回归 PPL 协议固定为
prefix=1024 + eval=128，没有 ctx=8192 的 PPL 数据。所以：
  - 所有 panel 的 x 轴 PPL 都用 prefix=1024 时的 PPL 数值
  - 长 ctx 系统数据（tps、mem）作 y 轴
  - 论文 caption 中说明这一点

输出
----
results/phase6a11_p0_p1_<ts>/pareto/
  pareto_main_ctx2048_bs1.{png,pdf}    主图：ctx=2048, bs=1（论文 §Results 主图）
  pareto_main_ctx2048_bs4.{png,pdf}    bs=4 系统下的 Pareto
  pareto_main_ctx8192_bs1.{png,pdf}    长 ctx 系统下的 Pareto
  pareto_main_ctx8192_bs4.{png,pdf}    长 ctx + 大 batch 系统下的 Pareto
  pareto_supp_full_*.{png,pdf}         同上，但加入 HQQ 失败点 + log-x
  pareto_data_all.json                 全部 raw 数据
"""

import argparse
import glob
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

# Qwen2 reference data 路径（来自 6A.5b/6A.8b 首次成功跑）
QWEN2_BS1_SYS = "results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_20260424_1802/summary.json"
QWEN2_BS1_PPL = "results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_20260424_1755/ppl_results.json"

CONFIGS = [
    ("awq_fp16kv",            "FP16 KV"),
    ("awq_hqq_kv2_axis0",     "HQQ axis=0"),
    ("awq_hqq_kv2_axis1",     "HQQ axis=1"),
    ("awq_fused_int2_v2",     "Fused INT2 v2"),
    ("awq_fused_adaptive_v2", "Fused Adaptive v2"),
]


def load_sys_summary(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_ppl(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def get_data_for_model(model_label, ctx, bs, overnight_dir, bs_scan_dir):
    """
    返回 [(label, tps, ppl), ...] 5 配置的元组。
    bs=1 ctx=2048/8192 用 overnight orchestrator 数据（已有 4 个 ctx）
    bs>1 用 bs_scan_dir/<model>_bs<N>/summary.json
    PPL 永远用 bs=1 prefix=1024 的数据
    """
    # tps 来源
    if bs == 1:
        if model_label == "Qwen2-7B":
            sys_path = QWEN2_BS1_SYS
        else:
            sys_path = f"{overnight_dir}/{model_label.lower()}/system/summary.json"
    else:
        slug = model_label.lower()
        sys_path = f"{bs_scan_dir}/{slug}_bs{bs}/summary.json"

    sys_d = load_sys_summary(sys_path)
    if sys_d is None:
        print(f"  [WARN] missing tps data: {sys_path}")
        return None

    # PPL 来源（只看 bs=1 数据，因为 PPL 与 batch 无关）
    if model_label == "Qwen2-7B":
        ppl_path = QWEN2_BS1_PPL
    else:
        ppl_path = f"{overnight_dir}/{model_label.lower()}/ppl/ppl_results.json"
    ppl_d = load_ppl(ppl_path)
    if ppl_d is None:
        print(f"  [WARN] missing PPL data: {ppl_path}")
        return None

    out = []
    for key, label in CONFIGS:
        tps = sys_d.get(key, {}).get(str(ctx), {}).get("decode_tps", {}).get("mean")
        ppl = ppl_d.get(key, {}).get("ppl")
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


def _scatter_point(ax, p):
    style = _style_for(p["label"])
    ax.scatter(p["ppl"], p["tps"],
               s=style["s"], marker=style["marker"],
               facecolor=style["facecolor"],
               edgecolor=style["edgecolor"],
               linewidth=style["linewidth"],
               zorder=style["zorder"])


def _frontier(ax, useful):
    sorted_pts = sorted(useful, key=lambda x: x["ppl"])
    ax.plot([p["ppl"] for p in sorted_pts],
            [p["tps"] for p in sorted_pts],
            "--", color="#555555", linewidth=1.4, alpha=0.55, zorder=1)


def _legend_handles(plt, labels):
    handles = []
    for label in labels:
        s = _style_for(label)
        h = plt.scatter([], [], s=s["s"], marker=s["marker"],
                        facecolor=s["facecolor"], edgecolor=s["edgecolor"],
                        linewidth=s["linewidth"], label=label)
        handles.append(h)
    return handles


def plot_3panel(data_per_model, out_prefix, mode, ctx, bs):
    """3-panel 图：每模型一个 panel，给定 (ctx, bs)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_thesis_style(plt)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    panel_letters = ["(a)", "(b)", "(c)"]

    fig.suptitle(f"Pareto: ctx={ctx}, bs={bs}",
                 fontsize=13, fontweight="bold", y=1.05)

    for ax_idx, (model_name, points) in enumerate(data_per_model.items()):
        ax = axes[ax_idx]

        if not points:
            ax.text(0.5, 0.5, "(数据缺失)", transform=ax.transAxes,
                    ha="center", va="center", fontsize=12, color="gray")
            ax.set_title(f"{panel_letters[ax_idx]} {model_name}",
                         fontsize=12.5, pad=10, loc="left")
            continue

        if mode == "zoom":
            useful = [p for p in points if p["label"] in
                      ("FP16 KV", "Fused INT2 v2", "Fused Adaptive v2")]
            for label in ["FP16 KV", "Fused INT2 v2", "Fused Adaptive v2"]:
                p = next((q for q in useful if q["label"] == label), None)
                if p:
                    _scatter_point(ax, p)
            _frontier(ax, useful)
            ppls = [p["ppl"] for p in useful]
            tpss = [p["tps"] for p in useful]
            x_pad = (max(ppls) - min(ppls)) * 0.40 if max(ppls) != min(ppls) else 0.1
            y_pad = (max(tpss) - min(tpss)) * 0.20 if max(tpss) != min(tpss) else 1.0
            ax.set_xlim(min(ppls) - x_pad, max(ppls) + x_pad)
            ax.set_ylim(min(tpss) - y_pad - 1.5, max(tpss) + y_pad + 1.5)
        else:  # full
            for label in ["HQQ axis=0", "HQQ axis=1",
                          "FP16 KV", "Fused INT2 v2", "Fused Adaptive v2"]:
                p = next((q for q in points if q["label"] == label), None)
                if p:
                    _scatter_point(ax, p)
            useful = [p for p in points if p["label"] in
                      ("FP16 KV", "Fused INT2 v2", "Fused Adaptive v2")]
            _frontier(ax, useful)
            ax.set_xscale("log")
            ppls = [p["ppl"] for p in points]
            ax.set_xlim(min(ppls) * 0.6, max(ppls) * 2.5)

        ax.set_title(f"{panel_letters[ax_idx]} {model_name}",
                     fontsize=12.5, pad=10, loc="left")
        ax.set_xlabel(
            "Autoregressive PPL ↓" + (" (log scale)" if mode == "full" else ""),
            fontsize=12.5,
        )
        if ax_idx == 0:
            ax.set_ylabel("Decode tokens/s ↑", fontsize=12.5)

    legend_labels = (["FP16 KV", "Fused INT2 v2", "Fused Adaptive v2"]
                     if mode == "zoom"
                     else ["FP16 KV", "HQQ axis=0", "HQQ axis=1",
                           "Fused INT2 v2", "Fused Adaptive v2"])
    handles = _legend_handles(plt, legend_labels)
    fig.legend(handles, [h.get_label() for h in handles],
               loc="upper center", ncol=len(legend_labels),
               bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=10.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    for ext in ("png", "pdf"):
        plt.savefig(f"{out_prefix}.{ext}")
        print(f"  [{mode}] {out_prefix}.{ext}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overnight_dir", required=True,
                        help="results/phase6a10_planv2_overnight_*")
    parser.add_argument("--bs_scan_dir", required=True,
                        help="results/phase6a11_p0_p1_*/bs_scan")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    models = ["Qwen2-7B", "Llama-2-7B", "Llama-3-8B"]

    all_data = {}
    for ctx in (2048, 8192):
        for bs in (1, 4):
            key = f"ctx{ctx}_bs{bs}"
            print(f"\n=== Loading {key} ===")
            data = {}
            for m in models:
                pts = get_data_for_model(m, ctx, bs, args.overnight_dir,
                                          args.bs_scan_dir)
                data[m] = pts or []
            all_data[key] = data

            # 出图：zoom + full
            plot_3panel(data,
                        f"{args.out_dir}/pareto_main_{key}",
                        mode="zoom", ctx=ctx, bs=bs)
            plot_3panel(data,
                        f"{args.out_dir}/pareto_supp_full_{key}",
                        mode="full", ctx=ctx, bs=bs)

    with open(f"{args.out_dir}/pareto_data_all.json", "w") as f:
        json.dump(all_data, f, indent=2)
    print(f"\n✓ data: {args.out_dir}/pareto_data_all.json")


if __name__ == "__main__":
    main()
