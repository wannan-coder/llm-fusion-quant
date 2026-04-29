"""
Phase 6A.18 / Pareto plot v6：在 v5 基础上加入 Fused INT4 v2 点。

v5 → v6
--------
v5 主图只画 3 个 useful 配置：FP16 KV / Fused INT2 v2 / Fused Adaptive v2。
v6 加入 **Fused INT4 v2** 作为第 4 个 useful 配置，让 (PPL, tps) 平面同时呈现：

    FP16 KV (上界)  ≈  Fused INT4 v2  →  Fused Adaptive v2  →  Fused INT2 v2
                          (KV 几乎无损)      (中间档，Pareto 上)    (memory 最省)

→ 直接可视化论文叙事："在 2-3 bit memory regime 内，sensitivity-aware allocation
  严格优于 uniform INT2；INT4 几乎无损但占 60% 多 KV 内存。"

数据来源（与 v5 不同，v6 改用 6A.17 统一系统 grid）
----------------------------------------------------
| 维度 | v5 来源 | **v6 来源** |
|---|---|---|
| 系统 tps（5 cfg × 3 model × 2 bs × 3 ctx） | 6A.5b（Qwen2 bs=1）+ 6A.10（Llama bs=1）+ 6A.11（bs=4）拼装 | **6A.17 全部统一** |
| (8192, 4) Llama-2 OOM 修正 | v5 时未修正 | **6A.17b cold-start subprocess 修正版** |
| INT4 系统数据 | 不存在 | 6A.17 + 6A.17b（含 Llama-2 bs=4 ctx=8192 cell）|
| INT4 PPL | 不存在 | 6A.16 uniform INT4 baseline |
| 其他 4 配置 PPL | 6A.8b（Qwen2）+ 6A.10（Llama） | 同 |

PPL 与 batch 无关（与 v5 一致）：所有 panel 的 x 轴 PPL 都用 prefix=1024, eval=128
的自回归 PPL 数值，论文 caption 必须明确这点。

输出
----
results/phase6a18_pareto_v6_with_int4_<TS>/
  pareto_main_ctx<C>_bs<B>.{png,pdf} × 4    # zoom 主图（4 useful + frontier）
  pareto_supp_full_ctx<C>_bs<B>.{png,pdf} × 4 # log-x 全图（含 HQQ 失败点）
  pareto_data_all.json                       # 全部 raw 数据
  RESULTS_OVERVIEW.md                        # 结果说明（手写）
  figures/README.md                          # 图说明（手写）
"""

import argparse
import json
import os
from datetime import datetime


# ---------------------------------------------------------------------------
# 配置：v6 比 v5 多了 Fused INT4 v2，颜色按 6A.17 figures README 的约定
# ---------------------------------------------------------------------------
COLOR = {
    "FP16 KV":            "#777777",   # 灰色 *（参照上界）
    "HQQ axis=0":         "#B22222",   # 红（supp 才出现，failure 案例）
    "HQQ axis=1":         "#8B0000",   # 暗红（supp 才出现）
    "Fused INT4 v2":      "#0072B2",   # 蓝色方块（KV 几乎无损）—— v6 新增
    "Fused Adaptive v2":  "#009E73",   # 绿色钻石（ours，强调）
    "Fused INT2 v2":      "#D55E00",   # 橙色圆（memory 最省）
}

CONFIGS_USEFUL = ["FP16 KV", "Fused INT4 v2", "Fused Adaptive v2", "Fused INT2 v2"]
CONFIGS_HQQ_SUPP = ["HQQ axis=0", "HQQ axis=1"]

# system data (6A.17) 中各配置的 key 名
SYS_KEY_BY_LABEL = {
    "FP16 KV":            "awq_fp16kv",
    "HQQ axis=0":         "awq_hqq_int2",      # 6A.17 单 HQQ，不分 axis；axis 区分只在 6A.5b/6A.10
    "HQQ axis=1":         "awq_hqq_int2",      # 同上
    "Fused INT4 v2":      "awq_fused_int4_v2",
    "Fused Adaptive v2":  "awq_fused_adaptive_v2",
    "Fused INT2 v2":      "awq_fused_int2_v2",
}

# PPL data 中各配置的 key 名
PPL_KEY_BY_LABEL = {
    "FP16 KV":            "awq_fp16kv",
    "HQQ axis=0":         "awq_hqq_kv2_axis0",
    "HQQ axis=1":         "awq_hqq_kv2_axis1",
    "Fused Adaptive v2":  "awq_fused_adaptive_v2",
    "Fused INT2 v2":      "awq_fused_int2_v2",
    # INT4 PPL 来自 6A.16 单独文件，不在 6A.8b/6A.10
}


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def _load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_int4_ppl(int4_dir, model_slug):
    """6A.16/<model>/ppl_results.json：扁平 {ppl, mean_nll, ...}"""
    p = f"{int4_dir}/{model_slug}/ppl_results.json"
    d = _load_json(p)
    return d.get("ppl") if d else None


def load_other_ppl(model_label, model_slug, qwen2_ppl_path, overnight_dir):
    """4 config（FP16/HQQ×2/INT2/Adaptive）→ {label: ppl}"""
    if model_label == "Qwen2-7B":
        d = _load_json(qwen2_ppl_path)
    else:
        d = _load_json(f"{overnight_dir}/{model_slug}/ppl/ppl_results.json")
    if d is None:
        return {}
    out = {}
    for label, key in PPL_KEY_BY_LABEL.items():
        if key in d:
            out[label] = d[key].get("ppl")
    return out


def load_sys_grid(sys_dir, model_slug, override_dir):
    """6A.17/<model>/awq_*.json，schema {bs: {ctx: cell}}。
    返回 {label: {(ctx, bs): tps}}。
    """
    def _extract_cells(d):
        """6A.17 schema: {bs: {ctx: cell}} 但 Qwen2 HQQ 整体 'skipped'（值是字符串）。
        返回 {(ctx, bs): tps_mean}，自动跳过非数字 bs / 非 dict ctx_dict / 非 ok cell。"""
        out_cells = {}
        for bs_str, ctx_dict in d.items():
            if not isinstance(ctx_dict, dict):
                continue   # bs="skipped"，整体跳过
            try:
                bs_int = int(bs_str)
            except ValueError:
                continue
            for ctx_str, cell in ctx_dict.items():
                if not isinstance(cell, dict) or cell.get("status") != "ok":
                    continue
                tps_d = cell.get("decode_tps")
                if not isinstance(tps_d, dict):
                    continue
                out_cells[(int(ctx_str), bs_int)] = tps_d.get("mean")
        return out_cells

    out = {}
    for label, key in SYS_KEY_BY_LABEL.items():
        if label.startswith("HQQ axis"):
            continue   # supp 单独处理
        path = f"{sys_dir}/{model_slug}/{key}.json"
        d = _load_json(path)
        if d is None:
            continue
        out[label] = _extract_cells(d)

    # 添加 HQQ INT2 单一 baseline（6A.17 不分 axis）
    d_hqq = _load_json(f"{sys_dir}/{model_slug}/awq_hqq_int2.json")
    if d_hqq is not None:
        out["HQQ INT2"] = _extract_cells(d_hqq)

    # ----- Qwen2 HQQ 在 6A.17 整体 skipped；fallback 到 6A.5b（仅 bs=1）-----
    # 让 supp plot 在 Qwen2 panel 也能显示 HQQ 失败点（PPL 灾难性大）
    if model_slug == "qwen2-7b":
        fallback_path = (
            "results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_20260424_1802/summary.json"
        )
        d_fb = _load_json(fallback_path)
        if d_fb is not None:
            for label_key, axis_key in [("HQQ axis=0", "awq_hqq_kv2_axis0"),
                                         ("HQQ axis=1", "awq_hqq_kv2_axis1")]:
                if axis_key not in d_fb:
                    continue
                cells = {}
                for ctx_str, cell in d_fb[axis_key].items():
                    if not isinstance(cell, dict):
                        continue
                    tps_d = cell.get("decode_tps")
                    if not isinstance(tps_d, dict):
                        continue
                    cells[(int(ctx_str), 1)] = tps_d.get("mean")   # 6A.5b 仅 bs=1
                if cells:
                    # 用 axis-specific tps 覆盖通用 "HQQ INT2" 默认（仅 supp 用）
                    out[f"_qwen2_hqq_axis{label_key[-1]}_tps"] = cells

    # ----- 6A.17b 修正：Llama-2 (8192, 4) 用 cold-start 数据 override -----
    if model_slug == "llama-2-7b" and override_dir and os.path.isdir(override_dir):
        for label, key in SYS_KEY_BY_LABEL.items():
            if label.startswith("HQQ axis"):
                continue
            p = f"{override_dir}/{key}.json"
            d = _load_json(p)
            if d is None:
                continue
            r = d.get("result", {})
            ctx_o = d.get("ctx")
            bs_o = d.get("bs")
            if not (ctx_o == 8192 and bs_o == 4):
                continue
            cell = r.get(str(ctx_o))
            if not cell or cell.get("status") != "ok":
                # FP16 OOM in 6A.17b → 移除 v5/6A.17 stale 数据点
                if label in out and (ctx_o, bs_o) in out[label]:
                    out[label].pop((ctx_o, bs_o))
                continue
            tps = cell.get("decode_tps", {}).get("mean")
            if tps is not None and label in out:
                out[label][(ctx_o, bs_o)] = tps
    return out


def assemble_for_panel(model_label, ctx, bs, ppls_other, ppl_int4, sys_data):
    """组装一个 panel 的所有点。

    Returns: list of dicts {label, tps, ppl}
    """
    out = []
    # INT4 用 6A.16 PPL + 6A.17 system
    if ppl_int4 is not None:
        tps = sys_data.get("Fused INT4 v2", {}).get((ctx, bs))
        if tps is not None:
            out.append({"label": "Fused INT4 v2", "tps": tps, "ppl": ppl_int4})

    # 其他 useful 3 配置
    for label in ["FP16 KV", "Fused Adaptive v2", "Fused INT2 v2"]:
        ppl = ppls_other.get(label)
        tps = sys_data.get(label, {}).get((ctx, bs))
        if ppl is None or tps is None:
            continue
        out.append({"label": label, "tps": tps, "ppl": ppl})
    return out


def assemble_hqq_for_supp(ppls_other, sys_data, ctx, bs):
    """HQQ supp 点：每个 axis 的 PPL 配上对应 system tps。

    优先级：
    1) 如果有 axis-specific tps（Qwen2 fallback 6A.5b），用各自 axis 的 tps
    2) 否则用 6A.17 单 HQQ INT2 tps（Llama 共用）
    3) 都没有 → 跳过该 panel 的 HQQ 点
    """
    out = []
    generic_tps = sys_data.get("HQQ INT2", {}).get((ctx, bs))
    for label in ["HQQ axis=0", "HQQ axis=1"]:
        ppl = ppls_other.get(label)
        if ppl is None:
            continue
        axis_specific = sys_data.get(f"_qwen2_hqq_axis{label[-1]}_tps", {}).get((ctx, bs))
        tps = axis_specific if axis_specific is not None else generic_tps
        if tps is None:
            continue
        out.append({"label": label, "tps": tps, "ppl": ppl})
    return out


# ---------------------------------------------------------------------------
# 出图
# ---------------------------------------------------------------------------
def setup_thesis_style(plt):
    """中文 + 英文混排字体设置：

    figure 主体语言为中文（标题、坐标轴、fallback 文本），但 legend 中的配置名
    (e.g. "Fused INT4 v2") 保留英文，因为这些是代码层 config_key 标识符，与
    JSON 数据文件、py 模块字典 key 一致，混改成中文反而割裂。

    字体优先级：Noto Sans CJK JP（系统已有，能渲染所有 CJK 字符 + 拉丁字符）
    → DejaVu Sans 兜底。"""
    plt.rcParams.update({
        "font.family":        "sans-serif",
        "font.sans-serif":    ["Noto Sans CJK JP", "Noto Sans CJK SC",
                               "WenQuanYi Zen Hei", "DejaVu Sans"],
        "axes.unicode_minus": False,    # 中文字体下负号显示修复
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
    """每配置在散点图上的视觉风格。Adaptive 强调（filled diamond + 黑边 + 大 zorder）。"""
    if label == "Fused Adaptive v2":
        return dict(s=180, marker="D", facecolor=COLOR[label],
                    edgecolor="black", linewidth=1.5, zorder=10)
    if label == "Fused INT4 v2":
        return dict(s=140, marker="s", facecolor=COLOR[label],
                    edgecolor="black", linewidth=1.0, zorder=8)
    if label == "Fused INT2 v2":
        return dict(s=190, marker="o", facecolor="none",
                    edgecolor=COLOR[label], linewidth=2.4, zorder=7)
    if label == "FP16 KV":
        return dict(s=320, marker="*", facecolor="none",
                    edgecolor=COLOR[label], linewidth=2.0, zorder=6)
    if label.startswith("HQQ axis"):
        marker = "X" if label.endswith("=0") else "P"
        return dict(s=120, marker=marker, facecolor=COLOR[label],
                    edgecolor="black", linewidth=0.6, zorder=4)
    return dict(s=110, marker=".", facecolor="black", zorder=2)


def _scatter_point(ax, p):
    s = _style_for(p["label"])
    ax.scatter(p["ppl"], p["tps"],
               s=s["s"], marker=s["marker"],
               facecolor=s["facecolor"],
               edgecolor=s["edgecolor"],
               linewidth=s["linewidth"],
               zorder=s["zorder"])


def _frontier(ax, useful):
    if len(useful) < 2:
        return
    pts = sorted(useful, key=lambda x: x["ppl"])
    ax.plot([p["ppl"] for p in pts],
            [p["tps"] for p in pts],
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


def plot_3panel(data_per_model, hqq_per_model, out_prefix, mode, ctx, bs):
    """3 panel 图：每个模型一个 panel，给定 (ctx, bs)。

    mode="zoom": 主图，4 useful 配置（含 INT4），frontier 连线
    mode="full": supp，含 HQQ 失败点，log-x scale
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_thesis_style(plt)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    panel_letters = ["(a)", "(b)", "(c)"]
    fig.suptitle(f"帕累托前沿（含 INT4 baseline）：ctx={ctx}, bs={bs}",
                 fontsize=13, fontweight="bold", y=1.05)

    for ax_idx, (model_name, points) in enumerate(data_per_model.items()):
        ax = axes[ax_idx]

        if not points:
            ax.text(0.5, 0.5, "(无数据 / 全部 OOM)", transform=ax.transAxes,
                    ha="center", va="center", fontsize=11, color="gray")
            ax.set_title(f"{panel_letters[ax_idx]} {model_name}",
                         fontsize=12.5, pad=10, loc="left")
            continue

        if mode == "zoom":
            useful = [p for p in points if p["label"] in CONFIGS_USEFUL]
            for label in CONFIGS_USEFUL:
                p = next((q for q in useful if q["label"] == label), None)
                if p:
                    _scatter_point(ax, p)
            _frontier(ax, useful)
            if useful:
                ppls = [p["ppl"] for p in useful]
                tpss = [p["tps"] for p in useful]
                x_pad = (max(ppls) - min(ppls)) * 0.45 if max(ppls) != min(ppls) else 0.1
                y_pad = (max(tpss) - min(tpss)) * 0.20 if max(tpss) != min(tpss) else 1.0
                ax.set_xlim(min(ppls) - x_pad, max(ppls) + x_pad)
                ax.set_ylim(min(tpss) - y_pad - 1.5, max(tpss) + y_pad + 1.5)
        else:  # full
            # 画所有点（含 HQQ）
            hqq_pts = hqq_per_model.get(model_name, [])
            for p in hqq_pts:
                _scatter_point(ax, p)
            for label in CONFIGS_USEFUL:
                p = next((q for q in points if q["label"] == label), None)
                if p:
                    _scatter_point(ax, p)
            useful = [p for p in points if p["label"] in CONFIGS_USEFUL]
            _frontier(ax, useful)
            all_pts = list(points) + hqq_pts
            if all_pts:
                ax.set_xscale("log")
                ppls = [p["ppl"] for p in all_pts]
                ax.set_xlim(min(ppls) * 0.6, max(ppls) * 2.5)

        ax.set_title(f"{panel_letters[ax_idx]} {model_name}",
                     fontsize=12.5, pad=10, loc="left")
        ax.set_xlabel(
            "自回归 PPL ↓（越低越好）" + ("（log 轴）" if mode == "full" else ""),
            fontsize=12.5,
        )
        if ax_idx == 0:
            ax.set_ylabel("解码吞吐 tokens/s ↑（越高越好）", fontsize=12.5)

    legend_labels = (CONFIGS_USEFUL if mode == "zoom"
                     else CONFIGS_HQQ_SUPP + CONFIGS_USEFUL)
    handles = _legend_handles(plt, legend_labels)
    fig.legend(handles, [h.get_label() for h in handles],
               loc="upper center", ncol=len(legend_labels),
               bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=10.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    for ext in ("png", "pdf"):
        plt.savefig(f"{out_prefix}.{ext}")
        print(f"  [{mode}] {out_prefix}.{ext}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--int4_dir",
        default="results/phase6a16_uniform_int4_baseline_20260428_1207",
        help="6A.16 uniform INT4 baseline 目录（INT4 PPL 来源）")
    parser.add_argument(
        "--sys_grid_dir",
        default="results/phase6a17_system_full_grid_20260428_1557",
        help="6A.17 系统侧完整 grid（系统 tps 来源）")
    parser.add_argument(
        "--sys_override_dir",
        default="results/phase6a17b_oom_boundary_rerun_gpu1_20260428_2014",
        help="6A.17b cold-start 修正（覆盖 Llama-2 ctx=8192 bs=4）")
    parser.add_argument(
        "--qwen2_ppl",
        default="results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_20260424_1755/ppl_results.json",
        help="Qwen2 PPL（其他 4 配置）来源")
    parser.add_argument(
        "--overnight_dir",
        default="results/phase6a10_planv2_overnight_20260424_1844",
        help="Llama 2 模型 PPL 来源")
    parser.add_argument(
        "--out_dir",
        default=None,
        help="输出目录（None → 自动 phase6a18_pareto_v6_with_int4_<TS>/）")
    args = parser.parse_args()

    if args.out_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        args.out_dir = f"results/phase6a18_pareto_v6_with_int4_{ts}"
    fig_dir = f"{args.out_dir}/figures"
    os.makedirs(fig_dir, exist_ok=True)
    print(f"output: {args.out_dir}  (figures → {fig_dir})")

    models = [
        ("Qwen2-7B",   "qwen2-7b"),
        ("Llama-2-7B", "llama-2-7b"),
        ("Llama-3-8B", "llama-3-8b"),
    ]

    # 预加载所有模型的 PPL + system 数据
    cache = {}
    for label, slug in models:
        ppl_int4 = load_int4_ppl(args.int4_dir, slug)
        ppl_others = load_other_ppl(label, slug, args.qwen2_ppl, args.overnight_dir)
        sys_data = load_sys_grid(
            args.sys_grid_dir, slug,
            args.sys_override_dir if slug == "llama-2-7b" else None,
        )
        cache[label] = dict(ppl_int4=ppl_int4, ppl_others=ppl_others, sys=sys_data)
        print(f"  loaded {label}: INT4 PPL={ppl_int4}; "
              f"others PPL keys={list(ppl_others.keys())}; "
              f"sys cells per cfg={[(k, len(v)) for k, v in sys_data.items()]}")

    # 4 (ctx, bs) 组合 × 3 模型 → 12 panel
    all_data = {}
    for ctx in (2048, 8192):
        for bs in (1, 4):
            key = f"ctx{ctx}_bs{bs}"
            print(f"\n=== {key} ===")
            data = {}
            hqq_data = {}
            for label, _ in models:
                c = cache[label]
                data[label] = assemble_for_panel(
                    label, ctx, bs, c["ppl_others"], c["ppl_int4"], c["sys"])
                hqq_data[label] = assemble_hqq_for_supp(c["ppl_others"], c["sys"], ctx, bs)
                print(f"  {label}: useful={len(data[label])}, hqq={len(hqq_data[label])}")
            all_data[key] = {"useful": data, "hqq_supp": hqq_data}

            plot_3panel(data, hqq_data,
                        f"{fig_dir}/pareto_main_{key}",
                        mode="zoom", ctx=ctx, bs=bs)
            plot_3panel(data, hqq_data,
                        f"{fig_dir}/pareto_supp_full_{key}",
                        mode="full", ctx=ctx, bs=bs)

    with open(f"{args.out_dir}/pareto_data_all.json", "w") as f:
        json.dump(all_data, f, indent=2)
    print(f"\n✓ data: {args.out_dir}/pareto_data_all.json")
    print(f"\n✓ figures + data 已写入 {args.out_dir}")


if __name__ == "__main__":
    main()
