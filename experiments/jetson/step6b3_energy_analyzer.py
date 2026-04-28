"""
Phase 6B Stage 3：能效分析（无新实验，纯分析 Stage 1 + 2 已有数据）

设计动机
--------
Jetson 上每 cell 已采到 power / energy_per_token / total_energy_J 字段。
本脚本从 Stage 1 + 2 输出 json 提取，生成能效专题表 + 柱状图，作为论文
§4.6.3 Edge Energy Efficiency 章节材料。

输入
----
- Stage 1: results/phase6b1_jetson_grid_<ts>/all_results.json
- Stage 2: results/phase6b2_long_ctx_push_<ts>/all_results.json

输出
----
results/phase6b3_energy_analysis_<ts>/
├── energy_table.md             5 配置 × cell 的 tokens/Joule 表
├── figures/
│   ├── README.md
│   ├── fig_energy_per_token.png 每 token 能耗柱状图（5 配置 × ctx）
│   ├── fig_tokens_per_joule.png tokens / J 效率
│   └── fig_power_vs_tps.png    功率 vs 吞吐散点
"""

import argparse
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np


CONFIG_ORDER = ["awq_fp16kv", "awq_hqq_int2", "awq_fused_int4_v2",
                "awq_fused_adaptive_v2", "awq_fused_int2_v2"]
CONFIG_LABEL = {
    "awq_fp16kv":            "FP16 KV",
    "awq_hqq_int2":          "HQQ Python INT2",
    "awq_fused_int4_v2":     "Triton INT4",
    "awq_fused_adaptive_v2": "Triton Adaptive 2.5b",
    "awq_fused_int2_v2":     "Triton INT2",
}
CONFIG_COLOR = {
    "awq_fp16kv":            "#888888",
    "awq_hqq_int2":          "#d62728",
    "awq_fused_int4_v2":     "#1f77b4",
    "awq_fused_adaptive_v2": "#2ca02c",
    "awq_fused_int2_v2":     "#ff7f0e",
}


def load_results(grid_dir: str, longctx_dir: str = None) -> dict:
    """合并 Stage 1 + Stage 2 结果，返回 {cell_id: cell_data}。"""
    out = {}

    if grid_dir and os.path.exists(f"{grid_dir}/all_results.json"):
        with open(f"{grid_dir}/all_results.json") as f:
            out.update(json.load(f))

    if longctx_dir and os.path.exists(f"{longctx_dir}/all_results.json"):
        with open(f"{longctx_dir}/all_results.json") as f:
            out.update(json.load(f))

    return out


def extract_metrics(all_results: dict):
    """从 all_results 提取 (config, ctx, bs, tps, power_W, energy_per_token_mJ)。"""
    rows = []
    for cell_id, cell in all_results.items():
        if not isinstance(cell, dict):
            continue
        if "skipped" in cell or "error" in cell:
            continue
        config_key = cell.get("config_key", "")
        ctx = cell.get("ctx")
        bs = cell.get("bs")
        result = cell.get("result", {}).get(str(ctx), {})
        if result.get("status") != "ok":
            continue

        tps = result.get("decode_tps", {}).get("mean", 0)
        pwr = result.get("power_W", {}).get("mean", 0)
        ept = result.get("energy_per_token_mJ", 0)
        peak = result.get("peak_memory_mb", {}).get("mean", 0)
        # tokens / Joule = 1000 / energy_per_token_mJ
        tpj = 1000.0 / ept if ept > 0 else 0
        rows.append({
            "cell_id": cell_id,
            "config_key": config_key,
            "ctx": ctx,
            "bs": bs,
            "tps": tps,
            "power_W": pwr,
            "energy_per_token_mJ": ept,
            "tokens_per_joule": tpj,
            "peak_memory_mb": peak,
        })
    return rows


def write_energy_table_md(rows, out_path):
    rows_sorted = sorted(rows, key=lambda r: (r["config_key"], r["ctx"], r["bs"]))
    lines = [
        "# Phase 6B Stage 3 Energy Analysis Table",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## 完整能效表",
        "",
        "| Config | ctx | bs | tps | power (W) | energy/tok (mJ) | **tokens/J** | peak (MB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows_sorted:
        lines.append(
            f"| {CONFIG_LABEL.get(r['config_key'], r['config_key'])} "
            f"| {r['ctx']} | {r['bs']} | {r['tps']:.2f} | {r['power_W']:.1f} "
            f"| {r['energy_per_token_mJ']:.2f} | **{r['tokens_per_joule']:.2f}** "
            f"| {r['peak_memory_mb']:.0f} |"
        )

    # ranking 段
    lines += ["", "## 能效排名（同 ctx, bs 内）", ""]
    cells_groups = {}
    for r in rows:
        key = (r["ctx"], r["bs"])
        cells_groups.setdefault(key, []).append(r)
    for (ctx, bs), group in sorted(cells_groups.items()):
        lines.append(f"### ctx={ctx} bs={bs}")
        lines.append("")
        lines.append("| Rank | Config | tokens/J | vs FP16 |")
        lines.append("| --- | --- | --- | --- |")
        group_sorted = sorted(group, key=lambda r: r["tokens_per_joule"], reverse=True)
        # FP16 baseline
        fp16 = next((r for r in group if r["config_key"] == "awq_fp16kv"), None)
        baseline_tpj = fp16["tokens_per_joule"] if fp16 else None
        for i, r in enumerate(group_sorted, 1):
            delta = ""
            if baseline_tpj and baseline_tpj > 0:
                d = (r["tokens_per_joule"] / baseline_tpj - 1) * 100
                delta = f"{d:+.1f}%"
            lines.append(
                f"| {i} | {CONFIG_LABEL.get(r['config_key'], r['config_key'])} "
                f"| {r['tokens_per_joule']:.2f} | {delta} |"
            )
        lines.append("")

    lines += [
        "",
        "## 论文用法",
        "",
        "> \"Compared to FP16 KV, our Adaptive 2.5-bit reduces energy per token by",
        "> X% on Jetson AGX Orin at ctx=8K bs=1, demonstrating power-efficient edge",
        "> inference.\"",
        "",
    ]

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def fig_energy_per_token(rows, out_dir):
    """柱状图：每 ctx 一组，5 配置并排，y=energy_per_token_mJ。"""
    cells_groups = {}
    for r in rows:
        key = (r["ctx"], r["bs"])
        cells_groups.setdefault(key, []).append(r)

    fig, ax = plt.subplots(figsize=(max(8, 3 * len(cells_groups)), 5))
    width = 0.15
    x = np.arange(len(cells_groups))

    for j, c in enumerate(CONFIG_ORDER):
        ys = []
        for (ctx, bs), group in sorted(cells_groups.items()):
            entry = next((r for r in group if r["config_key"] == c), None)
            ys.append(entry["energy_per_token_mJ"] if entry else 0)
        offset = (j - 2) * width
        ax.bar(x + offset, ys, width, label=CONFIG_LABEL[c],
               color=CONFIG_COLOR[c], edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"ctx={ctx}\nbs={bs}" for (ctx, bs) in sorted(cells_groups.keys())],
                       fontsize=9)
    ax.set_ylabel("Energy per token (mJ)", fontsize=11)
    ax.set_title("Energy per Token across KV Configurations (Jetson AGX Orin 64GB)",
                 fontsize=12)
    ax.legend(fontsize=9, loc="best")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/fig_energy_per_token.{ext}",
                    dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def fig_tokens_per_joule(rows, out_dir):
    """柱状图：tokens / Joule。"""
    cells_groups = {}
    for r in rows:
        key = (r["ctx"], r["bs"])
        cells_groups.setdefault(key, []).append(r)

    fig, ax = plt.subplots(figsize=(max(8, 3 * len(cells_groups)), 5))
    width = 0.15
    x = np.arange(len(cells_groups))

    for j, c in enumerate(CONFIG_ORDER):
        ys = []
        for (ctx, bs), group in sorted(cells_groups.items()):
            entry = next((r for r in group if r["config_key"] == c), None)
            ys.append(entry["tokens_per_joule"] if entry else 0)
        offset = (j - 2) * width
        ax.bar(x + offset, ys, width, label=CONFIG_LABEL[c],
               color=CONFIG_COLOR[c], edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"ctx={ctx}\nbs={bs}" for (ctx, bs) in sorted(cells_groups.keys())],
                       fontsize=9)
    ax.set_ylabel("Tokens per Joule (越高越好)", fontsize=11)
    ax.set_title("Energy Efficiency: Tokens per Joule (Jetson AGX Orin 64GB)", fontsize=12)
    ax.legend(fontsize=9, loc="best")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/fig_tokens_per_joule.{ext}",
                    dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def fig_power_vs_tps(rows, out_dir):
    """散点图：x=tps, y=power_W，点 = 一个 cell。"""
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in CONFIG_ORDER:
        xs = [r["tps"] for r in rows if r["config_key"] == c]
        ys = [r["power_W"] for r in rows if r["config_key"] == c]
        ax.scatter(xs, ys, label=CONFIG_LABEL[c],
                   color=CONFIG_COLOR[c], s=60, alpha=0.8, edgecolor="black")

    ax.set_xlabel("Decode tps", fontsize=11)
    ax.set_ylabel("Mean power (W)", fontsize=11)
    ax.set_title("Power vs Throughput (each point = one cell)", fontsize=12)
    ax.legend(fontsize=9, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/fig_power_vs_tps.{ext}",
                    dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def write_figures_readme(out_dir, n_cells):
    lines = [
        "# Phase 6B Stage 3 Energy Figures README",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 数据 cell 数：{n_cells}",
        "",
        "## 文件清单",
        "",
        "| 文件 | 论文位置 | 内容 |",
        "| --- | --- | --- |",
        "| `fig_energy_per_token.{png,pdf}` | §4.6.3 主图 | 5 配置 × cell，每 token 能耗柱状图 |",
        "| `fig_tokens_per_joule.{png,pdf}` | §4.6.3 加分 | tokens / J 效率（越高越好）|",
        "| `fig_power_vs_tps.{png,pdf}` | §4.6.3 / Appendix | 功率 vs 吞吐散点 |",
        "",
        "## 怎么读",
        "",
        "### fig_energy_per_token",
        "",
        "- 每组（ctx, bs）5 配置并排",
        "- 越矮越好（每 token 用的能量越少）",
        "- 预期：FP16 最高（KV 大，每步要读 16-bit），INT2 最低",
        "",
        "### fig_tokens_per_joule",
        "",
        "- = 1000 / energy_per_token_mJ",
        "- 越高越好",
        "- 论文核心证据：**Adaptive 2.5-bit 比 FP16 KV 提升 X% tokens/J**",
        "",
        "### fig_power_vs_tps",
        "",
        "- 每点 = 一个 cell",
        "- 右下角（高 tps、低功率）= 最佳能效区域",
        "- 看 Triton INT2 / Adaptive 是否在右下",
        "",
        "## 论文使用",
        "",
        "> \"Figure X (tokens_per_joule) shows that on Jetson AGX Orin, our Adaptive",
        "> 2.5-bit configuration achieves Y tokens/J at ctx=8192 batch=1, an improvement",
        "> of Z% over FP16 KV. This translates directly to longer battery life or",
        "> lower power budget for edge deployment.\"",
        "",
    ]
    with open(f"{out_dir}/README.md", "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid_dir", required=False, default=None,
                        help="Phase 6B.1 输出目录")
    parser.add_argument("--longctx_dir", required=False, default=None,
                        help="Phase 6B.2 输出目录")
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    if not args.grid_dir and not args.longctx_dir:
        raise SystemExit("至少要 --grid_dir 或 --longctx_dir 之一")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6b3_energy_analysis_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    fig_dir = f"{out_dir}/figures"
    os.makedirs(fig_dir, exist_ok=True)

    print(f"输入：grid={args.grid_dir}, longctx={args.longctx_dir}")
    print(f"输出：{out_dir}/")

    all_results = load_results(args.grid_dir, args.longctx_dir)
    rows = extract_metrics(all_results)
    print(f"提取 {len(rows)} 个有效 cell")

    if not rows:
        print("⚠ 没有有效数据，退出")
        return

    # Tables
    write_energy_table_md(rows, f"{out_dir}/energy_table.md")
    print(f"  ✓ energy_table.md")

    # Figures
    fig_energy_per_token(rows, fig_dir)
    print(f"  ✓ fig_energy_per_token.{{png,pdf}}")
    fig_tokens_per_joule(rows, fig_dir)
    print(f"  ✓ fig_tokens_per_joule.{{png,pdf}}")
    fig_power_vs_tps(rows, fig_dir)
    print(f"  ✓ fig_power_vs_tps.{{png,pdf}}")

    write_figures_readme(fig_dir, len(rows))
    print(f"  ✓ figures/README.md")

    print(f"\n✓ 完成：{out_dir}/")


if __name__ == "__main__":
    main()
