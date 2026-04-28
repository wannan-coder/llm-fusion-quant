"""
Phase 6A.10a：从 6A.5b（系统）+ 6A.8b（PPL）数据生成 Pareto 散点图。

不需要 GPU。读两个最新的 result 目录，输出 PNG。

输出：results/phase6a10_planv2_overnight_<ts>/pareto/
  pareto_ctx2048_bs1.png    — 主图
  pareto_data.json          — 用于绘图的原始数据
"""

import argparse
import glob
import json
import os
import sys
from datetime import datetime


def latest_dir(pattern: str) -> str:
    dirs = sorted(glob.glob(pattern))
    if not dirs:
        raise FileNotFoundError(f"找不到匹配 {pattern} 的目录")
    return dirs[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system_dir",  default=None,
                        help="6A.5b 系统结果目录，默认自动找最新")
    parser.add_argument("--ppl_dir",     default=None,
                        help="6A.8b PPL 结果目录，默认自动找最新")
    parser.add_argument("--out_dir",     required=True,
                        help="输出目录")
    parser.add_argument("--ctx", type=int, default=2048,
                        help="选择哪个 ctx 画 Pareto（必须在 6A.5b 中存在）")
    args = parser.parse_args()

    proj_root = "/home/wangqizhu/research/adaptive_kv_quant"
    sys_dir = args.system_dir or latest_dir(f"{proj_root}/results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_*")
    ppl_dir = args.ppl_dir    or latest_dir(f"{proj_root}/results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_*")

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[Pareto] system: {sys_dir}")
    print(f"[Pareto] ppl   : {ppl_dir}")

    with open(f"{sys_dir}/summary.json") as f:
        sys_data = json.load(f)
    with open(f"{ppl_dir}/ppl_results.json") as f:
        ppl_data = json.load(f)

    cfg_order = [
        ("awq_fp16kv",            "FP16 KV"),
        ("awq_hqq_kv2_axis0",     "HQQ axis=0"),
        ("awq_hqq_kv2_axis1",     "HQQ axis=1"),
        ("awq_fused_int2_v2",     "Fused INT2 v2"),
        ("awq_fused_adaptive_v2", "Fused Adaptive v2"),
    ]

    pareto_data = []
    for key, label in cfg_order:
        sys_entry = sys_data.get(key, {}).get(str(args.ctx), {})
        ppl_entry = ppl_data.get(key, {})
        tps = sys_entry.get("decode_tps", {}).get("mean")
        ppl = ppl_entry.get("ppl")
        peak_mb = sys_entry.get("peak_memory_mb", {}).get("mean")
        if tps is None or ppl is None:
            print(f"[Pareto] 跳过 {label}（缺数据）")
            continue
        pareto_data.append({
            "config": key, "label": label,
            "tps": tps, "ppl": ppl, "peak_mb": peak_mb,
        })

    with open(f"{args.out_dir}/pareto_data.json", "w") as f:
        json.dump(pareto_data, f, indent=2)
    print(f"[Pareto] 数据保存: {args.out_dir}/pareto_data.json")

    # 用 matplotlib 画
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Pareto] matplotlib 未安装，跳过出图")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {
        "FP16 KV": "tab:green",
        "HQQ axis=0": "tab:gray",
        "HQQ axis=1": "tab:olive",
        "Fused INT2 v2": "tab:blue",
        "Fused Adaptive v2": "tab:red",
    }
    markers = {
        "FP16 KV": "*",
        "HQQ axis=0": "x",
        "HQQ axis=1": "+",
        "Fused INT2 v2": "o",
        "Fused Adaptive v2": "D",
    }

    # PPL 上限 100 — HQQ 极端值放右上"OOM"区
    for d in pareto_data:
        ppl_disp = d["ppl"] if d["ppl"] < 100 else 100
        marker_size = 200 if d["label"] == "Fused Adaptive v2" else 120
        ax.scatter(
            ppl_disp, d["tps"],
            s=marker_size,
            c=colors.get(d["label"], "black"),
            marker=markers.get(d["label"], "."),
            edgecolors="black", linewidth=1.2,
            label=f"{d['label']} (PPL={d['ppl']:.2f}, tps={d['tps']:.1f})",
            zorder=5,
        )
        if d["ppl"] >= 100:
            ax.annotate("(broken)", (ppl_disp, d["tps"]), xytext=(5, 5),
                        textcoords="offset points", fontsize=9, color="gray")

    ax.set_xlabel("Autoregressive PPL (lower better)", fontsize=12)
    ax.set_ylabel("Decode tokens/s (higher better)", fontsize=12)
    ax.set_title(f"Pareto: System vs Quality (Qwen2-7B AWQ, ctx={args.ctx}, bs=1)",
                 fontsize=13)
    ax.set_xlim(2, 105)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # 标注 Pareto 前沿
    fp16   = next((d for d in pareto_data if d["label"] == "FP16 KV"), None)
    fint2  = next((d for d in pareto_data if d["label"] == "Fused INT2 v2"), None)
    fadap  = next((d for d in pareto_data if d["label"] == "Fused Adaptive v2"), None)
    if fp16 and fadap and fint2:
        ax.annotate(
            f"Adaptive vs INT2:\n  Δtps = {(fadap['tps']/fint2['tps']-1)*100:+.1f}%\n  ΔPPL = {(fadap['ppl']/fint2['ppl']-1)*100:+.1f}%",
            xy=(fadap["ppl"], fadap["tps"]),
            xytext=(fadap["ppl"] + 5, fadap["tps"] - 4),
            fontsize=10, color="darkred",
            arrowprops=dict(arrowstyle="->", color="darkred", lw=1.2),
        )

    out_png = f"{args.out_dir}/pareto_ctx{args.ctx}_bs1.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"[Pareto] 图保存: {out_png}")


if __name__ == "__main__":
    main()
