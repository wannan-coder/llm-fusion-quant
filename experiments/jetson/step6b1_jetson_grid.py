"""
Phase 6B Stage 1：Jetson 跨平台对比子集

设计动机
--------
不复刻 Phase 6A.17 全 84 cells（Jetson 太慢）。只选与 4090 严格对应的子集：
- 仅 Llama-2-7B（论文最强单点的模型，无 GQA → KV 524 KB/token，最 stress 带宽）
- ctx ∈ {2048, 8192}（短 + 长，4090 数据在）
- bs ∈ {1, 4}（latency + throughput 视角）
- 5 配置：FP16 / HQQ / INT4 / Adaptive 2.5 / INT2

总 cells = 5 × 2 × 2 = 20。

关键设计
--------
1. **subprocess cold-start per cell**（沿用 6A.17b 验证模式，消除 fragmentation）
2. **内存预测器 + 渐进顺序**（先小后大，OOM 后续 cell 跳过）
3. **每 cell 落盘**（Jetson 突然挂不丢数据）
4. **集成 PowerMonitor**（每 cell 输出 tps + power + energy_per_token）
5. **mock_power 自动 fallback**（云上 smoke 无 tegrastats 也能跑）

输出
----
results/phase6b1_jetson_grid_<ts>/
├── all_results.json            合并 dump
├── comparison.md               与 phase 6A.17 4090 数据对比
├── status.md                   每 cell 完成写一行
├── RESULTS_OVERVIEW.md         完成后人工写
├── llama-2-7b/
│   ├── awq_fp16kv__bs1_ctx2048.json
│   ├── awq_fp16kv__bs1_ctx8192.json
│   ├── awq_fp16kv__bs4_ctx2048.json
│   ├── awq_fp16kv__bs4_ctx8192.json
│   ├── awq_hqq_int2__*.json
│   ├── awq_fused_int4_v2__*.json
│   ├── awq_fused_adaptive_v2__*.json
│   └── awq_fused_int2_v2__*.json
"""

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
from datetime import datetime

_PROJECT_ROOT = "/home/wangqizhu/research/adaptive_kv_quant"
sys.path.insert(0, _PROJECT_ROOT)

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


MODEL_CFGS = {
    "qwen2-7b": dict(
        label="Qwen2-7B",
        awq_path="models/qwen2-7b-awq",
        precision_map="results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json",
        num_layers=28, num_kv_heads=4, head_dim=128,  # KV memory 估算用
    ),
    "llama-2-7b": dict(
        label="Llama-2-7B",
        awq_path="models/llama-2-7b-awq",
        precision_map="results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/sensitivity/precision_map_2p5bit.json",
        num_layers=32, num_kv_heads=32, head_dim=128,
    ),
    "llama-3-8b": dict(
        label="Llama-3-8B",
        awq_path="models/llama-3-8b-awq",
        precision_map="results/phase6a10_planv2_overnight_20260424_1844/llama-3-8b/sensitivity/precision_map_2p5bit.json",
        num_layers=32, num_kv_heads=8, head_dim=128,
    ),
}

CONFIGS = [
    "awq_fp16kv",
    "awq_hqq_int2",
    "awq_fused_int4_v2",
    "awq_fused_adaptive_v2",
    "awq_fused_int2_v2",
]

CONFIG_LABELS = {
    "awq_fp16kv":            "FP16 KV",
    "awq_hqq_int2":          "HQQ Python INT2",
    "awq_fused_int4_v2":     "Triton INT4",
    "awq_fused_adaptive_v2": "Triton Adaptive 2.5b (ours)",
    "awq_fused_int2_v2":     "Triton INT2",
}

CONFIG_NBITS = {
    "awq_fp16kv": 16.0,
    "awq_hqq_int2": 2.0,
    "awq_fused_int4_v2": 4.0,
    "awq_fused_adaptive_v2": 2.5,
    "awq_fused_int2_v2": 2.0,
}


def estimate_kv_memory_gb(model_key: str, config_key: str, ctx: int, bs: int) -> float:
    """估算 KV cache 内存（GB），用于 OOM 预判。"""
    cfg = MODEL_CFGS[model_key]
    nbits = CONFIG_NBITS[config_key]
    bytes_per_token = cfg["num_layers"] * 2 * cfg["num_kv_heads"] * cfg["head_dim"] * (nbits / 8)
    total_bytes = bytes_per_token * ctx * bs
    return total_bytes / (1024 ** 3)


def _worker_run_cell(model_key, config_key, ctx, bs, gen_length, n_runs, n_warmup,
                     mock_power, out_path):
    """子进程入口：load model → patch → run cell → dump json → exit。"""
    import sys as _sys
    _sys.path.insert(0, _PROJECT_ROOT)
    os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, "datasets_cache"))
    import json as _json
    import gc
    import logging as _logging
    import torch
    from transformers import AutoTokenizer
    from awq import AutoAWQForCausalLM
    from eval.profile_decode_v2_jetson import profile_decode_v2_jetson

    _logging.basicConfig(level=_logging.INFO,
                         format="[%(asctime)s WORKER] %(message)s",
                         datefmt="%H:%M:%S")
    _logger = _logging.getLogger(__name__)
    _logger.info(f"=== START: {model_key} {config_key} ctx={ctx} bs={bs} ===")

    cfg = MODEL_CFGS[model_key]
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg["awq_path"], trust_remote_code=True)
        model = AutoAWQForCausalLM.from_quantized(
            cfg["awq_path"], fuse_layers=False, device_map={"": 0}, trust_remote_code=True,
        )
        model.eval()

        # Patch
        if config_key == "awq_fp16kv":
            pass
        elif config_key == "awq_hqq_int2":
            from quantization.kivi.patch import patch_model_for_kv_quant
            patch_model_for_kv_quant(model, {
                "backend": "hqq", "nbits": 2,
                "axis_key": 0, "axis_value": 0,
                "q_group_size": 64, "residual_length": 128,
            })
        elif config_key == "awq_fused_int4_v2":
            from quantization.kivi.patch import patch_model_for_fused_kv_v2
            patch_model_for_fused_kv_v2(model, nbits=4, group_size=64, residual_length=128)
        elif config_key == "awq_fused_int2_v2":
            from quantization.kivi.patch import patch_model_for_fused_kv_v2
            patch_model_for_fused_kv_v2(model, nbits=2, group_size=64, residual_length=128)
        elif config_key == "awq_fused_adaptive_v2":
            with open(cfg["precision_map"]) as f:
                raw = _json.load(f)
            precision_map = {int(k): int(v) for k, v in raw.items()}
            from quantization.kivi.patch import patch_model_for_adaptive_fused_kv_v2
            patch_model_for_adaptive_fused_kv_v2(
                model, precision_map=precision_map,
                group_size=64, residual_length=128, default_nbits=2,
            )

        torch.cuda.empty_cache()
        res = profile_decode_v2_jetson(
            model, tokenizer,
            context_lengths=[ctx],
            generation_length=gen_length,
            batch_size=bs,
            n_warmup=n_warmup,
            n_runs=n_runs,
            force_min_new_tokens=True,
            dump_first_generation=False,
            mock_power=mock_power,
        )
        cleaned = {}
        for c, e in res.items():
            ec = dict(e)
            ec.pop("sample_generation", None)
            cleaned[str(c)] = ec

        out = {
            "model_key": model_key,
            "config_key": config_key,
            "ctx": ctx,
            "bs": bs,
            "result": cleaned,
        }
        with open(out_path, "w") as f:
            _json.dump(out, f, indent=2)
        _logger.info(f"=== END OK: {out_path} ===")
        sys.exit(0)
    except Exception as e:
        _logger.error(f"=== END ERR: {e} ===")
        out = {
            "model_key": model_key,
            "config_key": config_key,
            "ctx": ctx,
            "bs": bs,
            "error": str(e)[:500],
        }
        with open(out_path, "w") as f:
            _json.dump(out, f, indent=2)
        sys.exit(1)


def append_status(status_path: str, line: str):
    with open(status_path, "a") as f:
        f.write(line + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama-2-7b",
                        help="单模型（Jetson 上多模型时间爆炸）")
    parser.add_argument("--ctx", default="2048,8192", help="逗号分隔")
    parser.add_argument("--bs", default="1,4", help="逗号分隔")
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--n_runs", type=int, default=5)
    parser.add_argument("--n_warmup", type=int, default=2)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--mock_power", action="store_true",
                        help="强制 mock power（云上 smoke）")
    parser.add_argument("--smoke", action="store_true",
                        help="smoke：1 配置 × 1 cell × n_runs=2 × mock_power")
    parser.add_argument("--max_kv_gb", type=float, default=50.0,
                        help="预测 KV memory 超过此值的 cell 跳过（防止白等 OOM）")
    args = parser.parse_args()

    import torch
    if torch.cuda.device_count() != 1:
        logger.warning(f"建议单卡（CUDA_VISIBLE_DEVICES=0），当前 {torch.cuda.device_count()}")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6b1_jetson_grid_{ts}"
    os.makedirs(out_dir, exist_ok=True)

    if args.smoke:
        configs = ["awq_fused_int2_v2"]  # 最稳的
        ctx_list = [2048]
        bs_list = [1]
        n_runs = 2
        mock_power = True
        logger.info("🧪 smoke：INT2 only × ctx=2048 × bs=1 × n_runs=2 × mock_power")
    else:
        configs = args.configs.split(",")
        ctx_list = [int(x) for x in args.ctx.split(",")]
        bs_list = [int(x) for x in args.bs.split(",")]
        n_runs = args.n_runs
        mock_power = args.mock_power if args.mock_power else None  # None=auto

    logger.info(f"输出目录: {out_dir}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Configs: {configs}")
    logger.info(f"Grid: ctx={ctx_list} × bs={bs_list}")
    logger.info(f"Mock power: {mock_power}")

    status_path = f"{out_dir}/status.md"
    with open(status_path, "w") as f:
        f.write(f"# Phase 6B Stage 1 Jetson grid 进度\n\n")
        f.write(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"模型：{args.model}\n")
        f.write(f"Grid：{len(configs)} configs × {len(ctx_list)} ctx × {len(bs_list)} bs = {len(configs) * len(ctx_list) * len(bs_list)} cells\n\n")
        f.write("## 进度（渐进顺序：先小 ctx/bs，后大）\n\n")

    model_dir = f"{out_dir}/{args.model}"
    os.makedirs(model_dir, exist_ok=True)

    # 渐进顺序：bs 升序 + ctx 升序，先轻量后重量
    cells = [(c, ctx, bs) for bs in sorted(bs_list) for ctx in sorted(ctx_list) for c in configs]
    spawn = mp.get_context("spawn")
    all_results = {}

    for config_key, ctx, bs in cells:
        cell_id = f"{config_key}__bs{bs}_ctx{ctx}"
        cell_out = f"{model_dir}/{cell_id}.json"

        # OOM 预判（防御 2）
        kv_gb = estimate_kv_memory_gb(args.model, config_key, ctx, bs)
        if kv_gb > args.max_kv_gb:
            logger.warning(f"⏭ skip predicted OOM: {cell_id}  KV={kv_gb:.1f} GB > {args.max_kv_gb} GB")
            cell_data = {
                "model_key": args.model, "config_key": config_key,
                "ctx": ctx, "bs": bs,
                "skipped": f"predicted OOM (KV={kv_gb:.1f} GB)"
            }
            all_results[cell_id] = cell_data
            with open(cell_out, "w") as f:
                json.dump(cell_data, f, indent=2)
            append_status(status_path,
                          f"- [{datetime.now().strftime('%H:%M:%S')}] {cell_id} → SKIP-PRED-OOM (KV={kv_gb:.1f} GB)")
            continue

        # Qwen2 + HQQ 已知崩溃
        if args.model == "qwen2-7b" and config_key == "awq_hqq_int2":
            cell_data = {"skipped": "HQQ Qwen2 已知崩溃"}
            all_results[cell_id] = cell_data
            with open(cell_out, "w") as f:
                json.dump(cell_data, f, indent=2)
            append_status(status_path,
                          f"- [{datetime.now().strftime('%H:%M:%S')}] {cell_id} → SKIP-HQQ-Qwen2")
            continue

        t0 = datetime.now()
        logger.info(f"\n{'='*70}\n[{cell_id}] cold-start subprocess (KV est={kv_gb:.1f} GB)\n{'='*70}")

        p = spawn.Process(
            target=_worker_run_cell,
            args=(args.model, config_key, ctx, bs,
                  args.gen_length, n_runs, args.n_warmup, mock_power, cell_out),
        )
        p.start()
        p.join()
        elapsed = (datetime.now() - t0).total_seconds()

        try:
            with open(cell_out) as f:
                cell_data = json.load(f)
        except FileNotFoundError:
            cell_data = {"error": "subprocess crashed without dumping json"}

        all_results[cell_id] = cell_data

        # 状态判断
        if "error" in cell_data:
            status = f"ERROR ({cell_data['error'][:60]})"
        else:
            res = cell_data.get("result", {}).get(str(ctx), {})
            if isinstance(res, dict) and res.get("status") == "ok":
                tps = res.get("decode_tps", {}).get("mean", 0)
                pwr = res.get("power_W", {}).get("mean", 0)
                ept = res.get("energy_per_token_mJ", 0)
                peak = res.get("peak_memory_mb", {}).get("mean", 0)
                status = f"OK tps={tps:.2f} pwr={pwr:.1f}W ept={ept:.1f}mJ peak={peak:.0f}MB"
            elif isinstance(res, dict) and res.get("status") == "oom":
                status = "OOM"
            else:
                status = f"UNKNOWN ({res})"

        append_status(status_path,
                      f"- [{datetime.now().strftime('%H:%M:%S')}] {cell_id} → {status} ({elapsed:.0f}s)")
        logger.info(f"  → {status} ({elapsed:.0f}s)")

        # 增量保存全局
        with open(f"{out_dir}/all_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

    # comparison.md
    build_comparison_md(args.model, configs, ctx_list, bs_list, all_results, out_dir)

    append_status(status_path, f"\n## 完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\nALL DONE\n")
    logger.info(f"\n✓ 完成：{out_dir}/")


def build_comparison_md(model_key, configs, ctx_list, bs_list, all_results, out_dir):
    """生成 6B.1 vs 6A.17 4090 对比 markdown。"""
    ml = MODEL_CFGS[model_key]["label"]
    lines = [
        f"# Phase 6B.1 Jetson Grid vs 4090 (Phase 6A.17) — {ml}",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> Jetson AGX Orin 64GB vs RTX 4090 24GB",
        "",
        "## tps + power 对比",
        "",
        "| Config | (ctx, bs) | 4090 tps | **Jetson tps** | Jetson power (W) | Jetson energy/tok (mJ) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    # 加载 4090 数据
    try:
        with open("results/phase6a17_system_full_grid_20260428_1557/all_results.json") as f:
            ref_4090 = json.load(f)
    except Exception:
        ref_4090 = {}

    # 也加载 6A.17b 修正数据（覆盖 OOM 边界）
    try:
        with open("results/phase6a17b_oom_boundary_rerun_gpu1_20260428_2014/all_results.json") as f:
            ref_4090b = json.load(f)
    except Exception:
        ref_4090b = {}

    for c in configs:
        for bs in sorted(bs_list):
            for ctx in sorted(ctx_list):
                cell_id = f"{c}__bs{bs}_ctx{ctx}"
                cell_data = all_results.get(cell_id, {})

                # Jetson tps
                if "skipped" in cell_data:
                    j_tps = "SKIP"
                    j_pwr = "—"
                    j_ept = "—"
                elif "error" in cell_data:
                    j_tps = "ERR"
                    j_pwr = "—"
                    j_ept = "—"
                else:
                    res = cell_data.get("result", {}).get(str(ctx), {})
                    if res.get("status") == "ok":
                        j_tps = f"{res.get('decode_tps', {}).get('mean', 0):.2f}"
                        j_pwr = f"{res.get('power_W', {}).get('mean', 0):.1f}"
                        j_ept = f"{res.get('energy_per_token_mJ', 0):.2f}"
                    elif res.get("status") == "oom":
                        j_tps = "OOM"
                        j_pwr = "—"
                        j_ept = "—"
                    else:
                        j_tps = "—"
                        j_pwr = "—"
                        j_ept = "—"

                # 4090 tps（先查 6A.17b override，再查 6A.17）
                ref_cell = ref_4090b.get(c, {})  # 6A.17b 是 cell-level 不是 nested
                if ref_cell:
                    r_res = ref_cell.get("result", {}).get(str(ctx), {})
                else:
                    r_res = ref_4090.get(ml, {}).get(c, {}).get(str(bs), {}).get(str(ctx), {})

                if isinstance(r_res, dict) and r_res.get("status") == "ok":
                    r_tps = f"{r_res.get('decode_tps', {}).get('mean', 0):.2f}"
                elif isinstance(r_res, dict) and r_res.get("status") in ("oom", "error"):
                    r_tps = "OOM"
                else:
                    r_tps = "—"

                lines.append(f"| {c} | ({ctx}, {bs}) | {r_tps} | **{j_tps}** | {j_pwr} | {j_ept} |")

    lines += [
        "",
        "## 解读",
        "",
        "- 4090 vs Jetson tps 比例：通常 5-10×（Jetson 慢，但能耗低 ~10×）",
        "- Triton 内部 nbits 差距：4090 ≤ 5%，**Jetson 预期更大**（带宽限制紧）",
        "- vs HQQ 加速比：见 RESULTS_OVERVIEW.md 详细分析",
        "",
        "详见 `RESULTS_OVERVIEW.md` 综合解读。",
        "",
    ]

    with open(f"{out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
