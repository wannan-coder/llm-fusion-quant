"""
Phase 6A.10：PLAN_v2 主线 4 件事 overnight 流水线（含第二/第三模型扩展）。

7 个 Phase（A 不需要 GPU，B/C/D Qwen2-7B，E/F Llama，G 总结）：
  A. Pareto 散点图（从 6A.5b + 6A.8b 现成数据）
  B. 多 ctx PPL 扫描（Qwen2-7B）
  C. Adaptive 位宽消融（Qwen2-7B）
  D. Kernel time breakdown（Qwen2-7B）
  E. Llama2-7B：AWQ 量化 + 敏感度 + 6A.5b + 6A.8b + 多 ctx PPL
  F. Llama-3-8B：AWQ 量化 + 敏感度 + 6A.5b + 6A.8b + 多 ctx PPL
  G. 综合 RESULTS_OVERVIEW_v2.md

每个 phase 失败不影响后续。STATUS.md 实时更新。
全部走 subprocess，与已有脚本解耦。

输出根目录：results/phase6a10_planv2_overnight_<ts>/
  STATUS.md            实时进度
  pareto/              Phase A
  multi_ctx_ppl_qwen2-7b/                Phase B
  bitwidth_ablation_qwen2-7b/            Phase C
  kernel_breakdown_qwen2-7b/             Phase D
  llama2-7b/{sensitivity,system,ppl,multi_ctx_ppl}/   Phase E
  llama-3-8b/{sensitivity,system,ppl,multi_ctx_ppl}/  Phase F
  RESULTS_OVERVIEW_v2.md                              Phase G
  logs/<phase>.log     每个 phase 的完整输出

后台运行：
  CUDA_VISIBLE_DEVICES=0 nohup python experiments/step6a10_planv2_overnight.py \\
      > logs/overnight.log 2>&1 &
  tail -f results/phase6a10_planv2_overnight_*/STATUS.md
"""

import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime

ROOT = "/home/wangqizhu/research/adaptive_kv_quant"
PYTHON = f"{ROOT}/venv/bin/python"

QWEN2_AWQ = f"{ROOT}/models/qwen2-7b-awq"
QWEN2_FP16 = f"{ROOT}/models/qwen2-7b"
QWEN2_PMAP = f"{ROOT}/results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json"
QWEN2_SENS = f"{ROOT}/results/sensitivity_qwen2-7b_single_20260422_1433/sensitivity.json"

LLAMA2_FP16 = f"{ROOT}/models/llama-2-7b"
LLAMA3_FP16 = f"{ROOT}/models/llama-3-8b"

TS = datetime.now().strftime("%Y%m%d_%H%M")
OUT = f"{ROOT}/results/phase6a10_planv2_overnight_{TS}"
LOG_DIR = f"{OUT}/logs"
STATUS = f"{OUT}/STATUS.md"

os.makedirs(OUT, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def update_status(phase: str, state: str, msg: str = ""):
    """Append a status line and write back to STATUS.md."""
    now = datetime.now().strftime("%H:%M:%S")
    line = f"- [{now}] **{phase}**: {state}"
    if msg:
        line += f" — {msg}"
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def run_subprocess(cmd: list, log_name: str, env_extra: dict = None) -> tuple:
    """Run subprocess, capture to log file. Return (returncode, last_lines)."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
    if env_extra:
        env.update(env_extra)
    log_path = f"{LOG_DIR}/{log_name}.log"
    print(f"  [run] {' '.join(cmd)} → {log_path}", flush=True)
    with open(log_path, "w") as f:
        f.write(f"# CMD: {' '.join(cmd)}\n# START: {datetime.now()}\n\n")
        f.flush()
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                              env=env, cwd=ROOT)
    # Read last 30 lines
    with open(log_path) as f:
        lines = f.readlines()
    last = "".join(lines[-30:])
    return proc.returncode, last


# ------------------------------- Phase A -------------------------------------

def phase_a_pareto():
    out_dir = f"{OUT}/pareto"
    rc, _ = run_subprocess(
        [PYTHON, f"{ROOT}/experiments/step6a10a_pareto_plot.py",
         "--out_dir", out_dir, "--ctx", "2048"],
        "phase_a_pareto",
    )
    if rc != 0:
        raise RuntimeError(f"Pareto 出图失败 rc={rc}")
    return out_dir


# ------------------------------- Phase B -------------------------------------

def phase_b_multi_ctx_qwen2():
    out_dir = f"{OUT}/multi_ctx_ppl_qwen2-7b"
    rc, _ = run_subprocess(
        [PYTHON, f"{ROOT}/experiments/step6a10b_multi_ctx_ppl.py",
         "--awq_model", QWEN2_AWQ,
         "--precision_map_file", QWEN2_PMAP,
         "--out_dir", out_dir,
         "--prefix_lens", "512,1024,2048,4096",
         "--eval_len", "128",
         "--n_samples", "10",
         "--model_label", "qwen2-7b"],
        "phase_b_multi_ctx_qwen2",
    )
    if rc != 0:
        raise RuntimeError(f"Phase B 失败 rc={rc}")
    return out_dir


# ------------------------------- Phase C -------------------------------------

def phase_c_bitwidth_qwen2():
    out_dir = f"{OUT}/bitwidth_ablation_qwen2-7b"
    rc, _ = run_subprocess(
        [PYTHON, f"{ROOT}/experiments/step6a10c_bitwidth_ablation.py",
         "--awq_model", QWEN2_AWQ,
         "--sensitivity_file", QWEN2_SENS,
         "--out_dir", out_dir,
         "--int4_counts", "0,4,7,12",
         "--total_layers", "28",
         "--prefix_len", "1024", "--eval_len", "128", "--n_samples", "15",
         "--model_label", "qwen2-7b"],
        "phase_c_bitwidth_qwen2",
    )
    if rc != 0:
        raise RuntimeError(f"Phase C 失败 rc={rc}")
    return out_dir


# ------------------------------- Phase D -------------------------------------

def phase_d_kernel_breakdown_qwen2():
    out_dir = f"{OUT}/kernel_breakdown_qwen2-7b"
    rc, _ = run_subprocess(
        [PYTHON, f"{ROOT}/experiments/step6a10d_kernel_breakdown.py",
         "--awq_model", QWEN2_AWQ,
         "--precision_map_file", QWEN2_PMAP,
         "--out_dir", out_dir,
         "--ctx_lens", "2048,8192",
         "--gen_len", "64", "--n_runs", "3",
         "--model_label", "qwen2-7b"],
        "phase_d_kernel_breakdown_qwen2",
    )
    if rc != 0:
        raise RuntimeError(f"Phase D 失败 rc={rc}")
    return out_dir


# ------------------------------- Phase E / F: 第二、第三模型 ------------------

def write_per_model_configs(model_name: str, fp16_path: str, awq_path: str, total_layers: int):
    """为指定模型动态生成 awq.yaml 与 adaptive_kv.yaml。"""
    awq_cfg = f"""model:
  name: {model_name}-awq
  fp16_path: {fp16_path}
  awq_path:  {awq_path}
  dtype: float16
  device_map: auto

quantization:
  bits: 4
  group_size: 128
  zero_point: true
  version: "GEMM"
  calib_dataset: "wikitext"
  calib_subset: "wikitext-2-raw-v1"
  calib_split: "train"
  calib_n_samples: 128
  calib_seq_len: 512

evaluation:
  ppl:
    dataset: wikitext
    subset: wikitext-2-raw-v1
    split: test
    seq_len: 2048
    stride: 2048

  zeroshot:
    tasks: [piqa, hellaswag]
    num_fewshot: 0
    batch_size: 4

  profiling:
    context_lengths: [512, 2048, 4096]
    generation_length: 128
    n_warmup: 3
    n_runs: 5
    batch_size: 1
    fuse_layers: false

output_dir: ./results/awq_{model_name}
"""
    awq_cfg_path = f"{OUT}/configs/awq_{model_name}.yaml"
    os.makedirs(os.path.dirname(awq_cfg_path), exist_ok=True)
    with open(awq_cfg_path, "w") as f:
        f.write(awq_cfg)

    adaptive_cfg = f"""model:
  name: {model_name}-awq
  awq_path:  {awq_path}
  fp16_path: {fp16_path}
  dtype: float16

kv_quant:
  backend:          hqq
  nbits_low:        2
  nbits_high:       4
  target_bits:      2.5
  axis_key:         0
  axis_value:       0
  q_group_size:     64
  residual_length:  128

sensitivity:
  num_samples:  64
  seq_len:      512
  dataset:      wikitext
  subset:       wikitext-2-raw-v1
  split:        train

evaluation:
  ppl:
    dataset: wikitext
    subset:  wikitext-2-raw-v1
    split:   test
    seq_len: 2048
    stride:  2048
  zeroshot:
    tasks: [piqa]
    num_fewshot: 0
    batch_size: 4
  profiling:
    context_lengths:   [512, 2048, 4096, 8192]
    generation_length: 128
    n_warmup:          2
    n_runs:            5
    batch_size:        1
"""
    adaptive_cfg_path = f"{OUT}/configs/adaptive_kv_{model_name}.yaml"
    with open(adaptive_cfg_path, "w") as f:
        f.write(adaptive_cfg)
    return awq_cfg_path, adaptive_cfg_path


def phase_model_pipeline(model_name: str, fp16_path: str, total_layers: int):
    """
    第二/第三模型完整流水线：
      1. AWQ 量化（如果不存在）
      2. 敏感度分析 → precision_map_2p5bit.json
      3. 6A.5b 系统 bench
      4. 6A.8b PPL bench
      5. 多 ctx PPL
    """
    awq_path = f"{ROOT}/models/{model_name}-awq"
    model_out = f"{OUT}/{model_name}"
    os.makedirs(model_out, exist_ok=True)

    awq_cfg_path, adaptive_cfg_path = write_per_model_configs(
        model_name, fp16_path, awq_path, total_layers,
    )

    # ---- 1. AWQ 量化 ----
    if os.path.exists(f"{awq_path}/config.json"):
        update_status(f"{model_name} AWQ", "SKIP（已存在）")
    else:
        update_status(f"{model_name} AWQ", "RUNNING")
        rc, _ = run_subprocess(
            [PYTHON, f"{ROOT}/quantization/awq_quantize.py", "--config", awq_cfg_path],
            f"{model_name}_01_awq_quantize",
        )
        if rc != 0:
            raise RuntimeError(f"AWQ 量化失败 rc={rc}，跳过该模型后续 phase")
        update_status(f"{model_name} AWQ", "DONE")

    # ---- 2. 敏感度分析 ----
    sens_out = f"{model_out}/sensitivity"
    sens_done = os.path.exists(f"{sens_out}/precision_map_2p5bit.json")
    if sens_done:
        update_status(f"{model_name} sensitivity", "SKIP（已存在）")
    else:
        update_status(f"{model_name} sensitivity", "RUNNING")
        rc, _ = run_subprocess(
            [PYTHON, f"{ROOT}/experiments/step5a_kv_sensitivity.py",
             "--config", adaptive_cfg_path, "--single_gpu",
             "--num_samples", "64",   # 减少时间
             "--target_bits", "2.5",
             "--output_dir", sens_out],
            f"{model_name}_02_sensitivity",
        )
        if rc != 0:
            raise RuntimeError(f"sensitivity 失败 rc={rc}")
        update_status(f"{model_name} sensitivity", "DONE")

    # 找到生成的 precision_map（不同 sensitivity 脚本输出文件名约定不一）
    pmap = None
    for fname in ["precision_map_2p5bit.json", "precision_map_2.5bit.json"]:
        candidate = f"{sens_out}/{fname}"
        if os.path.exists(candidate):
            pmap = candidate
            break
    if not pmap:
        raise RuntimeError(f"找不到 sensitivity 输出的 precision_map，目录 {sens_out}")
    sens_file = f"{sens_out}/sensitivity.json"

    # ---- 3. 6A.5b 系统 bench（5 配置 × 4 ctx）----
    sys_out = f"{model_out}/system"
    update_status(f"{model_name} system bench", "RUNNING")
    # 修改：6A.5b 把输出目录写死，所以我们 cd 进 model_out 跑（让它 timestamp 自己）
    # 但这样不好控制。直接 patch：跑后把最新 phase6a5b_*  软链/复制到 sys_out
    # 简单办法：让 6A.5b 写 results/phase6a5b_*_<model>_<ts>，再链接
    rc, _ = run_subprocess(
        [PYTHON, f"{ROOT}/experiments/step6a5b_singlecard_v2_kivihqq.py",
         "--awq_model", awq_path,
         "--precision_map_file", pmap,
         "--ctx_lengths", "512,2048,4096,8192",
         "--n_warmup", "2", "--n_runs", "5",
         "--gen_length", "128"],
        f"{model_name}_03_system_bench",
    )
    if rc == 0:
        # 把 6A.5b 默认输出目录里最新的复制过来
        import glob, shutil
        latest = sorted(glob.glob(f"{ROOT}/results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_*"))
        if latest:
            # 注意 6A.5b 写死了 qwen2-7b 字符串，按时间挑最近一个
            src = latest[-1]
            shutil.copytree(src, sys_out, dirs_exist_ok=True)
            with open(f"{sys_out}/_source_dir.txt", "w") as f:
                f.write(f"copied from: {src}\n")
        update_status(f"{model_name} system bench", "DONE")
    else:
        update_status(f"{model_name} system bench", "FAILED", f"rc={rc}")

    # ---- 4. 6A.8b PPL bench ----
    ppl_out = f"{model_out}/ppl"
    update_status(f"{model_name} ppl bench", "RUNNING")
    rc, _ = run_subprocess(
        [PYTHON, f"{ROOT}/experiments/step6a8b_autoregressive_ppl_v2_kivihqq.py",
         "--awq_model", awq_path,
         "--precision_map_file", pmap,
         "--n_samples", "20",
         "--prefix_len", "1024", "--eval_len", "128"],
        f"{model_name}_04_ppl_bench",
    )
    if rc == 0:
        import glob, shutil
        latest = sorted(glob.glob(f"{ROOT}/results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_*"))
        if latest:
            src = latest[-1]
            shutil.copytree(src, ppl_out, dirs_exist_ok=True)
            with open(f"{ppl_out}/_source_dir.txt", "w") as f:
                f.write(f"copied from: {src}\n")
        update_status(f"{model_name} ppl bench", "DONE")
    else:
        update_status(f"{model_name} ppl bench", "FAILED", f"rc={rc}")

    # ---- 5. 多 ctx PPL ----
    multi_out = f"{model_out}/multi_ctx_ppl"
    update_status(f"{model_name} multi-ctx PPL", "RUNNING")
    rc, _ = run_subprocess(
        [PYTHON, f"{ROOT}/experiments/step6a10b_multi_ctx_ppl.py",
         "--awq_model", awq_path,
         "--precision_map_file", pmap,
         "--out_dir", multi_out,
         "--prefix_lens", "512,1024,2048",
         "--eval_len", "128",
         "--n_samples", "8",
         "--model_label", model_name],
        f"{model_name}_05_multi_ctx",
    )
    if rc == 0:
        update_status(f"{model_name} multi-ctx PPL", "DONE")
    else:
        update_status(f"{model_name} multi-ctx PPL", "FAILED", f"rc={rc}")


# ------------------------------- Phase G -------------------------------------

def phase_g_summary(phase_results: dict):
    """生成综合 summary md。"""
    md_path = f"{OUT}/RESULTS_OVERVIEW_v2.md"
    lines = [
        "# Phase 6A.10 PLAN_v2 主线 4 件事 + 第二/第三模型扩展 综合结果",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 这是接 RESULTS_OVERVIEW.md 的扩展，含本 overnight 跑出的全部新数据",
        "",
        "## 各 Phase 状态",
        "",
        "| Phase | 状态 | 说明 |",
        "| --- | --- | --- |",
    ]
    for phase, info in phase_results.items():
        state = info.get("state", "?")
        msg = info.get("msg", "")
        lines.append(f"| {phase} | {state} | {msg} |")
    lines.append("")

    lines += ["## 数据目录地图", "",
              "| Phase | 目录 | 主要内容 |", "| --- | --- | --- |"]
    items = [
        ("A Pareto",       "pareto/", "pareto_ctx2048_bs1.png + pareto_data.json"),
        ("B 多 ctx PPL Qwen2", "multi_ctx_ppl_qwen2-7b/", "PPL 矩阵 4 ctx × 4 配置"),
        ("C 位宽消融 Qwen2",   "bitwidth_ablation_qwen2-7b/", "INT4 层数 ∈ {0,4,7,12} 的 PPL"),
        ("D Kernel breakdown", "kernel_breakdown_qwen2-7b/", "decode 阶段时间分解"),
        ("E Llama2-7B",        "llama2-7b/", "{sensitivity, system, ppl, multi_ctx_ppl}"),
        ("F Llama-3-8B",       "llama-3-8b/", "{sensitivity, system, ppl, multi_ctx_ppl}"),
    ]
    for n, d, c in items:
        lines.append(f"| {n} | `{d}` | {c} |")
    lines.append("")

    # 数据快照（如果文件存在）
    lines += ["## 数据快照（详见各子目录的 RESULTS_README.md / comparison.md）",
              "", "（本 md 不内嵌全量表格，避免冗余。看具体数据请到对应目录）", ""]
    for phase, info in phase_results.items():
        if "out_dir" in info and os.path.isdir(info["out_dir"]):
            files = []
            for f in os.listdir(info["out_dir"]):
                if f.endswith(".md") or f.endswith(".png"):
                    files.append(f)
            if files:
                lines.append(f"- **{phase}**: " + ", ".join(f"`{x}`" for x in files))
    lines.append("")

    lines += ["## 下一步建议", "",
              "1. 检查 STATUS.md 的 FAILED 项，针对性修复后单独重跑该 phase",
              "2. 综合 6A.5b + 6A.8b + 本目录所有 model 的数据，更新顶层 RESULTS_OVERVIEW.md",
              "3. 准备论文初稿：核心数据 = Pareto 图 + 三模型一致的 Adaptive vs INT2 优势",
              ""]

    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return md_path


# ------------------------------- Main ----------------------------------------

def main():
    # 初始化 STATUS.md
    with open(STATUS, "w") as f:
        f.write(f"# Phase 6A.10 PLAN_v2 Overnight Status\n\n")
        f.write(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"输出根目录：`{OUT}`\n\n## 进度\n\n")
    update_status("OVERNIGHT", "STARTED", f"输出 {OUT}")

    phase_results = {}

    # ---- Phase A: Pareto plot ----
    try:
        update_status("A Pareto plot", "RUNNING")
        out = phase_a_pareto()
        phase_results["A Pareto"] = {"state": "DONE", "out_dir": out}
        update_status("A Pareto plot", "DONE")
    except Exception as e:
        phase_results["A Pareto"] = {"state": "FAILED", "msg": str(e)[:200]}
        update_status("A Pareto plot", "FAILED", str(e)[:200])
        traceback.print_exc()

    # ---- Phase B: Multi-ctx PPL Qwen2 ----
    try:
        update_status("B Multi-ctx PPL Qwen2", "RUNNING")
        out = phase_b_multi_ctx_qwen2()
        phase_results["B Multi-ctx PPL Qwen2"] = {"state": "DONE", "out_dir": out}
        update_status("B Multi-ctx PPL Qwen2", "DONE")
    except Exception as e:
        phase_results["B Multi-ctx PPL Qwen2"] = {"state": "FAILED", "msg": str(e)[:200]}
        update_status("B Multi-ctx PPL Qwen2", "FAILED", str(e)[:200])
        traceback.print_exc()

    # ---- Phase C: Bitwidth ablation Qwen2 ----
    try:
        update_status("C Bitwidth ablation Qwen2", "RUNNING")
        out = phase_c_bitwidth_qwen2()
        phase_results["C Bitwidth ablation Qwen2"] = {"state": "DONE", "out_dir": out}
        update_status("C Bitwidth ablation Qwen2", "DONE")
    except Exception as e:
        phase_results["C Bitwidth ablation Qwen2"] = {"state": "FAILED", "msg": str(e)[:200]}
        update_status("C Bitwidth ablation Qwen2", "FAILED", str(e)[:200])
        traceback.print_exc()

    # ---- Phase D: Kernel breakdown Qwen2 ----
    try:
        update_status("D Kernel breakdown Qwen2", "RUNNING")
        out = phase_d_kernel_breakdown_qwen2()
        phase_results["D Kernel breakdown Qwen2"] = {"state": "DONE", "out_dir": out}
        update_status("D Kernel breakdown Qwen2", "DONE")
    except Exception as e:
        phase_results["D Kernel breakdown Qwen2"] = {"state": "FAILED", "msg": str(e)[:200]}
        update_status("D Kernel breakdown Qwen2", "FAILED", str(e)[:200])
        traceback.print_exc()

    # ---- Phase E: Llama2-7B 完整流水线 ----
    try:
        update_status("E Llama2-7B pipeline", "RUNNING")
        phase_model_pipeline("llama-2-7b", LLAMA2_FP16, total_layers=32)
        phase_results["E Llama2-7B"] = {"state": "DONE", "out_dir": f"{OUT}/llama-2-7b"}
        update_status("E Llama2-7B pipeline", "DONE")
    except Exception as e:
        phase_results["E Llama2-7B"] = {"state": "FAILED", "msg": str(e)[:200]}
        update_status("E Llama2-7B pipeline", "FAILED", str(e)[:200])
        traceback.print_exc()

    # ---- Phase F: Llama-3-8B 完整流水线 ----
    try:
        update_status("F Llama-3-8B pipeline", "RUNNING")
        phase_model_pipeline("llama-3-8b", LLAMA3_FP16, total_layers=32)
        phase_results["F Llama-3-8B"] = {"state": "DONE", "out_dir": f"{OUT}/llama-3-8b"}
        update_status("F Llama-3-8B pipeline", "DONE")
    except Exception as e:
        phase_results["F Llama-3-8B"] = {"state": "FAILED", "msg": str(e)[:200]}
        update_status("F Llama-3-8B pipeline", "FAILED", str(e)[:200])
        traceback.print_exc()

    # ---- Phase G: Summary ----
    try:
        update_status("G Summary", "RUNNING")
        md_path = phase_g_summary(phase_results)
        phase_results["G Summary"] = {"state": "DONE", "out_dir": OUT}
        update_status("G Summary", "DONE", md_path)
    except Exception as e:
        update_status("G Summary", "FAILED", str(e)[:200])
        traceback.print_exc()

    update_status("OVERNIGHT", "FINISHED")


if __name__ == "__main__":
    main()
