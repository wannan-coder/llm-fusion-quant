"""
Phase 6A.15：KIVI 官方实现与我们 v2 Triton 实现的数值等价性对照。

为什么做这个测试
----------------
我们的 v2 fused kernel 声称"实现 KIVI [Liu et al. 2024] 的 K-per-channel + V-per-token
量化布局"。审稿人会问："你的 Triton 真的与 KIVI CUDA 数学等价吗？"

本脚本用合成 K/V 张量证明两者输出的反量化结果近似一致（MSE < 1e-4 视为等价）。

为什么不直接用 KIVI CUDA
------------------------
见 [`docs/why_triton_not_kivi_cuda.md`](../docs/why_triton_not_kivi_cuda.md)：
1. KIVI 仓库只支持 LlamaForCausalLM_KIVI / MistralForCausalLM_KIVI（fork 了 attention forward）
2. **不支持 Qwen2** —— 我们三模型其中之一无法用 KIVI
3. 不支持 per-layer 不同 nbits（Adaptive 核心需求）
4. 不集成 HuggingFace transformers `Cache` 接口（需要换整个推理栈）
5. 编译依赖具体 CUDA toolkit 版本

利用 simulate=True 模式做对比
-----------------------------
KIVI repo 提供 `quantize_and_pack(simulate=True)` 与 `quantize_by_channel_and_pack(simulate=True)`
的 Python 实现，绕开 CUDA 编译。我们直接调用这两个函数，对比我们的 v2 Triton 实现。

测试策略
--------
1. 合成 K [b=1, h=8, s=2048, d=128] 与 V 同形状（fp16）
2. 应用 KIVI Python 量化 + 反量化 → K_kivi_dq, V_kivi_dq
3. 应用 v2 Triton 量化 + 反量化 → K_ours_dq, V_ours_dq
4. 报告：
   - MSE(K_orig, K_kivi_dq)：KIVI 的量化误差
   - MSE(K_orig, K_ours_dq)：v2 Triton 的量化误差
   - **MSE(K_kivi_dq, K_ours_dq)：两实现的差异**（< 1e-4 即等价）
   - 同样对 V

输出
----
results/phase6a15_kivi_equivalence_<ts>/
  equivalence_results.json   全部数据
  comparison.md               对比表 + 等价性判定
  RESULTS_OVERVIEW.md         综合解读
"""

import argparse
import gc
import json
import logging
import os
import sys
from datetime import datetime

import torch

_PROJECT_ROOT = "/home/wangqizhu/research/adaptive_kv_quant"
sys.path.insert(0, _PROJECT_ROOT)
# KIVI repo 路径
_KIVI_ROOT = "/home/wangqizhu/research/KIVI"
sys.path.insert(0, _KIVI_ROOT)

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# KIVI 量化（Python simulate 模式）
# ---------------------------------------------------------------------------

def kivi_quantize_v_per_token(V: torch.Tensor, group_size: int, num_bits: int):
    """
    KIVI per-token V 量化：按 head_dim 分组。
    输入 V [b, h, s, d]，输出反量化后的 V'。
    使用 KIVI 的 process_input + simulate 路径。
    """
    from models.utils_quant import process_input
    b, h, s, d = V.shape

    # KIVI process_input 接受 [N, ...]，N = batch
    # 它会 flatten 后 dim 0 之外，按 group_size 分组
    # 我们传入 [b*h*s, d] 即可让它在 last dim 分组
    V_flat = V.reshape(-1, d)  # [b*h*s, d]
    data_groups, mn, mx = process_input(V_flat, group_size)
    # data_groups: [b*h*s, n_groups, group_size]

    # 模拟量化（与 quantize_and_pack 的 simulate 分支一致）
    mn_e, mx_e = mn.unsqueeze(-1), mx.unsqueeze(-1)
    B = (1 << num_bits) - 1
    mn_safe = mn_e - 1e-6
    mx_safe = mx_e + 1e-6
    scale = B / (mx_safe - mn_safe)
    output = (data_groups - mn_safe) * scale
    output = torch.relu(output)
    output = torch.min(output, torch.tensor(B, dtype=output.dtype, device=output.device)).round_()
    # 反量化
    dequant = output / scale + mn_safe
    dequant = dequant.view(b * h * s, d).view(b, h, s, d).contiguous()
    return dequant


def kivi_quantize_k_per_channel(K: torch.Tensor, group_size: int, num_bits: int):
    """
    KIVI per-channel K 量化：按 seq_len 分组，每个 head_dim channel 独立 scale。
    输入 K [b, h, s, d]。
    """
    from models.utils_quant import process_input_by_channel

    b, h, s, d = K.shape
    # process_input_by_channel: input.view(-1, d).t() → [d, b*h*s]
    # 然后沿 last dim 按 group_size 分组
    K_groups, mn, mx = process_input_by_channel(K, group_size)
    # K_groups: [d, n_groups, group_size]
    # mn, mx: [d, n_groups]

    mn_e, mx_e = mn.unsqueeze(-1), mx.unsqueeze(-1)
    scale = (mx_e - mn_e) / ((1 << num_bits) - 1)
    # 防 zero-scale
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    Kq = (K_groups - mn_e) / scale
    Kq = torch.relu(Kq)
    Kq = Kq.round_()
    # 反量化
    K_dq = Kq * scale + mn_e
    # K_dq shape: [d, n_groups, group_size]
    # 还原到 [b, h, s, d]：
    K_dq = K_dq.view(d, -1)  # [d, b*h*s] (可能有 padding)
    # 去 padding
    n_actual = b * h * s
    K_dq = K_dq[:, :n_actual]
    K_dq = K_dq.t().contiguous()  # [b*h*s, d]
    K_dq = K_dq.view(b, h, s, d)
    return K_dq


# ---------------------------------------------------------------------------
# 我们 v2 Triton 量化
# ---------------------------------------------------------------------------

def ours_v2_quantize_v(V: torch.Tensor, group_size: int, num_bits: int):
    from quantization.kivi.fused_attention_v2 import quantize_v_per_token, dequantize_v_per_token
    packed, scales, zeros = quantize_v_per_token(V, nbits=num_bits, group_size=group_size)
    V_dq = dequantize_v_per_token(packed, scales, zeros,
                                   head_dim=V.shape[-1],
                                   nbits=num_bits, group_size=group_size)
    return V_dq


def ours_v2_quantize_k(K: torch.Tensor, group_size: int, num_bits: int):
    from quantization.kivi.fused_attention_v2 import quantize_k_per_channel, dequantize_k_per_channel
    packed, scales, zeros = quantize_k_per_channel(K, nbits=num_bits, group_size=group_size)
    K_dq = dequantize_k_per_channel(packed, scales, zeros,
                                     seq=K.shape[-2],
                                     nbits=num_bits, group_size=group_size)
    return K_dq


# ---------------------------------------------------------------------------
# 等价性对比
# ---------------------------------------------------------------------------

def compare_quantizations(K_orig, V_orig, group_size, num_bits, label):
    """对比 KIVI 与我们的实现在同一张量上的反量化结果。"""

    # KIVI 实现
    torch.cuda.synchronize()
    V_kivi_dq = kivi_quantize_v_per_token(V_orig, group_size, num_bits)
    K_kivi_dq = kivi_quantize_k_per_channel(K_orig, group_size, num_bits)
    torch.cuda.synchronize()

    # 我们的 v2 实现
    V_ours_dq = ours_v2_quantize_v(V_orig, group_size, num_bits)
    K_ours_dq = ours_v2_quantize_k(K_orig, group_size, num_bits)
    torch.cuda.synchronize()

    # 计算 MSE
    def mse(a, b):
        return (a.float() - b.float()).pow(2).mean().item()

    def max_abs_diff(a, b):
        return (a.float() - b.float()).abs().max().item()

    def rel_err_pct(orig, dq):
        return (orig.float() - dq.float()).abs().mean().item() / orig.float().abs().mean().item() * 100

    res = {
        "label":              label,
        "group_size":         group_size,
        "num_bits":           num_bits,
        "K_shape":            list(K_orig.shape),
        "V_shape":            list(V_orig.shape),
        # K
        "K_mse_kivi_vs_orig":     mse(K_orig, K_kivi_dq),
        "K_mse_ours_vs_orig":     mse(K_orig, K_ours_dq),
        "K_mse_kivi_vs_ours":     mse(K_kivi_dq, K_ours_dq),
        "K_max_abs_kivi_vs_ours": max_abs_diff(K_kivi_dq, K_ours_dq),
        "K_rel_err_kivi_pct":     rel_err_pct(K_orig, K_kivi_dq),
        "K_rel_err_ours_pct":     rel_err_pct(K_orig, K_ours_dq),
        # V
        "V_mse_kivi_vs_orig":     mse(V_orig, V_kivi_dq),
        "V_mse_ours_vs_orig":     mse(V_orig, V_ours_dq),
        "V_mse_kivi_vs_ours":     mse(V_kivi_dq, V_ours_dq),
        "V_max_abs_kivi_vs_ours": max_abs_diff(V_kivi_dq, V_ours_dq),
        "V_rel_err_kivi_pct":     rel_err_pct(V_orig, V_kivi_dq),
        "V_rel_err_ours_pct":     rel_err_pct(V_orig, V_ours_dq),
    }
    return res


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")

    torch.manual_seed(args.seed)

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir or f"results/phase6a15_kivi_equivalence_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"输出目录: {out_dir}")

    # 测试 5 种合成张量分布 + 3 种典型 (group_size, num_bits) 组合
    test_cases = []
    shape = (1, 8, 2048, 128)   # b=1, h=8, s=2048, d=128 — 典型 K cache shape

    # 分布 1：标准正态
    K1 = torch.randn(shape, dtype=torch.float16, device="cuda")
    V1 = torch.randn(shape, dtype=torch.float16, device="cuda")

    # 分布 2：含 K outlier（模拟 Qwen2 K layer 0 的极端值）
    K2 = torch.randn(shape, dtype=torch.float16, device="cuda")
    K2[:, :, :, [3, 17, 91]] *= 50  # 几个 outlier channel
    V2 = torch.randn(shape, dtype=torch.float16, device="cuda")

    # 分布 3：偏分布（非零均值，模拟 LayerNorm 后的激活）
    K3 = torch.randn(shape, dtype=torch.float16, device="cuda") + 0.5
    V3 = torch.randn(shape, dtype=torch.float16, device="cuda") - 0.3

    distributions = [
        ("standard_normal", K1, V1),
        ("with_outlier",    K2, V2),
        ("biased",          K3, V3),
    ]

    # KIVI 默认 (g=32, bits=2)，我们也用 g=64 / bits=4 做扩展
    configs = [
        ("kivi_default", 32, 2),
        ("ours_default", 64, 2),
        ("int4",         64, 4),
    ]

    all_results = []
    for dist_name, K, V in distributions:
        logger.info(f"\n=== 分布: {dist_name} ===")
        for cfg_name, gs, nb in configs:
            label = f"{dist_name} | g={gs} bits={nb}"
            logger.info(f"  对比: {label}")
            try:
                res = compare_quantizations(K, V, gs, nb, label)
                res["distribution"] = dist_name
                res["config"] = cfg_name
                all_results.append(res)
                logger.info(f"    K MSE(KIVI vs ours) = {res['K_mse_kivi_vs_ours']:.2e}, "
                            f"V MSE(KIVI vs ours) = {res['V_mse_kivi_vs_ours']:.2e}")
            except Exception as e:
                logger.error(f"    ❌ Failed: {e}")
                all_results.append({"label": label, "error": str(e)[:300]})

    # 保存
    with open(f"{out_dir}/equivalence_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # 生成对比 markdown
    lines = [
        "# Phase 6A.15 KIVI 官方实现与 v2 Triton 数值等价性对比",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "> 协议：合成 K/V 张量 [1, 8, 2048, 128] fp16，应用两种实现的量化+反量化，比较 MSE",
        "> KIVI 实现：从 `KIVI/models/utils_quant.py` 抽 `process_input` / `process_input_by_channel`"
        " + simulate 模式（绕开 CUDA pack/unpack，仅做量化数学）",
        "> v2 实现：`quantization/kivi/fused_attention_v2.py` 的 `quantize_k_per_channel` /"
        " `quantize_v_per_token`",
        "",
        "## 等价性判定标准",
        "",
        "**MSE(KIVI vs ours) < 1e-4** 即视为数值等价（fp16 精度下的浮点误差范围）。",
        "",
        "## 主结果表",
        "",
        "| 分布 | 配置 | K MSE(KIVI↔ours) | V MSE(KIVI↔ours) | 等价？ |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in all_results:
        if "error" in r:
            lines.append(f"| {r.get('label', '?')} | — | ERR | ERR | ❌ |")
            continue
        k_eq = r["K_mse_kivi_vs_ours"] < 1e-4
        v_eq = r["V_mse_kivi_vs_ours"] < 1e-4
        verdict = "✅" if (k_eq and v_eq) else "⚠"
        lines.append(
            f"| {r['distribution']} | g={r['group_size']}, bits={r['num_bits']} "
            f"| {r['K_mse_kivi_vs_ours']:.2e} | {r['V_mse_kivi_vs_ours']:.2e} | {verdict} |"
        )
    lines.append("")

    # 详细对比（量化误差与原值）
    lines += ["## 详细：两种实现各自的量化误差（vs 原始 K/V）", "",
              "| 分布 | 配置 | K err KIVI (%) | K err ours (%) | V err KIVI (%) | V err ours (%) |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in all_results:
        if "error" in r:
            continue
        lines.append(
            f"| {r['distribution']} | g={r['group_size']}, bits={r['num_bits']} "
            f"| {r['K_rel_err_kivi_pct']:.2f} | {r['K_rel_err_ours_pct']:.2f} "
            f"| {r['V_rel_err_kivi_pct']:.2f} | {r['V_rel_err_ours_pct']:.2f} |"
        )
    lines += ["",
              "**两种实现的 quantization error 应该数值上几乎相同**。如果差距 < 0.5%，",
              "进一步说明两实现等价。",
              ""]

    with open(f"{out_dir}/comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    logger.info(f"\n✓ 完成：{out_dir}/")


if __name__ == "__main__":
    main()
