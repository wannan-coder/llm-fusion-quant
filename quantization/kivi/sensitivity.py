"""
Per-layer KV cache 量化灵敏度分析。

对每个 transformer 层，在校准数据集上计算 K/V cache 被 INT2 和 INT4 量化后的重建误差（MSE）。
误差比 ratio = MSE_int2 / MSE_int4 越大，该层对量化越敏感，越应使用 INT4 保精度。

设计
----
- 通过 register_forward_hook 捕获每层 k_proj / v_proj 的线性层输出（FP16，无 RoPE）
- 在 hook 内即时计算量化误差（running sum），不缓存大张量，内存开销 O(单样本)
- 使用 HQQ Quantizer（与 QuantizedCache 内部一致），axis=0, group_size=64
- 基于 FP16 模型运行（不含权重量化误差），得到更干净的灵敏度信号

输入
----
model          : FP16 PreTrainedModel（已在 GPU 上）
tokenizer      : tokenizer
dataset_texts  : list[str]，校准文本（wikitext-2 train）
num_samples    : 校准样本数，默认 128
seq_len        : 每样本 token 数，默认 512
axis           : HQQ 量化轴（默认 0，与 KV2 配置一致）
group_size     : HQQ 分组大小（默认 64）

输出（run_sensitivity_analysis 返回值）
----
dict { layer_idx: {
    "k_mse_int2": float,
    "k_mse_int4": float,
    "v_mse_int2": float,
    "v_mse_int4": float,
    "sensitivity_ratio": float,   # (k_int2+v_int2) / (k_int4+v_int4), 越大越敏感
} }

输出（assign_precision 返回值）
----
dict { layer_idx: int }  — 每层的 nbits（2 或 4）
"""

import logging
from collections import defaultdict

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 量化误差计算
# ---------------------------------------------------------------------------

def _quant_mse(tensor: torch.Tensor, nbits: int, axis: int = 0, group_size: int = 64) -> float:
    """
    计算量化重建误差 MSE = mean( (tensor - dequant(quant(tensor)))^2 )。

    参数
    ----
    tensor     : [N, D] float tensor，在 GPU 上
    nbits      : 量化位宽（2 或 4）
    axis       : HQQ 量化轴（0 或 1）
    group_size : 每组共享 scale/zero

    返回
    ----
    float，MSE 均值
    """
    from hqq.core.quantize import Quantizer
    t = tensor.float()
    qtensor, meta = Quantizer.quantize(t, nbits=nbits, axis=axis, group_size=group_size)
    recon = Quantizer.dequantize(qtensor, meta)
    return float(((t - recon) ** 2).mean().item())


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def run_sensitivity_analysis(
    model,
    tokenizer,
    dataset_texts: list,
    num_samples: int = 128,
    seq_len: int = 512,
    axis: int = 0,
    group_size: int = 64,
) -> dict:
    """
    在校准数据上计算每层 KV cache 对 INT2 / INT4 量化的灵敏度。

    参数见模块顶部文档。
    """
    n_kv_heads = model.config.num_key_value_heads
    head_dim   = model.config.hidden_size // model.config.num_attention_heads
    num_layers = model.config.num_hidden_layers
    device     = next(model.parameters()).device

    logger.info(
        f"[Sensitivity] 模型: {num_layers} 层, kv_heads={n_kv_heads}, head_dim={head_dim}"
    )

    # 准备校准 token 序列
    texts = "\n\n".join(dataset_texts)
    tokens = tokenizer(texts, return_tensors="pt")["input_ids"][0]
    samples = []
    for i in range(num_samples):
        start = i * seq_len
        end   = start + seq_len
        if end > len(tokens):
            break
        samples.append(tokens[start:end].unsqueeze(0).to(device))  # [1, seq_len]
    if not samples:
        raise ValueError(f"校准数据不足，需要至少 {seq_len} tokens")
    logger.info(f"[Sensitivity] 校准样本: {len(samples)} × {seq_len} tokens")

    # Running accumulators (per-layer running sum)
    k_mse2 = defaultdict(float)
    k_mse4 = defaultdict(float)
    v_mse2 = defaultdict(float)
    v_mse4 = defaultdict(float)
    sample_count = defaultdict(int)

    # Hook 工厂：在 k_proj / v_proj 输出上即时计算量化 MSE
    def _make_k_hook(layer_idx: int):
        def hook(module, inp, out):
            # out: [B, T, n_kv_heads * head_dim]
            with torch.no_grad():
                t = out.detach().float()
                B, T, _ = t.shape
                # reshape → [B * n_kv_heads, T * head_dim]
                t_2d = (
                    t.view(B, T, n_kv_heads, head_dim)
                    .permute(0, 2, 1, 3)
                    .reshape(B * n_kv_heads, T * head_dim)
                )
                k_mse2[layer_idx] += _quant_mse(t_2d, nbits=2, axis=axis, group_size=group_size)
                k_mse4[layer_idx] += _quant_mse(t_2d, nbits=4, axis=axis, group_size=group_size)
                sample_count[layer_idx] += 1
        return hook

    def _make_v_hook(layer_idx: int):
        def hook(module, inp, out):
            with torch.no_grad():
                t = out.detach().float()
                B, T, _ = t.shape
                t_2d = (
                    t.view(B, T, n_kv_heads, head_dim)
                    .permute(0, 2, 1, 3)
                    .reshape(B * n_kv_heads, T * head_dim)
                )
                v_mse2[layer_idx] += _quant_mse(t_2d, nbits=2, axis=axis, group_size=group_size)
                v_mse4[layer_idx] += _quant_mse(t_2d, nbits=4, axis=axis, group_size=group_size)
        return hook

    # 注册 hooks
    hooks = []
    for i in range(num_layers):
        attn = model.model.layers[i].self_attn
        hooks.append(attn.k_proj.register_forward_hook(_make_k_hook(i)))
        hooks.append(attn.v_proj.register_forward_hook(_make_v_hook(i)))

    # 前向传播（teacher-forcing，不使用 KV cache）
    model.eval()
    with torch.no_grad():
        for i, sample in enumerate(samples):
            if (i + 1) % 32 == 0 or i == 0:
                logger.info(f"[Sensitivity] 校准进度: {i+1}/{len(samples)}")
            model(sample)

    # 移除 hooks
    for h in hooks:
        h.remove()

    # 计算均值并汇总结果
    results = {}
    for layer_idx in range(num_layers):
        n = max(sample_count[layer_idx], 1)
        km2 = k_mse2[layer_idx] / n
        km4 = k_mse4[layer_idx] / n
        vm2 = v_mse2[layer_idx] / n
        vm4 = v_mse4[layer_idx] / n
        combined2 = km2 + vm2
        combined4 = km4 + vm4
        ratio = combined2 / combined4 if combined4 > 1e-12 else float("inf")

        results[layer_idx] = {
            "k_mse_int2":        round(km2,   8),
            "k_mse_int4":        round(km4,   8),
            "v_mse_int2":        round(vm2,   8),
            "v_mse_int4":        round(vm4,   8),
            "sensitivity_ratio": round(ratio, 4),
        }
        logger.info(
            f"  Layer {layer_idx:2d}:  "
            f"K int2={km2:.5f} int4={km4:.6f}  "
            f"V int2={vm2:.5f} int4={vm4:.6f}  "
            f"ratio={ratio:.2f}"
        )

    return results


# ---------------------------------------------------------------------------
# 精度分配
# ---------------------------------------------------------------------------

def assign_precision(
    sensitivity: dict,
    target_bits: float = 2.5,
    nbits_low: int = 2,
    nbits_high: int = 4,
) -> dict:
    """
    根据灵敏度排名将每层分配 nbits_high 或 nbits_low，使均值等于 target_bits。

    分配逻辑：sensitivity_ratio 最高的 n_high 层用 nbits_high，其余用 nbits_low。

    参数
    ----
    sensitivity : run_sensitivity_analysis() 的返回值
    target_bits : 目标平均比特数（如 2.5 = 7 个 INT4 + 21 个 INT2，共 28 层）
    nbits_low   : 鲁棒层精度（默认 2）
    nbits_high  : 敏感层精度（默认 4）

    返回
    ----
    dict { layer_idx: nbits }
    """
    n_layers = len(sensitivity)
    # n_high * nbits_high + (n_layers - n_high) * nbits_low = n_layers * target_bits
    # => n_high = n_layers * (target_bits - nbits_low) / (nbits_high - nbits_low)
    n_high = round(n_layers * (target_bits - nbits_low) / (nbits_high - nbits_low))
    n_high = max(0, min(n_high, n_layers))

    sorted_layers = sorted(
        sensitivity.keys(),
        key=lambda i: sensitivity[i]["sensitivity_ratio"],
        reverse=True,
    )
    high_set = set(sorted_layers[:n_high])

    layer_precision_map = {
        idx: (nbits_high if idx in high_set else nbits_low)
        for idx in sensitivity
    }

    actual_avg = sum(layer_precision_map.values()) / n_layers
    logger.info(
        f"[Assign] target={target_bits:.1f} bit → "
        f"n_high={n_high}×INT{nbits_high} + {n_layers-n_high}×INT{nbits_low}  "
        f"actual_avg={actual_avg:.3f} bit"
    )
    logger.info(f"[Assign] INT{nbits_high} 层（最敏感）: {sorted(high_set)}")

    return layer_precision_map
