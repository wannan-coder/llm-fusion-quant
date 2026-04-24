"""
单元测试：v2 K-per-channel 量化在 outlier 张量上比 v1 V-style 误差更小。

跑：
  cd ~/research/adaptive_kv_quant && source venv/bin/activate
  CUDA_VISIBLE_DEVICES=0 python tests/test_fused_attention_v2.py
"""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantization.kivi.fused_attention import quantize_kv as quantize_v1
from quantization.kivi.fused_attention import dequantize_kv as dequantize_v1
from quantization.kivi.fused_attention_v2 import (
    quantize_k_per_channel, dequantize_k_per_channel,
    KIVIStyleQuantizedKVCache,
)


def test_outlier_tensor_v1_vs_v2():
    """
    构造一个模拟 Qwen2-7B K 的张量：少数通道有极大值（max≈167），其他通道正常（max≈5）。
    比较 v1（V-style，沿 head_dim 分组）和 v2（per-channel，沿 seq 分组）的反量化误差。
    """
    torch.manual_seed(0)
    b, h, s, d = 1, 4, 256, 128  # s 必须是 group_size=64 倍数
    gs = 64

    # 正常通道：N(0, 1)
    k = torch.randn(b, h, s, d, dtype=torch.float16, device="cuda") * 1.5
    # 离群通道：第 5, 27, 91 通道在所有 token 上都很大
    outlier_channels = [5, 27, 91]
    for ch in outlier_channels:
        k[:, :, :, ch] = torch.randn(b, h, s, dtype=torch.float16, device="cuda") * 50 + 100
        # mix 一些极端值
        k[:, :, :: 17, ch] = 167.0  # 模拟 max_abs=167

    print(f"K shape={tuple(k.shape)}, dtype={k.dtype}")
    print(f"K abs max={k.abs().max().item():.2f}, mean={k.abs().mean().item():.4f}")

    # ---- v1: V-style，沿 head_dim 分组 ----
    p1, s1, z1 = quantize_v1(k, nbits=2, group_size=gs)
    k_v1_dq = dequantize_v1(p1, s1, z1, head_dim=d, nbits=2, group_size=gs)
    err_v1 = (k - k_v1_dq).abs()
    err_v1_normal = err_v1[:, :, :, [c for c in range(d) if c not in outlier_channels]]
    err_v1_outlier = err_v1[:, :, :, outlier_channels]

    # ---- v2: per-channel，沿 seq 分组 ----
    p2, s2, z2 = quantize_k_per_channel(k, nbits=2, group_size=gs)
    k_v2_dq = dequantize_k_per_channel(p2, s2, z2, seq=s, nbits=2, group_size=gs)
    err_v2 = (k - k_v2_dq).abs()
    err_v2_normal = err_v2[:, :, :, [c for c in range(d) if c not in outlier_channels]]
    err_v2_outlier = err_v2[:, :, :, outlier_channels]

    print("\n=== 反量化绝对误差（mean） ===")
    print(f"  v1 (V-style)    总体: {err_v1.mean():.4f}  正常通道: {err_v1_normal.mean():.4f}  离群通道: {err_v1_outlier.mean():.4f}")
    print(f"  v2 (per-channel)总体: {err_v2.mean():.4f}  正常通道: {err_v2_normal.mean():.4f}  离群通道: {err_v2_outlier.mean():.4f}")

    print("\n=== 反量化相对误差（normal channels）===")
    rel_v1 = err_v1_normal.mean() / k[:, :, :, [c for c in range(d) if c not in outlier_channels]].abs().mean()
    rel_v2 = err_v2_normal.mean() / k[:, :, :, [c for c in range(d) if c not in outlier_channels]].abs().mean()
    print(f"  v1: {rel_v1.item()*100:.1f}%")
    print(f"  v2: {rel_v2.item()*100:.1f}%")

    # 主张：v2 在正常通道的误差应显著小于 v1
    assert err_v2_normal.mean() < err_v1_normal.mean() * 0.5, \
        f"v2 应该比 v1 在正常通道误差小 ≥ 2× ({err_v2_normal.mean():.4f} vs {err_v1_normal.mean():.4f})"
    print("\n✓ v2 正常通道误差 < v1 / 2，确认 K-per-channel 修复了 outlier 污染问题")


def test_kivi_cache_basic():
    """KIVIStyleQuantizedKVCache 接口冒烟（prefill + decode 几步）。"""
    torch.manual_seed(0)
    b, h, hd = 1, 4, 128
    gs = 64
    cache = KIVIStyleQuantizedKVCache(nbits=2, group_size=gs, residual_length=128)

    # prefill ctx=512
    K0 = torch.randn(b, h, 512, hd, dtype=torch.float16, device="cuda")
    V0 = torch.randn(b, h, 512, hd, dtype=torch.float16, device="cuda")
    K_full, V_full = cache.update(K0, V0, layer_idx=0)
    assert K_full.shape == (b, h, 512, hd), f"prefill K_full shape {K_full.shape}"
    assert V_full.shape == (b, h, 512, hd)
    assert cache.get_seq_length(0) == 512
    print(f"prefill OK: ctx=512, get_seq_length={cache.get_seq_length(0)}")
    print(f"  K residual size = {cache._res_k[0].shape[-2]}")
    print(f"  K quantized seq = {cache._quant_k_seq[0]}")

    # decode 200 steps
    for i in range(200):
        K1 = torch.randn(b, h, 1, hd, dtype=torch.float16, device="cuda")
        V1 = torch.randn(b, h, 1, hd, dtype=torch.float16, device="cuda")
        K_full, V_full = cache.update(K1, V1, layer_idx=0)
        assert K_full.shape == (b, h, 512 + i + 1, hd), \
            f"decode step {i}: expected seq={512+i+1}, got {K_full.shape[-2]}"
    print(f"decode 200 steps OK: get_seq_length={cache.get_seq_length(0)}")
    print(f"  K residual size = {cache._res_k[0].shape[-2]}")
    print(f"  K quantized seq = {cache._quant_k_seq[0]}")


if __name__ == "__main__":
    print("=" * 60)
    print("Test 1: Outlier tensor — v1 vs v2 反量化误差对比")
    print("=" * 60)
    test_outlier_tensor_v1_vs_v2()

    print("\n" + "=" * 60)
    print("Test 2: KIVIStyleQuantizedKVCache prefill + decode 接口冒烟")
    print("=" * 60)
    test_kivi_cache_basic()

    print("\n✅ 全部通过")
