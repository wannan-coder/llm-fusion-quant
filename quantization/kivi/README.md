# quantization/kivi/

本目录实现 **KIVI 风格的 KV Cache 量化**，支持均匀精度（INT2/INT4）和 Phase 5 的自适应 per-layer 精度选择。

---

## 方法简介

KIVI（Liu et al., 2024）对 KV cache 进行低比特量化，核心设计：

| 组件 | 量化方式 | 说明 |
|---|---|---|
| K cache | per-channel（沿 seq_len 维度） | head_dim 每通道有独立 scale，通道间数值分布稳定 |
| V cache | per-token（沿 head_dim 维度） | 每 token 有独立 scale，token 间分布差异较大 |
| 残差窗口 | 最近 r=128 token 保持 FP16 | 保护近期 token 精度，避免下一步生成误差累积 |

---

## 实现方案

**不从零实现量化算子**，而是直接使用 transformers 5.5.x 内置的 `QuantizedCache` + HQQ 后端：

```python
from transformers import QuantizedCache
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(...)
cache = QuantizedCache(
    backend="hqq",
    config=model.config,
    nbits=2,
    axis_key=-2,         # K per-channel
    axis_value=-1,       # V per-token
    q_group_size=64,
    residual_length=128,
)
# 传入 model.generate(..., past_key_values=cache)
```

本目录的主要工作是：
1. 封装 cache 构建逻辑（`cache.py`）
2. 提供与评测脚本的适配接口（`patch.py`）

---

## 文件说明

| 文件 | 作用 |
|---|---|
| `cache.py` | 构建均匀精度 `QuantizedCache` 实例（Phase 3/4 使用）|
| `patch.py` | 将 KV 量化 cache 注入 `model.generate()`，支持均匀和自适应两种 patch |
| `sensitivity.py` | **Phase 5 新增**：per-layer KV 量化灵敏度分析，输出 `sensitivity_ratio` 排名 |
| `adaptive_cache.py` | **Phase 5 新增**：`AdaptiveQuantizedCache`，per-layer 精度固定，工厂函数 `build_adaptive_kv_cache` |
| `fused_attention.py` | **Phase 6A 新增**：Triton pack/unpack kernel + `SimpleQuantizedKVCache` / `AdaptiveSimpleQuantizedKVCache` |
| `__init__.py` | 导出所有公共接口 |

### fused_attention.py 详细说明（Phase 6A）

**目的**：用自研 Triton kernel 替代 HQQ `QuantizedCache` 的 Python 层量化/反量化开销（约 −17% decode 吞吐），无需 vLLM。

**量化格式**：MinMax 仿射量化（per-group，group_size=64 沿 head_dim），支持 INT2 / INT4。

| 函数/类 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `quantize_kv(x, nbits, group_size)` | `x [B,H,S,D]` fp16 | `(packed, scales, zeros)` | PyTorch 算 min/max，Triton 做 bit-packing |
| `dequantize_kv(packed, scales, zeros, head_dim, nbits, group_size)` | packed uint8 + scales/zeros | `x [B,H,S,D]` fp16 | Triton unpack + scale，单次 kernel launch |
| `SimpleQuantizedKVCache` | — | `update()` 返回 `(K, V)` fp16 | 均匀精度 cache，替代 `QuantizedCache`；内置 FP16 残差窗口（默认 128 token） |
| `AdaptiveSimpleQuantizedKVCache` | `precision_map={layer_idx: nbits}` | 同上 | 自适应精度：每层独立一个 `SimpleQuantizedKVCache` |

**pack/unpack kernel 约定**：
- INT2：4 个 uint2 → 1 uint8（`v0 | v1<<2 | v2<<4 | v3<<6`）
- INT4：2 个 uint4 → 1 uint8（`v0 | v1<<4`）
- 每个 Triton program 处理一行（对应 batch×heads×seq 中的一个 token-head 对）
- 使用 `tl.constexpr` 算术表达式传 `head_dim // pack_ratio` 给 `tl.arange`（Triton 3.x 要求）

### Phase 5 典型流程

```python
# Step 5A：灵敏度分析（FP16 模型）
from quantization.kivi import run_sensitivity_analysis, assign_precision
sensitivity = run_sensitivity_analysis(fp16_model, tokenizer, calib_texts)
layer_map   = assign_precision(sensitivity, target_bits=2.5)

# Step 5B：自适应 KV 评测（AWQ 模型 + profiling）
from quantization.kivi import patch_model_for_adaptive_kv_quant, unpatch_model
patch_model_for_adaptive_kv_quant(awq_model, kv_cfg, layer_map)
profile_result = profile_memory_and_latency(awq_model, tokenizer, ...)
unpatch_model(awq_model)
```

---

## 输入

- `model`：已加载到 GPU 的 FP16（或 AWQ）模型
- `config`：来自 `configs/kv_quant.yaml` 的量化参数

## 输出

- 替换了 KV cache 实现的模型（可直接用于 generate / ppl / profiling）
- 内存占用：理论上 KV cache 部分减少约 8×（INT2 vs FP16），含 residual 后实际约 4–6×

---

## 依赖

```
hqq==0.2.8.post1      # KV INT2 量化后端（已安装）
transformers>=5.5.0   # QuantizedCache 内置支持
```

---

## 已知限制

1. `QuantizedCache` 目前在 `model.generate()` 路径下工作正常，但 PPL 计算
   （逐 chunk 的 teacher-forcing forward）需要额外适配，见 `patch.py`。
2. HQQ INT2 + Qwen2 GQA（4 KV heads）的兼容性需实测，若有问题见 `docs/kv_quant_troubleshooting.md`。
3. `fused_attention.py` 的 Triton kernel 是 Phase 6A 新增的，用于消除 `QuantizedCache` 的
   Python 层调度开销（v1 版本：Triton 负责 pack/unpack，attention 仍用 PyTorch SDPA）。
   v2（未来）：将 unpack 融入 FlashAttention inner-loop，彻底消除中间 FP16 KV 张量的写回。
