# `quantization/kivi/fused_attention_v2.py` 模块说明

## 作用

修复 v1 (`fused_attention.py`) 的 K 量化布局错误。
v1 对 K 和 V 都用"沿 head_dim 分组"的 V-style，导致 Qwen2-7B K 离群通道
（max_abs≈167）污染同组正常通道，attention 严重失真，生成乱码（详见
[`docs/phase6a6_quality_collapse.md`](../../docs/phase6a6_quality_collapse.md)）。

v2 实现 KIVI 论文的标准布局：
- **K**：per-channel = 沿 **seq_len** 分组（每个 head_dim 通道跨 group_size 个 tokens 共享 scale）
- **V**：per-token = 沿 **head_dim** 分组（与 v1 一致，无需修改）

## 对外 API

### Python 函数

| 函数 | 输入 | 输出 | 作用 |
|---|---|---|---|
| `quantize_k_per_channel(k, nbits, group_size)` | `k:[b,h,s,d]` fp16，s 必须是 group_size 整数倍 | `(packed:[b,h,d,s*nbits//8], scales:[b,h,d,s//gs], zeros)` | K 沿 seq 分组打包 |
| `dequantize_k_per_channel(packed, scales, zeros, seq, nbits, group_size)` | 上述 packed/scales/zeros + 原 seq 长度 | `[b,h,s,d]` fp16 | K 反量化（输出形状回标准 K 布局）|
| `quantize_v_per_token(v, nbits, group_size)` | `v:[b,h,s,d]` fp16 | 同 v1 quantize_kv | V 沿 head_dim 分组打包（透传 v1）|
| `dequantize_v_per_token(...)` | 同 v1 | `[b,h,s,d]` | V 反量化（透传 v1）|

### Cache 类

#### `KIVIStyleQuantizedKVCache`

| 接口 | 行为 |
|---|---|
| `__init__(nbits, group_size, residual_length)` | 默认 nbits=2, gs=64, residual=128 |
| `update(key_states, value_states, layer_idx)` | 返回 `(K_full, V_full)` fp16 供 attention；内部维护 K per-channel + V per-token |
| `get_seq_length(layer_idx)` | 返回 `量化的 K seq + 残差 K seq`（K/V 长度始终一致）|
| `get_mask_sizes(query_length, layer_idx)` | transformers masking_utils 要求 |
| `get_max_cache_shape()` | 动态 cache，返回 `None` |

#### `AdaptiveKIVIStyleQuantizedKVCache`

per-layer 精度版本，每层根据 `precision_map[layer_idx]` 用对应 nbits 实例化一个
`KIVIStyleQuantizedKVCache`。接口与上同。

## 关键设计点

### 1. 复用 v1 Triton kernel，零 kernel 改动

K-per-channel 实现 = 把 K 从 `[b, h, s, d]` 转置为 `[b, h, d, s]`，调用 v1 `quantize_kv`
（其按最后一维分组）。这样最后一维变成 seq，每 group_size 个连续 tokens 共享 scale，
正好就是 per-channel 语义。Triton kernel 无需任何修改。

### 2. K 残差对齐（v1 没有此问题）

K-per-channel 量化要求 seq 是 group_size (=64) 的整数倍。decode 一次只加 1 token，
所以 K 残差需要先攒到 64 的倍数才能量化进 packed。
- prefill：ctx 通常是 group_size 倍数（512/2048/4096/8192），全部进 packed，残差为空
- 否则：取 `ctx % gs` 个 tokens 留 FP16 残差
- decode：每步 token 加入残差；当残差长度 ≥ `residual_length`(=128) 时触发整体重新量化
- 重新量化：把 `floor(total_seq/gs)*gs` 个 tokens 量化进 packed，剩余进残差

### 3. V 保持 v1 行为不变

V-per-token 即 v1 当前实现，对 V 是正确的。直接透传 v1 的 `quantize_kv`，
V 残差始终为空（V 任何 seq 长度都能量化）。

## 与 v1 的兼容性

- **不是 drop-in 替代**：v1 cache 类（`SimpleQuantizedKVCache`）和 v2 cache 类
  （`KIVIStyleQuantizedKVCache`）都实现了 transformers Cache 接口，但内部存储格式
  完全不同（packed_k 张量维度顺序不同）。**不能跨版本互换**。
- **patch 函数需新增**：`patch.py` 的 `patch_model_for_fused_kv` 注入的是 v1 cache。
  v2 需要新增 `patch_model_for_fused_kv_v2` / `patch_model_for_adaptive_fused_kv_v2`
  分别注入 v2 cache 类。

## 已知限制

- 当前只支持单一 group_size（K 和 V 共用），论文未来工作可考虑分别调优
- K 残差最坏情况 = `residual_length + group_size - 1` tokens（满残差恰好不构成完整组）
- 没有 backward 路径（推理 only）
