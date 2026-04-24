# Phase 6A.6 关键发现：Fused Kernel 质量塌陷

> 日期：2026-04-24
> 严重性：**高** —— PLAN_v2 主线在当前 fused kernel 实现上不成立
> 数据：`results/phase6a6_fused_oracle_ppl_qwen2-7b_20260424_1644/`（冒烟 n=3，但信号已极强）

---

## 1. 现象（冒烟 ctx=2048, n=3）

| 配置 | Oracle PPL | 生成文本片段 |
|---|---|---|
| AWQ + FP16 KV | **2.73** | "have studied for 15 years, but this is probably an exaggeration. He was a precocious child..." |
| AWQ + HQQ KV2 | **30.60** | "have have a that " " ", " great, , he he, , a, a, , a..."（退化但可读）|
| AWQ + Fused INT2 | **1094.90** | "havefdb[sizeof[sizeof, to have bedbe as to later todbedbedbedbe..."（**乱码**）|
| AWQ + Fused Adaptive 2.5 | **1797.95** | "havefdb[sizeof[sizeof himself a study studydbe,dbe..."（**乱码且更差**）|

Fused 路径 PPL 是 HQQ KV2 的 **35–60 倍**。token 中 `[sizeof`、`dbe` 等高频重复 = KV 量化误差导致 attention 严重退化的典型征兆。

### 这不是噪声

- 3 个样本中所有 fused 输出都呈现一致的 `[sizeof / dbe` 重复退化模式
- 且 Fused Adaptive **比 Fused INT2 还差**（与 PLAN_v2 期望相反）

---

## 2. 根因：Fused kernel 用了对 K 不合适的量化布局

### Fused 实现（[`quantization/kivi/fused_attention.py:209`](../quantization/kivi/fused_attention.py)）

```python
x_flat = x.view(n_rows, n_groups, group_size)   # n_rows = batch * heads * seq
x_min = x_flat.min(dim=-1).values               # 每 (batch, head, seq_pos) 独立算 min/max
```

**布局：** 沿 head_dim 分组，每个 token 在每个 head 上独立计算 64 元素一组的 scale/zero。
对 K 和 V 用的是**完全相同的布局**。

### 这是 V-style，不是 KIVI 的 K-style

KIVI 论文核心设计：
- **V** 量化：per-token（沿 head_dim 分组）— 每个 token 的 V 向量内部分组，稳定
- **K** 量化：per-channel（沿 seq_len 分组）— 每个 head_dim **通道** 跨 tokens 共享 scale

**为什么 K 必须 per-channel？**
K 的离群值在通道维度上**高度集中**（特定 channel 的 max_abs 大，其他 channel 小）。
若按 head_dim 分组（V-style），一个 64 元素组内会同时包含极端离群通道与正常通道：
- scale 被离群值拉大 → 正常值量化精度崩溃 → 大量正常 K 值映射到相同量化值
- attention 分数 Q·K^T 完全失真 → 输出乱码

### Qwen2-7B 实测离群值（来自 `docs/phase5d_troubleshooting.md`）

> Qwen2-7B layer0 K 的 `max_abs ≈ 167`，`std ≈ 25.6`

把 max_abs=167 的 channel 与 max_abs≈5 的 channel 混在同一 64 元素组 → scale ≈ 167，正常值量化到 0 或最大值 → INT2 路径几乎全是 0/3 二值 → 信息全失。

### HQQ KV2 为何没这么糟？

HQQ QuantizedCache 内部按 KIVI 约定区分 axis_key / axis_value：
```yaml
axis_key=0     # 当前 cache.py 默认；HQQ 内部解读为 K-per-channel-style
axis_value=0   # V-per-token-style
```
所以 HQQ KV2 PPL=30（重度退化但仍是可读 token），Fused 路径是同位宽但布局错的实现。

---

## 3. 影响评估

### 对 Phase 6A.5 系统数据的重新解读

| 数据 | 仍然有效？ | 解释 |
|---|---|---|
| Fused INT2 vs HQQ KV2 +17% tps | ✓ 数据真实 | 但是"一个产生乱码的快 kernel"vs"一个产生可读文本的慢 kernel" |
| Fused Adaptive vs Fused INT2 ±2.1% tps | ✓ 数据真实 | 但两者都产生乱码，"系统对等"主张失去意义 |
| 显存测量 | ✓ 有效 | 与 KV 布局无关 |

**结论：6A.5 +17% tps 不是论文贡献**，是"用错布局换来的速度"。

### 对 PLAN_v2 主线的影响

主张 "在融合执行下，Adaptive 与 INT2 系统开销重合 + Adaptive 质量更优" **当前实现下不成立**：
- 系统对等：✓ 成立（但意义被质量塌陷掩盖）
- 质量更优：✗ Adaptive 比 INT2 还差（INT4 层在错误布局下可能放大某些误差）

### 旧 Phase 5D 的"+30–42% PPL gain"是怎么回事？

5D 用的是 **HQQ Adaptive**（HQQ 后端 + per-layer 精度映射），不是 Fused Adaptive。
HQQ 后端用了正确的 K-per-channel 布局，所以 Adaptive 在 HQQ 上的质量增益是真实的。
但**没有任何人验证过"Fused Adaptive"的质量优势** —— 我之前误以为系统数据 +10–20% +
旧 Phase 5D PPL gain 可以拼成完整证据，错了。

---

## 4. 修复路径选择

### 选项 A：重写 fused kernel 实现 K-per-channel（推荐）

将 K 的量化布局改为：
```python
# K: 沿 seq_len 分组（per-channel，跨 tokens 共享 scale）
k_flat = K.transpose(-2, -1).contiguous().view(batch, heads, head_dim, n_seq_groups, seq_group_size)
```

工作量：
- `quantize_kv` 新增 `axis` 参数，K 用 axis=seq, V 用 axis=head_dim
- Triton pack/unpack kernel 要为 K 路径增加沿 seq 维度的访存模式（非平凡）
- `SimpleQuantizedKVCache` 区分 K/V 调用路径
- 残差窗口（residual_length=128）在 K-per-channel 下需要重新对齐

预估 2–3 天工作量。修复后才能跑 Phase 6A.6 全量验证主线。

### 选项 B：用 outlier-aware 量化（保留 K 离群通道为 FP16）

不改布局，但识别 K 中 max_abs 大的通道单独保留 FP16，其余 head_dim 通道走 INT2。
工作量小但可能不够：Qwen2-7B 离群通道很多。

### 选项 C：换模型避开 K 离群值

Llama2-7B、Mistral-7B 的 K outlier 比 Qwen2-7B 温和。在这些模型上 fused kernel 可能直接可用。
需要 Phase 5A 在新模型上重新做 sensitivity analysis。

### 选项 D：放弃自研 fused kernel，直接用 KIVI 官方 kernel

KIVI 仓库已有正确的 K-per-channel Triton 实现。承认工程贡献是"在 HF 上集成 KIVI 风格 kernel + adaptive 位宽分配"，不再自研 kernel。

---

## 5. 不该做的事

- **不要跑 Phase 6A.6 全量** —— 冒烟信号已极强（PPL 1094 vs 30），增加 n_samples 只会确认坏结果
- **不要在 PLAN_v2 现有主线上继续推进新实验** —— 主线在当前 kernel 下不成立
- **不要修补式调小 kernel 改一两行参数** —— 这是布局问题，不是参数问题

---

## 6. 一句话结论

**Fused kernel 用 V-style（沿 head_dim 分组）量化 K，无视 KIVI 论文要求的 K-per-channel 布局。
在 Qwen2-7B 极端 K 离群值下，这导致输出乱码（PPL 比 HQQ KV2 高 35×）。
Phase 6A.5 的系统加速数据真实但意义无效；论文主线必须先修 kernel（选项 A）才能继续。**
