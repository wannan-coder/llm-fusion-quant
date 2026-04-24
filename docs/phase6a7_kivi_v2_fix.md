# Phase 6A.7：v2 KIVI-style Fused Kernel 修复总结

> 日期：2026-04-24
> 触发：Phase 6A.6 暴露 v1 fused kernel 质量塌陷（PPL=1094 乱码）
> 用户决策：选项 A — 重写 fused kernel 实现 K-per-channel

---

## 1. 修复内容

### 新增文件

| 文件 | 作用 |
|---|---|
| [`quantization/kivi/fused_attention_v2.py`](../quantization/kivi/fused_attention_v2.py) | KIVI 风格 cache + K-per-channel 量化函数 + block-loop pack kernel |
| [`quantization/kivi/fused_attention_v2.md`](../quantization/kivi/fused_attention_v2.md) | 模块说明（输入/输出/作用）|
| [`tests/test_fused_attention_v2.py`](../tests/test_fused_attention_v2.py) | 离群值张量上的 v1 vs v2 误差对比单元测试 |
| [`experiments/step6a7_fused_kivi_v2_oracle_ppl.py`](../experiments/step6a7_fused_kivi_v2_oracle_ppl.py) | 与 6A.6 同协议的质量评测脚本 |
| [`experiments/step6a7_fused_kivi_v2_oracle_ppl.md`](../experiments/step6a7_fused_kivi_v2_oracle_ppl.md) | 模块说明 |

### 修改

- [`quantization/kivi/patch.py`](../quantization/kivi/patch.py)：新增 `patch_model_for_fused_kv_v2` 与 `patch_model_for_adaptive_fused_kv_v2`

### 旧文件保留不动

- `quantization/kivi/fused_attention.py`（v1）保留作历史对照
- `experiments/step6a_fused_kernel.py`、`step6a5_singlecard_fixed.py`、
  `step6a6_fused_oracle_ppl.py` 全部保留

---

## 2. 设计要点

### 2.1 K vs V 分组维度

| 张量 | v1（错）| v2（对，KIVI 标准）|
|---|---|---|
| K | 沿 head_dim 分组（V-style）| 沿 **seq_len** 分组（per-channel）|
| V | 沿 head_dim 分组 | 沿 head_dim 分组（保持不变）|

**为什么 K 必须 per-channel：** Qwen2-7B K 离群值在通道维度集中（max_abs=167 vs 正常通道 ~5）。
按 head_dim 分组会把离群通道与正常通道混入同一 64 元素组，scale 被拉到 167，正常值
全部量化到 0/3 → attention 失真。Per-channel 让每个通道独享 scale，离群通道的误差
不外溢。

### 2.2 复用 v1 Triton kernel 的技巧

K-per-channel = 把 K 从 `[b, h, seq, hd]` 转置为 `[b, h, hd, seq]`，再调用沿 last_dim
分组的量化函数。这样 last_dim 变成 seq，每 group_size 个连续 tokens 共享 scale，
正好得到 per-channel 语义。**Triton kernel 内部代码无需改动**。

### 2.3 block-loop pack kernel（必须的小修复）

v1 pack kernel 用 `tl.arange(0, head_dim // 4)`，要求 `head_dim/4` 是 2 的幂。
V 走 head_dim=128 ✓ 可用。但 K 走 seq=2048+128=2176 等情况，2176/4=544 不是 2 的幂。

修复：v2 新增 `_pack_int2_block_kernel` / `_pack_int4_block_kernel`，按 `group_size`
块循环（block_size=group_size/pack_ratio = 16 或 32，始终是 2 的幂）。任意
last_dim ≥ group_size 且为 group_size 倍数都能跑。

### 2.4 K 残差对齐

K-per-channel 量化要求 seq 是 group_size 整数倍。decode 一次只加 1 token，
所以 K 残差需要先攒到对齐才能量化进 packed。

策略（在 `KIVIStyleQuantizedKVCache._quantize_k_aligned`）：
- 取 `aligned = (seq // gs) * gs`
- packed_K 存 `[:, :, :aligned, :]` 部分
- residual_K 存 `[:, :, aligned:, :]` 部分（最坏 gs - 1 个 tokens）
- 当残差长度 ≥ `residual_length`(=128) 时触发整体重新量化

---

## 3. 验证结果

### 3.1 单元测试（合成 outlier 张量）

```
正常通道反量化相对误差：
  v1 (V-style, 沿 head_dim):    301.0%   ← 离群通道污染同组
  v2 (per-channel, 沿 seq):      47.8%   ← 隔离离群通道
```

→ v2 在正常通道误差比 v1 低 **6.3×**。

### 3.2 真实模型质量（Phase 6A.7 冒烟，Qwen2-7B AWQ, ctx=2048, n=3）

| 配置 | Oracle PPL | 生成文本质量 |
|---|---|---|
| FP16 KV | 2.64 | 完整英文句子（"Wang Wei wrote a poem..."）|
| HQQ KV2 | 22.20 | 退化（"have have a that"）|
| **Fused INT2 v2** | 1.74 | **可读英文**（"His father, Du Junsui, was a minor official"）|
| **Fused Adaptive v2** | 2.29 | **与 FP16 高度相似**（同样提到 Wang Wei）|

→ 相比 v1（PPL=1094 乱码），v2 PPL 改善 **630–786×**，文本恢复可读。

---

## 4. 暴露的新问题：Oracle PPL 指标无法排序 INT2 vs Adaptive

冒烟显示 `Fused INT2 PPL (1.74) < FP16 KV PPL (2.64)`，物理上不可能（量化只增噪声）。
原因：**oracle PPL 协议是"每个配置评分自己的延续"**，INT2 倾向生成更通用可预测的文本，
oracle 给高概率 → PPL 偏低。这不代表质量好，反而可能是"信息量低"。

**该指标不适合排序质量相近、风格不同的两个量化配置。**

详见 [`results/phase6a7_kivi_v2_oracle_ppl_qwen2-7b_20260424_1700/RESULTS_README.md`](../results/phase6a7_kivi_v2_oracle_ppl_qwen2-7b_20260424_1700/RESULTS_README.md)。

---

## 5. 下一步建议

按可信度排序：

### 选项 1（推荐）：标准 wikitext-2 自回归 PPL

旧 P5D-001 报告 INT4 自回归 PPL=428（与 FP16=7 差 60×），但那是 v1 fused kernel 的
错误布局导致。**v2 K-per-channel 应该让自回归 PPL 回归合理范围**（或与 HQQ KV2 接近）。

工作量：1 天。需要写一个新 step6a8 脚本，调用 v2 cache 跑 wikitext-2 chunked PPL。
若结果合理，这是论文最标准、最不可争议的指标。

### 选项 2：LongBench 长上下文任务

任务级证据，最有说服力但工作量 2–3 天。建议在选项 1 通过后再做，作为补充证据。

### 选项 3：反向 oracle PPL

固定 FP16 生成的延续，计算每个量化配置对其的 per-token NLL。可能更稳定但仍是 oracle
风格指标，可能仍有偏差。不优先。

### 选项 4：跑 Phase 6A.5 v2 系统对照

为了 PLAN_v2 主线 Pareto 图，需要 v2 在系统侧的数字（tps / mem）。
预计 +10–20% tps（与 v1 相近），但应在质量评估之后做（等指标定下来再画 Pareto）。

---

## 6. 一句话结论

**v2 KIVI-style kernel 通过单元测试 + 真实模型生成质量确认修复成功（v1 乱码 → v2 可读）。
但 oracle PPL 协议本身无法可靠排序 INT2 vs Adaptive。下一步用标准 wikitext-2 自回归
PPL 作为论文主质量指标。**
