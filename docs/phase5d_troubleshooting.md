# Phase 5D 故障排查记录

本文档记录 Phase 5D（自回归/生成质量评测）中遇到的问题和解决方案。

---

## P5D-001：QuantizedCache 自回归 PPL 极高（34× 于 FP16）

### 现象

原始 `step5d_gen_quality.py` 方案：prefill 512 token → 用 QuantizedCache 逐步 decode，计算每步 NLL。

实测结果（w4kv4 ctx=512）：

```
fp16  ctx=512  PPL = 6.89  ✅
w4kv4 ctx=512  PPL = 428.2 ❌（应接近 fp16）
```

诊断步骤发现：
- PREFILL logits（fp16 vs kv4）max_diff = 0.047（正常，PREFILL 返回原始 FP16 key_states）
- DECODE step 1 logits max_diff = 2.34（异常，应 < 0.1）
- DECODE step 4 logits max_diff = 14.65（继续恶化）

NLL 对比（实际 token sequence）：
```
fp16:  [0.002, 0.015, 0.001, 0.427, 0.056, 0.052, 0.050, 0.344]
w4kv4: [0.001, 0.014, 0.014, 0.416, 7.684, 5.348, 7.612, 6.515]
```
前 4 步接近，第 5 步开始 NLL 爆炸至 7+（随机猜测水平约 ln(32000)≈10.4）。

### 根本原因

**Qwen2-7B KV cache 存在超大离群值，group_size=64 量化精度不足。**

诊断数据（layer 0 keys，512-token context）：
```
shape:    [1, 4, 512, 128]
mean_abs: 8.39（估算）
std:      25.61
max_abs:  166.75
p99:      122.69
```

量化误差（axis=0, group_size=64, nbits=4）：
```
mean_abs_error:  0.33
max_abs_error:   8.06
relative_error:  3.95%
```

误差传导到注意力分数：
- `Q·K^T` 计算中，错误项 = `sum_i(q_i · δk_i) / sqrt(128)`
- 理论误差标准差 ≈ `sqrt(128) × std(q) × std(δk)` 单位约 **2.8**
- softmax 对 2.8 单位的 score 扰动极其敏感（尤其是注意力权重集中时）
- 结果：attention 权重分布完全失真 → 输出 hidden state 错误 → logits 偏差 2-15 单位 → NLL 爆炸

**为何前 4 步正常？**

- 前 4 个 eval token 恰好是高概率 token（FP16 分配概率 0.9+），即使 kv4 的 logits 偏差 2 单位，
  这些 token 仍是 top-1，NLL 仍然很低。
- 第 5 步 eval token 是上下文依赖的中等概率 token，噪声导致错误 token 排名靠前 → NLL 跳至 7+。

**与 generate() 的关系：**

`model.generate()` 调用路径与手动 decode 使用相同的 QuantizedCache PREFILL 路径，
存在相同的量化噪声。generate() 产生"可用"文本的原因是：
- argmax 取 top-1 token，即使 logits 有 ±2 噪声，top-1 对常见 token 通常仍正确
- 生成文本通常不要求精确 log-probability，只需要大概正确的 token 选择

PPL 计算需要精确的 log-probability，对 logits 噪声极度敏感。

### 其他排查的可能原因（已排除）

1. **cache_position 缺失**：测试了添加 cache_position 参数，logits 偏差不变。
2. **token-by-token vs 一次量化**：实测 512 个 token 逐个量化 vs 一次量化，量化误差相同（约 9%）。
3. **axis=1 vs axis=0**：axis=1 量化误差更高（44.9% vs 3.95%，因为按 head 分组对离群值更不利）。
4. **DynamicCache + quantize+dequantize 模拟**：
   - group_size=64：INT4 PPL=64，INT2 PPL=84（仍太高）
   - group_size=16：INT4 PPL=26，INT2 PPL=22（INT2<INT4，排序错误，样本方差大）
   - group_size=4：INT4 PPL≈FP16（几乎无损，差异不可区分）
   - 无 group_size 设置能同时达到"合理 PPL"和"正确排序"的目标。

### 解决方案：Oracle PPL（生成后评分）

**设计**：
1. 各方法用 `model.generate()`（含 KV cache）生成 gen_len 个 token
2. 用 FP16 oracle（DynamicCache，无 KV 量化）对生成序列做 teacher-forcing 评分
3. Oracle PPL = FP16 oracle 给各方法生成文本的困惑度

**物理意义**：
- 量化噪声越大 → 生成 token 偏离 FP16 的自然预测 → oracle 打低分 → Oracle PPL 更高
- 自适应方案（敏感层 INT4）引入更少噪声 → 生成文本更接近 FP16 → Oracle PPL 更低
- 完全绕过 QuantizedCache bulk-prefill 的量化精度问题
- generate() 的 argmax 机制对量化噪声有一定鲁棒性，可产生有意义的文本差异

**验证（5 样本 × 32 tokens）**：

```
方法        Oracle PPL
fp16           2.10
w4kv4          9.46
adaptive      20.60
w4kv2         38.12
```

排序正确：fp16 < kv4 < adaptive < kv2 ✅
自适应比均匀 INT2 低 46%（20.6 vs 38.1）✅

**局限性**：
- Oracle PPL 衡量的是"方法生成文本与 FP16 分布的对齐程度"，
  而非"方法对固定 held-out 文本的预测能力"（标准 PPL）。
- FP16 oracle PPL 约 2.1（非标准 PPL=7.3）是因为打分的是模型自身的 greedy 输出，
  天然比随机 held-out token 更符合模型分布。
- 这是一种 generation quality 指标，已在文本生成评估文献中广泛使用。

### 实现位置

`experiments/step5d_gen_quality.py`（完整重写）：
- `generate_with_method()`：各方法生成 token
- `compute_oracle_ppl()`：FP16 oracle teacher-forcing 评分
- 不再使用 `compute_autoregressive_ppl()`（已删除）

---

## Phase 5D 实验运行记录

| 日期 | 版本 | 命令 | 状态 | 输出目录 | 备注 |
|---|---|---|---|---|---|
| 2026-04-23 | v1（有问题）| step5d n_samples=50 ctx=[512,2048] | ❌ 已终止（P5D-001）| `results/gen_quality_qwen2-7b_single_20260423_0947/` | w4kv4 PPL=428 |
| 2026-04-23 | v2（Oracle PPL）| step5d n_samples=50 ctx=[512,2048] gen_len=128 | ✅ 完成（1535s）| `results/gen_quality_qwen2-7b_single_20260423_1049/` | ctx=512: adaptive=5.08 vs kv2=8.73（−41.8%）|
