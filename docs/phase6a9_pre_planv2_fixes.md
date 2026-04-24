# Phase 6A.9：进入 PLAN_v2 前的两项前置修复

> 日期：2026-04-24
> 触发：6A.8 主线证据成立后，发现两个数据自洽性问题需要先修

## 修复 1：v1/v2 数据混用 → 6A.5 系统数据需要用 v2 重跑

### 问题

| 实验 | Fused 实现 | 数据用途 |
|---|---|---|
| 6A.5 (`phase6a5_singlecard_fixed_*`) | **v1**（K 量化布局错）| 系统侧（tps/mem）|
| 6A.8 (`phase6a8_autoregressive_ppl_v2_*`) | **v2**（K-per-channel）| 质量侧（PPL）|

要画 PLAN_v2 Exp-A 的 (tps, PPL) Pareto 散点，X 和 Y 必须来自同一份实现。
现在拼起来理论上不严谨——v1 系统数据 + v2 质量数据 = "Frankenstein 论据"。

### 解决

新建 [`step6a5b_singlecard_v2_kivihqq.py`](../experiments/step6a5b_singlecard_v2_kivihqq.py) 用
v2 patch 重跑系统对照。预期 v2 fused INT2 / Adaptive 的 tps 与 v1 接近（v2 主要修了
量化语义，pack/unpack kernel 几乎没变），但完成后所有数据基于同一实现。

### 影响

- 6A.5 旧目录保留为历史快照
- 论文中所有 Pareto / 系统数据引用 6A.5b
- 若 v2 tps 与 v1 差距 >5%，需在论文 §性能分析中说明

## 修复 2：HQQ axis 配置错误 → 需要 properly-configured baseline

### 问题（首次以为可以用 KIVI canonical axis）

项目 `configs/kv_quant.yaml` 默认 `axis_key=0, axis_value=0`，PPL 崩到 2074。
原计划改成 KIVI 标准 `axis_key=-2, axis_value=-1`。

### 实际发现（重要！）

transformers `HQQQuantizedLayer` 只接受 `axis ∈ {0, 1}`：

```python
# transformers/cache_utils.py:644
if self.axis_key not in [0, 1]:
    raise ValueError(...)
```

负数 axis 不支持。深入读 HQQ `quantize.py`：
- `axis=1`: 张量 reshape 为 `[-1, group_size]`，每 group_size 个**连续 head_dim 元素**
  共享 scale → V-style per-token 量化
- `axis=0`: 张量 reshape 为 `[group_size, -1]`，每个 group 是**跨多个 token 的稀疏采样**
  （步长 = numel/group_size）→ 不是 KIVI canonical 的 64 连续 token

**结论：HQQ 后端在 transformers 里根本不支持 KIVI canonical 的 K-per-channel**
（沿 seq_len 取 64 连续 token 共享 scale）。两个可选 axis 都不对：
- axis=0：K/V 都是稀疏跨 token 分组（非空间连续）
- axis=1：K/V 都是 head_dim 分组（per-token，对 V 是对的，对 K 是错的）

### 解决（修改后的策略）

不再追求"KIVI canonical HQQ"——HQQ 做不到。改为测两种 HQQ 配置，报告 HQQ 能做到的最好：
- `awq_hqq_kv2_axis0`：axis_key=0, axis_value=0（旧配置，回归对照）
- `awq_hqq_kv2_axis1`：axis_key=1, axis_value=1（V-style for both，HQQ 的另一可选）

预期：axis=1 PPL 应低于 axis=0（V 走对了，K 仍不对但比稀疏跨 token 好），
但仍会显著高于 v2 fused INT2（v2 才是真 KIVI K-per-channel）。

### 论文价值（这是个意外的强证据）

**"transformers 标准 HQQ 后端不支持 KIVI K-per-channel"** 这个发现本身有论文价值：
- 说明 v2 自研 fused kernel 有不可替代性（整个 transformers 生态没有等价物）
- "HQQ 最佳配置 PPL = X，v2 fused PPL = Y << X" 是最强对照

### 后果（如果不修）

论文用 axis=0 的 HQQ 作 baseline，审稿人会问：
> "为什么不用 KIVI 论文标准的 axis_key=-2？是不是故意挑了一个崩溃的配置让你的方法
> 看起来更好？"

这会让 "+38900%" 的对比看起来像 cherry-picking。

### 解决

新脚本同时跑两个 HQQ 配置：
- `awq_hqq_kv2_axis0`：axis=0（旧，回归对照，证明我们没改 HQQ 实现）
- `awq_hqq_kv2_kivi`：axis_key=-2 / axis_value=-1（KIVI 标准，properly-configured baseline）

论文中：
- 主对照用 `hqq_kv2_kivi`（公平）
- `hqq_kv2_axis0` 放 §X "axis configuration matters" 节，作为"为什么 KV 量化布局如此重要"的论据

### 预期

`hqq_kv2_kivi` 在 6A.8 PPL 应该回归到 5.5–7 量级，与 Fused INT2 v2（5.57）接近。
若仍崩溃，说明 HQQ 实现本身在 Qwen2-7B 上有问题（可能其 K-per-channel 不是真的
per-channel 跨 tokens 共享 scale）。

## 不在本阶段做的事

- 多 ctx 扫描、Adaptive 位宽消融、第二模型 → PLAN_v2 主线，前置修复完成后才开始
- LongBench → PLAN_v2 §5

## 文件清单

| 新文件 | 作用 |
|---|---|
| `experiments/step6a5b_singlecard_v2_kivihqq.py` | v2 系统对照（5 配置）|
| `experiments/step6a5b_singlecard_v2_kivihqq.md` | 模块说明 |
| `experiments/step6a8b_autoregressive_ppl_v2_kivihqq.py` | v2 PPL 对照（5 配置，KIVI baseline）|
| `experiments/step6a8b_autoregressive_ppl_v2_kivihqq.md` | 模块说明 |
| `docs/phase6a9_pre_planv2_fixes.md` | 本文件 |

## 完成后的下一步

- 写综合数据 README 整理所有实验数据 + 当前结论 + 下一步可选方向
- 进入 PLAN_v2 主线（多 ctx 扫描 → 消融 → 第二模型）
