# Phase 5 评测缺口：Teacher-Forcing 无法验证 KV 量化精度

## 问题描述

当前所有精度评测（PPL、零样本任务）均使用 **teacher-forcing**：

```
输入: [token_1, token_2, ..., token_n]
输出: 每个位置的 logit（一次前向传播）
```

Teacher-forcing 不缓存 KV，每次前向传播都是新鲜的完整 attention 计算。
因此，无论 KV cache 如何量化，**teacher-forcing 结果与 KV 量化策略完全无关**。

## 影响

这导致 Phase 3–5 的精度数字无法区分不同 KV 量化方案：

| 阶段 | KV 策略 | teacher-forcing PPL |
|---|---|---|
| Phase 3（KV2-only）| INT2 均匀 | 7.1405（FP16 权重）|
| Phase 4（W4+KV2）| INT2 均匀 | 7.3433（AWQ 权重）|
| Phase 5B（W4+自适应）| 2.5 bit 自适应 | **7.3433**（完全相同）|

Phase 4 和 Phase 5B 的精度数字完全一样，无法用数据说明"自适应 > 均匀 INT2"。

## 需要的证据

自适应方案的精度优势只在**自回归生成**中体现：
每步 decode 从 KV cache 读取已量化的 K/V，量化误差逐步累积。
更精确的 KV cache（INT4 的敏感层）= 更低的累积误差 = 更好的生成质量。

需要的评测：
1. **自回归 PPL**：逐 token 自回归生成，每步使用 KV cache，计算整段文本的 PPL
2. **长文本生成质量**：在 ctx=8192/32768 下生成，用 ROUGE 或 PPL-of-generation 衡量

## 为什么之前没做

- 自回归 PPL 比 teacher-forcing 慢约 `context_length` 倍（512 步 forward → ~512× 慢）
- 现有 `eval/run_ppl.py` 采用 sliding-window teacher-forcing（高效）
- 项目初期优先快速迭代，精度方法沿用了 Phase 1 的框架
- Phase 3 计划文档已提到该限制，但当时标记为"Phase 5 才做"

## 计划修复（Phase 5D）

### 方案 A：自回归 PPL（最直接，但慢）

```python
# 逐 token 自回归，使用 KV cache
with patch_model_for_adaptive_kv_quant(model, ...):
    for i in range(len(tokens)):
        logit = model(tokens[:i+1])  # 累积 KV cache
        loss += cross_entropy(logit[-1], tokens[i+1])
ppl = exp(loss / len(tokens))
```

- 开销：128 样本 × 2048 token = 262144 次 forward，约 2–4 小时
- 可缩减：64 样本 × 512 token 快速版，约 20–30 分钟

### 方案 B：生成质量（更快，更贴近实际）

对一批 prompt，用 model.generate() 生成 256 token，
对比 INT2 vs 自适应 vs FP16 的生成文本 PPL（用 FP16 模型作 scorer）。
这是衡量"生成质量"的代理指标，比自回归 PPL 快得多。

### 优先级

- Path C（batch/ctx 扩展）先做，建立显存/速度证据
- 方案 B 在 Path C 之后执行，约 1–2 小时
- 方案 A 若时间允许再补

## 状态

| 方案 | 状态 | 对应脚本 |
|---|---|---|
| 方案 B：生成质量评测 | 待实现（Path C 之后）| `experiments/step5d_gen_quality.py`（待创建）|
| 方案 A：自回归 PPL | 待评估是否必要 | — |
