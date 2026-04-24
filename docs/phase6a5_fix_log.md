# Phase 6A.5 修复日志

> 日期：2026-04-24
> 目的：修复 Phase 6A benchmark 的 4 个测量缺陷，使数据可用于 PLAN_v2 论文级对比。
> 旧结果目录 `results/fused_kernel_qwen2-7b_single_20260423_1932/` 保留为历史快照。

---

## 问题 P6A5-001：多卡环境下 peak_memory_mb 虚高且恒定

### 现象

旧 benchmark `summary.json` 中：
- `awq_fused_int2`：ctx=512/4096/8192 三档 peak 都恒定为 **12903.4 MB**
- `awq_adaptive`：同样恒定为 12903.4 MB
- `awq_hqq`：随 ctx 正常增长 7513 → 8338 → 11287 MB

Fused 版本应该 ≤ HQQ 才合理，恒定且偏高 1.6–5.4 GB 是异常。

### 根因

1. **多卡分片**：旧 `step6a_fused_kernel.py` 使用 `device_map="auto"` +
   `max_memory=get_max_memory(...)`（来自 `utils/gpu_utils.py`）。本机有 4 张
   RTX 4090，AWQ 模型被分片到多张卡上。
2. **Peak 求和**：`eval/profile_memory.py:198-201` 的 peak 计算：
   ```python
   peak_bytes = sum(
       torch.cuda.max_memory_allocated(i)
       for i in range(torch.cuda.device_count())
   )
   ```
   把所有 4 张卡的 peak 加起来，包含了模型分片在其他卡上的常驻显存。
3. 不同 patch 路径（HQQ vs Fused Triton）触发的分片决策不同 → 一个虚高、一个偏低，对比无意义。

### 修复

- 新 `eval/profile_decode_v2.py` 入口断言 `torch.cuda.device_count() == 1`，
  通过 `CUDA_VISIBLE_DEVICES=0` 强制单卡可见。
- 新 `experiments/step6a5_singlecard_fixed.py` 加载模型时使用 `device_map={"": 0}`，
  显式整模型放到单卡，禁止分片。
- Peak 测量改为 `torch.cuda.max_memory_allocated(0)` 单卡读取。

---

## 问题 P6A5-002：EOS 提前触发导致 decode 长度不一致

### 现象

旧 ctx=512 数据：
- HQQ: actual_new_tokens = 128 ✓
- Fused INT2: actual_new_tokens = **93**
- Fused Adaptive: actual_new_tokens = **111**

不同配置在不同 token 数上算 tps，分母不同；且短 decode 噪声更大。

### 根因

`profile_memory.py` 调用 `model.generate(..., max_new_tokens=128)` 但未设
`min_new_tokens`。Fused KV 路径的 KV 量化误差使输出分布偏移，模型在生成早期
预测出 EOS token，generate 提前结束。

### 修复

`profile_decode_v2.py` 在 `force_min_new_tokens=True`（默认）时：
```python
gen_kwargs["min_new_tokens"] = generation_length
```
所有配置等长 decode 128 步，分母统一。运行后会对 `actual_new_tokens` 校验，
若仍 < generation_length 打 WARNING（理论上不应发生）。

---

## 问题 P6A5-003：单次运行无方差，+10–20% 的趋势可能是噪声

### 现象

旧 benchmark `n_runs=10` 但只用 `_trim_mean` 报单值，无 std / p50 / p95。
HF 后端 decode 噪声可观（CPU 抖动 / GPU 调度），10% 差距可能在噪声范围内。

### 修复

`profile_decode_v2.py` 改为对 n_runs 个样本计算 mean / std / p50 / p95，
benchmark 默认 `n_runs=5`（可调高到 10）。Markdown 对比报告 `mean ± std` 与 p50。

---

## 问题 P6A5-004：peak_memory 被 warmup 残留污染

### 现象

旧实现在 n_runs 全部 generate 之前只 reset 一次 peak，最终 peak 是
"warmup + n_runs 累计的最大值"，不是单次 decode 真实峰值。

### 修复

`profile_decode_v2.py` 在每次 `generate()` 前调用：
```python
torch.cuda.reset_peak_memory_stats(0)
```
然后单独记录本轮 peak，对 n_runs 取 mean ± std。这样 peak 反映"单次 decode 内
真实最大显存占用"，与 OOM 边界判断对齐。

---

## 问题 P6A5-005：系统指标与生成质量无法绑定

### 现象

旧 Phase 6A 系统数据（`fused_kernel_*`）和 Phase 5D 质量数据（`gen_quality_*`）
是两次独立运行：质量评估用的是 HQQ Adaptive，**没有任何一次实验同时测了 Fused Adaptive
的 tps 和 oracle PPL**。PLAN_v2 主张"系统对等 + 质量更优"无直接证据。

### 修复（部分）

`step6a5_singlecard_fixed.py` 增加 `--dump_generations` 选项，dump 每个配置首轮
generate 的 token id 到 `sample_generations.json`。这些 token 序列可被
`step5d_gen_quality.py` 重新打分得到 oracle PPL，与 tps / mem 数据共用同一次运行
的 prompt 和模型状态。

完整 oracle PPL 集成留到 Phase 6A.6（待办）。

---

## 验证清单（运行后必须确认）

- [ ] `summary.json` 中所有配置 `actual_new_tokens == 128`（强制等长生效）
- [ ] Fused 配置的 `peak_memory_mb.mean` ≤ HQQ 配置（显存测量正确）
- [ ] 每个 entry 含 `decode_tps.std`，且 std/mean < 5%（噪声可控）
- [ ] Fused INT2 vs HQQ KV2 在 ctx=8192 的 tps 提升 ≥ 15%（PLAN_v2 成功标准）
- [ ] Fused Adaptive vs Fused INT2 的 tps 差距 ≤ 5%（"相近系统开销"）
