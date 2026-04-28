# Phase 6A.17b OOM 边界 cold-start 修复结果

> 完成时间：2026-04-28 20:31（耗时 17 min，5 子进程 cold-start）
> 修复目标：Llama-2-7B (ctx=8192, batch=4) 的 5 配置反常 OOM
> 策略：subprocess cold-start per config + 切换到 GPU 1（无外部进程占用）

---

## 0. 一句话核心结论

**Phase 6A.17 中 INT4 和 INT2 的 OOM 是假 OOM**。在干净 cold-start 下两者都跑通，且 peak memory **严格按 nbits 排序**（INT2 17.6 GB < Adaptive 18.1 GB < INT4 19.7 GB）。
论文叙事**从"Adaptive 是唯一跑通的 Triton 配置"修正为"所有 Triton 量化方案都跑通，FP16 真 OOM"**——反而**更强**地支持"低位宽 KV + Triton 后端在 long-ctx-batching 部署"的论点。

---

## 1. 核心修复数据

### 1.1 tps + peak memory（Llama-2-7B, ctx=8192, batch=4）

| Config | 原 6A.17 tps | **6A.17b cold-start tps** | peak (MB) | 论文意义 |
|---|---|---|---|---|
| FP16 KV | OOM | **真 OOM** | — | KV cache 17 GB > 可用空间 |
| HQQ Python INT2 | 11.79 | **11.74** | 10,959 | 复测一致 |
| Triton INT4 | **OOM** | **OK 20.77** | 19,671 | **修正为 OK** ✅ |
| Triton Adaptive 2.5b | 21.57 | **21.63** | 18,135 | 复测一致 |
| Triton INT2 | **OOM** | **OK 21.93** | **17,623** | **修正为 OK** ✅ |

### 1.2 Peak memory 解析验证（关键）

实测 peak memory 严格按理论顺序：

```
INT2 (17.6 GB) < Adaptive (18.1 GB) < INT4 (19.7 GB) < FP16 (>24 GB → OOM)
```

差值与解析 KV memory 差值方向一致：

| 对比 | 实测 peak Δ | 解析 KV @ ctx=8192 bs=4 Δ |
|---|---|---|
| Adaptive vs INT2 | +0.5 GB | +0.54 GB |
| INT4 vs Adaptive | +1.5 GB | +1.61 GB |
| INT4 vs INT2 | +2.0 GB | +2.15 GB |

→ **完美吻合理论解析**。Phase 6A.17 中 INT2/INT4 的 OOM 现象是 fragmentation + 共享 GPU 污染的产物，不是方法本身的问题。

### 1.3 vs HQQ 加速比（论文最强单点更新）

| 配置 | tps | vs HQQ |
|---|---|---|
| HQQ Python | 11.74 | baseline |
| Triton INT4 | 20.77 | **+76.9%** |
| Triton Adaptive | 21.63 | **+84.2%** |
| **Triton INT2** | **21.93** | **+86.8%** ← **新最强单点** |

**论文 §4.5 加速比段更新**：
- 原："最强加速 +82.9%（Llama-2 ctx=4096 bs=4 INT2 vs HQQ）"
- 新："**最强加速 +86.8%（Llama-2 ctx=8192 bs=4 INT2 vs HQQ）**"，且**这是 OOM 边界附近的极限工况**

---

## 2. 双重根因诊断

### 2.1 根因 1：PyTorch caching allocator fragmentation

详见 [`docs/phase6a17b_oom_fragmentation_fix.md`](../../docs/phase6a17b_oom_fragmentation_fix.md)。

5 个配置在同一进程顺序跑（FP16 → HQQ → INT4 → Adaptive → INT2），跨配置 free 后 allocator 缓存里散布小空隙，后面的配置申请大块连续显存失败。

### 2.2 根因 2：共享 GPU 的外部进程污染（**新发现**）

`nvidia-smi` 显示原 GPU 0 上有其他用户的进程：

```
GPU 0: 20.5 GB free / 3.6 GB used (其他用户进程)
GPU 1: 23.5 GB free / 0.6 GB used  ← 本次 rerun 用这块
GPU 2: 23.5 GB free / 0.6 GB used
GPU 3: 19.3 GB free / 4.8 GB used
```

24 GB 卡有效可用 ~20 GB，导致 Adaptive (18.1 GB) 在原 phase 6A.17 时刚好压线，但 INT4 (19.7 GB) 超出。
切到 GPU 1 后所有 Triton 配置（17.6 ~ 19.7 GB）都跑通。

### 2.3 双重诊断的论文意义

| 项 | 内容 |
|---|---|
| 教训 | 在多用户共享 GPU 上做 OOM 边界数据，必须监控 `nvidia-smi` 排除外部干扰 |
| 修复 | subprocess cold-start + 选择空闲 GPU |
| 论文写法 | §Limitations 加 "Boundary measurements can be sensitive to allocator state and shared GPU contention; we report cold-start measurements on a fully-available GPU as ground truth" |

---

## 3. 论文叙事修正（必改）

### 3.1 §4.5.4 OOM Boundary 段

**旧版（基于 6A.17 污染数据）**：

> "On Llama-2-7B at ctx=8192 batch=4, only our Adaptive 2.5-bit completes; FP16/INT4/INT2 all OOM. Adaptive runs at 21.57 tps, +82.9% faster than HQQ baseline."

**新版（基于 6A.17b cold-start 数据）**：

> "On Llama-2-7B at ctx=8192 batch=4 on a 24 GB GPU, FP16 KV runs out of memory (analytical KV cache 17 GB exceeds budget). All three sub-FP16 Triton quantization configurations complete: INT4 at 20.77 tps (peak 19.7 GB), Adaptive 2.5-bit at 21.63 tps (peak 18.1 GB), and INT2 at 21.93 tps (peak 17.6 GB). The HQQ Python baseline also completes at 11.74 tps (peak 11.0 GB) but is +86.8% slower than our Triton INT2. **Peak memory strictly orders by bit-width** (INT2 < Adaptive < INT4 < FP16), validating the analytical KV memory model."

### 3.2 §Limitations 段（新加 fragmentation 诚实声明）

> "Initial measurements at the OOM boundary using a single-process sweep showed
> non-deterministic OOM patterns due to PyTorch caching allocator fragmentation
> across configurations and external GPU contention from other tenants on a shared
> GPU. We re-measured each configuration in an independent cold-start subprocess
> on a fully-available GPU; under these conditions, peak memory strictly follows
> the analytical bit-width ordering. We report the cold-start measurements as
> ground truth (Section §X.Y, Phase 6A.17b)."

### 3.3 §Abstract 必须更新的硬数字

**旧**："+82.9% over HQQ baseline at ctx=4096 batch=4"
**新**："**+86.8% over HQQ baseline at ctx=8192 batch=4** (the most demanding workload in our grid)"

→ 新数字**不仅更高**，而且**在更极限的场景**取得，论文卖点更强。

---

## 4. 数据完整性

```
phase6a17b_oom_boundary_rerun_gpu1_20260428_2014/
├── all_results.json                       5 cell 合并
├── comparison.md                          6A.17 vs 6A.17b 对比
├── status.md                              进度
├── RESULTS_OVERVIEW.md                    本文件
├── awq_fp16kv.json                        子进程 cold-start raw
├── awq_hqq_int2.json
├── awq_fused_int4_v2.json
├── awq_fused_adaptive_v2.json
└── awq_fused_int2_v2.json
```

每个 cell json：`{ model_key, config_key, ctx, bs, result: {ctx_str: profile_decode_v2_entry} }`

---

## 5. 一句话总结

> **Phase 6A.17b 用 subprocess cold-start + 干净 GPU 重跑 Llama-2 OOM 边界 5 配置，
> 证明原 6A.17 中 INT4/INT2 的 OOM 是 fragmentation + 共享 GPU 双重假象**：cold-start 下
> 三个 Triton 量化都跑通，且 peak memory 严格按 nbits 排序。**论文叙事修正为更强的版本**：
> "Llama-2 ctx=8192 bs=4 上 FP16 KV OOM，所有 Triton 量化方案跑通，**最强单点 INT2 vs HQQ
> +86.8%**，比原 +82.9% 更强且在更极限工况取得"。

---

## 6. 下一步

- [x] 写本文件
- [ ] 生成 corrected fig3 OOM map
- [ ] 更新 `phase6a17_*/RESULTS_OVERVIEW.md` 引用 6A.17b 修正数据
- [ ] 更新 `docs/phase6a17_findings.md` §6 OOM 段
- [ ] 更新 `docs/phase6a17b_oom_fragmentation_fix.md` §3 加入实验验证
- [ ] 更新 `THESIS_DATA_INDEX.md` 最强单点 +82.9% → **+86.8%**
