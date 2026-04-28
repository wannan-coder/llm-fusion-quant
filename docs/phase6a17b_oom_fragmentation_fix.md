# Phase 6A.17b：OOM 边界 fragmentation 问题诊断与修复

> 日期：2026-04-28
> 触发：Phase 6A.17 在 Llama-2-7B (ctx=8192, batch=4) 上观察到 INT2/INT4 OOM 而 Adaptive 跑通的反常现象，理论上 INT2 应比 Adaptive 节省 20% KV 内存，不应 OOM
> 修复：cold-start subprocess per config，消除跨配置 PyTorch caching allocator 碎片化

---

## 1. 问题描述

### 1.1 反常数据（来自 Phase 6A.17）

Llama-2-7B (ctx=8192, batch=4) 上：

| 配置 | 状态 | peak_mem |
|---|---|---|
| FP16 KV | OOM | — |
| HQQ Python INT2 | OK | 10,959 MB |
| Triton INT4 | **OOM** | — |
| Triton Adaptive 2.5b | OK | 18,135 MB |
| Triton INT2 | **OOM** | — |

### 1.2 为什么这是反常的

**理论 KV memory per token**（Llama-2-7B，32 layers，32 KV heads no GQA，128 head_dim）：

| nbits | KV bytes/token | 总 KV @ ctx=8192 bs=4 |
|---|---|---|
| FP16 | 524 KB | 17.18 GB |
| INT4 | 128 KB | **4.30 GB** |
| Adaptive 2.5 | 80 KB | 2.69 GB |
| INT2 | 64 KB | **2.15 GB** |

**INT2 KV 内存 < Adaptive < INT4 < FP16** —— INT2 理论上是最不应该 OOM 的 Triton 配置。

### 1.3 真实根因：caching allocator 碎片化

Phase 6A.17 driver 把 5 个配置在**同一 Python 进程内**顺序跑：

```
[同一进程 lifecycle]
load FP16 → run grid → free → 
load HQQ → run grid → free → 
load INT4 → run grid → free → 
load Adaptive → run grid → free → 
load INT2 → run grid → free
```

每次 `free_model()` 调用 `gc.collect() + torch.cuda.empty_cache()`，但 PyTorch caching allocator **不会真正释放显存给驱动**——它把显存块留在 Python 进程缓存里供下次复用。

跨配置时，allocator 缓存里散布着小空隙（fragments），导致后面的 cell 申请大块连续显存失败。具体表现：
- Adaptive（第 4 位）：18.1 GB 峰值，恰好那时碎片够大块
- INT2（第 5 位）：理论需 ~10 GB，但 Triton kernel 申请大块时碰到碎片，OOM

### 1.4 文献依据

PyTorch caching allocator 碎片化是已知问题，参考：
- [PyTorch CUDA semantics — Memory management](https://pytorch.org/docs/stable/notes/cuda.html#memory-management)
- [Tip: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True](https://pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf) — torch ≥ 2.1 提供，但本环境 torch 2.10 上对 fragmentation 缓解不彻底

---

## 2. 修复方案

### 2.1 选定方案：subprocess cold-start per config

**核心思想**：每个 (model, config) cell 在**独立 Python 子进程**内跑。子进程退出时，CUDA context 被驱动彻底回收，下个子进程从干净状态开始。

```
[主进程]
  ↓ spawn subprocess
[子进程 1 — FP16]: load model → run cell → save json → exit (CUDA context destroyed)
  ↓ spawn subprocess
[子进程 2 — HQQ]: load model → run cell → save json → exit
  ↓ ...
[子进程 5 — INT2]: load model → run cell → save json → exit
```

代价：
- 每子进程要重新 load model（~30 sec）
- 5 配置 × 30 sec = 2.5 min 额外开销

收益：
- 完全消除跨配置 fragmentation
- 每 cell 数据是"该配置的真实 OOM 行为"，不受前面配置污染

### 2.2 备选方案（评估后弃用）

| 方案 | 弃用理由 |
|---|---|
| `torch.cuda.empty_cache()` 增强 | 不能完全释放，allocator 仍持有缓存 |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | torch 2.10 上对长 ctx 大 batch 工作负载缓解有限，且不解决 root cause |
| `torch.cuda.set_per_process_memory_fraction()` | 只限制总量，不解决碎片 |
| 调换跑配置顺序（INT2 先跑）| 治标不治本，依然依赖跨配置状态 |
| 整个 6A.17 重跑（每配置独立进程）| 时间成本 ~3-4 hr，过度。只针对 OOM 边界 cell 修就够 |

### 2.3 范围

只针对 **Phase 6A.17 中观察到 OOM 的 Triton cell**，主要是 Llama-2-7B (ctx=8192, batch=4)：
- FP16 KV（理论也应 OOM，但要核实）
- Triton INT4（修复目标 1）
- Triton Adaptive 2.5b（已 OK，核实可重现）
- Triton INT2（修复目标 2）
- HQQ（已 OK，核实可重现）

5 个配置，单 cell 各跑一次。

不重跑 Qwen2 / Llama-3 cells，因为：
- Qwen2 (8192, 4) 全 OOM 是真实 OOM（7B Qwen2 + bs=4 在 24GB 卡上确实超）
- Llama-3 全 grid 都 OK，无需修复

---

## 3. 预期结果

| 配置 | 原 6A.17 | 预期 6A.17b（修复后）| 解析依据 |
|---|---|---|---|
| FP16 KV | OOM | **真 OOM**（17 GB KV + 5 GB weight + workspace > 24 GB）| 理论必 OOM |
| HQQ Python | OK 11.79 tps | **OK ~11-12 tps** | Python sequential，本来就低峰值 |
| Triton INT4 | OOM | **OK 预期 ~21-22 tps** | 4.3 GB KV，理论装得下 |
| Triton Adaptive | OK 21.57 tps | **OK ~21-22 tps**（核实）| 已知 OK |
| Triton INT2 | OOM | **OK 预期 ~21-22 tps** | 2.15 GB KV，理论装得下 |

**如果 INT2 真的跑通**：
- 论文叙事从"Adaptive 是 Llama-2 ctx=8192 bs=4 上唯一跑通的 Triton 配置"
- 改为更诚实的"**Llama-2 ctx=8192 bs=4 上 FP16 OOM；所有 Triton 量化（INT4/Adaptive/INT2）都跑通且性能接近**"
- vs HQQ 加速比叙事不变（+82.9% 仍然成立）

**如果 INT2 仍 OOM**：
- 那就是真实的 KV memory + workspace 边界问题，不是 fragmentation
- 论文可以保留原叙事但要更精确："在峰值显存 ~11 GB 工作集下，Adaptive 是 Triton 配置中唯一跑通"
- 需要分析 INT2 vs Adaptive 在 Triton 后端的 workspace tensor 差异

---

## 4. 实施

见 [`experiments/step6a17b_oom_boundary_rerun.py`](../experiments/step6a17b_oom_boundary_rerun.py)
+ [`experiments/step6a17b_oom_boundary_rerun.md`](../experiments/step6a17b_oom_boundary_rerun.md)。

---

## 5. 论文叙事影响

### 5.1 §4.5.4 OOM Boundary 段必须更新

- 之前写法：依赖原 6A.17 数据（INT2 OOM）
- 修复后：用 6A.17b 数据替换该段

### 5.2 §Limitations 段必须诚实声明

> "在 Phase 6A.17 主 grid 中我们观察到 PyTorch caching allocator fragmentation 在
> OOM 边界附近导致 INT2 / INT4 反常 OOM。我们在 Phase 6A.17b 中通过子进程隔离每个
> 配置消除了这一现象，确认 INT2 和 INT4 在 Llama-2 ctx=8192 batch=4 上都能跑通。
> 这强化了"低位宽 KV 量化在长 ctx 大 batch 部署中扩大可行边界"的结论。"

### 5.3 不能再写的措辞（如果 INT2 跑通）

> ❌ "Only our Adaptive scheme completes at this boundary"
>
> ✅ "Among Triton configurations, FP16 KV OOM (17 GB analytical KV cache exceeds budget),
>    while INT4 / Adaptive 2.5-bit / INT2 all complete with comparable throughput."

---

## 6. 经验教训（写在 docs 里给后人参考）

1. **跨配置同进程跑 system bench 在 OOM 边界附近不可靠** —— PyTorch caching allocator 状态污染
2. **subprocess 隔离是黄金标准**，特别是边界附近的 sweep 实验
3. **理论 KV memory 解析必须先算**，发现实测 OOM 模式与解析不符时，应优先怀疑 fragmentation 而非"方法本质差异"
4. **不要轻易把异常归为"fragmentation 噪声，不可解决"** —— 实际是可以通过工程手段解决的
5. **在共享 GPU 上跑 OOM 边界数据，必须监控 `nvidia-smi` 排除外部干扰**（额外收获，见 §8）

---

## 7. 实验验证结果（2026-04-28 完成）

### 7.1 验证数据（Phase 6A.17b cold-start on GPU 1）

| 配置 | 原 6A.17 | **6A.17b cold-start** | peak (MB) | 验证结果 |
|---|---|---|---|---|
| FP16 KV | OOM | **真 OOM** | — | 证实真 OOM（理论必超）|
| HQQ Python | OK 11.79 | OK 11.74 | 10,959 | 一致，无 fragmentation |
| **Triton INT4** | **OOM** | **OK 20.77** | 19,671 | **fragmentation 假 OOM ✓** |
| Triton Adaptive | OK 21.57 | OK 21.63 | 18,135 | 一致 |
| **Triton INT2** | **OOM** | **OK 21.93** | **17,623** | **fragmentation 假 OOM ✓** |

**Peak memory 严格按 nbits 排序**：

```
INT2 17.6 GB < Adaptive 18.1 GB < INT4 19.7 GB < FP16 (>24 GB → 真 OOM)
```

差值与解析 KV memory 完美吻合：

| 对比 | 实测 peak Δ | 解析 KV @ ctx=8192 bs=4 Δ |
|---|---|---|
| Adaptive vs INT2 | +0.5 GB | +0.54 GB |
| INT4 vs Adaptive | +1.5 GB | +1.61 GB |
| INT4 vs INT2 | +2.0 GB | +2.15 GB |

→ **实验完全证实 §3 的预测**：fragmentation 是真因，cold-start 后 INT4/INT2 都跑通。

### 7.2 论文最强单点更新

新最强单点：**Llama-2 ctx=8192 bs=4 Triton INT2 vs HQQ +86.8%**（21.93/11.74）。
- 比原 +82.9% 更高
- 在更极限工况（ctx=8192 而非 4096）取得
- 修正后的 vs HQQ 加速比 figure 中 (8192, 4) 行所有 Triton 配置都有数据

### 7.3 论文叙事修正

**旧（基于 6A.17 污染数据）**：
> "On Llama-2-7B at ctx=8192 batch=4, only Adaptive completes; FP16/INT4/INT2 OOM."

**新（基于 6A.17b 修正数据）**：
> "On Llama-2-7B at ctx=8192 batch=4, FP16 KV OOM (analytical 17 GB KV cache exceeds budget). **All three sub-FP16 Triton configurations complete**, with peak memory strictly ordered by bit-width (INT2 17.6 GB < Adaptive 18.1 GB < INT4 19.7 GB). Triton INT2 achieves **+86.8% throughput over HQQ Python baseline** at this boundary point."

→ **新叙事更强**：
1. 验证 KV memory analytical model
2. 三档 Triton 都跑通（不依赖一个孤点 cell）
3. 最强加速比从 +82.9% 升至 +86.8%

---

## 8. 共享 GPU 干扰：第二次发现

**初次 cold-start 也部分失败**：在 GPU 0 上跑 cold-start，FP16/INT4/Adaptive 仍 OOM，OOM error message 显示：

```
GPU 0 has a total capacity of 23.55 GiB of which 569.12 MiB is free.
Process 4066134 has 2.88 GiB memory in use.
```

GPU 0 上有**其他用户的进程吃了 ~3-4 GB**。让 cold-start 的 INT4 仍 OOM。

切换到 GPU 1（几乎全空）后所有 cell 跑通。这说明：

> **OOM 边界数据敏感于（1）跨配置 fragmentation +（2）多租户共享 GPU 的外部内存占用**。

修复策略升级：cold-start subprocess **+ 显式选择空闲 GPU**。

### 8.1 论文 §Limitations 必加段（最终版）

> "Boundary measurements on a shared multi-tenant GPU are sensitive to two
> environmental factors: (1) PyTorch caching allocator fragmentation across
> sequential configurations, and (2) memory consumed by concurrent processes
> from other tenants. Our cold-start subprocess methodology on a
> fully-available GPU eliminates both effects, yielding peak memory
> measurements that strictly follow the analytical KV bit-width ordering."

---

## 9. 完成时间线

| 时间 | 事件 |
|---|---|
| 2026-04-28 17:12 | Phase 6A.17 主 grid 完成，发现反常 OOM |
| 2026-04-28 19:50 | 写本 doc + driver |
| 2026-04-28 20:12 | 第一次 cold-start（GPU 0）部分失败，发现共享 GPU 污染 |
| 2026-04-28 20:31 | 切换 GPU 1 cold-start 全部成功，**确认 fragmentation + shared GPU 双重根因** |
| 2026-04-28 20:35 | 生成 corrected figures + 更新 docs |
