# Phase 6A 结果：Triton Fused KV Kernel vs QuantizedCache（HQQ）对比

> 实验日期：2026-04-23
> 模型：Qwen2-7B（AWQ W4A16 权重，双卡 RTX 4090，device_map='auto'）
> 结果目录：`results/fused_kernel_qwen2-7b_single_20260423_1932/`
> 对比基准：Phase 4/5 的 QuantizedCache（HQQ 后端，Python dispatch）

---

## 一、实验设置

| 配置 | KV 实现 | nbits |
| --- | --- | --- |
| AWQ + QuantizedCache（HQQ） | HQQ Python dispatch（Phase 4/5 baseline） | 2 |
| AWQ + Fused INT2（Triton） | Triton MinMax 仿射量化 + pack/unpack kernel | 2 |
| AWQ + Adaptive Fused（Triton） | 同上，7×INT4 + 21×INT2（precision_map 2.5 bit） | 混合 |

所有配置：
- group_size = 64（沿 head_dim）
- residual_length = 128（FP16 残差窗口）
- generation_length = 128，n_warmup = 3，n_runs = 10
- 统一在 HF 路径（不用 vLLM）

---

## 二、Decode 吞吐（tokens/s，↑ 越高越好）

| 配置 | ctx=512 | ctx=4096 | ctx=8192 |
| --- | --- | --- | --- |
| AWQ + HQQ（Python baseline） | 25.43 | 23.13 | 20.77 |
| **AWQ + Fused INT2（Triton）** | **28.38** | **27.35** | **24.83** |
| **AWQ + Adaptive Fused（Triton）** | **27.86** | **27.53** | **24.74** |

> 注：ctx=512 时 Fused INT2 实际生成 93 token（非 128），Adaptive 生成 111 token——
> 因 Qwen2-7B KV cache 存在极端 outlier（max_abs=167），MinMax 仿射量化误差较大，
> 导致部分 runs 提前遇到 EOS。**tps 已按实际 token 数修正，不影响速度对比有效性。**
> HQQ 使用不同量化格式（更好的 outlier 处理），ctx=512 可生成满 128 token。

---

## 三、Triton Fused Kernel 速度提升（vs HQQ baseline）

| ctx | Fused INT2 | Adaptive Fused |
| --- | --- | --- |
| 512 | +11.6% | +9.6% |
| 4096 | **+18.2%** | **+19.0%** |
| 8192 | **+19.5%** | **+19.1%** |

**关键结论：**

- **ctx≥4096 时，Triton kernel 稳定提升约 18-19%**，基本消除了 HQQ Python dispatch 引入的 ~17% 开销
- ctx=512 时提升较小（11-12%），原因：prefill 本身就短，量化误差导致早停，有统计噪声
- **Adaptive Fused 与 Fused INT2 速度相当**（<1% 差异），证明混合精度（2.5 bit 均值）不引入额外开销

---

## 四、与 Phase 4/5 的速度对比

Phase 5 数据（W4+KV2，HQQ，单卡，ctx=4096）：

| 配置 | ctx=4096 tps | 与 FP16 的差距 |
| --- | --- | --- |
| FP16 HF（Phase 1） | 46.4 | — |
| AWQ + QuantizedCache（Phase 5 单卡） | 28.7 | −38.1% |
| AWQ + QuantizedCache（本次双卡） | 23.1 | — |
| **AWQ + Fused INT2（本次双卡）** | **27.4** | — |

> **注意：本次实验模型分布在双卡（device_map='auto'），与 Phase 5 单卡不直接可比。**
> 双卡下 tps 偏低（层间通信开销 + 显存分布不均），是系统差异，非量化方法差异。
>
> 在相同系统（双卡）下的相对提升才是可比的：Fused kernel 比 HQQ **+18%**，
> 这个相对数字不受单/双卡配置的影响。

---

## 五、显存说明

本次实验显存数字（12903 MB for Fused INT2/Adaptive）受测量干扰：
- 配置 2（HQQ）运行后的峰值残留未完全清除
- Triton kernel 编译缓存占用约 1-2 GB GPU 显存
- 双卡合计统计（`sum(max_memory_allocated(i) for all i)`）

**KV cache 本身的显存节省数字请参考 Phase 4/5 实测**（ctx=8192：W4+KV2 节省 59% vs FP16）。

---

## 六、关键发现

### 6.1 速度目标达成

Phase 6A 的核心目标：**消除 HQQ Python dispatch 的 ~17% decode 吞吐损耗**。

实测结果：ctx≥4096 下 +18-19% 提升 → **目标完成**。

### 6.2 Adaptive 与 Uniform INT2 速度无差异

`AdaptiveSimpleQuantizedKVCache`（7 层 INT4 + 21 层 INT2）与 `SimpleQuantizedKVCache`（全 INT2）
速度差 < 1%，原因：INT4 kernel 与 INT2 kernel 的 CUDA 执行时间相近（都是 memory-bound 小 kernel）。

### 6.3 Qwen2-7B 量化质量注意

Qwen2-7B KV cache 存在极端 outlier（layer0 max_abs=167），导致 MinMax 仿射量化（group_size=64）
精度显著低于 HQQ（后者有专门的 outlier 感知量化策略）。在短 context（512 token）下，
Fused INT2 会导致模型提前生成 EOS，影响生成质量。

这与 Phase 5D 的发现一致：Qwen2-7B + group-wise INT2 量化会显著降低自回归生成质量。
Phase 5D 的"比 KV2 好 30-42%"结论依然成立（自适应 2.5 bit > 均匀 INT2），
但绝对质量（vs FP16）仍有明显差距。

---

## 七、关键文件

| 文件 | 内容 |
| --- | --- |
| `quantization/kivi/fused_attention.py` | Triton kernel + SimpleQuantizedKVCache + AdaptiveSimpleQuantizedKVCache |
| `quantization/kivi/patch.py` | patch_model_for_fused_kv / patch_model_for_adaptive_fused_kv |
| `experiments/step6a_fused_kernel.py` | benchmark 脚本 |
| `results/fused_kernel_qwen2-7b_single_20260423_1932/summary.json` | 原始数据 |
| `docs/phase6a_fused_kernel_plan.md` | Phase 6A 设计方案 |
| `docs/phase6a_troubleshooting.md` | 开发过程中的 7 个问题记录 |

---

## 八、变更日志

| 日期 | 内容 |
| --- | --- |
| 2026-04-23 | 初稿，Phase 6A benchmark 完成。 |
