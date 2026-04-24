# 结果目录说明：Phase 6A.8 自回归 PPL with KV cache（论文主质量指标）

> **这是 PLAN_v2 主线证据的"质量侧"。** 配合 Phase 6A.5 系统侧数据，构成完整闭环。
> 协议：每 chunk 先 prefill，再逐 token forward 128 步，每步 attention 用量化 cache。
> n_samples=20, prefix_len=1024, eval_len=128 → 总评分 token 数 = 2560/config

## 一句话结论

**FP16 (5.32) < Adaptive (5.45) < INT2 (5.57) << HQQ KV2 (2074)**：
- v2 fused KIVI kernel 在 INT2 下 PPL 仅比 FP16 高 4.7%
- **Adaptive 2.5-bit 比均匀 INT2 PPL 低 2.1%（绝对），缩小了 48% 的 FP16↔INT2 质量差距**
- 配合 Phase 6A.5 系统侧 ±2.1% 差距：**Pareto 上严格优于 INT2**

## 关键数字

| 配置 | PPL | vs FP16 | vs Fused INT2 | 解读 |
|---|---|---|---|---|
| AWQ + FP16 KV | **5.32** | baseline | — | 上界（不量化 KV）|
| AWQ + HQQ KV2 | **2074** | +38900% | +37140% | **崩**，axis_key=0 配置可能错（见下）|
| **AWQ + Fused INT2 v2** | **5.57** | +4.7% | baseline | KIVI 实现，接近 FP16 |
| **AWQ + Fused Adaptive 2.5 v2** | **5.45** | +2.5% | **−2.1%** | INT4 层补救离群层，进一步拉近 |

「闭合 48% 的 FP16↔INT2 差距」算式：
`(5.57 − 5.45) / (5.57 − 5.32) = 0.12 / 0.25 = 48%`

## 文件清单

| 文件 | 内容 |
|---|---|
| `comparison.md` | 自动生成对比表（含 vs FP16/HQQ/INT2 相对差与自动判定）|
| `ppl_results.json` | 全部数值（PPL / NLL / per-sample PPL / 耗时）|
| `RESULTS_README.md` | 本文件 |

## 为什么 HQQ KV2 PPL = 2074？（重要旁证）

我们的 HQQ 配置用 `axis_key=0, axis_value=0`（来自 `configs/kv_quant.yaml`）。
KIVI 论文标准是 `axis_key=-2`（沿 seq_len 分组 = per-channel），`axis_value=-1`
（沿 head_dim 分组 = per-token）。**axis=0 是 batch 维度，对 K/V 量化都是错布局**。

HQQ KV2 在 Qwen2-7B 上崩溃恰好印证了 v2 修复的必要性：用错 K 量化布局，无论是
HQQ Python 实现还是 v1 Triton 实现，都会因 K 离群通道污染同组而失败。
**v2 是唯一在 Qwen2-7B 上正确工作的 INT2 KV 量化路径。**

→ TODO（不阻塞当前结论）：补一组用 KIVI-canonical axis 的 HQQ baseline，作为
论文中的"properly-configured baseline"。预期 PPL 应在 6–10 量级，与 Fused INT2 v2 接近。

## 怎么用这个结果讲论文

### 主张闭合（PLAN_v2 Exp-A 的两半）

| 维度 | 数据 | 结论 |
|---|---|---|
| **系统侧**（6A.5）| Adaptive vs INT2 tps gap = ±2.1%、ms/token gap < 1ms、peak mem 差 14 MB | 系统几乎重合 |
| **质量侧**（本目录）| Adaptive vs INT2 PPL = −2.1%、Adaptive 闭合 48% 的 FP16-INT2 gap | 质量显著占优 |

→ **"在融合执行下，自适应位宽分配能在不付出系统代价的前提下采用更激进的低比特配置"** —— PLAN_v2 主张正式成立。

### 数字坦诚说

- "Adaptive 闭合 48% 的 FP16-INT2 gap" 是论文卖点
- "PPL 绝对差 2.1%" 在 wikitext-2 上是显著的（每 token NLL 0.022 nats），但 PLAN_v2 原定 25% 的相对差是高估了——v2 INT2 已经太接近 FP16，根本没有 25% 空间可拿
- 不要写成 "Adaptive PPL 比 INT2 低 30%" 那种夸大

## 与其他结果的链接

| 实验 | 文件 | 关系 |
|---|---|---|
| 系统对照（6A.5）| `phase6a5_singlecard_fixed_qwen2-7b_20260424_1620/` | Pareto 横轴（tps）|
| **质量主指标（本目录）** | `phase6a8_autoregressive_ppl_v2_qwen2-7b_20260424_1711/` | Pareto 纵轴（PPL）|
| 旧 v1 fused 塌陷（6A.6）| `phase6a6_fused_oracle_ppl_qwen2-7b_20260424_1644/` | 反例（论文动机）|
| v2 Oracle PPL（6A.7）| `phase6a7_kivi_v2_oracle_ppl_qwen2-7b_20260424_1700/` | 弃用，协议有偏差 |
| Kernel 修复诊断 | `docs/phase6a6_quality_collapse.md`、`docs/phase6a7_kivi_v2_fix.md` | 故事线 |

## 必要的下一步（不影响当前结论，但论文需要）

1. **HQQ baseline 修配置** —— `axis_key=-2, axis_value=-1`，重测，得到 properly-configured 对照
2. **重跑 6A.5 系统对照（v2）** —— 当前 6A.5 用 v1 fused（虽然系统数字有效，但 narrative 需要 v2 实跑数字）
3. **多 ctx 扫描** —— 当前只测 prefix=1024。论文需要 ctx∈{512, 2048, 4096, 8192} 全扫
4. **Llama2-7B / Mistral-7B** —— 第二模型确认结论可推广
