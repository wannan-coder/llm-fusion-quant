# 学位论文章节大纲 + 数据/图表映射

> 文档定位：把每一章节具体到"哪些数据/图/表来源"+"对应 results 目录路径"。
> 写论文时按本文档逐章节填空，不会漏数据也不会重复。
> 配套：[`thesis_introduction_draft.md`](thesis_introduction_draft.md)（§第 1 章初稿）+ [`THESIS_DATA_INDEX.md`](../THESIS_DATA_INDEX.md)（数据索引）。

---

## 0. 全文结构总览

```mermaid
graph TD
    Ch1["§1 绪论<br/>~3000 字"] --> Ch2["§2 相关工作<br/>~3000 字"]
    Ch2 --> Ch3["§3 背景知识<br/>~3000 字"]
    Ch3 --> Ch4["§4 算法贡献<br/>自适应位宽分配框架<br/>~5000 字"]
    Ch4 --> Ch5["§5 工程贡献<br/>Triton 实现<br/>~4000 字"]
    Ch5 --> Ch6["§6 实验与分析<br/>~8000 字"]
    Ch6 --> Ch7["§7 总结与展望<br/>~2000 字"]

    style Ch4 fill:#d4edda
    style Ch5 fill:#fff3cd
    style Ch6 fill:#d1ecf1
```

总字数预估：**~28000 字**（典型工科硕论 25-35K 字）。

---

## 第 1 章 绪论（~3000 字）

| § | 内容 | 数据 / 图 / 引用 |
|---|---|---|
| 1.1 | 研究背景：长 ctx LLM + KV cache 瓶颈 | 公式 1.1（KV bytes 计算）|
| 1.2.1 | 问题 1：均匀位宽 vs 层间敏感度 | 引用第 4 章 §4.2 sensitivity 数据 |
| 1.2.2 | 问题 2：HQQ 在 Qwen2 PPL 崩坏 | 引用第 6 章 §6.4 主表（PPL = 2076 / 50883） |
| 1.2.3 | 问题 3：相邻方向研究空白 | 引用第 2 章 §相关工作对比表 |
| 1.3 | 本文工作（算法 + 工程）| 引用第 4、5 章 |
| 1.4 | 主要发现 8 项 | 全部要在第 6 章对应小节标号引用 |
| 1.5 | 主要贡献 7 项 | 列表，与 §1.4 呼应 |
| 1.6 | 章节安排 | 全文导览 |

**直接源文件**：[`thesis_introduction_draft.md`](thesis_introduction_draft.md)

---

## 第 2 章 相关工作（~3000 字）

| § | 内容 | 数据 / 图 / 引用 |
|---|---|---|
| 2.1 | LLM 权重量化（AWQ, GPTQ, SqueezeLLM, BiLLM）| 文献综述，无实验 |
| 2.2 | LLM 激活量化（SmoothQuant, QuaRot, QServe）| 文献综述 |
| 2.3 | KV cache 量化（KIVI, GEAR, MiKV）| 文献综述 + 引用 [`docs/related_work_comparison.md`](related_work_comparison.md) §2 |
| 2.4 | 混合精度量化（SqueezeLLM, ZeroQuant-V2）| 文献综述 |
| 2.5 | 本文与代表方法的差异 | **表 2-1**：[`related_work_comparison.md`](related_work_comparison.md) §3 的总表 |
| 2.6 | 本文工作的定位 | 维恩图：(per-layer adaptive) ∩ (KIVI 布局) ∩ (transformers 生态) |

**关键资源**：
- [`docs/related_work_comparison.md`](related_work_comparison.md) —— 整章可直接抄
- §7.1-7.5 英文段落 —— 投英文 venue 时直接 copy

---

## 第 3 章 背景知识（~3000 字）

| § | 内容 | 数据 / 图 / 引用 |
|---|---|---|
| 3.1 | LLM 推理两阶段：prefill / decode | 流程图（mermaid）|
| 3.2 | KV cache 数据结构与体积公式 | 公式 + 表 3-1：3 模型 KV bytes/token 对照 |
| 3.3 | 量化基础（symmetric / asymmetric, per-channel / per-token / group-wise）| 教科书内容，配示意图 |
| 3.4 | KIVI 布局与残差机制 | 图 3-1：K per-channel + V per-token 示意图 |
| 3.5 | KV cache 量化的特殊挑战：K outlier | 图 3-2：Qwen2-7B layer 0 K cache outlier 分布<br/>来源：诊断数据，[`docs/phase6a6_quality_collapse.md`](phase6a6_quality_collapse.md) |
| 3.6 | HuggingFace transformers Cache 接口 | 代码框架图 |

**关键资源**：[`docs/phase6a7_kivi_v2_fix.md`](phase6a7_kivi_v2_fix.md) §设计部分

---

## 第 4 章 自适应位宽分配框架（~5000 字，**算法贡献核心**）

| § | 内容 | 数据 / 图 / 引用 |
|---|---|---|
| 4.1 | 框架总览（Pipeline 图） | 图 4-1：sensitivity calibration → 位宽分配 → 推理 三阶段 mermaid |
| 4.2 | Sensitivity 度量定义 | 公式 4.1：sensitivity_l = (MSE_int2 + V_MSE_int2) / (MSE_int4 + V_MSE_int4) |
| 4.2.1 | 跨层敏感度跨度实证 | **图 4-2**：3 模型 × 32 层 sensitivity 分布柱状图<br/>来源：`results/sensitivity_qwen2-7b_*` + Llama 类似数据 |
| 4.3 | 位宽分配算法 | 算法 4.1：top-N 选择 |
| 4.4 | 位宽消融实验 | **表 4-1 + 图 4-3**：3 模型 × INT4 层数 ∈ {0,4,7,12} 的 PPL 单调下降曲线<br/>来源：`results/phase6a10_*/bitwidth_ablation_*` + `phase6a11_*/bitwidth_ablation_*` |
| 4.4.1 | 关键发现：最优 N 模型相关 | 表格说明 Qwen2=7、Llama-3=12、Llama-2 收益微弱<br/>引用 [`docs/phase6a11_p0_p1_findings.md`](phase6a11_p0_p1_findings.md) |
| 4.5 | 残差长度消融 | **表 4-2 + 图 4-4**：3 模型 × r ∈ {64,128,256,512}<br/>来源：`results/phase6a13_residual_groupsize_*/residual/` |
| 4.5.1 | 结论：r=128 是 elbow（验证 KIVI 默认值合理）| 一段说明 |
| 4.6 | 组大小消融（意外加分项） | **表 4-3 + 图 4-5**：3 模型 × g ∈ {32,64,128}<br/>来源：`results/phase6a13_residual_groupsize_*/groupsize/` |
| 4.6.1 | 关键发现：g=32 一致优于 KIVI 默认 g=64 | 一段说明，3 模型 PPL 改善 0.45-1.51% |
| 4.7 | 与 SqueezeLLM、MiKV 的本质差异 | 引用 [`related_work_comparison.md`](related_work_comparison.md) §2.3, §2.4 |

**关键资源**：
- 代码：[`quantization/kivi/sensitivity.py`](../quantization/kivi/sensitivity.py)
- findings：[`docs/phase6a11_p0_p1_findings.md`](phase6a11_p0_p1_findings.md)、[`docs/phase6a12_phase6a13_findings.md`](phase6a12_phase6a13_findings.md)

---

## 第 5 章 Triton 后端实现（~4000 字，**工程贡献**）

| § | 内容 | 数据 / 图 / 引用 |
|---|---|---|
| 5.1 | 工程动机：HQQ 不能做 KIVI K-per-channel | 引用 §1.2.2，重申生态空白 |
| 5.2 | v1 设计与失败分析（论文动机加强） | **图 5-1**：v1 K 量化布局错误图示<br/>来源：[`docs/phase6a6_quality_collapse.md`](phase6a6_quality_collapse.md) |
| 5.2.1 | v1 在 Qwen2-7B 上 PPL 崩坏（反例）| 表 5-1：v1 vs FP16 oracle PPL = 1094 vs 2.73；生成乱码示例 |
| 5.3 | v2 设计：Transpose-and-Reuse | **图 5-2**：K 转置后复用现成 V-style kernel 的示意图 |
| 5.3.1 | v2 K-per-channel 实现细节 | 引用 [`docs/phase6a7_kivi_v2_fix.md`](phase6a7_kivi_v2_fix.md) |
| 5.4 | Block-loop pack kernel（解决 last_dim 不是 2 的幂的限制）| 算法 5.1：Triton kernel 伪代码 |
| 5.5 | K 残差对齐策略（decode 时 1-token append）| 流程图 |
| 5.6 | KIVI 算法等价性证明 | **表 5-2**：18 个对比 case 量化误差差距 ≤0.01%<br/>来源：[`results/phase6a15_kivi_equivalence_*`](../results/phase6a15_kivi_equivalence_20260428_1129/) + [`docs/phase6a15_kivi_equivalence_findings.md`](phase6a15_kivi_equivalence_findings.md) |
| 5.7 | 不与 KIVI 官方 CUDA kernel 比 tps 的理由 | 引用 [`docs/why_triton_not_kivi_cuda.md`](why_triton_not_kivi_cuda.md) 5 条理由 |
| 5.8 | HuggingFace Cache 接口集成 | 代码示例 + 图 5-3：架构图 |

**关键资源**：
- 代码：[`quantization/kivi/fused_attention_v2.py`](../quantization/kivi/fused_attention_v2.py)（457 行）+ [`patch.py`](../quantization/kivi/patch.py)
- findings：[`docs/phase6a7_kivi_v2_fix.md`](phase6a7_kivi_v2_fix.md)、[`docs/phase6a15_kivi_equivalence_findings.md`](phase6a15_kivi_equivalence_findings.md)

---

## 第 6 章 实验与分析（~8000 字，**全文重头戏**）

### 6.1 实验设置（~1000 字）

| § | 内容 | 数据 / 图 |
|---|---|---|
| 6.1.1 | 模型选择 | 表 6-1：Qwen2-7B / Llama-2-7B / Llama-3-8B 三模型 architecture 对比（含 GQA 差异） |
| 6.1.2 | 硬件平台 | 单卡 RTX 4090 24GB |
| 6.1.3 | 量化基础：AWQ W4A16 | 引用 [`README copy.md`](../README%20copy.md) §Phase 1-2 设置 |
| 6.1.4 | 评估协议 | 自回归 PPL with KV cache（prefix=1024, eval=128, n=20）<br/>+ NIAH（短 ctx + 长 ctx 32K）<br/>+ LongBench（附录补充）<br/>+ 系统 profiler（profile_decode_v2，n_runs=5 mean ± std） |
| 6.1.5 | 对照配置（5 个） | FP16 KV / HQQ axis=0 / HQQ axis=1 / Triton INT2 / Triton Adaptive 2.5-bit；后续加入 Triton INT4 |

### 6.2 主结果：Pareto 严格支配（~1500 字）

| § | 内容 | 数据 / 图 |
|---|---|---|
| 6.2.1 | 三模型 Pareto 主图 | **★ 图 6-1**：[`results/phase6a18_pareto_v6_with_int4_20260429_1451/figures/pareto_main_ctx2048_bs4.png`](../results/phase6a18_pareto_v6_with_int4_20260429_1451/figures/pareto_main_ctx2048_bs4.png)<br/>4 useful 配置，3 模型 panel |
| 6.2.2 | 跨 (ctx, bs) Pareto 一致性 | 图 6-2 至 6-4：`pareto_main_ctx{2048,8192}_bs{1,4}.png` 共 4 张<br/>11/12 panel 严格支配 |
| 6.2.3 | 三模型 PPL 对照表（含 INT4 baseline）| **★ 表 6-2**：3 模型 × 5 配置（FP16 / INT4 / Adaptive / INT2 / HQQ）<br/>来源：[`THESIS_DATA_INDEX.md`](../THESIS_DATA_INDEX.md) §2 已完整列出 |
| 6.2.4 | 关键观察 | 文字解读：Adaptive Pareto 中间档；INT4 几乎无损（叙事重定位） |

### 6.3 系统侧分析（~1500 字）

| § | 内容 | 数据 / 图 |
|---|---|---|
| 6.3.1 | tps × ctx 曲线（3 模型 × 2 bs） | **★ 图 6-5**：[`phase6a17_*/figures/fig1_tps_vs_ctx_3models.png`](../results/phase6a17_system_full_grid_20260428_1557/figures/fig1_tps_vs_ctx_3models.png) |
| 6.3.2 | Triton vs HQQ 加速 heatmap | **★ 图 6-6**：[`phase6a17b_*/figures/fig_speedup_corrected.png`](../results/phase6a17b_oom_boundary_rerun_gpu1_20260428_2014/figures/) |
| 6.3.3 | OOM 边界 map | **★ 图 6-7**：[`phase6a17b_*/figures/fig_oom_map_corrected.png`](../results/phase6a17b_oom_boundary_rerun_gpu1_20260428_2014/figures/)<br/>引用 [`docs/phase6a17b_oom_fragmentation_fix.md`](phase6a17b_oom_fragmentation_fix.md) |
| 6.3.4 | 杀手单点：Llama-2 ctx=8192 bs=4 | 文字 + 表 6-3：FP16 OOM、3 个 Triton 配置 peak memory 严格按 nbits 排序（17.6/18.1/19.7 GB） |
| 6.3.5 | Kernel time breakdown | 表 6-4：dequant 占 decode 8.3%、quantize 0.4%<br/>来源：`phase6a10_*/kernel_breakdown_qwen2-7b/comparison.md` |

### 6.4 消融研究（~1500 字）

| § | 内容 | 数据 / 图 |
|---|---|---|
| 6.4.1 | 位宽消融（3 模型 × 4 个 INT4 层数）| ★ 表 4-1 / 图 4-3 重提（在 §第 4 章已展开）|
| 6.4.2 | 残差消融（3 模型 × 4 个 r 值）| ★ 表 4-2 / 图 4-4 重提 |
| 6.4.3 | 组大小消融（3 模型 × 3 个 g 值，**意外加分项**） | ★ 表 4-3 / 图 4-5 重提，强调 g=32 < g=64 |
| 6.4.4 | KIVI 等价性 defensive test | ★ 表 5-2 重提 |
| 6.4.5 | 校准鲁棒性（如时间允许补）| 待跑：换校准集对比 |

### 6.5 任务级评测（~1500 字）

| § | 内容 | 数据 / 图 |
|---|---|---|
| 6.5.1 | NIAH 短 ctx (≤8K) | **★ 图 6-8**：[`phase6a14_niah_*/heatmaps/heatmap_grid_3models.png`](../results/phase6a14_niah_20260427_2116/heatmaps/heatmap_grid_3models.png)<br/>3 模型所有配置 ≥ 95% accuracy |
| 6.5.2 | NIAH 长 ctx (16K + 32K, Qwen2 only) | **★ 图 6-9**：[`phase6a14c_*/heatmaps/`](../results/phase6a14c_niah_longctx_qwen2_20260428_0027/)<br/>3 配置 ctx=32K 全部 100% accuracy |
| 6.5.3 | LongBench F1（附录） | 表附录 A-1：[`phase6a12_longbench_*/`](../results/phase6a12_longbench_20260427_1925/)<br/>n=20 噪声大，作辅助 |

### 6.6 §第 6 章小结（~500 字）

总结主结果 + 消融关键发现，指向第 7 章讨论。

---

## 第 7 章 总结与展望（~2000 字）

| § | 内容 | 引用 |
|---|---|---|
| 7.1 | 工作总结 | 重申主要贡献 |
| 7.2 | 局限性 | (1) Llama-2 收益微弱（K outlier 温和）<br/>(2) Adaptive 比 INT2 多 1 GB 显存<br/>(3) 未与 GEAR/MiKV 实证对比<br/>(4) 仅在数据中心 GPU 验证，边缘平台未做 |
| 7.3 | 未来工作 | (1) 跨模态联合分配（W/A/KV）→ 见 [`research_proposal_2_joint_wak_quant.md`](research_proposal_2_joint_wak_quant.md)<br/>(2) 边缘部署能效优化 → 见 [`research_proposal_1_energy_aware_ptq.md`](research_proposal_1_energy_aware_ptq.md)<br/>(3) 与 GEAR/MiKV 的实证对比<br/>(4) 集成进 vLLM 等高性能服务框架 |

---

## 附录

| 附录 | 内容 |
|---|---|
| A | LongBench F1 详细数据 |
| B | KIVI 等价性测试 18 case 完整结果 |
| C | v1 fused kernel 失败的诊断详细数据 |
| D | 三模型架构差异（GQA configuration） |
| E | 校准数据预处理细节 |

---

## 配图与表的统一编号建议

| 类型 | 编号格式 | 总数预估 |
|---|---|---|
| 图（Figure）| 图 X-Y | 约 15-20 张 |
| 表（Table）| 表 X-Y | 约 8-12 张 |
| 算法（Algorithm）| 算法 X.Y | 约 2-3 个 |
| 公式（Equation）| (X.Y) | 约 5-10 个 |

---

## 写作时优先级建议

| 优先级 | 章节 | 理由 |
|---|---|---|
| P0（先写）| §第 4 章（算法核心）+ §第 6 章（实验）| 这两章是论文的"产品"，先写就有了核心 |
| P0 | §第 1 章（绪论）| 写完 4+6 后回头写绪论，叙事最准 |
| P1 | §第 5 章（工程实现）| 配合第 4 章，可平行写 |
| P2 | §第 2 章（相关工作）| 已有 [`related_work_comparison.md`](related_work_comparison.md)，整理即可 |
| P3 | §第 3 章（背景）| 教科书内容，最后写 |
| P3 | §第 7 章（总结）| 最后 1-2 周写 |

**推荐写作顺序**：§4 → §6 → §1 → §5 → §2 → §3 → §7。

---

## 数据完整性自查（开始写前 check）

| 数据 | 来源目录 | 状态 |
|---|---|---|
| 主图 Pareto v6 | [`phase6a18_pareto_v6_with_int4_20260429_1451/`](../results/phase6a18_pareto_v6_with_int4_20260429_1451/) | ✅ |
| 系统侧主图 | [`phase6a17_system_full_grid_20260428_1557/`](../results/phase6a17_system_full_grid_20260428_1557/) | ✅ |
| OOM 边界修正 | [`phase6a17b_oom_boundary_rerun_gpu1_20260428_2014/`](../results/phase6a17b_oom_boundary_rerun_gpu1_20260428_2014/) | ✅ |
| INT4 PPL baseline | [`phase6a16_uniform_int4_baseline_20260428_1207/`](../results/phase6a16_uniform_int4_baseline_20260428_1207/) | ✅ |
| 位宽消融（3 模型） | `phase6a10_*/bitwidth_ablation_qwen2-7b/` + `phase6a11_*/bitwidth_ablation_*/` | ✅ |
| residual + groupsize 消融 | [`phase6a13_residual_groupsize_20260427_1944/`](../results/phase6a13_residual_groupsize_20260427_1944/) | ✅ |
| NIAH 短 ctx | [`phase6a14_niah_20260427_2116/`](../results/phase6a14_niah_20260427_2116/) | ✅ |
| NIAH 长 ctx | [`phase6a14c_niah_longctx_qwen2_20260428_0027/`](../results/phase6a14c_niah_longctx_qwen2_20260428_0027/) | ✅ |
| KIVI 等价性 | [`phase6a15_kivi_equivalence_20260428_1129/`](../results/phase6a15_kivi_equivalence_20260428_1129/) | ✅ |
| LongBench | [`phase6a12_longbench_20260427_1925/`](../results/phase6a12_longbench_20260427_1925/) | ✅（n 偏小，作附录）|

→ **所有数据全部就位**，可以开始写。
