# UniQuant Phase 1 工作目录

> 这是 **UniQuant 研究方向 Phase 1 阶段**（前 3 个月）的独立工作目录。
> **不修改主项目代码**，但**最大化复用主项目已有产物**（量化模型、Triton kernel、KV sensitivity probe、PPL 评测器）。

---

## 0. 这个目录是什么 / 不是什么

**是**：
- ✅ Proposal 2（[`docs/research_proposal_2_joint_wak_quant.md`](../../docs/research_proposal_2_joint_wak_quant.md)）的具体执行入口
- ✅ Phase 1（前 3 个月）所有计划、文献、新代码、新结果的归宿
- ✅ 与主项目代码逻辑隔离的"扩展层"（在主项目之上叠加新功能，不改主项目）

**不是**：
- ❌ 重新实现主项目已有功能的目录（KV sensitivity / PPL 评测 / KIVI Triton kernel 都直接 import 主项目）
- ❌ 重新量化 AWQ 模型的目录（主项目 [`models/`](../../models/) 下 3 个 AWQ 模型直接用）
- ❌ 现工作的延续目录（不在这里改 `quantization/kivi/` 代码）

---

## 1. 复用 vs 新写边界（Phase 1 核心约束）

### 1.1 直接复用主项目的资产（不重写、不重做）

| 资产 | 路径 | 用法 |
|---|---|---|
| AWQ 量化模型 × 3 | [`models/qwen2-7b-awq/`](../../models/qwen2-7b-awq/) 等 | `AutoAWQForCausalLM.from_quantized(...)` 加载 |
| KV sensitivity probe | [`quantization/kivi/sensitivity.py`](../../quantization/kivi/sensitivity.py) | `from quantization.kivi.sensitivity import run_sensitivity_analysis` |
| KIVI Triton kernel | [`quantization/kivi/fused_attention_v2.py`](../../quantization/kivi/fused_attention_v2.py) | `from quantization.kivi.fused_attention_v2 import AdaptiveKIVIStyleQuantizedKVCache` |
| Cache patch | [`quantization/kivi/patch.py`](../../quantization/kivi/patch.py) | `from quantization.kivi.patch import patch_model_for_adaptive_fused_v2` |
| PPL 评测器 | [`eval/autoregressive_ppl.py`](../../eval/autoregressive_ppl.py) | `from eval.autoregressive_ppl import evaluate_ppl` |
| 系统 profiler | [`eval/profile_decode_v2.py`](../../eval/profile_decode_v2.py) | 直接复用 |
| Python venv | [`venv/`](../../venv/) | `source ../../venv/bin/activate`，pip install 额外包 |

### 1.2 主项目没有，必须新写的（Phase 1 真实工作量）

| 模块 | 位置 | LOC 估 |
|---|---|---|
| **W sensitivity probe** | [`sensitivity/probe_w.py`](sensitivity/) | ~150 |
| **A sensitivity probe** | [`sensitivity/probe_a.py`](sensitivity/) | ~150 |
| 联合 calibration 编排器 | [`sensitivity/calibrate_unified.py`](sensitivity/) | ~100（含 KV import）|
| **Lagrangian solver** | [`solver/lagrangian_solver.py`](solver/) | ~200 |
| solver 单元测试 | [`solver/test_solver.py`](solver/) | ~80 |
| SmoothQuant baseline | [`baselines/`](baselines/) | 用 llmcompressor 工具 |
| QuaRot baseline | [`baselines/`](baselines/) | clone 官方仓库 |
| 端到端 runner | [`run_uniquant_qwen2.py`](run_uniquant_qwen2.py) | ~100 |

→ **总新写约 700-900 行**，复用率约 70%。

---

## 2. 目录结构

```
proposals/uniquant_phase1/
├── README.md                      ← 本文档
├── PHASE1_MILESTONES.md           ← 12 周里程碑（粒度：周 + 交付物，含复用 vs 新写两栏）
├── EXECUTION_PLAN.md              ← 详细执行（每周具体任务 + 复用 import 写法）
│
├── literature/
│   └── reading_list.md            ← 6 篇核心论文阅读清单
│
├── env/
│   ├── setup.md                   ← 主项目 venv 上 pip install 哪些额外包
│   └── installed_packages.txt     ← W3 完成后填
│
├── baselines/
│   ├── reproduction_log.md        ← SmoothQuant / QuaRot 复现日志（AWQ 直接用主项目，不复现）
│   ├── sanity_check.py            ← W3 验证脚本（跑主项目 PPL 评测器确认能 import）
│   └── (smoothquant/quarot 模型文件不进 git)
│
├── sensitivity/
│   ├── design.md                  ← 三模态 probe 设计（含 KV 直接 import 主项目）
│   ├── probe_w.py + probe_w.md    ← W5 新写
│   ├── probe_a.py + probe_a.md    ← W6 新写
│   └── calibrate_unified.py + .md ← W7 新写（KV probe 一行 import）
│
├── solver/
│   ├── design.md                  ← solver 设计
│   ├── lagrangian_solver.py + .md ← W9-W10 新写
│   └── test_solver.py             ← 单元测试
│
├── run_uniquant_qwen2.py          ← W11 端到端 runner（复用主项目 60%）
│
├── results/                       ← Phase 1 产出实验结果
│   └── (空，等 sensitivity 数据填)
│
└── docs/                          ← 阶段性 findings + weekly log
    ├── weekly_log.md
    ├── sensitivity_unification.md ← W7 跨模态归一化设计
    └── phase1_review.md           ← W12 总结
```

## 3. Phase 1 的核心目标（一句话）

**12 周内交付：W/A 新 probe + 联合 calibration 编排器 + Lagrangian solver v1 + Qwen2-7B 端到端跑通 + 3 模型 sensitivity 一致性数据。**

详细里程碑见 [`PHASE1_MILESTONES.md`](PHASE1_MILESTONES.md)，详细执行计划见 [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md)。

## 4. Phase 1 完成后的去向

3 个月后做 **Phase 1 review**，决定下一步：

| 评估结论 | 下一步 |
|---|---|
| ✅ 跨模态 sensitivity 数据干净 + 端到端跑通 | 进入 Phase 2（联合优化主实验，扩 effective_bits 扫描）|
| ⚠ sensitivity 度量在某些 corner case 不可比 | Phase 1.5：补归一化方案，再决定 |
| ❌ Lagrangian solver 完全跑不出可用配置 | 退而做简化版（仅 W+KV 联合，去掉 A）|

---

## 5. 风格约定（与主项目一致）

- 所有新模块写完都配 sibling `.md` 说明输入/输出/作用/何时用
- 实验结果都建独立 timestamp 目录，含 `RESULTS_OVERVIEW.md`
- 图都附 `figures/README.md`
- 踩坑都记录在 `docs/<phase>_findings.md`
- 中文为主，配置 ID / 代码层 key 保留英文
