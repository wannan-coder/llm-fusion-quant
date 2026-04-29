# UniQuant Phase 1 里程碑表（12 周）

> **核心原则**：最大化复用现 `adaptive_kv_quant` 主项目代码与产物。Phase 1 只新写"主项目缺的部分"。
> 时间窗口：3 个月（12 周）。
> 完成判据：每个里程碑列出**复用资产**+**新增交付物**两栏，新增交付物可 check。

---

## 0. 复用 vs 新写边界（一张表说明白）

### 0.1 主项目资产（直接复用，**不改不抄**）

| 资产 | 路径 | 用途 |
|---|---|---|
| AWQ Qwen2-7B 量化模型 | [`models/qwen2-7b-awq/`](../../models/qwen2-7b-awq/) | W4 baseline，**不需重新量化** |
| AWQ Llama-2-7B 量化模型 | [`models/llama-2-7b-awq/`](../../models/llama-2-7b-awq/) | 同上 |
| AWQ Llama-3-8B 量化模型 | [`models/llama-3-8b-awq/`](../../models/llama-3-8b-awq/) | 同上 |
| KV sensitivity probe | [`quantization/kivi/sensitivity.py`](../../quantization/kivi/sensitivity.py) | **直接 import**，KV probe 不需新写 |
| KIVI 布局 Triton 实现 | [`quantization/kivi/fused_attention_v2.py`](../../quantization/kivi/fused_attention_v2.py) | KV 量化 backend，直接 import |
| Cache patch 模块 | [`quantization/kivi/patch.py`](../../quantization/kivi/patch.py) | model.generate 注入 cache 类 |
| 自回归 PPL 评测器 | [`eval/autoregressive_ppl.py`](../../eval/autoregressive_ppl.py) | 评测 PPL，直接 import |
| 系统 profiler | [`eval/profile_decode_v2.py`](../../eval/profile_decode_v2.py) | 测 tps/peak_mem，直接 import |
| Python venv | [`venv/`](../../venv/) | 环境，pip install 额外包即可 |

**这些资产 Phase 1 一行不动。**

### 0.2 主项目没有，必须新写的（这才是 Phase 1 真正工作量）

| 模块 | 位置 | 工作量 |
|---|---|---|
| **W sensitivity probe** | `proposals/uniquant_phase1/sensitivity/probe_w.py` | 新写，~150 行 |
| **A sensitivity probe** | `proposals/uniquant_phase1/sensitivity/probe_a.py` | 新写，~150 行 |
| **联合 calibration 编排器** | `proposals/uniquant_phase1/sensitivity/calibrate_unified.py` | 新写，~100 行（内部 import 主项目的 KV probe）|
| **Lagrangian solver** | `proposals/uniquant_phase1/solver/lagrangian_solver.py` | 新写，~200 行 |
| **SmoothQuant W8A8 baseline** | `proposals/uniquant_phase1/baselines/smoothquant_*` | 新加（用 llmcompressor 工具） |
| **QuaRot W4A4 baseline** | `proposals/uniquant_phase1/baselines/quarot_*` | 新加（最难，可能降级 W8） |
| **UniQuant 端到端 runner** | `proposals/uniquant_phase1/run_uniquant_qwen2.py` | 新写，~100 行 |

### 0.3 总工作量重新估算

| 类别 | 主项目能给的 | Phase 1 实际新写 |
|---|---|---|
| LOC | ~18,800（不动） | ~700-900 行新代码 |
| 量化模型 | 3 个 AWQ 已就位 | 0 个（不重复量化）|
| 评测脚本 | PPL + profiler 完整 | 0 个（直接复用） |
| 文档 | 项目约定齐全 | 仅 sibling .md + 阶段 findings |

→ Phase 1 **真实工作量约为重新做的 1/3**。所以 12 周里有时间做更深入的探索（如多模型 sensitivity 一致性验证）。

---

## 1. Phase 1 整体甘特图

```mermaid
gantt
    title UniQuant Phase 1 (12 周) 时间表
    dateFormat YYYY-MM-DD
    axisFormat %m/%d

    section M1 文献+环境+baseline
    M1.1 文献深读 6 篇            :m11, 2026-05-04, 14d
    M1.2 venv 扩装 + 验证主项目资产可用 :m12, after m11, 3d
    M1.3 SmoothQuant baseline      :m13, after m12, 4d
    M1.4 QuaRot baseline           :m14, after m13, 7d

    section M2 跨模态 sensitivity
    M2.1 W sensitivity probe       :m21, after m14, 7d
    M2.2 A sensitivity probe       :m22, after m21, 7d
    M2.3 联合 calibration 编排器   :m23, after m22, 7d

    section M3 联合优化器
    M3.1 Lagrangian greedy v1      :m31, after m23, 7d
    M3.2 Qwen2-7B 端到端验证        :m32, after m31, 7d
    M3.3 多模型 sensitivity 验证    :m33, after m32, 4d
    M3.4 Phase 1 总结 + Phase 2 决策:m34, after m33, 3d
```

---

## 2. Month 1（W1-W4）：文献 + 环境 + 真正需要新加的 baseline

### M1.1 — Week 1-2：6 篇核心论文深读

**新增交付物**：
- [`literature/reading_list.md`](literature/reading_list.md) 中 6 篇笔记完成

**复用**：—

详见 [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md) §M1.1。

---

### M1.2 — Week 3 前半（3 天）：环境扩装 + 验证主项目资产可用

**复用**：
- ✅ 主项目 venv：`source ../../venv/bin/activate`，已有 torch / transformers / triton / autoawq
- ✅ AWQ Qwen2-7B 量化模型：[`models/qwen2-7b-awq/`](../../models/qwen2-7b-awq/)
- ✅ PPL 评测器：[`eval/autoregressive_ppl.py`](../../eval/autoregressive_ppl.py)

**新增交付物**：
- [`env/setup.md`](env/setup.md) —— 主项目 venv 上额外 pip install 哪些包（llmcompressor 等），版本记录
- [`baselines/sanity_check.md`](baselines/) —— 跑一次主项目 PPL 评测器，验证 Qwen2-7B AWQ + FP16 KV 数字落在 5.32 附近（与 [`THESIS_DATA_INDEX.md`](../../THESIS_DATA_INDEX.md) §2 的 5.316 一致）

**任务清单**：
- [ ] `source venv/bin/activate`
- [ ] `pip install llmcompressor==0.5.0`（SmoothQuant 工具）
- [ ] 写 sanity_check 脚本，复用主项目 `eval/autoregressive_ppl.py`，跑 AWQ Qwen2-7B + FP16 KV，确认 PPL ≈ 5.32
- [ ] 记录 pip freeze 到 [`env/installed_packages.txt`](env/)

**完成判据**：sanity_check 输出的 PPL 数字与主项目 [`THESIS_DATA_INDEX.md`](../../THESIS_DATA_INDEX.md) §2 一致（差距 ≤1%）。

**预算压缩理由**：之前 1 周缩到 3 天——因为不重新量化 AWQ，只装额外包 + sanity check。

---

### M1.3 — Week 3 后半（4 天）：SmoothQuant W8A8 baseline

**新增交付物**：
- [`baselines/smoothquant_qwen2_7b/`](baselines/) —— 量化后的 SmoothQuant 模型
- [`baselines/reproduction_log.md`](baselines/reproduction_log.md) —— 记录 SmoothQuant Qwen2-7B WikiText-2 PPL（预期 5.40-5.55）

**复用**：
- ✅ 主项目 PPL 评测器（[`eval/autoregressive_ppl.py`](../../eval/autoregressive_ppl.py)）
- ✅ 主项目 venv（pip 装的 llmcompressor 在 M1.2 已就位）

**任务清单**：
- [ ] 用 `llmcompressor` 工具量化 Qwen2-7B → W8A8
- [ ] 跑主项目的 PPL 评测器，把数字写进 reproduction_log.md
- [ ] 与 SmoothQuant 论文报道数字（如有 Qwen2 的）对照

**完成判据**：SmoothQuant Qwen2-7B PPL 数字落地。

---

### M1.4 — Week 4：QuaRot W4A4 baseline（最难，可能延期）

**新增交付物**：
- [`baselines/quarot_qwen2_7b/`](baselines/) —— 量化后的 QuaRot 模型
- [`baselines/reproduction_log.md`](baselines/reproduction_log.md) 更新

**复用**：
- ✅ 主项目 PPL 评测器
- ✅ 主项目 venv

**任务清单**：
- [ ] clone QuaRot 官方仓库到 `external/QuaRot/`（不进 git）
- [ ] 跟着官方 README 在 Llama-2-7B 上复现一次（有现成对照数字）
- [ ] 迁移到 Qwen2-7B（已知坑：hidden_size=3584 不是 2 的幂，需 random Hadamard）
- [ ] 跑 PPL，记录到 reproduction_log.md

**风险预案**：
- 如果 W4A4 完整 QuaRot 跑不通：降级到 W8A8 simplified（只用 SmoothQuant-style migrate，不用 rotation），并在 reproduction_log.md 注明
- 时间不够：跳过 QuaRot，Phase 1 只用 AWQ + SmoothQuant 作 baseline，QuaRot 延到 Phase 2

**完成判据**：要么 W4A4 跑通、要么 W8A8 simplified 跑通、要么明确放弃。

---

## 3. Month 2（W5-W7）：跨模态 Sensitivity Probe

### M2.1 — Week 5：W sensitivity probe（**真正新写的核心代码**）

**新增交付物**：
- [`sensitivity/probe_w.py`](sensitivity/probe_w.py) —— W sensitivity 探针（~150 行）
- [`sensitivity/probe_w.md`](sensitivity/probe_w.md) —— 模块说明
- [`results/sensitivity_w_qwen2_<TS>/`](results/) —— Qwen2-7B 的 W sensitivity 表 + 柱状图

**复用**：
- ✅ AWQ Qwen2-7B 量化模型（[`models/qwen2-7b-awq/`](../../models/qwen2-7b-awq/)）
- ✅ 主项目 PPL 评测器（间接验证 W 量化质量）

**任务清单**：
- [ ] 实现 forward hook 收集每层 hidden state（参考主项目 [`quantization/kivi/sensitivity.py`](../../quantization/kivi/sensitivity.py) 的 hook 套路）
- [ ] 实现"临时把第 l 层 W 量化到 b bits"的逻辑（不需重新量化整个模型，只换单层 weight tensor 即可）
- [ ] 跑 32 层 × {2, 4} bit_levels = 64 次 forward
- [ ] 输出归一化 sensitivity 表（除以 FP16 输出方差）

**关键复用点**：
```python
# probe_w.py 文件头
from quantization.kivi.sensitivity import _quant_mse  # 复用主项目的量化误差函数（如果适用）
# ...自己写 W-specific 的 hook 与逻辑
```

**完成判据**：在 Qwen2-7B 上跑出 32 层 × 2 bit_levels 的 sensitivity 数字 + 柱状图。

---

### M2.2 — Week 6：A sensitivity probe（**真正新写的核心代码**）

**新增交付物**：
- [`sensitivity/probe_a.py`](sensitivity/probe_a.py)（~150 行）
- [`sensitivity/probe_a.md`](sensitivity/probe_a.md)
- [`results/sensitivity_a_qwen2_<TS>/`](results/) —— A sensitivity 表 + 柱状图

**复用**：同 M2.1

**任务清单**：
- [ ] 实现 static A 量化（per-channel max-based），简单实现
- [ ] 收集每层 activation 张量，量化前后对比 attention/FFN 输出 MSE
- [ ] 注意 A outlier 处理：先用最简单 max-based，如果某层 INT4 PPL 完全崩坏再加 SmoothQuant migrate
- [ ] 输出归一化 sensitivity 表

**预期问题**：A 数字可能比 W/KV 大很多（outlier 主导）。如果出现，在 [`docs/sensitivity_unification.md`](docs/) 写出归一化方案。

**完成判据**：A sensitivity 数字与 W、KV 数字量级可比（max/min ratio ≤ 100）。

---

### M2.3 — Week 7：联合 calibration 编排器（**直接 import 主项目 KV probe**）

**新增交付物**：
- [`sensitivity/calibrate_unified.py`](sensitivity/calibrate_unified.py)（~100 行编排逻辑）
- [`sensitivity/calibrate_unified.md`](sensitivity/calibrate_unified.md)
- [`results/sensitivity_unified_qwen2_<TS>/sensitivity_table.json`](results/) —— 完整 3 模态表
- [`docs/sensitivity_unification.md`](docs/) —— 跨模态归一化方案设计 + 验证

**复用**（关键！这就是用户提的"为什么不能直接用现工作"）：
```python
# calibrate_unified.py 的核心：
from quantization.kivi.sensitivity import run_sensitivity_analysis as run_kv_sensitivity
from .probe_w import run_w_sensitivity
from .probe_a import run_a_sensitivity

def calibrate_unified(model, calib_data, bit_levels=[2, 4]):
    """三模态联合 calibration，KV 复用主项目，W 和 A 用本目录新写的探针"""
    sens_w  = run_w_sensitivity(model, calib_data, bit_levels)
    sens_a  = run_a_sensitivity(model, calib_data, bit_levels)
    sens_kv = run_kv_sensitivity(model, calib_data, num_samples=128)  # ← 主项目！

    # 统一归一化（除以 FP16 输出方差）+ 拼成统一表
    return unify_sensitivity_table(sens_w, sens_a, sens_kv)
```

→ **KV sensitivity 一行 import，零行重写**。

**完成判据**：
- ✅ 输出 3 模态 sensitivity table JSON
- ✅ 柱状图：每层 6 bar（W/A/KV × 2 bits）
- ✅ 三模态量级 comparable（max/min ratio < 100）

---

## 4. Month 3（W8-W12）：Lagrangian Solver + 端到端验证

> 注：原 W8 已被 M2.3 的联合编排器占用，从 W9 开始 M3 实际是 4 周（W9-W12）

### M3.1 — Week 9-10：Lagrangian solver v1

**新增交付物**：
- [`solver/lagrangian_solver.py`](solver/lagrangian_solver.py)（~200 行）
- [`solver/lagrangian_solver.md`](solver/lagrangian_solver.md)
- [`solver/test_solver.py`](solver/) —— 5 个单元测试用例

**复用**：—（纯算法层，不需要主项目代码）

**任务清单**：见 [`solver/design.md`](solver/design.md)（已写）+ [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md) §M3.1

**完成判据**：单元测试 5/5 通过；solver 在 mock sensitivity 表上能输出合理 config。

---

### M3.2 — Week 11：Qwen2-7B 端到端验证（**最大复用主项目**）

**新增交付物**：
- [`run_uniquant_qwen2.py`](run_uniquant_qwen2.py)（~100 行编排脚本）
- [`results/uniquant_v1_qwen2_<TS>/RESULTS_OVERVIEW.md`](results/) —— PPL 数字 + 与 baseline 对照

**复用**（关键！）：
```python
# run_uniquant_qwen2.py 的核心
from sensitivity.calibrate_unified import calibrate_unified
from solver.lagrangian_solver import solve

# 主项目复用：
from quantization.kivi.fused_attention_v2 import (   # ← KV 量化 backend
    AdaptiveKIVIStyleQuantizedKVCache,
)
from quantization.kivi.patch import patch_model_for_adaptive_fused_v2  # ← cache 注入
from eval.autoregressive_ppl import evaluate_ppl     # ← PPL 评测

def main():
    model = load_awq_model("../../models/qwen2-7b-awq/")  # ← 主项目 AWQ 模型！
    sens = calibrate_unified(model, calib_data)
    config = solve(sens, budget_avg_bits=5.0, eps_ppl=0.02, ...)

    # 把 config 应用到模型：
    # - W: 主项目已是 AWQ W4
    # - A: 用 SmoothQuant migrate（M1.3 新加的工具）
    # - KV: 用主项目的 patch_model_for_adaptive_fused_v2()，传 layer-wise nbit map
    apply_uniquant(model, config)

    ppl = evaluate_ppl(model, "wikitext-2")
    print(f"UniQuant @ 5 bits: PPL = {ppl}")
```

→ 这个脚本里**主项目代码占 60%，新代码占 40%**——这才是合理的复用比例。

**完成判据**：
- ✅ UniQuant v1 在 Qwen2-7B 上跑出 effective_bits=5 的 PPL 数字
- ✅ 与 AWQ + KIVI INT2 串联（avg ≈ 5 bits）的 PPL 对照（写在同一表格）
- ⭐ 不要求初版超越 baseline，只要 pipeline 能闭合即可

---

### M3.3 — Week 12 前半（4 天）：跨模型 sensitivity 一致性验证

**新增交付物**：
- [`results/sensitivity_unified_llama2_<TS>/`](results/) —— Llama-2-7B 的 3 模态 sensitivity 表
- [`results/sensitivity_unified_llama3_<TS>/`](results/) —— Llama-3-8B 同上
- [`docs/cross_model_sensitivity.md`](docs/) —— 三模型 sensitivity pattern 对照分析

**复用**：
- ✅ 三个 AWQ 模型已就位（[`models/llama-2-7b-awq/`](../../models/llama-2-7b-awq/) / [`models/llama-3-8b-awq/`](../../models/llama-3-8b-awq/)）
- ✅ M2.3 的 calibrate_unified 编排器（一键跑）

**因为不重复量化，省下大量时间**——M3.3 因此可加量到 3 模型。

**完成判据**：3 模型 sensitivity table 全部就位；对照表显示哪些层是跨模型一致敏感、哪些是模型独有。

---

### M3.4 — Week 12 后半（3 天）：Phase 1 review

详见 [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md) §M3.4。

**新增交付物**：
- [`docs/phase1_review.md`](docs/) —— Phase 1 完成情况自查 + Phase 2 决策

---

## 5. Phase 1 完成度自查表（W12 时填）

| 检查项 | 是否完成 | 备注 |
|---|---|---|
| 6 篇核心论文笔记 | [ ] | |
| 主项目资产 sanity check（M1.2）| [ ] | |
| SmoothQuant baseline | [ ] | |
| QuaRot baseline | [ ] | 或降级方案 |
| W sensitivity probe + Qwen2 数据 | [ ] | |
| A sensitivity probe + Qwen2 数据 | [ ] | |
| 联合 calibration 编排器 | [ ] | KV probe 必须通过 import 主项目 |
| Lagrangian solver v1 + 单元测试 | [ ] | 5/5 通过 |
| Qwen2-7B 端到端跑通 | [ ] | PPL 数字落地，初版不强求超 baseline |
| **3 模型 sensitivity 一致性数据** | [ ] | **加分项**（因复用主项目模型而获得的额外时间收益） |

**Phase 2 决策表**：

| 完成情况 | 决策 |
|---|---|
| ≥ 9/10 | ✅ 进入 Phase 2（联合优化主实验，扩到 3 模型 PPL 对照）|
| 6-8/10 | ⚠ 延期 1 个月补 Phase 1 |
| ≤ 5/10 | ❌ 重审方向：考虑切到只做 W+KV 联合（去掉 A） |

---

## 6. 风险登记表

| 风险 | 概率 | 影响 | 应对 |
|---|---|---|---|
| QuaRot 复现失败（W4A4 跑不通）| 中 | 中 | 降级到 W8A8 simplified；或跳过，Phase 1 只用 AWQ + SmoothQuant 作 baseline |
| A sensitivity 量级与 W/KV 不可比 | 中 | 高 | M2.3 加归一化校验，必要时换 metric（cosine similarity）|
| Lagrangian greedy 收敛到不合理配置 | 中 | 中 | 加随机 restart |
| pip install llmcompressor 与主项目 venv 冲突 | 低 | 低 | 必要时新建独立 venv（最后选项） |
| 主项目代码 import 失败（路径问题）| 低 | 中 | sys.path 配置 + `from .. import` 相对引用 |

---

## 7. 复用边界承诺

Phase 1 期间承诺：

- ❌ **不修改** `adaptive_kv_quant/quantization/`、`experiments/`、`results/`、`docs/phase6a*` 任何已存在文件
- ❌ **不重新量化** 主项目已有的 AWQ 模型
- ❌ **不重新实现** 主项目已有的 KV sensitivity probe
- ❌ **不重新实现** 主项目已有的 PPL 评测 / 系统 profiler
- ✅ **直接 import** 主项目模块（`from quantization.kivi.sensitivity import ...`）
- ✅ **直接读** 主项目 [`models/`](../../models/) 下的量化模型
- ✅ **新功能** 只在 `proposals/uniquant_phase1/` 下实现

如果发现需要修改主项目代码，**先停下与导师讨论**，决定是放进现工作还是 UniQuant。

---

## 8. 一句话总结

> Phase 1 真正新写约 700-900 行代码（W/A probe + 联合 calibration 编排器 + Lagrangian solver + 端到端 runner），其余 KV probe、PPL 评测、Triton kernel、AWQ 模型全部直接复用主项目。这让 12 周内可以扩到 3 模型 sensitivity 验证，而不仅 Qwen2-7B 单点。
