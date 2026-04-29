# UniQuant Phase 1 Baseline 复现日志

> 待写：W3-W4 完成 baseline 复现后填写。
> 目的：所有 baseline PPL 数字与原论文 / 主项目数字对照，**确保后续 UniQuant vs baseline 比较有意义**。

---

## 0. AWQ 不在复现列表（直接用主项目）

主项目 [`models/qwen2-7b-awq/`](../../../models/qwen2-7b-awq/)、[`llama-2-7b-awq/`](../../../models/llama-2-7b-awq/)、[`llama-3-8b-awq/`](../../../models/llama-3-8b-awq/) 已经量化好，PPL 数字也在主项目 [`THESIS_DATA_INDEX.md`](../../../THESIS_DATA_INDEX.md) §2 落地：

| 模型 | AWQ + FP16 KV PPL |
|---|---|
| Qwen2-7B | 5.316 |
| Llama-2-7B | 5.131 |
| Llama-3-8B | 6.235 |

→ Phase 1 **不重新量化 AWQ**。M1.2 只跑 sanity_check 验证主项目模型可加载、PPL 可复现。

---

## 1. Phase 1 实际需要复现的 baseline

| Baseline | 模型 | 预期 WikiText-2 PPL（Qwen2-7B） | 是否 Phase 1 必做 |
|---|---|---|---|
| SmoothQuant W8A8 | Qwen2-7B | 5.40-5.55 | ✅ M1.3 |
| QuaRot W4A4 | Qwen2-7B | 5.50-5.80 | ⚠ M1.4（如失败可降级或跳过） |
| QServe W4A8KV4 | Qwen2-7B | 5.40-5.55 | ❌ Phase 2 再考虑 |

校准集统一为 **WikiText-2 train 128 samples**，与主项目一致。

---

## 2. M1.2 — Sanity check（W3 第一天）

**目的**：验证我们能正确加载主项目 AWQ 模型 + 跑通主项目 PPL 评测器。

**操作**：
```bash
source ../../venv/bin/activate
python baselines/sanity_check.py
```

预期输出：
```
AWQ Qwen2-7B + FP16 KV PPL = 5.32 ± 0.05
✅ 与主项目 THESIS_DATA_INDEX §2 数字一致
```

**完成标志**：脚本输出 PPL 与主项目一致（差距 ≤1%）。

| 跑日期 | PPL 实测 | 与主项目差距 | 状态 |
|---|---|---|---|
| | | | |

---

## 3. M1.3 — SmoothQuant W8A8（W3 后半，4 天）

**操作**：
```bash
python baselines/smoothquant_quantize.py \
    --base_model Qwen/Qwen2-7B \
    --output_dir baselines/smoothquant_qwen2_7b \
    --recipe configs/smoothquant_w8a8.yaml \
    --calib_data wikitext-2-train

# 评测（复用主项目 PPL 评测器）
python -c "
import sys; sys.path.insert(0, '../..')
from eval.autoregressive_ppl import evaluate_ppl
... (加载 smoothquant 模型 + tokenizer + 调 evaluate_ppl)
"
```

| 跑日期 | PPL 实测 | 与论文差距 | 状态 |
|---|---|---|---|
| | | | |

**踩坑记录（W3 时填）**：

| 时间 | 坑 | 解决 |
|---|---|---|
| | | |

---

## 4. M1.4 — QuaRot W4A4（W4，最难）

**操作步骤**：
```bash
mkdir -p external && cd external
git clone https://github.com/spcl/QuaRot.git && cd QuaRot

# Step 1: 跟着官方 README 在 Llama-2-7B 上复现（有现成对照数字）
python main.py --model meta-llama/Llama-2-7b-hf --rotate \
    --w_bits 4 --a_bits 4 --v_bits 4 --k_bits 4

# Step 2: 迁移到 Qwen2-7B（已知坑：hidden_size=3584 不是 2 的幂）
# 需要 random Hadamard，详见 QuaRot/utils/hadamard_utils.py
```

**预期路径与 fallback**：

| 时间节点 | 状态 | 决策 |
|---|---|---|
| W4 周三 | Llama-2-7B 复现成功 | 继续推 Qwen2-7B |
| W4 周三 | Llama-2 复现失败 | 降级到 W8A8 simplified（只用 SmoothQuant migrate，不用 rotation） |
| W4 周五 | Qwen2-7B W4A4 跑不通 | 降级到 Qwen2-7B W8 simplified |
| W4 周五 | 都跑不通 | **跳过 QuaRot**，Phase 1 baseline 只用 AWQ + SmoothQuant；推到 Phase 2 |

| 最终配置 | PPL 实测 | 状态 |
|---|---|---|
| QuaRot W4A4（理想）| | |
| QuaRot W8 simplified（降级）| | |
| 完全跳过 | — | — |

**踩坑记录（W4 时填）**：

| 时间 | 坑 | 解决 |
|---|---|---|
| | | |

---

## 5. M3.2 — UniQuant v1 vs baseline 对照（W11）

W11 时（端到端验证），UniQuant v1 PPL 数字与下面 baseline 落到同表：

| 配置 | Effective bits | Qwen2-7B PPL | 备注 |
|---|---|---|---|
| FP16 KV（reference）| 16 | **5.316** | 主项目数据 |
| AWQ + FP16 KV | 4.0 | **5.316** | 主项目数据 |
| AWQ + KIVI INT2（串联）| ~5.0 | **5.567** | 主项目数据 |
| AWQ + Adaptive 2.5b | ~5.0 | **5.450** | 主项目数据 |
| SmoothQuant W8A8 | 8.0 | (M1.3 填) | 本 phase 复现 |
| QuaRot W4A4 | 4.0 | (M1.4 填) | 本 phase 复现 |
| **UniQuant v1 @ budget=5** | 5.0 | **(W11 填)** | **Phase 1 最终交付** |

→ Phase 1 v1 不强求超越主项目 Adaptive 2.5b（5.450）；Phase 2 才是优化。

---

## 6. 复用边界自查

W4 完成后回头确认：

- [ ] 没有重新量化主项目已有的 AWQ 模型
- [ ] 没有重新实现主项目已有的 PPL 评测器
- [ ] SmoothQuant 量化模型放在 `proposals/uniquant_phase1/baselines/` 下，不污染主项目 `results/`
- [ ] QuaRot 仓库 clone 到 `proposals/uniquant_phase1/external/`，不进 git
