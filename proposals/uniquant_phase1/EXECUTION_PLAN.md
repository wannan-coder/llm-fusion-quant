# UniQuant Phase 1 详细执行方案

> 与 [`PHASE1_MILESTONES.md`](PHASE1_MILESTONES.md) 配套：里程碑表是 **what & when**，本文档是 **how**。
> **核心原则**：最大化复用现 `adaptive_kv_quant` 主项目代码与产物，每个里程碑明确"复用什么、新写什么"。

---

## 0. 复用一览（执行前必读）

### 0.1 主项目可直接复用资产清单

| 资产 | 路径 | 在 Phase 1 怎么用 |
|---|---|---|
| AWQ 量化模型 × 3 | [`models/qwen2-7b-awq/`](../../models/qwen2-7b-awq/) 等 | 直接 `AutoAWQForCausalLM.from_quantized(...)` 加载 |
| KV sensitivity probe | [`quantization/kivi/sensitivity.py`](../../quantization/kivi/sensitivity.py) | `from quantization.kivi.sensitivity import run_sensitivity_analysis` |
| KIVI Triton kernel | [`quantization/kivi/fused_attention_v2.py`](../../quantization/kivi/fused_attention_v2.py) | `from quantization.kivi.fused_attention_v2 import AdaptiveKIVIStyleQuantizedKVCache` |
| Cache patch | [`quantization/kivi/patch.py`](../../quantization/kivi/patch.py) | `from quantization.kivi.patch import patch_model_for_adaptive_fused_v2` |
| PPL 评测 | [`eval/autoregressive_ppl.py`](../../eval/autoregressive_ppl.py) | `from eval.autoregressive_ppl import evaluate_ppl` |
| 系统 profiler | [`eval/profile_decode_v2.py`](../../eval/profile_decode_v2.py) | 直接复用脚本测 tps/peak_mem |
| Python venv | [`venv/`](../../venv/) | `source ../../venv/bin/activate`，pip 装额外包 |

### 0.2 import 路径设置

在 Phase 1 任何脚本头部，需要把主项目根目录加到 `sys.path`：

```python
# proposals/uniquant_phase1/sensitivity/probe_w.py 等的开头
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]  # 从 proposals/uniquant_phase1/sensitivity/ 上溯到 repo root
sys.path.insert(0, str(ROOT))

# 之后就能直接 import
from quantization.kivi.sensitivity import run_sensitivity_analysis
from eval.autoregressive_ppl import evaluate_ppl
```

或更简洁：在 `proposals/uniquant_phase1/__init__.py` 设一次 sys.path（如果作为包用）。

---

## 1. 执行原则

1. **每周收一次工**：周日晚更新 [`docs/weekly_log.md`](docs/weekly_log.md)（3 行：完成 / 卡住 / 下周）
2. **每个新模块都配 sibling .md**（项目约定）
3. **每个新 result 目录都含 `RESULTS_OVERVIEW.md`**
4. **每个坑都写进 `docs/<phase>_findings.md`**
5. **不改主项目代码**（详见 [`PHASE1_MILESTONES.md`](PHASE1_MILESTONES.md) §7）
6. **优先 import 主项目，最后才考虑新写**

---

## 2. M1.1 — Week 1-2：6 篇核心论文深读

### 2.1 阅读清单与时间分配

详见 [`literature/reading_list.md`](literature/reading_list.md)。

总计：约 7.5 工作日 + 缓冲 = **2 周**。

### 2.2 阅读笔记模板

放在 [`literature/reading_list.md`](literature/reading_list.md)，每篇按统一模板写。

---

## 3. M1.2 — Week 3 前半（3 天）：环境扩装 + sanity check

### 3.1 环境扩装（不新建 venv）

复用主项目 venv，只 pip install 额外的 baseline 工具：

```bash
# 1. 进入主项目 venv
cd ~/research/adaptive_kv_quant
source venv/bin/activate

# 2. 检查现有版本
pip list | grep -iE "torch|transformers|triton|awq|hqq"
# 应该输出：torch / transformers / triton / autoawq / hqq 都已安装（主项目已有）

# 3. 装 baseline 工具
pip install llmcompressor==0.5.0  # SmoothQuant 用
# QuaRot 是 git clone 不是 pip install，M1.4 再处理

# 4. 记录到 proposals/uniquant_phase1/env/installed_packages.txt
pip freeze > proposals/uniquant_phase1/env/installed_packages.txt
```

把上面操作过程写进 [`env/setup.md`](env/setup.md)。

### 3.2 Sanity check：复用主项目跑 AWQ Qwen2-7B PPL

写一个简短的 sanity_check.py（~50 行）：

```python
# proposals/uniquant_phase1/baselines/sanity_check.py
"""
Phase 1 第一个落地脚本：验证我们能正确加载主项目的 AWQ 量化模型 + 跑通 PPL 评测。

预期：Qwen2-7B AWQ + FP16 KV PPL ≈ 5.32（与主项目 THESIS_DATA_INDEX §2 一致）
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
from eval.autoregressive_ppl import evaluate_ppl   # 复用主项目！

def main():
    model_path = ROOT / "models" / "qwen2-7b-awq"
    model = AutoAWQForCausalLM.from_quantized(str(model_path), fuse_layers=False)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    ppl = evaluate_ppl(
        model.model, tokenizer,
        prefix_len=1024, eval_len=128, n_samples=20
    )
    print(f"AWQ Qwen2-7B + FP16 KV PPL = {ppl:.4f}")
    assert abs(ppl - 5.32) < 0.05, f"PPL drift detected: {ppl} vs expected 5.32"

if __name__ == "__main__":
    main()
```

**完成判据**：脚本输出 PPL ≈ 5.32 ± 0.05。

**预期耗时**：写脚本 0.5 天，跑 PPL 0.5 天，总计 1 天。剩下 2 天作 buffer。

---

## 4. M1.3 — Week 3 后半（4 天）：SmoothQuant W8A8 baseline

### 4.1 准备工作

```bash
cd proposals/uniquant_phase1/baselines

# 用 llmcompressor 量化（M1.2 已 pip install）
python smoothquant_quantize.py \
    --base_model Qwen/Qwen2-7B \
    --output_dir smoothquant_qwen2_7b \
    --recipe configs/smoothquant_w8a8.yaml \
    --calib_data wikitext-2
```

### 4.2 评测

```python
# 复用主项目 PPL 评测器
from eval.autoregressive_ppl import evaluate_ppl
ppl = evaluate_ppl(smoothquant_model, tokenizer, ...)
```

记录到 [`baselines/reproduction_log.md`](baselines/reproduction_log.md)。

### 4.3 完成判据

- 输出 SmoothQuant Qwen2-7B PPL 数字（预期 5.40-5.55）
- 与 SmoothQuant 论文 W8A8 数字大致对齐（差距 ≤5%）

---

## 5. M1.4 — Week 4：QuaRot W4A4 baseline（最难）

### 5.1 操作步骤

```bash
# clone QuaRot 仓库到 external（不进 git）
mkdir -p proposals/uniquant_phase1/external
cd proposals/uniquant_phase1/external
git clone https://github.com/spcl/QuaRot.git
cd QuaRot

# 跟着官方 README 在 Llama-2-7B 上复现一次（有现成对照）
# 然后迁移到 Qwen2-7B（已知坑：hidden_size=3584 不是 2 的幂，需 random Hadamard）
```

### 5.2 风险预案

| 时间节点 | 状态 | 决策 |
|---|---|---|
| W4 周三 | Llama-2 复现成功 | 继续推 Qwen2 |
| W4 周三 | Llama-2 复现失败 | 降级到 W8A8 simplified（只用 SmoothQuant migrate，不用 rotation）|
| W4 周五 | Qwen2 W4A4 跑不通 | 降级到 Qwen2 W8 simplified |
| W4 周五 | 都跑不通 | **跳过 QuaRot**，Phase 1 baseline 只有 AWQ + SmoothQuant；将 QuaRot 推到 Phase 2 |

把决策记录到 [`baselines/reproduction_log.md`](baselines/reproduction_log.md)。

### 5.3 完成判据（任一即可）

- ✅ QuaRot W4A4 Qwen2-7B PPL 数字落地，或
- ✅ QuaRot W8 simplified Qwen2-7B PPL 数字落地，或
- ✅ 明确放弃，理由记录在案

---

## 6. M2.1 — Week 5：W sensitivity probe（核心新代码 1）

### 6.1 模块结构

```
proposals/uniquant_phase1/sensitivity/
├── probe_w.py       ← M2.1 新写
├── probe_w.md       ← sibling 模块说明
└── __init__.py
```

### 6.2 核心实现思路（伪代码）

```python
# probe_w.py
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch

def collect_layer_outputs(model, calib_inputs):
    """跑 forward，hook 每层 hidden state 输出。"""
    outputs = [[] for _ in range(model.config.num_hidden_layers)]
    handles = []
    for l, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_hook(
            lambda m, inp, out, idx=l: outputs[idx].append(out[0].detach().cpu())
        ))
    with torch.no_grad():
        for inp in calib_inputs:
            model(inp)
    for h in handles: h.remove()
    return [torch.cat(o, dim=0) for o in outputs]


def quantize_layer_weight_inplace(model, layer_idx, bits, group_size=128):
    """临时把第 layer_idx 层的 weight 量化为 bits（保留原 FP16 副本）。
    用 RTN 或 AWQ 算法，先用最简单的 RTN。
    返回 restore 函数。"""
    layer = model.model.layers[layer_idx]
    backups = {}
    for name, module in layer.named_modules():
        if isinstance(module, torch.nn.Linear):
            backups[name] = module.weight.data.clone()
            # RTN quantize：q = round(w / scale) × scale，scale = max_abs / (2^(bits-1) - 1)
            scale = module.weight.data.abs().max() / (2 ** (bits - 1) - 1)
            module.weight.data = (module.weight.data / scale).round() * scale
    def restore():
        for name, w in backups.items():
            layer.get_submodule(name).weight.data = w
    return restore


def run_w_sensitivity(model, calib_inputs, bit_levels=[2, 4]):
    """
    W sensitivity probe 主函数。

    Returns: dict[layer_idx][bits] = normalized MSE
    """
    fp_outputs = collect_layer_outputs(model, calib_inputs)

    sensitivity = {}
    for l in range(len(fp_outputs)):
        sensitivity[l] = {}
        for b in bit_levels:
            restore = quantize_layer_weight_inplace(model, l, b)
            q_outputs = collect_layer_outputs(model, calib_inputs)
            mse = ((q_outputs[l] - fp_outputs[l]) ** 2).mean().item()
            var_fp = (fp_outputs[l] ** 2).mean().item()
            sensitivity[l][b] = mse / max(var_fp, 1e-8)
            restore()
    return sensitivity
```

**关键点**：
- 不重新量化整个模型，只临时换单层 weight，跑完恢复
- 32 层 × 2 bit_levels = 64 次 forward
- RTN 是最简单 baseline，后续可换 AWQ 校准

### 6.3 输出

[`results/sensitivity_w_qwen2_<TS>/`](results/) 下：
- `sensitivity_table_w.json`
- `sensitivity_w_per_layer.png`（柱状图）
- `RESULTS_OVERVIEW.md`

---

## 7. M2.2 — Week 6：A sensitivity probe（核心新代码 2）

### 7.1 设计

类似 W probe，但量化的是激活：
- Static A 量化：用校准数据预先计算 per-channel max
- 临时把第 l 层的 input 激活量化，跑 forward，对比输出 MSE

### 7.2 已知坑：A outlier

LLM 激活有严重 channel-wise outlier。最简单 max-based 量化在 INT4 下可能崩坏。

**应对**（按优先级）：
1. 先跑 max-based，看哪些层崩、崩到什么程度
2. 如果某层 INT4 完全崩（MSE 远大于其他层），引入 SmoothQuant-style migrate（把 outlier scale 转移到 weight）
3. 极端情况切到 QuaRot rotation，但这是 Phase 2 工作

### 7.3 输出

类似 M2.1，[`results/sensitivity_a_qwen2_<TS>/`](results/) 下。

---

## 8. M2.3 — Week 7：联合 calibration 编排器（**最大复用点**）

### 8.1 核心实现（充分体现"复用 + 编排"）

```python
# proposals/uniquant_phase1/sensitivity/calibrate_unified.py
"""
三模态联合 calibration 编排器。

设计意图：
- W probe 用本目录新写的 probe_w.py（M2.1）
- A probe 用本目录新写的 probe_a.py（M2.2）
- KV probe 直接 import 主项目 quantization.kivi.sensitivity（不重新实现）

输出：统一归一化 sensitivity 表，供 Lagrangian solver 消费。
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# === 复用主项目 ===
from quantization.kivi.sensitivity import run_sensitivity_analysis as run_kv_sensitivity

# === 本目录新写 ===
from .probe_w import run_w_sensitivity
from .probe_a import run_a_sensitivity


def calibrate_unified(model, tokenizer, calib_texts,
                       bit_levels=[2, 4], num_samples=128):
    """三模态联合 sensitivity calibration。"""

    # 1. 准备 calibration inputs
    calib_inputs = [
        tokenizer(t, return_tensors="pt", max_length=512, truncation=True).input_ids.cuda()
        for t in calib_texts[:num_samples]
    ]

    # 2. W sensitivity（新写）
    print("[1/3] W sensitivity...")
    sens_w = run_w_sensitivity(model, calib_inputs, bit_levels=bit_levels)

    # 3. A sensitivity（新写）
    print("[2/3] A sensitivity...")
    sens_a = run_a_sensitivity(model, calib_inputs, bit_levels=bit_levels)

    # 4. KV sensitivity（直接 import 主项目！）
    print("[3/3] KV sensitivity (using main project module)...")
    sens_kv_raw = run_kv_sensitivity(
        model, tokenizer, calib_texts,
        num_samples=num_samples,
        # 主项目 sensitivity.py 的接口参数
    )
    # sens_kv_raw schema 见 quantization/kivi/sensitivity.py 文档
    # 转换成 UniQuant 统一 schema：dict[layer][bit] = normalized MSE

    # 5. 拼成统一表
    table = unify_table(sens_w, sens_a, sens_kv_raw)
    return table


def unify_table(sens_w, sens_a, sens_kv):
    """三模态合并 + 归一化校验。

    输出 schema：
    {
      "metric": "normalized_mse",
      "table": {
        "0": {"W": {"2": 0.45, "4": 0.05}, "A": {...}, "KV": {...}},
        "1": {...},
        ...
      }
    }
    """
    layers = set(sens_w.keys()) & set(sens_a.keys()) & set(sens_kv.keys())
    table = {}
    for l in sorted(layers):
        table[l] = {
            "W": sens_w[l],
            "A": sens_a[l],
            "KV": sens_kv[l],
        }
    return {"metric": "normalized_mse", "table": table}
```

→ 这个文件 ~70 行，其中 KV probe 是一行 import，**主项目代码占 60% 等价工作量**。

### 8.2 跨模态归一化验证

跑完写 [`docs/sensitivity_unification.md`](docs/sensitivity_unification.md)：

| 模态 | sensitivity 量级 | 跨层跨度 | 是否需要进一步归一化 |
|---|---|---|---|
| W | (M2.3 时填) | (跨度) | (是/否) |
| A | (M2.3 时填) | (跨度) | (是/否) |
| KV | (主项目数据) | (跨度) | (是/否) |

**完成判据**：3 模态 sensitivity 量级 max/min ratio < 100；柱状图可视化在同坐标系下不互相遮蔽。

---

## 9. M3.1 — Week 9-10：Lagrangian solver v1

### 9.1 设计与伪代码

详见 [`solver/design.md`](solver/design.md)。

### 9.2 单元测试（必写）

```python
# solver/test_solver.py
def test_budget_16_returns_all_8bit():
    config = solve(mock_sens, budget_avg_bits=16, eps_ppl=1.0, ...)
    assert all(v == 8 for v in config.values())

def test_budget_2_returns_all_2bit():
    config = solve(mock_sens, budget_avg_bits=2, eps_ppl=10.0, ...)
    assert all(v == 2 for v in config.values())

def test_eps_zero_keeps_all_8bit():
    config = solve(mock_sens, budget_avg_bits=4, eps_ppl=0.0, ...)
    assert all(v == 8 for v in config.values())

def test_critical_layer_keeps_higher_bits():
    sens = {0: {"W": {2: 100, 4: 10, 8: 1}},
            1: {"W": {2: 1, 4: 0.1, 8: 0.01}}}
    config = solve(sens, budget_avg_bits=5, eps_ppl=2, ...)
    assert config[(0, "W")] >= config[(1, "W")]

def test_effective_bits_within_budget():
    config = solve(mock_sens, budget_avg_bits=5, eps_ppl=2, ...)
    assert effective_avg_bits(config, mock_sizes) <= 5.0
```

### 9.3 完成判据

5/5 单元测试通过 + 在 mock sensitivity 上能输出合理 config。

---

## 10. M3.2 — Week 11：Qwen2-7B 端到端验证（**复用最密集**）

### 10.1 端到端 runner（复用最显眼）

```python
# proposals/uniquant_phase1/run_uniquant_qwen2.py
"""
UniQuant Phase 1 端到端流程（Qwen2-7B）。

复用主项目（占大头）：
- AWQ 量化模型
- KIVI Triton kernel
- patch_model_for_adaptive_fused_v2
- evaluate_ppl

新增（本 phase 写的）：
- calibrate_unified（编排器）
- solve（Lagrangian）
- apply_uniquant（把 config 应用到模型）
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

# 复用主项目
from quantization.kivi.fused_attention_v2 import AdaptiveKIVIStyleQuantizedKVCache
from quantization.kivi.patch import patch_model_for_adaptive_fused_v2
from eval.autoregressive_ppl import evaluate_ppl

# 本 phase 新写
from sensitivity.calibrate_unified import calibrate_unified
from solver.lagrangian_solver import solve

def load_calib_data(n=128):
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    return [s["text"] for s in ds.select(range(n)) if len(s["text"]) > 100]


def apply_uniquant(model, config):
    """根据 config 应用三模态量化。

    - W: 已经是 AWQ W4（主项目模型，跳过 W 量化决策；Phase 1 简化为 fix W4）
    - A: 用 SmoothQuant-style static migrate（M1.3 工具）
    - KV: 用主项目 fused_attention_v2 的 per-layer adaptive cache
    """
    # 提取 KV per-layer bits
    kv_bits_per_layer = {l: config[(l, "KV")] for l in range(len(model.model.layers))}
    patch_model_for_adaptive_fused_v2(model, kv_bits_map=kv_bits_per_layer)

    # A 量化（简化：所有 A 共用一个 bits，从 config 取众数）
    a_bits_per_layer = {l: config[(l, "A")] for l in range(len(model.model.layers))}
    apply_a_quantization(model, a_bits_per_layer)


def main():
    # 1. 加载主项目 AWQ 模型（不重新量化）
    model_path = ROOT / "models" / "qwen2-7b-awq"
    model = AutoAWQForCausalLM.from_quantized(str(model_path), fuse_layers=False)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    # 2. 联合 calibration（KV probe 来自主项目，W/A probe 来自本 phase）
    sens_table = calibrate_unified(model.model, tokenizer, load_calib_data())

    # 3. Lagrangian solver
    config = solve(sens_table, budget_avg_bits=5.0, eps_ppl=0.02, ...)

    # 4. 应用 config
    apply_uniquant(model.model, config)

    # 5. 评测（复用主项目 PPL）
    ppl = evaluate_ppl(model.model, tokenizer, prefix_len=1024, eval_len=128, n_samples=20)

    print(f"UniQuant @ 5 bits: PPL = {ppl:.4f}")
    # 对照：AWQ + KIVI INT2 串联（avg ≈ 5 bits）的 PPL = 5.567（来自主项目数据）


if __name__ == "__main__":
    main()
```

→ 这个脚本中，import 自主项目的有 4 行，import 自本 phase 新写的有 2 行；逻辑 60% 是 orchestration，40% 是新逻辑（apply_uniquant 中的 A 量化集成）。

### 10.2 完成判据

- ✅ 跑出 UniQuant v1 在 Qwen2-7B 上 effective_bits=5 的 PPL 数字
- ✅ 与 AWQ + KIVI INT2 串联（5.567）的 baseline 对照写在同一表
- ⭐ 不强求超越（v1 阶段，Phase 2 才优化）

---

## 11. M3.3 — Week 12 前半（4 天）：跨模型 sensitivity 一致性验证

### 11.1 操作（因复用主项目省下来的时间）

由于 M2.3 的 calibrate_unified 已经写好，现在只需要：

```bash
python -c "
import sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT))

from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
from sensitivity.calibrate_unified import calibrate_unified

for model_name in ['llama-2-7b-awq', 'llama-3-8b-awq']:
    model = AutoAWQForCausalLM.from_quantized(f'../../models/{model_name}', fuse_layers=False)
    tokenizer = AutoTokenizer.from_pretrained(f'../../models/{model_name}')
    sens = calibrate_unified(model.model, tokenizer, calib_texts)
    save(f'results/sensitivity_unified_{model_name}_{ts}/', sens)
"
```

→ **直接复用主项目的 AWQ Llama-2-7B 和 Llama-3-8B 模型**，不需要重新量化。

### 11.2 跨模型对照分析

写 [`docs/cross_model_sensitivity.md`](docs/cross_model_sensitivity.md)：

| 观察 | Qwen2-7B | Llama-2-7B | Llama-3-8B |
|---|---|---|---|
| 最敏感 5 个 W 层 | (待填) | (待填) | (待填) |
| 最敏感 5 个 A 层 | (待填) | (待填) | (待填) |
| 最敏感 5 个 KV 层 | (待填，与主项目位宽消融数据对照) | (待填) | (待填) |
| 跨层 sensitivity 跨度 | 27.76× （主项目数据） | (待填) | (待填) |
| **跨模型一致性**：top-N sensitive layers 是否一致？ | (待填) | (待填) | (待填) |

→ 这是 Phase 2 论文 §Discussion 的关键素材：跨模型可迁移的 sensitivity pattern。

---

## 12. M3.4 — Week 12 后半（3 天）：Phase 1 review

### 12.1 review 文档

写 [`docs/phase1_review.md`](docs/)：

```markdown
# UniQuant Phase 1 Review (W12)

## 1. 完成情况
（对照 PHASE1_MILESTONES.md §5 自查表）

## 2. 关键 finding
- 三模态 sensitivity 量级是否可比？
- 跨层 sensitivity 跨度多大？
- 跨模型 sensitivity pattern 是否可迁移？
- 联合 vs 串联 PPL 差距？
- 集成过程中遇到哪些坑？

## 3. 复用情况自查
- 主项目代码 import 是否顺利？
- 哪些预期可复用的最后还是新写了？为什么？
- 哪些新写的其实可以归并到主项目？

## 4. Phase 2 决策
（按 PHASE1_MILESTONES.md §5 决策表）
```

### 12.2 与导师讨论

约一次 1 小时讨论，提前发 phase1_review.md 与跨模型 sensitivity 数据。

---

## 13. 最终交付物清单（Phase 1 完成时）

```
proposals/uniquant_phase1/
├── README.md                                    ← 现有
├── PHASE1_MILESTONES.md                         ← 现有（已更新为复用版）
├── EXECUTION_PLAN.md                            ← 本文档
│
├── literature/
│   └── reading_list.md                          ← W1-W2 完成
│
├── env/
│   ├── setup.md                                 ← W3 完成（pip install 记录）
│   └── installed_packages.txt                   ← pip freeze
│
├── baselines/
│   ├── reproduction_log.md                      ← W3-W4 完成
│   ├── sanity_check.py                          ← W3 验证脚本
│   ├── smoothquant_qwen2_7b/                    ← M1.3 量化模型（不进 git）
│   └── quarot_qwen2_7b/                         ← M1.4（或降级版）
│
├── sensitivity/
│   ├── probe_w.py + .md                         ← W5 新写
│   ├── probe_a.py + .md                         ← W6 新写
│   ├── calibrate_unified.py + .md               ← W7 新写（KV probe 是 import）
│   └── __init__.py
│
├── solver/
│   ├── lagrangian_solver.py + .md               ← W9-W10 新写
│   ├── test_solver.py                           ← 单元测试
│   └── __init__.py
│
├── run_uniquant_qwen2.py                        ← M3.2 端到端 runner
│
├── results/
│   ├── sensitivity_w_qwen2_<TS>/                ← W5 产出
│   ├── sensitivity_a_qwen2_<TS>/                ← W6 产出
│   ├── sensitivity_unified_qwen2_<TS>/          ← W7 产出（关键）
│   ├── uniquant_v1_qwen2_<TS>/                  ← W11 产出（端到端）
│   ├── sensitivity_unified_llama-2-7b_<TS>/     ← W12 跨模型 1
│   └── sensitivity_unified_llama-3-8b_<TS>/     ← W12 跨模型 2
│
└── docs/
    ├── weekly_log.md                            ← 全程更新
    ├── sensitivity_unification.md               ← W7 设计决策
    ├── solver_design.md                         ← W10（参考 solver/design.md）
    ├── cross_model_sensitivity.md               ← W12 跨模型分析
    └── phase1_review.md                         ← W12 总结
```

---

## 14. 复用边界承诺（再次强调）

**禁止行为**：
- ❌ 修改 `adaptive_kv_quant/quantization/`、`experiments/`、`results/`、`docs/phase6a*`、`docs/phase6b*` 任何文件
- ❌ 重新量化主项目已有的 AWQ 模型
- ❌ 重新实现主项目已有的 KV sensitivity probe
- ❌ 重新实现主项目已有的 PPL / profiler 工具
- ❌ 在 `experiments/` 下加 UniQuant 相关脚本
- ❌ 在主项目 `results/` 下加 UniQuant 相关结果

**允许行为**：
- ✅ `from quantization.kivi.fused_attention_v2 import ...`
- ✅ `from quantization.kivi.sensitivity import run_sensitivity_analysis`
- ✅ `from eval.autoregressive_ppl import evaluate_ppl`
- ✅ 直接读 `models/<model>-awq/`
- ✅ 在 `proposals/uniquant_phase1/` 下新增任何文件

如果发现需要修改主项目代码：**停下来与导师讨论**，决定是放进现工作（commit 到 main）还是 UniQuant（放本目录或分支）。

---

## 15. 一句话总结

> Phase 1 实际新代码约 700-900 行（W probe + A probe + 联合编排器 + Lagrangian solver + 端到端 runner），其余全部直接复用主项目的 KV probe、Triton kernel、PPL 评测、AWQ 模型。**复用率约 70%**，让 12 周时间不仅够 Qwen2-7B 单点端到端，还能扩到 3 模型 sensitivity 一致性验证。
