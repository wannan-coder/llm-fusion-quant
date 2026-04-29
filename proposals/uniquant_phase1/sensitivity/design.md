# UniQuant 跨模态 Sensitivity Probe 设计

> 待写：W5-W7 实现时填具体设计决策。
> 目标：W/A/KV 三模态用统一度量，跨模态可比。

---

## 0. 复用 vs 新写边界（必须先看）

| 模态 | 处理方式 | 来源 |
|---|---|---|
| **KV** | **直接 import 主项目**，不重新实现 | [`quantization/kivi/sensitivity.py`](../../../quantization/kivi/sensitivity.py) |
| W | 新写 | [`probe_w.py`](probe_w.py) （W5）|
| A | 新写 | [`probe_a.py`](probe_a.py) （W6）|
| 联合编排器 | 新写 | [`calibrate_unified.py`](calibrate_unified.py) （W7）|

**为什么 KV 不重写**：主项目 [`quantization/kivi/sensitivity.py`](../../../quantization/kivi/sensitivity.py) 已经实现了完整 KV sensitivity 探针（用 HQQ Quantizer 算 K/V MSE）。该模块通过 forward hook 收集每层 K/V，输出 `{layer: {sensitivity_ratio, k_mse_int2, k_mse_int4, ...}}`。**直接 import 即可**。

UniQuant 的 calibrate_unified 编排器只负责调用三个 probe 并把结果归一化拼成统一表，这才是新增价值。

---

## 1. 顶层设计意图

**问题**：W、A、KV 三模态的 raw MSE 数字量级差很多，不可直接比较。

**解决**：定义统一的归一化 sensitivity：

```
sensitivity_l_c(b) = MSE(layer_l output, with c quantized to b bits)
                   / Var(layer_l output, FP16 baseline)
```

每个模态除以**自身**的 FP16 baseline 方差，所有 sensitivity 是"相对于自己 baseline 的相对误差"，自然可比。

---

## 2. 三个 probe 模块的具体角色

### 2.1 KV probe（复用主项目）

**位置**：[`quantization/kivi/sensitivity.py`](../../../quantization/kivi/sensitivity.py)（**主项目**，不在本目录）

**输出 schema**：
```python
{
  layer_idx: {
    "k_mse_int2": float,
    "k_mse_int4": float,
    "v_mse_int2": float,
    "v_mse_int4": float,
    "sensitivity_ratio": float,   # (k_int2+v_int2) / (k_int4+v_int4)
  }
}
```

**Phase 1 用法**：在 [`calibrate_unified.py`](calibrate_unified.py) 内一行 import + 调用：
```python
from quantization.kivi.sensitivity import run_sensitivity_analysis
sens_kv_raw = run_sensitivity_analysis(model, tokenizer, calib_texts, num_samples=128)
```

**只新增的工作**：把主项目的输出 schema 转换成 UniQuant 统一的 `{layer: {bit: normalized_mse}}` 格式。

### 2.2 W probe（新写，W5）

**位置**：本目录 [`probe_w.py`](probe_w.py)

**核心思路**（详见 [`EXECUTION_PLAN.md`](../EXECUTION_PLAN.md) §M2.1 §6.2）：
- forward hook 收集每层 hidden state（FP16 baseline）
- 临时把第 l 层 weight 量化到 b bits（用 RTN 算法），跑 forward
- 对比量化前后输出 MSE，归一化

**关键技巧**：不重新量化整个模型，只换单层 weight，跑完恢复。32 层 × 2 bit_levels = 64 次 forward。

### 2.3 A probe（新写，W6）

**位置**：本目录 [`probe_a.py`](probe_a.py)

**核心思路**：
- Static A 量化（per-channel max-based），简化实现
- 临时量化第 l 层 input 激活，跑 forward，对比输出 MSE

**已知坑**：A outlier 严重，max-based 量化在 INT4 下可能崩坏。
- 应对 1：先跑 max-based，看哪些层崩
- 应对 2：如某层 INT4 完全崩，引入 SmoothQuant-style migrate
- 应对 3：极端情况切到 QuaRot rotation（Phase 2）

### 2.4 联合编排器（新写，W7）

**位置**：本目录 [`calibrate_unified.py`](calibrate_unified.py)

**核心责任**：调用三个 probe + 跨模态归一化校验 + 输出统一表。

```python
# 伪代码
from quantization.kivi.sensitivity import run_sensitivity_analysis as run_kv  # 主项目
from .probe_w import run_w_sensitivity
from .probe_a import run_a_sensitivity

def calibrate_unified(model, tokenizer, calib_texts, bit_levels=[2, 4]):
    sens_w  = run_w_sensitivity(model, calib_texts, bit_levels)
    sens_a  = run_a_sensitivity(model, calib_texts, bit_levels)
    sens_kv = convert_main_kv_schema(run_kv(model, tokenizer, calib_texts))
    return unify_table(sens_w, sens_a, sens_kv)
```

→ **整个文件 ~70 行编排逻辑，不重写任何 probe**。

---

## 3. 关键设计决策（W5-W7 实现时填）

### 3.1 W 量化算法选择
- 候选：RTN（最简单）、AWQ（带 calibration）、GPTQ
- 决策：**Phase 1 用 RTN**（简单、不引入额外校准变量）
- 升级路径：Phase 2 视效果换 AWQ

### 3.2 A 量化静态 vs 动态
- 候选：static per-channel max（简单）、dynamic per-batch（精确但慢）
- 决策：**Phase 1 用 static**
- 升级路径：Phase 2 视情况换 dynamic

### 3.3 归一化方法
- 候选 1：除以 FP16 输出方差（推荐）
- 候选 2：除以 FP16 输出 max abs
- 决策：（W7 时验证哪种更稳定）

### 3.4 Bit levels 选择
- Phase 1：[2, 4]
- Phase 2：扩到 [2, 4, 8]

---

## 4. 输出 schema（W7 联合 calibration 完成后）

```json
{
  "model": "qwen2-7b",
  "calib_data": "wikitext-2-train-128",
  "metric": "normalized_mse",
  "table": {
    "0": {
      "W":  {"2": 0.45, "4": 0.05},
      "A":  {"2": 0.78, "4": 0.12},
      "KV": {"2": 0.30, "4": 0.04}
    },
    ...
  }
}
```

→ Lagrangian solver 直接读这个 JSON。

---

## 5. 验证手段

W7 完成后画一张柱状图：

- 横轴：layer 0 - 31
- 每层 6 个 bar：W@INT2 / W@INT4 / A@INT2 / A@INT4 / KV@INT2 / KV@INT4

期望观察：
- 同模态在不同层有显著跨度（否则没必要 per-layer 自适应）
- 三模态在量级上 comparable（max/min ratio < 100）

放在 [`results/sensitivity_unified_qwen2_<TS>/figures/`](../results/) 下，配 `figures/README.md`。

---

## 6. 与主项目数据对照

W7 完成后，把 UniQuant 产出的 KV sensitivity 数字与主项目 [`quantization/kivi/sensitivity.py`](../../../quantization/kivi/sensitivity.py) 直接产出的数字对照（应该完全一致，因为是同一份代码）。如果差距 >1%，说明 schema 转换有 bug。

---

## 7. 已知风险

| 风险 | 应对 |
|---|---|
| A 数字远大于 W/KV（A outlier 主导）| 加 SmoothQuant migrate 预处理 |
| sensitivity 数字波动大（calibration 敏感）| 多次 calibration 取平均 |
| 跨层 sensitivity 跨度小（< 5×）| 重新检查 metric；可能换 cosine similarity |
| 主项目 KV probe schema 难以对齐 UniQuant 格式 | 在 [`calibrate_unified.py`](calibrate_unified.py) 内写 schema 转换函数，记录到 W7 weekly log |
