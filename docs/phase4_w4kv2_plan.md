# 阶段四：W4A16（AWQ）+ KV Cache INT2 朴素叠加 — 计划文档

> 本文档记录阶段四的研究目标、技术方案、执行步骤和预期结果。
> 基于阶段三实测数据起草，计划会随实验进展调整。

---

## 一、本阶段在整体研究中的位置

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 阶段一 | FP16 基线 | ✅ 完成 |
| 阶段二 | 仅 W4A16（AWQ） | ✅ 完成 |
| 阶段三 | 仅 KV Cache INT2（KIVI 风格） | ✅ 完成 |
| **阶段四** | **W4A16 + KV2 朴素叠加（无 kernel 融合）** | ✅ 完成（2026-04-22）|
| 阶段五 | 自适应 KV 量化 + 扩展场景 | ❌ 待开始 |

本阶段目的：建立"两种量化叠加的朴素基线"，回答：
- W4A16 + KV2 叠加后，精度（PPL / zero-shot）损失是否在可接受范围？
- 叠加后显存节省是否大于单独使用两者之和？（AWQ 后权重只有 5.2 GB，KV cache 占比提升到 ~24%）
- 叠加后 decode 速度：AWQ Marlin kernel 的 2.68× 加速能否弥补 KV2 反量化的 −17% 开销？
- 为阶段五的自适应策略提供全量叠加基线（上界）。

---

## 二、阶段三结果对阶段四的指导

### 2.1 显存构成变化（最关键洞察）

| 场景 | 权重 | KV cache (8192 ctx) | 权重占比 | KV 占比 |
| --- | --- | --- | --- | --- |
| FP16 | 14.2 GB | 1.6 GB | 88% | 10% |
| **AWQ W4** | **5.2 GB** | **1.6 GB** | **77%** | **~24%** |
| AWQ + KV2 | 5.2 GB | ~0.4 GB（INT2）| — | — |

> AWQ 将权重从 14.2 GB 压缩到 5.2 GB 后，KV cache 在总显存中的占比从 10% 升到 ~24%。
> 此时做 KV 量化的收益更显著——理论上可节省 KV cache 的 ~75%（residual 保留 FP16），
> 对总显存的影响也从 Phase 3 的 2.3% 提升到更有意义的量级。

### 2.2 速度预期

| 路径 | decode tps 变化（参考值，4k ctx） |
| --- | --- |
| FP16 HF 基线 | 46.4 tps |
| AWQ vLLM | 约 175 tps（Marlin kernel，2.68×） |
| AWQ HF | 约 39 tps（HF 路径，无融合，反而慢）|
| KV2 FP16 HF | 约 38 tps（−17%）|
| **AWQ HF + KV2 HF（本阶段）** | **估计约 30–35 tps**（HF 路径，双重反量化）|

> 本阶段使用 HuggingFace 后端（不使用 vLLM），因为 QuantizedCache 是 transformers 原生 API，
> vLLM 不支持注入自定义 KV cache 类。因此 AWQ 权重量化也在 HF 路径下（autoawq），
> 无 Marlin kernel 加速。decode 速度预期比 FP16 HF 略慢（权重反量化 + KV 反量化双重开销）。

---

## 三、技术实现方案

### 3.1 整体架构

```
实验脚本：experiments/step4_w4kv2_naive.py
  ├── 加载 AWQ 量化模型（models/qwen2-7b-awq/）
  │     └── 使用 autoawq AutoAWQForCausalLM.from_quantized()
  │         fuse_layers=False（与 Phase 2 一致，避免 padding bug）
  ├── 替换 KV cache：patch_model_for_kv_quant(model, kv_cfg)
  │     └── 复用 quantization/kivi/patch.py
  ├── PPL 评测（eval/run_ppl.py）
  ├── Zero-shot（eval/run_zeroshot.py）
  └── Profiling（eval/profile_memory.py）
```

### 3.2 AWQ 模型加载

```python
from awq import AutoAWQForCausalLM

model = AutoAWQForCausalLM.from_quantized(
    cfg.model.awq_path,           # models/qwen2-7b-awq/
    fuse_layers=False,
    device_map="cuda:0",
)
```

> **注意**：`fuse_layers=True` 会导致 `generate()` 因 padding 维度报错（Phase 2 已踩坑）。

### 3.3 KV 量化接入

直接复用 Phase 3 的 `quantization/kivi/patch.py`：

```python
from quantization.kivi.patch import patch_model_for_kv_quant, unpatch_model

patch_model_for_kv_quant(model, kv_cfg)
# ... profiling ...
unpatch_model(model)
```

PPL 和 zero-shot 评测使用 teacher-forcing（不经过 KV cache），无需 patch。
Profiling 才需要 patch，与 Phase 3 一致。

### 3.4 KV 量化参数

复用 `configs/kv_quant.yaml`，不修改：

```yaml
backend: hqq
nbits: 2
axis_key: 0
axis_value: 0
group_size: 64
residual_length: 128
```

---

## 四、评测方案

### 4.1 评测指标（与阶段一二三对齐）

| 指标 | 数据/方法 | 与 Phase 3 的差异 |
| --- | --- | --- |
| WikiText-2 PPL | test 集，2048 非重叠分段 | 无差异 |
| Zero-shot × 4 | piqa / hellaswag / lambada / winogrande | 无差异 |
| 峰值显存 × 4 档 | ctx ∈ {512, 2048, 4096, 8192} | 权重基线从 14.2 GB 变为 5.2 GB |
| TTFT × 4 档 | 同上 | 预期 AWQ HF 路径较慢 |
| decode tps × 4 档 | 同上 | 预期双重反量化有额外开销 |

### 4.2 对比矩阵（阶段四完成后可填满）

```
方案                  | PPL   | LAMBADA | 显存 8k  | decode 4k
FP16 HF 基线          | 7.14  | 0.718   | 16,100 MB | 46.4 tps
AWQ W4G128 HF         | 7.34  | 0.730   | ?         | 38.5 tps
KV2 FP16 HF（Phase 3）| 7.14  | 0.718   | 15,721 MB | 38.3 tps
AWQ + KV2 HF（本阶段）| ?     | ?       | ?         | ?
```

---

## 五、执行步骤

### Step 4A：朴素叠加完整评测

```bash
python experiments/step4_w4kv2_naive.py \
    --single_gpu \
    --fp16_results_dir results/fp16_qwen2-7b_single_20260422_0947
```

输出目录格式：`results/w4kv2_naive_qwen2-7b_single_YYYYMMDD_HHMM/`

产出文件：
- `w4kv2_summary.json` — 机器可读汇总
- `comparison.json` — vs FP16、vs AWQ-only、vs KV2-only 三路对比
- `ppl/` `zeroshot/` `latency/` — 详细结果

### Step 4B（可选）：AWQ + KV4 对照

同样流程，将 `nbits: 2` 改为 `nbits: 4`，验证 KV4 vs KV2 的精度/显存权衡。

---

## 六、预期结果范围

| 指标 | 预期 | 依据 |
| --- | --- | --- |
| PPL | 7.4–7.6（AWQ 的 +0.20 主导） | KV2 teacher-forcing PPL ≈ 0 影响，AWQ 精度损失保留 |
| LAMBADA acc | 0.720–0.735 | AWQ Phase 2 已提升 +1.2%，KV2 对 teacher-forcing 无影响 |
| 峰值显存节省（8k ctx）| ~35–40%（vs FP16）| AWQ 节省权重 9 GB，KV2 节省 KV cache ~1.2 GB |
| decode tps（4k ctx）| 30–35 tps | AWQ HF 路径约 39 tps，再加 KV2 约 −17% → ~33 tps |
| TTFT（8k ctx）| 与 FP16 HF 相近 | KV 量化对 prefill 无实质影响，AWQ HF 路径 TTFT 也接近 |

---

## 七、已知风险与预案

| 风险 | 概率 | 预案 |
| --- | --- | --- |
| AWQ 模型 + QuantizedCache 接口不兼容 | 低 | autoawq 生成的模型与标准 transformers generate() 兼容，patch 应生效 |
| OOM（AWQ 5.2 GB + KV cache，8192 ctx）| 低 | AWQ 后显存充裕（~18 GB 剩余），8192 ctx KV cache ~0.4 GB，安全 |
| autoawq generate() 行为与 transformers 不完全一致 | 中 | 先做 smoke test（生成 5 token）验证 patch 生效 |
| PPL 评测在 AWQ 模型上出现意外精度问题 | 低 | 对比 Phase 2 结果验证，PPL 应接近 7.34 |

---

## 八、变更日志

| 日期 | 变更内容 |
| --- | --- |
| 2026-04-22 | 初稿，基于阶段三实测结果起草 |
| 2026-04-22 | **阶段四完成**。Step 4A 全量评测（PPL + zeroshot + profiling，含 ctx=8192），结果写入 `results/w4kv2_naive_qwen2-7b_single_20260422_1052/`，分析写入 `results/comparison_phase4.md`。|

---

## 九、实测结果摘要（Step 4A，2026-04-22）

> 完整结果见 `results/comparison_phase4.md` 和 `results/w4kv2_naive_qwen2-7b_single_20260422_1052/`。

**精度**：PPL 7.3433（=AWQ-only 7.3432），零样本与 AWQ-only 差值 ≤0.001，均在统计误差内。

**性能**（ctx=8192，最具代表性）：

| 指标 | FP16 HF | AWQ HF | KV2 HF | W4+KV2 HF |
| --- | --- | --- | --- | --- |
| TTFT (ms) | 961.1 | N/A | 960.4 | 974.3 |
| decode tps | 38.8 | N/A | 31.3 | **24.0（−38%）** |
| 峰值显存 (MB) | 16,100 | N/A | 15,721 | **6,551（−59%）** |

**关键发现**：

1. 显存节省 59–63%（vs FP16），主要来自 AWQ 权重 14.2→5.2 GB；KV2 在 AWQ 基础上额外节省仅 0.6–3.3%。
2. decode 速度比 FP16 慢 38–41%；双重开销约等于两者线性叠加（无额外交互惩罚）。
3. AWQ ctx=4096 tps=11.1 为 Phase 2 已有异常值（autoawq HF 路径，非本阶段引入）。
4. batch=1 场景 KV2 增量仍有限；Phase 5 Path C（扩展场景）是验证 KV2 价值的关键。
