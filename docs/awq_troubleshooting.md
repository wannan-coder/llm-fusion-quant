# 阶段二（AWQ W4A16 量化）问题排查手册

> 本文档记录阶段二实验中遇到的所有代码问题、调试过程和解决方案，以便在新设备复现或修改代码时快速定位问题。
> 对应实验脚本：`quantization/awq_quantize.py`、`experiments/step2_awq_eval.py`

---

## 一、环境说明

| 项目        | 版本 / 说明                              |
| ----------- | ---------------------------------------- |
| autoawq     | 0.2.9（最后维护版本，已宣布 deprecated） |
| transformers | 5.5.0（与 autoawq 0.2.9 有 breaking change，见问题 D）|
| lm_eval     | 0.4.11                                   |
| torch       | 2.6.0+cu124                              |
| GPU 环境    | 4× RTX 4090，device_map="auto"           |

---

## 二、已记录的问题（A–I）

---

### 问题 A：`trust_remote_code` 在新版 datasets 中不支持官方数据集

**现象**：`quantization/awq_quantize.py` 加载校准数据时日志出现：

```text
[ERROR] `trust_remote_code` is not supported anymore.
Please check that the Hugging Face dataset 'wikitext' isn't based on a loading script...
```

**原因**：`datasets >= 3.0` 不再允许对官方数据集（如 wikitext）传入 `trust_remote_code=True`，视为无效参数。

**影响**：虽然打印 `[ERROR]` 级别日志，但**数据集加载仍然成功**（实测本地缓存命中，校准数据正常返回）。

**修复**：删除 `load_dataset(...)` 中的 `trust_remote_code=True`。

```python
# 修复前
ds = load_dataset(name, subset, split=split, trust_remote_code=True)

# 修复后（wikitext 等官方数据集不需要此参数）
ds = load_dataset(name, subset, split=split)
```

已修复：`quantization/awq_quantize.py`、`eval/run_ppl.py`

---

### 问题 B：AutoAWQ 弃用警告（DeprecationWarning）

**现象**：import autoawq 时弹出大量 `DeprecationWarning`：

```text
AutoAWQ is officially deprecated and will no longer be maintained.
The last tested configuration used Torch 2.6.0 and Transformers 4.51.3.
```

**原因**：AutoAWQ 作者于 0.2.9 版宣布停止维护，建议迁移到 vLLM 的 llm-compressor。

**影响**：**功能完全正常**，deprecation 只是声明性警告。

**实测兼容情况**：

| 项目         | 版本      | 兼容性                                         |
| ------------ | --------- | ---------------------------------------------- |
| torch        | 2.6.0     | 完全兼容（声明版本一致）                       |
| transformers | 5.5.0     | 实测兼容（声明版本 4.51.3，无 breaking change）|
| autoawq      | 0.2.9     | Qwen2 量化 / 加载 / 推理均正常                 |

**处理**：脚本顶部加 `warnings.filterwarnings("ignore", category=DeprecationWarning)` 屏蔽。

---

### 问题 C：量化耗时远低于预估

**现象**：量化脚本注释写"约 25–50 分钟"，实际只需约 **7–8 分钟**。

**原因**：预估基于单卡。AutoAWQ 在 4× RTX 4090 环境下，校准 forward pass 自动分布到多卡，每层约 15.7 秒，28 层总计约 440 秒 ≈ 7.3 分钟。

**结论**：估算偏保守，实际速度取决于 GPU 数量。单卡时预估仍成立。

---

### 问题 D：transformers 5.5.0 加载 AWQ 模型要求 gptqmodel

**现象**：`step2_awq_eval.py` 中 lm_eval 零样本评测失败：

```text
[ERROR] 零样本评测失败: Loading an AWQ quantized model requires gptqmodel.
        Please install it with `pip install gptqmodel`
```

**原因**：transformers 5.5.0 把 AWQ 模型的加载路由到了 `gptqmodel` 库，不再走 `autoawq`。
直接传路径给 lm_eval 时，lm_eval 内部调用 `AutoModelForCausalLM.from_pretrained`，触发此错误。

**修复**：改为预加载模型再传给 lm_eval 的 `HFLM` 接口，绕过 transformers 的 AWQ 加载路径：

```python
# eval/run_zeroshot.py 新增 pretrained_model 参数
from lm_eval.models.huggingface import HFLM

if pretrained_model is not None:
    lm_obj = HFLM(pretrained=awq_model, tokenizer=tokenizer, batch_size=batch_size)
    results = lm_eval.simple_evaluate(model=lm_obj, tasks=tasks, ...)
```

`step2_awq_eval.py` 在零样本阶段先用 `AutoAWQForCausalLM.from_quantized` 加载，再传入
`run_zeroshot` 的 `pretrained_model` 参数。

已修复：`eval/run_zeroshot.py`、`experiments/step2_awq_eval.py`

---

### 问题 E：`fuse_layers=True` 在 4 卡 `device_map=auto` 下反而更慢

**现象**：AWQ 模型开启 `fuse_layers=True` 后，decode tokens/s 比 FP16 基线更低（~29 tps vs 48.8 tps），
且 4096 ctx 出现异常高值（~210 tps）。

**原因**：autoawq 的 kernel 融合（`fuse_layers=True`）设计用于**单卡推理**。在 `device_map="auto"`
多卡场景下，融合层无法正常跨 GPU 协作，反因 tensor 移动开销变慢。4096 ctx 的 210 tps 是融合层
在长上下文下的异常行为（详见问题 G），不代表真实 decode 速度。

**修复**：`configs/awq.yaml` 中设置 `fuse_layers: false`。

| 场景                               | 建议设置            | 说明                               |
| ---------------------------------- | ------------------- | ---------------------------------- |
| 4× RTX 4090（device_map=auto）     | `fuse_layers: false`| 层间通信开销抵消融合收益           |
| 单卡 RTX 4090 / A100（整模型单卡） | `fuse_layers: true` | 此时 fusion 有效，decode ~1.5–2×   |

---

### 问题 F：HFLM 调用 AWQ 模型的属性 / 方法失败

**现象**：连续出现两类 `AttributeError`：

```text
# 第一次报错
'Qwen2AWQForCausalLM' object has no attribute 'device'

# 修复 device 后第二次报错
'Qwen2AWQForCausalLM' object has no attribute 'tie_weights'
```

**原因**：lm_eval HFLM 初始化时访问 `model.device`（line 53）和调用 `model.tie_weights()`（line 188），
这两个是 `transformers.PreTrainedModel` 的标准接口。AutoAWQ 模型不继承该基类，缺少这些属性 / 方法。

**修复**：在传入 HFLM 前动态注入缺失属性：

```python
# step2_awq_eval.py → load_awq_model() 末尾
if not hasattr(model, "device"):
    model.device = next(model.parameters()).device
if not hasattr(model, "dtype"):
    model.dtype = next(model.parameters()).dtype
if not hasattr(model, "tie_weights"):
    model.tie_weights = lambda: None  # no-op，HFLM 调用后不做任何事
```

**lm_eval 0.4.11 访问顺序**（按出现先后）：

| 顺序 | 属性 / 方法      | AWQ 模型是否有 | 处理方式          |
| ---- | ---------------- | -------------- | ----------------- |
| 1    | `.device`        | 无             | 手动注入          |
| 2    | `.config`        | 有             | 无需处理          |
| 3    | `.tie_weights()` | 无             | 注入 no-op lambda |

---

### 问题 G：4096 token 上下文下 AWQ 模型 EOS 提前触发

**现象**：profiling 阶段，AWQ 模型在 4096 token 全 pad 输入时只生成约 **6 个 token** 便触发 EOS，
而 FP16 模型同等输入可正常生成 128 个 token。原 profiling 代码用 `128 / 总时间` 计算 tokens/s，
导致 4096 ctx 的 tokens/s 虚高（报告 ~210 tps，实际约 10 tps）。

**原因**：量化误差改变了模型在极端输入（全 pad）下的 logit 分布。长上下文时量化后的模型更
容易在 pad 序列后生成 EOS，而 FP16 模型对此有更强的鲁棒性。

**修复**：`eval/profile_memory.py` 改为记录实际生成的 token 数：

```python
out = model.generate(input_ids, ..., max_new_tokens=generation_length)
actual_tokens = out.shape[1] - input_ids.shape[1]   # 实际生成数（可能 < generation_length）
entry["decode_tokens_per_sec"] = round(actual_tokens / gen_time, 2)
entry["actual_new_tokens"]     = round(actual_tokens)
# 如果实际生成数 < 90% 目标值，打印 WARNING
```

已修复：`eval/profile_memory.py`（对 FP16 和后续所有模型均适用）

> **注**：使用真实文本 prompt（非全 pad）进行 profiling 可完全避免此问题，后续阶段建议改进。

---

### 问题 H：--skip_xxx 重跑时 awq_summary.json 丢失已有字段

**现象**：先跑 PPL + profiling，再用 `--skip_ppl --skip_profile` 单独跑 zero-shot，
最终生成的 `awq_summary.json` 中缺少 ppl 和 profiling 字段。

**原因**：`summary` dict 初始化为空，`--skip_xxx` 跳过的阶段不写入 summary，
最终 `json.dump(summary, ...)` 覆盖了旧文件，丢失已有数据。

**修复**：在 summary 初始化后立即从已有 JSON 文件预填充对应字段：

```python
_ppl_file = f"{out_dir}/ppl/{model_name}_ppl.json"
if args.skip_ppl and os.path.exists(_ppl_file):
    with open(_ppl_file) as f:
        summary["ppl"] = json.load(f).get("ppl")

_profile_file = f"{out_dir}/latency/{model_name}_profile.json"
if args.skip_profile and os.path.exists(_profile_file):
    with open(_profile_file) as f:
        summary["profiling"] = json.load(f)
```

已修复：`experiments/step2_awq_eval.py`

---

### 问题 I：AWQ decode 速度在 4 卡多 GPU 场景下比 FP16 慢（反直觉结果）

**现象**：实测 AWQ W4A16 decode 吞吐量约 29 tps，比 FP16 基线 48.8 tps **慢约 40%**，
尽管 AWQ 权重体积只有 FP16 的 1/4（5.3 GB vs 14.5 GB）。

**背景——为什么 INT4 理论上应该更快**：

LLM 的 decode 阶段（单 token 生成）是典型的 **memory-bandwidth-bound** 工作负载：
GPU 计算单元等待 VRAM 读取权重的时间远多于实际计算时间。
在单卡场景下，读取 INT4 权重的带宽消耗只有 FP16 的 1/4，理论上可提速 ~4×，
扣除 dequantization 开销后实际约 2–3×。

```
单卡 FP16 Decode:  读取 14.5 GB 权重 → 直接 cuBLAS GEMM
                   瓶颈：内存带宽（14.5 GB/token）

单卡 AWQ Decode:   读取 3.6 GB INT4 权重 → dequant → FP16 GEMM
                   带宽减少 4×，dequant 开销小，净加速 ~2–3×
```

**为什么多卡场景反而慢**（三个叠加原因）：

**原因 1：pipeline parallel 已经把每卡负载摊薄，带宽优势缩小**

4 卡 `device_map=auto` 将 28 层均分到 4 卡，每卡只持有 7 层（1/4 模型）：

```
FP16：每卡持有 ~3.6 GB 权重，每 token 读 ~3.6 GB
AWQ：每卡持有 ~0.9 GB INT4 权重，每 token 读 ~0.9 GB
```

相比单卡（FP16 读 14.5 GB），FP16 每卡只需读 3.6 GB，已经降低了带宽压力。
AWQ 从 3.6 GB 降到 0.9 GB，相对优势没有单卡时那么突出。

**原因 2：pipeline parallel 是串行执行，INT4 kernel overhead 串行累积**

4 卡的执行时序是**严格串行**的（非张量并行）：

```
GPU 0（层 0–6）完成 → 传激活（7 KB）→ GPU 1（层 7–13）完成 → … → GPU 3
```

AWQ 每层执行 3 步：① 读取 INT4 weights → ② dequantize → ③ FP16 GEMM。
FP16 每层只需：① 读取 FP16 weights → ② cuBLAS GEMM（单步，高度优化）。
在 pipeline 串行执行下，AWQ 多出的 dequant kernel launch 在 4 × 7 = 28 层中逐层累积。

**原因 3：autoawq GEMM kernel 在 batch=1、小矩阵下效率低于 cuBLAS**

decode 阶段 batch=1，实际是 GEMV（矩阵-向量乘），而非 GEMM（矩阵-矩阵乘）。
autoawq 配置使用 `version: "GEMM"` kernel，该 kernel 针对大 batch 优化，
对 Qwen2-7B 在 batch=1 的权重矩阵形状（如 `(3584, 18944)` 乘以 `(1, 3584)`）效率有限。
cuBLAS 的 FP16 SGEMM/SGEMV 在这类形状上已深度调优（batch=1 path）。

> **潜在优化**：将 `configs/awq.yaml` 中的 `version: "GEMM"` 改为 `version: "GEMV"` 并测试，
> GEMV kernel 专为 batch=1 decode 设计，可能显著改善 tokens/s。

**实测数字汇总**：

| 场景                          | tokens/s（实测）| 说明                     |
| ----------------------------- | --------------- | ------------------------ |
| FP16，4× RTX 4090             | 48.8 tps        | 当前基线                 |
| AWQ W4，4× RTX 4090（GEMM）   | 29.5 tps        | 比 FP16 慢 40%           |
| AWQ W4，单卡 RTX 4090（估算） | ~150–200 tps    | INT4 GEMV 优势充分发挥   |

**结论**：AWQ 在当前 4 卡配置下的收益**只在显存**（14.5 GB → 5.3 GB），速度无收益。
如需验证速度收益，需在单卡部署场景下测试（或使用张量并行而非流水线并行的多卡设置）。

---

## 三、配置项易错点速查

| 配置项               | 正确值（多卡）    | 错误值      | 错误影响                           |
| -------------------- | ----------------- | ----------- | ---------------------------------- |
| `fuse_layers`        | `false`           | `true`      | tokens/s 下降，长 ctx 结果异常     |
| `version`            | `"GEMM"` 或 `"GEMV"` | —        | GEMM 对 batch=1 decode 非最优      |
| `device_map`         | `"auto"`          | `"cuda:0"`  | 7B FP16 需要多卡；AWQ 单卡可用     |
| `trust_remote_code`  | 不传              | `True`      | datasets ≥3.0 报 ERROR             |

---

## 四、结果合理性速查（AWQ W4A16）

如果在新设备上跑出的数字偏差较大，优先排查环境和配置，而非认为是正常波动。

| 指标                     | 本次结果  | 合理范围   | 偏差过大时排查方向               |
| ------------------------ | --------- | ---------- | -------------------------------- |
| WikiText-2 PPL           | 7.3432    | 7.0–8.0    | 量化模型路径是否正确             |
| PIQA acc_norm            | 0.8118    | 0.78–0.83  | lm_eval 版本、HFLM 模型加载方式  |
| HellaSwag acc_norm       | 0.7813    | 0.75–0.80  | 同上                             |
| LAMBADA acc              | 0.7304    | 0.67–0.75  | 同上                             |
| WinoGrande acc           | 0.7190    | 0.67–0.74  | 同上                             |
| decode tokens/s（512 ctx）| 29.5 tps  | 20–50 tps  | fuse_layers 是否 false           |
| 4096 ctx actual_new_tokens | 6 tokens | —         | 正常（全 pad 输入触发 EOS，预期行为）|
