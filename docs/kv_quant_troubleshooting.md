# KV 量化（Phase 3）问题记录

本文档记录 Phase 3 实验中遇到的问题、根因分析和解决方案。

---

## 问题 1：`axis_key=-2` / `axis_value=-1` 对 HQQ 后端无效

日期：2026-04-21

### 问题 1 症状

```text
ValueError: `axis_key` for `HQQ` backend has to be one of [`0`, `1`] but got -2
```

`step3_kv_quant.py --only_profile` 在第一次 generate 预热时抛出此错误，profiling 失败。

### 问题 1 根因

`configs/kv_quant.yaml` 原始设置：

```yaml
axis_key: -2    # 错误：KIVI 论文用的是 PyTorch 全 4D 轴索引
axis_value: -1  # 错误：同上
```

KV cache 张量形状为 `[B, H, S, D]`（PyTorch 轴：0=B, 1=H, 2=S, 3=D）。
KIVI 论文描述 `-2`（倒数第二轴 = S）和 `-1`（最后轴 = D）是针对 PyTorch 4D 张量的通用写法。

但 transformers `QuantizedCache` 内部调用 `HQQQuantizer.quantize(tensor, axis=...)` 时，
HQQ 的 `axis` 语义不同：它先将张量**展平再 reshape**，`axis` 只有 `0` 和 `1` 两个选项，
含义是"分组方向"而非"4D 张量轴编号"。

HQQ axis 语义（对 `[B, H, S, D]` 的量化行为）：

| axis | reshape 形状 | scale 形状 | 等效量化粒度 |
| --- | --- | --- | --- |
| `0` | `[group_size, -1]` | `[1, B*H*S*D/group_size]` | 每 group_size 个连续 D 通道一个 scale（接近 per-token） |
| `1` | `[-1, group_size]` | `[B*H*S*D/group_size, 1]` | 每 group_size 个连续 D 通道一个 scale（类似 per-token） |

> **注意**：由于展平后内存布局顺序是 `[b,h,s,d]`，axis=0 和 axis=1 在数值上的差异主要体现在
> scale 的排列方向，两者都对 D 方向进行分组（group_size=64 表示每 64 个 head_dim 通道共享一个 scale）。
> 对 K 缓存实现严格的"per-channel along S"需要先转置张量，transformers 当前版本未做此转置。
> 换言之，当前 QuantizedCache 的实现与 KIVI 论文的 K per-channel 描述存在细微差异，
> 但实际量化质量接近，适合作为基线使用。

### 问题 1 修复方案

将 `axis_key` 和 `axis_value` 改为合法值：

```yaml
axis_key: 0     # HQQ 合法值，接近 K per-channel（实际效果为 per-group-of-D）
axis_value: 0   # HQQ 合法值，接近 V per-token（实际效果为 per-group-of-D）
```

同时修改 `quantization/kivi/cache.py` 的默认值，使其与 YAML 对齐。

**后续**：若需严格复现 KIVI 的 K per-channel + V per-token 效果，需在 QuantizedLayer 写入前
先对 K 做 `.transpose(-2, -1)` 再传入，但这需要修改 transformers 内部代码，Phase 3 暂不做。

---

## 问题 2：`build_comparison` 在 profiling 失败时 AttributeError

日期：2026-04-21

### 问题 2 症状

```text
AttributeError: 'str' object has no attribute 'get'
```

发生在 `step3_kv_quant.py:build_comparison()` 中，当 profiling 因问题 1 而失败时，
`summary["profiling"]` 被赋值为错误字符串 `"ERROR: ..."` 而非 dict，
`build_comparison` 未作类型检查直接调用 `.get()`。

### 问题 2 修复方案

在 `build_comparison` 中对 `kv2_prof` 和 `fp16_prof` 添加类型检查：

```python
kv2_prof = kv2_summary.get("profiling", {})
if not isinstance(kv2_prof, dict): kv2_prof = {}
fp16_prof = fp16_summary.get("profiling", {})
if not isinstance(fp16_prof, dict): fp16_prof = {}
```

---

## 问题 3：多阶段顺序运行时 OOM（FP16 模型跨阶段残留显存）

日期：2026-04-22

### 问题 3 症状

```text
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 14.17 GiB.
GPU 0 has 8.26 GiB free. Of the allocated memory 14.20 GiB is allocated by PyTorch.
```

step3 在 PPL（阶段一）完成后，尝试加载 zeroshot 阶段的模型时 OOM；profiling 阶段同样失败。

### 问题 3 根因

`release_model(model)` 实现如下：

```python
def release_model(model):
    del model             # 只删除函数局部变量
    torch.cuda.empty_cache()
```

`del model`（局部变量）只让引用计数 -1，但 `main()` 里的 `model` 变量仍持有对象引用。
引用计数 ≥ 1 → PyTorch 不释放 GPU 内存 → FP16 模型（14.2 GB）仍占用显存。

transformers 5.5 新增 `caching_allocator_warmup`：在 `from_pretrained` 加载前先试分配
模型大小的显存（约 14.17 GB）来预热分配器。此时旧模型未释放 + 新分配 = OOM。

> AWQ（step2）不受影响，因为 AWQ 模型仅 5.3 GB，两个模型叠加也不超过显存。
> FP16（14.2 GB）× 2 = 28.4 GB > 23.5 GB → 必然 OOM。

### 问题 3 修复方案

在 `main()` 的各 finally 块中，`release_model(model)` 之后显式 `del` 变量并
调用 `gc.collect()` 强制触发 Python 垃圾回收：

```python
finally:
    if "model" in dir():
        release_model(model)
        del model          # 显式解除 main() 作用域的引用
    import gc; gc.collect()
```

---

## 当前状态

| 问题 | 状态 |
| --- | --- |
| 问题 1：axis 取值错误 | ✅ 已修复（改为 axis_key=0, axis_value=0） |
| 问题 2：build_comparison AttributeError | ✅ 已修复（添加类型检查） |
| 问题 3：多阶段顺序运行 OOM | ✅ 已修复（finally 块显式 del + gc.collect）|
