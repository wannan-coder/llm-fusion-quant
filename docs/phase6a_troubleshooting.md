# Phase 6A 问题记录：Triton Fused KV Kernel

> 创建日期：2026-04-23
> 对应文件：`quantization/kivi/fused_attention.py`

---

## 问题 1：`tl.math.round` 在 Triton 3.6.0 中不存在

### P1 现象

```text
AttributeError: module 'triton.language' has no attribute 'math'
```

初始版本的 kernel 尝试用 `tl.math.round(x)` 对量化整数做四舍五入：

```python
x_q = tl.math.round((x_fp - zero) / scale * max_q)  # 错误写法
```

### P1 根本原因

Triton 3.x 不提供 `tl.math.round`。`tl.math` 模块只包含部分数学函数（exp、log、sqrt 等）。

### P1 解决方案

将量化步骤从 Triton kernel 移入 PyTorch，用 `tensor.round_()` 完成四舍五入后再传入 kernel 做 bit packing：

```python
x_q = ((x_flat - zero) / scale * max_q).round_().clamp_(0, max_q).to(torch.uint8)
# Triton kernel 只做 bit packing，无需 round
```

---

## 问题 2：`tl.arange` 要求参数为 `tl.constexpr`

### P2 现象

```text
triton.compiler.errors.CompilationError:
  at ...tl.arange(0, n_packed)...
  "arange's arguments must be of type tl.constexpr"
```

初始写法将 constexpr 赋值给普通变量后再传给 `tl.arange`：

```python
n_packed = head_dim // 4
offs = tl.arange(0, n_packed)   # 报错：n_packed 不是 constexpr
```

### P2 根本原因

Triton 3.x 中，将 `tl.constexpr` 值赋给普通变量后不保留 constexpr 属性，
`tl.arange` 的 `end` 参数必须是编译时常量。

### P2 解决方案

将算术表达式直接写在 `tl.arange` 参数位置（constexpr 算术表达式仍是 constexpr）：

```python
offs = tl.arange(0, head_dim // 4)   # head_dim 是 tl.constexpr，结果也是 constexpr
```

同理，`tl.static_range` 的参数也须是 constexpr：

```python
for g in tl.static_range(0, n_groups):  # n_groups 须为 tl.constexpr
```

---

## 问题 3：`device_map='cuda:0'` 不再有效

### P3 现象

```text
ValueError: If passing a string for device_map, please choose 'auto'.
```

### P3 解决方案

transformers 5.x 只允许 `'auto'`、`'balanced'` 等预设字符串：

```python
# 错误
model = AutoModelForCausalLM.from_pretrained(..., device_map='cuda:0')
# 正确
model = AutoModelForCausalLM.from_pretrained(..., device_map='auto')
```

---

## 问题 4：SimpleQuantizedKVCache 缺少 `is_compileable` 属性

### P4 现象

```text
AttributeError: 'SimpleQuantizedKVCache' object has no attribute 'is_compileable'
```

transformers 的生成流程在 `model.generate()` 内部检查 `past_key_values.is_compileable`。

### P4 根本原因

transformers 5.5.x 要求所有 `past_key_values` 对象实现 `is_compileable` 属性。
自定义 cache 类不继承 `transformers.Cache`，需手动添加。

### P4 解决方案

在两个 cache 类中添加类属性：

```python
class SimpleQuantizedKVCache:
    is_compileable = False   # 必须添加

class AdaptiveSimpleQuantizedKVCache:
    is_compileable = False
```

---

## 问题 5：`torch_dtype` 参数被废弃

### P5 现象

```text
UserWarning: `torch_dtype` is deprecated! Use `dtype` instead!
```

### P5 解决方案

```python
# 旧（仍可用但 warning）
model = AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.float16)
# 新（推荐）
model = AutoModelForCausalLM.from_pretrained(..., dtype=torch.float16)
```

---

## 问题 6：SimpleQuantizedKVCache 缺少 `get_mask_sizes` 方法

### P6 现象

```text
AttributeError: 'SimpleQuantizedKVCache' object has no attribute 'get_mask_sizes'
```

出现在 `model.generate()` → `masking_utils._preprocess_mask_arguments()` 中：

```python
kv_length, kv_offset = past_key_values.get_mask_sizes(q_length, layer_idx)
```

### P6 根本原因

transformers 5.5.x 新增 `get_mask_sizes(query_length, layer_idx)` 和 `get_max_cache_shape()`
作为 cache 接口的必要方法（用于 causal attention mask 构建）。
自定义 cache 不继承 `transformers.Cache`，需手动实现。

### P6 解决方案

在 `SimpleQuantizedKVCache` 和 `AdaptiveSimpleQuantizedKVCache` 中添加：

```python
def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple:
    return self.get_seq_length(layer_idx) + query_length, 0  # kv_length, kv_offset

def get_max_cache_shape(self) -> None:
    return None  # 动态 cache，无固定上限
```

---

## 问题 7：多卡环境下 Triton kernel 报 "cpu tensor?" 错误

### P7 现象

```text
ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)
```

在 `device_map='auto'` 加载的双卡模型中（Qwen2-7B FP16 约 14GB 分布在两卡），
layer 4+ 分配在 `cuda:1` 上，而 Triton 默认使用当前线程的 CUDA context（`cuda:0`），
导致无法访问 `cuda:1` 上的张量。错误信息 "cpu tensor" 是 Triton 的误判。

### P7 根本原因

Triton kernel 使用当前 CUDA context 确定 stream，
多卡场景下 context device 与张量 device 不一致时失败。

### P7 解决方案

在 `quantize_kv()` 和 `dequantize_kv()` 的 Triton kernel 调用处，
用 `torch.cuda.device()` 临时切换 context：

```python
with torch.cuda.device(x.device):   # 确保 context 与张量 device 匹配
    _pack_int2_kernel[grid](x_q_cont, packed, head_dim=head_dim, n_rows=n_rows)
```

context manager 只影响当前线程，线程安全，无副作用。

---

## 已知限制

1. **v1 Triton kernel 只做 pack/unpack**：attention 计算仍使用 PyTorch SDPA；真正的 dequant+attention 融合（消除中间 FP16 KV 写回）留给 v2 实现。
2. **group_size 须整除 head_dim**：当前配置 group_size=64, head_dim=128（Qwen2-7B）；其他 head_dim 需相应调整。
3. **nbits 只支持 2 或 4**：kernel 使用 constexpr 分支编译，不支持其他精度。

---

## 变更日志

| 日期 | 内容 |
| --- | --- |
| 2026-04-23 | 初稿，记录 Phase 6A 开发中遇到的 7 个主要问题及解决方案。 |
