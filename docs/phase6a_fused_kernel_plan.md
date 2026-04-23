# Phase 6A 计划：KV 反量化 + Attention 融合 Kernel

> 创建日期：2026-04-23
> 前置完成：Phase 5 全部（自适应 KV 量化，Oracle PPL 验证核心贡献）
> 目标：消除 HF 路径下 QuantizedCache Python 层反量化开销，让
> W4+自适应 KV 的推理速度回到 W4 HF 基线水平

---

## 一、为什么在 Phase 5 之后做这件事

Phase 5 完成后，故事的三条腿：

| 维度 | 状态 | 结论 |
| --- | --- | --- |
| 显存 | ✅ 已验证 | W4+KV2 总显存 −59%（vs FP16） |
| 质量 | ✅ 已验证 | 自适应 KV 生成质量比均匀 INT2 好 30–42% |
| 速度 | ❌ 当前缺口 | W4+KV2 HF 比 FP16 HF 慢 38%，KV 量化本身贡献 −25% |

Phase 6A 补速度这条腿。

---

## 二、瓶颈分析：两个独立的慢的来源

W4+KV2 HF 路径的总慢（−38%）来自两个**独立**来源：

```
FP16 HF:       46.4 tps   ← 参考点
    ↓ 换成 AWQ 权重（HF 路径，无 Marlin kernel）
AWQ HF:        ~38  tps   （−18%）原因：INT4 权重在 HF 路径需先反量化再 GEMM，
                                        无 vLLM Marlin 的 fused INT4 GEMM
    ↓ 加 QuantizedCache KV2
W4+KV2 HF:     28.7 tps   （再 −25%）原因：Python 层 QuantizedCache.update()
                                            调度开销（每步 decode 都走 Python）
```

Phase 6A 只针对**第二块**（KV Python 开销），用 Triton fused kernel 替换。

第一块（W4 在 HF 路径无 Marlin）留给未来工作，或在 vLLM 侧单独解决。

---

## 三、推理框架：不需要 vLLM，全程 HF 路径

### 3.1 核心矛盾（已明确）

| 需求 | 框架要求 |
| --- | --- |
| AWQ 的 2.68× 速度收益 | 需要 vLLM（Marlin kernel for INT4 weight GEMM） |
| 自定义 KV 量化 | 只能 HF 路径（QuantizedCache 是 transformers API，vLLM 不支持注入） |

**二者无法共存**。vLLM 的 PagedAttention 完全管理 KV cache，无法注入自定义量化逻辑。

### 3.2 因此的选择

- **整个实验统一在 HF 路径**
- AWQ 在 HF 路径下无 Marlin，速度收益不显现（但**显存收益完全保留**）
- vLLM 的 175.7 tps 数据单独报告（AWQ 权重压缩的推理加速上界），不与 KV 实验混用

### 3.3 AWQ 还在吗

**在，且完全兼容。** AWQ 管权重（W_Q/K/V/O 四个投影矩阵），fused kernel 管 attention 计算，操作的是**不同的张量，在 forward 中的不同阶段**：

```
输入 x
  │
  ├─ Q = x @ W_Q  ← autoawq INT4 linear（不动）
  ├─ K = x @ W_K  ← autoawq INT4 linear（不动）
  └─ V = x @ W_V  ← autoawq INT4 linear（不动）
         │
         ▼
   ┌─────────────────────────────────────────┐
   │  KV cache 写入 + attention 计算          │
   │  当前：QuantizedCache.update()（Python）  │
   │  Phase 6A：Triton fused kernel（替换）    │
   └─────────────────────────────────────────┘
         │
         ▼
  out @ W_O  ← autoawq INT4 linear（不动）
```

---

## 四、实现方案

### 4.1 Triton fused kernel 设计

```
输入：
  Q         [batch, n_heads, seq_q, head_dim]  FP16
  K_packed  [batch, kv_heads, ctx, head_dim//pack]  INT2 packed（pack=16）
  V_packed  [同上]
  k_scales  [batch, kv_heads, ctx, head_dim//group_size]  FP16
  v_scales  [同上]

输出：
  attn_out  [batch, n_heads, seq_q, head_dim]  FP16
```

内部结构（FlashAttention 风格 tiling）：

```
外层：tile Q（沿 seq_q 维度）
  内层：tile K/V（沿 ctx 维度）
    │
    ├─ load K_packed tile → unpack INT2 → dequantize（用 scales）→ K_fp16
    ├─ compute QK^T / sqrt(head_dim)
    ├─ apply causal mask
    ├─ load V_packed tile → unpack INT2 → dequantize → V_fp16
    └─ accumulate weighted V
  更新 online softmax（log-sum-exp trick）
输出 attn_out tile
```

关键实现细节：

- **INT2 unpack**：每个 uint8 存 4 个 INT2 值，需要位操作解包
- **group dequant**：group_size=64，每 64 个 head_dim 元素共享一组 scale/zero
- **Qwen2 GQA**：4 个 KV heads，28 个 Q heads，kernel 内处理 head repeat
  （每个 KV head 对应 7 个 Q head，可用 `kv_head_idx = q_head_idx // 7`）
- **自适应精度**：7 个 INT4 层 + 21 个 INT2 层，kernel 接受 `nbits` 参数动态切换

### 4.2 模型集成（monkey-patch）

```python
# quantization/kivi/fused_kernel.py
import triton
import triton.language as tl

@triton.jit
def fused_kv_attention_kernel(
    Q_ptr, K_ptr, V_ptr,
    K_scales_ptr, V_scales_ptr,
    Out_ptr,
    # strides ...
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr, GROUP_SIZE: tl.constexpr,
    NBITS: tl.constexpr,
):
    # ... FlashAttention + dequant 实现

def patch_model_with_fused_kernel(model, precision_map):
    """替换所有 attention 模块，插入 fused kernel"""
    for layer_idx, layer in enumerate(model.model.layers):
        nbits = precision_map.get(layer_idx, 2)
        original_attn = layer.self_attn
        layer.self_attn = FusedKVAttentionWrapper(original_attn, nbits)
```

### 4.3 对比实验设计

所有实验统一在 HF 路径，baseline 保持不变：

| 方法 | KV 实现 | 预期 tps (ctx=4096) | 显存 ctx=8192 |
| --- | --- | --- | --- |
| FP16 HF | 标准 DynamicCache | 46.4 | 16,101 MB |
| AWQ HF | 标准 DynamicCache | ~38 | OOM |
| AWQ + KV2（当前 baseline） | QuantizedCache（Python） | 28.7 | 6,551 MB |
| AWQ + 自适应 KV（当前 baseline） | QuantizedCache（Python） | 28.6 | 6,565 MB |
| **AWQ + 自适应 KV + fused kernel** | Triton fused kernel | **目标 ~35–38** | **6,565 MB** |

长 ctx / 高 batch 场景（KV 带宽节省开始显现）：

| 场景 | 当前 W4+自适应 | 加 fused kernel 预期 |
| --- | --- | --- |
| batch=1, ctx=8192 | 25.3 tps | ~30 tps |
| batch=8, ctx=4096 | 82.4 tps | ~90–100 tps（带宽节省更显著）|

---

## 五、速度收益来自两部分

### 5.1 Python 开销消除（所有场景）

QuantizedCache.update() 每步 decode 都走 Python dispatch，包括：
- 量化/反量化 Python 函数调用
- PyTorch autograd 图构建开销
- CPU-GPU 同步点

fused kernel 把这些全部移入 GPU，消除 CPU 端瓶颈。

### 5.2 带宽节省（长 ctx / 高 batch）

Phase 5C 数据已经佐证这个规律：

| ctx | W4+KV2 vs FP16 HF 差距 |
| --- | --- |
| 512 | −33% |
| 4096 | −10% |
| 8192 | FP16 OOM，无法对比 |

随 ctx 增大差距收窄，原因：attention 阶段读取 KV cache 的带宽占主导，INT2 读取量是 FP16 的 1/4，带宽节省开始抵消反量化开销。fused kernel 通过 on-the-fly dequant 进一步利用这一优势（避免中间 FP16 KV 张量的写回）。

---

## 六、工程难度评估

| 任务 | 难度 | 说明 |
| --- | --- | --- |
| Triton kernel 骨架（FlashAttn 风格）| 中 | 参考 flash-attention triton 实现，约 150 行 |
| INT2 pack/unpack 位操作 | 低-中 | 标准操作，有参考实现 |
| Group-wise dequant（group_size=64）| 低 | scale × (x - zero)，在 tile 内计算 |
| Qwen2 GQA head repeat | 中 | 需要在 kernel 参数里传 `num_kv_groups=7` |
| 自适应精度（INT4/INT2 动态切换）| 低 | 传 `NBITS` constexpr 参数，分支编译 |
| 模型集成（monkey-patch）| 低 | 参考现有 patch.py 结构 |
| **总估计开发周期** | | 熟悉 Triton 的话约 **1–2 周** |

不需要修改 vLLM，不需要修改 autoawq，依赖只有 Triton（已在环境里）。

---

## 七、Path A 的边界与不做的事

**做：**
- KV dequant + attention fused（替换 QuantizedCache + SDPA）
- 支持 INT2 / INT4 混合精度（自适应方案）
- 在 HF 路径下 benchmark，与 QuantizedCache baseline 对比

**不做（留给未来工作）：**
- W4 权重 GEMM kernel（需要实现 Marlin 类的 INT4 GEMM）
- vLLM 集成（需要修改 PagedAttention，工程量大一个量级）
- W4 + KV 三合一 kernel（tile size 严重冲突，风险高）

**论文中的定位：**

> "我们提出的 fused attention kernel 消除了 Python 层 KV 反量化调度开销，
> 使 W4+自适应 KV 的 decode 速度恢复到 W4 HF 基线水平；
> 在高 batch / 长 ctx 场景下，INT2 KV cache 的带宽节省进一步带来额外加速。
> 将本 kernel 集成至 vLLM 等生产级框架是未来工作方向。"

---

## 八、变更日志

| 日期 | 内容 |
| --- | --- |
| 2026-04-23 | 初稿。基于 Phase 5 完成后与 Phase 6A 方向的讨论整理。 |
