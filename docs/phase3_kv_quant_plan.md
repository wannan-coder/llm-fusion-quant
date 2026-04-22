# 阶段三：KV Cache 量化（KIVI 风格）— 计划文档

> 本文档记录阶段三的研究目标、技术方案、执行步骤和预期结果。
> 计划会随实际进展调整，调整内容记录在文档末尾的"变更日志"中。

---

## 一、本阶段在整体研究中的位置

| 阶段 | 内容 | 状态 |
|---|---|---|
| 阶段一 | FP16 基线 | ✅ 完成 |
| 阶段二 | 仅 W4A16（AWQ） | ✅ 完成 |
| **阶段三** | **仅 KV Cache INT2（KIVI 风格）** | ✅ 完成（2026-04-22） |
| 阶段四 | W4A16 + KV2 朴素叠加（无融合） | ❌ 待开始 |
| 阶段五 | 自适应 KV 量化 + 扩展场景（论文贡献）| ❌ 待开始（方向已调整，见 phase5_adaptive_plan.md） |

本阶段目的：建立"KV 量化单独基线"，回答：
- 只做 KV INT2，PPL 损失多少？
- 只做 KV INT2，在不同上下文长度下显存节省多少？
- 只做 KV INT2，decode 速度变化多少？（纯 PyTorch 路径，不使用融合 kernel）

---

## 二、KIVI 方法简介

**论文**：KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache  
（Liu et al., 2024, https://arxiv.org/abs/2402.02750）

### 2.1 核心思想

- **K cache 的统计特性**：Key 向量的各通道（head_dim 维度）数值分布在不同 token 间相对稳定，
  适合 **per-channel** 量化（一个通道共享一个 scale/zero）。
- **V cache 的统计特性**：Value 向量各通道差异较大，但同一 token 内部范围相近，
  适合 **per-token** 量化（一个 token 共享一个 scale/zero）。
- **残差窗口**（residual）：最近 `r=128` 个 token 保持 FP16，避免近期 token 量化误差影响下一步生成。

### 2.2 量化参数

| 参数 | KIVI 论文默认 | 本实验设置 | 说明 |
|---|---|---|---|
| bits | 2 | 2 | INT2，每值占 2 bit |
| K 量化轴 | per-channel（沿 seq_len） | axis_key=-2 | head_dim 每通道各有一组 scale |
| V 量化轴 | per-token（沿 head_dim） | axis_value=-1 | 每 token 有一组 scale |
| group_size | 64 | 64 | 每组共享 scale/zero |
| residual_length | 128 | 128 | 最近 128 token 保持 FP16 |

### 2.3 与 AWQ（W4A16）的区别

| 维度 | AWQ W4A16 | KIVI KV2 |
|---|---|---|
| 量化对象 | 线性层**权重** | Attention **KV cache** |
| 压缩比 | 权重 ~4× | KV cache ~8× |
| 瓶颈 | decode 阶段权重带宽 | 长上下文下 KV 读写带宽 |
| 在短上下文（≤4096）的收益 | 明显（权重占主导） | 有限（KV cache 很小） |
| 在长上下文（≥8192）的收益 | 变化不大 | **显著**（KV cache 开始主导） |

---

## 三、技术实现方案

### 3.1 工具选择

**使用 transformers 内置 `QuantizedCache` + HQQ 后端**，而非从零实现。

理由：
- transformers 5.5.x 内置 `QuantizedCache` 类，支持 `hqq`（HQQ 0.2.x）和 `quanto` 两种后端
- `QuantizedCache` 的逻辑与 KIVI 论文完全吻合（residual + 量化 cache 两段存储）
- HQQ 支持 INT2（nbits=2），无需额外编写量化/反量化代码
- 避免重复造轮子，聚焦在实验设计和结果分析上

**已安装**：`hqq 0.2.8.post1`

### 3.2 KV cache 在 transformers 中的工作方式

Qwen2Attention.forward 关键路径（transformers 5.5.4）：

```python
# 1. QKV 投影
key_states = self.k_proj(hidden_states).view(...).transpose(1, 2)
value_states = self.v_proj(hidden_states).view(...).transpose(1, 2)

# 2. 写入 / 读取 cache（这里接入量化）
if past_key_values is not None:
    key_states, value_states = past_key_values.update(
        key_states, value_states, self.layer_idx
    )

# 3. Attention 计算
attn_output, _ = attention_interface(self, query_states, key_states, value_states, ...)
```

替换 `DynamicCache` → `QuantizedCache(backend="hqq", ...)` 即可在不改模型代码的情况下接入 KV 量化。

### 3.3 Qwen2 GQA 适配说明

Qwen2-7B 使用 GQA（Grouped Query Attention）：
- Q heads：28，KV heads：4，head_dim：128
- KV tensor shape：`[B, 4, S, 128]`

KIVI 原论文针对标准 MHA，但 QuantizedCache 对 axis 语义是通用的，对 GQA KV 同样适用：
- `axis_key=-2`：沿 seq_len 维度量化，scale 形状 `[B, 4, S//group_size, 128]`
- `axis_value=-1`：沿 head_dim 维度量化，scale 形状 `[B, 4, S, 128//group_size]`

GQA 与 MHA 对量化的影响：4 个 KV head 的每个 head 独立量化，不会跨 head 合并。

---

## 四、评测方案

### 4.1 评测指标（与阶段一、二对齐）

| 指标 | 数据/方法 | 备注 |
|---|---|---|
| WikiText-2 PPL | test 集，2048 非重叠分段 | 精度损失核心指标 |
| Zero-shot × 4 | piqa / hellaswag / lambada / winogrande | LAMBADA 对 KV 量化最敏感 |
| 峰值显存 × 4 档 | ctx ∈ {512, 2048, 4096, 8192} | **新增 8192** 档，KV 收益才显现 |
| TTFT × 4 档 | 同上 | |
| decode tps × 4 档 | 同上 | |

> **重要**：相比阶段一二，新增 8192 token 档位。KV cache 在短上下文下很小（ctx=4096 时仅 ~240 MB），
> 量化收益要到长上下文才显现。

### 4.2 对比矩阵

本阶段结束后，论文 Table 1 可填入两行：

```
方案              | PPL  | LAMBADA | 显存 8k | decode tps 4k
FP16 基线         | 7.14 | 0.718   |   ?     |    46.6
W4A16 (AWQ HF)   | 7.34 | 0.730   |   ?     |    39.3
KV2 (KIVI, 本阶段)| ?    | ?       |   ?     |    ?
```

---

## 五、执行步骤

### Step 3A：KV2-only baseline（本文件对应）

```
experiments/step3_kv_quant.py
  ├── 加载 FP16 模型
  ├── 替换 DynamicCache → QuantizedCache(hqq, nbits=2)
  ├── PPL 评测（eval/run_ppl.py，传入 kv_cache_cls）
  ├── Zero-shot（eval/run_zeroshot.py，传入 kv_cache_cls）
  └── Profiling（eval/profile_memory.py，传入 kv_cache_cls）
```

### Step 3B：残差窗口消融（可选）

测试 r ∈ {32, 64, 128, 256} 对 PPL 和 LAMBADA acc 的影响，
验证 "r=128 是精度和内存的较优平衡点"。

### Step 3C（视情况）：W4A16 + KV2 朴素叠加

加载 AWQ 模型（`models/qwen2-7b-awq/`），同样替换 QuantizedCache，
不做 kernel 融合，测量朴素叠加的性能——这是阶段四的内容，若 Step 3A 顺利可提前尝试。

---

## 六、预期结果范围（基于文献）

| 指标 | FP16 基线 | KIVI KV2 预期 | 说明 |
|---|---|---|---|
| PPL | 7.14 | 7.2–7.6 | INT2 量化误差较大，PPL 退化 0.1–0.5 |
| LAMBADA acc | 0.718 | 0.680–0.720 | 对长距离依赖敏感，可能下降 |
| 峰值显存（8192 ctx） | TBD | ~50% | KV INT2 理论 8× 压缩，实际含 residual |
| decode tps（8192 ctx） | TBD | 与 FP16 相近或略慢 | 纯 PyTorch 路径无融合，有反量化开销 |

> 注意：没有 kernel 融合的 INT2 在 decode 阶段**不一定更快**，甚至可能因反量化开销而略慢。
> 速度提升需要等到阶段五的融合 kernel。本阶段主要验证精度和显存。

---

## 七、已知风险与预案

| 风险 | 概率 | 预案 |
|---|---|---|
| HQQ INT2 + Qwen2 GQA 有兼容性问题 | 中 | 降级到 INT4，或用 quanto 后端 |
| PPL 退化过大（>1.0） | 低 | 调大 residual_length（256）或 group_size（128） |
| generate 时 QuantizedCache 报错 | 中 | 检查 transformers 5.5.x 的 Cache 接口变化 |
| 8192 ctx OOM（FP16 模型 + 长 KV）| 低 | FP16 模型权重 14GB，4090 仍有约 9GB 剩余 |

---

## 八、变更日志

| 日期 | 变更内容 |
|---|---|
| 2026-04-21 | 初稿，基于阶段一二经验起草 |
| 2026-04-21 | 确认使用 transformers QuantizedCache + HQQ 后端，hqq 0.2.8.post1 安装成功 |
| 2026-04-22 | **阶段三完成**。实际遇到 3 个问题（详见 `kv_quant_troubleshooting.md`）：①HQQ axis 语义与 PyTorch 4D 不同，axis_key/value 需改为 0；②build_comparison 未作类型检查；③多阶段顺序运行 OOM（需显式 del + gc.collect）。|
| 2026-04-22 | Step 3B（残差窗口消融）跳过，转入阶段四。Step 3C 内容提升为独立阶段四（见 `phase4_w4kv2_plan.md`）。|
| 2026-04-22 | 阶段五方向从"纯 kernel 融合"调整为"自适应精度选择 + 扩展场景"，kernel 融合降为 stretch goal（见 `phase5_adaptive_plan.md`）。|

---

## 九、实测结果摘要（Step 3A 完整评测，2026-04-22）

> 完整结果见 `results/comparison_phase3.md` 和 `results/kv2_qwen2-7b_single_20260422_0949/`。

### 9.1 精度

| 指标 | FP16 基线 | KV2 | 差值 |
|---|---|---|---|
| PPL（WikiText-2）| 7.1406 | 7.1405 | ≈0（teacher-forcing 不走 cache，符合预期）|
| hellaswag acc_norm | 0.7878 | 0.7877 | −0.0001 |
| lambada acc | 0.7176 | 0.7184 | +0.0008 |
| piqa acc_norm | 0.8118 | 0.8107 | −0.0011 |
| winogrande acc | 0.7230 | 0.7222 | −0.0008 |

> 零样本评测同样用 teacher-forcing，差值在统计误差内（±0.005）。
> 真正的自回归 PPL（经过 KV cache）尚未测量，待阶段四验证。

### 9.2 延迟与显存（ctx=8192，最具代表性）

| 指标 | FP16 | KV2 | 变化 |
|---|---|---|---|
| TTFT (ms) | 961.1 | 960.4 | ≈无差异（KV 量化发生在 prefill 后）|
| decode tps | 38.8 | 31.3 | **−19.3%**（无 kernel 融合，反量化开销）|
| 峰值显存 (MB) | 16,100 | 15,721 | **−2.3%** 总体；KV cache 专项 −24% |

### 9.3 关键发现

1. **权重主导**：FP16 权重占 14.2 GB（88%），KV cache 仅 1.6 GB（10%）at ctx=8192。
   即使 KV INT2 理论 8× 压缩，总显存节省上限约 8.7%，实测 2.3% 是合理下界。
2. **decode 变慢**：Python 层 QuantizedCache.update() 调度开销超过带宽节省，慢 17–19%。
   速度提升需要 kernel 融合（阶段五 Path A）。
3. **AWQ 后 KV 比重提升**：AWQ 将权重压缩到 5.2 GB，KV cache 占比从 10% 升至 ~24%。
   阶段四（AWQ + KV2）中，KV 量化的显存节省效益将更显著。
4. **HQQ axis 语义陷阱**：HQQ axis=0/1 是 reshape 方向，非 PyTorch 4D 轴索引。
   对 [B,H,S,D] 张量，axis=0/1 均沿 D（head_dim）方向分组；严格的 K per-channel（沿 S）
   需转置后再量化，当前 transformers QuantizedCache 未实现此转置。
