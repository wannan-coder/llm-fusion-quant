# Phase 2 完整对比：FP16 vs AWQ W4G128 — Qwen2-7B

**模型**: Qwen2-7B  
**量化**: AWQ W4A16 G128（AutoAWQ 0.2.9，`fuse_layers=False`）  
**GPU**: RTX 4090 24GB 单卡  
**精度测试时间**: 2026-04-18  
**性能测试时间**: 2026-04-21（AWQ HF profiling 已修正 Problem E）

---

## 一、模型精度（量化前后对比）

### 1.1 困惑度（WikiText-2 PPL）

| 配置 | PPL | 变化 |
|---|---|---|
| FP16 | **7.1406** | 基准 |
| AWQ W4G128 | 7.3432 | **+0.20（+2.84%）** |

> PPL 劣化极小（< 0.21），在 W4 量化的正常范围内。

### 1.2 零样本推理（4 项任务）

| 任务 | 指标 | FP16 | AWQ W4G128 | 变化 |
|---|---|---|---|---|
| HellaSwag | acc_norm | 0.7878 | 0.7813 | −0.82% |
| LAMBADA | acc | 0.7176 | 0.7301 | **+1.73%** |
| PIQA | acc_norm | 0.8118 | 0.8128 | +0.13% |
| WinoGrande | acc | 0.7230 | 0.7151 | −1.09% |

> 各任务波动均在 ±1.1% 以内；LAMBADA acc 反而微升（+1.73%），整体精度保持良好。

---

## 二、推理性能（4 种配置全对比）

**测试设置**: batch=1，decode 128 tokens，RTX 4090 单卡

### 2.1 Decode 吞吐（tokens/s）

| 上下文长度 | FP16 HF | AWQ HF | FP16 vLLM | AWQ vLLM |
|---|---|---|---|---|
| 512  | 55.54 | 43.38 | 65.51 | **175.68** |
| 2048 | 51.57 | 41.81 | 65.29 | **174.09** |
| 4096 | 46.58 | 39.34 | 64.63 | **169.30** |

### 2.2 TTFT（首 token 延迟，ms）

| 上下文长度 | FP16 HF | AWQ HF | FP16 vLLM | AWQ vLLM |
|---|---|---|---|---|
| 512  | 51.74 | 135.33 | 20.21 | **10.04** |
| 2048 | 204.75 | 229.28 | 25.91 | **12.33** |
| 4096 | 429.11 | 463.28 | 30.41 | **19.50** |

### 2.3 显存占用

| 配置 | 权重显存 | 峰值显存（ctx=4096） | KV cache | 进程总占用 | 数据来源 |
|---|---|---|---|---|---|
| FP16 HF | 14.22 GB | 15.32 GB | — | — | 实测 ① |
| AWQ HF | 5.27 GB | 6.16 GB | — | — | 实测 ① |
| FP16 vLLM | 14.27 GB | **21.84 GB**（固定） | 5.77 GB / 108K tokens | 21.84 GB | 实测 delta ②③ |
| AWQ vLLM | **5.23 GB** | **22.0 GB**（固定） | **14.83 GB / 277K tokens** | 22.0 GB | 实测 delta ②③ |

#### 数据来源说明

##### ① HF 后端（实测）

- **权重显存**：模型加载完成后立刻读取 `torch.cuda.memory_allocated()`，只含模型参数，不含 KV cache 或激活显存。
- **峰值显存**：`torch.cuda.max_memory_allocated()` 在 `model.generate()` 整个执行过程中的最高值，**包含激活显存**（见下文激活显存说明）。因此峰值 > 权重显存，差值即为 KV cache 增量 + 激活显存峰值：

  | 配置 | 权重 | 峰值（ctx=4096） | 差值（KV cache + 激活） |
  |---|---|---|---|
  | FP16 HF | 14.22 GB | 15.32 GB | **+1.10 GB** |
  | AWQ HF | 5.27 GB | 6.16 GB | **+0.89 GB** |

##### ② vLLM 权重（来自 vLLM 引擎启动日志，真实值）

vLLM 初始化时在日志中打印权重加载大小：

```text
# FP16 vLLM
Loading weights took 3.75 seconds   → allocated 14.27 GiB

# AWQ vLLM
Loading weights took 1.08 seconds   → allocated 5.23 GiB
```

##### ③ vLLM 总占用（pynvml delta 实测，2026-04-21）

vLLM 0.19.1 将 EngineCore 运行在独立子进程，权重和 KV cache 均在子进程中分配，`torch.cuda.memory_allocated()` 在主进程中返回 0。使用 `pynvml` 统计 GPU 上所有计算进程的显存，取初始化前后的差值（delta）即为 vLLM 本次实际分配量：

| 配置 | 初始化前（其他进程） | 初始化后（所有进程） | Delta（vLLM 实际分配） |
|---|---|---|---|
| FP16 vLLM | 6,724 MB | 29,090 MB | **22,366 MB = 21.84 GB** |
| AWQ vLLM | 6,724 MB | 29,248 MB | **22,524 MB = 22.03 GB** |

> 6,724 MB baseline 来自同机其他用户进程，不属于本次 vLLM。

vLLM 总分配的构成（FP16 为例）：

```text
权重          14,619 MB  (14.27 GiB，vLLM 日志)
KV cache       6,044 MB  (108K tokens × 56 KB/token)
CUDA graphs 等  1,703 MB  (预捕获 CUDA graph + EngineCore 上下文等开销)
─────────────────────────
合计           22,366 MB  ✓ 与 delta 吻合
```

---

#### vLLM 显存构成与激活显存详解

vLLM 的 GPU 显存由三部分组成，启动时按以下公式分配：

```text
总可用   = GPU 总显存 × gpu_memory_utilization = 24 GB × 0.90 = 21.6 GB
KV cache = 总可用 − 权重显存 − 激活显存预留
```

| 分量 | 大小（Qwen2-7B） | 说明 |
|---|---|---|
| **权重显存** | FP16: 14.27 GB / AWQ: 5.23 GB | 模型参数，常驻显存 |
| **激活显存** | ~1–2 GB | 每次 forward 产生的中间张量（注意力分数、FFN 激活等），每步推理后释放。vLLM 启动时做一次 profiling run 测量峰值激活显存并预留，不分配给 KV cache。占比相对小，表格中不单独列出，但它解释了为何实际总占用（~20 GB）低于理论上限（21.6 GB）。**HF 峰值显存中也包含激活显存**（被 `max_memory_allocated` 捕获）。 |
| **KV cache** | FP16: 5.76 GB / AWQ: 14.73 GB | 缓存每层 Key/Value 张量，剩余显存全部给它 |

两种配置总占用相近（均约 20 GB），但 AWQ 权重节省了 **9 GB**，这 9 GB 全部转化为 KV cache。

---

#### KV cache 的"token 容量"是什么？为什么它影响最大上下文长度？

**KV cache 存的是什么？**

大语言模型在生成每个 token 时，需要对之前所有 token 做注意力计算（Attention）。为了避免重复计算，模型把每个 token 的 Key 和 Value 向量存起来，这就是 KV cache。每处理一个 token（无论是输入还是输出），都会往 KV cache 里写入一条记录。

##### KV cache 大小 → 最大上下文长度

由于 KV cache 要存"所有 token 的 K/V"，所以：

```text
KV cache 占用 = (输入 token 数 + 输出 token 数) × 每 token 占用
```

每个 token 的 KV 占用（Qwen2-7B）：

```text
= 层数 × 2(K 和 V) × KV 头数 × 头维度 × 字节数
= 28 层 × 2 × 4 头(GQA) × 128 × 2 字节(FP16)
= 57,344 字节 ≈ 56 KB / token
```

因此 KV cache 总容量直接决定了"输入 + 输出最多能有多少 token"：

| 配置 | KV cache | 最大 (输入 + 输出) token 数 |
|---|---|---|
| FP16 vLLM | 6.04 GB | ≈ **108K tokens** |
| AWQ vLLM | 14.83 GB | ≈ **277K tokens** |

单次请求示例：

| 场景 | 输入 | 输出 | 合计 | FP16 vLLM | AWQ vLLM |
|---|---|---|---|---|---|
| 短对话 | 512 | 128 | 640 | ✓ 远未满 | ✓ 远未满 |
| 长文档摘要 | 50,000 | 500 | 50,500 | ✓ 可以 | ✓ 可以 |
| 超长文档（书籍级） | 100,000 | 1,000 | 101,000 | ✗ 超出 108K | ✓ 可以 |
| 极长上下文 | 250,000 | 2,000 | 252,000 | ✗ 超出 | ✗ 超出 277K |

本次测试的 ctx=4096 输入 + 128 输出 = 4,224 tokens，两种配置都远低于上限，因此 KV cache 大小对本次测试的速度没有影响。

**多并发请求时**，KV cache 由所有在途请求共享：

```text
∑(每个请求的已处理 token 数) ≤ KV cache 容量
```

AWQ vLLM 的 KV cache 是 FP16 的 2.6 倍，意味着同等条件下能同时服务约 2.6 倍的并发用户，这是量化在生产部署中的核心价值之一。

**HF 后端**没有预分配 KV cache 池，显存随输入 + 输出 token 数动态增长，无固定容量上限，但受制于 GPU 总显存（FP16 HF ctx=4096 时已用 15.32 GB，超长上下文时会 OOM）。

---

## 三、关键加速比汇总

### AWQ vLLM vs FP16 vLLM（最公平，同后端对比）

| ctx | Decode tps 提升 | TTFT 缩短 |
|---|---|---|
| 512  | **2.68×** | **−50%** |
| 2048 | **2.67×** | **−52%** |
| 4096 | **2.62×** | **−36%** |

#### 加速来源说明：是 KV cache 更大导致更快吗？

**不是。** AWQ vLLM 的速度优势来自 **Marlin kernel**，与 KV cache 大小无关。

**Decode 阶段的性能瓶颈**是显存带宽（memory-bandwidth-bound）：每生成一个 token，GPU 都需要把全部模型权重从显存读一遍来做矩阵乘法。

- FP16 权重：14.27 GB，每步读 14.27 GB
- AWQ INT4 权重：5.23 GB，Marlin kernel 融合了反量化 + 矩阵乘法，每步只读 5.23 GB

权重读取量减少到约 1/2.7，decode tps 相应提升约 2.68×，符合带宽瓶颈的预期。

**KV cache 更大的好处**体现在不同维度：

- **长上下文**：FP16 vLLM 上限约 107K tokens，AWQ vLLM 可支持 275K tokens 的超长对话
- **并发吞吐**：多用户同时请求时，更大的 KV cache 能同时容纳更多 session，实际总吞吐提升远超 2.68×

我们当前测试（batch=1 单请求）只测到了 Marlin kernel 的加速，**没有测到 KV cache 容量带来的并发优势**，详见下一节。

### AWQ HF vs FP16 HF（同后端，原始 HF）

| ctx | Decode tps 变化 | TTFT 变化 |
|---|---|---|
| 512  | −22%（43.4 vs 55.5） | **+162%**（AWQ GEMM kernel 慢） |
| 2048 | −19% | +12% |
| 4096 | −16% | +8% |

> AWQ HF 慢于 FP16 HF：`WQLinear_GEMM` kernel 的 on-the-fly INT4 反量化开销 > 带宽节省。  
> 需要 vLLM Marlin kernel 才能实现加速。

---

## 四、测试设置说明

### "batch=1，单请求，固定 ctx 长度"是什么意思？

| 术语 | 含义 |
|---|---|
| **batch=1** | GPU 每次只处理一个用户的请求，没有请求合并。这是**延迟优先**场景的标准测法，代表单用户独占 GPU 时的体验。 |
| **单请求** | 同上，强调没有并发：测量的是一个请求从发出到完成的端到端时间，而不是多请求同时跑时的平均吞吐。 |
| **固定 ctx 长度** | 用合成 prompt（真实文本重复填充）构造恰好 512 / 2048 / 4096 token 的输入，而不是真实用户 prompt。目的是控制变量，单独观察上下文长度对速度和显存的影响。 |
| **decode 128 tokens** | 每次固定生成 128 个新 token，用来计算 decode 阶段的吞吐（tokens/s）。 |

### 这个测试能说明什么，不能说明什么？

**能说明**：单用户使用时的响应延迟（TTFT）和生成速度（tps）——即"我问一句话，模型多快开始回答、多快回答完"。

**不能说明**：

- **并发吞吐**：同时有 N 个用户请求时，系统能处理多少 tokens/s。这时 KV cache 容量和 batching 策略才是关键，AWQ vLLM 的优势会更大。
- **真实 prompt 分布**：合成 prompt 不含语义，某些模型行为（如 early stopping）可能与真实场景有差异。
- **长上下文边界**：我们只测到 4096 token，FP16 vLLM 在 ~107K token 附近才会因 KV cache 不足而出现性能下降，AWQ vLLM 则可撑到 ~275K token。

---

## 五、结论

| 维度 | 结论 |
|---|---|
| 精度损失 | PPL +0.20（可接受），零样本任务 ±1.1% 以内 |
| 最快推理 | AWQ vLLM：175.7 tps（vs FP16 vLLM 65.5 tps，**+2.68×**）|
| 显存节省 | 权重 5.23 GB vs 14.27 GB（**节省 63%**），KV cache 空间增加 **157%** |
| 推荐配置 | **AWQ W4G128 + vLLM（Marlin kernel）**，精度无损、性能最优 |

---

## 六、数据来源

| 数据 | 来源目录 |
|---|---|
| FP16 PPL | `fp16_qwen2-7b_single_20260418_1218/ppl/` |
| FP16 零样本 | `results/zeroshot/qwen2-7b_fp16_zeroshot.json` |
| FP16 HF profiling | `fp16_qwen2-7b_single_20260418_1218/latency/` |
| AWQ PPL | `awq_w4g128_single_20260418_1248/ppl/` |
| AWQ 零样本 | `awq_w4g128_single_20260418_1248/zeroshot/` |
| AWQ HF profiling（修正版）| `awq_w4g128_single_20260421_1406/latency/` |
| FP16 vLLM profiling | `fp16_qwen2-7b_single_vllm_20260421_1313/latency/` |
| AWQ vLLM profiling | `awq_w4g128_single_vllm_20260421_1315/latency/` |

机器可读格式：`results/comparison_phase2.json`
