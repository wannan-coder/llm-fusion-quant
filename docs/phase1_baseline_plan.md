# 阶段一：FP16 基线 — 思路梳理文档

> 这份文档的目的是让你在动手之前先想清楚"我在测什么、为什么测、测出来拿来干什么"。
> 代码可以之后调整，但如果基线的指标选错了，后面所有对比都会失效。

---

## 一、为什么要先做基线？

你的论文核心主张是：
> "W4 + KV2 联合融合，比单独使用任何一种方案都更优"

这个主张需要用**数字**来支撑。但"更优"是相对于什么？答案就是 FP16 基线。

基线的作用有三层：

1. **绝对参照点**：所有量化方案的 PPL、准确率、内存、速度都要与它对比，才能算出"损失了多少精度、节省了多少资源"。
2. **可复现性锚点**：如果别人要验证你的结论，他也需要先在相同设置下跑出相同的 FP16 基线数字，才能信任后续对比是公平的。
3. **排查问题的基准**：后续如果量化后的数字看起来不对，第一步都是"和 FP16 基线比是否合理"。

---

## 二、测什么：三类指标

### 2.1 模型质量指标（回答"量化损失了多少精度"）

#### 指标 1：WikiText-2 Perplexity（PPL）

**是什么**：语言建模能力的标准数值指标。PPL 越低代表模型越"会说话"。

**为什么选这个**：
- AWQ、GPTQ、KIVI 论文全部用 WikiText-2 PPL 报告量化损失，选它才能和文献直接比较数字，不需要读者换算。
- PPL 对量化很敏感，FP16 和量化版之间 0.1 的差距就有意义，信噪比高。

**怎么测**：
- 数据：WikiText-2 **test** 集（训练集绝不能用，会低估 PPL）
- 分段方式：**非重叠 2048-token 分段**（stride = seq_len = 2048）
  - 为什么非重叠：滑窗（stride < seq_len）会让靠后的 token 有更多上下文，PPL 偏低，和大多数论文报告方式不一致
  - 2048 是 GPTQ/AWQ 论文的标准设定，Qwen2-7B 的上下文窗口远大于此，不存在截断问题
- 计算方式：每个 chunk 过一次 forward，取 `model.loss`（token 均值 NLL），最后 `exp(所有 chunk NLL 的加权平均)`
- 测一次就够（PPL 是确定性指标，不受随机性影响）

**预期结果（参考值）**：
Qwen2-7B FP16 在 WikiText-2 上大约在 **7–9** 之间（Qwen2 系列在英文语料上略逊于 Llama2-7B，后者约 5.5）。如果你跑出来偏差很大，说明 tokenizer 设置或分段方式有问题。

**后续用途**：
- 量化后 PPL 退化 ≤ 0.5 是 Need.md 的目标（参考 QuaRot 在 Llama2-70B 上的 ≤0.47）
- 所有消融实验也都用这个数字比较

---

#### 指标 2：零样本任务准确率（4 个任务）

**是什么**：在不给任何示例的情况下让模型做选择题，测的是"模型有多懂常识和语言"。

**为什么选这 4 个任务**：

| 任务 | 测什么 | 为什么选 |
|------|--------|---------|
| PIQA | 物理常识 | 语言模型基础能力，AWQ/KIVI 均有报告 |
| HellaSwag | 情境续写（4 选 1） | 最常用的 few-shot 基准，零样本版本也稳定 |
| LAMBADA | 长距离依赖（预测最后一词） | 对 KV Cache 质量很敏感，适合衡量 KV 量化的影响 |
| WinoGrande | 常识推理（代词消歧） | 模型规模效应明显，7B 模型差异清晰 |

这 4 个任务覆盖了"常识、语言、长程依赖、推理"四个维度，同时也是 KIVI 论文报告的任务集，便于对比。

**怎么测**：
- 工具：`lm_eval`（版本 0.4.x，已安装）
- 方式：`num_fewshot=0`，让模型直接预测（不给样例）
- batch_size：4（显存够的话可以调大加速）
- 评测方式：log-likelihood 对比（不是生成，是给定选项让模型打分，速度快很多）
- 测一次就够

**预期结果（参考值）**：

| 任务 | Qwen2-7B FP16 大约 |
|------|-----------------|
| PIQA | ~78-80% |
| HellaSwag | ~72-76% (acc_norm) |
| LAMBADA | ~68-72% |
| WinoGrande | ~68-70% |

如果偏差超过 5%，排查 lm_eval 的模型加载参数是否正确。

**后续用途**：
- 量化后的任务准确率下降说明量化伤害了"语言能力"而不只是 PPL
- LAMBADA 对 KV 量化最敏感，是重点关注指标

---

### 2.2 内存指标（回答"量化节省了多少显存"）

#### 指标 3：峰值显存（Peak GPU Memory）

**是什么**：推理过程中 GPU 显存占用的最大值，用 `torch.cuda.max_memory_allocated()` 采集。

**为什么测三档上下文**：

| 上下文长度 | 为什么重要 |
|-----------|----------|
| 512 token | Prefill 为主，KV Cache 很小，内存主要被权重占据 |
| 2048 token | 中等场景，权重和 KV Cache 各占一半 |
| 4096 token | KV Cache 开始主导，量化收益最显著的区间 |

Need.md 指出 KV 量化的收益在长上下文下才真正显现，必须用这张曲线来证明"随着 context 增长，KV2 的优势越来越大"。

**怎么测**：
1. `torch.cuda.reset_peak_memory_stats()` 清零
2. 跑一次 generate（完整 prefill + decode，这样 KV Cache 会被分配）
3. `torch.cuda.max_memory_allocated() / 1024**2` 读取 MB 数

**测多少次**：测一次就够，内存分配是确定性的。但 generate 之前要先做模型加载后的一次预热，确保 CUDA context 已初始化。

**后续用途**：
- 画"内存 vs 上下文长度"折线图（类似 KIVI 论文 Figure 4）
- W4 理论上节省约 2× 权重内存；KV2 在 4096+ context 下节省约 2.6× KV Cache 内存
- 联合方案期望在 4096 token 下峰值内存降到 FP16 基线的 ~1/4

---

### 2.3 速度指标（回答"量化带来了多少加速"）

#### 指标 4：TTFT（Time To First Token，首 Token 延迟）

**是什么**：从输入 prompt 到生成第一个 token 的时间，主要反映 **prefill 阶段**的速度。

**为什么测它**：
- Prefill 是计算密集型（矩阵乘法），W4 权重量化在这里的收益主要体现在**内存带宽**（从 HBM 读权重更快）
- 用户体验角度，TTFT 决定"响应延迟感知"

**怎么测**：
1. 准备好 input_ids（不生成，只做一次 forward）
2. `torch.cuda.synchronize()` → 计时开始 → `model(input_ids)` → `torch.cuda.synchronize()` → 计时结束
3. 重复 10 次，取均值（去掉最大最小值更稳健）
4. 预热 3 次后再开始计时

**注意**：TTFT 对 context_length 不太敏感（除非超长），主要受**模型大小和 GEMM 效率**影响。

---

#### 指标 5：Decode 吞吐（tokens/s）

**是什么**：持续解码阶段每秒能生成多少 token，反映 **decode 阶段**速度。

**为什么这个最重要**：
- Decode 是内存带宽密集型（每步只算一个 token，GEMM 退化为 GEMV，成为带宽瓶颈）
- W4A16 在 decode 阶段收益最大（权重从 INT4 读，带宽需求减半）
- KV2 在长上下文 decode 阶段收益也很大（历史 KV Cache 读取量化后更小）
- Need.md 目标：联合方案比 FP16 基线提升 2.5× 以上

**怎么测**：
1. `model.generate(input_ids, max_new_tokens=128)`
2. 总时间 / 128 = 秒/token，取倒数得 tokens/s
3. 重复 10 次取均值
4. 预热 3 次（generate 第一次会触发 KV Cache 内存分配）

---

### 2.4 Profiling 实现细节（输入、打点、预热）

这一小节回答"具体是怎么实现测量的"，理解这些细节有助于你后续修改测量代码或将方法迁移到新场景。

#### 输入 prompt 从哪来？

Profiling 使用的是**合成（synthetic）虚拟 prompt**，不是真实文本。

```python
# eval/profile_memory.py → _make_input()
pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
input_ids      = torch.full((1, length), pad_id, dtype=torch.long, device=device)
attention_mask = torch.ones((1, length),          dtype=torch.long, device=device)
```

即：一个全为 `pad_token_id` 的 1D 序列，长度等于当前档位的 `context_length`（512 / 2048 / 4096）。

**为什么用虚拟 prompt 而不用真实文本**：

- 目的只是测**硬件吞吐**，和具体 token 内容无关
- 保证不同 context_length 下的对比完全可控（唯一变量就是长度）
- 真实文本可能触发模型的 early stopping（EOS），导致生成不够 128 token，tokens/s 计算不准确
- 虚拟 prompt 用 pad_id 填充，模型会正常跑完 `max_new_tokens` 步

**attention_mask 也必须传**：全 1 的 attention_mask 告诉模型所有 token 都有效，避免 transformers 发出警告，同时保证 KV Cache 分配行为和真实推理一致。

#### 用什么库/函数计时？

```python
# 一对打点的完整写法
torch.cuda.synchronize()          # ① GPU 执行队列清空，确保此前所有 kernel 完成
t0 = time.perf_counter()          # ② CPU 高精度计时开始（纳秒级）
with torch.no_grad():
    output = model(input_ids, attention_mask=attention_mask)
torch.cuda.synchronize()          # ③ 等待 GPU 上刚启动的 kernel 全部完成
elapsed = time.perf_counter() - t0  # ④ CPU 计时结束
```

关键点：

| 函数 | 作用 | 不加会怎样 |
|------|------|-----------|
| `torch.cuda.synchronize()` | 等待 GPU 执行队列清空 | PyTorch 的 CUDA 操作是**异步的**，没有 synchronize 时 `perf_counter` 只测到"把任务提交给 GPU"的时间，不是 GPU 真正执行完的时间，时间会严重偏低（可能只有真实值的 1/10） |
| `time.perf_counter()` | CPU 高精度时钟 | `time.time()` 精度不够，`time.perf_counter()` 是毫秒级精度，适合测推理延迟 |
| `torch.no_grad()` | 关闭梯度计算 | 不关梯度会额外分配 activation 内存用于反向传播，既浪费显存又影响速度 |

#### 为什么需要预热（warmup）？

第一次调用 `model(input_ids)` 或 `model.generate()` 时，会触发以下一次性开销：

1. **CUDA kernel JIT 编译**：PyTorch/Triton 在第一次遇到某个 kernel 形状时，需要编译并缓存到磁盘（约几秒到几十秒）。第二次以后直接加载缓存，速度正常。
2. **KV Cache 内存分配**：第一次 generate 会按照 `max_new_tokens` 分配 KV Cache 显存，涉及 CUDA malloc，耗时不稳定。
3. **CUDA context 初始化**：第一次 GPU 调用需要初始化 CUDA runtime context。

预热 3 次保证上述一次性开销全部完成，之后的 10 次测量才代表稳定运行时性能。

```
实际时间分布示意：
run  1（warmup）: 350 ms  ← JIT编译 + KV分配
run  2（warmup）: 85 ms   ← 编译已缓存，仍有微小波动
run  3（warmup）: 82 ms   ← 稳定
---
run  4（计时 1）: 80 ms
run  5（计时 2）: 81 ms
...
run 13（计时 10）: 79 ms
```

#### 去头尾均值（trimmed mean）

10 次测量中，个别次可能因后台进程抢占、GPU 温度限速（thermal throttling）出现异常高值。代码使用去掉首尾各 10% 后取均值：

```python
def _trim_mean(values, trim=0.1):
    n = len(values)
    k = max(1, int(n * trim))
    trimmed = sorted(values)[k:-k]   # 去掉最小 k 个和最大 k 个
    return sum(trimmed) / len(trimmed)
```

10 次测量时 k=1，即去掉最小值和最大值，取中间 8 次的均值。

#### 峰值显存的统计时机

```python
torch.cuda.reset_peak_memory_stats()    # 清零峰值计数器
for _ in range(n_runs):
    model.generate(...)                 # 每次 generate 都会更新峰值
peak_bytes = sum(
    torch.cuda.max_memory_allocated(i)
    for i in range(torch.cuda.device_count())
)
```

注意：

- `reset_peak_memory_stats()` 在 warmup 之后、正式测量之前调用，否则 warmup 阶段的分配（包括 KV Cache 第一次分配）会被计入峰值
- 需要对**所有 GPU** 求和（多卡分布式时各卡只有部分权重）
- 峰值是确定性的（不受随机性影响），测一次的结果与多次一致

---

## 三、测量计划汇总

| # | 指标 | 数据/方法 | 次数 | 变量 | 输出 |
|---|------|---------|------|------|------|
| 1 | WikiText-2 PPL | test 集，2048 非重叠 | 1次 | — | 单个 float |
| 2 | PIQA 准确率 | lm_eval，0-shot | 1次 | — | acc_norm |
| 3 | HellaSwag 准确率 | lm_eval，0-shot | 1次 | — | acc_norm |
| 4 | LAMBADA 准确率 | lm_eval，0-shot | 1次 | — | acc |
| 5 | WinoGrande 准确率 | lm_eval，0-shot | 1次 | — | acc |
| 6 | 峰值显存 | generate，3档 ctx | 1次/档 | ctx∈{512,2048,4096} | MB × 3 |
| 7 | TTFT | forward，3档 ctx | 10次/档均值 | ctx∈{512,2048,4096} | ms × 3 |
| 8 | tokens/s | generate 128 tokens，3档 ctx | 10次/档均值 | ctx∈{512,2048,4096} | 吞吐 × 3 |

**总计数据点**：1（PPL）+ 4（zero-shot）+ 9（内存/延迟 × 3档）= **14 个数值**

这 14 个数值将填入论文 Table 1 的 "FP16 基线" 行。

---

## 四、测量顺序与注意事项

### 推荐顺序

```
1. 先跑 PPL（约 15-30 分钟）
   → 最能验证模型加载是否正确
   → 如果 PPL 明显偏高（>15），说明加载有问题，尽早发现

2. 再跑 Profiling（约 5-10 分钟）
   → 快速得到基础数字，看看显存占用是否合理

3. 最后跑 zero-shot（1-2 小时）
   → 最耗时，放最后，万一提前中断影响最小
```

### 关键注意事项

**① 数据集下载**：WikiText-2 和 lm_eval 任务需要联网从 HuggingFace 下载。如果网络受限，需要提前下载或配置镜像。

**② 显存需求**：Qwen2-7B FP16 约需 **14-16 GB 显存**（4096 context 时更多）。如果显存不够：
  - `device_map="auto"` 会自动溢出到 CPU，但速度会非常慢
  - 可以先只测 512 和 2048 context，跳过 4096

**③ 不要用 bfloat16 替代 float16**：两者 PPL 有轻微差异，整个实验要保持一致。Need.md 没有特别指定，但 Qwen2 官方推荐 float16。

**④ batch_size 对 tokens/s 影响很大**：基线测 batch_size=1（边缘推理场景对齐），如果你后面想测 batch_size=4 的场景，要在基线里也测一遍。

**⑤ 每次实验记录 GPU 型号和驱动版本**：不同硬件的数字不可互相比较，论文中要注明实验设备。

---

## 五、阶段一完成的标志

跑完后，你应该能回答以下问题：

- [ ] Qwen2-7B FP16 的 WikiText-2 PPL 是多少？（锚定精度基准）
- [ ] 四个零样本任务各是多少准确率？（锚定能力基准）
- [ ] 在 512 / 2048 / 4096 token 下，峰值显存分别是多少 MB？（验证 KV Cache 随 context 增长）
- [ ] 在 512 / 2048 / 4096 token 下，TTFT 和 tokens/s 各是多少？（锚定速度基准）

这些数字确认合理后，阶段一完成，可以进入阶段二（分别部署 W4A16 和 KV2）。

---

## 六、可能遇到的问题和应对

| 问题 | 原因 | 应对 |
|------|------|------|
| PPL 异常高（>20） | tokenizer 设置错误 / 数据集下载不完整 | 检查 `tokenizer.vocab_size`，重新下载数据集 |
| CUDA OOM | 4096 context 太长 | 先只测 512/2048，后续有需要再测 4096 |
| lm_eval 任务找不到 | 版本问题，0.4.x 的任务名和旧版不同 | `lambada` 要用 `lambada_openai` |
| tokens/s 波动大 | 后台进程干扰 / 温度限速 | 增大 n_runs，去掉最大最小值取中间均值 |
| 模型加载很慢 | 4 个 shard 共 14GB 需要从磁盘读取 | 正常现象，第一次约 1-2 分钟 |
