# 基于 HuggingFace 后端的 W4A16 + 自适应 KV 量化融合优化实验计划文档

> 版本：v1.0
> 日期：2026-04-24
> 适用对象：硕士论文中期推进 / 实验执行 / 组会汇报
> 当前基础：已完成 AWQ W4A16、KV2 / Adaptive 2.5-bit、自定义 Triton fused KV kernel 初版，并观察到相对 HF 朴素 KV 路径的吞吐提升趋势。:contentReference[oaicite:0]{index=0} :contentReference[oaicite:1]{index=1}

---

# 1. 研究主题

**面向长上下文推理的 W4A16 + 自适应 KV 低比特量化融合优化研究（HuggingFace 后端）**

---

# 2. 研究背景与问题定义

当前大语言模型后训练量化工作中，权重量化已经能够显著降低显存占用并提升推理效率。例如，现有实验已经表明，在 Qwen2-7B 上，AWQ W4A16 在 vLLM Marlin 路径下相对 FP16 可获得显著吞吐与显存收益；但在 HuggingFace 路径中，若采用朴素 on-the-fly dequant，性能会明显下降。:contentReference[oaicite:2]{index=2}

与此同时，在长上下文生成场景中，**KV cache 会逐渐成为 decode 阶段的关键瓶颈**。已有初步实验表明：

- KV2 单独使用时，显存节省有限，且吞吐存在下降；
- 均匀 KV2 在生成质量上存在明显退化；
- 自适应 2.5-bit KV 策略优于均匀 INT2；
- 在 HF 后端中，使用 Triton fused KV kernel 相对 HQQ Python pack/unpack 路径已经出现 **10%–20% 的吞吐提升**，且上下文越长收益越明显。:contentReference[oaicite:3]{index=3}

因此，本课题聚焦于如下核心问题：

> **在 HuggingFace 推理后端中，如何通过 W4A16 权重量化 + 自适应 KV 低比特量化 + 融合 KV kernel，获得可量化的 decode 延迟下降、吞吐提升以及显存效率提升？**

---

# 3. 研究目标

本课题不以“比 vLLM 更快”为当前目标，而是聚焦于：

## 3.1 主目标

在 **HuggingFace 后端** 下，证明融合式 KV 量化路径相对朴素 KV 量化路径，可以在长上下文场景中实现：

- **decode throughput 提升**
- **decode latency 降低**
- **peak VRAM 降低或持平**
- **固定显存预算下支持更长上下文或更大 batch**

## 3.2 次目标

在获得系统收益的同时，使质量损失控制在可接受范围内。

---

# 4. 论文主张

本研究的核心主张为：

1. **朴素 KV cache 低比特量化在 HF 后端中存在显著 pack/unpack 与 dequant 开销，导致理论上的带宽/存储收益不能充分转化为吞吐收益。**
2. **通过将 KV pack/unpack / dequant 融合进 Triton kernel，可降低 decode 阶段的额外开销，从而获得更好的系统指标。**
3. **自适应 KV 低比特策略可在接近系统开销的条件下提供更优的系统-质量折中。**

---

# 5. 当前已有基础

当前工作已经具备以下基础条件：

## 5.1 已完成内容

- FP16 / AWQ W4A16 基线测量；
- KV2 与 W4+KV2 朴素叠加；
- Adaptive 2.5-bit KV 精度映射；
- 生成质量的 oracle PPL 评估；
- Triton fused KV kernel 初版；
- 已观察到 fused kernel 相对 HQQ Python 路径在 HF 后端上 **10%–20%** 的吞吐收益。:contentReference[oaicite:4]{index=4}

## 5.2 当前关键问题

- 绝对吞吐仍然较低；
- 当前 fused kernel 仅在 HF 路径下生效；
- 尚未完成 attention tile 级别的进一步融合；
- 尚未形成完整的同后端公平对比；
- 尚未补齐 LongBench 等长上下文下游任务。:contentReference[oaicite:5]{index=5}

---

# 6. 技术路线总览

本课题采用“固定 AWQ 权重主干 + 比较不同 KV 路径”的方式推进，避免问题过散。

## 6.1 总体思路

- 固定权重量化：AWQ W4A16
- 固定推理后端：HuggingFace
- 重点比较：
  - FP16 KV
  - HQQ QuantizedCache KV2
  - HQQ Adaptive 2.5-bit
  - Fused INT2
  - Fused Adaptive 2.5-bit

## 6.2 总体流程图

    A[固定 AWQ W4A16 模型`<br/>`HF 后端] --> B[选择 KV 路径]
    B --> B1[FP16 KV]
    B --> B2[HQQ QuantizedCache KV2]
    B --> B3[HQQ Adaptive 2.5-bit]
    B --> B4[Fused INT2]
    B --> B5[Fused Adaptive 2.5-bit]

    B1 --> C[统一 benchmark 脚本]
    B2 --> C
    B3 --> C
    B4 --> C
    B5 --> C

    C --> D[扫描 context length]
    C --> E[扫描 batch size]
    C --> F[扫描 residual window]
    C --> G[扫描 group size]

    D --> H[记录 TTFT]
    D --> I[记录 decode latency]
    D --> J[记录 decode throughput]
    D --> K[记录 peak VRAM]

    E --> H
    E --> I
    E --> J
    E --> K

    F --> L[质量-系统折中分析]
    G --> L

    H --> M[主结果图表]
    I --> M
    J --> M
    K --> M
    L --> M

    M --> N[形成论文结论]

7. 实验设计
   7.1 固定条件
   模型
   Qwen2-7B
   权重量化
   AWQ W4A16
   推理后端
   HuggingFace Transformers
   输出长度
   默认固定生成长度：256 tokens
   补充实验可设为 128 / 512 tokens
   硬件
   单卡 RTX 4090
   7.2 对比组
   主对比组
   AWQ + FP16 KV
   AWQ + HQQ QuantizedCache KV2
   AWQ + HQQ Adaptive 2.5-bit
   AWQ + Fused INT2
   AWQ + Fused Adaptive 2.5-bit
   扩展对比组（可选）
   AWQ + Fused KV4
   AWQ + Fused Adaptive + Residual Window
8. 指标定义
   8.1 主系统指标
   1）Decode Throughput
   单位：tokens/s
   定义：decode 阶段平均每秒生成 token 数
   作用：作为论文主指标
   2）Decode Latency
   单位：ms/token
   定义：每个 decode step 的平均时间
   建议报告：
   avg ms/token
   p50 ms/token
   p95 ms/token
   3）TTFT（Time To First Token）
   单位：ms
   定义：从输入请求到生成第一个 token 的时间
   作用：用于证明融合 KV 路径不会显著恶化首 token 延迟
   4）Peak VRAM
   单位：GB
   定义：推理过程中显存峰值
   作用：体现低比特缓存与权重量化带来的内存收益
   5）Max Feasible Context / Batch
   定义：
   在固定 batch 下可运行的最大 context length
   在固定 context 下可运行的最大 batch size
   作用：体现 OOM 边界扩展
   8.2 质量指标
   必选
   LongBench 或其他长上下文任务
   一个通用语言建模指标（如 PPL）
   可选
   oracle PPL
   长文档问答准确率
   检索式 Needle 测试

注意：质量指标只作为辅助，不再作为论文主打指标。

9. 实验阶段安排
   Phase A：主 benchmark 实验
   目标

验证 fused KV 路径是否在 HF 后端中带来明确的系统收益。

实验设置
扫描维度 1：context length
512
1024
2048
4096
8192
16384（若可运行）
扫描维度 2：batch size
1
2
4
8
测试对象
AWQ + FP16 KV
AWQ + HQQ KV2
AWQ + HQQ Adaptive 2.5-bit
AWQ + Fused INT2
AWQ + Fused Adaptive 2.5-bit
输出结果
TTFT
avg decode ms/token
p50 / p95 decode ms/token
decode tokens/s
peak VRAM
预期结论
短上下文时收益有限
长上下文时 fused KV 路径优势更明显
fused Adaptive 在长上下文场景中提供更优系统-质量折中
Phase B：OOM 边界与容量实验
目标

验证在固定显存预算下，融合路径是否支持更长 context 或更大 batch。

实验设置
方式 1

固定 batch，逐步增加 context，直到 OOM

方式 2

固定 context，逐步增加 batch，直到 OOM

输出结果
最大可运行 context
最大可运行 batch
OOM 边界热图
预期结论
fused KV 路径在长上下文下的可运行范围更大
Adaptive / INT2 策略在内存受限场景中更具优势
Phase C：kernel 级 profiling 实验
目标

解释“为什么 fused KV 更快”。

分解计时项

对每个 decode step 记录：

t_pack
t_unpack
t_dequant
t_attention
t_other
对比对象
HQQ QuantizedCache KV2
HQQ Adaptive 2.5-bit
Fused INT2
Fused Adaptive 2.5-bit
输出结果
各阶段耗时占比图
不同 context 下的耗时趋势图
预期结论
朴素路径中 unpack / dequant 占比较高
fused 路径显著压缩了这部分耗时
吞吐提升来源于额外开销减少
Phase D：Residual Window 消融实验
目标

寻找系统收益与质量折中的最佳 residual window。

参数设置
residual window = 0
residual window = 64
residual window = 128
residual window = 256
输出结果
decode tokens/s
avg ms/token
peak VRAM
长上下文任务质量
预期结论
极小窗口可能损失质量
极大窗口可能削弱显存/吞吐收益
中等窗口可能达到最佳折中点
Phase E：Group Size 消融实验
目标

研究 group size 对系统性能和质量的影响。

参数设置
group size = 64
group size = 128
输出结果
decode latency
throughput
peak VRAM
kernel time breakdown
质量指标
预期结论
较小 group size 可能提升质量，但增加运行开销
较大 group size 可能更有利于系统实现
需要寻找适合当前 kernel 设计的最优点
10. 具体执行顺序
第一步：统一 benchmark 脚本

目标：

所有对比组使用同一套测量逻辑
统一 prompt 模板
统一随机种子
统一 warmup 轮数
统一生成长度
第二步：先跑主趋势

优先运行以下配置：

context
512
2048
8192
batch
1
4
对比组
AWQ + HQQ KV2
AWQ + Fused INT2
AWQ + Fused Adaptive 2.5-bit

目标：
先快速确认主趋势是否稳定存在。

第三步：补全完整矩阵

再扩展到：

全 context 扫描
全 batch 扫描
FP16 KV
HQQ Adaptive
第四步：补机制分析

包括：

profiling
residual window
group size
OOM 边界
第五步：补下游质量任务

用于支撑“系统收益是在可接受质量下降范围内获得的”。

11. 结果展示建议
    图 1：Decode Throughput vs Context Length
    横轴：context length
    纵轴：tokens/s
    曲线：
    HQQ KV2
    Fused INT2
    Fused Adaptive
    图 2：Decode Latency vs Context Length
    横轴：context length
    纵轴：avg ms/token
    图 3：Peak VRAM vs Context Length
    横轴：context length
    纵轴：peak VRAM
    图 4：OOM 边界热图
    横轴：context
    纵轴：batch
    颜色：是否可运行 / 最大吞吐
    图 5：Kernel Time Breakdown
    组件：
    pack
    unpack
    dequant
    attention
    other
    图 6：Residual Window 消融图
    横轴：window size
    左纵轴：tokens/s
    右纵轴：质量分数
12. 成功标准

本课题在 HF 后端下的阶段性成功标准定义如下：

必须达到
相对 HQQ QuantizedCache 路径，decode throughput 提升 ≥ 15%
相对 HQQ QuantizedCache 路径，decode latency 降低 ≥ 10%
peak VRAM 不显著增加
长上下文下 OOM 边界有明确扩展
最好达到
在 context ≥ 4096 或 8192 时，收益明显高于短上下文
Fused Adaptive 在质量-系统折中上优于固定 INT2
13. 风险与应对
风险 1：吞吐提升不稳定
可能原因
benchmark 噪声大
warmup 不充分
Python 框架抖动
应对
固定随机种子
每组重复至少 3 次
报告均值与标准差
分离 warmup 与正式计时
风险 2：融合路径虽然省显存，但吞吐提升有限
可能原因
仍存在显著反量化开销
attention 部分尚未进一步融合
应对
用 profiling 明确瓶颈位置
后续推进 attention tile 级融合
在论文中诚实界定当前收益边界
风险 3：Adaptive 质量收益明显，但系统收益不明显
应对
将 Adaptive 的定位改为“系统-质量折中更优”
在固定质量约束下比较 tokens/s
在固定系统预算下比较质量
风险 4：HF 路径绝对吞吐仍低于专用后端
应对
论文明确限定研究对象为 HF 后端
强调目标是“在通用 HF 推理栈中实现可量化系统优化”
将 vLLM 作为未来工作，而非当前实验主战场
14. 未来工作

本研究当前只在 HuggingFace 后端中验证融合 KV 低比特路径。未来可进一步扩展至：

将 fused KV kernel 接入 vLLM 或其他高性能 serving 后端；
将 KV dequant 与 attention matmul 进一步融合到 tile 级 kernel；
扩展到第二个模型，分析不同模型上收益斜率是否一致；
在 Jetson Orin / Apple Silicon 等端侧设备上验证边缘部署场景。
15. 论文可用摘要式表述

本文针对 HuggingFace 推理后端中 KV cache 低比特量化存在的额外 pack/unpack 与反量化开销问题，研究了一种基于 AWQ W4A16 权重量化与自适应 KV 低比特量化的融合执行方法。该方法通过 Triton fused KV kernel 减少 decode 阶段的额外数据处理开销，并在长上下文场景下实现可量化的吞吐提升、延迟下降和显存效率改善。实验将围绕不同 context length、batch size、residual window 与 group size 展开，重点验证融合 KV 路径相对 HuggingFace 朴素 QuantizedCache 路径的系统收益。
