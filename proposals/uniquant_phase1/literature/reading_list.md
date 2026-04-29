# UniQuant Phase 1 文献阅读清单

> 6 篇核心论文，目标 W1-W2 完成全部阅读笔记。
> 每篇按统一模板写：核心方法 / 与 UniQuant 差异 / 可借鉴细节 / 复现入口。

---

## 阅读模板

```markdown
## 论文：[标题] [作者] [会议年份]

### 核心方法（一段，~150 字）
（关键公式 + 算法步骤）

### 与 UniQuant 的差异
- 它做了什么：
- 它没做什么：
- UniQuant 比它多了什么：

### 可借鉴的实现细节
- 校准多少样本：
- 量化算法（RTN / GPTQ / AWQ-style）：
- 关键超参（group_size / clip / scaling）：

### 复现入口
- 官方仓库：
- 我们要 baseline 的版本（commit / release）：
- 关键命令：
```

---

## 1. AWQ — Activation-aware Weight Quantization

📄 [Lin et al., MLSys 2024](https://arxiv.org/abs/2306.00978)

### 核心方法
（待写）

### 与 UniQuant 的差异
- 它做了什么：W4 weight-only PTQ，按 activation magnitude 选关键 weight channel 保护
- 它没做什么：不做 A、不做 KV、不做 per-layer 自适应位宽
- UniQuant 比它多了什么：扩展到 W/A/KV 三模态联合 + per-layer adaptive

### 复现入口
- 官方仓库：https://github.com/mit-han-lab/llm-awq
- pypi：`pip install autoawq==0.2.5`

---

## 2. SmoothQuant — Migrate Outlier from Activation to Weight

📄 [Xiao et al., ICML 2023](https://arxiv.org/abs/2211.10438)

### 核心方法
（待写）

### 与 UniQuant 的差异
- 它做了什么：W8A8 PTQ，把 A outlier 通过 scaling migrate 到 W
- 它没做什么：只做 W8A8（位宽固定）、不做 KV
- UniQuant 比它多了什么：自适应位宽 + 三模态联合

### 复现入口
- 官方仓库：https://github.com/mit-han-lab/smoothquant
- 集成工具：`llmcompressor`

---

## 3. QuaRot — Hadamard Rotation for Outlier-Free Quantization

📄 [Ashkboos et al., NeurIPS 2024](https://arxiv.org/abs/2404.00456)

### 核心方法
（待写，重点：online vs offline rotation 的选择）

### 与 UniQuant 的差异
- 它做了什么：用 Hadamard rotation 让激活和权重的 outlier 平滑化，从而支持 W4A4
- 它没做什么：固定 W4A4，不做位宽自适应
- UniQuant 比它多了什么：UniQuant 不依赖 rotation，是更轻量的方案；位宽自适应

### 复现入口
- 官方仓库：https://github.com/spcl/QuaRot
- 已知坑：hidden_size 不是 2 的幂时需要 random Hadamard

---

## 4. KIVI — KV Cache 2-bit Quantization

📄 [Liu et al., ICML 2024](https://arxiv.org/abs/2402.02750)

### 核心方法
K per-channel + V per-token + INT2 + residual r=128。

### 与 UniQuant 的差异
- 它做了什么：sub-3-bit KV 量化的可行性（uniform INT2）
- 它没做什么：所有层均匀；没扩到 W/A
- UniQuant 比它多了什么：per-layer 自适应（这是主项目 adaptive-kv-quant 已做的），UniQuant 进一步扩到 W/A 联合

### 复现入口
- 官方仓库：https://github.com/jy-yuan/KIVI
- **主项目已有等价实现**：[`quantization/kivi/fused_attention_v2.py`](../../../quantization/kivi/fused_attention_v2.py)

---

## 5. SqueezeLLM — Sensitivity-Based Mixed Precision (Weight Only)

📄 [Kim et al., ICML 2024](https://arxiv.org/abs/2306.07629)

### 核心方法
（待写，重点：Fisher information 度量 + dense+sparse 分解）

### 与 UniQuant 的差异
- 它做了什么：sensitivity-based mixed precision（Fisher 度量），dense+sparse 分解
- 它没做什么：仅 weight；不做 A、不做 KV
- UniQuant 比它多了什么：**思路最相近**，但 UniQuant 把 sensitivity-based 扩到 KV cache 域，且用 simpler MSE ratio 替代 Fisher（KV 是 activation-driven，不能用 weight 的 Hessian-based 度量）

### 复现入口
- 官方仓库：https://github.com/SqueezeAILab/SqueezeLLM
- **不需要复现**作为 baseline，但要在论文 §Related Work 重点引用

---

## 6. QServe — W4A8KV4 System Co-design

📄 [Lin et al., MLSys 2025](https://arxiv.org/abs/2405.04532)

### 核心方法
（待写，重点：进步 INT4 weight + INT8 activation + INT4 KV 的工业级方案）

### 与 UniQuant 的差异
- 它做了什么：W4A8KV4 system co-design，per-channel scale，固定位宽组合
- 它没做什么：固定位宽，不做自适应；不考虑总预算下的最优分配
- UniQuant 比它多了什么：per-layer × per-component 自适应；给定预算输出最优配置

### 复现入口
- 官方仓库：https://github.com/mit-han-lab/qserve
- 已知坑：QServe kernel 是 system-level，不一定能在 4090 上快速跑通；先做 algorithmic baseline（用 SmoothQuant W8A8 + KIVI INT4 近似 QServe）

---

## 阅读优先级建议（按对 UniQuant 的关键性排序）

| 优先级 | 论文 | 关键性 |
|---|---|---|
| 1（最高）| KIVI | 主项目基础，复习 |
| 2 | AWQ | UniQuant 的 W 量化 backend |
| 3 | SqueezeLLM | sensitivity-based 思路对照 |
| 4 | SmoothQuant | UniQuant 的 A 量化 backend（W8A8 path） |
| 5 | QuaRot | UniQuant 的 A 量化 backend（W4A4 path） |
| 6 | QServe | 最强综合 baseline，写 Related Work 必引 |

---

## 阅读完成自查

| 论文 | 笔记完成 | 备注 |
|---|---|---|
| AWQ | [ ] | |
| SmoothQuant | [ ] | |
| QuaRot | [ ] | |
| KIVI | [ ] | （主项目已熟悉，仅做笔记）|
| SqueezeLLM | [ ] | |
| QServe | [ ] | |

完成后在 [`PHASE1_MILESTONES.md`](../PHASE1_MILESTONES.md) §M1.1 标记 ✅。
