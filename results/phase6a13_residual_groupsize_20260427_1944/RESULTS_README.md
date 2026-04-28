# Phase 6A.13 Residual + Group size 消融结果说明

## 作用

PLAN_v2 Exp-E（residual window）+ Exp-F（group size）。验证 KIVI 默认超参
（r=128, g=64）在我们的 Adaptive 框架下是否仍是最优，或需要重调。

## 文件清单

| 文件 / 目录 | 内容 |
|---|---|
| `comparison.md` | **主结果**：两个消融的 PPL 对比表 + 解读 |
| `all_results.json` | 全部 raw 数据 |
| `residual/<model>/r<N>.json` | per-(model, r) 详细 |
| `groupsize/<model>/g<N>.json` | per-(model, g) 详细 |

## 怎么读

1. `comparison.md` 主表"最优 r" / "最优 g" 列：
   - 如果 3 模型最优都是 r=128, g=64 → 论文写"沿用 KIVI 默认"
   - 如果有偏离 → 论文要解释（敏感度分布差异等）

2. 边际收益：相邻档位 PPL 差距 < 0.5%（噪声水平）→ 该参数不敏感
