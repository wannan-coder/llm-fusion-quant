# `experiments/step6a13_residual_groupsize_ablation.py` 模块说明

## 作用

PLAN_v2 Exp-E（residual window）+ Exp-F（group size）合并消融。补论文消融章节空白。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--models` | `qwen2-7b,llama-2-7b,llama-3-8b` | 模型列表 |
| `--residual_values` | `0,64,128,256` | r 扫描值 |
| `--groupsize_values` | `32,64,128` | g 扫描值 |
| `--prefix_len` | 1024 | 自回归 PPL prefill 长度 |
| `--eval_len` | 128 | 评分长度 |
| `--n_samples` | 15 | wikitext-2 chunk 数 |
| `--out_dir` | （None 时自动按时间戳）| 覆盖输出目录 |

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 输出

`results/phase6a13_residual_groupsize_<YYYYMMDD_HHMM>/`：

```
phase6a13_residual_groupsize_<ts>/
├── comparison.md           主结果对比 + 解读
├── all_results.json        全部 raw 数据
├── residual/<model_key>/r<N>.json  per-(model, r) PPL
├── groupsize/<model_key>/g<N>.json per-(model, g) PPL
└── RESULTS_README.md
```

## 配置

固定 Adaptive 2.5-bit 配置（每模型用各自 precision_map_2p5bit.json）。
两个消融独立扫描，不交叉：
- Residual scan：固定 group_size=64，r ∈ {0, 64, 128, 256}
- Group size scan：固定 residual_length=128，g ∈ {32, 64, 128}

## 协议

自回归 PPL with KV cache（与 6A.8b / 6A.13 一致）：每 chunk prefill prefix_len token，
逐 token forward eval_len 步，每步 attention 用量化 cache，最后 PPL = exp(mean NLL)。

## 时间预算

- Residual：4 r × 3 模型 × ~1.5 min = 18 min
- Groupsize：3 g × 3 模型 × ~1.5 min = 14 min
- 总：~30 分钟

## 与其他模块依赖

- `eval/autoregressive_ppl.py` —— 同 6A.8b PPL 协议
- `quantization/kivi/fused_attention_v2.py` —— `AdaptiveKIVIStyleQuantizedKVCache`
  支持 `residual_length` 与 `group_size` 参数

## 论文价值

- 让消融章节有内容（当前只有位宽消融一项，偏单薄）
- 验证 KIVI 默认 r=128 / g=64 在 Adaptive 框架下仍最优 —— 加强 method 鲁棒性
- 如果发现某个参数不敏感（PPL 差 < 0.5%），论文可写"我们的方法对 r/g 设置鲁棒"
