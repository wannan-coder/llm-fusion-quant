# `experiments/step6a15_kivi_equivalence.py` 模块说明

## 作用

Phase 6A.15：证明我们 v2 Triton 实现与 KIVI 官方 Python 实现在量化数学上等价。
**防御性实验**，回应审稿人"你的 Triton 真的实现 KIVI 了吗"的合理怀疑。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--seed` | 42 | 随机种子（保证可复现）|
| `--out_dir` | （None 时自动按时间戳）| 覆盖输出目录 |

**前置**：CUDA 可用；KIVI 仓库在 `/home/wangqizhu/research/KIVI/`（已 clone）。

## 输出

`results/phase6a15_kivi_equivalence_<YYYYMMDD_HHMM>/`：

```
phase6a15_kivi_equivalence_<ts>/
├── comparison.md            主对比表 + 等价性判定
├── equivalence_results.json 全部 raw 数据
└── RESULTS_OVERVIEW.md      综合解读（运行后另写）
```

## 测试设计

### 3 种合成 K/V 分布

| 分布 | 描述 |
|---|---|
| `standard_normal` | 标准正态，无 outlier |
| `with_outlier` | 3 个 channel 是其他 50× 大（模拟 Qwen2 K layer0）|
| `biased` | 偏分布（非零均值，模拟 LayerNorm 后激活）|

### 3 种 (group_size, num_bits) 配置

| 配置 | g | nbits | 用途 |
|---|---|---|---|
| `kivi_default` | 32 | 2 | KIVI 论文默认 |
| `ours_default` | 64 | 2 | 我们论文主配置 |
| `int4` | 64 | 4 | 高位宽对照 |

### 张量形状

`[1, 8, 2048, 128]` — 典型 KV cache shape（batch=1, GQA heads=8, seq=2048, head_dim=128）。

## 测试方法

1. 生成合成 K, V tensors
2. **KIVI 路径**：调用 `KIVI/models/utils_quant.py` 的：
   - `quantize_by_channel_and_pack(K, group_size, num_bits, simulate=True)` → K 量化
   - `quantize_and_pack(V, group_size, num_bits, simulate=True)` 风格 → V 量化
   - simulate=True 模式用纯 Python 算量化，绕开 CUDA pack/unpack
3. **我们 v2 Triton 路径**：调用 `fused_attention_v2.py` 的：
   - `quantize_k_per_channel(K, nbits, group_size)` + `dequantize_k_per_channel`
   - `quantize_v_per_token(V, nbits, group_size)` + `dequantize_v_per_token`
4. **三个 MSE**：
   - `MSE(orig, KIVI_dq)`：KIVI 量化误差
   - `MSE(orig, ours_dq)`：我们的量化误差
   - **`MSE(KIVI_dq, ours_dq)`：两实现的差异 → 等价性判据**

## 等价性判定标准

**MSE(KIVI vs ours) < 1e-4** 即视为数值等价（fp16 浮点精度下的可接受误差）。

## 为什么用 KIVI 的 simulate=True 而不是 CUDA

KIVI CUDA kernel 需要：
- 编译依赖（具体 CUDA toolkit 版本）
- nvcc + CUTLASS 等开发包
- 与我们当前环境匹配工作量大

simulate=True 是 KIVI 官方代码里**用于测试和验证 CUDA 实现的 Python 参考实现**。
两者数学等价（CUDA 是 simulate 的并行优化版）。我们与 simulate 等价 → 与 CUDA 等价。

## 与其他模块依赖

- `quantization/kivi/fused_attention_v2.py` —— 我们的 v2 实现
- `/home/wangqizhu/research/KIVI/models/utils_quant.py` —— KIVI 官方 Python 量化
- 不需要安装 KIVI 的 CUDA kernel，也不需要加载真实模型

## 时间预算

- 9 个测试案例（3 分布 × 3 配置）× 几秒/案例 = **< 1 分钟**
- 不需要大量 GPU 计算
