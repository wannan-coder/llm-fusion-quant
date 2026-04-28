# `experiments/step6a10d_kernel_breakdown.py` 模块说明

## 作用

PLAN_v2 Exp-D（机制解释）：通过 monkey-patch 计时 v2 cache 的 quantize/dequantize 函数，
得到 decode 阶段的时间分解，解释 "Fused 比 HQQ +17% tps" 的来源。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--awq_model` | （必填）| AWQ 模型路径 |
| `--precision_map_file` | （必填）| Adaptive 用的 precision_map_2p5bit.json |
| `--out_dir` | （必填）| 输出目录 |
| `--ctx_lens` | `2048,8192` | 测的 ctx 长度（短/长 ctx 各一）|
| `--gen_len` | 64 | 强制 decode 步数 |
| `--n_runs` | 3 | 每个 (ctx, config) 重复次数 |
| `--model_label` | qwen2-7b | 模型标签 |

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 输出

`<out_dir>/`：
- `breakdown.json` — 全数值（per-run）
- `comparison.md` — 时间分解表（按 ctx 分块）
- `RESULTS_README.md`

## 测量方法

```python
class TimingHook:
    """monkey-patch v2 quantize/dequantize 函数，CUDA sync + perf_counter_ns 累计时间。"""
    def patch_v2():
        # 替换 quantize_k_per_channel / dequantize_k_per_channel
        # 替换 quantize_v_per_token / dequantize_v_per_token
```

每次 forward 前 sync + 计时开始，forward 完 sync + 计时结束。
所有层 × 所有 decode step 的 quantize/dequantize 时间累计到 `t_quantize_ms` / `t_dequantize_ms`。
**attention + 其他** = 总 wall time − cache 操作时间。

## 局限

- HQQ baseline 无 monkey-patch（它内部走 transformers QuantizedCache 的 _quantize），
  所以 HQQ 的 quantize/dequantize 列为空，但 wall time 可比
- monkey-patch 加 CUDA sync 略增加测量开销（每次 quantize/dequantize 加 ~10us），
  但 fused 内部本身就需要 sync，影响有限
- 这是 wall time 不是纯 GPU kernel 时间

## 期望结果（写论文用）

- HQQ baseline 总 wall time 显著大于 Fused（已由 6A.5b 证实，+17~19%）
- Fused 路径：dequantize 占 decode 时间的较大比例（每步都走），quantize 较小（只在残差满时）
- "Fused 比 HQQ 快主要因为 cache 操作的 Python dispatch 开销显著降低"
