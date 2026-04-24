# `eval/autoregressive_ppl.py` 模块说明

## 作用

提供**自回归 PPL with KV cache** 的计算函数。这是真正能反映 KV 量化质量影响的 PPL 协议。

旧 [`eval/run_ppl.py`](run_ppl.py) 的 chunked teacher-forcing PPL 一次 forward 整个
chunk，K/V 是从输入临时算的不经过 cache，所以无论 KV 量化配置如何 loss 都一样
（P5D-001 标记的问题）。

## 输入

通过 `compute_autoregressive_ppl(model, cache_factory, samples, prefix_len, eval_len, device, ...)` 调用：

| 参数 | 类型 | 说明 |
|---|---|---|
| `model` | `PreTrainedModel` | 已加载的 LM（FP16 或 AWQ）|
| `cache_factory` | `callable() -> Cache` | 每个 chunk 创建一个新 cache 实例的工厂 |
| `samples` | `list[list[int]]` | 每个 sample 是 prefix_len + eval_len 个 token id |
| `prefix_len` | `int` | 用作 prefill 的 token 数 |
| `eval_len` | `int` | prefill 之后逐 token 计算 NLL 的 token 数 |
| `device` | `torch.device` | GPU |
| `log_interval` | `int` | 进度打印频率 |
| `label` | `str` | 日志标签 |

`cache_factory` 例：
- FP16 KV：`lambda: DynamicCache()`
- HQQ KV2：`lambda: build_kv_quant_cache(model.config, {"backend":"hqq","nbits":2,...})`
- Fused INT2 v2：`lambda: KIVIStyleQuantizedKVCache(nbits=2, group_size=64, residual_length=128)`
- Fused Adaptive v2：`lambda: AdaptiveKIVIStyleQuantizedKVCache(precision_map=..., ...)`

## 输出

`dict`：

```python
{
  "ppl":            float,        # exp(mean nll)
  "mean_nll":       float,
  "n_samples":      int,
  "n_tokens":       int,          # = n_samples * eval_len
  "per_sample_ppls": list[float], # 每个 chunk 的 PPL，用于看方差
  "elapsed_sec":    float,
}
```

## 协议

对每个 chunk（长 prefix_len + eval_len 的 token id 序列）：
1. **Prefill**：`model(prefix, past_key_values=cache, use_cache=True)` —— cache 内部
   存了 prefix 的 K/V（量化版）。取 `out.logits[0, -1]` 作为预测下一个 token 的分布
2. **逐 token 评分** eval_len 次：
   - 用上一步 logits 计算 ground-truth `chunk[prefix_len+i]` 的 NLL
   - 喂入该 ground-truth token 做下一步 forward：`model([token], past_key_values=cache, ...)`
     —— attention 用历史**量化** K + 当前 token 的 FP16 K/V
   - 取新 logits 作为预测下下个 token 的分布
3. 累计 NLL，最后 `PPL = exp(mean NLL)`

**物理意义**：每一步 attention 都依赖量化的历史 K/V，量化噪声直接影响下一 token 预测分布。
PPL 越低 = 在 KV 量化扰动下仍能准确预测真实文本 = 量化策略越好。

## 性能

每个 chunk = 1 prefill forward + eval_len 个 1-token forward。
对 prefix_len=1024, eval_len=128，每个 chunk ~3-5 秒（AWQ）。20 chunks ≈ 1-2 分钟/配置。

## 与旧实验的关系

| 实验 | 评估对象 | 能否反映 KV 量化？|
|---|---|---|
| `eval/run_ppl.py`（标准 PPL）| 权重量化（AWQ）| ✗ 不能 |
| `experiments/step6a6_oracle_ppl`（oracle PPL）| KV 量化 + 生成质量 | ⚠ 风格混淆 |
| **`eval/autoregressive_ppl.py`（本模块）** | KV 量化 | ✓ 直接 |
