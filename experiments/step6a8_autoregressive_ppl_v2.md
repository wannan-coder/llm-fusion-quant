# `experiments/step6a8_autoregressive_ppl_v2.py` 模块说明

## 作用

Phase 6A.8 入口脚本。用**自回归 PPL with KV cache** 协议（论文标准指标）对比 4 种
KV 配置在 Qwen2-7B AWQ 上的质量。这是 PLAN_v2 主线最终质量证据。

为什么换协议：6A.7 oracle PPL 因"生成风格偏差"无法可靠排序 INT2 vs Adaptive
（INT2 倾向通用文本反而 PPL 偏低）。本协议每步 attention 都用量化 cache，PPL 直接
反映量化对下一 token 预测分布的扰动，无风格偏差。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--awq_model` | `models/qwen2-7b-awq` | AWQ 权重路径 |
| `--precision_map_file` | （必填）| Phase 5A 输出的 precision_map_2p5bit.json |
| `--n_samples` | 20 | wikitext-2 chunk 数 |
| `--prefix_len` | 1024 | prefill 长度（cache 量化作用范围）|
| `--eval_len` | 128 | 逐 token 评分长度 |
| `--quick` | False | 冒烟（n=3, eval_len=64）|

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 输出

`results/phase6a8_autoregressive_ppl_v2_qwen2-7b_<YYYYMMDD_HHMM>/` 含：

| 文件 | 内容 |
|---|---|
| `comparison.md` | 4 配置 PPL 对比 + 与 Fused INT2 相对差 + 自动判定 |
| `ppl_results.json` | 各配置 PPL/NLL/per-sample PPL/耗时 |
| `RESULTS_README.md` | 结果说明 |

## 4 个配置

1. `awq_fp16kv`：DynamicCache（无 KV 量化，下界）
2. `awq_hqq_kv2`：HQQ Python QuantizedCache (INT2)
3. `awq_fused_int2`：v2 KIVIStyleQuantizedKVCache (INT2，K per-channel)
4. `awq_fused_adaptive`：v2 AdaptiveKIVIStyleQuantizedKVCache (2.5-bit per-layer)

## 与 6A.7 的差异

| 维度 | 6A.7 | 6A.8 |
|---|---|---|
| 量化版本 | v2 fused kernel | v2 fused kernel（同）|
| 评分协议 | oracle PPL（各配置生成自己延续）| autoregressive PPL（teacher-forcing 真实 wikitext）|
| 排序能力 | 受生成风格偏差污染 | 直接 |
| 论文用 | 不适合 | **适合**（标准协议）|

## 性能预算

每个 chunk = 1 prefill + (eval_len - 1) 个 1-token forward。
prefix=1024, eval=128 → ~3-5s/chunk/config。20 chunks × 4 configs ≈ 5-10 分钟。

## 与其他模块依赖

- `eval/autoregressive_ppl.py` — 核心 PPL 计算函数
- `quantization/kivi/cache.py` — HQQ baseline cache 工厂
- `quantization/kivi/fused_attention_v2.py` — v2 cache 类
