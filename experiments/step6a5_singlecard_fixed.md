# `experiments/step6a5_singlecard_fixed.py` 模块说明

## 作用

Phase 6A.5 修复轮的 benchmark 入口脚本。在 **单卡 RTX 4090** 上对比 4 种 KV cache 路径
的 decode 系统指标，为 PLAN_v2 Exp-A/B 提供论文级数据。

修复了 Phase 6A 旧 benchmark（[step6a_fused_kernel.py](step6a_fused_kernel.py)）的 4 个测量缺陷，
具体修复点见 [`docs/phase6a5_fix_log.md`](../docs/phase6a5_fix_log.md)。

## 输入

通过 CLI：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--awq_model` | `models/qwen2-7b-awq` | AWQ 量化权重路径 |
| `--fp16_model` | `Qwen/Qwen2-7B-Instruct` | FP16 KV 配置使用的原模型 |
| `--precision_map_file` | （必填）| Phase 5A 输出的 `precision_map_2p5bit.json` |
| `--ctx_lengths` | `512,2048,4096,8192` | 扫描的上下文长度 |
| `--gen_length` | `128` | 强制 decode 步数（min=max） |
| `--n_warmup` | `2` | 预热轮 |
| `--n_runs` | `5` | 正式测量轮（出 mean/std/p50/p95） |
| `--batch_size` | `1` | batch 大小 |
| `--skip_fp16` / `--skip_hqq` / `--skip_fused_int2` / `--skip_fused_adaptive` | False | 单独跳过某配置 |
| `--dump_generations` | False | dump 首轮生成 token id 供事后 oracle PPL |
| `--quick` | False | 冒烟模式 (n_runs=3, ctx=[512,2048]) |

**前置条件：** 必须用 `CUDA_VISIBLE_DEVICES=0 python ...` 运行；脚本入口 `assert_single_gpu()` 会强制检查。

## 输出

新建目录 `results/phase6a5_singlecard_fixed_qwen2-7b_<YYYYMMDD_HHMM>/`，含：

| 文件 | 内容 |
|---|---|
| `benchmark_awq_hqq.json` | HQQ KV2 baseline 系统指标 |
| `benchmark_awq_fused_int2.json` | Fused INT2 系统指标 |
| `benchmark_awq_fused_adaptive.json` | Fused Adaptive 2.5-bit 系统指标 |
| `benchmark_awq_fp16kv.json` | FP16 KV 参考点 |
| `summary.json` | 上述 4 个文件的汇总（同一 JSON） |
| `sample_generations.json` | 各配置首轮生成的 token id（dump_generations=True） |
| `comparison.md` | 自动生成的对比 markdown 表（按 ctx 分块 + 相对 HQQ 增益）|

每个 benchmark JSON 的 entry 结构见 [`eval/profile_decode_v2.md`](../eval/profile_decode_v2.md)。

## 与旧脚本对照

| 项 | `step6a_fused_kernel.py`（旧） | `step6a5_singlecard_fixed.py`（新） |
|---|---|---|
| 设备 | `device_map="auto"` 多卡分片 | `device_map={"": 0}` 单卡 |
| 显存测量 | sum 所有 GPU peak（虚高）| 单卡 peak，每次 generate 独立 reset |
| 生成长度 | 仅 `max_new_tokens`，EOS 提前 | `min_new_tokens=max_new_tokens` 强制等长 |
| 统计 | `_trim_mean` 单值 | mean / std / p50 / p95 |
| 质量绑定 | 无 | `--dump_generations` 输出 token id |

## 旧结果的去留

旧目录 `results/fused_kernel_qwen2-7b_single_*/` **保留不删**，仅作为修复前历史快照。
新结果一律去 `phase6a5_singlecard_fixed_qwen2-7b_*/`，命名前缀清晰可辨。
