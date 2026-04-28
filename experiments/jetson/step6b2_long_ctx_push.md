# `experiments/jetson/step6b2_long_ctx_push.py` 模块说明

## 作用

**Phase 6B Stage 2**：利用 Jetson AGX Orin 64GB 统一内存跑 **4090 跑不动的长 ctx**，证明低 nbits KV 量化在边缘部署的真正价值。

实验范围：
- 仅 Llama-2-7B（用支持长 ctx 的版本，max_position ≥ 32K）
- ctx ∈ {16384, 32768, 65536}（均超出 4090 24GB 上限）
- bs = 1（长 ctx 单 batch 是边缘部署典型场景）
- 5 配置（FP16 ctx=64K 大概率 OOM 是数据点）
- 总 cells = 5 × 3 = **15 cells**（含 OOM）

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `llama-2-7b` | 单模型，需支持长 ctx |
| `--ctx` | `16384,32768,65536` | 长 ctx 列表 |
| `--bs` | `1` | bs>1 在长 ctx 上大概率 OOM |
| `--configs` | 5 个全跑 | 可裁剪 |
| `--gen_length` | 128 | decode 步数 |
| `--n_runs` | 3 | **比 Stage 1 少**（长 ctx 慢，n_runs=5 不现实）|
| `--n_warmup` | 1 | 同上 |
| `--out_dir` | （None auto）| |
| `--mock_power` | False | |
| `--smoke` | False | smoke：INT2 only × ctx=4096 × bs=1 |
| `--max_kv_gb` | 50.0 | KV 内存预测超过此值跳过 |

## 输出

`results/phase6b2_long_ctx_push_<YYYYMMDD_HHMM>/`：

```
phase6b2_long_ctx_push_<ts>/
├── all_results.json
├── comparison.md                3 张矩阵：tps × ctx, peak × ctx, energy/tok × ctx
├── status.md
├── RESULTS_OVERVIEW.md          (人工写)
├── llama-2-7b/
│   ├── awq_fp16kv__bs1_ctx16384.json
│   ├── awq_fp16kv__bs1_ctx32768.json
│   ├── awq_fp16kv__bs1_ctx65536.json
│   ├── awq_hqq_int2__bs1_ctx*.json
│   ├── awq_fused_int4_v2__bs1_ctx*.json
│   ├── awq_fused_adaptive_v2__bs1_ctx*.json
│   └── awq_fused_int2_v2__bs1_ctx*.json
```

每 cell json 字段同 Stage 1（包含 power_W / energy_per_token_mJ / thermal）。

## 关键设计：per-config OOM 跟踪

| 触发 | 行为 |
|---|---|
| ctx=16K 跑通 | 继续跑 ctx=32K |
| ctx=32K OOM | **该配置 ctx > 32K 全部 skip**（已知不可能跑通）|
| ctx=64K 内存预测超 50 GB | skip + 标记 |

避免在 OOM 后还白等模型加载浪费时间。

## 渐进顺序

外层 ctx 升序，内层 config 顺序：FP16 (最容易 OOM) → HQQ → INT4 → Adaptive → INT2 (最不容易 OOM)：

```
ctx=16K：FP16, HQQ, INT4, Adaptive, INT2
ctx=32K：FP16 (可能 OOM), HQQ, INT4, Adaptive, INT2
ctx=64K：FP16 (大概率 OOM), HQQ (可能), INT4 (应 OK), Adaptive (OK), INT2 (OK)
```

## 何时使用

- ✅ Jetson 上 Stage 2（按 [`docs/phase6b_design.md`](../../docs/phase6b_design.md) Day 3-4）
- ✅ 云上 smoke（`--smoke`）
- ❌ 4090 上跑（4090 24GB 几乎全 OOM，无意义）

## 用法

### Jetson 正式运行

```bash
cd /path/to/adaptive_kv_quant
nohup python experiments/jetson/step6b2_long_ctx_push.py \
    --model llama-2-7b \
    --ctx 16384,32768,65536 > logs/phase6b2.log 2>&1 &

tail -f results/phase6b2_long_ctx_push_*/status.md
```

### 云上 smoke

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/jetson/step6b2_long_ctx_push.py --smoke
```

### 只跑特定 ctx 验证

```bash
python experiments/jetson/step6b2_long_ctx_push.py \
    --ctx 16384 \
    --configs awq_fused_adaptive_v2,awq_fused_int2_v2
```

## 时间预算

| ctx | 单 cell 时间（n_runs=3）| 5 配置总计 |
|---|---|---|
| 16K | ~10-15 min | ~1 hr |
| 32K | ~20-30 min | ~2 hr |
| 64K | ~40-60 min | ~3 hr（FP16 跳过）|
| **总计** | — | **~6-8 hours** |

→ **建议夜间跑**。

## 论文卖点

跑通后写：

> "On Jetson AGX Orin 64GB at ctx=64K bs=1, FP16 KV {OOM | runs at X tps},
> while our Adaptive 2.5-bit runs at Y tps with Z W average power. This
> establishes edge-deployable long-context inference (≥ 64K) as a practical
> capability enabled by sub-4-bit KV quantization. At this regime, FP16 KV's
> 64 GB analytical KV cache exceeds the deployable budget on consumer-grade
> edge devices, while our 2.5-bit configuration uses only 10 GB."

## 与其他模块依赖

- 复用 `experiments/jetson/step6b1_jetson_grid.py` 的：
  - `MODEL_CFGS` / `CONFIGS` / `CONFIG_NBITS`
  - `estimate_kv_memory_gb()`
  - `_worker_run_cell()`（subprocess 入口）
- `eval/profile_decode_v2_jetson.py`
- `eval/power_monitor.py`

## 故障排查

| 症状 | 处理 |
|---|---|
| ctx=16K 就 OOM | 检查模型是否真的支持长 ctx；切到 Llama-2-7B-32k 版本 |
| RoPE 报错 / position_ids 越界 | max_position_embeddings 不够，需要 RoPE scaling |
| ctx 越大 tps 越慢但仍跑通 | **正常**，long ctx 是 attention compute O(ctx²) bound |
| FP16 ctx=64K 莫名 OOM | KV 32 GB + 模型 4 GB + 激活 = 50 GB+，正常情况 |

## 测试方法

### 1. 云上 smoke

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/jetson/step6b2_long_ctx_push.py --smoke
```

期望：1 cell（INT2 ctx=4096）跑通，输出含 power_mode=mock。

### 2. Jetson 单点验证

```bash
# 跑 INT2 ctx=16K 一个 cell（最稳）
python experiments/jetson/step6b2_long_ctx_push.py \
    --ctx 16384 --configs awq_fused_int2_v2
```

期望：tps > 0，peak_memory < 10 GB（INT2 ctx=16K KV 仅 1 GB）。
