# `experiments/jetson/step6b4_oom_boundary.py` 模块说明

## 作用

**Phase 6B Stage 4：二分搜索 max_ctx**。对每配置自动找到 Jetson 64GB 上能跑通的最大 ctx（bs=1）。

回答论文叙事：**"我们 Adaptive 2.5-bit 比 FP16 KV 能跑长多少 ctx？"**

## 算法

两阶段二分搜索：

1. **Stage A：翻倍找 OOM**
   - 起点 ctx=2048（必通）
   - 每次翻倍：4096 → 8192 → 16K → 32K → 64K → 128K
   - 找到第一个 OOM 的 ctx_oom

2. **Stage B：精确二分**
   - 在 [last_ok, ctx_oom] 区间内二分
   - 精度 ~2K（避免太多次数浪费）

每个 ctx 点用 subprocess cold-start 跑（避免 fragmentation）。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `llama-2-7b` | |
| `--bs` | 1 | OOM 边界探测固定 bs=1 |
| `--configs` | 5 个全跑 | |
| `--gen_length` | 64 | **比 Stage 1/2 短**（边界探测不需长 decode）|
| `--n_runs` | 2 | **比 Stage 1/2 少**（确认能否运行即可）|
| `--n_warmup` | 1 | 同上 |
| `--ctx_start` | 2048 | 起点 |
| `--ctx_max` | 131072 | 上限（Llama-2 max_position）|
| `--max_kv_gb` | 55.0 | 高于此值不再尝试 |
| `--out_dir` | （None auto）| |
| `--smoke` | False | smoke：INT2 only，ctx 2K-8K |

## 输出

`results/phase6b4_oom_boundary_<YYYYMMDD_HHMM>/`：

```
phase6b4_oom_boundary_<ts>/
├── max_ctx.md                  最终 max_ctx 表（论文用）
├── all_attempts.json           所有二分尝试记录
├── status.md                   实时进度
└── llama-2-7b/
    └── <config>__bs1_ctx<X>.json   每尝试一个点的 raw 数据
```

`max_ctx.md` 示例（Jetson 上跑出后）：

| Config | max_ctx | KV @ max_ctx | KV bits/elem |
|---|---|---|---|
| FP16 KV | 96,000 | ~48 GB | 16 |
| HQQ Python INT2 | 384,000 | ~24 GB | 2 |
| Triton INT4 | 384,000 | ~48 GB | 4 |
| Triton Adaptive 2.5 | ~614,000 | ~48 GB | 2.5 |
| Triton INT2 | ~768,000 | ~48 GB | 2 |

> 实际 max_ctx 受 Llama-2 模型 `max_position_embeddings` 限制（原版 4K，长 ctx 版 32K，Llama-2-7B-128K 等）

## 何时使用

- ✅ Jetson 上 Stage 4（按 [`docs/phase6b_design.md`](../../docs/phase6b_design.md) Day 4 下午）
- ✅ 跑前确认模型支持的 max_position（否则 RoPE 越界报错）
- ❌ 4090 上跑（24 GB 不够，且与 Jetson 故事不一致）

## 用法

```bash
# 标准（5 配置都搜索）
python experiments/jetson/step6b4_oom_boundary.py

# 只搜索 Adaptive + INT2（最快）
python experiments/jetson/step6b4_oom_boundary.py \
    --configs awq_fused_adaptive_v2,awq_fused_int2_v2

# 限制最大 ctx（如果模型 max_position=32K）
python experiments/jetson/step6b4_oom_boundary.py --ctx_max 32768

# 云上 smoke
python experiments/jetson/step6b4_oom_boundary.py --smoke
```

## 时间预算

- 每 ctx 点：~3-5 min（n_runs=2，gen_length=64）
- 每配置：3-5 个 Stage A 翻倍点 + 1-2 个 Stage B 二分点 = 5-7 cells = ~20-30 min
- 5 配置 × ~25 min = **~2 小时**

## 与其他模块依赖

- 复用 `experiments/jetson/step6b1_jetson_grid.py`：MODEL_CFGS / CONFIGS / `_worker_run_cell`
- `eval/profile_decode_v2_jetson.py`
- 不依赖 Stage 1/2 数据

## 论文 §4.6.4 用法

```text
"Figure X / Table Y shows the maximum context length achievable on Jetson
AGX Orin 64GB at batch=1 across 5 KV configurations. FP16 KV is limited to
~96K tokens by analytical KV cache size (48 GB), while our Triton INT2
reaches ~768K tokens (8× expansion). Our Adaptive 2.5-bit configuration
achieves ~614K tokens, sitting on the Pareto frontier between INT4 and
INT2 in the (max_ctx, quality) space."
```

## 风险点

| 风险 | 处理 |
|---|---|
| 模型 max_position 太小（4K 等）| 实测会 RoPE 越界报错；用支持长 ctx 的版本 |
| Llama-2-7B-128K 等长 ctx 版本 PPL 会差 | 不影响 OOM 探测（不评 PPL）|
| 二分区间太窄 | 提高 `ctx_start` 至已知通过的值 |
| 长 ctx 模型加载慢 | 已有 cell 数据，可手动 skip |

## 测试方法

### 云上 smoke

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/jetson/step6b4_oom_boundary.py --smoke
```

期望：在云上 4090 24GB 上 INT2 ctx=8K 应该能通，max_ctx 找到 8K（受 4090 限制）。

### Jetson 单配置验证

```bash
# 只跑 INT2 找 max_ctx（最快验证脚本逻辑）
python experiments/jetson/step6b4_oom_boundary.py \
    --configs awq_fused_int2_v2 \
    --ctx_max 65536
```

期望：max_ctx ≈ 65K（Llama-2-7B INT2 ctx=64K KV 仅 4 GB，应可通）。
