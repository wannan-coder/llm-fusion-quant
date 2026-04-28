# `experiments/step6a17_system_full_grid.py` 模块说明

## 作用

Phase 6A.17 核心驱动：一次性跑完 **5 配置 × 3 模型 × 6 (ctx, bs) cells = 90 cells** 的系统侧 grid。
统一 run、统一时间噪声，给论文 §System Performance 章节提供干净的数据集。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--models` | qwen2-7b,llama-2-7b,llama-3-8b | 逗号分隔模型 key |
| `--ctx` | 2048,4096,8192 | 上下文长度 grid |
| `--bs` | 1,4 | batch size grid |
| `--gen_length` | 128 | decode 步数（force_min_new_tokens=True）|
| `--n_runs` | 5 | 每 cell 重复次数 |
| `--n_warmup` | 2 | warmup 次数 |
| `--configs` | 5 个全跑 | 可裁剪 |
| `--out_dir` | （None 自动按时间戳）| 覆盖输出目录 |
| `--smoke` | False | smoke test：只跑 qwen2 × ctx=2048 × bs=1 × INT4 |

**前置**：
- AWQ 模型已下载到 `models/{key}-awq/`
- Adaptive precision_map 文件已生成（来自 sensitivity 分析）
- 单卡（CUDA_VISIBLE_DEVICES=0）

## 输出

`results/phase6a17_system_full_grid_<YYYYMMDD_HHMM>/`：

```
phase6a17_system_full_grid_<ts>/
├── all_results.json                   增量保存的整 dump
├── comparison.md                      自动生成 3 个 table
├── status.md                          每完成 (model, config) 写一行进度
├── RESULTS_OVERVIEW.md                完成后人工写综合解读
├── figures/                           完成后绘图（含 README.md）
├── qwen2-7b/
│   ├── awq_fp16kv.json                单 (config, model) 的 dict[bs][ctx]=entry
│   ├── awq_hqq_int2.json              Qwen2 上 = {"skipped": "..."}
│   ├── awq_fused_int4_v2.json         新数据
│   ├── awq_fused_adaptive_v2.json
│   └── awq_fused_int2_v2.json
├── llama-2-7b/
└── llama-3-8b/
```

每个 `<config>.json` 结构：
```json
{
  "1": { "2048": { ...entry... }, "4096": {...}, "8192": {...} },
  "4": { "2048": {...}, "4096": {...}, "8192": {...} }
}
```

`entry` 字段（来自 profile_decode_v2）：
- `status`: "ok" / "error"
- `decode_tps`: { mean, std, p50, p95, n }
- `ttft_ms`: { mean, std, p50, p95, n }
- `decode_ms_per_token`: 同上
- `peak_memory_mb`: 同上
- `actual_new_tokens`, `batch_size`, `generation_length`

## 测试 5 配置

| Key | 后端 | nbits | 用途 |
|---|---|---|---|
| `awq_fp16kv` | DynamicCache | FP16 | 上界（无 KV 量化）|
| `awq_hqq_int2` | HQQ Python | 2 | 旧 baseline（Qwen2 跳过，已知崩溃）|
| `awq_fused_int4_v2` | Triton v2 | 4 | **新主数据**（INT4 baseline 完整 grid）|
| `awq_fused_adaptive_v2` | Triton v2 | 2.5 avg | ours |
| `awq_fused_int2_v2` | Triton v2 | 2 | 同后端 nbits 对照 |

## 协议

- `force_min_new_tokens=True`：屏蔽 EOS，确保所有 cell decode 等长 128 tokens
- 每次 generate 单独清零峰值显存，peak_mem 反映"单次 decode 真实峰值"
- 每 (model, config) 重新 load model：完全状态隔离，避免 patch 残留污染

## 时间预算

- 90 cells（去掉 6 个 HQQ-Qwen2 跳过 = 84 cells）
- 单 cell：~30-90 sec（依 ctx, bs）
- 模型加载：3 × 5 = 15 次 × ~30 sec = 7.5 min
- **总计：~90-120 min**

## 已知失败模式

1. **HQQ + Qwen2 = 崩溃**：硬编码跳过
2. **FP16 ctx=8192 bs=4 = OOM**（24GB 卡）：profile_decode_v2 自动捕获，cell 写 status=error
3. **Adaptive ctx=8192 bs=4 可能 OOM**（比 INT2 多 ~1GB，已在 6A.11 观察到）

## 与其他模块依赖

- `eval/profile_decode_v2.py` —— 系统 bench 主函数
- `quantization/kivi/patch.py` —— 5 个 patch 函数
- `quantization/kivi/fused_attention_v2.py` —— Triton kernel
- 不依赖 PPL 评测（与 6A.16 解耦）

## 后台运行

```bash
nohup bash scripts/run_system_full_grid.sh > logs/system_full_grid_main.log 2>&1 &
echo "PID: $!"
tail -f results/phase6a17_system_full_grid_*/status.md
```
