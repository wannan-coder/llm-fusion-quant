# `experiments/step6a17b_oom_boundary_rerun.py` 模块说明

## 作用

修复 Phase 6A.17 在 OOM 边界附近因 PyTorch caching allocator fragmentation 导致的反常 OOM 数据。
通过 **subprocess cold-start per config** 消除跨配置显存碎片污染。

详细问题诊断：[`docs/phase6a17b_oom_fragmentation_fix.md`](../docs/phase6a17b_oom_fragmentation_fix.md)。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | llama-2-7b | 修复目标模型（仅 Llama-2 在 6A.17 上观察到反常 OOM）|
| `--ctx` | 8192 | OOM 边界 ctx |
| `--bs` | 4 | OOM 边界 bs |
| `--configs` | 5 个全跑 | 可裁剪 |
| `--n_runs` | 5 | 与 6A.17 一致 |
| `--n_warmup` | 2 | 与 6A.17 一致 |
| `--gen_length` | 128 | |
| `--out_dir` | （None 自动按时间戳）| |

**前置**：单卡 CUDA_VISIBLE_DEVICES=0；AWQ 模型 + precision_map 已就绪。

## 输出

`results/phase6a17b_oom_boundary_rerun_<YYYYMMDD_HHMM>/`：

```
phase6a17b_oom_boundary_rerun_<ts>/
├── all_results.json                       5 个 cell 合并 dump
├── comparison.md                          6A.17b vs 6A.17 原数据对比
├── status.md                              进度
├── awq_fp16kv.json                        单 cell（含 result + 子进程退出码）
├── awq_hqq_int2.json
├── awq_fused_int4_v2.json
├── awq_fused_adaptive_v2.json
└── awq_fused_int2_v2.json
```

每个单 cell json 结构：

```json
{
  "model_key": "llama-2-7b",
  "config_key": "awq_fused_int2_v2",
  "ctx": 8192,
  "bs": 4,
  "result": {
    "8192": { ...profile_decode_v2 entry... }
  }
}
```

## 关键设计

### 1. multiprocessing spawn context

```python
spawn = mp.get_context("spawn")
p = spawn.Process(target=_worker_run_cell, args=(...))
p.start()
p.join()
```

**spawn vs fork**：
- `fork`（Python 默认 Linux）：复制父进程内存，包括 CUDA context → 不能消除 fragmentation
- `spawn`：起新 Python 解释器，干净 import，干净 CUDA context → ✅ 可消除 fragmentation

### 2. 子进程独立 dump json

子进程 stdout/stderr 输出到主进程，但**结果通过 dump json 文件传回**，因为 spawn process 不能直接 return Python object。

### 3. 主进程读 json 汇总

```python
with open(cell_out) as f:
    cell_data = json.load(f)
all_results[config_key] = cell_data
```

每个 cell 都增量写到 `all_results.json`，避免后面 cell 失败时丢失前面数据。

## 时间预算

- 每子进程 ~2 min（含 model load 30s + warmup 30s + 5 runs × 30s）
- 5 配置 × 2 min = ~10 min
- 加 OOM cell 提前失败，预计实际 8-12 min

## 与其他模块依赖

- `eval/profile_decode_v2.py` —— 系统 bench
- `quantization/kivi/patch.py` —— 5 个 patch 函数
- `quantization/kivi/fused_attention_v2.py` —— Triton kernel
- 不依赖 PPL 评测

## 用法

### 标准修复（推荐）

```bash
cd /home/wangqizhu/research/adaptive_kv_quant
python experiments/step6a17b_oom_boundary_rerun.py
```

仅修复 Llama-2-7B (ctx=8192, bs=4) 的 5 个配置。

### 自定义修复其他 cells

```bash
python experiments/step6a17b_oom_boundary_rerun.py \
    --model qwen2-7b --ctx 8192 --bs 4
```

但 Qwen2 (8192, 4) 是真实 OOM（7B + bs=4 在 24GB 上必超），通常无修复价值。

## 输出对应论文章节

修复后数据替换原 6A.17 的 OOM 边界 cell，更新：
1. [`results/phase6a17_system_full_grid_20260428_1557/RESULTS_OVERVIEW.md`](../results/phase6a17_system_full_grid_20260428_1557/RESULTS_OVERVIEW.md) §11 peak_memory 表
2. [`docs/phase6a17_findings.md`](../docs/phase6a17_findings.md) §4.5.4 OOM Boundary 段
3. `figures/fig3_oom_map`（如果绿色 cell 数变化）
4. 论文 §Limitations 段加 fragmentation 修复说明
