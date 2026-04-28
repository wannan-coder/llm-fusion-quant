# `experiments/jetson/step6b1_jetson_grid.py` 模块说明

## 作用

**Phase 6B Stage 1 主 driver**：在 Jetson AGX Orin 64GB 上跑与 RTX 4090 (Phase 6A.17) **严格对应的子集**，用于跨平台对比。

不复刻 84-cell 完整 grid（Jetson 太慢），只选关键子集：
- 仅 Llama-2-7B（无 GQA，KV 524 KB/token，最 stress 带宽）
- ctx ∈ {2048, 8192}
- bs ∈ {1, 4}
- 5 配置（FP16 / HQQ / INT4 / Adaptive 2.5 / INT2）
- 总 cells = 5 × 2 × 2 = **20 cells**

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `llama-2-7b` | 单模型（其他模型时间不够）|
| `--ctx` | `2048,8192` | 逗号分隔 |
| `--bs` | `1,4` | 逗号分隔 |
| `--configs` | 5 个全跑 | 可裁剪 |
| `--gen_length` | 128 | decode 步数 |
| `--n_runs` | 5 | 每 cell 重复 |
| `--n_warmup` | 2 | warmup 次数 |
| `--out_dir` | （None auto）| 覆盖输出目录 |
| `--mock_power` | False | 强制 mock（云上 smoke）|
| `--smoke` | False | smoke：1 cell × n_runs=2 × mock_power |
| `--max_kv_gb` | 50.0 | KV 内存预测超过此值的 cell 跳过 |

**前置（Jetson 上）**：
- AWQ 模型已拷到 `models/llama-2-7b-awq/`
- precision_map 已就位
- 单卡（CUDA_VISIBLE_DEVICES=0）
- tegrastats 可用（验证：`which tegrastats`）

## 输出

`results/phase6b1_jetson_grid_<YYYYMMDD_HHMM>/`：

```
phase6b1_jetson_grid_<ts>/
├── all_results.json                  增量保存的合并 dump
├── comparison.md                     与 4090 数据对比表（自动）
├── status.md                         每 cell 完成写一行进度
├── RESULTS_OVERVIEW.md               完成后人工写综合解读
├── llama-2-7b/
│   ├── awq_fp16kv__bs1_ctx2048.json
│   ├── awq_fp16kv__bs1_ctx8192.json
│   ├── awq_fp16kv__bs4_ctx2048.json
│   ├── awq_fp16kv__bs4_ctx8192.json
│   ├── awq_hqq_int2__bs*_ctx*.json
│   ├── awq_fused_int4_v2__bs*_ctx*.json
│   ├── awq_fused_adaptive_v2__bs*_ctx*.json
│   └── awq_fused_int2_v2__bs*_ctx*.json
```

每 cell json 字段：

```json
{
  "model_key": "llama-2-7b",
  "config_key": "awq_fused_int2_v2",
  "ctx": 8192,
  "bs": 1,
  "result": {
    "8192": {
      "status": "ok" | "oom" | "error",
      "decode_tps": {mean, std, p50, p95, n},
      "ttft_ms": {...},
      "peak_memory_mb": {...},
      "power_W": {mean, p50, p95, max, n},
      "total_energy_J": float,
      "energy_per_token_mJ": float,
      "thermal_throttled": bool,
      "max_soc_temp_C": float,
      "max_gpu_temp_C": float,
      "power_mode": "tegrastats" | "mock"
    }
  }
}
```

## 5 层 OOM 防御（重要）

| 层 | 机制 |
|---|---|
| 1 | **subprocess cold-start**（multiprocessing spawn，每 cell 独立进程）|
| 2 | **内存预测器**：跑前估算 KV，> 50 GB 直接 skip（避免白等模型加载）|
| 3 | **渐进顺序**：bs 升序 + ctx 升序，先轻量后重量 |
| 4 | **每 cell 立即落盘**：进程突然挂不丢已完成数据 |
| 5 | **Qwen2 + HQQ 跳过**：已知崩溃 |

## 何时使用

- ✅ Jetson 上跑 Stage 1（按 [`docs/phase6b_design.md`](../../docs/phase6b_design.md) 时间表 Day 1-2）
- ✅ 云上 smoke test（验证整条流程，必须加 `--smoke`）
- ❌ Jetson 之外的 production system bench（用 4090 原版 step6a17）

## 用法

### Jetson 上正式运行（标准）

```bash
cd /path/to/adaptive_kv_quant
nohup python experiments/jetson/step6b1_jetson_grid.py \
    --model llama-2-7b \
    --ctx 2048,8192 \
    --bs 1,4 > logs/phase6b1.log 2>&1 &

# 实时观察进度
tail -f results/phase6b1_jetson_grid_*/status.md
```

### 云上 smoke（验证代码无误）

```bash
# 最小 smoke：1 cell × mock power
CUDA_VISIBLE_DEVICES=0 python experiments/jetson/step6b1_jetson_grid.py --smoke
```

### 自定义子集（部分跑）

```bash
# 只跑 Adaptive + INT2，bs=1 only
python experiments/jetson/step6b1_jetson_grid.py \
    --configs awq_fused_adaptive_v2,awq_fused_int2_v2 \
    --bs 1
```

## 时间预算

| 单 cell 时间 | 含义 |
|---|---|
| ~3-5 min（ctx=2048）| 模型加载 ~2 min + warmup + 5 runs |
| ~8-15 min（ctx=8192）| ctx 越长 prefill 越慢 |
| **总 20 cells**：**~3-5 hours** | Jetson MAXN 模式 |

云上 smoke：< 1 min（mock power + 小 cell）。

## 渐进顺序

脚本内置：

```
(2048, 1) → (8192, 1) → (2048, 4) → (8192, 4)

每档先跑：FP16 → HQQ → INT4 → Adaptive → INT2
```

理由：bs=1 比 bs=4 内存少 4 倍；ctx=2048 比 ctx=8192 少 4 倍。先小后大，OOM 来得早不浪费时间。

## 与其他模块依赖

- `eval/profile_decode_v2_jetson.py` —— 单 cell system bench（含 power）
- `eval/power_monitor.py` —— PowerMonitor 上下文管理器
- `quantization/kivi/patch.py` —— 5 个 patch 函数
- `quantization/kivi/fused_attention_v2.py` —— Triton kernel
- 复用 6A.17b 的 subprocess cold-start 模式（已验证）

## 输出对应论文章节

完成后：
1. 写 `RESULTS_OVERVIEW.md` 综合解读
2. 用 `step6b_cross_platform_plot.py` 生成跨平台图
3. 论文 §4.6.1 引用本数据 + 跨平台 fig

## 故障排查

| 症状 | 处理 |
|---|---|
| 所有 cell ERR | 检查 awq 模型路径、precision_map 是否存在 |
| 所有 cell OOM | 减小 `--max_kv_gb`，或手动关 GUI / 其他进程 |
| tegrastats 不工作 | log 里看 `power_mode: mock` 还是 `tegrastats`，前者表示没采到真实数据 |
| Triton import 失败 | 切到 fallback：仅 FP16 + HQQ（去掉 Triton 配置）|
| thermal_throttled=true | 加散热（风扇、降频跑）；或脚本两 cell 间加 `time.sleep(60)` 散热 |

## 测试方法

### 1. 云上 smoke

```bash
cd /home/wangqizhu/research/adaptive_kv_quant
source venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python experiments/jetson/step6b1_jetson_grid.py --smoke
```

期望输出：1 cell（INT2 v2 ctx=2048 bs=1）跑通，结果含 `power_mode: mock`。

### 2. Jetson 上首次小跑

```bash
# 只跑 1 个配置 1 个 cell（无 smoke flag，要真实 power）
python experiments/jetson/step6b1_jetson_grid.py \
    --configs awq_fused_int2_v2 \
    --ctx 2048 --bs 1
```

期望：`power_mode: tegrastats`，mean_power_W 在 15-50 W 区间。
