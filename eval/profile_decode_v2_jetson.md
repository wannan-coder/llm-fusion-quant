# `eval/profile_decode_v2_jetson.py` 模块说明

## 作用

`profile_decode_v2.py` 的 Jetson 适配版。除原版所有 system bench 字段外，**集成 `PowerMonitor` 在 decode runs 期间采集功率 / 能耗 / 温度**。

支持云上 mock 模式（`mock_power=True`），方便 smoke test。

## 输入

继承 `profile_decode_v2()` 的全部参数，另加：

| 参数 | 默认 | 说明 |
|---|---|---|
| `mock_power` | `None` (auto) | True 强制 mock；False 强制真实；None auto（无 tegrastats 时 mock）|
| `power_interval_ms` | 100 | 功率采样间隔 |
| `thermal_threshold_C` | 85.0 | 热降频检测阈值 |
| `use_psutil_memory` | False | True 用 psutil RSS（unified memory 真实占用）；False 用 torch.cuda.max_memory_allocated（与 4090 数据可比）|

## 输出

`dict[str(ctx)]` 结构。在原版字段基础上**新增**：

| 字段 | 类型 | 说明 |
|---|---|---|
| `power_W` | dict {mean, p50, p95, max, n} | decode runs 期间功率统计 |
| `total_energy_J` | float | decode runs 总能耗（焦耳）|
| `energy_per_token_mJ` | float | 平均每 token 能耗（毫焦耳）|
| `thermal_throttled` | bool | 是否触发降频阈值 |
| `max_soc_temp_C` | float | SOC 最高温度 |
| `max_gpu_temp_C` | float | GPU 最高温度 |
| `power_mode` | str | "tegrastats" \| "mock" |

## 用法

### Jetson 上正常调用

```python
from eval.profile_decode_v2_jetson import profile_decode_v2_jetson

res = profile_decode_v2_jetson(
    model, tokenizer,
    context_lengths=[2048, 8192],
    batch_size=1,
    n_runs=5,
    n_warmup=2,
    # 默认 mock_power=None auto-detect
)
```

### 云上 smoke test（强制 mock）

```python
res = profile_decode_v2_jetson(
    model, tokenizer,
    context_lengths=[2048],
    batch_size=1,
    n_runs=2,
    mock_power=True,  # 关键：避免 tegrastats 不存在
)
```

## 与原版差异速查

| 维度 | profile_decode_v2 | profile_decode_v2_jetson |
|---|---|---|
| 平台 | RTX 4090 | Jetson AGX Orin（云上 mock）|
| Power | ❌ | ✅ |
| Thermal | ❌ | ✅ |
| Memory | torch.cuda 显存 | torch.cuda 或 psutil RSS |
| 字段数 | ~7 | ~13（新增 6 个 power 字段）|

## 何时使用

- ✅ Jetson 上跑 system bench（**Phase 6B 全 stages**）
- ✅ 云上 smoke test（`mock_power=True`）
- ❌ RTX 4090 主实验（用原版 profile_decode_v2，与 4090 历史数据可比）

## 设计决策

### 为何不直接修改原版？

原版 profile_decode_v2 已是 Phase 6A.5b/6A.10/6A.11/6A.17 的固定接口，**保持不变**才能与历史数据严格可比。Jetson 是新场景，写新文件。

### 为何 PowerMonitor 只覆盖 decode runs，不覆盖 TTFT？

- TTFT 是 prefill，所有配置耗时近似（差距 ≤ 1%，phase 6A.17 已证）
- Power 数据主要看 decode 阶段（吞吐和能效的核心场景）
- 如果想测 TTFT 能耗，可以扩展（暂不做）

### 为何提供 use_psutil_memory 选项？

- Jetson 是 unified memory，`torch.cuda.max_memory_allocated` 只算 CUDA 上下文
- 真实占用要用进程级 RSS（包括模型权重、KV、激活、Python 对象等）
- 默认 False 是为了**与 4090 历史数据可比**；要求真实数据时显式开启

## 与其他模块依赖

- `eval/profile_decode_v2.py`（原版）—— 复用 `_make_input` / `_stats` / `_sync` / `assert_single_gpu`
- `eval/power_monitor.py` —— PowerMonitor 上下文管理器
- `experiments/jetson/step6b1_jetson_grid.py` 等 —— 直接调用本函数

## 测试方法

### 1. 云上 smoke（mock 模式，无需 GPU）

```bash
cd /path/to/adaptive_kv_quant
source venv/bin/activate
python -c "
import sys; sys.path.insert(0, '.')
from eval.power_monitor import PowerMonitor
import time
with PowerMonitor(mock=True) as pm:
    time.sleep(1)
print(pm.metrics_dict())
"
```

### 2. 云上集成 smoke（实际跑 model.generate）

参考 `experiments/jetson/step6b1_jetson_grid.py --smoke` 模式。

### 3. Jetson 上首次运行

期望看到：
- `power_mode: tegrastats`（不是 mock）
- `mean_power_W` 在 15-50 W 区间
- `thermal_throttled: false`（首次跑，温度低）

## 已知限制

1. mock 模式下功率是常量 25W，能耗仅供 schema 测试
2. 同一 cell 多 ctx 时 PowerMonitor 重启 N 次（每 ctx 独立监控），开销低（< 1 sec）
3. 不监控 TTFT 阶段功率（如要扩展，把 PowerMonitor 移到外层 with）
4. Jetson 上 `torch.cuda.reset_peak_memory_stats` 与 unified memory 交互可能有边界情况，建议同时记录 psutil（todo：双轨记录）
