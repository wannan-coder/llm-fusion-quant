# `eval/power_monitor.py` 模块说明

## 作用

Jetson AGX Orin 64GB 功率 / 能耗采样器。在 benchmark 期间并行采集 GPU + CPU + DRAM 功率，计算总能耗 J 与温度热降频检测。

**有 mock 模式**：云上服务器（无 tegrastats）也能跑通整条流程，方便 smoke test。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `interval_ms` | 100 | tegrastats 采样间隔（毫秒），太小会增加 CPU 开销 |
| `mock` | `None` (auto) | True 强制 mock；False 强制真实；None 自动（无 tegrastats 时 mock） |
| `thermal_throttle_threshold_C` | 85.0 | SOC/GPU 温度超过此值标记为 thermal_throttled |

## 输出

调用 `get_metrics()` 或 `metrics_dict()` 返回：

| 字段 | 类型 | 说明 |
|---|---|---|
| `n_samples` | int | 总采样次数 |
| `duration_s` | float | 总监控时长（秒） |
| `mean_power_W` | float | 平均功率（W） |
| `p50_power_W` | float | 中位功率 |
| `p95_power_W` | float | p95 功率 |
| `max_power_W` | float | 峰值功率 |
| `total_energy_J` | float | 总能耗（焦耳）= mean_power × duration |
| `max_soc_temp_C` | float | SOC 最高温度 |
| `max_gpu_temp_C` | float | GPU 最高温度 |
| `thermal_throttled` | bool | 是否触发降频阈值 |
| `mode` | str | "tegrastats" \| "mock" \| "jetson-stats" |

## 用法

### 1. Context manager（推荐）

```python
from eval.power_monitor import PowerMonitor

with PowerMonitor(interval_ms=100) as pm:
    # 你的 benchmark 代码
    run_benchmark()

metrics = pm.metrics_dict()
print(f"平均功率 {metrics['mean_power_W']:.1f} W, 总能耗 {metrics['total_energy_J']:.1f} J")
```

### 2. CLI 单跑（验证 tegrastats 可用）

```bash
# 监控 5 秒
python eval/power_monitor.py --seconds 5 --interval_ms 100

# 强制 mock 模式（云上测试）
python eval/power_monitor.py --seconds 5 --mock
```

输出：

```json
{
  "n_samples": 50,
  "duration_s": 4.92,
  "mean_power_W": 25.0,
  ...
  "mode": "mock"
}
```

## 何时使用

- ✅ Jetson 上跑 system bench 时（**Phase 6B 全 stages 都用**）
- ✅ 云上 smoke test（验证下游 driver 集成 power 字段没问题）
- ❌ 不适合 RTX 4090（tegrastats 不存在，且需要 nvml 才能取功率，本模块只做 Jetson）

## 设计决策

### 为何不用 nvidia-smi？

- Jetson 上没有 nvidia-smi（NVIDIA Tegra 架构）
- tegrastats 是 Jetson 平台的官方工具

### 为何不用 jetson_stats Python 库？

- jetson_stats 需要 sudo 安装，且要 user 在 video 组
- tegrastats 是 JetPack 自带，零依赖
- 如果 tegrastats 不可用，本模块 fallback 到 mock；jetson_stats 是可选的备选数据源（暂未实现）

### 为何用 threading 而不是 asyncio？

- subprocess.Popen + 阻塞 readline 用 threading 最直接
- 主线程跑 benchmark，监控线程独立采样
- `__exit__` 时 stop event + join 确保安全终止

## 兼容性

| 平台 | 是否工作 | 模式 |
|---|---|---|
| Jetson AGX Orin（JetPack 5.x/6.x）| ✅ | tegrastats |
| Jetson Xavier / Nano | ✅ 应该可以 | tegrastats |
| 云端 RTX 4090 / A100 | ✅ smoke only | mock（功率写常量 25W）|
| Mac / Windows | ✅ smoke only | mock |

## 已知限制

1. **mock 模式下功率是常量 25W**，能耗值仅供下游 schema 测试，**不是真实数据**
2. tegrastats 不同 JetPack 版本输出格式略有差异，本模块只 parse 主流字段（VDD_GPU_SOC / VDD_CPU_CV / VDD_DDR + POM_5V 系列）。如果输出新格式，正则需要扩展
3. 采样间隔 100ms 是默认值，再短会有 CPU 开销，再长会损失瞬态功率信息
4. 温度 thermal_throttled 只是阈值标记，不会自动暂停 benchmark（由调用者决定）

## 与其他模块依赖

- `eval/profile_decode_v2_jetson.py` —— 集成 PowerMonitor 到 system bench
- `experiments/jetson/step6b1_jetson_grid.py` 等 —— 通过 profile_decode_v2_jetson 间接使用

## 测试方法

```bash
# 1. 云上验证 mock 模式
python eval/power_monitor.py --mock --seconds 3

# 2. Jetson 上验证 tegrastats 模式
python eval/power_monitor.py --seconds 3
# 应该看到 mode=tegrastats，mean_power_W 在 15-50 W 区间

# 3. 集成测试（假装跑 benchmark）
python -c "
from eval.power_monitor import PowerMonitor
import time
with PowerMonitor(mock=True) as pm:
    time.sleep(2)
print(pm.metrics_dict())
"
```
