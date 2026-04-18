# utils/

通用工具函数，供 `eval/` 和 `experiments/` 中的脚本 import。

---

## gpu_utils.py — GPU 显存管理

### 作用
统一管理多卡显存分配策略，防止模型加载或推理时 OOM。
所有加载大模型的地方都应调用 `get_max_memory()`，而不是硬编码显存大小。

### 核心函数

#### `get_max_memory(reserve_gb=3.0) -> dict`

| 参数 | 默认 | 说明 |
|------|------|------|
| `reserve_gb` | 3.0 | 每张 GPU 预留的空闲 GB 缓冲 |

**返回**：传给 `from_pretrained(max_memory=...)` 的字典，例如：
```python
{0: "20GiB", 1: "20GiB", 2: "20GiB", 3: "19GiB"}
```

**策略**：`usable = min(total - reserve, free - 1GB)`
- 既不超过总显存减去预留值
- 也不吃光当前空闲显存（防止其他进程已占用时出问题）

**典型用法**：
```python
from utils.gpu_utils import get_max_memory

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    max_memory=get_max_memory(reserve_gb=3.0),  # 每卡留 3GB 缓冲
)
```

#### `print_gpu_summary()`
打印所有 GPU 当前显存状态，用于调试时快速确认显存分布。

#### `get_memory_snapshot(device=None) -> dict`
返回当前显存快照（分配量、峰值等），可保存到结果 JSON 文件中。

#### `is_oom_error(e) -> bool`
判断一个 `RuntimeError` 是否是 CUDA OOM，用于 try/except 中精准捕获。

### 为什么需要这个模块

- `device_map="auto"` 默认把尽可能多的层塞进 GPU 0，不留缓冲，换设备时容易 OOM
- `max_memory` 参数告诉 accelerate 每张卡最多用多少，超出部分自动溢出到下一张卡或 CPU
- `reserve_gb=3.0` 是保守估计：KV Cache（4096 token 约 1.5GB）+ 激活值 + 梯度（推理无梯度，但 PyTorch 的内存分配器会预留） = 约 2-3GB

### 参数调优建议

| 场景 | `reserve_gb` 建议值 |
|------|-------------------|
| 7B 模型推理，单卡 24GB | 3.0（安全） |
| 7B 模型推理，单卡 16GB（紧张） | 2.0 |
| 13B+ 模型或训练场景 | 5.0+ |
| 已知其他进程占用显存 | 当前占用 + 2GB |

---

## run_utils.py — 实验目录自动命名

每次运行自动生成带时间戳的、有辨识性的输出目录，避免不同轮次的结果互相覆盖。

### `make_run_dir(prefix, gpu_mode="multi", base="results") -> str`

| 参数 | 说明 |
| --- | --- |
| `prefix` | 实验前缀，如 `"fp16_qwen2-7b"`、`"awq_w4g128"` |
| `gpu_mode` | `"single"` 或 `"multi"` |
| `base` | 结果根目录，默认 `"results"` |

**返回**：`"{base}/{prefix}_{gpu_mode}_{YYYYMMDD_HHMM}"`

**典型用法**：

```python
from utils.run_utils import make_run_dir

# FP16 单卡 → results/fp16_qwen2-7b_single_20260418_1430
out_dir = make_run_dir("fp16_qwen2-7b", gpu_mode="single")

# AWQ 单卡 → results/awq_w4g128_single_20260418_1430
out_dir = make_run_dir("awq_w4g128", gpu_mode="single")
```

### 历史结果保留原则

- 每次运行（含重跑、参数调整）都生成新目录，旧目录原地保留
- 明确指定 `--output_dir` 可覆盖此行为（用于精确控制路径）
- 详见 `results/README.md`
