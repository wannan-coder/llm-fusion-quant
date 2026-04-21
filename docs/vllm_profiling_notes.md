# vLLM Profiling 实验记录

> 记录引入 vLLM 推理后端时遇到的问题与解决方案。
> 对应模块：`eval/profile_vllm.py`
> 调用入口：`experiments/step1_fp16_baseline.py --use_vllm`
>            `experiments/step2_awq_eval.py --use_vllm`

---

## 背景：为什么切换到 vLLM

HuggingFace `model.generate()` 实测显示 AWQ 比 FP16 慢 27–31%（见 `docs/awq_single_gpu_notes.md` 问题 D），
根本原因是 AutoAWQ 的 `WQLinear_GEMM` kernel 在 on-the-fly INT4 反量化时开销大于带宽节省。

vLLM 在 Ada/Ampere GPU（RTX 4090）上为 AWQ W4A16 提供 **Marlin kernel**，
该 kernel 专门针对 INT4 权重的 memory-bandwidth-bound decode 优化，预期加速 2–4×。

同时 vLLM 对 FP16 使用 PagedAttention + cuBLAS，比 HF 的标准 generate 更接近生产部署性能。

## 安装

```bash
source venv/bin/activate
pip install vllm --ignore-installed sympy
```

安装过程中遇到的问题记录如下。

---

## 已记录的问题

### 问题 A：`pip install vllm` 因 sympy 文件缺失失败

**现象**：

```text
ERROR: Could not install packages due to an OSError:
[Errno 2] No such file or directory: '.../venv/bin/isympy'
```

**根因**：venv 中已有一个损坏的 `sympy 1.13.1` 安装（`isympy` 入口文件丢失），
pip 尝试卸载时找不到文件，安装中断。

**解决方案**：绕过 sympy 的卸载，让 pip 直接覆盖安装：

```bash
pip install vllm --ignore-installed sympy
```

vLLM 最终安装版本：**0.19.1**（torch 2.10.0）。

**副作用**：安装后 torch 版本从 2.6.0 更新到 2.10.0。
需确认现有依赖（transformers、autoawq 等）与 torch 2.10.0 兼容。

---

### 问题 B：vLLM 不接受 `device_map="cuda:0"`（与 AutoAWQ 同类问题）

**现象**（预期，尚未触发）：vLLM 使用自己的内存管理，不接受 HF 风格的 `device_map` 参数。
改为 `tensor_parallel_size=1` 实现单卡约束。

**解决方案**：`profile_vllm.py` 使用 `tensor_parallel_size` 而非 `device_map`。

---

### 问题 C：`RequestMetrics` 在 vLLM 0.19.1 中被重命名

**现象**：

```python
from vllm.outputs import RequestMetrics  # ImportError
```

**根因**：vLLM 0.19.1 中 metrics 类名改为 `RequestStateStats`，并通过 `RequestOutput.metrics` 字段暴露，
`first_token_latency` 字段直接在 `RequestStateStats` 上。

**解决方案**：`profile_vllm.py` 通过 `output.metrics.first_token_latency` 读取 TTFT，
并在 metrics 为 None 或字段缺失时回退到 wall-clock 测量：

```python
if out.metrics and hasattr(out.metrics, "first_token_latency") \
        and out.metrics.first_token_latency is not None:
    ttft_list.append(out.metrics.first_token_latency * 1000)
else:
    # wall-clock 回退
    t0 = time.perf_counter()
    llm.generate(prompt, sp_one, use_tqdm=False)
    ttft_list.append((time.perf_counter() - t0) * 1000)
```

---

### 问题 D：vLLM AWQ 量化自动检测依赖 `config.json` 中的 `quantization_config`

**现象**（调查结论，非错误）：
vLLM 不需要手动传 `quantization="awq"` 参数，会自动从 `config.json` 读取：

```json
"quantization_config": {
  "bits": 4,
  "group_size": 128,
  "quant_method": "awq",
  "version": "gemm",
  "zero_point": true
}
```

因此 `profile_vllm.py` 中对 FP16 和 AWQ 使用完全相同的调用接口，
vLLM 内部自动区分并选择对应 kernel（AWQ → Marlin，FP16 → cuBLAS）。

**不需要** 在调用时区分模型类型，直接传 `model_path` 即可。

---

### 问题 E：flash_attn ABI 不兼容（已解决）

**现象**：首次安装 vLLM 后，EngineCore 进程启动失败：

```text
ImportError: flash_attn_2_cuda.cpython-313-x86_64-linux-gnu.so: undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_ib
```

**根因**：

- vLLM 安装时将 torch 从 2.6.0 升级到 2.10.0
- 旧版 `flash_attn 2.8.3` 是针对 torch 2.6.0 ABI 编译的 `.so` 文件
- vLLM EngineCore 以 `spawn` 方式启动独立进程；vLLM 的 `rotary_embedding/common.py` 在加载模型时检测到 flash_attn 存在，尝试 import 触发 ABI 错误

**解决方案**：卸载外部 flash_attn（vLLM 已内置自己的 `vllm_flash_attn`，CUDA 平台无需外部 flash_attn）：

```bash
source venv/bin/activate
pip uninstall flash-attn -y
```

卸载后 vLLM 使用内置的 `vllm_flash_attn`（FlashAttention v2），正常初始化。

**验证**：

```python
# vLLM 初始化日志应显示：
# Using FLASH_ATTN attention backend
# Using FlashAttention version 2
```

---

## 运行命令

```bash
cd ~/research/adaptive_kv_quant && source venv/bin/activate
mkdir -p logs

# FP16 单卡 vLLM profiling
nohup python experiments/step1_fp16_baseline.py \
    --single_gpu --skip_ppl --skip_zeroshot --use_vllm \
    > logs/fp16_single_vllm.log 2>&1 & echo "PID: $!"

# AWQ 单卡 vLLM profiling（推荐，Marlin kernel）
nohup python experiments/step2_awq_eval.py \
    --single_gpu --skip_ppl --skip_zeroshot --use_vllm \
    > logs/awq_single_vllm.log 2>&1 & echo "PID: $!"
```

结果目录自动命名：
- FP16 vLLM：`results/fp16_qwen2-7b_single_vllm_YYYYMMDD_HHMM/`
- AWQ vLLM：`results/awq_w4g128_single_vllm_YYYYMMDD_HHMM/`

---

## 实测结果（2026-04-21，修正版）

修正了 Problem E（dummy prompt 改用真实文本，所有 ctx 均稳定生成 128 tokens）。

| 指标 | FP16 HF | AWQ HF | FP16 vLLM | AWQ vLLM |
| --- | --- | --- | --- | --- |
| decode tps（512 ctx） | 55.5 | 38.5 | **65.51** | **175.68** |
| decode tps（2048 ctx） | 51.6 | 37.9 | **65.29** | **174.09** |
| decode tps（4096 ctx） | 46.6 | — | **64.63** | **169.30** |
| TTFT（512 ctx） | 51.7 ms | 141.4 ms | **20.2 ms** | **10.0 ms** |
| TTFT（2048 ctx） | 107.5 ms | — | **25.9 ms** | **12.3 ms** |
| TTFT（4096 ctx） | 203.8 ms | — | **30.4 ms** | **19.5 ms** |
| 权重显存 | 14.3 GB | 5.5 GB | 14.27 GB | **5.23 GB** |
| KV cache 容量 | — | — | 107K tokens | **275K tokens** |

### 关键加速比（AWQ vLLM vs FP16 vLLM）

| ctx | decode tps 提升 | TTFT 提升 |
|---|---|---|
| 512 | **2.68×** | **−50%** |
| 2048 | **2.67×** | **−52%** |
| 4096 | **2.62×** | **−36%** |

结果目录（修正版）：
- FP16 vLLM：`results/fp16_qwen2-7b_single_vllm_20260421_1313/`
- AWQ vLLM：`results/awq_w4g128_single_vllm_20260421_1315/`

---

## 问题 E：ctx=4096 仅生成少量 tokens

**现象**：AWQ vLLM（和 AWQ HF）在 ctx=4096 时仅生成 6 tokens，而非预期的 128。

**根因**：dummy prompt 全为 padding token（`pad_id` 重复 4096 次），Qwen2 tokenizer 的 pad token 与 EOS token 相同（`<|endoftext|>`），导致模型看到的输入本质上是 4096 个 EOS token，prefill 结束后立即预测 EOS 输出。

**影响**：仅影响 benchmark 下的 dummy prompt。真实 prompt 不受影响。tps 数值（200+）因样本过少（6 tokens）可信度较低。

**解决方向**：使用真实文本 token 构建 dummy prompt（如重复某个常见句子），而非 pad token。
