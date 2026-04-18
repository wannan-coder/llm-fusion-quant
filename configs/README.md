# configs/

存放各实验阶段的配置文件，所有脚本通过读取这里的 YAML 驱动，避免在代码里硬编码参数。

## 文件列表

| 文件 | 对应实验阶段 | 说明 |
|------|------------|------|
| `baseline.yaml` | Step 1：FP16 基线 | 模型路径、评测任务、profiling 参数 |
| `awq_w4.yaml` | Step 2a：仅 W4A16 | AWQ 量化参数（group_size、校准集） |
| `kivi_kv2.yaml` | Step 2b：仅 KV2 | KIVI 参数（k_bits、v_bits、residual_length） |
| `joint_w4kv2.yaml` | Step 4：联合融合 | 两套量化参数 + 融合 kernel 开关 |

## baseline.yaml 字段说明

### `model`
| 字段 | 类型 | 说明 |
|------|------|------|
| `path` | str | 模型本地路径，相对于项目根目录 |
| `dtype` | str | 推理精度：`float16` / `bfloat16` / `float32` |
| `device_map` | str | `auto` 让 accelerate 自动分配显存 |

### `evaluation.ppl`
| 字段 | 说明 |
|------|------|
| `seq_len` | 每段输入长度，设为 2048 对齐 GPTQ 论文 |
| `stride` | 等于 `seq_len` 时为非重叠分段（不等则为滑窗） |

### `evaluation.zeroshot`
任务名与 lm_eval 0.4.x 的 task 名对应：`piqa`、`hellaswag`、`lambada_openai`、`winogrande`。

### `evaluation.profiling`
| 字段 | 说明 |
|------|------|
| `context_lengths` | 分别对应 prefill 为主 / 中等 / 长上下文三档 |
| `generation_length` | decode 阶段生成 token 数，用于计算 tokens/s |
| `n_warmup` | 排除 CUDA kernel 首次编译的影响 |
| `n_runs` | 取均值减少噪声，建议 ≥ 5 |
