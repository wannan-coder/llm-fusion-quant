# Adaptive KV Quantization 项目

## 项目概述

本项目实现自适应 KV 缓存量化技术，用于优化大语言模型的推理性能。

## 项目阶段

### Phase 1: Baseline (基线实现)
- 目录: `phase1_baseline/`
- 实现标准的 KV 缓存机制
- 建立性能基线

### Phase 2: Sensitivity Analysis (敏感度分析)
- 目录: `phase2_sensitivity/`
- 分析不同层、不同头的量化敏感度
- 生成敏感度热力图

### Phase 3: Bit Assignment (比特分配)
- 目录: `phase3_assignment/`
- 基于敏感度分析结果分配量化比特
- 优化量化策略

### Phase 4: KV Implementation (KV 缓存实现)
- 目录: `phase4_kv_impl/`
- 实现自定义 CUDA kernel (使用 Triton)
- 优化内存访问模式

### Phase 5: Evaluation (评估)
- 目录: `phase5_eval/`
- 使用 lm-eval 进行零样本评测
- 性能和准确率对比

## 快速开始

### 1. 激活虚拟环境
```bash
cd ~/research/adaptive_kv_quant
source venv/bin/activate
```

### 2. 验证安装
```bash
# 检查 PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# 检查 transformers
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"

# 检查模型
ls -lh models/qwen2-7b/
```

### 3. 加载模型（示例）
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "./models/qwen2-7b"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    trust_remote_code=True
)

# 测试推理
inputs = tokenizer("你好，请介绍一下自己。", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_length=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## 配置管理

配置文件存放在 `configs/` 目录下。示例配置：

```yaml
# configs/quant_config.yaml
model:
  name: "Qwen2-7B"
  path: "./models/qwen2-7b"

quantization:
  bits: [2, 3, 4, 8]  # 支持的量化比特数
  calibration_samples: 128
  
evaluation:
  tasks: ["mmlu", "ceval", "hellaswag"]
  batch_size: 8
```

## 结果输出

- **比特配置**: `results/bit_configs/`
- **评测结果**: `results/eval_results/`

## 开发工具

### Triton 自定义 Kernel
```python
import triton
import triton.language as tl

@triton.jit
def quantize_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # 自定义量化 kernel
    pass
```

### 敏感度分析
```python
import matplotlib.pyplot as plt
import numpy as np

# 生成热力图
def plot_sensitivity_heatmap(sensitivities, save_path):
    plt.figure(figsize=(12, 8))
    plt.imshow(sensitivities, cmap='hot', interpolation='nearest')
    plt.colorbar(label='Sensitivity')
    plt.xlabel('Attention Head')
    plt.ylabel('Layer')
    plt.title('KV Cache Quantization Sensitivity')
    plt.savefig(save_path)
```

## 注意事项

1. **CUDA 要求**: 需要 CUDA 12.1 或更高版本
2. **显存需求**: Qwen2-7B 模型推理至少需要 16GB 显存
3. **量化精度**: 量化可能会影响模型准确率，需要权衡性能和精度

## 参考资料

- [Qwen2 模型文档](https://huggingface.co/Qwen/Qwen2-7B)
- [Triton 教程](https://triton-lang.org/main/getting-started/tutorials/index.html)
- [lm-eval 框架](https://github.com/EleutherAI/lm-evaluation-harness)

## 许可证

请遵守 Qwen2 模型的使用许可。
