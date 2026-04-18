# 量化算法库参考手册

本文档汇总 Step 2 及后续阶段需要用到的量化库：**AutoAWQ**（权重量化）和 **KIVI**（KV Cache 量化）。
基线（Step 1）不需要这两个库，可等基线跑通后再安装。

---

## 1. AutoAWQ — W4A16 权重量化

**GitHub**: https://github.com/casper-hansen/AutoAWQ  
**算法论文**: AWQ: Activation-aware Weight Quantization (MIT Han Lab)

### 1.1 安装

```bash
# 在项目 venv 中安装
pip install autoawq
# 如果上面版本和 CUDA 不匹配，用源码编译版：
pip install autoawq-kernels
```

### 1.2 核心 API

#### 量化（生成 INT4 权重 + scale/zero）

```python
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

model_path = "./models/qwen2-7b"
quant_path = "./models/qwen2-7b-w4"

quant_config = {
    "w_bit": 4,           # 权重比特数，固定为 4
    "q_group_size": 128,  # 分组量化 group size，Need.md 指定 128
    "zero_point": True,   # 使用 zero-point，精度更高
    "version": "GEMM",    # GEMM（通用）or Marlin（zero_point 必须=False）
}

model = AutoAWQForCausalLM.from_pretrained(model_path, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# 校准：Need.md 要求从 Pile 取 512 条样本
# calib_data 是 list[str]，可以直接传文本列表
model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_texts)

model.save_quantized(quant_path)
tokenizer.save_pretrained(quant_path)
```

#### 加载量化模型推理

```python
from awq import AutoAWQForCausalLM

model = AutoAWQForCausalLM.from_quantized(quant_path, fuse_layers=True)
# 之后的推理接口与 transformers 完全一致
```

### 1.3 关键参数说明

| 参数 | Need.md 设定 | 说明 |
|------|------------|------|
| `w_bit` | 4 | 固定 4-bit |
| `q_group_size` | 128 | 消融实验需对比 64 vs 128 |
| `zero_point` | True | False 才能用 Marlin kernel |
| `version` | GEMM | GEMV 仅支持 batch_size=1，GEMM 更通用 |
| `max_calib_samples` | 512 | Need.md 要求，默认 128 也够用 |

### 1.4 校准数据获取（Pile 子集）

```python
from datasets import load_dataset

pile = load_dataset("mit-han-lab/pile-val-backup", split="validation")
calib_texts = [pile[i]["text"] for i in range(512)]
```

> **注意**：Pile 数据集需要访问 HuggingFace，若网络受限可替换为本地文本。

### 1.5 Qwen2 支持情况

AutoAWQ 在 `awq/models/qwen2.py` 中有原生 Qwen2 支持，直接可用，无需额外 patch。

---

## 2. KIVI — KV Cache INT2 量化

**GitHub**: https://github.com/jy-yuan/KIVI  
**论文**: KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache (ICML 2024)

### 2.1 安装

```bash
# 先克隆（已在 ~/research/KIVI）
cd ~/research/KIVI
pip install -e .
cd quant && pip install -e .  # 安装 CUDA kernel（必须，否则无速度收益）
```

### 2.2 核心思路

- **Key Cache**：per-channel 量化（每个 head 的每个维度一个 scale），对 outlier 更鲁棒
- **Value Cache**：per-token 量化（每个 token 一个 scale）
- **Residual**：最近 `residual_length` 个 token 保留 FP16（通常 128），避免 causal 注意力最后几层精度崩溃
- 量化精度：INT2（2-bit），也支持 INT4

### 2.3 核心 API（以 LLaMA 为例）

```python
from models.llama_kivi import LlamaForCausalLM_KIVI
from transformers import LlamaConfig, AutoTokenizer
import torch

config = LlamaConfig.from_pretrained("meta-llama/Llama-2-7b-hf")
config.k_bits = 2              # Key Cache 量化比特
config.v_bits = 2              # Value Cache 量化比特
config.group_size = 128        # 量化 group size
config.residual_length = 128   # FP16 残差窗口长度，Need.md 默认值

model = LlamaForCausalLM_KIVI.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    config=config,
    torch_dtype=torch.float16,
    device_map="auto",
)
```

### 2.4 ⚠️ Qwen2 适配问题（重要！）

**KIVI 目前只支持 Llama 和 Mistral，没有 Qwen2 适配。**

这意味着 Step 2b（仅 KV2）和 Step 4（融合 kernel）需要自己实现 Qwen2-KIVI。

#### 适配方案

KIVI 的核心量化逻辑在以下两处：

1. **`models/llama_kivi.py`**：修改了 `LlamaAttention` 的 `forward`，在写 KV Cache 之前插入量化、读 KV Cache 之后插入反量化。
2. **`quant/qmodule.py`**：INT2/INT4 量化/反量化的 CUDA kernel 封装。

适配步骤：
1. 参考 `models/llama_kivi.py` 的改动，对 `transformers` 中的 `Qwen2Attention` 做相同修改
2. 新建 `models_patched/qwen2_kivi.py`（已规划在项目架构中）
3. `quant/qmodule.py` 的 CUDA kernel 是架构无关的，可以直接复用

参考文件（已在本机）：
- `~/research/KIVI/models/llama_kivi.py`
- `~/research/KIVI/quant/qmodule.py`

### 2.5 关键参数说明（Need.md 设定）

| 参数 | Need.md 设定 | 消融实验范围 |
|------|------------|------------|
| `k_bits` | 2 | 固定 |
| `v_bits` | 2 | 固定 |
| `group_size` | 128 | 固定 |
| `residual_length` | 128 | 消融：{64, 128, 256} |

---

## 3. 两者结合的关键冲突

### 3.1 数据布局冲突

| 量化方案 | Weight 格式 | KV Cache 格式 |
|---------|------------|--------------|
| AWQ W4 | INT4，`[out, in/2]` 打包，带 group scale/zero | — |
| KIVI KV2 | — | K: INT2 per-channel，V: INT2 per-token |

联合部署时，同一个 Attention layer 中：
- QKV projection 的权重是 INT4（AWQ）
- 历史 KV Cache 是 INT2（KIVI）
- 当前 token 的 Q/K/V 是 FP16（激活值不量化）

### 3.2 朴素叠加 vs 融合的区别

**朴素叠加（Step 3，对照组）**：
```
INT4 weight → 反量化→FP16 → QKV GEMM → FP16 KV → INT2压缩→存Cache
                                                  ↑ 多一次 FP16→INT2 访存
读取时：INT2 KV → 反量化→FP16 → Attention
                           ↑ 多一次 INT2→FP16 访存
```

**融合 Kernel（Step 4，贡献点）**：
```
在单个 Triton kernel 的 shared memory 内：
  INT4 tile 解包 + INT2 KV tile 反量化 + GEMM/Attention 计算
  → 只有一次 HBM 读写
```

### 3.3 安装顺序建议

```bash
# Step 1 基线（现在）：不需要额外安装
python experiments/step1_fp16_baseline.py

# Step 2a 之前：安装 AutoAWQ
pip install autoawq

# Step 2b 之前：安装 KIVI CUDA kernel
cd ~/research/KIVI/quant && pip install -e .

# Step 4 之前：需要 Triton（已安装 3.2.0，直接可用）
```

---

## 4. 参考资源

- AutoAWQ 文档与示例：https://github.com/casper-hansen/AutoAWQ/blob/main/docs/examples.md
- KIVI 论文：https://arxiv.org/abs/2402.02750
- KIVI GitHub：https://github.com/jy-yuan/KIVI
- Triton 教程（用于写融合 kernel）：https://triton-lang.org/main/getting-started/tutorials/index.html
- ZeroQuant（内核融合参考）：https://arxiv.org/abs/2206.01861
