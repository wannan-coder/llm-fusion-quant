# quantization/

本目录存放**离线量化脚本**。量化是一次性操作：量化完成后，结果保存到 `models/` 目录，评测脚本每次直接加载量化模型。

---

## awq_quantize.py — AWQ W4A16 离线量化

### 作用

将 FP16 原始模型（`models/qwen2-7b`）量化为 W4A16 INT4 权重格式，保存到 `models/qwen2-7b-awq/`。

**整个过程分 4 步**：
1. 加载 FP16 模型（~14 GB VRAM）
2. 从 WikiText-2 train split 加载 128 条校准文本
3. 逐层执行 AWQ scale 搜索与量化（耗时 25–50 分钟）
4. 保存量化模型（~3.5–3.8 GB）到磁盘

### AWQ 方法简介

AWQ（Activation-aware Weight Quantization，Lin et al., MLSys 2024）是目前精度最好的 W4A16 量化方案之一。核心思想：

**观察**：权重量化误差中，约 1% 的"显著激活通道"贡献了绝大部分误差。

**方法**：对每个输入通道 $c$，在量化前乘以放大系数 $s_c$，量化后除以 $s_c$（恒等变换），使显著通道的量化误差更小：

$$\hat{W} = Q(W \cdot \text{diag}(s)) \cdot \text{diag}(s)^{-1}$$

$s_c$ 的选取与激活绝对均值成比例：

$$s_c \propto (\overline{|x_c|})^{\alpha}, \quad \alpha = 0.5$$

**推理时无额外开销**：$s$ 在量化完成后被吸收进前一层权重（一次 FP16 乘法），不增加推理路径上的计算量。

**核心量化公式**（非对称 INT4）：

$$Q(w) = \text{clamp}\!\left(\left\lfloor \frac{w}{\Delta} \right\rceil + z,\ 0,\ 15\right)$$

- $\Delta$（scale）= $(w_{max} - w_{min}) / 15$，每 `group_size=128` 个权重共享
- $z$（zero_point）= $-\text{round}(w_{min} / \Delta)$，非对称量化关键参数

### 输入

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--config` | `configs/awq.yaml` | 量化参数配置文件 |
| `--force` | False | 强制重新量化（默认检测到已有结果则跳过） |
| `--output` | `results/awq/quantize_info.json` | 量化信息 JSON 保存路径 |

**关键配置（来自 `configs/awq.yaml`）**：

| 参数 | 值 | 说明 |
|------|---|------|
| `bits` | 4 | INT4 权重，理论 4× 存储压缩 |
| `group_size` | 128 | 每组共享 scale/zero，AWQ 论文标准值 |
| `zero_point` | true | 非对称量化（Qwen2 权重分布非中心对称） |
| `version` | "GEMM" | 使用 GEMM kernel（通用，vs GEMV） |
| `calib_n_samples` | 128 | 校准样本数，AWQ 论文默认值 |

### 输出

| 文件 | 内容 |
|------|------|
| `models/qwen2-7b-awq/config.json` | 模型配置（含量化参数） |
| `models/qwen2-7b-awq/model.safetensors` | INT4 权重 + scale + zero_point |
| `models/qwen2-7b-awq/tokenizer_config.json` | tokenizer（与原模型相同） |
| `results/awq/quantize_info.json` | 耗时、显存、模型大小等记录 |

### 推荐运行方式

```bash
cd ~/research/adaptive_kv_quant
source venv/bin/activate
mkdir -p logs

# 后台运行（约 25–50 分钟），日志落盘
nohup python quantization/awq_quantize.py --config configs/awq.yaml \
    > logs/awq_quantize.log 2>&1 &

# 实时查看进度
tail -f logs/awq_quantize.log

# 若中途中断，重新运行会自动跳过（幂等）
# 强制重跑（覆盖已有结果）：
#   python quantization/awq_quantize.py --force
```

### 注意事项

1. **量化时间**：Qwen2-7B 有 28 层，每层独立搜索最优 scale，总耗时 25–50 分钟，请务必用 nohup 后台运行
2. **峰值显存**：量化过程与 FP16 推理相同（~14 GB），4× RTX 4090 无压力
3. **校准数据**：使用 WikiText-2 train split（与 PPL 评测的 test split 不重叠），本地已缓存于 `datasets_cache/`
4. **断点续传**：若 `models/qwen2-7b-awq/config.json` 已存在，脚本默认跳过量化，直接返回成功
5. **autoawq 弃用警告**：AutoAWQ 0.2.9 已宣布停止维护，但功能完整支持 Qwen2；脚本已屏蔽 DeprecationWarning

### 量化后模型大小估算

| 内容 | 大小 | 说明 |
|------|------|------|
| INT4 权重 | ~3.5 GB | 原 FP16 的 1/4 |
| Scale + zero_point | ~0.3 GB | 每 128 个权重 1 组，FP16 存储 |
| 总计 | **~3.8 GB** | 远小于 FP16 的 ~14 GB |

---

## 工具依赖

```
autoawq==0.2.9   # pip install autoawq（已在 venv 中安装）
datasets==4.8.4  # 加载校准数据
torch==2.6.0
transformers==5.5.0
```

---

## 与评测脚本的衔接

量化完成后，运行：

```bash
python experiments/step2_awq_eval.py --config configs/awq.yaml
```

评测脚本会加载 `models/qwen2-7b-awq/`，运行 Phase 1 相同的 14 个指标，并自动生成与 FP16 基线的对比表。
