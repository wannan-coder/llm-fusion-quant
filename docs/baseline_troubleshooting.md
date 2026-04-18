# 阶段一基线：环境问题与 Bug 修复记录

> 这份文档记录了从零搭建到成功跑完 FP16 基线的过程中，遇到的所有真实问题及其根因和解法。  
> 目的：你在新设备上重跑实验时，可以直接翻这份文档，避免重踩同样的坑。

---

## 一、确认当前环境

本次基线在以下环境下跑通，供你对照：

| 项目 | 值 |
|------|---|
| GPU | 4× NVIDIA RTX 4090（每张 23.5 GB VRAM） |
| CUDA | 12.4 |
| PyTorch | 2.6.0+cu124 |
| Triton | 3.2.0（已预装，Triton kernel 依赖） |
| Python | 3.12 |
| transformers | 4.x（支持 Qwen2） |
| lm_eval | 0.4.x |
| 虚拟环境路径 | `~/research/adaptive_kv_quant/venv` |
| 模型路径 | `~/research/adaptive_kv_quant/models/qwen2-7b` |

---

## 二、已修复的 Bug（按严重程度排序）

---

### Bug 1：lm_eval model_args 传入 max_memory 导致参数解析崩溃

**现象**

```
TypeError: Qwen2ForCausalLM.__init__() got an unexpected keyword argument ' "1": "20GiB"'
```

**根因**

lm_eval 0.4.x 的 `model_args` 参数是一个逗号分隔的 `key=value` 字符串，例如：
```
pretrained=./models/qwen2-7b,dtype=float16,device_map=auto
```
原始代码尝试把 `max_memory` 的 JSON 字典也拼进去：
```
max_memory={"0": "20GiB", "1": "20GiB", "2": "20GiB", "3": "17GiB"}
```
但 JSON 里的逗号和 model_args 的分隔符冲突，lm_eval 把整个字符串在每个逗号处断开，把 `"1": "20GiB"` 当作一个独立的参数名传给模型构造函数，从而报错。

**修复**

从 model_args 中完全去掉 max_memory，只保留 `device_map=auto`：

```python
# eval/run_zeroshot.py
model_args = (
    f"pretrained={model_path},"
    f"dtype={dtype},"
    f"trust_remote_code=True,"
    f"device_map=auto"       # <-- 不要加 max_memory
)
```

**为什么不传 max_memory 也没问题**

Qwen2-7B FP16 约占 14-16 GB，单张 RTX 4090（23.5 GB）完全放得下。`device_map=auto` 会优先塞到一张 GPU，显存够就不会拆分。如果你的 GPU 只有 16 GB，见下方迁移指引。

**教训**：向 lm_eval 传复杂 Python 对象（dict、list）时，必须查 lm_eval 文档确认支持的传参格式，不能直接拼字符串。

---

### Bug 2：profile_memory.py 中 generate 收到 attention_mask 警告，且可能影响结果

**现象**

```
The attention mask and the pad token id were not set.
As a consequence, you may observe unexpected behavior.
```
每次 generate 调用都打印一次，10 次 warmup + 10 次正式测量共打印 ~20 条，干扰日志。更重要的是，不传 attention_mask 的情况下，某些模型的 padding 处理可能不正确，影响时间测量的稳定性。

**根因**

`_make_input()` 最初只返回 `input_ids`，`attention_mask` 没有传给 `model.generate()`。Qwen2 tokenizer 没有 pad_token_id，transformers 会发出上述警告。

**修复**

`_make_input()` 同时生成并返回全 1 的 `attention_mask`，在 `model()` 和 `model.generate()` 两处都传入：

```python
# eval/profile_memory.py
def _make_input(tokenizer, length: int, device: torch.device):
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    input_ids      = torch.full((1, length), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.ones((1, length),          dtype=torch.long, device=device)
    return input_ids, attention_mask

# 调用处
input_ids, attention_mask = _make_input(tokenizer, ctx_len, device)
_ = model(input_ids, attention_mask=attention_mask)
_ = model.generate(input_ids, attention_mask=attention_mask, ...)
```

---

### Bug 3：峰值显存只统计了 GPU 0，漏掉其他卡

**现象**

报告的 `peak_memory_mb` 明显偏小（只有约 3-4 GB），而模型实际上分布在 4 张 GPU 上，理论上总显存应在 14-16 GB。

**根因**

```python
# 错误写法：只读 GPU 0
peak_bytes = torch.cuda.max_memory_allocated()
```
`max_memory_allocated()` 不传参数时，默认返回当前设备（通常是 GPU 0）的峰值。当 `device_map="auto"` 将模型分布到多卡时，每张卡只存一部分权重，所以任何单卡的值都是不完整的。

**修复**

```python
# 正确写法：对所有 GPU 求和
peak_bytes = sum(
    torch.cuda.max_memory_allocated(i)
    for i in range(torch.cuda.device_count())
)
entry["peak_memory_mb"] = round(peak_bytes / 1024**2, 1)
```

**影响**：单 GPU 环境下两种写法结果相同，只有多 GPU 分布式情况下才有差异。如果你迁移到单卡设备，两种写法等价。

---

### Bug 4：PPL 计算中未正确处理 OOM 异常，导致整个评测崩溃

**现象**（潜在风险，并非实际触发）

在 context 很长或 GPU 显存偏小的设备上，某个 chunk 的 forward 可能 OOM，如果不做处理，异常会向上传播，整个 PPL 评测直接崩溃，之前计算的 chunk 结果全部丢失。

**修复**

每个 chunk 用 try/except 包裹，OOM 时跳过该 chunk 并 `empty_cache()`，不影响其余 chunk：

```python
try:
    with torch.no_grad():
        out = model(chunk, labels=labels)
    nlls.append(out.loss.item() * target_len)
except RuntimeError as e:
    if is_oom_error(e):
        logger.warning(f"OOM at chunk begin={begin}, 跳过此 chunk")
        torch.cuda.empty_cache()
        skipped += 1
        continue
    raise  # 非 OOM 错误正常抛出
```

同样的保护逻辑也加在了 `profile_memory.py` 的每个 context_length 档位上。

---

### Bug 5：各评测阶段之间显存未释放，导致后续阶段 OOM

**现象**（潜在风险）

如果 PPL 评测完成后不释放模型，直接加载第二个模型实例（profiling 阶段），两个模型同时驻留显存，超过 GPU 容量，OOM。

**修复**

`step1_fp16_baseline.py` 在每个评测阶段结束后显式释放模型：

```python
def release_model(model):
    del model
    torch.cuda.empty_cache()
```

PPL 和 Profiling 分别加载和释放模型。zero-shot 由 lm_eval 内部管理，不共享模型对象。

---

## 三、环境设置检查清单

每次在新设备或重新跑实验前，逐项确认：

### 3.1 激活虚拟环境（含版本锁定）

```bash
cd ~/research/adaptive_kv_quant
source venv/bin/activate
python --version   # 应显示 3.12.x 或 3.13.x
```

**如果 venv 不存在，需要重建（必须按顺序执行）：**

```bash
# 第一步：建 venv
python3 -m venv venv
source venv/bin/activate

# 第二步：安装 torch（CUDA 版本号必须和服务器匹配）
# 查看服务器 CUDA 版本：nvidia-smi | grep "CUDA Version"
# CUDA 12.4（本机）：
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124
# CUDA 12.1：把上方 cu124 改成 cu121
# CUDA 11.8：把上方 cu124 改成 cu118

# 第三步：安装其余依赖（锁定版本，避免兼容性问题）
pip install -r requirements-pinned.txt
```

**为什么要用 requirements-pinned.txt 而不是 requirements.txt？**

`requirements.txt` 里写的是 `>=` 宽松约束，pip 会安装最新版。但：

- `transformers` 升级后 Qwen2 模型接口可能变化，导致加载失败或结果不同
- `lm_eval` 0.4.x 和 0.3.x 任务名、评分方式有差异，数字不可互比
- `torch` minor 版本升级可能改变默认数值精度行为

使用 `requirements-pinned.txt` 可以精确复现本次实验的版本组合。如果你想使用更新版本，建议先在新版本下跑一遍 FP16 基线确认数字一致，再升级。

**安装慢？使用国内镜像（对 torch 以外的包有效）：**

```bash
pip install -r requirements-pinned.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

注意：torch 必须从 PyTorch 官方 index（download.pytorch.org）安装，PyPI 镜像上没有带 CUDA 后缀的版本。若 download.pytorch.org 访问慢，可以：

```bash
# 方案 A：先测网速，确认官方源可访问
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 --dry-run

# 方案 B：从国内已有镜像下载（如果镜像站有同步）
pip install torch==2.6.0 --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/
# 或
pip install torch==2.6.0 --index-url https://mirrors.aliyun.com/pytorch-wheels/cu124/
```

### 3.2 确认 GPU 可见

```bash
nvidia-smi              # 确认 GPU 数量和显存
python -c "import torch; print(torch.cuda.device_count(), torch.version.cuda)"
```

### 3.3 下载并确认模型文件完整

模型存放在项目目录下：`./models/qwen2-7b/`（15 GB，4 个 safetensors shard）。

**确认是否已存在：**

```bash
ls -lh models/qwen2-7b/
# 应包含：model-00001-of-00004.safetensors 到 00004
# 以及 config.json、tokenizer.json、tokenizer_config.json 等
du -sh models/qwen2-7b/   # 正常约 15 GB
```

**如果模型不存在，需要下载（后台运行，日志落盘）：**

```bash
mkdir -p logs
# 正常网络（HuggingFace 可访问）：
nohup python scripts/download_model.py > logs/download_model.log 2>&1 &
echo "下载进程 PID: $!"
tail -f logs/download_model.log   # 实时查看进度（Ctrl+C 退出 tail，下载继续）
```

#### 网络不好 / 无法访问 HuggingFace：使用国内镜像 hf-mirror.com

```bash
mkdir -p logs
HF_ENDPOINT=https://hf-mirror.com \
nohup python scripts/download_model.py > logs/download_model.log 2>&1 &
echo "下载进程 PID: $!"
```

**断点续传**：下载中途断了直接重新运行以上命令，`snapshot_download` 会自动跳过已下载的文件。

#### 完全离线（无任何网络）：从旧机器复制

```bash
# 在旧机器上打包
tar -czf qwen2-7b.tar.gz -C ~/research/adaptive_kv_quant/models qwen2-7b
# 传输到新机器（scp / rsync）
scp qwen2-7b.tar.gz user@new-server:~/research/adaptive_kv_quant/models/
# 在新机器上解压
cd ~/research/adaptive_kv_quant/models && tar -xzf qwen2-7b.tar.gz
```

下载预计耗时（受网速影响，15 GB）：

| 网速 | 估算时间 |
|------|---------|
| 100 Mbps | ~20 分钟 |
| 10 Mbps | ~3.5 小时 |
| 1 Mbps | ~35 小时（建议先压缩传输或用其他方式） |

### 3.4 下载并确认数据集可用

数据集缓存在 **项目目录内**：`./datasets_cache/`（约 177 MB）。  
路径由 `run_ppl.py`、`run_zeroshot.py`、`download_datasets.py` 在启动时自动设置，无需手动配置。

**确认是否已缓存：**

```bash
ls datasets_cache/
# 应有：wikitext、baber___piqa、Rowan___hellaswag、EleutherAI___lambada_openai、allenai___winogrande
du -sh datasets_cache/   # 正常约 177 MB
```

**如果缓存不存在，需要下载（后台运行，日志落盘）：**

```bash
mkdir -p logs
# 正常网络：
nohup python scripts/download_datasets.py > logs/download_datasets.log 2>&1 &
echo "下载进程 PID: $!"
tail -f logs/download_datasets.log

# 网络慢 / HuggingFace 被屏蔽，使用镜像：
HF_ENDPOINT=https://hf-mirror.com \
nohup python scripts/download_datasets.py > logs/download_datasets.log 2>&1 &
```

下载完成后数据集保存到 `./datasets_cache/`（项目内），后续实验无需再联网。

#### 完全离线：从旧机器复制缓存目录

数据集现在在项目内，和代码一起打包即可：

```bash
# 在旧机器上打包（177 MB，很快）
tar -czf datasets_cache.tar.gz datasets_cache/
scp datasets_cache.tar.gz user@new-server:~/research/adaptive_kv_quant/
# 在新机器上解压
cd ~/research/adaptive_kv_quant && tar -xzf datasets_cache.tar.gz
```

**设置离线模式（数据集已到位后，防止代码意外联网）：**

```bash
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# 或者写入 venv 的激活脚本，每次 activate 自动生效：
echo 'export HF_DATASETS_OFFLINE=1' >> venv/bin/activate
echo 'export TRANSFORMERS_OFFLINE=1' >> venv/bin/activate
```

---

## 四、迁移到其他设备的注意事项

### 4.1 单张 24 GB GPU（如 A100-24G、RTX 3090/4090）

与本次实验环境最接近，代码无需修改，直接跑：

```bash
python experiments/step1_fp16_baseline.py
```

`device_map="auto"` 会自动把模型放到单张 GPU 上。
峰值显存统计代码（对所有 GPU 求和）在单 GPU 下也正确工作。

### 4.2 单张 16 GB GPU（如 V100-16G、RTX 3080/4060Ti）

Qwen2-7B FP16 需要约 14 GB 权重 + 运行时开销，16 GB 显存**勉强够用**，但 4096 context 下可能 OOM。

建议修改 `configs/baseline.yaml`：

```yaml
evaluation:
  profiling:
    context_lengths: [512, 2048]   # 去掉 4096
```

同时减小 `reserve_gb`：

```bash
python experiments/step1_fp16_baseline.py --reserve_gb 1.0
```

### 4.3 单张 80 GB GPU（如 A100-80G、H100）

代码完全兼容，可以测更长的 context（如 8192）。
修改 `configs/baseline.yaml` 增加 8192 档位：

```yaml
context_lengths: [512, 2048, 4096, 8192]
```

速度数字会比 RTX 4090 快，属于正常差异，不同硬件的数字不可互相比较。

### 4.4 多张 GPU（当前环境 4× RTX 4090）

`device_map="auto"` 自动分配，**峰值显存需要对所有 GPU 求和**（已在代码中修复）。
`print_gpu_summary()` 函数会打印每张卡的占用情况，方便调试分配。

### 4.5 CPU 推理（无 GPU 场景，仅限调试）

理论上可行，但 Qwen2-7B FP16 在 CPU 上跑一次 PPL 需要数小时，不实用。
如果只是验证代码流程：

```python
# 临时把模型换成 Qwen2-1.5B
model_path: ./models/qwen2-1.5b
```

---

## 五、lm_eval 相关注意事项

### 任务名称（0.4.x vs 旧版）

| 旧版任务名 | 0.4.x 正确名称 | 备注 |
|-----------|--------------|------|
| `lambada` | `lambada_openai` | 旧版 `lambada` 在新版不存在或行为不同 |
| `hellaswag` | `hellaswag` | 不变 |
| `piqa` | `piqa` | 不变 |
| `winogrande` | `winogrande` | 不变 |

### model_args 格式规则

lm_eval 的 `model_args` 是 `key=value,key=value,...` 格式：
- **不能**包含嵌套的逗号（如 JSON dict）
- **不能**包含等号（除了每个 key=value 对里的那一个）
- 支持的参数取决于 lm_eval 版本，查 `lm_eval/models/huggingface.py`

### 结果字段格式（0.4.x）

lm_eval 0.4.x 的 metrics key 格式是 `acc,none`、`acc_norm,none`，需要去掉 `,none` 后缀才是干净的指标名。代码中已处理：

```python
clean_key = k.replace(",none", "")
```

---

## 六、项目文件结构与 GitHub 打包说明

理解哪些文件在项目内、哪些在外，对打包迁移至关重要。

### 6.1 当前文件分布

```text
项目目录 ~/research/adaptive_kv_quant/
├── models/qwen2-7b/          ← FP16 模型权重，~14.5 GB，在项目内（.gitignore 排除）
├── models/qwen2-7b-awq/      ← AWQ 量化模型，~5.3 GB，在项目内（.gitignore 排除，见 6.2）
├── datasets_cache/           ← 数据集缓存，177 MB，在项目内（.gitignore 排除）
├── venv/                     ← Python 虚拟环境，在项目内（.gitignore 排除）
├── results/                  ← 实验结果，在项目内（结果版本管理见 results/README.md）
├── logs/                     ← 运行日志，在项目内（.gitignore 排除）
└── ...（代码）

项目目录之外（无需迁移）：
~/.cache/huggingface/hub/    ← HF 元数据/指针文件，50 MB，可重新生成
~/.cache/pip/                ← pip 下载缓存，可重新生成
```

数据集缓存路径由代码自动设置（`run_ppl.py`、`run_zeroshot.py`、`download_datasets.py` 在 `import datasets` 之前均设置了 `HF_DATASETS_CACHE`），无需手动配置环境变量。

### 6.2 上传到 GitHub

**不应该上传到 Git 的文件**（已加入 `.gitignore`）：

| 路径                    | 大小      | 原因                                                |
| ----------------------- | --------- | --------------------------------------------------- |
| `models/qwen2-7b/` | ~14.5 GB | 远超 GitHub 单文件 100 MB 限制 |
| `models/qwen2-7b-awq/` | ~5.3 GB | 同上；推荐上传至 HuggingFace Hub（见下方说明）|
| `venv/` | ~2–5 GB | 平台相关，目标机重建 |
| `logs/` | 几 MB | 实验产物，不影响复现 |
| `datasets_cache/` | ~177 MB | 运行时自动下载（可选：打包迁移时用 tar）|

**关于 AWQ 量化模型（5.3 GB）是否上传 Git**：

不建议直接放入 Git，原因：

1. 单个权重文件通常 > 100 MB，超出 GitHub 的免费推送限制
2. Git LFS 可以处理大文件，但 GitHub 免费额度只有 1 GB，5.3 GB 需付费

**推荐做法**：将 AWQ 模型上传到 HuggingFace Hub（免费，无大小限制），
在 README 中注明模型来源。恢复时从 HF Hub 拉取：

```bash
# 上传 AWQ 模型到 HuggingFace Hub（一次性）
huggingface-cli upload <your-hf-username>/qwen2-7b-awq ./models/qwen2-7b-awq

# 在新机器上从 HF Hub 拉取
huggingface-cli download <your-hf-username>/qwen2-7b-awq --local-dir ./models/qwen2-7b-awq
```

**应该上传的内容**：代码（`experiments/`、`eval/`、`quantization/`、`utils/`）、
`configs/`、`docs/`、`results/`、`requirements*.txt`、`scripts/`。

**关于 `results/` 目录**：建议上传，可以保留所有历史实验结果，方便追溯。
详见 `results/README.md` 的版本管理说明。

### 6.3 从 GitHub 拉取后的完整恢复流程

```bash
# 1. 拉取代码
git clone <your-repo-url> adaptive_kv_quant
cd adaptive_kv_quant

# 2. 重建 Python 环境
python3 -m venv venv
source venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124   # 按目标机 CUDA 版本调整
pip install -r requirements-pinned.txt

# 3. 下载模型（后台，日志落盘）
mkdir -p logs
nohup python scripts/download_model.py > logs/download_model.log 2>&1 &

# 4. 下载数据集（后台，日志落盘）
nohup python scripts/download_datasets.py > logs/download_datasets.log 2>&1 &

# 5. 等待下载完成，然后运行实验
tail -f logs/download_model.log     # 等模型下载完
tail -f logs/download_datasets.log  # 等数据集下载完

source venv/bin/activate
python experiments/step1_fp16_baseline.py
```

### 6.4 本机打包整体迁移（不依赖网络）

如果目标机没有网络，可以把整个项目（含模型和数据集缓存）一起打包迁移：

```bash
# 在源机器上打包（约 15.2 GB，模型 + 数据集 + 代码，排除 venv）
cd ~/research
tar -czf adaptive_kv_quant_full.tar.gz \
    --exclude='adaptive_kv_quant/venv' \
    --exclude='adaptive_kv_quant/__pycache__' \
    adaptive_kv_quant
# 注意：datasets_cache/ 在项目内，会自动打入包中，无需单独处理

# 传输到目标机
rsync -avz --progress adaptive_kv_quant_full.tar.gz user@target:~/research/

# 在目标机上解压
cd ~/research && tar -xzf adaptive_kv_quant_full.tar.gz

# 重建 venv（必须在目标机上重新建，不能复制）
cd ~/research/adaptive_kv_quant
python3 -m venv venv
source venv/bin/activate
pip install torch==2.6.0 ... --index-url ...   # 同 6.3 步骤 2
pip install -r requirements-pinned.txt

# 设置离线模式，防止代码意外联网
echo 'export HF_DATASETS_OFFLINE=1' >> venv/bin/activate
echo 'export TRANSFORMERS_OFFLINE=1' >> venv/bin/activate
```

> **为什么 venv 不能直接复制？**  
> venv 里的 Python 路径是硬编码的绝对路径（指向源机器的 `/usr/bin/python3`），复制到目标机后路径不匹配，`activate` 脚本会报错。必须在目标机上重新建 venv 并安装。

---

---

## 七、阶段二（AWQ 量化）问题

阶段二问题已迁移至独立文档，请查阅：

**[docs/awq_troubleshooting.md](awq_troubleshooting.md)**

涵盖问题 A–I：trust_remote_code、autoawq deprecation、transformers 5.5.0 breaking change、
fuse_layers 多卡、HFLM 属性缺失、EOS 提前触发、summary 覆盖、AWQ 速度悖论（多卡慢于 FP16）等。

---

### 问题 A（已迁移）：`trust_remote_code` 在新版 datasets 中不支持官方数据集

**现象**：`quantization/awq_quantize.py` 加载校准数据时日志出现：

```text
[ERROR] `trust_remote_code` is not supported anymore.
Please check that the Hugging Face dataset 'wikitext' isn't based on a loading script...
```

**原因**：`datasets >= 3.0` 不再允许对官方数据集（如 wikitext）传入 `trust_remote_code=True`，认为这是无效参数。

**影响**：虽然打印了 `[ERROR]` 级别日志，但**数据集加载仍然成功**（实测本地缓存命中，校准数据正常返回）。

**修复**：删除 `load_dataset(...)` 调用中的 `trust_remote_code=True` 参数。已在 `quantization/awq_quantize.py` 中修复。

```python
# 修复前
ds = load_dataset(name, subset, split=split, trust_remote_code=True)

# 修复后（wikitext 等官方数据集不需要此参数）
ds = load_dataset(name, subset, split=split)
```

---

### 问题 B：AutoAWQ 弃用警告（DeprecationWarning）

**现象**：import autoawq 时弹出大量 `DeprecationWarning`：

```text
AutoAWQ is officially deprecated and will no longer be maintained.
The last tested configuration used Torch 2.6.0 and Transformers 4.51.3.
```

**原因**：AutoAWQ 作者于 0.2.9 版宣布停止维护，建议迁移到 vLLM 的 llm-compressor。

**影响**：**功能完全正常**，deprecation 只是声明性警告。

**实测兼容情况**：

| 项目 | 版本 | 兼容性 |
| --- | --- | --- |
| torch | 2.6.0+cu124 | 完全兼容（声明版本一致） |
| transformers | 5.5.0 | **实测兼容**（声明版本 4.51.3，但实际无 breaking change） |
| autoawq | 0.2.9 | Qwen2 量化/加载/推理均正常 |

**处理**：脚本顶部加 `warnings.filterwarnings("ignore", category=DeprecationWarning)` 屏蔽。

---

### 问题 C：量化耗时远低于预估

**现象**：量化脚本注释写"约 25–50 分钟"，实际只需约 **7–8 分钟**。

**原因**：预估是基于单卡。AutoAWQ 在 4× RTX 4090 的环境下，校准 forward pass 自动分布到多卡，每层约 15.7 秒，28 层总计约 440 秒 ≈ 7.3 分钟。

**结论**：估算偏保守，实际速度取决于 GPU 数量。单卡时预估仍成立。

---

### 问题 D：transformers 5.5.0 加载 AWQ 模型要求 gptqmodel

**现象**：`step2_awq_eval.py` 中 lm_eval 零样本评测失败：

```text
[ERROR] 零样本评测失败: Loading an AWQ quantized model requires gptqmodel.
        Please install it with `pip install gptqmodel`
```

**原因**：transformers 5.5.0 把 AWQ 模型的加载路由到了 `gptqmodel` 库，而不再走 `autoawq`。直接传路径给 lm_eval 时，lm_eval 内部调用 `AutoModelForCausalLM.from_pretrained`，触发此错误。

**修复**：改为预加载模型再传给 lm_eval 的 `HFLM` 接口，绕过 transformers 的加载路径：

```python
# run_zeroshot.py 新增 pretrained_model 参数
from lm_eval.models.huggingface import HFLM

lm_obj = HFLM(pretrained=awq_model, tokenizer=tokenizer, batch_size=batch_size)
results = lm_eval.simple_evaluate(model=lm_obj, tasks=tasks, ...)
```

`step2_awq_eval.py` 在零样本阶段改为先用 `AutoAWQForCausalLM.from_quantized` 加载，再传入 `run_zeroshot` 的 `pretrained_model` 参数。已在 `eval/run_zeroshot.py` 和 `experiments/step2_awq_eval.py` 中修复。

---

### 问题 E：`fuse_layers=True` 在 4 卡 `device_map=auto` 下反而更慢

**现象**：AWQ 模型开启 `fuse_layers=True` 后，tokens/s 比 FP16 基线更低（29 tps vs 48.8 tps），且 4096 ctx 出现异常高值（210 tps）。

**原因**：AutoAWQ 的 kernel 融合（fuse_layers=True）设计用于**单卡推理**。在 `device_map="auto"` 的多卡场景下，融合层无法正常跨 GPU 协作，不仅不加速，反而因 tensor 移动开销变慢。4096 ctx 的 210 tps 是融合层在长上下文下的异常行为，不代表真实速度。

**修复**：多卡场景下 `configs/awq.yaml` 中 `fuse_layers: false`。

| 场景 | fuse_layers 建议 | 说明 |
| --- | --- | --- |
| 4× RTX 4090（device_map=auto） | `false` | 层间通信开销抵消融合收益 |
| 单卡 RTX 4090 / A100（整模型放一卡） | `true` | 此时 fusion 才有效，decode 速度 1.5–2× |

**结论**：当前多卡实验的 AWQ tokens/s 相比 FP16 提升有限（主要收益是显存节约）。
单卡对比（如 A100-80G）才能充分体现 AWQ decode 加速。

---

### 问题 F：HFLM 调用 AWQ 模型的 `tie_weights()` 失败

**现象**：zero-shot 评测报错：

```text
[ERROR] 零样本评测失败: 'Qwen2AWQForCausalLM' object has no attribute 'tie_weights'
```

**原因**：lm_eval HFLM 在 init 末尾调用 `self.model.tie_weights()` 来绑定 embedding 权重（标准 transformers 模型的方法）。AutoAWQ 模型不继承 `transformers.PreTrainedModel`，缺少此方法。

**修复**：在传入 HFLM 前，给 AWQ 模型对象动态注入缺失的属性和方法：

```python
# step2_awq_eval.py → load_awq_model() 末尾
if not hasattr(model, "device"):
    model.device = next(model.parameters()).device
if not hasattr(model, "dtype"):
    model.dtype = next(model.parameters()).dtype
if not hasattr(model, "tie_weights"):
    model.tie_weights = lambda: None  # no-op
```

**涉及的缺失属性**（lm_eval 0.4.11 访问的顺序）：
1. `.device` — HFLM init 第 53 行：`self._device = self._model.device`
2. `.config` — HFLM init 第 54 行（AWQ 模型有，无需补丁）
3. `.tie_weights()` — HFLM init 第 188 行：`self.model.tie_weights()`

---

### 问题 G：4096 token 上下文下 AWQ 模型 EOS 提前触发

**现象**：AWQ 模型在 4096 token 全 pad 输入时，只生成约 6 个 token 便触发 EOS，而 FP16 模型在同样输入下可正常生成 128 个 token。

**影响**：profiling 代码原本假设生成 128 个 token，用 `128 / 总时间` 计算 tokens/s，导致 4096 ctx 的 tokens/s 虚高（~210 tps，实为 ~10 tps）。

**原因**：量化误差改变了模型在异常输入（大量 pad token）下的生成行为。长上下文时，量化后的 logit 分布更容易在 pad 序列后生成 EOS。

**修复**：`eval/profile_memory.py` 中改为记录实际生成的 token 数，用实际数值计算 tokens/s：

```python
out = model.generate(...)
actual_tokens = out.shape[1] - input_ids.shape[1]  # 实际生成数
entry["decode_tokens_per_sec"] = round(actual_tokens / avg_gen_sec, 2)
entry["actual_new_tokens"] = round(avg_actual_tokens)
```

当实际 token 数 < 90% 的目标值时，会打印 WARNING 提醒。

**已修复**：`eval/profile_memory.py`（对 FP16 和后续所有模型均适用）。

---

### 问题 H：IDE 提示"包未安装"

**现象**：VS Code 在 `requirements-pinned.txt` 的每个包名下划红线，提示"未在所选环境中安装"。

**原因**：VS Code Python 插件使用的是系统 Python（`/usr/bin/python3`），而非项目 venv（`venv/bin/python`）。包实际都安装在 venv 里，运行代码不受影响。

**修复**（可选）：在 VS Code 中按 `Ctrl+Shift+P` → `Python: Select Interpreter` → 选择 `./venv/bin/python`。

---

## 八、结果合理性速查

如果你在新设备上跑出来的数字和下面差异很大，优先排查环境问题，而不是认为是正常差异。

| 指标 | 本次结果 | 合理范围 | 偏差过大时排查方向 |
|------|---------|---------|-----------------|
| WikiText-2 PPL | 7.14 | 6–10 | tokenizer 错误、分段方式不对 |
| PIQA acc_norm | 0.812 | 0.77–0.83 | lm_eval 版本、任务名 |
| HellaSwag acc_norm | 0.788 | 0.72–0.80 | 同上 |
| LAMBADA acc | 0.718 | 0.65–0.75 | 同上 |
| WinoGrande acc | 0.723 | 0.67–0.74 | 同上 |
| 峰值显存（512 ctx） | 5,719 MB | 5,000–7,000 MB | 多 GPU 时是否对所有卡求和 |
| tokens/s（512 ctx） | 48.8 | 30–80 | 依赖 GPU 型号，差异正常 |
