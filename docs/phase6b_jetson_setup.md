# Phase 6B Jetson AGX Orin 64GB 环境部署与踩坑大全

> 用途：Jetson 上首次部署时的查漏 + 踩坑后的应急手册

---

## 1. JetPack 版本要求

推荐 **JetPack 5.1.x 或 6.x**：
- 5.1 自带 CUDA 11.4 + cuDNN 8.6
- 6.x 自带 CUDA 12.x + cuDNN 9.x（更新，但 PyTorch wheel 兼容性可能差）

检查：

```bash
cat /etc/nv_tegra_release
# 输出例：# R35 (release), REVISION: 4.1, GCID: ..., BOARD: t186ref...
# R35 = JetPack 5.1
```

---

## 2. PyTorch 安装（最关键也最容易踩坑）

### 2.1 方案 A：NVIDIA 官方 wheel（推荐）

**JetPack 5.1**：

```bash
# PyTorch 2.0 ARM wheel
wget https://developer.download.nvidia.com/compute/redist/jp/v51/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl
pip install torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl

# 注意：必须用 Python 3.8（cp38）！
```

**JetPack 6.x**：
- 见 NVIDIA Jetson Zoo：https://forums.developer.nvidia.com/c/agx-autonomous-machines/jetson-embedded-systems/agx-orin/

### 2.2 方案 B：DustyNV docker 镜像（最稳）

```bash
# 拉取 NVIDIA 官方 PyTorch + CUDA 容器
sudo docker pull dustynv/l4t-pytorch:r35.4.1
sudo docker run --runtime nvidia -it --rm --network host \
    -v $(pwd):/workspace dustynv/l4t-pytorch:r35.4.1
```

容器内已装好 torch + cuda + 常用库。

### 2.3 验证

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 期望：2.0.0+nv23.05 True
```

**常见报错**：

| 报错 | 原因 | 解决 |
|---|---|---|
| `ImportError: libcusparse.so.11: cannot open` | CUDA 版本不匹配 | 装匹配 JetPack 的 wheel |
| `cuDNN version mismatch` | cuDNN 与 wheel 不配 | 装匹配 wheel；或用 docker |
| `cuda is not available` | 设备权限 | `sudo usermod -aG video $USER`，重新登录 |

---

## 3. Triton 安装（aarch64 难点）

### 3.1 方案 A：pip 装（可能失败）

```bash
pip install triton
# 大概率：ERROR: No matching distribution found for triton
```

Triton 官方 PyPI 没有 aarch64 wheel。

### 3.2 方案 B：从源码编译（推荐）

```bash
# 装编译依赖
sudo apt install ninja-build cmake clang lld

# 克隆 Triton repo
git clone https://github.com/openai/triton.git
cd triton/python
pip install ./
```

编译 30-60 min，Jetson 上建议夜间跑。

### 3.3 方案 C：用 NVIDIA 提供的 nightly

```bash
pip install triton --index-url https://developer.nvidia.com/jetson-jetpack-arm64-pypi/  # 如果可用
```

### 3.4 验证

```bash
python3 -c "import triton; print(triton.__version__)"
```

### 3.5 Fallback：HQQ-only 模式（如果 Triton 死活装不上）

修改 step6b1：`--configs awq_fp16kv,awq_hqq_int2`，跳过所有 Triton 配置。
**代价**：失去论文最强卖点（vs HQQ +86.8% 加速比）。但仍能拿到部分跨平台数据。

---

## 4. autoawq 安装

### 4.1 方案 A：pip 装

```bash
pip install autoawq
```

ARM 上**可能失败**（autoawq 依赖 awq-kernels CUDA extension，可能需要从源码 build）。

### 4.2 方案 B：从源码 build

```bash
git clone https://github.com/casper-hansen/AutoAWQ.git
cd AutoAWQ
pip install -e . --no-build-isolation
```

### 4.3 方案 C：替代品

如果 autoawq 死活装不上：
- 转用 **GPTQ + auto-gptq**：兼容性好，但本项目代码要改
- 转用 **GGUF + llama.cpp**：完全替代方案，本项目大改
- **建议**：先尝试 A/B，如都失败，找 NVIDIA 论坛求助

---

## 5. 模型 + precision_map 拷贝

从云端拷到 Jetson：

```bash
# 在云端
rsync -avz --progress models/llama-2-7b-awq/ jetson:~/adaptive_kv_quant/models/llama-2-7b-awq/

rsync -avz \
    results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/sensitivity/ \
    jetson:~/adaptive_kv_quant/results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/sensitivity/

# 仅拷 precision_map（如果磁盘紧）
rsync -avz \
    results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/sensitivity/precision_map_2p5bit.json \
    jetson:~/adaptive_kv_quant/results/.../sensitivity/
```

模型 ~4 GB，第一次拷可能要 30 min（看网络）。

---

## 6. Jetson 性能调优

### 6.1 切到 MAXN 模式（必做）

```bash
sudo nvpmodel -m 0       # MAXN 模式
sudo jetson_clocks       # pin GPU 频率到最高
sudo nvpmodel -q         # 验证
```

### 6.2 关 swap

```bash
sudo swapoff -a
swapon --show  # 应该没输出
```

### 6.3 关 GUI（释放 1-2 GB 内存）

```bash
# 临时关
sudo systemctl stop gdm

# 永久切到 multi-user 模式
sudo systemctl set-default multi-user.target
sudo reboot
```

GUI 重新开：`sudo systemctl set-default graphical.target`。

### 6.4 监控温度（防降频）

```bash
# 实时看温度（另开一个终端）
watch -n 1 'cat /sys/devices/virtual/thermal/thermal_zone*/temp 2>/dev/null | head -5'
```

> 80°C 触发降频。Jetson 自带散热足够 MAXN 跑短时间（< 30 min）；长跑（>1 hr）建议外接风扇。

---

## 7. tegrastats 使用

### 7.1 基本用法

```bash
# 实时监控（每 100 ms 一行）
sudo tegrastats --interval 100

# 只跑 5 秒
sudo tegrastats --interval 100 | head -50
```

### 7.2 输出字段速查

```
RAM 5234/64080MB                  内存 used/total
GR3D_FREQ 100%                    GPU 利用率
VDD_GPU_SOC 15234mW               GPU+SOC 模组功率（核心字段）
VDD_CPU_CV 8123mW                 CPU 簇功率
VDD_DDR 1234mW                    DRAM 功率
SOC_TEMP@45.5C                    SOC 温度（关键，>80 触发降频）
GPU_TEMP@52.3C                    GPU 温度
```

### 7.3 权限问题

如果 `tegrastats` 报权限错误：

```bash
# 方案 1：每次加 sudo
sudo tegrastats ...

# 方案 2：加到 video 组（永久）
sudo usermod -aG video $USER
# 重新登录后生效
```

---

## 8. 内存监控

### 8.1 unified memory 真实占用

Jetson 是统一内存，`torch.cuda.memory_allocated` 只算 CUDA context。**真实占用看 RSS**：

```python
import psutil
proc = psutil.Process()
rss_gb = proc.memory_info().rss / 1024**3
print(f"进程 RSS: {rss_gb:.2f} GB")
```

或命令行：

```bash
free -h                           # 系统总览
top -p <pid>                      # 进程级
ps -o pid,vsz,rss,cmd -p <pid>    # vsz=虚拟，rss=实际
```

### 8.2 检测内存泄漏

跑实验时定期：

```bash
# 监控 Python 进程 RSS 变化
watch -n 5 'ps -o pid,rss,cmd -C python3 | head -10'
```

如果 RSS 持续涨而 ctx/bs 没变 → 有泄漏，应中断检查。

---

## 9. 项目代码部署

```bash
# 在 Jetson 上
cd ~
git clone <repo> adaptive_kv_quant     # 或 rsync 整个项目
cd adaptive_kv_quant

# 装项目依赖（除 torch/triton/awq 外的）
pip install -r requirements.txt        # 如果有
# 或手动：
pip install matplotlib psutil tqdm transformers datasets
```

---

## 10. 跑实验前最后检查

```bash
cd ~/adaptive_kv_quant

# 1. 一键自检
bash scripts/setup_jetson_env.sh

# 2. 看 nvidia-smi（Jetson 上没这个，用 jtop）
sudo jtop      # 装：sudo pip install jetson-stats
# 或：sudo tegrastats

# 3. 跑一个最小 cell 验证
CUDA_VISIBLE_DEVICES=0 python experiments/jetson/step6b1_jetson_grid.py \
    --configs awq_fused_int2_v2 \
    --ctx 2048 --bs 1
```

---

## 11. 常见报错速查

| 报错关键字 | 原因 | 解决 |
|---|---|---|
| `out of memory` | 真 OOM 或 fragmentation | 重启 Jetson / 关 GUI / 减小 ctx |
| `RoPE position out of range` | 模型 max_position 不够 | 用长 ctx 版模型（Llama-2-7B-32k 等）|
| `CUDA error: an illegal memory access` | Triton kernel 与 Jetson Ampere 架构不兼容 | 升级 Triton；或 fallback HQQ |
| `ImportError: cannot import name 'XXX'` | autoawq / transformers 版本不匹配 | 锁版本：`autoawq==0.2.9 transformers==4.51.3` |
| `tegrastats: command not found` | PATH 问题 | `export PATH=$PATH:/usr/bin` |
| `Killed`（无报错直接退出）| OOM 被 OOM killer 杀 | 加大 swap 或减实验规模 |
| `ConnectionResetError ... HF Hub` | 离线但要下载 dataset | 提前用 `HF_HUB_OFFLINE=1` 或预下载 |

---

## 12. 性能基线（参考）

Llama-2-7B AWQ + Triton INT2 KV，ctx=2048, bs=1，n_runs=5：

| 指标 | RTX 4090 | Jetson AGX Orin 64GB（预期）|
|---|---|---|
| Decode tps | ~34 | ~6-10（5× 慢）|
| Prefill TTFT | ~233 ms | ~1-2 sec（5-8× 慢）|
| Mean power | N/A | ~30-50 W |
| Energy/token | N/A | ~3-5 J |
| Peak GPU memory | ~5 GB | ~5 GB（同等）|

如实测 tps **比 4090 快**或 **慢 100×**，说明配置异常，重新检查。

---

## 13. 联系资源

- NVIDIA Jetson 开发者论坛：https://forums.developer.nvidia.com/c/agx-autonomous-machines/jetson-embedded-systems/
- DustyNV jetson-containers：https://github.com/dusty-nv/jetson-containers
- Jetson PyTorch wheels：https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
