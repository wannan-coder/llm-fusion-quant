# UniQuant Phase 1 环境配置

> 待写：W3 开始时填写实际安装版本与遇到的版本冲突。
> 目标：与主项目 `adaptive_kv_quant/venv` 完全隔离的独立 conda env。

---

## 设计意图（写给后来的你 / 导师）

为什么要单独一个 conda env：
- 主项目 `adaptive_kv_quant` 已 pin 了一组 transformers / triton / awq 版本（[`requirements-pinned.txt`](../../../requirements-pinned.txt)）
- UniQuant 需要 SmoothQuant、QuaRot 等额外工具，可能与主项目版本冲突
- 隔离避免破坏现工作

---

## 标准命令（W3 开始时执行，并填入实际版本）

```bash
conda create -n uniquant-py310 python=3.10 -y
conda activate uniquant-py310

# 待填：torch / transformers / triton / autoawq / hqq / llmcompressor
# 安装完成后用 pip freeze > installed_packages.txt 留底
```

---

## 已知坑（W3 时填）

| 时间 | 坑 | 解决 |
|---|---|---|
| | | |

---

## 实际安装版本（W3 完成后填）

| 包 | 版本 | 来源 |
|---|---|---|
| python | | |
| torch | | |
| transformers | | |
| triton | | |
| autoawq | | |
| hqq | | |
| llmcompressor | | |
| datasets | | |

---

## 验证命令

```bash
python -c "
import torch, transformers, triton, awq, hqq
print(f'torch={torch.__version__}')
print(f'transformers={transformers.__version__}')
print(f'triton={triton.__version__}')
print(f'awq={awq.__version__ if hasattr(awq, \"__version__\") else \"?\"}')
print(f'cuda available: {torch.cuda.is_available()}')
print(f'cuda device: {torch.cuda.get_device_name(0)}')
"
```

预期输出：所有包能正常 import，CUDA 可用，设备是 RTX 4090。
