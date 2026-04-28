# `scripts/setup_jetson_env.sh` 模块说明

## 作用

Jetson AGX Orin 上 **Phase 6B Stage 0 一键环境检查与配置**。把所有"上 Jetson 第一天会卡的东西"集中检测：

1. JetPack 版本
2. 可用内存
3. 切到 MAXN 功率模式（benchmark 必需）
4. 关闭 swap（避免 unified memory 被换出）
5. Python 依赖（torch / triton / awq / transformers / matplotlib / psutil）
6. tegrastats 可用性
7. CUDA 设备
8. 项目核心模块自检（power_monitor mock + 真实模式）
9. AWQ 模型 + precision_map 路径
10. （可选）跑一个 smoke cell（INT2 ctx=2048 bs=1）

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--skip-smoke` | False | 跳过 smoke cell（仅检查环境）|

## 输出

stdout 打印每项检查结果（✓ / ✗）+ 总结。退出码：
- `0`：全部通过
- `1`：有失败项

## 何时使用

- ✅ **Jetson 上首次部署**（Phase 6B Day 1 上午）
- ✅ Jetson 重启后或换环境后重新检查
- ❌ 云上跑（部分检查会失败但不影响云上 smoke）

## 用法

```bash
# 标准（含 smoke）
bash scripts/setup_jetson_env.sh

# 仅检查不跑 smoke（快速）
bash scripts/setup_jetson_env.sh --skip-smoke
```

## 失败应急速查

| 失败项 | 应急 |
|---|---|
| `torch import` 失败 | 装 NVIDIA 官方 ARM wheel：见 `docs/phase6b_jetson_setup.md` |
| `triton import` 失败 | aarch64 Triton 编译指南；或 fallback HQQ-only |
| `tegrastats` 不存在 | 加到 PATH：`export PATH=$PATH:/usr/bin`，或检查 JetPack 安装 |
| 内存 < 50 GB | 关 GUI：`sudo systemctl set-default multi-user.target && sudo reboot` |
| `nvpmodel` 不可用 | 不是 Jetson？检查 `cat /etc/nv_tegra_release` |
| 模型路径缺失 | 从云端 rsync：`rsync -avz cloud:models/llama-2-7b-awq jetson:` |

## 与其他模块依赖

- `eval/power_monitor.py` —— 自检里直接 import 验证
- `experiments/jetson/step6b1_jetson_grid.py` —— smoke 跑这个

## 已知限制

1. **路径硬编码**：默认 cd 到 `/path/to/adaptive_kv_quant`，需根据 Jetson 实际路径修改
2. **需要 sudo**：nvpmodel / swapoff 都要 sudo
3. **smoke 失败不退出**：smoke 失败仍 exit 1，但其他项都通过的情况下可能是模型路径问题，看 stdout 详情

## 测试方法

### 云上跑（mock 模式自动）

```bash
bash scripts/setup_jetson_env.sh --skip-smoke
```

期望：tegrastats / nvpmodel 失败（不在 Jetson 上），其他全通过。

### Jetson 上跑

```bash
bash scripts/setup_jetson_env.sh
```

期望：全 ✓，smoke cell 输出 tps > 0，power_mode=tegrastats。
