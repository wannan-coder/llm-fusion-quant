#!/usr/bin/env bash
# Phase 6B Stage 0：Jetson AGX Orin 一键环境配置
#
# 作用：
#   1. 切到 MAXN power mode（开足全功率，benchmark 必需）
#   2. 关闭 swap（避免 unified memory 被换出污染测量）
#   3. 检查 Python 依赖
#   4. 检查 tegrastats 可用
#   5. 跑 smoke cell（INT2 ctx=2048 bs=1，约 5-10 min）
#
# 使用：
#   bash scripts/setup_jetson_env.sh
#   或：bash scripts/setup_jetson_env.sh --skip-smoke
#
# 失败应急：见 docs/phase6b_jetson_setup.md

set +e  # 不一票否决，单步失败继续报告
SKIP_SMOKE=0
for arg in "$@"; do
    case "$arg" in
        --skip-smoke) SKIP_SMOKE=1 ;;
    esac
done

cd /path/to/adaptive_kv_quant 2>/dev/null || cd "$(dirname "$0")/.."
PROJ_ROOT="$(pwd)"
echo "项目根目录：$PROJ_ROOT"
echo ""

PASS=0
FAIL=0

check() {
    local name="$1"
    local cmd="$2"
    echo -n "[?] $name ... "
    if eval "$cmd" > /tmp/setup_check.log 2>&1; then
        echo "✓ OK"
        PASS=$((PASS+1))
    else
        echo "✗ FAIL"
        echo "    错误："
        sed 's/^/      /' /tmp/setup_check.log | head -5
        FAIL=$((FAIL+1))
    fi
}

echo "============================================================"
echo "Phase 6B Jetson 环境检查与配置"
echo "============================================================"
echo ""

# ------- 1. 系统检查 -------
echo "## 1. 系统检查"
check "JetPack release file 存在" "test -f /etc/nv_tegra_release"
echo "    JetPack: $(cat /etc/nv_tegra_release 2>/dev/null | head -1)"
check "可用内存 ≥ 50 GB" "[ \$(free -g | awk '/^Mem/ {print \$7}') -ge 50 ]"
echo "    内存："
free -h | head -2 | sed 's/^/      /'
echo ""

# ------- 2. 切 MAXN power mode -------
echo "## 2. 切到 MAXN power mode"
if command -v nvpmodel > /dev/null; then
    sudo nvpmodel -m 0 2>&1 | sed 's/^/    /'
    sudo jetson_clocks 2>&1 | sed 's/^/    /'
    sudo nvpmodel -q 2>&1 | head -3 | sed 's/^/    /'
    PASS=$((PASS+1))
else
    echo "    ⚠ nvpmodel 不可用（不是 Jetson？）"
    FAIL=$((FAIL+1))
fi
echo ""

# ------- 3. 关闭 swap -------
echo "## 3. 关闭 swap"
if command -v swapoff > /dev/null; then
    sudo swapoff -a 2>&1 | sed 's/^/    /'
    swap_status="$(swapon --show 2>&1)"
    if [ -z "$swap_status" ]; then
        echo "    ✓ swap 已关"
        PASS=$((PASS+1))
    else
        echo "    ⚠ swap 仍开着："
        echo "$swap_status" | sed 's/^/      /'
        FAIL=$((FAIL+1))
    fi
fi
echo ""

# ------- 4. Python 依赖检查 -------
echo "## 4. Python 依赖检查"
check "torch import" "python3 -c 'import torch; print(torch.__version__); print(torch.cuda.is_available())'"
check "triton import" "python3 -c 'import triton; print(triton.__version__)'"
check "transformers import" "python3 -c 'import transformers; print(transformers.__version__)'"
check "autoawq import" "python3 -c 'from awq import AutoAWQForCausalLM'"
check "matplotlib import" "python3 -c 'import matplotlib'"
check "psutil import" "python3 -c 'import psutil'"
echo ""

# ------- 5. tegrastats 可用 -------
echo "## 5. tegrastats 可用"
if command -v tegrastats > /dev/null; then
    echo "    tegrastats path: $(which tegrastats)"
    echo "    采样测试（3 秒）："
    timeout 3 tegrastats --interval 1000 2>&1 | head -3 | sed 's/^/      /'
    PASS=$((PASS+1))
else
    echo "    ✗ tegrastats 不可用（可能不是 Jetson 或 PATH 问题）"
    FAIL=$((FAIL+1))
fi
echo ""

# ------- 6. CUDA 检查 -------
echo "## 6. CUDA 设备检查"
python3 -c "
import torch
n = torch.cuda.device_count()
print(f'    CUDA 设备数：{n}')
if n > 0:
    p = torch.cuda.get_device_properties(0)
    print(f'    设备 0：{p.name}')
    print(f'    总显存：{p.total_memory / 1024**3:.1f} GB')
" 2>&1
echo ""

# ------- 7. 核心模块自检 -------
echo "## 7. 项目模块自检"
check "power_monitor mock 模式" "python3 -c '
import sys; sys.path.insert(0, \"$PROJ_ROOT\")
from eval.power_monitor import PowerMonitor
import time
with PowerMonitor(mock=True) as pm:
    time.sleep(0.5)
m = pm.metrics_dict()
assert m[\"mode\"] == \"mock\", m
assert m[\"n_samples\"] > 0, m
print(\"OK\", m)
'"
check "power_monitor tegrastats 模式" "python3 -c '
import sys; sys.path.insert(0, \"$PROJ_ROOT\")
from eval.power_monitor import PowerMonitor
import time
with PowerMonitor() as pm:
    time.sleep(2)
m = pm.metrics_dict()
print(m)
assert m[\"n_samples\"] > 0, m
print(\"OK mode=\" + m[\"mode\"])
'"
echo ""

# ------- 8. 模型 + precision_map 检查 -------
echo "## 8. 模型与 precision_map 检查"
for path in \
    "$PROJ_ROOT/models/llama-2-7b-awq" \
    "$PROJ_ROOT/results/phase6a10_planv2_overnight_20260424_1844/llama-2-7b/sensitivity/precision_map_2p5bit.json"; do
    if [ -e "$path" ]; then
        echo "    ✓ $path"
    else
        echo "    ✗ $path 缺失（请从云端拷贝）"
        FAIL=$((FAIL+1))
    fi
done
echo ""

# ------- 9. （可选）smoke test -------
if [ "$SKIP_SMOKE" -eq 1 ]; then
    echo "## 9. smoke test - SKIPPED (--skip-smoke)"
else
    echo "## 9. smoke test（约 5-10 min）"
    echo "    跑 step6b1_jetson_grid.py --smoke"
    cd "$PROJ_ROOT"
    timeout 600 python3 experiments/jetson/step6b1_jetson_grid.py --smoke 2>&1 | tail -10 | sed 's/^/    /'
fi
echo ""

# ------- 总结 -------
echo "============================================================"
echo "总结：$PASS pass / $FAIL fail"
if [ "$FAIL" -gt 0 ]; then
    echo ""
    echo "⚠ 有 $FAIL 项失败。常见解决方案见 docs/phase6b_jetson_setup.md"
    exit 1
else
    echo "✓ 全部通过，可开始 Phase 6B Stage 1"
    exit 0
fi
