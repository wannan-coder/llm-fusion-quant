#!/usr/bin/env bash
# Phase 6A.17：系统侧完整 (ctx, bs) grid 后台调度器
# - 5 配置 × 3 模型 × 6 (ctx, bs) cells = 90 cells（去掉 6 个 Qwen2-HQQ 跳过 = 84 实际跑）
# - 总耗时：~90-120 min
set -e

cd /home/wangqizhu/research/adaptive_kv_quant
source venv/bin/activate

TS=$(date +%Y%m%d_%H%M)
OUT_DIR="results/phase6a17_system_full_grid_${TS}"
LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/phase6a17_${TS}.log"

MASTER_STATUS="results/phase6a17_master_status_${TS}.md"

# 写 master 进度文件
{
  echo "# Phase 6A.17 system full grid 调度状态"
  echo ""
  echo "开始时间：$(date)"
  echo ""
  echo "## 进度"
  echo "- [$(date +%H:%M:%S)] **Master** START"
} > "$MASTER_STATUS"

CUDA_VISIBLE_DEVICES=0 \
python experiments/step6a17_system_full_grid.py \
    --models qwen2-7b,llama-2-7b,llama-3-8b \
    --ctx 2048,4096,8192 \
    --bs 1,4 \
    --gen_length 128 \
    --n_runs 5 \
    --n_warmup 2 \
    --out_dir "$OUT_DIR" 2>&1 | tee -a "$LOG_FILE"

EC=$?

if [ $EC -eq 0 ]; then
    {
        echo "- [$(date +%H:%M:%S)] **Master** DONE"
        echo ""
        echo "## 完成时间：$(date)"
        echo "- [$(date +%H:%M:%S)] ALL DONE: $OUT_DIR"
    } >> "$MASTER_STATUS"
else
    echo "- [$(date +%H:%M:%S)] **Master** FAILED (exit=$EC)" >> "$MASTER_STATUS"
fi

exit $EC
