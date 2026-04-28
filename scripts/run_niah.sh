#!/usr/bin/env bash
# Phase 6A.14：NIAH 评测（替代 LongBench F1）+ 热图生成
#
# 串行：
#   Task A: NIAH 评测（3 模型 × 3 配置 × ctx × depth × 3 needles）  ~1 hr
#   Task B: 热图生成（无需 GPU，~10 sec）
#
# 用法：
#   nohup bash scripts/run_niah.sh > logs/niah.log 2>&1 &

set -e
cd /home/wangqizhu/research/adaptive_kv_quant
source venv/bin/activate

TS=$(date +%Y%m%d_%H%M)
NIAH_DIR=results/phase6a14_niah_${TS}
LOG_DIR=logs
mkdir -p $LOG_DIR

STATUS=results/phase6a14_niah_master_status_${TS}.md
echo "# Phase 6A.14 NIAH 任务进度" > $STATUS
echo "" >> $STATUS
echo "开始时间：$(date)" >> $STATUS
echo "" >> $STATUS
echo "## 进度" >> $STATUS

log_status() {
    echo "- [$(date +%H:%M:%S)] $1" >> $STATUS
    echo "[$(date +%H:%M:%S)] $1" >&2
}

# ==========================================================================
# Task A：NIAH 评测
# ==========================================================================
log_status "**Task A** START: NIAH 评测"

CUDA_VISIBLE_DEVICES=0 python experiments/step6a14_niah.py \
    --models qwen2-7b,llama-2-7b,llama-3-8b \
    --depths 0.1,0.25,0.5,0.75,0.9 \
    --out_dir $NIAH_DIR \
    > $LOG_DIR/phase6a14_niah_${TS}.log 2>&1 \
&& log_status "**Task A** DONE" \
|| log_status "**Task A** FAILED（详见 logs）"

# ==========================================================================
# Task B：热图生成
# ==========================================================================
if [ -f "$NIAH_DIR/all_results.json" ]; then
    log_status "**Task B** START: 热图生成"
    python experiments/step6a14b_niah_plot.py \
        --niah_dir $NIAH_DIR \
        > $LOG_DIR/phase6a14_niah_plot_${TS}.log 2>&1 \
    && log_status "**Task B** DONE" \
    || log_status "**Task B** FAILED（详见 logs）"
else
    log_status "**Task B** SKIPPED（all_results.json 不存在）"
fi

# ==========================================================================
echo "" >> $STATUS
echo "## 完成时间：$(date)" >> $STATUS
log_status "ALL DONE: $NIAH_DIR/"
