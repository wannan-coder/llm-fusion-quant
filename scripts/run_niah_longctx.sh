#!/usr/bin/env bash
# Phase 6A.14c：Qwen2-7B 长 ctx NIAH（16K + 32K）+ 热图生成
#
# 串行：
#   Task A: NIAH 评测（ctx=16K, 32K × 5 depth × 3 needle × 3 config）  ~1.3 hr
#   Task B: 热图生成                                                    ~10 sec
#
# 用法：
#   nohup bash scripts/run_niah_longctx.sh > logs/niah_longctx.log 2>&1 &

set -e
cd /home/wangqizhu/research/adaptive_kv_quant
source venv/bin/activate

TS=$(date +%Y%m%d_%H%M)
NIAH_DIR=results/phase6a14c_niah_longctx_qwen2_${TS}
LOG_DIR=logs
mkdir -p $LOG_DIR

STATUS=results/phase6a14c_niah_longctx_master_status_${TS}.md
echo "# Phase 6A.14c Qwen2 长 ctx NIAH 任务进度" > $STATUS
echo "" >> $STATUS
echo "开始时间：$(date)" >> $STATUS
echo "" >> $STATUS
echo "## 进度" >> $STATUS

log_status() {
    echo "- [$(date +%H:%M:%S)] $1" >> $STATUS
    echo "[$(date +%H:%M:%S)] $1" >&2
}

# ==========================================================================
# Task A：NIAH 评测（Qwen2 only, ctx=16K + 32K）
# ==========================================================================
log_status "**Task A** START: Qwen2 长 ctx NIAH 评测"

CUDA_VISIBLE_DEVICES=0 python experiments/step6a14c_niah_longctx_qwen2.py \
    --ctx_lengths 16384,32768 \
    --depths 0.1,0.25,0.5,0.75,0.9 \
    --out_dir $NIAH_DIR \
    > $LOG_DIR/phase6a14c_niah_${TS}.log 2>&1 \
&& log_status "**Task A** DONE" \
|| log_status "**Task A** FAILED（详见 logs）"

# ==========================================================================
# Task B：热图生成（复用 step6a14_niah_plot.py）
# ==========================================================================
if [ -f "$NIAH_DIR/all_results.json" ]; then
    log_status "**Task B** START: 热图生成"
    python experiments/step6a14_niah_plot.py \
        --niah_dir $NIAH_DIR \
        > $LOG_DIR/phase6a14c_plot_${TS}.log 2>&1 \
    && log_status "**Task B** DONE" \
    || log_status "**Task B** FAILED（详见 logs）"
else
    log_status "**Task B** SKIPPED（all_results.json 不存在）"
fi

# ==========================================================================
echo "" >> $STATUS
echo "## 完成时间：$(date)" >> $STATUS
log_status "ALL DONE: $NIAH_DIR/"
