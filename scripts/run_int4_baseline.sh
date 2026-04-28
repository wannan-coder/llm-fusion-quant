#!/usr/bin/env bash
# Phase 6A.16：Uniform INT4 baseline 评测
#
# 单 task：3 模型 × INT4 (PPL + system bench)
# 时间预算：~20-30 分钟
#
# 用法：
#   nohup bash scripts/run_int4_baseline.sh > logs/int4_baseline.log 2>&1 &

set -e
cd /home/wangqizhu/research/adaptive_kv_quant
source venv/bin/activate

TS=$(date +%Y%m%d_%H%M)
OUT_DIR=results/phase6a16_uniform_int4_baseline_${TS}
LOG_DIR=logs
mkdir -p $LOG_DIR

STATUS=results/phase6a16_int4_master_status_${TS}.md
echo "# Phase 6A.16 Uniform INT4 baseline 任务进度" > $STATUS
echo "" >> $STATUS
echo "开始时间：$(date)" >> $STATUS
echo "" >> $STATUS
echo "## 进度" >> $STATUS

log_status() {
    echo "- [$(date +%H:%M:%S)] $1" >> $STATUS
    echo "[$(date +%H:%M:%S)] $1" >&2
}

log_status "**Task** START: Uniform INT4 baseline 评测"

CUDA_VISIBLE_DEVICES=0 python experiments/step6a16_uniform_int4_baseline.py \
    --models qwen2-7b,llama-2-7b,llama-3-8b \
    --n_samples 20 --prefix_len 1024 --eval_len 128 \
    --system_ctx 2048 --n_runs_system 5 \
    --out_dir $OUT_DIR \
    > $LOG_DIR/phase6a16_int4_${TS}.log 2>&1 \
&& log_status "**Task** DONE" \
|| log_status "**Task** FAILED（详见 logs）"

echo "" >> $STATUS
echo "## 完成时间：$(date)" >> $STATUS
log_status "ALL DONE: $OUT_DIR/"
