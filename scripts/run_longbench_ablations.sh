#!/usr/bin/env bash
# Phase 6A.12 + 6A.13：LongBench 任务级证据 + Residual / Group size 消融
#
# 串行 2 个 task：
#   Task 1: LongBench 评测（3 模型 × 2 任务 × 3 配置）       ~2 hr
#   Task 2: Residual + Group size 消融（3 模型）              ~30 min
# 总耗时：~2.5 hr
#
# 用法：
#   nohup bash scripts/run_longbench_ablations.sh > logs/longbench_ablations.log 2>&1 &

set -e
cd /home/wangqizhu/research/adaptive_kv_quant
source venv/bin/activate

TS=$(date +%Y%m%d_%H%M)
LOG_DIR=logs
STATUS=results/phase6a12_phase6a13_master_status_${TS}.md
mkdir -p $LOG_DIR

echo "# Phase 6A.12 + 6A.13 串行任务进度" > $STATUS
echo "" >> $STATUS
echo "开始时间：$(date)" >> $STATUS
echo "" >> $STATUS
echo "## 进度" >> $STATUS

log_status() {
    echo "- [$(date +%H:%M:%S)] $1" >> $STATUS
    echo "[$(date +%H:%M:%S)] $1" >&2
}

# ==========================================================================
# Task 1：LongBench 任务级评测
# ==========================================================================
log_status "**Phase 6A.12 LongBench** START"

CUDA_VISIBLE_DEVICES=0 python experiments/step6a12_longbench_eval.py \
    --models qwen2-7b,llama-2-7b,llama-3-8b \
    --tasks qasper,multifieldqa_en \
    --n_samples 20 \
    > $LOG_DIR/phase6a12_longbench_${TS}.log 2>&1 \
&& log_status "**Phase 6A.12** DONE" \
|| log_status "**Phase 6A.12** FAILED（详见 logs）"

# ==========================================================================
# Task 2：Residual + Group size 消融
# ==========================================================================
log_status "**Phase 6A.13 Residual+Groupsize** START"

CUDA_VISIBLE_DEVICES=0 python experiments/step6a13_residual_groupsize_ablation.py \
    --models qwen2-7b,llama-2-7b,llama-3-8b \
    --residual_values 0,64,128,256 \
    --groupsize_values 32,64,128 \
    --prefix_len 1024 --eval_len 128 --n_samples 15 \
    > $LOG_DIR/phase6a13_ablation_${TS}.log 2>&1 \
&& log_status "**Phase 6A.13** DONE" \
|| log_status "**Phase 6A.13** FAILED（详见 logs）"

# ==========================================================================
echo "" >> $STATUS
echo "## 完成时间：$(date)" >> $STATUS
log_status "ALL DONE"
