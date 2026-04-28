#!/usr/bin/env bash
# Phase 6A.11：完成 PLAN_v2 P0/P1 待办任务 1/4/5
#
# Task 1（P0）：batch>1 扫描 —— 3 模型 × bs={4} × ctx={2048,8192}（bs=1 已有数据，复用）
# Task 5（P1）：Llama-2-7B / Llama-3-8B 位宽消融
# Task 4（P1）：跨模型多配置 Pareto 出图（依赖 Task 1 完成）
#
# 用法：
#   nohup bash scripts/run_p0_p1_tasks.sh > logs/p0_p1.log 2>&1 &

set -e
cd /home/wangqizhu/research/adaptive_kv_quant
source venv/bin/activate

TS=$(date +%Y%m%d_%H%M)
OUT=results/phase6a11_p0_p1_${TS}
PREV=results/phase6a10_planv2_overnight_20260424_1844
LOG_DIR=$OUT/logs
mkdir -p $OUT $LOG_DIR $OUT/bs_scan $OUT/pareto
STATUS=$OUT/STATUS.md

echo "# Phase 6A.11 P0/P1 任务进度" > $STATUS
echo "" >> $STATUS
echo "开始时间：$(date)" >> $STATUS
echo "输出目录：$OUT" >> $STATUS
echo "" >> $STATUS
echo "## 进度" >> $STATUS
echo "" >> $STATUS

log_status() {
    echo "- [$(date +%H:%M:%S)] $1" >> $STATUS
    echo "[$(date +%H:%M:%S)] $1" >&2
}

# ===========================================================================
# Task 1：batch>1 系统扫描（bs=4，ctx∈{2048,8192}，3 模型）
# ===========================================================================
log_status "**Task 1** START: batch>1 系统扫描"

run_bs_scan() {
    local model_label=$1
    local awq_path=$2
    local pmap=$3
    local bs=$4
    local outd=$OUT/bs_scan/${model_label,,}_bs${bs}
    mkdir -p $outd

    log_status "  - $model_label bs=$bs ..."
    CUDA_VISIBLE_DEVICES=0 python experiments/step6a5b_singlecard_v2_kivihqq.py \
        --awq_model "$awq_path" \
        --precision_map_file "$pmap" \
        --ctx_lengths 2048,8192 --n_warmup 2 --n_runs 5 --gen_length 128 \
        --batch_size $bs \
        --model_label "$model_label" \
        --out_dir "$outd" \
        > $LOG_DIR/task1_${model_label,,}_bs${bs}.log 2>&1 \
    && log_status "  - $model_label bs=$bs DONE" \
    || log_status "  - $model_label bs=$bs FAILED"
}

# Qwen2-7B bs=4
run_bs_scan "Qwen2-7B" \
    "models/qwen2-7b-awq" \
    "results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json" \
    4

# Llama-2-7B bs=4
run_bs_scan "Llama-2-7B" \
    "models/llama-2-7b-awq" \
    "$PREV/llama-2-7b/sensitivity/precision_map_2p5bit.json" \
    4

# Llama-3-8B bs=4
run_bs_scan "Llama-3-8B" \
    "models/llama-3-8b-awq" \
    "$PREV/llama-3-8b/sensitivity/precision_map_2p5bit.json" \
    4

log_status "**Task 1** END"

# ===========================================================================
# Task 5：Llama-2-7B / Llama-3-8B 位宽消融
# ===========================================================================
log_status "**Task 5** START: Llama 位宽消融"

run_bitwidth_ablation() {
    local model_label=$1
    local awq_path=$2
    local sens_file=$3
    local total_layers=$4
    local outd=$OUT/bitwidth_ablation_${model_label,,}
    mkdir -p $outd

    log_status "  - $model_label bitwidth ablation ..."
    CUDA_VISIBLE_DEVICES=0 python experiments/step6a10c_bitwidth_ablation.py \
        --awq_model "$awq_path" \
        --sensitivity_file "$sens_file" \
        --out_dir "$outd" \
        --int4_counts 0,4,7,12 \
        --total_layers $total_layers \
        --prefix_len 1024 --eval_len 128 --n_samples 15 \
        --model_label "$model_label" \
        > $LOG_DIR/task5_${model_label,,}.log 2>&1 \
    && log_status "  - $model_label bitwidth ablation DONE" \
    || log_status "  - $model_label bitwidth ablation FAILED"
}

# Llama-2-7B 位宽消融
run_bitwidth_ablation "Llama-2-7B" \
    "models/llama-2-7b-awq" \
    "$PREV/llama-2-7b/sensitivity/sensitivity.json" \
    32

# Llama-3-8B 位宽消融
run_bitwidth_ablation "Llama-3-8B" \
    "models/llama-3-8b-awq" \
    "$PREV/llama-3-8b/sensitivity/sensitivity.json" \
    32

log_status "**Task 5** END"

# ===========================================================================
# Task 4：跨模型多配置 Pareto 出图
# ===========================================================================
log_status "**Task 4** START: Pareto v5 多模型多 ctx/bs 出图"

CUDA_VISIBLE_DEVICES=0 python experiments/step6a10a_pareto_plot_v5.py \
    --overnight_dir $PREV \
    --bs_scan_dir $OUT/bs_scan \
    --out_dir $OUT/pareto \
    > $LOG_DIR/task4_pareto.log 2>&1 \
&& log_status "**Task 4** END" \
|| log_status "**Task 4** FAILED"

# ===========================================================================
echo "" >> $STATUS
echo "## 完成时间：$(date)" >> $STATUS
log_status "ALL DONE: $OUT/"
