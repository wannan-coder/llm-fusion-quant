#!/usr/bin/env bash
# 串行重跑 5 个有问题的实验，用正确的 model_label 替换旧数据。
set -e
cd /home/wangqizhu/research/adaptive_kv_quant
source venv/bin/activate

OUT=results/phase6a10_planv2_overnight_20260424_1844

echo "=== [1/5] Llama-2-7B 6A.5b system bench ===" >&2
CUDA_VISIBLE_DEVICES=0 python experiments/step6a5b_singlecard_v2_kivihqq.py \
    --awq_model models/llama-2-7b-awq \
    --precision_map_file $OUT/llama-2-7b/sensitivity/precision_map_2p5bit.json \
    --ctx_lengths 512,2048,4096,8192 --n_warmup 2 --n_runs 5 --gen_length 128 \
    --model_label "Llama-2-7B" \
    --out_dir $OUT/llama-2-7b/system

echo "=== [2/5] Llama-2-7B 6A.8b PPL bench ===" >&2
CUDA_VISIBLE_DEVICES=0 python experiments/step6a8b_autoregressive_ppl_v2_kivihqq.py \
    --awq_model models/llama-2-7b-awq \
    --precision_map_file $OUT/llama-2-7b/sensitivity/precision_map_2p5bit.json \
    --n_samples 20 --prefix_len 1024 --eval_len 128 \
    --model_label "Llama-2-7B" \
    --out_dir $OUT/llama-2-7b/ppl

echo "=== [3/5] Llama-3-8B 6A.5b system bench ===" >&2
CUDA_VISIBLE_DEVICES=0 python experiments/step6a5b_singlecard_v2_kivihqq.py \
    --awq_model models/llama-3-8b-awq \
    --precision_map_file $OUT/llama-3-8b/sensitivity/precision_map_2p5bit.json \
    --ctx_lengths 512,2048,4096,8192 --n_warmup 2 --n_runs 5 --gen_length 128 \
    --model_label "Llama-3-8B" \
    --out_dir $OUT/llama-3-8b/system

echo "=== [4/5] Llama-3-8B 6A.8b PPL bench ===" >&2
CUDA_VISIBLE_DEVICES=0 python experiments/step6a8b_autoregressive_ppl_v2_kivihqq.py \
    --awq_model models/llama-3-8b-awq \
    --precision_map_file $OUT/llama-3-8b/sensitivity/precision_map_2p5bit.json \
    --n_samples 20 --prefix_len 1024 --eval_len 128 \
    --model_label "Llama-3-8B" \
    --out_dir $OUT/llama-3-8b/ppl

echo "=== [5/5] Qwen2-7B multi-ctx PPL n=30（解决 ctx=4096 方差问题）===" >&2
CUDA_VISIBLE_DEVICES=0 python experiments/step6a10b_multi_ctx_ppl.py \
    --awq_model models/qwen2-7b-awq \
    --precision_map_file results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json \
    --out_dir $OUT/multi_ctx_ppl_qwen2-7b \
    --prefix_lens 512,1024,2048,4096 --eval_len 128 --n_samples 30 \
    --model_label qwen2-7b

echo "=== ALL DONE ===" >&2
