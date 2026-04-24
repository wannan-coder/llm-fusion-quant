# `experiments/step6a7_fused_kivi_v2_oracle_ppl.py` 模块说明

## 作用

Phase 6A.7 入口脚本。在 6A.6 暴露 v1 fused kernel 质量塌陷后，本脚本验证
**v2 fused kernel（K-per-channel）是否修复了质量塌陷**，并验证 Adaptive 在 v2 上
是否仍优于均匀 INT2 → 闭合 PLAN_v2 主线。

## 与 6A.6 的差异

只改了一处：fused 配置走 v2 patch (`patch_model_for_fused_kv_v2` /
`patch_model_for_adaptive_fused_kv_v2`)。其余完全一致：
- 同样 4 配置（FP16 KV / HQQ KV2 / Fused INT2 / Fused Adaptive）
- 同样 wikitext-2 prompts
- 同样 oracle 协议（AWQ unpatched + DynamicCache）
- 同样 min_new_tokens 强制等长

→ 与 6A.6 结果直接可比。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--awq_model` | `models/qwen2-7b-awq` | AWQ 量化权重路径 |
| `--precision_map_file` | （必填） | Phase 5A 输出的 `precision_map_2p5bit.json` |
| `--n_samples` | 20 | wikitext-2 test 集采样数 |
| `--gen_len` | 128 | 强制 decode 步数 |
| `--context_lengths` | `2048 8192` | 评测上下文长度 |
| `--quick` | False | 冒烟（n=3, ctx=[2048]）|

**前置**：`CUDA_VISIBLE_DEVICES=0`（脚本断言单卡）

## 输出

`results/phase6a7_kivi_v2_oracle_ppl_qwen2-7b_<YYYYMMDD_HHMM>/` —— 结构与 6A.6 完全一致：
`comparison.md`、`oracle_scores.json`、`generations/`、`RESULTS_README.md`（自动生成）。

## 成功标准

1. **不再塌陷**：Fused INT2 v2 PPL ≤ HQQ KV2 PPL × 1.5
   （6A.6 的 v1 是 35×，远超此阈值）
2. **Adaptive 仍占优**：Fused Adaptive v2 PPL < Fused INT2 v2 PPL，差距 ≥ 10%（理想 ≥ 25%）
3. 配合 6A.5 系统数据 → 论文 Pareto 主线证据闭环

## 与其他模块依赖

- `quantization/kivi/fused_attention_v2.py` —— v2 cache 类
- `quantization/kivi/patch.py` —— 新增的 `patch_model_for_fused_kv_v2` 系列
- 不再使用 `quantization/kivi/fused_attention.py` 的 v1 cache（v1 仅留作历史对照）
