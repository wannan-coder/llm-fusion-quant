# Phase 5D：自回归 PPL 评测计划

## 一、为什么需要 Phase 5D

Phase 4（W4+KV2，均匀 INT2）和 Phase 5B（W4+自适应 KV，2.5 bit）的 teacher-forcing PPL
完全相同（均为 7.3433），无法用数据支撑"自适应方案优于均匀 INT2"的核心论点。

根本原因：`eval/run_ppl.py` 采用滑动窗口 teacher-forcing，整段文本一次 forward，
不建 KV cache，KV 量化策略对结果没有任何影响。

**Phase 5D 改用自回归评测**：
- prefill 前 N token（建立 KV cache）
- 逐 token 步进后续 M token（每步从 KV cache 读取历史注意力）
- 量化误差随序列长度在 KV cache 内真实累积
- INT2 敏感层的误差拉高预测 NLL，使方案间 PPL 出现可测量差距

## 二、方案设计

### 对比方法

| 方法 | KV 量化 | 期望 PPL 排名 |
|---|---|---|
| fp16 | 无（DynamicCache）| 最低（精度上界）|
| w4kv4 | 均匀 INT4 | 略高于 fp16 |
| adaptive | per-layer INT4/INT2（2.5 bit）| 应低于 w4kv2 |
| w4kv2 | 均匀 INT2（Phase 4 基线）| 最高（精度下界）|

### 评测参数

| 参数 | 值 | 说明 |
|---|---|---|
| context_lengths | [512, 2048] | 越长误差累积越多，2048 信号更强 |
| eval_len | 128 | 每样本评测的续写 token 数 |
| n_samples | 50 | 50 × 128 = 6400 评测 token，统计显著性足够 |
| dataset | wikitext-2 test | 与 Phase 1–4 PPL 一致，不使用训练集 |

### 期望结论

- context=512：差距较小（KV 误差累积短）
- context=2048：差距更明显，自适应应明显优于均匀 INT2

若 adaptive PPL < w4kv2 PPL（差距 > 0.01），则核心论点成立：
"在相同平均 bit 数下，对敏感层使用 INT4 的自适应方案生成质量优于均匀 INT2"。

## 三、实现文件

| 文件 | 作用 |
|---|---|
| `experiments/step5d_gen_quality.py` | 主评测脚本 |
| `results/gen_quality_qwen2-7b_single_YYYYMMDD_HHMM/` | 输出目录 |
| `docs/phase5d_troubleshooting.md` | 问题记录（运行中更新）|

## 四、运行命令

```bash
cd ~/research/adaptive_kv_quant && source venv/bin/activate
mkdir -p logs

nohup python experiments/step5d_gen_quality.py \
    --single_gpu \
    --sensitivity_dir results/sensitivity_qwen2-7b_single_20260422_1433 \
    > logs/gen_quality_single.log 2>&1 & echo "PID: $!"
```

快速验证（只跑 ctx=512，跳过 FP16 和 KV4）：
```bash
python experiments/step5d_gen_quality.py \
    --single_gpu \
    --sensitivity_dir results/sensitivity_qwen2-7b_single_20260422_1433 \
    --context_lengths 512 \
    --n_samples 20 \
    --skip_fp16 --skip_kv4
```

## 五、运行记录

| 日期 | 版本 | 命令 | 状态 | 输出目录 |
|---|---|---|---|---|
| 2026-04-23 | v1（自回归 PPL，有问题）| step5d --n_samples 50 --context_lengths 512 2048 | ❌ 已终止（P5D-001）| `results/gen_quality_qwen2-7b_single_20260423_0947/` |
| 2026-04-23 | v2（Oracle PPL，修复后）| step5d --n_samples 50 --context_lengths 512 2048 --gen_len 128 | ✅ 完成（1535s）| `results/gen_quality_qwen2-7b_single_20260423_1049/` |

## 六、Phase 5D 结果摘要

| 方法 | ctx=512 Oracle PPL | ctx=2048 Oracle PPL |
|---|---|---|
| FP16（无量化）| 1.82 | 1.84 |
| W4+KV4（均匀 INT4）| 1.94 | 2.36 |
| **W4+自适应 KV（本方案）** | **5.08** | **10.56** |
| W4+KV2（均匀 INT2）| 8.73 | 15.18 |

**核心结论**：
- 排序正确：fp16 < kv4 < adaptive < kv2（两个 ctx 均如此）✅
- 自适应 vs 均匀 INT2（ctx=512）：oracle PPL 低 **41.8%**（5.08 vs 8.73）✅
- 自适应 vs 均匀 INT2（ctx=2048）：oracle PPL 低 **30.5%**（10.56 vs 15.18）✅
- **核心贡献成立**：相同平均 bit 数下，敏感层使用 INT4 的自适应方案生成质量显著优于均匀 INT2

## 六、预期风险

| 风险 | 可能性 | 应对 |
|---|---|---|
| adaptive vs w4kv2 差距过小（< 0.01 PPL）| 中 | 增加 n_samples 或 eval_len；改用 ctx=4096 |
| 显存不足（两方法不同时加载，应无问题）| 低 | 已在每次方法间 release_model() |
| 长 ctx 下 w4kv4/adaptive EOS 提前（P5-005）| 低 | 自回归 PPL 采用 teacher-forced decode，不受 EOS 影响 |
