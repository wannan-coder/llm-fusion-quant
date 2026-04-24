# 结果目录说明：Phase 6A.6 冒烟（暴露 fused kernel 质量塌陷）

> ⚠ **这是 `--quick` 冒烟的结果（n_samples=3, ctx=2048），原本计划只用来验证脚本。**
> ⚠ 但已经暴露了 fused kernel 的根本设计问题，全量未跑。
> 详细诊断见 [`../../docs/phase6a6_quality_collapse.md`](../../docs/phase6a6_quality_collapse.md)

## 关键发现

| 配置 | Oracle PPL (ctx=2048, n=3) | 解读 |
|---|---|---|
| AWQ + FP16 KV | **2.73** | 不量化 KV，质量上界 |
| AWQ + HQQ KV2 | **30.60** | 同位宽 baseline，重度退化但生成可读 token |
| AWQ + Fused INT2 | **1094.90** | 35× 于 HQQ KV2，**生成乱码** |
| AWQ + Fused Adaptive 2.5 | **1797.95** | 比 Fused INT2 还差，**INT4 层未挽救质量** |

生成文本的高频重复 token（`[sizeof / dbe`）是 KV 量化误差导致 attention 退化的典型征兆。
n=3 数值有方差，但 35–60× 的差距远超方差范围。

## 文件清单

| 文件 / 目录 | 内容 |
|---|---|
| `comparison.md` | 自动生成的 4 配置 PPL 对比表 |
| `oracle_scores.json` | 各配置的 mean PPL + per-sample PPL + 耗时 |
| `generations/awq_<config>_ctx2048.json` | 各配置生成的 3 个样本的 token id |
| `RESULTS_README.md` | 本文件 |

## 怎么用这个目录

1. **`comparison.md`** 看数字。
2. **解码 `generations/` 看真实退化模式**：
   ```bash
   source venv/bin/activate
   python -c "
   import json
   from transformers import AutoTokenizer
   tok = AutoTokenizer.from_pretrained('models/qwen2-7b-awq', trust_remote_code=True)
   for cfg in ['awq_fp16kv','awq_hqq_kv2','awq_fused_int2','awq_fused_adaptive']:
       with open(f'results/phase6a6_fused_oracle_ppl_qwen2-7b_20260424_1644/generations/{cfg}_ctx2048.json') as f:
           gens = json.load(f)
       print(cfg, ':', repr(tok.decode(gens[0][:60])))
   "
   ```
3. **`docs/phase6a6_quality_collapse.md`** 读根因（fused kernel 用 V-style 量化 K）和修复路径选项。

## 对前序结果的连带影响

- **Phase 6A.5（`phase6a5_singlecard_fixed_*`）的 +17% tps 数据真实但意义无效** —— 测的是"产生
  乱码的快 kernel" vs "产生可读文本的慢 kernel"。
- **旧 Phase 5D 的 30–42% PPL 增益**用的是 HQQ Adaptive（正确 K-per-channel 布局），不是
  Fused Adaptive。两套数据不能拼成完整证据。
- **PLAN_v2 主线在当前 fused kernel 实现下不成立**，必须先修 kernel。

## 不该做的事

- 不要在该 fused 实现上跑全量 6A.6 / Exp-A — 只会确认坏结果。
- 不要修改一两行参数试图"调好" — 这是布局问题不是参数问题。
