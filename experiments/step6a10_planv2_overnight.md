# `experiments/step6a10_planv2_overnight.py` 模块说明

## 作用

PLAN_v2 主线 4 件事 + 第二/第三模型扩展的 **overnight 编排脚本**。串行跑 7 个 phase，
每个 phase 失败不影响后续，进度实时写入 `STATUS.md`，全部走 subprocess 与已有脚本解耦。

## 7 个 Phase

| Phase | 内容 | GPU 需要？ |
|---|---|---|
| A | Pareto 散点图（从 6A.5b + 6A.8b 现成数据出 PNG）| 否 |
| B | Qwen2-7B 多 ctx PPL（prefix ∈ {512,1024,2048,4096}）| 是 |
| C | Qwen2-7B Adaptive 位宽消融（INT4 层数 ∈ {0,4,7,12}）| 是 |
| D | Qwen2-7B Kernel time breakdown（decode 阶段时间分解）| 是 |
| E | Llama2-7B 完整流水线（AWQ + sensitivity + 6A.5b + 6A.8b + 多 ctx PPL）| 是 |
| F | Llama-3-8B 完整流水线（同 E）| 是 |
| G | 综合 RESULTS_OVERVIEW_v2.md（汇总各 phase 状态 + 数据目录地图）| 否 |

## 输入 / 输出

通过 CLI 无参数，硬编码路径在脚本顶部常量：
- `QWEN2_AWQ`、`QWEN2_PMAP`、`QWEN2_SENS` — Qwen2-7B 现有数据
- `LLAMA2_FP16`、`LLAMA3_FP16` — 待 AWQ 量化的 FP16 模型路径

输出：`results/phase6a10_planv2_overnight_<YYYYMMDD_HHMM>/`

```
phase6a10_planv2_overnight_<ts>/
├── STATUS.md                        实时进度（每个 phase 时间戳 + 状态）
├── RESULTS_OVERVIEW_v2.md           最终综合 md（Phase G）
├── pareto/                          Phase A
├── multi_ctx_ppl_qwen2-7b/          Phase B
├── bitwidth_ablation_qwen2-7b/      Phase C
├── kernel_breakdown_qwen2-7b/       Phase D
├── llama-2-7b/                      Phase E
│   ├── sensitivity/
│   ├── system/
│   ├── ppl/
│   └── multi_ctx_ppl/
├── llama-3-8b/                      Phase F（同 E 结构）
├── configs/                         动态生成的 awq_<model>.yaml + adaptive_kv_<model>.yaml
└── logs/<phase>.log                 每个 phase 的完整 stdout/stderr
```

## 后台运行

```bash
cd ~/research/adaptive_kv_quant && source venv/bin/activate
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup python experiments/step6a10_planv2_overnight.py \
    > logs/overnight.log 2>&1 &
echo "PID: $!"

# 进度查看
tail -f results/phase6a10_planv2_overnight_*/STATUS.md
```

## 时间预算

预计 6–8 小时：
- A: <1 分钟
- B: ~25 分钟
- C: ~30 分钟
- D: ~10 分钟
- E: ~2.5 小时（AWQ 40min + sensitivity 60min + 三个 bench 50min）
- F: ~3 小时（8B 模型更慢，可能 OOM 风险）
- G: <1 分钟

## 失败处理

每个 phase 用 try/except 包裹。失败的 phase 在 STATUS.md 标记 FAILED，写错误前 200 字符。
后续 phase 继续。完成后可单独重跑失败项（用对应 `step6a10x_*.py` 脚本）。

**最大风险**：
- AWQ 量化可能因 Llama 模型架构差异失败 → E/F 整体失败
- Llama-3-8B 在 24GB RTX 4090 上 AWQ 量化 + 后续 bench 可能 OOM
- 6A.5b/6A.8b 脚本里 `out_dir` 写死 `qwen2-7b` 字符串，本脚本通过 copytree 解决

## 与其他模块依赖

- `experiments/step6a10a_pareto_plot.py` (Phase A)
- `experiments/step6a10b_multi_ctx_ppl.py` (Phase B / E5 / F5)
- `experiments/step6a10c_bitwidth_ablation.py` (Phase C)
- `experiments/step6a10d_kernel_breakdown.py` (Phase D)
- `quantization/awq_quantize.py` (E1 / F1)
- `experiments/step5a_kv_sensitivity.py` (E2 / F2)
- `experiments/step6a5b_singlecard_v2_kivihqq.py` (E3 / F3)
- `experiments/step6a8b_autoregressive_ppl_v2_kivihqq.py` (E4 / F4)
