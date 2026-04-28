# `scripts/run_longbench_ablations.sh` 模块说明

## 作用

串行运行 Phase 6A.12（LongBench）+ Phase 6A.13（residual + groupsize 消融）两个任务。
完成 PLAN_v2 §5 与 §4 必做的"任务级证据"+"消融章节"。

## 输入

无 CLI 参数。脚本顶部硬编码：
- `n_samples=20`（LongBench）
- `n_samples=15`（PPL ablation）
- 模型：qwen2-7b, llama-2-7b, llama-3-8b
- 任务：qasper, multifieldqa_en
- residual values: 0, 64, 128, 256
- groupsize values: 32, 64, 128

## 输出

- LongBench 数据：`results/phase6a12_longbench_<ts>/`
- 消融数据：`results/phase6a13_residual_groupsize_<ts>/`
- 主调度状态：`results/phase6a12_phase6a13_master_status_<ts>.md`
- 完整日志：`logs/phase6a12_longbench_<ts>.log` + `logs/phase6a13_ablation_<ts>.log`

## 时间预算

- Phase 6A.12：~2 hr（18 个 (model, task, config) × 6 min）
- Phase 6A.13：~30 min（21 个 (model, hyperparam) × 1.5 min）
- 总计：~2.5 hr

## 后台运行

```bash
nohup bash scripts/run_longbench_ablations.sh > logs/longbench_ablations.log 2>&1 &
echo "PID: $!"
tail -f results/phase6a12_phase6a13_master_status_*.md
```

## 失败处理

每个 task 用 `&&` / `||` 单独捕获，单点失败不影响后续。
失败的 task 在 STATUS 记 FAILED，可用对应 step 脚本单独重跑。

## 与其他模块依赖

- `experiments/step6a12_longbench_eval.py`
- `experiments/step6a13_residual_groupsize_ablation.py`
- 间接依赖：`eval/longbench_eval.py`、`eval/autoregressive_ppl.py`
- HuggingFace `THUDM/LongBench` 数据集（首次运行会下载到 `datasets_cache/`）
