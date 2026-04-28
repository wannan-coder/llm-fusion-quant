# `scripts/run_int4_baseline.sh` 模块说明

## 作用

Phase 6A.16 调度器：单任务（Uniform INT4 PPL + 系统 bench）。

## 输入

无 CLI 参数，硬编码：
- 模型：qwen2-7b, llama-2-7b, llama-3-8b
- PPL：n=20, prefix=1024, eval=128
- 系统：ctx=2048, bs=1, n_runs=5

## 输出

- 数据：`results/phase6a16_uniform_int4_baseline_<ts>/`
- 调度状态：`results/phase6a16_int4_master_status_<ts>.md`
- 完整日志：`logs/phase6a16_int4_<ts>.log`

## 时间预算

~20-30 min（PPL 5 min + 系统 15 min + 模型加载 ~30 sec/model）

## 后台运行

```bash
nohup bash scripts/run_int4_baseline.sh > logs/int4_baseline_main.log 2>&1 &
echo "PID: $!"
tail -f results/phase6a16_int4_master_status_*.md
```

## 与其他模块依赖

- `experiments/step6a16_uniform_int4_baseline.py`（核心驱动）
