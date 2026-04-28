# `scripts/run_system_full_grid.sh` 模块说明

## 作用

Phase 6A.17 后台调度器：单任务（系统侧 5 配置 × 3 模型 × 6 (ctx,bs) 完整 grid）。

## 输入

无 CLI 参数，硬编码：
- 模型：qwen2-7b, llama-2-7b, llama-3-8b
- ctx：2048, 4096, 8192
- bs：1, 4
- 5 配置：FP16 / HQQ INT2 / Triton INT4 / Triton Adaptive 2.5 / Triton INT2

## 输出

- 数据：`results/phase6a17_system_full_grid_<ts>/`
- 调度状态：`results/phase6a17_master_status_<ts>.md`
- 完整日志：`logs/phase6a17_<ts>.log`

## 时间预算

~90-120 min（90 cells × ~60 sec/cell + 模型加载开销）

## 后台运行

```bash
nohup bash scripts/run_system_full_grid.sh > logs/system_full_grid_main.log 2>&1 &
echo "PID: $!"

# 实时观察进度
tail -f results/phase6a17_system_full_grid_*/status.md
```

## 与其他模块依赖

- `experiments/step6a17_system_full_grid.py`（核心驱动）
- 单卡（CUDA_VISIBLE_DEVICES=0）
- venv 已激活

## 中断恢复

不支持自动续跑。如中途崩溃，删 `results/phase6a17_*` 重新跑。

如想跳过已完成模型，加 `--models llama-3-8b` 单独跑剩余模型，
但需要手动合并 `all_results.json`（暂不做）。
