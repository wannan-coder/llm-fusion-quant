# `scripts/run_niah.sh` 模块说明

## 作用

Phase 6A.14 主调度器：串行运行 NIAH 评测（Task A）+ 热图生成（Task B）。

## 输入

无 CLI 参数，脚本顶部硬编码：
- 模型：qwen2-7b, llama-2-7b, llama-3-8b
- depths：0.1, 0.25, 0.5, 0.75, 0.9
- 每模型的 ctx_lengths 由 step6a14_niah.py 内部按 max_position 决定

## 输出

- NIAH 数据：`results/phase6a14_niah_<ts>/`（含 comparison.md、all_results.json、per-config JSON、heatmaps/）
- 主调度状态：`results/phase6a14_niah_master_status_<ts>.md`
- 完整日志：`logs/phase6a14_niah_<ts>.log` + `logs/phase6a14_niah_plot_<ts>.log`

## 时间预算

- Task A NIAH 评测：~1 hr（500 trial × ~7s 平均）
- Task B 热图生成：~10s（无 GPU）
- 总计：~1 hr

## 后台运行

```bash
nohup bash scripts/run_niah.sh > logs/niah.log 2>&1 &
echo "PID: $!"
tail -f results/phase6a14_niah_master_status_*.md
```

## 失败处理

- 单 task 用 `&&` / `||` 捕获，失败标 FAILED 但不停后续
- Task B 检查 `all_results.json` 存在性，若 Task A 失败则跳过

## 与其他模块依赖

- `experiments/step6a14_niah.py`
- `experiments/step6a14_niah_plot.py`
- 间接：`eval/needle_in_haystack.py`、`quantization/kivi/fused_attention_v2.py`
- HF datasets `wikitext-103-raw-v1`（首次自动下载）
