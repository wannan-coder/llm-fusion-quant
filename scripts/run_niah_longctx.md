# `scripts/run_niah_longctx.sh` 模块说明

## 作用

Phase 6A.14c 主调度器：串行运行 Qwen2-7B 长 ctx NIAH 评测（Task A）+ 热图生成（Task B）。

## 输入

无 CLI 参数，硬编码：
- 模型：仅 Qwen2-7B（Llama 系列 max_pos 不支持长 ctx）
- ctx：[16384, 32768]
- depths：[0.1, 0.25, 0.5, 0.75, 0.9]
- 3 needles per cell

## 输出

- NIAH 数据：`results/phase6a14c_niah_longctx_qwen2_<ts>/`
  - `comparison.md`、`all_results.json`、`qwen2-7b/<config>_results.json`
  - `heatmaps/`（Task B 后生成）
- 主调度状态：`results/phase6a14c_niah_longctx_master_status_<ts>.md`
- 完整日志：`logs/phase6a14c_niah_<ts>.log` + `logs/phase6a14c_plot_<ts>.log`

## 时间预算

- Task A：~1.3 hr（90 trials × ~45s/trial 平均）
  - ctx=16K trial 约 30s，ctx=32K trial 约 60s
- Task B：~10 sec
- **总：~1.3-1.5 hr**

## 后台运行

```bash
nohup bash scripts/run_niah_longctx.sh > logs/niah_longctx.log 2>&1 &
echo "PID: $!"
tail -f results/phase6a14c_niah_longctx_master_status_*.md
```

## 失败处理

- 单 task 用 `&&` / `||` 捕获，失败标 FAILED 但不停后续
- Task B 检查 `all_results.json` 存在性，若 Task A 失败则跳过

## 与其他模块依赖

- `experiments/step6a14c_niah_longctx_qwen2.py` —— NIAH 驱动（仅 Qwen2）
- `experiments/step6a14_niah_plot.py` —— 热图脚本（复用，自动按 model 生成）
- 间接：`eval/needle_in_haystack.py`、`quantization/kivi/fused_attention_v2.py`
- HF datasets `wikitext-103-raw-v1`（已缓存）

## 重要预期

如果跑出 INT2 在 ctx=32K 显著掉线 → 论文加分（找到 Adaptive 优势放大的场景）。
如果三配置仍 ≥95% accuracy → 论文叙事："v2 量化在 32K 下仍然安全"，主张降级。
