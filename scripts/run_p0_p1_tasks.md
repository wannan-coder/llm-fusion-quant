# `scripts/run_p0_p1_tasks.sh` 模块说明

## 作用

Phase 6A.11 主调度器：完成 PLAN_v2 P0/P1 待办任务 1 / 4 / 5。串行运行：
1. **Task 1**：batch=4 系统扫描（3 模型 × ctx∈{2048, 8192}）—— 复用 6A.5b 脚本
2. **Task 5**：Llama-2-7B / Llama-3-8B 位宽消融 —— 复用 6A.10c 脚本
3. **Task 4**：跨模型多配置 Pareto 出图 —— 调用 v5 plot

bs=1 数据已在 `phase6a10_planv2_overnight_*` 中，**不重复测**。

## 输入

无 CLI 参数（路径在脚本顶部硬编码）。

## 输出

`results/phase6a11_p0_p1_<YYYYMMDD_HHMM>/`：

```
phase6a11_p0_p1_<ts>/
├── STATUS.md                       实时进度
├── bs_scan/
│   ├── qwen2-7b_bs4/               Qwen2 bs=4 系统数据
│   ├── llama-2-7b_bs4/             Llama2 bs=4 系统数据
│   └── llama-3-8b_bs4/             Llama3 bs=4 系统数据
├── bitwidth_ablation_llama-2-7b/   Llama2 位宽消融
├── bitwidth_ablation_llama-3-8b/   Llama3 位宽消融
├── pareto/
│   ├── pareto_main_ctx{2048,8192}_bs{1,4}.{png,pdf}     × 4 主图
│   ├── pareto_supp_full_ctx{2048,8192}_bs{1,4}.{png,pdf} × 4 补充图
│   └── pareto_data_all.json
└── logs/                           各子任务完整 stdout
```

## 时间预算

- Task 1: 3 × ~10 min (bs=4 比 bs=1 慢)= 30 min
- Task 5: 2 × ~30 min（4 个 INT4 layer × 5 配置 × 15 chunks × ~5s）= 1 hr
- Task 4: <1 min
- 总计：~1.5 小时

## 后台运行

```bash
nohup bash scripts/run_p0_p1_tasks.sh > logs/p0_p1.log 2>&1 &
echo "PID: $!"
tail -f results/phase6a11_p0_p1_*/STATUS.md
```

## 失败处理

每个 task 用 `&&` / `||` 单独捕获，单点失败不影响后续。
失败的 task 在 STATUS.md 记 FAILED，可用对应 step 脚本单独重跑。
