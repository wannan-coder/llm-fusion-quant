# `experiments/step6a18_pareto_plot_v6.py` 模块说明

## 0. 为什么需要这个脚本（论文驱动的动机）

> **顶层研究动机（领域 → 问题 → 解决 → 效果）见 [`docs/thesis_motivation.md`](../docs/thesis_motivation.md)。**
> 本节只讲"在主线动机已固定的前提下，为什么 v5 主图必须升级为 v6"——是论文叙事修订 + 数据齐了之后的具体落地。

### 0.1 论文叙事的演化把 v5 主图变得不够用

论文主张（Phase 6A.16 后修订）：**"在 2-3 bit memory regime 内，sensitivity-aware
allocation 严格优于 uniform INT2"**。这句话的支撑必须是一张**同时呈现 4 个位宽档位**
的 Pareto 图：

```
FP16 KV (16 bit, 上界)  ≈  INT4 (4 bit)  →  Adaptive (2.5 bit, ours)  →  INT2 (2 bit)
                              KV 几乎无损      Pareto 中间档              KV memory 最省
```

**v5 主图（[`results/phase6a11_p0_p1_*/pareto/`](../results/phase6a11_p0_p1_20260427_1745/pareto/)）只画了 3 个 useful 配置**（FP16 / Adaptive / INT2），没有 INT4。原因是 v5 时点
INT4 还没作为独立 baseline 测过——6A.16 [`uniform_int4_baseline`](../results/phase6a16_uniform_int4_baseline_20260428_1207/)
是在 v5 之后跑的。

### 0.2 没有 INT4 点，论文叙事不闭合

具体是哪里讲不通：

| 论文章节需要呈现的事实 | v5 图能呈现吗？ | v6 必须呈现 |
|---|---|---|
| Adaptive 比 uniform INT2 好 | ✅ | ✅ |
| INT4 KV 几乎无损（≤0.6% PPL）→ 论文叙事重定位的核心证据 | ❌ 没有 INT4 点 | ✅ INT4 蓝方块贴在 FP16 灰星位置 |
| Adaptive 是"质量 vs memory"的中间档 | ❌ 看不出 INT4 这个上限 | ✅ 4 点 frontier 单调 |
| Llama-2 ctx=8192 bs=4 边界场景 INT4 也跑得通 | ❌（v5 时 6A.17b 还没跑）| ✅ 含 INT4 19.7 GB peak |

### 0.3 顺带的数据修正

v5 时 Llama-2 ctx=8192 bs=4 的 Adaptive 被误标 OOM（PyTorch caching allocator
fragmentation 假阳性，详见 [`docs/phase6a17b_oom_fragmentation_fix.md`](../docs/phase6a17b_oom_fragmentation_fix.md)）。
6A.17b cold-start subprocess 修正后实际跑通。**v6 用修正后的数据**，让"杀手单点"
（FP16 OOM、3 个 Triton 量化都跑通）真正可以入图。

→ **这个脚本的存在不是"做了再补理由"，是论文叙事 + 数据修正同时累积到不能再用 v5 图的临界点**。

---

## 1. 作用

读取既有的 PPL 与系统数据，生成 4-config Pareto 散点图（4 (ctx, bs) × 2 mode = 16 张）。
**不重新跑实验**，纯 plot 阶段。

## 2. 与 v5 的关键差异

| 维度 | v5 | **v6** |
|---|---|---|
| useful 配置数 | 3（FP16 / Adaptive / INT2） | **4**（+ Fused INT4 v2） |
| INT4 PPL 来源 | 不存在 | **6A.16 uniform INT4 baseline** |
| 系统 tps 来源 | 6A.5b（Qwen2 bs=1）+ 6A.10（Llama bs=1）+ 6A.11（bs=4）拼装 | **6A.17 单一 grid**（84 cells 干净统一 run）|
| (8192, 4) Llama-2 OOM 状态 | Adaptive 误标 OOM（fragmentation 假阳性） | **6A.17b cold-start 修正版**：FP16 OOM、INT4/Adaptive/INT2 都跑通 |
| 图标题/坐标轴语言 | 英文 | **中文**（legend 配置 ID 仍英文，与代码 key 一致）|

## 3. 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--int4_dir` | `results/phase6a16_uniform_int4_baseline_20260428_1207` | INT4 PPL 来源（3 模型） |
| `--sys_grid_dir` | `results/phase6a17_system_full_grid_20260428_1557` | 系统 tps 来源（5 cfg × 3 model × 2 bs × 3 ctx） |
| `--sys_override_dir` | `results/phase6a17b_oom_boundary_rerun_gpu1_20260428_2014` | (8192, 4) Llama-2 OOM 修正 |
| `--qwen2_ppl` | `results/phase6a8b_*qwen2-7b_20260424_1755/ppl_results.json` | Qwen2 其他 4 配置 PPL |
| `--overnight_dir` | `results/phase6a10_planv2_overnight_20260424_1844` | Llama 其他 4 配置 PPL |
| `--out_dir` | `None` → 自动 `phase6a18_pareto_v6_with_int4_<TS>` | 输出目录 |

## 4. 输出

`<out_dir>/`：

- `pareto_data_all.json` — 全部 raw 数据（4 (ctx,bs) × 3 model × {useful, hqq_supp}）
- `RESULTS_OVERVIEW.md` — 结果说明（手写）
- `figures/`
  - `pareto_main_ctx<C>_bs<B>.{png,pdf}` × 4 — **主图**：4 useful 配置 + frontier 连线
  - `pareto_supp_full_ctx<C>_bs<B>.{png,pdf}` × 4 — **附录图**：log-x scale + HQQ 失败点
  - `README.md` — 图说明（手写）

(ctx, bs) 4 组合：(2048, 1), (2048, 4), (8192, 1), (8192, 4)。

## 5. PPL × bs 的注意

PPL 与 batch 无关（per-token NLL 不依赖 batch），所以所有 bs panel 共享 prefix=1024
的 PPL 值。论文 caption 必须明确这点。

## 6. 颜色 / 标记约定（与 6A.17 figures 对齐）

| 配置 | 颜色 | 标记 | 说明 |
|---|---|---|---|
| FP16 KV | 灰 `#777777` | 大空心 *（size=320） | 参照上界 |
| Fused INT4 v2 | 蓝 `#0072B2` | filled square | KV 几乎无损 baseline（v6 新增） |
| Fused Adaptive v2 | 绿 `#009E73` | filled diamond + 黑边（强调） | **ours** |
| Fused INT2 v2 | 橙 `#D55E00` | hollow circle | KIVI 默认 baseline |
| HQQ axis=0 / axis=1 | 红 / 暗红 | filled X / P | 仅 supp 出现，failure case |

注：v5 用蓝色画 INT2，v6 改为橙色 hollow circle，与 6A.17 figures 一致；INT4 占用蓝色实方块槽位。

## 7. 何时用

| 场景 | 用哪张图 |
|---|---|
| 论文 §Results 主图 | `figures/pareto_main_ctx2048_bs4.png`（推荐，bs=4 系统差最紧凑） |
| 论文 §Memory boundary discussion | `figures/pareto_main_ctx8192_bs4.png`（Llama-2 panel 杀手单点） |
| 论文 §Long-context | `figures/pareto_main_ctx8192_bs1.png` |
| 论文附录 §HQQ baseline failure | `figures/pareto_supp_full_*.png` |

## 8. 怎么跑

```bash
cd /home/wangqizhu/research/adaptive_kv_quant
source venv/bin/activate
python experiments/step6a18_pareto_plot_v6.py
```

无 GPU 需求，纯 matplotlib，~5 秒结束。

字体依赖：`Noto Sans CJK JP`（Ubuntu/Debian 上 `apt install fonts-noto-cjk` 即可）。

## 9. 调用关系

读：6A.16 / 6A.17 / 6A.17b / 6A.8b / 6A.10 → **不依赖任何模型权重 / GPU**。

下游：[`THESIS_DATA_INDEX.md`](../THESIS_DATA_INDEX.md) §1 主图链接已经更新到 6A.18 输出目录。
