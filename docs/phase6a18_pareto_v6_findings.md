# Phase 6A.18：Pareto plot v6 升级日志

> 日期：2026-04-29
> 结果目录：[`results/phase6a18_pareto_v6_with_int4_20260429_1451/`](../results/phase6a18_pareto_v6_with_int4_20260429_1451/)

---

## 0. 为什么这个 phase 必须存在（动机）

> **顶层研究动机（领域 → 问题 → 解决 → 效果）见 [`thesis_motivation.md`](thesis_motivation.md)。**
> 本节只解释"在大动机不变的前提下，为什么 v5 主图被推下来要重出 v6"——是数据演化驱动的局部修订。

### 0.1 论文叙事调整 → 旧主图不能再用

时间线：

```
2026-04-27  v5 主图（3 个 useful 配置 FP16/Adaptive/INT2）出图，配 PLAN_v2 当时叙事
            "Adaptive 闭合 FP16↔INT2 质量差距 48%"

2026-04-28  Phase 6A.16 跑 INT4 baseline，发现 INT4 KV 几乎无损（≤0.6% PPL）
            → 论文叙事被推翻：既然 INT4 已经接近 FP16，"Adaptive 接近 FP16 quality"
            就不再是有意义的卖点。新叙事改为"在 2-3 bit memory regime 内严格优于
            uniform INT2"

2026-04-28  Phase 6A.17 跑系统侧完整 grid（5 cfg × 3 model × 2 bs × 3 ctx = 84 cells），
            含 INT4 system tps —— 数据齐了

2026-04-28  Phase 6A.17b cold-start subprocess 修正 v5 时 Llama-2 (8192,4) Adaptive
            被 fragmentation 误标 OOM 的假阳性

2026-04-29  ← 现在：必须重新出主图，因为：
            (a) 新叙事需要 INT4 点呈现"2-3 bit regime"概念
            (b) 系统数据从拼装升级为 6A.17 单一 grid（更干净）
            (c) 边界 OOM 状态需要用 6A.17b 修正版
```

→ Phase 6A.18 的存在不是"做了再补理由"，是**论文叙事调整 + 数据修正同时累积到必须重出图**。

### 0.2 新主图必须解决 v5 主图的 3 个具体缺陷

| 缺陷 | v5 现状 | v6 修复 |
|---|---|---|
| 论文新叙事"2-3 bit regime"找不到对应图 | 只有 3 个 useful 配置 | 加 INT4 第 4 点 |
| 跨 phase 拼装的系统数据有可比性问题 | 6A.5b/6A.10/6A.11 拼起来跑的时间不同、GPU 不同 | 切换到 6A.17 单一 grid |
| 边界场景 OOM 误判 | Llama-2 (8192,4) Adaptive 错标 OOM | 用 6A.17b cold-start 修正版 |

---

## 1. 改动概览

| 维度 | v5 | **v6** |
|---|---|---|
| useful 配置数 | 3 | **4**（+ Fused INT4 v2） |
| 系统数据来源 | 6A.5b + 6A.10 + 6A.11 拼装 | **6A.17 单一 grid** |
| Llama-2 (8192, 4) 状态 | Adaptive 误标 OOM | **6A.17b cold-start 修正版** |
| INT4 PPL 来源 | 不存在 | **6A.16 uniform INT4 baseline** |
| 图标题/坐标轴语言 | 英文 | **中文**（legend 配置 ID 仍英文） |
| 输出位置 | `phase6a11_*/pareto/` | `phase6a18_*/figures/` |

## 2. 实现踩坑记录

### 2.1 坑 1：6A.17 Qwen2 HQQ 整体 "skipped" 字符串

**触发**：第一次跑脚本就崩。

**症状**：
```
AttributeError: 'str' object has no attribute 'items'
```

**根因**：6A.17 driver 跑 Qwen2 时发现 HQQ 在 Qwen2 上 PPL 崩坏，主动跳过 system bench，写入：
```json
"awq_hqq_int2": {"skipped": "HQQ崩溃 on Qwen2"}
```
其中 `"skipped"` 不是 bs 值，value 也不是嵌套 dict 而是字符串。

**修复**：在 `_extract_cells()` 内做 dict / int 双重检查：
```python
if not isinstance(ctx_dict, dict):
    continue   # bs="skipped" 整体跳过
try:
    bs_int = int(bs_str)
except ValueError:
    continue
```

**预防**：以后任何读 6A.17 schema 的代码都要做这两层检查。

### 2.2 坑 2：6A.17b 单 cell schema 与 6A.17 grid schema 不一致

**触发**：写完 6A.17 解析代码后，套到 6A.17b override 路径上失败。

**症状**：第一次假设 6A.17b 与 6A.17 schema 一致（`{bs: {ctx: cell}}`），实际 6A.17b 是 single-cell 格式：
```json
{
  "model_key": "llama-2-7b",
  "config_key": "awq_fused_int4_v2",
  "ctx": 8192,
  "bs": 4,
  "result": {"8192": {"status": "ok", "decode_tps": {"mean": 20.77}, ...}}
}
```

**修复**：6A.17b override 路径单独写解析逻辑（直接读 `ctx`、`bs`、`result[str(ctx)]`），不复用 `_extract_cells()`。

**根因（设计层面）**：6A.17b 是 cold-start subprocess 修正（每 cell 一个 Python 进程），所以每个 JSON 是单 cell；6A.17 是单进程跑全 grid，所以 schema 嵌套。**两个目录 schema 永远不一致**——后续任何工具读两边时要分别处理。

### 2.3 坑 3：Qwen2 HQQ supp 点丢失

**触发**：第一版 v6 出图后，Qwen2 supp panel 没显示 HQQ 失败点，但 Llama 两个 panel 都有。

**症状**：Qwen2 supp panel 上少了 HQQ 失败点。

**根因**：6A.17 Qwen2 HQQ system 整体 skipped → `sys_data["HQQ INT2"]` 没有 Qwen2 cells → supp 拿不到 tps。但 Qwen2 HQQ 的 PPL 灾难性大（2076 / 50883）正是论文最强的 "transformers 内置 HQQ 不能做 KIVI" 证据，必须保留。

**修复**：增加 6A.5b fallback 路径，专门为 Qwen2 加载 axis-specific HQQ tps（仅 bs=1）。在 `assemble_hqq_for_supp()` 里优先用 axis-specific tps，否则降级到通用 HQQ INT2 tps。

### 2.4 坑 4：matplotlib 默认字体不支持中文

**触发**：图标题/坐标轴改中文后。

**症状**：
```
UserWarning: Glyph 22833 (\N{CJK UNIFIED IDEOGRAPH-5931}) missing from font(s) DejaVu Serif.
```

**根因**：默认字体 `DejaVu Serif` 不含 CJK 字符。

**修复**：先 `apt list --installed | grep noto-cjk` 确认系统有 `fonts-noto-cjk`，再把 matplotlib `font.sans-serif` 改成 `["Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]`，并加 `axes.unicode_minus: False`（中文字体下负号显示修复）。

**预防**：项目里所有 figure 出中文的 plot 脚本都要 import 这个字体配置。考虑后续提取到 `eval/plot_style.py` 共享。

## 3. 数据语义验证

### 3.1 Llama-2 ctx=8192 bs=4 修正前后对比

| Config | v5 (6A.11)             | v6 (6A.17b cold-start) | 修正状态 |
|---|---|---|---|
| FP16 KV          | OOM                    | **OOM (确认)**         | 一致，是真 OOM |
| HQQ Python INT2  | 11.74 tps (10.96 GB)   | 11.74 tps              | 一致 |
| Triton INT4      | (v5 没测)              | **20.77 tps (19.7 GB)** | 新数据 |
| Triton Adaptive  | OOM                    | **21.63 tps (18.1 GB)** | **修正：fragmentation 误判，实际跑通** |
| Triton INT2      | 21.86 tps (17.6 GB)    | 21.93 tps              | 一致 |

→ v6 主图（ctx=8192, bs=4 Llama-2 panel）能呈现完整故事：FP16 OOM、3 个 Triton 配置 peak memory 严格按 nbits 排序（17.6 / 18.1 / 19.7 GB），完美吻合解析模型。

### 3.2 INT4 几乎无损（v6 主图揭示）

| Model | FP16 PPL | INT4 PPL | Δ% |
|---|---|---|---|
| Qwen2-7B   | 5.316 | 5.330 | +0.27% |
| Llama-2-7B | 5.131 | 5.126 | −0.09%（INT4 数值上略低，是 noise）|
| Llama-3-8B | 6.235 | 6.272 | +0.58% |

→ 主图（zoom 模式）上 INT4 蓝方块几乎贴在 FP16 灰星位置上，视觉上直接呈现"INT4 KV 几乎无损"。

## 4. 论文叙事确认（v6 后）

旧叙事（v5 时）：

> "Adaptive 接近 FP16 quality，比 INT2 更优"

**v6 后新叙事**：

> "在 2-3 bit memory regime 内（介于 INT4 与 INT2 之间），sensitivity-aware allocation
> 严格优于 uniform INT2；INT4 几乎无损但占 60% 多 KV 内存。Adaptive 是 (memory, quality)
> Pareto 上的中间档。"

→ 这个叙事更扎实、更可辩护、更经得起审稿人质疑。

## 5. 后续 follow-up

- [ ] 论文 §Results 引用 v6 主图（具体路径见 [`THESIS_DATA_INDEX.md`](../THESIS_DATA_INDEX.md) §1）
- [ ] 答辩 PPT 用 `pareto_main_ctx2048_bs4.png`（推荐）和 `pareto_main_ctx8192_bs4.png`（杀手单点）
- [ ] 与 GEAR / MiKV 实证对比（如时间允许，否则放 §Limitations / Future Work，详见 [`docs/related_work_comparison.md`](related_work_comparison.md)）
