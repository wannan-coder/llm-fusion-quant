# Phase 6B：Jetson AGX Orin 64GB 边缘部署实验设计与执行指南

> 日期：2026-04-28
> 触发：将论文从单一数据中心场景（RTX 4090）扩展到边缘部署谱系（Jetson AGX Orin 64GB）
> 用户：你 —— 按本文档分阶段在 Jetson 上跑实验，记录进度
> 本文档作用：**唯一执行入口**。打开就能跟着做。

---

## 0. 为什么做 Jetson？一句话回答

> RTX 4090 上 KV memory 的瓶颈是**总量**（OOM 边界），Jetson 上 KV memory 的瓶颈是**带宽**（decode 是 memory-bound）。同一个 Adaptive 2.5-bit 方法在两个平台上以**两种不同机制**创造价值——这是论文从数据中心扩展到边缘的天然桥梁。

**论文新增章节叙事**：

> "We demonstrate adaptive sub-4-bit KV quantization across two deployment regimes:
> (1) datacenter-class serving on RTX 4090 where KV memory determines OOM boundary,
> (2) edge inference on Jetson AGX Orin 64GB where KV memory bandwidth determines
> decode throughput and energy per token."

---

## 1. 硬件 + 内存核算（执行前先记住）

### 1.1 Jetson AGX Orin 64GB 关键参数

| 维度 | 数值 |
|---|---|
| 内存类型 | **统一内存**（CPU+GPU 共享 64GB）|
| 内存带宽 | ~204 GB/s（4090 是 1008 GB/s，5× 慢）|
| GPU 算力 | ~5 TFLOPS FP16（4090 是 83 TFLOPS，17× 慢）|
| 功耗 | 15-60W（MAXN 模式）|
| 电源监控 | 内置（`tegrastats` 命令）|

### 1.2 实际可用 KV cache 内存

| 组件 | 占用 |
|---|---|
| Linux + JetPack 系统 | 3-4 GB |
| GUI（建议关闭）| 1-2 GB |
| Python + PyTorch + Triton runtime | 1-2 GB |
| AWQ 模型权重（7B/8B）| 3.5-4 GB |
| 激活 + workspace | 3-5 GB |
| **可用于 KV cache** | **~50-55 GB** |

### 1.3 单 batch 下各配置 max ctx 估算（Llama-2-7B 524 KB/token）

| nbits | KV @ ctx=32K | @ ctx=64K | @ ctx=128K |
|---|---|---|---|
| FP16 | 16 GB ✅ | 32 GB ✅ | 64 GB ❌（接近上限）|
| INT4 | 4 GB ✅ | 8 GB ✅ | 16 GB ✅ |
| Adaptive 2.5 | 2.5 GB ✅ | 5 GB ✅ | 10 GB ✅ |
| INT2 | 2 GB ✅ | 4 GB ✅ | 8 GB ✅ |

→ Llama-2-7B 实际上限是**模型 max_position**（原版 4K，长 ctx 版 32K），不是 Jetson 内存。
→ Llama-3-8B / Qwen2-7B 因 GQA，KV 更小，几乎不受 Jetson 内存限制。

---

## 2. 实验范围（已精简，4-5 天 Jetson 时间）

| Stage | 内容 | 时间 | 优先级 |
|---|---|---|---|
| 0 | 环境 + smoke 验证 | 0.5 天 | P0 |
| 1 | 跨平台对比子集（Llama-2 短-中 ctx）| 1 天 | P0 |
| 2 | 长 ctx push（Llama-2 16K-64K）| 1.5 天 | P0 |
| 3 | 能效分析（无新实验，纯分析）| 0.5 天 | P0 |
| 4 | OOM 边界探测（二分搜索）| 0.5 天 | P1 |
| 5 | （可选）Qwen2-7B 复跑 Stage 1 | 1 天 | P2 |

**核心 4 天即可拿到论文 §4.6 边缘部署章节全部数据**。

### 砍掉了什么 + 原因

| 砍掉项 | 原因 |
|---|---|
| ❌ Llama-3 + Qwen2 同等覆盖 | Jetson 上模型加载 2-3 min，不能像 4090 那样无脑扫 |
| ❌ 84-cell 完整 grid 复跑 | 大部分跟 4090 数据重复，论文不需要 |
| ❌ bs=4 + ctx>8K | 大批 OOM，浪费时间 |
| ❌ ctx=128K 全配置扫 | 模型 max_position 限制 |
| ❌ TensorRT-LLM 对比 | 工程量大，作 future work |

---

## 3. Stage-by-Stage 执行清单（**这是你每天要看的部分**）

### Stage 0：环境 + smoke（半天）

#### 3.0.1 前置检查

执行前在 Jetson 上：

```bash
# 检查 JetPack 版本
cat /etc/nv_tegra_release

# 检查可用内存
free -h

# 检查 GPU 状态
sudo tegrastats --interval 1000 | head -3
```

#### 3.0.2 一键环境配置

```bash
cd /path/to/adaptive_kv_quant
bash scripts/setup_jetson_env.sh
```

脚本会做：
1. 切到 MAXN 功率模式（开足全功率，benchmark 必需）
2. 关闭 swap（避免 unified memory 被换出污染测量）
3. 关闭 GUI（如果还开着）
4. 检查 Python imports（torch / triton / awq）
5. 检查 tegrastats 可用
6. 跑 smoke cell（Llama-2 ctx=2048 bs=1 INT2 v2，约 5-10 min）

#### 3.0.3 成功标准

- [ ] setup 脚本退出码 0
- [ ] smoke cell 输出 tps > 0
- [ ] tegrastats 采到 mean_power > 0
- [ ] peak memory 数字合理（< 10 GB）

#### 3.0.4 失败应急

| 失败类型 | 应急方案 |
|---|---|
| Triton 装不上 | 改 HQQ-only fallback driver（仍能拿大部分数据）|
| autoawq 装不上 | 改用 pre-quantized GGUF / GPTQ + llama.cpp |
| tegrastats 不可用 | 改用 `jetson-stats` Python 库 |
| 内存不够 4 GB 装模型 | 关 GUI、关其他进程 |

#### 3.0.5 当天要记录的（写入 `results/phase6b0_smoke_<date>/log.md`）

```markdown
# Phase 6B Stage 0 smoke 日志

日期：____
JetPack：____
PyTorch：____
Triton：____
autoawq：____

## 完成
- [x] setup_jetson_env.sh exit code 0
- [x] smoke cell tps：__ tps
- [x] mean_power：__ W

## 踩坑
- 坑 1：____
- 解决：____

## 下一步
进入 Stage 1
```

---

### Stage 1：跨平台对比子集（1 天）

#### 3.1.1 实验范围

- 模型：**仅 Llama-2-7B**
- ctx ∈ {2048, 8192}
- bs ∈ {1, 4}
- 5 配置（FP16 / HQQ / INT4 / Adaptive / INT2）
- 总 cell：5 × 2 × 2 = **20 cells**

#### 3.1.2 命令

```bash
cd /path/to/adaptive_kv_quant
nohup python experiments/jetson/step6b1_jetson_grid.py \
    --model llama-2-7b \
    --ctx 2048,8192 \
    --bs 1,4 > logs/phase6b1.log 2>&1 &

# 实时观察进度
tail -f results/phase6b1_jetson_grid_*/status.md
```

#### 3.1.3 时间预估

- 短 cell（ctx=2048）：~5 min
- 中 cell（ctx=8192）：~10-15 min
- 总计：**~3-5 hours**

#### 3.1.4 渐进顺序（脚本内置）

```
(2048, 1) → (8192, 1) → (2048, 4) → (8192, 4)
```

先 bs=1（轻），再 bs=4（重）；每档先短 ctx（必跑通），再长 ctx。

#### 3.1.5 成功标准

- [ ] ≥ 16/20 cells 跑通（OOM 几个可接受，特别是 (8192, 4) 的 FP16）
- [ ] 每 cell 拿到 tps + power + peak_mem
- [ ] Triton vs HQQ 加速比可计算

#### 3.1.6 当天要记录的

```markdown
# Phase 6B Stage 1 日志（cross-platform Llama-2-7B subset）

日期：____
开始时间：____  结束时间：____

## 完成情况
| Config   | (2048,1) | (8192,1) | (2048,4) | (8192,4) |
| FP16     | __ tps __ W | ... | ... | OOM/__ |
| HQQ      | ... | ... | ... | ... |
| INT4     | ... | ... | ... | ... |
| Adaptive | ... | ... | ... | ... |
| INT2     | ... | ... | ... | ... |

## 关键观察
- Triton 内部 nbits 差距：__%（4090 上是 ≤5%，Jetson 上预期更大）
- vs HQQ 加速比：__%（4090 上是 +14-87%）

## 踩坑
- ____
```

---

### Stage 2：长 ctx push（1.5 天）

#### 3.2.1 实验范围

- 模型：仅 Llama-2-7B（用支持长 ctx 的版本，max_position ≥ 32K）
- ctx ∈ {16384, 32768, 65536}
- bs = 1
- 5 配置（FP16 在 ctx=64K 接近 32 GB KV，可能 OOM 是数据点）
- 总 cell：5 × 3 = **15 cells**（含 OOM）

#### 3.2.2 命令

```bash
nohup python experiments/jetson/step6b2_long_ctx_push.py \
    --model llama-2-7b \
    --ctx 16384,32768,65536 > logs/phase6b2.log 2>&1 &

tail -f results/phase6b2_long_ctx_push_*/status.md
```

#### 3.2.3 时间预估

- ctx=16K：~10-15 min/cell × 5 = ~1 hr
- ctx=32K：~20-30 min/cell × 5 = ~2 hr
- ctx=64K：~40-60 min/cell × 4（FP16 跳过）= ~3 hr
- 总计：**~6-8 hours**（建议夜间跑）

#### 3.2.4 渐进顺序（脚本内置）

```
ctx=16K：5 配置全跑（必通）
ctx=32K：先 INT2/Adaptive（必通）→ INT4 → HQQ → FP16（可能 OOM）
ctx=64K：先 INT2 → Adaptive → INT4；FP16 跳过（必 OOM）
```

#### 3.2.5 成功标准

- [ ] 至少 12/15 cells 跑通
- [ ] FP16 在 ctx=64K 上数据点（OOM 或 tps 极低）
- [ ] Adaptive/INT2 在 ctx=64K 跑通

#### 3.2.6 论文卖点（跑通后）

> "On Jetson AGX Orin 64GB at ctx=64K bs=1, FP16 KV {OOM | runs at X tps},
> while our Adaptive 2.5-bit runs at Y tps with Z W average power. This
> establishes edge-deployable long-context inference as a practical capability
> enabled by sub-4-bit KV quantization."

---

### Stage 3：能效分析（半天，无新实验）

#### 3.3.1 操作

```bash
python experiments/jetson/step6b3_energy_analyzer.py \
    --grid_dir results/phase6b1_jetson_grid_<ts>/ \
    --longctx_dir results/phase6b2_long_ctx_push_<ts>/
```

#### 3.3.2 输出

- `results/phase6b3_energy_analysis_<ts>/`：
  - `energy_table.md`：5 配置 × cell tokens/Joule
  - `energy_per_token.png`：能效柱状图
  - `power_vs_tps.png`：功率 vs 吞吐散点

#### 3.3.3 论文用法

> "Compared to FP16 KV, our Adaptive 2.5-bit reduces energy per token by X%
> on Jetson at ctx=8K bs=1, demonstrating power-efficient edge inference."

---

### Stage 4：OOM 边界探测（半天）

#### 3.4.1 操作

```bash
python experiments/jetson/step6b4_oom_boundary.py \
    --model llama-2-7b --bs 1
```

脚本对 5 配置各做二分搜索，找 max_ctx。

#### 3.4.2 时间预估

- 每配置 ~3-5 个二分点 × 3-5 min = ~20 min
- 5 配置 × 20 min = **~2 小时**

#### 3.4.3 输出

`results/phase6b4_oom_boundary_<ts>/max_ctx.md`：

```
| Config   | max_ctx (bs=1) | KV @ max_ctx |
| FP16 KV  | ~__K | ~__ GB |
| HQQ      | ~__K | ~__ GB |
| INT4     | ~__K | ~__ GB |
| Adaptive | ~__K | ~__ GB |
| INT2     | ~__K | ~__ GB |
```

---

### Stage 5：（可选）Qwen2-7B 复跑 Stage 1

仅在 Stage 0-4 全部跑顺利、时间允许时做。验证方法在不同模型架构（GQA-4 vs no GQA）都有效。

---

## 4. 模块清单（已在云上写好的代码）

按下面顺序检查/使用：

| 优先 | 模块 | 用途 | sibling .md |
|---|---|---|---|
| P0 | [`eval/power_monitor.py`](../eval/power_monitor.py) | tegrastats 功率采样 | [`eval/power_monitor.md`](../eval/power_monitor.md) |
| P0 | [`eval/profile_decode_v2_jetson.py`](../eval/profile_decode_v2_jetson.py) | 集成 power 的 system bench | [`eval/profile_decode_v2_jetson.md`](../eval/profile_decode_v2_jetson.md) |
| P0 | [`experiments/jetson/step6b1_jetson_grid.py`](../experiments/jetson/step6b1_jetson_grid.py) | Stage 1 driver | [`step6b1_jetson_grid.md`](../experiments/jetson/step6b1_jetson_grid.md) |
| P0 | [`experiments/jetson/step6b2_long_ctx_push.py`](../experiments/jetson/step6b2_long_ctx_push.py) | Stage 2 driver | [`step6b2_long_ctx_push.md`](../experiments/jetson/step6b2_long_ctx_push.md) |
| P1 | [`experiments/jetson/step6b3_energy_analyzer.py`](../experiments/jetson/step6b3_energy_analyzer.py) | Stage 3 分析 | [`step6b3_energy_analyzer.md`](../experiments/jetson/step6b3_energy_analyzer.md) |
| P1 | [`experiments/jetson/step6b4_oom_boundary.py`](../experiments/jetson/step6b4_oom_boundary.py) | Stage 4 二分 | [`step6b4_oom_boundary.md`](../experiments/jetson/step6b4_oom_boundary.md) |
| P0 | [`scripts/setup_jetson_env.sh`](../scripts/setup_jetson_env.sh) | Stage 0 一键配置 | [`setup_jetson_env.md`](../scripts/setup_jetson_env.md) |

---

## 5. OOM 防御机制（4 层，所有 driver 内置）

Jetson 边缘场景 OOM 频发，每个 driver 必须有：

### 5.1 防御 1：subprocess cold-start

每个 cell 独立子进程跑，一个 OOM 不污染后续。沿用 6A.17b 验证过的 `multiprocessing.spawn` 模式。

### 5.2 防御 2：内存预测器（**跑前预判**）

```python
def estimate_kv_memory(model_cfg, nbits, ctx, bs):
    return num_layers * 2 * num_kv_heads * head_dim * (nbits / 8) * ctx * bs

if estimate_kv_memory(...) > 50 * 1024**3:  # > 50 GB
    return {"status": "skip_predicted_oom"}
```

不预判 OOM，浪费 5-10 min 加载模型才发现。

### 5.3 防御 3：渐进顺序

每 driver 内置"先小后大"顺序，一旦某 ctx 失败，更大 ctx 直接 skip。

### 5.4 防御 4：状态实时落盘

每 cell 完成立即写 json + 状态文件追加一行。**Jetson 突然挂了已完成数据不丢**。

### 5.5 防御 5：thermal throttling 检测

每 cell 跑完看 tegrastats 温度。> 80°C 暂停 30 秒散热。

---

## 6. 文件 / 目录命名约定

```
results/
├── phase6b0_smoke_<YYYYMMDD>/                   # Stage 0
├── phase6b1_jetson_grid_<YYYYMMDD_HHMM>/        # Stage 1
├── phase6b2_long_ctx_push_<YYYYMMDD_HHMM>/      # Stage 2
├── phase6b3_energy_analysis_<YYYYMMDD_HHMM>/    # Stage 3
├── phase6b4_oom_boundary_<YYYYMMDD_HHMM>/       # Stage 4
└── phase6b5_qwen2_grid_<YYYYMMDD_HHMM>/         # Stage 5 (optional)

每个 phase 目录含：
├── all_results.json
├── comparison.md
├── status.md
├── RESULTS_OVERVIEW.md     <- 完成后人工写
├── figures/
│   ├── README.md            <- 图说明
│   └── *.png/*.pdf
└── <model>/<config>.json    <- 单 cell raw 数据
```

---

## 7. 跨平台对比图（Stage 1-4 全跑完后）

最后一步：

```bash
python experiments/jetson/step6b_cross_platform_plot.py \
    --jetson_dir results/phase6b1_jetson_grid_<ts>/ \
    --rtx4090_dir results/phase6a17_system_full_grid_20260428_1557/ \
    --longctx_dir results/phase6b2_long_ctx_push_<ts>/
```

输出 4 张论文级图：

| 图 | 论文位置 | 内容 |
|---|---|---|
| `fig_jetson_vs_4090_tps.png` | §4.6 主图 | 同 (ctx, bs) cell 上两平台 tps 对比 |
| `fig_jetson_speedup_ratio.png` | §4.6.1 | Triton vs HQQ 加速比，4090 vs Jetson 对比 |
| `fig_jetson_long_ctx.png` | §4.6.2 | ctx 16K-64K 长 ctx tps + 显存 |
| `fig_jetson_energy.png` | §4.6.3 | tokens/Joule，5 配置 |

每张图旁边的 `figures/README.md` 说明怎么读 + 论文怎么 cite。

---

## 8. 论文 §4.6 章节最终材料

完成 Stage 1-4 后，写：

- `results/phase6b_summary/RESULTS_OVERVIEW.md` —— 综合解读
- `docs/phase6b_findings.md` —— 论文 §4.6 章节中文草稿 + 英文段落

---

## 9. 时间表 + 阶段 checkpoint

| Day | Stage | 你要做 | 完成标志 |
|---|---|---|---|
| Day 1 上午 | 0 | 跑 setup_jetson_env.sh + smoke | smoke cell tps > 0 |
| Day 1 下午 | 1 启动 | 启动 step6b1 后台跑 | status.md 出现首 cell DONE |
| Day 2 全天 | 1 完成 | 等 Stage 1 跑完 + 写日志 | 20 cells 至少 16 个 OK |
| Day 3 上午 | 2 启动 | 启动 step6b2 长 ctx | 16K cells 跑通 |
| Day 3 夜 | 2 进行 | 让脚本通宵跑（长 ctx 慢）| — |
| Day 4 上午 | 2 完成 | 检查 Stage 2 结果 | 12+ cells OK |
| Day 4 下午 | 3 + 4 | 跑能效分析 + OOM 探测 | 出能效表 + max_ctx 表 |
| Day 5 | 总结 | 写 RESULTS_OVERVIEW + 跨平台对比图 + findings | 论文 §4.6 材料齐 |

---

## 10. 快速参考（Jetson 上常用命令）

```bash
# 检查实时功率 / 温度 / 内存
sudo tegrastats --interval 500

# 查看哪些进程在用 GPU（Jetson 上没 nvidia-smi，用这个）
sudo jtop                        # 需装 jetson-stats: pip install jetson-stats

# 强制清缓存（Jetson 上比 4090 更需要）
sudo sync && echo 3 | sudo tee /proc/sys/vm/drop_caches

# 查看 swap 状态（必须关）
swapon --show

# 查看当前 power mode
sudo nvpmodel -q
# 切到 MAXN（最高性能）
sudo nvpmodel -m 0
sudo jetson_clocks
```

---

## 11. 万一卡住怎么办？快速 troubleshooting

| 症状 | 可能原因 | 处理 |
|---|---|---|
| `import triton` 失败 | aarch64 wheel 缺失 | 见 `docs/phase6b_jetson_setup.md` 编译指南 |
| `from awq import` 失败 | autoawq 没装 | 从源码 build：`cd autoawq && pip install -e .` |
| 加载模型 stuck | swap 没关，被换出 | `sudo swapoff -a` |
| tps 突然腰斩 | thermal throttling | 等温度降下来 + 加散热 |
| `tegrastats` 没数据 | 权限 | `sudo tegrastats` 或加 user 到 video 组 |
| Triton kernel 编译报错 | 版本不匹配 | 用 NVIDIA NGC 容器 |
| OOM 但解析 < 50GB | 没关 GUI / 残留进程 | 重启 Jetson |

详细诊断见 [`docs/phase6b_jetson_setup.md`](phase6b_jetson_setup.md)（环境踩坑大全）。

---

## 12. 核心原则（贯穿始终）

1. **云上写代码 + smoke test，Jetson 上只跑、不调**
2. **subprocess cold-start 隔离每个 cell**（验证过的 6A.17b 模式）
3. **每 cell 立即落盘**，Jetson 突然挂不丢数据
4. **渐进顺序**：先小 ctx / 小 bs / 高 nbits（最可能成功的）开始
5. **每天结束写日志**：踩坑 + 数据 + 下一步，沉淀经验
6. **新模块 = 新 sibling .md**：input / output / 作用 / 何时用
7. **新 results 目录 = 含 RESULTS_OVERVIEW.md**
8. **新 figures 目录 = 含 README.md**
9. **问题 + 解决方案 → docs/**：留给后人 / 答辩用
10. **保留所有旧结果**，不覆盖
