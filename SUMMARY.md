# W4A16 + KV2 联合优化研究现状总结

> 更新日期：2026-04-24 | 模型：Qwen2-7B | 设备：单卡 RTX 4090

## 1. 研究目标

在边缘/端侧推理下，将 **W4A16（AWQ）权重量化** 与 **KV2 缓存量化** 联合部署，并通过**算子融合**消除反量化开销，获得比单独方案更优的延迟/吞吐/内存帕累托前沿。

核心论点（来自 ZeroQuant / KIVI）：不做内核融合时，反量化搬运会抵消低比特带宽收益；这就是工程贡献点所在。

## 2. 已完成结果

### Phase 1–2：FP16 / AWQ 基线（vLLM Marlin）

| 配置 (ctx=2048) | Decode tps | TTFT | VRAM | PPL |
|---|---|---|---|---|
| FP16 vLLM | 65.2 | 24.1 ms | 14.3 GB | 7.14 |
| AWQ W4A16 vLLM | **174.4** | 13.5 ms | 5.2 GB | 7.34 |

→ AWQ 相对 FP16：**2.67× 吞吐**，**2.7× 显存节省**，PPL +0.20。HF 后端反而 31% 变慢（on-the-fly dequant），必须走 Marlin。

### Phase 3–4：KV2 与朴素叠加（HF + HQQ QuantizedCache）

- KV2 单独：decode 比 FP16 慢 17–19%，ctx=8192 显存仅节省 2.3%（权重占主导）。
- W4+KV2 朴素：PPL 7.3433（≈AWQ），显存比 FP16 降 59–63%。
- Teacher-forcing PPL 对 KV 量化策略不敏感（因为不走 KV 路径）。

### Phase 5：自适应 KV 量化（2.5-bit）

- **5A 敏感度分析**：7 层保留 INT4（[2,13,14,15,16,18,22]），其余 INT2 → `precision_map_2p5bit.json`。
- **5C 极端场景**：Adaptive/KV2 的 OOM 边界 = 2× FP16；batch=8 ctx=4096 FP16 OOM 时 Adaptive 仍跑 82.4 tps。
- **5D 生成质量（Oracle PPL）**：以 FP16 做 oracle 评分自回归生成结果
  - ctx=512：fp16=1.82，kv4=1.94，**adaptive=5.08**，kv2=8.73 → adaptive 比 kv2 好 **41.8%**
  - ctx=2048：fp16=1.84，kv4=2.36，**adaptive=10.56**，kv2=15.18 → 好 **30.5%**
  - **核心论点得到验证**：自适应 KV > 均匀 INT2。

### Phase 6A：Triton 融合 KV 内核（初版）

替换 HQQ Python pack/unpack → Triton 融合 kernel。

| 配置 | ctx=512 | ctx=4096 | ctx=8192 |
|---|---|---|---|
| AWQ + HQQ QuantizedCache | 25.4 tps | 23.1 | 20.8 |
| AWQ + **Fused INT2** | 28.4 | 27.4 | **24.8** |
| AWQ + **Fused Adaptive 2.5-bit** | 27.9 | 27.5 | 24.7 |

→ **+10% (512) → +20% (8192)**，长上下文收益更明显。但绝对吞吐（25–28 tps）远低于 AWQ+vLLM（174 tps），因目前跑在 HF 后端、非融合 GEMM+Attention。

## 3. 关键技术发现

1. **Qwen2-7B KV cache 有极端离群值**（layer0: max_abs=167，std=25.6）。group_size=64 下 INT4 相对误差 3.95%，attention 分数 std 误差 ≈ 2.8 —— 自回归 PPL 崩溃（INT4 PPL=428），必须用 oracle PPL 评估。
2. **AutoAWQ `fuse_layers=True` 会把 INT4 反量化回 FP16**（5.24→15.73 GB），profiling 必须 False。
3. **vLLM vs HF 后端差距巨大**：同一 AWQ 模型，vLLM Marlin 174 tps vs HF 38 tps。Phase 6 融合内核目前只在 HF 路径上，未与 vLLM/Marlin 打通。
4. Teacher-forcing PPL 无法评估 KV 量化差异，只有 oracle PPL / 生成质量能反映。

## 4. 当前方向与未完成项

### 当前主攻：Phase 6A 迭代
- 融合 INT2 kernel 已跑通，相对 HQQ Python +10–20%；但绝对吞吐偏低。
- 问题：当前融合只做了 pack/unpack，**未融合到 Attention tile**（Need.md 第三步原计划）。
- KV per-channel（K）/ per-token（V）scale 张量的 shared-memory 共享调度尚未实现。

### 待做
- **Phase 6B**：将 fused KV dequant 与 Attention matmul 融合进同一 Triton kernel（tile 级别共享 smem）。
- **与 W4 GEMM 路径协同**：目前 AWQ INT4 权重走 Marlin（vLLM），KV 量化走 HF+HQQ/Triton —— 两条路径未在同一推理栈。需决策：
  - (a) 把 Triton KV kernel 搬进 vLLM 自定义后端；或
  - (b) 在 HF 路径下用 Marlin GEMM 替代 AutoAWQ HF dequant，再对接融合 KV kernel。
- **消融**：残差窗口 r ∈ {64,128,256}、group_size g64 vs g128、per-layer 开关。
- **端侧测量**：Jetson Orin / Mac M 系列上 TTFT + tps（Need.md 第五步，尚未开始）。
- **第二模型扩展**（Need.md 要求两个模型做斜率对比，当前只有 Qwen2-7B）。

## 5. 待验证的关键假设（决定研究是否可行）

1. **融合 KV kernel 真能超过 vLLM Marlin + FP16 KV 的组合吞吐？**
   当前 AWQ+vLLM 已 174 tps；Phase 6A HF 路径只有 28 tps。融合路径必须打到 vLLM 栈才有说服力。
2. **Adaptive 2.5-bit vs INT2 的精度优势在真实下游任务（LongBench 等）是否保持？**
   目前只有 oracle PPL 证据，未跑 LongBench / MMLU 长文本。
3. **小 batch 下 KV 量化收益是否被反量化开销吃掉？**（QuaRot 已警告）当前 batch=1 数据上融合 kernel 仍有 +20%，但尚未做 batch 扫描。
4. **"联合融合 vs 朴素叠加"的加速差距** —— 即本研究的核心贡献量化证明，目前仅有朴素叠加数据，融合尚未与朴素对比在同一后端上跑。

## 6. 关键文件速查

- `quantization/kivi/fused_attention.py` — Triton pack/unpack + SimpleQuantizedKVCache
- `quantization/kivi/patch.py` — patch_model_for_fused_kv / adaptive
- `experiments/step6a_fused_kernel.py` — Phase 6A benchmark
- `configs/awq.yaml` — AWQ 配置（bits=4, g=128, zp=True）
- `results/fused_kernel_qwen2-7b_single_20260423_1932/` — 最新融合 kernel 结果
- `results/gen_quality_qwen2-7b_single_20260423_1049/` — Oracle PPL 结果
- `docs/phase6a_fused_kernel_plan.md`、`docs/phase5d_plan.md` — 当前阶段计划
