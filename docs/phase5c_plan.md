# Phase 5 Path C：扩展场景验证 — 计划与运行记录

## 一、为什么需要 Path C

Phase 3–5B 的所有 profiling 都在 batch=1、ctx≤8192 下运行。
在这个场景下：
- 权重占总显存 ~88%（14.2 GB / 16.1 GB），KV cache 只占 ~10%
- KV 量化节省仅 2–3%（batch=1, ctx=8192 下：15721→6551 MB，主要来自 AWQ 权重压缩）
- 单看 KV 量化本身贡献的节省有限，论文难以说服

**真正体现 KV 量化价值的场景：**

| 场景 | KV cache 占比 | FP16 | W4+KV2 |
|---|---|---|---|
| batch=1, ctx=8192（已有）| ~10% | 16,100 MB | 6,551 MB（节省 59%，主要是 AWQ 权重）|
| batch=8, ctx=4096（目标）| ~50% | OOM | ~10,000 MB（可运行）|
| batch=1, ctx=32768（目标）| ~50% | OOM | ~7,500 MB（可运行）|

---

## 二、测试矩阵

| 参数 | 值 |
|---|---|
| batch_sizes | [1, 2, 4, 8] |
| context_lengths | [512, 2048, 4096, 8192, 16384, 32768] |
| methods | adaptive（2.5 bit）/ w4kv2（均匀 INT2）/ fp16（OOM 边界）|
| generation_length | 64（短值节省时间）|
| n_warmup | 2 |
| n_runs | 5 |

---

## 三、预期结论

**OOM 边界（RTX 4090 24GB，单卡，AWQ 权重 ~5.2 GB）：**

| 方法 | batch=1 max ctx | batch=4 max ctx | batch=8 max ctx |
|---|---|---|---|
| FP16 | ~8192（边界）| ~2048 | ~512 |
| W4+KV2 / 自适应 | 32768+ | 16384+ | 8192+ |

> 估算依据：
> - FP16 权重 14.2 GB + batch × ctx × 28×2×4×128×2B / 1024³
> - 24 GB 上限，预留 1 GB 激活值
> - KV INT2：理论 1/8，实际 HQQ 存储含 metadata，约 1/5–1/6

**显存节省率（batch=8, ctx=4096）：**
- FP16：OOM
- W4+AdaptiveKV：估算 ~10–12 GB（可运行）
- "相比 FP16（如果可运行）节省 ~35–45%"的故事

**速度（batch=8 下 decode tps）：**
- 高 batch 下 decode 变成 memory-bandwidth-bound
- KV 量化减小 KV load 的带宽压力 → 预期自适应 tps 接近或超过 FP16

---

## 四、运行记录

| 日期 | 命令 | 状态 | 输出目录 |
|---|---|---|---|
| 2026-04-22 | step5c_extended_eval.py --include_fp16 | ✅ 完成（25.9 分钟）| `results/extended_eval_qwen2-7b_single_20260422_2037/` |

---

## 五、已知问题

见 `docs/phase5_troubleshooting.md` 的 Path C 相关条目（运行时更新）。

---

## 六、评测缺口

Path C 仍然是 **profiling（显存/速度）**，不解决"自适应 2.5 bit vs 均匀 INT2 精度对比"的问题。
该问题由 `docs/phase5_eval_gap.md` 单独跟踪，后续在 Phase 5D 或独立 step 中解决。
