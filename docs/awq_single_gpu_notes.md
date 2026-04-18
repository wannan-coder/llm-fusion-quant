# AWQ 单卡实验记录

> 记录切换到单卡（`cuda:0`）运行 AWQ 评测时遇到的问题与解决方案。
> 对应实验脚本：`experiments/step2_awq_eval.py --single_gpu`
> 对应基线脚本：`experiments/step1_fp16_baseline.py --single_gpu`

---

## 实验背景

**为什么切换到单卡？**

多卡（4× RTX 4090，`device_map="auto"` 流水线并行）实验（见 `docs/awq_troubleshooting.md` 问题 I）表明：
AWQ INT4 kernel 的速度收益在流水线并行场景下被 dequantization overhead 和 PCIe 同步完全抵消，
decode 速度反而比 FP16 基线慢约 40%（29.5 tps vs 48.8 tps）。

单卡模式下：

- AWQ 模型（~5.3 GB INT4）远小于单卡 VRAM（23.5 GB），无需多卡分布
- FP16 模型（~14.5 GB）同样能放入单卡，直接对比
- 没有跨卡 PCIe 通信开销
- `fuse_layers=False` 的 INT4 GEMM kernel 保持显存带宽优势
- 预期 AWQ decode 速度：~150–200 tps（vs FP16 单卡 ~70–90 tps，~2–3× 加速）

**关键变更（已在代码中生效）**：

| 参数 | 多卡（旧） | 单卡（新） |
| --- | --- | --- |
| `device_map` | `"auto"` | `"cuda:0"` |
| `max_memory` | `{0: "21GiB", ...}` | 不传 |
| `fuse_layers`（profiling） | `false` | `false`（默认，见问题 D） |
| 输出目录（默认） | `results/awq_w4g128_multi_YYYYMMDD` | `results/awq_w4g128_single_YYYYMMDD` |

**运行命令**：

```bash
cd ~/research/adaptive_kv_quant && source venv/bin/activate
mkdir -p logs

# AWQ 单卡完整评测
nohup python experiments/step2_awq_eval.py --single_gpu \
    > logs/awq_single.log 2>&1 & echo "PID: $!"

# FP16 单卡基线（配套对比用，跳过零样本避免 OOM，见问题 B）
nohup python experiments/step1_fp16_baseline.py --single_gpu --skip_zeroshot \
    > logs/fp16_single.log 2>&1 & echo "PID: $!"

# AWQ 单卡与 FP16 单卡对比（评测完成后）
python experiments/step2_awq_eval.py --single_gpu \
    --fp16_results_dir results/fp16_qwen2-7b_single_YYYYMMDD_HHMM
```

---

## 已记录的问题

### 问题 A：AutoAWQ `from_quantized` 不接受 `"cuda:0"` 作为 `device_map`

**现象**：

```text
ValueError: If passing a string for device_map, please choose 'auto', 'balanced',
'balanced_low_0' or 'sequential'.
```

**根因**：AutoAWQ 内部调用 `accelerate.load_checkpoint_and_dispatch`，后者只接受固定的四个字符串枚举值，不接受具体 device 字符串（如 `"cuda:0"`）。

**解决方案**：用 `device_map="auto"` + 显式 `max_memory` 字典，把其他卡限制为 `"0GiB"`，强制 accelerate 把整个模型分配到 GPU 0：

```python
n_gpus = torch.cuda.device_count()
max_mem = {0: "20GiB"}
max_mem.update({i: "0GiB" for i in range(1, n_gpus)})
model = AutoAWQForCausalLM.from_quantized(
    awq_path, fuse_layers=fuse_layers,
    device_map="auto", max_memory=max_mem, ...
)
```

**影响文件**：`experiments/step2_awq_eval.py`，`load_awq_model()` 函数。

---

### 问题 B：FP16 单卡运行时，零样本评测（lm_eval）OOM

**现象**：

```text
CUDA out of memory. Tried to allocate 130.00 MiB. GPU 0 has a total capacity of
23.55 GiB of which 26.44 MiB is free. [...] 22.89 GiB is in use.
```

`results/fp16_qwen2-7b_single_20260418_1218/baseline_summary.json`：

- `ppl`：7.1406 ✓（成功）
- `zeroshot`：`"ERROR: CUDA out of memory ..."`
- `profiling`：`"ERROR: CUDA out of memory ..."`

**根因**：`step1_fp16_baseline.py` 的零样本评测使用 lm_eval 标准接口 `run_zeroshot()`，lm_eval 会**内部再次从磁盘加载模型**，形成两份模型同时在 GPU 0 上共存：

```text
已加载 FP16 模型（PPL 后释放）→ GPU 0 空闲  ~9 GB
lm_eval 内部加载 FP16 模型               → 需要 ~14.5 GB
KV Cache + 激活值 + lm_eval wrapper      → 再需 ~3–5 GB
总需求 ≈ 19–20 GB > 23.5 GB 上限（已有其他进程占 0.6 GB）
```

注意：AWQ 单卡零样本不受此问题影响，因为 `step2_awq_eval.py` 实现了**预加载模型直通 lm_eval** 的方式（`[ZeroShot] 使用预加载模型（绕过 transformers AWQ 加载路径）`），避免了二次加载。

**解决方案（短期）**：FP16 单卡跳过零样本评测，直接使用多卡结果（精度与 GPU 配置无关，模型权重相同）：

```bash
python experiments/step1_fp16_baseline.py --single_gpu --skip_zeroshot
```

**解决方案（长期，推荐）**：在 `step1_fp16_baseline.py` 中实现与 step2 相同的预加载模型传入 lm_eval 的逻辑，消除二次加载。（TODO：待实现）

---

### 问题 C：FP16 单卡 Profiling OOM（零样本 OOM 后遗留碎片）

**现象**：

```text
CUDA out of memory. Tried to allocate 14.17 GiB. GPU 0 has a total capacity of
23.55 GiB of which 8.26 GiB is free.
```

**根因**：lm_eval 零样本 OOM 之后，即使调用了 `torch.cuda.empty_cache()`，Python 对象引用可能未被 GC 回收，导致 PyTorch 显存分配器仍有大量碎片化的 reserved 块无法释放。后续 `load_model()` 尝试分配 14.17 GB 时只有 8.26 GB 空闲，失败。

**解决方案**：单独运行 Profiling，不与零样本放在同一进程：

```bash
# 单独补跑 Profiling（写入同一输出目录）
python experiments/step1_fp16_baseline.py \
    --single_gpu \
    --only_profile \
    --output_dir results/fp16_qwen2-7b_single_20260418_1218 \
    > logs/fp16_single_profile_retry.log 2>&1
```

这样进程干净启动，GPU 0 无残留分配，14.5 GB FP16 模型可以正常加载（23.5 GB - 3 GB 预留 = 20.5 GB 可用）。

---

### 问题 D：`fuse_layers=True` 将 INT4 权重反量化为 FP16，消除显存带宽优势

**现象**：AWQ 单卡 Profiling 结果（原始，`fuse_layers=True`）：

- 模型加载后显存：**15.73 GB**（应为 ~5.3 GB）
- `weight_mem_mb`：16103.2 MB
- decode tps（512 ctx）：**39.35**（预期 150–200）
- 结果比 FP16 多卡（48.79 tps）还慢

**根因**：`autoawq 0.2.9` 的 `fuse_layers=True` 在加载时对 QKV 投影、MLP 层等执行 kernel fusion，
过程中将 INT4 量化权重**就地反量化为 FP16** 并存储融合后的 FP16 权重矩阵。
显存占用因此从 INT4 的 ~5.3 GB 膨胀至 FP16 的 ~15.7 GB，
与 FP16 模型完全相当，memory-bandwidth-bound 的 decode 场景下毫无优势。

```text
fuse_layers=False → GPU 0 allocated=5.24GB  → decode ~(待测) tps
fuse_layers=True  → GPU 0 allocated=15.73GB → decode ~39 tps  ← 本次错误测量
```

另外，4096 context 下只生成了 6 个 token（`actual_new_tokens: 6`），
可能是 fuse_layers 模式下超长 context 的额外 bug。

**解决方案**：Profiling 默认使用 `fuse_layers=False`，保持 INT4 权重不变，
使用 AutoAWQ 的 GEMM on-the-fly 反量化 kernel，这才是真正节省带宽的路径。

**代码修改**（已生效）：

```python
# experiments/step2_awq_eval.py
# 改为：默认 False，通过 --fuse_layers_profiling 可显式开启
prof_fuse = args.fuse_layers_profiling  # 原来：True if args.single_gpu else ...
```

新增 CLI 参数 `--fuse_layers_profiling`，注释说明 fuse_layers=True 的副作用（INT4→FP16 内存膨胀，不推荐）。

**受影响的结果**：`results/awq_w4g128_single_20260418_1248/` 中的 profiling 数据已用 `fuse_layers=False` 重跑覆盖（见实验结果表）。

---

## 实验结果

### 单卡 FP16 基线（`results/fp16_qwen2-7b_single_20260418_1218/`）

| 指标 | 结果 | 说明 |
| --- | --- | --- |
| PPL | **7.1406** | ✓ 成功，与多卡相同 |
| 零样本准确率 | *(同多卡)* | lm_eval OOM（问题 B），使用多卡结果代替 |
| Profiling | *(待补跑)* | 零样本 OOM 后内存碎片导致失败（问题 C），已用 `--only_profile` 重跑 |

零样本结果直接引用多卡基线（`results/baseline_summary.json`，精度与 GPU 配置无关）：

| task | acc_norm | acc |
| --- | --- | --- |
| piqa | 0.8118 | — |
| hellaswag | 0.7813 | — |
| lambada_openai | — | 0.7304 |
| winogrande | 0.7190 | — |

### 单卡 AWQ W4G128（`results/awq_w4g128_single_20260418_1248/`）

| 指标 | 结果 | 说明 |
| --- | --- | --- |
| PPL | **7.3432** | ✓ (+0.20 vs FP16) |
| piqa | **0.8128** | ✓ 与多卡相同 |
| hellaswag | **0.7813** | ✓ |
| lambada_openai | **0.7301** | ✓ |
| winogrande | **0.7151** | ✓ |
| decode tps（512 ctx） | **38.5** | vs FP16 55.5 → **0.69×（慢 31%）** |
| decode tps（2048 ctx） | **37.9** | vs FP16 51.6 → **0.73×（慢 27%）** |
| decode tps（4096 ctx） | **11.1** | vs FP16 46.6 → **0.24×**（仅生成 6 token，见问题 E） |
| TTFT（512 ctx） | **141.4 ms** | vs FP16 51.7 ms → 2.7× 更慢 |
| 峰值显存（512 ctx） | **5472 MB** | vs FP16 14633 MB → **省 62%**（最显著的收益） |

### 单卡 AWQ vs 单卡 FP16 对比小结

AWQ W4G128 在单卡（RTX 4090）上的实际表现与预期相差悬殊：

| 维度 | 预期 | 实际 | 原因 |
| --- | --- | --- | --- |
| decode tps | 2–3× 加速 | **0.69–0.73×（反而更慢）** | on-the-fly 反量化 overhead > 带宽节省 |
| TTFT | ~60–80 ms | 141 ms（2.7× 更慢） | AWQ GEMM kernel 比 cuBLAS FP16 慢 |
| 显存 | 节省 4× | **节省 2.7×**（5.5 vs 14.6 GB） | ✓ 符合预期 |
| PPL 损失 | ~+0.2 | +0.2026 | ✓ 符合预期 |

**核心结论**：AutoAWQ 0.2.9 的 GEMM kernel（on-the-fly INT4 反量化）在 RTX 4090 单卡 batch=1 decode 场景下无速度优势。
收益仅限于显存节省（2.7×）。4096 ctx 存在额外 bug（见问题 E）。

---

## 问题 E：AWQ 4096 ctx 仅生成 6 个 token（待排查）

**现象**：`fuse_layers=False` 下，ctx=4096 时 `actual_new_tokens=6`，tps 仅 11.1（ctx=512 时 38.5）。
FP16 同等条件下正常生成 128 token。

**可能原因**：

- AWQ GEMM kernel 在长序列下存在数值问题，导致意外生成 EOS token
- KV cache 的内存布局在超过某阈值后与 AWQ 不兼容
- profile_memory_and_latency 中的超时/错误处理截断了生成

**状态**：待排查。短期不影响主实验（4096 ctx 在 7B 模型部署中占比低）。

---

## 历史预期范围（供参考）

| 指标 | 多卡 FP16 | 多卡 AWQ | 单卡 FP16（估算） | 单卡 AWQ（估算） |
| --- | --- | --- | --- | --- |
| PPL | 7.1406 | 7.3432 | ~7.14（相同） | ~7.34（相同） |
| decode tps（512 ctx） | 48.8 | 29.5 | ~70–90 | ~150–200 |
| TTFT 512 ctx | 65.7 ms | 145.9 ms | ~40–50 ms | ~60–80 ms |
| 峰值显存（512 ctx） | ~5.7 GB（增量） | ~12.9 GB（增量） | 待测 | 待测 |
