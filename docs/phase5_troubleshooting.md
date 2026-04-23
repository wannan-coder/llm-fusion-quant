# Phase 5 故障排查记录

本文档记录 Phase 5（自适应 per-layer KV 精度）实验中遇到的问题和解决方案。

---

## 已知问题与解决方案

### P5-001：HQQ Quantizer API 错误（`HQQQuantizer` 不存在）

**现象**

```
ImportError: cannot import name 'HQQQuantizer' from 'hqq.core.quantize'
```

**原因**

hqq 0.2.8.post1 中主量化类的名称是 `Quantizer`，不是 `HQQQuantizer`。
文档和部分教程中的示例使用了旧版或错误的名称。

**解决方案**

```python
# 错误
from hqq.core.quantize import HQQQuantizer
HQQQuantizer.quantize(...)

# 正确
from hqq.core.quantize import Quantizer
qtensor, meta = Quantizer.quantize(tensor, nbits=2, axis=0, group_size=64)
recon = Quantizer.dequantize(qtensor, meta)
```

**验证**

```python
import torch
from hqq.core.quantize import Quantizer
t = torch.randn(64, 128).cuda()
q, meta = Quantizer.quantize(t.float(), nbits=2, axis=0, group_size=64)
r = Quantizer.dequantize(q, meta)
mse2 = ((t.float() - r) ** 2).mean().item()
q4, meta4 = Quantizer.quantize(t.float(), nbits=4, axis=0, group_size=64)
r4 = Quantizer.dequantize(q4, meta4)
mse4 = ((t.float() - r4) ** 2).mean().item()
print(f"INT2 MSE={mse2:.4f}, INT4 MSE={mse4:.4f}, ratio={mse2/mse4:.2f}")
# 预期输出: ratio ≈ 24（INT2 vs INT4 精度差约 24 倍）
```

---

### P5-002：AdaptiveQuantizedCache 设计问题（动态修改 self.nbits 不可靠）

**现象**

初版设计在 `QuantizedCache.update()` 中临时修改 `self.nbits`，但实际测试发现
dequantize 时 nbits 从 HQQ 元数据（`meta["nbits"]`）读取，不依赖 `self.nbits`，
导致该方式表面上"可用"但语义不清晰，且潜在的并发风险（若框架内部并发调用不同层）。

**解决方案**

不临时修改 `self.nbits`，而是在 `AdaptiveQuantizedCache.__init__` 时按层
创建独立的 `HQQQuantizedLayer` 实例（nbits 在构造时固定），绕过 `QuantizedCache.__init__`，
直接调用 `Cache.__init__(layers=layers)`。

关键代码路径：
- `QuantizedCache.__init__` 创建 `[HQQQuantizedLayer(nbits=self.nbits, ...) for _ in layers]`
- `Cache.__init__` 接收 `layers` 参数直接赋值 `self._quantized_key_cache = layers`
- 因此，构造时固定 nbits 的做法是最干净的实现

```python
class AdaptiveQuantizedCache(QuantizedCache):
    def __init__(self, backend, config, layer_precision_map, ...):
        cfg = config.get_text_config(decoder=True)
        layers = []
        for layer_idx in range(cfg.num_hidden_layers):
            nbits = layer_precision_map.get(layer_idx, nbits_default)
            layers.append(HQQQuantizedLayer(nbits, axis_key, axis_value, q_group_size, residual_length))
        # 绕过 QuantizedCache.__init__，直接初始化 Cache
        Cache.__init__(self, layers=layers)
```

---

---

### P5-003：超长 context 下模型提前生成 EOS（EOS 提前问题）

**现象**

Step 5C 扩展场景实验（`step5c_extended_eval.py`）v1 中，部分 (batch, ctx) 组合实际生成 token 数远少于预期：

```
batch=1, ctx=16384：实际生成 2 tokens（预期 64）
batch=2, ctx=8192 ：实际生成 3 tokens（预期 64）
```

导致 tps 数字极低（0.79、2.55），不可靠。

**原因**

`_make_input` 使用 `"The quick brown fox jumps over the lazy dog. "` 单句循环重复填充。
在 16384+ token 的超长 context 下，模型看到大量重复单调文本，
将其识别为序列末尾（类似 padding），从而在 decode 的第 1–3 步就预测出 EOS token。

**解决方案**

将 `eval/profile_memory.py` 中 `_make_input` 的基础文本替换为
12 个覆盖不同领域（科学/历史/经济/AI 等）的多样化句子循环拼接，
形成自然流动的长文本，令模型在任意 ctx 长度下都倾向于继续生成。

```python
# 修改位置：eval/profile_memory.py，_PROFILING_SENTENCES 常量 + _make_input 函数
```

**v2 验证结论（2026-04-22 Step 5C v2）**

| 组合 | v1 actual_tokens | v2 actual_tokens | 状态 |
|---|---|---|---|
| batch=1, ctx=16384 | 2 | **64** | ✅ 已修复 |
| batch=2, ctx=8192 | 3 | **64** | ✅ 已修复 |
| batch=2, ctx=16384 | 未测 | **64** | ✅ 正常 |
| batch=1, ctx=32768（adaptive）| 未测 | **2** | ⚠️ 仍有 EOS，见 P5-005 |
| batch=8, ctx=2048（adaptive）| 未测 | **21** | ⚠️ 仍有 EOS，见 P5-005 |

修复对大多数场景有效；残留问题（adaptive 特有，极长 ctx 或高 batch）单独记录于 P5-005。

---

### P5-004：FP16 profiling 显存峰值偏高（CUDA 内存碎片问题）

**现象**

Step 5C v1 中 FP16 batch=1 ctx=512 显存峰值为 **19,989 MB**，
而 Phase 1 相同配置下为 **14,634 MB**，差距约 5.4 GB。
FP16 batch=1 在 ctx=8192 时 OOM，而 Phase 1 该配置可正常运行。
由于 FP16 OOM 边界偏低，v1 中计算出的"自适应是 FP16 的 4–8× 上下文"结论偏高。

**原因**

`profile_memory_and_latency` 在 warmup generate 阶段创建了若干 KV cache 临时对象。
warmup 结束后，这些对象未被 Python GC 及时回收，仍占用显存。
`torch.cuda.reset_peak_memory_stats()` 只重置峰值计数器，不会释放已分配显存。
因此正式测量时，已分配显存基准已经偏高，峰值统计包含了 warmup 残留。

**解决方案**

在 `reset_peak_memory_stats()` 之前显式插入：

```python
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
```

强制 Python GC 回收 warmup 阶段的临时对象，清除 CUDA 缓存后再开始峰值统计。

**v2 验证结论（2026-04-22 Step 5C v2）**

| 配置 | v1 显存 | v2 显存 | Phase 1 基准 | 状态 |
|---|---|---|---|---|
| FP16 batch=1 ctx=512 | 19,989 MB | **14,632.5 MB** | 14,634 MB | ✅ 吻合 |
| FP16 batch=1 ctx=8192 | OOM | **16,099.7 MB** | 16,100 MB | ✅ 吻合 |

修复后 FP16 OOM 边界恢复正确（batch=1 最大 ctx 从 4096 提升至 16384），
自适应 vs FP16 的 ctx 倍数从 v1 的 4–8× 修正为 v2 的 **2×**（所有 batch size 均一致）。

---

---

### P5-005：adaptive 特有的 EOS 提前（高 batch 或极长 ctx）

**现象**

Step 5C v2 中，P5-003 修复后仍有 2 个配置在 adaptive 方法下生成 token 数不足：

```
adaptive batch=1, ctx=32768：actual_tokens=2（预期 64）
adaptive batch=8, ctx=2048：actual_tokens=21（预期 64）
```

同配置下 w4kv2 和 FP16 均正常生成 64 tokens。

**原因分析**

P5-003 的 prompt 多样化修复解决了"重复文本触发 EOS"的问题，
但 adaptive 方法在特定配置下仍有 EOS 提前，且 w4kv2/FP16 相同配置下不存在。
推测为 adaptive 混合精度（INT4 × 7 + INT2 × 21）在以下场景引入量化误差积累：
- 极长 ctx（32768）：INT2 层误差随序列长度累积，影响终止 token 概率分布
- 高 batch（8）+ 中等 ctx（2048）：多序列并行时 INT2 层误差叠加

与 P5-003 的根本区别：P5-003 是 prompt 重复导致的确定性 EOS；
P5-005 是量化精度不足导致的模型行为偏差（w4kv2 均匀 INT2 反而没有此问题，原因待查）。

**影响范围**

仅影响 adaptive 方法的 2 个数据点（ctx=32768 速度无效；batch=8 ctx=2048 速度不可靠）。
其余所有 adaptive 配置（包括 batch=4 ctx=8192、batch=8 ctx=4096 等关键场景）均正常。

**解决方案（待后续跟进）**

1. 排查 AdaptiveQuantizedCache 在极长序列下是否存在数值稳定性问题
2. 对比 adaptive vs w4kv2 在 ctx=32768 下的 KV 误差分布
3. 可考虑对 ctx>16384 或 batch>4 的场景自动降级为均匀 INT2

---

## Phase 5 实验运行记录

| 日期 | 步骤 | 状态 | 备注 |
|---|---|---|---|
| 2026-04-22 | Step 5A 灵敏度分析 | ✅ 完成（82 秒）| INT4 层: [2,13,14,15,16,18,22]，ratio 最高 27.76（层 2）|
| 2026-04-22 | Step 5B 自适应评测 | ✅ 完成（1413 秒）| PPL=7.3433，ctx=8192 显存=6565 MB，tps=25.3 |
| 2026-04-22 | Step 5C v1（有问题）| ⚠️ 完成但数据有缺陷 | EOS 提前 + 显存碎片，见 P5-003/P5-004 |
| 2026-04-22 | Step 5C v2（修复后）| ✅ 完成（1791 秒）| P5-003/P5-004 验证通过；发现 P5-005（adaptive 特有 EOS 残留）|
