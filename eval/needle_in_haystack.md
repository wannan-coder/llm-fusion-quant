# `eval/needle_in_haystack.py` 模块说明

## 作用

Needle-in-a-Haystack (NIAH) 评测核心模块。**替代 LongBench F1** 作为 KV 量化的任务级证据。

LongBench F1 在 n=20 上噪声大（std ~0.05–0.10），且 F1 间接测试模型的字符串生成能力，
对 KV 量化误差不敏感。NIAH 用**二元 accuracy** 直接测试 **KV cache 长距离检索能力** ——
这正是 KV 量化最可能破坏的能力。

## 输入

通过 `evaluate_niah(model, tokenizer, cache_factory, ...)` 调用：

| 参数 | 类型 | 说明 |
|---|---|---|
| `model` | `PreTrainedModel` | 已加载的 LM |
| `tokenizer` | `PreTrainedTokenizer` | 对应 tokenizer |
| `cache_factory` | `callable() -> Cache` | 每次 generate 创建一个新 cache |
| `config_label` | `str` | "FP16 KV" / "Fused Adaptive v2" 等 |
| `ctx_lengths` | `list[int]` | 测试的 context 长度，如 [1024, 2048, 4096, 8192] |
| `needle_depths` | `list[float]` | 针位置百分比 [0.1, 0.25, 0.5, 0.75, 0.9] |
| `needles` | `list[dict]`，default 3 个 | needle 列表，含 `needle/question/answer` |
| `max_new_tokens` | `int`，default 50 | 生成长度上限 |
| `seed` | `int`，default 42 | 用于派生 haystack 起点（不同 config 用同 seed 保证可比）|

`cache_factory` 与 `evaluate_longbench` / `compute_autoregressive_ppl` 同协议。

## 输出

`dict`：

```python
{
  "config_label":     "FP16 KV",
  "ctx_lengths":      [1024, 2048, 4096, 8192],
  "needle_depths":    [0.1, 0.25, 0.5, 0.75, 0.9],
  "n_needles":        3,
  "accuracy_grid": {
    "1024": {"0.1": 1.0, "0.25": 1.0, ...},
    "2048": {"0.1": 0.667, ...},
    ...
  },
  "overall_accuracy": 0.85,
  "per_trial":        [          # 全部 ctx × depth × needles 试验细节
    {
      "ctx": 1024, "depth": 0.1, "needle_idx": 0,
      "needle_answer": "8472",
      "input_token_count": 1023,
      "prediction": "The magic number is 8472.",
      "hit": True,
    },
    ...
  ],
  "elapsed_sec":      120.5,
}
```

## 任务设计

每个 (ctx, depth, needle_idx) 是一个 trial：
1. 从 wikitext-103 train 取一段 ~ctx 个 token 的 haystack
2. 在 depth × len(haystack) 位置插入 needle 句
3. 文末加 "Question: {needle_question}\nAnswer:"
4. 调 `model.generate()` 用量化 cache 生成 50 token
5. 检查 `needle_answer` 是否（不区分大小写）出现在生成里 → 二元 hit/miss

`accuracy_grid[ctx][depth]` = 该 cell 3 个 needle 的命中率均值（0.0 / 0.33 / 0.67 / 1.0）。

## 3 个标准 needle

```python
NEEDLES = [
    {"needle": "The magic number is 8472. ...", "question": "...", "answer": "8472"},
    {"needle": "The secret password ... purple-elephant...", "question": "...", "answer": "purple-elephant"},
    {"needle": "The hidden code ... XYZ-1234.", "question": "...", "answer": "XYZ-1234"},
]
```

3 种 needle 用于：
- 避免模型对单一 needle 过拟合（数字/短语/代码各一）
- 给每 cell 提供 3 个独立 trial → 噪声更低（std/√3）

## Haystack 来源

`wikitext-103` train split，前 5% 拼接（约 100M token）。普通英文，与 wikitext-2 test 不重叠。

**为何不用 Paul Graham 散文（Greg Kamradt 的标准）？** wikitext 已经在缓存里，
不必再下载 + 配置；haystack 内容对 NIAH 不敏感（只要是英文且 needle 突出即可）。

## OOM 处理

generate 失败时 skip 该 cell，打 WARNING。

## 与其他模块依赖

- `transformers` Cache 接口
- `datasets.load_dataset("wikitext", "wikitext-103-raw-v1", split="train")`（首次会下载）
- 与 `evaluate_longbench` / `compute_autoregressive_ppl` 共用 cache_factory 模式
