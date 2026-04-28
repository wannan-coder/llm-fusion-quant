# `eval/longbench_eval.py` 模块说明

## 作用

LongBench 任务级评测核心模块。把"KV 量化质量"评估从 PPL（间接）提升到任务级
F1 / EM（直接）。是论文最有说服力的质量证据。

## 输入

通过 `evaluate_longbench(model, tokenizer, cache_factory, task_name, ...)` 调用：

| 参数 | 类型 | 说明 |
|---|---|---|
| `model` | `PreTrainedModel` | 已加载的 LM（FP16 或 AWQ）|
| `tokenizer` | `PreTrainedTokenizer` | 对应 tokenizer |
| `cache_factory` | `callable() -> Cache` | 每个 example 创建一个新 cache 实例的工厂 |
| `task_name` | `"qasper"` / `"multifieldqa_en"` / `"narrativeqa"` | LongBench 子任务 |
| `n_samples` | `int`, default 20 | 评测样本数 |
| `max_input_tokens` | `int`, default 6000 | prompt 最大 token 数（超限按头尾截断 context）|
| `max_gen_tokens` | `int` | 生成长度上限（None 时按 task 默认）|

`cache_factory` 例（与 autoregressive_ppl 相同）：
- FP16 KV：`lambda: DynamicCache()`
- HQQ KV2：`lambda: build_kv_quant_cache(model.config, {...})`
- Fused INT2 v2：`lambda: KIVIStyleQuantizedKVCache(...)`
- Fused Adaptive v2：`lambda: AdaptiveKIVIStyleQuantizedKVCache(...)`

## 输出

`dict`：

```python
{
  "task":         "qasper",
  "n_samples":    20,
  "f1":           0.4567,        # mean F1 across samples
  "em":           0.20,          # mean exact match
  "elapsed_sec":  120.5,
  "examples":     [              # per-sample predictions + scores
    {
      "idx":               0,
      "input_token_count": 4523,
      "context_length":    5102,
      "question":          "What was the main contribution?...",
      "gold_answers":      ["...", "..."],
      "prediction":        "The main contribution...",
      "f1":                0.5,
      "em":                0.0,
    },
    ...
  ],
}
```

## 三个支持的任务

| 任务 | 描述 | 平均 ctx token | 适合模型（按 max_position）|
|---|---|---|---|
| `qasper` | 学术论文 QA，F1 评分 | ~3.6k | 全部（Llama2 4k 也勉强够）|
| `multifieldqa_en` | 多领域 QA，F1 评分 | ~4.5k | Qwen2 / Llama3 友好；Llama2 需截断 |
| `narrativeqa` | 长故事 QA，F1 评分 | ~18k | 仅 Qwen2（128k 长 ctx）|

## 截断策略

如果 context token 数 > `max_input_tokens`，从中间截断保留首尾各一半（LongBench 官方做法）。
对 Llama-2-7B（max_pos=4096），建议 `max_input_tokens=3500`，给 question + 200 token
generation 留余量。

## F1 计算

LongBench 官方算法：
1. 双方文本去除 articles ("a", "an", "the") + punctuation + lowercase + 空格规范化
2. token-level Counter 求交集
3. 标准 F1 = 2 × p × r / (p + r)
4. 多个 ground truth 取最高分

## OOM 处理

generate() OOM 时跳过该 example（不计入 F1 平均），打 WARNING。

## 与其他模块依赖

- `transformers.AutoTokenizer` / `Cache` 接口
- `datasets.load_dataset("THUDM/LongBench", task_name)`
- 与 `eval/autoregressive_ppl.py` 共用 cache_factory 模式，论文里两者数据可对照
