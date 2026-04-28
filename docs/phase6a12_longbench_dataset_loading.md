# Phase 6A.12 LongBench 数据加载兼容性问题

> 日期：2026-04-27 晚
> 触发：首次跑 LongBench 评测，datasets ≥3.x 不支持 script-based dataset

## 问题

`load_dataset("THUDM/LongBench", "qasper", split="test")` 报错：

```
Dataset scripts are no longer supported, but found LongBench.py
```

原因：HuggingFace `datasets` 库从 3.0 起不再加载 dataset script（`<dataset>.py`），
而 LongBench 的官方仓库结构是：

```
THUDM/LongBench/
├── LongBench.py    ← 旧 script 写法，3.x 弃用
├── data.zip         ← 实际数据（21 个 .jsonl 文件）
└── README.md
```

## 解决方案

绕开 `datasets.load_dataset`，直接从 HF Hub 下载 `data.zip` 并解压到本地，
然后用 `json.loads` 逐行读取 jsonl：

```python
from huggingface_hub import hf_hub_download
import zipfile

zip_path = hf_hub_download(
    "THUDM/LongBench", "data.zip",
    repo_type="dataset",
    cache_dir="datasets_cache/longbench_zip",
)
with zipfile.ZipFile(zip_path) as z:
    z.extractall("datasets_cache/longbench_extracted")

# 然后从 datasets_cache/longbench_extracted/data/qasper.jsonl 逐行 json.loads
```

详见 [`eval/longbench_eval.py`](../eval/longbench_eval.py) 的 `_ensure_longbench_data()`
与 `load_longbench_task()` 函数。

## 影响

- **首次运行需要下载 data.zip**（约几十 MB），后续从本地缓存读取
- 不再依赖 `datasets.load_dataset`，与 datasets 库版本解耦
- 21 个 LongBench 任务的 jsonl 都在解压后的 `data/` 目录下，扩展其他任务只需改 task_name

## 备选方案（未采用）

1. **降级 datasets 到 < 3.0**：会牵动 transformers 等依赖，风险大
2. **trust_remote_code=True 强制加载 script**：3.x 版本已彻底移除该兼容路径
3. **改用 LongBench-v2 / LongBench-Chat**：是不同 benchmark，不直接替代

## 验证

冒烟后 PPL 加载成功（n_samples=2，Qwen2-7B + qasper），证明 jsonl 解析正确，
数据 schema（context/input/answers/length）与 LongBench 官方一致。
