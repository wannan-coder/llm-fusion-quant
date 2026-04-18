"""
后台预下载所有实验所需数据集到项目目录内的 datasets_cache/。

下载后，评测代码（run_ppl.py / lm_eval）无需联网即可直接使用缓存。

用法（建议用 nohup 后台运行，日志落盘）：
    mkdir -p logs
    nohup python scripts/download_datasets.py > logs/download_datasets.log 2>&1 &
    tail -f logs/download_datasets.log   # 实时查看进度

可选环境变量：
    HF_ENDPOINT=https://hf-mirror.com   # 国内访问慢时使用镜像

缓存位置：<项目根目录>/datasets_cache/（固定在项目内，方便打包迁移）
断点续传：重复运行本脚本即可，已缓存的数据集会直接跳过。
"""

import os
import sys
import time

# 必须在 import datasets 之前设置，否则路径已固化
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATASETS_CACHE = os.path.join(_PROJECT_ROOT, "datasets_cache")
os.environ.setdefault("HF_DATASETS_CACHE", _DATASETS_CACHE)
os.makedirs(_DATASETS_CACHE, exist_ok=True)

endpoint = os.environ.get("HF_ENDPOINT", "")
if endpoint:
    print(f"[INFO] 使用镜像: {endpoint}")
print(f"[INFO] 数据集缓存路径: {_DATASETS_CACHE}")

# datasets 必须在设置环境变量之后再 import
from datasets import load_dataset

DATASETS = [
    # (dataset_name, subset_name, split, display_name)
    ("wikitext",         "wikitext-2-raw-v1", "test",       "WikiText-2 (PPL 评测)"),
    ("piqa",             None,                "validation",  "PIQA (zero-shot)"),
    ("Rowan/hellaswag",  None,                "validation",  "HellaSwag (zero-shot)"),
    ("EleutherAI/lambada_openai", None,       "test",        "LAMBADA OpenAI (zero-shot)"),
    ("allenai/winogrande", "winogrande_xl",   "validation",  "WinoGrande (zero-shot)"),
]

print(f"[INFO] 开始下载 {len(DATASETS)} 个数据集")
print(f"[INFO] 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"[INFO] 缓存目录: ~/.cache/huggingface/datasets/")
print()
sys.stdout.flush()

errors = []
for name, subset, split, display in DATASETS:
    print(f"[INFO] 下载: {display} ({name})")
    sys.stdout.flush()
    try:
        start = time.time()
        kwargs = dict(split=split, trust_remote_code=True)
        if subset:
            load_dataset(name, subset, **kwargs)
        else:
            load_dataset(name, **kwargs)
        elapsed = time.time() - start
        print(f"[OK]   {display} 完成，耗时 {elapsed:.1f}s")
    except Exception as e:
        print(f"[ERROR] {display} 失败: {e}")
        errors.append((display, str(e)))
    print()
    sys.stdout.flush()

if errors:
    print(f"[WARN] {len(errors)} 个数据集下载失败：")
    for name, err in errors:
        print(f"  - {name}: {err}")
    print("[HINT] 设置 HF_ENDPOINT=https://hf-mirror.com 后重试")
    sys.exit(1)
else:
    print("[INFO] 全部数据集下载完成！")
    print("[INFO] 后续实验即使断网也能正常运行（数据集已在本地缓存）")
