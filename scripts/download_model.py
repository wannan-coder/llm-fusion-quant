"""
后台下载 Qwen2-7B 模型到 ./models/qwen2-7b/

用法（建议用 nohup 后台运行，日志落盘）：
    mkdir -p logs
    nohup python scripts/download_model.py > logs/download_model.log 2>&1 &
    tail -f logs/download_model.log   # 实时查看进度

可选环境变量：
    HF_ENDPOINT=https://hf-mirror.com   # 国内访问慢时使用镜像
    HF_TOKEN=your_token                 # 若模型需要登录

断点续传：重复运行本脚本即可，huggingface_hub 会跳过已下载的文件。
"""

import os
import sys
import time

# 支持从环境变量读取镜像地址
endpoint = os.environ.get("HF_ENDPOINT", "")
if endpoint:
    print(f"[INFO] 使用镜像: {endpoint}")

from huggingface_hub import snapshot_download

REPO_ID   = "Qwen/Qwen2-7B"
LOCAL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "qwen2-7b")

print(f"[INFO] 开始下载: {REPO_ID}")
print(f"[INFO] 目标目录: {LOCAL_DIR}")
print(f"[INFO] 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
sys.stdout.flush()

start = time.time()
try:
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=LOCAL_DIR,
        ignore_patterns=["*.msgpack", "flax_*", "tf_*", "rust_*"],  # 只下载 safetensors
        resume_download=True,   # 断点续传
    )
    elapsed = time.time() - start
    print(f"\n[INFO] 下载完成！耗时 {elapsed/60:.1f} 分钟")
    print(f"[INFO] 保存到: {LOCAL_DIR}")
except KeyboardInterrupt:
    print("\n[INFO] 已中断。重新运行脚本可断点续传。")
    sys.exit(1)
except Exception as e:
    print(f"\n[ERROR] 下载失败: {e}")
    print("[HINT] 若因网络问题失败，可设置 HF_ENDPOINT=https://hf-mirror.com 后重试")
    sys.exit(1)
