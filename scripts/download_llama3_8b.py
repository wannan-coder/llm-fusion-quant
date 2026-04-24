"""
后台下载 LLaMA-3-8B 模型到 ./models/llama-3-8b/

用法（建议用 nohup 后台运行，日志落盘）：
    mkdir -p logs
    # LLaMA-3 为 gated 模型，需要先在 HuggingFace 申请访问并设置 token
    export HF_TOKEN=hf_xxx
    nohup python scripts/download_llama3_8b.py > logs/download_llama3_8b.log 2>&1 &
    tail -f logs/download_llama3_8b.log

可选环境变量：
    HF_ENDPOINT=https://hf-mirror.com   # 国内访问慢时使用镜像
    HF_TOKEN=your_token                 # gated 模型必须
    LLAMA3_REPO=NousResearch/Meta-Llama-3-8B  # 若无法访问官方仓库，可改用社区镜像

断点续传：重复运行本脚本即可，huggingface_hub 会跳过已下载的文件。
"""

import os
import sys
import time

endpoint = os.environ.get("HF_ENDPOINT", "")
if endpoint:
    print(f"[INFO] 使用镜像: {endpoint}")

from huggingface_hub import snapshot_download

REPO_ID   = os.environ.get("LLAMA3_REPO", "meta-llama/Meta-Llama-3-8B")
LOCAL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "llama-3-8b")
TOKEN     = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

print(f"[INFO] 开始下载: {REPO_ID}")
print(f"[INFO] 目标目录: {LOCAL_DIR}")
print(f"[INFO] HF_TOKEN: {'已设置' if TOKEN else '未设置（若为 gated 仓库将失败）'}")
print(f"[INFO] 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
sys.stdout.flush()

start = time.time()
try:
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=LOCAL_DIR,
        ignore_patterns=["*.msgpack", "flax_*", "tf_*", "rust_*", "original/*", "*.pth"],
        resume_download=True,
        token=TOKEN,
    )
    elapsed = time.time() - start
    print(f"\n[INFO] 下载完成！耗时 {elapsed/60:.1f} 分钟")
    print(f"[INFO] 保存到: {LOCAL_DIR}")
except KeyboardInterrupt:
    print("\n[INFO] 已中断。重新运行脚本可断点续传。")
    sys.exit(1)
except Exception as e:
    print(f"\n[ERROR] 下载失败: {e}")
    print("[HINT] 若 gated 访问被拒：1) 到 https://huggingface.co/meta-llama/Meta-Llama-3-8B 申请；")
    print("       2) 或改用社区镜像: export LLAMA3_REPO=NousResearch/Meta-Llama-3-8B")
    print("       3) 网络慢可设置: export HF_ENDPOINT=https://hf-mirror.com")
    sys.exit(1)
