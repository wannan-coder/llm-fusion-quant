"""
实验运行目录自动命名工具。

每次实验运行默认生成独立的带时间戳目录，避免覆盖历史结果。
目录格式具有辨识性：包含量化类型、关键参数、GPU 配置和时间戳。

示例输出：
    results/fp16_qwen2-7b_single_20260418_1430
    results/awq_w4g128_single_20260418_1430
    results/awq_w4g128_multi_20260418_1430

用法：
    from utils.run_utils import make_run_dir
    out_dir = make_run_dir("awq_w4g128", gpu_mode="single")
"""

import datetime
import os


def make_run_dir(prefix: str, gpu_mode: str = "multi", base: str = "results") -> str:
    """
    自动生成一个带时间戳的、有辨识性的实验输出目录路径。

    目录不会被自动创建（由各实验脚本在写文件时按需 makedirs），
    仅返回路径字符串供后续使用。

    参数
    ----
    prefix   : 实验前缀，如 "fp16_qwen2-7b"、"awq_w4g128"
    gpu_mode : "single" 或 "multi"（几张 GPU 运行）
    base     : 结果根目录，默认 "results"

    返回
    ----
    str，如 "results/awq_w4g128_single_20260418_1430"
    """
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    dir_name = f"{prefix}_{gpu_mode}_{ts}"
    return os.path.join(base, dir_name)
