"""
GPU 显存管理工具函数。

功能：
  - 自动探测多卡环境并计算安全的 max_memory 配置
  - 提供显存快照和 OOM 检查工具

在所有需要加载大模型的脚本中 import 这里的函数，统一管理显存策略。
"""

import logging
from typing import Dict, Optional

import torch

logger = logging.getLogger(__name__)


def get_max_memory(reserve_gb: float = 3.0) -> Dict[str, str]:
    """
    返回适合传入 from_pretrained(max_memory=...) 的字典，
    每张 GPU 预留 reserve_gb 的空闲空间作为缓冲，防止 OOM。

    策略：
      usable = min(total - reserve_gb, current_free - 1GB)
      取两者的小值，既不超出总量，也不吃光当前空闲。

    参数
    ----
    reserve_gb : float
        每张 GPU 至少保留多少 GB 不被模型占用。
        默认 3.0 GB（足够运行 KV Cache、激活值、临时 tensor）。

    返回
    ----
    dict，例如 {0: "20GiB", 1: "20GiB", 2: "20GiB", 3: "19GiB"}
    若没有 GPU，返回空 dict（模型会在 CPU 上运行）。
    """
    if not torch.cuda.is_available():
        logger.warning("没有可用的 GPU，max_memory 返回空 dict，模型将在 CPU 运行")
        return {}

    max_memory = {}
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        free_bytes, total_bytes = torch.cuda.mem_get_info(i)

        reserve_bytes = int(reserve_gb * 1024 ** 3)
        buffer_bytes  = int(1.0   * 1024 ** 3)  # 至少留 1GB 余量给 free

        usable = min(
            total_bytes - reserve_bytes,       # 不超过总量 - 预留
            free_bytes  - buffer_bytes,        # 不吃光当前空闲
        )
        usable = max(usable, 0)
        usable_gib = usable // (1024 ** 3)

        max_memory[i] = f"{usable_gib}GiB"
        logger.info(
            f"GPU {i} ({props.name}): "
            f"total={total_bytes/1024**3:.1f}GB  "
            f"free={free_bytes/1024**3:.1f}GB  "
            f"→ max_memory={usable_gib}GiB"
        )

    return max_memory


def print_gpu_summary():
    """打印所有 GPU 的显存占用摘要，方便 debug。"""
    if not torch.cuda.is_available():
        print("无 GPU")
        return
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        allocated = torch.cuda.memory_allocated(i)
        reserved  = torch.cuda.memory_reserved(i)
        print(
            f"  GPU {i} {props.name}: "
            f"total={total/1024**3:.1f}GB  "
            f"allocated={allocated/1024**3:.2f}GB  "
            f"reserved={reserved/1024**3:.2f}GB  "
            f"free={free/1024**3:.1f}GB"
        )


def get_memory_snapshot(device: Optional[int] = None) -> dict:
    """
    返回当前显存状态快照（dict），用于记录到结果文件。

    参数
    ----
    device : int | None
        指定 GPU 序号；None 表示取当前默认设备。
    """
    if not torch.cuda.is_available():
        return {}
    if device is None:
        device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    return {
        "gpu_id": device,
        "total_gb": round(total / 1024**3, 2),
        "allocated_gb": round(torch.cuda.memory_allocated(device) / 1024**3, 2),
        "reserved_gb":  round(torch.cuda.memory_reserved(device)  / 1024**3, 2),
        "free_gb":       round(free / 1024**3, 2),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated(device) / 1024**3, 2),
    }


def is_oom_error(e: Exception) -> bool:
    """判断一个 RuntimeError 是否是 CUDA OOM 错误。"""
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()
