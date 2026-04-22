"""
KIVI 风格 KV Cache 构建模块。

封装 transformers QuantizedCache 的初始化逻辑，对外暴露统一接口，
并在后端不可用时提供明确的错误提示。
"""
import logging

logger = logging.getLogger(__name__)


def build_kv_quant_cache(model_config, kv_cfg: dict):
    """
    根据配置构建 QuantizedCache 实例。

    参数
    ----
    model_config : PreTrainedConfig
        模型配置对象（model.config）
    kv_cfg : dict
        来自 configs/kv_quant.yaml 的 kv_quant 字段，包含：
          backend          : "hqq" 或 "quanto"
          nbits            : 量化位数（2 或 4）
          axis_key         : K 量化轴（-2 = per-channel，沿 seq_len）
          axis_value       : V 量化轴（-1 = per-token，沿 head_dim）
          q_group_size     : 组大小（64 或 128）
          residual_length  : FP16 残差窗口大小（128）

    返回
    ----
    QuantizedCache 实例，可直接传给 model.generate(past_key_values=...)
    """
    from transformers import QuantizedCache

    backend = kv_cfg.get("backend", "hqq")
    nbits = kv_cfg.get("nbits", 2)
    axis_key = kv_cfg.get("axis_key", 0)
    axis_value = kv_cfg.get("axis_value", 0)
    q_group_size = kv_cfg.get("q_group_size", 64)
    residual_length = kv_cfg.get("residual_length", 128)

    _check_backend(backend)

    logger.info(
        f"[KVQuant] 构建 QuantizedCache: backend={backend}, nbits={nbits}, "
        f"axis_key={axis_key}, axis_value={axis_value}, "
        f"group_size={q_group_size}, residual={residual_length}"
    )

    cache = QuantizedCache(
        backend=backend,
        config=model_config,
        nbits=nbits,
        axis_key=axis_key,
        axis_value=axis_value,
        q_group_size=q_group_size,
        residual_length=residual_length,
    )
    return cache


def _check_backend(backend: str):
    """在构建 cache 前检查后端依赖是否已安装，给出明确提示。"""
    if backend == "hqq":
        try:
            import hqq  # noqa: F401
        except ImportError:
            raise ImportError(
                "HQQ 后端未安装。请运行：pip install hqq\n"
                "或切换到 quanto 后端（需要 pip install optimum-quanto）"
            )
    elif backend == "quanto":
        try:
            import optimum.quanto  # noqa: F401
        except ImportError:
            raise ImportError(
                "optimum-quanto 后端未安装。请运行：pip install optimum-quanto\n"
                "或切换到 hqq 后端（pip install hqq）"
            )
    else:
        raise ValueError(f"未知后端 '{backend}'，支持：'hqq', 'quanto'")
