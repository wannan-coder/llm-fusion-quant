"""
自适应 KV Cache：per-layer 精度选择。

动机
----
固定 INT2 量化所有层的假设是"所有层对 KV 量化同等敏感"。
实际上不同 transformer 层的 KV 分布差异显著：浅层注意力分布更尖锐（敏感），
深层更鲁棒。AdaptiveQuantizedCache 对敏感层用 INT4，鲁棒层用 INT2，
在相同平均 bit 宽度（如 2.5 bit）下取得比均匀 INT2 更好的精度。

实现
----
继承 transformers.QuantizedCache，重写 __init__ 以按 layer_precision_map 为每层
创建独立的 HQQQuantizedLayer 实例（nbits 在创建时固定，不依赖全局 self.nbits）。
这比临时修改 self.nbits 更干净，且 dequantize 时 nbits 从 HQQ 存储的元数据中读取，
不受外部变量影响。

输入（build_adaptive_kv_cache）
----
model_config         : PreTrainedConfig（model.config）
kv_cfg               : dict，来自 configs/adaptive_kv.yaml 的 kv_quant 字段
layer_precision_map  : dict[int, int]，来自 sensitivity.assign_precision()

输出
----
AdaptiveQuantizedCache 实例，可直接传给 model.generate(past_key_values=...)
"""

import logging

from transformers import QuantizedCache
from transformers.cache_utils import Cache, HQQQuantizedLayer

logger = logging.getLogger(__name__)


class AdaptiveQuantizedCache(QuantizedCache):
    """
    Per-layer precision KV cache。

    每层的 HQQQuantizedLayer 在初始化时已固定 nbits，无需在 update() 中动态切换。

    参数
    ----
    backend              : "hqq"（目前只支持 hqq）
    config               : PreTrainedConfig（model.config）
    layer_precision_map  : dict[int, int]，{layer_idx: nbits}
    nbits_default        : 未在 map 中指定的层的默认 nbits
    axis_key             : K 量化轴（0 或 1）
    axis_value           : V 量化轴（0 或 1）
    q_group_size         : 每组共享 scale/zero
    residual_length      : FP16 残差窗口（最近 N token 保持 FP16）
    """

    def __init__(
        self,
        backend: str,
        config,
        layer_precision_map: dict,
        nbits_default: int = 2,
        axis_key: int = 0,
        axis_value: int = 0,
        q_group_size: int = 64,
        residual_length: int = 128,
    ):
        if backend != "hqq":
            raise ValueError(
                f"AdaptiveQuantizedCache 目前只支持 hqq 后端，收到: {backend}"
            )

        cfg = config.get_text_config(decoder=True)
        layers = []
        for layer_idx in range(cfg.num_hidden_layers):
            nbits = layer_precision_map.get(layer_idx, nbits_default)
            layers.append(
                HQQQuantizedLayer(nbits, axis_key, axis_value, q_group_size, residual_length)
            )

        # 跳过 QuantizedCache.__init__（它会创建全精度统一的层列表），
        # 直接调用 Cache.__init__ 传入我们按精度定制的 layers
        Cache.__init__(self, layers=layers)

        # 保存元信息供外部查询
        self.backend              = backend
        self.nbits                = nbits_default      # fallback（不影响实际量化）
        self.axis_key             = axis_key
        self.axis_value           = axis_value
        self.q_group_size         = q_group_size
        self.residual_length      = residual_length
        self.layer_precision_map  = layer_precision_map
        self._nbits_default       = nbits_default

        # 打印配置摘要
        counts = {}
        for nbits in layer_precision_map.values():
            counts[nbits] = counts.get(nbits, 0) + 1
        avg = sum(layer_precision_map.values()) / len(layer_precision_map) if layer_precision_map else nbits_default
        logger.info(
            f"[AdaptiveCache] {cfg.num_hidden_layers} 层  精度分布: {counts}  "
            f"平均 {avg:.2f} bit  residual={residual_length}"
        )


# ---------------------------------------------------------------------------
# 工厂函数
# ---------------------------------------------------------------------------

def build_adaptive_kv_cache(model_config, kv_cfg: dict, layer_precision_map: dict):
    """
    根据配置和精度分配图构建 AdaptiveQuantizedCache。

    参数
    ----
    model_config        : PreTrainedConfig（model.config）
    kv_cfg              : dict，来自 configs/adaptive_kv.yaml 的 kv_quant 字段：
                            backend, nbits_low, axis_key, axis_value, q_group_size, residual_length
    layer_precision_map : dict[int, int]，{layer_idx: nbits}，由 sensitivity.assign_precision() 生成

    返回
    ----
    AdaptiveQuantizedCache 实例
    """
    return AdaptiveQuantizedCache(
        backend             = kv_cfg.get("backend",          "hqq"),
        config              = model_config,
        layer_precision_map = layer_precision_map,
        nbits_default       = kv_cfg.get("nbits_low",        2),
        axis_key            = kv_cfg.get("axis_key",         0),
        axis_value          = kv_cfg.get("axis_value",       0),
        q_group_size        = kv_cfg.get("q_group_size",     64),
        residual_length     = kv_cfg.get("residual_length",  128),
    )
