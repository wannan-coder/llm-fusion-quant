"""
将 QuantizedCache 注入 model.generate() 的 monkey-patch 工具。

设计思路
--------
KV 量化 cache 只在 generate() 路径下生效（自回归 decode）。
PPL 评测（逐 chunk teacher-forcing forward）不走 generate()，
因此本模块只 patch generate()，不改动 model.forward() 语义。

限制
----
- PPL 数字反映的是 FP16 权重精度，不包含 KV 量化误差（teacher-forcing 无 cache）。
  若需测量 KV 量化对 PPL 的影响，须切换为逐 token autoregressive 评测（开销大，Phase 3 暂不做）。
- QuantizedCache 是有状态对象，每次 generate() 调用创建新实例，不跨调用复用。
"""
import functools
import logging

logger = logging.getLogger(__name__)


def patch_model_for_kv_quant(model, kv_cfg: dict):
    """
    Monkey-patch model.generate()，使每次调用时自动注入 QuantizedCache。

    参数
    ----
    model   : transformers PreTrainedModel（已加载到 GPU 的 FP16 模型）
    kv_cfg  : dict，来自 configs/kv_quant.yaml 的 kv_quant 字段

    返回
    ----
    patch 后的 model（原地修改，同一对象）
    """
    if hasattr(model, "_original_generate"):
        logger.warning("[KVQuant] 模型已被 patch，跳过重复操作")
        return model

    from .cache import build_kv_quant_cache

    original_generate = model.generate
    model_config = model.config

    @functools.wraps(original_generate)
    def patched_generate(*args, **kwargs):
        if kwargs.get("past_key_values") is None:
            kwargs["past_key_values"] = build_kv_quant_cache(model_config, kv_cfg)
            logger.debug("[KVQuant] 注入新 QuantizedCache 到 generate()")
        return original_generate(*args, **kwargs)

    model._original_generate = original_generate
    model.generate = patched_generate
    logger.info(
        f"[KVQuant] model.generate() 已 patch → QuantizedCache "
        f"(backend={kv_cfg.get('backend','hqq')}, nbits={kv_cfg.get('nbits',2)})"
    )
    return model


def unpatch_model(model):
    """
    还原 model.generate() 到原始实现。

    参数
    ----
    model : 已被 patch_model_for_kv_quant() 或 patch_model_for_adaptive_kv_quant() 处理过的模型

    返回
    ----
    还原后的 model（原地修改）
    """
    if hasattr(model, "_original_generate"):
        model.generate = model._original_generate
        del model._original_generate
        logger.info("[KVQuant] model.generate() 已还原为原始实现")
    else:
        logger.warning("[KVQuant] unpatch_model：模型未被 patch，无需还原")
    return model


def patch_model_for_adaptive_kv_quant(model, kv_cfg: dict, layer_precision_map: dict):
    """
    Monkey-patch model.generate()，注入 AdaptiveQuantizedCache（per-layer 精度）。

    与 patch_model_for_kv_quant 不同：每层使用 layer_precision_map 指定的独立 nbits。

    参数
    ----
    model               : 已加载到 GPU 的模型（FP16 或 AWQ）
    kv_cfg              : dict，来自 configs/adaptive_kv.yaml 的 kv_quant 字段
    layer_precision_map : dict[int, int]，{layer_idx: nbits}，由 assign_precision() 生成

    返回
    ----
    patch 后的 model（原地修改）
    """
    if hasattr(model, "_original_generate"):
        logger.warning("[AdaptiveKV] 模型已被 patch，跳过重复操作")
        return model

    from .adaptive_cache import build_adaptive_kv_cache

    original_generate = model.generate
    model_config = model.config

    @functools.wraps(original_generate)
    def patched_generate(*args, **kwargs):
        if kwargs.get("past_key_values") is None:
            kwargs["past_key_values"] = build_adaptive_kv_cache(
                model_config, kv_cfg, layer_precision_map
            )
            logger.debug("[AdaptiveKV] 注入新 AdaptiveQuantizedCache 到 generate()")
        return original_generate(*args, **kwargs)

    model._original_generate = original_generate
    model.generate = patched_generate

    counts = {}
    for nb in layer_precision_map.values():
        counts[nb] = counts.get(nb, 0) + 1
    avg = sum(layer_precision_map.values()) / len(layer_precision_map) if layer_precision_map else 0
    logger.info(
        f"[AdaptiveKV] model.generate() 已 patch → AdaptiveQuantizedCache  "
        f"精度分布: {counts}  平均 {avg:.2f} bit"
    )
    return model
