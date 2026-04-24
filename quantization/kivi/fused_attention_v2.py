"""
Phase 6A.7：KIVI-style Fused KV Kernel（修复 v1 K 量化布局错误）

v1 bug 回顾
-----------
v1 (`fused_attention.py`) 对 K 和 V 都用"沿 head_dim 分组"的 V-style 量化布局。
Qwen2-7B K 离群通道 max_abs≈167 与正常通道 max_abs≈5 被混入同一 64 元素组，
scale 被拉到 167，正常值全部量化到 0/3 → attention 失真 → 生成乱码。
详见 `docs/phase6a6_quality_collapse.md`。

v2 设计（KIVI 论文）
--------------------
- **K**：per-channel = 沿 **seq_len** 分组。每个 head_dim 通道（channel）跨 group_size
  个连续 tokens 共享 scale。离群通道独享自己的 scale，不污染其他通道。
- **V**：per-token = 沿 **head_dim** 分组（v1 已正确，保留不变）。

实现策略
--------
- 复用 v1 的 Triton pack/unpack kernel 不动 —— 因为 kernel 只看 [n_rows, last_dim]
  形状，把 K 转置为 [batch, heads, head_dim, seq] 后 last_dim 就是 seq，自然得到
  per-channel 分组。零 kernel 改动。
- 新增 `quantize_k_per_channel` / `dequantize_k_per_channel` Python wrapper。
- 新增 `KIVIStyleQuantizedKVCache`：K 走 per-channel，V 走 per-token，K 的 seq
  方向需要对齐 group_size。
- Adaptive 版本 `AdaptiveKIVIStyleQuantizedKVCache`：per-layer 精度。

K 残差对齐策略
--------------
K-per-channel 要求量化的 seq 是 group_size 的整数倍。decode 一次只加 1 token，
所以 K 残差需要先攒到 group_size 的整数倍才能量化。
- prefill 时 ctx 通常是 group_size 倍数（512/2048 等）—— 直接全量化
- 否则保留尾部 `ctx % group_size` 个 token 在 FP16 残差
- decode 中 K 残差累积，到达 `residual_length`（默认 128）时整体重新量化：
  取 `floor(total_seq / group_size) * group_size` 个 tokens 进 packed，剩余进残差
"""

import logging

import torch
import triton
import triton.language as tl

# V 路径直接复用 v1（V 走 head_dim=128 = 2 的幂，v1 pack kernel 工作良好）
from .fused_attention import quantize_kv as _quantize_along_last_dim
from .fused_attention import dequantize_kv as _dequantize_along_last_dim

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pack/Unpack Triton kernel（v2 修复版）：block-loop 支持任意 last_dim
# ---------------------------------------------------------------------------
# v1 pack kernel 用 `tl.arange(0, head_dim // 4)`，要求 head_dim/4 是 2 的幂。
# K-per-channel 把 seq 当 last_dim，seq 可以是 group_size 倍数但不一定 2 的幂
# （decode 重新量化时 seq=2048+128=2176 等）。
# v2 改为按 group_size 块循环：每次处理 group_size 个元素，BLOCK=group_size//pack_ratio
# 始终是 2 的幂（group_size=64, INT2 → BLOCK=16；INT4 → BLOCK=32）。

@triton.jit
def _pack_int2_block_kernel(
    q_ptr,       # [n_rows, last_dim]  uint8 输入（值域 [0,3]）
    out_ptr,     # [n_rows, last_dim // 4]  uint8 输出
    last_dim: tl.constexpr,
    group_size: tl.constexpr,
    n_groups: tl.constexpr,    # last_dim // group_size
    n_rows,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    in_base  = row * last_dim
    out_base = row * (last_dim // 4)
    block_offs = tl.arange(0, group_size // 4)   # constexpr [16] for gs=64

    for g in range(n_groups):
        ipos = in_base + g * group_size
        opos = out_base + g * (group_size // 4)
        v0 = tl.load(q_ptr + ipos + block_offs * 4 + 0).to(tl.int32)
        v1 = tl.load(q_ptr + ipos + block_offs * 4 + 1).to(tl.int32)
        v2 = tl.load(q_ptr + ipos + block_offs * 4 + 2).to(tl.int32)
        v3 = tl.load(q_ptr + ipos + block_offs * 4 + 3).to(tl.int32)
        packed = (v0 & 0x3) | ((v1 & 0x3) << 2) | ((v2 & 0x3) << 4) | ((v3 & 0x3) << 6)
        tl.store(out_ptr + opos + block_offs, packed.to(tl.uint8))


@triton.jit
def _pack_int4_block_kernel(
    q_ptr,       # [n_rows, last_dim]  uint8 输入（值域 [0,15]）
    out_ptr,     # [n_rows, last_dim // 2]  uint8 输出
    last_dim: tl.constexpr,
    group_size: tl.constexpr,
    n_groups: tl.constexpr,
    n_rows,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    in_base  = row * last_dim
    out_base = row * (last_dim // 2)
    block_offs = tl.arange(0, group_size // 2)   # constexpr [32] for gs=64

    for g in range(n_groups):
        ipos = in_base + g * group_size
        opos = out_base + g * (group_size // 2)
        v0 = tl.load(q_ptr + ipos + block_offs * 2 + 0).to(tl.int32)
        v1 = tl.load(q_ptr + ipos + block_offs * 2 + 1).to(tl.int32)
        packed = (v0 & 0xF) | ((v1 & 0xF) << 4)
        tl.store(out_ptr + opos + block_offs, packed.to(tl.uint8))


def _quantize_along_last_dim_v2(x: torch.Tensor, nbits: int, group_size: int) -> tuple:
    """
    v2 量化（block-loop pack kernel），支持任意 last_dim 是 group_size 的整数倍。

    输入 x：[batch, heads, m, last_dim]  fp16
    输出：(packed, scales, zeros)
      packed: [batch, heads, m, last_dim * nbits // 8]  uint8
      scales/zeros: [batch, heads, m, last_dim // group_size]  fp16
    """
    assert x.dtype == torch.float16
    assert nbits in (2, 4)
    assert x.is_contiguous()
    assert x.shape[-1] % group_size == 0, f"last_dim ({x.shape[-1]}) 须是 group_size ({group_size}) 整数倍"

    *lead, last_dim = x.shape
    n_rows = 1
    for v in lead:
        n_rows *= v
    n_groups = last_dim // group_size
    pack_ratio = 8 // nbits

    x_flat = x.view(n_rows, n_groups, group_size)
    x_min = x_flat.min(dim=-1).values
    x_max = x_flat.max(dim=-1).values
    scale_flat = (x_max - x_min).clamp(min=1e-8)
    zero_flat  = x_min

    max_q = (1 << nbits) - 1
    x_q = ((x_flat - zero_flat.unsqueeze(-1)) / scale_flat.unsqueeze(-1) * max_q)
    x_q = x_q.round_().clamp_(0, max_q).to(torch.uint8)

    x_q_cont = x_q.reshape(n_rows, last_dim).contiguous()
    packed = torch.empty(n_rows, last_dim // pack_ratio, dtype=torch.uint8, device=x.device)
    grid = (n_rows,)
    with torch.cuda.device(x.device):
        if nbits == 2:
            _pack_int2_block_kernel[grid](
                x_q_cont, packed,
                last_dim=last_dim, group_size=group_size, n_groups=n_groups, n_rows=n_rows,
            )
        else:
            _pack_int4_block_kernel[grid](
                x_q_cont, packed,
                last_dim=last_dim, group_size=group_size, n_groups=n_groups, n_rows=n_rows,
            )

    packed = packed.view(*lead, last_dim // pack_ratio)
    scales = scale_flat.view(*lead, n_groups).to(torch.float16)
    zeros  = zero_flat.view(*lead, n_groups).to(torch.float16)
    return packed, scales, zeros


def _dequantize_along_last_dim_v2(packed, scales, zeros, last_dim, nbits, group_size):
    """v1 unpack kernel 已是按 group 循环结构，可直接复用（取 head_dim 别名为 last_dim）。"""
    return _dequantize_along_last_dim(
        packed, scales, zeros,
        head_dim=last_dim,
        nbits=nbits,
        group_size=group_size,
    )


# ---------------------------------------------------------------------------
# K per-channel：沿 seq_len 分组
# ---------------------------------------------------------------------------

def quantize_k_per_channel(k: torch.Tensor, nbits: int, group_size: int) -> tuple:
    """
    K 量化（per-channel，沿 seq_len 分组）。

    输入
    ----
    k          : [batch, heads, seq, head_dim]  float16，**seq 必须是 group_size 的整数倍**
    nbits      : 2 或 4
    group_size : seq 方向的分组大小（默认 64）

    输出
    ----
    (packed, scales, zeros)
      packed : [batch, heads, head_dim, seq * nbits // 8]  uint8
               注意维度顺序与 V 不同 —— 转置过的
      scales : [batch, heads, head_dim, seq // group_size]  float16
      zeros  : 同 scales

    实现
    ----
    把 K 转置为 [batch, heads, head_dim, seq]，复用 quantize_kv（沿最后一维分组）。
    seq 在最后一维 → 每 group_size 个连续 tokens 共享 scale → 实现 per-channel。
    """
    b, h, s, d = k.shape
    if s % group_size != 0:
        raise ValueError(
            f"K per-channel 量化要求 seq ({s}) 是 group_size ({group_size}) 的整数倍；"
            "调用方必须先用残差对齐"
        )
    k_t = k.transpose(-2, -1).contiguous()  # [b, h, d, s]
    # 用 v2 block-loop pack kernel：last_dim=seq 不必是 2 的幂，仅需 group_size 倍数
    packed, scales, zeros = _quantize_along_last_dim_v2(k_t, nbits=nbits, group_size=group_size)
    return packed, scales, zeros


def dequantize_k_per_channel(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    seq: int,
    nbits: int,
    group_size: int,
) -> torch.Tensor:
    """
    K 反量化（per-channel）→ 输出形状回到 [batch, heads, seq, head_dim]。
    """
    # v1 unpack kernel 已是 group-loop 结构，可直接复用（任意 last_dim 是 group_size 倍数）
    k_t = _dequantize_along_last_dim_v2(
        packed, scales, zeros,
        last_dim=seq,
        nbits=nbits,
        group_size=group_size,
    )
    # 转置回 [b, h, s, d]
    return k_t.transpose(-2, -1).contiguous()


# ---------------------------------------------------------------------------
# V per-token：沿 head_dim 分组（v1 行为，重新导出方便对齐）
# ---------------------------------------------------------------------------

def quantize_v_per_token(v: torch.Tensor, nbits: int, group_size: int) -> tuple:
    """V 量化（per-token，沿 head_dim 分组）—— 与 v1 quantize_kv 行为一致。"""
    return _quantize_along_last_dim(v, nbits=nbits, group_size=group_size)


def dequantize_v_per_token(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    head_dim: int,
    nbits: int,
    group_size: int,
) -> torch.Tensor:
    """V 反量化（per-token）。"""
    return _dequantize_along_last_dim(packed, scales, zeros, head_dim=head_dim,
                                       nbits=nbits, group_size=group_size)


# ---------------------------------------------------------------------------
# KIVIStyleQuantizedKVCache：K per-channel + V per-token + 残差对齐
# ---------------------------------------------------------------------------

class KIVIStyleQuantizedKVCache:
    """
    KIVI-style 量化 KV cache（修复 v1 K 布局错误）。

    与 v1 SimpleQuantizedKVCache 的区别
    -----------------------------------
    - K 走 per-channel（沿 seq_len 分组），V 走 per-token（沿 head_dim 分组）
    - K 残差需要保持 seq 对齐 group_size，重新量化时只压 aligned 部分
    - 对外接口（update / get_seq_length / get_mask_sizes / get_max_cache_shape）保持兼容

    参数
    ----
    nbits           : 2 或 4
    group_size      : K 沿 seq 分组、V 沿 head_dim 分组共用同一 group_size（默认 64）
    residual_length : FP16 残差窗口大小（默认 128）；K 残差实际可超过此值以保对齐
    """

    is_compileable = False

    def __init__(self, nbits: int = 2, group_size: int = 64, residual_length: int = 128):
        self.nbits = nbits
        self.group_size = group_size
        self.residual_length = residual_length

        # 每层独立存储
        self._packed_k: list = []   # list[(packed, scales, zeros) | None]，K per-channel 格式
        self._packed_v: list = []   # list[(packed, scales, zeros) | None]，V per-token 格式
        self._res_k:    list = []   # list[Tensor | None]，FP16 K 残差 [b, h, r, hd]
        self._res_v:    list = []
        self._head_dim: list = []
        # 已被量化的 K seq 长度（不含残差）
        self._quant_k_seq: list = []

    def _init_layer(self, layer_idx: int):
        while len(self._packed_k) <= layer_idx:
            self._packed_k.append(None)
            self._packed_v.append(None)
            self._res_k.append(None)
            self._res_v.append(None)
            self._head_dim.append(None)
            self._quant_k_seq.append(0)

    def _quantize_k_aligned(self, k_full: torch.Tensor):
        """
        把一个完整 FP16 K 张量切成 (aligned_part, residual_part)，量化 aligned_part。
        返回 (packed_tuple, residual_fp16_tensor, aligned_seq_len)。
        """
        b, h, s, d = k_full.shape
        gs = self.group_size
        aligned = (s // gs) * gs
        if aligned == 0:
            # 数据不够一个 group：全部留在残差
            return None, k_full, 0
        k_aligned = k_full[:, :, :aligned, :].contiguous()
        k_residual = k_full[:, :, aligned:, :].contiguous()
        packed_tuple = quantize_k_per_channel(k_aligned, nbits=self.nbits, group_size=gs)
        return packed_tuple, k_residual, aligned

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor,
               layer_idx: int, **kwargs):
        """
        更新 cache 并返回完整 (K, V) fp16 供 attention 使用。

        参数
        ----
        key_states   : [batch, kv_heads, seq_len, head_dim]  fp16
        value_states : 同上
        layer_idx    : 层索引

        返回
        ----
        (keys_full, values_full) : [batch, kv_heads, total_seq, head_dim]  fp16
        """
        self._init_layer(layer_idx)
        hd = key_states.shape[-1]
        self._head_dim[layer_idx] = hd
        b, h = key_states.shape[:2]
        dev, dt = key_states.device, key_states.dtype

        # ---------------- prefill（首次调用）----------------
        if self._packed_k[layer_idx] is None and self._res_k[layer_idx] is None:
            # K：对齐量化
            packed_k, res_k, qseq = self._quantize_k_aligned(key_states.contiguous())
            self._packed_k[layer_idx]    = packed_k        # 可能 None（ctx < gs）
            self._res_k[layer_idx]       = res_k
            self._quant_k_seq[layer_idx] = qseq
            # V：直接量化（任意 seq 都可以）
            self._packed_v[layer_idx] = quantize_v_per_token(
                value_states.contiguous(), nbits=self.nbits, group_size=self.group_size,
            )
            # V 残差始终为空（V 不需要残差对齐）
            self._res_v[layer_idx] = torch.empty(b, h, 0, hd, dtype=dt, device=dev)
            return key_states, value_states

        # ---------------- decode ----------------
        # 1. dequant 历史
        if self._packed_k[layer_idx] is not None:
            pk, sk, zk = self._packed_k[layer_idx]
            qseq_k = self._quant_k_seq[layer_idx]
            dq_k = dequantize_k_per_channel(pk, sk, zk, seq=qseq_k,
                                             nbits=self.nbits, group_size=self.group_size)
        else:
            dq_k = torch.empty(b, h, 0, hd, dtype=dt, device=dev)

        pv, sv, zv = self._packed_v[layer_idx]
        dq_v = dequantize_v_per_token(pv, sv, zv, head_dim=hd,
                                       nbits=self.nbits, group_size=self.group_size)

        # 2. 拼接：完整 fp16 张量供 attention 使用
        keys_full   = torch.cat([dq_k, self._res_k[layer_idx], key_states], dim=-2)
        values_full = torch.cat([dq_v, self._res_v[layer_idx], value_states], dim=-2)

        # 3. 更新残差 / 决定是否重新量化
        new_res_k = torch.cat([self._res_k[layer_idx], key_states], dim=-2)
        new_res_v = torch.cat([self._res_v[layer_idx], value_states], dim=-2)

        if new_res_k.shape[-2] >= self.residual_length:
            # 残差满：把整个 K（quantized + residual + new）重新量化（aligned 部分）
            packed_k, res_k, qseq = self._quantize_k_aligned(keys_full.contiguous())
            self._packed_k[layer_idx]    = packed_k
            self._res_k[layer_idx]       = res_k
            self._quant_k_seq[layer_idx] = qseq
            # V 也整体重新量化（无对齐约束）
            self._packed_v[layer_idx] = quantize_v_per_token(
                values_full.contiguous(), nbits=self.nbits, group_size=self.group_size,
            )
            self._res_v[layer_idx] = torch.empty(b, h, 0, hd, dtype=dt, device=dev)
        else:
            self._res_k[layer_idx] = new_res_k
            self._res_v[layer_idx] = new_res_v

        return keys_full, values_full

    # ---- transformers 兼容接口 ----

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._head_dim) or self._head_dim[layer_idx] is None:
            return 0
        qseq = self._quant_k_seq[layer_idx]
        rseq = self._res_k[layer_idx].shape[-2] if self._res_k[layer_idx] is not None else 0
        return qseq + rseq

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple:
        return self.get_seq_length(layer_idx) + query_length, 0

    def get_max_cache_shape(self):
        return None

    def __len__(self):
        return len(self._head_dim)


# ---------------------------------------------------------------------------
# Adaptive 版本：per-layer 精度
# ---------------------------------------------------------------------------

class AdaptiveKIVIStyleQuantizedKVCache:
    """
    Per-layer 精度版本：根据 precision_map 决定每层的 nbits。
    内部为每层维护一个独立的 KIVIStyleQuantizedKVCache。
    """

    is_compileable = False

    def __init__(self, precision_map: dict, default_nbits: int = 2,
                 group_size: int = 64, residual_length: int = 128):
        self.precision_map = precision_map
        self.default_nbits = default_nbits
        self.group_size = group_size
        self.residual_length = residual_length
        self._caches: dict = {}

    def _get(self, layer_idx: int) -> KIVIStyleQuantizedKVCache:
        if layer_idx not in self._caches:
            nbits = self.precision_map.get(layer_idx, self.default_nbits)
            self._caches[layer_idx] = KIVIStyleQuantizedKVCache(
                nbits=nbits,
                group_size=self.group_size,
                residual_length=self.residual_length,
            )
        return self._caches[layer_idx]

    def update(self, key_states, value_states, layer_idx, **kwargs):
        return self._get(layer_idx).update(key_states, value_states, layer_idx=0)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self._caches:
            return self._caches[layer_idx].get_seq_length()
        return 0

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple:
        return self.get_seq_length(layer_idx) + query_length, 0

    def get_max_cache_shape(self):
        return None

    def __len__(self):
        return len(self._caches)
