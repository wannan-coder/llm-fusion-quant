"""
Phase 6A：基于 Triton 的 KV Cache 量化与反量化 Kernel。

设计思路
--------
当前 QuantizedCache（HQQ 后端）在每个 decode step 都走 Python 层的
_quantize() / _dequantize() / torch.cat()，引入约 17% decode 吞吐损耗（Phase 3 实测）。

本模块用更轻量的实现替代上述 Python 路径：
  - 量化：PyTorch op 计算 scale/zero，Triton kernel 完成 bit packing
  - 反量化：Triton kernel 完成 bit unpack + scale，一次 kernel launch
  - cache 管理：SimpleQuantizedKVCache（比 QuantizedCache 更少的 Python dispatch 调用）

版本演进
--------
v1（当前）：Triton kernel 负责 pack/unpack，attention 仍用 PyTorch SDPA
v2（未来）：把 unpack 融入 FlashAttention inner-loop，彻底消除中间 FP16 KV 张量

量化格式（MinMax 仿射量化）
--------------------------
  x_q = round((x - x_min) / (x_max - x_min) * (2^nbits - 1))
  x_q 范围：[0, 2^nbits - 1]

INT2 打包：4 个 uint2 → 1 uint8
  byte = x_q[4p] | (x_q[4p+1] << 2) | (x_q[4p+2] << 4) | (x_q[4p+3] << 6)

INT4 打包：2 个 uint4 → 1 uint8
  byte = x_q[2p] | (x_q[2p+1] << 4)

group_size=64 沿 head_dim（每 64 个元素共享一组 scale/zero）

接口约定
--------
quantize_kv(x, nbits, group_size)
  输入:  x [batch, heads, seq, head_dim]  float16，连续内存
  输出:  packed [batch, heads, seq, head_dim * nbits // 8]  uint8
         scales  [batch, heads, seq, head_dim // group_size]  float16
         zeros   [batch, heads, seq, head_dim // group_size]  float16

dequantize_kv(packed, scales, zeros, head_dim, nbits, group_size)
  输入:  packed / scales / zeros（同上）
  输出:  x [batch, heads, seq, head_dim]  float16
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernel：INT2 pack（每 4 个连续 uint8 → 1 uint8）
# ---------------------------------------------------------------------------

@triton.jit
def _pack_int2_kernel(
    q_ptr,       # [n_rows, head_dim]  uint8 输入（量化整数，值域 [0,3]）
    out_ptr,     # [n_rows, head_dim // 4]  uint8 输出（packed）
    head_dim: tl.constexpr,
    n_rows,
):
    """每个程序处理一行（batch*heads*seq 中的一个 token-head 对）。"""
    row = tl.program_id(0)
    if row >= n_rows:
        return
    # head_dim // 4 是 constexpr，可直接用于 tl.arange
    offs = tl.arange(0, head_dim // 4)     # [head_dim//4]  对应 packed 位置
    base = row * head_dim
    v0 = tl.load(q_ptr + base + offs * 4 + 0).to(tl.int32)
    v1 = tl.load(q_ptr + base + offs * 4 + 1).to(tl.int32)
    v2 = tl.load(q_ptr + base + offs * 4 + 2).to(tl.int32)
    v3 = tl.load(q_ptr + base + offs * 4 + 3).to(tl.int32)
    packed = (v0 & 0x3) | ((v1 & 0x3) << 2) | ((v2 & 0x3) << 4) | ((v3 & 0x3) << 6)
    tl.store(out_ptr + row * (head_dim // 4) + offs, packed.to(tl.uint8))


@triton.jit
def _pack_int4_kernel(
    q_ptr,       # [n_rows, head_dim]  uint8 输入（量化整数，值域 [0,15]）
    out_ptr,     # [n_rows, head_dim // 2]  uint8 输出（packed）
    head_dim: tl.constexpr,
    n_rows,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offs = tl.arange(0, head_dim // 2)
    base = row * head_dim
    v0 = tl.load(q_ptr + base + offs * 2 + 0).to(tl.int32)
    v1 = tl.load(q_ptr + base + offs * 2 + 1).to(tl.int32)
    packed = (v0 & 0xF) | ((v1 & 0xF) << 4)
    tl.store(out_ptr + row * (head_dim // 2) + offs, packed.to(tl.uint8))


# ---------------------------------------------------------------------------
# Triton kernel：INT2 unpack + 反量化（1 uint8 → 4 个 float16）
# ---------------------------------------------------------------------------

@triton.jit
def _unpack_dequant_int2_kernel(
    packed_ptr,  # [n_rows, head_dim // 4]  uint8 输入
    scale_ptr,   # [n_rows, n_groups]  float16 输入
    zero_ptr,    # [n_rows, n_groups]  float16 输入
    out_ptr,     # [n_rows, head_dim]  float16 输出
    head_dim: tl.constexpr,
    group_size: tl.constexpr,   # 64
    n_groups: tl.constexpr,     # head_dim // group_size
    n_rows,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return

    n_packed = head_dim // 4
    n_packed_per_group = group_size // 4  # = 16

    for g in tl.static_range(0, n_groups):
        scale = tl.load(scale_ptr + row * n_groups + g).to(tl.float32)
        zero  = tl.load(zero_ptr  + row * n_groups + g).to(tl.float32)
        max_q = 3.0  # INT2 最大值

        offs = tl.arange(0, group_size // 4)  # constexpr: [16] for group_size=64
        pack_base = row * (head_dim // 4) + g * (group_size // 4)
        bytes_val = tl.load(packed_ptr + pack_base + offs).to(tl.int32)

        # 解包 4 个 int2
        v0 = (bytes_val & 0x3).to(tl.float32) / max_q * scale + zero
        v1 = ((bytes_val >> 2) & 0x3).to(tl.float32) / max_q * scale + zero
        v2 = ((bytes_val >> 4) & 0x3).to(tl.float32) / max_q * scale + zero
        v3 = ((bytes_val >> 6) & 0x3).to(tl.float32) / max_q * scale + zero

        # 写回原始顺序（scatter：packed[p] 对应原始位置 4p, 4p+1, 4p+2, 4p+3）
        out_base = row * head_dim + g * group_size
        tl.store(out_ptr + out_base + offs * 4 + 0, v0.to(tl.float16))
        tl.store(out_ptr + out_base + offs * 4 + 1, v1.to(tl.float16))
        tl.store(out_ptr + out_base + offs * 4 + 2, v2.to(tl.float16))
        tl.store(out_ptr + out_base + offs * 4 + 3, v3.to(tl.float16))


@triton.jit
def _unpack_dequant_int4_kernel(  # noqa: E302
    packed_ptr,  # [n_rows, head_dim // 2]  uint8 输入
    scale_ptr,   # [n_rows, n_groups]  float16 输入
    zero_ptr,    # [n_rows, n_groups]  float16 输入
    out_ptr,     # [n_rows, head_dim]  float16 输出
    head_dim: tl.constexpr,
    group_size: tl.constexpr,
    n_groups: tl.constexpr,
    n_rows,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return

    n_packed = head_dim // 2
    n_packed_per_group = group_size // 2  # = 32

    for g in tl.static_range(0, n_groups):
        scale = tl.load(scale_ptr + row * n_groups + g).to(tl.float32)
        zero  = tl.load(zero_ptr  + row * n_groups + g).to(tl.float32)
        max_q = 15.0

        offs = tl.arange(0, group_size // 2)   # constexpr: [32] for group_size=64
        pack_base = row * (head_dim // 2) + g * (group_size // 2)
        bytes_val = tl.load(packed_ptr + pack_base + offs).to(tl.int32)

        v0 = (bytes_val & 0xF).to(tl.float32) / max_q * scale + zero
        v1 = ((bytes_val >> 4) & 0xF).to(tl.float32) / max_q * scale + zero

        out_base = row * head_dim + g * group_size
        tl.store(out_ptr + out_base + offs * 2 + 0, v0.to(tl.float16))
        tl.store(out_ptr + out_base + offs * 2 + 1, v1.to(tl.float16))


# ---------------------------------------------------------------------------
# Python 包装函数
# ---------------------------------------------------------------------------

def quantize_kv(
    x: torch.Tensor,
    nbits: int = 2,
    group_size: int = 64,
) -> tuple:
    """
    KV cache 张量量化：fp16 → packed uint8 + scale/zero。

    参数
    ----
    x         : [batch, heads, seq, head_dim]  float16，连续内存
    nbits     : 2 或 4
    group_size: 沿 head_dim 的分组大小（须整除 head_dim）

    返回
    ----
    (packed, scales, zeros)
    packed : [batch, heads, seq, head_dim * nbits // 8]  uint8
    scales : [batch, heads, seq, head_dim // group_size]  float16
    zeros  : [batch, heads, seq, head_dim // group_size]  float16
    """
    assert x.dtype == torch.float16, f"x.dtype 须为 float16，当前 {x.dtype}"
    assert nbits in (2, 4), f"nbits 须为 2 或 4，当前 {nbits}"
    assert x.is_contiguous(), "x 须为连续内存"

    batch, heads, seq, head_dim = x.shape
    n_groups = head_dim // group_size
    pack_ratio = 8 // nbits
    n_rows = batch * heads * seq

    # Step 1：用 PyTorch 计算 group-wise scale 和 zero（min-max 仿射）
    x_flat = x.view(n_rows, n_groups, group_size)  # [n_rows, n_groups, 64]
    x_min = x_flat.min(dim=-1).values   # [n_rows, n_groups]
    x_max = x_flat.max(dim=-1).values   # [n_rows, n_groups]
    scale_flat = (x_max - x_min).clamp(min=1e-8)  # [n_rows, n_groups]  实际是 range
    zero_flat  = x_min                              # [n_rows, n_groups]

    # Step 2：量化为整数（PyTorch，结果在 [0, 2^nbits-1]）
    max_q = (1 << nbits) - 1  # 3 for INT2, 15 for INT4
    x_q = ((x_flat - zero_flat.unsqueeze(-1)) / scale_flat.unsqueeze(-1) * max_q)
    x_q = x_q.round_().clamp_(0, max_q).to(torch.uint8)  # [n_rows, n_groups, group_size]

    # Step 3：Triton pack kernel
    # 必须设置当前 CUDA 设备以匹配输入张量的设备，否则多卡场景（device_map='auto'）下
    # Triton 会使用默认 CUDA context（cuda:0）但尝试访问其他设备上的张量，导致报错。
    x_q_cont = x_q.reshape(n_rows, head_dim).contiguous()
    packed = torch.empty(n_rows, head_dim // pack_ratio, dtype=torch.uint8, device=x.device)
    grid = (n_rows,)
    with torch.cuda.device(x.device):
        if nbits == 2:
            _pack_int2_kernel[grid](x_q_cont, packed, head_dim=head_dim, n_rows=n_rows)
        else:
            _pack_int4_kernel[grid](x_q_cont, packed, head_dim=head_dim, n_rows=n_rows)

    packed = packed.view(batch, heads, seq, head_dim // pack_ratio)
    scales = scale_flat.view(batch, heads, seq, n_groups).to(torch.float16)
    zeros  = zero_flat.view(batch, heads, seq, n_groups).to(torch.float16)
    return packed, scales, zeros


def dequantize_kv(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    head_dim: int,
    nbits: int = 2,
    group_size: int = 64,
) -> torch.Tensor:
    """
    packed uint8 → float16（Triton kernel 完成 unpack + scale）。

    参数
    ----
    packed  : [batch, heads, seq, head_dim * nbits // 8]  uint8
    scales  : [batch, heads, seq, head_dim // group_size]  float16
    zeros   : [batch, heads, seq, head_dim // group_size]  float16
    head_dim: 原始 head 维度
    nbits   : 2 或 4
    group_size: 分组大小

    返回
    ----
    x : [batch, heads, seq, head_dim]  float16
    """
    batch, heads, seq, _ = packed.shape
    n_groups = head_dim // group_size
    n_rows = batch * heads * seq

    out = torch.empty(n_rows, head_dim, dtype=torch.float16, device=packed.device)
    grid = (n_rows,)

    # 同 quantize_kv：确保 Triton kernel 使用正确的 CUDA device context
    with torch.cuda.device(packed.device):
        if nbits == 2:
            _unpack_dequant_int2_kernel[grid](
                packed.reshape(n_rows, -1).contiguous(),
                scales.reshape(n_rows, n_groups).contiguous(),
                zeros.reshape(n_rows, n_groups).contiguous(),
                out,
                head_dim=head_dim,
                group_size=group_size,
                n_groups=n_groups,
                n_rows=n_rows,
            )
        else:
            _unpack_dequant_int4_kernel[grid](
                packed.reshape(n_rows, -1).contiguous(),
                scales.reshape(n_rows, n_groups).contiguous(),
                zeros.reshape(n_rows, n_groups).contiguous(),
                out,
                head_dim=head_dim,
                group_size=group_size,
                n_groups=n_groups,
                n_rows=n_rows,
            )

    return out.view(batch, heads, seq, head_dim)


# ---------------------------------------------------------------------------
# SimpleQuantizedKVCache：替代 QuantizedCache 的 cache 对象
# ---------------------------------------------------------------------------

class SimpleQuantizedKVCache:
    """
    用 Triton kernel 替代 HQQ QuantizedCache 的轻量 KV cache。

    相比 QuantizedCache 的优势
    --------------------------
    - 量化/反量化通过 Triton kernel 完成，减少 Python-level CUDA dispatch 调用次数
    - 去掉了 HQQ 的 lazy_initialization、offloading 等复杂逻辑
    - pack/unpack 在 GPU 上完成，无 CPU-GPU 数据搬运

    接口
    ----
    与 transformers Cache 兼容：update(key_states, value_states, layer_idx) 返回 (K, V) fp16
    """

    # transformers generation 流程要求的最小接口属性
    is_compileable = False

    def __init__(
        self,
        nbits: int = 2,
        group_size: int = 64,
        residual_length: int = 128,
    ):
        self.nbits = nbits
        self.group_size = group_size
        self.residual_length = residual_length

        self._packed_k: list = []    # list[tuple(packed, scales, zeros) | None]
        self._packed_v: list = []
        self._res_k: list = []       # list[Tensor | None]  FP16 残差
        self._res_v: list = []
        self._head_dim: list = []

    def _init_layer(self, layer_idx: int):
        while len(self._packed_k) <= layer_idx:
            self._packed_k.append(None)
            self._packed_v.append(None)
            self._res_k.append(None)
            self._res_v.append(None)
            self._head_dim.append(None)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        **kwargs,
    ):
        """
        更新 cache 并返回完整 (K, V) fp16 张量供 attention 使用。

        参数
        ----
        key_states   : [batch, kv_heads, seq_len, head_dim]  fp16
        value_states : 同上
        layer_idx    : 层索引

        返回
        ----
        (keys, values) : [batch, kv_heads, full_ctx_len, head_dim]  fp16
        """
        self._init_layer(layer_idx)
        hd = key_states.shape[-1]
        self._head_dim[layer_idx] = hd

        # prefill（首次调用）：直接量化，返回原始 fp16
        if self._packed_k[layer_idx] is None:
            xk = key_states.contiguous()
            xv = value_states.contiguous()
            self._packed_k[layer_idx] = quantize_kv(xk, self.nbits, self.group_size)
            self._packed_v[layer_idx] = quantize_kv(xv, self.nbits, self.group_size)
            b, h = key_states.shape[:2]
            dev, dt = key_states.device, key_states.dtype
            self._res_k[layer_idx] = torch.empty(b, h, 0, hd, dtype=dt, device=dev)
            self._res_v[layer_idx] = torch.empty(b, h, 0, hd, dtype=dt, device=dev)
            return key_states, value_states

        # decode：反量化历史 + 拼接残差 + 当前 token
        pk, sk, zk = self._packed_k[layer_idx]
        pv, sv, zv = self._packed_v[layer_idx]

        dq_k = dequantize_kv(pk, sk, zk, hd, self.nbits, self.group_size)
        dq_v = dequantize_kv(pv, sv, zv, hd, self.nbits, self.group_size)

        keys_full   = torch.cat([dq_k, self._res_k[layer_idx], key_states],   dim=-2)
        values_full = torch.cat([dq_v, self._res_v[layer_idx], value_states], dim=-2)

        new_res_k = torch.cat([self._res_k[layer_idx], key_states],   dim=-2)
        new_res_v = torch.cat([self._res_v[layer_idx], value_states], dim=-2)

        if new_res_k.shape[-2] >= self.residual_length:
            # 残差满：整体重新量化
            self._packed_k[layer_idx] = quantize_kv(keys_full.contiguous(),   self.nbits, self.group_size)
            self._packed_v[layer_idx] = quantize_kv(values_full.contiguous(), self.nbits, self.group_size)
            b, h, _, _ = key_states.shape
            dev, dt = key_states.device, key_states.dtype
            self._res_k[layer_idx] = torch.empty(b, h, 0, hd, dtype=dt, device=dev)
            self._res_v[layer_idx] = torch.empty(b, h, 0, hd, dtype=dt, device=dev)
        else:
            self._res_k[layer_idx] = new_res_k
            self._res_v[layer_idx] = new_res_v

        return keys_full, values_full

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._packed_k) or self._packed_k[layer_idx] is None:
            return 0
        pk = self._packed_k[layer_idx][0]   # packed tensor
        quantized_seq = pk.shape[-2]         # seq 方向同原始（pack 只压缩 head_dim）
        residual_seq  = self._res_k[layer_idx].shape[-2]
        return quantized_seq + residual_seq

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple:
        """transformers masking_utils 要求：返回 (kv_length, kv_offset)。"""
        kv_offset = 0
        kv_length = self.get_seq_length(layer_idx) + query_length
        return kv_length, kv_offset

    def get_max_cache_shape(self) -> None:
        """动态 cache，无固定上限，返回 None。"""
        return None

    def __len__(self):
        return len(self._packed_k)


# ---------------------------------------------------------------------------
# AdaptiveSimpleQuantizedKVCache：per-layer 精度版本
# ---------------------------------------------------------------------------

class AdaptiveSimpleQuantizedKVCache:
    """
    自适应精度版：不同层使用 precision_map 指定的 nbits。

    参数
    ----
    precision_map  : dict[int, int]，{layer_idx: nbits}
    default_nbits  : 未在 precision_map 中的层使用的默认位数
    group_size     : head_dim 分组大小（默认 64）
    residual_length: FP16 残差窗口大小（默认 128）
    """

    def __init__(
        self,
        precision_map: dict,
        default_nbits: int = 2,
        group_size: int = 64,
        residual_length: int = 128,
    ):
        self.precision_map = precision_map
        self.default_nbits = default_nbits
        self.group_size = group_size
        self.residual_length = residual_length
        # 每层独立一个 SimpleQuantizedKVCache（内部 layer_idx 固定为 0）
        self._caches: dict[int, SimpleQuantizedKVCache] = {}

    def _get(self, layer_idx: int) -> SimpleQuantizedKVCache:
        if layer_idx not in self._caches:
            nbits = self.precision_map.get(layer_idx, self.default_nbits)
            self._caches[layer_idx] = SimpleQuantizedKVCache(
                nbits=nbits,
                group_size=self.group_size,
                residual_length=self.residual_length,
            )
        return self._caches[layer_idx]

    # transformers generation 流程要求的最小接口属性
    is_compileable = False

    def update(self, key_states, value_states, layer_idx, **kwargs):
        return self._get(layer_idx).update(key_states, value_states, layer_idx=0)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self._caches:
            return self._caches[layer_idx].get_seq_length()
        return 0

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple:
        """transformers masking_utils 要求：返回 (kv_length, kv_offset)。"""
        kv_offset = 0
        kv_length = self.get_seq_length(layer_idx) + query_length
        return kv_length, kv_offset

    def get_max_cache_shape(self) -> None:
        return None

    def __len__(self):
        return len(self._caches)
