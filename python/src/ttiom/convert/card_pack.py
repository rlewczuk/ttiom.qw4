# SPDX-License-Identifier: Apache-2.0
"""Card File tile packers, 8-bank striping, and baked upload transforms."""

from __future__ import annotations

import numpy as np
import torch

from ttiom.convert import bfp4_gptq, rtn
from ttiom.convert.card_gguf import ALIGNMENT, Q8_SCALE_STRIP_BYTES, CardType, align_up

_MXFP4_CODED_REMAP = np.array([0, 1, 2, 3, 4, 6, 5, 7, 0, 9, 10, 11, 12, 14, 13, 15], dtype=np.uint8)


def bank_n_range(nt: int, banks: int, bank: int) -> tuple[int, int]:
    """Return (valid_n_tiles, global_n_tile_offset) for `bank`, matching dense_stream/plan.cpp."""
    base = nt // banks
    rem = nt % banks
    count = base + (1 if bank < rem else 0)
    offset = bank * base + min(bank, rem)
    return count, offset


def pad_to_tile_multiple(arr: np.ndarray) -> np.ndarray:
    """Zero-pad a 2-D array [R, C] to multiples of 32 along both axes."""
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D array for tiling, got shape {arr.shape}")
    r, c = arr.shape
    r_pad = align_up(r, 32)
    c_pad = align_up(c, 32)
    if r_pad == r and c_pad == c:
        return np.ascontiguousarray(arr)
    out = np.zeros((r_pad, c_pad), dtype=arr.dtype)
    out[:r, :c] = arr
    return out


def transpose_kn(w_nk: np.ndarray) -> np.ndarray:
    """Transpose [N, K] linear weights into device [K, N] orientation."""
    if w_nk.ndim != 2:
        raise ValueError(f"transpose_kn requires 2-D array, got shape {w_nk.shape}")
    return np.ascontiguousarray(w_nk.T)


def tt_rope_permute_rows(
    w_nk: np.ndarray,
    *,
    n_heads: int,
    head_dim: int,
    head_stride: int,
    rotary_dim: int,
) -> np.ndarray:
    """Apply TT RoPE permutation to the first `head_dim` rows of each head (matching gguf_weights.cpp)."""
    if w_nk.ndim != 2:
        raise ValueError(f"tt_rope_permute_rows requires 2-D array, got shape {w_nk.shape}")
    if w_nk.shape[0] != n_heads * head_stride:
        raise ValueError(f"tt_rope_permute_rows: rows {w_nk.shape[0]} != n_heads*head_stride {n_heads * head_stride}")
    if rotary_dim < 0 or rotary_dim > head_dim or rotary_dim % 2 != 0:
        raise ValueError(f"tt_rope_permute_rows: invalid rotary_dim {rotary_dim} for head_dim {head_dim}")

    non_rot = head_dim - rotary_dim
    half = rotary_dim // 2
    idx = np.empty(head_dim, dtype=np.int64)
    idx[:non_rot] = np.arange(rotary_dim, head_dim, dtype=np.int64)
    idx[non_rot::2] = np.arange(half, dtype=np.int64)
    idx[non_rot + 1 :: 2] = np.arange(half, rotary_dim, dtype=np.int64)

    out = w_nk.copy()
    for h in range(n_heads):
        base = h * head_stride
        out[base : base + head_dim] = w_nk[base + idx]
    return out


def fuse_hc_down_inject_packed(down_nk: np.ndarray, inject_nk: np.ndarray) -> np.ndarray:
    """Fuse HC down [hc_lowrank, K_hc] and inject [hc_count, K_hc] into packed [align_up(L+S, 32), K_hc]."""
    if down_nk.ndim != 2 or inject_nk.ndim != 2 or down_nk.shape[1] != inject_nk.shape[1]:
        raise ValueError(f"fuse_hc_down_inject_packed: incompatible shapes {down_nk.shape} and {inject_nk.shape}")
    hc_lr, k_hc = down_nk.shape
    hc_count = inject_nk.shape[0]
    n_packed = align_up(hc_lr + hc_count, 32)
    out = np.zeros((n_packed, k_hc), dtype=down_nk.dtype)
    out[:hc_lr] = down_nk
    out[hc_lr : hc_lr + hc_count] = inject_nk
    return out


def fuse_hc_down_inject(down_nk: np.ndarray, inject_nk: np.ndarray) -> np.ndarray:
    """Fuse HC down [hc_lowrank, K_hc] and inject [hc_count, K_hc] into [hc_lowrank + 32*hc_count, K_hc]."""
    if down_nk.ndim != 2 or inject_nk.ndim != 2 or down_nk.shape[1] != inject_nk.shape[1]:
        raise ValueError(f"fuse_hc_down_inject: incompatible shapes {down_nk.shape} and {inject_nk.shape}")
    hc_lr, k_hc = down_nk.shape
    hc_count = inject_nk.shape[0]
    out = np.zeros((hc_lr + 32 * hc_count, k_hc), dtype=down_nk.dtype)
    out[:hc_lr] = down_nk
    for idx in range(hc_count):
        out[hc_lr + 32 * idx] = inject_nk[idx]
    return out


def conv1d_tap_major(w: np.ndarray) -> np.ndarray:
    """Convert HF conv1d [C, 1, T] or [C, T] into tap-major [T, C]."""
    arr = np.squeeze(w)
    if arr.ndim != 2:
        raise ValueError(f"conv1d_tap_major: expected 2-D after squeeze, got shape {arr.shape}")
    return np.ascontiguousarray(arr.T)


def unreorder_v_heads(
    arr: np.ndarray,
    dim: int,
    num_k_heads: int,
    num_v_per_k: int,
    head_dim: int,
) -> np.ndarray:
    """Un-reorder GDN V-heads from GGUF tiled order (r, nk, head_dim) to HF grouped order (nk, r, head_dim).

    Matches src/model/dense/gguf_weights.cpp unreorder_v_heads_blocks.
    """
    if arr.ndim == 0:
        raise ValueError("unreorder_v_heads requires at least 1-D array")
    axis = dim % arr.ndim
    want = num_k_heads * num_v_per_k * head_dim
    if arr.shape[axis] != want:
        raise ValueError(
            f"unreorder_v_heads: axis {axis} size {arr.shape[axis]} != {num_k_heads}*{num_v_per_k}*{head_dim} ({want})"
        )
    if num_v_per_k == 1:
        return np.ascontiguousarray(arr)
    reshaped = arr.reshape(arr.shape[:axis] + (num_v_per_k, num_k_heads, head_dim) + arr.shape[axis + 1 :])
    return np.ascontiguousarray(reshaped.swapaxes(axis, axis + 1).reshape(arr.shape))


def f32_to_bf16_u16(arr: np.ndarray, name: str = "") -> np.ndarray:
    """Round finite float32 array to BF16 RNE uint16 bit patterns, canonicalizing -0 to +0."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    if not np.isfinite(f32).all():
        raise ValueError(f"{name}: contains non-finite F32 values")
    u32 = f32.view("<u4")
    # IEEE round-to-nearest-even from fp32 to bf16
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    bf16[bf16 == 0x8000] = 0
    return bf16


def encode_bf16_tiles(w_bf16_u16: np.ndarray, name: str = "") -> np.ndarray:
    """Pack [R, C] uint16 BF16 matrix into [kt, nt, 2048] uint8 TILED_NFACES tiles."""
    u16 = np.ascontiguousarray(w_bf16_u16, dtype="<u2").copy()
    if ((u16 & 0x7F80) == 0x7F80).any():
        raise ValueError(f"{name}: contains non-finite BF16 values (NaN/Inf)")
    u16[u16 == 0x8000] = 0
    padded = pad_to_tile_multiple(u16)
    kt, nt = padded.shape[0] // 32, padded.shape[1] // 32
    faces = padded.reshape(kt, 2, 16, nt, 2, 16).transpose(0, 3, 1, 4, 2, 5)
    return np.ascontiguousarray(faces).view(np.uint8).reshape(kt, nt, 2048)


def encode_f32_tiles(w_f32: np.ndarray, name: str = "") -> np.ndarray:
    """Pack [R, C] float32 matrix into [kt, nt, 4096] uint8 TILED_NFACES tiles."""
    u32 = np.ascontiguousarray(w_f32, dtype="<f4").view("<u4").copy()
    if ((u32 & 0x7F800000) == 0x7F800000).any():
        raise ValueError(f"{name}: contains non-finite F32 values (NaN/Inf)")
    u32[u32 == 0x80000000] = 0
    padded = pad_to_tile_multiple(u32)
    kt, nt = padded.shape[0] // 32, padded.shape[1] // 32
    faces = padded.reshape(kt, 2, 16, nt, 2, 16).transpose(0, 3, 1, 4, 2, 5)
    return np.ascontiguousarray(faces).view(np.uint8).reshape(kt, nt, 4096)


@torch.no_grad()
def encode_bfp8_tiles(w_f32: torch.Tensor | np.ndarray, name: str = "") -> np.ndarray:
    """Pack [R, C] finite floating matrix into [kt, nt, 1088] uint8 TILED_NFACES Bfp8_b tiles."""
    t = w_f32.float() if isinstance(w_f32, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(w_f32, dtype="<f4"))
    if t.dim() != 2:
        raise ValueError(f"{name}: encode_bfp8_tiles requires 2-D tensor, got {list(t.shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name}: contains non-finite values")
    r, c = t.shape
    r_pad, c_pad = align_up(r, 32), align_up(c, 32)
    if r_pad != r or c_pad != c:
        padded = torch.zeros((r_pad, c_pad), dtype=torch.float32)
        padded[:r, :c] = t
        t = padded
    kt, nt = r_pad // 32, c_pad // 32
    faces = t.reshape(kt, 2, 16, nt, 2, 16).permute(0, 3, 1, 4, 2, 5).reshape(kt, nt, 4, 16, 16)
    exp, sm = rtn.bfp8(faces)  # exp: [kt, nt, 4, 16], sm: [kt, nt, 4, 16, 16]
    tiles = torch.cat([exp.reshape(kt, nt, 64), sm.reshape(kt, nt, 1024)], dim=-1)
    return tiles.cpu().numpy()


def encode_q8_code_tiles(w_bf16_u16: np.ndarray, name: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Encode [K, N] BF16 matrix into (code_tiles [kt, nt, 1088], scale_strips [kt, nt, 64]).

    Matches src/ops/q8_code_matmul/pack.cpp pack_bf16_bank_local (binary16 RNE scale + rintf ties-to-even).
    """
    u16 = np.ascontiguousarray(w_bf16_u16, dtype="<u2")
    if ((u16 & 0x7F80) == 0x7F80).any():
        raise ValueError(f"{name}: contains non-finite BF16 values")
    padded = pad_to_tile_multiple(u16)
    k_pad, n_pad = padded.shape
    kt, nt = k_pad // 32, n_pad // 32

    f32 = (padded.astype("<u4") << np.uint32(16)).view("<f4")  # [k_pad, n_pad]
    blocks = f32.reshape(kt, 32, nt, 32).transpose(0, 2, 3, 1)  # [kt, nt, 32(j), 32(i)]
    amax = np.abs(blocks).max(axis=-1)  # [kt, nt, 32]

    nonzero = amax > 0.0
    d_f32 = np.where(nonzero, amax / np.float32(127.0), np.float32(0.0)).astype("<f4")
    d_f16 = d_f32.astype("<f2")
    d_bits = d_f16.view("<u2")
    if ((d_bits & 0x7FFF) >= 0x7C00).any():
        raise ValueError(f"{name}: Q8Code binary16 scale overflow")
    if (nonzero & ((d_bits & 0x7FFF) == 0)).any():
        raise ValueError(f"{name}: Q8Code binary16 scale underflow")

    d_widen = d_f16.astype("<f4")  # exact widen including subnormals
    safe_d = np.where(nonzero, d_widen, np.float32(1.0))[..., None]
    qf = np.where(nonzero[..., None], blocks / safe_d, np.float32(0.0))
    q_ji = np.clip(np.rint(qf), -127.0, 127.0).astype(np.int8)  # [kt, nt, 32(j), 32(i)]
    q_ij = np.ascontiguousarray(q_ji.transpose(0, 1, 3, 2))  # [kt, nt, 32(i), 32(j)]

    faces = q_ij.reshape(kt, nt, 2, 16, 2, 16).transpose(0, 1, 2, 4, 3, 5).reshape(kt, nt, 4, 16, 16)
    all_zero = (faces == 0).all(axis=-1)  # [kt, nt, 4, 16]
    exp = np.where(all_zero, np.uint8(0), np.uint8(133)).astype(np.uint8)
    mag = np.abs(faces.astype(np.int16)).astype(np.uint8)
    sign = np.where(faces < 0, np.uint8(0x80), np.uint8(0)).astype(np.uint8)
    sm = (sign | mag).reshape(kt, nt, 1024)

    code_tiles = np.concatenate([exp.reshape(kt, nt, 64), sm], axis=-1)
    scale_strips = np.ascontiguousarray(d_bits).view(np.uint8).reshape(kt, nt, Q8_SCALE_STRIP_BYTES)
    return code_tiles, scale_strips


def stripe_bank_local_nmajor(tiles_kt_nt: np.ndarray, *, banks: int = 8) -> bytes:
    """Stripe [kt, nt, tile_bytes] uint8 tiles into 8-bank bank_local_nmajor with 4 KiB bank strides."""
    if tiles_kt_nt.ndim != 3 or tiles_kt_nt.dtype != np.uint8:
        raise ValueError(f"expected uint8 [kt, nt, tile_bytes], got {tiles_kt_nt.dtype} {tiles_kt_nt.shape}")
    kt, nt, tile_bytes = tiles_kt_nt.shape
    nt_per_bank = (nt + banks - 1) // banks
    bank_data_bytes = kt * nt_per_bank * tile_bytes
    bank_stride_bytes = align_up(bank_data_bytes, ALIGNMENT)

    out = bytearray(banks * bank_stride_bytes)
    for b in range(banks):
        valid_n, out_base = bank_n_range(nt, banks, b)
        if valid_n > 0:
            # Slice [kt, valid_n, tile_bytes] -> N-major [valid_n, kt, tile_bytes]
            bank_chunk = np.ascontiguousarray(tiles_kt_nt[:, out_base : out_base + valid_n, :].transpose(1, 0, 2))
            start = b * bank_stride_bytes
            raw = bank_chunk.tobytes()
            out[start : start + len(raw)] = raw
    return bytes(out)


def _stripe_q8_code_scale_bank_local(code_tiles: np.ndarray, scale_strips: np.ndarray, *, banks: int = 8) -> bytes:
    kt, nt, tile_bytes = code_tiles.shape
    nt_per_bank = (nt + banks - 1) // banks
    code_bytes = kt * nt_per_bank * tile_bytes
    scale_offset = align_up(code_bytes, ALIGNMENT)
    scale_bytes = kt * nt_per_bank * Q8_SCALE_STRIP_BYTES
    bank_stride = scale_offset + align_up(scale_bytes, ALIGNMENT)

    out = bytearray(banks * bank_stride)
    for b in range(banks):
        valid_n, out_base = bank_n_range(nt, banks, b)
        if valid_n > 0:
            c_slice = code_tiles[:, out_base : out_base + valid_n, :].transpose(1, 0, 2)
            s_slice = scale_strips[:, out_base : out_base + valid_n, :].transpose(1, 0, 2)
            c_chunk = np.ascontiguousarray(c_slice).tobytes()
            s_chunk = np.ascontiguousarray(s_slice).tobytes()
            base = b * bank_stride
            out[base : base + len(c_chunk)] = c_chunk
            out[base + scale_offset : base + scale_offset + len(s_chunk)] = s_chunk
    return bytes(out)


def pack_q8_code_scale_bank_local(w_bf16_u16: np.ndarray, *, banks: int = 8, name: str = "") -> bytes:
    """Encode [K, N] BF16 matrix into per-bank TTIOM_Q8_CODE_SCALE payload (code tiles + 4 KiB-aligned scales)."""
    code_tiles, scale_strips = encode_q8_code_tiles(w_bf16_u16, name=name)
    return _stripe_q8_code_scale_bank_local(code_tiles, scale_strips, banks=banks)


def stripe_fused_gr_down(tiles_kt_nt: np.ndarray, *, banks: int = 8) -> bytes:
    """Stripe [kt, nt, tile_bytes] uint8 tiles into K-sharded [b][n][kt_per_bank] with 4 KiB bank strides."""
    if tiles_kt_nt.ndim != 3 or tiles_kt_nt.dtype != np.uint8:
        raise ValueError(f"expected uint8 [kt, nt, tile_bytes], got {tiles_kt_nt.dtype} {tiles_kt_nt.shape}")
    kt, nt, tile_bytes = tiles_kt_nt.shape
    if banks <= 0 or kt % banks != 0:
        raise ValueError(f"stripe_fused_gr_down requires kt ({kt}) divisible by banks ({banks})")
    kt_per_bank = kt // banks
    bank_data_bytes = nt * kt_per_bank * tile_bytes
    bank_stride_bytes = align_up(bank_data_bytes, ALIGNMENT)

    out = bytearray(banks * bank_stride_bytes)
    for b in range(banks):
        k0 = b * kt_per_bank
        bank_chunk = np.ascontiguousarray(tiles_kt_nt[k0 : k0 + kt_per_bank, :, :].transpose(1, 0, 2))
        start = b * bank_stride_bytes
        raw = bank_chunk.tobytes()
        out[start : start + len(raw)] = raw
    return bytes(out)


def _stripe_q8_code_scale_fused_gr_down(code_tiles: np.ndarray, scale_strips: np.ndarray, *, banks: int = 8) -> bytes:
    kt, nt, tile_bytes = code_tiles.shape
    if banks <= 0 or kt % banks != 0:
        raise ValueError(f"fused_gr_down requires kt ({kt}) divisible by banks ({banks})")
    kt_per_bank = kt // banks
    code_bytes = nt * kt_per_bank * tile_bytes
    scale_offset = align_up(code_bytes, ALIGNMENT)
    scale_bytes = nt * kt_per_bank * Q8_SCALE_STRIP_BYTES
    bank_stride = scale_offset + align_up(scale_bytes, ALIGNMENT)

    out = bytearray(banks * bank_stride)
    for b in range(banks):
        k0 = b * kt_per_bank
        c_slice = code_tiles[k0 : k0 + kt_per_bank, :, :].transpose(1, 0, 2)
        s_slice = scale_strips[k0 : k0 + kt_per_bank, :, :].transpose(1, 0, 2)
        c_chunk = np.ascontiguousarray(c_slice).tobytes()
        s_chunk = np.ascontiguousarray(s_slice).tobytes()
        base = b * bank_stride
        out[base : base + len(c_chunk)] = c_chunk
        out[base + scale_offset : base + scale_offset + len(s_chunk)] = s_chunk
    return bytes(out)


def pack_q8_code_scale_fused_gr_down(w_bf16_u16: np.ndarray, *, banks: int = 8, name: str = "") -> bytes:
    """Encode [K, N] BF16 matrix into per-bank TTIOM_Q8_CODE_SCALE fused_gr_down payload."""
    code_tiles, scale_strips = encode_q8_code_tiles(w_bf16_u16, name=name)
    return _stripe_q8_code_scale_fused_gr_down(code_tiles, scale_strips, banks=banks)


def _encode_q8_0_blocks_tiles(
    blocks_nk_u8: np.ndarray,
    k_pad: int,
    n_pad: int,
    *,
    name: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Losslessly convert raw GGML Q8_0 blocks [N, K/32, 34] uint8 into (code_tiles, scale_strips)."""
    arr = np.ascontiguousarray(blocks_nk_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 34:
        raise ValueError(f"{name}: expected Q8_0 blocks shape [N, K/32, 34], got {arr.shape}")
    if k_pad <= 0 or n_pad <= 0 or k_pad % 32 != 0 or n_pad % 32 != 0:
        raise ValueError(f"{name}: k_pad and n_pad must be positive multiples of 32, got ({k_pad}, {n_pad})")
    n, kb, _ = arr.shape
    kt, nt = k_pad // 32, n_pad // 32
    if n > n_pad or kb > kt:
        raise ValueError(f"{name}: blocks shape ({n}, {kb}) exceeds padded ({n_pad}, {kt})")

    if n != n_pad or kb != kt:
        padded = np.zeros((n_pad, kt, 34), dtype=np.uint8)
        padded[:n, :kb, :] = arr
    else:
        padded = arr

    scales_u16 = np.ascontiguousarray(padded[:, :, :2]).view("<u2").reshape(n_pad, kt)
    if ((scales_u16 & 0x7C00) == 0x7C00).any():
        raise ValueError(f"{name}: contains non-finite Q8_0 binary16 scale")

    scale_strips = np.ascontiguousarray(padded[:, :, :2].reshape(nt, 32, kt, 2).transpose(2, 0, 1, 3)).reshape(
        kt, nt, Q8_SCALE_STRIP_BYTES
    )
    q_ij = np.ascontiguousarray(padded[:, :, 2:].view(np.int8).reshape(nt, 32, kt, 32).transpose(2, 0, 3, 1))
    faces = q_ij.reshape(kt, nt, 2, 16, 2, 16).transpose(0, 1, 2, 4, 3, 5).reshape(kt, nt, 4, 16, 16)

    all_zero = (faces == 0).all(axis=-1)
    has_min = (faces == -128).any(axis=-1)
    has_odd = ((faces.astype(np.int16) & 1) != 0).any(axis=-1)
    if (has_min & has_odd).any():
        raise ValueError(f"{name}: non-representable Q8_0 face-row group (-128 alongside odd code)")

    exp = np.where(all_zero, np.uint8(0), np.where(has_min, np.uint8(134), np.uint8(133))).astype(np.uint8)
    mag = np.abs(faces.astype(np.int16))
    mag = np.where(has_min[..., None], mag >> 1, mag).astype(np.uint8)
    sign = np.where(faces < 0, np.uint8(0x80), np.uint8(0)).astype(np.uint8)
    sm = (sign | (mag & np.uint8(0x7F))).reshape(kt, nt, 1024)
    code_tiles = np.concatenate([exp.reshape(kt, nt, 64), sm], axis=-1)
    return code_tiles, scale_strips


def pack_q8_0_blocks_bank_local(
    blocks_nk_u8: np.ndarray,
    k_pad: int,
    n_pad: int,
    *,
    banks: int = 8,
    name: str = "",
) -> bytes:
    """Losslessly pack raw GGML Q8_0 blocks [N, K/32, 34] uint8 into TTIOM_Q8_CODE_SCALE bank_local_nmajor.

    Matches src/ops/q8_code_matmul/pack.cpp pack_q8_0_bank_local with zero dequantize/requantize rounding.
    """
    code_tiles, scale_strips = _encode_q8_0_blocks_tiles(blocks_nk_u8, k_pad, n_pad, name=name)
    return _stripe_q8_code_scale_bank_local(code_tiles, scale_strips, banks=banks)


def pack_q8_0_blocks_fused_gr_down(
    blocks_nk_u8: np.ndarray,
    k_pad: int,
    n_pad: int,
    *,
    banks: int = 8,
    name: str = "",
) -> bytes:
    """Losslessly pack raw GGML Q8_0 blocks [N, K/32, 34] uint8 into TTIOM_Q8_CODE_SCALE fused_gr_down."""
    code_tiles, scale_strips = _encode_q8_0_blocks_tiles(blocks_nk_u8, k_pad, n_pad, name=name)
    return _stripe_q8_code_scale_fused_gr_down(code_tiles, scale_strips, banks=banks)


def repack_mxfp4_blocks_to_coded(
    raw_bytes: bytes | bytearray | memoryview | np.ndarray,
    n: int,
    k: int,
    *,
    name: str = "",
) -> bytes:
    """Losslessly repack raw GGML MXFP4 [N, K/32, 17] bytes into 1,088 B Coded Form pages.

    Matches src/cache/mxfp4_coded.cpp mxfp4_strips_to_coded_scalar byte-for-byte.
    """
    if n <= 0 or k <= 0 or n % 32 != 0 or k % 64 != 0:
        raise ValueError(f"{name}: repack_mxfp4_blocks_to_coded requires N%32==0 and K%64==0, got {(n, k)}")
    rt, ct = n // 32, k // 32
    expected = n * ct * 17
    if isinstance(raw_bytes, np.ndarray):
        u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(-1)
    else:
        u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
    if u8.size != expected:
        raise ValueError(f"{name}: expected {expected} MXFP4 bytes for {(n, k)}, got {u8.size}")

    blocks = u8.reshape(n, ct, 17)
    scales = blocks[:, :, 0]
    if (scales < rtn.S_MIN).any() or (scales > rtn.S_MAX).any():
        raise ValueError(f"{name}: MXFP4 E8M0 scale outside [{rtn.S_MIN}, {rtn.S_MAX}]")

    qs = blocks[:, :, 1:]  # [N, ct, 16]: low nibbles = elems 0..15, high nibbles = elems 16..31
    x0 = qs[:, :, 0::2]
    x1 = qs[:, :, 1::2]
    left = _MXFP4_CODED_REMAP[x0 & 0x0F] | (_MXFP4_CODED_REMAP[x1 & 0x0F] << np.uint8(4))
    right = _MXFP4_CODED_REMAP[x0 >> 4] | (_MXFP4_CODED_REMAP[x1 >> 4] << np.uint8(4))
    # [N, ct, 2(f_col), 8] -> [rt, 2(f_row), 16(fr), ct, 2(f_col), 8] -> [rt, ct, 4(face), 16(fr), 8]
    tile_codes = (
        np.stack([left, right], axis=2)
        .reshape(rt, 2, 16, ct, 2, 8)
        .transpose(0, 3, 1, 4, 2, 5)
        .reshape(rt, ct // 2, 2, 512)
    )
    tile_exps = (scales.astype(np.uint16) + 1).astype(np.uint8).reshape(rt, 32, ct).transpose(0, 2, 1)
    tile_exps = tile_exps.reshape(rt, ct // 2, 2, 32)

    pages = np.empty((rt, ct // 2, 1088), dtype=np.uint8)
    pages[:, :, 0:512] = tile_codes[:, :, 0, :]
    pages[:, :, 512:544] = tile_exps[:, :, 0, :]
    pages[:, :, 544:576] = tile_exps[:, :, 1, :]
    pages[:, :, 576:1088] = tile_codes[:, :, 1, :]
    return pages.tobytes()


@torch.no_grad()
def encode_mxfp4_coded_matrix(w_nk: torch.Tensor, name: str = "") -> bytes:
    """Encode [N, K] (N%32==0, K%64==0) into Coded Form 1,088 B pages matching src/cache/mxfp4_coded.cpp."""
    if w_nk.dim() != 2:
        raise ValueError(f"{name}: encode_mxfp4_coded_matrix requires 2-D [N, K], got {list(w_nk.shape)}")
    n, k = w_nk.shape
    if n <= 0 or k <= 0 or n % 32 != 0 or k % 64 != 0:
        raise ValueError(f"{name}: encode_mxfp4_coded_matrix requires N%32==0 and K%64==0, got {(n, k)}")
    codes_t, scales_t = rtn.mxfp4(w_nk.float())
    codes = codes_t.cpu().numpy()  # [N, K/2], byte j has elem[2j] low, elem[2j+1] high
    scales = scales_t.cpu().numpy()  # [N, K/32] in [3, 252]

    rt, ct = n // 32, k // 32
    lo = _MXFP4_CODED_REMAP[codes & 0x0F]
    hi = _MXFP4_CODED_REMAP[(codes >> 4) & 0x0F]
    remapped = (lo | (hi << 4)).astype(np.uint8)  # [N, K/2]

    # Reshape into [rt, 2(f_row), 16(fr), ct, 2(f_col), 8(bytes)] -> [rt, ct, 4(face), 16(fr), 8(b)]
    tile_codes = remapped.reshape(rt, 2, 16, ct, 2, 8).transpose(0, 3, 1, 4, 2, 5).reshape(rt, ct // 2, 2, 512)
    tile_exps = (scales.astype(np.uint16) + 1).astype(np.uint8).reshape(rt, 32, ct).transpose(0, 2, 1)
    tile_exps = tile_exps.reshape(rt, ct // 2, 2, 32)

    pages = np.empty((rt, ct // 2, 1088), dtype=np.uint8)
    pages[:, :, 0:512] = tile_codes[:, :, 0, :]
    pages[:, :, 512:544] = tile_exps[:, :, 0, :]
    pages[:, :, 544:576] = tile_exps[:, :, 1, :]
    pages[:, :, 576:1088] = tile_codes[:, :, 1, :]
    return pages.tobytes()


@torch.no_grad()
def encode_bfp8_slot_matrix(w_nk: torch.Tensor, name: str = "") -> bytes:
    """Encode [N, K] (N%32==0, K%32==0) into [Rt, Ct, 1088] uint8 Bfp8_b slot pages."""
    return encode_bfp8_tiles(w_nk, name=name).tobytes()


@torch.no_grad()
def pack_routed_expert_matrix(
    w_nk: torch.Tensor,
    *,
    expert_type: CardType,
    gptq_enabled: bool,
    hessian: torch.Tensor | None = None,
    name: str = "",
) -> bytes:
    """Pack one routed expert matrix [N, K] into slot_pages bytes for `expert_type`."""
    if expert_type == CardType.TTIOM_BFP4_B:
        if gptq_enabled and hessian is None:
            raise ValueError(f"{name}: gptq_enabled=True requires a non-None Hessian")
        h = hessian if gptq_enabled else None
        return bfp4_gptq.quantize_expert_bfp4_gptq(w_nk, h, damp_frac=1.0, exp_search=True, n_major=True).tiles
    if expert_type == CardType.TTIOM_MXFP4_CODED:
        return encode_mxfp4_coded_matrix(w_nk, name=name)
    if expert_type == CardType.TTIOM_BFP8_B:
        return encode_bfp8_slot_matrix(w_nk, name=name)
    raise ValueError(f"{name}: unsupported routed expert CardType {expert_type.name}")
