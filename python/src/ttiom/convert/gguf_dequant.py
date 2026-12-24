# SPDX-License-Identifier: Apache-2.0
"""GGML dequantizers for all 24 supported portable GGUF tensor types.

Matches src/loader/gguf_dequant.cpp and docs/formats.md § Supported GGML types.
"""

from __future__ import annotations

import numpy as np
from gguf import GGMLQuantizationType
from gguf import dequantize as _gguf_dequantize

F8_E4M3_TYPE_ID = 43

# (block_elems, block_bytes, name) for every type in docs/formats.md § Supported GGML types.
TYPE_TRAITS: dict[int, tuple[int, int, str]] = {
    0: (1, 4, "F32"),
    1: (1, 2, "F16"),
    30: (1, 2, "BF16"),
    43: (1, 1, "F8_E4M3"),
    39: (32, 17, "MXFP4"),
    2: (32, 18, "Q4_0"),
    3: (32, 20, "Q4_1"),
    6: (32, 22, "Q5_0"),
    7: (32, 24, "Q5_1"),
    8: (32, 34, "Q8_0"),
    10: (256, 84, "Q2_K"),
    11: (256, 110, "Q3_K"),
    12: (256, 144, "Q4_K"),
    13: (256, 176, "Q5_K"),
    14: (256, 210, "Q6_K"),
    16: (256, 66, "IQ2_XXS"),
    17: (256, 74, "IQ2_XS"),
    18: (256, 98, "IQ3_XXS"),
    19: (256, 50, "IQ1_S"),
    20: (32, 18, "IQ4_NL"),
    21: (256, 110, "IQ3_S"),
    22: (256, 82, "IQ2_S"),
    23: (256, 136, "IQ4_XS"),
    29: (256, 56, "IQ1_M"),
}


def _build_f8_e4m3_lut() -> np.ndarray:
    """Build exact 256-entry OCP FP8 E4M3FN -> float32 LUT matching src/loader/gguf_dequant.cpp."""
    lut = np.empty(256, dtype="<f4")
    for x in range(256):
        ax = x & 0x7F
        if ax == 0x7F:
            lut[x] = np.float32(np.nan)
            continue
        exp = (ax >> 3) & 0xF
        man = ax & 0x7
        if exp == 0:
            val = np.float32(man) * np.float32(1.0 / 512.0)
        else:
            bits = np.uint32(((exp + 120) << 23) | (man << 20))
            val = np.asarray(bits, dtype="<u4").view("<f4")
        u32 = np.asarray(val, dtype="<f4").view("<u4") | np.uint32((x & 0x80) << 24)
        lut[x] = np.asarray(u32, dtype="<u4").view("<f4")
    lut.setflags(write=False)
    return lut


_F8_E4M3_LUT = _build_f8_e4m3_lut()


def is_supported_type(type_id: int) -> bool:
    return type_id in TYPE_TRAITS


def block_traits(type_id: int) -> tuple[int, int]:
    """Return (block_elems, block_bytes) for a supported GGML type ID."""
    entry = TYPE_TRAITS.get(type_id)
    if entry is None:
        raise ValueError(f"unsupported GGML dequantization type ID {type_id}")
    return entry[0], entry[1]


def dequantize_row_f32(
    type_id: int,
    raw: bytes | bytearray | memoryview | np.ndarray,
    n_elems: int,
) -> np.ndarray:
    """Dequantize `n_elems` elements of GGML `type_id` from `raw` into a 1-D float32 array."""
    entry = TYPE_TRAITS.get(type_id)
    if entry is None:
        raise ValueError(f"unsupported GGML dequantization type ID {type_id}")
    block_elems, block_bytes, name = entry
    if n_elems < 0 or n_elems % block_elems != 0:
        raise ValueError(f"n_elems={n_elems} is not a non-negative multiple of {name} block size {block_elems}")
    if n_elems == 0:
        return np.empty(0, dtype="<f4")

    nb = n_elems // block_elems
    need_bytes = nb * block_bytes
    if isinstance(raw, np.ndarray):
        u8 = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
    else:
        u8 = np.frombuffer(raw, dtype=np.uint8)
    if u8.size < need_bytes:
        raise ValueError(f"src has {u8.size} bytes, need {need_bytes} for {n_elems} {name} elements")
    u8 = u8[:need_bytes]

    if type_id == 0:  # F32
        return np.ascontiguousarray(u8.view("<f4")).copy()
    if type_id == 1:  # F16
        return u8.view("<f2").astype("<f4")
    if type_id == 30:  # BF16
        return (u8.view("<u2").astype("<u4") << np.uint32(16)).view("<f4")
    if type_id == F8_E4M3_TYPE_ID:  # F8_E4M3
        return _F8_E4M3_LUT[u8].copy()

    out = _gguf_dequantize(u8, GGMLQuantizationType(type_id))
    return np.ascontiguousarray(out, dtype="<f4").reshape(n_elems)


def dequantize_2d_f32(
    type_id: int,
    raw: bytes | bytearray | memoryview | np.ndarray,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Dequantize a row-major [rows, cols] GGML tensor (block_elems divides cols) to float32."""
    block_elems, _ = block_traits(type_id)
    if rows < 0 or cols < 0 or cols % block_elems != 0:
        raise ValueError(f"shape ({rows}, {cols}) incompatible with type {type_id} block size {block_elems}")
    return dequantize_row_f32(type_id, raw, rows * cols).reshape(rows, cols)
