# SPDX-License-Identifier: Apache-2.0
"""Tests for portable GGUF -> Card File converter (CARD-WRITER-GGUF)."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import struct
from pathlib import Path

import gguf
import numpy as np
import pytest

from ttiom.convert import (
    card,
    card_gguf,
    card_gguf_source,
    card_pack,
    card_plan,
    card_profile,
    cli,
    gguf_dequant,
    journal,
    testing,
    verify,
)

QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType

_FP16_ONE = 0x3C00
_FP16_HALF = 0x3800
_FP16_QUARTER = 0x3400
_FP16_TWO = 0x4000
_FP16_NEG_ONE = 0xBC00

_KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _fp16_to_f32(bits: int) -> float:
    return float(np.frombuffer(struct.pack("<H", bits), dtype="<f2")[0].astype("<f4"))


def _ref_k_quant_elem(type_id: int, blk: bytes, e: int) -> float:
    """Independent scalar reference oracle for K-quants, IQ4_NL, and IQ4_XS (ported from test_gguf_dequant.cpp)."""
    if type_id == 10:  # Q2_K
        d = _fp16_to_f32(struct.unpack_from("<H", blk, 80)[0])
        dmin = _fp16_to_f32(struct.unpack_from("<H", blk, 82)[0])
        half, in_half = divmod(e, 128)
        group, rem = divmod(in_half, 32)
        sub, l_idx = divmod(rem, 16)
        sc = blk[half * 8 + group * 2 + sub]
        qb = blk[16 + half * 32 + sub * 16 + l_idx]
        q = (qb >> (2 * group)) & 3
        return float(np.float32(d * (sc & 0xF)) * np.float32(q) - np.float32(dmin * (sc >> 4)))
    if type_id == 11:  # Q3_K
        d = _fp16_to_f32(struct.unpack_from("<H", blk, 108)[0])
        half, in_half = divmod(e, 128)
        group, rem = divmod(in_half, 32)
        sub, l_idx = divmod(rem, 16)
        is_idx = half * 8 + group * 2 + sub
        lo4 = (blk[96 + is_idx] & 0xF) if is_idx < 8 else ((blk[96 + is_idx - 8] >> 4) & 0xF)
        hi2 = (blk[96 + 8 + (is_idx % 4)] >> (2 * (is_idx // 4))) & 3
        s6 = (lo4 | (hi2 << 4)) - 32
        hm_idx = sub * 16 + l_idx
        hm_bit = half * 4 + group
        q2 = (blk[32 + half * 32 + hm_idx] >> (2 * group)) & 3
        hbit = (blk[hm_idx] >> hm_bit) & 1
        return float(np.float32(d * s6) * np.float32(q2 - (0 if hbit else 4)))
    if type_id in (12, 13):  # Q4_K, Q5_K
        d = _fp16_to_f32(struct.unpack_from("<H", blk, 0)[0])
        dmin = _fp16_to_f32(struct.unpack_from("<H", blk, 2)[0])
        chunk64, in64 = divmod(e, 64)
        hi, l_idx = divmod(in64, 32)
        is_idx = chunk64 * 2 + hi
        if is_idx < 4:
            sc = blk[4 + is_idx] & 63
            m = blk[4 + is_idx + 4] & 63
        else:
            sc = (blk[4 + is_idx + 4] & 0xF) | ((blk[4 + is_idx - 4] >> 6) << 4)
            m = (blk[4 + is_idx + 4] >> 4) | ((blk[4 + is_idx] >> 6) << 4)
        qs_off = 16 if type_id == 12 else 48
        qb = blk[qs_off + chunk64 * 32 + l_idx]
        q = (qb >> 4) if hi else (qb & 0xF)
        if type_id == 13 and ((blk[16 + l_idx] >> is_idx) & 1):
            q += 16
        return float(np.float32(d * sc) * np.float32(q) - np.float32(dmin * m))
    if type_id == 14:  # Q6_K
        d = _fp16_to_f32(struct.unpack_from("<H", blk, 208)[0])
        half, in_half = divmod(e, 128)
        quad, l_idx = divmod(in_half, 32)
        sc_idx = half * 8 + quad * 2 + (l_idx // 16)
        qlb = blk[half * 64 + (quad % 2) * 32 + l_idx]
        lo4 = (qlb & 0xF) if quad < 2 else (qlb >> 4)
        hi2 = (blk[128 + half * 32 + l_idx] >> (2 * quad)) & 3
        q = (lo4 | (hi2 << 4)) - 32
        sc_val = struct.unpack_from("<b", blk, 192 + sc_idx)[0]
        return float(np.float32(d) * np.float32(sc_val) * np.float32(q))
    if type_id == 20:  # IQ4_NL
        d = _fp16_to_f32(struct.unpack_from("<H", blk, 0)[0])
        qb = blk[2 + (e % 16)]
        nib = (qb >> 4) if e >= 16 else (qb & 0xF)
        return float(np.float32(d) * np.float32(_KVALUES_IQ4NL[nib]))
    if type_id == 23:  # IQ4_XS
        d = _fp16_to_f32(struct.unpack_from("<H", blk, 0)[0])
        scales_h = struct.unpack_from("<H", blk, 2)[0]
        ib, in32 = divmod(e, 32)
        j = in32 % 16
        ls = ((blk[4 + ib // 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4)
        qb = blk[8 + ib * 16 + j]
        nib = (qb >> 4) if in32 >= 16 else (qb & 0xF)
        return float(np.float32(d * (ls - 32)) * np.float32(_KVALUES_IQ4NL[nib]))
    raise AssertionError(f"unsupported type_id {type_id}")


def _pattern_bytes(n: int, seed: int) -> bytearray:
    rng = np.random.default_rng(seed)
    arr = (rng.integers(0, 256, size=n, dtype=np.uint8) | np.uint8(0x01)).astype(np.uint8)
    return bytearray(arr.tobytes())


def test_dequant_invalid_arguments():
    raw = bytes(1024)
    for bad in (24, 26, 27, 99, 0x8000):
        with pytest.raises(ValueError):
            gguf_dequant.dequantize_row_f32(bad, raw, 32)
    with pytest.raises(ValueError):
        gguf_dequant.dequantize_row_f32(39, raw, 31)  # MXFP4 not multiple of 32
    with pytest.raises(ValueError):
        gguf_dequant.dequantize_row_f32(12, raw, 128)  # Q4_K not multiple of 256
    with pytest.raises(ValueError):
        gguf_dequant.dequantize_row_f32(39, raw[:16], 32)  # src too short
    assert gguf_dequant.dequantize_row_f32(39, b"", 0).shape == (0,)


def test_dequant_unquantized_and_f8_e4m3_exhaustive():
    # F32
    f32_in = np.array([0.0, -0.0, 1.5, -42.25, 1e-20], dtype="<f4")
    f32_out = gguf_dequant.dequantize_row_f32(0, f32_in.tobytes(), 5)
    assert np.array_equal(f32_out.view("<u4"), f32_in.view("<u4"))

    # F16
    f16_u16 = np.array([0x0000, 0x8000, 0x3C00, 0xBC00, 0x3E00, 0x0001, 0x7BFF], dtype="<u2")
    f16_exp = np.array([0.0, -0.0, 1.0, -1.0, 1.5, 5.960464477539063e-8, 65504.0], dtype="<f4")
    f16_out = gguf_dequant.dequantize_row_f32(1, f16_u16.tobytes(), 7)
    assert np.array_equal(f16_out.view("<u4"), f16_exp.view("<u4"))

    # BF16
    bf16_u16 = np.array([0x0000, 0x8000, 0x3F80, 0xBF80, 0x4049, 0x0001], dtype="<u2")
    bf16_exp = (bf16_u16.astype("<u4") << np.uint32(16)).view("<f4")
    bf16_out = gguf_dequant.dequantize_row_f32(30, bf16_u16.tobytes(), 6)
    assert np.array_equal(bf16_out.view("<u4"), bf16_exp.view("<u4"))

    # F8_E4M3: exhaustive check of all 256 byte values matching src/loader/gguf_dequant.cpp
    raw = bytes(range(256))
    out = gguf_dequant.dequantize_row_f32(43, raw, 256)
    for x in range(256):
        ax = x & 0x7F
        if ax == 0x7F:
            assert math.isnan(float(out[x]))
            continue
        exp = (ax >> 3) & 0xF
        man = ax & 0x7
        mag = (man * math.ldexp(1.0, -9)) if exp == 0 else ((1.0 + man / 8.0) * math.ldexp(1.0, exp - 7))
        expected = np.float32(-mag if (x & 0x80) else mag)
        got_bits = int(np.asarray(out[x], dtype="<f4").view("<u4"))
        exp_bits = int(np.asarray(expected, dtype="<f4").view("<u4"))
        assert got_bits == exp_bits, f"F8_E4M3 mismatch at 0x{x:02x}"
    assert out[0x38] == 1.0
    assert out[0x7E] == 448.0
    assert out[0xFE] == -448.0


def test_dequant_mxfp4_and_legacy_quants():
    # MXFP4: 2 blocks (e=127 normal + e=0 subnormal)
    buf = bytearray(2 * 17)
    buf[0] = 127
    for j in range(16):
        buf[1 + j] = j | ((15 - j) << 4)
    buf[17] = 0
    for j in range(16):
        buf[18 + j] = 0x22
    out = gguf_dequant.dequantize_row_f32(39, bytes(buf), 64)
    for j in range(16):
        assert out[j] == _E2M1[j]
        assert out[16 + j] == _E2M1[15 - j]
    assert np.all(out[32:] == np.float32(math.ldexp(1.0, -127)))

    # Q4_0
    buf = bytearray(18)
    struct.pack_into("<H", buf, 0, _FP16_HALF)
    for j in range(16):
        buf[2 + j] = j | ((15 - j) << 4)
    out = gguf_dequant.dequantize_row_f32(2, bytes(buf), 32)
    for j in range(16):
        assert out[j] == (j - 8) * 0.5
        assert out[16 + j] == (7 - j) * 0.5

    # Q4_1
    buf = bytearray(20)
    struct.pack_into("<HH", buf, 0, _FP16_QUARTER, _FP16_NEG_ONE)
    for j in range(16):
        buf[4 + j] = j | ((15 - j) << 4)
    out = gguf_dequant.dequantize_row_f32(3, bytes(buf), 32)
    for j in range(16):
        assert out[j] == j * 0.25 - 1.0
        assert out[16 + j] == (15 - j) * 0.25 - 1.0

    # Q5_0
    buf = bytearray(22)
    qh = 0xAAAA5555
    struct.pack_into("<HI", buf, 0, _FP16_ONE, qh)
    for j in range(16):
        buf[6 + j] = (j & 0xF) | (((j + 3) & 0xF) << 4)
    out = gguf_dequant.dequantize_row_f32(6, bytes(buf), 32)
    for j in range(16):
        h0 = 16 if ((qh >> j) & 1) else 0
        h1 = 16 if ((qh >> (j + 16)) & 1) else 0
        assert out[j] == (j | h0) - 16
        assert out[16 + j] == (((j + 3) & 0xF) | h1) - 16

    # Q5_1
    buf = bytearray(24)
    qh = 0xF0F00F0F
    struct.pack_into("<HHI", buf, 0, _FP16_HALF, _FP16_TWO, qh)
    for j in range(16):
        buf[8 + j] = j | ((15 - j) << 4)
    out = gguf_dequant.dequantize_row_f32(7, bytes(buf), 32)
    for j in range(16):
        h0 = 16 if ((qh >> j) & 1) else 0
        h1 = 16 if ((qh >> (j + 16)) & 1) else 0
        assert out[j] == (j | h0) * 0.5 + 2.0
        assert out[16 + j] == ((15 - j) | h1) * 0.5 + 2.0

    # Q8_0
    buf = bytearray(34)
    struct.pack_into("<H", buf, 0, _FP16_QUARTER)
    for j in range(32):
        struct.pack_into("<b", buf, 2 + j, j - 16)
    out = gguf_dequant.dequantize_row_f32(8, bytes(buf), 32)
    for j in range(32):
        assert out[j] == (j - 16) * 0.25


@pytest.mark.parametrize(
    ("type_id", "block_elems", "block_bytes", "d_off", "dmin_off"),
    [
        (10, 256, 84, 80, 82),  # Q2_K
        (11, 256, 110, 108, None),  # Q3_K
        (12, 256, 144, 0, 2),  # Q4_K
        (13, 256, 176, 0, 2),  # Q5_K
        (14, 256, 210, 208, None),  # Q6_K
        (20, 32, 18, 0, None),  # IQ4_NL
        (23, 256, 136, 0, None),  # IQ4_XS
    ],
)
def test_dequant_k_and_iq4_multi_block_oracle(type_id, block_elems, block_bytes, d_off, dmin_off):
    """Multi-block (nb=2) full-row verification against independent scalar oracle."""
    nb = 2
    buf = _pattern_bytes(nb * block_bytes, seed=100 + type_id)
    for b, (d_bits, dmin_bits) in enumerate(((_FP16_HALF, _FP16_QUARTER), (_FP16_QUARTER, _FP16_HALF))):
        off = b * block_bytes
        struct.pack_into("<H", buf, off + d_off, d_bits)
        if dmin_off is not None:
            struct.pack_into("<H", buf, off + dmin_off, dmin_bits)

    out = gguf_dequant.dequantize_row_f32(type_id, bytes(buf), nb * block_elems)
    assert out.shape == (nb * block_elems,)
    assert out.dtype == np.float32
    for b in range(nb):
        blk = bytes(buf[b * block_bytes : (b + 1) * block_bytes])
        for e in range(block_elems):
            expected = _ref_k_quant_elem(type_id, blk, e)
            assert out[b * block_elems + e] == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_dequant_i_quants_known_vectors():
    """Exact hand-worked vectors for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M."""
    # IQ2_XXS (16)
    buf = bytearray(66)
    struct.pack_into("<HII", buf, 0, _FP16_ONE, 0x00000001, (3 << 28) | 1)
    out = gguf_dequant.dequantize_row_f32(16, bytes(buf), 256)
    assert out[0] == pytest.approx(-0.875 * 43.0)
    assert out[1] == pytest.approx(0.875 * 8.0)
    assert out[7] == pytest.approx(-0.875 * 8.0)

    # IQ2_XS (17)
    buf = bytearray(74)
    struct.pack_into("<HH", buf, 0, _FP16_ONE, 1 | (1 << 9))
    buf[66] = 0x21
    out = gguf_dequant.dequantize_row_f32(17, bytes(buf), 256)
    assert out[0] == pytest.approx(-0.375 * 43.0)
    assert out[1] == pytest.approx(0.375 * 8.0)
    assert out[7] == pytest.approx(-0.375 * 8.0)
    assert out[16] == pytest.approx(0.625 * 8.0)

    # IQ2_S (22)
    buf = bytearray(82)
    struct.pack_into("<H", buf, 0, _FP16_ONE)
    buf[2] = 1
    buf[34] = 0x01
    buf[74] = 0x01
    out = gguf_dequant.dequantize_row_f32(22, bytes(buf), 256)
    assert out[0] == pytest.approx(-0.375 * 43.0)
    assert out[1] == pytest.approx(0.375 * 8.0)

    # IQ3_XXS (18)
    buf = bytearray(98)
    struct.pack_into("<H", buf, 0, _FP16_ONE)
    buf[2] = 1
    struct.pack_into("<I", buf, 66, (1 << 28) | 1)
    out = gguf_dequant.dequantize_row_f32(18, bytes(buf), 256)
    assert out[0] == pytest.approx(-0.75 * 20.0)
    assert out[1] == pytest.approx(0.75 * 4.0)
    assert out[7] == pytest.approx(-0.75 * 4.0)

    # IQ3_S (21)
    buf = bytearray(110)
    struct.pack_into("<H", buf, 0, _FP16_HALF)
    buf[2] = 1
    buf[74] = 0x01
    buf[106] = 0x21
    out = gguf_dequant.dequantize_row_f32(21, bytes(buf), 256)
    assert out[0] == pytest.approx(-1.5 * 3.0)
    assert out[1] == pytest.approx(1.5 * 1.0)
    assert out[32] == pytest.approx(2.5 * 1.0)

    # IQ1_S (19)
    buf = bytearray(50)
    struct.pack_into("<H", buf, 0, _FP16_HALF)
    buf[2] = 1
    struct.pack_into("<H", buf, 34, (2 << 12) | 0x8000)
    out = gguf_dequant.dequantize_row_f32(19, bytes(buf), 256)
    assert out[0] == pytest.approx(2.5 * (1.0 - 0.125))
    assert out[1] == pytest.approx(2.5 * (-1.0 - 0.125))

    # IQ1_M (29)
    buf = bytearray(56)
    buf[0] = 1
    buf[32] = 0x08
    struct.pack_into("<HHHH", buf, 48, 1 | (2 << 3), 0x0000, 0xC000, 0x3000)
    out = gguf_dequant.dequantize_row_f32(29, bytes(buf), 256)
    assert out[0] == pytest.approx(3.0 * (1.0 - 0.125))
    assert out[1] == pytest.approx(3.0 * (-1.0 - 0.125))
    assert out[16] == pytest.approx(5.0 * (-1.0 + 0.125))


def test_dequant_f8_e4m3_card_gguf_and_verify(tmp_path):
    """F8_E4M3 (43) is recognized by card_gguf and finite-checked by verify."""
    assert card_gguf.type_name(43) == "F8_E4M3"
    assert card_gguf.standard_tensor_nbytes(43, (128, 64)) == 128 * 64

    p = tmp_path / "f8.bin"
    p.write_bytes(bytes([0x00, 0x38, 0x7E, 0xFE]))
    info = card_gguf.CardTensorInfo(name="ple", type_id=43, ne=(4,), rel_offset=0, data_offset=0)
    verify._check_card_tensor_values(p, info, 4, None)

    p_nan = tmp_path / "f8_nan.bin"
    p_nan.write_bytes(bytes([0x00, 0x7F, 0x38, 0x00]))
    with pytest.raises(verify.VerifyError, match="F8_E4M3"):
        verify._check_card_tensor_values(p_nan, info, 4, None)


def _scalar_mxfp4_to_coded(raw: bytes, n: int, k: int) -> bytes:
    """Independent scalar port of src/cache/mxfp4_coded.cpp mxfp4_strips_to_coded_scalar."""
    remap = (0, 1, 2, 3, 4, 6, 5, 7, 0, 9, 10, 11, 12, 14, 13, 15)
    blocks_per_row = k // 32
    row_bytes = blocks_per_row * 17
    pages_per_strip = k // 64
    strip_bytes = 32 * row_bytes
    strips = n // 32
    dst = bytearray(len(raw))
    for strip in range(strips):
        s_off = strip * strip_bytes
        d_off = strip * strip_bytes
        for p in range(pages_per_strip):
            page = d_off + p * 1088
            for half in range(2):
                tc = 2 * p + half
                codes = page + (576 if half else 0)
                exps = page + (544 if half else 512)
                col_src = s_off + tc * 17
                for i in range(32):
                    blk = col_src + i * row_bytes
                    s = raw[blk]
                    if s < 3 or s > 252:
                        raise ValueError(f"scale {s} out of [3, 252]")
                    dst[exps + i] = s + 1
                    face_base = (0 if i < 16 else 256) + 8 * (i & 15)
                    left = codes + face_base
                    right = codes + face_base + 128
                    for b in range(8):
                        x0 = raw[blk + 1 + 2 * b]
                        x1 = raw[blk + 1 + 2 * b + 1]
                        dst[left + b] = remap[x0 & 0x0F] | (remap[x1 & 0x0F] << 4)
                        dst[right + b] = remap[x0 >> 4] | (remap[x1 >> 4] << 4)
    return bytes(dst)


def _unpack_q8_code_scale_bank_local(
    payload: bytes, k_pad: int, n_pad: int, banks: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Independent scalar unpacker matching src/ops/q8_code_matmul/pack.cpp Q8CodeReader.

    Returns (codes_kn [k_pad, n_pad] int8, scales_u16 [n_pad, k_pad//32] uint16).
    """
    kt, nt = k_pad // 32, n_pad // 32
    nt_per_bank = (nt + banks - 1) // banks
    code_bytes = kt * nt_per_bank * 1088
    scale_off = card_gguf.align_up(code_bytes, card_gguf.ALIGNMENT)
    scale_bytes = kt * nt_per_bank * card_gguf.Q8_SCALE_STRIP_BYTES
    bank_stride = scale_off + card_gguf.align_up(scale_bytes, card_gguf.ALIGNMENT)
    assert len(payload) == banks * bank_stride

    codes_kn = np.zeros((k_pad, n_pad), dtype=np.int8)
    scales_u16 = np.zeros((n_pad, kt), dtype="<u2")
    for b in range(banks):
        valid_n, out_base = card_pack.bank_n_range(nt, banks, b)
        base = b * bank_stride
        for ln in range(valid_n):
            nt_i = out_base + ln
            for kt_i in range(kt):
                t_idx = ln * kt + kt_i
                tile = payload[base + t_idx * 1088 : base + (t_idx + 1) * 1088]
                strip = payload[base + scale_off + t_idx * 64 : base + scale_off + (t_idx + 1) * 64]
                for j in range(32):
                    scales_u16[nt_i * 32 + j, kt_i] = struct.unpack_from("<H", strip, j * 2)[0]
                for i in range(32):
                    for j in range(32):
                        f = 2 * (i // 16) + (j // 16)
                        fr, fc = i % 16, j % 16
                        exp = tile[16 * f + fr]
                        byte = tile[64 + 256 * f + 16 * fr + fc]
                        mag = byte & 0x7F
                        if exp == 0 or mag == 0:
                            val = 0
                        elif exp == 133:
                            val = mag
                        elif exp == 134:
                            val = mag * 2
                        else:
                            raise AssertionError(f"unexpected Q8 code exp {exp}")
                        codes_kn[kt_i * 32 + i, nt_i * 32 + j] = -val if (byte & 0x80) else val
    return codes_kn, scales_u16


def test_mxfp4_repack_matches_scalar_oracle():
    rng = np.random.default_rng(7)
    n, k = 64, 128
    blocks = np.empty((n, k // 32, 17), dtype=np.uint8)
    blocks[:, :, 0] = rng.integers(3, 253, size=(n, k // 32), dtype=np.uint8)
    blocks[:, :, 1:] = rng.integers(0, 256, size=(n, k // 32, 16), dtype=np.uint8)
    # Force -0 nibble (0x8) and swapped nibbles (5, 6, 13, 14) to appear
    blocks[0, 0, 1] = 0x85
    blocks[0, 0, 2] = 0xDE
    raw = blocks.tobytes()

    got = card_pack.repack_mxfp4_blocks_to_coded(raw, n, k, name="test_mxfp4")
    want = _scalar_mxfp4_to_coded(raw, n, k)
    assert got == want

    for bad_scale in (0, 2, 253, 255):
        bad = blocks.copy()
        bad[3, 1, 0] = bad_scale
        with pytest.raises(ValueError, match="scale"):
            card_pack.repack_mxfp4_blocks_to_coded(bad.tobytes(), n, k, name="bad")


def test_q8_0_lossless_bank_local_roundtrip_and_min_code():
    rng = np.random.default_rng(11)
    n, k = 40, 64  # non-tile-multiple N tests zero-padding to 64
    k_pad, n_pad = 64, 64
    kt = k // 32
    blocks = np.zeros((n, kt, 34), dtype=np.uint8)
    # Valid finite fp16 scales (positive & negative, subnormal & normal)
    scales_in = rng.uniform(-2.0, 2.0, size=(n, kt)).astype("<f2").view("<u2")
    blocks[:, :, :2] = scales_in.view(np.uint8).reshape(n, kt, 2)
    codes_in = rng.integers(-127, 128, size=(n, kt, 32), dtype=np.int8)
    # Row 0..15, kt=0, i=3: test -128 alongside all-even codes (exp=134)
    codes_in[0:16, 0, 3] = (rng.integers(-64, 64, size=16) * 2).astype(np.int8)
    codes_in[5, 0, 3] = np.int8(-128)
    # Row 16..31, kt=1, i=7: all-zero face-row group (exp=0)
    codes_in[16:32, 1, 7] = 0
    blocks[:, :, 2:] = codes_in.view(np.uint8)

    packed = card_pack.pack_q8_0_blocks_bank_local(blocks, k_pad, n_pad, banks=8, name="test_q8")
    got_codes_kn, got_scales_u16 = _unpack_q8_code_scale_bank_local(packed, k_pad, n_pad, banks=8)

    # Check exact bit equality on valid N rows, and zero on padded rows
    assert np.array_equal(got_scales_u16[:n, :], scales_in)
    assert np.all(got_scales_u16[n:, :] == 0)
    expected_kn = codes_in.reshape(n, k).T
    assert np.array_equal(got_codes_kn[:, :n], expected_kn)
    assert np.all(got_codes_kn[:, n:] == 0)

    # Non-representable group: -128 alongside an odd code must raise ValueError
    bad_blocks = blocks.copy()
    bad_codes = codes_in.copy()
    bad_codes[6, 0, 3] = np.int8(1)
    bad_blocks[:, :, 2:] = bad_codes.view(np.uint8)
    with pytest.raises(ValueError, match="-128"):
        card_pack.pack_q8_0_blocks_bank_local(bad_blocks, k_pad, n_pad, banks=8, name="bad_q8")


def test_vhead_unreorder_matches_scalar_formula():
    nk, nv, hd = 2, 6, 4
    r = nv // nk
    # Axis 0: [nv * hd, 5]
    src0 = np.arange(nv * hd * 5, dtype=np.int32).reshape(nv * hd, 5)
    got0 = card_pack.unreorder_v_heads(src0, dim=0, num_k_heads=nk, num_v_per_k=r, head_dim=hd)
    for h in range(nv):
        g = (h % r) * nk + (h // r)
        assert np.array_equal(got0[h * hd : (h + 1) * hd], src0[g * hd : (g + 1) * hd])

    # Axis 1: [7, nv * hd, 34] (e.g. Q8_0 blocks along K)
    src1 = np.arange(7 * nv * hd * 34, dtype=np.uint8).reshape(7, nv * hd, 34)
    got1 = card_pack.unreorder_v_heads(src1, dim=1, num_k_heads=nk, num_v_per_k=r, head_dim=hd)
    for h in range(nv):
        g = (h % r) * nk + (h // r)
        assert np.array_equal(got1[:, h * hd : (h + 1) * hd, :], src1[:, g * hd : (g + 1) * hd, :])

    # r == 1 is identity
    assert np.array_equal(card_pack.unreorder_v_heads(src0, dim=0, num_k_heads=nv, num_v_per_k=1, head_dim=hd), src0)


def test_profile_exact_mxfp4_and_all_mxfp4_auto_default():
    # All-MXFP4 GGUF with --experts auto defaults to mxfp4-coded and bf16 shared_expert without requiring --hessians
    prof_mxfp4 = card_profile.resolve_profile("c3-gptq", experts="auto", has_hessians=False, source_all_mxfp4=True)
    assert prof_mxfp4.expert_mode == "mxfp4-coded"
    assert prof_mxfp4.expert_type == card_gguf.CardType.TTIOM_MXFP4_CODED
    assert prof_mxfp4.shared_expert_dtype == "bf16"
    assert prof_mxfp4.shared_expert_type == card_gguf.CardType.TTIOM_BF16_TILED
    assert prof_mxfp4.gptq_enabled is False

    # All-MXFP4 GGUF with explicit --experts bfp4-gptq --hessians upgrades to TTIOM_BFP4_B GPTQ
    prof_up = card_profile.resolve_profile(
        "c3-gptq", experts="bfp4-gptq", shared_expert="q8-code", has_hessians=True, source_all_mxfp4=True
    )
    assert prof_up.expert_mode == "bfp4-gptq"
    assert prof_up.expert_type == card_gguf.CardType.TTIOM_BFP4_B
    assert prof_up.shared_expert_type == card_gguf.CardType.TTIOM_Q8_CODE_SCALE
    assert prof_up.gptq_enabled is True

    # Non-MXFP4 without --hessians refuses naming --hessians, --experts bfp4-rtn, and --experts bfp8
    with pytest.raises(ValueError, match=r"(?=.*--hessians)(?=.*--experts bfp4-rtn)(?=.*--experts bfp8)"):
        card_profile.resolve_profile(
            "c3-gptq", experts="auto", shared_expert="q8-code", has_hessians=False, source_all_mxfp4=False
        )

    # exact-mxfp4 profile keeps BF16/F16/F32 dense in TTIOM_BF16_TILED (HiFi4) and defaults experts to mxfp4-coded
    prof_exact = card_profile.resolve_profile("exact-mxfp4", experts="auto", has_hessians=False)
    assert prof_exact.cli_profile == "exact-mxfp4"
    assert prof_exact.dense_type == card_gguf.CardType.TTIOM_BF16_TILED
    assert prof_exact.lm_head_type == card_gguf.CardType.TTIOM_BF16_TILED
    assert prof_exact.shared_expert_type == card_gguf.CardType.TTIOM_BF16_TILED
    assert prof_exact.expert_type == card_gguf.CardType.TTIOM_MXFP4_CODED
    canon = prof_exact.to_canonical_dict()
    assert canon["fidelity"]["bulk_dense"] == "HiFi4"
    assert canon["fidelity"]["lm_head"] == "HiFi4"


def _make_dummy_payload(type_id: int, ne: tuple[int, ...], seed: int = 0) -> bytes:
    """Create a valid finite payload of exact byte size for any supported GGML type."""
    nbytes = card_gguf.standard_tensor_nbytes(type_id, ne)
    rng = np.random.default_rng(seed)
    if type_id == int(QT.F32):
        arr = (rng.standard_normal(math.prod(ne)) * 0.05).astype("<f4")
        arr[arr == 0.0] = 0.0
        return arr.tobytes()
    if type_id == int(QT.BF16):
        arr = (rng.standard_normal(math.prod(ne)) * 0.05).astype("<f4")
        return card_pack.f32_to_bf16_u16(arr).tobytes()
    if type_id == int(QT.F16):
        return (rng.standard_normal(math.prod(ne)) * 0.05).astype("<f2").tobytes()
    if type_id == card_gguf.F8_E4M3_TYPE_ID:
        # Valid non-NaN F8_E4M3 bytes (avoid 0x7F and 0xFF)
        raw = rng.integers(0, 127, size=math.prod(ne), dtype=np.uint8)
        signs = rng.integers(0, 2, size=math.prod(ne), dtype=np.uint8) << np.uint8(7)
        return (raw | signs).tobytes()
    if type_id == int(QT.MXFP4):
        nb = nbytes // 17
        blocks = np.empty((nb, 17), dtype=np.uint8)
        blocks[:, 0] = rng.integers(120, 132, size=nb, dtype=np.uint8)
        # Avoid -0 nibble (0x8)
        lo = rng.choice(np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15], dtype=np.uint8), size=(nb, 16))
        hi = rng.choice(np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15], dtype=np.uint8), size=(nb, 16))
        blocks[:, 1:] = lo | (hi << np.uint8(4))
        return blocks.tobytes()
    if type_id == int(QT.Q8_0):
        nb = nbytes // 34
        blocks = np.empty((nb, 34), dtype=np.uint8)
        scales = rng.uniform(0.01, 0.2, size=nb).astype("<f2").view("<u2")
        blocks[:, :2] = scales.view(np.uint8).reshape(nb, 2)
        codes = rng.integers(-127, 128, size=(nb, 32), dtype=np.int8)
        blocks[:, 2:] = codes.view(np.uint8)
        return blocks.tobytes()
    # K-quants / I-quants: deterministic valid finite blocks with fp16 scale = 0.25
    b_elems, b_bytes = gguf_dequant.block_traits(type_id)
    nb = nbytes // b_bytes
    buf = bytearray(rng.integers(0, 128, size=nbytes, dtype=np.uint8).tobytes())
    for i in range(nb):
        off = i * b_bytes
        if type_id == int(QT.Q2_K):
            struct.pack_into("<HH", buf, off + 80, _FP16_QUARTER, _FP16_QUARTER)
        elif type_id == int(QT.Q3_K):
            struct.pack_into("<H", buf, off + 108, _FP16_QUARTER)
        elif type_id in (int(QT.Q4_K), int(QT.Q5_K)):
            struct.pack_into("<HH", buf, off + 0, _FP16_QUARTER, _FP16_QUARTER)
        elif type_id == int(QT.Q6_K):
            struct.pack_into("<H", buf, off + 208, _FP16_QUARTER)
        else:
            struct.pack_into("<H", buf, off + 0, _FP16_QUARTER)
    return bytes(buf)


def _write_synthetic_portable_gguf(
    out_path: Path,
    *,
    alignment: int = 4096,
    n_shards: int = 1,
    fused: bool = False,
    tied_output: bool = False,
    include_drafter: bool = True,
    ple_type: int = int(QT.Q8_0),
    ple_scale: float | None = None,
    dense_type_overrides: dict[str, int] | None = None,
    expert_type_overrides: dict[str, int] | None = None,
    default_expert_type: int = int(QT.MXFP4),
    default_dense_type: int = int(QT.BF16),
    seed: int = 42,
) -> list[Path]:
    """Build a synthetic MiniShape portable qwen4exp GGUF (single or multi-shard) with arbitrary GGML types."""
    h = 64
    inter = 64
    sh_inter = 64
    n_layers = 4
    n_mtp = 1 if include_drafter else 0
    block_count = n_layers + n_mtp
    hc = 4
    hc_dim = hc * h
    hc_lr = 32
    nk, nv, hd_lin = 2, 4, 32
    key_dim, val_dim = nk * hd_lin, nv * hd_lin
    conv_dim = 2 * key_dim + val_dim
    n_heads, n_kv, head_dim = 2, 1, 64
    idx_heads, idx_dim = 4, 32
    n_exp = 4
    vocab = 128
    ple_rows, ple_dim = 128, 128

    d_ov = dense_type_overrides or {}
    e_ov = expert_type_overrides or {}

    def dtype_for(name: str, default: int = default_dense_type) -> int:
        return d_ov.get(name, default)

    def etype_for(name: str) -> int:
        return e_ov.get(name, default_expert_type)

    rec = [i % 4 != 3 for i in range(n_layers)] + [False] * n_mtp
    comp = [0 if r else 4 for r in rec]
    base_kvs: list[tuple] = [
        ("general.architecture", VT.STRING, "qwen4exp"),
        ("general.type", VT.STRING, "model"),
        ("general.name", VT.STRING, "MiniQwen4"),
        ("qwen4exp.context_length", VT.UINT32, 4096),
        ("qwen4exp.embedding_length", VT.UINT32, h),
        ("qwen4exp.block_count", VT.UINT32, block_count),
        *([("qwen4exp.nextn_predict_layers", VT.UINT32, n_mtp)] if n_mtp else []),
        ("qwen4exp.vocab_size", VT.UINT32, vocab),
        ("qwen4exp.full_attention_interval", VT.UINT32, 4),
        ("qwen4exp.attention.recurrent_layers", VT.ARRAY, rec, VT.BOOL),
        ("qwen4exp.hyper_connection.count", VT.UINT32, hc),
        ("qwen4exp.hyper_connection.low_rank", VT.UINT32, hc_lr),
        ("qwen4exp.attention.layer_norm_rms_epsilon", VT.FLOAT32, 1e-6),
        ("qwen4exp.attention.head_count", VT.UINT32, n_heads),
        ("qwen4exp.attention.head_count_kv", VT.UINT32, n_kv),
        ("qwen4exp.attention.key_length", VT.UINT32, head_dim),
        ("qwen4exp.attention.value_length", VT.UINT32, head_dim),
        ("qwen4exp.rope.freq_base", VT.FLOAT32, 10_000_000.0),
        ("qwen4exp.rope.dimension_count", VT.UINT32, 16),
        ("qwen4exp.rope.dimension_sections", VT.ARRAY, [11, 11, 10, 0], VT.INT32),
        ("qwen4exp.attention.indexer.head_count", VT.UINT32, idx_heads),
        ("qwen4exp.attention.indexer.key_length", VT.UINT32, idx_dim),
        ("qwen4exp.attention.indexer.top_k", VT.UINT32, 64),
        ("qwen4exp.attention.compress_ratios", VT.ARRAY, comp, VT.INT32),
        ("qwen4exp.ssm.group_count", VT.UINT32, nk),
        ("qwen4exp.ssm.time_step_rank", VT.UINT32, nv),
        ("qwen4exp.ssm.state_size", VT.UINT32, hd_lin),
        ("qwen4exp.ssm.inner_size", VT.UINT32, val_dim),
        ("qwen4exp.ssm.conv_kernel", VT.UINT32, 4),
        ("qwen4exp.expert_count", VT.UINT32, n_exp),
        ("qwen4exp.expert_used_count", VT.UINT32, 2),
        ("qwen4exp.expert_feed_forward_length", VT.UINT32, inter),
        ("qwen4exp.expert_shared_feed_forward_length", VT.UINT32, sh_inter),
        ("qwen4exp.ple.layers", VT.ARRAY, [1], VT.INT32),
        ("qwen4exp.ple.ngram_size", VT.UINT32, 3),
        ("qwen4exp.ple.heads_per_ngram", VT.UINT32, 8),
        ("qwen4exp.ple.conv_kernel", VT.UINT32, 4),
        ("qwen4exp.ple.eos_token_id", VT.UINT32, 0),
        ("qwen4exp.embedding_length_per_layer_input", VT.UINT32, ple_dim),
        ("qwen4exp.ple.layer_multipliers", VT.ARRAY, [3, 5, 7], VT.UINT64),
        ("qwen4exp.ple.head_offsets", VT.ARRAY, [i * 7 for i in range(16)], VT.UINT64),
        ("qwen4exp.ple.head_vocab_sizes", VT.ARRAY, [7] * 16, VT.UINT64),
        ("tokenizer.ggml.model", VT.STRING, "gpt2"),
        ("tokenizer.ggml.pre", VT.STRING, "qwen2"),
        ("tokenizer.ggml.tokens", VT.ARRAY, [f"t{i}" for i in range(vocab)], VT.STRING),
        ("tokenizer.ggml.token_type", VT.ARRAY, [1] * vocab, VT.INT32),
        ("tokenizer.ggml.bos_token_id", VT.UINT32, 0),
        ("tokenizer.ggml.eos_token_id", VT.UINT32, 0),
    ]

    entries: list[tuple[str, int, tuple[int, ...], bytes]] = []
    idx_counter = [seed]

    def add(name: str, tid: int, ne: tuple[int, ...], payload: bytes | None = None) -> None:
        idx_counter[0] += 1
        data = _make_dummy_payload(tid, ne, seed=idx_counter[0]) if payload is None else payload
        entries.append((name, tid, ne, data))

    add("token_embd.weight", dtype_for("token_embd.weight", int(QT.BF16)), (h, vocab))
    if not tied_output:
        add("output.weight", dtype_for("output.weight"), (h, vocab))
    add("output_hc_norm.weight", int(QT.F32), (hc_dim,))
    add("output_hc_down.weight", dtype_for("output_hc_down.weight"), (hc_dim, hc_lr))
    add("output_hc_up.weight", dtype_for("output_hc_up.weight"), (hc_lr, hc_dim))

    for layer in range(block_count):
        gp = f"blk.{layer}."
        for part in ("attn", "ffn"):
            add(f"{gp}hc_{part}_norm.weight", int(QT.F32), (hc_dim,))
            if fused:
                add(
                    f"{gp}hc_{part}_down_inject.weight",
                    dtype_for(f"{gp}hc_{part}_down_inject.weight"),
                    (hc_dim, hc_lr + hc),
                )
            else:
                add(f"{gp}hc_{part}_down.weight", dtype_for(f"{gp}hc_{part}_down.weight"), (hc_dim, hc_lr))
                add(f"{gp}hc_{part}_inject.weight", dtype_for(f"{gp}hc_{part}_inject.weight"), (hc_dim, hc))
            add(f"{gp}hc_{part}_up.weight", dtype_for(f"{gp}hc_{part}_up.weight"), (hc_lr, hc_dim))

        if rec[layer]:
            if fused:
                add(f"{gp}attn_qkv_gate.weight", dtype_for(f"{gp}attn_qkv_gate.weight"), (h, conv_dim + val_dim))
            else:
                add(f"{gp}attn_qkv.weight", dtype_for(f"{gp}attn_qkv.weight"), (h, conv_dim))
                add(f"{gp}attn_gate.weight", dtype_for(f"{gp}attn_gate.weight"), (h, val_dim))
            add(f"{gp}ssm_conv1d.weight", int(QT.F32), (4, conv_dim))
            add(f"{gp}ssm_dt.bias", int(QT.F32), (nv,))
            add(f"{gp}ssm_a", int(QT.F32), (nv,))
            if fused:
                add(f"{gp}ssm_beta_alpha.weight", dtype_for(f"{gp}ssm_beta_alpha.weight"), (h, 2 * nv))
            else:
                add(f"{gp}ssm_beta.weight", dtype_for(f"{gp}ssm_beta.weight"), (h, nv))
                add(f"{gp}ssm_alpha.weight", dtype_for(f"{gp}ssm_alpha.weight"), (h, nv))
            add(f"{gp}ssm_norm.weight", int(QT.F32), (hd_lin,))
            add(f"{gp}ssm_out.weight", dtype_for(f"{gp}ssm_out.weight"), (val_dim, h))
        else:
            q_out = 2 * n_heads * head_dim
            kv_out = n_kv * head_dim
            if fused:
                add(f"{gp}attn_qkv.weight", dtype_for(f"{gp}attn_qkv.weight"), (h, q_out + 2 * kv_out))
            else:
                add(f"{gp}attn_q.weight", dtype_for(f"{gp}attn_q.weight"), (h, q_out))
                add(f"{gp}attn_k.weight", dtype_for(f"{gp}attn_k.weight"), (h, kv_out))
                add(f"{gp}attn_v.weight", dtype_for(f"{gp}attn_v.weight"), (h, kv_out))
            add(f"{gp}attn_output.weight", dtype_for(f"{gp}attn_output.weight"), (n_heads * head_dim, h))
            add(f"{gp}attn_q_norm.weight", int(QT.F32), (head_dim,))
            add(f"{gp}attn_k_norm.weight", int(QT.F32), (head_dim,))
            add(f"{gp}indexer.q_proj.weight", dtype_for(f"{gp}indexer.q_proj.weight"), (h, idx_heads * idx_dim))
            add(f"{gp}indexer.k_proj.weight", dtype_for(f"{gp}indexer.k_proj.weight"), (h, idx_dim))
            add(f"{gp}indexer.q_norm.weight", int(QT.F32), (idx_dim,))
            add(f"{gp}indexer.k_norm.weight", int(QT.F32), (idx_dim,))

        if layer == 1:
            add(f"{gp}ple_key.weight", dtype_for(f"{gp}ple_key.weight"), (h, hc_dim))
            add(f"{gp}ple_value.weight", dtype_for(f"{gp}ple_value.weight"), (h, h))
            add(f"{gp}ple_norm_key.weight", int(QT.F32), (hc_dim,))
            add(f"{gp}ple_norm_query.weight", int(QT.F32), (hc_dim,))
            add(f"{gp}ple_norm_conv.weight", int(QT.F32), (hc_dim,))
            add(f"{gp}ple_conv1d.weight", int(QT.F32), (4, hc_dim))

        add(f"{gp}ffn_gate_inp.weight", int(QT.BF16), (h, n_exp))
        add(f"{gp}ffn_gate_inp_shexp.weight", int(QT.F32), (h,))
        add(f"{gp}ffn_gate_shexp.weight", dtype_for(f"{gp}ffn_gate_shexp.weight"), (h, sh_inter))
        add(f"{gp}ffn_up_shexp.weight", dtype_for(f"{gp}ffn_up_shexp.weight"), (h, sh_inter))
        add(f"{gp}ffn_down_shexp.weight", dtype_for(f"{gp}ffn_down_shexp.weight"), (sh_inter, h))
        if fused:
            add(f"{gp}ffn_gate_up_exps.weight", etype_for(f"{gp}ffn_gate_up_exps.weight"), (h, 2 * inter, n_exp))
        else:
            add(f"{gp}ffn_gate_exps.weight", etype_for(f"{gp}ffn_gate_exps.weight"), (h, inter, n_exp))
            add(f"{gp}ffn_up_exps.weight", etype_for(f"{gp}ffn_up_exps.weight"), (h, inter, n_exp))
        add(f"{gp}ffn_down_exps.weight", etype_for(f"{gp}ffn_down_exps.weight"), (inter, h, n_exp))

        if layer >= n_layers:
            np_ = f"{gp}nextn."
            add(f"{np_}eh_proj.weight", dtype_for(f"{np_}eh_proj.weight"), (2 * h, h))
            add(f"{np_}enorm.weight", int(QT.F32), (h,))
            add(f"{np_}hnorm.weight", int(QT.F32), (hc_dim,))
            add(f"{np_}hc_head_norm.weight", int(QT.F32), (hc_dim,))
            add(f"{np_}hc_head_down.weight", dtype_for(f"{np_}hc_head_down.weight"), (hc_dim, hc_lr))
            add(f"{np_}hc_head_up.weight", dtype_for(f"{np_}hc_head_up.weight"), (hc_lr, hc_dim))

    add("per_layer_token_embd.weight", ple_type, (ple_dim, ple_rows))
    if ple_scale is not None:
        add("per_layer_token_embd.scale", int(QT.F32), (1,), struct.pack("<f", ple_scale))

    if n_shards == 1:
        paths = [out_path]
        groups = [entries]
    else:
        stem = out_path.name[:-5] if out_path.name.endswith(".gguf") else out_path.name
        paths = [out_path.parent / f"{stem}-{i + 1:05d}-of-{n_shards:05d}.gguf" for i in range(n_shards)]
        chunk = (len(entries) + n_shards - 1) // n_shards
        groups = [entries[i * chunk : (i + 1) * chunk] for i in range(n_shards)]

    for s_idx, (sp, grp) in enumerate(zip(paths, groups, strict=True)):
        kvs = list(base_kvs) if s_idx == 0 else []
        if n_shards > 1:
            kvs.extend(
                [
                    ("split.no", VT.UINT16, s_idx),
                    ("split.count", VT.UINT16, n_shards),
                    ("split.tensors.count", VT.INT32, len(entries)),
                ]
            )
        hdr_tensors = [(name, tid, ne, len(data)) for name, tid, ne, data in grp]
        offsets = card_gguf.write_card_header(sp, kvs, hdr_tensors, alignment=alignment)
        with open(sp, "r+b") as f:
            for (_, _, _, data), off in zip(grp, offsets, strict=True):
                f.seek(off)
                f.write(data)
    return paths


def test_gguf_discover_and_refuse_card_file(tmp_path):
    # Single-file with general.alignment = 32
    single = _write_synthetic_portable_gguf(tmp_path / "unaligned.gguf", alignment=32)[0]
    src = card_gguf_source.GgufCardSource(single)
    assert src.source_format == "gguf"
    assert src.all_routed_experts_mxfp4 is True
    assert src.has_mtp is True
    assert pickle.loads(pickle.dumps(src)).source_file == src.source_file

    # Multi-shard discovery starting from shard 2 of 2
    shards = _write_synthetic_portable_gguf(tmp_path / "sharded.gguf", n_shards=2)
    src_multi = card_gguf_source.GgufCardSource(shards[1])
    want_lines = [f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in shards]
    want_sha = hashlib.sha256("\n".join(want_lines).encode("utf-8")).hexdigest()
    assert src_multi.source_sha256() == want_sha
    assert src.source_sha256() == hashlib.sha256(single.read_bytes()).hexdigest()

    # Refusing Card File input (metadata key or private type >= 0x8000)
    card_path = tmp_path / "already.card.gguf"
    card_gguf.write_card_header(
        card_path,
        [("general.architecture", VT.STRING, "qwen4exp"), ("ttiom.card.layout_version", VT.UINT32, 1)],
        [("x.weight", int(card_gguf.CardType.TTIOM_BFP8_B), (32, 32), 1088)],
    )
    with pytest.raises(ValueError, match=r"ttiom\.card\.source\.source_file"):
        card_gguf_source.GgufCardSource(card_path)


def test_gguf_plan_variants_and_rules(tmp_path):
    # Q8_0 dense, Q6_K dense, tied output, F8_E4M3 + scale PLE, fused pairs, --no-drafter
    gguf_path = _write_synthetic_portable_gguf(
        tmp_path / "mixed_dense.gguf",
        fused=True,
        tied_output=True,
        include_drafter=True,
        ple_type=card_gguf.F8_E4M3_TYPE_ID,
        ple_scale=0.125,
        dense_type_overrides={
            "blk.0.attn_qkv_gate.weight": int(QT.Q8_0),
            "blk.0.ssm_out.weight": int(QT.Q8_0),
            "blk.0.ssm_beta_alpha.weight": int(QT.Q8_0),
            "blk.0.ffn_gate_shexp.weight": int(QT.Q8_0),
            "output_hc_down.weight": int(QT.Q4_K),
            "blk.0.hc_attn_down_inject.weight": int(QT.Q6_K),
            "token_embd.weight": int(QT.Q8_0),
        },
        default_expert_type=int(QT.MXFP4),
    )[0]
    src = card_gguf_source.GgufCardSource(gguf_path)
    plan = card_plan.make_card_plan(src, tmp_path / "out.card.gguf", include_drafter=False)
    assert plan.profile.expert_type == card_gguf.CardType.TTIOM_MXFP4_CODED
    by_name = {t.spec.name: t.spec for s in plan.shards for t in s.tensors}

    # No drafter tensors
    assert not any(name.startswith("blk.4.") for name in by_name)
    # Tied output emitted from token_embd.weight (Q8_0 -> TTIOM_Q8_CODE_SCALE bank_local_nmajor)
    assert by_name["output.weight"].type_id == int(card_gguf.CardType.TTIOM_Q8_CODE_SCALE)
    assert by_name["output.weight"].sources == ("token_embd.weight",)
    assert by_name["output.weight"].descriptor["layout"] == "bank_local_nmajor"
    # Q8_0 dense (including small_dense ssm_beta/ssm_alpha) -> TTIOM_Q8_CODE_SCALE bank_local_nmajor
    for q8_name in (
        "blk.0.attn_qkv.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ssm_beta.weight",
        "blk.0.ssm_alpha.weight",
        "blk.0.ffn_gate_shexp.weight",
    ):
        assert by_name[q8_name].type_id == int(card_gguf.CardType.TTIOM_Q8_CODE_SCALE)
        assert by_name[q8_name].descriptor["layout"] == "bank_local_nmajor"
    # K-quant GR down -> TTIOM_BFP8_B fused_gr_down
    assert by_name["output_hc_down.weight"].type_id == int(card_gguf.CardType.TTIOM_BFP8_B)
    assert by_name["output_hc_down.weight"].descriptor["layout"] == "fused_gr_down"
    assert by_name["blk.0.hc_attn_down_inject.weight"].type_id == int(card_gguf.CardType.TTIOM_BFP8_B)
    assert by_name["blk.0.hc_attn_down_inject.weight"].descriptor["layout"] == "fused_gr_down"
    # v2 QSA indexer & PLE layouts
    assert by_name["blk.3.indexer.index_qk_proj.weight"].descriptor["layout"] == "bank_local_nmajor"
    assert by_name["blk.1.ple_kv.weight"].descriptor["layout"] == "interleaved_tiles"
    assert "blk.1.ple_key.weight" not in by_name
    assert "blk.1.ple_value.weight" not in by_name
    # F8_E4M3 PLE + scale preserved verbatim
    assert by_name["per_layer_token_embd.weight"].type_id == card_gguf.F8_E4M3_TYPE_ID
    assert by_name["per_layer_token_embd.scale"].type_id == int(QT.F32)
    # Routed experts split from fused ffn_gate_up_exps -> TTIOM_MXFP4_CODED
    assert by_name["blk.0.ffn_gate_exps.weight"].type_id == int(card_gguf.CardType.TTIOM_MXFP4_CODED)
    assert by_name["blk.0.ffn_up_exps.weight"].type_id == int(card_gguf.CardType.TTIOM_MXFP4_CODED)


def _read_tensor_bytes(gguf_path: Path, name: str) -> tuple[card_gguf.CardTensorInfo, bytes]:
    hdr = card_gguf.read_gguf_header(gguf_path)
    for t in hdr.tensors:
        if t.name == name:
            if card_gguf.is_card_type(t.type_id):
                descs = json.loads(hdr.kv_value("ttiom.card.tensors"))
                nbytes = card_gguf.expected_bytes(descs[name], t.type_id, t.ne)
            else:
                nbytes = card_gguf.standard_tensor_nbytes(t.type_id, t.ne)
            with open(gguf_path, "rb") as f:
                f.seek(t.data_offset)
                return t, f.read(nbytes)
    raise KeyError(name)


def test_cli_gguf_single_unaligned_mxfp4_and_refuse_card(tmp_path, capsys):
    # Single-file unaligned (alignment=32), split tensors, Drafter included
    src1 = _write_synthetic_portable_gguf(tmp_path / "src1.gguf", alignment=32, fused=False, include_drafter=True)[0]
    out1 = tmp_path / "out1.card.gguf"
    assert cli.main(["card", "--from", str(src1), "--out", str(out1), "--jobs", "1"]) == 0
    verify.verify(out1)

    # Verify byte-exact MXFP4 Coded Form repack against scalar oracle
    src_t, src_raw = _read_tensor_bytes(src1, "blk.0.ffn_gate_exps.weight")
    card_t, card_raw = _read_tensor_bytes(out1, "blk.0.ffn_gate_exps.weight")
    assert card_t.type_id == int(card_gguf.CardType.TTIOM_MXFP4_CODED)
    k, n, n_exp = src_t.ne
    exp_bytes = n * (k // 32) * 17
    want_coded = b"".join(
        _scalar_mxfp4_to_coded(src_raw[e * exp_bytes : (e + 1) * exp_bytes], n, k) for e in range(n_exp)
    )
    assert card_raw == want_coded

    # Refusing Card File as --from input via CLI (exit code 1 naming ttiom.card.source.source_file)
    capsys.readouterr()
    rc = cli.main(["card", "--from", str(out1), "--out", str(tmp_path / "double.card.gguf")])
    err = capsys.readouterr().err
    assert rc == 1
    assert "ttiom.card.source.source_file" in err


def test_cli_gguf_sharded_fused_tied_f8ple(tmp_path):
    # Multi-shard, fused pairs, tied output, F8_E4M3 + scale PLE, Drafter included
    shards = _write_synthetic_portable_gguf(
        tmp_path / "src2.gguf",
        n_shards=2,
        fused=True,
        tied_output=True,
        include_drafter=True,
        ple_type=card_gguf.F8_E4M3_TYPE_ID,
        ple_scale=0.25,
    )
    out2 = tmp_path / "out2.card.gguf"
    assert cli.main(["card", "--from", str(shards[1]), "--out", str(out2), "--jobs", "1"]) == 0
    verify.verify(out2)
    hdr2 = card_gguf.read_gguf_header(out2)
    src_meta = json.loads(hdr2.kv_value("ttiom.card.source"))
    assert src_meta["source_format"] == "gguf"
    want_lines = [f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in shards]
    assert src_meta["source_sha256"] == hashlib.sha256("\n".join(want_lines).encode("utf-8")).hexdigest()


def test_cli_lossless_q8_0_dense_split_bit_exact(tmp_path):
    q8_targets = {
        "blk.0.ssm_out.weight": int(QT.Q8_0),
        "blk.0.ffn_gate_shexp.weight": int(QT.Q8_0),
        "blk.3.attn_q.weight": int(QT.Q8_0),
        "blk.3.attn_k.weight": int(QT.Q8_0),
        "output.weight": int(QT.Q8_0),
        "output_hc_down.weight": int(QT.Q8_0),
    }
    src = _write_synthetic_portable_gguf(
        tmp_path / "q8_dense.gguf",
        fused=False,
        include_drafter=False,
        dense_type_overrides=q8_targets,
    )[0]
    out = tmp_path / "q8_dense.card.gguf"
    assert cli.main(["card", "--from", str(src), "--out", str(out), "--jobs", "1"]) == 0
    verify.verify(out)

    # Check shared_expert (plain kn transpose) and output.weight
    for name in ("blk.0.ffn_gate_shexp.weight", "output.weight"):
        st, sraw = _read_tensor_bytes(src, name)
        ct, craw = _read_tensor_bytes(out, name)
        assert ct.type_id == int(card_gguf.CardType.TTIOM_Q8_CODE_SCALE)
        k, n = st.ne
        s_blocks = np.frombuffer(sraw, dtype=np.uint8).reshape(n, k // 32, 34)
        got_codes_kn, got_scales = _unpack_q8_code_scale_bank_local(craw, ct.ne[0], ct.ne[1])
        assert np.array_equal(got_scales[:n], np.ascontiguousarray(s_blocks[:, :, :2]).view("<u2").reshape(n, k // 32))
        assert np.array_equal(got_codes_kn[:k, :n], s_blocks[:, :, 2:].view(np.int8).reshape(n, k).T)

    # Check GDN ssm_out (V-head un-reorder along K in whole Q8_0 blocks)
    st, sraw = _read_tensor_bytes(src, "blk.0.ssm_out.weight")
    ct, craw = _read_tensor_bytes(out, "blk.0.ssm_out.weight")
    k, n = st.ne
    s_blocks = np.frombuffer(sraw, dtype=np.uint8).reshape(n, k // 32, 34)
    exp_blocks = card_pack.unreorder_v_heads(s_blocks, dim=1, num_k_heads=2, num_v_per_k=2, head_dim=1)
    got_codes_kn, got_scales = _unpack_q8_code_scale_bank_local(craw, ct.ne[0], ct.ne[1])
    assert np.array_equal(got_scales[:n], np.ascontiguousarray(exp_blocks[:, :, :2]).view("<u2").reshape(n, k // 32))
    assert np.array_equal(got_codes_kn[:k, :n], exp_blocks[:, :, 2:].view(np.int8).reshape(n, k).T)

    # Check QSA attn_q and attn_k (TT RoPE row permutation on whole Q8_0 blocks)
    for name, n_heads, head_stride in (("blk.3.attn_q.weight", 2, 128), ("blk.3.attn_k.weight", 1, 64)):
        st, sraw = _read_tensor_bytes(src, name)
        ct, craw = _read_tensor_bytes(out, name)
        k, n = st.ne
        s_blocks = np.frombuffer(sraw, dtype=np.uint8).reshape(n, (k // 32) * 34)
        exp_blocks = card_pack.tt_rope_permute_rows(
            s_blocks, n_heads=n_heads, head_dim=64, head_stride=head_stride, rotary_dim=16
        ).reshape(n, k // 32, 34)
        got_codes_kn, got_scales = _unpack_q8_code_scale_bank_local(craw, ct.ne[0], ct.ne[1])
        assert np.array_equal(
            got_scales[:n], np.ascontiguousarray(exp_blocks[:, :, :2]).view("<u2").reshape(n, k // 32)
        )
        assert np.array_equal(got_codes_kn[:k, :n], exp_blocks[:, :, 2:].view(np.int8).reshape(n, k).T)

    # Check Q8_0 output_hc_down is fused_gr_down and unscaled (identical to pack_q8_0_blocks_fused_gr_down)
    st, sraw = _read_tensor_bytes(src, "output_hc_down.weight")
    ct, craw = _read_tensor_bytes(out, "output_hc_down.weight")
    assert ct.type_id == int(card_gguf.CardType.TTIOM_Q8_CODE_SCALE)
    k, n = st.ne
    s_blocks = np.frombuffer(sraw, dtype=np.uint8).reshape(n, k // 32, 34)
    assert craw == card_pack.pack_q8_0_blocks_fused_gr_down(s_blocks, ct.ne[0], ct.ne[1], banks=8)


def test_cli_lossless_q8_0_dense_fused_bit_exact(tmp_path):
    # Check fused GDN attn_qkv_gate in Q8_0 -> split attn_qkv & attn_gate with V-head un-reorder
    src_f = _write_synthetic_portable_gguf(
        tmp_path / "q8_fused.gguf",
        fused=True,
        include_drafter=False,
        dense_type_overrides={"blk.0.attn_qkv_gate.weight": int(QT.Q8_0)},
    )[0]
    out_f = tmp_path / "q8_fused.card.gguf"
    assert cli.main(["card", "--from", str(src_f), "--out", str(out_f), "--jobs", "1"]) == 0
    verify.verify(out_f)
    st, sraw = _read_tensor_bytes(src_f, "blk.0.attn_qkv_gate.weight")
    k, n_tot = st.ne
    s_blocks = np.frombuffer(sraw, dtype=np.uint8).reshape(n_tot, k // 32, 34)
    # conv_dim = 2*64 + 128 = 256, val_dim = 128
    exp_qkv = s_blocks[:256].copy()
    exp_qkv[128:] = card_pack.unreorder_v_heads(exp_qkv[128:], dim=0, num_k_heads=2, num_v_per_k=2, head_dim=32)
    exp_gate = card_pack.unreorder_v_heads(s_blocks[256:], dim=0, num_k_heads=2, num_v_per_k=2, head_dim=32)
    for cname, exp_b in (("blk.0.attn_qkv.weight", exp_qkv), ("blk.0.attn_gate.weight", exp_gate)):
        ct, craw = _read_tensor_bytes(out_f, cname)
        got_codes_kn, got_scales = _unpack_q8_code_scale_bank_local(craw, ct.ne[0], ct.ne[1])
        n_c = exp_b.shape[0]
        assert np.array_equal(got_scales[:n_c], np.ascontiguousarray(exp_b[:, :, :2]).view("<u2").reshape(n_c, k // 32))
        assert np.array_equal(got_codes_kn[:k, :n_c], exp_b[:, :, 2:].view(np.int8).reshape(n_c, k).T)


@pytest.fixture(scope="module")
def mixed_exp_gguf_and_stats(tmp_path_factory):
    root = tmp_path_factory.mktemp("mixed_exp_gguf")
    stats_dir = root / "stats"
    testing.write_expert_stats(stats_dir, shape=testing.DEFAULT_SHAPE, seed=0)
    src_mixed = _write_synthetic_portable_gguf(
        root / "mixed_exp.gguf",
        include_drafter=False,
        default_expert_type=int(QT.MXFP4),
        expert_type_overrides={
            "blk.0.ffn_gate_exps.weight": int(QT.IQ4_NL),
            "blk.1.ffn_up_exps.weight": int(QT.Q8_0),
            "blk.2.ffn_down_exps.weight": int(QT.BF16),
        },
    )[0]
    return src_mixed, stats_dir


def test_cli_all_mxfp4_upgrade_to_bfp4_gptq(mixed_exp_gguf_and_stats, tmp_path):
    _, stats_dir = mixed_exp_gguf_and_stats
    src_mxfp4 = _write_synthetic_portable_gguf(
        tmp_path / "all_mxfp4.gguf", include_drafter=False, default_expert_type=int(QT.MXFP4)
    )[0]
    out_up = tmp_path / "mxfp4_gptq.card.gguf"
    assert (
        cli.main(
            [
                "card",
                "--from",
                str(src_mxfp4),
                "--out",
                str(out_up),
                "--experts",
                "bfp4-gptq",
                "--hessians",
                str(stats_dir),
                "--jobs",
                "1",
            ]
        )
        == 0
    )
    verify.verify(out_up)
    hdr_up = card_gguf.read_gguf_header(out_up)
    assert json.loads(hdr_up.kv_value("ttiom.card.source"))["gptq"]["enabled"] is True
    assert next(t for t in hdr_up.tensors if t.name == "blk.0.ffn_gate_exps.weight").type_id == int(
        card_gguf.CardType.TTIOM_BFP4_B
    )


def test_cli_mixed_quant_refusal_and_gptq(mixed_exp_gguf_and_stats, tmp_path, capsys):
    src_mixed, stats_dir = mixed_exp_gguf_and_stats
    # Without --hessians: refused with exit code 1 naming --hessians, --experts bfp4-rtn, and --experts bfp8
    capsys.readouterr()
    rc = cli.main(["card", "--from", str(src_mixed), "--out", str(tmp_path / "fail.card.gguf"), "--jobs", "1"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "--hessians" in err
    assert "--experts bfp4-rtn" in err
    assert "--experts bfp8" in err

    # With --hessians: verified TTIOM_BFP4_B GPTQ
    out_gptq = tmp_path / "mixed_gptq.card.gguf"
    assert (
        cli.main(
            ["card", "--from", str(src_mixed), "--out", str(out_gptq), "--hessians", str(stats_dir), "--jobs", "1"]
        )
        == 0
    )
    verify.verify(out_gptq)
    hdr_g = card_gguf.read_gguf_header(out_gptq)
    assert json.loads(hdr_g.kv_value("ttiom.card.source"))["gptq"]["enabled"] is True
    assert next(t for t in hdr_g.tensors if t.name == "blk.0.ffn_gate_exps.weight").type_id == int(
        card_gguf.CardType.TTIOM_BFP4_B
    )


def test_cli_mixed_quant_bfp4_rtn(mixed_exp_gguf_and_stats, tmp_path):
    src_mixed, _ = mixed_exp_gguf_and_stats
    out_rtn = tmp_path / "mixed_rtn.card.gguf"
    assert (
        cli.main(["card", "--from", str(src_mixed), "--out", str(out_rtn), "--experts", "bfp4-rtn", "--jobs", "1"]) == 0
    )
    verify.verify(out_rtn)
    hdr_r = card_gguf.read_gguf_header(out_rtn)
    assert json.loads(hdr_r.kv_value("ttiom.card.source"))["gptq"]["enabled"] is False
    assert next(t for t in hdr_r.tensors if t.name == "blk.0.ffn_gate_exps.weight").type_id == int(
        card_gguf.CardType.TTIOM_BFP4_B
    )


def test_cli_mixed_quant_bfp8(mixed_exp_gguf_and_stats, tmp_path):
    src_mixed, _ = mixed_exp_gguf_and_stats
    out_bfp8 = tmp_path / "mixed_bfp8.card.gguf"
    assert cli.main(["card", "--from", str(src_mixed), "--out", str(out_bfp8), "--experts", "bfp8", "--jobs", "1"]) == 0
    verify.verify(out_bfp8)
    hdr_b = card_gguf.read_gguf_header(out_bfp8)
    descs_b = json.loads(hdr_b.kv_value("ttiom.card.tensors"))
    assert next(t for t in hdr_b.tensors if t.name == "blk.0.ffn_gate_exps.weight").type_id == int(
        card_gguf.CardType.TTIOM_BFP8_B
    )
    assert descs_b["blk.0.ffn_gate_exps.weight"]["layout"] == "slot_pages"
    assert descs_b["blk.0.ffn_gate_exps.weight"]["tile_bytes"] == 1088


def test_cli_kquant_and_mxfp4_dense_to_bfp8(tmp_path):
    overrides = {
        "output_hc_down.weight": int(QT.Q6_K),
        "blk.0.hc_attn_down.weight": int(QT.Q5_K),
        "blk.0.hc_attn_inject.weight": int(QT.Q5_K),
        "blk.0.hc_ffn_down.weight": int(QT.Q4_K),
        "blk.0.hc_ffn_inject.weight": int(QT.Q4_K),
        "output.weight": int(QT.MXFP4),
    }
    src = _write_synthetic_portable_gguf(
        tmp_path / "kquant_dense.gguf", fused=False, include_drafter=False, dense_type_overrides=overrides
    )[0]
    out = tmp_path / "kquant_dense.card.gguf"
    assert cli.main(["card", "--from", str(src), "--out", str(out), "--jobs", "1"]) == 0
    verify.verify(out)

    # Check output_hc_down (Q6_K -> BFP8 fused_gr_down with 0.25x scale) and output.weight (MXFP4 -> BFP8 interleaved)
    st, sraw = _read_tensor_bytes(src, "output_hc_down.weight")
    ct, craw = _read_tensor_bytes(out, "output_hc_down.weight")
    assert ct.type_id == int(card_gguf.CardType.TTIOM_BFP8_B)
    f32_nk = gguf_dequant.dequantize_2d_f32(st.type_id, sraw, st.ne[1], st.ne[0])
    want_gr = card_pack.stripe_fused_gr_down(card_pack.encode_bfp8_tiles(f32_nk.T * np.float32(0.25)), banks=8)
    assert craw == want_gr

    st, sraw = _read_tensor_bytes(src, "output.weight")
    ct, craw = _read_tensor_bytes(out, "output.weight")
    assert ct.type_id == int(card_gguf.CardType.TTIOM_BFP8_B)
    f32_nk = gguf_dequant.dequantize_2d_f32(st.type_id, sraw, st.ne[1], st.ne[0])
    want_out = card_pack.encode_bfp8_tiles(f32_nk.T).tobytes()
    assert craw == want_out

    # Check Q5_K and Q4_K fused hc_down_inject tensors are TTIOM_BFP8_B
    for name in ("blk.0.hc_attn_down_inject.weight", "blk.0.hc_ffn_down_inject.weight"):
        ct, _ = _read_tensor_bytes(out, name)
        assert ct.type_id == int(card_gguf.CardType.TTIOM_BFP8_B)


@pytest.fixture(scope="module")
def parity_hf_and_portable_gguf(mini_checkpoint, tmp_path_factory):
    root = tmp_path_factory.mktemp("hf_gguf_parity")
    stats_dir = root / "stats"
    testing.write_expert_stats(stats_dir, shape=testing.DEFAULT_SHAPE, seed=0)
    hf_card = root / "from_hf.card.gguf"
    portable_gguf = root / "portable_bf16.gguf"
    with testing.pinned(mini_checkpoint):
        assert (
            cli.main(
                [
                    "card",
                    "--from",
                    str(mini_checkpoint),
                    "--out",
                    str(hf_card),
                    "--hessians",
                    str(stats_dir),
                    "--jobs",
                    "1",
                ]
            )
            == 0
        )
        assert (
            cli.main(
                [
                    "build",
                    "--checkpoint-dir",
                    str(mini_checkpoint),
                    "--output",
                    str(portable_gguf),
                    "--quant",
                    "bf16",
                    "--jobs",
                    "1",
                ]
            )
            == 0
        )
    return hf_card, portable_gguf, stats_dir


def test_hf_vs_gguf_byte_identical_parity(parity_hf_and_portable_gguf, tmp_path):
    """AC6: MiniShape HF BF16 -> Card vs HF -> portable BF16 GGUF -> Card yields byte-identical payloads."""
    hf_card, portable_gguf, stats_dir = parity_hf_and_portable_gguf
    gguf_card = tmp_path / "from_gguf.card.gguf"

    assert (
        cli.main(
            ["card", "--from", str(portable_gguf), "--out", str(gguf_card), "--hessians", str(stats_dir), "--jobs", "1"]
        )
        == 0
    )

    verify.verify(hf_card)
    verify.verify(gguf_card)

    hdr_hf = card_gguf.read_gguf_header(hf_card)
    hdr_gg = card_gguf.read_gguf_header(gguf_card)
    assert [t.name for t in hdr_hf.tensors] == [t.name for t in hdr_gg.tensors]

    for t_hf, t_gg in zip(hdr_hf.tensors, hdr_gg.tensors, strict=True):
        if t_hf.name == "per_layer_token_embd.weight":
            # Portable BF16 GGUF stores PLE as BF16 while HF Card stores PLE as Q8_0; compare all dense & experts.
            continue
        assert t_hf.type_id == t_gg.type_id, f"{t_hf.name}: type mismatch"
        assert t_hf.ne == t_gg.ne, f"{t_hf.name}: ne mismatch"
        _, b_hf = _read_tensor_bytes(hf_card, t_hf.name)
        _, b_gg = _read_tensor_bytes(gguf_card, t_gg.name)
        assert b_hf == b_gg, f"{t_hf.name}: payload mismatch between HF Card and GGUF Card"


def test_cli_gguf_resume_byte_identical_and_parallel(tmp_path):
    """AC8: resuming an interrupted GGUF-to-Card build (jobs=2) produces byte-identical output."""
    src = _write_synthetic_portable_gguf(tmp_path / "resume_src.gguf", fused=True, include_drafter=False)[0]
    clean_out = tmp_path / "clean.card.gguf"
    resumed_out = tmp_path / "resumed.card.gguf"

    assert cli.main(["card", "--from", str(src), "--out", str(clean_out), "--jobs", "1"]) == 0
    verify.verify(clean_out)

    # Simulate an interrupted build: copy clean_out, corrupt second half of tensors, write partial journal
    g_src = card_gguf_source.GgufCardSource(src)
    plan = card_plan.make_card_plan(g_src, resumed_out)
    shard = plan.shards[0]
    resumed_out.write_bytes(clean_out.read_bytes())
    half = len(shard.tensors) // 2
    with open(resumed_out, "r+b") as f:
        for pt in shard.tensors[half:]:
            f.seek(pt.offset)
            f.write(b"\xff" * min(pt.spec.nbytes, 64))

    jpath = card.card_journal_path(resumed_out)
    lines: list[journal.Header | journal.Tensor] = [journal.Header(shard.path.name)]
    for pt in shard.tensors[:half]:
        lines.append(journal.Tensor(shard.path.name, pt.index, pt.spec.name, b"\x00" * 16))
    journal.rewrite(jpath, plan.plan_hash, lines)

    # Resume with jobs=2
    assert cli.main(["card", "--from", str(src), "--out", str(resumed_out), "--jobs", "2"]) == 0
    verify.verify(resumed_out)
    assert resumed_out.read_bytes() == clean_out.read_bytes()


@pytest.mark.model
def test_model_gguf_to_card_smoke(tmp_path):
    """Opt-in smoke test on a real portable GGUF (run with: pytest -m model python/tests/convert/test_card_gguf.py)."""
    import os

    gguf_env = os.environ.get("TTIOM_GGUF_PATH")
    if not gguf_env:
        pytest.skip("TTIOM_GGUF_PATH not set")
    src = card_gguf_source.GgufCardSource(gguf_env)
    plan = card_plan.make_card_plan(
        src, tmp_path / "smoke.card.gguf", experts="mxfp4-coded" if src.all_routed_experts_mxfp4 else "bfp4-rtn"
    )
    assert plan.total_tensors > 0
