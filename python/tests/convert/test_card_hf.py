# SPDX-License-Identifier: Apache-2.0
"""Tests for Card File GGUF v3 codec, profile, packers, HF builder, and CLI."""

from __future__ import annotations

import json

import gguf
import numpy as np
import pytest
import torch

from ttiom.convert import (
    bfp4_gptq,
    card,
    card_gguf,
    card_pack,
    card_plan,
    card_profile,
    cli,
    journal,
    rtn,
    rules,
    stats,
    testing,
)
from ttiom.convert.sources import Checkpoint

QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType


def test_card_gguf_round_trip_standard_and_private_types(tmp_path):
    """Write and read back a GGUF v3 header containing standard and private 0x8000-0x8005 tensor types."""
    path = tmp_path / "sample.card.gguf"
    kvs = [
        ("general.architecture", VT.STRING, "qwen4exp"),
        ("ttiom.card.layout_version", VT.UINT32, 2),
        ("test.flag", VT.BOOL, True),
        ("test.f32", VT.FLOAT32, 1.5),
        ("test.i32_arr", VT.ARRAY, [1, -2, 3], VT.INT32),
        ("test.empty_u64", VT.ARRAY, [], VT.UINT64),
        ("test.str_arr", VT.ARRAY, ["a", "bb"], VT.STRING),
    ]
    tensors = [
        ("norm.weight", int(QT.F32), (64,), 64 * 4),
        ("dense_bfp8.weight", int(card_gguf.CardType.TTIOM_BFP8_B), (64, 64), 8 * 4096),
        ("experts_bfp4.weight", int(card_gguf.CardType.TTIOM_BFP4_B), (64, 64, 4), 4 * 4 * 576),
        ("experts_mxfp4.weight", int(card_gguf.CardType.TTIOM_MXFP4_CODED), (64, 64, 4), 4 * 2 * 1088),
        ("shared_q8.weight", int(card_gguf.CardType.TTIOM_Q8_CODE_SCALE), (64, 64), 8 * 8192),
        ("conv_bf16.weight", int(card_gguf.CardType.TTIOM_BF16_TILED), (32, 64), 2 * 2048),
        ("extra_f32.weight", int(card_gguf.CardType.TTIOM_F32_TILED), (32, 32), 4096),
    ]

    data_offset, planned_offsets, planned_size = card_gguf.card_layout(kvs, tensors)
    written_offsets = card_gguf.write_card_header(path, kvs, tensors)
    assert written_offsets == planned_offsets
    assert path.stat().st_size == planned_size
    assert data_offset % 4096 == 0
    assert all(off % 4096 == 0 for off in written_offsets)

    hdr = card_gguf.read_gguf_header(path)
    assert hdr.version == 3
    assert hdr.alignment == 4096
    assert hdr.data_offset == data_offset
    assert hdr.file_size == planned_size
    assert hdr.kv_value("general.architecture") == "qwen4exp"
    assert hdr.kv_value("ttiom.card.layout_version") == 2
    assert hdr.kv_value("test.flag") is True
    assert hdr.kv_value("test.f32") == pytest.approx(1.5)
    assert hdr.kv_value("test.i32_arr") == [1, -2, 3]
    assert hdr.kv_value("test.empty_u64") == []
    assert hdr.kv_value("test.str_arr") == ["a", "bb"]

    assert len(hdr.tensors) == len(tensors)
    for got, (name, tid, ne, _nb), off in zip(hdr.tensors, tensors, written_offsets, strict=True):
        assert got.name == name
        assert got.type_id == tid
        assert got.ne == ne
        assert got.data_offset == off


def test_card_gguf_expected_bytes_for_all_layouts():
    """expected_bytes validates descriptor geometry and matches known byte sizes."""
    # bank_local_nmajor (BFP8_B): 2048x8192 => kt=64, nt=256, banks=8, nt_per_bank=32
    # per bank = 64 * 32 * 1088 = 2,228,224 (exact multiple of 4096)
    desc_bfp8 = {
        "layout": "bank_local_nmajor",
        "banks": 8,
        "kt": 64,
        "nt": 256,
        "nt_per_bank": 32,
        "bank_stride_bytes": 2_228_224,
        "tile_bytes": 1088,
        "scale_offset_bytes": 0,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "transforms": ["transpose_kn"],
    }
    assert card_gguf.expected_bytes(desc_bfp8, card_gguf.CardType.TTIOM_BFP8_B) == 8 * 2_228_224

    # bank_local_nmajor (Q8_CODE_SCALE): 2048x512 => kt=64, nt=16, banks=8, nt_per_bank=2
    # code per bank = 64*2*1088 = 139,264 = 34*4096; scale per bank = 64*2*64 = 8,192 = 2*4096
    desc_q8 = {
        "layout": "bank_local_nmajor",
        "banks": 8,
        "kt": 64,
        "nt": 16,
        "nt_per_bank": 2,
        "bank_stride_bytes": 139_264 + 8_192,
        "tile_bytes": 1088,
        "scale_offset_bytes": 139_264,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "transforms": ["transpose_kn"],
    }
    assert card_gguf.expected_bytes(desc_q8, card_gguf.CardType.TTIOM_Q8_CODE_SCALE) == 8 * (139_264 + 8_192)

    # slot_pages (BFP4_B): 2048x512x256 => kt=64, nt=16, 1024 pages * 576 = 589,824 B/expert
    desc_bfp4 = {
        "layout": "slot_pages",
        "banks": 1,
        "kt": 64,
        "nt": 16,
        "nt_per_bank": 16,
        "bank_stride_bytes": 589_824,
        "tile_bytes": 576,
        "scale_offset_bytes": 0,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "experts": 256,
        "pages_per_slot": 1024,
        "transforms": ["transpose_kn"],
    }
    assert card_gguf.expected_bytes(desc_bfp4, card_gguf.CardType.TTIOM_BFP4_B) == 256 * 589_824

    # slot_pages (MXFP4_CODED): 2048x512x256 => 512 pages * 1088 = 557,056 B/expert
    desc_mxfp4 = {
        "layout": "slot_pages",
        "banks": 1,
        "kt": 64,
        "nt": 16,
        "nt_per_bank": 16,
        "bank_stride_bytes": 557_056,
        "tile_bytes": 1088,
        "scale_offset_bytes": 0,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "experts": 256,
        "pages_per_slot": 512,
        "transforms": [],
    }
    assert card_gguf.expected_bytes(desc_mxfp4, card_gguf.CardType.TTIOM_MXFP4_CODED) == 256 * 557_056

    # interleaved_tiles (BF16_TILED): 32x128 => kt=1, nt=4, 4*2048 = 8192
    desc_interleaved = {
        "layout": "interleaved_tiles",
        "banks": 1,
        "kt": 1,
        "nt": 4,
        "nt_per_bank": 4,
        "bank_stride_bytes": 8192,
        "tile_bytes": 2048,
        "scale_offset_bytes": 0,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "transforms": ["tap_major"],
    }
    assert card_gguf.expected_bytes(desc_interleaved, card_gguf.CardType.TTIOM_BF16_TILED) == 8192

    # Inconsistent bank_stride_bytes raises ValueError
    bad_desc = dict(desc_bfp8, bank_stride_bytes=2_228_224 + 4096)
    with pytest.raises(ValueError, match="bank_stride_bytes"):
        card_gguf.expected_bytes(bad_desc, card_gguf.CardType.TTIOM_BFP8_B)

    # Matching ne succeeds for 2-D layouts and 3-D slot_pages
    assert card_gguf.expected_bytes(desc_bfp8, card_gguf.CardType.TTIOM_BFP8_B, (2048, 8192)) == 8 * 2_228_224
    assert card_gguf.expected_bytes(desc_bfp4, card_gguf.CardType.TTIOM_BFP4_B, (2048, 512, 256)) == 256 * 589_824
    assert card_gguf.expected_bytes(desc_interleaved, card_gguf.CardType.TTIOM_BF16_TILED, (32, 128)) == 8192

    # Mismatched ne rank or dimensions raise ValueError
    with pytest.raises(ValueError, match="ne"):
        card_gguf.expected_bytes(desc_bfp8, card_gguf.CardType.TTIOM_BFP8_B, (2048, 8192, 1))
    with pytest.raises(ValueError, match="ne"):
        card_gguf.expected_bytes(desc_bfp4, card_gguf.CardType.TTIOM_BFP4_B, (2048, 512))
    with pytest.raises(ValueError, match="ne\\[0\\]"):
        card_gguf.expected_bytes(desc_bfp8, card_gguf.CardType.TTIOM_BFP8_B, (2048 + 32, 8192))
    with pytest.raises(ValueError, match="ne\\[1\\]"):
        card_gguf.expected_bytes(desc_bfp8, card_gguf.CardType.TTIOM_BFP8_B, (2048, 8192 + 32))

    # TTIOM_Q8_CODE_SCALE requires bank_local_nmajor
    bad_q8_layout = {
        "layout": "interleaved_tiles",
        "banks": 1,
        "kt": 2,
        "nt": 2,
        "nt_per_bank": 2,
        "bank_stride_bytes": 4 * 1088,
        "tile_bytes": 1088,
        "scale_offset_bytes": 0,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "transforms": ["transpose_kn"],
    }
    with pytest.raises(ValueError, match="TTIOM_Q8_CODE_SCALE"):
        card_gguf.expected_bytes(bad_q8_layout, card_gguf.CardType.TTIOM_Q8_CODE_SCALE, (64, 64))

    # TTIOM_MXFP4_CODED requires even kt (even when kt*nt is even)
    bad_mxfp4_odd_kt = {
        "layout": "slot_pages",
        "banks": 1,
        "kt": 3,
        "nt": 2,
        "nt_per_bank": 2,
        "bank_stride_bytes": 3 * 1088,
        "tile_bytes": 1088,
        "scale_offset_bytes": 0,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "experts": 4,
        "pages_per_slot": 3,
        "transforms": [],
    }
    with pytest.raises(ValueError, match="even kt"):
        card_gguf.expected_bytes(bad_mxfp4_odd_kt, card_gguf.CardType.TTIOM_MXFP4_CODED, (96, 64, 4))


def test_card_profile_c3_gptq_resolution_and_refusal():
    """c3-gptq refuses missing --hessians unless explicit non-GPTQ --experts is passed."""
    with pytest.raises(ValueError, match=r"(?=.*--hessians)(?=.*--experts bfp4-rtn)"):
        card_profile.resolve_profile("c3-gptq", experts="auto", has_hessians=False)

    with pytest.raises(ValueError, match=r"(?=.*--hessians)(?=.*--experts bfp4-rtn)"):
        card_profile.resolve_profile("c3-gptq", experts="bfp4-gptq", has_hessians=False)

    prof_default = card_profile.resolve_profile("c3-gptq", experts="auto", has_hessians=True)
    assert prof_default.profile_name == "C3-GPTQ-v1"
    assert prof_default.expert_type == card_gguf.CardType.TTIOM_BFP4_B
    assert prof_default.shared_expert_mode == "bf16"
    assert prof_default.shared_expert_dtype == "bf16"
    assert prof_default.shared_expert_type == card_gguf.CardType.TTIOM_BF16_TILED
    assert prof_default.gptq_enabled is True

    prof_q8 = card_profile.resolve_profile("c3-gptq", experts="auto", shared_expert="q8-code", has_hessians=True)
    assert prof_q8.profile_name == "C3-GPTQ-v1"
    assert prof_q8.expert_type == card_gguf.CardType.TTIOM_BFP4_B
    assert prof_q8.shared_expert_mode == "q8-code"
    assert prof_q8.shared_expert_dtype == "q8_code"
    assert prof_q8.shared_expert_type == card_gguf.CardType.TTIOM_Q8_CODE_SCALE
    assert prof_q8.gptq_enabled is True

    prof_rtn = card_profile.resolve_profile("c3-gptq", experts="bfp4-rtn", shared_expert="bf16", has_hessians=False)
    assert prof_rtn.expert_type == card_gguf.CardType.TTIOM_BFP4_B
    assert prof_rtn.shared_expert_type == card_gguf.CardType.TTIOM_BF16_TILED
    assert prof_rtn.gptq_enabled is False


def test_card_profile_json_sha256_and_descriptors():
    """Canonical profile JSON embeds verifiable profile_sha256 and descriptors match expected_bytes."""
    prof = card_profile.resolve_profile("c3-gptq", experts="auto", has_hessians=True)
    raw = card_profile.profile_json(prof)
    parsed = json.loads(raw)
    assert parsed["profile_name"] == "C3-GPTQ-v1"
    assert parsed["shared_expert_dtype"] == "bf16"
    assert parsed["kv_dtype"] == "bfp8_b"
    assert parsed["index_dtype"] == "bfp8_b"
    assert parsed["fp32_parts"] == ["hc", "gdn_state", "qsa_softmax", "router"]
    assert card_profile.verify_profile_sha256(parsed)

    corrupted = dict(parsed, kv_dtype="bf16")
    assert not card_profile.verify_profile_sha256(corrupted)

    # Descriptor helpers produce valid descriptors matching expected_bytes
    d_bl = card_profile.make_bank_local_descriptor(
        card_gguf.CardType.TTIOM_BFP8_B, 256, 160, banks=8, transforms=("transpose_kn", "hc_down_inject_fused")
    )
    assert d_bl["kt"] == 8 and d_bl["nt"] == 5 and d_bl["nt_per_bank"] == 1
    assert card_gguf.expected_bytes(d_bl, card_gguf.CardType.TTIOM_BFP8_B) == 8 * 12288

    d_q8 = card_profile.make_bank_local_descriptor(
        card_gguf.CardType.TTIOM_Q8_CODE_SCALE, 64, 64, banks=8, transforms=("transpose_kn",)
    )
    assert d_q8["scale_offset_bytes"] == 4096
    assert d_q8["bank_stride_bytes"] == 8192
    assert card_gguf.expected_bytes(d_q8, card_gguf.CardType.TTIOM_Q8_CODE_SCALE) == 8 * 8192

    d_slot = card_profile.make_slot_pages_descriptor(
        card_gguf.CardType.TTIOM_BFP4_B, 64, 64, 4, transforms=("transpose_kn",)
    )
    assert card_gguf.expected_bytes(d_slot, card_gguf.CardType.TTIOM_BFP4_B) == 4 * 4 * 576


def _ref_detile_nfaces(tiles_kt_nt: np.ndarray, kt: int, nt: int, dtype) -> np.ndarray:
    """Independent scalar-indexed TILED_NFACES inverse: [kt, nt, 4*256*elem] -> [kt*32, nt*32]."""
    out = np.zeros((kt * 32, nt * 32), dtype=dtype)
    elem_bytes = np.dtype(dtype).itemsize
    for tr in range(kt):
        for tc in range(nt):
            tile = np.frombuffer(tiles_kt_nt[tr, tc].tobytes(), dtype=dtype)
            for i in range(32):
                for j in range(32):
                    f = 2 * (i // 16) + (j // 16)
                    fr, fc = i % 16, j % 16
                    out[tr * 32 + i, tc * 32 + j] = tile[256 * f + 16 * fr + fc]
    assert elem_bytes in (2, 4)
    return out


def _ref_unstripe_bank_local(raw: bytes, kt: int, nt: int, tile_bytes: int, banks: int = 8) -> np.ndarray:
    """Independent reference unstriper for bank_local_nmajor."""
    nt_per_bank = (nt + banks - 1) // banks
    stride = card_gguf.align_up(kt * nt_per_bank * tile_bytes, 4096)
    assert len(raw) == banks * stride
    out = np.zeros((kt, nt, tile_bytes), dtype=np.uint8)
    for b in range(banks):
        valid_n, out_base = card_pack.bank_n_range(nt, banks, b)
        bank_slice = raw[b * stride : b * stride + kt * nt_per_bank * tile_bytes]
        bank_tiles = np.frombuffer(bank_slice, dtype=np.uint8).reshape(nt_per_bank, kt, tile_bytes)
        for nl in range(nt_per_bank):
            if nl < valid_n:
                out[:, out_base + nl, :] = bank_tiles[nl]
            else:
                assert not bank_tiles[nl].any(), f"non-zero trailing pad tile at bank={b} nl={nl}"
    return out


def _ref_decode_mxfp4_coded(coded: bytes, n: int, k: int) -> torch.Tensor:
    """Independent scalar Coded Form page decoder: [n/32, k/64, 1088] -> [n, k] float32."""
    rt, ct = n // 32, k // 32
    assert len(coded) == rt * (ct // 2) * 1088
    unremap = [0, 1, 2, 3, 4, 6, 5, 7, 0, 9, 10, 11, 12, 14, 13, 15]
    e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    pages = np.frombuffer(coded, dtype=np.uint8).reshape(rt, ct // 2, 1088)
    out = np.zeros((n, k), dtype=np.float32)
    for tr in range(rt):
        for pc in range(ct // 2):
            page = pages[tr, pc]
            for half, (nib_off, exp_off) in enumerate(((0, 512), (576, 544))):
                tc = 2 * pc + half
                for i in range(32):
                    scale = float(2.0 ** (int(page[exp_off + i]) - 1 - 127))
                    for j in range(32):
                        f = 2 * (i // 16) + (j // 16)
                        fr, fc = i % 16, j % 16
                        byte_val = int(page[nib_off + 128 * f + 8 * fr + (fc // 2)])
                        raw_nib = (byte_val >> 4) & 0x0F if (fc & 1) else (byte_val & 0x0F)
                        nib = unremap[raw_nib]
                        mag = e2m1[nib & 0x7]
                        out[tr * 32 + i, tc * 32 + j] = (-mag if (nib & 0x8) else mag) * scale
    return torch.from_numpy(out)


def test_card_pack_bf16_and_f32_tiles_and_striping_parity():
    """BF16/F32 TILED_NFACES + 8-bank striping with nt % 8 != 0 round-trip with 0 bit difference."""
    rng = np.random.default_rng(7)
    # 64 x 160 -> kt=2, nt=5 (nt % 8 != 0 exercises zero-padded trailing bank columns)
    f32 = rng.standard_normal((64, 160)).astype(np.float32)
    f32[0, 0] = np.float32(-0.0)
    bf16_u16 = (f32.view("<u4") >> 16).astype("<u2")
    bf16_u16[0, 1] = 0x8000  # -0 in bf16

    tiles_bf16 = card_pack.encode_bf16_tiles(bf16_u16)
    assert tiles_bf16.shape == (2, 5, 2048)
    striped_bf16 = card_pack.stripe_bank_local_nmajor(tiles_bf16, banks=8)
    recovered_tiles = _ref_unstripe_bank_local(striped_bf16, kt=2, nt=5, tile_bytes=2048, banks=8)
    recovered_bf16 = _ref_detile_nfaces(recovered_tiles, kt=2, nt=5, dtype="<u2")
    want_bf16 = bf16_u16.copy()
    want_bf16[want_bf16 == 0x8000] = 0
    assert np.array_equal(recovered_bf16, want_bf16)

    tiles_f32 = card_pack.encode_f32_tiles(f32)
    assert tiles_f32.shape == (2, 5, 4096)
    recovered_f32 = _ref_detile_nfaces(tiles_f32, kt=2, nt=5, dtype="<u4")
    want_f32 = f32.view("<u4").copy()
    want_f32[want_f32 == 0x80000000] = 0
    assert np.array_equal(recovered_f32, want_f32)


def test_card_pack_bfp8_and_q8_code_scale_and_mxfp4_coded():
    """BFP8_B, Q8_CODE_SCALE, and MXFP4_CODED packers match independent reference decoders."""
    g = torch.Generator().manual_seed(11)
    # BFP8_B on 64 x 160 (nt=5, non-multiple of 8)
    w_f32 = torch.randn(64, 160, generator=g) * 0.25
    w_f32[0, :16] = 0.0  # zero group
    tiles_bfp8 = card_pack.encode_bfp8_tiles(w_f32)
    assert tiles_bfp8.shape == (2, 5, 1088)
    # No -0 (0x80) in sign-mag bytes
    assert not (tiles_bfp8[..., 64:] == 0x80).any()
    striped = card_pack.stripe_bank_local_nmajor(tiles_bfp8, banks=8)
    unstriped = _ref_unstripe_bank_local(striped, kt=2, nt=5, tile_bytes=1088, banks=8)
    # Decode tile (0, 0) via independent rtn.decode_bfp8
    t0 = torch.from_numpy(unstriped[0, 0].copy())
    exp0 = t0[:64].reshape(4, 16)
    sm0 = t0[64:].reshape(4, 16, 16)
    dec0 = rtn.decode_bfp8(exp0, sm0.reshape(4, 256)).reshape(2, 2, 16, 16).permute(0, 2, 1, 3).reshape(32, 32)
    # Compare against rtn.bfp8 applied directly to face rows of w_f32[:32, :32]
    want_faces = w_f32[:32, :32].reshape(2, 16, 2, 16).permute(0, 2, 1, 3).reshape(4, 16, 16)
    want_e, want_sm = rtn.bfp8(want_faces)
    want_dec0 = rtn.decode_bfp8(want_e, want_sm).reshape(2, 2, 16, 16).permute(0, 2, 1, 3).reshape(32, 32)
    assert torch.equal(dec0, want_dec0)

    # Q8_CODE_SCALE on 64 x 64 (kt=2, nt=2, banks=8 -> nt_per_bank=1)
    w_bf16 = (torch.randn(64, 64, generator=g) * 0.5).bfloat16()
    w_bf16[:32, 0] = 0.0  # zero column -> scale 0
    w_bf16_u16 = w_bf16.view(torch.uint16).numpy().astype("<u2")
    raw_q8 = card_pack.pack_q8_code_scale_bank_local(w_bf16_u16, banks=8)
    desc_q8 = card_profile.make_bank_local_descriptor(card_gguf.CardType.TTIOM_Q8_CODE_SCALE, 64, 64, banks=8)
    assert len(raw_q8) == card_gguf.expected_bytes(desc_q8, card_gguf.CardType.TTIOM_Q8_CODE_SCALE)
    # Verify bank 0 (holds nt=0) scale strip and code tile against q8_code_matmul/pack.cpp formula
    bank0 = raw_q8[: desc_q8["bank_stride_bytes"]]
    code0 = np.frombuffer(bank0[: 2 * 1088], dtype=np.uint8).reshape(2, 1088)
    scale0 = np.frombuffer(
        bank0[desc_q8["scale_offset_bytes"] : desc_q8["scale_offset_bytes"] + 2 * 64], dtype="<u2"
    ).reshape(2, 32)
    # Column 0 of tile (k=0, n=0) is all zero -> scale 0
    assert scale0[0, 0] == 0
    # Column 1 of tile (k=0, n=0): check exact binary16 scale and rint codes
    col1_f32 = w_bf16[:32, 1].float().numpy()
    want_d = np.float32(np.abs(col1_f32).max() / 127.0).astype(np.float16)
    assert scale0[0, 1] == want_d.view("<u2")
    want_q = np.clip(np.rint(col1_f32 / want_d.astype(np.float32)), -127, 127).astype(np.int8)
    # Decode col 1 from code0[0]
    got_q = []
    for i in range(32):
        f = 2 * (i // 16) + (1 // 16)
        fr, fc = i % 16, 1 % 16
        e_b = int(code0[0, 16 * f + fr])
        b_v = int(code0[0, 64 + 256 * f + 16 * fr + fc])
        assert e_b in (0, 133)
        mag = b_v & 0x7F
        got_q.append(0 if e_b == 0 else (-mag if (b_v & 0x80) else mag))
    assert np.array_equal(np.array(got_q, dtype=np.int8), want_q)

    # MXFP4_CODED on [64, 64] -> 2 pages * 1088 B = 2176 B
    w_mx = torch.randn(64, 64, generator=g) * 0.2
    coded = card_pack.encode_mxfp4_coded_matrix(w_mx)
    assert len(coded) == 2 * 1088
    pages = np.frombuffer(coded, dtype=np.uint8).reshape(2, 1088)
    exps = pages[:, 512:576]
    assert (exps >= rtn.S_MIN + 1).all() and (exps <= rtn.S_MAX + 1).all()
    nibs = np.concatenate([pages[:, :512], pages[:, 576:]], axis=1)
    assert not ((nibs & 0x0F) == 0x8).any() and not (((nibs >> 4) & 0x0F) == 0x8).any()
    got_mx_dec = _ref_decode_mxfp4_coded(coded, 64, 64)
    want_mx_dec = rtn.decode_mxfp4(*rtn.mxfp4(w_mx))
    assert torch.equal(got_mx_dec, want_mx_dec)

    # pack_routed_expert_matrix refuses gptq_enabled=True without a Hessian
    with pytest.raises(ValueError, match="Hessian"):
        card_pack.pack_routed_expert_matrix(
            w_mx,
            expert_type=card_gguf.CardType.TTIOM_BFP4_B,
            gptq_enabled=True,
            hessian=None,
            name="blk.0.ffn_gate_exps.weight[0]",
        )


def test_card_pack_baked_transforms():
    """Verify tt_rope, hc_down_inject_fused, and tap_major transforms against hand-checked indices."""
    # tt_rope on 1 head of head_dim=8, head_stride=16 (q + gate), rotary_dim=4
    # non_rot = 4: rows 0..3 <- 4..7; rotary pairs: 4 <- 0, 5 <- 2, 6 <- 1, 7 <- 3; gate rows 8..15 unchanged
    w = np.arange(16 * 2, dtype=np.float32).reshape(16, 2)
    got = card_pack.tt_rope_permute_rows(w, n_heads=1, head_dim=8, head_stride=16, rotary_dim=4)
    want_order = [4, 5, 6, 7, 0, 2, 1, 3, 8, 9, 10, 11, 12, 13, 14, 15]
    assert np.array_equal(got, w[want_order])

    # hc_down_inject_fused: down [32, 64] + inject [4, 64] -> [32 + 4*32, 64] = [160, 64]
    down = np.arange(32 * 64, dtype=np.uint16).reshape(32, 64)
    inject = (np.arange(4 * 64, dtype=np.uint16) + 10000).reshape(4, 64)
    fused = card_pack.fuse_hc_down_inject(down, inject)
    assert fused.shape == (160, 64)
    assert np.array_equal(fused[:32], down)
    for idx in range(4):
        assert np.array_equal(fused[32 + 32 * idx], inject[idx])
        assert not fused[32 + 32 * idx + 1 : 32 + 32 * (idx + 1)].any()

    # tap_major: [C=8, 1, T=4] -> [4, 8]
    conv = np.arange(32, dtype=np.float32).reshape(8, 1, 4)
    tm = card_pack.conv1d_tap_major(conv)
    assert tm.shape == (4, 8)
    assert np.array_equal(tm, conv[:, 0, :].T)


@pytest.fixture(scope="module")
def mini_hf_with_stats(mini_checkpoint, tmp_path_factory):
    """Shared MiniShape HF checkpoint + synthetic expert stats for Card File tests."""
    stats_dir = tmp_path_factory.mktemp("card_stats")
    testing.write_expert_stats(stats_dir, shape=testing.DEFAULT_SHAPE, seed=0)
    return mini_checkpoint, stats_dir


@pytest.fixture(scope="module")
def built_card_primary(mini_hf_with_stats, tmp_path_factory):
    """Build single-file (with Drafter) and no-drafter Card Files once for the module."""
    ckpt_dir, stats_dir = mini_hf_with_stats
    root = tmp_path_factory.mktemp("built_card_primary")
    out: dict[str, object] = {}
    with testing.pinned(ckpt_dir):
        out["single"] = card.build_card(
            ckpt_dir,
            root / "mini-c3.card.gguf",
            profile="c3-gptq",
            hessians_dir=stats_dir,
            jobs=1,
        )
        out["no_drafter"] = card.build_card(
            ckpt_dir,
            root / "mini-nodraft.card.gguf",
            profile="c3-gptq",
            hessians_dir=stats_dir,
            include_drafter=False,
            jobs=1,
        )
    return out


@pytest.fixture(scope="module")
def built_card_variants(mini_hf_with_stats, tmp_path_factory):
    """Build sharded and q8-code-shared Card File variants once for the module."""
    ckpt_dir, stats_dir = mini_hf_with_stats
    root = tmp_path_factory.mktemp("built_card_variants")
    out: dict[str, object] = {}
    with testing.pinned(ckpt_dir):
        out["sharded"] = card.build_card(
            ckpt_dir,
            root / "sharded" / "mini-c3.card.gguf",
            profile="c3-gptq",
            hessians_dir=stats_dir,
            split_max_size=256 * 1024,
            jobs=1,
        )
        out["shared_q8"] = card.build_card(
            ckpt_dir,
            root / "mini-q8sh.card.gguf",
            profile="c3-gptq",
            experts="bfp4-rtn",
            shared_expert="q8-code",
            include_drafter=False,
            jobs=1,
        )
    return out


def test_card_hf_single_sharded_and_drafter_alignment(built_card_primary, built_card_variants):
    """AC 1 & AC 5: single/sharded & with/without Drafter produce aligned GGUF v3 with valid ttiom.card.*."""
    single_path = built_card_primary["single"][0]
    hdr = card_gguf.read_gguf_header(single_path)
    assert hdr.version == 3
    assert hdr.alignment == 4096
    assert hdr.is_card_file()
    assert hdr.kv_value("qwen4exp.nextn_predict_layers") == 1
    assert any(t.name.startswith(f"blk.{testing.DEFAULT_SHAPE.layers}.") for t in hdr.tensors)
    assert all(t.data_offset % 4096 == 0 for t in hdr.tensors)

    # Shard 0 carries all 5 ttiom.card.* keys; profile_sha256 matches; descriptors match payload bytes
    for key in card_profile.REQUIRED_CARD_KEYS:
        assert key in hdr.kvs
    assert hdr.kv_value("ttiom.card.layout_version") == 2
    prof = json.loads(hdr.kv_value("ttiom.card.profile"))
    assert card_profile.verify_profile_sha256(prof)
    dev = json.loads(hdr.kv_value("ttiom.card.device"))
    assert dev == card_profile.BLACKHOLE_P150A_DEVICE
    src = json.loads(hdr.kv_value("ttiom.card.source"))
    assert src["source_format"] == "hf_bf16"
    assert src["gptq"]["enabled"] is True
    assert src["gptq"]["damp"] == 1.0
    assert src["gptq"]["exp_search"] == -1
    descs = json.loads(hdr.kv_value("ttiom.card.tensors"))
    private_names = {t.name for t in hdr.tensors if card_gguf.is_card_type(t.type_id)}
    assert set(descs.keys()) == private_names
    for idx, t in enumerate(hdr.tensors):
        if card_gguf.is_card_type(t.type_id):
            exp_b = card_gguf.expected_bytes(descs[t.name], t.type_id, t.ne)
            next_off = hdr.tensors[idx + 1].data_offset if idx + 1 < len(hdr.tensors) else hdr.file_size
            assert card_gguf.align_up(exp_b, 4096) == next_off - t.data_offset

    # Multi-shard: ttiom.card.* on shard 0 only, every tensor 4 KiB-aligned
    shards = built_card_variants["sharded"]
    assert len(shards) > 1
    for i, sp in enumerate(shards):
        sh = card_gguf.read_gguf_header(sp)
        assert sh.alignment == 4096
        assert all(t.data_offset % 4096 == 0 for t in sh.tensors)
        for key in card_profile.REQUIRED_CARD_KEYS:
            if i == 0:
                assert key in sh.kvs
            else:
                assert key not in sh.kvs

    # No-drafter: no nextn_predict_layers and no blk.4.* tensors
    nd = card_gguf.read_gguf_header(built_card_primary["no_drafter"][0])
    assert "qwen4exp.nextn_predict_layers" not in nd.kvs
    assert nd.kv_value("qwen4exp.block_count") == testing.DEFAULT_SHAPE.layers
    assert not any(t.name.startswith(f"blk.{testing.DEFAULT_SHAPE.layers}.") for t in nd.tensors)


def test_card_hf_c3_gptq_type_assignment_and_shared_q8_override(built_card_primary, built_card_variants):
    """AC 2: exact uint32 private type IDs match C3-GPTQ-v1 (BF16 shared_expert) and --shared-expert q8-code."""
    hdr = card_gguf.read_gguf_header(built_card_primary["single"][0])
    by_name = {t.name: t for t in hdr.tensors}

    # Routed experts -> TTIOM_BFP4_B (0x8001)
    assert by_name["blk.0.ffn_gate_exps.weight"].type_id == 0x8001
    assert by_name["blk.0.ffn_up_exps.weight"].type_id == 0x8001
    assert by_name["blk.0.ffn_down_exps.weight"].type_id == 0x8001
    # Shared expert -> TTIOM_BF16_TILED (0x8004) by default under C3-GPTQ-v1
    assert by_name["blk.0.ffn_gate_shexp.weight"].type_id == 0x8004
    assert by_name["blk.0.ffn_up_shexp.weight"].type_id == 0x8004
    assert by_name["blk.0.ffn_down_shexp.weight"].type_id == 0x8004
    prof = json.loads(hdr.kv_value("ttiom.card.profile"))
    assert prof["shared_expert_dtype"] == "bf16"
    # Bulk dense + lm_head -> TTIOM_BFP8_B (0x8000)
    for name in (
        "output.weight",
        "output_hc_down.weight",
        "blk.0.hc_attn_down_inject.weight",
        "blk.0.attn_qkv.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.3.attn_v.weight",
        "blk.3.attn_output.weight",
        "blk.1.ple_kv.weight",
    ):
        assert by_name[name].type_id == 0x8000, name
    assert "blk.1.ple_key.weight" not in by_name
    assert "blk.1.ple_value.weight" not in by_name
    descs = json.loads(hdr.kv_value("ttiom.card.tensors"))
    assert descs["output.weight"]["layout"] == "interleaved_tiles"
    assert descs["output_hc_down.weight"]["layout"] == "fused_gr_down"
    assert descs["blk.0.hc_attn_down_inject.weight"]["layout"] == "fused_gr_down"
    assert descs[f"blk.{testing.DEFAULT_SHAPE.layers}.nextn.hc_head_down.weight"]["layout"] == "fused_gr_down"
    assert descs["blk.3.indexer.index_qk_proj.weight"]["layout"] == "bank_local_nmajor"
    assert descs["blk.1.ple_kv.weight"]["layout"] == "interleaved_tiles"
    # Small sensitive dense + conv1d -> TTIOM_BF16_TILED (0x8004)
    for name in (
        "blk.0.ssm_beta.weight",
        "blk.0.ssm_alpha.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.1.ple_conv1d.weight",
        "blk.3.indexer.index_qk_proj.weight",
    ):
        assert by_name[name].type_id == 0x8004, name
    # Standard GGUF types kept unchanged
    assert by_name["token_embd.weight"].type_id == int(QT.BF16)
    assert by_name["per_layer_token_embd.weight"].type_id == int(QT.Q8_0)
    assert by_name["blk.0.ffn_gate_inp.weight"].type_id == int(QT.BF16)
    assert by_name["blk.0.ffn_gate_inp_shexp.weight"].type_id == int(QT.F32)
    assert by_name["blk.0.hc_attn_norm.weight"].type_id == int(QT.F32)
    assert by_name["blk.0.ssm_dt.bias"].type_id == int(QT.F32)
    assert by_name["blk.0.ssm_a"].type_id == int(QT.F32)

    # --shared-expert q8-code + --experts bfp4-rtn
    hdr_q8 = card_gguf.read_gguf_header(built_card_variants["shared_q8"][0])
    by_name_q8 = {t.name: t for t in hdr_q8.tensors}
    assert by_name_q8["blk.0.ffn_gate_shexp.weight"].type_id == 0x8003
    assert by_name_q8["blk.0.ffn_up_shexp.weight"].type_id == 0x8003
    assert by_name_q8["blk.0.ffn_down_shexp.weight"].type_id == 0x8003
    prof_q8 = json.loads(hdr_q8.kv_value("ttiom.card.profile"))
    assert prof_q8["shared_expert_dtype"] == "q8_code"
    src_q8 = json.loads(hdr_q8.kv_value("ttiom.card.source"))
    assert src_q8["gptq"]["enabled"] is False


def test_card_hf_cli_refuses_missing_hessians_and_accepts_bfp4_rtn(mini_hf_with_stats, tmp_path, capsys):
    """AC 3: CLI refuses missing --hessians under c3-gptq and accepts --experts bfp4-rtn."""
    ckpt_dir, _ = mini_hf_with_stats
    out_path = tmp_path / "refused.card.gguf"
    with testing.pinned(ckpt_dir):
        rc = cli.main(["card", "--from", str(ckpt_dir), "--profile", "c3-gptq", "--out", str(out_path)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "--hessians" in err
    assert "--experts bfp4-rtn" in err
    assert not out_path.exists()

    ok_path = tmp_path / "rtn.card.gguf"
    with testing.pinned(ckpt_dir):
        rc2 = cli.main(
            [
                "card",
                "--from",
                str(ckpt_dir),
                "--profile",
                "c3-gptq",
                "--experts",
                "bfp4-rtn",
                "--no-drafter",
                "--out",
                str(ok_path),
            ]
        )
    assert rc2 == 0
    hdr = card_gguf.read_gguf_header(ok_path)
    src = json.loads(hdr.kv_value("ttiom.card.source"))
    assert src["gptq"]["enabled"] is False


def test_card_hf_end_to_end_transform_parity_against_source(mini_hf_with_stats, built_card_primary):
    """AC 4: end-to-end baked transforms in the built Card File match source HF tensors."""
    ckpt_dir, stats_dir = mini_hf_with_stats
    ckpt = Checkpoint(ckpt_dir)
    cfg = rules.load_config(ckpt_dir)
    expert_stats = stats.open(stats_dir, cfg.shape_dict())
    card_path = built_card_primary["single"][0]
    hdr = card_gguf.read_gguf_header(card_path)
    descs = json.loads(hdr.kv_value("ttiom.card.tensors"))
    by_name = {t.name: t for t in hdr.tensors}
    s = testing.DEFAULT_SHAPE

    def read_payload(name: str) -> bytes:
        t = by_name[name]
        nbytes = card_gguf.expected_bytes(descs[name], t.type_id, t.ne)
        with open(card_path, "rb") as f:
            f.seek(t.data_offset)
            return f.read(nbytes)

    def ref_bfp8_tiles_from_bf16_kn(w_kn_u16: np.ndarray) -> np.ndarray:
        f32 = torch.from_numpy((w_kn_u16.astype("<u4") << np.uint32(16)).view("<f4").copy())
        kt, nt = f32.shape[0] // 32, f32.shape[1] // 32
        faces = f32.reshape(kt, 2, 16, nt, 2, 16).permute(0, 3, 1, 4, 2, 5).reshape(kt, nt, 4, 16, 16)
        exp, sm = rtn.bfp8(faces)
        return torch.cat([exp.reshape(kt, nt, 64), sm.reshape(kt, nt, 1024)], dim=-1).numpy()

    # 1. blk.3.indexer.index_qk_proj.weight (TTIOM_BF16_TILED, bank_local_nmajor, transpose_kn + tt_rope)
    name = "blk.3.indexer.index_qk_proj.weight"
    d = descs[name]
    assert d["layout"] == "bank_local_nmajor"
    assert d["transforms"] == ["transpose_kn", "tt_rope"]
    raw = read_payload(name)
    tiles = _ref_unstripe_bank_local(raw, kt=d["kt"], nt=d["nt"], tile_bytes=2048, banks=8)
    got_kn = _ref_detile_nfaces(tiles, d["kt"], d["nt"], dtype="<u2")
    src_nk = np.frombuffer(
        ckpt.read("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"), dtype="<u2"
    ).reshape((s.index_heads + 1) * s.index_head_dim, s.hidden)
    rope_r = int(round(s.head_dim * 0.25))
    want_nk = card_pack.tt_rope_permute_rows(
        src_nk, n_heads=s.index_heads + 1, head_dim=s.index_head_dim, head_stride=s.index_head_dim, rotary_dim=rope_r
    )
    want_kn = want_nk.T.copy()
    want_kn[want_kn == 0x8000] = 0
    assert np.array_equal(got_kn[: s.hidden, : want_kn.shape[1]], want_kn)

    # 1b. blk.3.attn_q.weight & blk.3.attn_k.weight (TTIOM_BFP8_B, bank_local_nmajor, transpose_kn + tt_rope)
    for card_name, hf_name, n_heads, head_stride in (
        ("blk.3.attn_q.weight", "model.language_model.layers.3.self_attn.q_proj.weight", s.heads, 2 * s.head_dim),
        ("blk.3.attn_k.weight", "model.language_model.layers.3.self_attn.k_proj.weight", s.kv_heads, s.head_dim),
    ):
        d_qk = descs[card_name]
        assert d_qk["transforms"] == ["transpose_kn", "tt_rope"]
        unstriped_qk = _ref_unstripe_bank_local(
            read_payload(card_name), kt=d_qk["kt"], nt=d_qk["nt"], tile_bytes=1088, banks=8
        )
        src_qk = np.frombuffer(ckpt.read(hf_name), dtype="<u2").reshape(n_heads * head_stride, s.hidden)
        want_qk_kn = card_pack.tt_rope_permute_rows(
            src_qk, n_heads=n_heads, head_dim=s.head_dim, head_stride=head_stride, rotary_dim=rope_r
        ).T
        assert np.array_equal(unstriped_qk, ref_bfp8_tiles_from_bf16_kn(want_qk_kn))

    # 2. blk.0.ssm_conv1d.weight (TTIOM_BF16_TILED, interleaved, tap_major + gdn_v_grouped)
    name = "blk.0.ssm_conv1d.weight"
    d = descs[name]
    assert d["transforms"] == ["tap_major", "gdn_v_grouped"]
    raw = read_payload(name)
    tiles = np.frombuffer(raw, dtype=np.uint8).reshape(d["kt"], d["nt"], 2048)
    got_conv = _ref_detile_nfaces(tiles, d["kt"], d["nt"], dtype="<u2")
    src_conv = np.frombuffer(ckpt.read("model.language_model.layers.0.linear_attn.conv1d.weight"), dtype="<u2").reshape(
        -1, 4
    )
    want_conv = src_conv.T.copy()
    want_conv[want_conv == 0x8000] = 0
    assert np.array_equal(got_conv[:4, : want_conv.shape[1]], want_conv)

    # 3. blk.0.hc_attn_down_inject.weight (TTIOM_BFP8_B, fused_gr_down, packed + 0.25x scaled)
    def _ref_unstripe_fused_gr_down(raw_bytes: bytes, *, kt: int, nt: int, tile_bytes: int, banks: int) -> np.ndarray:
        kt_pb = kt // banks
        stride = card_gguf.align_up(nt * kt_pb * tile_bytes, card_gguf.ALIGNMENT)
        out_t = np.zeros((kt, nt, tile_bytes), dtype=np.uint8)
        for b in range(banks):
            chunk = np.frombuffer(raw_bytes, dtype=np.uint8, count=nt * kt_pb * tile_bytes, offset=b * stride)
            out_t[b * kt_pb : (b + 1) * kt_pb, :, :] = chunk.reshape(nt, kt_pb, tile_bytes).transpose(1, 0, 2)
        return out_t

    name = "blk.0.hc_attn_down_inject.weight"
    d = descs[name]
    assert d["layout"] == "fused_gr_down"
    assert d["transforms"] == ["transpose_kn", "hc_down_inject_fused", "scale_0.25"]
    assert d["nt"] == card_gguf.align_up(s.hc_lowrank + s.hc_count, 32) // 32
    raw = read_payload(name)
    unstriped = _ref_unstripe_fused_gr_down(raw, kt=d["kt"], nt=d["nt"], tile_bytes=1088, banks=8)
    src_down = np.frombuffer(
        ckpt.read("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"), dtype="<u2"
    ).reshape(s.hc_lowrank, s.hc_count * s.hidden)
    src_inj = np.frombuffer(
        ckpt.read("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"), dtype="<u2"
    ).reshape(s.hc_count, s.hc_count * s.hidden)
    fused_kn = card_pack.fuse_hc_down_inject_packed(src_down, src_inj).T
    fused_f32 = (fused_kn.astype("<u4") << np.uint32(16)).view("<f4") * np.float32(0.25)
    assert np.array_equal(unstriped, card_pack.encode_bfp8_tiles(fused_f32))

    # 3b. blk.1.ple_kv.weight (TTIOM_BFP8_B, interleaved_tiles, concatenated ple_key + ple_value)
    name = "blk.1.ple_kv.weight"
    d = descs[name]
    assert d["layout"] == "interleaved_tiles"
    assert d["transforms"] == ["transpose_kn", "ple_kv_fused"]
    raw = read_payload(name)
    src_pk = np.frombuffer(ckpt.read("model.language_model.layers.1.ple.key_proj.weight"), dtype="<u2").reshape(
        s.hc_count * s.hidden, s.hidden
    )
    src_pv = np.frombuffer(ckpt.read("model.language_model.layers.1.ple.value_proj.weight"), dtype="<u2").reshape(
        s.hidden, s.hidden
    )
    want_pkv = np.concatenate([src_pk, src_pv], axis=0).T
    assert np.array_equal(
        np.frombuffer(raw, dtype=np.uint8).reshape(d["kt"], d["nt"], 1088),
        ref_bfp8_tiles_from_bf16_kn(want_pkv),
    )

    # 4. blk.0.ffn_gate_exps.weight (TTIOM_BFP4_B, slot_pages) matches bfp4_gptq with Hessian
    name = "blk.0.ffn_gate_exps.weight"
    d = descs[name]
    raw = read_payload(name)
    slot_bytes = d["bank_stride_bytes"]
    src_e0_raw = ckpt.read(
        "model.language_model.layers.0.mlp.experts.gate_up_proj", rows=range(0, s.intermediate), at=(0,)
    )
    src_e0 = (
        torch.from_numpy(np.frombuffer(src_e0_raw, dtype="<u2").copy())
        .view(torch.bfloat16)
        .reshape(s.intermediate, s.hidden)
        .float()
    )
    want_e0 = bfp4_gptq.quantize_expert_bfp4_gptq(
        src_e0, expert_stats.hessian(0, 0, "gate_up"), damp_frac=1.0, exp_search=True, n_major=True
    )
    assert raw[:slot_bytes] == want_e0.tiles
    dec_e0 = bfp4_gptq.decode_kn_bfp4_tiles_to_nk(raw[:slot_bytes], s.intermediate, s.hidden, n_major=True)
    want_dec_e0 = bfp4_gptq.decode_kn_bfp4_tiles_to_nk(want_e0.tiles, s.intermediate, s.hidden, n_major=True)
    assert torch.equal(dec_e0, want_dec_e0)

    # 4b. Drafter blk.4.ffn_gate_exps.weight uses RTN (no Hessian for MTP)
    d_name = f"blk.{s.layers}.ffn_gate_exps.weight"
    d_desc = descs[d_name]
    d_raw = read_payload(d_name)
    d_slot_bytes = d_desc["bank_stride_bytes"]
    src_d0_raw = ckpt.read("mtp.layers.0.mlp.experts.gate_up_proj", rows=range(0, s.intermediate), at=(0,))
    src_d0 = (
        torch.from_numpy(np.frombuffer(src_d0_raw, dtype="<u2").copy())
        .view(torch.bfloat16)
        .reshape(s.intermediate, s.hidden)
        .float()
    )
    want_d0 = bfp4_gptq.quantize_expert_bfp4_gptq(src_d0, None, damp_frac=1.0, exp_search=True, n_major=True)
    assert d_raw[:d_slot_bytes] == want_d0.tiles


def test_card_hf_resumable_journal_and_restart(mini_hf_with_stats, built_card_primary, tmp_path):
    """AC 6: mid-build interruption + torn journal resumes byte-identically; option change requires --restart."""
    ckpt_dir, stats_dir = mini_hf_with_stats
    ref_path = built_card_primary["no_drafter"][0]
    out_path = tmp_path / "resumed.card.gguf"

    # Build plan and simulate partial progress (header + first 3 tensors + torn line)
    with testing.pinned(ckpt_dir):
        src = card_plan.HfCardSource(ckpt_dir)
        p = card_plan.make_card_plan(
            src,
            out_path,
            profile="c3-gptq",
            hessians_dir=stats_dir,
            include_drafter=False,
        )
        jpath = card.card_journal_path(out_path)
        sh = p.shards[0]
        header_tensors = [(t.spec.name, t.spec.type_id, t.spec.ne, t.spec.nbytes) for t in sh.tensors]
        card_gguf.write_card_header(sh.path, sh.kvs, header_tensors)
        lines: list[journal.Header | journal.Tensor] = [journal.Header(sh.path.name)]
        for t in sh.tensors[:3]:
            dig = card.write_card_tensor(src, p, sh.path, t.spec, t.offset)
            lines.append(journal.Tensor(sh.path.name, t.index, t.spec.name, dig))
        journal.rewrite(jpath, p.plan_hash, lines)
        with open(jpath, "ab") as f:
            f.write(b"T partial_torn_line_without_newline")

        # Changing --shared-expert on incomplete journal fails cleanly without --restart
        with pytest.raises(card.CardBuildError, match="plan hash mismatch"):
            card.build_card(
                ckpt_dir,
                out_path,
                profile="c3-gptq",
                hessians_dir=stats_dir,
                shared_expert="q8-code",
                include_drafter=False,
                jobs=1,
            )

        # Resuming with matching options completes and matches uninterrupted build byte-for-byte
        card.build_card(
            ckpt_dir,
            out_path,
            profile="c3-gptq",
            hessians_dir=stats_dir,
            include_drafter=False,
            jobs=2,
        )
        assert not jpath.exists()
        assert out_path.read_bytes() == ref_path.read_bytes()

        # Rebuilding with different options + --restart succeeds
        card.build_card(
            ckpt_dir,
            out_path,
            profile="c3-gptq",
            hessians_dir=stats_dir,
            shared_expert="q8-code",
            include_drafter=False,
            jobs=1,
            restart=True,
        )
        hdr = card_gguf.read_gguf_header(out_path)
        assert next(t for t in hdr.tensors if t.name == "blk.0.ffn_gate_shexp.weight").type_id == 0x8003


def test_card_hf_write_mini_card_file_helper_and_alt_expert_modes(mini_hf_with_stats, tmp_path):
    """AC 8: testing.write_mini_card_file helper builds verifiable Card Files including mxfp4-coded/bfp8."""
    from ttiom.convert import verify

    ckpt_dir, _ = mini_hf_with_stats
    p_mx = testing.write_mini_card_file(
        tmp_path / "mini-mxfp4.card.gguf",
        checkpoint_dir=ckpt_dir,
        experts="mxfp4-coded",
        include_drafter=False,
    )[0]
    hdr_mx = card_gguf.read_gguf_header(p_mx)
    assert next(t for t in hdr_mx.tensors if t.name == "blk.0.ffn_gate_exps.weight").type_id == 0x8002
    assert verify.verify(p_mx).shard_count == 1

    p_bfp8 = testing.write_mini_card_file(
        tmp_path / "mini-bfp8.card.gguf",
        checkpoint_dir=ckpt_dir,
        experts="bfp8",
        include_drafter=False,
    )[0]
    hdr_bfp8 = card_gguf.read_gguf_header(p_bfp8)
    assert next(t for t in hdr_bfp8.tensors if t.name == "blk.0.ffn_gate_exps.weight").type_id == 0x8000
    assert verify.verify(p_bfp8).shard_count == 1
