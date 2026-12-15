# SPDX-License-Identifier: Apache-2.0
"""Tests for qwen4exp weight transforms, block_mxfp4 packing, routed experts, and streaming PLE."""

from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from ttiom.convert import pack, quant, rtn, rules, stats, testing
from ttiom.convert.sources import Checkpoint

QT = gguf.GGMLQuantizationType


def _unpack_block_mxfp4(raw: bytes, n: int, k: int) -> np.ndarray:
    """Independent reference decoder for ggml block_mxfp4 (17 B per 32 weights, split-half nibbles)."""
    nb = k // 32
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n, nb, 17)
    scales = blocks[:, :, 0]
    packed = blocks[:, :, 1:]  # [n, nb, 16]: low nibble = j, high nibble = 16 + j
    elems = np.empty((n, nb, 32), dtype=np.uint8)
    elems[:, :, :16] = packed & 0x0F
    elems[:, :, 16:] = (packed >> 4) & 0x0F
    # Repack to (2j, 2j+1) for independent quant.dequant_fp4 verification
    interleaved = (elems[:, :, 0::2] | (elems[:, :, 1::2] << 4)).reshape(n, k // 2)
    return quant.dequant_fp4(interleaved, scales)


def test_pack_mxfp4_blocks_split_half_nibble_order_and_zero_canonicalization():
    # Craft 1 row x 32 elements with distinct nibbles 0..15 and -0 (0x8)
    n, k = 1, 32
    # Input codes in (2j, 2j+1) order: put 0x8 (-0) at element 0 and element 17
    elems = np.arange(32, dtype=np.uint8) % 16
    elems[0] = 0x8
    elems[17] = 0x8
    codes = (elems[0::2] | (elems[1::2] << 4)).reshape(n, k // 2)
    scales = np.array([[127]], dtype=np.uint8)  # 2^0 = 1.0

    raw = pack.pack_mxfp4_blocks(codes, scales, name="test")
    assert len(raw) == 17
    arr = np.frombuffer(raw, dtype=np.uint8)
    assert arr[0] == 127
    # Byte 1+j holds elem[j] in low nibble and elem[16+j] in high nibble, with 0x8 -> 0x0
    expected_elems = elems.copy()
    expected_elems[expected_elems == 0x8] = 0x0
    for j in range(16):
        assert (arr[1 + j] & 0x0F) == expected_elems[j]
        assert ((arr[1 + j] >> 4) & 0x0F) == expected_elems[16 + j]

    # Round-trip decode matches quant.dequant_fp4
    decoded = _unpack_block_mxfp4(raw, n, k)
    expected = quant.dequant_fp4(codes, scales)
    np.testing.assert_array_equal(decoded, expected)


def test_pack_mxfp4_blocks_rejects_out_of_range_scale():
    codes = np.zeros((1, 16), dtype=np.uint8)
    for bad in (0, 2, 253, 255):
        with pytest.raises(ValueError, match="scale"):
            pack.pack_mxfp4_blocks(codes, np.array([[bad]], dtype=np.uint8), name="bad_scale")


def _write_and_read(
    ckpt: Checkpoint, cfg: rules.Qwen4Config, spec: rules.TensorSpec, tmp_path: Path, estats=None
) -> bytes:
    tmp_path.mkdir(parents=True, exist_ok=True)
    out = tmp_path / (spec.name.replace("/", "_") + ".bin")
    out.write_bytes(bytes(spec.nbytes))
    pack.write_tensor_to_file(ckpt, cfg, out, spec, 0, expert_stats=estats)
    return out.read_bytes()


def test_dense_transforms_match_qwen4exp_conventions(mini_checkpoint, tmp_path):
    ckpt = Checkpoint(mini_checkpoint, metadata=rules.CHECKPOINT_METADATA)
    cfg = rules.load_config(mini_checkpoint)
    specs = {s.name: s for s in rules.tensor_specs(ckpt, cfg, "bf16")}

    def read_f32(name: str) -> np.ndarray:
        raw = ckpt.read(name)
        return torch.from_numpy(raw.view("<u2").copy()).view(torch.bfloat16).float().numpy()

    def read_bf16_u16(name: str) -> np.ndarray:
        return ckpt.read(name).view("<u2").copy()

    # +1 norm gamma on output_hc_norm, attn_q_norm, ple_norm_key; NO +1 on ssm_norm
    got_hc = np.frombuffer(_write_and_read(ckpt, cfg, specs["output_hc_norm.weight"], tmp_path), dtype="<f4")
    np.testing.assert_allclose(
        got_hc, read_f32(f"{testing.PREFIX}hyper_connection_mixer.hc_norm.weight") + 1.0, rtol=0, atol=0
    )

    got_ssm_norm = np.frombuffer(_write_and_read(ckpt, cfg, specs["blk.0.ssm_norm.weight"], tmp_path), dtype="<f4")
    np.testing.assert_allclose(
        got_ssm_norm, read_f32(f"{testing.PREFIX}layers.0.linear_attn.norm.weight"), rtol=0, atol=0
    )

    # V-head reorder on ssm_a = -exp(reorder(A_log)) and ssm_dt.bias = reorder(dt_bias)
    nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    r = nv // nk
    a_log = read_f32(f"{testing.PREFIX}layers.0.linear_attn.A_log").reshape(nk, r).T.reshape(nv)
    got_ssm_a = np.frombuffer(_write_and_read(ckpt, cfg, specs["blk.0.ssm_a"], tmp_path), dtype="<f4")
    np.testing.assert_allclose(got_ssm_a, -np.exp(a_log), rtol=1e-6, atol=0)

    dt_bias = read_f32(f"{testing.PREFIX}layers.0.linear_attn.dt_bias").reshape(nk, r).T.reshape(nv)
    got_dt = np.frombuffer(_write_and_read(ckpt, cfg, specs["blk.0.ssm_dt.bias"], tmp_path), dtype="<f4")
    np.testing.assert_allclose(got_dt, dt_bias, rtol=0, atol=0)

    # GDN ssm_out.weight: V-head reorder along input columns (dim 1)
    hv = cfg.linear_value_head_dim
    out_w = read_bf16_u16(f"{testing.PREFIX}layers.0.linear_attn.out_proj.weight").reshape(cfg.hidden_size, nk, r, hv)
    out_w = np.transpose(out_w, (0, 2, 1, 3)).reshape(cfg.hidden_size, nv * hv)
    out_w[out_w == 0x8000] = 0
    got_out = np.frombuffer(_write_and_read(ckpt, cfg, specs["blk.0.ssm_out.weight"], tmp_path), dtype="<u2").reshape(
        cfg.hidden_size, nv * hv
    )
    np.testing.assert_array_equal(got_out, out_w)

    # Indexer split: q_proj = [:n_q], k_proj = [n_q:]
    qk = read_bf16_u16(f"{testing.PREFIX}layers.3.self_attn.indexer.index_qk_proj.weight")
    qk[qk == 0x8000] = 0
    n_q = cfg.indexer_n_heads * cfg.indexer_head_dim
    got_iq = np.frombuffer(
        _write_and_read(ckpt, cfg, specs["blk.3.indexer.q_proj.weight"], tmp_path), dtype="<u2"
    ).reshape(n_q, cfg.hidden_size)
    got_ik = np.frombuffer(
        _write_and_read(ckpt, cfg, specs["blk.3.indexer.k_proj.weight"], tmp_path), dtype="<u2"
    ).reshape(cfg.indexer_head_dim, cfg.hidden_size)
    np.testing.assert_array_equal(got_iq, qk[:n_q])
    np.testing.assert_array_equal(got_ik, qk[n_q:])

    # QSA attn_q is NOT TT RoPE-permuted (exact BF16 round-trip of HF checkpoint)
    q_ref = read_bf16_u16(f"{testing.PREFIX}layers.3.self_attn.q_proj.weight")
    q_ref[q_ref == 0x8000] = 0
    got_q = np.frombuffer(_write_and_read(ckpt, cfg, specs["blk.3.attn_q.weight"], tmp_path), dtype="<u2").reshape(
        q_ref.shape
    )
    np.testing.assert_array_equal(got_q, q_ref)


def test_routed_exps_mxfp4_m2_rtn_q8_0_and_bf16(mini_checkpoint, mini_expert_stats, tmp_path, one_thread):
    ckpt = Checkpoint(mini_checkpoint, metadata=rules.CHECKPOINT_METADATA)
    cfg = rules.load_config(mini_checkpoint)
    estats = stats.open(mini_expert_stats, cfg.shape_dict())

    # M2 GPTQ with Hessians
    spec_mx = next(s for s in rules.tensor_specs(ckpt, cfg, "mxfp4") if s.name == "blk.0.ffn_gate_exps.weight")
    raw_m2 = _write_and_read(ckpt, cfg, spec_mx, tmp_path / "m2", estats=estats)
    raw_rtn = _write_and_read(ckpt, cfg, spec_mx, tmp_path / "rtn", estats=None)
    assert len(raw_m2) == spec_mx.nbytes
    assert len(raw_rtn) == spec_mx.nbytes
    assert raw_m2 != raw_rtn  # M2 uses Hessians

    # Verify expert 0 of RTN matches rtn.mxfp4 decoded independently
    k, n, n_exp = spec_mx.ne
    slice_bytes = spec_mx.nbytes // n_exp
    e0_w = (
        torch.from_numpy(ckpt.read(spec_mx.sources[0], rows=range(0, n), at=(0,)).view("<u2").copy())
        .view(torch.bfloat16)
        .reshape(n, k)
    )
    ref_codes, ref_scales = rtn.mxfp4(e0_w)
    np.testing.assert_array_equal(
        _unpack_block_mxfp4(raw_rtn[:slice_bytes], n, k),
        quant.dequant_fp4(ref_codes.numpy(), ref_scales.numpy()),
    )

    # Q8_0 routed experts
    spec_q8 = next(s for s in rules.tensor_specs(ckpt, cfg, "q8_0") if s.name == "blk.0.ffn_down_exps.weight")
    raw_q8 = _write_and_read(ckpt, cfg, spec_q8, tmp_path / "q8")
    k_d, n_d, _ = spec_q8.ne
    e0_d = (
        torch.from_numpy(ckpt.read(spec_q8.sources[0], at=(0,)).view("<u2").copy())
        .view(torch.bfloat16)
        .reshape(n_d, k_d)
    )
    assert raw_q8[: spec_q8.nbytes // n_exp] == rtn.q8_0(e0_d).numpy().tobytes()

    # BF16 routed experts (lossless)
    spec_bf = next(s for s in rules.tensor_specs(ckpt, cfg, "bf16") if s.name == "blk.0.ffn_up_exps.weight")
    raw_bf = _write_and_read(ckpt, cfg, spec_bf, tmp_path / "bf")
    e0_up = ckpt.read(spec_bf.sources[0], rows=range(n, 2 * n), at=(0,)).view("<u2").copy()
    e0_up[e0_up == 0x8000] = 0
    assert raw_bf[: spec_bf.nbytes // n_exp] == e0_up.tobytes()


def test_ple_embed_streams_q8_0_and_bf16(mini_checkpoint, tmp_path, one_thread):
    ckpt = Checkpoint(mini_checkpoint, metadata=rules.CHECKPOINT_METADATA)
    cfg = rules.load_config(mini_checkpoint)
    s = testing.DEFAULT_SHAPE

    spec_q8 = next(x for x in rules.tensor_specs(ckpt, cfg, "mxfp4") if x.name == "per_layer_token_embd.weight")
    raw_q8 = _write_and_read(ckpt, cfg, spec_q8, tmp_path / "ple_q8")
    all_rows = torch.cat(
        [
            torch.from_numpy(ckpt.read(src).view("<u2").copy())
            .view(torch.bfloat16)
            .reshape(s.engram_rows, s.engram_dim)
            for src in spec_q8.sources
        ],
        dim=0,
    )
    assert raw_q8 == rtn.q8_0(all_rows).numpy().tobytes()

    spec_bf = next(x for x in rules.tensor_specs(ckpt, cfg, "bf16") if x.name == "per_layer_token_embd.weight")
    raw_bf = _write_and_read(ckpt, cfg, spec_bf, tmp_path / "ple_bf")
    ref_u16 = all_rows.view(torch.uint16).numpy().copy()
    ref_u16[ref_u16 == 0x8000] = 0
    assert raw_bf == ref_u16.tobytes()


def test_canonicalize_rejects_non_finite_and_canonicalizes_neg_zero():
    bf_neg0 = np.array([0x8000, 0x3F80], dtype="<u2")
    assert np.frombuffer(pack.canonicalize_bf16(bf_neg0, "t"), dtype="<u2").tolist() == [0x0000, 0x3F80]
    with pytest.raises(ValueError, match="non-finite"):
        pack.canonicalize_bf16(np.array([0x7FC0], dtype="<u2"), "nan_bf16")

    f32_neg0 = np.array([-0.0, 1.0], dtype="<f4")
    got = np.frombuffer(pack.canonicalize_f32(f32_neg0, "t"), dtype="<u4")
    assert got[0] == 0 and got[1] == 0x3F800000
    with pytest.raises(ValueError, match="non-finite"):
        pack.canonicalize_f32(np.array([np.inf], dtype="<f4"), "inf_f32")
