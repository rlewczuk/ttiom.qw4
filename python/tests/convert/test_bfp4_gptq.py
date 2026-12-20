# SPDX-License-Identifier: Apache-2.0
"""Tensix-layout N-grouped bfp4_b GPTQ calibrator tests (ttiom.convert.bfp4_gptq).

Covers bit-exact tile packing against an independent scalar port of tt-metal's
convert_u32_to_bfp<Bfp4_b, false> / bfp4_coded.cpp, -1 exponent search, round-trip
decoding, Cholesky inverse & dead-column handling, single/batched GPTQ quality,
rare-expert fallback, CPU determinism, and CPU-vs-CUDA parity.
"""

import inspect
import struct

import numpy as np
import pytest
import torch

from ttiom.convert import bfp4_gptq


def _scalar_pack_group16(vals: list[float]) -> tuple[int, bytes]:
    """Independent scalar Python port of bfp4_coded.cpp pack_bfp4_group16."""
    assert len(vals) == 16
    words = [struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in vals]
    shared = max((w >> 23) & 0xFF for w in words)
    assert shared < 255
    k_shift = 21
    codes = [0] * 16
    any_nz = False
    for j, w in enumerate(words):
        exp = (w >> 23) & 0xFF
        diff = shared - exp
        mant = (w & 0x7FFFFF) | 0x800000
        mant = 0 if diff >= 32 else (mant >> diff)
        mant = (mant + ((1 << (k_shift - 1)) - 1) + ((mant >> k_shift) & 1)) >> k_shift
        mant = min(mant, 7) if exp != 0 else 0
        if mant != 0:
            any_nz = True
            codes[j] = mant | ((w >> 31) << 3)
        else:
            codes[j] = 0
    exp_out = shared if any_nz else 0
    nibs = bytes(codes[2 * b] | (codes[2 * b + 1] << 4) for b in range(8))
    return exp_out, nibs


def _scalar_pack_kn_tiles(w_nk: np.ndarray, *, n_major: bool = True) -> bytes:
    """Independent scalar port of bfp4_coded.cpp bfp4_kn_strips_from_gguf ([nt, kt, 576] or [kt, nt, 576])."""
    n, k = w_nk.shape
    assert n % 32 == 0 and k % 32 == 0
    nt, kt = n // 32, k // 32
    out = bytearray(nt * kt * 576)
    for tn in range(nt):
        for tk in range(kt):
            base = ((tn * kt + tk) if n_major else (tk * nt + tn)) * 576
            for f in range(4):
                k_face = (f // 2) * 16
                n_face = (f % 2) * 16
                for fr in range(16):
                    k_idx = tk * 32 + k_face + fr
                    grp = [float(w_nk[tn * 32 + n_face + fc, k_idx]) for fc in range(16)]
                    exp_b, nibs = _scalar_pack_group16(grp)
                    out[base + 16 * f + fr] = exp_b
                    off = base + 64 + 128 * f + 8 * fr
                    out[off : off + 8] = nibs
    return bytes(out)


def _edge_case_matrix_nk() -> torch.Tensor:
    """64x64 matrix exercising normal, negative, subnormal, +0, -0, tiny exp in {1, 2}, ties, and max magnitude."""
    g = torch.Generator().manual_seed(42)
    w = torch.randn((64, 64), generator=g, dtype=torch.float32) * 0.1
    # Column 0: all zeros and -0.0
    w[:, 0] = 0.0
    w[0::2, 0] = -0.0
    # Column 1: subnormals only
    w[:, 1] = 0.0
    w[0, 1] = float(np.ldexp(1.0, -135))
    w[5, 1] = -float(np.ldexp(1.0, -140))
    # Column 2: tiny normals with biased exponent 1 and 2 (2^-126, 2^-125)
    w[:, 2] = 0.0
    w[0:16, 2] = torch.linspace(-1.75, 1.75, 16) * (2.0**-126)
    w[16:32, 2] = torch.linspace(-1.75, 1.75, 16) * (2.0**-125)
    # Column 3: biased exponent 3 and 4 (boundary of exp_search)
    w[0:16, 3] = torch.linspace(-1.75, 1.75, 16) * (2.0**-124)
    w[16:32, 3] = torch.linspace(-1.75, 1.75, 16) * (2.0**-123)
    # Column 4: max-magnitude normals (biased exp 254 and 253)
    w[0:16, 4] = torch.linspace(-1.75, 1.75, 16) * (2.0**127)
    w[16:32, 4] = torch.linspace(-1.75, 1.75, 16) * (2.0**126)
    # Column 5: ties-to-even midpoints at shared exp = 127 (scale = 0.25): 0.125, 0.375, 0.625, ..., 1.875
    w[0:16, 5] = torch.tensor(
        [
            1.0,
            0.125,
            0.375,
            0.625,
            0.875,
            1.125,
            1.375,
            1.625,
            1.875,
            -0.125,
            -0.375,
            -0.625,
            -0.875,
            -1.125,
            -1.375,
            -1.875,
        ],
        dtype=torch.float32,
    )
    # Column 6: negative tiny values rounding to 0 (must not emit -0 nibble 0x8)
    w[0:16, 6] = 0.0
    w[0, 6] = 1.0
    w[1:16, 6] = -1e-4
    return w


def test_exports_and_defaults():
    assert bfp4_gptq.METHOD == "bfp4_gptq damp=1.0"
    assert inspect.signature(bfp4_gptq.quant_bfp4_group16).parameters["exp_search"].default is True
    assert inspect.signature(bfp4_gptq.pack_bfp4_kn_tiles_from_ec).parameters["n_major"].default is False
    assert inspect.signature(bfp4_gptq.decode_kn_bfp4_tiles_to_nk).parameters["n_major"].default is False
    assert inspect.signature(bfp4_gptq.cholesky_hinv).parameters["damp_frac"].default == 1.0
    sig_gptq = inspect.signature(bfp4_gptq.gptq_bfp4_kn).parameters
    assert sig_gptq["damp_frac"].default == 1.0
    assert sig_gptq["block_k"].default == 128
    assert sig_gptq["exp_search"].default is True
    sig_exp = inspect.signature(bfp4_gptq.quantize_expert_bfp4_gptq).parameters
    assert sig_exp["h_fallback"].default is None
    assert sig_exp["damp_frac"].default == 1.0
    assert sig_exp["block_k"].default == 128
    assert sig_exp["exp_search"].default is True
    assert sig_exp["n_major"].default is True
    assert hasattr(bfp4_gptq, "QuantizedBfp4")


@pytest.mark.parametrize("n_major", [False, True])
def test_pack_matches_scalar_bfp4_coded_byte_for_byte(n_major, one_thread):
    g = torch.Generator().manual_seed(123)
    cases = [
        _edge_case_matrix_nk(),
        torch.randn((64, 96), generator=g, dtype=torch.float32) * 0.25,  # non-square nt=2, kt=3
        torch.randn((96, 64), generator=g, dtype=torch.float32) * 0.25,  # non-square nt=3, kt=2
    ]
    for w_nk in cases:
        n, k = w_nk.shape
        w_kn = w_nk.T.contiguous()
        q_kn, exp_kn, code_kn = bfp4_gptq.quant_bfp4_group16(w_kn.reshape(k, n // 16, 16), exp_search=False)
        code_kn_2d = code_kn.reshape(k, n)
        raw = bfp4_gptq.pack_bfp4_kn_tiles_from_ec(exp_kn, code_kn_2d, n_major=n_major)
        want = _scalar_pack_kn_tiles(w_nk.numpy(), n_major=n_major)
        assert len(raw) == (n // 32) * (k // 32) * 576
        assert raw == want
        # Zero -0 nibbles (0x8) anywhere in code_kn or packed bytes
        assert not bool((code_kn_2d == 0x8).any())
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 576)[:, 64:]
        assert not bool(((arr & 0x0F) == 0x8).any())
        assert not bool(((arr >> 4) == 0x8).any())
        # Decoded q_kn matches decode_kn_bfp4_tiles_to_nk bit-for-bit (including shared0 in {1, 2})
        decoded = bfp4_gptq.decode_kn_bfp4_tiles_to_nk(raw, n, k, n_major=n_major)
        assert torch.equal(decoded.view(torch.int32), q_kn.reshape(k, n).T.contiguous().view(torch.int32))


@pytest.mark.parametrize("n_major", [False, True])
@pytest.mark.parametrize("exp_search", [False, True])
def test_pack_and_decode_roundtrip_bit_exact(n_major, exp_search, one_thread):
    w_nk = _edge_case_matrix_nk()
    n, k = w_nk.shape
    w_kn = w_nk.T.contiguous()
    q_kn, exp_kn, code_kn = bfp4_gptq.quant_bfp4_group16(w_kn.reshape(k, n // 16, 16), exp_search=exp_search)
    code_kn_2d = code_kn.reshape(k, n)
    assert not bool((code_kn_2d == 0x8).any())
    raw = bfp4_gptq.pack_bfp4_kn_tiles_from_ec(exp_kn, code_kn_2d, n_major=n_major)
    decoded = bfp4_gptq.decode_kn_bfp4_tiles_to_nk(raw, n, k, n_major=n_major)
    assert decoded.shape == (n, k) and decoded.dtype == torch.float32
    assert torch.equal(decoded.view(torch.int32), q_kn.reshape(k, n).T.contiguous().view(torch.int32))


def test_exp_search_strictly_improves_outliers_and_never_worsens(one_thread):
    # Outlier-dominated group: 1 value at 1.0 (exp 127), 15 values around 0.4375..0.5625
    # With shared0=127 (step 0.25), 0.375..0.5625 incur large rounding error;
    # with shared1=126 (step 0.125, clamp at 0.875), outlier error is 0.125^2 while 15 values become near-exact.
    outlier = torch.full((1, 16), 0.375, dtype=torch.float32)
    outlier[0, 0] = 1.0
    q0, e0, c0 = bfp4_gptq.quant_bfp4_group16(outlier, exp_search=False)
    q1, e1, c1 = bfp4_gptq.quant_bfp4_group16(outlier, exp_search=True)
    sse0 = float(((q0 - outlier) ** 2).sum())
    sse1 = float(((q1 - outlier) ** 2).sum())
    assert sse1 < sse0
    assert int(e1.item()) == int(e0.item()) - 1
    assert not bool((c1 == 0x8).any())

    # Random groups + extreme exponents: exp_search never worsens any group's SSE
    g = torch.Generator().manual_seed(7)
    x = torch.randn((512, 16), generator=g, dtype=torch.float32)
    x[:64] *= 2.0**-120  # near lower exp boundary
    x[64:128] *= 2.0**120  # near upper exp boundary
    q0_r, _, _ = bfp4_gptq.quant_bfp4_group16(x, exp_search=False)
    q1_r, _, c1_r = bfp4_gptq.quant_bfp4_group16(x, exp_search=True)
    assert not bool((c1_r == 0x8).any())
    # Evaluate SSE in float64 to avoid any overflow/underflow in the test check itself
    e0_r = ((q0_r.double() - x.double()) ** 2).sum(-1)
    e1_r = ((q1_r.double() - x.double()) ** 2).sum(-1)
    assert bool((e1_r <= e0_r).all())
    assert bool((e1_r < e0_r).any())


def test_step1_input_validation():
    with pytest.raises(ValueError):
        bfp4_gptq.quant_bfp4_group16(torch.zeros((2, 16), dtype=torch.int32))
    with pytest.raises(ValueError):
        bfp4_gptq.quant_bfp4_group16(torch.zeros((2, 8), dtype=torch.float32))
    with pytest.raises(ValueError):
        bfp4_gptq.quant_bfp4_group16(torch.tensor([float("nan")] * 16))
    with pytest.raises(ValueError):
        bfp4_gptq.quant_bfp4_group16(torch.tensor([float("inf")] + [0.0] * 15))
    with pytest.raises(ValueError):
        bfp4_gptq.pack_bfp4_kn_tiles_from_ec(
            torch.zeros((16, 2), dtype=torch.uint8), torch.zeros((16, 32), dtype=torch.uint8)
        )
    with pytest.raises(ValueError):
        bfp4_gptq.pack_bfp4_kn_tiles_from_ec(
            torch.zeros((32, 1), dtype=torch.uint8), torch.zeros((32, 32), dtype=torch.uint8)
        )
    bad_code = torch.zeros((32, 32), dtype=torch.uint8)
    bad_code[0, 0] = 16
    with pytest.raises(ValueError):
        bfp4_gptq.pack_bfp4_kn_tiles_from_ec(torch.zeros((32, 2), dtype=torch.uint8), bad_code)
    with pytest.raises(ValueError):
        bfp4_gptq.decode_kn_bfp4_tiles_to_nk(b"\x00" * 575, 32, 32)
    with pytest.raises(ValueError):
        bfp4_gptq.decode_kn_bfp4_tiles_to_nk(b"\x00" * 576, 16, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("exp_search", [False, True])
@pytest.mark.parametrize("n_major", [False, True])
def test_cuda_cpu_parity_quant_and_pack(exp_search, n_major):
    w_nk = _edge_case_matrix_nk()
    n, k = w_nk.shape
    w_kn = w_nk.T.contiguous()
    q_cpu, e_cpu, c_cpu = bfp4_gptq.quant_bfp4_group16(w_kn.reshape(k, n // 16, 16), exp_search=exp_search)
    raw_cpu = bfp4_gptq.pack_bfp4_kn_tiles_from_ec(e_cpu, c_cpu.reshape(k, n), n_major=n_major)

    w_kn_cuda = w_kn.cuda()
    q_gpu, e_gpu, c_gpu = bfp4_gptq.quant_bfp4_group16(w_kn_cuda.reshape(k, n // 16, 16), exp_search=exp_search)
    raw_gpu = bfp4_gptq.pack_bfp4_kn_tiles_from_ec(e_gpu, c_gpu.reshape(k, n), n_major=n_major)

    assert torch.equal(e_gpu.cpu(), e_cpu)
    assert torch.equal(c_gpu.cpu(), c_cpu)
    assert torch.equal(q_gpu.cpu().view(torch.int32), q_cpu.view(torch.int32))
    assert raw_gpu == raw_cpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_gptq_multiblock():
    g = torch.Generator().manual_seed(321)
    b, n, k, block_k = 2, 64, 128, 32
    w_cpu = torch.randn((b, n, k), generator=g, dtype=torch.float32) * 0.05
    h_cpu = torch.stack([_correlated_hessian(k, seed=400 + i) for i in range(b)])
    _, _, _, err_rtn_cpu, err_gptq_cpu = bfp4_gptq.gptq_bfp4_kn(w_cpu, h_cpu, block_k=block_k)
    q_gpu, exp_gpu, code_gpu, err_rtn_gpu, err_gptq_gpu = bfp4_gptq.gptq_bfp4_kn(
        w_cpu.cuda(), h_cpu.cuda(), block_k=block_k
    )
    assert q_gpu.is_cuda and exp_gpu.is_cuda and code_gpu.is_cuda
    assert bool(torch.isfinite(q_gpu).all())
    assert not bool((code_gpu == 0x8).any())
    assert err_gptq_gpu < 0.75 * err_rtn_gpu
    assert abs(err_rtn_gpu - err_rtn_cpu) / max(err_rtn_cpu, 1e-12) < 1e-5
    assert abs(err_gptq_gpu - err_gptq_cpu) / max(err_gptq_cpu, 1e-12) < 1e-2


def _correlated_hessian(k: int, *, seed: int = 0, rank_factor: float = 0.9) -> torch.Tensor:
    """Synthetic correlated SPD Hessian X^T X / m with strong off-diagonal structure."""
    g = torch.Generator().manual_seed(seed)
    m = 4 * k
    # Low-rank correlated factors + small isotropic noise so GPTQ error feedback has strong leverage
    z = torch.randn((m, max(4, k // 8)), generator=g)
    proj = torch.randn((z.shape[1], k), generator=g)
    x = rank_factor * (z @ proj) + (1.0 - rank_factor) * torch.randn((m, k), generator=g)
    return (x.T @ x) / m


def test_gptq_beats_rtn_on_correlated_hessians_and_minishape(one_thread):
    from ttiom.convert import testing

    s = testing.DEFAULT_SHAPE  # hidden=64, intermediate=64
    for n, k, seed in [(64, 128, 10), (s.intermediate, s.hidden, 20), (s.hidden, s.intermediate, 30)]:
        g = torch.Generator().manual_seed(seed)
        w = torch.randn((n, k), generator=g, dtype=torch.bfloat16) * 0.05
        h = _correlated_hessian(k, seed=seed + 1)
        q, exp_kn, code_kn, err_rtn, err_gptq = bfp4_gptq.gptq_bfp4_kn(w, h)
        assert q.shape == (n, k) and q.dtype == torch.float32
        assert exp_kn.shape == (k, n // 16) and exp_kn.dtype == torch.uint8
        assert code_kn.shape == (k, n) and code_kn.dtype == torch.uint8
        assert not bool((code_kn == 0x8).any())
        assert err_rtn > 0.0
        assert err_gptq < 0.75 * err_rtn, f"shape {(n, k)}: err_gptq={err_gptq} vs err_rtn={err_rtn}"
        # Packed tiles round-trip back to q bit-for-bit
        raw = bfp4_gptq.pack_bfp4_kn_tiles_from_ec(exp_kn, code_kn, n_major=True)
        decoded = bfp4_gptq.decode_kn_bfp4_tiles_to_nk(raw, n, k, n_major=True)
        assert torch.equal(decoded.view(torch.int32), q.view(torch.int32))


def test_gptq_batched_matches_single_matrix(one_thread):
    g = torch.Generator().manual_seed(99)
    b, n, k = 4, 64, 64
    w_b = torch.randn((b, n, k), generator=g, dtype=torch.float32) * 0.05
    h_b = torch.stack([_correlated_hessian(k, seed=200 + i) for i in range(b)])

    # B = 1 is bit-exact with 2-D
    q1, e1, c1, r1, g1 = bfp4_gptq.gptq_bfp4_kn(w_b[0], h_b[0])
    qb1, eb1, cb1, rb1, gb1 = bfp4_gptq.gptq_bfp4_kn(w_b[:1], h_b[:1])
    assert torch.equal(qb1[0].view(torch.int32), q1.view(torch.int32))
    assert torch.equal(eb1[0], e1)
    assert torch.equal(cb1[0], c1)
    assert rb1 == r1 and gb1 == g1

    # B > 1 matches single-matrix 2-D within 1e-6 relative error
    qb, eb, cb, err_rtn_b, err_gptq_b = bfp4_gptq.gptq_bfp4_kn(w_b, h_b)
    sum_rtn, sum_gptq = 0.0, 0.0
    for i in range(b):
        qi, _, _, ri, gi = bfp4_gptq.gptq_bfp4_kn(w_b[i], h_b[i])
        rel = float(torch.linalg.norm(qb[i] - qi) / torch.linalg.norm(qi).clamp(min=1e-12))
        assert rel < 1e-6, f"batch item {i}: rel={rel}"
        sum_rtn += ri
        sum_gptq += gi
    assert abs(err_rtn_b - sum_rtn) / max(sum_rtn, 1e-12) < 1e-6
    assert abs(err_gptq_b - sum_gptq) / max(sum_gptq, 1e-12) < 1e-6


@pytest.mark.parametrize("k, block_k", [(128, 32), (96, 64)])
def test_gptq_multiblock_lazy_propagation(k, block_k, one_thread):
    n = 64
    g = torch.Generator().manual_seed(500 + k + block_k)
    w = torch.randn((n, k), generator=g, dtype=torch.float32) * 0.05
    h = _correlated_hessian(k, seed=600 + k)

    # 2-D multi-block vs single-block (block_k = k)
    q_mb, exp_mb, code_mb, err_rtn_mb, err_gptq_mb = bfp4_gptq.gptq_bfp4_kn(w, h, block_k=block_k)
    q_sb, _, _, err_rtn_sb, err_gptq_sb = bfp4_gptq.gptq_bfp4_kn(w, h, block_k=k)
    assert not bool((code_mb == 0x8).any())
    assert err_rtn_mb == err_rtn_sb
    assert err_gptq_mb < 0.75 * err_rtn_mb
    assert abs(err_gptq_mb - err_gptq_sb) / max(err_gptq_sb, 1e-12) < 1e-3

    # Verify inter-block error propagation actually improves H-weighted error over independent blocks
    h_block_diag = torch.zeros_like(h)
    for i1 in range(0, k, block_k):
        i2 = min(i1 + block_k, k)
        h_block_diag[i1:i2, i1:i2] = h[i1:i2, i1:i2]
    q_no_inter, _, _, _, _ = bfp4_gptq.gptq_bfp4_kn(w, h_block_diag, block_k=block_k)
    dw_no_inter = q_no_inter - w
    err_no_inter = float(((dw_no_inter @ h) * dw_no_inter).sum().item())
    assert err_gptq_mb < err_no_inter

    # quantize_expert_bfp4_gptq forwards block_k and round-trips bit-for-bit
    res = bfp4_gptq.quantize_expert_bfp4_gptq(w, h, block_k=block_k)
    assert res.tiles == bfp4_gptq.pack_bfp4_kn_tiles_from_ec(exp_mb, code_mb, n_major=True)
    decoded = bfp4_gptq.decode_kn_bfp4_tiles_to_nk(res.tiles, n, k, n_major=True)
    assert torch.equal(decoded.view(torch.int32), q_mb.view(torch.int32))

    # Batched 3-D multi-block: B = 1 bit-exact with 2-D, B > 1 within 1e-6 relative error
    b = 3
    w_b = torch.randn((b, n, k), generator=g, dtype=torch.float32) * 0.05
    h_b = torch.stack([_correlated_hessian(k, seed=700 + k + i) for i in range(b)])
    q0, e0, c0, r0, g0 = bfp4_gptq.gptq_bfp4_kn(w_b[0], h_b[0], block_k=block_k)
    qb1, eb1, cb1, rb1, gb1 = bfp4_gptq.gptq_bfp4_kn(w_b[:1], h_b[:1], block_k=block_k)
    assert torch.equal(qb1[0].view(torch.int32), q0.view(torch.int32))
    assert torch.equal(eb1[0], e0) and torch.equal(cb1[0], c0)
    assert rb1 == r0 and gb1 == g0

    qb, _, _, err_rtn_b, err_gptq_b = bfp4_gptq.gptq_bfp4_kn(w_b, h_b, block_k=block_k)
    assert err_gptq_b < 0.75 * err_rtn_b
    sum_rtn, sum_gptq = 0.0, 0.0
    for i in range(b):
        qi, _, _, ri, gi = bfp4_gptq.gptq_bfp4_kn(w_b[i], h_b[i], block_k=block_k)
        rel = float(torch.linalg.norm(qb[i] - qi) / torch.linalg.norm(qi).clamp(min=1e-12))
        assert rel < 1e-6, f"batch item {i}: rel={rel}"
        sum_rtn += ri
        sum_gptq += gi
    assert abs(err_rtn_b - sum_rtn) / max(sum_rtn, 1e-12) < 1e-6
    assert abs(err_gptq_b - sum_gptq) / max(sum_gptq, 1e-12) < 1e-6


def test_dead_columns_and_cholesky_retries(one_thread):
    k, n = 64, 64
    h = _correlated_hessian(k, seed=55)
    # Zero out 50% of columns (both diag and off-diag, simulating never-activated features)
    dead = torch.arange(k) % 2 == 0
    h[dead, :] = 0.0
    h[:, dead] = 0.0
    u = bfp4_gptq.cholesky_hinv(h)
    assert u.shape == (k, k) and bool(torch.isfinite(u).all())
    assert torch.equal(u, torch.triu(u))

    g = torch.Generator().manual_seed(56)
    w = torch.randn((n, k), generator=g, dtype=torch.float32) * 0.1
    q, _, _, _, _ = bfp4_gptq.gptq_bfp4_kn(w, h)
    # Dead columns must NOT be zeroed out
    assert float(q[:, dead].abs().mean()) > 0.5 * float(w[:, dead].abs().mean())

    # Retry succeeds at 100x and 1000x damping without over-damping a healthy batch sibling
    good = torch.eye(32, dtype=torch.float32)
    needs_100x = torch.eye(32, dtype=torch.float32)
    # Fail initial (diag + 1.0) and 10x (+11.0), succeed at 100x (+111.0)
    needs_100x[0, 1] = needs_100x[1, 0] = 20.0
    needs_1000x = torch.eye(32, dtype=torch.float32)
    # Fail initial (+1.0), 10x (+11.0), and 100x (+111.0), succeed at 1000x (+1111.0)
    needs_1000x[0, 1] = needs_1000x[1, 0] = 200.0

    u_good_alone = bfp4_gptq.cholesky_hinv(good)
    u_1000_alone = bfp4_gptq.cholesky_hinv(needs_1000x)
    assert bool(torch.isfinite(u_1000_alone).all())
    assert torch.equal(u_1000_alone, torch.triu(u_1000_alone))
    want_hinv_1000 = torch.linalg.inv(needs_1000x + 1111.0 * torch.eye(32, dtype=torch.float32))
    rel_1000 = float(
        torch.linalg.norm(u_1000_alone.T @ u_1000_alone - want_hinv_1000) / torch.linalg.norm(want_hinv_1000)
    )
    assert rel_1000 < 1e-5

    u_batch = bfp4_gptq.cholesky_hinv(torch.stack([good, needs_100x, needs_1000x]))
    assert torch.equal(u_batch[0], u_good_alone)
    assert bool(torch.isfinite(u_batch[1]).all()) and torch.equal(u_batch[1], torch.triu(u_batch[1]))
    assert torch.equal(u_batch[2], u_1000_alone)

    # Exhausting 1000x retries raises RuntimeError
    impossible = torch.eye(16, dtype=torch.float32)
    impossible[0, 1] = impossible[1, 0] = 1e6
    with pytest.raises(RuntimeError):
        bfp4_gptq.cholesky_hinv(impossible)


def test_quantize_expert_fallback_and_determinism(one_thread):
    g = torch.Generator().manual_seed(77)
    n, k = 64, 64
    w = torch.randn((n, k), generator=g, dtype=torch.bfloat16) * 0.05
    h = _correlated_hessian(k, seed=78)
    h_fb = _correlated_hessian(k, seed=79)
    h_zero = torch.zeros((k, k), dtype=torch.float32)

    # Normal path + byte-identical CPU determinism
    r1 = bfp4_gptq.quantize_expert_bfp4_gptq(w, h)
    r2 = bfp4_gptq.quantize_expert_bfp4_gptq(w, h)
    assert r1.tiles == r2.tiles
    assert len(r1.tiles) == (n // 32) * (k // 32) * 576
    assert r1.used_fallback is False and r1.fallback_kind == "none"
    assert r1.err_gptq < 0.75 * r1.err_rtn

    # H is None or all-zero -> uses h_fallback
    ref_fb = bfp4_gptq.quantize_expert_bfp4_gptq(w, h_fb)
    for bad_h in (None, h_zero):
        res = bfp4_gptq.quantize_expert_bfp4_gptq(w, bad_h, h_fallback=h_fb)
        assert res.used_fallback is True and res.fallback_kind == "hessian"
        assert res.tiles == ref_fb.tiles
        assert res.err_rtn == ref_fb.err_rtn and res.err_gptq == ref_fb.err_gptq

    # H and h_fallback both None or all-zero -> clean RTN fallback
    w_kn = w.float().T.contiguous()
    _, e_rtn, c_rtn = bfp4_gptq.quant_bfp4_group16(w_kn.reshape(k, n // 16, 16), exp_search=True)
    want_rtn_tiles = bfp4_gptq.pack_bfp4_kn_tiles_from_ec(e_rtn, c_rtn.reshape(k, n), n_major=True)
    for bad_h, bad_fb in [(None, None), (h_zero, None), (h_zero, h_zero)]:
        res = bfp4_gptq.quantize_expert_bfp4_gptq(w, bad_h, h_fallback=bad_fb)
        assert res.used_fallback is True and res.fallback_kind == "rtn"
        assert res.err_rtn == 0.0 and res.err_gptq == 0.0
        assert res.tiles == want_rtn_tiles


def test_step2_input_validation():
    w = torch.randn((32, 32), dtype=torch.float32)
    h = torch.eye(32, dtype=torch.float32)
    # cholesky_hinv validation
    with pytest.raises(ValueError):
        bfp4_gptq.cholesky_hinv(torch.ones((32,), dtype=torch.float32))
    with pytest.raises(ValueError):
        bfp4_gptq.cholesky_hinv(torch.ones((32, 16), dtype=torch.float32))
    with pytest.raises(ValueError):
        bfp4_gptq.cholesky_hinv(torch.ones((32, 32), dtype=torch.int32))
    with pytest.raises(ValueError):
        bfp4_gptq.cholesky_hinv(torch.full((32, 32), float("nan")))
    with pytest.raises(ValueError):
        bfp4_gptq.cholesky_hinv(h, damp_frac=-0.1)

    # gptq_bfp4_kn validation
    with pytest.raises(ValueError):
        bfp4_gptq.gptq_bfp4_kn(torch.zeros((24, 32)), h)  # N % 16 != 0
    with pytest.raises(ValueError):
        bfp4_gptq.gptq_bfp4_kn(torch.zeros((32, 32), dtype=torch.int32), h)
    with pytest.raises(ValueError):
        bfp4_gptq.gptq_bfp4_kn(w, torch.eye(16))  # K mismatch
    with pytest.raises(ValueError):
        bfp4_gptq.gptq_bfp4_kn(w.unsqueeze(0), h)  # dim mismatch
    with pytest.raises(ValueError):
        bfp4_gptq.gptq_bfp4_kn(torch.full((32, 32), float("inf")), h)
    with pytest.raises(ValueError):
        bfp4_gptq.gptq_bfp4_kn(w, h, block_k=0)

    # quantize_expert_bfp4_gptq validation (including up-front h_fallback check)
    with pytest.raises(ValueError):
        bfp4_gptq.quantize_expert_bfp4_gptq(torch.zeros((16, 32)), h)  # N % 32 != 0
    with pytest.raises(ValueError):
        bfp4_gptq.quantize_expert_bfp4_gptq(w, h, h_fallback=torch.full((32, 32), float("nan")))
    with pytest.raises(ValueError):
        bfp4_gptq.quantize_expert_bfp4_gptq(w, h, h_fallback=torch.eye(16))
