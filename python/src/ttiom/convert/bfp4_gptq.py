# SPDX-License-Identifier: Apache-2.0
"""Tensix-layout N-grouped Bfp4_b GPTQ calibrator and 576-byte tile packer.

Ported from 015-QW4-PERF/FORMAT-SEARCH (calibrate_gptq.py / bfp4_coded.cpp):
16 output columns (one Tensix kn face row) share a single Bfp4_b exponent,
packed into 576-byte tiles (64 B exponents + 512 B packed nibbles).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Literal

import numpy as np
import torch

from ttiom.convert import rtn

METHOD = "bfp4_gptq damp=1.0"
TILE_BYTES = 576

__all__ = [
    "METHOD",
    "QuantizedBfp4",
    "cholesky_hinv",
    "decode_kn_bfp4_tiles_to_nk",
    "gptq_bfp4_kn",
    "pack_bfp4_kn_tiles_from_ec",
    "quant_bfp4_group16",
    "quantize_expert_bfp4_gptq",
]


def _pairwise_sum16(x: torch.Tensor) -> torch.Tensor:
    """Deterministic 4-step pairwise FP32 sum along dim -1 of length 16 (CPU == CUDA)."""
    s = x[..., 0::2] + x[..., 1::2]
    s = s[..., 0::2] + s[..., 1::2]
    s = s[..., 0::2] + s[..., 1::2]
    return s[..., 0] + s[..., 1]


def _validate_damp_frac(damp_frac: float, who: str) -> float:
    if isinstance(damp_frac, bool) or not isinstance(damp_frac, (int, float)):
        raise ValueError(f"{who}: damp_frac must be a finite non-negative number, got {damp_frac!r}")
    val = float(damp_frac)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{who}: damp_frac must be finite and >= 0, got {damp_frac!r}")
    return val


def _validate_block_k(block_k: int, who: str) -> int:
    if isinstance(block_k, bool) or not isinstance(block_k, int) or block_k <= 0:
        raise ValueError(f"{who}: block_k must be a positive int, got {block_k!r}")
    return block_k


def _validate_hessian_2d(h: torch.Tensor, k: int, name: str, who: str) -> torch.Tensor:
    if not isinstance(h, torch.Tensor) or not h.is_floating_point():
        raise ValueError(f"{who}: {name} must be a floating tensor, got {getattr(h, 'dtype', type(h))}")
    if h.shape != (k, k):
        raise ValueError(f"{who}: {name} shape {list(h.shape)} does not match ({k}, {k})")
    hf = h.float()
    if not bool(torch.isfinite(hf).all()):
        raise ValueError(f"{who}: {name} has non-finite values")
    return hf


def _quant_bfp4_group16_unchecked(
    c: torch.Tensor,
    *,
    exp_search: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Core Bfp4_b group-16 quantizer on finite float32 [M, 16] without per-call host-sync validation."""
    c = c.contiguous()
    bits = c.view(torch.int32)
    e = (bits >> 23) & 0xFF
    shared0 = e.amax(-1, keepdim=True)  # [M, 1]

    # Candidate 0: tt-metal host packer (shared = max_exp, ties-to-even, -0 -> +0)
    m0 = torch.where(e > 0, (bits & 0x7FFFFF) | 0x800000, torch.zeros_like(bits))
    m0 = m0 >> (shared0 - e).clamp(max=31)
    rest0, m0 = m0 & 0x1FFFFF, m0 >> 21
    up0 = (rest0 > 0x100000) | ((rest0 == 0x100000) & ((m0 & 1) == 1))
    m0 = (m0 + up0.int()).clamp(max=7)
    neg0 = (bits < 0) & (m0 > 0)
    code0 = ((neg0.int() << 3) | m0).to(torch.uint8)
    v0 = m0.float() * 0.25
    v0 = torch.where(neg0, -v0, v0)
    q0 = v0 * (shared0.clamp(min=1) << 23).view(torch.float32)
    exp0 = torch.where(m0.amax(-1) > 0, shared0.squeeze(-1), torch.zeros_like(shared0.squeeze(-1))).to(torch.uint8)

    if not exp_search:
        return q0, exp0, code0

    # Candidate 1: shared0 - 1 (clamping outliers to +-7 * 2^(shared1 - 129))
    shared1 = (shared0 - 1).clamp(min=3)
    scale1 = ((shared1 - 2) << 23).view(torch.float32)  # 2^(shared1 - 129)
    inv_scale1 = ((256 - shared1) << 23).view(torch.float32)  # 2^(129 - shared1)
    m1_signed = torch.clamp(torch.round(c * inv_scale1), -7.0, 7.0).int()
    m1 = m1_signed.abs()
    sign1 = ((m1_signed < 0) & (m1 > 0)).int() << 3
    code1 = (sign1 | m1).to(torch.uint8)
    q1 = m1_signed.float() * scale1
    exp1 = torch.where(m1.amax(-1) > 0, shared1.squeeze(-1), torch.zeros_like(shared1.squeeze(-1))).to(torch.uint8)

    # Scale residuals by exact power-of-2 inv_scale1 to avoid overflow/underflow at extreme exponents,
    # then reduce with deterministic 4-step pairwise sum for bit-identical CPU/CUDA tie-breaking.
    r0 = (q0 - c) * inv_scale1
    r1 = (q1 - c) * inv_scale1
    err0 = _pairwise_sum16(r0 * r0)
    err1 = _pairwise_sum16(r1 * r1)
    use1 = (err1 < err0) & (shared0.squeeze(-1) > 3) & (shared0.squeeze(-1) < 254)

    q = torch.where(use1.unsqueeze(-1), q1, q0)
    exp = torch.where(use1, exp1, exp0)
    code = torch.where(use1.unsqueeze(-1), code1, code0)
    return q, exp, code


@torch.no_grad()
def quant_bfp4_group16(
    col: torch.Tensor,
    *,
    exp_search: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [..., G, 16] floating values along the last dim (16 cols per Bfp4_b shared exponent).

    Candidate 0 matches tt::tt_metal::convert_u32_to_bfp<Bfp4_b, false> / bfp4_coded.cpp bit-for-bit
    (ties-to-even, -0 canonicalized to +0, all-zero group exponent 0). Candidate 1 (exp_search=True,
    active when 3 < shared0 < 254) evaluates shared0 - 1 with +-7 clamping and is selected strictly when
    its squared error is lower.

    Returns (q_f32 [..., G, 16], exp_u8 [..., G], code_u8 [..., G, 16] in 0..15 with no 0x8).
    """
    if not isinstance(col, torch.Tensor) or not col.is_floating_point():
        raise ValueError(f"quant_bfp4_group16: floating tensor needed, got {getattr(col, 'dtype', type(col))}")
    if col.dim() == 0 or col.shape[-1] != 16:
        raise ValueError(f"quant_bfp4_group16: shape {list(col.shape)}: last dim must be 16")
    orig_shape = col.shape
    c = col.float().reshape(-1, 16)
    if not bool(torch.isfinite(c).all()):
        raise ValueError(f"quant_bfp4_group16: non-finite values in input of shape {list(orig_shape)}")

    q, exp, code = _quant_bfp4_group16_unchecked(c, exp_search=exp_search)
    return q.reshape(orig_shape), exp.reshape(orig_shape[:-1]), code.reshape(orig_shape)


def pack_bfp4_kn_tiles_from_ec(
    exp_kn: torch.Tensor,
    code_kn: torch.Tensor,
    *,
    n_major: bool = False,
) -> bytes:
    """Pack kn-oriented [K, N/16] exp_u8 and [K, N] code_u8 into TT 576-byte Bfp4_b tiles.

    n_major=True outputs [nt, kt, 576] (for bfp4_slot_matmul / slot_pages);
    n_major=False outputs [kt, nt, 576] (row-major tile order).
    """
    if not isinstance(exp_kn, torch.Tensor) or not isinstance(code_kn, torch.Tensor):
        raise ValueError("pack_bfp4_kn_tiles_from_ec: exp_kn and code_kn must be torch.Tensor")
    if exp_kn.dim() != 2 or code_kn.dim() != 2:
        raise ValueError(
            f"pack_bfp4_kn_tiles_from_ec: 2-D tensors required, got exp {list(exp_kn.shape)} code {list(code_kn.shape)}"
        )
    if exp_kn.dtype != torch.uint8 or code_kn.dtype != torch.uint8:
        raise ValueError(f"pack_bfp4_kn_tiles_from_ec: uint8 required, got exp {exp_kn.dtype} code {code_kn.dtype}")
    k, n = code_kn.shape
    if k <= 0 or n <= 0 or k % 32 != 0 or n % 32 != 0:
        raise ValueError(f"pack_bfp4_kn_tiles_from_ec: code_kn shape {(k, n)} must be positive multiples of 32")
    if exp_kn.shape != (k, n // 16):
        raise ValueError(f"pack_bfp4_kn_tiles_from_ec: exp_kn shape {list(exp_kn.shape)} does not match {(k, n // 16)}")
    if bool((code_kn > 15).any()):
        raise ValueError("pack_bfp4_kn_tiles_from_ec: code_kn values must be <= 15")

    kt, nt = k // 32, n // 32
    e = exp_kn.reshape(kt, 2, 16, nt, 2).permute(0, 3, 1, 4, 2).reshape(kt, nt, 64)
    c = code_kn.reshape(kt, 2, 16, nt, 2, 16).permute(0, 3, 1, 4, 2, 5).reshape(kt, nt, 4, 16, 8, 2)
    nib = (c[..., 0] | (c[..., 1] << 4)).reshape(kt, nt, 512)
    tiles = torch.cat([e, nib], dim=-1)  # [kt, nt, 576] uint8
    tiles = tiles.permute(1, 0, 2).contiguous() if n_major else tiles.contiguous()
    return tiles.cpu().numpy().tobytes()


def decode_kn_bfp4_tiles_to_nk(
    raw: bytes | bytearray | memoryview,
    n: int,
    k: int,
    *,
    n_major: bool = False,
) -> torch.Tensor:
    """Decode packed 576-byte kn Bfp4_b tiles back to [N, K] fp32."""
    if (
        not isinstance(n, int)
        or isinstance(n, bool)
        or not isinstance(k, int)
        or isinstance(k, bool)
        or n <= 0
        or k <= 0
        or n % 32 != 0
        or k % 32 != 0
    ):
        raise ValueError(f"decode_kn_bfp4_tiles_to_nk: n={n}, k={k} must be positive multiples of 32")
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise ValueError(f"decode_kn_bfp4_tiles_to_nk: bytes-like raw payload required, got {type(raw)}")
    kt, nt = k // 32, n // 32
    expected = kt * nt * TILE_BYTES
    if len(raw) != expected:
        raise ValueError(f"decode_kn_bfp4_tiles_to_nk: got {len(raw)} bytes, expected {expected} for ({n}, {k})")

    arr = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
    if n_major:
        arr = arr.reshape(nt, kt, TILE_BYTES).permute(1, 0, 2).contiguous()
    else:
        arr = arr.reshape(kt, nt, TILE_BYTES)
    e = arr[..., :64].reshape(kt, nt, 2, 2, 16).permute(0, 2, 4, 1, 3).reshape(k, n // 16)
    nib = arr[..., 64:].reshape(kt, nt, 2, 2, 16, 8)
    lo = nib & 0x0F
    hi = nib >> 4
    c = torch.stack([lo, hi], dim=-1).reshape(kt, nt, 2, 2, 16, 16).permute(0, 2, 4, 1, 3, 5).reshape(k, n)
    w_kn = rtn.decode_bfp4(e, c).reshape(k, n)
    return w_kn.T.contiguous()


@torch.no_grad()
def cholesky_hinv(h_f32: torch.Tensor, *, damp_frac: float = 1.0) -> torch.Tensor:
    """Upper-triangular Cholesky factor U of H^{-1} for [K, K] or [B, K, K] floating Hessian(s).

    Replaces dead diagonal entries (diag <= 0) with the live diagonal mean (clamped >= 1e-8),
    adds damp_frac * mean(diag), and retries failing batch items with 10x / 100x / 1000x
    damping before raising RuntimeError.
    """
    damp_val = _validate_damp_frac(damp_frac, "cholesky_hinv")
    if not isinstance(h_f32, torch.Tensor) or not h_f32.is_floating_point():
        raise ValueError(f"cholesky_hinv: floating tensor needed, got {getattr(h_f32, 'dtype', type(h_f32))}")
    if h_f32.dim() not in (2, 3):
        raise ValueError(f"cholesky_hinv: expected 2-D or 3-D tensor, got shape {list(h_f32.shape)}")
    if h_f32.shape[-2] != h_f32.shape[-1] or h_f32.shape[-1] <= 0 or (h_f32.dim() == 3 and h_f32.shape[0] <= 0):
        raise ValueError(f"cholesky_hinv: invalid Hessian shape {list(h_f32.shape)}")

    batched = h_f32.dim() == 3
    h = h_f32.float().clone()
    if not bool(torch.isfinite(h).all()):
        raise ValueError(f"cholesky_hinv: non-finite values in Hessian of shape {list(h_f32.shape)}")
    if not batched:
        h = h.unsqueeze(0)

    diag = torch.diagonal(h, dim1=-2, dim2=-1)
    dead = diag <= 0
    if bool(dead.any()):
        live_mean = (diag * (~dead)).sum(dim=-1, keepdim=True) / (~dead).sum(dim=-1, keepdim=True).clamp(min=1)
        live_mean = live_mean.clamp(min=1e-8)
        diag.copy_(torch.where(dead, live_mean.expand_as(diag), diag))

    mean_diag = diag.mean(dim=-1, keepdim=True).clamp(min=1e-8)
    damp = damp_val * mean_diag  # [B, 1]
    diag += damp

    for extra in (10.0, 100.0, 1000.0, None):
        l_mat, info = torch.linalg.cholesky_ex(h)
        bad = info != 0
        if not bool(bad.any()):
            h_inv = torch.cholesky_inverse(l_mat)
            h_inv_u, u_info = torch.linalg.cholesky_ex(h_inv, upper=True)
            bad = u_info != 0
            if not bool(bad.any()):
                return h_inv_u if batched else h_inv_u[0]
        if extra is None:
            raise RuntimeError("cholesky_hinv: Hessian not positive definite after 1000x damping")
        h.diagonal(dim1=-2, dim2=-1)[bad] += extra * damp[bad]
    raise RuntimeError("cholesky_hinv: Hessian not positive definite after 1000x damping")


@torch.no_grad()
def gptq_bfp4_kn(
    w_nk: torch.Tensor,
    h_kk: torch.Tensor,
    *,
    damp_frac: float = 1.0,
    block_k: int = 128,
    exp_search: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Tensix-layout N-grouped Bfp4_b GPTQ for 2-D [N, K] + [K, K] or batched 3-D [B, N, K] + [B, K, K].

    Quantizes columns 0..K-1 in natural order with lazy block_k Cholesky error propagation.
    Returns (q_nk, exp_kn, code_kn, err_rtn, err_gptq) matching input batch dimensionality.
    """
    damp_val = _validate_damp_frac(damp_frac, "gptq_bfp4_kn")
    bk = _validate_block_k(block_k, "gptq_bfp4_kn")
    if not isinstance(w_nk, torch.Tensor) or not w_nk.is_floating_point():
        raise ValueError(f"gptq_bfp4_kn: floating W needed, got {getattr(w_nk, 'dtype', type(w_nk))}")
    if not isinstance(h_kk, torch.Tensor) or not h_kk.is_floating_point():
        raise ValueError(f"gptq_bfp4_kn: floating H needed, got {getattr(h_kk, 'dtype', type(h_kk))}")
    if w_nk.dim() not in (2, 3) or h_kk.dim() != w_nk.dim():
        raise ValueError(f"gptq_bfp4_kn: W {list(w_nk.shape)} and H {list(h_kk.shape)} must both be 2-D or both 3-D")

    batched = w_nk.dim() == 3
    n, k = w_nk.shape[-2], w_nk.shape[-1]
    if n <= 0 or k <= 0 or n % 16 != 0:
        raise ValueError(f"gptq_bfp4_kn: W shape {list(w_nk.shape)}: N must be a positive multiple of 16 and K > 0")
    if batched:
        b = w_nk.shape[0]
        if b <= 0 or h_kk.shape != (b, k, k):
            raise ValueError(f"gptq_bfp4_kn: H shape {list(h_kk.shape)} does not match ({b}, {k}, {k})")
    else:
        b = 1
        if h_kk.shape != (k, k):
            raise ValueError(f"gptq_bfp4_kn: H shape {list(h_kk.shape)} does not match ({k}, {k})")

    device = w_nk.device
    w_orig = w_nk.float() if batched else w_nk.float().unsqueeze(0)
    h = h_kk.to(device=device, dtype=torch.float32)
    if not batched:
        h = h.unsqueeze(0)
    if not bool(torch.isfinite(w_orig).all()) or not bool(torch.isfinite(h).all()):
        raise ValueError("gptq_bfp4_kn: W or H has non-finite values")

    w = w_orig.clone()

    # RTN baseline error (without exp_search)
    w_rtn_t = w_orig.transpose(1, 2).contiguous()  # [B, K, N]
    q_rtn_t, _, _ = _quant_bfp4_group16_unchecked(w_rtn_t.reshape(-1, 16), exp_search=False)
    dw_rtn = q_rtn_t.reshape(b, k, n).transpose(1, 2) - w_orig
    err_rtn = float((torch.bmm(dw_rtn, h) * dw_rtn).sum().item())

    h_inv = cholesky_hinv(h, damp_frac=damp_val)  # [B, K, K]

    q_out = torch.empty_like(w)
    exp_bkn = torch.empty((b, k, n // 16), dtype=torch.uint8, device=device)
    code_bkn = torch.empty((b, k, n), dtype=torch.uint8, device=device)

    for i1 in range(0, k, bk):
        i2 = min(i1 + bk, k)
        cnt = i2 - i1
        w1 = w[:, :, i1:i2].clone()  # [B, N, cnt]
        q1 = torch.empty_like(w1)
        err1 = torch.empty_like(w1)
        hinv1 = h_inv[:, i1:i2, i1:i2]  # [B, cnt, cnt]
        for j in range(cnt):
            col = w1[:, :, j]  # [B, N]
            d = hinv1[:, j, j].unsqueeze(1)  # [B, 1]
            q, ex, co = _quant_bfp4_group16_unchecked(col.reshape(-1, 16), exp_search=exp_search)
            q = q.reshape(b, n)
            q1[:, :, j] = q
            exp_bkn[:, i1 + j, :] = ex.reshape(b, n // 16)
            code_bkn[:, i1 + j, :] = co.reshape(b, n)
            e = (col - q) / d  # [B, N]
            err1[:, :, j] = e
            if j + 1 < cnt:
                w1[:, :, j + 1 :] -= e.unsqueeze(2) * hinv1[:, j, j + 1 :].unsqueeze(1)
        q_out[:, :, i1:i2] = q1
        if i2 < k:
            w[:, :, i2:] -= torch.bmm(err1, h_inv[:, i1:i2, i2:])

    if not bool(torch.isfinite(q_out).all()):
        raise RuntimeError("gptq_bfp4_kn: non-finite values produced during quantization")

    dw = q_out - w_orig
    err_gptq = float((torch.bmm(dw, h) * dw).sum().item())
    if batched:
        return q_out, exp_bkn, code_bkn, err_rtn, err_gptq
    return q_out[0], exp_bkn[0], code_bkn[0], err_rtn, err_gptq


@dataclasses.dataclass(frozen=True)
class QuantizedBfp4:
    tiles: bytes
    used_fallback: bool
    fallback_kind: Literal["none", "hessian", "rtn"]
    err_rtn: float
    err_gptq: float


def _has_live_diag(h: torch.Tensor) -> bool:
    return bool((torch.diagonal(h) > 0).any())


@torch.no_grad()
def quantize_expert_bfp4_gptq(
    w_nk: torch.Tensor,
    h_kk: torch.Tensor | None,
    *,
    h_fallback: torch.Tensor | None = None,
    damp_frac: float = 1.0,
    block_k: int = 128,
    exp_search: bool = True,
    n_major: bool = True,
) -> QuantizedBfp4:
    """Quantize one [N, K] expert matrix into packed 576-byte Bfp4_b tiles with fallback handling.

    If h_kk is None or has no positive diagonal entries, falls back to h_fallback when valid,
    otherwise to Bfp4_b RTN (quant_bfp4_group16 without Cholesky), reporting used_fallback=True.
    """
    damp_val = _validate_damp_frac(damp_frac, "quantize_expert_bfp4_gptq")
    bk = _validate_block_k(block_k, "quantize_expert_bfp4_gptq")
    if not isinstance(w_nk, torch.Tensor) or not w_nk.is_floating_point():
        raise ValueError(f"quantize_expert_bfp4_gptq: floating W needed, got {getattr(w_nk, 'dtype', type(w_nk))}")
    if w_nk.dim() != 2:
        raise ValueError(f"quantize_expert_bfp4_gptq: 2-D W [N, K] required, got shape {list(w_nk.shape)}")
    n, k = w_nk.shape
    if n <= 0 or k <= 0 or n % 32 != 0 or k % 32 != 0:
        raise ValueError(f"quantize_expert_bfp4_gptq: W shape {(n, k)} must be positive multiples of 32")
    w_f = w_nk.float()
    if not bool(torch.isfinite(w_f).all()):
        raise ValueError("quantize_expert_bfp4_gptq: W has non-finite values")

    hf_primary = None if h_kk is None else _validate_hessian_2d(h_kk, k, "h_kk", "quantize_expert_bfp4_gptq")
    hf_backup = (
        None if h_fallback is None else _validate_hessian_2d(h_fallback, k, "h_fallback", "quantize_expert_bfp4_gptq")
    )

    if hf_primary is not None and _has_live_diag(hf_primary):
        _, exp_kn, code_kn, err_rtn, err_gptq = gptq_bfp4_kn(
            w_f, hf_primary, damp_frac=damp_val, block_k=bk, exp_search=exp_search
        )
        tiles = pack_bfp4_kn_tiles_from_ec(exp_kn, code_kn, n_major=n_major)
        return QuantizedBfp4(tiles=tiles, used_fallback=False, fallback_kind="none", err_rtn=err_rtn, err_gptq=err_gptq)

    if hf_backup is not None and _has_live_diag(hf_backup):
        _, exp_kn, code_kn, err_rtn, err_gptq = gptq_bfp4_kn(
            w_f, hf_backup, damp_frac=damp_val, block_k=bk, exp_search=exp_search
        )
        tiles = pack_bfp4_kn_tiles_from_ec(exp_kn, code_kn, n_major=n_major)
        return QuantizedBfp4(
            tiles=tiles, used_fallback=True, fallback_kind="hessian", err_rtn=err_rtn, err_gptq=err_gptq
        )

    w_kn = w_f.T.contiguous()
    _, exp_kn, code_kn = quant_bfp4_group16(w_kn.reshape(k, n // 16, 16), exp_search=exp_search)
    tiles = pack_bfp4_kn_tiles_from_ec(exp_kn, code_kn.reshape(k, n), n_major=n_major)
    return QuantizedBfp4(tiles=tiles, used_fallback=True, fallback_kind="rtn", err_rtn=0.0, err_gptq=0.0)
