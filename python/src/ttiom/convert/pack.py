# SPDX-License-Identifier: Apache-2.0
"""Encoders for portable qwen4exp GGUF v3 tensors: dense BF16/F32 with qwen4exp weight transforms,
stacked routed experts (MXFP4 M2/RTN, Q8_0, BF16), and streaming PLE table (Q8_0, BF16)."""

import os
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType

from ttiom.convert import gguf as tg
from ttiom.convert import quant, rtn
from ttiom.convert.rules import Qwen4Config, TensorSpec
from ttiom.convert.sources import ITEMSIZE, Checkpoint, SourceError
from ttiom.convert.stats import ExpertStats

QT = GGMLQuantizationType
_CHUNK_BYTES = 16 << 20  # 16 MiB streaming chunks
_PLE_CHUNK_ROWS = 65536


def _pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> None:
    view = memoryview(data).cast("B")
    written = 0
    while written < len(view):
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError(f"pwrite wrote {n} bytes at offset {offset + written}")
        written += n


def _pread_all(fd: int, offset: int, n: int, what: str) -> np.ndarray:
    buf = np.empty(n, dtype=np.uint8)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = os.preadv(fd, [view[got:]], offset + got)
        if k == 0:
            raise SourceError(f"{what}: {n - got} bytes missing at {offset + got}")
        got += k
    return buf


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise") and length > 0:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def canonicalize_bf16(raw: bytes | np.ndarray, name: str = "") -> bytes:
    """Validate finite BF16 values and canonicalize -0 (0x8000) to +0 (0x0000)."""
    u16 = np.frombuffer(raw, dtype="<u2").copy()
    if ((u16 & 0x7F80) == 0x7F80).any():
        raise ValueError(f"{name}: contains non-finite BF16 values (NaN/Inf)")
    u16[u16 == 0x8000] = 0
    return u16.tobytes()


def canonicalize_f32(raw: bytes | np.ndarray, name: str = "") -> bytes:
    """Validate finite F32 values and canonicalize -0.0 (0x80000000) to +0.0."""
    u32 = np.frombuffer(raw, dtype="<u4").copy()
    if ((u32 & 0x7F800000) == 0x7F800000).any():
        raise ValueError(f"{name}: contains non-finite F32 values (NaN/Inf)")
    u32[u32 == 0x80000000] = 0
    return u32.tobytes()


def _bf16_raw_to_f32(raw: np.ndarray, name: str) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    if ((u16 & 0x7F80) == 0x7F80).any():
        raise ValueError(f"{name}: contains non-finite BF16 values (NaN/Inf)")
    return (u16.astype("<u4") << 16).view("<f4")


def _read_f32(checkpoint: Checkpoint, name: str) -> np.ndarray:
    info = checkpoint.tensors[name]
    raw = checkpoint.read(name)
    if info.dtype == "BF16":
        arr = _bf16_raw_to_f32(raw, name)
    elif info.dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").copy()
        if not np.isfinite(arr).all():
            raise ValueError(f"{name}: contains non-finite F32 values (NaN/Inf)")
    else:
        raise ValueError(f"{name}: unsupported source dtype {info.dtype} for F32 conversion")
    return arr.reshape(info.shape)


def _read_bf16_u16(checkpoint: Checkpoint, name: str) -> np.ndarray:
    info = checkpoint.tensors[name]
    if info.dtype != "BF16":
        raise ValueError(f"{name}: expected BF16 source, got {info.dtype}")
    raw = checkpoint.read(name)
    u16 = np.frombuffer(raw, dtype="<u2").copy()
    if ((u16 & 0x7F80) == 0x7F80).any():
        raise ValueError(f"{name}: contains non-finite BF16 values (NaN/Inf)")
    return u16.reshape(info.shape)


def _reorder_v_heads(arr: np.ndarray, dim: int, num_k_heads: int, num_v_per_k: int, head_dim: int) -> np.ndarray:
    """Reorder GDN V heads from HF grouped order to llama.cpp tiled broadcast order."""
    if num_v_per_k <= 1:
        return arr
    shape = list(arr.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [num_k_heads, num_v_per_k, head_dim] + shape[dim + 1 :]
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return np.ascontiguousarray(arr.reshape(new_shape).transpose(perm)).reshape(shape)


def pack_mxfp4_blocks(
    codes: np.ndarray | torch.Tensor,
    scales: np.ndarray | torch.Tensor,
    name: str = "",
) -> bytes:
    """Pack [N, K/2] E2M1 codes ((2j, 2j+1) per byte) + [N, K/32] E8M0 scales into ggml block_mxfp4.

    block_mxfp4 is 17 bytes per 32 elements along K: byte 0 = E8M0 scale in [S_MIN, S_MAX] ([3, 252]),
    byte 1 + j = elem[j] | (elem[16 + j] << 4) for j = 0..15, with -0 nibble (0x8) canonicalized to 0x0.
    """
    w = (codes.detach().cpu().numpy() if isinstance(codes, torch.Tensor) else np.asarray(codes)).view(np.uint8)
    s = (scales.detach().cpu().numpy() if isinstance(scales, torch.Tensor) else np.asarray(scales)).view(np.uint8)
    if s.size and (int(s.min()) < rtn.S_MIN or int(s.max()) > rtn.S_MAX):
        raise ValueError(
            f"{name}: E8M0 scale bytes outside [{rtn.S_MIN}, {rtn.S_MAX}] (min={int(s.min())}, max={int(s.max())})"
        )
    if w.ndim != 2 or w.shape[1] % 16 != 0:
        raise ValueError(f"{name}: expected 2-D codes [N, K/2] with K%32==0, got {w.shape}")
    n, half_k = w.shape
    nb = half_k // 16
    if s.shape != (n, nb):
        raise ValueError(f"{name}: incompatible MXFP4 shapes codes={w.shape}, scales={s.shape}")

    w_blocks = w.reshape(n, nb, 16)
    elems = np.empty((n, nb, 32), dtype=np.uint8)
    elems[..., 0::2] = w_blocks & 0x0F
    elems[..., 1::2] = (w_blocks >> 4) & 0x0F
    elems[elems == 0x8] = 0

    out = np.empty((n, nb, 17), dtype=np.uint8)
    out[..., 0] = s
    out[..., 1:] = elems[..., :16] | (elems[..., 16:] << 4)
    return out.tobytes()


def write_dense_tensor(checkpoint: Checkpoint, cfg: Qwen4Config, spec: TensorSpec, fd: int, offset: int) -> bytes:
    """Convert and write one dense tensor into `fd` at `offset`, returning its pieced XXH3-128 digest."""
    tr = spec.transform
    nk = cfg.linear_num_key_heads
    nv = cfg.linear_num_value_heads
    r = nv // nk if nk > 0 else 1
    hk = cfg.linear_key_head_dim
    hv = cfg.linear_value_head_dim

    # Streaming path for large 2-D verbatim tensors (e.g. token_embd.weight, output.weight).
    if tr == "verbatim" and len(spec.ne) == 2 and spec.ggml_type == QT.BF16:
        w_name = spec.sources[0]
        w_info = checkpoint.tensors[w_name]
        if w_info.dtype != "BF16":
            raise ValueError(f"{spec.name}: expected BF16 source, got {w_info.dtype}")
        n_rows, n_cols = w_info.shape
        rows_per_chunk = max(1, _CHUNK_BYTES // max(1, n_cols * 2))
        hasher = tg.Hasher()
        pos = offset
        for start in range(0, n_rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, n_rows)
            raw = checkpoint.read(w_name, rows=range(start, stop))
            buf = canonicalize_bf16(raw, name=spec.name)
            _pwrite_all(fd, buf, pos)
            hasher.update(buf)
            pos += len(buf)
        if pos - offset != spec.nbytes:
            raise ValueError(f"{spec.name}: wrote {pos - offset} bytes, expected {spec.nbytes}")
        return hasher.digest()

    if tr == "verbatim":
        if spec.ggml_type == QT.F32:
            buf = canonicalize_f32(_read_f32(checkpoint, spec.sources[0]), name=spec.name)
        elif spec.ggml_type == QT.BF16:
            buf = canonicalize_bf16(_read_bf16_u16(checkpoint, spec.sources[0]), name=spec.name)
        else:
            raise ValueError(f"{spec.name}: unsupported verbatim type {spec.ggml_type.name}")
    elif tr == "norm_plus_one":
        arr = _read_f32(checkpoint, spec.sources[0]) + np.float32(1.0)
        buf = canonicalize_f32(arr, name=spec.name)
    elif tr == "squeeze":
        arr = np.squeeze(_read_f32(checkpoint, spec.sources[0]))
        buf = canonicalize_f32(np.ascontiguousarray(arr), name=spec.name)
    elif tr == "concat_dim0":
        a = _read_bf16_u16(checkpoint, spec.sources[0])
        b = _read_bf16_u16(checkpoint, spec.sources[1])
        buf = canonicalize_bf16(np.ascontiguousarray(np.concatenate([a, b], axis=0)), name=spec.name)
    elif tr == "concat_dim1":
        a = _read_bf16_u16(checkpoint, spec.sources[0])
        b = _read_bf16_u16(checkpoint, spec.sources[1])
        buf = canonicalize_bf16(np.ascontiguousarray(np.concatenate([a, b], axis=1)), name=spec.name)
    elif tr == "gdn_qkv_gate":
        qkv = _read_bf16_u16(checkpoint, spec.sources[0])
        z = _read_bf16_u16(checkpoint, spec.sources[1])
        qk_dim = 2 * nk * hk
        v = _reorder_v_heads(qkv[qk_dim:], 0, nk, r, hv)
        qkv_r = np.concatenate([qkv[:qk_dim], v], axis=0)
        z_r = _reorder_v_heads(z, 0, nk, r, hv)
        buf = canonicalize_bf16(np.ascontiguousarray(np.concatenate([qkv_r, z_r], axis=0)), name=spec.name)
    elif tr == "gdn_conv1d":
        arr = np.squeeze(_read_f32(checkpoint, spec.sources[0]))
        qk_dim = 2 * nk * hk
        v = _reorder_v_heads(arr[qk_dim:], 0, nk, r, hv)
        out = np.ascontiguousarray(np.concatenate([arr[:qk_dim], v], axis=0))
        buf = canonicalize_f32(out, name=spec.name)
    elif tr == "gdn_vec":
        arr = _read_f32(checkpoint, spec.sources[0])
        out = _reorder_v_heads(arr[:, None], 0, nk, r, 1)[:, 0]
        buf = canonicalize_f32(np.ascontiguousarray(out), name=spec.name)
    elif tr == "gdn_ssm_a":
        arr = _read_f32(checkpoint, spec.sources[0])
        reordered = _reorder_v_heads(arr[:, None], 0, nk, r, 1)[:, 0]
        out = -np.exp(reordered.astype(np.float32))
        buf = canonicalize_f32(np.ascontiguousarray(out), name=spec.name)
    elif tr == "gdn_beta_alpha":
        b = _reorder_v_heads(_read_bf16_u16(checkpoint, spec.sources[0]), 0, nk, r, 1)
        a = _reorder_v_heads(_read_bf16_u16(checkpoint, spec.sources[1]), 0, nk, r, 1)
        buf = canonicalize_bf16(np.ascontiguousarray(np.concatenate([b, a], axis=0)), name=spec.name)
    elif tr == "gdn_out":
        arr = _read_bf16_u16(checkpoint, spec.sources[0])
        out = _reorder_v_heads(arr, 1, nk, r, hv)
        buf = canonicalize_bf16(np.ascontiguousarray(out), name=spec.name)
    elif tr == "indexer_q":
        qk = _read_bf16_u16(checkpoint, spec.sources[0])
        n_q = cfg.indexer_n_heads * cfg.indexer_head_dim
        buf = canonicalize_bf16(np.ascontiguousarray(qk[:n_q]), name=spec.name)
    elif tr == "indexer_k":
        qk = _read_bf16_u16(checkpoint, spec.sources[0])
        n_q = cfg.indexer_n_heads * cfg.indexer_head_dim
        buf = canonicalize_bf16(np.ascontiguousarray(qk[n_q:]), name=spec.name)
    else:
        raise ValueError(f"{spec.name}: unknown transform {tr!r}")

    if len(buf) != spec.nbytes:
        raise ValueError(f"{spec.name}: encoded {len(buf)} bytes, expected {spec.nbytes}")
    _pwrite_all(fd, buf, offset)
    return tg.cs(buf)


def write_routed_exps(
    checkpoint: Checkpoint,
    spec: TensorSpec,
    fd: int,
    offset: int,
    expert_stats: ExpertStats | None = None,
) -> bytes:
    """Stack experts E = 0..n_experts-1 into `fd` at `offset` in MXFP4 (M2/RTN), Q8_0, or BF16."""
    assert spec.layer is not None and spec.matrix is not None
    src = spec.sources[0]
    k, n, n_experts = spec.ne
    slice_bytes = spec.nbytes // n_experts
    row_range = range(0, n) if spec.matrix == "gate" else range(n, 2 * n) if spec.matrix == "up" else None
    which = "down" if spec.matrix == "down" else "gate_up"

    hasher = tg.Hasher()
    for e in range(n_experts):
        raw = checkpoint.read(src, rows=row_range, at=(e,))
        u16 = np.frombuffer(raw, dtype="<u2")
        if ((u16 & 0x7F80) == 0x7F80).any():
            raise ValueError(f"{spec.name}[{e}]: contains non-finite BF16 values (NaN/Inf)")
        if spec.ggml_type == QT.BF16:
            buf = canonicalize_bf16(raw, name=f"{spec.name}[{e}]")
        else:
            w = torch.from_numpy(u16.copy()).view(torch.bfloat16).reshape(n, k)
            if spec.ggml_type == QT.MXFP4:
                if expert_stats is not None:
                    h_mat = expert_stats.hessian(spec.layer, e, which)
                    codes, scales = quant.m2(w, h_mat)
                else:
                    codes, scales = rtn.mxfp4(w)
                buf = pack_mxfp4_blocks(codes, scales, name=f"{spec.name}[{e}]")
            elif spec.ggml_type == QT.Q8_0:
                buf = rtn.q8_0(w).numpy().tobytes()
            else:
                raise ValueError(f"{spec.name}: unsupported routed expert type {spec.ggml_type.name}")
        if len(buf) != slice_bytes:
            raise ValueError(f"{spec.name}[{e}]: encoded {len(buf)} bytes, expected {slice_bytes}")
        _pwrite_all(fd, buf, offset + e * slice_bytes)
        hasher.update(buf)
    return hasher.digest()


def write_ple_embed(checkpoint: Checkpoint, spec: TensorSpec, fd: int, offset: int) -> bytes:
    """Stream PLE shards into `fd` at `offset` in Q8_0 or BF16 with POSIX_FADV_DONTNEED on src and dst."""
    head_dim, total_rows = spec.ne
    out_row_bytes = spec.nbytes // total_rows
    hasher = tg.Hasher()
    pos = offset

    for shard_name in spec.sources:
        info = checkpoint.tensors[shard_name]
        if info.dtype != "BF16":
            raise ValueError(f"{shard_name}: expected BF16 PLE shard, got {info.dtype}")
        shard_rows = info.shape[0]
        src_row_bytes = head_dim * ITEMSIZE[info.dtype]
        src_fd = os.open(checkpoint.dir / info.file, os.O_RDONLY)
        try:
            for start in range(0, shard_rows, _PLE_CHUNK_ROWS):
                stop = min(start + _PLE_CHUNK_ROWS, shard_rows)
                n_rows = stop - start
                src_off = info.offset + start * src_row_bytes
                src_len = n_rows * src_row_bytes
                raw = _pread_all(src_fd, src_off, src_len, f"{shard_name}[{start}:{stop}]")
                _fadvise_dontneed(src_fd, src_off, src_len)

                u16 = np.frombuffer(raw, dtype="<u2")
                if ((u16 & 0x7F80) == 0x7F80).any():
                    raise ValueError(f"{spec.name}: non-finite BF16 in {shard_name}[{start}:{stop}]")
                if spec.ggml_type == QT.Q8_0:
                    w = torch.from_numpy(u16.copy()).view(torch.bfloat16).reshape(n_rows, head_dim)
                    buf = rtn.q8_0(w).numpy().tobytes()
                elif spec.ggml_type == QT.BF16:
                    buf = canonicalize_bf16(raw, name=spec.name)
                else:
                    raise ValueError(f"{spec.name}: unsupported PLE type {spec.ggml_type.name}")
                if len(buf) != n_rows * out_row_bytes:
                    raise ValueError(f"{spec.name}: chunk size {len(buf)} != {n_rows * out_row_bytes}")
                _pwrite_all(fd, buf, pos)
                _fadvise_dontneed(fd, pos, len(buf))
                hasher.update(buf)
                pos += len(buf)
        finally:
            os.close(src_fd)

    if pos - offset != spec.nbytes:
        raise ValueError(f"{spec.name}: wrote {pos - offset} bytes, expected {spec.nbytes}")
    return hasher.digest()


def write_tensor_to_file(
    checkpoint: Checkpoint,
    cfg: Qwen4Config,
    shard_path: Path,
    spec: TensorSpec,
    offset: int,
    *,
    expert_stats: ExpertStats | None = None,
) -> bytes:
    """Worker entry point: open `shard_path` and write one tensor at `offset`."""
    fd = os.open(shard_path, os.O_RDWR)
    try:
        if spec.kind == "dense":
            return write_dense_tensor(checkpoint, cfg, spec, fd, offset)
        if spec.kind == "routed_exps":
            # The expert statistics cover the trunk's layers only: the MTP layer's experts are RTN.
            trunk = spec.layer is not None and spec.layer < cfg.num_hidden_layers
            return write_routed_exps(checkpoint, spec, fd, offset, expert_stats=expert_stats if trunk else None)
        if spec.kind == "ple_embed":
            return write_ple_embed(checkpoint, spec, fd, offset)
        raise ValueError(f"{spec.name}: unexpected tensor kind {spec.kind!r}")
    finally:
        os.close(fd)
