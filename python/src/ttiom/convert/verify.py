# SPDX-License-Identifier: Apache-2.0
"""Portable qwen4exp GGUF v3 verifier.

Checks structure, metadata, sharding, tensor shapes/types, and finite/canonical values.
"""

import argparse
import dataclasses
import re
from pathlib import Path

import gguf
import numpy as np

from ttiom.convert import gguf as tg
from ttiom.convert import rtn, rules

QT = gguf.GGMLQuantizationType
_SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$")
_CHUNK_BYTES = 16 << 20  # 16 MiB

_REQUIRED_QWEN4_KEYS = (
    "qwen4exp.embedding_length",
    "qwen4exp.block_count",
    "qwen4exp.hyper_connection.count",
    "qwen4exp.hyper_connection.low_rank",
    "qwen4exp.attention.layer_norm_rms_epsilon",
    "qwen4exp.attention.head_count",
    "qwen4exp.attention.head_count_kv",
    "qwen4exp.attention.key_length",
    "qwen4exp.rope.freq_base",
    "qwen4exp.rope.dimension_count",
    "qwen4exp.attention.indexer.head_count",
    "qwen4exp.attention.indexer.key_length",
    "qwen4exp.attention.indexer.top_k",
    "qwen4exp.attention.compress_ratios",
    "qwen4exp.ssm.group_count",
    "qwen4exp.ssm.time_step_rank",
    "qwen4exp.ssm.state_size",
    "qwen4exp.ssm.inner_size",
    "qwen4exp.ssm.conv_kernel",
    "qwen4exp.expert_count",
    "qwen4exp.expert_used_count",
    "qwen4exp.expert_feed_forward_length",
    "qwen4exp.expert_shared_feed_forward_length",
)

_REQUIRED_PLE_KEYS = (
    "qwen4exp.ple.ngram_size",
    "qwen4exp.ple.heads_per_ngram",
    "qwen4exp.ple.conv_kernel",
    "qwen4exp.ple.eos_token_id",
    "qwen4exp.embedding_length_per_layer_input",
    "qwen4exp.ple.layer_multipliers",
    "qwen4exp.ple.head_offsets",
    "qwen4exp.ple.head_vocab_sizes",
)

_REQUIRED_TOKENIZER_KEYS = (
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
)

_ALLOWED_ROUTED_TYPES = (QT.MXFP4, QT.Q8_0, QT.BF16)
_ALLOWED_PLE_TYPES = (QT.Q8_0, QT.BF16)


class VerifyError(ValueError):
    """Portable qwen4exp GGUF verification failed."""


@dataclasses.dataclass(frozen=True)
class VerifySummary:
    shard_count: int
    tensor_count: int
    total_bytes: int


def _user_keys(reader: gguf.GGUFReader) -> list[str]:
    return [k for k in reader.fields if not k.startswith("GGUF.")]


def _get(reader: gguf.GGUFReader, key: str, path: Path):
    field = reader.get_field(key)
    if field is None:
        raise VerifyError(f"{path.name}: missing required metadata key {key!r}")
    return field.contents()


def _discover_shards(path: Path) -> tuple[list[Path], list[gguf.GGUFReader]]:
    if not path.is_file():
        raise VerifyError(f"{path}: file does not exist")
    try:
        initial = gguf.GGUFReader(path)
    except Exception as err:
        raise VerifyError(f"{path.name}: failed to parse GGUF header: {err}") from err

    split_count_field = initial.get_field("split.count")
    if split_count_field is None:
        return [path], [initial]

    count = int(split_count_field.contents())
    if count <= 1:
        raise VerifyError(f"{path.name}: single-file portable GGUF must omit split.count (found {count})")

    m = _SHARD_RE.match(path.name)
    if not m:
        raise VerifyError(f"{path.name}: multi-shard filename must match <prefix>-<NNNNN>-of-<MMMMM>.gguf")
    prefix, one_based, total = m.group(1), int(m.group(2)), int(m.group(3))
    if total != count:
        raise VerifyError(f"{path.name}: filename shard count {total} != split.count {count}")
    if not (1 <= one_based <= total):
        raise VerifyError(f"{path.name}: filename shard index {one_based} out of range 1..{total}")

    paths: list[Path] = []
    readers: list[gguf.GGUFReader] = []
    for idx in range(count):
        shard_path = path.parent / f"{prefix}-{idx + 1:05d}-of-{count:05d}.gguf"
        if not shard_path.is_file():
            raise VerifyError(f"{shard_path.name}: missing shard {idx + 1} of {count}")
        paths.append(shard_path)
        if idx == one_based - 1:
            readers.append(initial)
        else:
            try:
                readers.append(gguf.GGUFReader(shard_path))
            except Exception as err:
                raise VerifyError(f"{shard_path.name}: failed to parse GGUF header: {err}") from err
    return paths, readers


def _check_tensor_values(path: Path, tensor) -> None:
    """Stream-verify finite & canonical values of one tensor payload."""
    ttype = tensor.tensor_type
    nbytes = int(tensor.n_bytes)
    offset = int(tensor.data_offset)
    name = tensor.name

    with open(path, "rb") as f:
        f.seek(offset)
        remaining = nbytes
        if ttype == QT.BF16:
            chunk_sz = (_CHUNK_BYTES // 2) * 2
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % 2 != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                u16 = np.frombuffer(raw, dtype="<u2")
                if ((u16 & 0x7F80) == 0x7F80).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-finite BF16 value")
                if (u16 == 0x8000).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-canonical -0 BF16 value")
                remaining -= len(raw)
        elif ttype == QT.F32:
            chunk_sz = (_CHUNK_BYTES // 4) * 4
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % 4 != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                u32 = np.frombuffer(raw, dtype="<u4")
                if ((u32 & 0x7F800000) == 0x7F800000).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-finite F32 value")
                if (u32 == 0x80000000).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-canonical -0 F32 value")
                remaining -= len(raw)
        elif ttype == QT.MXFP4:
            if nbytes % 17 != 0:
                raise VerifyError(f"{path.name}: {name}: MXFP4 byte size {nbytes} is not a multiple of 17")
            chunk_sz = (_CHUNK_BYTES // 17) * 17
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % 17 != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 17)
                scales = blocks[:, 0]
                if (scales < rtn.S_MIN).any() or (scales > rtn.S_MAX).any():
                    raise VerifyError(f"{path.name}: {name}: MXFP4 E8M0 scale outside [{rtn.S_MIN}, {rtn.S_MAX}]")
                packed = blocks[:, 1:]
                if ((packed & 0x0F) == 0x8).any() or (((packed >> 4) & 0x0F) == 0x8).any():
                    raise VerifyError(f"{path.name}: {name}: MXFP4 contains non-canonical -0 nibble (0x8)")
                remaining -= len(raw)
        elif ttype == QT.Q8_0:
            if nbytes % 34 != 0:
                raise VerifyError(f"{path.name}: {name}: Q8_0 byte size {nbytes} is not a multiple of 34")
            chunk_sz = (_CHUNK_BYTES // 34) * 34
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % 34 != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
                scales_u16 = np.ascontiguousarray(blocks[:, :2]).view("<u2").reshape(-1)
                if ((scales_u16 & 0x7C00) == 0x7C00).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-finite Q8_0 scale (fp16 NaN/Inf)")
                remaining -= len(raw)


def verify(path: Path | str, *, check_values: bool = True) -> VerifySummary:
    """Verify a portable qwen4exp GGUF v3 file or shard set. Raises VerifyError on any violation."""
    paths, readers = _discover_shards(Path(path))
    n_shards = len(paths)
    total_bytes = sum(p.stat().st_size for p in paths)

    declared_total: int | None = None
    actual_total = 0
    for idx, (sp, r) in enumerate(zip(paths, readers, strict=True)):
        ver = r.get_field("GGUF.version")
        if ver is None or int(ver.contents()) != 3:
            raise VerifyError(f"{sp.name}: expected GGUF version 3, got {ver.contents() if ver else None}")
        align = r.get_field("general.alignment")
        if align is None or int(align.contents()) != tg.ALIGNMENT:
            raise VerifyError(
                f"{sp.name}: expected general.alignment == {tg.ALIGNMENT}, got {align.contents() if align else None}"
            )
        keys = _user_keys(r)
        for k in keys:
            if k.startswith(("ttiom-", "ttiom.")) or "header_pad" in k:
                raise VerifyError(f"{sp.name}: forbidden key {k!r} in portable GGUF")
        if n_shards == 1:
            for sk in ("split.no", "split.count", "split.tensors.count"):
                if r.get_field(sk) is not None:
                    raise VerifyError(f"{sp.name}: single-file portable GGUF must omit {sk}")
        else:
            if int(_get(r, "split.no", sp)) != idx:
                raise VerifyError(f"{sp.name}: split.no != {idx}")
            if int(_get(r, "split.count", sp)) != n_shards:
                raise VerifyError(f"{sp.name}: split.count != {n_shards}")
            tc = int(_get(r, "split.tensors.count", sp))
            if declared_total is None:
                declared_total = tc
            elif tc != declared_total:
                raise VerifyError(f"{sp.name}: split.tensors.count {tc} != shard 0 value {declared_total}")
        if idx > 0:
            for k in keys:
                if k == "general.architecture" or k.startswith(("qwen4exp.", "tokenizer.")):
                    raise VerifyError(f"{sp.name}: metadata key {k!r} is only allowed on shard 0")
        actual_total += len(r.tensors)

    if n_shards > 1 and actual_total != declared_total:
        raise VerifyError(f"{paths[0].name}: total tensors {actual_total} != split.tensors.count {declared_total}")

    p0, r0 = paths[0], readers[0]
    arch = _get(r0, "general.architecture", p0)
    if arch != rules.ARCH:
        raise VerifyError(f"{p0.name}: general.architecture is {arch!r}, expected {rules.ARCH!r}")
    for key in _REQUIRED_QWEN4_KEYS:
        _get(r0, key, p0)
    for key in _REQUIRED_TOKENIZER_KEYS:
        _get(r0, key, p0)

    dim = int(_get(r0, "qwen4exp.embedding_length", p0))
    block_count = int(_get(r0, "qwen4exp.block_count", p0))
    nextn_field = r0.get_field("qwen4exp.nextn_predict_layers")
    n_layers = block_count - (int(nextn_field.contents()) if nextn_field is not None else 0)
    hc = int(_get(r0, "qwen4exp.hyper_connection.count", p0))
    hc_lr = int(_get(r0, "qwen4exp.hyper_connection.low_rank", p0))
    n_heads = int(_get(r0, "qwen4exp.attention.head_count", p0))
    n_kv_heads = int(_get(r0, "qwen4exp.attention.head_count_kv", p0))
    head_dim = int(_get(r0, "qwen4exp.attention.key_length", p0))
    idx_heads = int(_get(r0, "qwen4exp.attention.indexer.head_count", p0))
    idx_dim = int(_get(r0, "qwen4exp.attention.indexer.key_length", p0))
    compress_ratios = [int(x) for x in _get(r0, "qwen4exp.attention.compress_ratios", p0)]
    ssm_k_heads = int(_get(r0, "qwen4exp.ssm.group_count", p0))
    ssm_v_heads = int(_get(r0, "qwen4exp.ssm.time_step_rank", p0))
    ssm_k_dim = int(_get(r0, "qwen4exp.ssm.state_size", p0))
    ssm_inner = int(_get(r0, "qwen4exp.ssm.inner_size", p0))
    ssm_conv = int(_get(r0, "qwen4exp.ssm.conv_kernel", p0))
    n_experts = int(_get(r0, "qwen4exp.expert_count", p0))
    inter_raw = _get(r0, "qwen4exp.expert_feed_forward_length", p0)
    inter = int(inter_raw[0]) if isinstance(inter_raw, list) else int(inter_raw)
    sh_inter = int(_get(r0, "qwen4exp.expert_shared_feed_forward_length", p0))

    if dim <= 0 or n_layers <= 0 or n_experts <= 0 or inter <= 0 or hc <= 1:
        raise VerifyError(f"{p0.name}: invalid non-positive model dimensions")
    if ssm_v_heads <= 0 or ssm_inner % ssm_v_heads != 0:
        raise VerifyError(f"{p0.name}: ssm.inner_size {ssm_inner} not divisible by ssm.time_step_rank {ssm_v_heads}")
    ssm_v_dim = ssm_inner // ssm_v_heads
    if len(compress_ratios) < block_count:
        raise VerifyError(
            f"{p0.name}: attention.compress_ratios length {len(compress_ratios)} < block_count {block_count}"
        )

    rec_field = r0.get_field("qwen4exp.attention.recurrent_layers")
    if rec_field is not None:
        is_rec = [bool(x) for x in rec_field.contents()[:block_count]]
        if len(is_rec) < block_count:
            raise VerifyError(f"{p0.name}: attention.recurrent_layers length {len(is_rec)} < block_count {block_count}")
    else:
        fa_field = r0.get_field("qwen4exp.full_attention_interval")
        interval = int(fa_field.contents()) if fa_field is not None else 4
        is_rec = [(i + 1) % interval != 0 for i in range(n_layers)] + [False] * (block_count - n_layers)
    for layer in range(n_layers, block_count):
        if is_rec[layer] or compress_ratios[layer] <= 0:
            raise VerifyError(f"{p0.name}: MTP layer {layer} must be a QSA layer in recurrent_layers/compress_ratios")

    tokens = _get(r0, "tokenizer.ggml.tokens", p0)
    token_types = _get(r0, "tokenizer.ggml.token_type", p0)
    vocab_field = r0.get_field("qwen4exp.vocab_size")
    vocab_size = int(vocab_field.contents()) if vocab_field is not None else len(tokens)
    if len(tokens) != vocab_size or len(token_types) != vocab_size:
        raise VerifyError(
            f"{p0.name}: tokenizer length ({len(tokens)}/{len(token_types)}) != vocab_size ({vocab_size})"
        )

    ple_layers_field = r0.get_field("qwen4exp.ple.layers")
    ple_layers = [int(x) for x in ple_layers_field.contents()] if ple_layers_field is not None else []
    if ple_layers:
        for key in _REQUIRED_PLE_KEYS:
            _get(r0, key, p0)

    tensors_by_name: dict[str, tuple[Path, object]] = {}
    for sp, r in zip(paths, readers, strict=True):
        fsize = sp.stat().st_size
        for t in r.tensors:
            if t.name in tensors_by_name:
                raise VerifyError(f"{sp.name}: duplicate tensor {t.name!r}")
            off = int(t.data_offset)
            nb = int(t.n_bytes)
            if off % tg.ALIGNMENT != 0:
                raise VerifyError(f"{sp.name}: {t.name}: data_offset {off} is not {tg.ALIGNMENT}-byte aligned")
            if off + nb > fsize:
                raise VerifyError(f"{sp.name}: {t.name}: extends past file end ({off + nb} > {fsize})")
            tensors_by_name[t.name] = (sp, t)

    def expect_tensor(name: str, allowed_types: tuple[QT, ...], allowed_nes: tuple[list[int], ...]) -> None:
        if name not in tensors_by_name:
            raise VerifyError(f"{p0.name}: missing required tensor {name!r}")
        sp, t = tensors_by_name[name]
        if t.tensor_type not in allowed_types:
            want = "/".join(x.name for x in allowed_types)
            raise VerifyError(f"{sp.name}: {name}: type {t.tensor_type.name}, expected {want}")
        got_ne = [int(x) for x in t.shape]
        if got_ne not in allowed_nes:
            raise VerifyError(f"{sp.name}: {name}: ne {got_ne}, expected one of {list(allowed_nes)}")

    hc_dim = hc * dim
    key_dim = ssm_k_heads * ssm_k_dim
    val_dim = ssm_v_heads * ssm_v_dim
    conv_dim = 2 * key_dim + val_dim

    expect_tensor("token_embd.weight", (QT.BF16,), ([dim, vocab_size],))
    if "output.weight" in tensors_by_name:
        expect_tensor("output.weight", (QT.BF16,), ([dim, vocab_size],))
    expect_tensor("output_hc_norm.weight", (QT.F32,), ([hc_dim], [dim, hc]))
    expect_tensor("output_hc_down.weight", (QT.BF16,), ([hc_dim, hc_lr],))
    expect_tensor("output_hc_up.weight", (QT.BF16,), ([hc_lr, hc_dim],))

    def check_layer(layer: int, recurrent: bool, ple: bool) -> None:
        p = f"blk.{layer}."
        for part in ("attn", "ffn"):
            expect_tensor(f"{p}hc_{part}_norm.weight", (QT.F32,), ([hc_dim], [dim, hc]))
            if f"{p}hc_{part}_down_inject.weight" in tensors_by_name:
                expect_tensor(f"{p}hc_{part}_down_inject.weight", (QT.BF16,), ([hc_dim, hc_lr + hc],))
            else:
                expect_tensor(f"{p}hc_{part}_down.weight", (QT.BF16,), ([hc_dim, hc_lr],))
                expect_tensor(f"{p}hc_{part}_inject.weight", (QT.BF16,), ([hc_dim, hc],))
            expect_tensor(f"{p}hc_{part}_up.weight", (QT.BF16,), ([hc_lr, hc_dim],))

        if recurrent:
            if f"{p}attn_qkv_gate.weight" in tensors_by_name:
                expect_tensor(f"{p}attn_qkv_gate.weight", (QT.BF16,), ([dim, conv_dim + val_dim],))
            else:
                expect_tensor(f"{p}attn_qkv.weight", (QT.BF16,), ([dim, conv_dim],))
                expect_tensor(f"{p}attn_gate.weight", (QT.BF16,), ([dim, val_dim],))
            expect_tensor(f"{p}ssm_conv1d.weight", (QT.F32,), ([ssm_conv, conv_dim],))
            expect_tensor(f"{p}ssm_dt.bias", (QT.F32,), ([ssm_v_heads],))
            expect_tensor(f"{p}ssm_a", (QT.F32,), ([ssm_v_heads],))
            if f"{p}ssm_beta_alpha.weight" in tensors_by_name:
                expect_tensor(f"{p}ssm_beta_alpha.weight", (QT.BF16,), ([dim, 2 * ssm_v_heads],))
            else:
                expect_tensor(f"{p}ssm_beta.weight", (QT.BF16,), ([dim, ssm_v_heads],))
                expect_tensor(f"{p}ssm_alpha.weight", (QT.BF16,), ([dim, ssm_v_heads],))
            expect_tensor(f"{p}ssm_norm.weight", (QT.F32,), ([ssm_v_dim],))
            expect_tensor(f"{p}ssm_out.weight", (QT.BF16,), ([val_dim, dim],))
        else:
            q_out = 2 * n_heads * head_dim
            kv_out = n_kv_heads * head_dim
            if f"{p}attn_qkv.weight" in tensors_by_name:
                expect_tensor(f"{p}attn_qkv.weight", (QT.BF16,), ([dim, q_out + 2 * kv_out],))
            else:
                expect_tensor(f"{p}attn_q.weight", (QT.BF16,), ([dim, q_out],))
                expect_tensor(f"{p}attn_k.weight", (QT.BF16,), ([dim, kv_out],))
                expect_tensor(f"{p}attn_v.weight", (QT.BF16,), ([dim, kv_out],))
            expect_tensor(f"{p}attn_output.weight", (QT.BF16,), ([n_heads * head_dim, dim],))
            expect_tensor(f"{p}attn_q_norm.weight", (QT.F32,), ([head_dim],))
            expect_tensor(f"{p}attn_k_norm.weight", (QT.F32,), ([head_dim],))
            expect_tensor(f"{p}indexer.q_proj.weight", (QT.BF16,), ([dim, idx_heads * idx_dim],))
            expect_tensor(f"{p}indexer.k_proj.weight", (QT.BF16,), ([dim, idx_dim],))
            expect_tensor(f"{p}indexer.q_norm.weight", (QT.F32,), ([idx_dim],))
            expect_tensor(f"{p}indexer.k_norm.weight", (QT.F32,), ([idx_dim],))

        if ple:
            ple_conv = int(_get(r0, "qwen4exp.ple.conv_kernel", p0))
            expect_tensor(f"{p}ple_key.weight", (QT.BF16,), ([dim, hc_dim],))
            expect_tensor(f"{p}ple_value.weight", (QT.BF16,), ([dim, dim],))
            expect_tensor(f"{p}ple_norm_key.weight", (QT.F32,), ([hc_dim], [dim, hc]))
            expect_tensor(f"{p}ple_norm_query.weight", (QT.F32,), ([hc_dim], [dim, hc]))
            expect_tensor(f"{p}ple_norm_conv.weight", (QT.F32,), ([hc_dim], [dim, hc]))
            expect_tensor(f"{p}ple_conv1d.weight", (QT.F32,), ([ple_conv, hc_dim], [ple_conv, 1, hc_dim]))

        expect_tensor(f"{p}ffn_gate_inp.weight", (QT.BF16,), ([dim, n_experts],))
        expect_tensor(f"{p}ffn_gate_inp_shexp.weight", (QT.F32, QT.BF16), ([dim], [dim, 1]))
        expect_tensor(f"{p}ffn_gate_shexp.weight", (QT.BF16,), ([dim, sh_inter],))
        expect_tensor(f"{p}ffn_up_shexp.weight", (QT.BF16,), ([dim, sh_inter],))
        expect_tensor(f"{p}ffn_down_shexp.weight", (QT.BF16,), ([sh_inter, dim],))

        if f"{p}ffn_gate_up_exps.weight" in tensors_by_name:
            expect_tensor(f"{p}ffn_gate_up_exps.weight", _ALLOWED_ROUTED_TYPES, ([dim, 2 * inter, n_experts],))
        else:
            expect_tensor(f"{p}ffn_gate_exps.weight", _ALLOWED_ROUTED_TYPES, ([dim, inter, n_experts],))
            expect_tensor(f"{p}ffn_up_exps.weight", _ALLOWED_ROUTED_TYPES, ([dim, inter, n_experts],))
        expect_tensor(f"{p}ffn_down_exps.weight", _ALLOWED_ROUTED_TYPES, ([inter, dim, n_experts],))

    for layer in range(n_layers):
        check_layer(layer, is_rec[layer], layer in ple_layers)
    for layer in range(n_layers, block_count):  # the MTP layers: a QSA layer without PLE, plus nextn.*
        check_layer(layer, False, False)
        p = f"blk.{layer}.nextn."
        expect_tensor(f"{p}eh_proj.weight", (QT.BF16,), ([2 * dim, dim],))
        expect_tensor(f"{p}enorm.weight", (QT.F32,), ([dim],))
        expect_tensor(f"{p}hnorm.weight", (QT.F32,), ([hc_dim], [dim, hc]))
        expect_tensor(f"{p}hc_head_norm.weight", (QT.F32,), ([hc_dim], [dim, hc]))
        expect_tensor(f"{p}hc_head_down.weight", (QT.BF16,), ([hc_dim, hc_lr],))
        expect_tensor(f"{p}hc_head_up.weight", (QT.BF16,), ([hc_lr, hc_dim],))

    if ple_layers:
        ple_head_dim = int(_get(r0, "qwen4exp.embedding_length_per_layer_input", p0))
        ngram_size = int(_get(r0, "qwen4exp.ple.ngram_size", p0))
        heads_per_ngram = int(_get(r0, "qwen4exp.ple.heads_per_ngram", p0))
        n_ple_heads = (ngram_size - 1) * heads_per_ngram
        mults = [int(x) for x in _get(r0, "qwen4exp.ple.layer_multipliers", p0)]
        offsets = [int(x) for x in _get(r0, "qwen4exp.ple.head_offsets", p0)]
        vocabs = [int(x) for x in _get(r0, "qwen4exp.ple.head_vocab_sizes", p0)]
        if len(mults) != ngram_size:
            raise VerifyError(f"{p0.name}: ple.layer_multipliers length {len(mults)} != ngram_size {ngram_size}")
        if len(offsets) != n_ple_heads or len(vocabs) != n_ple_heads:
            raise VerifyError(f"{p0.name}: ple head arrays length ({len(offsets)}, {len(vocabs)}) != {n_ple_heads}")
        if "per_layer_token_embd.weight" not in tensors_by_name:
            raise VerifyError(f"{p0.name}: missing required tensor 'per_layer_token_embd.weight'")
        sp_ple, t_ple = tensors_by_name["per_layer_token_embd.weight"]
        if t_ple.tensor_type not in _ALLOWED_PLE_TYPES:
            raise VerifyError(
                f"{sp_ple.name}: per_layer_token_embd.weight: type {t_ple.tensor_type.name}, expected Q8_0/BF16"
            )
        ple_ne = [int(x) for x in t_ple.shape]
        if len(ple_ne) != 2 or ple_ne[0] != ple_head_dim:
            raise VerifyError(
                f"{sp_ple.name}: per_layer_token_embd.weight: ne {ple_ne}, expected [{ple_head_dim}, <rows>]"
            )
        ple_rows = ple_ne[1]
        for h, (off, vs) in enumerate(zip(offsets, vocabs, strict=True)):
            if vs <= 0 or off + vs > ple_rows:
                raise VerifyError(
                    f"{p0.name}: PLE head {h}: range [{off}, {off + vs}) out of per_layer_token_embd rows {ple_rows}"
                )

    if check_values:
        for sp, t in tensors_by_name.values():
            _check_tensor_values(sp, t)

    return VerifySummary(shard_count=n_shards, tensor_count=actual_total, total_bytes=total_bytes)


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "verify a portable qwen4exp GGUF v3 file or shard set"
    parser = subparsers.add_parser("verify", help=text, description=text)
    parser.add_argument("path", type=Path, help="path to the .gguf file or any shard")
    return parser


def run(args: argparse.Namespace) -> int:
    summary = verify(args.path)
    print(
        f"verified {args.path}: {summary.shard_count} shard(s), {summary.tensor_count} tensors, {summary.total_bytes} B"
    )
    return 0
