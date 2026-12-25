# SPDX-License-Identifier: Apache-2.0
"""Portable qwen4exp GGUF source adapter (GgufCardSource) for `ttiom-convert card`."""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFValueType

from ttiom.convert import card_gguf, card_pack, gguf_dequant, rules
from ttiom.convert import gguf as tg
from ttiom.convert.card_gguf import CardType, align_up
from ttiom.convert.card_plan import (
    CardPlanError,
    CardTensorSpec,
    _priv_bank_local,
    _priv_fused_gr_down,
    _priv_interleaved,
    _std_dense,
)
from ttiom.convert.card_profile import CardProfile, make_slot_pages_descriptor
from ttiom.convert.pack import _pwrite_all

QT = GGMLQuantizationType
VT = GGUFValueType

_SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$")
_HASH_CHUNK_BYTES = 16 << 20  # 16 MiB
_AUTO_BFP8_DENSE_TYPES = frozenset({int(QT.Q6_K), int(QT.Q5_K), int(QT.Q4_K), int(QT.MXFP4)})


@dataclasses.dataclass(frozen=True)
class GgufTensorLoc:
    """Picklable location of one tensor inside a portable GGUF shard set."""

    shard_path: Path
    name: str
    type_id: int
    ne: tuple[int, ...]
    data_offset: int
    nbytes: int


def _refuse_card_file(path: Path) -> None:
    raise CardPlanError(
        f"{path.name}: input is already a Card File (cannot double-convert); "
        "rebuild from the original source recorded in ttiom.card.source.source_file"
    )


def _discover_portable_shards(path: Path) -> tuple[list[Path], list[card_gguf.GgufHeader]]:
    if not path.is_file():
        raise CardPlanError(f"{path}: GGUF file does not exist")
    try:
        initial = card_gguf.read_gguf_header(path)
    except Exception as err:
        raise CardPlanError(f"{path.name}: failed to parse GGUF header: {err}") from err

    if initial.is_card_file():
        _refuse_card_file(path)

    split_count_kv = initial.kvs.get("split.count")
    if split_count_kv is None:
        return [path], [initial]

    split_count = int(split_count_kv.value)
    if split_count <= 1:
        raise CardPlanError(f"{path.name}: single-file GGUF must omit split.count (found {split_count})")

    m = _SHARD_RE.match(path.name)
    if not m:
        raise CardPlanError(f"{path.name}: multi-shard filename must match <prefix>-<NNNNN>-of-<MMMMM>.gguf")
    prefix, one_based, total = m.group(1), int(m.group(2)), int(m.group(3))
    if total != split_count:
        raise CardPlanError(f"{path.name}: filename shard count {total} != split.count {split_count}")
    if not (1 <= one_based <= total):
        raise CardPlanError(f"{path.name}: filename shard index {one_based} out of range 1..{total}")

    paths: list[Path] = []
    headers: list[card_gguf.GgufHeader] = []
    for idx in range(split_count):
        sp = path.parent / f"{prefix}-{idx + 1:05d}-of-{split_count:05d}.gguf"
        if not sp.is_file():
            raise CardPlanError(f"{sp.name}: missing shard {idx + 1} of {split_count}")
        hdr = initial if idx == one_based - 1 else card_gguf.read_gguf_header(sp)
        if hdr.is_card_file():
            _refuse_card_file(sp)
        paths.append(sp)
        headers.append(hdr)

    declared_total: int | None = None
    actual_total = 0
    for idx, (sp, hdr) in enumerate(zip(paths, headers, strict=True)):
        if int(hdr.kv_value("split.no", -1)) != idx:
            raise CardPlanError(f"{sp.name}: split.no != {idx}")
        if int(hdr.kv_value("split.count", -1)) != split_count:
            raise CardPlanError(f"{sp.name}: split.count != {split_count}")
        tc = hdr.kv_value("split.tensors.count")
        if tc is not None:
            tc_int = int(tc)
            if declared_total is None:
                declared_total = tc_int
            elif tc_int != declared_total:
                raise CardPlanError(f"{sp.name}: split.tensors.count {tc_int} != {declared_total}")
        actual_total += len(hdr.tensors)
    if declared_total is not None and actual_total != declared_total:
        raise CardPlanError(f"{paths[0].name}: total tensors {actual_total} != split.tensors.count {declared_total}")

    return paths, headers


def _req_kv(h0: card_gguf.GgufHeader, key: str, path: Path) -> Any:
    kv = h0.kvs.get(key)
    if kv is None:
        raise CardPlanError(f"{path.name}: missing required metadata key {key!r}")
    return kv.value


def _parse_qwen4_config(
    h0: card_gguf.GgufHeader, path: Path, tensors: dict[str, GgufTensorLoc]
) -> tuple[rules.Qwen4Config, int]:
    arch = _req_kv(h0, "general.architecture", path)
    if arch != rules.ARCH:
        raise CardPlanError(f"{path.name}: general.architecture is {arch!r}, expected {rules.ARCH!r}")

    hidden = int(_req_kv(h0, "qwen4exp.embedding_length", path))
    block_count = int(_req_kv(h0, "qwen4exp.block_count", path))
    n_mtp = int(h0.kv_value("qwen4exp.nextn_predict_layers", 0))
    n_layers = block_count - n_mtp
    if n_layers <= 0 or n_mtp not in (0, 1):
        raise CardPlanError(f"{path.name}: invalid block_count={block_count}, nextn_predict_layers={n_mtp}")

    interval = int(h0.kv_value("qwen4exp.full_attention_interval", 4))
    rec_val = h0.kv_value("qwen4exp.attention.recurrent_layers")
    if rec_val is not None:
        if len(rec_val) < block_count:
            raise CardPlanError(f"{path.name}: attention.recurrent_layers length {len(rec_val)} < {block_count}")
        layer_types = tuple("linear_attention" if bool(x) else "full_attention" for x in rec_val[:n_layers])
    else:
        layer_types = tuple(
            "linear_attention" if (i + 1) % interval != 0 else "full_attention" for i in range(n_layers)
        )

    tokens = h0.kv_value("tokenizer.ggml.tokens")
    vocab_val = h0.kv_value("qwen4exp.vocab_size")
    vocab_size = int(vocab_val) if vocab_val is not None else (len(tokens) if tokens is not None else 0)
    if vocab_size <= 0:
        raise CardPlanError(f"{path.name}: missing or invalid vocab_size")

    nk = int(_req_kv(h0, "qwen4exp.ssm.group_count", path))
    nv = int(_req_kv(h0, "qwen4exp.ssm.time_step_rank", path))
    k_hd = int(_req_kv(h0, "qwen4exp.ssm.state_size", path))
    ssm_inner = int(_req_kv(h0, "qwen4exp.ssm.inner_size", path))
    if nv <= 0 or nk <= 0 or nv % nk != 0 or ssm_inner % nv != 0:
        raise CardPlanError(f"{path.name}: invalid SSM dims nk={nk}, nv={nv}, inner={ssm_inner}")
    v_hd = ssm_inner // nv

    head_dim = int(_req_kv(h0, "qwen4exp.attention.key_length", path))
    rope_dim = int(_req_kv(h0, "qwen4exp.rope.dimension_count", path))
    mrope_raw = h0.kv_value("qwen4exp.rope.dimension_sections", [11, 11, 10, 0])
    mrope_section = tuple(int(x) for x in mrope_raw)

    comp_raw = [int(x) for x in _req_kv(h0, "qwen4exp.attention.compress_ratios", path)]
    compress_ratio = next((c for c in comp_raw if c > 0), 4)

    inter_raw = _req_kv(h0, "qwen4exp.expert_feed_forward_length", path)
    inter = int(inter_raw[0]) if isinstance(inter_raw, list) else int(inter_raw)

    ple_layers = tuple(int(x) for x in (h0.kv_value("qwen4exp.ple.layers") or ()))
    eos_id = int(h0.kv_value("qwen4exp.ple.eos_token_id", h0.kv_value("tokenizer.ggml.eos_token_id", 0)))
    img_raw = h0.kv_value("qwen4exp.ple.image_token_id")
    img_id = None if img_raw is None else int(img_raw)

    cfg = rules.Qwen4Config(
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        layer_types=layer_types,
        full_attention_interval=interval,
        hc_count=int(_req_kv(h0, "qwen4exp.hyper_connection.count", path)),
        hc_lowrank=int(_req_kv(h0, "qwen4exp.hyper_connection.low_rank", path)),
        rms_norm_eps=float(_req_kv(h0, "qwen4exp.attention.layer_norm_rms_epsilon", path)),
        vocab_size=vocab_size,
        tie_word_embeddings="output.weight" not in tensors,
        max_position_embeddings=int(h0.kv_value("qwen4exp.context_length", 262_144)),
        linear_num_key_heads=nk,
        linear_num_value_heads=nv,
        linear_key_head_dim=k_hd,
        linear_value_head_dim=v_hd,
        linear_conv_kernel_dim=int(_req_kv(h0, "qwen4exp.ssm.conv_kernel", path)),
        num_attention_heads=int(_req_kv(h0, "qwen4exp.attention.head_count", path)),
        num_key_value_heads=int(_req_kv(h0, "qwen4exp.attention.head_count_kv", path)),
        head_dim=head_dim,
        rope_theta=float(_req_kv(h0, "qwen4exp.rope.freq_base", path)),
        partial_rotary_factor=rope_dim / head_dim,
        mrope_section=mrope_section,
        indexer_n_heads=int(_req_kv(h0, "qwen4exp.attention.indexer.head_count", path)),
        indexer_head_dim=int(_req_kv(h0, "qwen4exp.attention.indexer.key_length", path)),
        indexer_compress_ratio=compress_ratio,
        indexer_budget=int(_req_kv(h0, "qwen4exp.attention.indexer.top_k", path)),
        num_experts=int(_req_kv(h0, "qwen4exp.expert_count", path)),
        num_experts_per_tok=int(_req_kv(h0, "qwen4exp.expert_used_count", path)),
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=int(_req_kv(h0, "qwen4exp.expert_shared_feed_forward_length", path)),
        ple_layers=ple_layers,
        ngram_size=int(h0.kv_value("qwen4exp.ple.ngram_size", 3)),
        heads_per_ngram=int(h0.kv_value("qwen4exp.ple.heads_per_ngram", 8)),
        ple_conv_kernel_size=int(h0.kv_value("qwen4exp.ple.conv_kernel", 4)),
        split_ngram_parts=0,
        eos_token_id=eos_id,
        image_token_id=img_id,
        mtp_num_hidden_layers=n_mtp if n_mtp > 0 else None,
    )
    return cfg, n_mtp


def _stream_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class GgufCardSource:
    """Portable qwen4exp GGUF v3 adapter implementing CardSource (picklable, no open FDs)."""

    def __init__(self, path: Path | str) -> None:
        paths, headers = _discover_portable_shards(Path(path))
        self._paths: tuple[Path, ...] = tuple(p.resolve() for p in paths)
        self._shard0_kvs: tuple[card_gguf.GgufKv, ...] = tuple(headers[0].kvs.values())
        self._tensors: dict[str, GgufTensorLoc] = {}

        for sp, hdr in zip(self._paths, headers, strict=True):
            for t in hdr.tensors:
                if t.name in self._tensors:
                    raise CardPlanError(f"{sp.name}: duplicate tensor {t.name!r}")
                if not gguf_dequant.is_supported_type(t.type_id):
                    raise CardPlanError(
                        f"{sp.name}: {t.name}: unsupported GGML tensor type {card_gguf.type_name(t.type_id)}"
                    )
                nbytes = card_gguf.standard_tensor_nbytes(t.type_id, t.ne)
                if t.data_offset + nbytes > hdr.file_size:
                    raise CardPlanError(
                        f"{sp.name}: {t.name}: extends past file end ({t.data_offset + nbytes} > {hdr.file_size})"
                    )
                self._tensors[t.name] = GgufTensorLoc(
                    shard_path=sp,
                    name=t.name,
                    type_id=t.type_id,
                    ne=t.ne,
                    data_offset=t.data_offset,
                    nbytes=nbytes,
                )

        self._cfg, self._n_mtp = _parse_qwen4_config(headers[0], self._paths[0], self._tensors)
        self._cached_sha256: str | None = None

    @property
    def source_format(self) -> str:
        return "gguf"

    @property
    def source_file(self) -> str:
        return str(self._paths[0])

    @property
    def cfg(self) -> rules.Qwen4Config:
        return self._cfg

    @property
    def has_mtp(self) -> bool:
        return self._n_mtp > 0

    @property
    def all_routed_experts_mxfp4(self) -> bool:
        for layer in range(self._cfg.num_hidden_layers):
            gp = f"blk.{layer}."
            if f"{gp}ffn_gate_up_exps.weight" in self._tensors:
                names = (f"{gp}ffn_gate_up_exps.weight", f"{gp}ffn_down_exps.weight")
            else:
                names = (f"{gp}ffn_gate_exps.weight", f"{gp}ffn_up_exps.weight", f"{gp}ffn_down_exps.weight")
            for name in names:
                loc = self._tensors.get(name)
                if loc is None or loc.type_id != int(QT.MXFP4):
                    return False
        return True

    def stat(self) -> dict[str, Any]:
        return {
            "shards": [
                {"name": p.name, "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in self._paths
            ]
        }

    def source_sha256(self) -> str:
        if self._cached_sha256 is None:
            if len(self._paths) == 1:
                self._cached_sha256 = _stream_file_sha256(self._paths[0])
            else:
                lines = [f"{p.name}:{_stream_file_sha256(p)}" for p in self._paths]
                self._cached_sha256 = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
        return self._cached_sha256

    def base_metadata_kvs(self, *, include_drafter: bool) -> list[tuple]:
        n_layers = self._cfg.num_hidden_layers
        drop_drafter = (not include_drafter) and self.has_mtp
        out: list[tuple] = []
        for kv in self._shard0_kvs:
            k = kv.key
            if k in ("general.alignment", "split.no", "split.count", "split.tensors.count"):
                continue
            if k.startswith(("ttiom.", "ttiom-")) or "header_pad" in k:
                continue
            if drop_drafter:
                if k == "qwen4exp.nextn_predict_layers":
                    continue
                if k == "qwen4exp.block_count":
                    out.append((k, VT.UINT32, n_layers))
                    continue
                if k == "qwen4exp.attention.recurrent_layers":
                    out.append((k, VT.ARRAY, list(kv.value)[:n_layers], VT.BOOL))
                    continue
                if k == "qwen4exp.attention.compress_ratios":
                    out.append((k, VT.ARRAY, list(kv.value)[:n_layers], VT.INT32))
                    continue
            if kv.vtype == VT.ARRAY:
                out.append((k, kv.vtype, kv.value, kv.sub_type))
            else:
                out.append((k, kv.vtype, kv.value))
        return out

    def _require(self, name: str, allowed_nes: Sequence[tuple[int, ...]]) -> str:
        loc = self._tensors.get(name)
        if loc is None:
            raise CardPlanError(f"missing required GGUF tensor {name!r}")
        if loc.ne not in allowed_nes:
            raise CardPlanError(f"{name}: GGUF ne {list(loc.ne)}, expected one of {[list(x) for x in allowed_nes]}")
        return name

    def _resolve_dense_type(self, sources: Sequence[str], role: str, profile: CardProfile) -> CardType:
        src_types = [self._tensors[s].type_id for s in sources]
        if all(t == int(QT.Q8_0) for t in src_types):
            return CardType.TTIOM_Q8_CODE_SCALE
        if role in ("bulk", "lm_head") and all(t in _AUTO_BFP8_DENSE_TYPES for t in src_types):
            return CardType.TTIOM_BFP8_B
        if role == "lm_head":
            return profile.lm_head_type
        if role == "shared_expert":
            return profile.shared_expert_type
        if role == "small_dense":
            return profile.small_dense_type
        return profile.dense_type

    def _emit_private_dense(
        self,
        name: str,
        k: int,
        n: int,
        sources: tuple[str, ...],
        *,
        role: str,
        profile: CardProfile,
        banks: int,
        layout: str | None = None,
        transform: str = "linear_kn",
        transforms: Sequence[str] = ("transpose_kn",),
        layer: int | None = None,
    ) -> CardTensorSpec:
        ctype = self._resolve_dense_type(sources, role, profile)
        if layout == "fused_gr_down":
            if ctype != CardType.TTIOM_Q8_CODE_SCALE and "scale_0.25" not in transforms:
                transforms = (*transforms, "scale_0.25")
            return _priv_fused_gr_down(
                name, ctype, k, n, sources, banks=banks, transform=transform, transforms=transforms, layer=layer
            )
        if layout == "bank_local_nmajor":
            return _priv_bank_local(
                name, ctype, k, n, sources, banks=banks, transform=transform, transforms=transforms, layer=layer
            )
        if (
            layout == "interleaved_tiles" or role in ("small_dense", "lm_head")
        ) and ctype != CardType.TTIOM_Q8_CODE_SCALE:
            return _priv_interleaved(
                name, ctype, k, n, sources, transform=transform, transforms=transforms, layer=layer
            )
        return _priv_bank_local(
            name, ctype, k, n, sources, banks=banks, transform=transform, transforms=transforms, layer=layer
        )

    def _layer_specs(
        self,
        profile: CardProfile,
        layer: int,
        qsa: bool,
        ple: bool,
        banks: int,
    ) -> list[CardTensorSpec]:
        cfg = self._cfg
        h = cfg.hidden_size
        hc = cfg.hc_count
        hc_dim = hc * h
        hc_lr = cfg.hc_lowrank
        hc_down_out = align_up(hc_lr + hc, 32)
        key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        conv_dim = 2 * key_dim + value_dim
        k_conv = cfg.linear_conv_kernel_dim
        n_exp = cfg.num_experts
        inter = cfg.moe_intermediate_size
        sh_inter = cfg.shared_expert_intermediate_size
        gp = f"blk.{layer}."
        specs: list[CardTensorSpec] = []

        for part in ("attn", "ffn"):
            specs.append(
                _std_dense(
                    f"{gp}hc_{part}_norm.weight",
                    QT.F32,
                    (hc_dim,),
                    (self._require(f"{gp}hc_{part}_norm.weight", ((hc_dim,), (h, hc))),),
                    "copy_f32",
                    layer,
                )
            )
            fused_hc = f"{gp}hc_{part}_down_inject.weight"
            if fused_hc in self._tensors:
                hc_srcs = (self._require(fused_hc, ((hc_dim, hc_lr + hc),)),)
                hc_tr = "gguf_hc_down_inject_fused"
            else:
                hc_srcs = (
                    self._require(f"{gp}hc_{part}_down.weight", ((hc_dim, hc_lr),)),
                    self._require(f"{gp}hc_{part}_inject.weight", ((hc_dim, hc),)),
                )
                hc_tr = "hc_down_inject_fused"
            specs.append(
                self._emit_private_dense(
                    f"{gp}hc_{part}_down_inject.weight",
                    hc_dim,
                    hc_down_out,
                    hc_srcs,
                    role="bulk",
                    profile=profile,
                    banks=banks,
                    layout="fused_gr_down",
                    transform=hc_tr,
                    transforms=("transpose_kn", "hc_down_inject_fused"),
                    layer=layer,
                )
            )
            specs.append(
                self._emit_private_dense(
                    f"{gp}hc_{part}_up.weight",
                    hc_lr,
                    hc_dim,
                    (self._require(f"{gp}hc_{part}_up.weight", ((hc_lr, hc_dim),)),),
                    role="bulk",
                    profile=profile,
                    banks=banks,
                    layer=layer,
                )
            )

        if not qsa:
            fused_qkvg = f"{gp}attn_qkv_gate.weight"
            if fused_qkvg in self._tensors:
                qkvg_src = self._require(fused_qkvg, ((h, conv_dim + value_dim),))
                qkv_srcs, qkv_tr = (qkvg_src,), "gdn_qkv_from_fused"
                gate_srcs, gate_tr = (qkvg_src,), "gdn_gate_from_fused"
            else:
                qkv_srcs = (self._require(f"{gp}attn_qkv.weight", ((h, conv_dim),)),)
                gate_srcs = (self._require(f"{gp}attn_gate.weight", ((h, value_dim),)),)
                qkv_tr, gate_tr = "gdn_qkv_unreorder", "gdn_gate_unreorder"
            specs.append(
                self._emit_private_dense(
                    f"{gp}attn_qkv.weight",
                    h,
                    conv_dim,
                    qkv_srcs,
                    role="bulk",
                    profile=profile,
                    banks=banks,
                    transform=qkv_tr,
                    transforms=("transpose_kn", "gdn_v_grouped"),
                    layer=layer,
                )
            )
            specs.append(
                self._emit_private_dense(
                    f"{gp}attn_gate.weight",
                    h,
                    value_dim,
                    gate_srcs,
                    role="bulk",
                    profile=profile,
                    banks=banks,
                    transform=gate_tr,
                    transforms=("transpose_kn", "gdn_v_grouped"),
                    layer=layer,
                )
            )
            specs.append(
                self._emit_private_dense(
                    f"{gp}ssm_conv1d.weight",
                    k_conv,
                    conv_dim,
                    (self._require(f"{gp}ssm_conv1d.weight", ((k_conv, conv_dim), (k_conv, 1, conv_dim))),),
                    role="small_dense",
                    profile=profile,
                    banks=banks,
                    transform="gdn_conv1d_tap_major",
                    transforms=("tap_major", "gdn_v_grouped"),
                    layer=layer,
                )
            )
            specs.append(
                _std_dense(
                    f"{gp}ssm_dt.bias",
                    QT.F32,
                    (cfg.linear_num_value_heads,),
                    (self._require(f"{gp}ssm_dt.bias", ((cfg.linear_num_value_heads,),)),),
                    "copy_f32",
                    layer,
                )
            )
            specs.append(
                _std_dense(
                    f"{gp}ssm_a",
                    QT.F32,
                    (cfg.linear_num_value_heads,),
                    (self._require(f"{gp}ssm_a", ((cfg.linear_num_value_heads,),)),),
                    "copy_f32",
                    layer,
                )
            )
            fused_ba = f"{gp}ssm_beta_alpha.weight"
            if fused_ba in self._tensors:
                ba_src = self._require(fused_ba, ((h, 2 * cfg.linear_num_value_heads),))
                b_srcs, b_tr = (ba_src,), "gdn_beta_from_fused"
                a_srcs, a_tr = (ba_src,), "gdn_alpha_from_fused"
            else:
                b_srcs = (self._require(f"{gp}ssm_beta.weight", ((h, cfg.linear_num_value_heads),)),)
                a_srcs = (self._require(f"{gp}ssm_alpha.weight", ((h, cfg.linear_num_value_heads),)),)
                b_tr, a_tr = "gdn_vhead_n_unreorder", "gdn_vhead_n_unreorder"
            specs.append(
                self._emit_private_dense(
                    f"{gp}ssm_beta.weight",
                    h,
                    cfg.linear_num_value_heads,
                    b_srcs,
                    role="small_dense",
                    profile=profile,
                    banks=banks,
                    transform=b_tr,
                    transforms=("transpose_kn", "gdn_v_grouped"),
                    layer=layer,
                )
            )
            specs.append(
                self._emit_private_dense(
                    f"{gp}ssm_alpha.weight",
                    h,
                    cfg.linear_num_value_heads,
                    a_srcs,
                    role="small_dense",
                    profile=profile,
                    banks=banks,
                    transform=a_tr,
                    transforms=("transpose_kn", "gdn_v_grouped"),
                    layer=layer,
                )
            )
            specs.append(
                _std_dense(
                    f"{gp}ssm_norm.weight",
                    QT.F32,
                    (cfg.linear_value_head_dim,),
                    (self._require(f"{gp}ssm_norm.weight", ((cfg.linear_value_head_dim,),)),),
                    "copy_f32",
                    layer,
                )
            )
            specs.append(
                self._emit_private_dense(
                    f"{gp}ssm_out.weight",
                    value_dim,
                    h,
                    (self._require(f"{gp}ssm_out.weight", ((value_dim, h),)),),
                    role="bulk",
                    profile=profile,
                    banks=banks,
                    transform="gdn_out_unreorder",
                    transforms=("transpose_kn", "gdn_v_grouped"),
                    layer=layer,
                )
            )
        else:
            q_out = 2 * cfg.num_attention_heads * cfg.head_dim
            kv_out = cfg.num_key_value_heads * cfg.head_dim
            o_in = cfg.num_attention_heads * cfg.head_dim
            idx_q = cfg.indexer_n_heads * cfg.indexer_head_dim
            idx_k = cfg.indexer_head_dim
            idx_qk = (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim
            fused_qkv = f"{gp}attn_qkv.weight"
            if fused_qkv in self._tensors:
                qkv_src = self._require(fused_qkv, ((h, q_out + 2 * kv_out),))
                q_srcs, q_tr = (qkv_src,), "qsa_q_from_fused"
                k_srcs, k_tr = (qkv_src,), "qsa_k_from_fused"
                v_srcs, v_tr = (qkv_src,), "qsa_v_from_fused"
            else:
                q_srcs, q_tr = (self._require(f"{gp}attn_q.weight", ((h, q_out),)),), "qsa_q_rope"
                k_srcs, k_tr = (self._require(f"{gp}attn_k.weight", ((h, kv_out),)),), "qsa_k_rope"
                v_srcs, v_tr = (self._require(f"{gp}attn_v.weight", ((h, kv_out),)),), "linear_kn"
            specs.append(
                self._emit_private_dense(
                    f"{gp}attn_q.weight",
                    h,
                    q_out,
                    q_srcs,
                    role="bulk",
                    profile=profile,
                    banks=banks,
                    transform=q_tr,
                    transforms=("transpose_kn", "tt_rope"),
                    layer=layer,
                )
            )
            specs.append(
                self._emit_private_dense(
                    f"{gp}attn_k.weight",
                    h,
                    kv_out,
                    k_srcs,
                    role="bulk",
                    profile=profile,
                    banks=banks,
                    transform=k_tr,
                    transforms=("transpose_kn", "tt_rope"),
                    layer=layer,
                )
            )
            specs.append(
                self._emit_private_dense(
                    f"{gp}attn_v.weight",
                    h,
                    kv_out,
                    v_srcs,
                    role="bulk",
                    profile=profile,
                    banks=banks,
                    transform=v_tr,
                    layer=layer,
                )
            )
            specs.append(
                self._emit_private_dense(
                    f"{gp}attn_output.weight",
                    o_in,
                    h,
                    (self._require(f"{gp}attn_output.weight", ((o_in, h),)),),
                    role="bulk",
                    profile=profile,
                    banks=banks,
                    layer=layer,
                )
            )
            specs.append(
                _std_dense(
                    f"{gp}attn_q_norm.weight",
                    QT.F32,
                    (cfg.head_dim,),
                    (self._require(f"{gp}attn_q_norm.weight", ((cfg.head_dim,),)),),
                    "copy_f32",
                    layer,
                )
            )
            specs.append(
                _std_dense(
                    f"{gp}attn_k_norm.weight",
                    QT.F32,
                    (cfg.head_dim,),
                    (self._require(f"{gp}attn_k_norm.weight", ((cfg.head_dim,),)),),
                    "copy_f32",
                    layer,
                )
            )
            fused_idx = f"{gp}indexer.index_qk_proj.weight"
            if fused_idx in self._tensors:
                idx_srcs = (self._require(fused_idx, ((h, idx_qk),)),)
                idx_tr = "indexer_qk_rope"
            else:
                idx_srcs = (
                    self._require(f"{gp}indexer.q_proj.weight", ((h, idx_q),)),
                    self._require(f"{gp}indexer.k_proj.weight", ((h, idx_k),)),
                )
                idx_tr = "indexer_qk_concat_rope"
            specs.append(
                self._emit_private_dense(
                    f"{gp}indexer.index_qk_proj.weight",
                    h,
                    idx_qk,
                    idx_srcs,
                    role="small_dense",
                    profile=profile,
                    banks=banks,
                    layout="bank_local_nmajor",
                    transform=idx_tr,
                    transforms=("transpose_kn", "tt_rope"),
                    layer=layer,
                )
            )
            specs.append(
                _std_dense(
                    f"{gp}indexer.q_norm.weight",
                    QT.F32,
                    (idx_k,),
                    (self._require(f"{gp}indexer.q_norm.weight", ((idx_k,),)),),
                    "copy_f32",
                    layer,
                )
            )
            specs.append(
                _std_dense(
                    f"{gp}indexer.k_norm.weight",
                    QT.F32,
                    (idx_k,),
                    (self._require(f"{gp}indexer.k_norm.weight", ((idx_k,),)),),
                    "copy_f32",
                    layer,
                )
            )

        if ple:
            pk = cfg.ple_conv_kernel_size
            specs.append(
                self._emit_private_dense(
                    f"{gp}ple_kv.weight",
                    h,
                    hc_dim + h,
                    (
                        self._require(f"{gp}ple_key.weight", ((h, hc_dim),)),
                        self._require(f"{gp}ple_value.weight", ((h, h),)),
                    ),
                    role="bulk",
                    profile=profile,
                    banks=banks,
                    layout="interleaved_tiles",
                    transform="concat_dim0_kn",
                    transforms=("transpose_kn", "ple_kv_fused"),
                    layer=layer,
                )
            )
            for norm_name in ("ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"):
                specs.append(
                    _std_dense(
                        f"{gp}{norm_name}",
                        QT.F32,
                        (hc_dim,),
                        (self._require(f"{gp}{norm_name}", ((hc_dim,), (h, hc))),),
                        "copy_f32",
                        layer,
                    )
                )
            specs.append(
                self._emit_private_dense(
                    f"{gp}ple_conv1d.weight",
                    pk,
                    hc_dim,
                    (self._require(f"{gp}ple_conv1d.weight", ((pk, hc_dim), (pk, 1, hc_dim))),),
                    role="small_dense",
                    profile=profile,
                    banks=banks,
                    transform="tap_major",
                    transforms=("tap_major",),
                    layer=layer,
                )
            )

        specs.append(
            _std_dense(
                f"{gp}ffn_gate_inp.weight",
                QT.BF16,
                (h, n_exp),
                (self._require(f"{gp}ffn_gate_inp.weight", ((h, n_exp),)),),
                "copy_bf16",
                layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}ffn_gate_inp_shexp.weight",
                QT.F32,
                (h,),
                (self._require(f"{gp}ffn_gate_inp_shexp.weight", ((h,), (h, 1))),),
                "copy_f32",
                layer,
            )
        )
        specs.append(
            self._emit_private_dense(
                f"{gp}ffn_gate_shexp.weight",
                h,
                sh_inter,
                (self._require(f"{gp}ffn_gate_shexp.weight", ((h, sh_inter),)),),
                role="shared_expert",
                profile=profile,
                banks=banks,
                layer=layer,
            )
        )
        specs.append(
            self._emit_private_dense(
                f"{gp}ffn_up_shexp.weight",
                h,
                sh_inter,
                (self._require(f"{gp}ffn_up_shexp.weight", ((h, sh_inter),)),),
                role="shared_expert",
                profile=profile,
                banks=banks,
                layer=layer,
            )
        )
        specs.append(
            self._emit_private_dense(
                f"{gp}ffn_down_shexp.weight",
                sh_inter,
                h,
                (self._require(f"{gp}ffn_down_shexp.weight", ((sh_inter, h),)),),
                role="shared_expert",
                profile=profile,
                banks=banks,
                layer=layer,
            )
        )

        fused_gu = f"{gp}ffn_gate_up_exps.weight"
        if fused_gu in self._tensors:
            gu_src = self._require(fused_gu, ((h, 2 * inter, n_exp),))
            gate_src, up_src = gu_src, gu_src
        else:
            gate_src = self._require(f"{gp}ffn_gate_exps.weight", ((h, inter, n_exp),))
            up_src = self._require(f"{gp}ffn_up_exps.weight", ((h, inter, n_exp),))
        dn_src = self._require(f"{gp}ffn_down_exps.weight", ((inter, h, n_exp),))

        exp_transforms = ("transpose_kn",) if profile.expert_type == CardType.TTIOM_BFP4_B else ()
        for m_name, src_name, k_dim, n_dim, mat in (
            ("ffn_gate_exps.weight", gate_src, h, inter, "gate"),
            ("ffn_up_exps.weight", up_src, h, inter, "up"),
            ("ffn_down_exps.weight", dn_src, inter, h, "down"),
        ):
            desc = make_slot_pages_descriptor(profile.expert_type, k_dim, n_dim, n_exp, transforms=exp_transforms)
            specs.append(
                CardTensorSpec(
                    name=f"{gp}{m_name}",
                    type_id=int(profile.expert_type),
                    ne=(k_dim, n_dim, n_exp),
                    nbytes=card_gguf.expected_bytes(desc, profile.expert_type),
                    kind="routed_exps",
                    sources=(src_name,),
                    transform="slot_pages",
                    descriptor=desc,
                    layer=layer,
                    matrix=mat,
                )
            )
        return specs

    def _nextn_specs(self, profile: CardProfile, layer: int, banks: int) -> list[CardTensorSpec]:
        cfg = self._cfg
        h = cfg.hidden_size
        hc_dim = cfg.hc_count * h
        hc_lr = cfg.hc_lowrank
        gp = f"blk.{layer}.nextn."
        return [
            self._emit_private_dense(
                f"{gp}eh_proj.weight",
                2 * h,
                h,
                (self._require(f"{gp}eh_proj.weight", ((2 * h, h),)),),
                role="bulk",
                profile=profile,
                banks=banks,
                layer=layer,
            ),
            _std_dense(
                f"{gp}enorm.weight",
                QT.F32,
                (h,),
                (self._require(f"{gp}enorm.weight", ((h,),)),),
                "copy_f32",
                layer,
            ),
            _std_dense(
                f"{gp}hnorm.weight",
                QT.F32,
                (hc_dim,),
                (self._require(f"{gp}hnorm.weight", ((hc_dim,), (h, cfg.hc_count))),),
                "copy_f32",
                layer,
            ),
            _std_dense(
                f"{gp}hc_head_norm.weight",
                QT.F32,
                (hc_dim,),
                (self._require(f"{gp}hc_head_norm.weight", ((hc_dim,), (h, cfg.hc_count))),),
                "copy_f32",
                layer,
            ),
            self._emit_private_dense(
                f"{gp}hc_head_down.weight",
                hc_dim,
                hc_lr,
                (self._require(f"{gp}hc_head_down.weight", ((hc_dim, hc_lr),)),),
                role="bulk",
                profile=profile,
                banks=banks,
                layout="fused_gr_down",
                layer=layer,
            ),
            self._emit_private_dense(
                f"{gp}hc_head_up.weight",
                hc_lr,
                hc_dim,
                (self._require(f"{gp}hc_head_up.weight", ((hc_lr, hc_dim),)),),
                role="bulk",
                profile=profile,
                banks=banks,
                layer=layer,
            ),
        ]

    def validate_and_specs(self, profile: CardProfile, *, include_drafter: bool, banks: int) -> list[CardTensorSpec]:
        cfg = self._cfg
        h = cfg.hidden_size
        hc_dim = cfg.hc_count * h
        hc_lr = cfg.hc_lowrank

        tok_src = self._require("token_embd.weight", ((h, cfg.vocab_size),))
        specs: list[CardTensorSpec] = [
            _std_dense("token_embd.weight", QT.BF16, (h, cfg.vocab_size), (tok_src,), "copy_bf16")
        ]
        out_src = (
            self._require("output.weight", ((h, cfg.vocab_size),)) if "output.weight" in self._tensors else tok_src
        )
        specs.append(
            self._emit_private_dense(
                "output.weight",
                h,
                cfg.vocab_size,
                (out_src,),
                role="lm_head",
                profile=profile,
                banks=banks,
            )
        )
        specs.append(
            _std_dense(
                "output_hc_norm.weight",
                QT.F32,
                (hc_dim,),
                (self._require("output_hc_norm.weight", ((hc_dim,), (h, cfg.hc_count))),),
                "copy_f32",
            )
        )
        specs.append(
            self._emit_private_dense(
                "output_hc_down.weight",
                hc_dim,
                hc_lr,
                (self._require("output_hc_down.weight", ((hc_dim, hc_lr),)),),
                role="bulk",
                profile=profile,
                banks=banks,
                layout="fused_gr_down",
            )
        )
        specs.append(
            self._emit_private_dense(
                "output_hc_up.weight",
                hc_lr,
                hc_dim,
                (self._require("output_hc_up.weight", ((hc_lr, hc_dim),)),),
                role="bulk",
                profile=profile,
                banks=banks,
            )
        )

        for layer in range(cfg.num_hidden_layers):
            qsa = cfg.layer_types[layer] == "full_attention"
            ple = layer in cfg.ple_layers
            specs.extend(self._layer_specs(profile, layer, qsa, ple, banks))

        if include_drafter:
            d_layer = cfg.num_hidden_layers
            specs.extend(self._layer_specs(profile, d_layer, True, False, banks))
            specs.extend(self._nextn_specs(profile, d_layer, banks))

        if "per_layer_token_embd.weight" in self._tensors:
            ple_loc = self._tensors["per_layer_token_embd.weight"]
            specs.append(
                CardTensorSpec(
                    name="per_layer_token_embd.weight",
                    type_id=ple_loc.type_id,
                    ne=ple_loc.ne,
                    nbytes=ple_loc.nbytes,
                    kind="ple_embed",
                    sources=("per_layer_token_embd.weight",),
                    transform="copy_verbatim",
                )
            )
            if "per_layer_token_embd.scale" in self._tensors:
                scale_src = self._require("per_layer_token_embd.scale", ((1,),))
                specs.append(_std_dense("per_layer_token_embd.scale", QT.F32, (1,), (scale_src,), "copy_f32"))
        elif cfg.ple_layers:
            raise CardPlanError("qwen4exp.ple.layers is set but per_layer_token_embd.weight is missing")

        return specs

    def _read_raw(self, name: str, offset: int = 0, length: int | None = None) -> bytes:
        loc = self._tensors[name]
        want = loc.nbytes if length is None else length
        with open(loc.shard_path, "rb") as f:
            f.seek(loc.data_offset + offset)
            data = f.read(want)
        if len(data) != want:
            raise ValueError(f"{name}: unexpected EOF reading {want} bytes (got {len(data)})")
        return data

    def _read_2d_f32(self, name: str) -> np.ndarray:
        loc = self._tensors[name]
        raw = self._read_raw(name)
        if len(loc.ne) == 3 and loc.ne[1] == 1:
            k, n = loc.ne[0], loc.ne[2]
        elif len(loc.ne) == 2:
            k, n = loc.ne[0], loc.ne[1]
        else:
            raise ValueError(f"{name}: expected 2-D GGUF tensor, got ne={list(loc.ne)}")
        arr = gguf_dequant.dequantize_2d_f32(loc.type_id, raw, n, k)
        if not np.isfinite(arr).all():
            raise ValueError(f"{name}: contains non-finite values")
        return arr

    def _read_2d_bf16_u16(self, name: str) -> np.ndarray:
        loc = self._tensors[name]
        if loc.type_id == int(QT.BF16):
            raw = self._read_raw(name)
            u16 = np.frombuffer(raw, dtype="<u2").copy()
            if ((u16 & 0x7F80) == 0x7F80).any():
                raise ValueError(f"{name}: contains non-finite BF16 values")
            if len(loc.ne) == 3 and loc.ne[1] == 1:
                return u16.reshape(loc.ne[2], loc.ne[0])
            return u16.reshape(loc.ne[1], loc.ne[0])
        return card_pack.f32_to_bf16_u16(self._read_2d_f32(name), name=name)

    def _read_2d_q8_0_blocks(self, name: str) -> np.ndarray:
        loc = self._tensors[name]
        if loc.type_id != int(QT.Q8_0) or len(loc.ne) != 2:
            raise ValueError(f"{name}: expected 2-D Q8_0 tensor")
        k, n = loc.ne[0], loc.ne[1]
        return np.frombuffer(self._read_raw(name), dtype=np.uint8).copy().reshape(n, k // 32, 34)

    def _transform_dense_nk(self, spec: CardTensorSpec, reader, *, is_q8_blocks: bool) -> np.ndarray:
        """Apply structural un-transforms in [N, K] (or [N, K/32, 34] for Q8_0 blocks) orientation."""
        tr = spec.transform
        cfg = self._cfg
        nk = cfg.linear_num_key_heads
        nv = cfg.linear_num_value_heads
        r = nv // nk
        v_hd = cfg.linear_value_head_dim
        key_dim = nk * cfg.linear_key_head_dim
        val_dim = nv * v_hd
        conv_dim = 2 * key_dim + val_dim
        hc_lr = cfg.hc_lowrank
        q_out = 2 * cfg.num_attention_heads * cfg.head_dim
        kv_out = cfg.num_key_value_heads * cfg.head_dim
        rope_r = int(round(cfg.head_dim * cfg.partial_rotary_factor))

        def fuse_hc(down: np.ndarray, inj: np.ndarray) -> np.ndarray:
            if not is_q8_blocks:
                return card_pack.fuse_hc_down_inject_packed(down, inj)
            n_packed = align_up(down.shape[0] + inj.shape[0], 32)
            out = np.zeros((n_packed, down.shape[1], 34), dtype=np.uint8)
            out[: down.shape[0]] = down
            out[down.shape[0] : down.shape[0] + inj.shape[0]] = inj
            return out

        def rope_rows(w: np.ndarray, *, n_heads: int, head_dim: int, head_stride: int) -> np.ndarray:
            if not is_q8_blocks:
                return card_pack.tt_rope_permute_rows(
                    w, n_heads=n_heads, head_dim=head_dim, head_stride=head_stride, rotary_dim=rope_r
                )
            n_rows, kb, _ = w.shape
            flat = w.reshape(n_rows, kb * 34)
            perm = card_pack.tt_rope_permute_rows(
                flat, n_heads=n_heads, head_dim=head_dim, head_stride=head_stride, rotary_dim=rope_r
            )
            return perm.reshape(n_rows, kb, 34)

        if tr == "linear_kn":
            return reader(spec.sources[0])
        if tr == "concat_dim0_kn":
            return np.concatenate([reader(spec.sources[0]), reader(spec.sources[1])], axis=0)
        if tr == "hc_down_inject_fused":
            return fuse_hc(reader(spec.sources[0]), reader(spec.sources[1]))
        if tr == "gguf_hc_down_inject_fused":
            w = reader(spec.sources[0])
            return fuse_hc(w[:hc_lr], w[hc_lr:])
        if tr == "gdn_qkv_unreorder":
            w = reader(spec.sources[0]).copy()
            w[2 * key_dim :] = card_pack.unreorder_v_heads(w[2 * key_dim :], 0, nk, r, v_hd)
            return w
        if tr == "gdn_qkv_from_fused":
            w = reader(spec.sources[0])[:conv_dim].copy()
            w[2 * key_dim :] = card_pack.unreorder_v_heads(w[2 * key_dim :], 0, nk, r, v_hd)
            return w
        if tr == "gdn_gate_unreorder":
            return card_pack.unreorder_v_heads(reader(spec.sources[0]), 0, nk, r, v_hd)
        if tr == "gdn_gate_from_fused":
            return card_pack.unreorder_v_heads(reader(spec.sources[0])[conv_dim:], 0, nk, r, v_hd)
        if tr == "gdn_vhead_n_unreorder":
            return card_pack.unreorder_v_heads(reader(spec.sources[0]), 0, nk, r, 1)
        if tr == "gdn_beta_from_fused":
            return card_pack.unreorder_v_heads(reader(spec.sources[0])[:nv], 0, nk, r, 1)
        if tr == "gdn_alpha_from_fused":
            return card_pack.unreorder_v_heads(reader(spec.sources[0])[nv:], 0, nk, r, 1)
        if tr == "gdn_out_unreorder":
            hd_unit = (v_hd // 32) if is_q8_blocks else v_hd
            return card_pack.unreorder_v_heads(reader(spec.sources[0]), 1, nk, r, hd_unit)
        if tr == "gdn_conv1d_tap_major":
            w = reader(spec.sources[0]).copy()
            w[2 * key_dim :] = card_pack.unreorder_v_heads(w[2 * key_dim :], 0, nk, r, v_hd)
            return w
        if tr == "tap_major":
            return reader(spec.sources[0])
        if tr == "qsa_q_rope":
            return rope_rows(
                reader(spec.sources[0]),
                n_heads=cfg.num_attention_heads,
                head_dim=cfg.head_dim,
                head_stride=2 * cfg.head_dim,
            )
        if tr == "qsa_q_from_fused":
            return rope_rows(
                reader(spec.sources[0])[:q_out],
                n_heads=cfg.num_attention_heads,
                head_dim=cfg.head_dim,
                head_stride=2 * cfg.head_dim,
            )
        if tr == "qsa_k_rope":
            return rope_rows(
                reader(spec.sources[0]),
                n_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                head_stride=cfg.head_dim,
            )
        if tr == "qsa_k_from_fused":
            return rope_rows(
                reader(spec.sources[0])[q_out : q_out + kv_out],
                n_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                head_stride=cfg.head_dim,
            )
        if tr == "qsa_v_from_fused":
            return reader(spec.sources[0])[q_out + kv_out :]
        if tr == "indexer_qk_rope":
            return rope_rows(
                reader(spec.sources[0]),
                n_heads=cfg.indexer_n_heads + 1,
                head_dim=cfg.indexer_head_dim,
                head_stride=cfg.indexer_head_dim,
            )
        if tr == "indexer_qk_concat_rope":
            w = np.concatenate([reader(spec.sources[0]), reader(spec.sources[1])], axis=0)
            return rope_rows(
                w,
                n_heads=cfg.indexer_n_heads + 1,
                head_dim=cfg.indexer_head_dim,
                head_stride=cfg.indexer_head_dim,
            )
        raise ValueError(f"{spec.name}: unknown GGUF private dense transform {tr!r}")

    def read_private_dense_q8_0_raw(self, spec: CardTensorSpec) -> np.ndarray | None:
        if not all(self._tensors[s].type_id == int(QT.Q8_0) for s in spec.sources):
            return None
        if spec.transform == "gdn_out_unreorder" and self._cfg.linear_value_head_dim % 32 != 0:
            return None
        return self._transform_dense_nk(spec, self._read_2d_q8_0_blocks, is_q8_blocks=True)

    def _needs_gr_down_scale(self, spec: CardTensorSpec) -> bool:
        return (
            spec.descriptor is not None
            and spec.descriptor["layout"] == "fused_gr_down"
            and spec.type_id != int(CardType.TTIOM_Q8_CODE_SCALE)
        )

    def read_private_dense_bf16_u16(self, spec: CardTensorSpec) -> np.ndarray:
        if self._needs_gr_down_scale(spec):
            return card_pack.f32_to_bf16_u16(self.read_private_dense_f32(spec), name=spec.name)
        w_nk = self._transform_dense_nk(spec, self._read_2d_bf16_u16, is_q8_blocks=False)
        return card_pack.transpose_kn(w_nk)

    def read_private_dense_f32(self, spec: CardTensorSpec) -> np.ndarray:
        w_nk = self._transform_dense_nk(spec, self._read_2d_f32, is_q8_blocks=False)
        w_kn = card_pack.transpose_kn(w_nk)
        if self._needs_gr_down_scale(spec):
            return w_kn * np.float32(0.25)
        return w_kn

    def _routed_expert_slice(self, spec: CardTensorSpec, expert: int) -> tuple[GgufTensorLoc, int, int]:
        assert spec.matrix is not None
        loc = self._tensors[spec.sources[0]]
        k, n, _ = spec.ne
        b_elems, b_bytes = gguf_dequant.block_traits(loc.type_id)
        row_bytes = (k // b_elems) * b_bytes
        half_bytes = n * row_bytes
        if loc.ne[1] == 2 * n:
            rel_off = expert * 2 * half_bytes + (0 if spec.matrix == "gate" else half_bytes)
        else:
            rel_off = expert * half_bytes
        return loc, rel_off, half_bytes

    def read_routed_expert_mxfp4_raw(self, spec: CardTensorSpec, expert: int) -> bytes | None:
        loc = self._tensors[spec.sources[0]]
        if loc.type_id != int(QT.MXFP4):
            return None
        loc, rel_off, length = self._routed_expert_slice(spec, expert)
        return self._read_raw(loc.name, offset=rel_off, length=length)

    def read_routed_expert_f32(self, spec: CardTensorSpec, expert: int) -> torch.Tensor:
        loc, rel_off, length = self._routed_expert_slice(spec, expert)
        k, n, _ = spec.ne
        raw = self._read_raw(loc.name, offset=rel_off, length=length)
        f32 = gguf_dequant.dequantize_2d_f32(loc.type_id, raw, n, k)
        if not np.isfinite(f32).all():
            raise ValueError(f"{spec.name}[{expert}]: contains non-finite values")
        return torch.from_numpy(f32)

    def write_standard_tensor(self, spec: CardTensorSpec, fd: int, offset: int) -> bytes:
        loc = self._tensors[spec.sources[0]]
        if spec.transform == "copy_verbatim":
            hasher = tg.Hasher()
            pos = 0
            remaining = loc.nbytes
            with open(loc.shard_path, "rb") as src_f:
                src_f.seek(loc.data_offset)
                while remaining > 0:
                    chunk = src_f.read(min(remaining, _HASH_CHUNK_BYTES))
                    if not chunk:
                        raise ValueError(f"{spec.name}: unexpected EOF during verbatim copy")
                    _pwrite_all(fd, chunk, offset + pos)
                    hasher.update(chunk)
                    pos += len(chunk)
                    remaining -= len(chunk)
            return hasher.digest()

        if spec.transform == "copy_f32":
            n_elems = int(np.prod(spec.ne))
            raw = self._read_raw(loc.name)
            f32 = gguf_dequant.dequantize_row_f32(loc.type_id, raw, n_elems)
            if not np.isfinite(f32).all():
                raise ValueError(f"{spec.name}: contains non-finite F32 values")
            u32 = f32.view("<u4").copy()
            u32[u32 == 0x80000000] = 0
            buf = u32.tobytes()
            if len(buf) != spec.nbytes:
                raise ValueError(f"{spec.name}: encoded {len(buf)} bytes, expected {spec.nbytes}")
            _pwrite_all(fd, buf, offset)
            return tg.cs(buf)

        if spec.transform == "copy_bf16":
            k, n = spec.ne[0], spec.ne[1]
            b_elems, b_bytes = gguf_dequant.block_traits(loc.type_id)
            src_row_bytes = (k // b_elems) * b_bytes
            dst_row_bytes = k * 2
            rows_per_chunk = max(1, _HASH_CHUNK_BYTES // max(src_row_bytes, dst_row_bytes))
            hasher = tg.Hasher()
            out_pos = 0
            with open(loc.shard_path, "rb") as src_f:
                src_f.seek(loc.data_offset)
                row = 0
                while row < n:
                    take = min(rows_per_chunk, n - row)
                    raw = src_f.read(take * src_row_bytes)
                    if len(raw) != take * src_row_bytes:
                        raise ValueError(f"{spec.name}: unexpected EOF reading rows {row}..{row + take}")
                    if loc.type_id == int(QT.BF16):
                        u16 = np.frombuffer(raw, dtype="<u2").copy()
                        if ((u16 & 0x7F80) == 0x7F80).any():
                            raise ValueError(f"{spec.name}: contains non-finite BF16 values")
                        u16[u16 == 0x8000] = 0
                    else:
                        f32 = gguf_dequant.dequantize_row_f32(loc.type_id, raw, take * k)
                        u16 = card_pack.f32_to_bf16_u16(f32, name=spec.name)
                    chunk = u16.tobytes()
                    _pwrite_all(fd, chunk, offset + out_pos)
                    hasher.update(chunk)
                    out_pos += len(chunk)
                    row += take
            return hasher.digest()

        raise ValueError(f"{spec.name}: unexpected standard tensor transform {spec.transform!r}")
