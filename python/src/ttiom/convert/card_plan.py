# SPDX-License-Identifier: Apache-2.0
"""Card File source seam (CardSource / HfCardSource) and deterministic planner."""

from __future__ import annotations

import dataclasses
import hashlib
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFValueType

from ttiom.convert import card_gguf, card_pack, pack, rules
from ttiom.convert import gguf as tg
from ttiom.convert.card_gguf import ALIGNMENT, CardType, align_up
from ttiom.convert.card_profile import (
    BLACKHOLE_P150A_DEVICE,
    DEFAULT_PROFILE,
    DEFAULT_SHARED_EXPERT,
    CardProfile,
    build_source_metadata,
    canonical_json,
    card_metadata_kvs,
    make_bank_local_descriptor,
    make_fused_gr_down_descriptor,
    make_interleaved_descriptor,
    make_slot_pages_descriptor,
    profile_json,
    resolve_profile,
)
from ttiom.convert.sources import Checkpoint

QT = GGMLQuantizationType
VT = GGUFValueType
DEFAULT_SPLIT_MAX_SIZE = 0


class CardPlanError(ValueError):
    """The source or Card options cannot produce a valid Card File plan."""


@dataclasses.dataclass(frozen=True)
class CardTensorSpec:
    """One output tensor in a Card File (either standard GGUF or private 0x8000+)."""

    name: str
    type_id: int
    ne: tuple[int, ...]
    nbytes: int
    kind: str  # "private_dense", "routed_exps", "standard_dense", "ple_embed"
    sources: tuple[str, ...]
    transform: str = "verbatim"
    descriptor: dict[str, Any] | None = None
    layer: int | None = None
    matrix: str | None = None


@dataclasses.dataclass(frozen=True)
class PlannedCardTensor:
    spec: CardTensorSpec
    shard: int
    index: int
    offset: int


@dataclasses.dataclass(frozen=True)
class CardShardPlan:
    index: int
    path: Path
    kvs: list[tuple]
    tensors: list[PlannedCardTensor]
    data_offset: int
    file_size: int


@dataclasses.dataclass(frozen=True)
class CardPlan:
    output: Path
    profile: CardProfile
    device: dict[str, Any]
    hessians_dir: Path | None
    hessians_sha256: str | None
    include_drafter: bool
    split_max_size: int
    plan_hash: str
    cfg: rules.Qwen4Config
    shards: list[CardShardPlan]

    @property
    def total_tensors(self) -> int:
        return sum(len(s.tensors) for s in self.shards)


class CardSource(Protocol):
    """Source-reader seam shared by HF BF16 (CARD-WRITER-HF) and portable GGUF (CARD-WRITER-GGUF)."""

    @property
    def source_format(self) -> str: ...

    @property
    def source_file(self) -> str: ...

    @property
    def cfg(self) -> rules.Qwen4Config: ...

    @property
    def has_mtp(self) -> bool: ...

    @property
    def all_routed_experts_mxfp4(self) -> bool: ...

    def stat(self) -> dict[str, Any]: ...

    def source_sha256(self) -> str: ...

    def base_metadata_kvs(self, *, include_drafter: bool) -> list[tuple]: ...

    def validate_and_specs(
        self, profile: CardProfile, *, include_drafter: bool, banks: int
    ) -> list[CardTensorSpec]: ...

    def read_private_dense_q8_0_raw(self, spec: CardTensorSpec) -> np.ndarray | None: ...

    def read_private_dense_bf16_u16(self, spec: CardTensorSpec) -> np.ndarray: ...

    def read_private_dense_f32(self, spec: CardTensorSpec) -> np.ndarray: ...

    def read_routed_expert_mxfp4_raw(self, spec: CardTensorSpec, expert: int) -> bytes | None: ...

    def read_routed_expert_f32(self, spec: CardTensorSpec, expert: int) -> torch.Tensor: ...

    def write_standard_tensor(self, spec: CardTensorSpec, fd: int, offset: int) -> bytes: ...


def _converter_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except OSError:
        pass
    return "unknown"


def _require(checkpoint: Checkpoint, name: str, expected_shape: tuple[int, ...]) -> str:
    if name not in checkpoint.tensors:
        raise CardPlanError(f"missing required checkpoint tensor {name!r}")
    got = checkpoint.tensors[name].shape
    if got != expected_shape:
        raise CardPlanError(f"{name}: checkpoint shape {list(got)}, expected {list(expected_shape)}")
    return name


def _std_dense(
    name: str,
    ttype: GGMLQuantizationType,
    ne: tuple[int, ...],
    sources: tuple[str, ...],
    transform: str = "verbatim",
    layer: int | None = None,
) -> CardTensorSpec:
    return CardTensorSpec(
        name=name,
        type_id=int(ttype),
        ne=ne,
        nbytes=rules.nbytes_for(ttype, ne),
        kind="standard_dense",
        sources=sources,
        transform=transform,
        descriptor=None,
        layer=layer,
    )


def _priv_bank_local(
    name: str,
    ctype: CardType,
    k: int,
    n: int,
    sources: tuple[str, ...],
    *,
    banks: int,
    transform: str = "linear_kn",
    transforms: Sequence[str] = ("transpose_kn",),
    layer: int | None = None,
) -> CardTensorSpec:
    k_pad = align_up(k, 32)
    n_pad = align_up(n, 32)
    desc = make_bank_local_descriptor(ctype, k_pad, n_pad, banks=banks, transforms=transforms)
    nbytes = card_gguf.expected_bytes(desc, ctype)
    return CardTensorSpec(
        name=name,
        type_id=int(ctype),
        ne=(k_pad, n_pad),
        nbytes=nbytes,
        kind="private_dense",
        sources=sources,
        transform=transform,
        descriptor=desc,
        layer=layer,
    )


def _priv_fused_gr_down(
    name: str,
    ctype: CardType,
    k: int,
    n: int,
    sources: tuple[str, ...],
    *,
    banks: int,
    transform: str = "linear_kn",
    transforms: Sequence[str] = ("transpose_kn",),
    layer: int | None = None,
) -> CardTensorSpec:
    k_pad = align_up(k, 32)
    n_pad = align_up(n, 32)
    desc = make_fused_gr_down_descriptor(ctype, k_pad, n_pad, banks=banks, transforms=transforms)
    nbytes = card_gguf.expected_bytes(desc, ctype)
    return CardTensorSpec(
        name=name,
        type_id=int(ctype),
        ne=(k_pad, n_pad),
        nbytes=nbytes,
        kind="private_dense",
        sources=sources,
        transform=transform,
        descriptor=desc,
        layer=layer,
    )


def _priv_interleaved(
    name: str,
    ctype: CardType,
    k: int,
    n: int,
    sources: tuple[str, ...],
    *,
    transform: str = "linear_kn",
    transforms: Sequence[str] = ("transpose_kn",),
    layer: int | None = None,
) -> CardTensorSpec:
    k_pad = align_up(k, 32)
    n_pad = align_up(n, 32)
    desc = make_interleaved_descriptor(ctype, k_pad, n_pad, transforms=transforms)
    nbytes = card_gguf.expected_bytes(desc, ctype)
    return CardTensorSpec(
        name=name,
        type_id=int(ctype),
        ne=(k_pad, n_pad),
        nbytes=nbytes,
        kind="private_dense",
        sources=sources,
        transform=transform,
        descriptor=desc,
        layer=layer,
    )


def _hf_layer_specs(
    checkpoint: Checkpoint,
    cfg: rules.Qwen4Config,
    profile: CardProfile,
    lp: str,
    layer: int,
    qsa: bool,
    ple: bool,
    banks: int,
) -> list[CardTensorSpec]:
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

    for part, hf_part in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
        hp = f"{lp}{hf_part}."
        specs.append(
            _std_dense(
                f"{gp}hc_{part}_norm.weight",
                QT.F32,
                (hc_dim,),
                (_require(checkpoint, hp + "hc_norm.weight", (hc_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        gr_down_transforms = (
            ("transpose_kn", "hc_down_inject_fused", "scale_0.25")
            if profile.dense_type != CardType.TTIOM_Q8_CODE_SCALE
            else ("transpose_kn", "hc_down_inject_fused")
        )
        specs.append(
            _priv_fused_gr_down(
                f"{gp}hc_{part}_down_inject.weight",
                profile.dense_type,
                hc_dim,
                hc_down_out,
                (
                    _require(checkpoint, hp + "input_mix_weight_down.weight", (hc_lr, hc_dim)),
                    _require(checkpoint, hp + "block_inject_weight.weight", (hc, hc_dim)),
                ),
                banks=banks,
                transform="hc_down_inject_fused",
                transforms=gr_down_transforms,
                layer=layer,
            )
        )
        specs.append(
            _priv_bank_local(
                f"{gp}hc_{part}_up.weight",
                profile.dense_type,
                hc_lr,
                hc_dim,
                (_require(checkpoint, hp + "input_mix_weight_up.weight", (hc_dim, hc_lr)),),
                banks=banks,
                layer=layer,
            )
        )

    if not qsa:
        la = f"{lp}linear_attn."
        specs.append(
            _priv_bank_local(
                f"{gp}attn_qkv.weight",
                profile.dense_type,
                h,
                conv_dim,
                (_require(checkpoint, la + "in_proj_qkv.weight", (conv_dim, h)),),
                banks=banks,
                transforms=("transpose_kn", "gdn_v_grouped"),
                layer=layer,
            )
        )
        specs.append(
            _priv_bank_local(
                f"{gp}attn_gate.weight",
                profile.dense_type,
                h,
                value_dim,
                (_require(checkpoint, la + "in_proj_z.weight", (value_dim, h)),),
                banks=banks,
                transforms=("transpose_kn", "gdn_v_grouped"),
                layer=layer,
            )
        )
        specs.append(
            _priv_interleaved(
                f"{gp}ssm_conv1d.weight",
                profile.small_dense_type,
                k_conv,
                conv_dim,
                (_require(checkpoint, la + "conv1d.weight", (conv_dim, 1, k_conv)),),
                transform="tap_major",
                transforms=("tap_major", "gdn_v_grouped"),
                layer=layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}ssm_dt.bias",
                QT.F32,
                (cfg.linear_num_value_heads,),
                (_require(checkpoint, la + "dt_bias", (cfg.linear_num_value_heads,)),),
                "gdn_vec",
                layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}ssm_a",
                QT.F32,
                (cfg.linear_num_value_heads,),
                (_require(checkpoint, la + "A_log", (cfg.linear_num_value_heads,)),),
                "gdn_ssm_a",
                layer,
            )
        )
        specs.append(
            _priv_interleaved(
                f"{gp}ssm_beta.weight",
                profile.small_dense_type,
                h,
                cfg.linear_num_value_heads,
                (_require(checkpoint, la + "in_proj_b.weight", (cfg.linear_num_value_heads, h)),),
                transforms=("transpose_kn", "gdn_v_grouped"),
                layer=layer,
            )
        )
        specs.append(
            _priv_interleaved(
                f"{gp}ssm_alpha.weight",
                profile.small_dense_type,
                h,
                cfg.linear_num_value_heads,
                (_require(checkpoint, la + "in_proj_a.weight", (cfg.linear_num_value_heads, h)),),
                transforms=("transpose_kn", "gdn_v_grouped"),
                layer=layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}ssm_norm.weight",
                QT.F32,
                (cfg.linear_value_head_dim,),
                (_require(checkpoint, la + "norm.weight", (cfg.linear_value_head_dim,)),),
                "verbatim",
                layer,
            )
        )
        specs.append(
            _priv_bank_local(
                f"{gp}ssm_out.weight",
                profile.dense_type,
                value_dim,
                h,
                (_require(checkpoint, la + "out_proj.weight", (h, value_dim)),),
                banks=banks,
                transforms=("transpose_kn", "gdn_v_grouped"),
                layer=layer,
            )
        )
    else:
        sa = f"{lp}self_attn."
        q_out = 2 * cfg.num_attention_heads * cfg.head_dim
        kv_out = cfg.num_key_value_heads * cfg.head_dim
        o_in = cfg.num_attention_heads * cfg.head_dim
        idx_qk = (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim
        idx_k = cfg.indexer_head_dim
        specs.append(
            _priv_bank_local(
                f"{gp}attn_q.weight",
                profile.dense_type,
                h,
                q_out,
                (_require(checkpoint, sa + "q_proj.weight", (q_out, h)),),
                banks=banks,
                transform="qsa_q_rope",
                transforms=("transpose_kn", "tt_rope"),
                layer=layer,
            )
        )
        specs.append(
            _priv_bank_local(
                f"{gp}attn_k.weight",
                profile.dense_type,
                h,
                kv_out,
                (_require(checkpoint, sa + "k_proj.weight", (kv_out, h)),),
                banks=banks,
                transform="qsa_k_rope",
                transforms=("transpose_kn", "tt_rope"),
                layer=layer,
            )
        )
        specs.append(
            _priv_bank_local(
                f"{gp}attn_v.weight",
                profile.dense_type,
                h,
                kv_out,
                (_require(checkpoint, sa + "v_proj.weight", (kv_out, h)),),
                banks=banks,
                layer=layer,
            )
        )
        specs.append(
            _priv_bank_local(
                f"{gp}attn_output.weight",
                profile.dense_type,
                o_in,
                h,
                (_require(checkpoint, sa + "o_proj.weight", (h, o_in)),),
                banks=banks,
                layer=layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}attn_q_norm.weight",
                QT.F32,
                (cfg.head_dim,),
                (_require(checkpoint, sa + "q_norm.weight", (cfg.head_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}attn_k_norm.weight",
                QT.F32,
                (cfg.head_dim,),
                (_require(checkpoint, sa + "k_norm.weight", (cfg.head_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _priv_bank_local(
                f"{gp}indexer.index_qk_proj.weight",
                profile.small_dense_type,
                h,
                idx_qk,
                (_require(checkpoint, sa + "indexer.index_qk_proj.weight", (idx_qk, h)),),
                banks=banks,
                transform="indexer_qk_rope",
                transforms=("transpose_kn", "tt_rope"),
                layer=layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}indexer.q_norm.weight",
                QT.F32,
                (idx_k,),
                (_require(checkpoint, sa + "indexer.q_layernorm.weight", (idx_k,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}indexer.k_norm.weight",
                QT.F32,
                (idx_k,),
                (_require(checkpoint, sa + "indexer.k_layernorm.weight", (idx_k,)),),
                "norm_plus_one",
                layer,
            )
        )

    if ple:
        ple_p = f"{lp}ple."
        pk = cfg.ple_conv_kernel_size
        specs.append(
            _priv_interleaved(
                f"{gp}ple_kv.weight",
                profile.dense_type,
                h,
                hc_dim + h,
                (
                    _require(checkpoint, ple_p + "key_proj.weight", (hc_dim, h)),
                    _require(checkpoint, ple_p + "value_proj.weight", (h, h)),
                ),
                transform="concat_dim0_kn",
                transforms=("transpose_kn", "ple_kv_fused"),
                layer=layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}ple_norm_key.weight",
                QT.F32,
                (hc_dim,),
                (_require(checkpoint, ple_p + "norm_key.weight", (hc_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}ple_norm_query.weight",
                QT.F32,
                (hc_dim,),
                (_require(checkpoint, ple_p + "norm_query.weight", (hc_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _std_dense(
                f"{gp}ple_norm_conv.weight",
                QT.F32,
                (hc_dim,),
                (_require(checkpoint, ple_p + "norm_conv.weight", (hc_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _priv_interleaved(
                f"{gp}ple_conv1d.weight",
                profile.small_dense_type,
                pk,
                hc_dim,
                (_require(checkpoint, ple_p + "conv1d.weight", (hc_dim, 1, pk)),),
                transform="tap_major",
                transforms=("tap_major",),
                layer=layer,
            )
        )

    mp = f"{lp}mlp."
    specs.append(
        _std_dense(
            f"{gp}ffn_gate_inp.weight",
            QT.BF16,
            (h, n_exp),
            (_require(checkpoint, mp + "gate.weight", (n_exp, h)),),
            "verbatim",
            layer,
        )
    )
    specs.append(
        _std_dense(
            f"{gp}ffn_gate_inp_shexp.weight",
            QT.F32,
            (h,),
            (_require(checkpoint, mp + "shared_expert_gate.weight", (1, h)),),
            "squeeze",
            layer,
        )
    )
    specs.append(
        _priv_bank_local(
            f"{gp}ffn_gate_shexp.weight",
            profile.shared_expert_type,
            h,
            sh_inter,
            (_require(checkpoint, mp + "shared_expert.gate_proj.weight", (sh_inter, h)),),
            banks=banks,
            layer=layer,
        )
    )
    specs.append(
        _priv_bank_local(
            f"{gp}ffn_up_shexp.weight",
            profile.shared_expert_type,
            h,
            sh_inter,
            (_require(checkpoint, mp + "shared_expert.up_proj.weight", (sh_inter, h)),),
            banks=banks,
            layer=layer,
        )
    )
    specs.append(
        _priv_bank_local(
            f"{gp}ffn_down_shexp.weight",
            profile.shared_expert_type,
            sh_inter,
            h,
            (_require(checkpoint, mp + "shared_expert.down_proj.weight", (h, sh_inter)),),
            banks=banks,
            layer=layer,
        )
    )

    gu_src = _require(checkpoint, mp + "experts.gate_up_proj", (n_exp, 2 * inter, h))
    dn_src = _require(checkpoint, mp + "experts.down_proj", (n_exp, h, inter))
    exp_transforms = ("transpose_kn",) if profile.expert_type == CardType.TTIOM_BFP4_B else ()
    for m_name, src_name, k_dim, n_dim, mat in (
        ("ffn_gate_exps.weight", gu_src, h, inter, "gate"),
        ("ffn_up_exps.weight", gu_src, h, inter, "up"),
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


def _hf_nextn_specs(
    checkpoint: Checkpoint,
    cfg: rules.Qwen4Config,
    profile: CardProfile,
    layer: int,
    banks: int,
) -> list[CardTensorSpec]:
    h = cfg.hidden_size
    hc_dim = cfg.hc_count * h
    hc_lr = cfg.hc_lowrank
    gp = f"blk.{layer}.nextn."
    hm = "mtp.hyper_connection_mixer."
    return [
        _priv_bank_local(
            f"{gp}eh_proj.weight",
            profile.dense_type,
            2 * h,
            h,
            (
                _require(checkpoint, "mtp.fc_embedding.weight", (h, h)),
                _require(checkpoint, "mtp.fc_hidden.weight", (h, h)),
            ),
            banks=banks,
            transform="concat_dim1_kn",
            transforms=("transpose_kn",),
            layer=layer,
        ),
        _std_dense(
            f"{gp}enorm.weight",
            QT.F32,
            (h,),
            (_require(checkpoint, "mtp.pre_fc_norm_embedding.weight", (h,)),),
            "norm_plus_one",
            layer,
        ),
        _std_dense(
            f"{gp}hnorm.weight",
            QT.F32,
            (hc_dim,),
            (_require(checkpoint, "mtp.pre_fc_norm_hidden.weight", (hc_dim,)),),
            "norm_plus_one",
            layer,
        ),
        _std_dense(
            f"{gp}hc_head_norm.weight",
            QT.F32,
            (hc_dim,),
            (_require(checkpoint, hm + "hc_norm.weight", (hc_dim,)),),
            "norm_plus_one",
            layer,
        ),
        _priv_fused_gr_down(
            f"{gp}hc_head_down.weight",
            profile.dense_type,
            hc_dim,
            hc_lr,
            (_require(checkpoint, hm + "input_mix_weight_down.weight", (hc_lr, hc_dim)),),
            banks=banks,
            transforms=("transpose_kn", "scale_0.25")
            if profile.dense_type != CardType.TTIOM_Q8_CODE_SCALE
            else ("transpose_kn",),
            layer=layer,
        ),
        _priv_bank_local(
            f"{gp}hc_head_up.weight",
            profile.dense_type,
            hc_lr,
            hc_dim,
            (_require(checkpoint, hm + "input_mix_weight_up.weight", (hc_dim, hc_lr)),),
            banks=banks,
            layer=layer,
        ),
    ]


class HfCardSource:
    """HF BF16 safetensors checkpoint adapter implementing CardSource."""

    def __init__(self, checkpoint_dir: Path | str, *, checkpoint: Checkpoint | None = None) -> None:
        self._dir = Path(checkpoint_dir)
        self._ckpt = checkpoint if checkpoint is not None else Checkpoint(self._dir, metadata=rules.CHECKPOINT_METADATA)
        self._cfg = rules.load_config(self._dir)
        self._n_mtp = rules.mtp_layer_count(self._ckpt, self._cfg)
        self._ple_info = rules._ple_shard_names(self._ckpt, self._cfg) if self._cfg.ple_layers else None

    @property
    def source_format(self) -> str:
        return "hf_bf16"

    @property
    def source_file(self) -> str:
        return str(self._dir)

    @property
    def cfg(self) -> rules.Qwen4Config:
        return self._cfg

    @property
    def has_mtp(self) -> bool:
        return self._n_mtp > 0

    @property
    def all_routed_experts_mxfp4(self) -> bool:
        return False

    def stat(self) -> dict[str, Any]:
        return self._ckpt.stat()

    def source_sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.stat()).encode("utf-8")).hexdigest()

    def base_metadata_kvs(self, *, include_drafter: bool) -> list[tuple]:
        raw = rules.metadata_kvs(self._dir, self._ckpt, self._cfg)
        if include_drafter or not self.has_mtp:
            return raw
        n_layers = self._cfg.num_hidden_layers
        out: list[tuple] = []
        for entry in raw:
            key = entry[0]
            if key == "qwen4exp.nextn_predict_layers":
                continue
            if key == "qwen4exp.block_count":
                out.append((key, VT.UINT32, n_layers))
            elif key == "qwen4exp.attention.recurrent_layers":
                out.append((key, VT.ARRAY, list(entry[2])[:n_layers], VT.BOOL))
            elif key == "qwen4exp.attention.compress_ratios":
                out.append((key, VT.ARRAY, list(entry[2])[:n_layers], VT.INT32))
            else:
                out.append(entry)
        return out

    def validate_and_specs(self, profile: CardProfile, *, include_drafter: bool, banks: int) -> list[CardTensorSpec]:
        cfg = self._cfg
        ckpt = self._ckpt
        h = cfg.hidden_size
        hc_dim = cfg.hc_count * h
        hc_lr = cfg.hc_lowrank
        p = rules.PREFIX

        specs: list[CardTensorSpec] = [
            _std_dense(
                "token_embd.weight",
                QT.BF16,
                (h, cfg.vocab_size),
                (_require(ckpt, p + "embed_tokens.weight", (cfg.vocab_size, h)),),
                "verbatim",
            )
        ]
        if (not cfg.tie_word_embeddings) and ("lm_head.weight" in ckpt.tensors):
            if profile.lm_head_type == CardType.TTIOM_Q8_CODE_SCALE:
                specs.append(
                    _priv_bank_local(
                        "output.weight",
                        profile.lm_head_type,
                        h,
                        cfg.vocab_size,
                        (_require(ckpt, "lm_head.weight", (cfg.vocab_size, h)),),
                        banks=banks,
                    )
                )
            else:
                specs.append(
                    _priv_interleaved(
                        "output.weight",
                        profile.lm_head_type,
                        h,
                        cfg.vocab_size,
                        (_require(ckpt, "lm_head.weight", (cfg.vocab_size, h)),),
                    )
                )
        hm = f"{p}hyper_connection_mixer."
        specs.append(
            _std_dense(
                "output_hc_norm.weight",
                QT.F32,
                (hc_dim,),
                (_require(ckpt, hm + "hc_norm.weight", (hc_dim,)),),
                "norm_plus_one",
            )
        )
        specs.append(
            _priv_fused_gr_down(
                "output_hc_down.weight",
                profile.dense_type,
                hc_dim,
                hc_lr,
                (_require(ckpt, hm + "input_mix_weight_down.weight", (hc_lr, hc_dim)),),
                banks=banks,
                transforms=("transpose_kn", "scale_0.25")
                if profile.dense_type != CardType.TTIOM_Q8_CODE_SCALE
                else ("transpose_kn",),
            )
        )
        specs.append(
            _priv_bank_local(
                "output_hc_up.weight",
                profile.dense_type,
                hc_lr,
                hc_dim,
                (_require(ckpt, hm + "input_mix_weight_up.weight", (hc_dim, hc_lr)),),
                banks=banks,
            )
        )

        for layer in range(cfg.num_hidden_layers):
            qsa = cfg.layer_types[layer] == "full_attention"
            ple = layer in cfg.ple_layers
            specs.extend(_hf_layer_specs(ckpt, cfg, profile, f"{p}layers.{layer}.", layer, qsa, ple, banks))

        if include_drafter:
            d_layer = cfg.num_hidden_layers
            specs.extend(_hf_layer_specs(ckpt, cfg, profile, "mtp.layers.0.", d_layer, True, False, banks))
            specs.extend(_hf_nextn_specs(ckpt, cfg, profile, d_layer, banks))

        if self._ple_info is not None:
            ple_shards, head_dim, total_rows = self._ple_info
            ple_ne = (head_dim, total_rows)
            specs.append(
                CardTensorSpec(
                    name="per_layer_token_embd.weight",
                    type_id=int(QT.Q8_0),
                    ne=ple_ne,
                    nbytes=rules.nbytes_for(QT.Q8_0, ple_ne),
                    kind="ple_embed",
                    sources=tuple(ple_shards),
                    transform="ple_embed",
                )
            )
        return specs

    def _read_bf16_u16(self, name: str) -> np.ndarray:
        info = self._ckpt.tensors[name]
        raw = self._ckpt.read(name)
        if info.dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").copy()
            if ((u16 & 0x7F80) == 0x7F80).any():
                raise ValueError(f"{name}: contains non-finite BF16 values")
            return u16.reshape(info.shape)
        if info.dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(info.shape)
            return card_pack.f32_to_bf16_u16(arr, name=name)
        raise ValueError(f"{name}: unsupported HF source dtype {info.dtype}")

    def read_private_dense_q8_0_raw(self, spec: CardTensorSpec) -> np.ndarray | None:
        return None

    def _read_private_dense_bf16_u16_unscaled(self, spec: CardTensorSpec) -> np.ndarray:
        tr = spec.transform
        cfg = self._cfg
        rope_r = int(round(cfg.head_dim * cfg.partial_rotary_factor))
        if tr == "linear_kn":
            return card_pack.transpose_kn(self._read_bf16_u16(spec.sources[0]))
        if tr == "concat_dim0_kn":
            a = self._read_bf16_u16(spec.sources[0])
            b = self._read_bf16_u16(spec.sources[1])
            return card_pack.transpose_kn(np.concatenate([a, b], axis=0))
        if tr == "concat_dim1_kn":
            a = self._read_bf16_u16(spec.sources[0])
            b = self._read_bf16_u16(spec.sources[1])
            return card_pack.transpose_kn(np.concatenate([a, b], axis=1))
        if tr == "hc_down_inject_fused":
            down = self._read_bf16_u16(spec.sources[0])
            inj = self._read_bf16_u16(spec.sources[1])
            return card_pack.transpose_kn(card_pack.fuse_hc_down_inject_packed(down, inj))
        if tr == "qsa_q_rope":
            w = self._read_bf16_u16(spec.sources[0])
            w = card_pack.tt_rope_permute_rows(
                w,
                n_heads=cfg.num_attention_heads,
                head_dim=cfg.head_dim,
                head_stride=2 * cfg.head_dim,
                rotary_dim=rope_r,
            )
            return card_pack.transpose_kn(w)
        if tr == "qsa_k_rope":
            w = self._read_bf16_u16(spec.sources[0])
            w = card_pack.tt_rope_permute_rows(
                w,
                n_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                head_stride=cfg.head_dim,
                rotary_dim=rope_r,
            )
            return card_pack.transpose_kn(w)
        if tr == "indexer_qk_rope":
            w = self._read_bf16_u16(spec.sources[0])
            w = card_pack.tt_rope_permute_rows(
                w,
                n_heads=cfg.indexer_n_heads + 1,
                head_dim=cfg.indexer_head_dim,
                head_stride=cfg.indexer_head_dim,
                rotary_dim=rope_r,
            )
            return card_pack.transpose_kn(w)
        if tr == "tap_major":
            return card_pack.conv1d_tap_major(self._read_bf16_u16(spec.sources[0]))
        raise ValueError(f"{spec.name}: unknown private dense transform {tr!r}")

    def _needs_gr_down_scale(self, spec: CardTensorSpec) -> bool:
        return (
            spec.descriptor is not None
            and spec.descriptor["layout"] == "fused_gr_down"
            and spec.type_id != int(CardType.TTIOM_Q8_CODE_SCALE)
        )

    def read_private_dense_bf16_u16(self, spec: CardTensorSpec) -> np.ndarray:
        u16 = self._read_private_dense_bf16_u16_unscaled(spec)
        if self._needs_gr_down_scale(spec):
            f32 = (u16.astype("<u4") << np.uint32(16)).view("<f4") * np.float32(0.25)
            return card_pack.f32_to_bf16_u16(f32, name=spec.name)
        return u16

    def read_private_dense_f32(self, spec: CardTensorSpec) -> np.ndarray:
        u16 = self._read_private_dense_bf16_u16_unscaled(spec)
        f32 = (u16.astype("<u4") << np.uint32(16)).view("<f4")
        if self._needs_gr_down_scale(spec):
            return f32 * np.float32(0.25)
        return f32

    def read_routed_expert_mxfp4_raw(self, spec: CardTensorSpec, expert: int) -> bytes | None:
        return None

    def read_routed_expert_f32(self, spec: CardTensorSpec, expert: int) -> torch.Tensor:
        assert spec.matrix is not None
        src_name = spec.sources[0]
        info = self._ckpt.tensors[src_name]
        if info.dtype != "BF16":
            raise ValueError(f"{src_name}: expected BF16 dtype for routed experts, got {info.dtype}")
        k, n, _ = spec.ne
        row_range = range(0, n) if spec.matrix == "gate" else range(n, 2 * n) if spec.matrix == "up" else None
        raw = self._ckpt.read(src_name, rows=row_range, at=(expert,))
        u16 = np.frombuffer(raw, dtype="<u2")
        if ((u16 & 0x7F80) == 0x7F80).any():
            raise ValueError(f"{spec.name}[{expert}]: contains non-finite BF16 values")
        return torch.from_numpy(u16.copy()).view(torch.bfloat16).reshape(n, k).float()

    def write_standard_tensor(self, spec: CardTensorSpec, fd: int, offset: int) -> bytes:
        std_spec = rules.TensorSpec(
            name=spec.name,
            ggml_type=GGMLQuantizationType(spec.type_id),
            ne=spec.ne,
            nbytes=spec.nbytes,
            kind="dense" if spec.kind == "standard_dense" else spec.kind,
            sources=spec.sources,
            transform=spec.transform,
            layer=spec.layer,
            matrix=spec.matrix,
        )
        if spec.kind == "standard_dense":
            return pack.write_dense_tensor(self._ckpt, self._cfg, std_spec, fd, offset)
        if spec.kind == "ple_embed":
            return pack.write_ple_embed(self._ckpt, std_spec, fd, offset)
        raise ValueError(f"{spec.name}: unexpected standard tensor kind {spec.kind!r}")


def assign_card_shards(
    specs: Sequence[CardTensorSpec],
    split_max_size: int,
    alignment: int = ALIGNMENT,
) -> list[list[CardTensorSpec]]:
    if split_max_size < 0:
        raise CardPlanError(f"split_max_size must be >= 0, got {split_max_size}")
    if split_max_size == 0 or not specs:
        return [list(specs)]
    shards: list[list[CardTensorSpec]] = []
    current: list[CardTensorSpec] = []
    current_bytes = 0
    for spec in specs:
        padded = align_up(spec.nbytes, alignment)
        if current and current_bytes + padded > split_max_size:
            shards.append(current)
            current = [spec]
            current_bytes = padded
        else:
            current.append(spec)
            current_bytes += padded
    if current:
        shards.append(current)
    return shards


def make_card_plan(
    source: CardSource,
    output: Path | str,
    *,
    profile: str = DEFAULT_PROFILE,
    hessians_dir: Path | str | None = None,
    experts: str = "auto",
    shared_expert: str = DEFAULT_SHARED_EXPERT,
    include_drafter: bool | None = None,
    split_max_size: int = DEFAULT_SPLIT_MAX_SIZE,
    alignment: int = ALIGNMENT,
    device: dict[str, Any] = BLACKHOLE_P150A_DEVICE,
) -> CardPlan:
    """Build a deterministic CardPlan from any CardSource."""
    from ttiom.convert import stats

    out = Path(output)
    if split_max_size < 0:
        raise CardPlanError(f"split_max_size must be >= 0, got {split_max_size}")

    try:
        resolved = resolve_profile(
            profile,
            experts=experts,
            shared_expert=shared_expert,
            has_hessians=hessians_dir is not None,
            source_all_mxfp4=source.all_routed_experts_mxfp4,
        )
    except ValueError as err:
        raise CardPlanError(str(err)) from err

    if include_drafter is True and not source.has_mtp:
        raise CardPlanError("--include-drafter requested, but source has no mtp.* Drafter tensors")
    eff_drafter = source.has_mtp if include_drafter is None else include_drafter

    h_dir: Path | None = None
    h_sha256: str | None = None
    cal_tokens = 0
    agentic_weight = 1.0
    if hessians_dir is not None:
        h_dir = Path(hessians_dir)
        es = stats.open(h_dir, source.cfg.shape_dict())
        h_sha256 = es.sha256
        cal_tokens = es.tokens
        agentic_weight = es.agentic_weight

    banks = int(device["dram_banks"])
    specs = source.validate_and_specs(resolved, include_drafter=eff_drafter, banks=banks)
    descriptors = {s.name: s.descriptor for s in specs if s.descriptor is not None}

    source_meta = build_source_metadata(
        source_file=source.source_file,
        source_format=source.source_format,
        source_sha256=source.source_sha256(),
        converter_commit=_converter_commit(),
        gptq_enabled=resolved.gptq_enabled,
        hessian_sha256=h_sha256,
        calibration_tokens=cal_tokens,
        agentic_weight=agentic_weight,
    )
    shard0_base_kvs = list(source.base_metadata_kvs(include_drafter=eff_drafter))
    shard0_base_kvs.extend(
        card_metadata_kvs(resolved, device=device, source=source_meta, tensors_descriptors=descriptors)
    )

    grouped = assign_card_shards(specs, split_max_size, alignment=alignment)
    shard_count = len(grouped)
    paths = tg.shard_paths(out, shard_count)
    total_tensors = len(specs)

    shards: list[CardShardPlan] = []
    for idx, (path, group) in enumerate(zip(paths, grouped, strict=True)):
        kvs: list[tuple] = list(shard0_base_kvs) if idx == 0 else []
        if shard_count > 1:
            kvs.extend(
                [
                    ("split.no", VT.UINT16, idx),
                    ("split.count", VT.UINT16, shard_count),
                    ("split.tensors.count", VT.INT32, total_tensors),
                ]
            )
        header_tensors = [(s.name, s.type_id, s.ne, s.nbytes) for s in group]
        data_offset, offsets, file_size = card_gguf.card_layout(kvs, header_tensors, alignment=alignment)
        planned = [
            PlannedCardTensor(spec=s, shard=idx, index=t_idx, offset=off)
            for t_idx, (s, off) in enumerate(zip(group, offsets, strict=True))
        ]
        shards.append(
            CardShardPlan(
                index=idx,
                path=path,
                kvs=kvs,
                tensors=planned,
                data_offset=data_offset,
                file_size=file_size,
            )
        )

    plan_key = {
        "version": 1,
        "format": "card",
        "profile": profile_json(resolved),
        "device": device,
        "source_format": source.source_format,
        "source_stat": source.stat(),
        "hessians_sha256": h_sha256,
        "include_drafter": eff_drafter,
        "split_max_size": split_max_size,
        "alignment": alignment,
        "shards": [
            {
                "name": s.path.name,
                "tensors": [(t.spec.name, t.spec.type_id, list(t.spec.ne), t.offset, t.spec.nbytes) for t in s.tensors],
            }
            for s in shards
        ],
    }
    plan_hash = tg.cs_hex(canonical_json(plan_key).encode("utf-8"))
    return CardPlan(
        output=out,
        profile=resolved,
        device=dict(device),
        hessians_dir=h_dir,
        hessians_sha256=h_sha256,
        include_drafter=eff_drafter,
        split_max_size=split_max_size,
        plan_hash=plan_hash,
        cfg=source.cfg,
        shards=shards,
    )
