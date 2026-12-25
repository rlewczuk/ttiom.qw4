# SPDX-License-Identifier: Apache-2.0
"""Card File profiles (C3-GPTQ-v1), metadata builders, and tensor bank descriptors."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Sequence
from typing import Any

from gguf import GGUFValueType

from ttiom.convert.card_gguf import (
    ALIGNMENT,
    Q8_SCALE_STRIP_BYTES,
    TILE_BYTES_BY_TYPE,
    CardType,
    align_up,
)

VT = GGUFValueType

CARD_LAYOUT_VERSION = 2
DEFAULT_PROFILE = "c3-gptq"
DEFAULT_SHARED_EXPERT = "bf16"
PROFILES = ("c3-gptq", "exact-mxfp4")
EXPERT_MODES = ("auto", "bfp4-gptq", "bfp4-rtn", "mxfp4-coded", "bfp8")
SHARED_EXPERT_MODES = ("bf16", "q8-code")

REQUIRED_CARD_KEYS = (
    "ttiom.card.layout_version",
    "ttiom.card.profile",
    "ttiom.card.device",
    "ttiom.card.source",
    "ttiom.card.tensors",
)

BLACKHOLE_P150A_DEVICE: dict[str, Any] = {
    "arch": "blackhole",
    "dram_banks": 8,
    "worker_grid": [11, 10],
    "harvesting": "p150a_11x10",
    "page_alignment": ALIGNMENT,
}

_EXPERT_MODE_MAP: dict[str, tuple[CardType, str, bool]] = {
    "bfp4-gptq": (CardType.TTIOM_BFP4_B, "bfp4_b", True),
    "bfp4-rtn": (CardType.TTIOM_BFP4_B, "bfp4_b", False),
    "mxfp4-coded": (CardType.TTIOM_MXFP4_CODED, "mxfp4_coded", False),
    "bfp8": (CardType.TTIOM_BFP8_B, "bfp8_b", False),
}

_SHARED_MODE_MAP: dict[str, tuple[CardType, str]] = {
    "q8-code": (CardType.TTIOM_Q8_CODE_SCALE, "q8_code"),
    "bf16": (CardType.TTIOM_BF16_TILED, "bf16"),
}


@dataclasses.dataclass(frozen=True)
class CardProfile:
    """Resolved Card Profile parameters for one build."""

    cli_profile: str
    profile_name: str
    expert_mode: str
    expert_type: CardType
    expert_dtype: str
    gptq_enabled: bool
    shared_expert_mode: str
    shared_expert_type: CardType
    shared_expert_dtype: str
    dense_type: CardType = CardType.TTIOM_BFP8_B
    dense_dtype: str = "bfp8_b"
    small_dense_type: CardType = CardType.TTIOM_BF16_TILED
    lm_head_type: CardType = CardType.TTIOM_BFP8_B
    kv_dtype: str = "bfp8_b"
    index_dtype: str = "bfp8_b"
    fp32_parts: tuple[str, ...] = ("hc", "gdn_state", "qsa_softmax", "router")

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "cli_profile": self.cli_profile,
            "dense_dtype": self.dense_dtype,
            "expert_dtype": self.expert_dtype,
            "shared_expert_dtype": self.shared_expert_dtype,
            "kv_dtype": self.kv_dtype,
            "index_dtype": self.index_dtype,
            "fp32_parts": list(self.fp32_parts),
            "fidelity": {
                "bulk_dense": "HiFi4" if self.dense_type == CardType.TTIOM_BF16_TILED else "HiFi2",
                "shared_expert": "HiFi4",
                "small_dense": "HiFi4",
                "lm_head": "HiFi4" if self.lm_head_type == CardType.TTIOM_BF16_TILED else "LoFi",
                "routed_experts": "LoFi" if self.expert_type == CardType.TTIOM_BFP4_B else "HiFi4",
            },
            "overrides": {},
        }


def resolve_profile(
    profile: str = DEFAULT_PROFILE,
    *,
    experts: str = "auto",
    shared_expert: str = DEFAULT_SHARED_EXPERT,
    has_hessians: bool = False,
    source_all_mxfp4: bool = False,
) -> CardProfile:
    """Resolve CLI profile/expert/shared-expert options into a validated CardProfile."""
    if profile not in PROFILES:
        raise ValueError(f"unknown Card profile {profile!r}, expected one of {', '.join(PROFILES)}")
    if experts not in EXPERT_MODES:
        raise ValueError(f"unknown --experts mode {experts!r}, expected one of {', '.join(EXPERT_MODES)}")
    if shared_expert not in SHARED_EXPERT_MODES:
        raise ValueError(
            f"unknown --shared-expert mode {shared_expert!r}, expected one of {', '.join(SHARED_EXPERT_MODES)}"
        )

    if experts == "auto":
        resolved_experts = "mxfp4-coded" if (profile == "exact-mxfp4" or source_all_mxfp4) else "bfp4-gptq"
    else:
        resolved_experts = experts

    if resolved_experts == "bfp4-gptq" and not has_hessians:
        raise ValueError(
            f"profile {profile!r} requires --hessians <dir> for GPTQ-calibrated bfp4_b experts "
            "(or pass --experts bfp4-rtn explicitly for uncalibrated RTN, or --experts bfp8)"
        )

    expert_type, expert_dtype, gptq_enabled = _EXPERT_MODE_MAP[resolved_experts]
    if profile == "exact-mxfp4":
        return CardProfile(
            cli_profile=profile,
            profile_name="EXACT-MXFP4-v1",
            expert_mode=resolved_experts,
            expert_type=expert_type,
            expert_dtype=expert_dtype,
            gptq_enabled=gptq_enabled,
            shared_expert_mode="bf16",
            shared_expert_type=CardType.TTIOM_BF16_TILED,
            shared_expert_dtype="bf16",
            dense_type=CardType.TTIOM_BF16_TILED,
            dense_dtype="bf16",
            small_dense_type=CardType.TTIOM_BF16_TILED,
            lm_head_type=CardType.TTIOM_BF16_TILED,
        )

    shared_type, shared_dtype = _SHARED_MODE_MAP[shared_expert]
    return CardProfile(
        cli_profile=profile,
        profile_name="C3-GPTQ-v1",
        expert_mode=resolved_experts,
        expert_type=expert_type,
        expert_dtype=expert_dtype,
        gptq_enabled=gptq_enabled,
        shared_expert_mode=shared_expert,
        shared_expert_type=shared_type,
        shared_expert_dtype=shared_dtype,
    )


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def compute_profile_sha256(profile_dict: dict[str, Any]) -> str:
    body = {k: v for k, v in profile_dict.items() if k != "profile_sha256"}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def profile_json(profile: CardProfile) -> str:
    body = profile.to_canonical_dict()
    body["profile_sha256"] = compute_profile_sha256(body)
    return canonical_json(body)


def verify_profile_sha256(profile_dict: dict[str, Any]) -> bool:
    got = profile_dict.get("profile_sha256")
    if not isinstance(got, str) or len(got) != 64:
        return False
    return got == compute_profile_sha256(profile_dict)


def build_source_metadata(
    *,
    source_file: str,
    source_format: str,
    source_sha256: str,
    converter_commit: str,
    gptq_enabled: bool,
    hessian_sha256: str | None = None,
    calibration_tokens: int = 0,
    agentic_weight: float = 1.0,
) -> dict[str, Any]:
    if gptq_enabled:
        gptq: dict[str, Any] = {
            "enabled": True,
            "damp": 1.0,
            "dead_policy": "live_mean",
            "exp_search": -1,
            "hessian_sha256": hessian_sha256,
            "calibration_tokens": int(calibration_tokens),
            "agentic_weight": float(agentic_weight),
        }
    else:
        gptq = {"enabled": False}
    return {
        "source_file": source_file,
        "source_format": source_format,
        "source_sha256": source_sha256,
        "converter_commit": converter_commit,
        "gptq": gptq,
    }


def card_metadata_kvs(
    profile: CardProfile,
    *,
    device: dict[str, Any],
    source: dict[str, Any],
    tensors_descriptors: dict[str, dict[str, Any]],
) -> list[tuple]:
    """Return the five shard-0 ttiom.card.* GGUF metadata KVs."""
    return [
        ("ttiom.card.layout_version", VT.UINT32, CARD_LAYOUT_VERSION),
        ("ttiom.card.profile", VT.STRING, profile_json(profile)),
        ("ttiom.card.device", VT.STRING, canonical_json(device)),
        ("ttiom.card.source", VT.STRING, canonical_json(source)),
        ("ttiom.card.tensors", VT.STRING, canonical_json(tensors_descriptors)),
    ]


def make_bank_local_descriptor(
    type_id: CardType,
    k_pad: int,
    n_pad: int,
    *,
    banks: int = 8,
    transforms: Sequence[str] = (),
) -> dict[str, Any]:
    if k_pad <= 0 or n_pad <= 0 or k_pad % 32 != 0 or n_pad % 32 != 0:
        raise ValueError(f"bank_local_nmajor requires positive multiples of 32, got ({k_pad}, {n_pad})")
    kt = k_pad // 32
    nt = n_pad // 32
    nt_per_bank = (nt + banks - 1) // banks
    tile_bytes = TILE_BYTES_BY_TYPE[type_id]
    code_bytes = kt * nt_per_bank * tile_bytes
    if type_id == CardType.TTIOM_Q8_CODE_SCALE:
        scale_offset_bytes = align_up(code_bytes, ALIGNMENT)
        scale_bytes = kt * nt_per_bank * Q8_SCALE_STRIP_BYTES
        bank_stride_bytes = scale_offset_bytes + align_up(scale_bytes, ALIGNMENT)
    else:
        scale_offset_bytes = 0
        bank_stride_bytes = align_up(code_bytes, ALIGNMENT)
    return {
        "layout": "bank_local_nmajor",
        "banks": banks,
        "kt": kt,
        "nt": nt,
        "nt_per_bank": nt_per_bank,
        "bank_stride_bytes": bank_stride_bytes,
        "tile_bytes": tile_bytes,
        "scale_offset_bytes": scale_offset_bytes,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "transforms": list(transforms),
    }


def make_fused_gr_down_descriptor(
    type_id: CardType,
    k_pad: int,
    n_pad: int,
    *,
    banks: int = 8,
    transforms: Sequence[str] = (),
) -> dict[str, Any]:
    if k_pad <= 0 or n_pad <= 0 or k_pad % 32 != 0 or n_pad % 32 != 0:
        raise ValueError(f"fused_gr_down requires positive multiples of 32, got ({k_pad}, {n_pad})")
    kt = k_pad // 32
    nt = n_pad // 32
    if banks <= 0 or kt % banks != 0:
        raise ValueError(f"fused_gr_down requires kt ({kt}) divisible by banks ({banks})")
    kt_per_bank = kt // banks
    tile_bytes = TILE_BYTES_BY_TYPE[type_id]
    code_bytes = nt * kt_per_bank * tile_bytes
    if type_id == CardType.TTIOM_Q8_CODE_SCALE:
        scale_offset_bytes = align_up(code_bytes, ALIGNMENT)
        scale_bytes = nt * kt_per_bank * Q8_SCALE_STRIP_BYTES
        bank_stride_bytes = scale_offset_bytes + align_up(scale_bytes, ALIGNMENT)
    else:
        scale_offset_bytes = 0
        bank_stride_bytes = align_up(code_bytes, ALIGNMENT)
    return {
        "layout": "fused_gr_down",
        "banks": banks,
        "kt": kt,
        "nt": nt,
        "nt_per_bank": nt,
        "bank_stride_bytes": bank_stride_bytes,
        "tile_bytes": tile_bytes,
        "scale_offset_bytes": scale_offset_bytes,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "transforms": list(transforms),
    }


def make_interleaved_descriptor(
    type_id: CardType,
    k_pad: int,
    n_pad: int,
    *,
    transforms: Sequence[str] = (),
) -> dict[str, Any]:
    if k_pad <= 0 or n_pad <= 0 or k_pad % 32 != 0 or n_pad % 32 != 0:
        raise ValueError(f"interleaved_tiles requires positive multiples of 32, got ({k_pad}, {n_pad})")
    kt = k_pad // 32
    nt = n_pad // 32
    tile_bytes = TILE_BYTES_BY_TYPE[type_id]
    total = kt * nt * tile_bytes
    return {
        "layout": "interleaved_tiles",
        "banks": 1,
        "kt": kt,
        "nt": nt,
        "nt_per_bank": nt,
        "bank_stride_bytes": total,
        "tile_bytes": tile_bytes,
        "scale_offset_bytes": 0,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "transforms": list(transforms),
    }


def make_slot_pages_descriptor(
    type_id: CardType,
    k: int,
    n: int,
    experts: int,
    *,
    transforms: Sequence[str] = (),
) -> dict[str, Any]:
    if k <= 0 or n <= 0 or k % 32 != 0 or n % 32 != 0 or experts <= 0:
        raise ValueError(f"slot_pages requires positive multiples of 32 and experts > 0, got ({k}, {n}, {experts})")
    kt = k // 32
    nt = n // 32
    tile_bytes = TILE_BYTES_BY_TYPE[type_id]
    if type_id == CardType.TTIOM_MXFP4_CODED:
        if k % 64 != 0:
            raise ValueError(f"TTIOM_MXFP4_CODED requires K % 64 == 0, got K={k}")
        pages_per_slot = (kt * nt) // 2
    elif type_id in (CardType.TTIOM_BFP4_B, CardType.TTIOM_BFP8_B):
        pages_per_slot = kt * nt
    else:
        raise ValueError(f"unsupported slot_pages type {type_id.name}")
    slot_bytes = pages_per_slot * tile_bytes
    return {
        "layout": "slot_pages",
        "banks": 1,
        "kt": kt,
        "nt": nt,
        "nt_per_bank": nt,
        "bank_stride_bytes": slot_bytes,
        "tile_bytes": tile_bytes,
        "scale_offset_bytes": 0,
        "group_k_tiles": 0,
        "cols_per_worker": 0,
        "experts": experts,
        "pages_per_slot": pages_per_slot,
        "transforms": list(transforms),
    }
