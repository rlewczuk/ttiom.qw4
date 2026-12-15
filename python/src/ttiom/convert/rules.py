# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B portable qwen4exp GGUF v3 metadata and tensor planning rules.

Matches docs/formats.md § Portable qwen4exp GGUF and src.ref/llama.cpp/conversion/qwen4exp.py.
"""

import dataclasses
import json
import math
from pathlib import Path

import gguf
from gguf import GGMLQuantizationType, GGUFValueType

from ttiom.convert import qwen4_tokenizer
from ttiom.convert.sources import Checkpoint

ARCH = "qwen4exp"
MODEL_NAME = "Qwen4-35B-A3B"
PREFIX = "model.language_model."
QUANT_MODES = ("mxfp4", "q8_0", "bf16")
CHECKPOINT_METADATA = (
    "model.safetensors.index.json",
    "config.json",
    "tiktoken.model",
    "tokenizer_config.json",
    "tokenization_qwen4.py",
)

QT = GGMLQuantizationType
VT = GGUFValueType
_DEFAULT_MROPE_SECTION = (11, 11, 10, 0)


@dataclasses.dataclass(frozen=True)
class Qwen4Config:
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    full_attention_interval: int
    hc_count: int
    hc_lowrank: int
    rms_norm_eps: float
    vocab_size: int
    tie_word_embeddings: bool
    max_position_embeddings: int
    # GDN (linear attention)
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    # QSA (full attention)
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary_factor: float
    mrope_section: tuple[int, ...]
    indexer_n_heads: int
    indexer_head_dim: int
    indexer_compress_ratio: int
    indexer_budget: int
    # MoE
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    # PLE
    ple_layers: tuple[int, ...]
    ngram_size: int
    heads_per_ngram: int
    ple_conv_kernel_size: int
    split_ngram_parts: int
    eos_token_id: int
    image_token_id: int | None
    mtp_num_hidden_layers: int | None = None  # text_config's; mtp_layer_count() checks it against the checkpoint

    def shape_dict(self) -> dict[str, int]:
        return {
            "layers": self.num_hidden_layers,
            "experts": self.num_experts,
            "hidden": self.hidden_size,
            "intermediate": self.moe_intermediate_size,
        }


@dataclasses.dataclass(frozen=True)
class TensorSpec:
    """One output tensor in the portable qwen4exp GGUF."""

    name: str
    ggml_type: GGMLQuantizationType
    ne: tuple[int, ...]  # GGUF order: innermost dimension first
    nbytes: int
    kind: str  # "dense", "routed_exps", "ple_embed"
    sources: tuple[str, ...]
    transform: str = "verbatim"
    layer: int | None = None
    matrix: str | None = None  # "gate", "up", "down" for routed_exps


def nbytes_for(ttype: GGMLQuantizationType, ne: tuple[int, ...]) -> int:
    block_elems, block_bytes = gguf.GGML_QUANT_SIZES[ttype]
    if ne[0] % block_elems != 0:
        raise ValueError(f"ne[0]={ne[0]} is not a multiple of {ttype.name} block size {block_elems}")
    return math.prod(ne) // block_elems * block_bytes


def load_config(checkpoint_dir: Path | str) -> Qwen4Config:
    """Parse HF config.json (nested text_config or top-level) into Qwen4Config."""
    path = Path(checkpoint_dir) / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)

    n_layers = int(tc["num_hidden_layers"])
    interval = int(tc.get("full_attention_interval", 4))
    raw_layer_types = tc.get("layer_types")
    if raw_layer_types is None:
        layer_types = tuple(
            "linear_attention" if (i + 1) % interval != 0 else "full_attention" for i in range(n_layers)
        )
    else:
        layer_types = tuple(str(x) for x in raw_layer_types[:n_layers])
        if len(layer_types) != n_layers:
            raise ValueError(f"config.json: layer_types length {len(layer_types)} < num_hidden_layers {n_layers}")

    hidden = int(tc["hidden_size"])
    n_heads = int(tc["num_attention_heads"])
    head_dim = int(tc.get("head_dim", hidden // n_heads))
    rope_params = tc.get("rope_parameters") or {}
    rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 10_000_000.0)))
    partial_rotary = float(rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    raw_mrope = rope_params.get("mrope_section")
    if raw_mrope is not None:
        mrope = [int(x) for x in raw_mrope]
        while len(mrope) < 4:
            mrope.append(0)
        mrope_section = tuple(mrope[:4])
    else:
        mrope_section = _DEFAULT_MROPE_SECTION

    ple_ids = tc.get("ple_layer_ids") or []
    ple_layers = tuple(int(i) - 1 for i in ple_ids)
    for lid in ple_layers:
        if not (0 <= lid < n_layers):
            raise ValueError(f"config.json: 0-based PLE layer {lid} out of range 0..{n_layers - 1}")

    eos = tc.get("eos_token_id", cfg.get("eos_token_id"))
    if isinstance(eos, list):
        eos_id = int(eos[-1])
    elif eos is not None:
        eos_id = int(eos)
    elif ple_layers:
        raise ValueError("config.json: eos_token_id is required when PLE is enabled")
    else:
        eos_id = 0

    img = tc.get("image_token_id", cfg.get("image_token_id"))
    image_token_id = None if img is None else int(img)

    return Qwen4Config(
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        layer_types=layer_types,
        full_attention_interval=interval,
        hc_count=int(tc["hc_count"]),
        hc_lowrank=int(tc["hc_lowrank"]),
        rms_norm_eps=float(tc["rms_norm_eps"]),
        vocab_size=int(tc["vocab_size"]),
        tie_word_embeddings=bool(tc.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False))),
        max_position_embeddings=int(tc.get("max_position_embeddings", 262_144)),
        linear_num_key_heads=int(tc["linear_num_key_heads"]),
        linear_num_value_heads=int(tc["linear_num_value_heads"]),
        linear_key_head_dim=int(tc["linear_key_head_dim"]),
        linear_value_head_dim=int(tc["linear_value_head_dim"]),
        linear_conv_kernel_dim=int(tc["linear_conv_kernel_dim"]),
        num_attention_heads=n_heads,
        num_key_value_heads=int(tc["num_key_value_heads"]),
        head_dim=head_dim,
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rotary,
        mrope_section=mrope_section,
        indexer_n_heads=int(tc["indexer_n_heads"]),
        indexer_head_dim=int(tc["indexer_head_dim"]),
        indexer_compress_ratio=int(tc["indexer_compress_ratio"]),
        indexer_budget=int(tc["indexer_budget"]),
        num_experts=int(tc["num_experts"]),
        num_experts_per_tok=int(tc["num_experts_per_tok"]),
        moe_intermediate_size=int(tc["moe_intermediate_size"]),
        shared_expert_intermediate_size=int(tc["shared_expert_intermediate_size"]),
        ple_layers=ple_layers,
        ngram_size=int(tc.get("ngram_size", 3)),
        heads_per_ngram=int(tc.get("heads_per_ngram", 8)),
        ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
        split_ngram_parts=int(tc.get("split_ngram_parts", 0)),
        eos_token_id=eos_id,
        image_token_id=image_token_id,
        mtp_num_hidden_layers=None if tc.get("mtp_num_hidden_layers") is None else int(tc["mtp_num_hidden_layers"]),
    )


def mtp_layer_count(checkpoint: Checkpoint, cfg: Qwen4Config) -> int:
    """The number of MTP (Drafter) layers the output carries: 0 when the checkpoint has no mtp.* tensor (whatever the
    config says), else the config's mtp_num_hidden_layers, else the number of distinct mtp.layers.<i>; only 1 is
    supported."""
    names = [n for n in checkpoint.tensors if n.startswith("mtp.")]
    if not names:
        return 0
    n = cfg.mtp_num_hidden_layers
    if n is None:
        n = len({name.split(".")[2] for name in names if name.startswith("mtp.layers.")})
    if n != 1:
        raise ValueError(f"MTP layer count {n} is not supported (expected 1)")
    return n


def _read_exact_int64(checkpoint: Checkpoint, name: str) -> list[int]:
    """Read an int64 PLE constant directly from checkpoint bytes without float rounding."""
    if name not in checkpoint.tensors:
        raise ValueError(f"missing PLE constant {name!r} in checkpoint")
    info = checkpoint.tensors[name]
    if info.dtype != "I64":
        raise ValueError(f"{name}: dtype {info.dtype}, expected I64")
    vals = [int(x) for x in checkpoint.read(name).view("<i8").tolist()]
    if any(v < 0 for v in vals):
        raise ValueError(f"{name}: negative int64 value in PLE constant")
    return vals


def _ple_shard_names(checkpoint: Checkpoint, cfg: Qwen4Config) -> tuple[list[str], int, int]:
    """Return (ordered shard tensor names, ple_head_dim, total_rows) for the PLE table."""
    if len(cfg.ple_layers) != 1:
        raise ValueError(f"expected exactly 1 PLE layer, got {list(cfg.ple_layers)}")
    ple_layer = cfg.ple_layers[0]
    stem = f"{PREFIX}layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_"
    shards = [f"{stem}{i}.weight" for i in range(cfg.split_ngram_parts)]
    if not shards:
        raise ValueError("PLE is enabled but split_ngram_parts == 0")
    head_dim: int | None = None
    total_rows = 0
    for name in shards:
        if name not in checkpoint.tensors:
            raise ValueError(f"missing PLE shard tensor {name!r}")
        shape = checkpoint.tensors[name].shape
        if len(shape) != 2:
            raise ValueError(f"{name}: expected 2-D shape, got {list(shape)}")
        if head_dim is None:
            head_dim = int(shape[1])
        elif int(shape[1]) != head_dim:
            raise ValueError(f"{name}: row dim {shape[1]} != {head_dim}")
        total_rows += int(shape[0])
    assert head_dim is not None
    return shards, head_dim, total_rows


def metadata_kvs(checkpoint_dir: Path | str, checkpoint: Checkpoint, cfg: Qwen4Config) -> list[tuple]:
    """Build shard-0 GGUF metadata KVs for qwen4exp (general.*, qwen4exp.*, qwen4exp.ple.*, tokenizer.*)."""
    ckpt_dir = Path(checkpoint_dir)
    rope_dim = int(round(cfg.head_dim * cfg.partial_rotary_factor))
    n_mtp = mtp_layer_count(checkpoint, cfg)
    # The MTP layers follow the trunk's: QSA, so not recurrent and with the indexer's compress ratio.
    layer_types = cfg.layer_types + ("full_attention",) * n_mtp
    kvs: list[tuple] = [
        ("general.architecture", VT.STRING, ARCH),
        ("general.type", VT.STRING, "model"),
        ("general.name", VT.STRING, MODEL_NAME),
        ("qwen4exp.context_length", VT.UINT32, cfg.max_position_embeddings),
        ("qwen4exp.embedding_length", VT.UINT32, cfg.hidden_size),
        ("qwen4exp.block_count", VT.UINT32, cfg.num_hidden_layers + n_mtp),
        *([("qwen4exp.nextn_predict_layers", VT.UINT32, n_mtp)] if n_mtp else []),
        ("qwen4exp.vocab_size", VT.UINT32, cfg.vocab_size),
        ("qwen4exp.full_attention_interval", VT.UINT32, cfg.full_attention_interval),
        (
            "qwen4exp.attention.recurrent_layers",
            VT.ARRAY,
            [lt == "linear_attention" for lt in layer_types],
            VT.BOOL,
        ),
        ("qwen4exp.hyper_connection.count", VT.UINT32, cfg.hc_count),
        ("qwen4exp.hyper_connection.low_rank", VT.UINT32, cfg.hc_lowrank),
        ("qwen4exp.attention.layer_norm_rms_epsilon", VT.FLOAT32, cfg.rms_norm_eps),
        ("qwen4exp.attention.head_count", VT.UINT32, cfg.num_attention_heads),
        ("qwen4exp.attention.head_count_kv", VT.UINT32, cfg.num_key_value_heads),
        ("qwen4exp.attention.key_length", VT.UINT32, cfg.head_dim),
        ("qwen4exp.attention.value_length", VT.UINT32, cfg.head_dim),
        ("qwen4exp.rope.freq_base", VT.FLOAT32, cfg.rope_theta),
        ("qwen4exp.rope.dimension_count", VT.UINT32, rope_dim),
        ("qwen4exp.rope.dimension_sections", VT.ARRAY, list(cfg.mrope_section), VT.INT32),
        ("qwen4exp.attention.indexer.head_count", VT.UINT32, cfg.indexer_n_heads),
        ("qwen4exp.attention.indexer.key_length", VT.UINT32, cfg.indexer_head_dim),
        ("qwen4exp.attention.indexer.top_k", VT.UINT32, cfg.indexer_budget),
        (
            "qwen4exp.attention.compress_ratios",
            VT.ARRAY,
            [0 if lt == "linear_attention" else cfg.indexer_compress_ratio for lt in layer_types],
            VT.INT32,
        ),
        ("qwen4exp.ssm.group_count", VT.UINT32, cfg.linear_num_key_heads),
        ("qwen4exp.ssm.time_step_rank", VT.UINT32, cfg.linear_num_value_heads),
        ("qwen4exp.ssm.state_size", VT.UINT32, cfg.linear_key_head_dim),
        ("qwen4exp.ssm.inner_size", VT.UINT32, cfg.linear_num_value_heads * cfg.linear_value_head_dim),
        ("qwen4exp.ssm.conv_kernel", VT.UINT32, cfg.linear_conv_kernel_dim),
        ("qwen4exp.expert_count", VT.UINT32, cfg.num_experts),
        ("qwen4exp.expert_used_count", VT.UINT32, cfg.num_experts_per_tok),
        ("qwen4exp.expert_feed_forward_length", VT.UINT32, cfg.moe_intermediate_size),
        ("qwen4exp.expert_shared_feed_forward_length", VT.UINT32, cfg.shared_expert_intermediate_size),
    ]

    if cfg.ple_layers:
        ple_layer = cfg.ple_layers[0]
        _, head_dim, total_rows = _ple_shard_names(checkpoint, cfg)
        ple_base = f"{PREFIX}layers.{ple_layer}.ple.ple_embedding."
        mults = _read_exact_int64(checkpoint, ple_base + "layer_multipliers")
        offsets = _read_exact_int64(checkpoint, ple_base + "ngram_heads_offsets")
        vocabs = _read_exact_int64(checkpoint, ple_base + "ngram_heads_vocab_sizes")
        n_ple_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        if len(mults) != cfg.ngram_size:
            raise ValueError(f"PLE layer_multipliers length {len(mults)} != ngram_size {cfg.ngram_size}")
        if len(offsets) != n_ple_heads or len(vocabs) != n_ple_heads:
            raise ValueError(f"PLE head arrays length ({len(offsets)}, {len(vocabs)}) != {n_ple_heads}")
        for h, (off, vs) in enumerate(zip(offsets, vocabs, strict=True)):
            if vs <= 0 or off + vs > total_rows:
                raise ValueError(f"PLE head {h}: range [{off}, {off + vs}) out of table rows {total_rows}")
        kvs.extend(
            [
                ("qwen4exp.ple.layers", VT.ARRAY, list(cfg.ple_layers), VT.INT32),
                ("qwen4exp.ple.ngram_size", VT.UINT32, cfg.ngram_size),
                ("qwen4exp.ple.heads_per_ngram", VT.UINT32, cfg.heads_per_ngram),
                ("qwen4exp.ple.conv_kernel", VT.UINT32, cfg.ple_conv_kernel_size),
                ("qwen4exp.ple.eos_token_id", VT.UINT32, cfg.eos_token_id),
            ]
        )
        if cfg.image_token_id is not None:
            kvs.append(("qwen4exp.ple.image_token_id", VT.UINT32, cfg.image_token_id))
        kvs.extend(
            [
                ("qwen4exp.embedding_length_per_layer_input", VT.UINT32, head_dim),
                ("qwen4exp.ple.layer_multipliers", VT.ARRAY, mults, VT.UINT64),
                ("qwen4exp.ple.head_offsets", VT.ARRAY, offsets, VT.UINT64),
                ("qwen4exp.ple.head_vocab_sizes", VT.ARRAY, vocabs, VT.UINT64),
            ]
        )

    kvs.extend(qwen4_tokenizer.metadata(ckpt_dir))
    tc_path = ckpt_dir / "tokenizer_config.json"
    if tc_path.is_file():
        chat_tpl = json.loads(tc_path.read_text(encoding="utf-8")).get("chat_template")
        if isinstance(chat_tpl, str) and chat_tpl:
            kvs.append(("tokenizer.chat_template", VT.STRING, chat_tpl))
    return kvs


def _require(checkpoint: Checkpoint, name: str, expected_shape: tuple[int, ...]) -> str:
    if name not in checkpoint.tensors:
        raise ValueError(f"missing required checkpoint tensor {name!r}")
    got = checkpoint.tensors[name].shape
    if got != expected_shape:
        raise ValueError(f"{name}: checkpoint shape {list(got)}, expected {list(expected_shape)}")
    return name


def _dense(
    name: str,
    ttype: GGMLQuantizationType,
    ne: tuple[int, ...],
    sources: tuple[str, ...],
    transform: str = "verbatim",
    layer: int | None = None,
) -> TensorSpec:
    return TensorSpec(
        name=name,
        ggml_type=ttype,
        ne=ne,
        nbytes=nbytes_for(ttype, ne),
        kind="dense",
        sources=sources,
        transform=transform,
        layer=layer,
    )


def _layer_specs(
    checkpoint: Checkpoint,
    cfg: Qwen4Config,
    lp: str,
    layer: int,
    qsa: bool,
    ple: bool,
    exp_type: GGMLQuantizationType,
) -> list[TensorSpec]:
    """The specs of output layer `layer` (blk.<layer>.*) from the checkpoint layer whose tensors start with `lp`: a
    trunk layer, or an MTP layer (QSA without PLE)."""
    h = cfg.hidden_size
    hc = cfg.hc_count
    hc_dim = hc * h
    hc_lr = cfg.hc_lowrank
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * key_dim + value_dim
    k_conv = cfg.linear_conv_kernel_dim
    n_exp = cfg.num_experts
    inter = cfg.moe_intermediate_size
    sh_inter = cfg.shared_expert_intermediate_size
    gp = f"blk.{layer}."
    specs: list[TensorSpec] = []
    gp = f"blk.{layer}."
    for part, hf_part in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
        hp = f"{lp}{hf_part}."
        specs.append(
            _dense(
                f"{gp}hc_{part}_norm.weight",
                QT.F32,
                (hc_dim,),
                (_require(checkpoint, hp + "hc_norm.weight", (hc_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}hc_{part}_down_inject.weight",
                QT.BF16,
                (hc_dim, hc_lr + hc),
                (
                    _require(checkpoint, hp + "input_mix_weight_down.weight", (hc_lr, hc_dim)),
                    _require(checkpoint, hp + "block_inject_weight.weight", (hc, hc_dim)),
                ),
                "concat_dim0",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}hc_{part}_up.weight",
                QT.BF16,
                (hc_lr, hc_dim),
                (_require(checkpoint, hp + "input_mix_weight_up.weight", (hc_dim, hc_lr)),),
                "verbatim",
                layer,
            )
        )

    if not qsa:
        la = f"{lp}linear_attn."
        specs.append(
            _dense(
                f"{gp}attn_qkv_gate.weight",
                QT.BF16,
                (h, conv_dim + value_dim),
                (
                    _require(checkpoint, la + "in_proj_qkv.weight", (conv_dim, h)),
                    _require(checkpoint, la + "in_proj_z.weight", (value_dim, h)),
                ),
                "gdn_qkv_gate",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ssm_conv1d.weight",
                QT.F32,
                (k_conv, conv_dim),
                (_require(checkpoint, la + "conv1d.weight", (conv_dim, 1, k_conv)),),
                "gdn_conv1d",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ssm_dt.bias",
                QT.F32,
                (cfg.linear_num_value_heads,),
                (_require(checkpoint, la + "dt_bias", (cfg.linear_num_value_heads,)),),
                "gdn_vec",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ssm_a",
                QT.F32,
                (cfg.linear_num_value_heads,),
                (_require(checkpoint, la + "A_log", (cfg.linear_num_value_heads,)),),
                "gdn_ssm_a",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ssm_beta_alpha.weight",
                QT.BF16,
                (h, 2 * cfg.linear_num_value_heads),
                (
                    _require(checkpoint, la + "in_proj_b.weight", (cfg.linear_num_value_heads, h)),
                    _require(checkpoint, la + "in_proj_a.weight", (cfg.linear_num_value_heads, h)),
                ),
                "gdn_beta_alpha",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ssm_norm.weight",
                QT.F32,
                (cfg.linear_value_head_dim,),
                (_require(checkpoint, la + "norm.weight", (cfg.linear_value_head_dim,)),),
                "verbatim",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ssm_out.weight",
                QT.BF16,
                (value_dim, h),
                (_require(checkpoint, la + "out_proj.weight", (h, value_dim)),),
                "gdn_out",
                layer,
            )
        )
    else:
        sa = f"{lp}self_attn."
        q_out = 2 * cfg.num_attention_heads * cfg.head_dim
        kv_out = cfg.num_key_value_heads * cfg.head_dim
        o_in = cfg.num_attention_heads * cfg.head_dim
        idx_q = cfg.indexer_n_heads * cfg.indexer_head_dim
        idx_k = cfg.indexer_head_dim
        specs.append(
            _dense(
                f"{gp}attn_q.weight",
                QT.BF16,
                (h, q_out),
                (_require(checkpoint, sa + "q_proj.weight", (q_out, h)),),
                "verbatim",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}attn_k.weight",
                QT.BF16,
                (h, kv_out),
                (_require(checkpoint, sa + "k_proj.weight", (kv_out, h)),),
                "verbatim",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}attn_v.weight",
                QT.BF16,
                (h, kv_out),
                (_require(checkpoint, sa + "v_proj.weight", (kv_out, h)),),
                "verbatim",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}attn_output.weight",
                QT.BF16,
                (o_in, h),
                (_require(checkpoint, sa + "o_proj.weight", (h, o_in)),),
                "verbatim",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}attn_q_norm.weight",
                QT.F32,
                (cfg.head_dim,),
                (_require(checkpoint, sa + "q_norm.weight", (cfg.head_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}attn_k_norm.weight",
                QT.F32,
                (cfg.head_dim,),
                (_require(checkpoint, sa + "k_norm.weight", (cfg.head_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        qk_src = _require(checkpoint, sa + "indexer.index_qk_proj.weight", (idx_q + idx_k, h))
        specs.append(_dense(f"{gp}indexer.q_proj.weight", QT.BF16, (h, idx_q), (qk_src,), "indexer_q", layer))
        specs.append(_dense(f"{gp}indexer.k_proj.weight", QT.BF16, (h, idx_k), (qk_src,), "indexer_k", layer))
        specs.append(
            _dense(
                f"{gp}indexer.q_norm.weight",
                QT.F32,
                (idx_k,),
                (_require(checkpoint, sa + "indexer.q_layernorm.weight", (idx_k,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}indexer.k_norm.weight",
                QT.F32,
                (idx_k,),
                (_require(checkpoint, sa + "indexer.k_layernorm.weight", (idx_k,)),),
                "norm_plus_one",
                layer,
            )
        )

    if ple:
        ple = f"{lp}ple."
        pk = cfg.ple_conv_kernel_size
        specs.append(
            _dense(
                f"{gp}ple_key.weight",
                QT.BF16,
                (h, hc_dim),
                (_require(checkpoint, ple + "key_proj.weight", (hc_dim, h)),),
                "verbatim",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ple_value.weight",
                QT.BF16,
                (h, h),
                (_require(checkpoint, ple + "value_proj.weight", (h, h)),),
                "verbatim",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ple_norm_key.weight",
                QT.F32,
                (hc_dim,),
                (_require(checkpoint, ple + "norm_key.weight", (hc_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ple_norm_query.weight",
                QT.F32,
                (hc_dim,),
                (_require(checkpoint, ple + "norm_query.weight", (hc_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ple_norm_conv.weight",
                QT.F32,
                (hc_dim,),
                (_require(checkpoint, ple + "norm_conv.weight", (hc_dim,)),),
                "norm_plus_one",
                layer,
            )
        )
        specs.append(
            _dense(
                f"{gp}ple_conv1d.weight",
                QT.F32,
                (pk, hc_dim),
                (_require(checkpoint, ple + "conv1d.weight", (hc_dim, 1, pk)),),
                "squeeze",
                layer,
            )
        )

    mp = f"{lp}mlp."
    specs.append(
        _dense(
            f"{gp}ffn_gate_inp.weight",
            QT.BF16,
            (h, n_exp),
            (_require(checkpoint, mp + "gate.weight", (n_exp, h)),),
            "verbatim",
            layer,
        )
    )
    specs.append(
        _dense(
            f"{gp}ffn_gate_inp_shexp.weight",
            QT.F32,
            (h,),
            (_require(checkpoint, mp + "shared_expert_gate.weight", (1, h)),),
            "squeeze",
            layer,
        )
    )
    specs.append(
        _dense(
            f"{gp}ffn_gate_shexp.weight",
            QT.BF16,
            (h, sh_inter),
            (_require(checkpoint, mp + "shared_expert.gate_proj.weight", (sh_inter, h)),),
            "verbatim",
            layer,
        )
    )
    specs.append(
        _dense(
            f"{gp}ffn_up_shexp.weight",
            QT.BF16,
            (h, sh_inter),
            (_require(checkpoint, mp + "shared_expert.up_proj.weight", (sh_inter, h)),),
            "verbatim",
            layer,
        )
    )
    specs.append(
        _dense(
            f"{gp}ffn_down_shexp.weight",
            QT.BF16,
            (sh_inter, h),
            (_require(checkpoint, mp + "shared_expert.down_proj.weight", (h, sh_inter)),),
            "verbatim",
            layer,
        )
    )

    gu_src = _require(checkpoint, mp + "experts.gate_up_proj", (n_exp, 2 * inter, h))
    dn_src = _require(checkpoint, mp + "experts.down_proj", (n_exp, h, inter))
    for m_name, src, ne, mat in (
        ("ffn_gate_exps.weight", gu_src, (h, inter, n_exp), "gate"),
        ("ffn_up_exps.weight", gu_src, (h, inter, n_exp), "up"),
        ("ffn_down_exps.weight", dn_src, (inter, h, n_exp), "down"),
    ):
        specs.append(
            TensorSpec(
                name=f"{gp}{m_name}",
                ggml_type=exp_type,
                ne=ne,
                nbytes=nbytes_for(exp_type, ne),
                kind="routed_exps",
                sources=(src,),
                layer=layer,
                matrix=mat,
            )
        )
    return specs


def _nextn_specs(checkpoint: Checkpoint, cfg: Qwen4Config, layer: int) -> list[TensorSpec]:
    """The MTP layer's own tensors, blk.<layer>.nextn.*, as llama.cpp's qwen4exp converter writes them."""
    h = cfg.hidden_size
    hc_dim = cfg.hc_count * h
    hc_lr = cfg.hc_lowrank
    gp = f"blk.{layer}.nextn."
    hm = "mtp.hyper_connection_mixer."
    return [
        # [fc_embedding | fc_hidden]: input columns 0..h-1 take the embedding, h..2h-1 the hidden state.
        _dense(
            f"{gp}eh_proj.weight",
            QT.BF16,
            (2 * h, h),
            (
                _require(checkpoint, "mtp.fc_embedding.weight", (h, h)),
                _require(checkpoint, "mtp.fc_hidden.weight", (h, h)),
            ),
            "concat_dim1",
            layer,
        ),
        _dense(
            f"{gp}enorm.weight",
            QT.F32,
            (h,),
            (_require(checkpoint, "mtp.pre_fc_norm_embedding.weight", (h,)),),
            "norm_plus_one",
            layer,
        ),
        _dense(
            f"{gp}hnorm.weight",
            QT.F32,
            (hc_dim,),
            (_require(checkpoint, "mtp.pre_fc_norm_hidden.weight", (hc_dim,)),),
            "norm_plus_one",
            layer,
        ),
        _dense(
            f"{gp}hc_head_norm.weight",
            QT.F32,
            (hc_dim,),
            (_require(checkpoint, hm + "hc_norm.weight", (hc_dim,)),),
            "norm_plus_one",
            layer,
        ),
        _dense(
            f"{gp}hc_head_down.weight",
            QT.BF16,
            (hc_dim, hc_lr),
            (_require(checkpoint, hm + "input_mix_weight_down.weight", (hc_lr, hc_dim)),),
            "verbatim",
            layer,
        ),
        _dense(
            f"{gp}hc_head_up.weight",
            QT.BF16,
            (hc_lr, hc_dim),
            (_require(checkpoint, hm + "input_mix_weight_up.weight", (hc_dim, hc_lr)),),
            "verbatim",
            layer,
        ),
    ]


def tensor_specs(checkpoint: Checkpoint, cfg: Qwen4Config, quant_mode: str = "mxfp4") -> list[TensorSpec]:
    """Build deterministic TensorSpecs for all qwen4exp tensors: the trunk, then the MTP layer (blk.<layers>.*) when the
    checkpoint has one, then the PLE table; model.visual.* is left out."""
    if quant_mode not in QUANT_MODES:
        raise ValueError(f"unknown quant mode {quant_mode!r}, expected one of {', '.join(QUANT_MODES)}")

    exp_type = QT.MXFP4 if quant_mode == "mxfp4" else QT.Q8_0 if quant_mode == "q8_0" else QT.BF16
    ple_type = QT.BF16 if quant_mode == "bf16" else QT.Q8_0

    h = cfg.hidden_size
    v = cfg.vocab_size
    hc_dim = cfg.hc_count * h
    hc_lr = cfg.hc_lowrank

    specs: list[TensorSpec] = []
    specs.append(
        _dense("token_embd.weight", QT.BF16, (h, v), (_require(checkpoint, f"{PREFIX}embed_tokens.weight", (v, h)),))
    )
    if not cfg.tie_word_embeddings and "lm_head.weight" in checkpoint.tensors:
        specs.append(_dense("output.weight", QT.BF16, (h, v), (_require(checkpoint, "lm_head.weight", (v, h)),)))

    hm = f"{PREFIX}hyper_connection_mixer."
    specs.append(
        _dense(
            "output_hc_norm.weight",
            QT.F32,
            (hc_dim,),
            (_require(checkpoint, hm + "hc_norm.weight", (hc_dim,)),),
            "norm_plus_one",
        )
    )
    specs.append(
        _dense(
            "output_hc_down.weight",
            QT.BF16,
            (hc_dim, hc_lr),
            (_require(checkpoint, hm + "input_mix_weight_down.weight", (hc_lr, hc_dim)),),
        )
    )
    specs.append(
        _dense(
            "output_hc_up.weight",
            QT.BF16,
            (hc_lr, hc_dim),
            (_require(checkpoint, hm + "input_mix_weight_up.weight", (hc_dim, hc_lr)),),
        )
    )

    for layer in range(cfg.num_hidden_layers):
        specs.extend(
            _layer_specs(
                checkpoint,
                cfg,
                f"{PREFIX}layers.{layer}.",
                layer,
                cfg.layer_types[layer] != "linear_attention",
                layer in cfg.ple_layers,
                exp_type,
            )
        )
    if mtp_layer_count(checkpoint, cfg):
        n_layers = cfg.num_hidden_layers
        specs.extend(_layer_specs(checkpoint, cfg, "mtp.layers.0.", n_layers, True, False, exp_type))
        specs.extend(_nextn_specs(checkpoint, cfg, n_layers))
        used = {src for spec in specs for src in spec.sources}
        unmapped = sorted(n for n in checkpoint.tensors if n.startswith("mtp.") and n not in used)
        if unmapped:
            raise ValueError(f"unmapped MTP checkpoint tensors: {', '.join(unmapped)}")

    if cfg.ple_layers:
        shards, head_dim, total_rows = _ple_shard_names(checkpoint, cfg)
        ple_ne = (head_dim, total_rows)
        specs.append(
            TensorSpec(
                name="per_layer_token_embd.weight",
                ggml_type=ple_type,
                ne=ple_ne,
                nbytes=nbytes_for(ple_type, ple_ne),
                kind="ple_embed",
                sources=tuple(shards),
            )
        )

    return specs
