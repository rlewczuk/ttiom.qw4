# SPDX-License-Identifier: Apache-2.0
"""Tests for Qwen4 portable GGUF metadata and tensor planning rules."""

import hashlib
import json

import gguf
import pytest
import torch
from safetensors.torch import load_file, save_file

from ttiom.convert import rules, testing
from ttiom.convert.sources import Checkpoint

QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType


def _kv_map(kvs: list[tuple]) -> dict[str, tuple]:
    return {k: (vt, val, *sub) for k, vt, val, *sub in kvs}


def test_metadata_kvs_emits_required_qwen4exp_ple_and_tokenizer_keys(mini_checkpoint):
    ckpt = Checkpoint(mini_checkpoint, metadata=rules.CHECKPOINT_METADATA)
    cfg = rules.load_config(mini_checkpoint)
    with testing.pinned(mini_checkpoint):
        kvs = rules.metadata_kvs(mini_checkpoint, ckpt, cfg)
    kv = _kv_map(kvs)

    assert kv["general.architecture"][:2] == (VT.STRING, "qwen4exp")
    assert kv["general.type"][:2] == (VT.STRING, "model")
    assert kv["general.name"][:2] == (VT.STRING, "Qwen4-35B-A3B")

    s = testing.DEFAULT_SHAPE
    assert kv["qwen4exp.embedding_length"][:2] == (VT.UINT32, s.hidden)
    assert kv["qwen4exp.block_count"][:2] == (VT.UINT32, s.layers + 1)  # + the MTP layer
    assert kv["qwen4exp.nextn_predict_layers"][:2] == (VT.UINT32, 1)
    assert kv["qwen4exp.hyper_connection.count"][:2] == (VT.UINT32, s.hc_count)
    assert kv["qwen4exp.hyper_connection.low_rank"][:2] == (VT.UINT32, s.hc_lowrank)
    assert kv["qwen4exp.attention.recurrent_layers"] == (VT.ARRAY, [True, True, True, False, False], VT.BOOL)
    assert kv["qwen4exp.attention.compress_ratios"] == (VT.ARRAY, [0, 0, 0, 4, 4], VT.INT32)
    assert kv["qwen4exp.attention.head_count"][:2] == (VT.UINT32, s.heads)
    assert kv["qwen4exp.attention.head_count_kv"][:2] == (VT.UINT32, s.kv_heads)
    assert kv["qwen4exp.attention.key_length"][:2] == (VT.UINT32, s.head_dim)
    assert kv["qwen4exp.attention.value_length"][:2] == (VT.UINT32, s.head_dim)
    assert kv["qwen4exp.rope.dimension_count"][:2] == (VT.UINT32, s.head_dim // 4)
    assert kv["qwen4exp.rope.dimension_sections"] == (VT.ARRAY, [11, 11, 10, 0], VT.INT32)
    assert kv["qwen4exp.ssm.group_count"][:2] == (VT.UINT32, s.key_heads)
    assert kv["qwen4exp.ssm.time_step_rank"][:2] == (VT.UINT32, s.value_heads)
    assert kv["qwen4exp.ssm.state_size"][:2] == (VT.UINT32, s.linear_head_dim)
    assert kv["qwen4exp.ssm.inner_size"][:2] == (VT.UINT32, s.value_heads * s.linear_head_dim)
    assert kv["qwen4exp.ssm.conv_kernel"][:2] == (VT.UINT32, 4)
    assert kv["qwen4exp.expert_count"][:2] == (VT.UINT32, s.experts)
    assert kv["qwen4exp.expert_used_count"][:2] == (VT.UINT32, 2)
    assert kv["qwen4exp.expert_feed_forward_length"][:2] == (VT.UINT32, s.intermediate)
    assert kv["qwen4exp.expert_shared_feed_forward_length"][:2] == (VT.UINT32, s.intermediate)

    # PLE keys (1-based HF ple_layer_ids [2] -> 0-based [1])
    assert kv["qwen4exp.ple.layers"] == (VT.ARRAY, [1], VT.INT32)
    assert kv["qwen4exp.ple.ngram_size"][:2] == (VT.UINT32, 3)
    assert kv["qwen4exp.ple.heads_per_ngram"][:2] == (VT.UINT32, 8)
    assert kv["qwen4exp.ple.conv_kernel"][:2] == (VT.UINT32, 4)
    assert kv["qwen4exp.embedding_length_per_layer_input"][:2] == (VT.UINT32, s.engram_dim)
    assert kv["qwen4exp.ple.layer_multipliers"] == (VT.ARRAY, [3, 5, 7], VT.UINT64)
    assert kv["qwen4exp.ple.head_offsets"] == (VT.ARRAY, [i * s.engram_prime for i in range(16)], VT.UINT64)
    assert kv["qwen4exp.ple.head_vocab_sizes"] == (VT.ARRAY, [s.engram_prime] * 16, VT.UINT64)

    # Tokenizer keys
    assert kv["tokenizer.ggml.model"][:2] == (VT.STRING, "gpt2")
    assert kv["tokenizer.ggml.pre"][:2] == (VT.STRING, "qwen4")
    assert kv["tokenizer.ggml.merges"] == (VT.ARRAY, [], VT.STRING)
    assert not any(k.startswith(("ttiom-", "ttiom.")) or "header_pad" in k for k in kv)


def test_ple_hash_constants_preserve_exact_45bit_int64_without_float_rounding(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    testing.write_mini_checkpoint(ckpt_dir)
    shard2 = ckpt_dir / "model-00002-of-00002.safetensors"
    tensors = load_file(shard2)
    big_mults = [35184372088831, 35184372088829, 17592186044417]  # 45-bit odd ints (> float32 exact range)
    key = f"{testing.PREFIX}layers.1.ple.ple_embedding.layer_multipliers"
    tensors[key] = torch.tensor(big_mults, dtype=torch.int64)
    save_file(tensors, shard2)

    ckpt = Checkpoint(ckpt_dir, metadata=rules.CHECKPOINT_METADATA)
    cfg = rules.load_config(ckpt_dir)
    with testing.pinned(ckpt_dir):
        kv = _kv_map(rules.metadata_kvs(ckpt_dir, ckpt, cfg))
    assert kv["qwen4exp.ple.layer_multipliers"] == (VT.ARRAY, big_mults, VT.UINT64)


def test_optional_chat_template_emitted_when_present(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    testing.write_mini_checkpoint(ckpt_dir)
    tc_path = ckpt_dir / "tokenizer_config.json"
    tc = json.loads(tc_path.read_text())
    tc["chat_template"] = "{% for m in messages %}{{ m.content }}{% endfor %}"
    tc_path.write_text(json.dumps(tc))
    # Update pin for modified tokenizer_config.json
    pins_path = ckpt_dir / "pins.json"
    pins = json.loads(pins_path.read_text())
    pins["pins"]["tokenizer_config.json"] = hashlib.sha256(tc_path.read_bytes()).hexdigest()
    pins_path.write_text(json.dumps(pins))

    ckpt = Checkpoint(ckpt_dir, metadata=rules.CHECKPOINT_METADATA)
    cfg = rules.load_config(ckpt_dir)
    with testing.pinned(ckpt_dir):
        kv = _kv_map(rules.metadata_kvs(ckpt_dir, ckpt, cfg))
    assert kv["tokenizer.chat_template"][:2] == (VT.STRING, tc["chat_template"])


@pytest.mark.parametrize(
    ("quant_mode", "exp_type", "ple_type"),
    [
        ("mxfp4", QT.MXFP4, QT.Q8_0),
        ("q8_0", QT.Q8_0, QT.Q8_0),
        ("bf16", QT.BF16, QT.BF16),
    ],
)
def test_tensor_specs_quant_modes_shapes_and_exclusions(mini_checkpoint, quant_mode, exp_type, ple_type):
    ckpt = Checkpoint(mini_checkpoint, metadata=rules.CHECKPOINT_METADATA)
    cfg = rules.load_config(mini_checkpoint)
    specs = rules.tensor_specs(ckpt, cfg, quant_mode)
    by_name = {s.name: s for s in specs}

    # No vision tensors (the MTP layer: test_mtp.py)
    assert not any("visual" in n for n in by_name)

    s = testing.DEFAULT_SHAPE
    wide = s.hc_count * s.hidden
    assert by_name["token_embd.weight"].ggml_type == QT.BF16
    assert by_name["output.weight"].ggml_type == QT.BF16
    assert by_name["output_hc_norm.weight"].ggml_type == QT.F32
    assert by_name["output_hc_norm.weight"].ne == (wide,)

    # Merged shared-input tensors on GDN layer 0
    assert by_name["blk.0.hc_attn_down_inject.weight"].ne == (wide, s.hc_lowrank + s.hc_count)
    assert by_name["blk.0.attn_qkv_gate.weight"].ggml_type == QT.BF16
    assert by_name["blk.0.ssm_beta_alpha.weight"].ne == (s.hidden, 2 * s.value_heads)
    assert by_name["blk.0.ssm_conv1d.weight"].ggml_type == QT.F32
    assert by_name["blk.0.ssm_conv1d.weight"].ne == (4, (2 * s.key_heads + s.value_heads) * s.linear_head_dim)
    assert by_name["blk.0.ssm_a"].ggml_type == QT.F32
    assert by_name["blk.0.ssm_dt.bias"].ggml_type == QT.F32
    assert by_name["blk.0.ssm_norm.weight"].ggml_type == QT.F32

    # QSA layer 3: split Q/K/V and split indexer q/k
    assert by_name["blk.3.attn_q.weight"].ne == (s.hidden, 2 * s.heads * s.head_dim)
    assert by_name["blk.3.attn_k.weight"].ne == (s.hidden, s.kv_heads * s.head_dim)
    assert by_name["blk.3.attn_v.weight"].ne == (s.hidden, s.kv_heads * s.head_dim)
    assert by_name["blk.3.indexer.q_proj.weight"].ne == (s.hidden, s.index_heads * s.index_head_dim)
    assert by_name["blk.3.indexer.k_proj.weight"].ne == (s.hidden, s.index_head_dim)

    # Routed experts & shared expert gate
    assert by_name["blk.0.ffn_gate_inp_shexp.weight"].ggml_type == QT.F32
    assert by_name["blk.0.ffn_gate_inp_shexp.weight"].ne == (s.hidden,)
    for m, ne in (
        ("ffn_gate_exps", (s.hidden, s.intermediate, s.experts)),
        ("ffn_up_exps", (s.hidden, s.intermediate, s.experts)),
        ("ffn_down_exps", (s.intermediate, s.hidden, s.experts)),
    ):
        ts = by_name[f"blk.0.{m}.weight"]
        assert ts.ggml_type == exp_type
        assert ts.ne == ne

    # PLE table & layer 1 PLE weights
    assert by_name["blk.1.ple_conv1d.weight"].ne == (4, wide)
    ple = by_name["per_layer_token_embd.weight"]
    assert ple.ggml_type == ple_type
    assert ple.ne == (s.engram_dim, s.engram_shards * s.engram_rows)


def test_tensor_specs_rejects_unknown_quant_mode(mini_checkpoint):
    ckpt = Checkpoint(mini_checkpoint, metadata=rules.CHECKPOINT_METADATA)
    cfg = rules.load_config(mini_checkpoint)
    with pytest.raises(ValueError, match="quant"):
        rules.tensor_specs(ckpt, cfg, "q4_0")
