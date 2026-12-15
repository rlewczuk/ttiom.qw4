# SPDX-License-Identifier: Apache-2.0
"""Tests for portable qwen4exp GGUF verifier (single-file, sharded, and failure diagnostics)."""

import math
import re
import shutil

import gguf
import numpy as np
import pytest

from ttiom.convert import build, cli, testing, verify
from ttiom.convert import gguf as tg
from ttiom.convert.verify import VerifyError

QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType


@pytest.fixture(scope="module")
def built_models(mini_checkpoint, tmp_path_factory):
    """Build one single-file model per quant mode and one sharded model once for the module."""
    root = tmp_path_factory.mktemp("verify_models")
    out: dict[str, object] = {}
    with testing.pinned(mini_checkpoint):
        for q in ("mxfp4", "q8_0", "bf16"):
            p = root / f"qwen4-{q}.gguf"
            build.build(mini_checkpoint, p, quant_mode=q, jobs=1)
            out[q] = p
        sharded_stem = root / "sharded" / "qwen4.gguf"
        out["sharded"] = build.build(
            mini_checkpoint, sharded_stem, quant_mode="mxfp4", split_max_size=256 * 1024, jobs=1
        )
    return out


@pytest.mark.parametrize("mode", ["mxfp4", "q8_0", "bf16"])
def test_verify_passes_on_valid_single_file(built_models, mode):
    path = built_models[mode]
    summary = verify.verify(path)
    assert summary.shard_count == 1
    assert summary.tensor_count > 0
    assert summary.total_bytes == path.stat().st_size
    assert cli.main(["verify", str(path)]) == 0


def test_verify_passes_on_valid_sharded_from_any_shard(built_models):
    shards = built_models["sharded"]
    assert len(shards) > 1
    s0 = verify.verify(shards[0])
    s_last = verify.verify(shards[-1])
    assert s0 == s_last
    assert s0.shard_count == len(shards)
    assert cli.main(["verify", str(shards[-1])]) == 0


def test_verify_fails_on_missing_shard(built_models, tmp_path):
    shards = built_models["sharded"]
    dst = tmp_path / "sharded"
    dst.mkdir()
    for s in shards[:-1]:
        shutil.copy2(s, dst / s.name)
    with pytest.raises(VerifyError, match="missing shard"):
        verify.verify(dst / shards[0].name)
    assert cli.main(["verify", str(dst / shards[0].name)]) == 1


def test_verify_fails_on_missing_metadata_or_forbidden_key(tmp_path):
    # Missing required qwen4exp key
    p = tmp_path / "missing_meta.gguf"
    tg.write_portable_header(p, [("general.architecture", VT.STRING, "qwen4exp")], [])
    with pytest.raises(VerifyError, match="missing required metadata key"):
        verify.verify(p)

    # Forbidden ttiom-* key
    p2 = tmp_path / "forbidden.gguf"
    tg.write_portable_header(
        p2,
        [("general.architecture", VT.STRING, "qwen4exp"), ("ttiom-pack.version", VT.UINT32, 1)],
        [],
    )
    with pytest.raises(VerifyError, match="forbidden key"):
        verify.verify(p2)


def _header(src) -> tuple[list[tuple], list[tuple]]:
    """The KVs and (name, type, ne, nbytes) tensors of `src`, for write_portable_header."""
    r = gguf.GGUFReader(src)
    kvs = []
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == "general.alignment":
            continue
        if f.types[0] == VT.ARRAY:
            sub = f.types[1] if len(f.types) > 1 else VT(int(f.parts[3][0]))
            kvs.append((k, VT.ARRAY, f.contents(), sub))
        else:
            kvs.append((k, f.types[0], f.contents()))
    tensors = [(t.name, t.tensor_type, [int(x) for x in t.shape], int(t.n_bytes)) for t in r.tensors]
    return kvs, tensors


def test_verify_fails_on_bad_tensor_type_or_shape(built_models, tmp_path):
    kvs, tensors = _header(built_models["mxfp4"])
    # Corrupt token_embd.weight type to F32 with matching nbytes
    bad_tensors = [
        (name, QT.F32, ne, ne[0] * ne[1] * 4) if name == "token_embd.weight" else (name, tt, ne, nb)
        for name, tt, ne, nb in tensors
    ]
    bad = tmp_path / "bad_type.gguf"
    tg.write_portable_header(bad, kvs, bad_tensors)
    with pytest.raises(VerifyError, match="token_embd.weight.*type"):
        verify.verify(bad, check_values=False)


MTP = f"blk.{testing.DEFAULT_SHAPE.layers}."  # the mini's MTP layer


@pytest.mark.parametrize("mode", ["mxfp4", "q8_0", "bf16"])
def test_verify_checks_the_mtp_layer(built_models, mode):
    r = gguf.GGUFReader(built_models[mode])
    assert int(r.get_field("qwen4exp.nextn_predict_layers").contents()) == 1
    assert sum(t.name.startswith(MTP) for t in r.tensors) == 30
    verify.verify(built_models[mode], check_values=False)


def _drop(tensors, name):
    return [t for t in tensors if t[0] != name]


def _retype(tensors, name, ttype, nbytes_per):
    return [(n, ttype, ne, math.prod(ne) * nbytes_per) if n == name else (n, tt, ne, nb) for n, tt, ne, nb in tensors]


def _reshape(tensors, name):
    return [(n, tt, [ne[0], ne[1] // 2], nb // 2) if n == name else (n, tt, ne, nb) for n, tt, ne, nb in tensors]


@pytest.mark.parametrize(
    ("change", "name", "match"),
    [
        (_drop, f"{MTP}nextn.eh_proj.weight", "missing required tensor"),
        (_drop, f"{MTP}ffn_down_exps.weight", "missing required tensor"),
        (_reshape, f"{MTP}attn_q.weight", "ne"),
        (_reshape, f"{MTP}nextn.hc_head_up.weight", "ne"),
        (lambda t, n: _retype(t, n, QT.BF16, 2), f"{MTP}nextn.enorm.weight", "type BF16"),
        (lambda t, n: _retype(t, n, QT.F32, 4), f"{MTP}nextn.eh_proj.weight", "type F32"),
    ],
    ids=["no-eh_proj", "no-experts", "attn_q-ne", "hc_head_up-ne", "enorm-type", "eh_proj-type"],
)
def test_verify_fails_on_a_bad_mtp_tensor_naming_it(built_models, tmp_path, change, name, match):
    kvs, tensors = _header(built_models["q8_0"])
    bad = tmp_path / "bad_mtp.gguf"
    tg.write_portable_header(bad, kvs, change(tensors, name))
    with pytest.raises(VerifyError, match=f"(?=.*{re.escape(name)})(?=.*{match})"):
        verify.verify(bad, check_values=False)


def test_verify_fails_on_non_finite_and_non_canonical_values(built_models, tmp_path):
    # Inject NaN into BF16 token_embd.weight
    p_bf = tmp_path / "nan_bf16.gguf"
    shutil.copy2(built_models["mxfp4"], p_bf)
    r = gguf.GGUFReader(p_bf)
    t_emb = next(t for t in r.tensors if t.name == "token_embd.weight")
    with open(p_bf, "r+b") as f:
        f.seek(int(t_emb.data_offset))
        f.write(np.array([0x7FC0], dtype="<u2").tobytes())
    with pytest.raises(VerifyError, match="non-finite BF16"):
        verify.verify(p_bf)

    # Inject -0 nibble (0x8) into MXFP4 blk.0.ffn_gate_exps.weight
    p_mx = tmp_path / "neg0_mxfp4.gguf"
    shutil.copy2(built_models["mxfp4"], p_mx)
    r = gguf.GGUFReader(p_mx)
    t_exp = next(t for t in r.tensors if t.name == "blk.0.ffn_gate_exps.weight")
    with open(p_mx, "r+b") as f:
        f.seek(int(t_exp.data_offset) + 1)  # first packed nibble byte after E8M0 scale
        f.write(bytes([0x08]))
    with pytest.raises(VerifyError, match="non-canonical -0 nibble"):
        verify.verify(p_mx)

    # Inject NaN fp16 scale into Q8_0 per_layer_token_embd.weight
    p_q8 = tmp_path / "nan_q8.gguf"
    shutil.copy2(built_models["mxfp4"], p_q8)
    r = gguf.GGUFReader(p_q8)
    t_ple = next(t for t in r.tensors if t.name == "per_layer_token_embd.weight")
    with open(p_q8, "r+b") as f:
        f.seek(int(t_ple.data_offset))
        f.write(np.array([0x7E00], dtype="<u2").tobytes())  # fp16 NaN
    with pytest.raises(VerifyError, match="non-finite Q8_0 scale"):
        verify.verify(p_q8)
