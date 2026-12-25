# SPDX-License-Identifier: Apache-2.0
"""Tests for portable qwen4exp GGUF verifier (single-file, sharded, and failure diagnostics)."""

import json
import math
import re
import shutil
import struct

import gguf
import numpy as np
import pytest

from ttiom.convert import build, card_gguf, card_pack, card_profile, cli, testing, verify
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


@pytest.fixture(scope="module")
def built_card_models(mini_checkpoint, tmp_path_factory):
    """Build one single-file and one multi-shard Card File once for the module."""
    root = tmp_path_factory.mktemp("verify_cards")
    stats_dir = root / "stats"
    testing.write_expert_stats(stats_dir, shape=testing.DEFAULT_SHAPE, seed=0)
    return {
        "single": testing.write_mini_card_file(
            root / "mini.card.gguf",
            checkpoint_dir=mini_checkpoint,
            hessians_dir=stats_dir,
            include_drafter=False,
        )[0],
        "sharded": testing.write_mini_card_file(
            root / "sharded" / "mini.card.gguf",
            checkpoint_dir=mini_checkpoint,
            hessians_dir=stats_dir,
            include_drafter=False,
            split_max_size=256 * 1024,
        ),
    }


def _card_header_parts(src) -> tuple[list[tuple], list[tuple[str, int, tuple[int, ...], int]]]:
    hdr = card_gguf.read_gguf_header(src)
    kvs = []
    for k, kv in hdr.kvs.items():
        if k == "general.alignment":
            continue
        if kv.vtype == VT.ARRAY:
            kvs.append((k, VT.ARRAY, kv.value, kv.sub_type))
        else:
            kvs.append((k, kv.vtype, kv.value))
    descs = json.loads(hdr.kv_value("ttiom.card.tensors"))
    tensors = []
    for t in hdr.tensors:
        if card_gguf.is_card_type(t.type_id):
            nb = card_gguf.expected_bytes(descs[t.name], t.type_id, t.ne)
        else:
            nb = card_gguf.standard_tensor_nbytes(t.type_id, t.ne)
        tensors.append((t.name, t.type_id, t.ne, nb))
    return kvs, tensors


def test_verify_passes_on_valid_card_single_and_sharded(built_card_models):
    single = built_card_models["single"]
    s1 = verify.verify(single)
    assert s1.shard_count == 1
    assert s1.tensor_count > 0
    assert s1.total_bytes == single.stat().st_size
    assert cli.main(["verify", str(single)]) == 0

    shards = built_card_models["sharded"]
    assert len(shards) > 1
    s_first = verify.verify(shards[0])
    s_last = verify.verify(shards[-1])
    assert s_first == s_last
    assert s_first.shard_count == len(shards)
    assert cli.main(["verify", str(shards[-1])]) == 0


def test_verify_card_rejects_metadata_and_header_defects(built_card_models, built_models, tmp_path):
    single = built_card_models["single"]
    kvs, tensors = _card_header_parts(single)

    # 1. Wrong layout_version (v1 rejected on v2)
    bad_ver = tmp_path / "bad_ver.card.gguf"
    kvs_ver = [(k, vt, 1 if k == "ttiom.card.layout_version" else v, *s) for k, vt, v, *s in kvs]
    card_gguf.write_card_header(bad_ver, kvs_ver, tensors)
    assert cli.main(["verify", str(bad_ver)]) == 1
    with pytest.raises(VerifyError, match="layout_version"):
        verify.verify(bad_ver, check_values=False)

    # 2. Missing ttiom.card.* key
    bad_miss = tmp_path / "missing_key.card.gguf"
    kvs_miss = [entry for entry in kvs if entry[0] != "ttiom.card.device"]
    card_gguf.write_card_header(bad_miss, kvs_miss, tensors)
    assert cli.main(["verify", str(bad_miss)]) == 1
    with pytest.raises(VerifyError, match="ttiom.card.device"):
        verify.verify(bad_miss, check_values=False)

    # 3. Corrupted profile_sha256
    bad_sha = tmp_path / "bad_sha.card.gguf"
    prof = json.loads(next(v for k, _, v, *_ in kvs if k == "ttiom.card.profile"))
    prof["profile_sha256"] = "0" * 64
    kvs_sha = [(k, vt, json.dumps(prof) if k == "ttiom.card.profile" else v, *s) for k, vt, v, *s in kvs]
    card_gguf.write_card_header(bad_sha, kvs_sha, tensors)
    assert cli.main(["verify", str(bad_sha)]) == 1
    with pytest.raises(VerifyError, match="profile_sha256"):
        verify.verify(bad_sha, check_values=False)

    # 4. Descriptor/payload byte mismatch (truncate file by 4096 B so last tensor span disagrees)
    bad_span = tmp_path / "bad_span.card.gguf"
    card_gguf.write_card_header(bad_span, kvs, tensors)
    with open(bad_span, "r+b") as f:
        f.truncate(bad_span.stat().st_size - 4096)
    assert cli.main(["verify", str(bad_span)]) == 1
    with pytest.raises(VerifyError, match="extends past file end|byte size|mismatch"):
        verify.verify(bad_span, check_values=False)

    # 5. Unaligned tensor offset (write with alignment=32 in header or patch rel_offset)
    bad_align = tmp_path / "unaligned.card.gguf"
    card_gguf.write_card_header(bad_align, kvs, tensors)
    hdr = card_gguf.read_gguf_header(bad_align)
    # Patch the last tensor's rel_offset (last 8 bytes before header_end) to +64 (unaligned)
    with open(bad_align, "r+b") as f:
        f.seek(hdr.header_end - 8)
        f.write(struct.pack("<Q", hdr.tensors[-1].rel_offset + 64))
    assert cli.main(["verify", str(bad_align)]) == 1
    with pytest.raises(VerifyError, match="aligned"):
        verify.verify(bad_align, check_values=False)

    # 6. Unknown private type ID (0x8099)
    bad_tid = tmp_path / "bad_tid.card.gguf"
    tensors_tid = [(n, 0x8099 if n == "output.weight" else tid, ne, nb) for n, tid, ne, nb in tensors]
    card_gguf.write_card_header(bad_tid, kvs, tensors_tid)
    assert cli.main(["verify", str(bad_tid)]) == 1
    with pytest.raises(VerifyError, match="unknown private"):
        verify.verify(bad_tid, check_values=False)

    # 9. ttiom.card.* key leaking into a portable GGUF
    p_kvs, p_tensors = _header(built_models["mxfp4"])
    p_leak = tmp_path / "leak_portable.gguf"
    tg.write_portable_header(p_leak, [*p_kvs, ("ttiom.card.profile", VT.STRING, "{}")], p_tensors)
    assert cli.main(["verify", str(p_leak)]) == 1
    with pytest.raises(VerifyError, match="forbidden key"):
        verify.verify(p_leak, check_values=False)


def test_verify_card_rejects_payload_invariants(built_card_models, mini_checkpoint, tmp_path):
    """Defects 7 & 8: -0 in TTIOM_BFP4_B / TTIOM_BFP8_B, non-finite BF16 and Q8Code scale."""
    single = built_card_models["single"]
    hdr = card_gguf.read_gguf_header(single)
    by_name = {t.name: t for t in hdr.tensors}

    # Reuse one copy and restore mutated bytes after each check to stay well under the 8 MiB write budget.
    work = tmp_path / "mutate.card.gguf"
    shutil.copy2(single, work)

    def check_mutation(offset: int, bad_bytes: bytes, match: str) -> None:
        with open(work, "r+b") as f:
            f.seek(offset)
            orig = f.read(len(bad_bytes))
            f.seek(offset)
            f.write(bad_bytes)
        try:
            assert cli.main(["verify", str(work)]) == 1
            with pytest.raises(VerifyError, match=match):
                verify.verify(work)
        finally:
            with open(work, "r+b") as f:
                f.seek(offset)
                f.write(orig)

    # 7a. -0 nibble (0x8) in TTIOM_BFP4_B routed expert
    t_exp = by_name["blk.0.ffn_gate_exps.weight"]
    check_mutation(t_exp.data_offset + 64, bytes([0x08]), "-0 nibble")

    # 7b. -0 (0x80) in TTIOM_BFP8_B dense tensor
    t_dense = by_name["output.weight"]
    check_mutation(t_dense.data_offset + 64, bytes([0x80]), "-0")

    # 8a. Non-finite BF16 in TTIOM_BF16_TILED (both small dense and default BF16 shared_expert)
    t_conv = by_name["blk.0.ssm_conv1d.weight"]
    check_mutation(t_conv.data_offset, np.array([0x7FC0], dtype="<u2").tobytes(), "non-finite BF16")
    t_sh_bf16 = by_name["blk.0.ffn_gate_shexp.weight"]
    assert t_sh_bf16.type_id == int(card_gguf.CardType.TTIOM_BF16_TILED)
    check_mutation(t_sh_bf16.data_offset, np.array([0x7FC0], dtype="<u2").tobytes(), "non-finite BF16")

    # 8b. Non-finite binary16 scale in TTIOM_Q8_CODE_SCALE (explicit shared_expert="q8-code")
    work_q8 = testing.write_mini_card_file(
        tmp_path / "mutate_q8.card.gguf",
        checkpoint_dir=mini_checkpoint,
        experts="bfp4-rtn",
        shared_expert="q8-code",
        include_drafter=False,
    )[0]
    hdr_q8 = card_gguf.read_gguf_header(work_q8)
    by_name_q8 = {t.name: t for t in hdr_q8.tensors}
    descs_q8 = json.loads(hdr_q8.kv_value("ttiom.card.tensors"))
    t_sh_q8 = by_name_q8["blk.0.ffn_gate_shexp.weight"]
    assert t_sh_q8.type_id == int(card_gguf.CardType.TTIOM_Q8_CODE_SCALE)
    scale_off = descs_q8[t_sh_q8.name]["scale_offset_bytes"]
    with open(work_q8, "r+b") as f:
        f.seek(t_sh_q8.data_offset + scale_off)
        f.write(np.array([0x7E00], dtype="<u2").tobytes())
    assert cli.main(["verify", str(work_q8)]) == 1
    with pytest.raises(VerifyError, match="non-finite.*scale"):
        verify.verify(work_q8)


def test_verify_accepts_absent_bos_token_id_and_requires_eos(built_models, built_card_models, tmp_path):
    # Portable GGUF without bos_token_id passes; without eos_token_id fails.
    p_kvs, p_tensors = _header(built_models["bf16"])
    p_no_bos = tmp_path / "no_bos.gguf"
    tg.write_portable_header(p_no_bos, [kv for kv in p_kvs if kv[0] != "tokenizer.ggml.bos_token_id"], p_tensors)
    summary = verify.verify(p_no_bos)
    assert summary.shard_count == 1
    assert cli.main(["verify", str(p_no_bos)]) == 0

    p_no_eos = tmp_path / "no_eos.gguf"
    tg.write_portable_header(p_no_eos, [kv for kv in p_kvs if kv[0] != "tokenizer.ggml.eos_token_id"], p_tensors)
    with pytest.raises(VerifyError, match="tokenizer.ggml.eos_token_id"):
        verify.verify(p_no_eos, check_values=False)

    # Card File without bos_token_id passes; without eos_token_id fails.
    c_kvs, c_tensors = _card_header_parts(built_card_models["single"])
    c_no_bos = tmp_path / "no_bos.card.gguf"
    card_gguf.write_card_header(c_no_bos, [kv for kv in c_kvs if kv[0] != "tokenizer.ggml.bos_token_id"], c_tensors)
    c_summary = verify.verify(c_no_bos)
    assert c_summary.shard_count == 1
    assert cli.main(["verify", str(c_no_bos)]) == 0

    c_no_eos = tmp_path / "no_eos.card.gguf"
    card_gguf.write_card_header(c_no_eos, [kv for kv in c_kvs if kv[0] != "tokenizer.ggml.eos_token_id"], c_tensors)
    with pytest.raises(VerifyError, match="tokenizer.ggml.eos_token_id"):
        verify.verify(c_no_eos, check_values=False)


def test_verify_validates_bos_token_id_when_present(built_models, built_card_models, tmp_path):
    def replace_kv(kvs, key, vtype, value):
        return [(k, vtype, value) if k == key else kv for kv in kvs for k in (kv[0],)]

    # Portable GGUF
    p_kvs, p_tensors = _header(built_models["bf16"])
    p_vocab = len(next(kv[2] for kv in p_kvs if kv[0] == "tokenizer.ggml.tokens"))

    p_ok = tmp_path / "bos_ok.gguf"
    tg.write_portable_header(p_ok, replace_kv(p_kvs, "tokenizer.ggml.bos_token_id", VT.UINT32, p_vocab - 1), p_tensors)
    verify.verify(p_ok, check_values=False)

    p_oor = tmp_path / "bos_oor.gguf"
    tg.write_portable_header(p_oor, replace_kv(p_kvs, "tokenizer.ggml.bos_token_id", VT.UINT32, p_vocab), p_tensors)
    with pytest.raises(VerifyError, match="bos_token_id"):
        verify.verify(p_oor, check_values=False)

    for tag, vtype, value in (("str", VT.STRING, "0"), ("i32", VT.INT32, 0)):
        p_bad = tmp_path / f"bos_{tag}.gguf"
        tg.write_portable_header(p_bad, replace_kv(p_kvs, "tokenizer.ggml.bos_token_id", vtype, value), p_tensors)
        with pytest.raises(VerifyError, match="bos_token_id"):
            verify.verify(p_bad, check_values=False)

    # Card File
    c_kvs, c_tensors = _card_header_parts(built_card_models["single"])
    c_vocab = len(next(kv[2] for kv in c_kvs if kv[0] == "tokenizer.ggml.tokens"))

    c_ok = tmp_path / "bos_ok.card.gguf"
    card_gguf.write_card_header(
        c_ok, replace_kv(c_kvs, "tokenizer.ggml.bos_token_id", VT.UINT32, c_vocab - 1), c_tensors
    )
    verify.verify(c_ok, check_values=False)

    c_oor = tmp_path / "bos_oor.card.gguf"
    card_gguf.write_card_header(c_oor, replace_kv(c_kvs, "tokenizer.ggml.bos_token_id", VT.UINT32, c_vocab), c_tensors)
    with pytest.raises(VerifyError, match="bos_token_id"):
        verify.verify(c_oor, check_values=False)

    for tag, vtype, value in (("str", VT.STRING, "0"), ("i32", VT.INT32, 0)):
        c_bad = tmp_path / f"bos_{tag}.card.gguf"
        card_gguf.write_card_header(c_bad, replace_kv(c_kvs, "tokenizer.ggml.bos_token_id", vtype, value), c_tensors)
        with pytest.raises(VerifyError, match="bos_token_id"):
            verify.verify(c_bad, check_values=False)


def test_card_v2_fused_gr_down_descriptor_packer_and_verifier(tmp_path):
    assert card_profile.CARD_LAYOUT_VERSION == 2

    # Non-Q8 fused_gr_down descriptor: K=256 (kt=8, 1 per bank), N=288 (nt=9), 8 banks
    desc_bfp8 = card_profile.make_fused_gr_down_descriptor(
        card_gguf.CardType.TTIOM_BFP8_B, 256, 288, banks=8, transforms=("fuse_hc_down_inject", "scale_0.25")
    )
    assert desc_bfp8["layout"] == "fused_gr_down"
    assert desc_bfp8["banks"] == 8
    assert desc_bfp8["kt"] == 8
    assert desc_bfp8["nt"] == 9
    assert desc_bfp8["nt_per_bank"] == 9
    assert desc_bfp8["scale_offset_bytes"] == 0
    want_stride_bfp8 = card_gguf.align_up(9 * 1 * 1088, card_gguf.ALIGNMENT)
    assert desc_bfp8["bank_stride_bytes"] == want_stride_bfp8
    assert card_gguf.expected_bytes(desc_bfp8, int(card_gguf.CardType.TTIOM_BFP8_B), (256, 288)) == 8 * want_stride_bfp8

    # Q8 fused_gr_down descriptor
    desc_q8 = card_profile.make_fused_gr_down_descriptor(card_gguf.CardType.TTIOM_Q8_CODE_SCALE, 256, 256, banks=8)
    want_scale_off = card_gguf.align_up(8 * 1 * 1088, card_gguf.ALIGNMENT)
    want_stride_q8 = want_scale_off + card_gguf.align_up(8 * 1 * 64, card_gguf.ALIGNMENT)
    assert desc_q8["scale_offset_bytes"] == want_scale_off
    assert desc_q8["bank_stride_bytes"] == want_stride_q8
    assert (
        card_gguf.expected_bytes(desc_q8, int(card_gguf.CardType.TTIOM_Q8_CODE_SCALE), (256, 256)) == 8 * want_stride_q8
    )

    # Reject malformed fused_gr_down descriptors
    bad_kt = dict(desc_bfp8, kt=7)
    with pytest.raises(ValueError, match="kt.*divisible|banks"):
        card_gguf.expected_bytes(bad_kt, int(card_gguf.CardType.TTIOM_BFP8_B), (224, 288))

    bad_ntpb = dict(desc_bfp8, nt_per_bank=2)
    with pytest.raises(ValueError, match="nt_per_bank"):
        card_gguf.expected_bytes(bad_ntpb, int(card_gguf.CardType.TTIOM_BFP8_B), (256, 288))

    bad_stride = dict(desc_bfp8, bank_stride_bytes=want_stride_bfp8 + 4096)
    with pytest.raises(ValueError, match="bank_stride_bytes"):
        card_gguf.expected_bytes(bad_stride, int(card_gguf.CardType.TTIOM_BFP8_B), (256, 288))

    bad_q8_scale = dict(desc_q8, scale_offset_bytes=want_scale_off + 4096)
    with pytest.raises(ValueError, match="scale_offset_bytes"):
        card_gguf.expected_bytes(bad_q8_scale, int(card_gguf.CardType.TTIOM_Q8_CODE_SCALE), (256, 256))

    # fuse_hc_down_inject_packed: rows [0..L) = down, [L..L+S) = inject, zero-padded to multiple of 32
    down = np.arange(32 * 64, dtype=np.float32).reshape(32, 64) + 1.0
    inj = np.arange(4 * 64, dtype=np.float32).reshape(4, 64) + 1000.0
    fused = card_pack.fuse_hc_down_inject_packed(down, inj)
    assert fused.shape == (64, 64)
    np.testing.assert_array_equal(fused[:32], down)
    np.testing.assert_array_equal(fused[32:36], inj)
    np.testing.assert_array_equal(fused[36:], 0.0)

    # stripe_fused_gr_down: [kt, nt, tile_bytes] -> [b][n][kt_per_bank] with 4 KiB-aligned bank_stride_bytes
    kt, nt, banks, tb = 16, 3, 8, 16
    tiles = np.arange(kt * nt * tb, dtype=np.uint8).reshape(kt, nt, tb)
    striped = card_pack.stripe_fused_gr_down(tiles, banks=banks)
    stride = card_gguf.align_up(nt * (kt // banks) * tb, card_gguf.ALIGNMENT)
    assert len(striped) == banks * stride
    for b in range(banks):
        kt_pb = kt // banks
        want_chunk = np.ascontiguousarray(tiles[b * kt_pb : (b + 1) * kt_pb, :, :].transpose(1, 0, 2)).tobytes()
        assert striped[b * stride : b * stride + len(want_chunk)] == want_chunk

    # Q8 fused_gr_down packers match tile layout and byte size
    rng = np.random.default_rng(7)
    w_bf16 = card_pack.f32_to_bf16_u16(rng.standard_normal((256, 256)).astype(np.float32) * 0.1)
    q8_buf = card_pack.pack_q8_code_scale_fused_gr_down(w_bf16, banks=8, name="gr_q8")
    assert len(q8_buf) == 8 * want_stride_q8

    # Raw Q8_0 blocks [N, K/32, 34] -> fused_gr_down
    raw_q8 = np.zeros((256, 8, 34), dtype=np.uint8)
    raw_q8[:, :, :2] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
    raw_q8[:, :, 2:] = np.int8(5).view(np.uint8)
    q8_raw_buf = card_pack.pack_q8_0_blocks_fused_gr_down(raw_q8, 256, 256, banks=8, name="gr_q8_raw")
    assert len(q8_raw_buf) == 8 * want_stride_q8
