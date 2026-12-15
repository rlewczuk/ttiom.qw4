# SPDX-License-Identifier: Apache-2.0
"""The Drafter (MTP layer) in ttiom-convert: metadata, blk.<layers>.* specs, values and an unchanged Backbone."""

import gguf
import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from ttiom.convert import build, pack, plan, rtn, rules, testing
from ttiom.convert.sources import Checkpoint

QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType
S = testing.DEFAULT_SHAPE
L = S.layers
TRUNK = f"{testing.PREFIX}layers.{L - 1}."  # the mini's QSA layer
NEXTN = ("eh_proj", "enorm", "hnorm", "hc_head_norm", "hc_head_down", "hc_head_up")
EXP_TYPE = {"mxfp4": QT.MXFP4, "q8_0": QT.Q8_0, "bf16": QT.BF16}


def _kvs(ckpt_dir) -> dict[str, tuple]:
    ckpt = Checkpoint(ckpt_dir, metadata=rules.CHECKPOINT_METADATA)
    with testing.pinned(ckpt_dir):
        kvs = rules.metadata_kvs(ckpt_dir, ckpt, rules.load_config(ckpt_dir))
    return {k: (vt, val, *sub) for k, vt, val, *sub in kvs}


def _specs(ckpt_dir, mode: str) -> list[rules.TensorSpec]:
    ckpt = Checkpoint(ckpt_dir, metadata=rules.CHECKPOINT_METADATA)
    return rules.tensor_specs(ckpt, rules.load_config(ckpt_dir), mode)


def test_metadata_with_mtp_has_block_count_plus_one_and_nextn(mini_checkpoint):
    kv = _kvs(mini_checkpoint)
    names = list(kv)
    assert kv["qwen4exp.block_count"][:2] == (VT.UINT32, L + 1)
    assert kv["qwen4exp.nextn_predict_layers"][:2] == (VT.UINT32, 1)
    assert names.index("qwen4exp.nextn_predict_layers") == names.index("qwen4exp.block_count") + 1
    assert kv["qwen4exp.attention.recurrent_layers"] == (VT.ARRAY, [True, True, True, False, False], VT.BOOL)
    assert kv["qwen4exp.attention.compress_ratios"] == (VT.ARRAY, [0, 0, 0, 4, 4], VT.INT32)
    assert kv["qwen4exp.ple.layers"] == (VT.ARRAY, [S.engram_layer], VT.INT32)


def test_metadata_without_mtp_tensors_is_todays(mini_checkpoint_no_mtp):
    kv = _kvs(mini_checkpoint_no_mtp)
    assert "qwen4exp.nextn_predict_layers" not in kv
    assert kv["qwen4exp.block_count"][:2] == (VT.UINT32, L)
    assert kv["qwen4exp.attention.recurrent_layers"] == (VT.ARRAY, [True, True, True, False], VT.BOOL)
    assert kv["qwen4exp.attention.compress_ratios"] == (VT.ARRAY, [0, 0, 0, 4], VT.INT32)


def _second_mtp_layer(t, tc):
    layer0 = {k: v for k, v in t.items() if k.startswith("mtp.layers.0.")}
    t |= {k.replace("mtp.layers.0.", "mtp.layers.1."): v.clone() for k, v in layer0.items()}


def _count_two(t, tc):
    tc["mtp_num_hidden_layers"] = 2


def _second_mtp_layer_no_count(t, tc):
    _second_mtp_layer(t, tc)
    del tc["mtp_num_hidden_layers"]


def _drop(name):
    def edit(t, tc):
        del t[name]

    return edit


def _extra(t, tc):
    t["mtp.bogus.weight"] = t["mtp.fc_hidden.weight"].clone()


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (_count_two, "MTP layer count 2"),
        (_second_mtp_layer_no_count, "MTP layer count 2"),
        (_second_mtp_layer, "mtp.layers.1."),
        (_extra, "mtp.bogus.weight"),
        (_drop("mtp.pre_fc_norm_hidden.weight"), "mtp.pre_fc_norm_hidden.weight"),
        (_drop("mtp.layers.0.self_attn.q_proj.weight"), "mtp.layers.0.self_attn.q_proj.weight"),
    ],
    ids=["count-config", "count-layers", "layer-1", "extra", "missing-nextn", "missing-layer"],
)
def test_bad_mtp_fails_the_plan_naming_tensor_or_count(tmp_path, edit, match):
    ckpt = tmp_path / "ckpt"
    testing.write_mini_checkpoint(ckpt, edit=edit)
    with testing.pinned(ckpt), pytest.raises(plan.PlanError, match=match.replace(".", r"\.")):
        plan.make_plan(ckpt, tmp_path / "out.gguf", "q8_0")


@pytest.mark.parametrize("mode", ["mxfp4", "q8_0", "bf16"])
def test_specs_add_30_drafter_tensors_after_the_trunk(mini_checkpoint, mini_checkpoint_no_mtp, mode):
    h, wide = S.hidden, S.hc_count * S.hidden
    specs = _specs(mini_checkpoint, mode)
    names = [s.name for s in specs]
    by_name = {s.name: s for s in specs}
    gp = f"blk.{L}."
    drafter = [n for n in names if n.startswith(gp)]
    assert len(drafter) == 30
    # Order: the trunk, then layer L's layer tensors, its nextn.*, then the PLE table.
    last_trunk = max(i for i, n in enumerate(names) if n.startswith(f"blk.{L - 1}."))
    first = names.index(drafter[0])
    assert first == last_trunk + 1
    assert names[first : first + 30] == drafter
    assert drafter[24:] == [f"{gp}nextn.{t}.weight" for t in NEXTN]
    assert names[first + 30] == "per_layer_token_embd.weight"

    want = {
        "eh_proj": (QT.BF16, (2 * h, h), ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"), "concat_dim1"),
        "enorm": (QT.F32, (h,), ("mtp.pre_fc_norm_embedding.weight",), "norm_plus_one"),
        "hnorm": (QT.F32, (wide,), ("mtp.pre_fc_norm_hidden.weight",), "norm_plus_one"),
        "hc_head_norm": (QT.F32, (wide,), ("mtp.hyper_connection_mixer.hc_norm.weight",), "norm_plus_one"),
        "hc_head_down": (
            QT.BF16,
            (wide, S.hc_lowrank),
            ("mtp.hyper_connection_mixer.input_mix_weight_down.weight",),
            "verbatim",
        ),
        "hc_head_up": (
            QT.BF16,
            (S.hc_lowrank, wide),
            ("mtp.hyper_connection_mixer.input_mix_weight_up.weight",),
            "verbatim",
        ),
    }
    for t, (ttype, ne, sources, transform) in want.items():
        s = by_name[f"{gp}nextn.{t}.weight"]
        assert (s.ggml_type, s.ne, s.sources, s.transform, s.kind) == (ttype, ne, sources, transform, "dense")

    # Every layer tensor as the trunk QSA layer's, from mtp.layers.0.
    trunk = {s.name.removeprefix(f"blk.{L - 1}."): s for s in specs if s.name.startswith(f"blk.{L - 1}.")}
    layer = {s.name.removeprefix(gp): s for s in specs if s.name.startswith(gp) and ".nextn." not in s.name}
    assert list(layer) == list(trunk)
    for t, s in layer.items():
        ref = trunk[t]
        assert (s.ggml_type, s.ne, s.nbytes, s.kind, s.transform, s.matrix) == (
            ref.ggml_type,
            ref.ne,
            ref.nbytes,
            ref.kind,
            ref.transform,
            ref.matrix,
        )
        assert s.sources == tuple(x.replace(TRUNK, "mtp.layers.0.") for x in ref.sources)
        assert s.layer == L
    assert layer["ffn_gate_exps.weight"].ggml_type == EXP_TYPE[mode]

    # Without mtp.*: exactly the same specs minus blk.L.*
    assert _specs(mini_checkpoint_no_mtp, mode) == [s for s in specs if not s.name.startswith(gp)]
    assert not any("visual" in n for n in names)


# Builds of the mini checkpoint with and without its mtp.* tensors, read back; values are checked against the
# safetensors shards directly, never through Checkpoint or pack's transforms.
BUILDS = (
    ("mxfp4", True, False),
    ("mxfp4", True, True),
    ("q8_0", True, False),
    ("bf16", True, False),
    ("mxfp4", False, False),
    ("q8_0", False, False),
    ("bf16", False, False),
)


# Writes 9.8 MiB (over 8): seven ~1.4 MiB mini GGUFs, each mode with and without MTP plus mxfp4 with --hessians.
@pytest.fixture(scope="module")
def builds(mini_checkpoint, mini_checkpoint_no_mtp, mini_expert_stats, tmp_path_factory):
    root = tmp_path_factory.mktemp("mtp_builds")
    out = {}
    for mode, mtp, hessians in BUILDS:
        ckpt = mini_checkpoint if mtp else mini_checkpoint_no_mtp
        path = root / f"{mode}-{'mtp' if mtp else 'nomtp'}{'-m2' if hessians else ''}.gguf"
        with testing.pinned(ckpt):
            build.build(ckpt, path, quant_mode=mode, hessians_dir=mini_expert_stats if hessians else None, jobs=1)
        out[mode, mtp, hessians] = gguf.GGUFReader(path)
    return out


@pytest.fixture(scope="module")
def source(mini_checkpoint):
    t = {}
    for f in sorted(mini_checkpoint.glob("*.safetensors")):
        t |= load_file(f)
    return t


def _data(reader: gguf.GGUFReader) -> dict[str, bytes]:
    return {t.name: bytes(np.asarray(t.data).view(np.uint8).reshape(-1)) for t in reader.tensors}


def _bf16(t: torch.Tensor) -> bytes:
    u16 = t.contiguous().view(torch.int16).numpy().view("<u2").copy()
    u16[u16 == 0x8000] = 0
    return u16.tobytes()


def _f32(t: torch.Tensor) -> bytes:
    return t.contiguous().numpy().astype("<f4").tobytes()


@pytest.mark.parametrize(("mode", "hessians"), [("mxfp4", False), ("mxfp4", True), ("q8_0", False), ("bf16", False)])
def test_drafter_values_match_the_checkpoint(builds, source, mode, hessians):
    r = builds[mode, True, hessians]
    data = _data(r)
    by_name = {t.name: t for t in r.tensors}
    kv = r.get_field("qwen4exp.nextn_predict_layers")
    assert kv.types == [VT.UINT32] and int(kv.contents()) == 1
    assert int(r.get_field("qwen4exp.block_count").contents()) == L + 1
    assert r.get_field("qwen4exp.attention.recurrent_layers").contents() == [True, True, True, False, False]
    assert r.get_field("qwen4exp.attention.compress_ratios").contents() == [0, 0, 0, 4, 4]
    assert len([n for n in data if n.startswith(f"blk.{L}.")]) == 30

    n = f"blk.{L}.nextn."
    assert by_name[n + "eh_proj.weight"].tensor_type == QT.BF16
    assert [int(x) for x in by_name[n + "eh_proj.weight"].shape] == [2 * S.hidden, S.hidden]
    eh = torch.cat([source["mtp.fc_embedding.weight"], source["mtp.fc_hidden.weight"]], dim=1)
    assert data[n + "eh_proj.weight"] == _bf16(eh)
    for t, src in (
        ("enorm", "mtp.pre_fc_norm_embedding.weight"),
        ("hnorm", "mtp.pre_fc_norm_hidden.weight"),
        ("hc_head_norm", "mtp.hyper_connection_mixer.hc_norm.weight"),
    ):
        assert by_name[f"{n}{t}.weight"].tensor_type == QT.F32
        assert data[f"{n}{t}.weight"] == _f32(source[src].float() + 1), t
    assert data[n + "hc_head_down.weight"] == _bf16(source["mtp.hyper_connection_mixer.input_mix_weight_down.weight"])
    assert data[n + "hc_head_up.weight"] == _bf16(source["mtp.hyper_connection_mixer.input_mix_weight_up.weight"])

    # The Drafter's Routed Experts: the Backbone's type, RTN in mxfp4 mode even with --hessians.
    gate_up, down = source["mtp.layers.0.mlp.experts.gate_up_proj"], source["mtp.layers.0.mlp.experts.down_proj"]
    inter = S.intermediate
    for m, rows in (
        ("ffn_gate_exps", lambda e: gate_up[e, :inter]),
        ("ffn_up_exps", lambda e: gate_up[e, inter:]),
        ("ffn_down_exps", lambda e: down[e]),
    ):
        t = by_name[f"blk.{L}.{m}.weight"]
        assert t.tensor_type == EXP_TYPE[mode]
        if mode == "mxfp4":
            want = b"".join(pack.pack_mxfp4_blocks(*rtn.mxfp4(rows(e))) for e in range(S.experts))
        elif mode == "q8_0":
            want = b"".join(rtn.q8_0(rows(e)).numpy().tobytes() for e in range(S.experts))
        else:
            want = b"".join(_bf16(rows(e)) for e in range(S.experts))
        assert data[f"blk.{L}.{m}.weight"] == want, m
    if hessians:  # the trunk's experts did take the expert statistics
        assert data["blk.0.ffn_gate_exps.weight"] != _data(builds["mxfp4", True, False])["blk.0.ffn_gate_exps.weight"]


NEW_KEYS = (
    "qwen4exp.block_count",
    "qwen4exp.nextn_predict_layers",
    "qwen4exp.attention.recurrent_layers",
    "qwen4exp.attention.compress_ratios",
)


@pytest.mark.parametrize("mode", ["mxfp4", "q8_0", "bf16"])
def test_backbone_is_byte_identical_to_a_build_without_mtp(builds, mode):
    with_mtp, without = builds[mode, True, False], builds[mode, False, False]
    a, b = _data(with_mtp), _data(without)
    assert {k: v for k, v in a.items() if not k.startswith(f"blk.{L}.")} == b

    def fields(r):
        return {
            k: [bytes(p) for p in f.parts]
            for k, f in r.fields.items()
            if not k.startswith("GGUF.") and k not in NEW_KEYS
        }

    assert fields(with_mtp) == fields(without)
    assert without.get_field("qwen4exp.nextn_predict_layers") is None
    assert int(without.get_field("qwen4exp.block_count").contents()) == L
