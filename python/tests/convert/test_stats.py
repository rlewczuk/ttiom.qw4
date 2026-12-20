# SPDX-License-Identifier: Apache-2.0
"""Qwen's expert statistics reader (ttiom.convert.stats) on synthetic statistics in the Epic's format
(QWEN-EXPERT-PACKS plan.md § Expert statistics format), damaged one thing at a time; expected values read with
safetensors' own loader."""

import hashlib
import json
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from ttiom.convert import stats, testing
from ttiom.convert.plan import PlanError
from ttiom.convert.sources import SourceError

S = testing.DEFAULT_SHAPE
SHAPE = {"layers": S.layers, "experts": S.experts, "hidden": S.hidden, "intermediate": S.intermediate}


@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    return testing.write_expert_stats(tmp_path_factory.mktemp("stats") / "expert-stats")


@pytest.fixture
def copy(pristine, tmp_path):
    return shutil.copytree(pristine, tmp_path / "expert-stats")


def test_synthetic_statistics_are_the_format_and_byte_deterministic(pristine, tmp_path):
    again = testing.write_expert_stats(tmp_path / "again")
    names = sorted(p.name for p in pristine.iterdir())
    assert names == [*(f"layer-{i:02d}.safetensors" for i in range(S.layers)), "manifest.json"]
    assert all((pristine / n).read_bytes() == (again / n).read_bytes() for n in names)
    m = json.loads((pristine / "manifest.json").read_text())
    assert m == {
        "method": "m2",
        "statistic": "hessian",
        "layers": S.layers,
        "experts": S.experts,
        "hidden": S.hidden,
        "intermediate": S.intermediate,
        "calibration": "synthetic",
        "tokens": 0,
        "teacher": "synthetic",
    }
    t = load_file(pristine / "layer-01.safetensors")
    assert sorted(t) == sorted(["rows", *(f"experts.{e}.{w}" for e in range(S.experts) for w in ("gate_up", "down"))])
    assert t["rows"].dtype == torch.int64 and t["rows"].tolist() == [256] * S.experts
    h = t["experts.2.gate_up"]
    assert h.dtype == torch.float32 and h.shape == (S.hidden, S.hidden)
    assert torch.equal(h, h.T) and bool((torch.linalg.eigvalsh(h.double()) > 0).all())
    assert (
        testing.write_expert_stats(tmp_path / "other", seed=1).joinpath("layer-01.safetensors").read_bytes()
        != (pristine / "layer-01.safetensors").read_bytes()
    )


def test_open_keeps_the_manifests_sha256_and_hessian_reads_one_tensor(pristine):
    st = stats.open(pristine, SHAPE)
    assert st.sha256 == hashlib.sha256((pristine / "manifest.json").read_bytes()).hexdigest()
    ref = load_file(pristine / "layer-03.safetensors")
    for e in range(S.experts):
        for which in ("gate_up", "down"):
            assert torch.equal(st.hessian(3, e, which), ref[f"experts.{e}.{which}"])


def _manifest(d, **change):
    m = json.loads((d / "manifest.json").read_text())
    for k, v in change.items():
        if v is None:
            m.pop(k)
        else:
            m[k] = v
    (d / "manifest.json").write_text(json.dumps(m))


@pytest.mark.parametrize(
    "change, match",
    [
        ({"method": "m1"}, "method: 'm1', expected 'm2'"),
        ({"method": None}, "method: missing"),
        ({"statistic": "diag"}, "statistic: 'diag', expected 'hessian'"),
        ({"layers": 40}, "layers: 40, expected 4"),
        ({"experts": 256}, "experts: 256, expected 4"),
        ({"hidden": 2048}, "hidden: 2048, expected 64"),
        ({"intermediate": 512}, "intermediate: 512, expected 64"),
    ],
)
def test_a_manifest_of_other_statistics_is_refused_naming_file_and_key(copy, change, match):
    _manifest(copy, **change)
    with pytest.raises(PlanError, match=f"manifest.json: {match}"):
        stats.open(copy, SHAPE)


def test_hidden_and_intermediate_are_optional_and_other_keys_ignored(copy):
    _manifest(copy, hidden=None, intermediate=None, extra="x")
    stats.open(copy, SHAPE)


def test_a_missing_or_unreadable_manifest_is_refused_naming_it(copy):
    (copy / "manifest.json").write_text("{")
    with pytest.raises(PlanError, match="manifest.json: no JSON object"):
        stats.open(copy, SHAPE)
    (copy / "manifest.json").unlink()
    with pytest.raises(PlanError, match="manifest.json: missing"):
        stats.open(copy, SHAPE)


def _replace(d, layer, name, value):
    path = d / f"layer-{layer:02d}.safetensors"
    t = load_file(path)
    if value is None:
        t.pop(name)
    else:
        t[name] = value
    save_file(t, path)


@pytest.mark.parametrize(
    "value, match",
    [
        (None, "missing"),
        (torch.eye(S.hidden, dtype=torch.float64), "F64, expected F32"),
        (torch.eye(S.hidden, dtype=torch.bfloat16), "BF16, expected F32"),
        (torch.eye(S.hidden + 32), r"shape \[96, 96\], expected \[64, 64\]"),
        (torch.full((S.hidden, S.hidden), float("nan")), "non-finite"),
    ],
)
def test_a_bad_tensor_fails_naming_file_and_tensor(copy, value, match):
    _replace(copy, 2, "experts.1.gate_up", value)
    st = stats.open(copy, SHAPE)  # the layer files are not read at plan time
    with pytest.raises(SourceError, match=f"layer-02.safetensors: experts.1.gate_up: {match}"):
        st.hessian(2, 1, "gate_up")
    st.hessian(2, 1, "down")


def test_a_missing_layer_file_fails_naming_it_and_the_tensor(copy):
    (copy / "layer-03.safetensors").unlink()
    st = stats.open(copy, SHAPE)
    with pytest.raises(SourceError, match="layer-03.safetensors: experts.0.down: missing file"):
        st.hessian(3, 0, "down")


def test_open_reads_legacy_and_new_manifest_metadata(copy):
    # Legacy manifest from write_expert_stats has tokens=0 and no agentic_weight
    st = stats.open(copy, SHAPE)
    assert st.tokens == 0
    assert st.agentic_weight == 1.0 and isinstance(st.agentic_weight, float)

    # Legacy manifest missing both tokens and agentic_weight
    _manifest(copy, tokens=None)
    st_absent = stats.open(copy, SHAPE)
    assert st_absent.tokens == 0
    assert st_absent.agentic_weight == 1.0

    # New manifest shaped like expert_stats.run output (all producer metadata keys + agentic_weight)
    _manifest(
        copy,
        tokens=240409,
        agentic_weight=2.0,
        agentic_categories=["agent", "coding-session"],
        documents=[{"index": 0, "category": "agent", "tokens": 240409}],
        min_rows=256,
        max_doc=16384,
        seed=0,
        chunk=2048,
        inputs="bf16",
        precision="fp32",
        qsa="sparse",
        checkpoint={"dir": "/tmp/ckpt"},
        versions={"torch": "2.11.0"},
        wall_seconds=1.0,
        peak_host_bytes=1024,
        peak_gpu_bytes=0,
        load={},
        argv=["ttiom-qwen4-teacher", "expert-stats", "--agentic-weight", "2.0"],
    )
    st_new = stats.open(copy, SHAPE)
    assert st_new.tokens == 240409
    assert st_new.agentic_weight == 2.0 and isinstance(st_new.agentic_weight, float)

    _manifest(copy, agentic_weight=2)
    st_int_w = stats.open(copy, SHAPE)
    assert st_int_w.agentic_weight == 2.0 and isinstance(st_int_w.agentic_weight, float)


@pytest.mark.parametrize(
    "change, key",
    [
        ({"tokens": -1}, "tokens"),
        ({"tokens": 1.5}, "tokens"),
        ({"tokens": True}, "tokens"),
        ({"tokens": "100"}, "tokens"),
        ({"agentic_weight": 0}, "agentic_weight"),
        ({"agentic_weight": 0.0}, "agentic_weight"),
        ({"agentic_weight": -2.0}, "agentic_weight"),
        ({"agentic_weight": True}, "agentic_weight"),
        ({"agentic_weight": "2.0"}, "agentic_weight"),
    ],
)
def test_invalid_optional_manifest_metadata_is_refused(copy, change, key):
    _manifest(copy, **change)
    with pytest.raises(PlanError, match=f"manifest.json: {key}:"):
        stats.open(copy, SHAPE)


@pytest.mark.parametrize("bad_json_num", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_agentic_weight_is_refused(copy, bad_json_num):
    raw = (copy / "manifest.json").read_text().rstrip().removesuffix("}")
    (copy / "manifest.json").write_text(f'{raw}, "agentic_weight": {bad_json_num}}}')
    with pytest.raises(PlanError, match="manifest.json: agentic_weight:"):
        stats.open(copy, SHAPE)
