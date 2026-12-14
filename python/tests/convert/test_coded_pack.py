# SPDX-License-Identifier: Apache-2.0
"""The Coded Pack that ttiom-convert build writes into the mini Qwen4 Model Directory, and the Coded Pack in verify's
checks. The base directory (coded_base) is written once per machine (cached_dir); every scenario works in a directory
of symlinks to its read-only files, copying only what it writes."""

import json
import os
import shutil
from pathlib import Path

import gguf
import numpy as np
import pytest

from ttiom.convert import quant, testing, verify
from ttiom.convert.gguf import cs, cs_file
from ttiom.convert.rules import MODEL_NAME, RULES
from ttiom.convert.sources import Checkpoint
from ttiom.convert.testing import CONVERTER, restore_blocks

from . import checks, coded_decode

SHAPE = testing.DEFAULT_SHAPE
D = 16_777_216
PAGE = 1088
CODED, MANIFEST = "coded-pack.gguf", "manifest.json"
MATRICES = ("w1", "w3", "w2")
N_TENSORS = 3 * SHAPE.layers * SHAPE.experts


def _pad4096(n: int) -> int:
    return -(-n // 4096) * 4096


def _link_dir(dst: Path, src: Path, copy=(MANIFEST,), skip=()) -> Path:
    """dst with a symlink to each file of src (to its real file), but the names in `copy` copied (writable)."""
    dst.mkdir()
    for p in sorted(src.iterdir()):
        if p.name in skip:
            continue
        if p.name in copy:
            shutil.copyfile(p, dst / p.name)
            shutil.copystat(p, dst / p.name)
            os.chmod(dst / p.name, 0o644)
        else:
            os.symlink(p.resolve(), dst / p.name)
    return dst


@pytest.fixture(scope="module")
def base(coded_base) -> Path:
    return coded_base


@pytest.fixture(scope="module")
def result(base) -> Path:
    return base / "model"


@pytest.fixture(scope="module")
def checkpoint(base) -> Checkpoint:
    return Checkpoint(base / "checkpoint", RULES.metadata)


def _shape() -> verify.ModelShape:
    return verify.ModelShape(
        layers=SHAPE.layers, experts=SHAPE.experts, hidden=SHAPE.hidden, intermediate=SHAPE.intermediate
    )


def _names() -> list[str]:
    return [
        f"layers.{la}.ffn.experts.{e}.{w}.weight"
        for la in range(SHAPE.layers)
        for e in range(SHAPE.experts)
        for w in MATRICES
    ]


def _nk(name: str) -> tuple[int, int]:
    """W [N, K] of an expert matrix at SHAPE: gate and up [intermediate, hidden], down [hidden, intermediate]."""
    return (SHAPE.hidden, SHAPE.intermediate) if ".w2." in name else (SHAPE.intermediate, SHAPE.hidden)


# --- the Coded Pack: layout, keys, values


def test_the_layout_and_keys_follow_formats_md(result, base, checkpoint):
    with checks.gguf_reader(result / CODED) as reader:
        assert int(reader.data_offset) == D
        names = _names()
        assert [t.name for t in reader.tensors] == names
        at = D
        for t in reader.tensors:
            n, k = _nk(t.name)
            pages = n * k // 2048
            assert (t.tensor_type, t.shape.tolist(), int(t.n_bytes)) == (
                gguf.GGMLQuantizationType.I8,
                [PAGE, pages],
                pages * PAGE,
            )
            assert int(t.data_offset) == at, t.name
            at += _pad4096(pages * PAGE)
        assert (result / CODED).stat().st_size == at

        a = "ttiom-coded"
        keys = [k for k in reader.fields if not k.startswith("GGUF.")]
        assert keys == [
            "general.architecture",
            "general.alignment",
            "general.name",
            *(f"{a}.{k}" for k in ("version_major", "version_minor", "converter", "form", "quant", "config.hf")),
            *(f"{a}.{k}" for k in ("expert.layers", "expert.count", "source.files", "tensor.shape", "tensor.source")),
            *(f"{a}.{k}" for k in ("tensor.source_file", "tensor.checksum", "header_pad")),
        ]

        def value(k):
            return reader.get_field(k).contents()

        ckpt = base / "checkpoint"
        files = sorted(set(json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"].values()))
        assert (value("general.architecture"), value("general.alignment"), value("general.name")) == (
            a,
            4096,
            MODEL_NAME,
        )
        assert (value(f"{a}.version_major"), value(f"{a}.version_minor"), value(f"{a}.converter")) == (
            2,
            0,
            CONVERTER,
        )
        assert value(f"{a}.form") == "mxfp4"
        assert json.loads((result / MANIFEST).read_text())["converter"] == CONVERTER  # no commit in coded-base's bytes
        assert value(f"{a}.config.hf") == (ckpt / "config.json").read_text()
        assert (value(f"{a}.expert.layers"), value(f"{a}.expert.count")) == (SHAPE.layers, SHAPE.experts)
        assert value(f"{a}.source.files") == files
        assert value(f"{a}.tensor.shape") == [v for name in names for v in _nk(name)]
        checksums = value(f"{a}.tensor.checksum")
        for i, t in enumerate(reader.tensors):
            lo, hi = checksums[2 * i], checksums[2 * i + 1]
            assert f"{hi:016x}{lo:016x}" == cs(np.asarray(t.data)).hex(), t.name
        assert set(value(f"{a}.header_pad")) == {" "}
        del t


def test_every_tensor_decodes_consistently_with_dequant_fp4(result):
    with checks.gguf_reader(result / CODED) as reader:
        for t in reader.tensors:
            n, k = _nk(t.name)
            pages = np.asarray(t.data)
            got_w, got_s = coded_decode.to_checkpoint(pages, n, k)
            ref = coded_decode.plus_zero(quant.dequant_fp4(got_w, got_s))
            assert np.array_equal(coded_decode.to_values(pages, n, k).view(np.uint32), ref.view(np.uint32)), t.name
        del t, pages


# --- verify


def test_quick_and_full_check_pass_and_cover_every_coded_pack_tensor(result, base):
    shape = _shape()
    verify.quick_check(result, shape=shape)
    report = verify.full_check(result, shape=shape, threads=4)
    with checks.gguf_reader(result / "device-pack.gguf") as pack, checks.gguf_reader(result / "engram.gguf") as engram:
        tensors = len(pack.tensors) + len(engram.tensors)
    assert (report.files, report.tensors) == (4, tensors + N_TENSORS)


@pytest.fixture(scope="module")
def pristine(result) -> dict:
    return {name: (result / name).read_bytes() for name in (CODED, MANIFEST)}


# ~17 MiB: one writable copy of the Coded Pack for the module, D most of it; each test's changes are undone in place.
@pytest.fixture(scope="module")
def writable_dir(result, tmp_path_factory) -> Path:
    return _link_dir(tmp_path_factory.mktemp("coded-writable") / "model", result, copy=(CODED, MANIFEST))


@pytest.fixture
def writable(writable_dir, pristine, result):
    """result's directory with its own writable Coded Pack and manifest, restored after the test."""
    yield writable_dir
    for name, want in pristine.items():
        path = writable_dir / name
        restore_blocks(path, want)
        assert cs_file(path) == cs(want), f"{name} not restored"


def _flip(path: Path, offset: int) -> None:
    with open(path, "r+b") as f:
        f.seek(offset)
        b = f.read(1)
        f.seek(offset)
        f.write(bytes([b[0] ^ 0xFF]))


def test_a_flipped_payload_byte_fails_the_full_check_naming_file_and_tensor(writable):
    with checks.gguf_reader(writable / CODED) as r:
        offset, name = int(r.tensors[7].data_offset), r.tensors[7].name
    _flip(writable / CODED, offset + 100)
    verify.quick_check(writable, shape=_shape())
    with checks.raised(verify.VerifyError) as e:
        verify.full_check(writable, shape=_shape(), threads=2)
    assert (e.value.file, e.value.tensor) == (CODED, name)


def test_a_flipped_header_byte_fails_the_quick_check_naming_the_file(writable):
    _flip(writable / CODED, D - 10)  # in the filler
    with checks.raised(verify.VerifyError, match="checksum") as e:
        verify.quick_check(writable, shape=_shape())
    assert (e.value.file, e.value.tensor) == (CODED, None)


def test_a_wrong_size_fails_the_quick_check_naming_the_file(writable):
    os.truncate(writable / CODED, (writable / CODED).stat().st_size - 4096)
    with checks.raised(verify.VerifyError, match="size") as e:
        verify.quick_check(writable, shape=_shape())
    assert e.value.file == CODED


def test_tensors_beyond_the_expert_matrices_fail_the_quick_check_naming_the_file(writable):
    # expert.layers one less: the last layer's matrices are then tensors beyond the expert matrices (§ Coded Pack: the
    # Routed Experts "and nothing else"). The manifest's header checksum follows, so only that rule can fail.
    with checks.gguf_reader(writable / CODED, "r+") as r:
        field = r.get_field("ttiom-coded.expert.layers")
        field.parts[field.data[0]][0] = SHAPE.layers - 1
        r.data.flush()
        del field
    m = json.loads((writable / MANIFEST).read_text())
    m["files"][-1]["checksum"] = cs_file(writable / CODED, 0, D).hex()
    (writable / MANIFEST).write_text(json.dumps(m))
    with checks.raised(verify.VerifyError, match="nothing else") as e:
        verify.quick_check(writable, shape=_shape())
    assert e.value.file == CODED


def test_a_coded_pack_of_another_model_fails_the_same_model_check(writable):
    # a source both entries list, at another size in the Coded Pack's
    m = json.loads((writable / MANIFEST).read_text())
    source = m["files"][-1]["sources"][0]
    pack = next(
        s for f in m["files"] if f["role"] == "device-pack" for s in f["sources"] if s["name"] == source["name"]
    )
    size = source["size"]
    source["size"] += 1
    (writable / MANIFEST).write_text(json.dumps(m))
    with checks.raised(verify.VerifyError, match="another model") as e:
        verify.quick_check(writable, shape=_shape())
    assert e.value.file == CODED
    for part in (MANIFEST, source["name"], f"{size + 1} B", f"lists it at {pack['size']} B"):
        assert part in str(e.value), part


def test_a_coded_pack_source_the_device_pack_does_not_list_passes_the_same_model_check(writable):
    # an expert-only checkpoint shard: only the Coded Pack reads it (docs/formats.md § Coded Pack, Keys)
    m = json.loads((writable / MANIFEST).read_text())
    sources = m["files"][-1]["sources"]
    sources.append({**sources[0], "name": "model-00099-of-00099.safetensors", "size": 1})
    (writable / MANIFEST).write_text(json.dumps(m))
    verify.quick_check(writable, shape=_shape())
