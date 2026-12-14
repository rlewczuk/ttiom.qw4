# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.pack on the mini Qwen4 sources. Expected values come from independent sources: raw bytes through
safetensors.safe_open for BF16, orientations transposed here, tile byte offsets computed here from docs/formats.md §
Tile byte layout."""

import dataclasses
import filecmp
import inspect
import json
import os
import random
import re
import shutil
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import gguf
import numpy as np
import pytest
import torch
from safetensors import safe_open

from ttiom.convert import gguf as ttgguf
from ttiom.convert import pack, testing
from ttiom.convert import plan as plan_mod
from ttiom.convert.gguf import cs, lohi
from ttiom.convert.plan import PACK_ARCH, PACK_D, ROW_MAJOR, Format, Orientation
from ttiom.convert.rules import PREFIX, RULES, transform_of
from ttiom.convert.sources import Checkpoint
from ttiom.convert.tiles import from_faces, from_tiles

from . import checks

CHECKSUM_KEY = "ttiom-pack.tensor.checksum"


def test_interface():
    assert pack.CHUNK_BUDGET == 64 << 20
    params = {
        "write_header": ["path", "plan"],
        "payload": ["entry", "checkpoint", "budget", "stored"],
        "write_tensor": ["path", "entry", "checkpoint", "budget", "stored"],
        "patch_checksums": ["path", "plan", "digests"],
    }
    for name, want in params.items():
        sig = inspect.signature(getattr(pack, name))
        assert list(sig.parameters) == want, name
        if "budget" in want:
            assert sig.parameters["budget"].default == pack.CHUNK_BUDGET


# --- header and checksum patch


# 16 MiB written: a Pack header is D bytes by the format (docs/formats.md), and write_header is the code under test.
@pytest.fixture(scope="module")
def header(pack_plan, tmp_path_factory):
    path = tmp_path_factory.mktemp("header") / "device-pack.gguf"
    path.write_bytes(b"stale bytes, longer than nothing")
    pack.write_header(path, pack_plan)
    return path


def _fields(reader: gguf.GGUFReader) -> dict:
    return {name: field for name, field in reader.fields.items() if not name.startswith("GGUF.")}


def _value(field: gguf.ReaderField):
    value = field.contents()
    return list(value) if isinstance(value, list) else value


def test_header_opens(header, pack_plan):
    with checks.gguf_reader(header) as reader:
        assert reader.data_offset == 16_777_216 == PACK_D
        fields = _fields(reader)
        names = list(fields)
        assert names[:2] == ["general.architecture", "general.alignment"]
        assert _value(fields["general.architecture"]) == "ttiom-pack"
        assert _value(fields["general.alignment"]) == 4096
        assert names[-1] == "ttiom-pack.header_pad"
        assert set(_value(fields["ttiom-pack.header_pad"])) == {" "}
        kvs = pack_plan.pack_kvs
        assert names[2:-1] == [kv[0] for kv in kvs]
        for key, vtype, value, *sub in kvs:
            field = fields[key]
            assert field.types[0] == vtype, key
            if sub:
                assert field.types[1] == sub[0], key
            assert _value(field) == (list(value) if isinstance(value, list) else value), key
        assert all(v == 0 for v in _value(fields[CHECKSUM_KEY]))
        del fields, field


def test_header_tensor_infos(header, pack_plan):
    with checks.gguf_reader(header) as reader:
        assert len(reader.tensors) == len(pack_plan.pack)
        for t, e in zip(reader.tensors, pack_plan.pack, strict=True):
            assert t.name == e.name
            assert t.tensor_type == gguf.GGMLQuantizationType.I8
            assert tuple(int(x) for x in t.shape) == tuple(e.ne)
            assert int(t.data_offset) == e.offset
            assert int(t.n_bytes) == e.bytes
            assert e.offset % 4096 == 0
        del t
    last = pack_plan.pack[-1]
    assert os.path.getsize(header) == pack_plan.pack_bytes == last.offset + -(-last.bytes // 4096) * 4096


def test_header_is_sparse_zeros_after_d(header, pack_plan):
    with open(header, "rb") as f:
        f.seek(PACK_D)
        rest = f.read()
    assert len(rest) == pack_plan.pack_bytes - PACK_D
    assert rest.count(0) == len(rest)


def test_patch_checksums(pack_plan, header, tmp_path):
    path = testing.hollow_copy(header, tmp_path / "device-pack.gguf", PACK_ARCH)
    digests = {e.name: cs(e.name.encode()) for e in pack_plan.pack}
    pack.patch_checksums(path, pack_plan, digests)
    got = _value(gguf.GGUFReader(path).fields[CHECKSUM_KEY])
    assert got == [v for e in pack_plan.pack for v in lohi(digests[e.name])]


def test_patch_checksums_names(pack_plan, header, tmp_path):
    path = testing.hollow_copy(header, tmp_path / "device-pack.gguf", PACK_ARCH)
    digests = {e.name: bytes(16) for e in pack_plan.pack}
    missing = dict(digests)
    del missing[pack_plan.pack[3].name]
    with pytest.raises(ValueError, match=pack_plan.pack[3].name.replace(".", r"\.")):
        pack.patch_checksums(path, pack_plan, missing)
    with pytest.raises(ValueError, match="no.such"):
        pack.patch_checksums(path, pack_plan, {**digests, "no.such": bytes(16)})
    assert filecmp.cmp(path, testing.hollow_copy(header, tmp_path / "unchanged.gguf", PACK_ARCH), shallow=False)


# --- payload values against the oracles

TILE_BYTES = {Format.bf16: 2048, Format.fp32: 4096}
BITS = {Format.bf16: np.dtype("<u2"), Format.fp32: np.dtype("<u4")}
NEG_ZERO = {Format.bf16: 0x8000, Format.fp32: 0x80000000}


@pytest.fixture(scope="module")
def checkpoint(mini_checkpoint):
    return Checkpoint(mini_checkpoint, RULES.metadata)


@pytest.fixture(scope="module")
def sources(mini_checkpoint, mini_expert_stats):
    return RULES.open(Checkpoint(mini_checkpoint, RULES.metadata), {"expert-stats": mini_expert_stats})


def write_pack(path, plan, src, order, threads=1) -> dict[str, bytes]:
    pack.write_header(path, plan)
    with ThreadPoolExecutor(threads) as pool:
        written = pool.map(
            lambda e: pack.write_tensor(path, e, src.checkpoint, stored=RULES.stored(src, e)),
            order,
        )
        digests = dict(zip((e.name for e in order), written, strict=True))
    pack.patch_checksums(path, plan, digests)
    return digests


PINNED_CONVERTER = "ttiom-convert 0.0.0+gtesting"


@pytest.fixture(scope="module")
def pack_plan(mini_checkpoint, sources, mini_profile):
    """The mini Qwen4 plan with dense_bf16=True and a fixed converter string."""
    with pytest.MonkeyPatch.context() as m, testing.pinned(mini_checkpoint):
        m.setattr(plan_mod, "converter", lambda: PINNED_CONVERTER)
        return plan_mod.make_plan(RULES, sources, profile=mini_profile, dense_bf16=True)


@pytest.fixture(scope="module")
def mini_pack(pack_plan, sources, cached_dir):
    def write(out):
        order = list(pack_plan.pack)
        random.Random(3).shuffle(order)
        digests = write_pack(out / "device-pack.gguf", pack_plan, sources, order, threads=4)
        (out / "digests.json").write_text(json.dumps({name: d.hex() for name, d in digests.items()}))

    root = cached_dir("mini_pack_qwen4", write)
    digests = json.loads((root / "digests.json").read_text())
    return root / "device-pack.gguf", {name: bytes.fromhex(d) for name, d in digests.items()}


@pytest.fixture(scope="module")
def payloads(mini_pack, pack_plan):
    data = np.fromfile(mini_pack[0], np.uint8)
    return {e.name: data[e.offset : e.offset + e.bytes] for e in pack_plan.pack}


def source_tensor(checkpoint, name: str) -> torch.Tensor:
    with safe_open(checkpoint.dir / checkpoint.tensors[name].file, framework="pt") as f:
        return f.get_tensor(name)


def is_direct(entry) -> bool:
    return transform_of(entry.sources[0]) is None


def expected(checkpoint, entry) -> np.ndarray:
    """The stored [B, R, C] of a non-transformed entry from the oracles: bits for bf16 and fp32, -0 as +0."""
    w = source_tensor(checkpoint, entry.sources[0])
    dtype = checkpoint.tensors[entry.sources[0]].dtype
    if dtype == "BF16":
        v = w.view(torch.int16).numpy().view(np.uint16)
    elif dtype == "F32":
        v = w.view(torch.int32).numpy().view(np.uint32)
    else:
        raise AssertionError(f"{entry.name}: {dtype}")
    v = v.reshape(1, -1) if v.ndim == 1 else v
    b = entry.shape[0]
    v = v.reshape(b, v.shape[0] // b, v.shape[1])
    if entry.orientation == Orientation.kn:
        v = v.transpose(0, 2, 1)
    v = v.copy()
    v[v == NEG_ZERO[entry.format]] = 0
    assert v.shape == entry.shape
    return v


def unpacked(entry, data: np.ndarray) -> np.ndarray:
    """A bf16 or fp32 tile payload as the padded [B, R, C] of bits, through BFP's face and tile inverses."""
    bits = data.view(BITS[entry.format]).reshape(-1, 1024)
    return from_tiles(from_faces(bits), entry.padded_shape)


def check_tiled(entry, data: np.ndarray, want: np.ndarray) -> None:
    assert data.dtype == np.uint8 and data.size == entry.bytes, entry.name
    got = unpacked(entry, data)
    _, r, c = entry.shape
    np.testing.assert_array_equal(got[:, :r, :c], want, err_msg=entry.name)
    padding = got.copy()
    padding[:, :r, :c] = 0
    assert not padding.any(), f"{entry.name}: padding not zero"


def direct_entries(plan, *, orientation=None):
    out = []
    for e in plan.pack:
        if e.tile == ROW_MAJOR or not is_direct(e):
            continue
        if orientation is not None and e.orientation != orientation:
            continue
        out.append(e)
    return out


def test_bf16_nk(payloads, pack_plan, checkpoint):
    entries = direct_entries(pack_plan, orientation=Orientation.nk)
    names = {e.name for e in entries}
    assert {
        "layers.0.linear_attn.A_log",
        "layers.0.linear_attn.norm.weight",
        "hyper_connection_mixer.hc_norm.weight",
    } <= names
    for e in entries:
        check_tiled(e, payloads[e.name], expected(checkpoint, e))


def test_one_d_is_row_zero(payloads, pack_plan, checkpoint):
    one_d = [e for e in pack_plan.pack if is_direct(e) and len(checkpoint.tensors[e.sources[0]].shape) == 1]
    assert one_d
    for e in one_d:
        assert e.shape[:2] == (1, 1)
        got = unpacked(e, payloads[e.name])
        raw = source_tensor(checkpoint, e.sources[0])
        bits = raw.view(torch.int16 if e.format == Format.bf16 else torch.int32).numpy().view(BITS[e.format])
        np.testing.assert_array_equal(got[0, 0, : e.shape[2]], bits)
        assert not got[0, 1:].any() and not got[0, 0, e.shape[2] :].any()


def test_tile_byte_layout(payloads, pack_plan, checkpoint):
    """docs/formats.md § Tile byte layout: element (r, c) at t·tb + es·m, with t, f, fr, fc and m computed here."""
    rng = np.random.default_rng(7)
    entries = [e for e in pack_plan.pack if is_direct(e) and e.format in BITS and e.tile != ROW_MAJOR]
    for e in entries:
        data, want = payloads[e.name], expected(checkpoint, e)
        b_, r_, c_ = e.shape
        rt, ct = e.padded_shape[1] // 32, e.padded_shape[2] // 32
        tb, es = TILE_BYTES[e.format], BITS[e.format].itemsize
        b, r, c = (rng.integers(n, size=100) for n in (b_, r_, c_))
        t = (r // 32) * ct + c // 32
        i, j = r % 32, c % 32
        f = 2 * (i // 16) + j // 16
        m = 256 * f + 16 * (i % 16) + j % 16
        at = b * rt * ct * tb + t * tb + es * m
        got = data[at[:, None] + np.arange(es)].copy().view(BITS[e.format])[:, 0]
        np.testing.assert_array_equal(got, want[b, r, c], err_msg=e.name)


def test_embed_row_major(payloads, pack_plan, checkpoint):
    (e,) = [e for e in pack_plan.pack if e.tile == ROW_MAJOR]
    assert e.name == "embed.weight"
    raw = source_tensor(checkpoint, e.sources[0]).view(torch.int16).numpy().tobytes()
    assert payloads[e.name].tobytes() == raw


def test_bf16_kn(payloads, pack_plan, checkpoint):
    entries = direct_entries(pack_plan, orientation=Orientation.kn)
    names = {e.name for e in entries}
    assert {"lm_head.weight", "layers.0.mlp.gate.weight", "layers.0.linear_attn.in_proj_qkv.weight"} <= names
    for e in entries:
        check_tiled(e, payloads[e.name], expected(checkpoint, e))


# --- bad values, written into a copy of the mini checkpoint: one tensor per case

# checkpoint tensor name -> (source row, source column, bytes written there, stored (b, r, c) of the first bad element)
PATCHES = {
    f"{PREFIX}layers.0.mlp.gate.weight": (2, 10, 0x8000, (0, 10, 2)),  # BF16 -0, kn
    f"{PREFIX}layers.0.linear_attn.norm.weight": (0, 7, 0x7FC0, (0, 0, 7)),  # BF16 NaN, 1-D
    "lm_head.weight": (200, 33, 0x7F80, (0, 33, 200)),  # BF16 Inf, kn
}
NEG_ZEROS = [f"{PREFIX}layers.0.mlp.gate.weight"]
RAISES = [name for name in PATCHES if name not in NEG_ZEROS]


@pytest.fixture(scope="module")
def bad(mini_checkpoint, pack_plan, tmp_path_factory):
    root = tmp_path_factory.mktemp("bad")
    shutil.copytree(mini_checkpoint, root / "checkpoint", copy_function=os.symlink)
    good = Checkpoint(mini_checkpoint, RULES.metadata)
    for file in {good.tensors[name].file for name in PATCHES}:
        (root / "checkpoint" / file).unlink()
        shutil.copyfile(mini_checkpoint / file, root / "checkpoint" / file)
    for name, (row, col, value, _) in PATCHES.items():
        info = good.tensors[name]
        itemsize = info.nbytes // np.prod(info.shape)
        cols = info.shape[-1] if len(info.shape) > 1 else info.shape[0]
        with open(root / "checkpoint" / info.file, "r+b") as f:
            f.seek(info.offset + (row * cols + col) * itemsize)
            f.write(int(value).to_bytes(itemsize, "little"))
    path = root / "device-pack.gguf"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ttgguf, "write_header", testing.write_hollow_header)
        pack.write_header(path, pack_plan)
    return Checkpoint(root / "checkpoint", RULES.metadata), path


def entry_of(plan, source_name):
    return next(e for e in plan.pack if e.sources[0] == source_name)


@pytest.mark.parametrize("name", NEG_ZEROS)
def test_negative_zero_becomes_zero(name, pack_plan, bad, checkpoint):
    ck, _ = bad
    e = entry_of(pack_plan, name)
    got = unpacked(e, np.concatenate(list(pack.payload(e, ck))))
    b, r, c = PATCHES[name][3]
    assert got[b, r, c] == 0
    want = expected(checkpoint, e)
    want[b, r, c] = 0
    _, rr, cc = e.shape
    np.testing.assert_array_equal(got[:, :rr, :cc], want)


@pytest.mark.parametrize("name", RAISES)
def test_bad_value_raises(name, pack_plan, bad):
    ck, path = bad
    e = entry_of(pack_plan, name)
    stored = ", ".join(str(x) for x in PATCHES[name][3])
    with pytest.raises(ValueError, match=rf"^{re.escape(e.name)}: .*\({stored}\)"):
        pack.write_tensor(path, e, ck)


def test_shape_mismatch_raises(pack_plan, checkpoint):
    e = next(e for e in pack_plan.pack if e.name == "lm_head.weight")
    b, r, c = e.shape
    for shape in ((b, r + 32, c), (2, r // 2, c), (b, c, r)):
        with pytest.raises(ValueError, match=re.escape(e.name)):
            list(pack.payload(dataclasses.replace(e, shape=shape), checkpoint))


def test_other_dtype_raises(pack_plan, checkpoint):
    e = next(e for e in pack_plan.pack if e.name == "lm_head.weight")
    odd = dataclasses.replace(e, sources=(f"{PREFIX}layers.1.ple.ple_embedding.layer_multipliers",))
    with pytest.raises(ValueError, match=r"lm_head\.weight: .*I64"):
        list(pack.payload(odd, checkpoint))


# --- the whole mini Pack


def test_mini_pack_reader(mini_pack, pack_plan):
    path, digests = mini_pack
    with checks.gguf_reader(path) as reader:
        assert reader.data_offset == 16_777_216
        fields = _fields(reader)
        assert list(fields) == [
            "general.architecture",
            "general.alignment",
            *(kv[0] for kv in pack_plan.pack_kvs),
            "ttiom-pack.header_pad",
        ]
        for key, vtype, value, *sub in pack_plan.pack_kvs:
            assert fields[key].types == [vtype, *sub], key
            if key == CHECKSUM_KEY:
                value = [v for e in pack_plan.pack for v in lohi(digests[e.name])]
            assert _value(fields[key]) == value, key
        assert len(reader.tensors) == len(pack_plan.pack)
        for t, e in zip(reader.tensors, pack_plan.pack, strict=True):
            assert (t.name, t.tensor_type, tuple(int(x) for x in t.shape)) == (
                e.name,
                gguf.GGMLQuantizationType.I8,
                e.ne,
            )
            assert (int(t.data_offset), int(t.n_bytes)) == (e.offset, e.bytes)
            assert e.offset % 4096 == 0
        del fields, t
    assert os.path.getsize(path) == pack_plan.pack_bytes


def test_mini_pack_padding_and_digests(mini_pack, pack_plan):
    path, digests = mini_pack
    data = np.fromfile(path, np.uint8)
    ends = [e.offset for e in pack_plan.pack[1:]] + [pack_plan.pack_bytes]
    for e, end in zip(pack_plan.pack, ends, strict=True):
        assert not data[e.offset + e.bytes : end].any(), f"{e.name}: padding not zero"
        assert digests[e.name] == cs(data[e.offset : e.offset + e.bytes]), e.name
    assert any(end > e.offset + e.bytes for e, end in zip(pack_plan.pack, ends, strict=True))


def test_a_tensor_written_alone_gives_the_bytes_and_digest_of_the_shuffled_threaded_pack(
    mini_pack, pack_plan, sources, tmp_path
):
    path, digests = mini_pack
    again = tmp_path / "device-pack.gguf"
    pack.write_header(again, pack_plan)
    picks = [
        pack_plan.pack[0],
        next(e for e in pack_plan.pack if e.name == "layers.0.linear_attn.in_proj_qkv.weight"),
        next(e for e in pack_plan.pack if e.name == "lm_head.weight"),
    ]
    with open(path, "rb") as reference, open(again, "rb") as written:
        for e in picks:
            assert pack.write_tensor(again, e, sources.checkpoint, stored=RULES.stored(sources, e)) == digests[e.name]
            reference.seek(e.offset)
            written.seek(e.offset)
            assert written.read(e.bytes) == reference.read(e.bytes), e.name


def test_write_tensor_needs_the_file(pack_plan, checkpoint, tmp_path):
    with pytest.raises(FileNotFoundError):
        pack.write_tensor(tmp_path / "none.gguf", pack_plan.pack[0], checkpoint)


# --- chunks and memory


def row_bytes(e) -> int:
    """The bytes of one tile row (Ct·tb), or of one row for row-major."""
    if e.tile == ROW_MAJOR:
        return e.shape[2] * BITS[e.format].itemsize
    return e.padded_shape[2] // 32 * TILE_BYTES[e.format]


def test_chunks_at_budget_one(payloads, pack_plan, checkpoint):
    for e in pack_plan.pack:
        if not is_direct(e):
            continue
        chunks = list(pack.payload(e, checkpoint, budget=1))
        rows = e.shape[1] if e.tile == ROW_MAJOR else e.padded_shape[1] // 32
        assert len(chunks) == e.shape[0] * rows, e.name
        if rows > 1:
            assert len(chunks) > 1, e.name
        assert all(c.dtype == np.uint8 and c.ndim == 1 and c.size == row_bytes(e) for c in chunks), e.name
        np.testing.assert_array_equal(np.concatenate(chunks), payloads[e.name], err_msg=e.name)


def bound(e, checkpoint, budget: int) -> int:
    """8 · M, M the largest of the budget, the fp32 bytes of one tile row and the fp32 bytes of 32 source rows."""
    info = checkpoint.tensors[e.sources[0]]
    k = info.shape[-1]
    m = max(budget, 32 * e.padded_shape[2] * 4, 32 * k * 4)
    return 8 * m


def traced_peak(e, checkpoint, budget: int) -> int:
    """tracemalloc's peak while draining payload, the chunks dropped as they come."""
    tracemalloc.start()
    try:
        for chunk in pack.payload(e, checkpoint, budget):
            del chunk
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_memory_bound(pack_plan, checkpoint):
    budget = 64 << 10
    head = next(e for e in pack_plan.pack if e.name == "lm_head.weight")
    largest = max(direct_entries(pack_plan, orientation=Orientation.kn), key=lambda e: e.bytes)
    for _ in pack.payload(head, checkpoint, budget):  # untraced first: one-off interning is not the payload's
        pass
    for e in (head, largest):
        peak, limit = traced_peak(e, checkpoint, budget), bound(e, checkpoint, budget)
        assert peak <= limit, f"{e.name}: peak {peak} B over {limit} B"
