# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.sources on the mini Qwen4 checkpoint, against safetensors' own reader."""

import json
import os
import pickle
import struct

import numpy as np
import pytest
import torch
from safetensors import safe_open

from ttiom.convert.rules import CHECKPOINT_METADATA
from ttiom.convert.sources import Checkpoint, SourceError

from .source_files import fds_on as _fds_on
from .source_files import linked_copy as _linked_copy
from .source_files import replace as _replace
from .source_files import stored_bytes as _stored_bytes

PREFIX = "model.language_model."


@pytest.fixture(scope="module")
def checkpoint(mini_checkpoint):
    return Checkpoint(mini_checkpoint, CHECKPOINT_METADATA)


def test_checkpoint_index_matches_safetensors(mini_checkpoint, checkpoint):
    index = json.loads((mini_checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    assert checkpoint.dir == mini_checkpoint
    assert checkpoint.files == sorted(set(index.values())) and checkpoint.files[0] == "model-00001-of-00002.safetensors"
    assert set(checkpoint.tensors) == set(index)
    for shard in checkpoint.files:
        with safe_open(mini_checkpoint / shard, "pt") as f:
            for name in f.keys():
                info = checkpoint.tensors[name]
                assert info.file == shard
                assert (info.dtype, list(info.shape)) == (f.get_slice(name).get_dtype(), f.get_slice(name).get_shape())
                stored = f.get_tensor(name).view(torch.uint8).numpy()
                assert info.nbytes == stored.nbytes
                got = checkpoint.read(name)
                assert got.dtype == np.uint8 and got.shape == stored.shape, name
                np.testing.assert_array_equal(got, stored)
                with open(mini_checkpoint / shard, "rb") as raw:
                    raw.seek(info.offset)
                    assert raw.read(info.nbytes) == stored.tobytes()


def test_checkpoint_reads_rows(mini_checkpoint, checkpoint):
    rng = np.random.default_rng(3)
    names = [
        f"{PREFIX}embed_tokens.weight",
        "lm_head.weight",
        f"{PREFIX}layers.0.linear_attn.in_proj_qkv.weight",
        f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        f"{PREFIX}layers.3.self_attn.q_proj.weight",
        f"{PREFIX}layers.0.mlp.shared_expert.gate_proj.weight",
    ]
    cases = 0
    for name in names:
        stored = _stored_bytes(mini_checkpoint, checkpoint.tensors[name].file, name)
        n = stored.shape[0]
        ranges = [range(0, n), range(n, n), range(n - 1, n)]
        ranges += [range(a, b) for a, b in np.sort(rng.integers(0, n + 1, (3, 2)), axis=1)]
        for rows in ranges:
            np.testing.assert_array_equal(checkpoint.read(name, rows=rows), stored[rows.start : rows.stop])
            cases += 1
    assert cases >= 20


@pytest.mark.parametrize(
    "name, rows",
    [
        (f"{PREFIX}layers.0.linear_attn.in_proj_qkv.weight", range(0, 4, 2)),
        (f"{PREFIX}layers.0.mlp.shared_expert.gate_proj.weight", range(0, 65)),
        (f"{PREFIX}layers.0.linear_attn.in_proj_qkv.weight", range(-1, 3)),
        (f"{PREFIX}layers.0.linear_attn.in_proj_qkv.weight", range(5, 3)),
        (f"{PREFIX}layers.0.linear_attn.in_proj_qkv.weight", [0, 1]),
        (f"{PREFIX}layers.0.linear_attn.A_log", range(0, 1)),
    ],
)
def test_checkpoint_rejects_bad_rows(checkpoint, name, rows):
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        checkpoint.read(name, rows=rows)


@pytest.fixture(scope="module")
def stacked(tmp_path_factory):
    """A one-shard checkpoint with a stacked 3-D BF16 tensor [E, 2I, K] and a 4-D one, as Qwen's experts store them."""
    from safetensors.torch import load_file, save_file

    d = tmp_path_factory.mktemp("stacked")
    g = torch.Generator().manual_seed(5)
    t = {"gate_up": torch.randn(3, 8, 6, generator=g).bfloat16(), "four": torch.randn(2, 3, 4, 5, generator=g)}
    save_file(t, d / "model.safetensors")
    (d / Checkpoint.INDEX).write_text(json.dumps({"weight_map": dict.fromkeys(t, "model.safetensors")}))
    return Checkpoint(d, (Checkpoint.INDEX,)), load_file(d / "model.safetensors")


def _bytes(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().view(torch.uint8).numpy()


def test_checkpoint_reads_rows_at_leading_indices(stacked):
    checkpoint, ref = stacked
    gate_up, four = ref["gate_up"], ref["four"]
    for e in range(3):
        np.testing.assert_array_equal(checkpoint.read("gate_up", at=(e,)), _bytes(gate_up[e]))
        for rows in (range(0, 4), range(4, 8), range(2, 2), range(0, 8)):
            got = checkpoint.read("gate_up", rows=rows, at=(e,))
            np.testing.assert_array_equal(got, _bytes(gate_up[e, rows.start : rows.stop]))
    np.testing.assert_array_equal(checkpoint.read("four", rows=range(1, 3), at=(1, 2)), _bytes(four[1, 2, 1:3]))
    np.testing.assert_array_equal(checkpoint.read("four", at=(1,)), _bytes(four[1]))
    np.testing.assert_array_equal(checkpoint.read("four", rows=range(1, 2)), _bytes(four[1:2]))


@pytest.mark.parametrize(
    "name, rows, at",
    [
        ("gate_up", None, (3,)),
        ("gate_up", None, (-1,)),
        ("gate_up", None, (0, 1)),  # rows would be over the last dimension
        ("gate_up", None, (0, 1, 2)),
        ("gate_up", range(0, 9), (0,)),
        ("four", range(0, 2), (2,)),
    ],
)
def test_checkpoint_rejects_bad_leading_indices(stacked, name, rows, at):
    with pytest.raises(ValueError, match=name):
        stacked[0].read(name, rows=rows, at=at)


def test_checkpoint_metadata(mini_checkpoint, checkpoint):
    assert checkpoint.text("config.json") == (mini_checkpoint / "config.json").read_text(encoding="utf-8")
    names = [*CHECKPOINT_METADATA, *checkpoint.files]
    expected = [(n, (s := os.stat(mini_checkpoint / n)).st_size, s.st_mtime_ns) for n in names]
    assert list(checkpoint.stat()) == expected


def _edit_index(root, fn):
    path = root / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    fn(index["weight_map"])
    _replace(path, json.dumps(index))


def test_checkpoint_name_missing_from_shard(mini_checkpoint, tmp_path):
    root = _linked_copy(mini_checkpoint, tmp_path / "c")
    _edit_index(root, lambda m: m.update({"layers.0.bogus.weight": "model-00002-of-00002.safetensors"}))
    with pytest.raises(SourceError, match=r"layers\.0\.bogus\.weight"):
        Checkpoint(root)


def test_checkpoint_name_missing_from_index(mini_checkpoint, tmp_path):
    root = _linked_copy(mini_checkpoint, tmp_path / "c")
    name = f"{PREFIX}layers.0.linear_attn.A_log"
    _edit_index(root, lambda m: m.pop(name))
    with pytest.raises(SourceError, match=name.replace(".", r"\.")):
        Checkpoint(root)


def test_checkpoint_name_in_another_shard(mini_checkpoint, tmp_path):
    root = _linked_copy(mini_checkpoint, tmp_path / "c")
    name = f"{PREFIX}layers.0.linear_attn.A_log"
    _edit_index(root, lambda m: m.update({name: "model-00001-of-00002.safetensors"}))
    with pytest.raises(SourceError, match=name.replace(".", r"\.")):
        Checkpoint(root)


def test_checkpoint_byte_range_does_not_match_shape(mini_checkpoint, checkpoint, tmp_path):
    root = _linked_copy(mini_checkpoint, tmp_path / "c")
    name = f"{PREFIX}layers.0.linear_attn.A_log"
    shard = root / checkpoint.tensors[name].file
    data = shard.read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    header = data[8 : 8 + length].decode()
    entry = header.index(f'"{name}"')
    shape = header.index('"shape":[4]', entry)
    patched = header[:shape] + '"shape":[5]' + header[shape + len('"shape":[5]') :]
    assert len(patched) == len(header)
    _replace(shard, data[:8] + patched.encode() + data[8 + length :])
    with pytest.raises(SourceError, match=name.replace(".", r"\.")):
        Checkpoint(root)


def test_checkpoint_short_file_raises(mini_checkpoint, checkpoint, tmp_path):
    root = _linked_copy(mini_checkpoint, tmp_path / "c")
    last = sorted(checkpoint.tensors.items(), key=lambda kv: kv[1].offset)
    name, info = next((n, i) for n, i in reversed(last) if i.file == checkpoint.files[0])
    shard = root / info.file
    _replace(shard, shard.read_bytes()[: info.offset + info.nbytes - 1])
    with pytest.raises(SourceError, match=name.replace(".", r"\.")):
        Checkpoint(root).read(name)


def test_checkpoint_pickles_and_holds_no_fd(checkpoint, mini_checkpoint):
    # Only the fds on the source's own files count: other tests' garbage (GGUFReader mmaps left in reference
    # cycles) may be collected, closing their fds, while Checkpoint() runs.
    shard = os.open(mini_checkpoint / checkpoint.files[0], os.O_RDONLY)
    assert _fds_on(mini_checkpoint) == [str((mini_checkpoint / checkpoint.files[0]).resolve())]
    os.close(shard)
    assert _fds_on(mini_checkpoint) == []
    unrelated = os.pipe()  # closed during the check, as a collected GGUFReader's mmap fd may be
    fresh = Checkpoint(mini_checkpoint)
    for fd in unrelated:
        os.close(fd)
    assert _fds_on(mini_checkpoint) == []
    name = f"{PREFIX}layers.0.linear_attn.in_proj_qkv.weight"
    first = fresh.read(name, rows=range(3, 9))
    assert _fds_on(mini_checkpoint) == []
    clone = pickle.loads(pickle.dumps(fresh))
    np.testing.assert_array_equal(clone.read(name, rows=range(3, 9)), first)
    assert clone.tensors == fresh.tensors and clone.files == fresh.files
    assert _fds_on(mini_checkpoint) == []
