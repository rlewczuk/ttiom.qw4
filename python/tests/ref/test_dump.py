# SPDX-License-Identifier: Apache-2.0
import json
import re
import struct
import subprocess
from pathlib import Path

import torch

from ttiom.ref import dump

from . import ref_dump_sample

REPO = Path(__file__).resolve().parents[3]
SAMPLE = REPO / "test" / "data" / "ref_dump_sample.safetensors"


def test_commit_is_the_checkout_head_or_unknown_outside_git(monkeypatch, tmp_path):
    if (REPO / ".git").exists():
        assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", dump.commit())
    else:
        assert dump.commit() == "unknown"

    # Enclosing git repo at tmp_path must never hijack a git-less Mirror inside it.
    outer = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    (tmp_path / "outer.txt").write_text("outer\n")
    for args in (["init", "-q"], ["add", "outer.txt"], ["commit", "-qm", "outer"]):
        subprocess.run([*outer, *args], check=True, capture_output=True)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    monkeypatch.setattr(dump, "_REPO", mirror)
    assert dump.commit() == "unknown"

    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    (repo / "f.txt").write_text("clean\n")
    for args in (["init", "-q"], ["add", "f.txt"], ["commit", "-qm", "init"]):
        subprocess.run([*git, *args], check=True, capture_output=True)
    monkeypatch.setattr(dump, "_REPO", repo)
    assert re.fullmatch(r"[0-9a-f]{40}", dump.commit())
    (repo / "f.txt").write_text("dirty\n")
    assert re.fullmatch(r"[0-9a-f]{40}-dirty", dump.commit())


def _header(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    return json.loads(raw[8 : 8 + n]), raw[8 + n :]


def test_the_committed_sample_holds_the_sample_and_main_reproduces_it(tmp_path):
    assert SAMPLE.stat().st_size <= 65536
    tensors, metadata = dump.read(SAMPLE)
    assert metadata == ref_dump_sample.METADATA
    assert tensors.keys() == ref_dump_sample.TENSORS.keys()
    for name, expected in ref_dump_sample.TENSORS.items():
        assert tensors[name].dtype == expected.dtype, name
        assert torch.equal(tensors[name], expected), name

    # safetensors writes __metadata__ in hash order, so the header is compared parsed, the data byte for byte
    ref_dump_sample.main(tmp_path / "s.safetensors")
    assert _header(tmp_path / "s.safetensors") == _header(SAMPLE)


def test_write_gives_the_same_bytes_for_the_same_tensors_and_metadata(tmp_path):
    # safetensors writes __metadata__ in hash order, which changes between processes and calls; write sorts it
    tensors = {"x": torch.arange(6, dtype=torch.float32), "c": torch.zeros(2, 3, dtype=torch.uint8)}
    metadata = {k: f"value {k}" for k in ("variant", "block", "seed", "source", "n_random", "a", "z")}
    for name in ("a", "b", "c"):
        dump.write(tmp_path / f"{name}.safetensors", tensors, metadata)
    raw = (tmp_path / "a.safetensors").read_bytes()
    assert raw == (tmp_path / "b.safetensors").read_bytes() == (tmp_path / "c.safetensors").read_bytes()
    header, _ = _header(tmp_path / "a.safetensors")
    assert list(header["__metadata__"]) == sorted(metadata)
    got, meta = dump.read(tmp_path / "a.safetensors")
    assert meta == metadata and all(torch.equal(got[k], v) for k, v in tensors.items())
