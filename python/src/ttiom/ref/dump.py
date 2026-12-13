# SPDX-License-Identifier: Apache-2.0
"""Deterministic safetensors dump I/O and checkout commit helper."""

import json
import subprocess
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

_REPO = Path(__file__).resolve().parents[4]


def commit() -> str:
    """HEAD of the checkout holding ttiom, with `-dirty` for uncommitted changes to tracked files; `unknown` outside
    git."""
    if not (_REPO / ".git").exists():
        return "unknown"

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(_REPO), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


def write(path: Path | str, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
    """One safetensors file; creates the parent directories. The same tensors and metadata give the same bytes:
    safetensors writes __metadata__ in hash order, so the header is rewritten with the keys sorted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = save({k: v.contiguous() for k, v in tensors.items()}, metadata=metadata)
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + n])
    if "__metadata__" in header:
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
    text = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    if len(text) > n:  # json escaped something differently from safetensors
        raise ValueError(f"{path}: the sorted header has {len(text)} bytes, safetensors' has {n}")
    with path.open("wb") as f:  # without copying the tensor bytes
        f.write(raw[:8])
        f.write(text.ljust(n))  # safetensors pads its header with spaces
        f.write(memoryview(raw)[8 + n :])


def read(path: Path | str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """({name: tensor}, metadata) of one safetensors file."""
    with safe_open(path, framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata() or {}
