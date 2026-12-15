# SPDX-License-Identifier: Apache-2.0
"""Qwen golden data: the fp32 Teacher's points per layer, captured through hooks on HF's modules, written as
write-once sets in refdata-qwen4/ (docs/REFDATA.md § Qwen golden data). `sites` holds the points and their hooks,
`plans` the sets, `capture` the calls, the recorder and the manifest, `state` the cache rebuilt from a set
(`restore`)."""

import re
import subprocess
from pathlib import Path

from ttiom_qwen4_teacher import REPO
from ttiom_qwen4_teacher.golden.state import restore  # noqa: F401

# the capture's sources: the tool, and python/src/ttiom (ttiom.refdata writes the sets, ttiom.quality reads the ids)
SOURCES = ("tools/qwen4-teacher", "python/src/ttiom")
_SHA_RE = re.compile(r"[0-9a-f]{40}")


def tree_dirty(repo: Path | None = None) -> list[str]:
    """The uncommitted changes (untracked files included) under SOURCES, as `git status --porcelain` lines."""
    repo = REPO if repo is None else repo
    out = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--", *SOURCES], capture_output=True, text=True, check=True
    ).stdout
    return out.splitlines()


def source_commit(sha: str | None = None, *, require: bool = False, repo: Path | None = None) -> str:
    """Resolve the source commit for a golden run or report.

    Validates `sha` as a 40-hex SHA when given (ValueError otherwise).
    - Without `(repo / ".git").exists()`: runs no `git`; if `require` and `sha is None`, raises ValueError naming
      `--source-commit`; returns `sha or "unknown"`.
    - With `(repo / ".git").exists()`: if `require`, checks `tree_dirty(repo)` (RuntimeError if dirty); if `sha` is
      given, verifies it matches `git rev-parse HEAD` (ValueError otherwise); returns HEAD (with `-dirty` if tracked
      files have uncommitted changes).
    """
    repo = REPO if repo is None else repo
    if sha is not None and not _SHA_RE.fullmatch(sha):
        raise ValueError(f"--source-commit {sha!r}: need a 40-hex SHA")
    if not (repo / ".git").exists():
        if require and sha is None:
            raise ValueError("checkout has no .git: pass --source-commit SHA")
        return sha or "unknown"
    if require:
        dirty = tree_dirty(repo)
        if dirty:
            raise RuntimeError("uncommitted changes in the capture's sources:\n  " + "\n  ".join(dirty))
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if sha is not None and sha != head:
        raise ValueError(f"--source-commit {sha} differs from HEAD {head}")
    tracked = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return head + ("-dirty" if tracked else "")
