# SPDX-License-Identifier: Apache-2.0
"""Long Gate fixture manifest (data/longgate/qwen4.json) hash lock and baseline record metadata."""

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ttiom import paths
from ttiom.eval import report
from ttiom.eval.errors import RunError

REPO_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_MANIFEST = REPO_ROOT / "data" / "longgate" / "qwen4.json"
DEFAULT_BASELINE_RECORD = REPO_ROOT / "data" / "longgate" / "qwen4-baseline.json"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_CHUNK_BYTES = 1 << 20

BASELINE_RECORD_KEYS: tuple[str, ...] = (
    "version",
    "commit",
    "tt_metal_packages",
    "model_sha256",
    "baseline_dir",
    "summary_sha256",
    "r_by_depth",
    "rk_by_depth",
)


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    """Load and validate a version-1 Long Gate fixture manifest."""
    target = DEFAULT_MANIFEST if path is None else Path(path)
    if not target.is_file():
        raise RunError(f"fixture manifest not found: {target}")
    try:
        doc = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise RunError(f"invalid fixture manifest {target}: {e}") from None
    if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("entries"), dict):
        raise RunError(f"invalid fixture manifest {target}: expected version 1 with entries dict")
    return doc


def resolve_entry_path(
    entry: dict[str, Any],
    *,
    data_dir: Path | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Resolve a manifest entry's relative path against data_dir or repo root."""
    root = entry.get("root")
    rel = entry.get("path")
    if not isinstance(rel, str) or not rel:
        raise RunError(f"invalid manifest entry path: {rel!r}")
    if root == "data_dir":
        base = paths.data_dir() if data_dir is None else Path(data_dir)
    elif root == "repo":
        base = REPO_ROOT if repo_root is None else Path(repo_root)
    else:
        raise RunError(f"unknown manifest entry root {root!r} for {rel!r}")
    return base / rel


def verify_manifest_keys(
    manifest: dict[str, Any],
    keys: Iterable[str],
    *,
    data_dir: Path | None = None,
    repo_root: Path | None = None,
) -> tuple[dict[str, Path], dict[str, str]]:
    """Resolve and verify SHA-256 digests for every required manifest key before any engine starts.

    Returns (resolved_paths, verified_digests). Raises RunError naming the failing file or key.
    """
    entries = manifest.get("entries", {})
    resolved: dict[str, Path] = {}
    digests: dict[str, str] = {}
    seen: set[str] = set()
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        entry = entries.get(key)
        if not isinstance(entry, dict):
            raise RunError(f"fixture manifest missing required key {key!r}")
        expected = entry.get("sha256")
        if not isinstance(expected, str) or not _HEX64.match(expected):
            raise RunError(f"fixture manifest key {key!r} has invalid sha256 {expected!r}")
        path = resolve_entry_path(entry, data_dir=data_dir, repo_root=repo_root)
        if not path.is_file():
            raise RunError(f"fixture file missing: {path} (manifest key {key!r})")
        actual = sha256_file(path)
        if actual != expected:
            raise RunError(
                f"fixture hash mismatch for {path} (manifest key {key!r}): expected {expected}, got {actual}"
            )
        resolved[key] = path
        digests[key] = actual
    return resolved, digests


def _validate_baseline_record(record: dict[str, Any], source: str) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise RunError(f"invalid baseline record {source}: expected JSON object")
    if record.get("version") != 1:
        raise RunError(f"invalid baseline record {source}: expected version 1, got {record.get('version')!r}")
    missing = [k for k in BASELINE_RECORD_KEYS if k not in record]
    if missing:
        raise RunError(f"invalid baseline record {source}: missing required fields {', '.join(missing)}")
    return record


def load_baseline_record(path: Path | None = None) -> dict[str, Any]:
    """Load and validate a version-1 qwen4-baseline.json record."""
    target = DEFAULT_BASELINE_RECORD if path is None else Path(path)
    if not target.is_file():
        raise RunError(f"baseline record not found: {target}")
    try:
        doc = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise RunError(f"invalid baseline record {target}: {e}") from None
    return _validate_baseline_record(doc, str(target))


def write_baseline_record(path: Path, record: dict[str, Any]) -> None:
    """Validate and atomically write a qwen4-baseline.json record."""
    validated = _validate_baseline_record(record, str(path))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(target, json.dumps(validated, indent=1, sort_keys=True) + "\n")
