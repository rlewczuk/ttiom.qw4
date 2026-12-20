# SPDX-License-Identifier: Apache-2.0
import math
import os
import sys
from collections.abc import Iterable
from pathlib import Path

import pytest

from ttiom.client import PROTOCOL

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "build" / "ttiom"
SKIP_REASON = "build/ttiom not built (cmake --build build)"


def timeout_seconds(base: float = 30.0) -> float:
    """Blocking-call timeout scaled by TTIOM_TEST_TIMEOUT_FACTOR (matching C++ Subprocess::default_timeout())."""
    raw = os.environ.get("TTIOM_TEST_TIMEOUT_FACTOR")
    factor = 1.0
    if raw:
        try:
            parsed = float(raw)
        except ValueError:
            parsed = 1.0
        if math.isfinite(parsed):
            factor = max(1.0, parsed)
    return base * factor


T = timeout_seconds()  # the timeout of every blocking call, seconds


def _parse_cpu_list(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _core0_siblings() -> set[int]:
    path = Path("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list")
    try:
        return _parse_cpu_list(path.read_text())
    except (OSError, ValueError):
        return {0}


def fake_step_cpu_sets(
    *,
    allowed: Iterable[int] | None = None,
    core0_siblings: Iterable[int] | None = None,
) -> tuple[str, ...]:
    """`--set` entries moving a fake engine's Step Thread off core 0 when another CPU is allowed."""
    if allowed is None:
        if not hasattr(os, "sched_getaffinity"):
            return ()
        cpus = sorted(os.sched_getaffinity(0))
    else:
        cpus = sorted(set(allowed))
    if len(cpus) <= 1:
        return ()
    siblings = _core0_siblings() if core0_siblings is None else set(core0_siblings)
    candidates = [c for c in cpus if c not in siblings]
    if not candidates:
        candidates = [c for c in cpus if c != 0]
    if not candidates:
        return ()
    return (f"threads.step_cpu={candidates[os.getpid() % len(candidates)]}",)


def require_engine(path: Path = ENGINE) -> Path:
    if not Path(path).is_file():
        pytest.skip(SKIP_REASON)
    return Path(path)


@pytest.fixture(scope="module")
def engine_bin() -> Path:
    return require_engine()


# Writes config (protocol PROTOCOL), cache_loaded, then ready (the order of Reproducible Mode, without it) and a
# non-JSON line to stderr, then answers nothing and exits 0 at EOF.
STUB = """
import json, sys
PROTOCOL = {protocol}
for event in ({{"type": "config", "protocol": PROTOCOL, "config": {{}}}},
              {{"type": "cache_loaded", "ms": 0.0, "experts": 0, "failed": 0}},
              {{"type": "ready", "protocol": PROTOCOL, "startup_ms": 0.0, "kv_mib": 0.0, "cache_slots": 0, "vocab": 259,
               "sessions": 1, "context_length": 131072}}):
    print(json.dumps(event), file=sys.stderr, flush=True)
print("not json", file=sys.stderr, flush=True)
sys.stdin.read()
"""


def write_stub(path: Path, protocol: int) -> Path:
    path.write_text(f"#!{sys.executable}\n{STUB.format(protocol=protocol)}")
    path.chmod(0o755)
    return path


@pytest.fixture
def stub_engine(tmp_path) -> Path:
    return write_stub(tmp_path / "stub-engine", PROTOCOL)


@pytest.fixture
def stub_engine_v1(tmp_path) -> Path:
    """The stub, speaking protocol 1."""
    return write_stub(tmp_path / "stub-engine-v1", 1)
