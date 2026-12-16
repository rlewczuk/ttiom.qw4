# SPDX-License-Identifier: Apache-2.0
"""Long-context accuracy gate (ttiom-eval longgate): check plugin protocol, registry, manifest, verdicts and runner."""

import dataclasses
import importlib
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ttiom.eval.runs import Run

ALL_CHECKS: tuple[str, ...] = ("a", "b", "c", "d", "e")

BUILTIN_CHECK_MODULES: dict[str, str] = {
    "a": "ttiom.eval.longgate.check_depth",
    "b": "ttiom.eval.longgate.check_drift",
    "c": "ttiom.eval.longgate.check_needles",
    "d": "ttiom.eval.longgate.check_agent",
    "e": "ttiom.eval.longgate.check_probe",
}


@dataclasses.dataclass(frozen=True)
class JobSpec:
    """One engine job in a Long Gate run."""

    name: str
    checks: tuple[str, ...]
    context_length: int
    fixture_ids: tuple[str, ...]
    extra_keys: tuple[tuple[str, Any], ...] = ()
    calibration: bool = False


@dataclasses.dataclass
class JobContext:
    """Runtime context passed to check plugins when running a job part."""

    level: str
    change_class: str
    run_dir: Path
    job_dir: Path
    manifest: dict[str, Any]
    resolved_paths: dict[str, Path]
    baseline_dir: Path | None
    record_baseline: bool
    fake: bool
    checks: tuple[str, ...]
    finals: list[dict[str, Any]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """Structured result returned by a check plugin's evaluate()."""

    check_id: str
    metrics: dict[str, Any]
    budget: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    exact_digests: dict[str, Any] = dataclasses.field(default_factory=dict)
    reordered_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    numeric_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    baseline_meta: dict[str, Any] = dataclasses.field(default_factory=dict)


@runtime_checkable
class CheckPlugin(Protocol):
    """Protocol implemented by each Long Gate check module (a..e)."""

    CHECK_ID: str

    def manifest_keys(self, level: str, cls: str) -> list[str]: ...

    def run_job_part(self, ctx: JobContext, job_spec: JobSpec, run: Run) -> dict[str, Any]: ...

    def evaluate(
        self,
        run_data: dict[str, Any],
        base_data: dict[str, Any] | None,
        level: str,
        cls: str,
    ) -> CheckResult: ...


_REGISTRY: dict[str, CheckPlugin] = {}


def register_check(plugin: CheckPlugin) -> CheckPlugin:
    """Register a check plugin by its CHECK_ID."""
    check_id = getattr(plugin, "CHECK_ID", None)
    if check_id not in ALL_CHECKS:
        raise ValueError(f"Unknown check id {check_id!r}; expected one of {', '.join(ALL_CHECKS)}")
    _REGISTRY[check_id] = plugin
    return plugin


def unregister_check(check_id: str) -> None:
    """Remove a check plugin from the registry if present."""
    _REGISTRY.pop(check_id, None)


def get_check(check_id: str) -> CheckPlugin | None:
    """Return the registered plugin for `check_id`, or None."""
    return _REGISTRY.get(check_id)


def registered_checks() -> dict[str, CheckPlugin]:
    """Return a shallow copy of the currently registered check plugins."""
    return dict(_REGISTRY)


def load_builtin_checks() -> dict[str, CheckPlugin]:
    """Best-effort import of the built-in check_{depth,drift,needles,agent,probe} modules."""
    for check_id, mod_name in BUILTIN_CHECK_MODULES.items():
        if check_id in _REGISTRY:
            continue
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as e:
            if e.name == mod_name:
                continue
            raise
        if check_id in _REGISTRY:
            continue
        candidate = getattr(mod, "PLUGIN", mod)
        if isinstance(candidate, CheckPlugin):
            register_check(candidate)
    return registered_checks()


from ttiom.eval.longgate.runner import add_arguments, run  # noqa: E402

__all__ = [
    "ALL_CHECKS",
    "BUILTIN_CHECK_MODULES",
    "CheckPlugin",
    "CheckResult",
    "JobContext",
    "JobSpec",
    "add_arguments",
    "get_check",
    "load_builtin_checks",
    "register_check",
    "registered_checks",
    "run",
    "unregister_check",
]
