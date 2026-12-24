# SPDX-License-Identifier: Apache-2.0
"""Repeatable combined check for 015-QW4-PERF/WEIGHTS/WEIGHTS-SWEEP.

Parses and verifies dense plan byte accounting (`device_memory.dense_plan`),
rotating `opbench` results, 8K `stage_table` wide stage sums vs REBASELINE,
`ttiom-eval` speed/startup/non-regression metrics, and 512K soak logs, and
provides a resumable `--stage` / `--dry-run` / `--check` CLI wrapping the
existing profiling and evaluation tools.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

MB = 1_000_000.0
MIB = float(1 << 20)

AUTO_BFP8_UD_Q4_SAVE_MB = 477.0
AUTO_BFP8_UD_IQ4_SAVE_MB = 1342.0
AUTO_BFP8_TOL_PCT = 2.0

COMBINED_UD_Q4_TARGET_MB = 2621.0
COMBINED_UD_Q4_TOL_PCT = 3.0

WIDE_OPBENCH_MIN_GB_S = 380.0
WIDE_STAGE_MIN_REDUCTION_PCT = 20.0
MAX_STARTUP_RATIO = 1.1
MAX_NON_REGRESSION_PCT = 2.0
SOAK_MIN_EXPERTS = 10240
SOAK_MAX_WEIGHTS_MIB = 4820.0
SOAK_MIN_DECODE_TOKENS = 1000


@dataclass(frozen=True)
class FamilyBytes:
    family: str
    matrices: int
    useful_bytes: int
    tile_bytes: int
    chunk_bytes: int
    bank_bytes: int
    padded_bytes: int

    @property
    def tile_pad_bytes(self) -> int:
        return max(0, self.tile_bytes - self.useful_bytes)

    @property
    def chunk_pad_bytes(self) -> int:
        return max(0, self.chunk_bytes - self.tile_bytes)

    @property
    def bank_pad_bytes(self) -> int:
        return max(0, self.bank_bytes - self.chunk_bytes)

    @property
    def extra_read_bytes(self) -> int:
        return max(0, self.padded_bytes - self.bank_bytes)

    @property
    def useful_mb(self) -> float:
        return self.useful_bytes / MB

    @property
    def padded_mb(self) -> float:
        return self.padded_bytes / MB

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tile_pad_bytes"] = self.tile_pad_bytes
        d["chunk_pad_bytes"] = self.chunk_pad_bytes
        d["bank_pad_bytes"] = self.bank_pad_bytes
        d["extra_read_bytes"] = self.extra_read_bytes
        d["useful_mb"] = round(self.useful_mb, 3)
        d["padded_mb"] = round(self.padded_mb, 3)
        return d


@dataclass(frozen=True)
class DensePlanReport:
    digest: str
    weights_bytes: int
    free_dram_bytes: int
    largest_free_dram_block_bytes: int
    cache_slots: int
    kv_bytes: int
    backbone_families: dict[str, FamilyBytes]
    all_families: dict[str, FamilyBytes]
    backbone_matrices: int
    all_matrices: int

    @property
    def backbone_useful_bytes(self) -> int:
        return sum(f.useful_bytes for f in self.backbone_families.values())

    @property
    def backbone_tile_bytes(self) -> int:
        return sum(f.tile_bytes for f in self.backbone_families.values())

    @property
    def backbone_chunk_bytes(self) -> int:
        return sum(f.chunk_bytes for f in self.backbone_families.values())

    @property
    def backbone_bank_bytes(self) -> int:
        return sum(f.bank_bytes for f in self.backbone_families.values())

    @property
    def backbone_padded_bytes(self) -> int:
        return sum(f.padded_bytes for f in self.backbone_families.values())

    @property
    def backbone_useful_mb(self) -> float:
        return self.backbone_useful_bytes / MB

    @property
    def backbone_padded_mb(self) -> float:
        return self.backbone_padded_bytes / MB

    @property
    def weights_mib(self) -> float:
        return self.weights_bytes / MIB

    @property
    def free_dram_mib(self) -> float:
        return self.free_dram_bytes / MIB


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class OpbenchEntry:
    name: str
    us_per_call: float
    useful_gb_s: float
    wide: bool = False


@dataclass(frozen=True)
class SoakReport:
    cache_slots: int
    resident_experts: int
    weights_bytes: int
    free_dram_bytes: int
    largest_free_dram_block_bytes: int
    memory_cap_bytes: int
    decode_tokens: int
    placement_changes: int
    allocation_failures: int

    @property
    def weights_mib(self) -> float:
        return self.weights_bytes / MIB

    @property
    def free_dram_mib(self) -> float:
        return self.free_dram_bytes / MIB


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def _aggregate_matrices(
    matrices: Iterable[Mapping[str, Any]],
    *,
    backbone_only: bool,
) -> tuple[dict[str, FamilyBytes], int]:
    acc: dict[str, list[int]] = {}
    count = 0
    for m in matrices:
        name = str(m.get("name", ""))
        if backbone_only and name.startswith(("mtp.", "layers.40.")):
            continue
        fam = str(m.get("family", "unknown"))
        row = acc.setdefault(fam, [0, 0, 0, 0, 0, 0])
        row[0] += 1
        row[1] += int(m.get("useful_bytes", 0))
        row[2] += int(m.get("tile_bytes", 0))
        row[3] += int(m.get("chunk_bytes", 0))
        row[4] += int(m.get("bank_bytes", 0))
        row[5] += int(m.get("padded_bytes", 0))
        count += 1
    out = {
        fam: FamilyBytes(
            family=fam,
            matrices=v[0],
            useful_bytes=v[1],
            tile_bytes=v[2],
            chunk_bytes=v[3],
            bank_bytes=v[4],
            padded_bytes=v[5],
        )
        for fam, v in sorted(acc.items())
    }
    return out, count


def parse_dense_plan_from_event(device_memory: Mapping[str, Any]) -> DensePlanReport:
    """Parse a `device_memory` payload containing `dense_plan`."""
    dp = device_memory.get("dense_plan")
    if not isinstance(dp, Mapping):
        raise ValueError("device_memory event is missing dense_plan")
    matrices = dp.get("matrices")
    if not isinstance(matrices, list) or not matrices:
        raise ValueError("dense_plan is missing non-empty matrices list")
    backbone_fams, backbone_count = _aggregate_matrices(matrices, backbone_only=True)
    all_fams, all_count = _aggregate_matrices(matrices, backbone_only=False)
    return DensePlanReport(
        digest=str(dp.get("digest", "")),
        weights_bytes=int(device_memory.get("weights", 0)),
        free_dram_bytes=int(device_memory.get("free_dram", 0)),
        largest_free_dram_block_bytes=int(device_memory.get("largest_free_dram_block", 0)),
        cache_slots=int(device_memory.get("cache_slots", 0)),
        kv_bytes=int(device_memory.get("kv", 0)),
        backbone_families=backbone_fams,
        all_families=all_fams,
        backbone_matrices=backbone_count,
        all_matrices=all_count,
    )


def parse_dense_plan(stderr_path: Path) -> DensePlanReport:
    """Extract the `device_memory.dense_plan` report from an engine stderr JSONL log."""
    for event in _iter_jsonl(stderr_path):
        dm = event.get("device_memory")
        if isinstance(dm, Mapping) and "dense_plan" in dm:
            return parse_dense_plan_from_event(dm)
    raise ValueError(f"no device_memory.dense_plan event found in {stderr_path}")


def check_within_pct(name: str, actual: float, target: float, tol_pct: float, unit: str = "") -> CheckResult:
    if target == 0.0:
        raise ValueError("target must be non-zero")
    delta_pct = ((actual - target) / abs(target)) * 100.0
    passed = abs(delta_pct) <= tol_pct
    suffix = f" {unit}" if unit else ""
    detail = f"{actual:.2f}{suffix} vs target {target:.2f}{suffix} ({delta_pct:+.2f}%, tol ±{tol_pct:.1f}%)"
    return CheckResult(name=name, passed=passed, detail=detail)


def check_byte_targets(
    *,
    ud_q4_off: DensePlanReport,
    ud_q4_auto: DensePlanReport,
    ud_iq4_off: DensePlanReport,
    ud_iq4_auto: DensePlanReport,
    ud_q4_combined: DensePlanReport,
) -> list[CheckResult]:
    q4_save_mb = ud_q4_off.backbone_useful_mb - ud_q4_auto.backbone_useful_mb
    iq4_save_mb = ud_iq4_off.backbone_useful_mb - ud_iq4_auto.backbone_useful_mb
    comb_mb = ud_q4_combined.backbone_useful_mb
    return [
        check_within_pct(
            "auto_bfp8_ud_q4_k_xl_savings",
            q4_save_mb,
            AUTO_BFP8_UD_Q4_SAVE_MB,
            AUTO_BFP8_TOL_PCT,
            unit="MB/tok",
        ),
        check_within_pct(
            "auto_bfp8_ud_iq4_xs_savings",
            iq4_save_mb,
            AUTO_BFP8_UD_IQ4_SAVE_MB,
            AUTO_BFP8_TOL_PCT,
            unit="MB/tok",
        ),
        check_within_pct(
            "combined_ud_q4_k_xl_useful",
            comb_mb,
            COMBINED_UD_Q4_TARGET_MB,
            COMBINED_UD_Q4_TOL_PCT,
            unit="MB/tok",
        ),
    ]


_OPBENCH_LINE_RE = re.compile(
    r"^\s*(?P<name>\S+)\s+.*?(?P<us>\d+(?:\.\d+)?)\s*us(?:/call)?\s+.*?(?P<gb>\d+(?:\.\d+)?)\s*GB/s",
)


def parse_opbench_text(text: str, *, wide_sites: Iterable[str] = ()) -> list[OpbenchEntry]:
    wide_set = set(wide_sites)
    entries: list[OpbenchEntry] = []
    for line in text.splitlines():
        m = _OPBENCH_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        entries.append(
            OpbenchEntry(
                name=name,
                us_per_call=float(m.group("us")),
                useful_gb_s=float(m.group("gb")),
                wide=name in wide_set,
            )
        )
    return entries


def check_opbench(
    baseline: Mapping[str, OpbenchEntry],
    candidate: Mapping[str, OpbenchEntry],
    *,
    wide_min_gb_s: float = WIDE_OPBENCH_MIN_GB_S,
    regression_tol_pct: float = 0.0,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    for site, cand in sorted(candidate.items()):
        base = baseline.get(site)
        if base is not None:
            limit_us = base.us_per_call * (1.0 + regression_tol_pct / 100.0)
            pct = ((cand.us_per_call - base.us_per_call) / base.us_per_call) * 100.0 if base.us_per_call > 0 else 0.0
            results.append(
                CheckResult(
                    name=f"opbench_no_regression:{site}",
                    passed=cand.us_per_call <= limit_us,
                    detail=f"{cand.us_per_call:.2f} us vs baseline {base.us_per_call:.2f} us ({pct:+.2f}%)",
                )
            )
        if cand.wide:
            results.append(
                CheckResult(
                    name=f"opbench_wide_bw:{site}",
                    passed=cand.useful_gb_s >= wide_min_gb_s,
                    detail=f"{cand.useful_gb_s:.1f} GB/s useful (min {wide_min_gb_s:.1f} GB/s)",
                )
            )
    return results


def check_stage_wide_sum(
    *,
    rebaseline_wide_ms: float,
    measured_wide_ms: float,
    min_reduction_pct: float = WIDE_STAGE_MIN_REDUCTION_PCT,
) -> CheckResult:
    if rebaseline_wide_ms <= 0.0:
        raise ValueError("rebaseline_wide_ms must be positive")
    reduction_pct = ((rebaseline_wide_ms - measured_wide_ms) / rebaseline_wide_ms) * 100.0
    return CheckResult(
        name="stage_8k_wide_sum_reduction",
        passed=reduction_pct >= min_reduction_pct,
        detail=(
            f"{measured_wide_ms:.3f} ms vs REBASELINE {rebaseline_wide_ms:.3f} ms "
            f"({-reduction_pct:+.2f}%, need ≤ -{min_reduction_pct:.1f}%)"
        ),
    )


def check_startup_ratio(
    name: str,
    before_ms: float,
    after_ms: float,
    *,
    max_ratio: float = MAX_STARTUP_RATIO,
) -> CheckResult:
    if before_ms <= 0.0:
        raise ValueError("before_ms must be positive")
    ratio = after_ms / before_ms
    return CheckResult(
        name=name,
        passed=ratio <= max_ratio,
        detail=f"{after_ms:.1f} ms vs before {before_ms:.1f} ms ({ratio:.3f}x, max {max_ratio:.2f}x)",
    )


def check_non_regression(
    name: str,
    before: float,
    after: float,
    *,
    higher_is_better: bool = True,
    max_regression_pct: float = MAX_NON_REGRESSION_PCT,
) -> CheckResult:
    if before <= 0.0:
        raise ValueError("before value must be positive")
    pct = ((after - before) / before) * 100.0
    if higher_is_better:
        passed = pct >= -max_regression_pct
        bound = f"need >= -{max_regression_pct:.1f}%"
    else:
        passed = pct <= max_regression_pct
        bound = f"need <= +{max_regression_pct:.1f}%"
    return CheckResult(
        name=name,
        passed=passed,
        detail=f"{after:.3f} vs before {before:.3f} ({pct:+.2f}%, {bound})",
    )


def parse_soak_log(stderr_path: Path, stdout_path: Path | None = None) -> SoakReport:
    """Parse engine stderr (and optional stdout) JSONL from a 512K soak run."""
    cache_slots = 0
    resident_experts = 0
    weights_bytes = 0
    free_dram_bytes = 0
    largest_free_block = 0
    memory_cap_bytes = 0
    decode_tokens = 0
    placement_changes = 0
    allocation_failures = 0

    for event in _iter_jsonl(stderr_path):
        ev_type = str(event.get("type", ""))
        if "device_memory" in event and isinstance(event["device_memory"], Mapping):
            dm = event["device_memory"]
            weights_bytes = int(dm.get("weights", weights_bytes))
            free_dram_bytes = int(dm.get("free_dram", free_dram_bytes))
            largest_free_block = int(dm.get("largest_free_dram_block", largest_free_block))
            cache_slots = int(dm.get("cache_slots", cache_slots))
        if ev_type == "cache_loaded":
            resident_experts = int(event.get("experts", resident_experts))
            allocation_failures += int(event.get("failed", 0))
        elif ev_type == "memory_ledger":
            if "cap" in event:
                memory_cap_bytes = int(event["cap"])
        elif ev_type in ("error", "fatal"):
            allocation_failures += 1

    if stdout_path is not None and stdout_path.is_file():
        for event in _iter_jsonl(stdout_path):
            ev_type = str(event.get("type", ""))
            if ev_type == "token":
                decode_tokens += 1
            elif ev_type == "final":
                if "completion_tokens" in event:
                    decode_tokens = max(decode_tokens, int(event["completion_tokens"]))
                stats = event.get("stats")
                if isinstance(stats, Mapping):
                    evictions = int(stats.get("evictions", 0))
                    promotions = int(stats.get("promotions", 0))
                    promotion_failures = int(stats.get("promotion_failures", 0))
                    placement_changes += evictions
                    allocation_failures += promotion_failures

                    decode_bd = None
                    timings = event.get("timings")
                    if isinstance(timings, Mapping):
                        breakdown = timings.get("breakdown")
                        if isinstance(breakdown, Mapping) and isinstance(breakdown.get("decode"), Mapping):
                            decode_bd = breakdown["decode"]

                    if decode_bd is not None:
                        decode_promo_bytes = int(decode_bd.get("ssd_promotion_bytes", 0))
                        decode_non_hot = int(decode_bd.get("host_picks", 0)) + int(decode_bd.get("offline_picks", 0))
                        if (
                            evictions == 0
                            and decode_promo_bytes == 0
                            and decode_non_hot == 0
                            and resident_experts > 0
                            and promotions == resident_experts
                        ):
                            pass
                        else:
                            extra = (
                                promotions - resident_experts
                                if resident_experts > 0 and promotions > resident_experts
                                else promotions
                            )
                            if decode_promo_bytes > 0 and extra == 0:
                                extra = 1
                            placement_changes += extra + decode_non_hot
                    else:
                        placement_changes += promotions

    return SoakReport(
        cache_slots=cache_slots,
        resident_experts=resident_experts,
        weights_bytes=weights_bytes,
        free_dram_bytes=free_dram_bytes,
        largest_free_dram_block_bytes=largest_free_block,
        memory_cap_bytes=memory_cap_bytes,
        decode_tokens=decode_tokens,
        placement_changes=placement_changes,
        allocation_failures=allocation_failures,
    )


def check_soak(
    report: SoakReport,
    *,
    min_experts: int = SOAK_MIN_EXPERTS,
    max_weights_mib: float = SOAK_MAX_WEIGHTS_MIB,
    min_decode_tokens: int = SOAK_MIN_DECODE_TOKENS,
) -> list[CheckResult]:
    return [
        CheckResult(
            name="soak_512k_resident_experts",
            passed=report.resident_experts >= min_experts and report.cache_slots >= min_experts,
            detail=f"resident={report.resident_experts}, cache_slots={report.cache_slots} (need >= {min_experts})",
        ),
        CheckResult(
            name="soak_512k_weights_ceiling",
            passed=report.weights_mib <= max_weights_mib,
            detail=f"{report.weights_mib:.1f} MiB (max {max_weights_mib:.1f} MiB)",
        ),
        CheckResult(
            name="soak_512k_zero_placement_changes",
            passed=report.placement_changes == 0,
            detail=f"placement_changes={report.placement_changes}",
        ),
        CheckResult(
            name="soak_512k_zero_alloc_failures",
            passed=report.allocation_failures == 0,
            detail=f"allocation_failures={report.allocation_failures}",
        ),
        CheckResult(
            name="soak_512k_decode_tokens",
            passed=report.decode_tokens >= min_decode_tokens,
            detail=f"decode_tokens={report.decode_tokens} (need >= {min_decode_tokens})",
        ),
    ]


@dataclass(frozen=True)
class SweepStage:
    name: str
    command: list[str]
    timeout_s: int = 1350
    description: str = ""
    output_file: Path | None = None


def build_default_stages(
    *,
    model: Path,
    out_dir: Path,
    before_bin: Path | None = None,
    fill_256k: Path | None = None,
    fill_512k: Path | None = None,
) -> list[SweepStage]:
    stages: list[SweepStage] = [
        SweepStage(
            name="opbench",
            command=[
                "scripts/device-run",
                "--device",
                "--ram",
                "--timeout",
                "1350",
                "--",
                "build/test/perf/opbench",
                "qwen_*",
                "dense_stream/*",
            ],
            description="Rotating-weight opbench across standalone and mixer dense sites",
            output_file=out_dir / "opbench.txt",
        ),
        SweepStage(
            name="stage-8k",
            command=[
                "scripts/device-run",
                "--device",
                "--ram",
                "--timeout",
                "1350",
                "--",
                "build/test/perf/test_segment_profile",
                "--tracy",
                "--model",
                str(model),
                "--mode",
                "step",
                "--segments",
                "all",
                "--context",
                "131072",
                "--position",
                "8192",
                "--position-fill",
                "jump",
                "--qsa-fused",
                "--out",
                str(out_dir / "stage-8k"),
            ],
            description="8K segment_profile_qwen4 with QSA fused and default dense policy",
        ),
        SweepStage(
            name="speed-8k",
            command=[
                "uv",
                "run",
                "--project",
                "python",
                "ttiom-eval",
                "speed",
                "--model",
                str(model),
                "--spec",
                "0",
                "--cold",
                "--runs",
                "3",
                "--cores",
                "16",
                "--cap-gib",
                "default",
                "--timeout",
                "1350",
                "--out",
                str(out_dir / "speed-8k"),
            ],
            description="Primary uninstrumented 8K greedy --spec 0 1-Session BFP8_b KV speed",
        ),
    ]
    if fill_256k is not None:
        stages.append(
            SweepStage(
                name="speed-256k",
                command=[
                    "uv",
                    "run",
                    "--project",
                    "python",
                    "ttiom-eval",
                    "speed",
                    "--model",
                    str(model),
                    "--spec",
                    "0",
                    "--cold",
                    "--runs",
                    "3",
                    "--cores",
                    "16",
                    "--cap-gib",
                    "default",
                    "--set",
                    "context_length=262144",
                    "--ids",
                    str(fill_256k),
                    "--timeout",
                    "1350",
                    "--out",
                    str(out_dir / "speed-256k"),
                ],
                description="Primary uninstrumented 256K greedy --spec 0 speed",
            )
        )
    if fill_512k is not None:
        stages.append(
            SweepStage(
                name="speed-500k",
                command=[
                    "uv",
                    "run",
                    "--project",
                    "python",
                    "ttiom-eval",
                    "speed",
                    "--model",
                    str(model),
                    "--spec",
                    "0",
                    "--cold",
                    "--runs",
                    "3",
                    "--cores",
                    "16",
                    "--cap-gib",
                    "default",
                    "--set",
                    "context_length=524288",
                    "--ids",
                    str(fill_512k),
                    "--timeout",
                    "1350",
                    "--out",
                    str(out_dir / "speed-500k"),
                ],
                description="Primary uninstrumented 500K greedy --spec 0 speed",
            )
        )
    if before_bin is not None:
        stages.append(
            SweepStage(
                name="abba-8k",
                command=[
                    "uv",
                    "run",
                    "--project",
                    "python",
                    "ttiom-eval",
                    "abba",
                    "--kind",
                    "speed",
                    "--model",
                    str(model),
                    "--spec",
                    "0",
                    "--cold",
                    "--rounds",
                    "3",
                    "--cores",
                    "16",
                    "--cap-gib",
                    "default",
                    "--a-engine",
                    str(before_bin),
                    "--b-engine",
                    "build/ttiom",
                    "--timeout",
                    "1350",
                    "--out",
                    str(out_dir / "abba-8k"),
                ],
                description="3-round 8K A/B crossover (before vs after)",
            )
        )
    return stages


def run_stages(
    stages: Iterable[SweepStage],
    *,
    out_dir: Path,
    selected: set[str] | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    log: list[dict[str, Any]] = []
    for stage in stages:
        if selected and stage.name not in selected:
            continue
        marker = out_dir / f".done-{stage.name}"
        entry: dict[str, Any] = {"stage": stage.name, "command": stage.command}
        if stage.output_file is not None:
            entry["output_file"] = str(stage.output_file)
        if marker.exists() and not force:
            log.append({**entry, "status": "skipped"})
            continue
        if dry_run:
            log.append({**entry, "status": "dry-run"})
            continue
        if stage.output_file is not None:
            stage.output_file.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(stage.command, stdout=subprocess.PIPE, text=True, check=False)
            stage.output_file.write_text(proc.stdout or "", encoding="utf-8")
        else:
            proc = subprocess.run(stage.command, check=False)
        if proc.returncode != 0:
            log.append({**entry, "status": "failed", "returncode": proc.returncode})
            raise RuntimeError(f"stage {stage.name} exited with code {proc.returncode}")
        marker.write_text("ok\n", encoding="utf-8")
        log.append({**entry, "status": "done"})
    return log


def evaluate_bundle(bundle_dir: Path) -> list[CheckResult]:
    """Evaluate collected sweep artifacts in `bundle_dir`."""
    results: list[CheckResult] = []
    manifest_path = bundle_dir / "checks.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if "byte_targets" in manifest:
        bt = manifest["byte_targets"]
        results.extend(
            check_byte_targets(
                ud_q4_off=parse_dense_plan(bundle_dir / bt["ud_q4_off"]),
                ud_q4_auto=parse_dense_plan(bundle_dir / bt["ud_q4_auto"]),
                ud_iq4_off=parse_dense_plan(bundle_dir / bt["ud_iq4_off"]),
                ud_iq4_auto=parse_dense_plan(bundle_dir / bt["ud_iq4_auto"]),
                ud_q4_combined=parse_dense_plan(bundle_dir / bt["ud_q4_combined"]),
            )
        )

    if "stage_wide" in manifest:
        sw = manifest["stage_wide"]
        results.append(
            check_stage_wide_sum(
                rebaseline_wide_ms=float(sw["rebaseline_wide_ms"]),
                measured_wide_ms=float(sw["measured_wide_ms"]),
            )
        )

    for item in manifest.get("startup_ratios", []):
        results.append(
            check_startup_ratio(
                str(item["name"]),
                float(item["before_ms"]),
                float(item["after_ms"]),
            )
        )

    for item in manifest.get("non_regression", []):
        results.append(
            check_non_regression(
                str(item["name"]),
                float(item["before"]),
                float(item["after"]),
                higher_is_better=bool(item.get("higher_is_better", True)),
            )
        )

    if "opbench" in manifest:
        ob = manifest["opbench"]
        wide_sites = ob.get("wide_sites", ())
        base_entries = {
            e.name: e
            for e in parse_opbench_text(
                (bundle_dir / ob["baseline"]).read_text(encoding="utf-8"),
                wide_sites=wide_sites,
            )
        }
        cand_entries = {
            e.name: e
            for e in parse_opbench_text(
                (bundle_dir / ob["candidate"]).read_text(encoding="utf-8"),
                wide_sites=wide_sites,
            )
        }
        results.extend(
            check_opbench(
                base_entries,
                cand_entries,
                wide_min_gb_s=float(ob.get("wide_min_gb_s", WIDE_OPBENCH_MIN_GB_S)),
                regression_tol_pct=float(ob.get("regression_tol_pct", 0.0)),
            )
        )

    if "soak_512k" in manifest:
        sk = manifest["soak_512k"]
        stdout_p = (bundle_dir / sk["stdout"]) if sk.get("stdout") else None
        report = parse_soak_log(bundle_dir / sk["stderr"], stdout_p)
        results.extend(check_soak(report))

    return results


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="015-QW4-PERF/WEIGHTS/WEIGHTS-SWEEP combined check")
    p.add_argument("--model", type=Path, help="Primary GGUF model path")
    p.add_argument("--out", type=Path, default=Path("weights-sweep-out"), help="Output directory")
    p.add_argument("--before-bin", type=Path, help="Path to before ttiom binary for A/B crossover")
    p.add_argument("--fill-256k", type=Path, help="256K fill prompt JSON path")
    p.add_argument("--fill-512k", type=Path, help="512K fill prompt JSON path")
    p.add_argument("--stage", action="append", default=[], help="Stage(s) to run (repeatable)")
    p.add_argument("--dry-run", action="store_true", help="Print stage commands without executing")
    p.add_argument("--force", action="store_true", help="Re-run stages even if .done marker exists")
    p.add_argument("--check", type=Path, help="Verify collected artifacts in directory containing checks.json")
    p.add_argument("--dump-plan", type=Path, help="Parse and print JSON summary of engine.stderr.jsonl dense_plan")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.dump_plan is not None:
        rep = parse_dense_plan(args.dump_plan)
        payload = {
            "digest": rep.digest,
            "weights_mib": round(rep.weights_mib, 2),
            "free_dram_mib": round(rep.free_dram_mib, 2),
            "cache_slots": rep.cache_slots,
            "backbone_matrices": rep.backbone_matrices,
            "backbone_useful_mb": round(rep.backbone_useful_mb, 3),
            "backbone_padded_mb": round(rep.backbone_padded_mb, 3),
            "backbone_families": {k: v.to_dict() for k, v in rep.backbone_families.items()},
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.check is not None:
        results = evaluate_bundle(args.check)
        for r in results:
            tag = "PASS" if r.passed else "FAIL"
            print(f"[{tag}] {r.name}: {r.detail}")
        return 0 if all(r.passed for r in results) else 1

    if args.model is None:
        print("error: --model is required when running stages", file=sys.stderr)
        return 2

    stages = build_default_stages(
        model=args.model,
        out_dir=args.out,
        before_bin=args.before_bin,
        fill_256k=args.fill_256k,
        fill_512k=args.fill_512k,
    )
    selected = set(args.stage) if args.stage else None
    log = run_stages(stages, out_dir=args.out, selected=selected, dry_run=args.dry_run, force=args.force)
    print(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
