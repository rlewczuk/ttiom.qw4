# SPDX-License-Identifier: Apache-2.0
"""Long Gate CLI, fixed job plan (EXP-LG-BUDGET), resumable scheduler, telemetry, reports, and baseline recording."""

import argparse
import copy
import dataclasses
import hashlib
import json
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ttiom import paths
from ttiom.eval import longgate, report, telemetry
from ttiom.eval.errors import RunError, UsageError
from ttiom.eval.longgate import ALL_CHECKS, CheckPlugin, CheckResult, JobContext, JobSpec, manifest, verdicts
from ttiom.eval.runs import Session

MAX_TIMEOUT_S = 1350
CALIBRATION_TIMEOUT_S = 5400
LEVELS: tuple[str, ...] = ("reduced", "full")

# Fixed Long Gate Job Plan from EXP-LG-BUDGET (findings.md § Fixed Long Gate Job Plan).
REDUCED_BASE_JOBS: tuple[JobSpec, ...] = (
    JobSpec("reduced-long", ("a", "e", "b"), 266_240, ("teacher-set", "teacher-long")),
    JobSpec(
        "reduced-needles-agent",
        ("c", "d"),
        262_144,
        ("needles-256k-s1", "agent-opencode-256k", "agent-omp-256k"),
    ),
)

REORDERED_SMOKE_JOB = JobSpec("smoke-needles-500k", ("c",), 524_288, ("needles-500k-s1",))

FULL_JOBS: tuple[JobSpec, ...] = (
    JobSpec("full-long", ("a", "e", "b"), 524_288, ("teacher-set", "teacher-long", "long500")),
    JobSpec("full-needles-256k-s1", ("c",), 524_288, ("needles-256k-s1",)),
    JobSpec("full-needles-384k-s1", ("c",), 524_288, ("needles-384k-s1",)),
    JobSpec("full-needles-500k-s1", ("c",), 524_288, ("needles-500k-s1",)),
    JobSpec("full-needles-256k-s2", ("c",), 524_288, ("needles-256k-s2",)),
    JobSpec("full-needles-384k-s2", ("c",), 524_288, ("needles-384k-s2",)),
    JobSpec("full-needles-500k-s2", ("c",), 524_288, ("needles-500k-s2",)),
    JobSpec("full-needles-256k-s3", ("c",), 524_288, ("needles-256k-s3",)),
    JobSpec("full-needles-384k-s3", ("c",), 524_288, ("needles-384k-s3",)),
    JobSpec("full-needles-500k-s3", ("c",), 524_288, ("needles-500k-s3",)),
    JobSpec("full-agent-opencode-256k", ("d",), 524_288, ("agent-opencode-256k",)),
    JobSpec("full-agent-omp-256k", ("d",), 524_288, ("agent-omp-256k",)),
    JobSpec("full-agent-opencode-500k", ("d",), 524_288, ("agent-opencode-500k",)),
    JobSpec("full-agent-omp-500k", ("d",), 524_288, ("agent-omp-500k",)),
)


@dataclasses.dataclass(frozen=True)
class LongGateConfig:
    level: str
    change_class: str
    checks: tuple[str, ...]
    jobs_limit: int | None
    baseline_dir: Path | None
    record_baseline: bool
    manifest_path: Path | None
    baseline_record_path: Path | None


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--level", choices=LEVELS, required=True, help="gate level: reduced (256K) or full (500K)")
    parser.add_argument(
        "--class",
        dest="change_class",
        choices=verdicts.CHANGE_CLASSES,
        default=None,
        help="Change Class verdict mode (default: exact for reduced, numeric for full)",
    )
    parser.add_argument("--baseline", metavar="DIR", type=Path, default=None, help="baseline run directory")
    parser.add_argument(
        "--record-baseline",
        action="store_true",
        help="run the full job plan and calibration hooks to record a new baseline",
    )
    parser.add_argument(
        "--checks",
        metavar="LIST",
        default=",".join(ALL_CHECKS),
        help="comma-separated subset of checks to run (default: a,b,c,d,e)",
    )
    parser.add_argument(
        "--jobs",
        metavar="N",
        type=int,
        default=None,
        help="run at most N pending jobs and exit 4 if more remain",
    )
    parser.add_argument(
        "--manifest",
        metavar="FILE",
        type=Path,
        default=None,
        help="fixture manifest path (default: data/longgate/qwen4.json)",
    )
    parser.add_argument(
        "--baseline-record",
        metavar="FILE",
        type=Path,
        default=None,
        help="additional path to write qwen4-baseline.json under --record-baseline",
    )


def _parse_checks(raw: str) -> tuple[str, ...]:
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts:
        raise UsageError("--checks must name at least one check from a,b,c,d,e")
    unknown = [p for p in parts if p not in ALL_CHECKS]
    if unknown:
        raise UsageError(f"unknown check(s) in --checks: {', '.join(unknown)} (expected subset of a,b,c,d,e)")
    selected = set(parts)
    return tuple(c for c in ALL_CHECKS if c in selected)


def validate_args(args: argparse.Namespace) -> LongGateConfig:
    """Validate CLI options and apply level-dependent defaults; raises UsageError (exit 2) on invalid combinations."""
    if args.timeout is not None and args.timeout > MAX_TIMEOUT_S:
        raise UsageError(f"--timeout {args.timeout} exceeds maximum {MAX_TIMEOUT_S} s")
    if args.spec is not None and args.spec > 0:
        raise UsageError(f"--spec {args.spec} is not allowed; longgate requires --spec 0")
    if args.jobs is not None and args.jobs < 1:
        raise UsageError(f"--jobs must be >= 1, not {args.jobs}")
    if args.record_baseline and args.baseline is not None:
        raise UsageError("--record-baseline and --baseline are mutually exclusive")
    if args.record_baseline and args.level != "full":
        raise UsageError("--record-baseline requires --level full")
    checks = _parse_checks(args.checks)
    change_class = args.change_class or ("exact" if args.level == "reduced" else "numeric")
    return LongGateConfig(
        level=args.level,
        change_class=change_class,
        checks=checks,
        jobs_limit=args.jobs,
        baseline_dir=args.baseline,
        record_baseline=args.record_baseline,
        manifest_path=args.manifest,
        baseline_record_path=args.baseline_record,
    )


def build_job_plan(
    level: str,
    change_class: str,
    checks: Sequence[str],
    *,
    record_baseline: bool = False,
    plugins: Mapping[str, CheckPlugin] | None = None,
) -> list[JobSpec]:
    """Return the ordered list of JobSpecs for (level, change_class) filtered to `checks`."""
    active = set(checks)
    if record_baseline or level == "full":
        base_jobs: tuple[JobSpec, ...] = FULL_JOBS
    elif change_class == "reordered":
        base_jobs = (*REDUCED_BASE_JOBS, REORDERED_SMOKE_JOB)
    else:
        base_jobs = REDUCED_BASE_JOBS

    plan: list[JobSpec] = []
    for job in base_jobs:
        kept = tuple(c for c in job.checks if c in active)
        if kept:
            plan.append(dataclasses.replace(job, checks=kept))

    if record_baseline and plugins:
        for cid in ALL_CHECKS:
            if cid not in active or cid not in plugins:
                continue
            hook = getattr(plugins[cid], "calibration_jobs", None)
            if callable(hook):
                for cal_job in hook(level, change_class):
                    kept = tuple(c for c in cal_job.checks if c in active)
                    if kept:
                        plan.append(dataclasses.replace(cal_job, checks=kept, calibration=True))
    return plan


def _git_short_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(manifest.REPO_ROOT), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "baseline"


def _compute_model_sha256(args: argparse.Namespace) -> str:
    if args.fake:
        return hashlib.sha256(b"fake").hexdigest()
    model_path = Path(args.model or paths.model()).resolve()
    if not model_path.is_file():
        raise RunError(f"model file not found: {model_path}")
    return manifest.sha256_file(model_path)


def _engine_identity(args: argparse.Namespace) -> str:
    engine_path = args.engine if args.engine is not None else manifest.REPO_ROOT / "build" / "ttiom"
    p = Path(engine_path)
    if p.is_file():
        return manifest.sha256_file(p)
    return str(p)


def _config_sha256(args: argparse.Namespace) -> str | None:
    if args.config is None:
        return None
    p = Path(args.config)
    if not p.is_file():
        raise RunError(f"config file not found: {p}")
    return manifest.sha256_file(p)


def _job_input_hash(
    job: JobSpec,
    cfg: LongGateConfig,
    engine_id: str,
    model_sha256: str,
    overrides: Sequence[str],
    job_manifest_digests: Mapping[str, str],
    config_sha256: str | None = None,
) -> str:
    payload = {
        "job": job.name,
        "checks": list(job.checks),
        "context_length": job.context_length,
        "fixture_ids": list(job.fixture_ids),
        "extra_keys": [[k, v] for k, v in job.extra_keys],
        "calibration": job.calibration,
        "level": cfg.level,
        "class": cfg.change_class,
        "record_baseline": cfg.record_baseline,
        "engine": engine_id,
        "model_sha256": model_sha256,
        "config_sha256": config_sha256,
        "set": list(overrides),
        "manifest_digests": {k: job_manifest_digests[k] for k in sorted(job_manifest_digests)},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_done(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _extract_hot_share(
    events: Sequence[dict[str, Any]],
    ctx_finals: Sequence[dict[str, Any]],
    payloads: Mapping[str, Any],
) -> float | None:
    finals: list[dict[str, Any]] = [e for e in events if e.get("type") == "final"]
    finals.extend(ctx_finals)
    for payload in payloads.values():
        if not isinstance(payload, dict):
            continue
        if isinstance(payload.get("finals"), list):
            finals.extend(f for f in payload["finals"] if isinstance(f, dict))
        if isinstance(payload.get("final"), dict):
            finals.append(payload["final"])
    if not finals:
        return None
    return telemetry.pooled(finals)["hot_rate"]


def _load_baseline_payloads(baseline_dir: Path | None) -> dict[str, dict[str, Any]]:
    by_check: dict[str, dict[str, Any]] = {}
    if baseline_dir is None or not baseline_dir.is_dir():
        return by_check
    for entry in sorted(baseline_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        done = _load_done(entry / "done.json")
        if not done or not isinstance(done.get("payloads"), dict):
            continue
        for cid, payload in done["payloads"].items():
            by_check.setdefault(cid, {})[entry.name] = payload
    return by_check


def _load_baseline_meta(baseline_dir: Path | None) -> dict[str, Any] | None:
    if baseline_dir is None:
        return None
    rec_path = baseline_dir / "qwen4-baseline.json"
    if rec_path.is_file():
        return manifest.load_baseline_record(rec_path)
    return None


def _format_report_md(summary: dict[str, Any]) -> str:
    lines = [
        "# ttiom-eval longgate",
        "",
        f"- level: `{summary['level']}`",
        f"- class: `{summary['class']}`",
        f"- verdict: **{summary['verdict']}**",
        f"- model_sha256: `{summary['model_sha256']}`",
        f"- baseline_id: `{summary['baseline_id'] or 'none'}`",
        f"- manifest_sha256: `{summary['manifest_sha256']}`",
        "",
        "## Jobs",
        "",
        "| job | status | wall_s | peak_rss | hot_share | cap_honoured |",
        "|---|---|---:|---:|---:|---|",
    ]
    warnings: list[str] = []
    for job in summary["jobs"]:
        wall = "n/a" if job["wall_s"] is None else f"{job['wall_s']:.2f}"
        rss = "n/a" if job["peak_rss"] is None else f"{job['peak_rss'] / (1 << 30):.2f} GiB"
        hot = "n/a" if job["hot_share"] is None else f"{100.0 * job['hot_share']:.1f}%"
        cap = "n/a" if job["cap_honoured"] is None else str(job["cap_honoured"]).lower()
        lines.append(f"| {job['name']} | {job['status']} | {wall} | {rss} | {hot} | {cap} |")
        if job.get("hot_share_warning"):
            warnings.append(f"- WARNING: job `{job['name']}` hot_share {hot} (< 100%)")

    if warnings:
        lines.extend(["", "### Warnings", "", *warnings])

    if summary["checks"]:
        lines.extend(["", "## Checks", ""])
        for cid, metrics in sorted(summary["checks"].items()):
            lines.append(f"- check `{cid}`: `{json.dumps(metrics, sort_keys=True)}`")

    budget = summary["budget"]
    failing = [r for r in budget if not r.get("pass")]
    lines.extend(["", f"## Budget ({len(budget) - len(failing)}/{len(budget)} passed)", ""])
    if failing:
        lines.extend(
            [
                "| rule | depth | value | bound | pass |",
                "|---|---|---|---|---|",
                *(f"| {r['rule']} | {r['depth']} | {r['value']} | {r['bound']} | false |" for r in failing),
            ]
        )
    elif budget:
        lines.append("All budget rules passed.")
    else:
        lines.append("No budget rows evaluated.")
    return "\n".join(lines) + "\n"


def _rel_baseline_dir(out_dir: Path) -> str:
    try:
        data_root = paths.data_dir().resolve()
        return str(out_dir.resolve().relative_to(data_root))
    except (paths.PathNotSet, ValueError):
        return str(out_dir.resolve())


def run(args: argparse.Namespace) -> int:
    """Execute ttiom-eval longgate.

    Exit codes: 0 pass (or --record-baseline completed), 3 fail, 1 tool/engine/hash error,
    2 usage error, 4 incomplete (--jobs N stopped with pending jobs remaining).
    """
    cfg = validate_args(args)

    longgate.load_builtin_checks()
    plugins = longgate.registered_checks()
    missing_plugins = [cid for cid in cfg.checks if cid not in plugins]
    if missing_plugins:
        raise RunError(f"no check plugin registered for: {', '.join(missing_plugins)}")

    # Pre-flight baseline directory, manifest load & hash lock BEFORE any engine starts.
    if cfg.baseline_dir is not None and not cfg.baseline_dir.is_dir():
        raise RunError(f"baseline directory not found: {cfg.baseline_dir}")

    manifest_path = manifest.DEFAULT_MANIFEST if cfg.manifest_path is None else Path(cfg.manifest_path)
    manifest_doc = manifest.load_manifest(manifest_path)
    manifest_sha256 = manifest.sha256_file(manifest_path)

    keys_by_check: dict[str, list[str]] = {}
    all_required_keys: list[str] = []
    for cid in cfg.checks:
        ckeys = list(plugins[cid].manifest_keys(cfg.level, cfg.change_class))
        keys_by_check[cid] = ckeys
        all_required_keys.extend(ckeys)

    resolved_paths, verified_digests = manifest.verify_manifest_keys(manifest_doc, all_required_keys)

    model_sha256 = _compute_model_sha256(args)
    engine_id = _engine_identity(args)
    config_sha256 = _config_sha256(args)

    # Resolve output directory (default baseline dir under --record-baseline when --out omitted).
    session_args = copy.copy(args)
    if cfg.record_baseline and session_args.out is None:
        commit_tag = _git_short_commit()
        session_args.out = paths.data_dir() / "longgate" / "baseline" / f"{commit_tag}-{model_sha256[:8]}"
    session = Session("longgate", session_args)
    out_dir = session.out
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = build_job_plan(
        cfg.level,
        cfg.change_class,
        cfg.checks,
        record_baseline=cfg.record_baseline,
        plugins=plugins,
    )

    executed = 0
    job_summaries: list[dict[str, Any]] = []
    run_payloads_by_check: dict[str, dict[str, Any]] = {cid: {} for cid in cfg.checks}
    build_info: dict[str, Any] = {}
    has_pending = False

    for job in plan:
        job_keys_set = {k for cid in job.checks for k in keys_by_check.get(cid, ())}
        job_manifest_digests = {k: verified_digests[k] for k in sorted(job_keys_set)}
        in_hash = _job_input_hash(
            job, cfg, engine_id, model_sha256, session.overrides, job_manifest_digests, config_sha256
        )

        job_dir = out_dir / job.name
        done_path = job_dir / "done.json"
        existing = _load_done(done_path)

        if existing is not None and existing.get("status") == "done" and existing.get("input_hash") == in_hash:
            job_summaries.append(existing["telemetry"])
            if not build_info and isinstance(existing.get("build"), dict):
                build_info = existing["build"]
            for cid, payload in existing.get("payloads", {}).items():
                if cid in run_payloads_by_check:
                    run_payloads_by_check[cid][job.name] = payload
            continue

        if cfg.jobs_limit is not None and executed >= cfg.jobs_limit:
            has_pending = True
            job_summaries.append(
                {
                    "name": job.name,
                    "wall_s": None,
                    "peak_rss": None,
                    "hot_share": None,
                    "hot_share_warning": False,
                    "cap_honoured": None,
                    "status": "pending",
                }
            )
            continue

        job_dir.mkdir(parents=True, exist_ok=True)
        fixed_keys: tuple[tuple[str, Any], ...] = (
            ("spec", 0),
            ("sessions", 1),
            ("context_length", job.context_length),
        )
        # Pass session.overrides AFTER fixed_keys so user --set wins over fixed job keys.
        engine_keys = (*fixed_keys, *job.extra_keys, *session.overrides)

        ctx = JobContext(
            level=cfg.level,
            change_class=cfg.change_class,
            run_dir=out_dir,
            job_dir=job_dir,
            manifest=manifest_doc,
            resolved_paths=resolved_paths,
            baseline_dir=cfg.baseline_dir,
            record_baseline=cfg.record_baseline,
            fake=session.fake,
            checks=job.checks,
        )

        t0 = time.monotonic()
        payloads: dict[str, Any] = {}
        base_timeout_s = session.timeout_s
        if job.calibration:
            session.timeout_s = max(base_timeout_s, CALIBRATION_TIMEOUT_S)
        try:
            with session.engine(job.name, keys=engine_keys) as engine_run:
                for cid in job.checks:
                    payloads[cid] = plugins[cid].run_job_part(ctx, job, engine_run)
        finally:
            session.timeout_s = base_timeout_s
        fallback_wall_s = round(time.monotonic() - t0, 3)

        rec = session.records[-1]
        wall_s = rec.wall_s if rec.wall_s is not None else fallback_wall_s
        if not build_info:
            build_info = dict(rec.config.get("build", {}))
        peak_rss = rec.memory["peak_rss"] if rec.memory else None
        cap_honoured = rec.memory["cap_honoured"] if rec.memory else None
        hot_share = _extract_hot_share(rec.events, ctx.finals, payloads)
        hot_share_warning = hot_share is not None and hot_share < 1.0

        job_tel: dict[str, Any] = {
            "name": job.name,
            "wall_s": wall_s,
            "peak_rss": peak_rss,
            "hot_share": hot_share,
            "hot_share_warning": hot_share_warning,
            "cap_honoured": cap_honoured,
            "status": "done",
        }
        if rec.lock_wait_s:
            job_tel["lock_wait_s"] = rec.lock_wait_s
        done_doc = {
            "job": job.name,
            "status": "done",
            "input_hash": in_hash,
            "build": build_info,
            "telemetry": job_tel,
            "payloads": payloads,
        }
        report.write_text(done_path, json.dumps(done_doc, indent=1, sort_keys=True) + "\n")

        job_summaries.append(job_tel)
        for cid, payload in payloads.items():
            run_payloads_by_check[cid][job.name] = payload
        executed += 1

    baseline_id = cfg.baseline_dir.name if cfg.baseline_dir is not None else None

    if has_pending:
        summary = {
            "level": cfg.level,
            "class": cfg.change_class,
            "build": build_info,
            "model_sha256": model_sha256,
            "baseline_id": baseline_id,
            "manifest_sha256": manifest_sha256,
            "jobs": job_summaries,
            "checks": {},
            "budget": [],
            "verdict": "incomplete",
        }
        report.write_text(out_dir / "summary.json", json.dumps(summary, indent=1, sort_keys=True) + "\n")
        report.write_text(out_dir / "report.md", _format_report_md(summary))
        return 4

    base_payloads_by_check = _load_baseline_payloads(cfg.baseline_dir)
    baseline_meta = _load_baseline_meta(cfg.baseline_dir)

    check_results: dict[str, CheckResult] = {}
    for cid in cfg.checks:
        check_results[cid] = plugins[cid].evaluate(
            run_payloads_by_check[cid],
            base_payloads_by_check.get(cid),
            cfg.level,
            cfg.change_class,
        )

    if cfg.record_baseline:
        verdict = "pass"
        budget_rows: list[dict[str, Any]] = []
    else:
        verdict, budget_rows = verdicts.evaluate_verdict(cfg.change_class, check_results, baseline_meta)

    summary = {
        "level": cfg.level,
        "class": cfg.change_class,
        "build": build_info,
        "model_sha256": model_sha256,
        "baseline_id": baseline_id,
        "manifest_sha256": manifest_sha256,
        "jobs": job_summaries,
        "checks": {cid: res.metrics for cid, res in check_results.items()},
        "budget": budget_rows,
        "verdict": verdict,
    }
    summary_path = out_dir / "summary.json"
    report.write_text(summary_path, json.dumps(summary, indent=1, sort_keys=True) + "\n")
    report.write_text(out_dir / "report.md", _format_report_md(summary))

    if cfg.record_baseline:
        b_meta = check_results["b"].baseline_meta if "b" in check_results else {}
        baseline_rec = {
            "version": 1,
            "commit": build_info.get("ttiom_commit") or _git_short_commit(),
            "tt_metal_packages": build_info.get("tt_metal_commit") or "unknown",
            "model_sha256": model_sha256,
            "baseline_dir": _rel_baseline_dir(out_dir),
            "summary_sha256": manifest.sha256_file(summary_path),
            "r_by_depth": dict(b_meta.get("r_by_depth", {})),
            "rk_by_depth": dict(b_meta.get("rk_by_depth", {})),
        }
        manifest.write_baseline_record(out_dir / "qwen4-baseline.json", baseline_rec)
        if cfg.baseline_record_path is not None:
            manifest.write_baseline_record(cfg.baseline_record_path, baseline_rec)
        return 0

    return 0 if verdict == "pass" else 3
