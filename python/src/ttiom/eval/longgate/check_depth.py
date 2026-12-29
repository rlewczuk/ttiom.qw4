# SPDX-License-Identifier: Apache-2.0
"""Long Gate check (a): Teacher set and 6 depth spans via chained prefix-prefill scoring."""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ttiom import models, paths
from ttiom.eval import report
from ttiom.eval.errors import RunError
from ttiom.eval.longgate import CheckResult, JobContext, JobSpec
from ttiom.eval.quality import check_prefix_prefill
from ttiom.eval.runs import Run, fake_ids
from ttiom.eval.scoring import score_segments
from ttiom.quality import ids as ids_file
from ttiom.quality.metrics import compare
from ttiom.quality.paired import pair
from ttiom.quality.rows import Row, read_rows, write_rows

CHECK_ID = "a"
SPAN_ENDS: tuple[int, ...] = (8192, 32768, 65536, 131072, 196608, 263603)
SPAN_LEN = 2048
SPAN_LABELS: tuple[str, ...] = ("8k", "32k", "64k", "128k", "192k", "263k")
REORDERED_SPAN_LABELS: tuple[str, ...] = ("8k", "263k")
MANIFEST_KEYS: tuple[str, ...] = (
    "teacher_set_ids",
    "teacher_set_rows",
    "teacher_long_ids",
    "teacher_long_rows",
)
_METRIC_FIELDS: tuple[str, ...] = ("positions", "confident", "kl", "top1", "top1_confident", "ppl", "ppl_ref")


def manifest_keys(level: str, cls: str) -> list[str]:
    """Return manifest keys required by check (a) for both reduced and full levels."""
    del level, cls
    return list(MANIFEST_KEYS)


def _portable_path(path: Path) -> str:
    """Store `path` relative to `TTIOM_DATA_DIR` when under it, else as a resolved absolute path."""
    resolved = path.resolve()
    try:
        data_root = paths.data_dir().resolve()
        return str(resolved.relative_to(data_root))
    except (paths.PathNotSet, ValueError):
        return str(resolved)


def _resolve_stored_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    try:
        return paths.data_dir().resolve() / path
    except paths.PathNotSet:
        return path


def _row_to_event(segment: str, row: Row) -> dict[str, Any]:
    return {
        "segment": segment,
        "pos": row.pos,
        "target": row.target,
        "logp_target": row.logp_target,
        "argmax": row.argmax,
        "logp_argmax": row.logp_argmax,
        "logp_eos": row.logp_eos,
        "top64": [[tok, lp] for tok, lp in row.top64],
    }


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_events_jsonl(path: Path, rows_by_segment: Mapping[str, Sequence[Row]]) -> None:
    lines: list[str] = []
    for seg_name, rows in rows_by_segment.items():
        for r in rows:
            lines.append(json.dumps(_row_to_event(seg_name, r), sort_keys=True, separators=(",", ":")))
    report.write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def _single_segment_ids(path: Path) -> list[int]:
    segments = ids_file.read_ids(path)
    if len(segments) != 1:
        raise RunError(f"{path}: expected 1 segment, got {len(segments)}")
    return list(next(iter(segments.values())))


def _select_long_ids(ctx: JobContext, job_spec: JobSpec, required_len: int) -> tuple[list[int], str]:
    """Use long500[:required_len] only when loaded with preserves_long_prefix: true, else teacher_long_ids."""
    if "long500" in job_spec.fixture_ids:
        entries = ctx.manifest.get("entries", {}) if isinstance(ctx.manifest, Mapping) else {}
        for key, resolved_path in ctx.resolved_paths.items():
            if "long500" not in key:
                continue
            entry = entries.get(key)
            recipe = entry.get("recipe") if isinstance(entry, Mapping) else None
            if isinstance(recipe, Mapping) and recipe.get("preserves_long_prefix") is True:
                long500_ids = _single_segment_ids(resolved_path)
                if len(long500_ids) >= required_len:
                    return long500_ids[:required_len], "long500"
    if "teacher_long_ids" not in ctx.resolved_paths:
        raise RunError("missing resolved manifest path for 'teacher_long_ids'")
    long_ids = _single_segment_ids(ctx.resolved_paths["teacher_long_ids"])
    if len(long_ids) < required_len:
        raise RunError(f"teacher_long_ids has {len(long_ids)} ids, need at least {required_len}")
    return long_ids, "teacher_long_ids"


def run_job_part(ctx: JobContext, job_spec: JobSpec, run: Run) -> dict[str, Any]:
    """Score the Teacher set and all 6 depth spans via chained prefix-prefill."""
    check_prefix_prefill(run.engine)
    if "teacher_set_ids" not in ctx.resolved_paths:
        raise RunError("missing resolved manifest path for 'teacher_set_ids'")

    span_ends = tuple(SPAN_ENDS)
    span_labels = tuple(SPAN_LABELS)
    span_len = int(SPAN_LEN)
    if len(span_ends) != len(span_labels):
        raise RunError(f"SPAN_ENDS ({len(span_ends)}) and SPAN_LABELS ({len(span_labels)}) length mismatch")
    if any(b <= a for a, b in zip(span_ends, span_ends[1:], strict=False)):
        raise RunError(f"SPAN_ENDS must be strictly ascending: {span_ends}")

    set_segments = ids_file.read_ids(ctx.resolved_paths["teacher_set_ids"])
    long_ids, long_source = _select_long_ids(ctx, job_spec, span_ends[-1] + 1)

    if ctx.fake:
        set_segments = {name: fake_ids(seq) for name, seq in set_segments.items()}
        long_ids = fake_ids(long_ids)

    set_finals: list[dict[str, Any]] = []
    set_rows = score_segments(
        run.engine,
        set_segments,
        timeout=run.left(),
        finals=set_finals,
        prefix_prefill=False,
    )
    ctx.finals.extend(set_finals)

    span_segments: dict[str, list[int]] = {}
    span_keep_from: dict[str, int] = {}
    for label, end in zip(span_labels, span_ends, strict=True):
        p = end - span_len
        if p < 0:
            raise RunError(f"span {label}: end {end} < SPAN_LEN {span_len}")
        span_segments[label] = long_ids[: end + 1]
        span_keep_from[label] = p

    span_finals: list[dict[str, Any]] = []
    span_rows = score_segments(
        run.engine,
        span_segments,
        timeout=run.left(),
        finals=span_finals,
        keep_from=span_keep_from,
        prefix_prefill=True,
    )
    ctx.finals.extend(span_finals)

    span_cached_tokens = {
        label: int(final.get("cached_tokens", 0)) for label, final in zip(span_labels, span_finals, strict=True)
    }

    depth_dir = ctx.job_dir / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)
    eos = models.by_id("qwen4").eos

    set_tsv = depth_dir / "set.tsv"
    spans_tsv = depth_dir / "spans.tsv"
    set_events_jsonl = depth_dir / "set.events.jsonl"
    spans_events_jsonl = depth_dir / "spans.events.jsonl"

    write_rows(set_tsv, set_rows, eos=eos)
    write_rows(spans_tsv, span_rows, eos=eos)
    _write_events_jsonl(set_events_jsonl, set_rows)
    _write_events_jsonl(spans_events_jsonl, span_rows)

    exact_digests: dict[str, str] = {
        "set": _sha256_canonical({seg: [_row_to_event(seg, r) for r in rows] for seg, rows in set_rows.items()})
    }
    for label in span_labels:
        exact_digests[f"span.{label}"] = _sha256_canonical([_row_to_event(label, r) for r in span_rows[label]])

    teacher_set_rows = ctx.resolved_paths.get("teacher_set_rows")
    teacher_long_rows = ctx.resolved_paths.get("teacher_long_rows")

    return {
        "job": job_spec.name,
        "long_source": long_source,
        "set_tsv": _portable_path(set_tsv),
        "spans_tsv": _portable_path(spans_tsv),
        "set_events_jsonl": _portable_path(set_events_jsonl),
        "spans_events_jsonl": _portable_path(spans_events_jsonl),
        "teacher_set_rows": _portable_path(teacher_set_rows) if teacher_set_rows is not None else None,
        "teacher_long_rows": _portable_path(teacher_long_rows) if teacher_long_rows is not None else None,
        "span_labels": list(span_labels),
        "span_ends": list(span_ends),
        "span_len": span_len,
        "span_row_counts": {label: len(span_rows[label]) for label in span_labels},
        "span_cached_tokens": span_cached_tokens,
        "exact_digests": exact_digests,
    }


def _first_payload(data: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if not data:
        return None
    for payload in data.values():
        if isinstance(payload, Mapping):
            return payload
    return None


def _metric_summary(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {k: entry[k] for k in _METRIC_FIELDS}


def _load_teacher_spans(
    path: Path,
    span_labels: Sequence[str],
    span_ends: Sequence[int],
    span_len: int,
) -> dict[str, dict[int, Row]]:
    """Read only the 12,288 depth-span positions from teacher-qwen4/long/teacher.tsv and re-key by span label."""
    wanted = frozenset(p for end in span_ends for p in range(end - span_len, end))
    loaded = read_rows(path, keep={"long": wanted})
    seg_rows = loaded.get("long")
    if seg_rows is None and len(loaded) == 1:
        seg_rows = next(iter(loaded.values()))
    if not seg_rows:
        raise RunError(f"no Teacher long rows found in {path}")
    return {
        label: {pos: seg_rows[pos] for pos in range(end - span_len, end) if pos in seg_rows}
        for label, end in zip(span_labels, span_ends, strict=True)
    }


def _kl_ratio(run_kl: float, base_kl: float) -> float:
    if base_kl == 0.0:
        return 1.0 if run_kl == 0.0 else math.inf
    return run_kl / base_kl


def _ppl_delta_pct(run_ppl: float, base_ppl: float) -> float:
    if base_ppl == 0.0:
        return 0.0 if run_ppl == 0.0 else math.inf
    return round(100.0 * (run_ppl - base_ppl) / base_ppl, 9)


def evaluate(
    run_data: dict[str, Any],
    base_data: dict[str, Any] | None,
    level: str,
    cls: str,
) -> CheckResult:
    """Evaluate check (a) Teacher metrics, paired 95% CIs, and Change Class verdict payloads."""
    del level
    run_payload = _first_payload(run_data)
    if run_payload is None:
        raise RunError("check 'a': missing run payload")
    base_payload = _first_payload(base_data)

    span_labels = tuple(str(x) for x in (run_payload.get("span_labels") or SPAN_LABELS))
    span_ends = tuple(int(x) for x in (run_payload.get("span_ends") or SPAN_ENDS))
    span_len = int(run_payload.get("span_len", SPAN_LEN))

    run_set_rows = read_rows(_resolve_stored_path(run_payload["set_tsv"]))
    run_span_rows = read_rows(_resolve_stored_path(run_payload["spans_tsv"]))

    teacher_set_path = _resolve_stored_path(run_payload["teacher_set_rows"])
    teacher_long_path = _resolve_stored_path(run_payload["teacher_long_rows"])
    teacher_set_rows = read_rows(teacher_set_path)
    teacher_span_rows = _load_teacher_spans(teacher_long_path, span_labels, span_ends, span_len)

    run_set_cmp = compare(teacher_set_rows, run_set_rows)
    run_spans_cmp = compare(teacher_span_rows, run_span_rows)

    metrics: dict[str, Any] = {
        "long_source": run_payload.get("long_source"),
        "set": _metric_summary(run_set_cmp["all"]),
        "spans_all": _metric_summary(run_spans_cmp["all"]),
        "spans": {label: _metric_summary(run_spans_cmp[label]) for label in span_labels if label in run_spans_cmp},
        "span_row_counts": dict(run_payload.get("span_row_counts", {})),
        "span_cached_tokens": dict(run_payload.get("span_cached_tokens", {})),
    }

    run_digests = run_payload.get("exact_digests") or {}
    base_digests = (base_payload.get("exact_digests") or {}) if base_payload is not None else {}
    exact_digests: dict[str, Any] = {
        "set": {
            "run": run_digests.get("set"),
            "baseline": base_digests.get("set") if base_payload is not None else None,
            "depth": "set",
        }
    }
    for label in span_labels:
        key = f"span.{label}"
        exact_digests[key] = {
            "run": run_digests.get(key),
            "baseline": base_digests.get(key) if base_payload is not None else None,
            "depth": label,
        }

    reordered_data: dict[str, Any] = {}
    numeric_data: dict[str, Any] = {}
    budget: list[dict[str, Any]] = []

    if base_payload is not None:
        base_set_rows = read_rows(_resolve_stored_path(base_payload["set_tsv"]))
        base_span_rows = read_rows(_resolve_stored_path(base_payload["spans_tsv"]))

        base_set_cmp = compare(teacher_set_rows, base_set_rows)
        base_spans_cmp = compare(teacher_span_rows, base_span_rows)

        paired_cis: dict[str, Any] = {
            "set": pair(teacher_set_rows, run_set_rows, base_set_rows, seed=0),
            "spans_all": pair(teacher_span_rows, run_span_rows, base_span_rows, seed=0),
        }
        for label in span_labels:
            paired_cis[label] = pair(
                {label: teacher_span_rows[label]},
                {label: run_span_rows.get(label, {})},
                {label: base_span_rows.get(label, {})},
                seed=0,
            )
        metrics["paired_cis"] = paired_cis

        reordered_paired: dict[str, Any] = {}
        for label in REORDERED_SPAN_LABELS:
            if label in paired_cis:
                ci = paired_cis[label]
                reordered_paired[label] = {
                    "kl": [ci["kl"]["lo"], ci["kl"]["hi"]],
                    "top1": [ci["top1"]["lo"], ci["top1"]["hi"]],
                    "conf_top1": [ci["top1_confident"]["lo"], ci["top1_confident"]["hi"]],
                }
        reordered_data["paired_cis"] = reordered_paired

        kl_ratio: dict[str, float] = {
            "set": _kl_ratio(float(run_set_cmp["all"]["kl"]), float(base_set_cmp["all"]["kl"])),
            "spans_all": _kl_ratio(float(run_spans_cmp["all"]["kl"]), float(base_spans_cmp["all"]["kl"])),
        }
        for label in span_labels:
            if label in run_spans_cmp and label in base_spans_cmp:
                kl_ratio[label] = _kl_ratio(float(run_spans_cmp[label]["kl"]), float(base_spans_cmp[label]["kl"]))

        numeric_data = {
            "kl_ratio": kl_ratio,
            "top1_delta_pp": {
                "set": round(100.0 * (float(run_set_cmp["all"]["top1"]) - float(base_set_cmp["all"]["top1"])), 9),
                "spans_all": round(
                    100.0 * (float(run_spans_cmp["all"]["top1"]) - float(base_spans_cmp["all"]["top1"])), 9
                ),
            },
            "conf_top1_delta_pp": {
                "set": round(
                    100.0
                    * (float(run_set_cmp["all"]["top1_confident"]) - float(base_set_cmp["all"]["top1_confident"])),
                    9,
                ),
                "spans_all": round(
                    100.0
                    * (float(run_spans_cmp["all"]["top1_confident"]) - float(base_spans_cmp["all"]["top1_confident"])),
                    9,
                ),
            },
            "ppl_delta_pct": {
                "set": _ppl_delta_pct(float(run_set_cmp["all"]["ppl"]), float(base_set_cmp["all"]["ppl"])),
                "spans_all": _ppl_delta_pct(float(run_spans_cmp["all"]["ppl"]), float(base_spans_cmp["all"]["ppl"])),
            },
        }
    elif cls == "reordered":
        for label in REORDERED_SPAN_LABELS:
            for metric_name in ("kl", "top1", "conf_top1"):
                bound = (
                    "<= 0 (no degradation); missing baseline"
                    if metric_name == "kl"
                    else ">= 0 (no degradation); missing baseline"
                )
                budget.append(
                    {
                        "rule": f"reordered.a.{metric_name}_ci95_no_degradation",
                        "depth": label,
                        "value": None,
                        "bound": bound,
                        "pass": False,
                    }
                )
    elif cls == "numeric":
        for scope in ("set", "spans_all", *span_labels):
            budget.append(
                {
                    "rule": "numeric.a.masked_kl_ratio",
                    "depth": scope,
                    "value": None,
                    "bound": "<= 1.25 (missing baseline)",
                    "pass": False,
                }
            )
        for scope in ("set", "spans_all"):
            budget.append(
                {
                    "rule": "numeric.a.top1_delta_pp",
                    "depth": scope,
                    "value": None,
                    "bound": ">= -0.5 (missing baseline)",
                    "pass": False,
                }
            )
            budget.append(
                {
                    "rule": "numeric.a.conf_top1_delta_pp",
                    "depth": scope,
                    "value": None,
                    "bound": ">= -0.2 (missing baseline)",
                    "pass": False,
                }
            )
            budget.append(
                {
                    "rule": "numeric.a.ppl_delta_pct",
                    "depth": scope,
                    "value": None,
                    "bound": "<= 1.0 (missing baseline)",
                    "pass": False,
                }
            )

    return CheckResult(
        check_id=CHECK_ID,
        metrics=metrics,
        budget=budget,
        exact_digests=exact_digests,
        reordered_data=reordered_data,
        numeric_data=numeric_data,
    )
