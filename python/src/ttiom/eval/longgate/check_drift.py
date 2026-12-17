# SPDX-License-Identifier: Apache-2.0
"""Long Gate check (b): depth-only self-drift replay, verdicts, and bf16-KV R / R_k calibration."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ttiom import models, paths
from ttiom.eval import drift, report
from ttiom.eval.errors import RunError
from ttiom.eval.longgate import CheckResult, JobContext, JobSpec, verdicts
from ttiom.eval.runs import Run, fake_ids
from ttiom.quality import ids as ids_file
from ttiom.quality.rows import write_rows

CHECK_ID = "b"
DRIFT_TARGETS: dict[str, int] = {
    "128k": 131_072,
    "256k": 262_144,
    "384k": 393_216,
    "500k": 512_000,
}
DECODE_TOKENS = 512
CALIBRATION_JOB_NAME = "full-drift-cal-bf16"
R_FLOOR = 0.005


def manifest_keys(level: str, cls: str) -> list[str]:
    """Return manifest keys required by check (b) for `level` ('reduced' or 'full')."""
    del cls
    if level == "reduced":
        return ["teacher_long_ids"]
    if level == "full":
        return ["long500_ids"]
    raise ValueError(f"unknown level {level!r}; expected 'reduced' or 'full'")


def calibration_jobs(level: str, cls: str) -> list[JobSpec]:
    """Return the bf16-KV calibration job for `--record-baseline` (full level)."""
    del cls
    if level != "full":
        return []
    return [
        JobSpec(
            name=CALIBRATION_JOB_NAME,
            checks=(CHECK_ID,),
            context_length=524_288,
            fixture_ids=("long500",),
            extra_keys=(("qwen4.kv_format", "bf16"),),
            calibration=True,
        )
    ]


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _portable_path(path: Path) -> str:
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


def _load_events_by_id(
    events_path: str | Path | None,
    *,
    fallback_path: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    candidates: list[Path] = []
    if events_path:
        candidates.append(_resolve_stored_path(events_path))
    if fallback_path is not None:
        candidates.append(fallback_path)
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return {}
    by_id: dict[str, list[dict[str, Any]]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            by_id.setdefault(ev["id"], []).append(ev)
    return by_id


def _find_primary_payload_in_dir(run_dir: Path | None) -> dict[str, Any] | None:
    if run_dir is None or not run_dir.is_dir():
        return None
    for entry in sorted(run_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        done_path = entry / "done.json"
        if not done_path.is_file():
            continue
        try:
            done = json.loads(done_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        payload = (done.get("payloads") or {}).get(CHECK_ID)
        if isinstance(payload, dict) and not payload.get("calibration"):
            return payload
    return None


def _select_payloads(
    data: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return `(primary_payload, calibration_payload)` from a `{job_name: payload}` mapping."""
    if not data:
        return None, None
    primary: dict[str, Any] | None = None
    cal: dict[str, Any] | None = None
    for job_name in sorted(data):
        payload = data[job_name]
        if not isinstance(payload, dict):
            continue
        if payload.get("calibration"):
            cal = payload
        else:
            primary = payload
    return primary, cal


def _ordered_labels(labels: Mapping[str, Any]) -> list[str]:
    ordered = [lbl for lbl in DRIFT_TARGETS if lbl in labels]
    for lbl in sorted(labels):
        if lbl not in ordered:
            ordered.append(lbl)
    return ordered


def _compute_calibration_r(cal_payload: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Compute `(r_by_depth, rk_by_depth)` from a calibration job payload."""
    cal_depths = cal_payload.get("depths") or {}
    rk_by_depth: dict[str, float] = {}
    weighted_sum = 0.0
    total_pos = 0
    for label in _ordered_labels(cal_depths):
        entry = cal_depths[label]
        forced = entry.get("forced")
        if not isinstance(forced, Mapping):
            continue
        mean_kl = float(forced["mean_kl"])
        positions = int(forced.get("positions", 0))
        rk_by_depth[label] = mean_kl
        if positions > 0:
            weighted_sum += mean_kl * positions
            total_pos += positions
    r_overall = (weighted_sum / total_pos) if total_pos > 0 else 0.0
    r_by_depth = {label: max(R_FLOOR, r_overall, rk) for label, rk in rk_by_depth.items()}
    return r_by_depth, rk_by_depth


def _first_diverge_margin(
    base_events: list[dict[str, Any]],
    depth: int,
    diff_idx: int,
) -> float | None:
    target_pos = depth - 1 + diff_idx
    for ev in base_events:
        if int(ev["pos"]) == target_pos:
            top = ev.get("top") or ()
            if len(top) >= 2:
                return float(top[0][1]) - float(top[1][1])
            return None
    return None


def run_job_part(ctx: JobContext, job_spec: JobSpec, run: Run) -> dict[str, Any]:
    """Execute depth-only drift replay for check (b) (normal or bf16-KV calibration)."""
    is_full = job_spec.calibration or ctx.level == "full"
    ids_key = "long500_ids" if is_full else "teacher_long_ids"
    depth_labels = tuple(DRIFT_TARGETS.keys()) if is_full else ("256k",)

    if ids_key not in ctx.resolved_paths:
        raise RunError(f"check_drift: missing resolved manifest path for {ids_key!r}")
    if not (run.engine.ready_event or {}).get("prompt_cache"):
        raise RunError("check_drift: the engine's Prompt Cache is off (ready has no prompt_cache)")

    segments = ids_file.read_ids(ctx.resolved_paths[ids_key])
    if len(segments) != 1:
        raise RunError(f"{ctx.resolved_paths[ids_key]}: expected 1 segment, got {len(segments)}")
    raw_ids = next(iter(segments.values()))

    model = models.by_id("qwen4")
    if model.generation_prompt is None:
        raise RunError(f"check_drift: {model.served_name} has no verified generation prompt")

    bounds = drift.boundaries(raw_ids, model.generation_prompt)
    if is_full:
        targets = [DRIFT_TARGETS[lbl] for lbl in depth_labels]
    else:
        targets = [min(DRIFT_TARGETS["256k"], len(raw_ids) - DECODE_TOKENS)]
    picks = drift.snap_depths(bounds, targets)

    # Resolve baseline for forced KL scoring (from ctx.run_dir during calibration, else ctx.baseline_dir).
    base_dir: Path | None = None
    base_payload: dict[str, Any] | None = None
    if job_spec.calibration:
        base_dir = ctx.run_dir
        base_payload = _find_primary_payload_in_dir(base_dir)
        if base_payload is None:
            raise RunError(f"check_drift: calibration job {job_spec.name} could not find primary check-b baseline")
    elif ctx.baseline_dir is not None:
        base_dir = ctx.baseline_dir
        base_payload = _find_primary_payload_in_dir(base_dir)

    aligned_base_depths: list[dict[str, Any]] | None = None
    aligned_base_events: dict[str, list[dict[str, Any]]] | None = None
    if base_payload is not None:
        base_depths_map = base_payload.get("depths") or {}
        if all(
            lbl in base_depths_map and int(base_depths_map[lbl]["depth"]) == picks[idx]
            for idx, lbl in enumerate(depth_labels)
        ):
            base_job = base_payload.get("job")
            fallback_events = base_dir / str(base_job) / "drift" / "events.jsonl" if base_dir and base_job else None
            raw_base_events = _load_events_by_id(base_payload.get("events_path"), fallback_path=fallback_events)
            aligned_base_depths = []
            aligned_base_events = {}
            missing_labels: list[str] = []
            for k, lbl in enumerate(depth_labels, start=1):
                b_entry = base_depths_map[lbl]
                aligned_base_depths.append(b_entry)
                b_req_id = str(b_entry.get("request_id", f"d{k}-score"))
                b_ev = raw_base_events.get(b_req_id, [])
                if not b_ev:
                    missing_labels.append(f"{lbl} ({b_req_id})")
                aligned_base_events[f"d{k}-score"] = b_ev
            if missing_labels:
                raise RunError(
                    f"check_drift: missing baseline score events for {', '.join(missing_labels)} "
                    f"(events_path={base_payload.get('events_path')!r})"
                )

    send = fake_ids(raw_ids) if ctx.fake else raw_ids
    replay = drift.replay_depths(
        run.engine,
        send,
        picks,
        targets,
        tokens=DECODE_TOKENS,
        deadline_left=run.left,
        base_depths=aligned_base_depths,
        base_events=aligned_base_events,
        depth_only=True,
        bounds=bounds,
        finals=ctx.finals,
    )

    drift_dir = ctx.job_dir / "drift"
    drift_dir.mkdir(parents=True, exist_ok=True)
    events_path = (drift_dir / "events.jsonl").resolve()
    rows_path = (drift_dir / "rows.tsv").resolve()
    write_rows(rows_path, {f"d{k}": replay.own_rows[f"d{k}"] for k in range(1, len(picks) + 1)}, eos=model.eos)
    report.write_text(events_path, "".join(json.dumps(e, sort_keys=True) + "\n" for e in replay.events_out))

    forced_path: Path | None = None
    if replay.forced_rows:
        forced_path = (drift_dir / "forced.tsv").resolve()
        write_rows(forced_path, replay.forced_rows, eos=model.eos)

    req_by_id = {q["id"]: q for q in replay.requests}
    events_by_id: dict[str, list[dict[str, Any]]] = {}
    for ev in replay.events_out:
        events_by_id.setdefault(ev["id"], []).append(ev)

    depths_out: dict[str, Any] = {}
    for k, label in enumerate(depth_labels, start=1):
        dr = replay.depth_results[k - 1]
        score_id = f"d{k}-score"
        own_ev = events_by_id.get(score_id, [])
        forced_summary: dict[str, Any] | None = None
        if "forced" in dr:
            f = dr["forced"]
            positions = int(f["positions"])
            if positions <= 0:
                raise RunError(f"check_drift: forced scoring at depth {label} matched 0 positions against baseline")
            forced_summary = {
                "positions": positions,
                "mean_kl": float(np.mean(f["kl"])),
                "agreement": float(np.mean(f["agree"])),
            }
        depths_out[label] = {
            "label": label,
            "k": k,
            "request_id": score_id,
            "depth": int(dr["depth"]),
            "target": int(dr["target"]),
            "turn": int(dr["turn"]),
            "tokens": list(dr["tokens"]),
            "tokens_sha256": _sha256_json(list(dr["tokens"])),
            "rows_sha256": _sha256_json([drift._bare(e) for e in own_ev]),
            "finish_reason": dr["finish_reason"],
            "decode_tok_s": dr["decode_tok_s"],
            "cached_tokens": {
                "pre": req_by_id[f"d{k}-pre"]["cached_tokens"],
                "gen": req_by_id[f"d{k}-gen"]["cached_tokens"],
                "score": req_by_id[score_id]["cached_tokens"],
            },
            "first_difference": dr.get("first_difference"),
            "tokens_equal": dr.get("tokens_equal"),
            "rows_equal": dr.get("rows_equal"),
            "forced": forced_summary,
        }

    return {
        "job": job_spec.name,
        "calibration": bool(job_spec.calibration),
        "level": ctx.level,
        "decode_tokens": DECODE_TOKENS,
        "events_path": _portable_path(events_path),
        "rows_path": _portable_path(rows_path),
        "forced_path": _portable_path(forced_path) if forced_path is not None else None,
        "walls": replay.walls,
        "depths": depths_out,
    }


def evaluate(
    run_data: dict[str, Any],
    base_data: dict[str, Any] | None,
    level: str,
    cls: str,
) -> CheckResult:
    """Evaluate check (b) metrics, exact/reordered/numeric verdict payloads, and calibration R/R_k."""
    del level
    primary_run, cal_run = _select_payloads(run_data)
    primary_base, cal_base = _select_payloads(base_data)

    run_depths: dict[str, Any] = dict((primary_run or {}).get("depths") or {})
    base_depths: dict[str, Any] = dict((primary_base or {}).get("depths") or {})
    base_events_by_id = _load_events_by_id(primary_base.get("events_path")) if primary_base else {}
    run_events_by_id = _load_events_by_id(primary_run.get("events_path")) if primary_run else {}

    is_subset = bool(base_depths) and set(run_depths) < set(base_depths)
    cache_keys = ("gen", "score") if is_subset else ("pre", "gen", "score")

    exact_digests: dict[str, Any] = {}
    decoded_sequences: list[dict[str, Any]] = []
    drift_by_depth: dict[str, float] = {}
    budget: list[dict[str, Any]] = []
    by_depth_metrics: dict[str, Any] = {}

    for label in _ordered_labels(run_depths):
        rd = run_depths[label]
        bd = base_depths.get(label)

        # Exact digests
        exact_digests[f"{label}.tokens"] = {
            "run": rd.get("tokens_sha256"),
            "baseline": bd.get("tokens_sha256") if bd else None,
            "depth": label,
        }
        exact_digests[f"{label}.rows"] = {
            "run": rd.get("rows_sha256"),
            "baseline": bd.get("rows_sha256") if bd else None,
            "depth": label,
        }
        run_ct = [rd.get("cached_tokens", {}).get(k) for k in cache_keys]
        base_ct = [bd.get("cached_tokens", {}).get(k) for k in cache_keys] if bd else None
        exact_digests[f"{label}.cached_tokens"] = {
            "run": run_ct,
            "baseline": base_ct,
            "depth": label,
        }

        # Reordered near-tie check
        diff_idx: int | None = None
        margin: float | None = None
        tokens_equal: bool | None = None
        rows_equal: bool | None = None
        if bd is None:
            decoded_sequences.append({"name": label, "depth": label, "equal": False, "first_diverge_margin": None})
        else:
            r_toks = list(rd.get("tokens") or ())
            b_toks = list(bd.get("tokens") or ())
            diff_idx = drift.first_difference(r_toks, b_toks)
            tokens_equal = diff_idx is None
            rows_equal = rd.get("rows_sha256") == bd.get("rows_sha256")
            if tokens_equal:
                margin = 0.0
                decoded_sequences.append({"name": label, "depth": label, "equal": True, "first_diverge_margin": 0.0})
            else:
                assert diff_idx is not None
                b_req_id = str(bd.get("request_id", f"d{bd.get('k', 1)}-score"))
                margin = _first_diverge_margin(base_events_by_id.get(b_req_id, []), int(bd["depth"]), diff_idx)
                decoded_sequences.append(
                    {"name": label, "depth": label, "equal": False, "first_diverge_margin": margin}
                )

        # Numeric forced KL
        mean_kl: float | None = None
        agreement: float | None = None
        if isinstance(rd.get("forced"), Mapping):
            mean_kl = float(rd["forced"]["mean_kl"])
            agreement = float(rd["forced"]["agreement"])
        elif bd is not None and tokens_equal:
            if rows_equal:
                mean_kl = 0.0
                agreement = 1.0
            else:
                r_req_id = str(rd.get("request_id", f"d{rd.get('k', 1)}-score"))
                b_req_id = str(bd.get("request_id", f"d{bd.get('k', 1)}-score"))
                r_ev = run_events_by_id.get(r_req_id, [])
                b_ev = base_events_by_id.get(b_req_id, [])
                if r_ev and b_ev:
                    fm = drift.forced_metrics(drift._rows(b_ev), drift._rows(r_ev))
                    if int(fm["positions"]) > 0:
                        mean_kl = float(np.mean(fm["kl"]))
                        agreement = float(np.mean(fm["agree"]))

        if mean_kl is not None:
            drift_by_depth[label] = mean_kl
        elif cls in ("numeric", "reordered") and label in verdicts.NUMERIC_DRIFT_BUDGET_DEPTHS:
            budget.append(
                {
                    "rule": f"{cls}.b.drift_kl",
                    "depth": label,
                    "value": None,
                    "bound": "missing baseline",
                    "pass": False,
                }
            )

        by_depth_metrics[label] = {
            "depth": rd.get("depth"),
            "target": rd.get("target"),
            "tokens_equal": tokens_equal,
            "rows_equal": rows_equal,
            "first_difference": diff_idx,
            "first_diverge_margin": margin,
            "mean_kl": mean_kl,
            "agreement": agreement,
            "decode_tok_s": rd.get("decode_tok_s"),
            "cached_tokens": rd.get("cached_tokens"),
        }

    baseline_meta: dict[str, Any] = {}
    metrics: dict[str, Any] = {"by_depth": by_depth_metrics}
    if cal_run is not None:
        r_by_depth, rk_by_depth = _compute_calibration_r(cal_run)
        baseline_meta = {"r_by_depth": r_by_depth, "rk_by_depth": rk_by_depth}
        metrics["r_by_depth"] = r_by_depth
        metrics["rk_by_depth"] = rk_by_depth

    numeric_data: dict[str, Any] = {"drift_by_depth": drift_by_depth}
    if cal_base is not None:
        base_r, _ = _compute_calibration_r(cal_base)
        numeric_data["r_by_depth"] = base_r

    return CheckResult(
        check_id=CHECK_ID,
        metrics=metrics,
        budget=budget,
        exact_digests=exact_digests,
        reordered_data={"decoded_sequences": decoded_sequences},
        numeric_data=numeric_data,
        baseline_meta=baseline_meta,
    )
