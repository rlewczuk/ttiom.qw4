# SPDX-License-Identifier: Apache-2.0
"""Tests for ttiom.eval.longgate.check_depth (Long Gate check (a): Teacher set and 6 depth spans)."""

import json
import math
import sys
import time
from pathlib import Path

import pytest

from ttiom.client import Engine
from ttiom.eval import cli
from ttiom.eval.longgate import (
    JobContext,
    JobSpec,
    load_builtin_checks,
    manifest,
    runner,
    unregister_check,
    verdicts,
)
from ttiom.eval.runs import Run, fake_ids
from ttiom.quality.rows import Row, read_rows, write_rows

TEACHER_MANIFEST_KEYS = (
    "teacher_set_ids",
    "teacher_set_rows",
    "teacher_long_ids",
    "teacher_long_rows",
)

# Stub engine speaking protocol 8 with Prompt Cache enabled, tracking Restore Points
# and recording every incoming request to a JSONL file (argv[1]).
_CACHE_STUB_ENGINE = """
import json, math, sys

log_path = __LOG_PATH__
build = {"ttiom_commit": "stub", "ttiom_dirty": False, "tt_metal_commit": "stub"}
config = {"memory.lock_host_variants": True, "moe.host_fill": True}
for ev in (
    {"type": "config", "protocol": 8, "build": build, "config": config},
    {"type": "cache_loaded", "ms": 0.0},
    {"type": "ready", "startup_ms": 0.0, "prompt_cache": {"enabled": True}},
    {"type": "host_cache_loaded", "ms": 0.0},
):
    print(json.dumps(ev), file=sys.stderr, flush=True)

restore_points = {}
stats = {"routed_picks": 10, "hot_picks": 10, "promotions": 0, "promotion_failures": 0, "evictions": 0}

with open(log_path, "a", encoding="utf-8") as log_f:
    for line in sys.stdin:
        req = json.loads(line)
        log_f.write(json.dumps(req, sort_keys=True) + "\\n")
        log_f.flush()
        rtype = req.get("type")
        tokens = req["tokens"]
        if rtype == "generate":
            cache = req.get("cache") or {}
            he = cache.get("history_end")
            if isinstance(he, int) and he > 0:
                restore_points[he] = list(tokens[:he])
            print(json.dumps({"type": "token", "id": req["id"], "token": 5, "text": "x", "ms": 0.1}), flush=True)
            print(
                json.dumps(
                    {
                        "type": "final",
                        "id": req["id"],
                        "finish_reason": "length",
                        "prompt_tokens": len(tokens),
                        "completion_tokens": 1,
                        "stats": stats,
                    }
                ),
                flush=True,
            )
        elif rtype == "score":
            start = int(req.get("start", 0))
            cached = start if (start > 0 and restore_points.get(start) == list(tokens[:start])) else 0
            for p in range(start, len(tokens) - 1):
                tgt = int(tokens[p + 1])
                top = [[tgt, -0.2], [(tgt + 1) % 256, -2.5]] + [
                    [(tgt + k) % 256, -4.0 - 0.01 * k] for k in range(2, 64)
                ]
                print(
                    json.dumps(
                        {
                            "type": "score",
                            "id": req["id"],
                            "pos": p,
                            "target": tgt,
                            "logp": -0.2,
                            "argmax": tgt,
                            "logp_argmax": -0.2,
                            "logp_eos": -10.0,
                            "top": top,
                        }
                    ),
                    flush=True,
                )
            print(
                json.dumps(
                    {
                        "type": "final",
                        "id": req["id"],
                        "finish_reason": "done",
                        "cached_tokens": cached,
                        "stats": stats,
                    }
                ),
                flush=True,
            )
"""


def _write_stub_engine(tmp_path: Path, log_path: Path, name: str = "stub-cache-engine") -> Path:
    path = tmp_path / name
    body = _CACHE_STUB_ENGINE.replace("__LOG_PATH__", repr(str(log_path)))
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_ids_file(path: Path, segments: dict[str, list[int]]) -> None:
    doc = {
        "version": "v1",
        "segments": [{"name": name, "ids": ids} for name, ids in segments.items()],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_manifest_contains_and_verifies_teacher_entries():
    doc = manifest.load_manifest()
    entries = doc["entries"]
    for key in TEACHER_MANIFEST_KEYS:
        assert key in entries, f"missing manifest key {key!r}"
        assert isinstance(entries[key].get("recipe"), dict)
        assert entries[key]["recipe"], f"empty recipe for {key!r}"

    assert entries["teacher_set_ids"]["root"] == "repo"
    assert entries["teacher_set_ids"]["path"] == "data/teacher/qwen4.ids.json"
    assert entries["teacher_set_rows"]["root"] == "data_dir"
    assert entries["teacher_set_rows"]["path"] == "teacher-qwen4/set/teacher.tsv"
    assert entries["teacher_long_ids"]["root"] == "data_dir"
    assert entries["teacher_long_ids"]["path"] == "teacher-qwen4/long/long.ids.json"
    assert entries["teacher_long_rows"]["root"] == "data_dir"
    assert entries["teacher_long_rows"]["path"] == "teacher-qwen4/long/teacher.tsv"

    resolved, digests = manifest.verify_manifest_keys(doc, TEACHER_MANIFEST_KEYS)
    assert set(resolved) == set(TEACHER_MANIFEST_KEYS)
    assert set(digests) == set(TEACHER_MANIFEST_KEYS)
    for key in TEACHER_MANIFEST_KEYS:
        assert resolved[key].is_file()
        assert digests[key] == entries[key]["sha256"]


def test_registration_constants_and_levels():
    unregister_check("a")
    plugins = load_builtin_checks()
    assert "a" in plugins
    plugin = plugins["a"]
    assert plugin.CHECK_ID == "a"
    assert plugin.SPAN_ENDS == (8192, 32768, 65536, 131072, 196608, 263603)
    assert plugin.SPAN_LEN == 2048
    assert plugin.SPAN_LABELS == ("8k", "32k", "64k", "128k", "192k", "263k")
    assert tuple(plugin.manifest_keys("reduced", "exact")) == TEACHER_MANIFEST_KEYS
    assert tuple(plugin.manifest_keys("full", "numeric")) == TEACHER_MANIFEST_KEYS

    red_plan = runner.build_job_plan("reduced", "exact", ("a",), plugins=plugins)
    full_plan = runner.build_job_plan("full", "numeric", ("a",), plugins=plugins)
    assert [j.name for j in red_plan] == ["reduced-long"]
    assert [j.name for j in full_plan] == ["full-long"]


def test_chained_span_scoring_order_restore_points_and_row_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from ttiom.eval.longgate import check_depth

    small_ends = (20, 40, 60, 80, 100, 120)
    small_len = 8
    monkeypatch.setattr(check_depth, "SPAN_ENDS", small_ends)
    monkeypatch.setattr(check_depth, "SPAN_LEN", small_len)

    set_ids_path = tmp_path / "set.ids.json"
    long_ids_path = tmp_path / "long.ids.json"
    _write_ids_file(set_ids_path, {"code": list(range(10, 21)), "docs": list(range(30, 41))})
    _write_ids_file(long_ids_path, {"long": [10 + (i % 100) for i in range(130)]})

    req_log = tmp_path / "requests.jsonl"
    stub = _write_stub_engine(tmp_path, req_log)
    job_dir = tmp_path / "reduced-long"
    job_dir.mkdir()

    ctx = JobContext(
        level="reduced",
        change_class="exact",
        run_dir=tmp_path,
        job_dir=job_dir,
        manifest={"version": 1, "entries": {}},
        resolved_paths={
            "teacher_set_ids": set_ids_path,
            "teacher_set_rows": tmp_path / "teacher_set.tsv",
            "teacher_long_ids": long_ids_path,
            "teacher_long_rows": tmp_path / "teacher_long.tsv",
        },
        baseline_dir=None,
        record_baseline=False,
        fake=False,
        checks=("a",),
    )
    job_spec = JobSpec("reduced-long", ("a",), 266_240, ("teacher-set", "teacher-long"))

    with Engine(engine=stub, fake=True, device_run=False) as engine:
        engine.wait_ready(timeout=10)
        payload = check_depth.run_job_part(ctx, job_spec, Run("reduced-long", engine, time.monotonic() + 30))

    reqs = [json.loads(line) for line in req_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    # 2 set scores (no prefix prefill) + 6 * (1 generate + 1 score) = 14 requests
    assert len(reqs) == 14
    assert reqs[0]["type"] == "score" and reqs[0].get("start", 0) == 0
    assert reqs[1]["type"] == "score" and reqs[1].get("start", 0) == 0

    span_reqs = reqs[2:]
    for idx, end in enumerate(small_ends):
        gen_req = span_reqs[2 * idx]
        score_req = span_reqs[2 * idx + 1]
        expected_p = end - small_len
        assert gen_req["type"] == "generate"
        assert gen_req["max_tokens"] == 1
        assert gen_req["cache"] == {"history_end": expected_p}
        assert len(gen_req["tokens"]) == expected_p
        assert score_req["type"] == "score"
        assert score_req["start"] == expected_p
        assert len(score_req["tokens"]) == end + 1

    assert payload["long_source"] == "teacher_long_ids"
    assert payload["span_cached_tokens"] == {
        label: end - small_len for label, end in zip(check_depth.SPAN_LABELS, small_ends, strict=True)
    }
    assert payload["span_row_counts"] == {label: small_len for label in check_depth.SPAN_LABELS}
    assert len(ctx.finals) == 8

    set_tsv = job_dir / "depth" / "set.tsv"
    spans_tsv = job_dir / "depth" / "spans.tsv"
    assert set_tsv.is_file()
    assert spans_tsv.is_file()
    assert (job_dir / "depth" / "set.events.jsonl").is_file()
    assert (job_dir / "depth" / "spans.events.jsonl").is_file()

    loaded_spans = read_rows(spans_tsv)
    assert tuple(loaded_spans.keys()) == check_depth.SPAN_LABELS
    for label, end in zip(check_depth.SPAN_LABELS, small_ends, strict=True):
        assert sorted(loaded_spans[label].keys()) == list(range(end - small_len, end))

    assert "set" in payload["exact_digests"]
    for label in check_depth.SPAN_LABELS:
        assert f"span.{label}" in payload["exact_digests"]


def test_long500_prefix_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from ttiom.eval.longgate import check_depth

    small_ends = (12, 16, 20, 24, 28, 32)
    small_len = 4
    monkeypatch.setattr(check_depth, "SPAN_ENDS", small_ends)
    monkeypatch.setattr(check_depth, "SPAN_LEN", small_len)

    set_ids_path = tmp_path / "set.ids.json"
    long_ids_path = tmp_path / "long.ids.json"
    long500_ids_path = tmp_path / "long500.ids.json"
    _write_ids_file(set_ids_path, {"code": list(range(10, 16))})
    _write_ids_file(long_ids_path, {"long": [20 + (i % 50) for i in range(40)]})
    _write_ids_file(long500_ids_path, {"long500": [100 + (i % 50) for i in range(60)]})

    job_spec = JobSpec("full-long", ("a", "b"), 524_288, ("teacher-set", "teacher-long", "long500"))

    # preserves_long_prefix: True -> uses long500[:33]
    req_log_yes = tmp_path / "req_yes.jsonl"
    stub_yes = _write_stub_engine(tmp_path, req_log_yes, "stub-yes")
    job_dir_yes = tmp_path / "job_yes"
    job_dir_yes.mkdir()
    ctx_yes = JobContext(
        level="full",
        change_class="numeric",
        run_dir=tmp_path,
        job_dir=job_dir_yes,
        manifest={
            "version": 1,
            "entries": {
                "long500_ids": {"recipe": {"preserves_long_prefix": True}},
            },
        },
        resolved_paths={
            "teacher_set_ids": set_ids_path,
            "teacher_set_rows": tmp_path / "teacher_set.tsv",
            "teacher_long_ids": long_ids_path,
            "teacher_long_rows": tmp_path / "teacher_long.tsv",
            "long500_ids": long500_ids_path,
        },
        baseline_dir=None,
        record_baseline=False,
        fake=False,
        checks=("a", "b"),
    )
    with Engine(engine=stub_yes, fake=True, device_run=False) as engine:
        engine.wait_ready(timeout=10)
        payload_yes = check_depth.run_job_part(ctx_yes, job_spec, Run("full-long", engine, time.monotonic() + 30))
    assert payload_yes["long_source"] == "long500"
    reqs_yes = [json.loads(line) for line in req_log_yes.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Last span score uses tokens from long500 (values >= 100)
    assert reqs_yes[-1]["tokens"][0] == 100

    # preserves_long_prefix: False -> falls back to teacher_long_ids
    req_log_no = tmp_path / "req_no.jsonl"
    stub_no = _write_stub_engine(tmp_path, req_log_no, "stub-no")
    job_dir_no = tmp_path / "job_no"
    job_dir_no.mkdir()
    ctx_no = JobContext(
        level="full",
        change_class="numeric",
        run_dir=tmp_path,
        job_dir=job_dir_no,
        manifest={
            "version": 1,
            "entries": {
                "long500_ids": {"recipe": {"preserves_long_prefix": False}},
            },
        },
        resolved_paths=dict(ctx_yes.resolved_paths),
        baseline_dir=None,
        record_baseline=False,
        fake=False,
        checks=("a", "b"),
    )
    with Engine(engine=stub_no, fake=True, device_run=False) as engine:
        engine.wait_ready(timeout=10)
        payload_no = check_depth.run_job_part(ctx_no, job_spec, Run("full-long", engine, time.monotonic() + 30))
    assert payload_no["long_source"] == "teacher_long_ids"
    reqs_no = [json.loads(line) for line in req_log_no.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert reqs_no[-1]["tokens"][0] == 20


# ---------------------------------------------------------------------------
# Synthetic row builders & evaluation / verdict tests
# ---------------------------------------------------------------------------

_TEST_SPAN_ENDS = (128, 256, 384, 512, 640, 768)
_TEST_SPAN_LEN = 128


def _make_row(
    pos: int,
    target: int,
    *,
    p0: float = 0.80,
    p1: float = 0.10,
    swap_top2: bool = False,
    logp_target_override: float | None = None,
) -> Row:
    """Build a synthetic 64-entry Row with known probabilities and margin.

    Token 0 = target, token 1 = (target + 1) % 200. When swap_top2=True, token 1 is argmax
    (with probability p0) and token 0 has probability p1.
    """
    tok0 = target
    tok1 = (target + 1) % 200
    rem_p = max(1e-9, (1.0 - p0 - p1) / 62.0)
    lp0 = math.log(p0)
    lp1 = math.log(p1)
    lpr = math.log(rem_p)
    if swap_top2:
        top = [(tok1, lp0), (tok0, lp1)]
        argmax, lp_argmax = tok1, lp0
        lp_target = lp1
    else:
        top = [(tok0, lp0), (tok1, lp1)]
        argmax, lp_argmax = tok0, lp0
        lp_target = lp0
    used = {tok0, tok1}
    cand = 0
    while len(top) < 64:
        if cand not in used:
            top.append((cand, lpr))
            used.add(cand)
        cand += 1
    if logp_target_override is not None:
        lp_target = logp_target_override
    return Row(pos, target, lp_target, argmax, lp_argmax, -12.0, tuple(top))


def _write_synthetic_bundle(
    root: Path,
    *,
    set_rows: dict[str, list[Row]],
    span_rows: dict[str, list[Row]],
    teacher_set_tsv: Path,
    teacher_long_tsv: Path,
    exact_digests: dict[str, str] | None = None,
    job_name: str = "reduced-long",
) -> dict:
    from ttiom.eval.longgate import check_depth

    root.mkdir(parents=True, exist_ok=True)
    set_tsv = root / "set.tsv"
    spans_tsv = root / "spans.tsv"
    write_rows(set_tsv, set_rows, eos=248046)
    write_rows(spans_tsv, span_rows, eos=248046)
    digests = exact_digests or {
        "set": "a" * 64,
        **{f"span.{label}": "b" * 64 for label in check_depth.SPAN_LABELS},
    }
    return {
        "job": job_name,
        "long_source": "teacher_long_ids",
        "set_tsv": str(set_tsv),
        "spans_tsv": str(spans_tsv),
        "teacher_set_rows": str(teacher_set_tsv),
        "teacher_long_rows": str(teacher_long_tsv),
        "span_labels": list(check_depth.SPAN_LABELS),
        "span_ends": list(_TEST_SPAN_ENDS),
        "span_len": _TEST_SPAN_LEN,
        "span_row_counts": {label: len(span_rows[label]) for label in check_depth.SPAN_LABELS},
        "span_cached_tokens": {
            label: end - _TEST_SPAN_LEN for label, end in zip(check_depth.SPAN_LABELS, _TEST_SPAN_ENDS, strict=True)
        },
        "exact_digests": digests,
    }


def _make_teacher_tsvs(
    tmp_path: Path, *, set_n: int = 200
) -> tuple[Path, Path, dict[str, list[Row]], dict[str, list[Row]]]:
    from ttiom.eval.longgate import check_depth

    # Confident positions: margin = ln(0.85) - ln(0.05) = 2.83 > 1.0 nats (every even pos).
    # Unconfident positions: margin = ln(0.45) - ln(0.40) = 0.118 < 1.0 nats (every odd pos).
    def teacher_row(pos: int) -> Row:
        tgt = (pos * 7 + 3) % 150
        if pos % 2 == 0:
            return _make_row(pos, tgt, p0=0.85, p1=0.05)
        return _make_row(pos, tgt, p0=0.45, p1=0.40)

    t_set = {"code": [teacher_row(p) for p in range(set_n)]}
    t_long_flat: list[Row] = []
    t_spans: dict[str, list[Row]] = {}
    for label, end in zip(check_depth.SPAN_LABELS, _TEST_SPAN_ENDS, strict=True):
        rows = [teacher_row(p) for p in range(end - _TEST_SPAN_LEN, end)]
        t_spans[label] = rows
        t_long_flat.extend(rows)

    t_set_tsv = tmp_path / "teacher_set.tsv"
    t_long_tsv = tmp_path / "teacher_long.tsv"
    write_rows(t_set_tsv, t_set, eos=248046)
    write_rows(t_long_tsv, {"long": t_long_flat}, eos=248046)
    return t_set_tsv, t_long_tsv, t_set, t_spans


def test_evaluate_metrics_and_paired_cis_synthetic(tmp_path: Path):
    from ttiom.eval.longgate import check_depth

    t_set_tsv, t_long_tsv, t_set, t_spans = _make_teacher_tsvs(tmp_path, set_n=200)

    # Identical run and baseline == Teacher => KL == 0, top1 == 1.0, top1_confident == 1.0, ppl == ppl_ref
    run_payload = _write_synthetic_bundle(
        tmp_path / "run",
        set_rows=t_set,
        span_rows=t_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
        job_name="reduced-long",
    )
    base_payload = _write_synthetic_bundle(
        tmp_path / "base",
        set_rows=t_set,
        span_rows=t_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
        job_name="full-long",  # job-name-agnostic lookup
    )

    res = check_depth.evaluate({"reduced-long": run_payload}, {"full-long": base_payload}, "reduced", "reordered")
    assert res.check_id == "a"
    m = res.metrics
    assert m["set"]["positions"] == 200
    assert m["set"]["confident"] == 100
    assert m["set"]["kl"] == pytest.approx(0.0, abs=1e-9)
    assert m["set"]["top1"] == pytest.approx(1.0)
    assert m["set"]["top1_confident"] == pytest.approx(1.0)
    assert m["set"]["ppl"] == pytest.approx(m["set"]["ppl_ref"], rel=1e-6)

    assert m["spans_all"]["positions"] == 6 * _TEST_SPAN_LEN
    assert m["spans_all"]["kl"] == pytest.approx(0.0, abs=1e-9)
    assert set(m["spans"].keys()) == set(check_depth.SPAN_LABELS)
    for label in check_depth.SPAN_LABELS:
        assert m["spans"][label]["positions"] == _TEST_SPAN_LEN
        assert m["spans"][label]["top1"] == pytest.approx(1.0)

    assert set(m["paired_cis"].keys()) == {"set", "spans_all", *check_depth.SPAN_LABELS}
    for scope_ci in m["paired_cis"].values():
        for metric_key in ("kl", "top1", "top1_confident"):
            assert scope_ci[metric_key]["delta"] == pytest.approx(0.0, abs=1e-9)
            assert scope_ci[metric_key]["lo"] <= 0.0 <= scope_ci[metric_key]["hi"]


def test_verdict_exact_match_mismatch_and_missing_baseline(tmp_path: Path):
    from ttiom.eval.longgate import check_depth

    t_set_tsv, t_long_tsv, t_set, t_spans = _make_teacher_tsvs(tmp_path, set_n=128)
    digests = {"set": "1" * 64, **{f"span.{label}": "2" * 64 for label in check_depth.SPAN_LABELS}}

    run_p = _write_synthetic_bundle(
        tmp_path / "run",
        set_rows=t_set,
        span_rows=t_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
        exact_digests=digests,
    )
    base_p = _write_synthetic_bundle(
        tmp_path / "base",
        set_rows=t_set,
        span_rows=t_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
        exact_digests=digests,
    )

    # Exact match -> pass
    res_ok = check_depth.evaluate({"reduced-long": run_p}, {"full-long": base_p}, "reduced", "exact")
    verdict_ok, rows_ok = verdicts.evaluate_verdict("exact", {"a": res_ok})
    assert verdict_ok == "pass"
    assert len(rows_ok) == 7

    # Single span mismatch -> fail
    bad_digests = dict(digests)
    bad_digests["span.263k"] = "f" * 64
    run_bad = _write_synthetic_bundle(
        tmp_path / "run_bad",
        set_rows=t_set,
        span_rows=t_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
        exact_digests=bad_digests,
    )
    res_bad = check_depth.evaluate({"reduced-long": run_bad}, {"full-long": base_p}, "reduced", "exact")
    verdict_bad, rows_bad = verdicts.evaluate_verdict("exact", {"a": res_bad})
    assert verdict_bad == "fail"
    failed_rules = [r["rule"] for r in rows_bad if not r["pass"]]
    assert failed_rules == ["exact.a.span.263k"]

    # Missing baseline -> fail
    res_nobase = check_depth.evaluate({"reduced-long": run_p}, None, "reduced", "exact")
    verdict_nobase, _ = verdicts.evaluate_verdict("exact", {"a": res_nobase})
    assert verdict_nobase == "fail"


def test_verdict_reordered_ci_contains_or_excludes_zero(tmp_path: Path):
    from ttiom.eval.longgate import check_depth

    t_set_tsv, t_long_tsv, t_set, t_spans = _make_teacher_tsvs(tmp_path, set_n=128)
    base_p = _write_synthetic_bundle(
        tmp_path / "base",
        set_rows=t_set,
        span_rows=t_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )

    # Identical at 8k and 263k, degraded ONLY at 64k -> reordered still passes (only 8k & 263k budgeted)
    spans_mid_bad = {label: list(rows) for label, rows in t_spans.items()}
    spans_mid_bad["64k"] = [_make_row(r.pos, r.target, p0=0.85, p1=0.05, swap_top2=True) for r in t_spans["64k"]]
    run_mid = _write_synthetic_bundle(
        tmp_path / "run_mid",
        set_rows=t_set,
        span_rows=spans_mid_bad,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    res_mid = check_depth.evaluate({"reduced-long": run_mid}, {"reduced-long": base_p}, "reduced", "reordered")
    v_mid, rows_mid = verdicts.evaluate_verdict("reordered", {"a": res_mid})
    assert v_mid == "pass"
    assert {r["depth"] for r in rows_mid} == {"8k", "263k"}

    # Systematic degradation at 8k -> CI excludes 0 -> fail
    spans_8k_bad = {label: list(rows) for label, rows in t_spans.items()}
    spans_8k_bad["8k"] = [_make_row(r.pos, r.target, p0=0.85, p1=0.05, swap_top2=True) for r in t_spans["8k"]]
    run_8k = _write_synthetic_bundle(
        tmp_path / "run_8k",
        set_rows=t_set,
        span_rows=spans_8k_bad,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    res_8k = check_depth.evaluate({"reduced-long": run_8k}, {"reduced-long": base_p}, "reduced", "reordered")
    v_8k, rows_8k = verdicts.evaluate_verdict("reordered", {"a": res_8k})
    assert v_8k == "fail"
    assert any(not r["pass"] and r["depth"] == "8k" for r in rows_8k)

    # Systematic degradation at 263k -> CI excludes 0 -> fail
    spans_263k_bad = {label: list(rows) for label, rows in t_spans.items()}
    spans_263k_bad["263k"] = [_make_row(r.pos, r.target, p0=0.85, p1=0.05, swap_top2=True) for r in t_spans["263k"]]
    run_263k = _write_synthetic_bundle(
        tmp_path / "run_263k",
        set_rows=t_set,
        span_rows=spans_263k_bad,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    res_263k = check_depth.evaluate({"reduced-long": run_263k}, {"reduced-long": base_p}, "reduced", "reordered")
    v_263k, rows_263k = verdicts.evaluate_verdict("reordered", {"a": res_263k})
    assert v_263k == "fail"
    assert any(not r["pass"] and r["depth"] == "263k" for r in rows_263k)

    # Strict improvement at 8k and 263k (baseline degraded vs Teacher, run matches Teacher) -> pass
    spans_base_degraded = {label: list(rows) for label, rows in t_spans.items()}
    for depth in ("8k", "263k"):
        spans_base_degraded[depth] = [
            _make_row(r.pos, r.target, p0=0.85, p1=0.05, swap_top2=True) for r in t_spans[depth]
        ]
    base_degraded = _write_synthetic_bundle(
        tmp_path / "base_degraded",
        set_rows=t_set,
        span_rows=spans_base_degraded,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    run_improved = _write_synthetic_bundle(
        tmp_path / "run_improved",
        set_rows=t_set,
        span_rows=t_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    res_imp = check_depth.evaluate(
        {"reduced-long": run_improved}, {"reduced-long": base_degraded}, "reduced", "reordered"
    )
    v_imp, rows_imp = verdicts.evaluate_verdict("reordered", {"a": res_imp})
    assert v_imp == "pass" and all(r["pass"] for r in rows_imp)
    imp_by_key = {(r["depth"], r["rule"]): r for r in rows_imp}
    for depth in ("8k", "263k"):
        kl_row = imp_by_key[(depth, "reordered.a.kl_ci95_no_degradation")]
        assert kl_row["value"][1] < 0.0
        assert kl_row["bound"] == "<= 0 (no degradation)"
        for metric in ("top1", "conf_top1"):
            m_row = imp_by_key[(depth, f"reordered.a.{metric}_ci95_no_degradation")]
            assert m_row["value"][0] > 0.0
            assert m_row["bound"] == ">= 0 (no degradation)"

    # Missing baseline -> fail with updated rule names and bound strings
    res_nobase = check_depth.evaluate({"reduced-long": run_mid}, None, "reduced", "reordered")
    v_nobase, rows_nobase = verdicts.evaluate_verdict("reordered", {"a": res_nobase})
    assert v_nobase == "fail" and all(not r["pass"] for r in rows_nobase)
    nobase_by_key = {(r["depth"], r["rule"]): r for r in rows_nobase}
    assert set(nobase_by_key) == {
        (depth, f"reordered.a.{metric}_ci95_no_degradation")
        for depth in ("8k", "263k")
        for metric in ("kl", "top1", "conf_top1")
    }
    for depth in ("8k", "263k"):
        assert nobase_by_key[(depth, "reordered.a.kl_ci95_no_degradation")]["bound"] == (
            "<= 0 (no degradation); missing baseline"
        )
        for metric in ("top1", "conf_top1"):
            assert nobase_by_key[(depth, f"reordered.a.{metric}_ci95_no_degradation")]["bound"] == (
                ">= 0 (no degradation); missing baseline"
            )


def test_verdict_numeric_all_budget_rules_pass_and_fail(tmp_path: Path):
    from ttiom.eval.longgate import check_depth

    t_set_tsv, t_long_tsv, t_set, t_spans = _make_teacher_tsvs(tmp_path, set_n=200)

    # Baseline with slight non-zero KL (p0 slightly perturbed from Teacher, same argmax)
    def base_row(r: Row) -> Row:
        if r.pos % 2 == 0:
            return _make_row(r.pos, r.target, p0=0.75, p1=0.10)
        return _make_row(r.pos, r.target, p0=0.43, p1=0.38)

    b_set = {"code": [base_row(r) for r in t_set["code"]]}
    b_spans = {label: [base_row(r) for r in rows] for label, rows in t_spans.items()}
    base_p = _write_synthetic_bundle(
        tmp_path / "base",
        set_rows=b_set,
        span_rows=b_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )

    # 1) Passing run (identical to baseline)
    run_ok = _write_synthetic_bundle(
        tmp_path / "run_ok",
        set_rows=b_set,
        span_rows=b_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    v_ok, _ = verdicts.evaluate_verdict(
        "numeric", {"a": check_depth.evaluate({"full-long": run_ok}, {"full-long": base_p}, "full", "numeric")}
    )
    assert v_ok == "pass"

    # 2) Failing KL ratio (> 1.25x) on a single span ("128k")
    kl_bad_spans = {label: list(rows) for label, rows in b_spans.items()}
    kl_bad_spans["128k"] = [
        _make_row(r.pos, r.target, p0=0.50, p1=0.25) if r.pos % 2 == 0 else r for r in b_spans["128k"]
    ]
    run_kl_bad = _write_synthetic_bundle(
        tmp_path / "run_kl_bad",
        set_rows=b_set,
        span_rows=kl_bad_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    v_kl, rows_kl = verdicts.evaluate_verdict(
        "numeric", {"a": check_depth.evaluate({"full-long": run_kl_bad}, {"full-long": base_p}, "full", "numeric")}
    )
    assert v_kl == "fail"
    assert any(not r["pass"] and r["rule"] == "numeric.a.masked_kl_ratio" and r["depth"] == "128k" for r in rows_kl)

    # 3) Failing top-1 (-0.5 pp) on set: flip 2 unconfident positions out of 200 (-1.0 pp), keep conf top-1 untouched
    top1_bad_set = {"code": list(b_set["code"])}
    for idx in (1, 3):  # odd positions are unconfident
        r = top1_bad_set["code"][idx]
        top1_bad_set["code"][idx] = _make_row(r.pos, r.target, p0=0.43, p1=0.38, swap_top2=True)
    run_top1 = _write_synthetic_bundle(
        tmp_path / "run_top1",
        set_rows=top1_bad_set,
        span_rows=b_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    v_top1, rows_top1 = verdicts.evaluate_verdict(
        "numeric", {"a": check_depth.evaluate({"full-long": run_top1}, {"full-long": base_p}, "full", "numeric")}
    )
    assert v_top1 == "fail"
    assert any(not r["pass"] and r["rule"] == "numeric.a.top1_delta_pp" and r["depth"] == "set" for r in rows_top1)

    # 4) Failing confident top-1 (-0.2 pp) on set: flip 1 confident position out of 100 (-1.0 pp)
    conf_bad_set = {"code": list(b_set["code"])}
    r0 = conf_bad_set["code"][0]
    conf_bad_set["code"][0] = _make_row(r0.pos, r0.target, p0=0.75, p1=0.10, swap_top2=True)
    run_conf = _write_synthetic_bundle(
        tmp_path / "run_conf",
        set_rows=conf_bad_set,
        span_rows=b_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    v_conf, rows_conf = verdicts.evaluate_verdict(
        "numeric", {"a": check_depth.evaluate({"full-long": run_conf}, {"full-long": base_p}, "full", "numeric")}
    )
    assert v_conf == "fail"
    assert any(not r["pass"] and r["rule"] == "numeric.a.conf_top1_delta_pp" and r["depth"] == "set" for r in rows_conf)

    # 5) Failing PPL (+1%) on spans_all: worsen logp_target by 0.02 nats (~+2% PPL) without changing top64/KL/top1
    ppl_bad_spans = {
        label: [
            _make_row(
                r.pos,
                r.target,
                p0=0.75 if r.pos % 2 == 0 else 0.43,
                p1=0.10 if r.pos % 2 == 0 else 0.38,
                logp_target_override=r.logp_target - 0.02,
            )
            for r in rows
        ]
        for label, rows in b_spans.items()
    }
    run_ppl = _write_synthetic_bundle(
        tmp_path / "run_ppl",
        set_rows=b_set,
        span_rows=ppl_bad_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    v_ppl, rows_ppl = verdicts.evaluate_verdict(
        "numeric", {"a": check_depth.evaluate({"full-long": run_ppl}, {"full-long": base_p}, "full", "numeric")}
    )
    assert v_ppl == "fail"
    assert any(not r["pass"] and r["rule"] == "numeric.a.ppl_delta_pct" and r["depth"] == "spans_all" for r in rows_ppl)

    # 6) Zero-KL guard: base_kl == 0 -> 0/0 == 1.0 (pass), >0/0 == inf (fail)
    zero_base = _write_synthetic_bundle(
        tmp_path / "zero_base",
        set_rows=t_set,
        span_rows=t_spans,
        teacher_set_tsv=t_set_tsv,
        teacher_long_tsv=t_long_tsv,
    )
    res_z_ok = check_depth.evaluate({"full-long": zero_base}, {"full-long": zero_base}, "full", "numeric")
    assert res_z_ok.numeric_data["kl_ratio"]["set"] == 1.0
    v_z_ok, _ = verdicts.evaluate_verdict("numeric", {"a": res_z_ok})
    assert v_z_ok == "pass"

    res_z_fail = check_depth.evaluate({"full-long": run_ok}, {"full-long": zero_base}, "full", "numeric")
    assert math.isinf(res_z_fail.numeric_data["kl_ratio"]["set"])
    v_z_fail, _ = verdicts.evaluate_verdict("numeric", {"a": res_z_fail})
    assert v_z_fail == "fail"


def test_end_to_end_longgate_runner_with_stub_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from ttiom.eval.longgate import check_depth

    small_ends = (20, 40, 60, 80, 100, 120)
    small_len = 8
    monkeypatch.setattr(check_depth, "SPAN_ENDS", small_ends)
    monkeypatch.setattr(check_depth, "SPAN_LEN", small_len)

    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_root))

    set_ids = data_root / "set.ids.json"
    long_ids = data_root / "long.ids.json"
    raw_set = [10 + i for i in range(17)]
    raw_long = [10 + (i % 80) for i in range(130)]
    _write_ids_file(set_ids, {"code": raw_set})
    _write_ids_file(long_ids, {"long": raw_long})

    # Build matching Teacher rows for set and long (targets match fake_ids mapping under --fake)
    f_set = fake_ids(raw_set)
    f_long = fake_ids(raw_long)
    t_set_rows = {"code": [_make_row(p, f_set[p + 1]) for p in range(len(f_set) - 1)]}
    t_long_rows = {"long": [_make_row(p, f_long[p + 1]) for p in range(len(f_long) - 1)]}
    t_set_tsv = data_root / "teacher_set.tsv"
    t_long_tsv = data_root / "teacher_long.tsv"
    write_rows(t_set_tsv, t_set_rows, eos=248046)
    write_rows(t_long_tsv, t_long_rows, eos=248046)

    manifest_path = tmp_path / "manifest.json"
    manifest_doc = {
        "version": 1,
        "entries": {
            "teacher_set_ids": {"root": "data_dir", "path": "set.ids.json", "sha256": manifest.sha256_file(set_ids)},
            "teacher_set_rows": {
                "root": "data_dir",
                "path": "teacher_set.tsv",
                "sha256": manifest.sha256_file(t_set_tsv),
            },
            "teacher_long_ids": {
                "root": "data_dir",
                "path": "long.ids.json",
                "sha256": manifest.sha256_file(long_ids),
            },
            "teacher_long_rows": {
                "root": "data_dir",
                "path": "teacher_long.tsv",
                "sha256": manifest.sha256_file(t_long_tsv),
            },
        },
    }
    manifest_path.write_text(json.dumps(manifest_doc), encoding="utf-8")

    stub = _write_stub_engine(tmp_path, tmp_path / "cli_reqs.jsonl", "stub-cli")
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    base_argv = [
        "longgate",
        "--level",
        "reduced",
        "--class",
        "exact",
        "--checks",
        "a",
        "--manifest",
        str(manifest_path),
        "--engine",
        str(stub),
        "--fake",
        "--timeout",
        "60",
    ]

    # First run without baseline: exit 3 (exact fail), writes valid summary.json and report.md
    rc1 = cli.main([*base_argv, "--out", str(out1)])
    assert rc1 == 3
    summary1 = json.loads((out1 / "summary.json").read_text(encoding="utf-8"))
    assert set(summary1["checks"]["a"]["spans"].keys()) == set(check_depth.SPAN_LABELS)
    assert (out1 / "report.md").is_file()

    # Second run self-compared against run1: exit 0 (exact pass)
    rc2 = cli.main([*base_argv, "--out", str(out2), "--baseline", str(out1)])
    assert rc2 == 0
    summary2 = json.loads((out2 / "summary.json").read_text(encoding="utf-8"))
    assert summary2["verdict"] == "pass"
