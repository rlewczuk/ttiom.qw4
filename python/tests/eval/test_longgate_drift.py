# SPDX-License-Identifier: Apache-2.0
"""Tests for ttiom.eval.longgate.check_drift (Long Gate check (b): depth-only self-drift and calibration)."""

import hashlib
import json
from pathlib import Path

import pytest

from ttiom.eval import cli, longgate
from ttiom.eval.longgate import verdicts
from ttiom.models import by_id

G = list(by_id("qwen4").generation_prompt)


def _synthetic_transcript(n_tokens: int = 1200) -> list[int]:
    """Synthetic transcript with an assistant turn boundary every 41 tokens."""
    ids: list[int] = []
    k = 0
    while len(ids) < n_tokens:
        ids += [1000 + (k * 13 + j) % 200 for j in range(37)] + G
        k += 1
    return ids[:n_tokens]


def _make_score_event(pos: int, target: int, top0_lp: float, top1_lp: float, req_id: str) -> dict:
    top = [[target, top0_lp], [(target + 1) % 64 + 3, top1_lp]]
    used = {top[0][0], top[1][0]}
    tid = 3
    while len(top) < 64:
        if tid not in used:
            top.append([tid, -12.0])
            used.add(tid)
        tid += 1
    return {
        "type": "score",
        "id": req_id,
        "pos": pos,
        "target": target,
        "logp": top0_lp,
        "argmax": target,
        "logp_argmax": top0_lp,
        "logp_eos": -12.0,
        "top": top,
    }


def _sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _make_payload(
    tmp_path: Path,
    name: str,
    depths_spec: dict[str, dict],
    *,
    calibration: bool = False,
    level: str = "full",
) -> dict:
    """Build a synthetic check_drift job payload and its events.jsonl file."""
    events_path = tmp_path / f"{name}.events.jsonl"
    event_lines: list[str] = []
    depths_out: dict[str, dict] = {}
    for k, (label, spec) in enumerate(depths_spec.items(), start=1):
        req_id = f"d{k}-score"
        depth = spec["depth"]
        tokens = list(spec["tokens"])
        margins = spec.get("margins", [1.5] * len(tokens))
        own_events = []
        for i, tok in enumerate(tokens):
            m = margins[i] if i < len(margins) else 1.5
            ev = _make_score_event(depth - 1 + i, tok, -0.1, -0.1 - m, req_id)
            own_events.append(ev)
            event_lines.append(json.dumps(ev, sort_keys=True))
        bare = [{kk: vv for kk, vv in e.items() if kk != "id"} for e in own_events]
        rows_sha = spec.get("rows_sha256", _sha256_json(bare))
        depths_out[label] = {
            "label": label,
            "k": k,
            "request_id": req_id,
            "depth": depth,
            "target": spec.get("target", depth),
            "turn": k,
            "tokens": tokens,
            "tokens_sha256": _sha256_json(tokens),
            "rows_sha256": rows_sha,
            "finish_reason": "length",
            "decode_tok_s": 42.0,
            "cached_tokens": spec.get("cached_tokens", {"pre": 0, "gen": depth - 1, "score": depth - 1}),
            "first_difference": spec.get("first_difference"),
            "tokens_equal": spec.get("tokens_equal"),
            "rows_equal": spec.get("rows_equal"),
            "forced": spec.get("forced"),
        }
    events_path.write_text("\n".join(event_lines) + "\n", encoding="utf-8")
    return {
        "job": name,
        "calibration": calibration,
        "level": level,
        "decode_tokens": len(next(iter(depths_spec.values()))["tokens"]),
        "events_path": str(events_path),
        "rows_path": str(tmp_path / f"{name}.rows.tsv"),
        "forced_path": None,
        "walls": {"replay_s": 0.1, "decode_s": 0.2, "score_s": 0.1},
        "depths": depths_out,
    }


def test_plugin_registration_manifest_keys_and_calibration_jobs():
    from ttiom.eval.longgate import check_drift

    assert check_drift.CHECK_ID == "b"
    assert check_drift.DRIFT_TARGETS == {"128k": 131072, "256k": 262144, "384k": 393216, "500k": 512000}
    assert check_drift.DECODE_TOKENS == 512
    assert check_drift.manifest_keys("reduced", "exact") == ["teacher_long_ids"]
    assert check_drift.manifest_keys("full", "numeric") == ["long500_ids"]

    cal_jobs = check_drift.calibration_jobs("full", "numeric")
    assert len(cal_jobs) == 1
    assert cal_jobs[0].checks == ("b",)
    assert cal_jobs[0].calibration is True
    assert ("qwen4.kv_format", "bf16") in cal_jobs[0].extra_keys
    assert check_drift.calibration_jobs("reduced", "exact") == []

    loaded = longgate.load_builtin_checks()
    assert "b" in loaded
    assert loaded["b"].CHECK_ID == "b"


def test_exact_verdict_bitwise_match_mismatch_and_cross_level(tmp_path):
    from ttiom.eval.longgate import check_drift

    base_full = _make_payload(
        tmp_path,
        "base-full",
        {
            "128k": {"depth": 82, "tokens": [10, 11, 12], "cached_tokens": {"pre": 0, "gen": 81, "score": 81}},
            "256k": {"depth": 164, "tokens": [20, 21, 22], "cached_tokens": {"pre": 82, "gen": 163, "score": 163}},
            "384k": {"depth": 246, "tokens": [30, 31, 32], "cached_tokens": {"pre": 164, "gen": 245, "score": 245}},
            "500k": {"depth": 328, "tokens": [40, 41, 42], "cached_tokens": {"pre": 246, "gen": 327, "score": 327}},
        },
    )

    # Identical full run -> exact pass
    res_ok = check_drift.evaluate({"full-long": base_full}, {"full-long": base_full}, "full", "exact")
    verdict, _ = verdicts.evaluate_verdict("exact", {"b": res_ok})
    assert verdict == "pass"

    # Cross-level reduced (256k only, pre cached_tokens=0) vs full baseline (pre cached_tokens=82) -> exact pass
    run_reduced = _make_payload(
        tmp_path,
        "run-reduced",
        {
            "256k": {"depth": 164, "tokens": [20, 21, 22], "cached_tokens": {"pre": 0, "gen": 163, "score": 163}},
        },
        level="reduced",
    )
    res_cross = check_drift.evaluate({"reduced-long": run_reduced}, {"full-long": base_full}, "reduced", "exact")
    verdict_cross, _ = verdicts.evaluate_verdict("exact", {"b": res_cross})
    assert verdict_cross == "pass"

    # Row digest mismatch -> exact fail
    run_bad_row = _make_payload(
        tmp_path,
        "run-bad-row",
        {
            "256k": {
                "depth": 164,
                "tokens": [20, 21, 22],
                "rows_sha256": "deadbeef" * 8,
                "cached_tokens": {"pre": 0, "gen": 163, "score": 163},
            },
        },
        level="reduced",
    )
    res_bad = check_drift.evaluate({"reduced-long": run_bad_row}, {"full-long": base_full}, "reduced", "exact")
    verdict_bad, rows_bad = verdicts.evaluate_verdict("exact", {"b": res_bad})
    assert verdict_bad == "fail"
    assert any(r["rule"] == "exact.b.256k.rows" and not r["pass"] for r in rows_bad)

    # Missing baseline -> exact fail
    res_nobase = check_drift.evaluate({"reduced-long": run_reduced}, None, "reduced", "exact")
    verdict_nobase, _ = verdicts.evaluate_verdict("exact", {"b": res_nobase})
    assert verdict_nobase == "fail"


def test_reordered_verdict_drift_budget_and_diagnostic_margins(tmp_path):
    from ttiom.eval.longgate import check_drift

    base_meta = {"r_by_depth": {"256k": 0.010}}

    # Baseline at 256k has wide margin 0.05 at index 2
    base = _make_payload(
        tmp_path,
        "base-reord",
        {
            "256k": {"depth": 164, "tokens": [20, 21, 22, 23], "margins": [0.5, 5e-4, 0.05, 0.5]},
        },
        level="reduced",
    )

    # Diverges at index 2 with wide margin 0.05, but forced drift_kl 0.020 <= 2*R -> pass,
    # with first_difference and first_diverge_margin still reported in metrics.
    run_pass = _make_payload(
        tmp_path,
        "run-reord-pass",
        {
            "256k": {
                "depth": 164,
                "tokens": [20, 21, 99, 23],
                "forced": {"positions": 512, "mean_kl": 0.020, "agreement": 0.9863},
            }
        },
        level="reduced",
    )
    res_pass = check_drift.evaluate({"reduced-long": run_pass}, {"reduced-long": base}, "reduced", "reordered")
    verdict_pass, rows_pass = verdicts.evaluate_verdict("reordered", {"b": res_pass}, base_meta)
    assert verdict_pass == "pass"
    assert [r["rule"] for r in rows_pass] == ["reordered.b.drift_kl"]
    d256 = res_pass.metrics["by_depth"]["256k"]
    assert d256["first_difference"] == 2
    assert d256["first_diverge_margin"] == pytest.approx(0.05, abs=1e-9)

    # Forced drift_kl 0.021 > 2*R (0.020) -> fail
    run_fail = _make_payload(
        tmp_path,
        "run-reord-fail",
        {
            "256k": {
                "depth": 164,
                "tokens": [20, 21, 99, 23],
                "forced": {"positions": 512, "mean_kl": 0.021, "agreement": 0.95},
            }
        },
        level="reduced",
    )
    res_fail = check_drift.evaluate({"reduced-long": run_fail}, {"reduced-long": base}, "reduced", "reordered")
    verdict_fail, rows_fail = verdicts.evaluate_verdict("reordered", {"b": res_fail}, base_meta)
    assert verdict_fail == "fail"
    assert [r["rule"] for r in rows_fail if not r["pass"]] == ["reordered.b.drift_kl"]

    # Missing baseline (no forced KL) -> fail closed with reordered.b.drift_kl
    run_nobase = _make_payload(
        tmp_path,
        "run-reord-nobase",
        {"256k": {"depth": 164, "tokens": [20, 21, 99, 23]}},
        level="reduced",
    )
    res_nobase = check_drift.evaluate({"reduced-long": run_nobase}, None, "reduced", "reordered")
    assert any(
        b["rule"] == "reordered.b.drift_kl" and b["depth"] == "256k" and not b["pass"] for b in res_nobase.budget
    )
    verdict_nobase, rows_nobase = verdicts.evaluate_verdict("reordered", {"b": res_nobase}, base_meta)
    assert verdict_nobase == "fail"
    assert [r["rule"] for r in rows_nobase if not r["pass"]] == ["reordered.b.drift_kl"]


def test_numeric_verdict_budgeted_depths_and_unbudgeted_128k(tmp_path):
    from ttiom.eval.longgate import check_drift

    r_by_depth = {"128k": 0.010, "256k": 0.010, "384k": 0.012, "500k": 0.015}
    base_meta = {"r_by_depth": r_by_depth}

    # 128k is huge (0.50 >> 2*R), while 256k/384k/500k are <= 2*R -> pass
    run_ok = _make_payload(
        tmp_path,
        "num-ok",
        {
            "128k": {"depth": 82, "tokens": [1], "forced": {"positions": 512, "mean_kl": 0.50, "agreement": 0.8}},
            "256k": {"depth": 164, "tokens": [2], "forced": {"positions": 512, "mean_kl": 0.020, "agreement": 0.99}},
            "384k": {"depth": 246, "tokens": [3], "forced": {"positions": 512, "mean_kl": 0.023, "agreement": 0.99}},
            "500k": {"depth": 328, "tokens": [4], "forced": {"positions": 512, "mean_kl": 0.030, "agreement": 0.98}},
        },
    )
    res_ok = check_drift.evaluate({"full-long": run_ok}, {"full-long": run_ok}, "full", "numeric")
    verdict_ok, rows_ok = verdicts.evaluate_verdict("numeric", {"b": res_ok}, base_meta)
    assert verdict_ok == "pass"
    assert {r["depth"] for r in rows_ok} == {"256k", "384k", "500k"}
    assert res_ok.metrics["by_depth"]["128k"]["mean_kl"] == pytest.approx(0.50)

    # 384k exceeds 2 * 0.012 = 0.024 -> fail
    run_fail = _make_payload(
        tmp_path,
        "num-fail",
        {
            "128k": {"depth": 82, "tokens": [1], "forced": {"positions": 512, "mean_kl": 0.001, "agreement": 1.0}},
            "256k": {"depth": 164, "tokens": [2], "forced": {"positions": 512, "mean_kl": 0.010, "agreement": 0.99}},
            "384k": {"depth": 246, "tokens": [3], "forced": {"positions": 512, "mean_kl": 0.025, "agreement": 0.95}},
            "500k": {"depth": 328, "tokens": [4], "forced": {"positions": 512, "mean_kl": 0.010, "agreement": 0.99}},
        },
    )
    res_fail = check_drift.evaluate({"full-long": run_fail}, {"full-long": run_ok}, "full", "numeric")
    verdict_fail, rows_fail = verdicts.evaluate_verdict("numeric", {"b": res_fail}, base_meta)
    assert verdict_fail == "fail"
    assert any(r["depth"] == "384k" and not r["pass"] for r in rows_fail)


def test_calibration_outputs_r_and_rk_by_depth(tmp_path):
    from ttiom.eval.longgate import check_drift

    primary = _make_payload(
        tmp_path,
        "cal-primary",
        {
            "128k": {"depth": 82, "tokens": [1]},
            "256k": {"depth": 164, "tokens": [2]},
            "384k": {"depth": 246, "tokens": [3]},
            "500k": {"depth": 328, "tokens": [4]},
        },
    )
    cal = _make_payload(
        tmp_path,
        "full-drift-cal-bf16",
        {
            "128k": {"depth": 82, "tokens": [1], "forced": {"positions": 512, "mean_kl": 0.002, "agreement": 0.99}},
            "256k": {"depth": 164, "tokens": [2], "forced": {"positions": 512, "mean_kl": 0.014, "agreement": 0.97}},
            "384k": {"depth": 246, "tokens": [3], "forced": {"positions": 512, "mean_kl": 0.006, "agreement": 0.98}},
            "500k": {"depth": 328, "tokens": [4], "forced": {"positions": 512, "mean_kl": 0.010, "agreement": 0.98}},
        },
        calibration=True,
    )
    # Overall mean = (0.002 + 0.014 + 0.006 + 0.010) / 4 = 0.008 > 0.005
    res = check_drift.evaluate({"full-long": primary, "full-drift-cal-bf16": cal}, None, "full", "numeric")
    rk = res.baseline_meta["rk_by_depth"]
    r = res.baseline_meta["r_by_depth"]
    assert rk == {
        "128k": pytest.approx(0.002),
        "256k": pytest.approx(0.014),
        "384k": pytest.approx(0.006),
        "500k": pytest.approx(0.010),
    }
    assert r == {
        "128k": pytest.approx(0.008),
        "256k": pytest.approx(0.014),
        "384k": pytest.approx(0.008),
        "500k": pytest.approx(0.010),
    }


def test_end_to_end_longgate_fake_record_baseline_and_compare(engine_bin, tmp_path, monkeypatch):
    from ttiom.eval.longgate import check_drift

    data_dir = tmp_path / "data"
    (data_dir / "longgate").mkdir(parents=True)
    (data_dir / "teacher-qwen4" / "long").mkdir(parents=True)

    full_ids = _synthetic_transcript(1200)
    short_ids = full_ids[:650]
    long500_path = data_dir / "longgate" / "long500.ids.json"
    long_path = data_dir / "teacher-qwen4" / "long" / "long.ids.json"
    long500_path.write_text(json.dumps({"version": "v1", "segments": [{"name": "long500", "ids": full_ids}]}))
    long_path.write_text(json.dumps({"version": "v1", "segments": [{"name": "long", "ids": short_ids}]}))

    manifest_path = tmp_path / "qwen4.json"
    manifest_doc = {
        "version": 1,
        "entries": {
            "long500_ids": {
                "root": "data_dir",
                "path": "longgate/long500.ids.json",
                "sha256": hashlib.sha256(long500_path.read_bytes()).hexdigest(),
            },
            "teacher_long_ids": {
                "root": "data_dir",
                "path": "teacher-qwen4/long/long.ids.json",
                "sha256": hashlib.sha256(long_path.read_bytes()).hexdigest(),
            },
        },
    }
    manifest_path.write_text(json.dumps(manifest_doc, indent=1))

    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    monkeypatch.setattr(
        check_drift,
        "DRIFT_TARGETS",
        {"128k": 220, "256k": 440, "384k": 680, "500k": 920},
    )
    monkeypatch.setattr(check_drift, "DECODE_TOKENS", 16)

    base_dir = tmp_path / "baseline"
    rc = cli.main(
        [
            "longgate",
            "--fake",
            "--level",
            "full",
            "--checks",
            "b",
            "--record-baseline",
            "--manifest",
            str(manifest_path),
            "--out",
            str(base_dir),
            "--set",
            "prompt_cache.min_tokens=16",
        ]
    )
    assert rc == 0
    rec = json.loads((base_dir / "qwen4-baseline.json").read_text())
    assert set(rec["r_by_depth"]) == {"128k", "256k", "384k", "500k"}
    assert set(rec["rk_by_depth"]) == {"128k", "256k", "384k", "500k"}
    assert all(v >= 0.005 for v in rec["r_by_depth"].values())
    assert (base_dir / "full-long" / "drift" / "events.jsonl").is_file()
    assert (base_dir / "full-drift-cal-bf16" / "drift" / "events.jsonl").is_file()

    # Reduced exact compare against full baseline -> exit 0
    red_dir = tmp_path / "reduced-run"
    rc_red = cli.main(
        [
            "longgate",
            "--fake",
            "--level",
            "reduced",
            "--class",
            "exact",
            "--checks",
            "b",
            "--baseline",
            str(base_dir),
            "--manifest",
            str(manifest_path),
            "--out",
            str(red_dir),
            "--set",
            "prompt_cache.min_tokens=16",
        ]
    )
    assert rc_red == 0
    red_summary = json.loads((red_dir / "summary.json").read_text())
    assert red_summary["verdict"] == "pass"
    assert list(red_summary["checks"]["b"]["by_depth"]) == ["256k"]

    # Full numeric compare against full baseline -> exit 0
    num_dir = tmp_path / "numeric-run"
    rc_num = cli.main(
        [
            "longgate",
            "--fake",
            "--level",
            "full",
            "--class",
            "numeric",
            "--checks",
            "b",
            "--baseline",
            str(base_dir),
            "--manifest",
            str(manifest_path),
            "--out",
            str(num_dir),
            "--set",
            "prompt_cache.min_tokens=16",
        ]
    )
    assert rc_num == 0
    num_summary = json.loads((num_dir / "summary.json").read_text())
    assert num_summary["verdict"] == "pass"
    assert {r["depth"] for r in num_summary["budget"]} == {"256k", "384k", "500k"}


def test_run_job_part_fails_fast_when_baseline_events_missing(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ttiom.eval import drift
    from ttiom.eval.errors import RunError
    from ttiom.eval.longgate import JobContext, JobSpec, check_drift

    ids = _synthetic_transcript(650)
    ids_path = tmp_path / "long.ids.json"
    ids_path.write_text(json.dumps({"version": "v1", "segments": [{"name": "long", "ids": ids}]}))

    monkeypatch.setattr(check_drift, "DRIFT_TARGETS", {"128k": 220, "256k": 440, "384k": 680, "500k": 920})
    monkeypatch.setattr(check_drift, "DECODE_TOKENS", 16)

    bounds = drift.boundaries(ids, by_id("qwen4").generation_prompt)
    depth_256 = drift.snap_depths(bounds, [440])[0]

    base_dir = tmp_path / "baseline"
    base_job_dir = base_dir / "reduced-long"
    base_job_dir.mkdir(parents=True)
    base_payload = _make_payload(
        tmp_path,
        "reduced-long",
        {"256k": {"depth": depth_256, "tokens": [10, 11, 12]}},
        level="reduced",
    )
    # Point events_path to a non-existent file (and do not create fallback under base_job_dir/drift/events.jsonl)
    base_payload["events_path"] = str(tmp_path / "does-not-exist.events.jsonl")
    (base_job_dir / "done.json").write_text(json.dumps({"payloads": {"b": base_payload}}))

    replay_called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal replay_called
        replay_called = True
        raise AssertionError("replay_depths must not be called when baseline events are missing")

    monkeypatch.setattr(drift, "replay_depths", _fail_if_called)

    ctx = JobContext(
        level="reduced",
        change_class="numeric",
        run_dir=tmp_path / "run",
        job_dir=tmp_path / "run" / "reduced-long",
        manifest={},
        resolved_paths={"teacher_long_ids": ids_path},
        baseline_dir=base_dir,
        record_baseline=False,
        fake=True,
        checks=("b",),
    )
    job_spec = JobSpec(name="reduced-long", checks=("b",), context_length=262_144, fixture_ids=("teacher_long",))
    fake_run = SimpleNamespace(engine=SimpleNamespace(ready_event={"prompt_cache": True}), left=lambda: 60.0)

    with pytest.raises(RunError, match="missing baseline score events"):
        check_drift.run_job_part(ctx, job_spec, fake_run)
    assert not replay_called


def test_run_job_part_falls_back_to_baseline_dir_events_and_guards_zero_positions(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace

    from ttiom.eval import drift
    from ttiom.eval.errors import RunError
    from ttiom.eval.longgate import JobContext, JobSpec, check_drift

    ids = _synthetic_transcript(650)
    ids_path = tmp_path / "long.ids.json"
    ids_path.write_text(json.dumps({"version": "v1", "segments": [{"name": "long", "ids": ids}]}))

    monkeypatch.setattr(check_drift, "DRIFT_TARGETS", {"128k": 220, "256k": 440, "384k": 680, "500k": 920})
    monkeypatch.setattr(check_drift, "DECODE_TOKENS", 16)

    bounds = drift.boundaries(ids, by_id("qwen4").generation_prompt)
    depth_256 = drift.snap_depths(bounds, [440])[0]

    base_dir = tmp_path / "moved-baseline"
    base_drift_dir = base_dir / "reduced-long" / "drift"
    base_drift_dir.mkdir(parents=True)
    base_payload = _make_payload(
        tmp_path,
        "reduced-long",
        {"256k": {"depth": depth_256, "tokens": [10, 11, 12]}},
        level="reduced",
    )
    shutil.move(base_payload["events_path"], base_drift_dir / "events.jsonl")
    # Stored events_path still points to the old location (now missing); fallback in base_dir should be found.
    (base_dir / "reduced-long" / "done.json").write_text(json.dumps({"payloads": {"b": base_payload}}))

    captured_base_events: dict = {}

    def _fake_replay(*args, **kwargs):
        captured_base_events.update(kwargs["base_events"])
        return drift.ReplayResult(
            depth_results=[
                {
                    "depth": depth_256,
                    "target": 440,
                    "turn": 1,
                    "tokens": [10, 11, 99],
                    "finish_reason": "length",
                    "decode_tok_s": 10.0,
                    "forced": {"positions": 0, "kl": [], "agree": []},
                }
            ],
            requests=[
                {"id": "d1-pre", "cached_tokens": 0},
                {"id": "d1-gen", "cached_tokens": depth_256 - 1},
                {"id": "d1-score", "cached_tokens": depth_256 - 1},
            ],
            own_rows={"d1": {}},
            forced_rows={},
            events_out=[],
            walls={},
        )

    monkeypatch.setattr(drift, "replay_depths", _fake_replay)

    ctx = JobContext(
        level="reduced",
        change_class="numeric",
        run_dir=tmp_path / "run",
        job_dir=tmp_path / "run" / "reduced-long",
        manifest={},
        resolved_paths={"teacher_long_ids": ids_path},
        baseline_dir=base_dir,
        record_baseline=False,
        fake=True,
        checks=("b",),
    )
    job_spec = JobSpec(name="reduced-long", checks=("b",), context_length=262_144, fixture_ids=("teacher_long",))
    fake_run = SimpleNamespace(engine=SimpleNamespace(ready_event={"prompt_cache": True}), left=lambda: 60.0)

    # Fallback loads base_events from base_dir, and 0 forced positions fails fast with RunError
    with pytest.raises(RunError, match="matched 0 positions"):
        check_drift.run_job_part(ctx, job_spec, fake_run)
    assert len(captured_base_events["d1-score"]) == 3


def test_evaluate_zero_shared_positions_does_not_produce_nan(tmp_path):
    from ttiom.eval.longgate import check_drift

    base = _make_payload(
        tmp_path,
        "base-disjoint",
        {"256k": {"depth": 164, "tokens": [20, 21, 22]}},
        level="reduced",
    )
    # Same tokens, different rows_sha256, but events are at disjoint positions (depth=200 vs 164)
    run = _make_payload(
        tmp_path,
        "run-disjoint",
        {"256k": {"depth": 200, "tokens": [20, 21, 22], "rows_sha256": "deadbeef" * 8}},
        level="reduced",
    )

    res = check_drift.evaluate({"reduced-long": run}, {"reduced-long": base}, "reduced", "numeric")
    assert res.metrics["by_depth"]["256k"]["mean_kl"] is None
    assert res.metrics["by_depth"]["256k"]["agreement"] is None
    assert "256k" not in res.numeric_data["drift_by_depth"]
    assert any(b["rule"] == "numeric.b.drift_kl" and b["depth"] == "256k" and not b["pass"] for b in res.budget)


def test_calibration_job_extends_timeout_without_affecting_regular_jobs(tmp_path, monkeypatch):
    import argparse
    import contextlib

    from ttiom.eval import longgate
    from ttiom.eval.longgate import runner

    observed: list[tuple[str, int]] = []

    class _FakeSession:
        def __init__(self, _kind, args):
            self.out = args.out
            self.overrides = list(args.set)
            self.fake = True
            self.timeout_s = args.timeout
            self.records = []

        @contextlib.contextmanager
        def engine(self, name: str, keys=()):
            observed.append((name, self.timeout_s))
            self.records.append(
                argparse.Namespace(wall_s=0.1, config={"build": {}}, memory=None, events=[], lock_wait_s=0)
            )
            yield object()

    class _StubCheck:
        def manifest_keys(self, level, change_class):
            return ()

        def calibration_jobs(self, level, change_class):
            return (
                longgate.JobSpec("full-drift-cal-bf16", ("b",), 524_288, ("long500",), (("qwen4.kv_format", "bf16"),)),
            )

        def run_job_part(self, ctx, job, engine_run):
            return {"ok": True}

        def evaluate(self, run_payloads, baseline_payloads, level, change_class):
            return longgate.CheckResult(check_id="b", metrics={}, budget=[], numeric_data={})

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text('{"version": 1, "entries": {}}\n', encoding="utf-8")

    monkeypatch.setattr(runner, "Session", _FakeSession)
    monkeypatch.setattr(longgate, "registered_checks", lambda: {"b": _StubCheck()})

    args = argparse.Namespace(
        level="full",
        change_class=None,
        baseline=None,
        record_baseline=True,
        checks="b",
        jobs=None,
        manifest=manifest_path,
        baseline_record=None,
        timeout=runner.MAX_TIMEOUT_S,
        spec=0,
        set=[],
        fake=True,
        model=None,
        engine=None,
        config=None,
        out=tmp_path / "out",
    )
    rc = runner.run(args)
    assert rc == 0
    assert observed == [
        ("full-long", runner.MAX_TIMEOUT_S),
        ("full-drift-cal-bf16", runner.CALIBRATION_TIMEOUT_S),
    ]
    assert runner.CALIBRATION_TIMEOUT_S > runner.MAX_TIMEOUT_S
