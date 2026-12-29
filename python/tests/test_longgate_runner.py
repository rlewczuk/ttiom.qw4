# SPDX-License-Identifier: Apache-2.0
"""Tests for ttiom.eval.longgate: plugin protocol, manifest hash lock, verdicts, CLI, scheduler, and resume."""

from pathlib import Path

import pytest


def test_plugin_protocol_and_registry(monkeypatch):
    from ttiom.eval import longgate

    class _FakePlugin:
        CHECK_ID = "a"

        def manifest_keys(self, level: str, cls: str) -> list[str]:
            return ["k1"]

        def run_job_part(self, ctx, job_spec, run) -> dict:
            return {"ok": True}

        def evaluate(self, run_data, base_data, level: str, cls: str):
            return longgate.CheckResult(check_id="a", metrics={"kl": 0.0})

    monkeypatch.setattr(longgate, "_REGISTRY", {})
    plugin = _FakePlugin()
    assert isinstance(plugin, longgate.CheckPlugin)
    assert longgate.ALL_CHECKS == ("a", "b", "c", "d", "e")
    assert longgate.get_check("a") is None

    longgate.register_check(plugin)
    assert longgate.get_check("a") is plugin
    assert longgate.registered_checks() == {"a": plugin}

    longgate.unregister_check("a")
    assert longgate.get_check("a") is None


def test_plugin_register_rejects_unknown_check_id(monkeypatch):
    from ttiom.eval import longgate

    class _BadPlugin:
        CHECK_ID = "z"

        def manifest_keys(self, level: str, cls: str) -> list[str]:
            return []

        def run_job_part(self, ctx, job_spec, run) -> dict:
            return {}

        def evaluate(self, run_data, base_data, level: str, cls: str):
            return longgate.CheckResult(check_id="z", metrics={})

    monkeypatch.setattr(longgate, "_REGISTRY", {})
    with pytest.raises(ValueError, match="Unknown check id"):
        longgate.register_check(_BadPlugin())


def test_plugin_load_builtin_checks_skips_missing_modules(monkeypatch):
    from ttiom.eval import longgate

    monkeypatch.setattr(longgate, "_REGISTRY", {})
    loaded = longgate.load_builtin_checks()
    assert isinstance(loaded, dict)
    for cid in loaded:
        assert cid in longgate.ALL_CHECKS


def test_plugin_dataclasses_defaults(tmp_path: Path):
    from ttiom.eval import longgate

    spec = longgate.JobSpec(
        name="reduced-long",
        checks=("a", "b", "e"),
        context_length=266_240,
        fixture_ids=("teacher-set", "teacher-long"),
    )
    assert spec.extra_keys == ()
    assert spec.calibration is False

    res = longgate.CheckResult(check_id="a", metrics={"set_kl": 0.01})
    assert res.budget == []
    assert res.exact_digests == {}
    assert res.baseline_meta == {}

    ctx = longgate.JobContext(
        level="reduced",
        change_class="exact",
        run_dir=tmp_path,
        job_dir=tmp_path / "reduced-long",
        manifest={"version": 1, "entries": {}},
        resolved_paths={},
        baseline_dir=None,
        record_baseline=False,
        fake=True,
        checks=("a", "b", "e"),
    )
    assert ctx.job_dir == tmp_path / "reduced-long"


# --- Step 2: Manifest & baseline metadata


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def test_manifest_load_and_verify_hash_lock(tmp_path: Path):
    import json

    from ttiom.eval.errors import RunError
    from ttiom.eval.longgate import manifest

    data_dir = tmp_path / "data"
    repo_root = tmp_path / "repo"
    f_data = data_dir / "longgate" / "fixture.json"
    f_repo = repo_root / "data" / "teacher" / "qwen4.ids.json"
    f_data.parent.mkdir(parents=True)
    f_repo.parent.mkdir(parents=True)
    f_data.write_bytes(b'{"tokens": [1, 2, 3]}\n')
    f_repo.write_bytes(b"[10, 20, 30]\n")

    manifest_path = tmp_path / "qwen4.json"
    doc = {
        "version": 1,
        "entries": {
            "fix.data": {
                "root": "data_dir",
                "path": "longgate/fixture.json",
                "sha256": _sha256_bytes(f_data.read_bytes()),
                "host": "ttb1",
                "recipe": {"kind": "test"},
            },
            "fix.repo": {
                "root": "repo",
                "path": "data/teacher/qwen4.ids.json",
                "sha256": _sha256_bytes(f_repo.read_bytes()),
                "host": "ttb1",
                "recipe": {},
            },
        },
    }
    manifest_path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")

    loaded = manifest.load_manifest(manifest_path)
    assert loaded["version"] == 1

    paths_map, digests = manifest.verify_manifest_keys(
        loaded, ["fix.data", "fix.repo"], data_dir=data_dir, repo_root=repo_root
    )
    assert paths_map == {"fix.data": f_data, "fix.repo": f_repo}
    assert digests["fix.data"] == doc["entries"]["fix.data"]["sha256"]
    assert digests["fix.repo"] == doc["entries"]["fix.repo"]["sha256"]

    # Missing key raises RunError
    with pytest.raises(RunError, match="missing.key"):
        manifest.verify_manifest_keys(loaded, ["missing.key"], data_dir=data_dir, repo_root=repo_root)

    # 1-byte tamper raises RunError naming the failing file
    raw = bytearray(f_data.read_bytes())
    raw[0] ^= 0x01
    f_data.write_bytes(bytes(raw))
    with pytest.raises(RunError, match=str(f_data.name)):
        manifest.verify_manifest_keys(loaded, ["fix.data"], data_dir=data_dir, repo_root=repo_root)

    # Missing file raises RunError naming the failing file
    f_repo.unlink()
    with pytest.raises(RunError, match=str(f_repo.name)):
        manifest.verify_manifest_keys(loaded, ["fix.repo"], data_dir=data_dir, repo_root=repo_root)


def test_manifest_malformed_raises(tmp_path: Path):
    from ttiom.eval.errors import RunError
    from ttiom.eval.longgate import manifest

    bad = tmp_path / "bad.json"
    bad.write_text("{not-json")
    with pytest.raises(RunError):
        manifest.load_manifest(bad)

    bad.write_text('{"version": 2, "entries": {}}')
    with pytest.raises(RunError, match="version"):
        manifest.load_manifest(bad)


def test_baseline_record_roundtrip_and_atomic(tmp_path: Path):
    from ttiom.eval.errors import RunError
    from ttiom.eval.longgate import manifest

    rec_path = tmp_path / "sub" / "qwen4-baseline.json"
    record = {
        "version": 1,
        "commit": "abc1234",
        "tt_metal_packages": "0.56.0",
        "model_sha256": "a" * 64,
        "baseline_dir": "longgate/baseline/abc1234-aaaaaaaa",
        "summary_sha256": "b" * 64,
        "r_by_depth": {"128k": 0.005, "256k": 0.007, "384k": 0.008, "500k": 0.009},
        "rk_by_depth": {"128k": 0.004, "256k": 0.006, "384k": 0.007, "500k": 0.008},
    }
    manifest.write_baseline_record(rec_path, record)
    assert [p.name for p in rec_path.parent.iterdir()] == ["qwen4-baseline.json"]
    assert manifest.load_baseline_record(rec_path) == record

    # Missing required field rejected
    incomplete = dict(record)
    del incomplete["r_by_depth"]
    with pytest.raises(RunError, match="r_by_depth"):
        manifest.write_baseline_record(rec_path, incomplete)


# --- Step 3: Change Class verdict engine


def test_verdict_exact_pass_and_fail():
    from ttiom.eval.longgate import CheckResult, verdicts

    passing = {
        "a": CheckResult("a", {}, exact_digests={"score_rows": {"run": "aaa", "baseline": "aaa", "depth": "set"}}),
        "e": CheckResult("e", {}, exact_digests={"probe_manifest": {"run": "bbb", "baseline": "bbb", "depth": "256k"}}),
    }
    verdict, rows = verdicts.evaluate_verdict("exact", passing)
    assert verdict == "pass"
    assert len(rows) == 2 and all(r["pass"] for r in rows)

    failing = {
        "a": CheckResult("a", {}, exact_digests={"score_rows": {"run": "aaa", "baseline": "aaa", "depth": "set"}}),
        "c": CheckResult("c", {}, exact_digests={"needles_reply": {"run": "ccc", "baseline": "ddd", "depth": "256k"}}),
    }
    verdict, rows = verdicts.evaluate_verdict("exact", failing)
    assert verdict == "fail"
    failed_rules = [r["rule"] for r in rows if not r["pass"]]
    assert failed_rules == ["exact.c.needles_reply"]


def test_verdict_reordered_boundaries():
    from ttiom.eval.longgate import CheckResult, verdicts

    baseline_meta = {"r_by_depth": {"256k": 0.01, "384k": 0.02, "500k": 0.03}}

    def _make_reordered(
        *,
        ci_kl=(-0.01, 0.01),
        ci_top1=(-0.001, 0.001),
        ci_conf_top1=(0.0, 0.0),
        drift_256k=0.02,
        schema_256k=1.0,
        tool_delta_256k=-2.0,
        qsa_self_256k=True,
        router_flips=5,
        qsa_flips=12,
        smoke_base=("n1", "n2"),
        smoke_run=("n1", "n2"),
    ):
        return {
            "a": CheckResult(
                "a",
                {},
                reordered_data={
                    "paired_cis": {
                        "8k": {"kl": ci_kl, "top1": ci_top1, "conf_top1": ci_conf_top1},
                        "263603": {"kl": (-0.02, 0.0), "top1": (0.0, 0.002), "conf_top1": (-0.001, 0.001)},
                    }
                },
            ),
            "b": CheckResult(
                "b",
                {},
                reordered_data={
                    "decoded_sequences": [
                        {"name": "256k", "depth": "256k", "equal": False, "first_diverge_margin": 0.05}
                    ]
                },
                numeric_data={"drift_by_depth": {"128k": 9.9, "256k": drift_256k}},
            ),
            "c": CheckResult(
                "c",
                {},
                reordered_data={
                    "smoke_500k": {"baseline_retrieved": list(smoke_base), "run_retrieved": list(smoke_run)}
                },
            ),
            "d": CheckResult(
                "d",
                {},
                reordered_data={
                    "decoded_sequences": [
                        {"name": "opencode_256k_c1", "depth": "256k", "equal": False, "first_diverge_margin": 0.07}
                    ]
                },
                numeric_data={
                    "by_depth": {
                        "256k": {
                            "schema_validity": schema_256k,
                            "tool_arg_match_delta_pp": tool_delta_256k,
                            "call_token_kl": 99.0,
                        }
                    }
                },
                budget=[
                    {
                        "rule": "reordered.d.call_token_kl",
                        "depth": "256k",
                        "value": 99.0,
                        "bound": "n/a",
                        "pass": False,
                    }
                ],
            ),
            "e": CheckResult(
                "e",
                {},
                reordered_data={"router_non_near_tie_flips": router_flips, "qsa_non_near_tie_flips": qsa_flips},
                numeric_data={"qsa_self_check": {"128k": True, "256k": qsa_self_256k}},
                budget=[
                    {
                        "rule": "probe.qsa_self_check",
                        "depth": "256k",
                        "value": qsa_self_256k,
                        "bound": "== true",
                        "pass": qsa_self_256k,
                    }
                ],
            ),
        }

    # Exact pass boundary: CI includes 0, drift <= 2*R, schema == 1.0, tool_arg_match >= -2.0,
    # qsa_self_check == True, all 500k smoke needles retrieved. Large decode margins and router/QSA flips do not fail.
    v, rows = verdicts.evaluate_verdict("reordered", _make_reordered(), baseline_meta)
    assert v == "pass" and all(r["pass"] for r in rows)
    assert not any("decode_near_tie" in r["rule"] for r in rows)
    assert not any("non_near_tie_flips" in r["rule"] for r in rows)
    assert not any("call_token_kl" in r["rule"] or r["rule"].startswith("probe.") for r in rows)
    assert not any(r["rule"] == "reordered.b.drift_kl" and r["depth"] == "128k" for r in rows)
    assert any(r["rule"] == "reordered.e.qsa_self_check" and r["depth"] == "256k" for r in rows)
    rows_8k = {r["rule"]: r for r in rows if r["depth"] == "8k"}
    assert rows_8k["reordered.a.kl_ci95_no_degradation"]["value"] == [-0.01, 0.01]
    assert rows_8k["reordered.a.kl_ci95_no_degradation"]["bound"] == "<= 0 (no degradation)"
    assert rows_8k["reordered.a.top1_ci95_no_degradation"]["value"] == [-0.001, 0.001]
    assert rows_8k["reordered.a.top1_ci95_no_degradation"]["bound"] == ">= 0 (no degradation)"
    assert rows_8k["reordered.a.conf_top1_ci95_no_degradation"]["value"] == [0.0, 0.0]
    assert rows_8k["reordered.a.conf_top1_ci95_no_degradation"]["bound"] == ">= 0 (no degradation)"

    # Strict improvement in Check (a) -> pass (kl hi < 0, top1 / conf_top1 lo > 0)
    v, rows = verdicts.evaluate_verdict(
        "reordered",
        _make_reordered(
            ci_kl=(-0.002, -0.0001),
            ci_top1=(0.0005, 0.002),
            ci_conf_top1=(0.0005, 0.002),
        ),
        baseline_meta,
    )
    assert v == "pass" and all(r["pass"] for r in rows)
    imp_8k = {r["rule"]: r for r in rows if r["depth"] == "8k"}
    assert imp_8k["reordered.a.kl_ci95_no_degradation"]["value"] == [-0.002, -0.0001]
    assert imp_8k["reordered.a.kl_ci95_no_degradation"]["bound"] == "<= 0 (no degradation)"
    assert imp_8k["reordered.a.top1_ci95_no_degradation"]["value"] == [0.0005, 0.002]
    assert imp_8k["reordered.a.top1_ci95_no_degradation"]["bound"] == ">= 0 (no degradation)"
    assert imp_8k["reordered.a.conf_top1_ci95_no_degradation"]["value"] == [0.0005, 0.002]
    assert imp_8k["reordered.a.conf_top1_ci95_no_degradation"]["bound"] == ">= 0 (no degradation)"

    # Strict degradation in any Check (a) metric -> fail on that exact rule
    degraded_cases = [
        ({"ci_kl": (0.001, 0.02)}, "reordered.a.kl_ci95_no_degradation"),
        ({"ci_top1": (-0.02, -0.001)}, "reordered.a.top1_ci95_no_degradation"),
        ({"ci_conf_top1": (-0.02, -0.001)}, "reordered.a.conf_top1_ci95_no_degradation"),
    ]
    for kw, expected_rule in degraded_cases:
        v, rows = verdicts.evaluate_verdict("reordered", _make_reordered(**kw), baseline_meta)
        assert v == "fail", kw
        assert [r["rule"] for r in rows if not r["pass"]] == [expected_rule], kw

    # NaN endpoint in any Check (a) metric -> fail closed
    nan = float("nan")
    for kw_name, expected_rule in (
        ("ci_kl", "reordered.a.kl_ci95_no_degradation"),
        ("ci_top1", "reordered.a.top1_ci95_no_degradation"),
        ("ci_conf_top1", "reordered.a.conf_top1_ci95_no_degradation"),
    ):
        for pair_val in ((nan, nan), (nan, 0.0), (0.0, nan)):
            v, rows = verdicts.evaluate_verdict("reordered", _make_reordered(**{kw_name: pair_val}), baseline_meta)
            assert v == "fail", (kw_name, pair_val)
            assert [r["rule"] for r in rows if not r["pass"]] == [expected_rule], (kw_name, pair_val)

    # Drift > 2 * R -> fail
    v, rows = verdicts.evaluate_verdict("reordered", _make_reordered(drift_256k=0.0201), baseline_meta)
    assert v == "fail"
    assert [r["rule"] for r in rows if not r["pass"]] == ["reordered.b.drift_kl"]

    # Missing R for budgeted depth -> fail closed
    v, rows = verdicts.evaluate_verdict("reordered", _make_reordered(), None)
    assert v == "fail"
    assert [r["rule"] for r in rows if not r["pass"]] == ["reordered.b.drift_kl"]

    # Schema validity < 1.0 or tool_arg_match_delta_pp < -2.0 -> fail
    v, rows = verdicts.evaluate_verdict("reordered", _make_reordered(schema_256k=0.99), baseline_meta)
    assert v == "fail" and [r["rule"] for r in rows if not r["pass"]] == ["reordered.d.schema_validity"]
    v, rows = verdicts.evaluate_verdict("reordered", _make_reordered(tool_delta_256k=-2.01), baseline_meta)
    assert v == "fail" and [r["rule"] for r in rows if not r["pass"]] == ["reordered.d.tool_arg_match_delta_pp"]

    # QSA self-check failure -> fail
    v, rows = verdicts.evaluate_verdict("reordered", _make_reordered(qsa_self_256k=False), baseline_meta)
    assert v == "fail" and [r["rule"] for r in rows if not r["pass"]] == ["reordered.e.qsa_self_check"]

    # Missing a 500K smoke needle -> fail
    v, rows = verdicts.evaluate_verdict("reordered", _make_reordered(smoke_run=("n1",)), baseline_meta)
    assert v == "fail" and [r["rule"] for r in rows if not r["pass"]] == ["reordered.c.smoke_500k_needles"]

    # Missing a 500K two-hop chain:* item is diagnostic (pass), while missing a direct fact:* item fails
    v, rows = verdicts.evaluate_verdict(
        "reordered",
        _make_reordered(smoke_base=("fact:f0", "fact:f1", "chain:chain_0"), smoke_run=("fact:f0", "fact:f1")),
        baseline_meta,
    )
    assert v == "pass" and all(r["pass"] for r in rows)

    v, rows = verdicts.evaluate_verdict(
        "reordered",
        _make_reordered(smoke_base=("fact:f0", "fact:f1", "chain:chain_0"), smoke_run=("fact:f0", "chain:chain_0")),
        baseline_meta,
    )
    assert v == "fail" and [r["rule"] for r in rows if not r["pass"]] == ["reordered.c.smoke_500k_needles"]


def test_verdict_numeric_boundaries_and_unbudgeted_exclusion():
    from ttiom.eval.longgate import CheckResult, verdicts

    baseline_meta = {"r_by_depth": {"256k": 0.01, "384k": 0.02, "500k": 0.03}}

    def _make_numeric(
        *,
        kl_8k=1.25,
        top1_set=-0.5,
        conf_pooled=-0.2,
        ppl_set=1.0,
        drift_500k=0.06,
        needles_500k_s1=("n1", "chain1"),
        schema_256k=1.0,
        tool_delta_500k=-2.0,
    ):
        return {
            "a": CheckResult(
                "a",
                {},
                numeric_data={
                    "kl_ratio": {"set": 1.0, "pooled": 1.1, "8k": kl_8k},
                    "top1_delta_pp": {"set": top1_set, "pooled": 0.0},
                    "conf_top1_delta_pp": {"set": 0.0, "pooled": conf_pooled},
                    "ppl_delta_pct": {"set": ppl_set, "pooled": 0.5},
                },
            ),
            "b": CheckResult(
                "b",
                {},
                numeric_data={"drift_by_depth": {"128k": 9.9, "256k": 0.02, "384k": 0.04, "500k": drift_500k}},
            ),
            "c": CheckResult(
                "c",
                {},
                numeric_data={
                    "needles": [
                        {
                            "depth": "500k",
                            "seed": 1,
                            "baseline_retrieved": ["n1", "chain1"],
                            "run_retrieved": list(needles_500k_s1),
                        }
                    ]
                },
            ),
            "d": CheckResult(
                "d",
                {},
                numeric_data={
                    "by_depth": {
                        "256k": {"schema_validity": schema_256k, "tool_arg_match_delta_pp": 0.0, "call_token_kl": 99.0},
                        "500k": {"schema_validity": 1.0, "tool_arg_match_delta_pp": tool_delta_500k},
                    }
                },
                budget=[
                    {"rule": "numeric.d.call_token_kl", "depth": "256k", "value": 99.0, "bound": "n/a", "pass": False}
                ],
            ),
            "e": CheckResult(
                "e",
                {"qsa_overlap": 0.5},
                budget=[{"rule": "probe.qsa_overlap", "depth": "500k", "value": 0.5, "bound": "n/a", "pass": False}],
            ),
        }

    # Exact boundary values all pass; check (e) and call_token_kl are NOT budgeted
    v, rows = verdicts.evaluate_verdict("numeric", _make_numeric(), baseline_meta)
    assert v == "pass" and all(r["pass"] for r in rows)
    assert not any("call_token_kl" in r["rule"] or r["rule"].startswith("probe.") or ".e." in r["rule"] for r in rows)
    # 128k drift is not budgeted even though 9.9 > 2*R
    assert not any(r["rule"] == "numeric.b.drift_kl" and r["depth"] == "128k" for r in rows)

    # Exceeding each numeric threshold fails the exact expected rule
    cases = [
        ({"kl_8k": 1.2501}, "numeric.a.masked_kl_ratio"),
        ({"top1_set": -0.51}, "numeric.a.top1_delta_pp"),
        ({"conf_pooled": -0.21}, "numeric.a.conf_top1_delta_pp"),
        ({"ppl_set": 1.01}, "numeric.a.ppl_delta_pct"),
        ({"drift_500k": 0.0601}, "numeric.b.drift_kl"),
        ({"needles_500k_s1": ("n1",)}, "numeric.c.needles_s1"),
        ({"schema_256k": 0.99}, "numeric.d.schema_validity"),
        ({"tool_delta_500k": -2.01}, "numeric.d.tool_arg_match_delta_pp"),
    ]
    for kw, expected_rule in cases:
        v, rows = verdicts.evaluate_verdict("numeric", _make_numeric(**kw), baseline_meta)
        assert v == "fail", kw
        assert [r["rule"] for r in rows if not r["pass"]] == [expected_rule], kw


def test_verdict_empty_budget_rows_fails_for_budgeted_checks():
    from ttiom.eval.longgate import CheckResult, verdicts

    for cls in ("exact", "reordered", "numeric"):
        v, rows = verdicts.evaluate_verdict(cls, {"a": CheckResult("a", {})})
        assert v == "fail", cls
        assert len(rows) == 1
        assert rows[0]["rule"] == f"{cls}.empty"
        assert rows[0]["pass"] is False

    # Check (e) drift/flips are unbudgeted in numeric and reordered modes, so empty rows passes when only (e) runs.
    for cls in ("numeric", "reordered"):
        v, rows = verdicts.evaluate_verdict(cls, {"e": CheckResult("e", {"qsa_overlap": 0.9})})
        assert v == "pass", cls
        assert rows == [], cls

    # In exact mode, check (e) IS budgeted (probe files), so empty rows must fail.
    v, rows = verdicts.evaluate_verdict("exact", {"e": CheckResult("e", {})})
    assert v == "fail"
    assert [r["rule"] for r in rows] == ["exact.empty"]


# --- Step 4: CLI options, validation, job plan, and COMMANDS registration


def test_cli_registered_and_help(capsys):
    from ttiom.eval import cli

    assert "longgate" in cli.COMMANDS
    cmd = cli.COMMANDS["longgate"]
    assert cmd.timeout_s == 1350
    assert cmd.spec_default == 0

    assert cli.main(["longgate", "--help"]) == 0
    out = capsys.readouterr().out
    for flag in ("--level", "--class", "--baseline", "--record-baseline", "--checks", "--jobs", "--timeout", "--spec"):
        assert flag in out


def test_cli_defaults_and_validation(capsys):
    from ttiom.eval import cli
    from ttiom.eval.longgate import runner

    # Defaults: reduced -> exact, full -> numeric, timeout=1350, spec=0
    args_red = cli.parser().parse_args(["longgate", "--level", "reduced"])
    cfg_red = runner.validate_args(args_red)
    assert cfg_red.change_class == "exact"
    assert args_red.timeout == 1350
    assert args_red.spec == 0
    assert cfg_red.checks == ("a", "b", "c", "d", "e")

    args_full = cli.parser().parse_args(["longgate", "--level", "full"])
    cfg_full = runner.validate_args(args_full)
    assert cfg_full.change_class == "numeric"

    # Rejections with exit 2
    bad_invocations = [
        ["longgate", "--level", "reduced", "--timeout", "1351"],
        ["longgate", "--level", "reduced", "--spec", "1"],
        ["longgate", "--level", "reduced", "--jobs", "0"],
        ["longgate", "--level", "reduced", "--record-baseline"],
        ["longgate", "--level", "full", "--record-baseline", "--baseline", "/tmp/base"],
        ["longgate", "--level", "reduced", "--record-baseline", "--baseline", "/tmp/base"],
        ["longgate", "--level", "reduced", "--checks", "a,z"],
        ["longgate", "--level", "reduced", "--checks", ""],
    ]
    for argv in bad_invocations:
        assert cli.main(argv) == 2, argv


def test_job_plan_tables_and_filtering():
    from ttiom.eval.longgate import ALL_CHECKS, runner

    red_exact = runner.build_job_plan("reduced", "exact", ALL_CHECKS)
    assert [j.name for j in red_exact] == ["reduced-long", "reduced-needles-agent"]
    assert red_exact[0].checks == ("a", "e", "b")
    assert [j.context_length for j in red_exact] == [266_240, 262_144]

    red_reord = runner.build_job_plan("reduced", "reordered", ALL_CHECKS)
    assert [j.name for j in red_reord] == ["reduced-long", "reduced-needles-agent", "smoke-needles-500k"]
    assert red_reord[0].checks == ("a", "e", "b")
    assert red_reord[2].context_length == 524_288

    expected_full_needles = [
        "full-needles-256k-s1",
        "full-needles-384k-s1",
        "full-needles-500k-s1",
        "full-needles-256k-s2",
        "full-needles-384k-s2",
        "full-needles-500k-s2",
        "full-needles-256k-s3",
        "full-needles-384k-s3",
        "full-needles-500k-s3",
    ]
    full_num = runner.build_job_plan("full", "numeric", ALL_CHECKS)
    assert [j.name for j in full_num] == [
        "full-long",
        *expected_full_needles,
        "full-agent-opencode-256k",
        "full-agent-omp-256k",
        "full-agent-opencode-500k",
        "full-agent-omp-500k",
    ]
    assert len(full_num) == 14
    assert full_num[0].checks == ("a", "e", "b")
    assert all(j.context_length == 524_288 for j in full_num)

    # Check filtering drops jobs with no matching checks
    only_c = runner.build_job_plan("full", "numeric", ("c",))
    assert [j.name for j in only_c] == expected_full_needles
    assert all(j.checks == ("c",) for j in only_c)
    assert [j.fixture_ids for j in only_c] == [
        (f"needles-{depth}-s{seed}",) for seed in (1, 2, 3) for depth in ("256k", "384k", "500k")
    ]


# --- Step 5: Scheduler, hash lock pre-flight, resume, --jobs N, telemetry, verdicts, --record-baseline


def _make_stub_body(hot_picks: int = 4, routed_picks: int = 4, log_argv_path: Path | None = None) -> str:
    log_line = (
        f"open({str(log_argv_path)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        if log_argv_path is not None
        else ""
    )
    return (
        log_line
        + f"""
stats = {{
    "routed_picks": {routed_picks}, "hot_picks": {hot_picks},
    "promotions": 0, "promotion_failures": 0, "evictions": 0,
}}
for line in sys.stdin:
    req = json.loads(line)
    ev = {{"type": "final", "id": req["id"], "finish_reason": "done", "prompt_tokens": 1, "stats": stats}}
    print(json.dumps(ev), flush=True)
"""
    )


def _setup_manifest(tmp_path: Path, data_dir: Path) -> tuple[Path, Path]:
    import json

    fix = data_dir / "longgate" / "sample.json"
    fix.parent.mkdir(parents=True, exist_ok=True)
    fix.write_text('{"ok": true}\n')
    mpath = tmp_path / "qwen4.json"
    doc = {
        "version": 1,
        "entries": {
            "sample.fix": {
                "root": "data_dir",
                "path": "longgate/sample.json",
                "sha256": _sha256_bytes(fix.read_bytes()),
                "host": "ttb1",
                "recipe": {},
            }
        },
    }
    mpath.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return mpath, fix


class _StubCheckPlugin:
    def __init__(
        self,
        check_id: str,
        *,
        keys: list[str] | None = None,
        pass_exact: bool = True,
        calibration: bool = False,
        calls: list[str] | None = None,
    ):
        self.CHECK_ID = check_id
        self._keys = list(keys or [])
        self._pass_exact = pass_exact
        self._calibration = calibration
        self.calls = calls if calls is not None else []

    def manifest_keys(self, level: str, cls: str) -> list[str]:
        return list(self._keys)

    def calibration_jobs(self, level: str, cls: str):
        from ttiom.eval.longgate import JobSpec

        if not self._calibration:
            return []
        return [
            JobSpec(
                name="cal-bf16-drift",
                checks=(self.CHECK_ID,),
                context_length=262_144,
                fixture_ids=("long500",),
                extra_keys=(("qwen4.kv_format", "bf16"),),
                calibration=True,
            )
        ]

    def run_job_part(self, ctx, job_spec, run) -> dict:
        self.calls.append(job_spec.name)
        # Send one tiny score request so the stub emits a final event with stats telemetry
        res = run.engine.score([1, 2], id=f"r-{self.CHECK_ID}", timeout=run.left())
        return {
            "job": job_spec.name,
            "check": self.CHECK_ID,
            "cal": job_spec.calibration,
            "ok": res.final["finish_reason"] == "done",
            "final": res.final,
        }

    def evaluate(self, run_data, base_data, level: str, cls: str):
        from ttiom.eval.longgate import CheckResult

        base_digest = "same" if self._pass_exact else "different"
        meta = (
            {"r_by_depth": {"256k": 0.01, "500k": 0.02}, "rk_by_depth": {"256k": 0.008, "500k": 0.015}}
            if self.CHECK_ID == "b"
            else {}
        )
        return CheckResult(
            check_id=self.CHECK_ID,
            metrics={"jobs_seen": sorted(run_data.keys())},
            exact_digests={"out": {"run": "same", "baseline": base_digest, "depth": "256k"}},
            baseline_meta=meta,
        )


def test_runner_hash_lock_tamper_starts_no_engine(tmp_path: Path, monkeypatch, capsys):
    from ttiom.eval import cli, longgate

    from .eval.conftest import marker_head, write_stub

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath, fix = _setup_manifest(tmp_path, data_dir)

    # Tamper 1 byte in the fixture file
    raw = bytearray(fix.read_bytes())
    raw[0] ^= 0x01
    fix.write_bytes(bytes(raw))

    marker = tmp_path / "engine_started"
    stub = write_stub(tmp_path / "stub-engine", _make_stub_body(), head=marker_head(marker))

    monkeypatch.setattr(longgate, "_REGISTRY", {})
    monkeypatch.setattr(longgate, "load_builtin_checks", lambda: longgate.registered_checks())
    longgate.register_check(_StubCheckPlugin("a", keys=["sample.fix"]))

    rc = cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--checks",
            "a",
            "--fake",
            "--engine",
            str(stub),
            "--manifest",
            str(mpath),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1
    assert not marker.exists()
    assert fix.name in capsys.readouterr().err


def test_runner_jobs_resume_and_input_invalidation(tmp_path: Path, monkeypatch):
    import json

    from ttiom.eval import cli, longgate

    from .eval.conftest import write_stub

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath, _ = _setup_manifest(tmp_path, data_dir)
    argv_log = tmp_path / "argv.log"
    stub = write_stub(tmp_path / "stub-engine", _make_stub_body(hot_picks=4, routed_picks=4, log_argv_path=argv_log))

    calls_a: list[str] = []
    calls_c: list[str] = []
    monkeypatch.setattr(longgate, "_REGISTRY", {})
    monkeypatch.setattr(longgate, "load_builtin_checks", lambda: longgate.registered_checks())
    longgate.register_check(_StubCheckPlugin("a", keys=["sample.fix"], calls=calls_a))
    longgate.register_check(_StubCheckPlugin("c", keys=["sample.fix"], calls=calls_c))

    out_dir = tmp_path / "out"
    base_cmd = [
        "longgate",
        "--level",
        "reduced",
        "--checks",
        "a,c",
        "--fake",
        "--engine",
        str(stub),
        "--manifest",
        str(mpath),
        "--out",
        str(out_dir),
    ]

    # Run 1: --jobs 1 executes only reduced-long and exits 4 (incomplete)
    assert cli.main([*base_cmd, "--jobs", "1"]) == 4
    assert calls_a == ["reduced-long"] and calls_c == []
    assert (out_dir / "reduced-long" / "done.json").is_file()
    assert not (out_dir / "reduced-needles-agent" / "done.json").exists()
    s1 = json.loads((out_dir / "summary.json").read_text())
    assert s1["verdict"] == "incomplete"
    assert [j["status"] for j in s1["jobs"]] == ["done", "pending"]

    # Run 2: resume skips reduced-long, runs reduced-needles-agent, exits 0 (pass)
    assert cli.main(base_cmd) == 0
    assert calls_a == ["reduced-long"]  # skipped!
    assert calls_c == ["reduced-needles-agent"]
    s2 = json.loads((out_dir / "summary.json").read_text())
    assert s2["verdict"] == "pass"
    assert [j["status"] for j in s2["jobs"]] == ["done", "done"]
    assert all(j["hot_share"] == 1.0 and j["hot_share_warning"] is False for j in s2["jobs"])
    assert (out_dir / "report.md").is_file()

    # Run 3: mutating input hash via --set invalidates done.json and reruns both jobs; --set wins over fixed keys
    assert cli.main([*base_cmd, "--set", "sessions=2"]) == 0
    assert calls_a == ["reduced-long", "reduced-long"]
    assert calls_c == ["reduced-needles-agent", "reduced-needles-agent"]
    logged = [json.loads(line) for line in argv_log.read_text().splitlines()]
    last_argv = logged[-1]
    set_vals = [last_argv[i + 1] for i, tok in enumerate(last_argv) if tok == "--set"]
    assert set_vals.index("sessions=1") < len(set_vals) - 1 - set_vals[::-1].index("sessions=2")


def test_runner_fail_verdict_and_hot_share_warning(tmp_path: Path, monkeypatch):
    import json

    from ttiom.eval import cli, longgate

    from .eval.conftest import write_stub

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath, _ = _setup_manifest(tmp_path, data_dir)
    # 50% hot share (< 100%) triggers warning
    stub = write_stub(tmp_path / "stub-engine", _make_stub_body(hot_picks=1, routed_picks=2))

    monkeypatch.setattr(longgate, "_REGISTRY", {})
    monkeypatch.setattr(longgate, "load_builtin_checks", lambda: longgate.registered_checks())
    longgate.register_check(_StubCheckPlugin("a", keys=["sample.fix"], pass_exact=False))

    out_dir = tmp_path / "out"
    rc = cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--checks",
            "a",
            "--fake",
            "--engine",
            str(stub),
            "--manifest",
            str(mpath),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 3
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["verdict"] == "fail"
    assert any(not r["pass"] for r in summary["budget"])
    job = summary["jobs"][0]
    assert job["wall_s"] is not None and job["wall_s"] >= 0
    assert "lock_wait_s" not in job
    assert "peak_rss" in job and "cap_honoured" in job
    assert job["hot_share"] == pytest.approx(0.5)
    assert job["hot_share_warning"] is True
    md = (out_dir / "report.md").read_text()
    assert "hot_share" in md.lower() and "warning" in md.lower()
    assert "exact.a.out" in md


def test_runner_record_baseline_schema_and_calibration(tmp_path: Path, monkeypatch):
    import json

    from ttiom.eval import cli, longgate
    from ttiom.eval.longgate import manifest

    from .eval.conftest import write_stub

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath, _ = _setup_manifest(tmp_path, data_dir)
    stub = write_stub(tmp_path / "stub-engine", _make_stub_body(hot_picks=4, routed_picks=4))

    calls_b: list[str] = []
    monkeypatch.setattr(longgate, "_REGISTRY", {})
    monkeypatch.setattr(longgate, "load_builtin_checks", lambda: longgate.registered_checks())
    longgate.register_check(_StubCheckPlugin("b", keys=["sample.fix"], calibration=True, calls=calls_b))

    extra_record = tmp_path / "extra-baseline.json"
    rc = cli.main(
        [
            "longgate",
            "--level",
            "full",
            "--checks",
            "b",
            "--record-baseline",
            "--baseline-record",
            str(extra_record),
            "--fake",
            "--engine",
            str(stub),
            "--manifest",
            str(mpath),
        ]
    )
    assert rc == 0
    assert calls_b == ["full-long", "cal-bf16-drift"]
    rec = manifest.load_baseline_record(extra_record)
    assert set(rec) == set(manifest.BASELINE_RECORD_KEYS)
    assert rec["version"] == 1
    assert rec["commit"] == "stub"
    assert rec["r_by_depth"] == {"256k": 0.01, "500k": 0.02}
    assert rec["rk_by_depth"] == {"256k": 0.008, "500k": 0.015}
    base_dir = data_dir / rec["baseline_dir"]
    assert (base_dir / "summary.json").is_file()
    assert (base_dir / "qwen4-baseline.json").is_file()
    assert rec["summary_sha256"] == manifest.sha256_file(base_dir / "summary.json")
    assert json.loads((base_dir / "qwen4-baseline.json").read_text()) == rec


def test_runner_record_baseline_then_reduced_baseline_compare(tmp_path: Path, monkeypatch):
    import json

    from ttiom.eval import cli, longgate
    from ttiom.eval.longgate import CheckResult, verdicts

    from .eval.conftest import write_stub

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath, _ = _setup_manifest(tmp_path, data_dir)
    stub = write_stub(tmp_path / "stub-engine", _make_stub_body(hot_picks=4, routed_picks=4))

    seen_base_data: dict[str, dict | None] = {}
    seen_baseline_meta: list[dict | None] = []

    class _CapturingPlugin(_StubCheckPlugin):
        def evaluate(self, run_data, base_data, level: str, cls: str):
            seen_base_data[self.CHECK_ID] = base_data
            if self.CHECK_ID == "b" and cls == "numeric":
                return CheckResult(
                    check_id="b",
                    metrics={"jobs_seen": sorted(run_data.keys())},
                    numeric_data={"drift_by_depth": {"256k": 0.015, "500k": 0.03}},
                    baseline_meta={
                        "r_by_depth": {"256k": 0.01, "500k": 0.02},
                        "rk_by_depth": {"256k": 0.008, "500k": 0.015},
                    },
                )
            return super().evaluate(run_data, base_data, level, cls)

    orig_eval_verdict = verdicts.evaluate_verdict

    def _spy_eval_verdict(change_class, check_results, baseline_meta=None):
        seen_baseline_meta.append(baseline_meta)
        return orig_eval_verdict(change_class, check_results, baseline_meta)

    monkeypatch.setattr(verdicts, "evaluate_verdict", _spy_eval_verdict)
    monkeypatch.setattr(longgate, "_REGISTRY", {})
    monkeypatch.setattr(longgate, "load_builtin_checks", lambda: longgate.registered_checks())
    longgate.register_check(_CapturingPlugin("a", keys=["sample.fix"]))
    longgate.register_check(_CapturingPlugin("b", keys=["sample.fix"], calibration=True))
    longgate.register_check(_CapturingPlugin("c", keys=["sample.fix"]))

    base_dir = tmp_path / "recorded-baseline"
    rc_rec = cli.main(
        [
            "longgate",
            "--level",
            "full",
            "--checks",
            "a,b,c",
            "--record-baseline",
            "--fake",
            "--engine",
            str(stub),
            "--manifest",
            str(mpath),
            "--out",
            str(base_dir),
        ]
    )
    assert rc_rec == 0
    seen_base_data.clear()
    seen_baseline_meta.clear()

    # Now run --level reduced --class exact against the recorded full-* baseline.
    cand_dir = tmp_path / "candidate-reduced"
    rc_cand = cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--class",
            "exact",
            "--checks",
            "a,b,c",
            "--baseline",
            str(base_dir),
            "--fake",
            "--engine",
            str(stub),
            "--manifest",
            str(mpath),
            "--out",
            str(cand_dir),
        ]
    )
    assert rc_cand == 0
    assert seen_base_data["a"] is not None and "full-long" in seen_base_data["a"]
    assert seen_base_data["b"] is not None and "full-long" in seen_base_data["b"]
    assert "cal-bf16-drift" in seen_base_data["b"]
    assert seen_base_data["c"] is not None
    assert sorted(seen_base_data["c"].keys()) == [
        "full-needles-256k-s1",
        "full-needles-256k-s2",
        "full-needles-256k-s3",
        "full-needles-384k-s1",
        "full-needles-384k-s2",
        "full-needles-384k-s3",
        "full-needles-500k-s1",
        "full-needles-500k-s2",
        "full-needles-500k-s3",
    ]
    assert len(seen_baseline_meta) == 1 and seen_baseline_meta[0] is not None
    assert seen_baseline_meta[0]["r_by_depth"] == {"256k": 0.01, "500k": 0.02}
    summary = json.loads((cand_dir / "summary.json").read_text())
    assert summary["baseline_id"] == base_dir.name


def test_runner_missing_baseline_dir_starts_no_engine(tmp_path: Path, monkeypatch, capsys):
    from ttiom.eval import cli, longgate

    from .eval.conftest import marker_head, write_stub

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath, _ = _setup_manifest(tmp_path, data_dir)

    marker = tmp_path / "engine_started"
    stub = write_stub(tmp_path / "stub-engine", _make_stub_body(), head=marker_head(marker))

    monkeypatch.setattr(longgate, "_REGISTRY", {})
    monkeypatch.setattr(longgate, "load_builtin_checks", lambda: longgate.registered_checks())
    longgate.register_check(_StubCheckPlugin("a", keys=["sample.fix"]))

    missing_base = tmp_path / "nonexistent-baseline"
    rc = cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--checks",
            "a",
            "--baseline",
            str(missing_base),
            "--fake",
            "--engine",
            str(stub),
            "--manifest",
            str(mpath),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1
    assert not marker.exists()
    assert missing_base.name in capsys.readouterr().err


def test_runner_config_file_change_invalidates_resume(tmp_path: Path, monkeypatch):
    from ttiom.eval import cli, longgate

    from .eval.conftest import write_stub

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath, _ = _setup_manifest(tmp_path, data_dir)
    stub = write_stub(tmp_path / "stub-engine", _make_stub_body(hot_picks=4, routed_picks=4))

    calls_a: list[str] = []
    monkeypatch.setattr(longgate, "_REGISTRY", {})
    monkeypatch.setattr(longgate, "load_builtin_checks", lambda: longgate.registered_checks())
    longgate.register_check(_StubCheckPlugin("a", keys=["sample.fix"], calls=calls_a))

    cfg_file = tmp_path / "engine.cfg"
    cfg_file.write_text("sessions = 1\n")
    out_dir = tmp_path / "out"
    cmd = [
        "longgate",
        "--level",
        "reduced",
        "--checks",
        "a",
        "--config",
        str(cfg_file),
        "--fake",
        "--engine",
        str(stub),
        "--manifest",
        str(mpath),
        "--out",
        str(out_dir),
    ]

    assert cli.main(cmd) == 0
    assert calls_a == ["reduced-long"]

    # Same config -> skipped
    assert cli.main(cmd) == 0
    assert calls_a == ["reduced-long"]

    # Mutate config file content -> invalidated and rerun
    cfg_file.write_text("sessions = 1\n# edited\n")
    assert cli.main(cmd) == 0
    assert calls_a == ["reduced-long", "reduced-long"]


def test_runner_wall_s_excludes_device_run_lock_wait(tmp_path: Path, monkeypatch):
    import json

    from ttiom.eval import cli, longgate

    from .eval.conftest import STUB_HEAD, write_stub

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath, _ = _setup_manifest(tmp_path, data_dir)

    wait_head = (
        "import sys, time\n"
        'print("device-run: waiting for device.lock (up to 600 s)", file=sys.stderr, flush=True)\n'
        "time.sleep(0.35)\n"
        'print("device-run: acquired device.lock after 1 s", file=sys.stderr, flush=True)\n' + STUB_HEAD
    )
    stub = write_stub(tmp_path / "stub-wait", _make_stub_body(hot_picks=4, routed_picks=4), head=wait_head)

    monkeypatch.setattr(longgate, "_REGISTRY", {})
    monkeypatch.setattr(longgate, "load_builtin_checks", lambda: longgate.registered_checks())
    longgate.register_check(_StubCheckPlugin("a", keys=["sample.fix"]))

    out_dir = tmp_path / "out"
    rc = cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--checks",
            "a",
            "--fake",
            "--engine",
            str(stub),
            "--manifest",
            str(mpath),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    job = summary["jobs"][0]
    assert job["wall_s"] < 0.25
    assert job["lock_wait_s"] >= 0.30


def test_runner_executes_long_job_checks_in_a_e_b_order(tmp_path: Path, monkeypatch):
    from ttiom.eval import cli, longgate

    from .eval.conftest import write_stub

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath, _ = _setup_manifest(tmp_path, data_dir)
    stub = write_stub(tmp_path / "stub-engine", _make_stub_body(hot_picks=4, routed_picks=4))

    class _OrderPlugin(_StubCheckPlugin):
        def __init__(self, check_id: str, order: list[tuple[str, str]], **kwargs):
            super().__init__(check_id, **kwargs)
            self._order = order

        def run_job_part(self, ctx, job_spec, run):
            self._order.append((job_spec.name, self.CHECK_ID))
            return super().run_job_part(ctx, job_spec, run)

    for level, expected_job in (("reduced", "reduced-long"), ("full", "full-long")):
        order: list[tuple[str, str]] = []

        monkeypatch.setattr(longgate, "_REGISTRY", {})
        monkeypatch.setattr(longgate, "load_builtin_checks", lambda: longgate.registered_checks())
        for cid in ("a", "b", "e"):
            longgate.register_check(_OrderPlugin(cid, order, keys=["sample.fix"]))

        rc = cli.main(
            [
                "longgate",
                "--level",
                level,
                "--class",
                "exact",
                "--checks",
                "a,b,e",
                "--fake",
                "--engine",
                str(stub),
                "--manifest",
                str(mpath),
                "--out",
                str(tmp_path / f"out-{level}"),
            ]
        )
        assert rc == 0
        assert order == [(expected_job, "a"), (expected_job, "e"), (expected_job, "b")]
