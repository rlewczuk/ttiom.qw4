# SPDX-License-Identifier: Apache-2.0
"""Tests for Long Gate check (c) plugin (check_needles.py): registration, selection, verdicts, and --fake runner."""

import hashlib
import json
from pathlib import Path

from ttiom import testing
from ttiom.eval import cli as eval_cli
from ttiom.eval import longgate
from ttiom.eval.longgate import manifest as lg_manifest
from ttiom.eval.longgate import runner, verdicts
from ttiom.quality import ids as ids_file


def _prompt_record(
    context_length: int,
    seed: int,
    *,
    tokens: list[int],
    fact_retrieved: list[bool] | None = None,
    chain_retrieved: list[bool] | None = None,
) -> dict:
    depth_map = {262144: "256k", 393216: "384k", 524288: "500k"}
    f_flags = [True] * 8 if fact_retrieved is None else fact_retrieved
    c_flags = [True] * 2 if chain_retrieved is None else chain_retrieved
    facts = [{"key": f"f{i}", "retrieved": ok, "in_reasoning": ok} for i, ok in enumerate(f_flags)]
    chains = [{"key": f"chain_{i}", "retrieved": ok, "in_reasoning": ok} for i, ok in enumerate(c_flags)]
    retrieved_items = sorted(
        [f"fact:{f['key']}" for f in facts if f["retrieved"]] + [f"chain:{c['key']}" for c in chains if c["retrieved"]]
    )
    sha = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "context_length": context_length,
        "depth": depth_map[context_length],
        "seed": seed,
        "prompt_tokens": context_length - 1024,
        "completion_tokens": len(tokens),
        "finish_reason": "stop",
        "parsed": True,
        "facts_retrieved": sum(f_flags),
        "facts_total": len(f_flags),
        "chains_retrieved": sum(c_flags),
        "chains_total": len(c_flags),
        "all_retrieved": all(f_flags) and all(c_flags),
        "facts": facts,
        "chains": chains,
        "retrieved_items": retrieved_items,
        "tokens": tokens,
        "tokens_sha256": sha,
    }


def test_plugin_registration_and_manifest_keys(monkeypatch):
    from ttiom.eval.longgate import check_needles

    monkeypatch.setattr(longgate, "_REGISTRY", {})
    loaded = longgate.load_builtin_checks()
    assert "c" in loaded
    assert loaded["c"] is check_needles
    assert isinstance(check_needles, longgate.CheckPlugin)
    assert check_needles.CHECK_ID == "c"
    assert check_needles.LENGTHS == (262144, 393216, 524288)
    assert check_needles.SEEDS == (1, 2, 3)
    assert check_needles.MAX_TOKENS == 8192

    # Prompt selection across reduced/exact, reduced/reordered, and full
    assert check_needles.manifest_keys("reduced", "exact") == [
        "needles_262144_s1_ids",
        "needles_262144_s1_meta",
    ]
    assert check_needles.manifest_keys("reduced", "reordered") == [
        "needles_262144_s1_ids",
        "needles_262144_s1_meta",
        "needles_524288_s1_ids",
        "needles_524288_s1_meta",
    ]
    full_keys = check_needles.manifest_keys("full", "numeric")
    assert len(full_keys) == 18
    for L in (262144, 393216, 524288):
        for s in (1, 2, 3):
            assert f"needles_{L}_s{s}_ids" in full_keys
            assert f"needles_{L}_s{s}_meta" in full_keys

    # Runner job plans align with selection
    assert [j.name for j in runner.build_job_plan("reduced", "exact", ("c",))] == ["reduced-needles-agent"]
    assert [j.name for j in runner.build_job_plan("reduced", "reordered", ("c",))] == [
        "reduced-needles-agent",
        "smoke-needles-500k",
    ]
    full_c_jobs = runner.build_job_plan("full", "numeric", ("c",))
    assert [j.name for j in full_c_jobs] == [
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
    assert all(j.context_length == 524_288 for j in full_c_jobs)
    assert [j.fixture_ids for j in full_c_jobs] == [
        (f"needles-{depth}-s{seed}",) for seed in (1, 2, 3) for depth in ("256k", "384k", "500k")
    ]


def test_evaluate_exact_pass_fail_cross_level_and_missing_baseline():
    from ttiom.eval.longgate import check_needles

    p_run = _prompt_record(262144, 1, tokens=[10, 20, 30])
    p_base_same = _prompt_record(262144, 1, tokens=[10, 20, 30])
    p_base_diff = _prompt_record(262144, 1, tokens=[10, 20, 31])

    # Cross-level baseline matching: reduced run vs full-needles-256k-s1 baseline
    res_ok = check_needles.evaluate(
        {"reduced-needles-agent": {"prompts": [p_run]}},
        {"full-needles-256k-s1": {"prompts": [p_base_same]}},
        "reduced",
        "exact",
    )
    verdict_ok, rows_ok = verdicts.evaluate_verdict("exact", {"c": res_ok})
    assert verdict_ok == "pass"
    assert len(rows_ok) == 1 and rows_ok[0]["pass"] is True

    # Single token mismatch fails exact
    res_diff = check_needles.evaluate(
        {"reduced-needles-agent": {"prompts": [p_run]}},
        {"full-needles-256k-s1": {"prompts": [p_base_diff]}},
        "reduced",
        "exact",
    )
    verdict_diff, _ = verdicts.evaluate_verdict("exact", {"c": res_diff})
    assert verdict_diff == "fail"

    # Missing baseline fails exact (never vacuously passes)
    res_nobase = check_needles.evaluate({"reduced-needles-agent": {"prompts": [p_run]}}, None, "reduced", "exact")
    verdict_nobase, _ = verdicts.evaluate_verdict("exact", {"c": res_nobase})
    assert verdict_nobase == "fail"


def test_evaluate_reordered_pass_and_missed_needle_or_chain():
    from ttiom.eval.longgate import check_needles

    base_256 = _prompt_record(262144, 1, tokens=[1, 2], fact_retrieved=[True] * 8, chain_retrieved=[True, False])
    base_500 = _prompt_record(524288, 1, tokens=[3, 4], fact_retrieved=[True] * 8, chain_retrieved=[True, True])
    base_data = {
        "full-needles-256k-s1": {"prompts": [base_256]},
        "full-needles-500k-s1": {"prompts": [base_500]},
    }

    # Pass even with different tokens and superset of retrieved items
    run_ok = {
        "reduced-needles-agent": {"prompts": [_prompt_record(262144, 1, tokens=[9], chain_retrieved=[True, True])]},
        "smoke-needles-500k": {"prompts": [_prompt_record(524288, 1, tokens=[8], chain_retrieved=[True, True])]},
    }
    res_ok = check_needles.evaluate(run_ok, base_data, "reduced", "reordered")
    v_ok, rows_ok = verdicts.evaluate_verdict("reordered", {"c": res_ok})
    assert v_ok == "pass"
    assert {r["rule"] for r in rows_ok} == {"reordered.c.smoke_500k_needles", "reordered.c.needles_256k_s1"}

    # Fail when 1 single-hop needle retrieved by baseline is missed on 256K s1
    run_miss_256 = {
        "reduced-needles-agent": {
            "prompts": [_prompt_record(262144, 1, tokens=[9], fact_retrieved=[False] + [True] * 7)]
        },
        "smoke-needles-500k": {"prompts": [_prompt_record(524288, 1, tokens=[8])]},
    }
    v_m256, _ = verdicts.evaluate_verdict(
        "reordered", {"c": check_needles.evaluate(run_miss_256, base_data, "reduced", "reordered")}
    )
    assert v_m256 == "fail"

    # Fail when 1 two-hop chain retrieved by baseline is missed on 500K s1
    run_miss_500 = {
        "reduced-needles-agent": {"prompts": [_prompt_record(262144, 1, tokens=[9])]},
        "smoke-needles-500k": {"prompts": [_prompt_record(524288, 1, tokens=[8], chain_retrieved=[True, False])]},
    }
    v_m500, _ = verdicts.evaluate_verdict(
        "reordered", {"c": check_needles.evaluate(run_miss_500, base_data, "reduced", "reordered")}
    )
    assert v_m500 == "fail"

    # Fail when baseline is missing
    v_nobase, _ = verdicts.evaluate_verdict(
        "reordered", {"c": check_needles.evaluate(run_ok, None, "reduced", "reordered")}
    )
    assert v_nobase == "fail"


def test_evaluate_numeric_all_9_prompts_and_single_miss():
    from ttiom.eval.longgate import check_needles

    def _full_data(miss: tuple[int, int, str] | None = None) -> dict:
        out: dict = {}
        depth_map = {262144: "256k", 393216: "384k", 524288: "500k"}
        for seed in (1, 2, 3):
            for L, depth in depth_map.items():
                f_flags = [True] * 8
                c_flags = [True] * 2
                if miss == (L, seed, "fact"):
                    f_flags[3] = False
                elif miss == (L, seed, "chain"):
                    c_flags[1] = False
                rec = _prompt_record(L, seed, tokens=[seed, L], fact_retrieved=f_flags, chain_retrieved=c_flags)
                out[f"full-needles-{depth}-s{seed}"] = {"prompts": [rec]}
        return out

    base = _full_data()
    res_ok = check_needles.evaluate(_full_data(), base, "full", "numeric")
    v_ok, rows_ok = verdicts.evaluate_verdict("numeric", {"c": res_ok})
    assert v_ok == "pass"
    assert len(rows_ok) == 9

    # Missing 1 single-hop needle on 384k s2 fails
    res_mf = check_needles.evaluate(_full_data(miss=(393216, 2, "fact")), base, "full", "numeric")
    v_mf, rows_mf = verdicts.evaluate_verdict("numeric", {"c": res_mf})
    assert v_mf == "fail"
    assert [r for r in rows_mf if not r["pass"]] == [
        {"rule": "numeric.c.needles_s2", "depth": "384k", "value": 1, "bound": "== 0", "pass": False}
    ]

    # Missing 1 two-hop chain on 500k s3 fails
    res_mc = check_needles.evaluate(_full_data(miss=(524288, 3, "chain")), base, "full", "numeric")
    v_mc, rows_mc = verdicts.evaluate_verdict("numeric", {"c": res_mc})
    assert v_mc == "fail"
    assert [r for r in rows_mc if not r["pass"]] == [
        {"rule": "numeric.c.needles_s3", "depth": "500k", "value": 1, "bound": "== 0", "pass": False}
    ]

    # Missing baseline fails
    v_nb, _ = verdicts.evaluate_verdict("numeric", {"c": check_needles.evaluate(_full_data(), None, "full", "numeric")})
    assert v_nb == "fail"


def test_longgate_check_c_end_to_end_fake_backend(engine_bin, tmp_path: Path, monkeypatch):
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    data_dir = tmp_path / "data"
    needles_dir = data_dir / "longgate" / "needles"
    entries: dict[str, dict] = {}
    for L in (262144, 524288):
        pdir = needles_dir / f"{L}-s1"
        pdir.mkdir(parents=True)
        ids_path = pdir / "prompt.ids.json"
        meta_path = pdir / "sample.json"
        ids_file.write_ids(
            ids_path,
            {
                "version": "v1",
                "seg_tokens": 16,
                "tokenizer": "fake",
                "segments": [{"name": "prompt", "ids": list(range(1, 17))}],
            },
        )
        meta_doc = {
            "context_length": L,
            "prompt_tokens": 16,
            "fill_share": round(16 / L, 6),
            "seed": 1,
            "facts": [
                {"key": f"k{i}", "style": "session_note", "value": f"V{i}", "token_position": i + 1, "depth": 0.1 * i}
                for i in range(8)
            ],
            "chains": [
                {
                    "key": "chain_0",
                    "hop1_key": "chain_0_ref",
                    "hop1_depth": 0.62,
                    "hop2_key": "h0",
                    "hop2_depth": 0.22,
                    "value": "CV0",
                },
                {
                    "key": "chain_1",
                    "hop1_key": "chain_1_ref",
                    "hop1_depth": 0.78,
                    "hop2_key": "h1",
                    "hop2_depth": 0.38,
                    "value": "CV1",
                },
            ],
        }
        meta_path.write_text(json.dumps(meta_doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        entries[f"needles_{L}_s1_ids"] = {
            "root": "data_dir",
            "path": f"longgate/needles/{L}-s1/prompt.ids.json",
            "sha256": lg_manifest.sha256_file(ids_path),
        }
        entries[f"needles_{L}_s1_meta"] = {
            "root": "data_dir",
            "path": f"longgate/needles/{L}-s1/sample.json",
            "sha256": lg_manifest.sha256_file(meta_path),
        }

    manifest_path = tmp_path / "qwen4.json"
    manifest_path.write_text(json.dumps({"version": 1, "entries": entries}, indent=1, sort_keys=True) + "\n")
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    monkeypatch.setattr(longgate, "_REGISTRY", {})

    # First run without baseline -> exit 3 (missing baseline), writes summary.json & report.md
    out1 = tmp_path / "run1"
    code1 = eval_cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--class",
            "reordered",
            "--checks",
            "c",
            "--manifest",
            str(manifest_path),
            "--fake",
            "--engine",
            str(engine_bin),
            "--out",
            str(out1),
        ]
    )
    assert code1 == 3
    summary1 = json.loads((out1 / "summary.json").read_text())
    assert summary1["verdict"] == "fail"
    assert [j["name"] for j in summary1["jobs"]] == ["reduced-needles-agent", "smoke-needles-500k"]
    assert "c" in summary1["checks"]
    assert (out1 / "report.md").is_file()

    # Second run using run1 as baseline -> exit 0 (pass)
    out2 = tmp_path / "run2"
    code2 = eval_cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--class",
            "reordered",
            "--checks",
            "c",
            "--manifest",
            str(manifest_path),
            "--baseline",
            str(out1),
            "--fake",
            "--engine",
            str(engine_bin),
            "--out",
            str(out2),
        ]
    )
    assert code2 == 0
    summary2 = json.loads((out2 / "summary.json").read_text())
    assert summary2["verdict"] == "pass"


def test_longgate_check_c_full_and_cross_level_reordered_fake_backend(engine_bin, tmp_path: Path, monkeypatch):
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    data_dir = tmp_path / "data"
    needles_dir = data_dir / "longgate" / "needles"
    entries: dict[str, dict] = {}
    for L in (262144, 393216, 524288):
        for seed in (1, 2, 3):
            pdir = needles_dir / f"{L}-s{seed}"
            pdir.mkdir(parents=True)
            ids_path = pdir / "prompt.ids.json"
            meta_path = pdir / "sample.json"
            ids_file.write_ids(
                ids_path,
                {
                    "version": "v1",
                    "seg_tokens": 16,
                    "tokenizer": "fake",
                    "segments": [{"name": "prompt", "ids": list(range(1, 17))}],
                },
            )
            meta_doc = {
                "context_length": L,
                "prompt_tokens": 16,
                "fill_share": round(16 / L, 6),
                "seed": seed,
                "facts": [
                    {
                        "key": f"k{i}",
                        "style": "session_note",
                        "value": f"V{i}",
                        "token_position": i + 1,
                        "depth": 0.1 * i,
                    }
                    for i in range(8)
                ],
                "chains": [
                    {
                        "key": "chain_0",
                        "hop1_key": "chain_0_ref",
                        "hop1_depth": 0.62,
                        "hop2_key": "h0",
                        "hop2_depth": 0.22,
                        "value": "CV0",
                    },
                    {
                        "key": "chain_1",
                        "hop1_key": "chain_1_ref",
                        "hop1_depth": 0.78,
                        "hop2_key": "h1",
                        "hop2_depth": 0.38,
                        "value": "CV1",
                    },
                ],
            }
            meta_path.write_text(json.dumps(meta_doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            entries[f"needles_{L}_s{seed}_ids"] = {
                "root": "data_dir",
                "path": f"longgate/needles/{L}-s{seed}/prompt.ids.json",
                "sha256": lg_manifest.sha256_file(ids_path),
            }
            entries[f"needles_{L}_s{seed}_meta"] = {
                "root": "data_dir",
                "path": f"longgate/needles/{L}-s{seed}/sample.json",
                "sha256": lg_manifest.sha256_file(meta_path),
            }

    manifest_path = tmp_path / "qwen4.json"
    manifest_path.write_text(json.dumps({"version": 1, "entries": entries}, indent=1, sort_keys=True) + "\n")
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    monkeypatch.setattr(longgate, "_REGISTRY", {})

    # Record a full-level check (c) baseline with all 9 single-depth needle jobs
    full_out = tmp_path / "full-base"
    rc_full = eval_cli.main(
        [
            "longgate",
            "--level",
            "full",
            "--checks",
            "c",
            "--record-baseline",
            "--manifest",
            str(manifest_path),
            "--fake",
            "--engine",
            str(engine_bin),
            "--out",
            str(full_out),
        ]
    )
    assert rc_full == 0
    full_summary = json.loads((full_out / "summary.json").read_text())
    assert full_summary["verdict"] == "pass"
    assert [j["name"] for j in full_summary["jobs"]] == [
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

    # Cross-level reduced --class reordered against the split full baseline -> exit 0 (pass)
    red_out = tmp_path / "red-reordered"
    rc_red = eval_cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--class",
            "reordered",
            "--checks",
            "c",
            "--manifest",
            str(manifest_path),
            "--baseline",
            str(full_out),
            "--fake",
            "--engine",
            str(engine_bin),
            "--out",
            str(red_out),
        ]
    )
    assert rc_red == 0
    red_summary = json.loads((red_out / "summary.json").read_text())
    assert red_summary["verdict"] == "pass"
