# SPDX-License-Identifier: Apache-2.0
"""Host unit tests for ttiom.perf.weights_sweep."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ttiom.perf import weights_sweep as ws


def _write_dense_plan_log(
    path: Path,
    *,
    digest: str,
    matrices: list[dict],
    weights: int = 4_750_000_000,
    free_dram: int = 2_900_000_000,
    cache_slots: int = 10240,
) -> Path:
    event = {
        "device_memory": {
            "weights": weights,
            "free_dram": free_dram,
            "largest_free_dram_block": free_dram,
            "cache_slots": cache_slots,
            "kv": 5_956_892_672,
            "dense_plan": {
                "digest": digest,
                "matrices": matrices,
            },
        }
    }
    path.write_text(json.dumps(event) + "\n", encoding="utf-8")
    return path


def test_parse_dense_plan_separates_padding_and_drafter(tmp_path: Path) -> None:
    log = _write_dense_plan_log(
        tmp_path / "engine.stderr.jsonl",
        digest="abc123",
        matrices=[
            {
                "name": "lm_head.weight",
                "family": "lm_head",
                "useful_bytes": 1_000_000,
                "tile_bytes": 1_020_000,
                "chunk_bytes": 1_025_000,
                "bank_bytes": 1_040_000,
                "padded_bytes": 1_050_000,
            },
            {
                "name": "mtp.fc_embedding.weight",
                "family": "mtp",
                "useful_bytes": 500_000,
                "tile_bytes": 500_000,
                "chunk_bytes": 500_000,
                "bank_bytes": 500_000,
                "padded_bytes": 500_000,
            },
        ],
    )
    rep = ws.parse_dense_plan(log)
    assert rep.digest == "abc123"
    assert rep.backbone_matrices == 1
    assert rep.all_matrices == 2
    assert rep.backbone_useful_bytes == 1_000_000
    assert rep.backbone_padded_bytes == 1_050_000
    fam = rep.backbone_families["lm_head"]
    assert fam.tile_pad_bytes == 20_000
    assert fam.chunk_pad_bytes == 5_000
    assert fam.bank_pad_bytes == 15_000
    assert fam.extra_read_bytes == 10_000


def test_byte_targets_pass_and_fail_bounds(tmp_path: Path) -> None:
    def _rep(name: str, useful_mb: float) -> ws.DensePlanReport:
        b = int(useful_mb * 1_000_000)
        p = _write_dense_plan_log(
            tmp_path / f"{name}.jsonl",
            digest=name,
            matrices=[
                {
                    "name": "layers.0.linear_attn.in_proj_qkv.weight",
                    "family": "gdn_qkv",
                    "useful_bytes": b,
                    "tile_bytes": b,
                    "chunk_bytes": b,
                    "bank_bytes": b,
                    "padded_bytes": b,
                }
            ],
        )
        return ws.parse_dense_plan(p)

    ok = ws.check_byte_targets(
        ud_q4_off=_rep("q4_off", 4633.59),
        ud_q4_auto=_rep("q4_auto", 4156.81),
        ud_iq4_off=_rep("iq4_off", 4633.59),
        ud_iq4_auto=_rep("iq4_auto", 3291.74),
        ud_q4_combined=_rep("q4_comb", 2627.79),
    )
    assert all(r.passed for r in ok)

    bad = ws.check_byte_targets(
        ud_q4_off=_rep("q4_off2", 4633.59),
        ud_q4_auto=_rep("q4_auto2", 4200.00),  # 433.59 MB save -> misses 477 ±2%
        ud_iq4_off=_rep("iq4_off2", 4633.59),
        ud_iq4_auto=_rep("iq4_auto2", 3291.74),
        ud_q4_combined=_rep("q4_comb2", 2800.00),  # misses 2621 ±3%
    )
    by_name = {r.name: r for r in bad}
    assert not by_name["auto_bfp8_ud_q4_k_xl_savings"].passed
    assert by_name["auto_bfp8_ud_iq4_xs_savings"].passed
    assert not by_name["combined_ud_q4_k_xl_useful"].passed


def test_opbench_and_stage_checks() -> None:
    base_text = """
    ple_key    89.9 us/call   373.1 GB/s
    ple_value  39.5 us/call   212.2 GB/s
    """
    cand_text = """
    ple_key    80.4 us/call   417.4 GB/s
    ple_value  30.1 us/call   279.0 GB/s
    """
    base = {e.name: e for e in ws.parse_opbench_text(base_text, wide_sites=["ple_key"])}
    cand = {e.name: e for e in ws.parse_opbench_text(cand_text, wide_sites=["ple_key"])}
    res = ws.check_opbench(base, cand)
    assert len(res) == 3
    assert all(r.passed for r in res)

    slow_cand = {
        "ple_key": ws.OpbenchEntry("ple_key", 95.0, 350.0, wide=True),
    }
    bad = ws.check_opbench(base, slow_cand)
    assert all(not r.passed for r in bad)

    assert ws.check_stage_wide_sum(rebaseline_wide_ms=20.0, measured_wide_ms=15.5).passed
    assert not ws.check_stage_wide_sum(rebaseline_wide_ms=20.0, measured_wide_ms=17.0).passed


def test_startup_non_regression_and_soak(tmp_path: Path) -> None:
    assert ws.check_startup_ratio("primary", 19000.0, 20000.0).passed
    assert not ws.check_startup_ratio("primary", 19000.0, 22000.0).passed

    assert ws.check_non_regression("spec3", 37.2, 36.6, higher_is_better=True).passed
    assert not ws.check_non_regression("spec3", 37.2, 36.0, higher_is_better=True).passed
    assert ws.check_non_regression("ttft", 4.42, 4.50, higher_is_better=False).passed
    assert not ws.check_non_regression("ttft", 4.42, 4.60, higher_is_better=False).passed

    stderr_p = tmp_path / "soak.stderr.jsonl"
    stdout_p = tmp_path / "soak.stdout.jsonl"
    base_stderr = [
        json.dumps({"type": "memory_ledger", "cap": 50_251_243_520, "cap_source": "mem_available", "t": 0.03}),
        json.dumps({"type": "cache_loaded", "experts": 10240, "failed": 0, "ms": 353135.5, "t": 362.75}),
        json.dumps(
            {
                "type": "diag",
                "t": 362.77,
                "device_memory": {
                    "weights": 4_750_082_048,
                    "free_dram": 2_945_941_504,
                    "largest_free_dram_block": 2_945_941_504,
                    "cache_slots": 10240,
                },
            }
        ),
    ]
    stderr_p.write_text("\n".join(base_stderr) + "\n", encoding="utf-8")
    stdout_p.write_text(
        json.dumps(
            {
                "type": "final",
                "completion_tokens": 1000,
                "stats": {"promotions": 0, "evictions": 0, "promotion_failures": 0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    soak = ws.parse_soak_log(stderr_p, stdout_p)
    assert soak.memory_cap_bytes == 50_251_243_520
    assert soak.resident_experts == 10240
    assert soak.decode_tokens == 1000
    assert all(r.passed for r in ws.check_soak(soak))

    # Real soak-512k case: initial cache fill (10240 promotions) overlapped prefill, 0 evictions, 0 decode promotions.
    stdout_p.write_text(
        json.dumps(
            {
                "type": "final",
                "completion_tokens": 1000,
                "stats": {"promotions": 10240, "evictions": 0, "promotion_failures": 0},
                "timings": {
                    "breakdown": {
                        "decode": {
                            "resident_experts": 10240,
                            "ssd_promotion_bytes": 0,
                            "host_picks": 0,
                            "offline_picks": 0,
                        }
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    soak_prefill_fill = ws.parse_soak_log(stderr_p, stdout_p)
    assert soak_prefill_fill.placement_changes == 0
    assert all(r.passed for r in ws.check_soak(soak_prefill_fill))

    # Failure 1: final.stats.evictions > 0.
    stdout_p.write_text(
        json.dumps(
            {
                "type": "final",
                "completion_tokens": 1000,
                "stats": {"promotions": 1, "evictions": 1, "promotion_failures": 0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    by_name = {r.name: r for r in ws.check_soak(ws.parse_soak_log(stderr_p, stdout_p))}
    assert not by_name["soak_512k_zero_placement_changes"].passed

    # Failure 2: final.stats.promotion_failures > 0.
    stdout_p.write_text(
        json.dumps(
            {
                "type": "final",
                "completion_tokens": 1000,
                "stats": {"promotions": 0, "evictions": 0, "promotion_failures": 2},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    by_name = {r.name: r for r in ws.check_soak(ws.parse_soak_log(stderr_p, stdout_p))}
    assert not by_name["soak_512k_zero_alloc_failures"].passed

    # Failure 3: cache_loaded.failed > 0 and resident_experts < cache_slots (no cache_slots fallback).
    stderr_p.write_text(
        "\n".join(
            [
                json.dumps({"type": "memory_ledger", "cap": 50_251_243_520}),
                json.dumps({"type": "cache_loaded", "experts": 10200, "failed": 40}),
                json.dumps(
                    {
                        "type": "diag",
                        "device_memory": {
                            "weights": 4_750_082_048,
                            "free_dram": 2_945_941_504,
                            "largest_free_dram_block": 2_945_941_504,
                            "cache_slots": 10240,
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    stdout_p.write_text(
        json.dumps(
            {
                "type": "final",
                "completion_tokens": 1000,
                "stats": {"promotions": 0, "evictions": 0, "promotion_failures": 0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bad_partial = ws.parse_soak_log(stderr_p, stdout_p)
    assert bad_partial.resident_experts == 10200
    by_name = {r.name: r for r in ws.check_soak(bad_partial)}
    assert not by_name["soak_512k_resident_experts"].passed
    assert not by_name["soak_512k_zero_alloc_failures"].passed

    # Failure 4: missing cache_loaded must NOT fall back to cache_slots, and error/fatal events count as failures.
    stderr_p.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "diag",
                        "device_memory": {
                            "weights": 4_750_082_048,
                            "free_dram": 2_945_941_504,
                            "largest_free_dram_block": 2_945_941_504,
                            "cache_slots": 10240,
                        },
                    }
                ),
                json.dumps({"type": "error", "code": "alloc_failed", "message": "oom"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    bad_missing = ws.parse_soak_log(stderr_p, stdout_p)
    assert bad_missing.resident_experts == 0
    assert bad_missing.allocation_failures == 1
    by_name = {r.name: r for r in ws.check_soak(bad_missing)}
    assert not by_name["soak_512k_resident_experts"].passed
    assert not by_name["soak_512k_zero_alloc_failures"].passed


def test_cli_dry_run_dump_plan_and_check_bundle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = ws.main(
        [
            "--model",
            str(tmp_path / "m.gguf"),
            "--out",
            str(tmp_path / "out"),
            "--before-bin",
            str(tmp_path / "before-ttiom"),
            "--dry-run",
            "--stage",
            "opbench",
            "--stage",
            "abba-8k",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 2
    by_stage = {entry["stage"]: entry for entry in out}
    assert by_stage["opbench"]["status"] == "dry-run"
    assert by_stage["opbench"]["output_file"] == str(tmp_path / "out" / "opbench.txt")
    abba_cmd = by_stage["abba-8k"]["command"]
    assert "--cap-gib" in abba_cmd and abba_cmd[abba_cmd.index("--cap-gib") + 1] == "default"
    assert "--cores" in abba_cmd and abba_cmd[abba_cmd.index("--cores") + 1] == "16"

    # --dump-plan includes per-family padding delta properties.
    plan_log = _write_dense_plan_log(
        tmp_path / "plan.stderr.jsonl",
        digest="deadbeef",
        matrices=[
            {
                "name": "lm_head.weight",
                "family": "lm_head",
                "useful_bytes": 1_000_000,
                "tile_bytes": 1_020_000,
                "chunk_bytes": 1_025_000,
                "bank_bytes": 1_040_000,
                "padded_bytes": 1_050_000,
            }
        ],
    )
    assert ws.main(["--dump-plan", str(plan_log)]) == 0
    dumped = json.loads(capsys.readouterr().out)
    fam = dumped["backbone_families"]["lm_head"]
    assert fam["tile_pad_bytes"] == 20_000
    assert fam["chunk_pad_bytes"] == 5_000
    assert fam["bank_pad_bytes"] == 15_000
    assert fam["extra_read_bytes"] == 10_000

    # --check wires optional opbench verification.
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "opbench_base.txt").write_text("ple_key 89.9 us/call 373.1 GB/s\n", encoding="utf-8")
    (bundle / "opbench_cand.txt").write_text("ple_key 80.4 us/call 417.4 GB/s\n", encoding="utf-8")
    (bundle / "checks.json").write_text(
        json.dumps(
            {
                "stage_wide": {"rebaseline_wide_ms": 20.0, "measured_wide_ms": 15.0},
                "startup_ratios": [{"name": "primary", "before_ms": 1000.0, "after_ms": 1050.0}],
                "non_regression": [{"name": "prefill", "before": 1850.0, "after": 1840.0, "higher_is_better": True}],
                "opbench": {
                    "baseline": "opbench_base.txt",
                    "candidate": "opbench_cand.txt",
                    "wide_sites": ["ple_key"],
                },
            }
        ),
        encoding="utf-8",
    )
    assert ws.main(["--check", str(bundle)]) == 0
    check_out = capsys.readouterr().out
    assert "opbench_no_regression:ple_key" in check_out
    assert "opbench_wide_bw:ple_key" in check_out

    # Failing opbench causes --check to return 1.
    (bundle / "opbench_cand.txt").write_text("ple_key 95.0 us/call 350.0 GB/s\n", encoding="utf-8")
    assert ws.main(["--check", str(bundle)]) == 1

    # run_stages captures stdout into output_file when configured.
    out_file = tmp_path / "stage_out" / "opbench.txt"
    stage = ws.SweepStage(
        name="capture",
        command=["python3", "-c", "print('ple_key 80.4 us/call 417.4 GB/s')"],
        output_file=out_file,
    )
    log = ws.run_stages([stage], out_dir=tmp_path / "stage_out")
    assert log[0]["status"] == "done"
    assert "417.4 GB/s" in out_file.read_text(encoding="utf-8")
