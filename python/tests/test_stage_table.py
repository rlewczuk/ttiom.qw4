# SPDX-License-Identifier: Apache-2.0
"""Tests for ttiom.perf.stage_table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from ttiom.perf import stage_table
from ttiom.perf.segment_report import OPS_COLUMNS


def _write_run(
    path: Path,
    *,
    ops: list[dict[str, str]] | None = None,
    step_walls: list[float] = (44.0, 44.2, 43.8),
    segments: list[dict] | None = None,
    write_ops: bool = True,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model": "qwen4", "profiler": True}))
    if segments is None:
        segments = [
            {"name": "A_0", "class": "A", "layer": 0, "layer_kind": "gdn", "trace_id": 1, "selected": True},
            {"name": "B_0", "class": "B", "layer": 0, "layer_kind": "gdn", "trace_id": 2, "selected": True},
            {"name": "A_1", "class": "A", "layer": 1, "layer_kind": "gdn+engram", "trace_id": 3, "selected": True},
            {"name": "A_3", "class": "A", "layer": 3, "layer_kind": "qsa", "trace_id": 4, "selected": True},
            {"name": "B_3", "class": "B", "layer": 3, "layer_kind": "qsa", "trace_id": 5, "selected": True},
            {"name": "H", "class": "H", "layer": 40, "layer_kind": "head", "trace_id": 6, "selected": True},
        ]
    phases = [{"name": f"step {i}", "mode": "step", "step": i, "wall_ms": w} for i, w in enumerate(step_walls)]
    phases.append({"name": "replay A_0", "mode": "replay", "segment": "A_0", "wall_ms": [1.0, 1.1]})
    (path / "segments.json").write_text(json.dumps({"segments": segments, "variants": [], "phases": phases}))

    if write_ops:
        with (path / "ops.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=OPS_COLUMNS)
            w.writeheader()
            for row in ops or []:
                full = {c: "" for c in OPS_COLUMNS}
                full.update(row)
                w.writerow(full)
    return path


def _op(
    segment: str,
    layer: int,
    layer_kind: str,
    idx: int,
    stage: str,
    device_us: float,
    gap_us: float | None = 1.0,
    *,
    mode: str = "step",
) -> dict[str, str]:
    return {
        "mode": mode,
        "segment": segment,
        "layer": str(layer),
        "layer_kind": layer_kind,
        "idx": str(idx),
        "op": "Op",
        "stage": stage,
        "cores": "16",
        "attrs": "",
        "device_us": f"{device_us:.3f}",
        "gap_us": "" if gap_us is None else f"{gap_us:.3f}",
        "share": "0.0000",
        "chunk": "",
        "host_us": "",
    }


def _sample_ops(scale: float = 1.0) -> list[dict[str, str]]:
    return [
        # GR reads + writes (2 ops < 10 us: 5.0 and 8.0 when scale == 1)
        _op("A_0", 0, "gdn", 0, "gr_read_attn", 5.0 * scale, None),
        _op("A_0", 0, "gdn", 1, "gr_write_attn", 20.0 * scale, 2.0),
        _op("A_0", 0, "gdn", 2, "gdn", 100.0 * scale, 5.0),
        _op("A_0", 0, "gdn", 3, "router", 30.0 * scale, 3.0),
        # MoE in B_0
        _op("B_0", 0, "gdn", 0, "shared_expert", 40.0 * scale, 10.0),
        _op("B_0", 0, "gdn", 1, "moe_hot", 200.0 * scale, 4.0),
        # Engram + GR ffn in A_1
        _op("A_1", 1, "gdn+engram", 0, "engram", 8.0 * scale, 1.0),
        _op("A_1", 1, "gdn+engram", 1, "gr_read_ffn", 15.0 * scale, 1.0),
        _op("A_1", 1, "gdn+engram", 2, "gr_write_ffn", 12.0 * scale, 1.0),
        # QSA + other in A_3 / B_3
        _op("A_3", 3, "qsa", 0, "qsa", 80.0 * scale, 6.0),
        _op("B_3", 3, "qsa", 0, "moe_combine", 25.0 * scale, 2.0),
        # Head in H
        _op("H", 40, "head", 0, "head", 50.0 * scale, 1.0),
        # Non-step rows must be ignored
        _op("A_0", 0, "gdn", 0, "gdn", 9999.0, 99.0, mode="replay"),
        _op("A_0", 0, "gdn", 0, "gdn", 8888.0, 88.0, mode="prefill"),
    ]


def test_groups_class_table_and_footer_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _write_run(tmp_path / "run", ops=_sample_ops(), step_walls=[44.0, 44.2, 43.8])
    base = _write_run(tmp_path / "base", step_walls=[42.0, 41.8, 42.4], write_ops=False)

    rc = stage_table.main([str(run), "--baseline", str(base), "--json"])
    assert rc == 0
    out, err = capsys.readouterr()
    assert err == ""
    data = json.loads(out)

    # All 6 groups present in canonical order
    group_names = [g["group"] for g in data["groups"]]
    assert group_names == ["GR", "MoE", "GDN", "QSA", "head", "other"]

    by_group = {g["group"]: g for g in data["groups"]}
    # GR: gr_read_attn (5, 0) + gr_write_attn (20, 2) + gr_read_ffn (15, 1) + gr_write_ffn (12, 1)
    # device = 52 us = 0.052 ms, gap = 4 us = 0.004 ms, total = 0.056 ms
    assert by_group["GR"]["ops"] == 4
    assert by_group["GR"]["device_ms"] == pytest.approx(0.052)
    assert by_group["GR"]["gap_ms"] == pytest.approx(0.004)
    assert by_group["GR"]["total_ms"] == pytest.approx(0.056)

    # MoE: router (30, 3) + shared_expert (40, 10) + moe_hot (200, 4) -> 270 + 17 = 287 us
    assert by_group["MoE"]["ops"] == 3
    assert by_group["MoE"]["total_ms"] == pytest.approx(0.287)

    # Other: engram (8, 1) + moe_combine (25, 2) -> 33 + 3 = 36 us
    assert by_group["other"]["ops"] == 2
    assert by_group["other"]["total_ms"] == pytest.approx(0.036)

    # Total step: 52 + 270 + 100 + 80 + 50 + 33 = 585 us device, 4 + 17 + 5 + 6 + 1 + 3 = 36 us gap, 621 us total
    footer = data["footer"]
    assert footer["ops_per_step"] == 12
    assert footer["device_ms"] == pytest.approx(0.585)
    assert footer["gap_ms"] == pytest.approx(0.036)
    assert footer["total_ms"] == pytest.approx(0.621)
    assert footer["profiled_step_wall_ms"] == pytest.approx(44.0)
    assert footer["baseline_step_wall_ms"] == pytest.approx(42.0)
    # Ops under 10 us device: gr_read_attn (5 + 0 = 5 us) and engram (8 + 1 = 9 us) -> count 2, total 0.014 ms
    assert footer["ops_under_10us"]["count"] == 2
    assert footer["ops_under_10us"]["total_ms"] == pytest.approx(0.014)

    # Class x layer_kind table
    ck = {r["key"]: r for r in data["by_class_kind"]}
    assert set(ck) == {"A gdn", "B gdn", "A gdn+engram", "A qsa", "B qsa", "H head"}
    assert ck["A gdn"]["ops"] == 4
    assert ck["A gdn"]["device_ms"] == pytest.approx(0.155)
    assert ck["A gdn"]["gap_ms"] == pytest.approx(0.010)
    assert ck["H head"]["ops"] == 1
    assert ck["H head"]["total_ms"] == pytest.approx(0.051)


def test_markdown_and_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_a = _write_run(tmp_path / "run_a", ops=_sample_ops(scale=1.0), step_walls=[44.0])
    run_b = _write_run(tmp_path / "run_b", ops=_sample_ops(scale=2.0), step_walls=[88.0])

    rc = stage_table.main([str(run_a), "--compare", str(run_b)])
    assert rc == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert "| Stage / Group |" in out
    assert "Δ ms" in out
    assert "Δ %" in out
    assert "**GR**" in out
    assert "`gr_read_attn`" in out
    assert "A gdn" in out
    assert "H head" in out
    assert "ops/step" in out.lower() or "ops per step" in out.lower()
    assert "< 10" in out

    # JSON compare checks exact delta arithmetic
    rc = stage_table.main([str(run_a), "--compare", str(run_b), "--json"])
    assert rc == 0
    out, _ = capsys.readouterr()
    data = json.loads(out)
    gr = next(g for g in data["groups"] if g["group"] == "GR")
    # run_a GR total = 0.056 ms, run_b GR total = (52*2 + 4)/1000 = 0.108 ms
    assert gr["delta_ms"] == pytest.approx(0.056 - 0.108)
    assert gr["delta_pct"] == pytest.approx(100.0 * (0.056 - 0.108) / 0.108)


def test_unknown_stage_warns_and_groups_into_other(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ops = _sample_ops() + [_op("A_0", 0, "gdn", 9, "mystery_stage", 50.0, 0.0)]
    run = _write_run(tmp_path / "run", ops=ops)

    rc = stage_table.main([str(run), "--json"])
    assert rc == 0
    out, err = capsys.readouterr()
    assert "mystery_stage" in err
    data = json.loads(out)
    other = next(g for g in data["groups"] if g["group"] == "other")
    stage_names = [s["stage"] for s in other["stages"]]
    assert "mystery_stage" in stage_names
    assert data["unknown_stages"] == ["mystery_stage"]


def test_missing_ops_csv_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _write_run(tmp_path / "run", write_ops=False)
    rc = stage_table.main([str(run)])
    assert rc == 2
    _, err = capsys.readouterr()
    assert "ops.csv" in err
    assert "segment_report" in err


def test_empty_stage_column_without_tracy_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ops = [_op("A_0", 0, "gdn", 0, "", 10.0, 1.0), _op("H", 40, "head", 0, "", 20.0, 1.0)]
    run = _write_run(tmp_path / "run", ops=ops)
    rc = stage_table.main([str(run)])
    assert rc == 2
    _, err = capsys.readouterr()
    assert "--tracy" in err
