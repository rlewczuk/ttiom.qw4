# SPDX-License-Identifier: Apache-2.0
"""CPU tests for `golden xcheck` report logic and CLI (synthetic Drafts and mock harness)."""

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from ttiom_qwen4_teacher import cli
from ttiom_qwen4_teacher.golden import xcheck

from ttiom import refdata  # isort: skip


def test_compare_agreement_confident_filter_and_earlier_draft_gating():
    # 4 anchors:
    # - A=0: all 3 agree; margins [2.0, 1.5, 1.0] -> step 1 conf, step 2 conf, step 3 NOT conf (strict > 1.0)
    # - A=1: d1 agrees (margin 0.5, not conf), d2 disagrees (margin 2.0, conf), d3 agrees (margin 3.0, gated out!)
    # - A=2: d1 disagrees (margin 0.8, not conf), d2 & d3 gated out even though d2 agrees
    # - A=3: all 3 agree; margins [1.2, 2.5, 2.5] -> all 3 conf
    teacher = {
        "anchors": [0, 1, 2, 3],
        "drafts": [
            [10, 20, 30],
            [11, 21, 31],
            [12, 22, 32],
            [13, 23, 33],
        ],
        "margins": [
            [2.0, 1.5, 1.0],
            [0.5, 2.0, 3.0],
            [0.8, 2.5, 2.5],
            [1.2, 2.5, 2.5],
        ],
    }
    llama = {
        "llama_commit": "1c67757a4",
        "gguf": "model.gguf",
        "anchors": [
            {"anchor": 0, "drafts": [10, 20, 30]},
            {"anchor": 1, "drafts": [11, 99, 31]},
            {"anchor": 2, "drafts": [88, 22, 99]},
            {"anchor": 3, "drafts": [13, 23, 33]},
        ],
    }

    res = xcheck.compare(teacher, llama)

    # Step 1: 4 eligible, 3 agreed (A=0,1,3); confident (margin > 1.0): 2 (A=0,3), 2 agreed -> 100% >= 95%
    s1 = res["steps"]["1"]
    assert s1["all"] == {"positions": 4, "agreed": 3, "rate": pytest.approx(0.75)}
    assert s1["confident"] == {"positions": 2, "agreed": 2, "rate": pytest.approx(1.0)}
    assert s1["passed"] is True
    assert s1["disagreements"] == [{"anchor": 2, "teacher": 12, "llama": 88, "margin": 0.8, "confident": False}]

    # Step 2: 3 eligible (A=0,1,3; A=2 gated out), 2 agreed (A=0,3); confident: 3 (A=0,1,3), 2 agreed -> 2/3 < 90%
    s2 = res["steps"]["2"]
    assert s2["all"] == {"positions": 3, "agreed": 2, "rate": pytest.approx(2 / 3)}
    assert s2["confident"] == {"positions": 3, "agreed": 2, "rate": pytest.approx(2 / 3)}
    assert s2["passed"] is False
    assert s2["disagreements"] == [{"anchor": 1, "teacher": 21, "llama": 99, "margin": 2.0, "confident": True}]

    # Step 3: 2 eligible (A=0,3; A=1,2 gated out), 2 agreed; confident: 1 (A=3 only; A=0 margin==1.0 is not > 1.0)
    s3 = res["steps"]["3"]
    assert s3["all"] == {"positions": 2, "agreed": 2, "rate": pytest.approx(1.0)}
    assert s3["confident"] == {"positions": 1, "agreed": 1, "rate": pytest.approx(1.0)}
    assert s3["passed"] is True
    assert s3["disagreements"] == []

    assert res["passed"] is False


def test_compare_bounds_exact_and_zero_confident():
    # 20 confident anchors: 19/20 = 0.95 for step 1 (pass), 18/20 -> wait, only 19 eligible for step 2;
    # let's make step 1 agree on all 20, step 2 agree on 18/20 (0.90), step 3 agree on 18/18 (1.0).
    anchors = list(range(20))
    t_drafts = [[i, i + 100, i + 200] for i in anchors]
    t_margins = [[2.0, 2.0, 2.0] for _ in anchors]
    l_anchors = [{"anchor": i, "drafts": [i, i + 100, i + 200]} for i in anchors]
    # 1 disagreement on step 1 -> 19/20 = 0.95 (exact pass); 19 eligible for step 2
    l_anchors[0]["drafts"][0] = 999
    # 1 disagreement on step 2 -> 18/19 = 0.947 >= 0.90 (pass); 18 eligible for step 3
    l_anchors[1]["drafts"][1] = 999
    # 2 disagreements on step 3 -> 16/18 = 0.888 < 0.90 (miss)
    l_anchors[2]["drafts"][2] = 999
    l_anchors[3]["drafts"][2] = 999

    res = xcheck.compare({"anchors": anchors, "drafts": t_drafts, "margins": t_margins}, {"anchors": l_anchors})
    assert res["steps"]["1"]["passed"] is True
    assert res["steps"]["2"]["passed"] is True
    assert res["steps"]["3"]["passed"] is False
    assert res["passed"] is False

    # Fix one step-3 disagreement -> 17/18 = 0.944 >= 0.90 (pass)
    l_anchors[3]["drafts"][2] = 3 + 200
    res_ok = xcheck.compare({"anchors": anchors, "drafts": t_drafts, "margins": t_margins}, {"anchors": l_anchors})
    assert res_ok["passed"] is True

    # Zero confident anchors at step 3 never pass even with 100% agreement on all anchors
    t_margins_zero = [[2.0, 2.0, 0.5] for _ in anchors]
    res_zero = xcheck.compare(
        {"anchors": anchors, "drafts": t_drafts, "margins": t_margins_zero}, {"anchors": l_anchors}
    )
    assert res_zero["steps"]["3"]["confident"] == {"positions": 0, "agreed": 0, "rate": None}
    assert res_zero["steps"]["3"]["passed"] is False
    assert res_zero["passed"] is False


def test_compare_rejects_mismatched_anchors():
    teacher = {"anchors": [0, 1], "drafts": [[1, 2, 3], [4, 5, 6]], "margins": [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]}
    with pytest.raises(ValueError, match="anchor mismatch"):
        xcheck.compare(teacher, {"anchors": [{"anchor": 0, "drafts": [1, 2, 3]}]})
    with pytest.raises(ValueError, match="duplicate anchor"):
        xcheck.compare(
            teacher,
            {"anchors": [{"anchor": 0, "drafts": [1, 2, 3]}, {"anchor": 0, "drafts": [4, 5, 6]}]},
        )


def _make_set(root: Path, name: str, *, hnorm: str = "flat", drafts: list[list[int]], margins: list[list[float]]):
    set_dir = root / "model" / name
    set_dir.mkdir(parents=True, exist_ok=True)
    anchors = list(range(len(drafts)))
    (set_dir / "manifest.json").write_text(json.dumps({"set": f"model/{name}", "base": "s1", "hnorm": hnorm}))
    (set_dir / "ids.json").write_text(json.dumps({"prompt": [1, 2, 3, 4], "decode": [5, 6]}))
    (set_dir / "drafts.json").write_text(json.dumps({"anchors": anchors, "drafts": drafts, "margins": margins}))
    for rel in (f"model/{name}/manifest.json", f"model/{name}/ids.json", f"model/{name}/drafts.json"):
        os.chmod(root / rel, 0o444)
        refdata.list_file(rel, root=root)
    os.chmod(set_dir, 0o555)


def _make_mock_harness(tmp_path: Path, output_obj: dict, *, log_args: Path | None = None) -> Path:
    script = tmp_path / "mock-harness"
    payload = json.dumps(output_obj)
    log_line = f"Path({str(log_args)!r}).write_text(json.dumps(sys.argv[1:]))\n" if log_args else ""
    script.write_text(f"#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\n{log_line}print({payload!r})\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_cli_golden_xcheck_pass_write_once_and_force(tmp_path: Path):
    root = tmp_path / "refdata"
    drafts = [[10, 20, 30], [11, 21, 31]]
    margins = [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]
    _make_set(root, "mtp-s1", drafts=drafts, margins=margins)
    gguf = tmp_path / "Qwen4-BF16.gguf"
    gguf.write_bytes(b"fake-gguf-bytes")
    args_log = tmp_path / "args.json"
    harness = _make_mock_harness(
        tmp_path,
        {
            "llama_commit": "1c67757a4",
            "gguf": gguf.name,
            "anchors": [{"anchor": 0, "drafts": [10, 20, 30]}, {"anchor": 1, "drafts": [11, 21, 31]}],
        },
        log_args=args_log,
    )
    sha = "a" * 40
    rc = cli.main(
        [
            "golden",
            "xcheck",
            "--llama-bin",
            str(harness),
            "--gguf",
            str(gguf),
            "--sets",
            "mtp-s1",
            "--root",
            str(root),
            "--source-commit",
            sha,
            "--llama-arg=--cpu-moe",
            "--llama-arg=-ngl",
            "--llama-arg",
            "99",
        ]
    )
    assert rc == 0
    report_path = root / "reports" / "mtp-xcheck" / "mtp-s1.json"
    assert report_path.is_file()
    assert not (report_path.stat().st_mode & 0o222)
    refdata.verify(root)
    report = json.loads(report_path.read_text())
    assert report["passed"] is True
    assert report["llama_commit"] == "1c67757a4"
    assert report["gguf"]["name"] == "Qwen4-BF16.gguf"
    assert report["gguf"]["sha256"] == refdata.sha256(gguf)
    assert report["harness"]["args"] == ["--cpu-moe", "-ngl", "99"]
    assert report["versions"]["ttiom_commit"] == sha
    forwarded = json.loads(args_log.read_text())
    assert "--cpu-moe" in forwarded and "-ngl" in forwarded and "99" in forwarded

    # Second run without --force skips the existing report
    args_log.unlink()
    rc2 = cli.main(
        [
            "golden",
            "xcheck",
            "--llama-bin",
            str(harness),
            "--gguf",
            str(gguf),
            "--sets",
            "mtp-s1",
            "--root",
            str(root),
            "--source-commit",
            sha,
        ]
    )
    assert rc2 == 0
    assert not args_log.exists()

    # With --force it reruns and replaces
    rc3 = cli.main(
        [
            "golden",
            "xcheck",
            "--llama-bin",
            str(harness),
            "--gguf",
            str(gguf),
            "--sets",
            "mtp-s1",
            "--root",
            str(root),
            "--source-commit",
            sha,
            "--force",
        ]
    )
    assert rc3 == 0
    assert args_log.exists()
    refdata.verify(root)


def test_cli_golden_xcheck_miss_writes_report_and_exits_1(tmp_path: Path):
    root = tmp_path / "refdata"
    _make_set(root, "mtp-s1", drafts=[[10, 20, 30], [11, 21, 31]], margins=[[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"gguf")
    harness = _make_mock_harness(
        tmp_path,
        {
            "llama_commit": "1c67757a4",
            "gguf": gguf.name,
            "anchors": [{"anchor": 0, "drafts": [99, 20, 30]}, {"anchor": 1, "drafts": [11, 21, 31]}],
        },
    )
    rc = cli.main(
        [
            "golden",
            "xcheck",
            "--llama-bin",
            str(harness),
            "--gguf",
            str(gguf),
            "--sets",
            "mtp-s1",
            "--root",
            str(root),
        ]
    )
    assert rc == 1
    report_path = root / "reports" / "mtp-xcheck" / "mtp-s1.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text())
    assert report["passed"] is False
    assert report["steps"]["1"]["disagreements"] == [
        {"anchor": 0, "teacher": 10, "llama": 99, "margin": 2.0, "confident": True}
    ]
    refdata.verify(root)


def test_cli_golden_xcheck_rejects_non_flat_and_bad_commit(tmp_path: Path):
    root = tmp_path / "refdata"
    _make_set(root, "mtp-s1-ps", hnorm="per_stream", drafts=[[10, 20, 30]], margins=[[2.0, 2.0, 2.0]])
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"gguf")
    harness = _make_mock_harness(tmp_path, {"llama_commit": "1c67757a4", "gguf": gguf.name, "anchors": []})

    rc = cli.main(
        [
            "golden",
            "xcheck",
            "--llama-bin",
            str(harness),
            "--gguf",
            str(gguf),
            "--sets",
            "mtp-s1-ps",
            "--root",
            str(root),
        ]
    )
    assert rc == 1
    assert not (root / "reports" / "mtp-xcheck" / "mtp-s1-ps.json").exists()

    rc_bad_sha = cli.main(
        [
            "golden",
            "xcheck",
            "--llama-bin",
            str(harness),
            "--gguf",
            str(gguf),
            "--sets",
            "mtp-s1-ps",
            "--root",
            str(root),
            "--source-commit",
            "not-a-sha",
        ]
    )
    assert rc_bad_sha == 2


def test_cli_golden_xcheck_mtp_l1_uses_80_pct_bounds_for_drafts_2_and_3(tmp_path: Path):
    # 10 confident anchors: step 1 10/10 (100%), step 2 8/10 (80%), step 3 7/8 (87.5%)
    # Passes on mtp-l1 (bounds 95/80/80), misses on mtp-s1 (bounds 95/90/90).
    root = tmp_path / "refdata"
    drafts = [[i, i + 100, i + 200] for i in range(10)]
    margins = [[2.0, 2.0, 2.0] for _ in range(10)]
    _make_set(root, "mtp-l1", drafts=drafts, margins=margins)
    _make_set(root, "mtp-s1", drafts=drafts, margins=margins)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"gguf")
    l_anchors = [{"anchor": i, "drafts": [i, i + 100, i + 200]} for i in range(10)]
    l_anchors[0]["drafts"][1] = 999  # step 2 miss #1
    l_anchors[1]["drafts"][1] = 999  # step 2 miss #2 -> 8/10 = 80%
    l_anchors[2]["drafts"][2] = 999  # step 3 miss #1 -> 7/8 = 87.5%
    harness = _make_mock_harness(tmp_path, {"llama_commit": "1c67757a4", "gguf": gguf.name, "anchors": l_anchors})

    rc_l1 = cli.main(
        [
            "golden",
            "xcheck",
            "--llama-bin",
            str(harness),
            "--gguf",
            str(gguf),
            "--sets",
            "mtp-l1",
            "--root",
            str(root),
        ]
    )
    assert rc_l1 == 0
    r_l1 = json.loads((root / "reports" / "mtp-xcheck" / "mtp-l1.json").read_text())
    assert r_l1["bounds"] == {"1": 0.95, "2": 0.80, "3": 0.80}
    assert r_l1["passed"] is True

    rc_s1 = cli.main(
        [
            "golden",
            "xcheck",
            "--llama-bin",
            str(harness),
            "--gguf",
            str(gguf),
            "--sets",
            "mtp-s1",
            "--root",
            str(root),
        ]
    )
    assert rc_s1 == 1
    r_s1 = json.loads((root / "reports" / "mtp-xcheck" / "mtp-s1.json").read_text())
    assert r_s1["bounds"] == {"1": 0.95, "2": 0.90, "3": 0.90}
    assert r_s1["passed"] is False
