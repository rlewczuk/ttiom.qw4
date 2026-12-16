# SPDX-License-Identifier: Apache-2.0
"""The engine command line of a device run (built, never run) and the session's defaults."""

import json
import re

from ttiom.eval import cli, report
from ttiom.eval.runs import Session

from .conftest import ENGINE, ROOT


def test_device_command(tmp_path):
    args = cli.parser().parse_args(["quality", "--model", "/m/d.gguf", "--set", "a=1", "--out", str(tmp_path)])
    argv = Session("quality", args).command([("k.v", 1)])
    assert argv[:6] == [str(ROOT / "scripts" / "device-run"), "--device", "--ram", "--timeout", "14400", "--"]
    assert argv[6:] == [
        str(ENGINE),
        "--model",
        "/m/d.gguf",
        "--set",
        "a=1",
        "--set",
        "k.v=1",
        "--set",
        "placement.profile.shipped_only=true",
    ]


def test_out_default_under_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    args = cli.parser().parse_args(["quality", "--fake", "--timeout", "60"])
    session = Session("quality", args)
    assert session.out.parent == tmp_path / "eval"
    assert re.fullmatch(r"\d{8}-\d{6}-quality", session.out.name)
    assert session.out.name.startswith(session.started.strftime("%Y%m%d-%H%M%S"))
    assert session.timeout_s == 60 and session.model_path is None


def test_usage_errors():
    assert cli.main([]) == 2
    assert cli.main(["quality", "--set", "no-equals"]) == 2
    assert cli.main(["quality", "--timeout", "0"]) == 2
    assert cli.main(["quality", "--spec", "-1"]) == 2
    assert cli.main(["quality", "--spec", "abc"]) == 2


def test_spec_and_drafter_command(tmp_path):
    # Every command accepts --spec and --drafter; absent leaves argv unchanged.
    extra = {"abba": ["--kind", "speed"], "retrieval": ["--sample", "/s"], "longgate": ["--level", "reduced"]}
    for kind in cli.COMMANDS:
        args = cli.parser().parse_args([kind, *extra.get(kind, ()), "--spec", "3", "--drafter", "/m/mtp.gguf"])
        assert args.spec == 3 and str(args.drafter) == "/m/mtp.gguf", kind
    # With --spec and --drafter: --drafter FILE in argv, --set spec=K after every --set entry.
    args = cli.parser().parse_args(
        [
            "speed",
            "--model",
            "/m/d.gguf",
            "--drafter",
            "/m/mtp.gguf",
            "--set",
            "a=1",
            "--set",
            "spec=1",
            "--spec",
            "3",
            "--out",
            str(tmp_path),
        ]
    )
    session = Session("speed", args)
    argv = session.command([("k.v", 2)])
    assert argv[6:] == [
        str(ENGINE),
        "--model",
        "/m/d.gguf",
        "--drafter",
        "/m/mtp.gguf",
        "--set",
        "a=1",
        "--set",
        "spec=1",
        "--set",
        "spec=3",
        "--set",
        "k.v=2",
        "--set",
        "placement.profile.shipped_only=true",
    ]
    # When keys explicitly sets spec (e.g. spec-identity's spec0), --spec is not duplicated.
    argv0 = session.command([("spec", 0)])
    assert argv0[6:] == [
        str(ENGINE),
        "--model",
        "/m/d.gguf",
        "--drafter",
        "/m/mtp.gguf",
        "--set",
        "a=1",
        "--set",
        "spec=1",
        "--set",
        "spec=0",
        "--set",
        "placement.profile.shipped_only=true",
    ]


def test_usage_error_exits_2(monkeypatch, capsys):
    from ttiom.eval.errors import UsageError

    def boom(_args):
        raise UsageError("bad combination")

    monkeypatch.setitem(cli.COMMANDS, "speed", cli.Command("h", cli.COMMANDS["speed"].add_arguments, boom, 60))
    assert cli.main(["speed"]) == 2
    assert "bad combination" in capsys.readouterr().err


def test_write_report_records_spec_and_drafter_options(tmp_path, monkeypatch):
    from ttiom.eval.runs import Record

    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    out = tmp_path / "out"
    out.mkdir()
    args = cli.parser().parse_args(["speed", "--fake", "--spec", "3", "--drafter", "/m/mtp.gguf", "--out", str(out)])
    session = Session("speed", args)
    build = {"ttiom_commit": "abc", "ttiom_dirty": False, "tt_metal_commit": "def"}
    session.records.append(Record("default", ["ttiom"], {"build": build, "config": {}}, []))
    summary = report.write_report(
        session, [{"name": "default", "config": {}, "results": {}}], {}, [], {"options": {"last": 10}}
    )
    assert summary["options"] == {"last": 10, "spec": 3, "drafter": "/m/mtp.gguf"}
    on_disk = json.loads((out / "summary.json").read_text())
    assert on_disk["options"] == {"last": 10, "spec": 3, "drafter": "/m/mtp.gguf"}


def test_write_json_leaves_no_tmp(tmp_path):
    report.write_text(tmp_path / "summary.json", json.dumps({"a": 1}))
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]


def test_repro_and_speed_device_commands(tmp_path):
    prefix = [str(ROOT / "scripts" / "device-run"), "--device", "--ram", "--timeout", "3600", "--"]
    for kind, keys in (("speed", ()), ("repro", (("reproducible", True),))):
        args = cli.parser().parse_args([kind, "--model", "/m/d.gguf", "--out", str(tmp_path)])
        argv = Session(kind, args).command(keys)
        assert argv[:6] == prefix, kind
        keys = ["--set", "reproducible=true"] if kind == "repro" else []
        assert argv[7:] == ["--model", "/m/d.gguf", *keys, "--set", "placement.profile.shipped_only=true"], kind
