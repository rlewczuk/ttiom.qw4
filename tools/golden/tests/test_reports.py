# SPDX-License-Identifier: Apache-2.0
"""ttiom-golden reports and readme, on a tmp refdata: no GPU."""

import json
import stat
import subprocess

import pytest

from ttiom_golden import REPO, cli, store

HEAD = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data" / "refdata"


def _report(prompt, mode, commit=HEAD, failures=()):
    return {
        "run": {"prompt": prompt, "set": "real", "mode": mode},
        "commit": commit,
        "torch": "2.11.0+cpu",
        "wall_s": 12.5,
        "peak_rss_anon": 3 * 10**9,
        "failures": list(failures),
    }


def _write(d, reports):
    d.mkdir(parents=True, exist_ok=True)
    for name, r in reports.items():
        (d / name).write_text(json.dumps(r))
    return d


def test_reports_publishes_a_read_only_set_with_a_manifest_and_the_readme(tmp_path, root):
    runs = _write(
        tmp_path / "runs",
        {"forced-s1.json": _report("s1", "forced"), "chain-s2.json": _report("s2", "chain", failures=[{"m": 1}])},
    )

    assert cli.main(["reports", str(runs)]) == 0

    d = root / "reports" / f"ref-{HEAD}"
    manifest = json.loads((d / "manifest.json").read_text())
    tree = subprocess.run(["git", "-C", str(REPO), "rev-parse", f"{HEAD}:python/src/ttiom/ref"], capture_output=True)
    assert manifest["commit"] == HEAD and manifest["torch"] == "2.11.0+cpu"
    assert manifest["ref_tree"] == tree.stdout.decode().strip()
    assert manifest["runs"] == [
        {"file": "chain-s2.json", "prompt": "s2", "mode": "chain", "wall_s": 12.5, "peak_rss_anon": 3 * 10**9}
        | {"pass": False, "failures": 1},
        {"file": "forced-s1.json", "prompt": "s1", "mode": "forced", "wall_s": 12.5, "peak_rss_anon": 3 * 10**9}
        | {"pass": True, "failures": 0},
    ]
    assert json.loads((d / "forced-s1.json").read_text()) == _report("s1", "forced")
    assert stat.S_IMODE((d / "forced-s1.json").stat().st_mode) == 0o444 and stat.S_IMODE(d.stat().st_mode) == 0o555
    assert (root / "README.md").read_text() == (REPO / "docs" / "REFDATA.md").read_text()
    assert store.verify(root) == 4  # the two reports, the manifest and README.md


@pytest.mark.parametrize(
    "reports",
    [
        {"a.json": _report("s1", "forced"), "b.json": _report("s2", "forced", commit="0" * 40)},
        {"a.json": _report("s1", "forced", commit=HEAD + "-dirty")},
        {"a.json": _report("s1", "forced", commit="unknown")},
    ],
    ids=["mixed", "dirty", "unknown"],
)
def test_reports_refuses_runs_not_from_one_commit(tmp_path, root, reports, capsys):
    assert cli.main(["reports", str(_write(tmp_path / "runs", reports))]) == 1
    assert "commit" in capsys.readouterr().err
    assert not (root / "reports").exists()


def test_reports_refuses_an_existing_set_and_an_empty_dir(tmp_path, root):
    runs = _write(tmp_path / "runs", {"a.json": _report("s1", "forced")})
    assert cli.main(["reports", str(runs)]) == 0
    assert cli.main(["reports", str(runs)]) == 1
    assert cli.main(["reports", str(_write(tmp_path / "empty", {}))]) == 1


def test_readme_refreshes_refdata_readme(root):
    root.mkdir(parents=True)
    (root / "README.md").write_text("old")

    assert cli.main(["readme"]) == 0

    assert (root / "README.md").read_text() == (REPO / "docs" / "REFDATA.md").read_text()
    assert store.verify(root) == 1
