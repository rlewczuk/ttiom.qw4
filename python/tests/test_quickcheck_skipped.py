# SPDX-License-Identifier: Apache-2.0
"""scripts/lib/machine.sh's ctest_skipped_tests and quickcheck_skipped_report."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_machine_sh(tmp_path: Path, cmd: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env_file = tmp_path / "machine.env"
    env_file.write_text("")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("TTIOM_", "CCACHE_", "GIT_"))
        and k not in ("TMPDIR", "OMPI_MCA_btl_sm_backing_directory", "CMAKE_BUILD_PARALLEL_LEVEL")
    }
    env["TTIOM_ENV"] = str(env_file)
    env.update(extra_env or {})
    script = ROOT / "scripts" / "lib" / "machine.sh"
    return subprocess.run(
        ["bash", "-c", f'. "{script}"; {cmd}'],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )


PASSED_LOG = """\
Test project /tmp/build
      Start  1: host_alpha
 1/2 Test  #1: host_alpha .......................   Passed    0.12 sec
      Start  2: host_beta
 2/2 Test  #2: host_beta ........................   Passed    0.34 sec
SKIP: unrelated log line mentioning ***Skipped inside test stdout

100% tests passed, 0 tests failed out of 2
"""

MIXED_HOST_LOG = """\
Test project /tmp/build
      Start  1: host_engine_startup
  1/238 Test   #1: host_engine_startup .............***Skipped   0.01 sec
      Start  2: host_ok
  2/238 Test   #2: host_ok .........................   Passed    0.05 sec
      Start 12: host_disabled
 12/238 Test  #12: host_disabled ...................***Not Run (Disabled)   0.00 sec
"""

SINGLE_DEVICE_LOG = """\
Test project /tmp/build
      Start 1: qwen4_gr
1/1 Test #1: qwen4_gr ...........................***Skipped   0.01 sec
"""


def test_ctest_skipped_tests_returns_empty_when_all_pass(tmp_path):
    log = tmp_path / "quickcheck-host.log"
    log.write_text(PASSED_LOG)
    result = run_machine_sh(tmp_path, f'ctest_skipped_tests "{log}"')
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")


def test_ctest_skipped_tests_extracts_skipped_and_not_run_across_logs(tmp_path):
    host_log = tmp_path / "quickcheck-host.log"
    device_log = tmp_path / "quickcheck-device.log"
    host_log.write_text(MIXED_HOST_LOG)
    device_log.write_text(SINGLE_DEVICE_LOG)
    result = run_machine_sh(tmp_path, f'ctest_skipped_tests "{host_log}" "{device_log}"')
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["host_engine_startup", "host_disabled", "qwen4_gr"]


def test_ctest_skipped_tests_ignores_missing_log_files(tmp_path):
    missing = tmp_path / "quickcheck-host.log"
    device_log = tmp_path / "quickcheck-device.log"
    device_log.write_text(SINGLE_DEVICE_LOG)
    result = run_machine_sh(tmp_path, f'ctest_skipped_tests "{missing}" "{device_log}"')
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["qwen4_gr"]


def test_quickcheck_skipped_report_keeps_existing_pass_format_when_zero_skipped(tmp_path):
    log = tmp_path / "quickcheck-host.log"
    log.write_text(PASSED_LOG)
    result = run_machine_sh(
        tmp_path,
        f'quickcheck_skipped_report 238 "build 0s, total 5s" "{log}" "{tmp_path / "missing.log"}"',
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "quickcheck: PASS (238 tests; build 0s, total 5s)\n"


def test_quickcheck_skipped_report_warns_and_notes_unset_ttiom_model(tmp_path):
    host_log = tmp_path / "quickcheck-host.log"
    device_log = tmp_path / "quickcheck-device.log"
    host_log.write_text(MIXED_HOST_LOG)
    device_log.write_text(SINGLE_DEVICE_LOG)
    result = run_machine_sh(
        tmp_path,
        f'quickcheck_skipped_report 238 "build 0s, total 5s" "{host_log}" "{device_log}"',
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "quickcheck: WARNING: 3 tests skipped: host_engine_startup, host_disabled, qwen4_gr (TTIOM_MODEL is unset)",
        "quickcheck: PASS (238 tests, 3 skipped; build 0s, total 5s)",
    ]


def test_quickcheck_skipped_report_omits_unset_note_when_ttiom_model_is_set(tmp_path):
    device_log = tmp_path / "quickcheck-device.log"
    device_log.write_text(SINGLE_DEVICE_LOG)
    result = run_machine_sh(
        tmp_path,
        f'quickcheck_skipped_report 1 "build 0s, total 1s" "{device_log}"',
        extra_env={"TTIOM_MODEL": "/v/data1/models/qwen4.gguf"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "quickcheck: WARNING: 1 test skipped: qwen4_gr",
        "quickcheck: PASS (1 tests, 1 skipped; build 0s, total 1s)",
    ]
