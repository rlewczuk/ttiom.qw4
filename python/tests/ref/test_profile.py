# SPDX-License-Identifier: Apache-2.0
"""ttiom-ref profile trace, build and all (Qwen4)."""

import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pytest

from ttiom.ref import calibration, cli, usage_profile
from ttiom.ref import traces as traces_mod
from ttiom.ref.profile import build, golden, models, plan, tracing

QWEN_TRACE = {"writer": "ttiom.ref teacher", "experts": 256, "model": "Qwen4-35B-A3B"}


def write_set(root, lengths, *, decode=None, categories=None, name="test-calibration"):
    """A synthetic Qwen4 Calibration Set in root: document i has lengths[i] ids (i * 1000 + position, mod 248320) and
    decode[i] spans (default none); calibration.json has model, name and ids_sha256."""
    root.mkdir(parents=True, exist_ok=True)
    decode = decode or {}
    categories = categories or {}
    ids, lines, offset = [], [], 0
    for i, n in enumerate(lengths):
        ids.append((np.arange(n, dtype=np.int64) + i * 1000) % 248_320)
        doc = {
            "index": i,
            "category": categories.get(i, "code" if i % 2 == 0 else "chat"),
            "dataset": "synthetic",
            "row": f"rows.jsonl:{i}",
            "offset": offset,
            "tokens": n,
            "decode": [list(s) for s in decode.get(i, [])],
        }
        lines.append(json.dumps(doc))
        offset += n
    data = np.concatenate(ids).astype("<u4").tobytes() if ids else b""
    (root / "ids.u32").write_bytes(data)
    (root / "documents.jsonl").write_text("".join(line + "\n" for line in lines))
    cal = {"model": "qwen4", "name": name, "ids_sha256": hashlib.sha256(data).hexdigest(), "tokens": offset}
    (root / "calibration.json").write_text(json.dumps(cal))
    return root


def _plan(root, **kw):
    cal = json.loads((root / "calibration.json").read_text())
    return plan.make_plan(calibration.load(root), plan.options(cal, **kw))


def _sessions(p):
    return [[d.session for d in batch] for batch in p.batches]


# plan


def test_plan_batches_whole_documents_in_index_order(tmp_path):
    root = write_set(tmp_path / "cal", [300, 400, 200, 900, 200, 100, 50])
    p = _plan(root, batch_tokens=1000)
    # 300+400+200 = 900; 900 (+200 > 1000); 200+100+50
    assert _sessions(p) == [[0, 1, 2], [3], [4, 5, 6]]
    assert all(sum(d.tokens for d in b) <= 1000 for b in p.batches)


def test_plan_puts_a_document_over_batch_tokens_alone(tmp_path):
    root = write_set(tmp_path / "cal", [300, 1500, 200, 200])
    assert _sessions(_plan(root, batch_tokens=1000)) == [[0], [1], [2, 3]]


def test_plan_covers_every_document_exactly_once(tmp_path):
    lengths = [int(x) for x in np.random.default_rng(1).integers(1, 3000, 200)]
    root = write_set(tmp_path / "cal", lengths)
    p = _plan(root, batch_tokens=4000)
    assert [d.session for b in p.batches for d in b] == list(range(200))
    for b in p.batches:
        assert len(b) == 1 or sum(d.tokens for d in b) <= 4000


def test_plan_refuses_a_document_of_32769_tokens(tmp_path):
    root = write_set(tmp_path / "cal", [100, 32_769])
    with pytest.raises(plan.PlanError, match="document 1.*32769 tokens"):
        _plan(root)
    write_set(tmp_path / "ok", [100, 32_768])
    assert _sessions(_plan(tmp_path / "ok")) == [[0, 1]]


def test_plan_writes_batch_files_and_index(tmp_path):
    root = write_set(tmp_path / "cal", [3, 2, 4], decode={1: [(0, 1)]}, categories={2: "math"})
    p = _plan(root, batch_tokens=5, layers=4)
    traces = tmp_path / "traces"
    plan.write_plan(traces, p)
    assert sorted(x.name for x in (traces / "batches").iterdir()) == ["0000.json", "0001.json"]
    b0 = json.loads((traces / "batches/0000.json").read_text())
    assert b0 == {
        "batch": 0,
        "layers": 4,
        "documents": [
            {"session": 0, "ids": [0, 1, 2], "decode": []},
            {"session": 1, "ids": [1000, 1001], "decode": [[0, 1]]},
        ],
    }
    index = json.loads((traces / "index.json").read_text())
    assert index["files"] == {
        "0000.trace": [
            {"session": 0, "document": 0, "category": "code", "tokens": 3},
            {"session": 1, "document": 1, "category": "chat", "tokens": 2},
        ],
        "0001.trace": [{"session": 2, "document": 2, "category": "math", "tokens": 4}],
    }
    options = index["options"]
    assert options["source"] == "teacher" and options["layers"] == 4 and options["limit_tokens"] is None
    assert options["batch_tokens"] == 5 and options["batch_tokens_from"] == "option"
    assert options["ids_sha256"] == json.loads((root / "calibration.json").read_text())["ids_sha256"]
    assert options["calibration"] == "test-calibration"


def test_default_batch_tokens_and_its_rule_are_in_the_options(tmp_path):
    root = write_set(tmp_path / "cal", [10])
    options = _plan(root).options
    assert options["batch_tokens"] == (900 - models.QWEN4.fixed_s) * models.QWEN4.tokens_per_s
    assert options["batch_tokens_from"] == "default"
    assert options["fixed_s"] == 135 and options["tokens_per_s"] == 250 and "900" in options["batch_rule"]
    assert options["layers"] == 40


def test_limit_tokens_cuts_the_last_document_and_clips_its_spans(tmp_path):
    root = write_set(tmp_path / "cal", [400, 500, 300], decode={1: [(10, 50), (100, 200), (250, 400)]})
    p = _plan(root, limit_tokens=600, batch_tokens=1000)
    docs = [d for b in p.batches for d in b]
    assert [(d.session, d.tokens) for d in docs] == [(0, 400), (1, 200)]
    assert docs[1].decode == ((10, 50), (100, 200)) and docs[1].cut_from == 500
    assert list(docs[1].ids) == list(range(1000, 1200))
    traces = tmp_path / "traces"
    plan.write_plan(traces, p)
    entries = json.loads((traces / "index.json").read_text())["files"]["0000.trace"]
    assert entries[1] == {"session": 1, "document": 1, "category": "chat", "tokens": 200, "cut_from": 500}
    assert json.loads((traces / "batches/0000.json").read_text())["documents"][1]["decode"] == [[10, 50], [100, 200]]


def test_limit_tokens_drops_a_span_the_cut_empties(tmp_path):
    root = write_set(tmp_path / "cal", [100, 100], decode={1: [(10, 20), (50, 60)]})
    doc = _plan(root, limit_tokens=150).batches[0][1]
    assert doc.decode == ((10, 20),)


def test_limit_tokens_plan_is_identical_on_two_runs_and_holds_at_most_n_tokens(tmp_path):
    lengths = [int(x) for x in np.random.default_rng(2).integers(1, 3000, 50)]
    root = write_set(tmp_path / "cal", lengths)
    for name in ("a", "b"):
        plan.write_plan(tmp_path / name, _plan(root, limit_tokens=20_000, batch_tokens=7000, layers=4))
    a, b = tmp_path / "a", tmp_path / "b"
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    assert all((a / f).read_bytes() == (b / f).read_bytes() for f in files)
    index = json.loads((a / "index.json").read_text())
    batches = {f"{p.stem}.trace": json.loads(p.read_text()) for p in (a / "batches").glob("*.json")}
    assert sum(e["tokens"] for es in index["files"].values() for e in es) == 20_000
    for name, entries in index["files"].items():
        docs = batches[name]["documents"]
        assert [e["session"] for e in entries] == [d["session"] for d in docs]
        assert [e["tokens"] for e in entries] == [len(d["ids"]) for d in docs]
        assert [e["category"] for e in entries] == ["code" if d["session"] % 2 == 0 else "chat" for d in docs]


def _tree(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}


def test_the_same_options_pass_and_keep_the_plan(tmp_path):
    root = write_set(tmp_path / "cal", [300, 400])
    traces = tmp_path / "traces"
    plan.write_plan(traces, _plan(root))
    before = _tree(traces)
    plan.check_options(traces, _plan(root).options)
    plan.write_plan(traces, _plan(root))
    assert _tree(traces) == before
    assert plan.planned(traces) == [(0, 700)]


def test_plan_leftovers_without_index_are_replaced(tmp_path):
    root = write_set(tmp_path / "cal", [300, 400])
    traces = tmp_path / "traces"
    (traces / "batches.tmp").mkdir(parents=True)
    (traces / "batches.tmp/0007.json").write_text("{}")
    (traces / "batches").mkdir()
    (traces / "batches/0009.json").write_text("{}")
    (traces / "index.json.tmp").write_text("{}")
    plan.write_plan(traces, _plan(root))
    assert sorted(p.name for p in traces.iterdir()) == ["batches", "index.json"]
    assert [p.name for p in (traces / "batches").iterdir()] == ["0000.json"]


# the batch runner, with the fake teacher

FAKE = [sys.executable, str(Path(__file__).with_name("fake_golden.py"))]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """The fake command's control (a dict: edit it, then call .save()) and its log; locks in tmp_path/locks."""
    locks = tmp_path / "locks"
    locks.mkdir()
    control = Control(tmp_path / "fake.json", lock_dir=str(locks), log=str(tmp_path / "fake.jsonl"))
    control.save()
    monkeypatch.setenv("FAKE_GOLDEN", str(control.path))
    monkeypatch.setenv("TTIOM_LOCK_DIR", str(locks))
    monkeypatch.delenv("TTIOM_LOCKS_HELD", raising=False)
    return control


class Control(dict):
    def __init__(self, path, **kw):
        super().__init__(kw)
        self.path = path

    def save(self):
        self.path.write_text(json.dumps(self))

    def calls(self):
        log = Path(self["log"])
        lines = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return [c for c in lines if "child" not in c]

    def children(self):
        log = Path(self["log"])
        lines = log.read_text().splitlines() if log.exists() else []
        return [json.loads(line)["child"] for line in lines if '"child"' in line]


def _one_batch(tmp_path, lengths=(5, 7), layers=4):
    root = write_set(tmp_path / "cal", list(lengths))
    traces = tmp_path / "traces"
    plan.write_plan(traces, _plan(root, layers=layers, batch_tokens=1000, limit_tokens=sum(lengths)))
    return traces


def test_batch_command_takes_ram_then_gpu_then_the_timeout(tmp_path):
    argv = golden.batch_command(
        ["G"], tmp_path, Path("b/0003.json"), Path("0003.trace"), 4, lock_wait_s=600, timeout_s=900, kill_after_s=30
    )
    ram, gpu = str(tmp_path / "ram.lock"), str(tmp_path / "gpu.lock")
    assert argv == [
        *("flock", "-E", "75", "-w", "600", ram),
        *("flock", "-E", "75", "-w", "600", gpu),
        *("timeout", "-k", "30", "900"),
        *("G", "trace", "--batch", "b/0003.json", "--out", "0003.trace", "--layers", "4"),
    ]


def _run(traces, fake, **kw):
    argv = golden.batch_command(
        FAKE,
        Path(fake["lock_dir"]),
        traces / "batches/0000.json",
        traces / "0000.trace",
        4,
        lock_wait_s=kw.pop("lock_wait_s", 600),
        timeout_s=kw.pop("timeout_s", 900),
        kill_after_s=5,
    )
    return golden.run_batch(argv, "0000", kill_after_s=5, **kw)


def test_run_batch_runs_the_fake_under_both_locks(tmp_path, fake):
    traces = _one_batch(tmp_path)
    _run(traces, fake, log=lambda s: None)
    assert [c["locks"] for c in fake.calls()] == [[True, True]]
    assert (traces / "0000.trace").is_file() and (traces / "0000.json").is_file()
    assert [h["session"] for kind, h, *_ in traces_mod.read_trace(traces / "0000.trace") if h["layer"] == 0] == [0, 1]


def test_run_batch_retries_a_busy_lock(tmp_path, fake):
    traces = _one_batch(tmp_path)
    holder = subprocess.Popen(["flock", str(Path(fake["lock_dir"]) / "ram.lock"), "sleep", "2.5"])
    try:
        while _free(Path(fake["lock_dir"]))[0]:
            time.sleep(0.02)
        lines = []
        _run(traces, fake, lock_wait_s=1, log=lines.append)
    finally:
        holder.wait()
    assert any("exit 75" in line for line in lines)
    assert len(fake.calls()) == 1 and (traces / "0000.trace").is_file()


def test_run_batch_over_its_timeout_fails_naming_the_batch(tmp_path, fake):
    traces = _one_batch(tmp_path)
    fake["sleep"] = {"0": 30}
    fake.save()
    start = time.monotonic()
    with pytest.raises(golden.RunError, match="batch 0000.*124"):
        _run(traces, fake, timeout_s=1, log=lambda s: None)
    assert time.monotonic() - start < 15


# trace: the loop, locks and resume


def _free(lock_dir):
    return [
        subprocess.run(["flock", "-n", str(lock_dir / f"{x}.lock"), "true"]).returncode == 0 for x in ("ram", "gpu")
    ]


def _trace(tmp_path, fake=None, *, log=None, **kw):
    kw.setdefault("calibration_dir", tmp_path / "cal")
    kw.setdefault("golden_cmd", FAKE)
    kw.setdefault("kill_after_s", 5)
    lines = [] if log is None else log
    tracing.trace(log=lines.append if log is None else log.append, **kw)
    return lines


def _three(tmp_path):
    write_set(tmp_path / "cal", [400, 300, 500, 200, 450])
    return {"layers": 4, "limit_tokens": 1850, "batch_tokens": 700, "traces": tmp_path / "traces"}


def test_trace_runs_each_batch_under_its_own_locks_and_frees_them_between(tmp_path, fake):
    opts = _three(tmp_path)
    lock_dir = Path(fake["lock_dir"])
    free = []
    tracing.trace(calibration_dir=tmp_path / "cal", golden_cmd=FAKE, log=lambda s: free.append(_free(lock_dir)), **opts)
    calls = fake.calls()
    assert [c["batch"] for c in calls] == [0, 1, 2] and len({c["pid"] for c in calls}) == 3
    assert all(c["locks"] == [True, True] for c in calls)
    assert free and all(f == [True, True] for f in free)
    for n in range(3):
        assert (opts["traces"] / f"{n:04d}.trace").is_file() and (opts["traces"] / f"{n:04d}.json").is_file()


def test_trace_logs_each_batch_and_the_projection(tmp_path, fake):
    lines = _trace(tmp_path, **_three(tmp_path))
    assert any(re.search(r"batch 0000: 700 tokens, lock wait [\d.]+ s.*wall [\d.]+ s", s) for s in lines)
    assert any(re.search(r"tok/s.*2 batches left.*projected", s) for s in lines)


@pytest.mark.parametrize("held", ["ram", "gpu", "device,ram"])
def test_trace_refuses_under_an_outer_lock(tmp_path, fake, monkeypatch, held):
    monkeypatch.setenv("TTIOM_LOCKS_HELD", held)
    opts = _three(tmp_path)
    with pytest.raises(ValueError, match="TTIOM_LOCKS_HELD"):
        _trace(tmp_path, **opts)
    assert not opts["traces"].exists() and fake.calls() == []


def test_trace_resume_skips_complete_batches_and_reruns_a_trace_without_its_sidecar(tmp_path, fake):
    opts = _three(tmp_path)
    _trace(tmp_path, **opts)
    traces = opts["traces"]
    before = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in traces.glob("0000.*")}
    (traces / "0001.json").unlink()
    (traces / "0002.trace").unlink()
    Path(fake["log"]).unlink()
    _trace(tmp_path, **opts)
    assert [c["batch"] for c in fake.calls()] == [1, 2]
    assert {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in traces.glob("0000.*")} == before
    assert all((traces / f"{n:04d}.{x}").is_file() for n in (1, 2) for x in ("trace", "json"))


@pytest.mark.parametrize(
    ("change", "key"),
    [
        ({"batch_tokens": 999}, "batch_tokens"),
        ({"layers": 3}, "layers"),
        ({"limit_tokens": 2000}, "limit_tokens"),
        ({}, "ids_sha256"),
    ],
)
def test_a_second_run_with_changed_options_refuses_and_changes_no_file(tmp_path, fake, change, key):
    opts = _three(tmp_path)
    _trace(tmp_path, **opts)
    before = _tree(opts["traces"])
    if key == "ids_sha256":
        write_set(tmp_path / "cal", [400, 300, 500, 200, 451])
    with pytest.raises(plan.PlanError, match=key):
        _trace(tmp_path, **(opts | change))
    assert _tree(opts["traces"]) == before
    assert [c["batch"] for c in fake.calls()] == [0, 1, 2]


def test_trace_a_failed_batch_stops_the_run_naming_it(tmp_path, fake):
    fake["exit"] = {"1": 3}
    fake.save()
    with pytest.raises(golden.RunError, match="batch 0001.*exited 3.*out of memory"):
        _trace(tmp_path, **_three(tmp_path))
    assert [c["batch"] for c in fake.calls()] == [0, 1]


def _stat_fields(pid):
    """The fields of /proc/<pid>/stat after the name (state is [0], session id [3]), or None if it is gone."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    except OSError:
        return None


def _alive(pid):
    return (f := _stat_fields(pid)) is not None and f[0] != "Z"


def _in_session(sid, stats=None):
    """The live pids in session `sid`; one read per stat file, so a process exiting meanwhile is skipped."""
    return [
        int(p.parent.name)
        for p in (Path("/proc").glob("[0-9]*/stat") if stats is None else stats)
        if (f := _stat_fields(p.parent.name)) and f[0] != "Z" and int(f[3]) == sid
    ]


def test_a_vanished_proc_entry_is_not_alive_nor_in_a_session():
    gone = int(Path("/proc/sys/kernel/pid_max").read_text()) + 1
    assert _stat_fields(gone) is None
    assert not _alive(gone)
    assert _in_session(os.getsid(0), stats=[Path(f"/proc/{gone}/stat")]) == []


class _Forked:
    """A forked child, with the Popen calls the signal test makes."""

    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        if self.returncode is None:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self.returncode = os.waitstatus_to_exitcode(status)
        return self.returncode

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(f"forked driver {self.pid}", timeout)
            time.sleep(0.02)
        return self.returncode

    def send_signal(self, sig):
        os.kill(self.pid, sig)

    def kill(self):
        self.send_signal(signal.SIGKILL)


def _fork_driver(kw, err=None):
    """tracing.trace(**kw) in a child forked from this process: its own process and main thread, golden.signals() as
    in the CLI, exit 128 + signum on a signal, 0 on return, 70 on any other error (traceback to err)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "This process .* is multi-threaded", DeprecationWarning)
        pid = os.fork()
    if pid:
        return _Forked(pid)
    code = 70
    try:
        target = os.open(err or os.devnull, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        for fd in (1, 2):
            os.dup2(target, fd)
        os.close(target)
        sys.stdout, sys.stderr = open(1, "w", closefd=False), open(2, "w", closefd=False)
        try:
            tracing.trace(**kw)
            code = 0
        except golden.Signalled as e:
            code = 128 + e.signum
    except BaseException:
        with contextlib.suppress(BaseException):
            traceback.print_exc()
    finally:
        with contextlib.suppress(BaseException):
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(code)  # never back into pytest


def _wait_for_child(driver, fake, err, timeout=90):
    """Wait until the fake logs a child (batch 1 started). If the driver exits first or the deadline passes, stop
    the driver (its signal handler kills the batch session) and fail with its exit status, stderr tail, the fake's
    log and the elapsed time."""
    start = time.monotonic()
    while not fake.children() and driver.poll() is None and time.monotonic() - start < timeout:
        time.sleep(0.05)
    if fake.children():
        return
    elapsed = time.monotonic() - start
    rc = driver.poll()
    if rc is None:
        driver.send_signal(signal.SIGTERM)
        try:
            driver.wait(45)
        except subprocess.TimeoutExpired:
            driver.kill()
            driver.wait()
    log = Path(fake["log"])
    pytest.fail(
        f"batch 1 never started after {elapsed:.1f} s; driver "
        + ("still running (stopped now)" if rc is None else f"exited {rc}")
        + f"\n--- driver stderr (tail) ---\n{err.read_text()[-2000:] if err.exists() else '(none)'}"
        + f"\n--- fake log ---\n{log.read_text() if log.exists() else '(none)'}"
    )


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_signal_during_batch_1_of_3_kills_its_processes_and_a_restart_completes_the_run(tmp_path, fake, signum):
    opts = _three(tmp_path)
    fake["sleep"] = {"1": 60}
    fake.save()
    kw = opts | {"calibration_dir": tmp_path / "cal", "golden_cmd": FAKE, "kill_after_s": 5}
    err = tmp_path / "driver.err"
    driver = _fork_driver(kw, err)
    _wait_for_child(driver, fake, err)
    traces = opts["traces"]
    before = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in traces.glob("0000.*")}
    driver.send_signal(signum)
    assert driver.wait(45) == 128 + signum
    calls = fake.calls()
    assert [c["batch"] for c in calls] == [0, 1]
    assert not _in_session(calls[1]["sid"])
    assert not any(_alive(pid) for pid in [calls[1]["pid"], *fake.children()])
    assert (traces / "0001.trace.tmp").exists() and not (traces / "0001.trace").exists()

    fake["sleep"] = {}
    fake.save()
    _trace(tmp_path, **opts)
    assert [c["batch"] for c in fake.calls()] == [0, 1, 1, 2]
    assert {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in traces.glob("0000.*")} == before
    assert not list(traces.glob("*.tmp"))
    assert all((traces / f"{n:04d}.{x}").is_file() for n in (1, 2) for x in ("trace", "json"))


# build


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data))
    return data


def _const_picks(session, n, layer):
    """Session 0 picks experts 0..7, session 1 picks 4..11, others 8 * session + 0..7; plus 64 * layer."""
    first = {0: 0, 1: 4}.get(session, 8 * session)
    experts = np.tile((np.arange(first, first + 8) + 64 * layer) % 256, (n, 1)).astype(np.int16)
    return experts, np.full((n, 8), 0.125, np.float32)


def _traced(tmp_path, lengths=(3, 2, 4), layers=2, batch_tokens=5, picks=_const_picks, edit=None):
    """A set planned into tmp_path/traces with its traces written directly; edit(session, experts, weights) may
    change a document's [L][T, 8] arrays (or return new ones) before it is written."""
    write_set(tmp_path / "cal", list(lengths))
    traces = tmp_path / "traces"
    plan.write_plan(traces, _plan(tmp_path / "cal", layers=layers, batch_tokens=batch_tokens))
    for batch_file in sorted((traces / "batches").glob("*.json")):
        batch = json.loads(batch_file.read_text())
        with traces_mod.TraceWriter(traces / f"{batch_file.stem}.trace", layers, **QWEN_TRACE) as w:
            for d in batch["documents"]:
                e, g = (
                    list(x) for x in zip(*(picks(d["session"], len(d["ids"]), x) for x in range(layers)), strict=True)
                )
                docs = edit(d["session"], e, g) if edit else None
                for e2, g2 in docs or [(e, g)]:
                    w.document(d["session"], e2, g2, d["decode"])
        (traces / f"{batch_file.stem}.json").write_text("{}")
    return traces


def test_build_counts_picks_per_layer_and_expert(tmp_path):
    traces = _traced(tmp_path)
    out = tmp_path / "out"
    build.build(traces, out, tmp_path / "cal")
    profile = usage_profile.check(out / "usage-profile.shipped", layers=2, experts=256)
    want = np.zeros((2, 256), np.uint64)
    # session 0 (3 tokens): 0..7; session 1 (2 tokens): 4..11; session 2 (4 tokens): 16..23; layer 1 adds 64
    for layer in range(2):
        b = 64 * layer
        want[layer, b + 0 : b + 4] = 3
        want[layer, b + 4 : b + 8] = 5
        want[layer, b + 8 : b + 12] = 2
        want[layer, b + 16 : b + 24] = 4
    assert (profile.counts == want).all()
    assert profile.k == 8 and profile.tokens == 9 and (profile.counts.sum(axis=1) == 8 * 9).all()
    assert profile.source == "test-calibration" and profile.model == "Qwen4-35B-A3B"


def test_build_writes_calibration_json_with_the_profile_and_reruns_byte_identically(tmp_path):
    traces = _traced(tmp_path)
    out = tmp_path / "out"
    build.build(traces, out, tmp_path / "cal")
    cal = json.loads((out / "calibration.json").read_text())
    assert cal["name"] == "test-calibration" and "compare" not in cal
    p = cal["profile"]
    data = (out / "usage-profile.shipped").read_bytes()
    assert p["sha256"] == hashlib.sha256(data).hexdigest()
    assert (p["layers"], p["k"], p["tokens"], p["source"]) == (2, 8, 9, "test-calibration")
    assert p["traces"] == str(traces.resolve()) and p["manifest_sha256"] is None
    # layer 0: 20 experts used of 256; top-32 holds all of them
    assert [x["top32_share"] for x in p["per_layer"]] == [1.0, 1.0]
    counts = usage_profile.read(out / "usage-profile.shipped").counts[0].astype(float)
    assert p["per_layer"][0]["cv"] == pytest.approx(counts.std() / counts.mean(), rel=1e-12)
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    build.build(traces, out, tmp_path / "cal")
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def _drop_last(session, e, g):
    if session == 1:
        return [([x[:-1] for x in e], [x[:-1] for x in g])]
    return None


def _twice(session, e, g):
    return [(e, g), (e, g)] if session == 1 else None


def _row(change):
    def edit(session, e, g):
        if session == 2:
            change(e[1][3], g[1][3])
        return None

    return edit


@pytest.mark.parametrize(
    ("edit", "lengths", "where", "what"),
    [
        (_drop_last, (3, 2, 4), "session 1 layer 0 pos 1", "missing"),
        (_twice, (3, 2, 4), "session 1 layer 0 pos 0", "covered 2 times"),
        (_row(lambda e, g: e.__setitem__(5, e[0])), (3, 2, 4), "session 2 layer 1 pos 3", "7 distinct"),
        (_row(lambda e, g: e.__setitem__(0, 256)), (3, 2, 4), "session 2 layer 1 pos 3", "outside 0..255"),
        (_row(lambda e, g: g.__setitem__(0, g[0] + 2e-3)), (3, 2, 4), "session 2 layer 1 pos 3", "sum to 1.002"),
    ],
)
def test_build_fails_naming_session_layer_and_pos(tmp_path, edit, lengths, where, what):
    traces = _traced(tmp_path, lengths=lengths, edit=edit)
    with pytest.raises(build.BuildError, match=rf"{where}.*{what}"):
        build.build(traces, tmp_path / "out", tmp_path / "cal")
    assert not (tmp_path / "out" / "usage-profile.shipped").exists()


def test_build_refuses_the_default_out_for_a_fast_profile(tmp_path, monkeypatch):
    traces = _traced(tmp_path)
    monkeypatch.setattr(build, "CHECKOUT", tmp_path / "checkout")
    with pytest.raises(ValueError, match="40 layers"):
        build.build(traces, None, tmp_path / "cal")
    assert not (tmp_path / "checkout").exists()


# the CLI and all


@pytest.fixture
def cli_set(tmp_path, fake, data_dir, monkeypatch):
    """A synthetic set, the fake teacher as the module default, and a passing `check`."""
    write_set(tmp_path / "cal", [400, 300, 500, 200])
    monkeypatch.setattr(golden, "TEACHER", FAKE)
    checks = []

    def check(dir, teacher):
        checks.append(dir)
        return calibration.verify.Findings([], 0, 0)

    monkeypatch.setattr(calibration, "check", check)
    return checks


def _all(tmp_path, *extra):
    return cli.main(
        ["profile", "all", "--calibration", str(tmp_path / "cal"), "--layers", "4", "--batch-tokens", "700"]
        + ["--traces", str(tmp_path / "t"), "--out", str(tmp_path / "out")]
        + list(extra)
    )


def test_all_runs_check_trace_and_build_and_a_rerun_resumes(tmp_path, fake, cli_set):
    assert _all(tmp_path) == 0
    assert cli_set == [tmp_path / "cal"], "fetch is skipped: calibration.json exists"
    assert [c["batch"] for c in fake.calls()] == [0, 1]
    usage_profile.check(tmp_path / "out/usage-profile.shipped", layers=4, experts=256)
    cal = json.loads((tmp_path / "out/calibration.json").read_text())
    assert cal["profile"]["tokens"] == 1400
    assert _all(tmp_path) == 0
    assert [c["batch"] for c in fake.calls()] == [0, 1]


def test_all_stops_when_check_fails(tmp_path, fake, cli_set, monkeypatch):
    monkeypatch.setattr(calibration, "check", lambda dir, teacher: calibration.verify.Findings(["bad"], 1, 0))
    assert _all(tmp_path) == 1
    assert fake.calls() == [] and not (tmp_path / "t").exists()


def test_cli_trace_refuses_changed_options_with_exit_1(tmp_path, fake, cli_set, capsys):
    args = [
        "profile",
        "trace",
        "--calibration",
        str(tmp_path / "cal"),
        "--layers",
        "4",
        "--traces",
        str(tmp_path / "t"),
    ]
    assert cli.main(args) == 0
    assert cli.main([*args, "--batch-tokens", "100"]) == 1
    assert "batch_tokens" in capsys.readouterr().err


def test_cli_build(tmp_path, fake, cli_set):
    base = ["--calibration", str(tmp_path / "cal")]
    assert cli.main(["profile", "trace", *base, "--layers", "4", "--traces", str(tmp_path / "t")]) == 0
    assert cli.main(["profile", "build", *base, "--traces", str(tmp_path / "t"), "--out", str(tmp_path / "o")]) == 0
    assert "profile" in json.loads((tmp_path / "o/calibration.json").read_text())


# runs on the model (long; § Verification of the plan)

TTIOM_REF = Path(sys.executable).with_name("ttiom-ref")
DEVICE_RUN = golden.CHECKOUT / "scripts" / "device-run"
REAL = pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_LOCK_DIR", "TTIOM_QWEN4_CHECKPOINT_DIR")


def _no_outer_lock():
    if tracing.locks_held() & {"ram", "gpu"}:
        pytest.skip("trace takes the ram and gpu locks per batch: run this without an outer lock")


def _records(path):
    """Decoded step records: session, phase, pos, layer, picks and gate weights."""
    return [
        (h["session"], h["phase"], h["pos"], h["layer"], e.tolist(), w.tolist())
        for kind, h, e, w, *_ in traces_mod.read_trace(path)
        if kind == "step"
    ]


def _run_logged(argv, log, **kw):
    with open(log, "w") as f:
        return subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=f, **kw)


def _teacher_pids(batch_file):
    """The pids of the ttiom-qwen4-teacher Python processes (not flock, timeout, bash or uv) running batch_file."""
    pids = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = cmdline.read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if Path(argv[0]).name.startswith("python") and str(batch_file) in argv and "trace" in argv:
            pids.append(int(cmdline.parent.name))
    return pids


def _stat(traces, names):
    return {n: (os.stat(traces / n).st_ino, os.stat(traces / n).st_mtime_ns, (traces / n).read_bytes()) for n in names}


LOCK_WAIT_BUDGET_S = 3600
STOP_S = 120  # for a job to end after SIGTERM: device-run and profile trace stop their sessions within ~30 s


def _lock_waits(logs, now):
    """(seconds waited, lock names, lines showing it) from the device-run and profile trace lines in logs/*.log,
    as they are at now (time.time()), before the job is stopped."""
    waits = []
    for log in sorted(logs.glob("*.log"), key=lambda p: p.stat().st_mtime):
        lines = [line.strip() for line in log.read_text(errors="replace").splitlines() if line.strip()]
        waiting, retries = None, {}
        for line in lines:
            if m := re.search(r"device-run: waiting for (\w+)\.lock", line):
                waiting = (m[1], line)
                continue
            if m := re.search(r"device-run: (?:(\w+)\.lock busy for|acquired (\w+)\.lock after) (\d+) s", line):
                waiting, s, lock = None, float(m[3]), f"{m[1] or m[2]}.lock"
            elif m := re.search(r"batch (\S+): \d+ tokens, lock wait ([\d.]+) s", line):
                for i in retries.pop(m[1], []):
                    waits[i] = None
                s, lock = float(m[2]), "ram.lock or gpu.lock"
                if s < 10:
                    continue
            elif m := re.search(r"batch (\S+): a lock stayed busy \(exit 75\)", line):
                retries.setdefault(m[1], []).append(len(waits))
                s, lock = golden.LOCK_WAIT_S, "ram.lock or gpu.lock"
            else:
                continue
            if s > 0:
                waits.append((s, lock, f"{log.name}: {line}"))
        s = now - log.stat().st_mtime
        if waiting:
            waits.append((s, f"{waiting[0]}.lock", f"{log.name}: {waiting[1]}, still waiting after {s:.0f} s"))
        elif lines and (m := re.search(r"profile trace: batch (\S+): (?:started|a lock stayed busy)", lines[-1])):
            lock = "ram.lock or gpu.lock"
            waits.append((s, lock, f"{log.name}: batch {m[1]}: waiting for {lock}, {s:.0f} s so far"))
    waits = [w for w in waits if w]
    return sum(s for s, _, _ in waits), sorted({lock for _, lock, _ in waits}), [line for _, _, line in waits]


class _Deadline:
    """A test's wall-clock deadline: its quiet time plus budget_s of lock waits. Past it, the job waited for is
    stopped (SIGTERM, then SIGKILL after STOP_S)."""

    def __init__(self, quiet_s, logs, budget_s=LOCK_WAIT_BUDGET_S):
        self.quiet_s, self.budget_s, self.logs = quiet_s, budget_s, logs
        self.start = time.monotonic()
        self.end = self.start + quiet_s + budget_s

    def wait(self, proc, what):
        try:
            return proc.wait(max(0.0, self.end - time.monotonic()))
        except subprocess.TimeoutExpired:
            self._expire(proc, what)

    def poll_until(self, cond, proc, what):
        while not cond():
            assert proc.poll() is None, f"{what}: exited {proc.returncode}\n{self._tail()}"
            if time.monotonic() > self.end:
                self._expire(proc, what)
            time.sleep(0.05)

    def _tail(self):
        logs = sorted(self.logs.glob("*.log"), key=lambda p: p.stat().st_mtime)
        return f"{logs[-1].name}:\n{logs[-1].read_text(errors='replace')[-2000:]}" if logs else "(no log)"

    def _expire(self, proc, what):
        elapsed = time.monotonic() - self.start
        total, locks, shown = _lock_waits(self.logs, time.time())
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(STOP_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        head = (
            f"{what} not done after {elapsed:.0f} s (deadline {self.quiet_s + self.budget_s} s = {self.quiet_s} s"
            f" + {self.budget_s} s of lock waits)"
        )
        if shown and total >= elapsed - self.quiet_s:
            pytest.skip(
                f"profile pytest timed out: {head}; it waited {total:.0f} s for {', '.join(locks)}, which other jobs"
                f" held: {' | '.join(shown[-3:])}"
            )
        waits = "no wait for another job's lock"
        if shown:
            waits = f"only {total:.0f} s of waits for other jobs' locks ({' | '.join(shown[-3:])})"
        pytest.fail(f"{head}, and its logs show {waits}: the run itself is slow\n{self._tail()}")


def _running(marker):
    pids = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if marker in cmdline.read_bytes().decode(errors="replace").split("\0"):
                pids.append(int(cmdline.parent.name))
        except OSError:
            continue
    return pids


def _run_ram(argv, log, deadline, what):
    while True:
        with open(log, "a") as f:
            proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=f)
        if (code := deadline.wait(proc, what)) != 75:
            return code


def test_a_profile_deadline_stops_its_job_and_skips_naming_the_lock_wait(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_LOCK_DIR", str(tmp_path))
    monkeypatch.delenv("TTIOM_LOCKS_HELD", raising=False)
    marker = str(tmp_path / "job")
    with open(tmp_path / "ram.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(pytest.skip.Exception) as skipped:
            _run_ram(
                [str(DEVICE_RUN), "--ram", "--wait", "600", "--", "true", marker],
                tmp_path / "job.log",
                _Deadline(1, tmp_path, budget_s=0.5),
                "the job",
            )
    note = str(skipped.value)
    assert note.startswith("profile pytest timed out: the job not done after ")
    assert "(deadline 1.5 s = 1 s + 0.5 s of lock waits)" in note
    assert re.search(
        r"it waited \d+ s for ram\.lock, which other jobs held: job\.log: device-run: waiting for ram", note
    )
    assert not _running(marker)


def test_a_profile_deadline_fails_when_its_lock_waits_do_not_make_up_the_overrun(tmp_path):
    (tmp_path / "job.log").write_text(
        "device-run: acquired ram.lock after 1 s\n"
        "ttiom-ref profile trace: batch 0000: 10 tokens, lock wait 0.6 s (elapsed - the sidecar's wall_s), wall 1.0 s\n"
    )
    proc = subprocess.Popen(["sleep", "30"])
    with pytest.raises(pytest.fail.Exception, match=r"show only 1 s of waits for other jobs' locks \(job\.log: dev"):
        _Deadline(0, tmp_path, budget_s=1.5).wait(proc, "the job")
    assert proc.poll() == -signal.SIGTERM


def test_the_skip_note_counts_a_retried_wait_once_and_a_running_one_up_to_now(tmp_path):
    t = "ttiom-ref profile trace:"
    (tmp_path / "a1.log").write_text(
        f"{t} batch 0000: started, 1980 tokens\n"
        f"{t} batch 0000: a lock stayed busy (exit 75); retrying\n"
        f"{t} batch 0000: 1980 tokens, lock wait 900.0 s (elapsed - the sidecar's wall_s), wall 8.8 s\n"
        f"{t} batch 0001: started, 1820 tokens\n"
        f"{t} batch 0001: a lock stayed busy (exit 75); retrying\n"
    )
    (tmp_path / "a2.log").write_text(f"{t} batch 0000: started, 1980 tokens\nwarning: `VIRTUAL_ENV=...`\n")
    for name in ("a1.log", "a2.log"):
        os.utime(tmp_path / name, (1000.0, 1000.0))
    total, locks, shown = _lock_waits(tmp_path, now=1100.0)
    assert total == 900 + 600 + 100
    assert locks == ["ram.lock or gpu.lock"]
    assert shown == [
        f"a1.log: {t} batch 0000: 1980 tokens, lock wait 900.0 s (elapsed - the sidecar's wall_s), wall 8.8 s",
        f"a1.log: {t} batch 0001: a lock stayed busy (exit 75); retrying",
        "a1.log: batch 0001: waiting for ram.lock or gpu.lock, 100 s so far",
    ]


def test_a_profile_deadline_reads_a_running_wait_before_the_stop_writes_to_the_log(tmp_path):
    job = (
        "echo 'ttiom-ref profile trace: batch 0000: started, 10 tokens' >&2; sleep 30 &"
        " trap 'echo ttiom-ref profile: stopped by signal 15 >&2; kill $!; exit 143' TERM; wait"
    )
    proc = _run_logged(["bash", "-c", job], tmp_path / "a1.log")
    with pytest.raises(pytest.skip.Exception, match=r"a1\.log: batch 0000: waiting for ram\.lock or gpu\.lock, "):
        _Deadline(0.3, tmp_path, budget_s=0.3).wait(proc, "run a1")
    assert proc.poll() == 143


RESUME_QUIET_S = 900


@pytest.mark.model
@REAL
def test_resume_on_the_gpu(tmp_path):
    _no_outer_lock()
    fast = [str(TTIOM_REF), "profile", "trace", "--layers", "4", "--limit-tokens", "3800", "--batch-tokens", "2000"]
    a, b = tmp_path / "a", tmp_path / "b"
    d = _Deadline(RESUME_QUIET_S, tmp_path)
    proc = _run_logged([*fast, "--traces", str(a)], tmp_path / "a1.log")
    batch_1 = a / "batches" / "0001.json"
    d.poll_until(lambda: _teacher_pids(batch_1), proc, "run a1, before batch 1")
    assert not (a / "0001.json").exists()
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(STOP_S) == 128 + signal.SIGTERM
    assert not _teacher_pids(batch_1)
    batches = len(list((a / "batches").glob("*.json")))
    assert batches == 2 and not (a / "0001.trace").exists()
    done = sorted(p.name for p in a.glob("0000.*"))
    assert done == ["0000.json", "0000.trace"]
    before = _stat(a, done)

    assert d.wait(_run_logged([*fast, "--traces", str(a)], tmp_path / "a2.log"), "run a2") == 0
    resumed = (tmp_path / "a2.log").read_text()
    assert "batch 0000: started" not in resumed and "batch 0001: started" in resumed
    assert _stat(a, done) == before

    assert d.wait(_run_logged([*fast, "--traces", str(b)], tmp_path / "b.log"), "run b") == 0
    first = (tmp_path / "b.log").read_text()
    assert re.search(r"batch 0000: \d+ tokens, lock wait [\d.]+ s", first)
    assert re.search(rf"[\d.]+ tok/s; {batches - 1} batches left, projected [\d.]+ s", first)
    names = sorted(p.name for p in b.glob("*.trace"))
    assert names == sorted(p.name for p in a.glob("*.trace")) and len(names) == batches
    for name in names:
        assert _records(a / name) == _records(b / name), name
    for traces in (a, b):
        build.build(traces, tmp_path / f"out-{traces.name}")
    counts = [
        usage_profile.check(tmp_path / f"out-{x}/usage-profile.shipped", layers=4, experts=256).counts for x in "ab"
    ]
    assert (counts[0] == counts[1]).all()


def test_the_profile_entries_timeouts_follow_from_their_deadlines():
    """TIMEOUT = (deadline + the stops after it) / 0.8, rounded up to 100 s: a run that skips at its deadline still
    ends within 80 % of its TIMEOUT."""
    cmake = (golden.CHECKOUT / "test" / "CMakeLists.txt").read_text()

    def timeout(name):
        return int(re.search(rf"NAME {name} .*?TIMEOUT (\d+)", cmake, re.S)[1])

    def rounded(s):
        return math.ceil(s / 0.8 / 100) * 100

    assert timeout("pytest_model_profile_resume") == rounded(RESUME_QUIET_S + LOCK_WAIT_BUDGET_S + 2 * STOP_S)
