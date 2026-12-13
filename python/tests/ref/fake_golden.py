# SPDX-License-Identifier: Apache-2.0
"""A stand-in for scripts/qwen4-teacher trace in test_profile.py: `trace --batch FILE --out OUT.trace [--layers N]`.

It writes a valid trace (picks and weights derived from the ids) and a sidecar: the trace into OUT.trace.tmp, the
sidecar through OUT.json.tmp and renamed, then the trace renamed. $FAKE_GOLDEN is a JSON control file: "log" (a
JSONL file: argv, pid, session, batch, whether ram.lock and gpu.lock were held; the child's pid), "lock_dir",
"sleep" {batch: s} (after the .tmp is written, with a child `sleep` as long), "exit" {batch: code}, "shape" {"k",
"experts", "model", "writer"} (default Qwen4's: k 8 of 256, weights 1/k, teacher's writer)."""

import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _traces():
    """ttiom.ref.traces by path: it needs numpy only, while importing ttiom.ref may import heavier deps."""
    path = Path(__file__).resolve().parents[2] / "src/ttiom/ref/traces.py"
    spec = importlib.util.spec_from_file_location("fake_golden_traces", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TraceWriter = _traces().TraceWriter


QWEN4 = {"k": 8, "experts": 256, "model": "Qwen4-35B-A3B", "writer": "ttiom.ref teacher"}


def picks(ids, layer: int, k: int = 8, experts: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """[T, k] distinct experts in 0..experts-1 (61 * j apart) and weights summing to 1, from the ids and the layer."""
    ids = np.asarray(ids, np.int64)
    picked = (ids[:, None] * 7 + layer * 13 + np.arange(k) * 61) % experts
    return picked.astype(np.int16), np.full(picked.shape, 1 / k, np.float32)


def _held(lock: Path) -> bool:
    with open(lock, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
        return False


def _log(control: dict, entry: dict) -> None:
    with open(control["log"], "a") as f:
        f.write(json.dumps(entry) + "\n")


def main(argv: list[str]) -> int:
    control = json.loads(Path(os.environ["FAKE_GOLDEN"]).read_text())
    args = dict(zip(argv[1::2], argv[2::2], strict=False))
    entry = {"argv": argv, "pid": os.getpid()}
    batch = json.loads(Path(args["--batch"]).read_text())
    n, out = str(batch["batch"]), Path(args["--out"])
    lock_dir = Path(control["lock_dir"])
    entry |= {"batch": batch["batch"], "locks": [_held(lock_dir / f"{x}.lock") for x in ("ram", "gpu")]}
    _log(control, entry | {"sid": os.getsid(0)})
    start = time.monotonic()
    layers = int(args.get("--layers", 40))
    trace_tmp, side_tmp = out.with_name(out.name + ".tmp"), out.with_suffix(".json.tmp")
    shape = QWEN4 | control.get("shape", {})
    with TraceWriter(trace_tmp, layers, writer=shape["writer"], experts=shape["experts"], model=shape["model"]) as w:
        for d in batch["documents"]:
            e, g = zip(*(picks(d["ids"], layer, shape["k"], shape["experts"]) for layer in range(layers)), strict=True)
            w.document(d["session"], e, g, d["decode"])
    if n in control.get("sleep", {}):
        child = subprocess.Popen(["sleep", str(control["sleep"][n])])
        _log(control, {"batch": batch["batch"], "child": child.pid})
        time.sleep(control["sleep"][n])
        child.wait()
    if n in control.get("exit", {}):
        return int(control["exit"][n])
    tokens = sum(len(d["ids"]) for d in batch["documents"])
    wall = time.monotonic() - start
    sidecar = {"batch": batch["batch"], "layers": layers, "tokens": tokens, "wall_s": wall, "tokens_per_s": 1.0}
    side_tmp.write_text(json.dumps(sidecar) + "\n")
    os.replace(side_tmp, out.with_suffix(".json"))
    os.replace(trace_tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
