# SPDX-License-Identifier: Apache-2.0
"""Cross-check the Teacher's MTP Drafts against llama.cpp draft-mtp (docs/REFDATA.md § Qwen golden data)."""

import json
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from ttiom_qwen4_teacher.teacher import TOOL, versions

from ttiom import refdata  # isort: skip  (python/src: the package puts it on sys.path)

REPORTS = "reports/mtp-xcheck"
CONFIDENT_MARGIN = 1.0  # Teacher float64 top-1 - top-2 logit margin in nats
BOUNDS: dict[int, float] = {1: 0.95, 2: 0.90, 3: 0.90}
# User decision Q1 Option A (014-QW4-MTP/TEACHER-MTP/MTP-XCHECK): mtp-l1 uses >= 80% on Drafts 2-3,
# grounded in its 87.5%/80.0% Teacher long-context ceiling.
SET_BOUNDS: dict[str, dict[int, float]] = {
    "mtp-l1": {1: 0.95, 2: 0.80, 3: 0.80},
}
N_DRAFTS = 3


def bounds_for(set_name: str) -> dict[int, float]:
    return dict(SET_BOUNDS.get(set_name, BOUNDS))


def _bucket(positions: int, agreed: int) -> dict:
    return {"positions": positions, "agreed": agreed, "rate": agreed / positions if positions else None}


def compare(
    teacher_drafts: Mapping,
    llama_output: Mapping,
    *,
    confident_margin: float = CONFIDENT_MARGIN,
    bounds: Mapping[int, float] = BOUNDS,
) -> dict:
    """Compare Teacher `drafts.json` against llama.cpp harness output.

    Steps 2+ are evaluated only on anchors where all earlier drafts agreed.
    A step passes iff it has at least one confident anchor (Teacher margin > `confident_margin`)
    and its confident agreement rate is >= `bounds[step]`.
    """
    anchors = list(teacher_drafts["anchors"])
    t_drafts = list(teacher_drafts["drafts"])
    t_margins = list(teacher_drafts["margins"])
    if not (len(anchors) == len(t_drafts) == len(t_margins)):
        raise ValueError("teacher drafts.json: anchors, drafts, and margins lengths differ")
    if not anchors:
        raise ValueError("teacher drafts.json: empty anchors")
    n_steps = len(t_drafts[0])
    if any(len(d) != n_steps for d in t_drafts) or any(len(m) != n_steps for m in t_margins):
        raise ValueError(f"teacher drafts.json: inconsistent draft/margin length (expected {n_steps})")

    llama_by_anchor: dict[int, list[int]] = {}
    for entry in llama_output["anchors"]:
        a = int(entry["anchor"])
        if a in llama_by_anchor:
            raise ValueError(f"llama output: duplicate anchor {a}")
        d = [int(x) for x in entry["drafts"]]
        if len(d) != n_steps:
            raise ValueError(f"llama output: anchor {a} has {len(d)} drafts, expected {n_steps}")
        llama_by_anchor[a] = d

    if set(llama_by_anchor) != set(anchors):
        missing = sorted(set(anchors) - set(llama_by_anchor))
        extra = sorted(set(llama_by_anchor) - set(anchors))
        raise ValueError(f"llama output: anchor mismatch (missing {missing[:8]}, extra {extra[:8]})")

    per_anchor = []
    for a, td, tm in zip(anchors, t_drafts, t_margins, strict=True):
        ld = llama_by_anchor[a]
        per_anchor.append(
            {
                "anchor": a,
                "teacher_drafts": [int(x) for x in td],
                "llama_drafts": ld,
                "margins": [float(x) for x in tm],
                "agree": [int(x) == int(y) for x, y in zip(td, ld, strict=True)],
            }
        )

    steps: dict[str, dict] = {}
    for s in range(1, n_steps + 1):
        idx = s - 1
        elig = [row for row in per_anchor if all(row["agree"][:idx])]
        agreed = [row for row in elig if row["agree"][idx]]
        conf = [row for row in elig if row["margins"][idx] > confident_margin]
        conf_agreed = [row for row in conf if row["agree"][idx]]
        disagreements = [
            {
                "anchor": row["anchor"],
                "teacher": row["teacher_drafts"][idx],
                "llama": row["llama_drafts"][idx],
                "margin": row["margins"][idx],
                "confident": row["margins"][idx] > confident_margin,
            }
            for row in elig
            if not row["agree"][idx]
        ]
        bound = float(bounds[s])
        conf_bucket = _bucket(len(conf), len(conf_agreed))
        passed = conf_bucket["positions"] > 0 and conf_bucket["rate"] >= bound
        steps[str(s)] = {
            "all": _bucket(len(elig), len(agreed)),
            "confident": conf_bucket,
            "bound": bound,
            "passed": passed,
            "disagreements": disagreements,
        }

    return {
        "confident_margin": confident_margin,
        "bounds": {str(s): float(bounds[s]) for s in range(1, n_steps + 1)},
        "passed": all(step["passed"] for step in steps.values()),
        "steps": steps,
        "anchors": per_anchor,
    }


def run_harness(
    llama_bin: Path,
    gguf: Path,
    ids_file: Path,
    anchors_file: Path,
    *,
    n_max: int = N_DRAFTS,
    llama_args: Sequence[str] = (),
) -> tuple[dict, list[str], float]:
    """Run the standalone `llamacpp-mtp-drafts` harness and parse its JSON stdout."""
    cmd = [
        str(llama_bin),
        "--model",
        str(gguf),
        "--ids",
        str(ids_file),
        "--anchors",
        str(anchors_file),
        "--n-max",
        str(n_max),
        *llama_args,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.monotonic() - t0
    if proc.returncode != 0:
        err = proc.stderr.strip()[-2000:]
        raise RuntimeError(f"harness exited {proc.returncode}: {err}")
    try:
        out = json.loads(proc.stdout)
    except ValueError as e:
        raise RuntimeError(f"harness stdout is not valid JSON: {e}\n{proc.stdout[:500]}") from e
    if not isinstance(out, dict) or "anchors" not in out or "llama_commit" not in out:
        raise RuntimeError("harness JSON missing required keys ('llama_commit', 'anchors')")
    return out, cmd, wall


def _load_mtp_set(root: Path, name: str) -> tuple[Path, dict, dict]:
    set_dir = root / "model" / name
    mpath, ipath, dpath = set_dir / "manifest.json", set_dir / "ids.json", set_dir / "drafts.json"
    for p in (mpath, ipath, dpath):
        if not p.is_file():
            raise ValueError(f"model/{name}: missing {p}")
    manifest = json.loads(mpath.read_text())
    if "base" not in manifest or manifest.get("hnorm") != "flat":
        raise ValueError(
            f"model/{name}: xcheck requires a flat-hnorm MTP set (got base={manifest.get('base')!r},"
            f" hnorm={manifest.get('hnorm')!r})"
        )
    drafts = json.loads(dpath.read_text())
    return set_dir, manifest, drafts


def run_xcheck(
    root: Path,
    sets: Sequence[str],
    llama_bin: Path,
    gguf: Path,
    *,
    llama_args: Sequence[str] = (),
    force: bool = False,
    commit: str,
    argv: Sequence[str] | None = None,
) -> tuple[list[tuple[str, Path, dict]], bool]:
    """Run llama.cpp MTP cross-check for each set, writing read-only reports via `ttiom.refdata.write_file`.

    Reports are written even on a bound miss so disagreements are preserved for diagnosis.
    Returns `(written_results, all_passed)`.
    """
    root = Path(root)
    llama_bin = Path(llama_bin)
    gguf = Path(gguf)
    if not llama_bin.is_file():
        raise ValueError(f"--llama-bin {llama_bin}: not found")
    if not gguf.is_file():
        raise ValueError(f"--gguf {gguf}: not found")

    loaded = {name: _load_mtp_set(root, name) for name in sets}

    todo: list[str] = []
    for name in sets:
        rel = f"{REPORTS}/{name}.json"
        if (root / rel).exists() and not force:
            print(f"{rel}: exists, skipped (--force replaces it)", flush=True)
        else:
            todo.append(name)

    if not todo:
        return [], True

    gguf_sha256 = refdata.sha256(gguf)
    results: list[tuple[str, Path, dict]] = []
    all_passed = True

    for name in todo:
        set_dir, manifest, teacher_drafts = loaded[name]
        harness_out, cmd, wall = run_harness(
            llama_bin,
            gguf,
            set_dir / "ids.json",
            set_dir / "drafts.json",
            n_max=N_DRAFTS,
            llama_args=llama_args,
        )
        comp = compare(teacher_drafts, harness_out, bounds=bounds_for(name))
        report = {
            "format": 1,
            "set": f"model/{name}",
            "hnorm": manifest["hnorm"],
            "set_manifest_sha256": refdata.sha256(set_dir / "manifest.json"),
            "drafts_sha256": refdata.sha256(set_dir / "drafts.json"),
            "llama_commit": harness_out["llama_commit"],
            "gguf": {"name": gguf.name, "path": str(gguf), "sha256": gguf_sha256},
            "harness": {"bin": str(llama_bin), "args": list(llama_args), "cmd": cmd},
            "wall_seconds": round(wall, 1),
            "tool": TOOL,
            "versions": versions(commit=commit),
            "argv": list(sys.argv if argv is None else argv),
            **comp,
        }
        rel = f"{REPORTS}/{name}.json"
        refdata.write_file(rel, (json.dumps(report, indent=1) + "\n").encode(), root=root, force=force)
        results.append((name, root / rel, report))
        if not report["passed"]:
            all_passed = False

    return results, all_passed
