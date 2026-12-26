# SPDX-License-Identifier: Apache-2.0
"""Check fused QSA scaling from segment_report directories in AB BA AB order.

A and B use 16384 and 524288 context with identical real 8K history.
Use --original for a separate pre-change campaign. No intermediate rounding.
Pass --gathers A B for ordered comparison of separate diagnostic text dumps.
Timings alone cannot certify equal prefill state, even with identical teacher IDs.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from ttiom.perf.stage_table import summarize

# The fused sweep sequence, repeated ten times in a single U (or legacy U_rest) trace.
# STREAM-MIXERS replaces the 3-op o_proj sequence with a single DenseStream op.
OPS_BASE = (
    ("QsaProj", "qsa_proj"),
    ("QsaPrep", "qsa_prep"),
    ("QsaIndexPrep", "qsa_index_prep"),
    ("QsaScan", "qsa_scan"),
    ("QsaTopk", "qsa_topk"),
    ("QsaAttentionGroups", "qsa_attention_groups"),
    ("QsaOutGate", "qsa_out_gate"),
)
OPS_MERGED_BASE = (
    ("QsaProj", "qsa_proj"),
    ("QsaPrep", "qsa_prep"),
    ("QsaScan", "qsa_scan"),
    ("QsaTopk", "qsa_topk"),
    ("QsaAttentionGroups", "qsa_attention_groups"),
    ("QsaOutGate", "qsa_out_gate"),
)
OPS_BY_COUNT = {
    70: OPS_MERGED_BASE + (("DenseStream", "o_proj"),),
    80: OPS_BASE + (("DenseStream", "o_proj"),),
    100: OPS_BASE
    + (
        ("InterleavedToSharded", "o_proj"),
        ("Matmul", "o_proj"),
        ("ShardedToInterleaved", "o_proj"),
    ),
}
SETTINGS = {
    "model": "qwen4",
    "mode": "step",
    "sessions": 1,
    "slot": 0,
    "verify_rows": 0,
    "engram": "real",
    "position": 8192,
    "position_fill": "prefill",
    "steps": 8,
    "warmup": 3,
    "qsa_fused": True,
    "qsa_score_fp32": False,
    "profiler": True,
    "tracy": True,
}
MATCH = ("model_path", "tt_metal_version", "build_type", "router_fused", "gr_deferred_norm", "gdn_fuse")


def settings(path: Path, label: str) -> tuple:
    cfg = json.loads((path / "config.json").read_text())
    expected = SETTINGS | {"context_length": 16384 if label == "A" else 524288}
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"{path}: expected {key}={value}")
    fill = cfg.get("fill") or {}
    if (fill.get("process"), fill.get("chunks"), fill.get("loads")) != ("child", 4, 1):
        raise ValueError(f"{path}: missing 8K prefill handover")
    phases = json.loads((path / "segments.json").read_text())["phases"]
    if [p["position"] for p in phases if p["mode"] == "step"] != list(range(8195, 8203)):
        raise ValueError(f"{path}: expected steps 8195..8202")
    return (*[cfg[k] for k in MATCH], cfg.get("shared_state"))


def _breakdown_with_count(path: Path) -> tuple[float, int]:
    with (path / "ops.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["mode"] == "step" and r["stage"] == "qsa"]
    rows.sort(key=lambda r: int(r["idx"]))
    ops = OPS_BY_COUNT.get(len(rows))
    if ops is None or len({int(r["idx"]) for r in rows}) != len(rows):
        raise ValueError(f"{path}: expected 70, 80, or 100 distinct QSA ops")
    device = defaultdict(float)
    gaps = 0.0
    for row, (op, bucket) in zip(rows, ops * 10, strict=True):
        if row["segment"] not in ("U", "U_rest") or row["op"] != op + "DeviceOperation":
            raise ValueError(f"{path}: expected {op} in U/U_rest at {row['idx']}")
        us, gap = float(row["device_us"]), float(row["gap_us"])
        if not (math.isfinite(us) and us > 0 and math.isfinite(gap)):
            raise ValueError(f"{path}: invalid timing at {row['idx']}")
        device[bucket] += us / 1000
        gaps += gap / 1000
    total = summarize(path).by_group["QSA"].total_ms
    if not math.isfinite(total) or total <= 0 or abs(sum(device.values()) + gaps - total) > 0.001:
        raise ValueError(f"{path}: QSA split does not reconcile with stage_table")
    print(json.dumps({"path": str(path), "device_ms": device, "gap_ms": gaps, "total_ms": total}))
    return total, len(rows)


def breakdown(path: Path) -> float:
    return _breakdown_with_count(path)[0]


def campaign(paths: list[Path]) -> tuple[float, float]:
    totals = {"A": [], "B": []}
    counts = set()
    for path, label in zip(paths, "ABBAAB", strict=True):
        total, count = _breakdown_with_count(path)
        totals[label].append(total)
        counts.add(count)
    if len(counts) != 1:
        raise ValueError(f"mixed QSA op counts within campaign: {sorted(counts)}")
    return median(totals["A"]), median(totals["B"])


def _gathers(path: Path) -> dict[tuple[int, int], list[int]]:
    """One line per gather: position, layer, tail pair, then every pick lane."""
    rows = {}
    tiles = transitions = aligned = chunks = 0
    for line in path.read_text().splitlines():
        pos, layer, *values = map(int, line.split())
        key = pos, layer
        if key in rows or len(values) != 514:
            raise ValueError(f"{path}: duplicate or incomplete gather {key}")
        rows[key] = values
        # The reader terminates at the first sentinel, but compare all raw lanes.
        groups = values[2:]
        if 0xFFFFFFFF in groups:
            groups = groups[: groups.index(0xFFFFFFFF)]
        if values[1]:
            groups.append(values[0])
        for i in range(0, len(groups), 8):
            chunk = groups[i : i + 8]
            sources = [g // 8 for g in chunk]
            chunks += 1
            tiles += len(set(sources))
            transitions += sum(a != b for a, b in zip(sources, sources[1:], strict=False))
            aligned += chunk == list(range(8 * sources[0], 8 * sources[0] + 8))
    if set(rows) != {(pos, layer) for pos in range(8195, 8203) for layer in range(3, 40, 4)}:
        raise ValueError(f"{path}: expected 80 gathers across 8195..8202")
    print(f"{path}: {chunks} chunks, {tiles} source tiles, {transitions} transitions, {aligned} identity chunks")
    return rows


def compare_gathers(a: Path, b: Path) -> int:
    left, right = _gathers(a), _gathers(b)
    for pos, layer in sorted(left):
        for i, (x, y) in enumerate(zip(left[pos, layer], right[pos, layer], strict=True)):
            if x != y:
                name = f"tail {i}" if i < 2 else f"lane {i - 2}"
                raise ValueError(f"position {pos} layer {layer} {name}: {x} != {y}")
    return len(left)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final", type=Path, nargs=6)
    parser.add_argument("--original", type=Path, nargs=6)
    parser.add_argument("--gathers", type=Path, nargs=2, metavar=("A", "B"))
    args = parser.parse_args(argv)
    if args.gathers:
        print(f"{compare_gathers(*args.gathers)} identical ordered gathers")
    paths = (args.original or []) + args.final
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("use distinct run directories")
    if len({settings(p, label) for p, label in zip(paths, "ABBAAB" * (len(paths) // 6), strict=True)}) != 1:
        raise ValueError("mismatched model, build, handover, or runtime settings")
    original = campaign(args.original) if args.original else None
    a, b = campaign(args.final)
    ref, old_b = original or (a, b)
    print(
        json.dumps(
            {
                "original_ms": [ref, old_b],
                "final_ms": [a, b],
                "vs_original_a_pct": (b / ref - 1) * 100,
                "vs_final_a_pct": (b / a - 1) * 100,
            }
        )
    )
    return int(b > 1.03 * min(ref, a))


if __name__ == "__main__":
    raise SystemExit(main())
