# SPDX-License-Identifier: Apache-2.0
"""Stage-table extractor for a profiled segment_profile run (docs/PERF.md § Segment profiles).

    uv run --project python python -m ttiom.perf.stage_table <run dir> [--baseline <off dir>]
        [--compare <run dir>] [--json]

Reads ops.csv, segments.json and config.json written by segment_profile + segment_report, and
summarizes step-mode rows by stage group (GR, MoE, GDN, QSA, head, other) and by segment class
and layer kind, with a step footer. Exits 2 when ops.csv is missing or its stage column is empty.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

STAGE_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("GR", ("gr_read_attn", "gr_read_ffn", "gr_write_attn", "gr_write_ffn")),
    ("MoE", ("router", "shared_expert", "moe_hot")),
    ("GDN", ("gdn",)),
    ("QSA", ("qsa",)),
    ("head", ("head",)),
    ("other", ("moe_combine", "engram", "ffn_combine", "final_mix", "embed")),
]

KNOWN_STAGE_TO_GROUP: dict[str, str] = {stage: group for group, stages in STAGE_GROUPS for stage in stages}

SMALL_OP_US = 10.0


class StageTableError(Exception):
    """Missing input or missing --tracy data (exit 2)."""


@dataclass
class Acc:
    ops: int = 0
    device_us: float = 0.0
    gap_us: float = 0.0

    def add(self, device_us: float, gap_us: float) -> None:
        self.ops += 1
        self.device_us += device_us
        self.gap_us += gap_us

    @property
    def device_ms(self) -> float:
        return self.device_us / 1000.0

    @property
    def gap_ms(self) -> float:
        return self.gap_us / 1000.0

    @property
    def total_ms(self) -> float:
        return (self.device_us + self.gap_us) / 1000.0


@dataclass
class StageSummary:
    run_dir: Path
    total: Acc
    by_stage: dict[str, Acc]
    by_group: dict[str, Acc]
    unknown_stages: list[str]
    by_class_kind: dict[str, Acc]
    class_kind_segments: dict[str, set[str]]
    small_ops: Acc
    profiled_step_wall_ms: float | None
    baseline_step_wall_ms: float | None = None
    group_stages: dict[str, list[str]] = field(default_factory=dict)


def _read_step_walls(run_dir: Path) -> float | None:
    seg_path = run_dir / "segments.json"
    if not seg_path.is_file():
        raise StageTableError(f"missing {seg_path}: run segment_profile first")
    data = json.loads(seg_path.read_text())
    walls = [
        float(p["wall_ms"]) for p in data.get("phases", []) if p.get("mode") == "step" and p.get("wall_ms") is not None
    ]
    return statistics.median(walls) if walls else None


def _segment_class_map(run_dir: Path) -> dict[str, tuple[str, str]]:
    seg_path = run_dir / "segments.json"
    if not seg_path.is_file():
        raise StageTableError(f"missing {seg_path}: run segment_profile first")
    data = json.loads(seg_path.read_text())
    out: dict[str, tuple[str, str]] = {}
    for s in data.get("segments", []):
        out[s["name"]] = (s["class"], s["layer_kind"])
    for v in data.get("variants", []):
        base = out.get(v["segment"])
        if base is not None:
            out[v["name"]] = base
    return out


def summarize(run_dir: Path, baseline_dir: Path | None = None) -> StageSummary:
    ops_path = run_dir / "ops.csv"
    if not ops_path.is_file():
        raise StageTableError(f"missing {ops_path}: run python -m ttiom.perf.segment_report {run_dir} first")
    seg_map = _segment_class_map(run_dir)
    profiled_wall = _read_step_walls(run_dir)
    baseline_wall = _read_step_walls(baseline_dir) if baseline_dir is not None else None

    total = Acc()
    by_stage: dict[str, Acc] = defaultdict(Acc)
    by_group: dict[str, Acc] = {g: Acc() for g, _ in STAGE_GROUPS}
    by_class_kind: dict[str, Acc] = defaultdict(Acc)
    class_kind_segments: dict[str, set[str]] = defaultdict(set)
    small_ops = Acc()
    unknown_set: set[str] = set()
    any_stage = False

    with ops_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "stage" not in reader.fieldnames:
            raise StageTableError(f"{ops_path} has no 'stage' column: re-run segment_report on a --tracy run")
        for row in reader:
            if row.get("mode") != "step":
                continue
            stage = (row.get("stage") or "").strip()
            if stage:
                any_stage = True
            device_us = float(row["device_us"]) if (row.get("device_us") or "").strip() else 0.0
            gap_us = float(row["gap_us"]) if (row.get("gap_us") or "").strip() else 0.0

            total.add(device_us, gap_us)
            if device_us < SMALL_OP_US:
                small_ops.add(device_us, gap_us)

            stage_key = stage or "(empty)"
            group = KNOWN_STAGE_TO_GROUP.get(stage)
            if group is None:
                group = "other"
                if stage:
                    unknown_set.add(stage)
                else:
                    unknown_set.add("(empty)")
            by_stage[stage_key].add(device_us, gap_us)
            by_group[group].add(device_us, gap_us)

            seg_name = row.get("segment", "")
            if seg_name in seg_map:
                cls, kind = seg_map[seg_name]
            else:
                cls = seg_name[:1] if seg_name else "?"
                kind = row.get("layer_kind", "")
            ck_key = f"{cls} {kind}".strip()
            by_class_kind[ck_key].add(device_us, gap_us)
            if seg_name:
                class_kind_segments[ck_key].add(seg_name)

    if total.ops == 0:
        raise StageTableError(f"{ops_path} has no step-mode rows (run segment_profile with --mode step, both, or all)")
    if not any_stage:
        raise StageTableError(
            f"{ops_path} has an empty 'stage' column: re-run segment_profile with --tracy and then segment_report"
        )

    unknown_stages = sorted(unknown_set)
    group_stages: dict[str, list[str]] = {}
    for g, stages in STAGE_GROUPS:
        s_list = list(stages)
        if g == "other":
            s_list.extend(unknown_stages)
        group_stages[g] = s_list

    return StageSummary(
        run_dir=run_dir,
        total=total,
        by_stage=dict(by_stage),
        by_group=by_group,
        unknown_stages=unknown_stages,
        by_class_kind=dict(by_class_kind),
        class_kind_segments=dict(class_kind_segments),
        small_ops=small_ops,
        profiled_step_wall_ms=profiled_wall,
        baseline_step_wall_ms=baseline_wall,
        group_stages=group_stages,
    )


def _row_dict(acc: Acc, total_ms: float, cmp_acc: Acc | None) -> dict:
    share = (100.0 * acc.total_ms / total_ms) if total_ms > 0.0 else 0.0
    d: dict = {
        "ops": acc.ops,
        "device_ms": acc.device_ms,
        "gap_ms": acc.gap_ms,
        "total_ms": acc.total_ms,
        "share_pct": share,
    }
    if cmp_acc is not None:
        delta = acc.total_ms - cmp_acc.total_ms
        d["delta_ms"] = delta
        d["delta_pct"] = (100.0 * delta / cmp_acc.total_ms) if cmp_acc.total_ms > 0.0 else None
    return d


def build_payload(summary: StageSummary, compare: StageSummary | None = None) -> dict:
    total_ms = summary.total.total_ms
    groups = []
    for g, _ in STAGE_GROUPS:
        g_acc = summary.by_group[g]
        g_cmp = compare.by_group.get(g, Acc()) if compare is not None else None
        g_entry = {"group": g, **_row_dict(g_acc, total_ms, g_cmp), "stages": []}
        stages_order = list(summary.group_stages[g])
        if compare is not None:
            for s in compare.group_stages.get(g, ()):
                if s not in stages_order:
                    stages_order.append(s)
        for s in stages_order:
            s_acc = summary.by_stage.get(s, Acc())
            s_cmp = compare.by_stage.get(s, Acc()) if compare is not None else None
            if s_acc.ops == 0 and (s_cmp is None or s_cmp.ops == 0):
                continue
            g_entry["stages"].append({"stage": s, **_row_dict(s_acc, total_ms, s_cmp)})
        groups.append(g_entry)

    ck_keys = list(summary.by_class_kind.keys())
    if compare is not None:
        for k in compare.by_class_kind:
            if k not in ck_keys:
                ck_keys.append(k)
    ck_keys.sort(key=lambda k: -summary.by_class_kind.get(k, Acc()).total_ms)
    by_class_kind = []
    for k in ck_keys:
        acc = summary.by_class_kind.get(k, Acc())
        cmp_acc = compare.by_class_kind.get(k, Acc()) if compare is not None else None
        by_class_kind.append(
            {
                "key": k,
                "segments": len(summary.class_kind_segments.get(k, ())),
                **_row_dict(acc, total_ms, cmp_acc),
            }
        )

    footer: dict = {
        "ops_per_step": summary.total.ops,
        "device_ms": summary.total.device_ms,
        "gap_ms": summary.total.gap_ms,
        "total_ms": summary.total.total_ms,
        "profiled_step_wall_ms": summary.profiled_step_wall_ms,
        "baseline_step_wall_ms": summary.baseline_step_wall_ms,
        "ops_under_10us": {
            "count": summary.small_ops.ops,
            "device_ms": summary.small_ops.device_ms,
            "gap_ms": summary.small_ops.gap_ms,
            "total_ms": summary.small_ops.total_ms,
        },
    }
    if compare is not None:
        footer["delta_total_ms"] = summary.total.total_ms - compare.total.total_ms
        footer["delta_total_pct"] = (
            100.0 * (summary.total.total_ms - compare.total.total_ms) / compare.total.total_ms
            if compare.total.total_ms > 0.0
            else None
        )

    return {
        "run_dir": str(summary.run_dir),
        "compare_dir": str(compare.run_dir) if compare is not None else None,
        "groups": groups,
        "by_class_kind": by_class_kind,
        "footer": footer,
        "unknown_stages": summary.unknown_stages,
    }


def _fmt_delta(delta_ms: float, delta_pct: float | None) -> tuple[str, str]:
    d_ms = f"{delta_ms:+.3f}"
    d_pct = f"{delta_pct:+.1f}%" if delta_pct is not None else "n/a"
    return d_ms, d_pct


def render_markdown(payload: dict) -> str:
    has_cmp = payload.get("compare_dir") is not None
    lines: list[str] = []

    if has_cmp:
        lines.append("| Stage / Group | Ops | Device ms | Gap ms | Total ms | Share % | Δ ms | Δ % |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    else:
        lines.append("| Stage / Group | Ops | Device ms | Gap ms | Total ms | Share % |")
        lines.append("|---|---:|---:|---:|---:|---:|")

    for g in payload["groups"]:
        base = (
            f"| **{g['group']}** | {g['ops']:,} | {g['device_ms']:.3f} | {g['gap_ms']:.3f} "
            f"| **{g['total_ms']:.3f}** | {g['share_pct']:.1f}% |"
        )
        if has_cmp:
            d_ms, d_pct = _fmt_delta(g["delta_ms"], g["delta_pct"])
            base += f" {d_ms} | {d_pct} |"
        lines.append(base)
        for s in g["stages"]:
            row = (
                f"| &nbsp;&nbsp;`{s['stage']}` | {s['ops']:,} | {s['device_ms']:.3f} | {s['gap_ms']:.3f} "
                f"| {s['total_ms']:.3f} | {s['share_pct']:.1f}% |"
            )
            if has_cmp:
                d_ms, d_pct = _fmt_delta(s["delta_ms"], s["delta_pct"])
                row += f" {d_ms} | {d_pct} |"
            lines.append(row)

    lines.append("")
    if has_cmp:
        lines.append("| Class / Layer kind | Ops | Device ms | Gap ms | Total ms | Share % | Δ ms | Δ % |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    else:
        lines.append("| Class / Layer kind | Ops | Device ms | Gap ms | Total ms | Share % |")
        lines.append("|---|---:|---:|---:|---:|---:|")

    for ck in payload["by_class_kind"]:
        label = f"{ck['key']} ({ck['segments']})" if ck["segments"] else ck["key"]
        row = (
            f"| {label} | {ck['ops']:,} | {ck['device_ms']:.3f} | {ck['gap_ms']:.3f} "
            f"| {ck['total_ms']:.3f} | {ck['share_pct']:.1f}% |"
        )
        if has_cmp:
            d_ms, d_pct = _fmt_delta(ck["delta_ms"], ck["delta_pct"])
            row += f" {d_ms} | {d_pct} |"
        lines.append(row)

    f = payload["footer"]
    small = f["ops_under_10us"]
    lines.append("")
    parts = [
        f"ops/step: {f['ops_per_step']:,}",
        f"Σ device: {f['device_ms']:.3f} ms",
        f"Σ gap: {f['gap_ms']:.3f} ms",
        f"Σ total: {f['total_ms']:.3f} ms",
    ]
    if f["profiled_step_wall_ms"] is not None:
        parts.append(f"profiled step wall: {f['profiled_step_wall_ms']:.3f} ms")
    if f["baseline_step_wall_ms"] is not None:
        parts.append(f"profiler-off step wall: {f['baseline_step_wall_ms']:.3f} ms")
    parts.append(f"ops < 10 µs: {small['count']:,} ({small['total_ms']:.3f} ms)")
    if has_cmp:
        d_ms, d_pct = _fmt_delta(f["delta_total_ms"], f["delta_total_pct"])
        parts.append(f"Δ total: {d_ms} ms ({d_pct})")
    lines.append("- " + "; ".join(parts))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ttiom.perf.stage_table",
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("dir", type=Path, help="profiled segment_profile run directory (after segment_report)")
    parser.add_argument("--baseline", type=Path, help="profiler-off segment_profile run directory")
    parser.add_argument(
        "--compare", type=Path, help="second profiled run directory to diff against (Δ = run - compare)"
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="emit one JSON object instead of Markdown")
    args = parser.parse_args(argv)

    try:
        summary = summarize(args.dir, baseline_dir=args.baseline)
        compare = summarize(args.compare) if args.compare is not None else None
    except StageTableError as e:
        print(f"stage_table: {e}", file=sys.stderr)
        return 2

    if summary.unknown_stages:
        print(
            f"stage_table: warning: unknown stage names grouped into 'other': {', '.join(summary.unknown_stages)}",
            file=sys.stderr,
        )
    if compare is not None and compare.unknown_stages:
        print(
            f"stage_table: warning: unknown stage names in --compare grouped into 'other': "
            f"{', '.join(compare.unknown_stages)}",
            file=sys.stderr,
        )

    payload = build_payload(summary, compare=compare)
    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(render_markdown(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
