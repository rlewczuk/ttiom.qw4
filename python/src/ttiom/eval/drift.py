# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval drift: a long agent transcript replayed as a multi-turn session through the Prompt Cache, with greedy
decodes and their score rows at K depths, compared bitwise and by KL with another drift report (docs/PERF.md
§ Long-horizon checks)."""

import argparse
import dataclasses
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ttiom import paths
from ttiom.eval import spec
from ttiom.eval.quality import _positive
from ttiom.eval.report import write_report, write_text
from ttiom.eval.runs import RunError, Session, fake_ids
from ttiom.eval.scoring import row
from ttiom.quality import ids as ids_file
from ttiom.quality.metrics import per_position
from ttiom.quality.rows import Row, write_rows

NAME = "default"
START, DEPTHS, TOKENS = 8192, 8, 512
TAIL = 2048  # M's default: context_length - TAIL


def add_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--teacher-set", metavar="NAME", default="long", help="the Model's Teacher set of one segment (default long)"
    )
    source.add_argument("--ids", metavar="FILE", type=Path, help="an ids file of one segment instead")
    parser.add_argument(
        "--first", metavar="M", type=_positive, help=f"the transcript's first M ids (default context_length - {TAIL})"
    )
    parser.add_argument("--start", metavar="S", type=_positive, default=START, help=f"the first target depth ({START})")
    parser.add_argument("--depths", metavar="K", type=_positive, default=DEPTHS, help=f"depths ({DEPTHS})")
    parser.add_argument("--tokens", metavar="T", type=_positive, default=TOKENS, help=f"tokens per depth ({TOKENS})")
    parser.add_argument(
        "--baseline", metavar="DIR", type=Path, help="another drift report to compare with (same transcript and depths)"
    )
    parser.add_argument(
        "--depth-only",
        action="store_true",
        help="skip intermediate turn replay and execute only the requested drift depths",
    )


# --- the transcript and its depths (pure)


def boundaries(ids: Sequence[int], generation_prompt: Sequence[int]) -> list[int]:
    """The turn boundaries: the position right after each occurrence of generation_prompt (the prompt length of an
    assistant turn), in order."""
    g, n = list(generation_prompt), len(generation_prompt)
    return [i + n for i in range(len(ids) - n + 1) if ids[i] == g[0] and list(ids[i : i + n]) == g]


def snap_depths(bounds: Sequence[int], targets: Sequence[int]) -> list[int]:
    """Snap each target in `targets` to the last boundary <= target (>= 2).
    Raises RunError when any target has no boundary or two targets coincide."""
    picks: list[int] = []
    for t in targets:
        below = [b for b in bounds if b <= t]
        if not below or below[-1] < 2:
            raise RunError(f"no turn boundary at or below the target depth {t}")
        picks.append(below[-1])
    if len(set(picks)) != len(picks):
        raise RunError(
            f"the {len(targets)} target depths {list(targets)} give the turn boundaries {picks}: "
            f"not {len(targets)} distinct"
        )
    return picks


def depths(bounds: Sequence[int], start: int, end: int, k: int) -> tuple[list[int], list[int]]:
    """(targets, depths): targets t_j = start + j (end - start) / (k - 1), j = 0 … k - 1 (start alone for k = 1), and
    each depth the last boundary <= its target. RunError when one has no boundary or two coincide."""
    targets = [start] if k == 1 else [start + j * (end - start) // (k - 1) for j in range(k)]
    return targets, snap_depths(bounds, targets)


def forced_metrics(base: dict[int, Row], rows: dict[int, Row]) -> dict:
    """KL(base || rows) over base's top 64 and top-1 agreement at their shared positions (metrics.per_position, base
    as the Teacher side): {"positions", "kl" (per position), "agree" (per position)}."""
    r = per_position("drift", base, rows)
    return {"positions": len(r["pos"]), "kl": r["kl"], "agree": r["agree"]}


def first_difference(a: Sequence[int], b: Sequence[int]) -> int | None:
    """The first index where a and b differ (the shorter's length when one is a prefix), None when equal."""
    if list(a) == list(b):
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def _bare(event: dict) -> dict:
    """A score event without its request id: what "rows bitwise equal" compares (plan Decision 8)."""
    return {k: v for k, v in event.items() if k != "id"}


def _rows(events: list[dict]) -> dict[int, Row]:
    return {e["pos"]: row(e) for e in events}


# --- the run


def _transcript(args: argparse.Namespace, session: Session) -> list[int]:
    """The one segment of --ids, else of the Model's --teacher-set (<rows dir>/<NAME>.ids.json)."""
    if args.ids is not None:
        path = args.ids
    else:
        model = session.model
        if args.teacher_set not in model.teacher_rows:
            raise RunError(
                f"--teacher-set {args.teacher_set}: {model.served_name} has the Teacher sets "
                + ", ".join(model.teacher_rows)
            )
        path = paths.data_dir() / model.teacher_rows[args.teacher_set] / f"{args.teacher_set}.ids.json"
    segments = ids_file.read_ids(path)
    if len(segments) != 1:
        raise RunError(f"{path}: {len(segments)} segments, drift replays one")
    return next(iter(segments.values()))


def _read_baseline(path: Path) -> tuple[dict, dict[str, list[dict]]]:
    """A drift report's results and its score events by request id."""
    summary_path, events_path = path / "summary.json", path / NAME / "events.jsonl"
    if not summary_path.is_file() or not events_path.is_file():
        raise RunError(f"--baseline {path}: no drift report (summary.json, {NAME}/events.jsonl)")
    summary = json.loads(summary_path.read_text())
    if summary.get("kind") != "drift":
        raise RunError(f"--baseline {path}: a {summary.get('kind')} report, not drift")
    events: dict[str, list[dict]] = {}
    with open(events_path) as f:
        for line in f:
            e = json.loads(line)
            events.setdefault(e["id"], []).append(e)
    return summary, events


def _check_same(base: dict, plan: dict, path: Path) -> None:
    for key in ("sha256", "M", "S", "K", "T", "boundaries", "depths"):
        if base["drift"][key] != plan[key]:
            raise RunError(f"--baseline {path}: another {key} ({base['drift'][key]!r:.80}, here {plan[key]!r:.80})")


@dataclasses.dataclass
class ReplayResult:
    requests: list[dict[str, Any]]
    depth_results: list[dict[str, Any]]
    events_out: list[dict[str, Any]]
    own_rows: dict[str, list[Row]]
    forced_rows: dict[str, list[Row]]
    walls: dict[str, float]


def replay_depths(
    engine: Any,
    send: Sequence[int],
    picks: Sequence[int],
    targets: Sequence[int],
    *,
    tokens: int,
    deadline_left: Callable[[], float | None],
    base_depths: Sequence[dict[str, Any]] | None = None,
    base_events: dict[str, list[dict[str, Any]]] | None = None,
    depth_only: bool = False,
    bounds: Sequence[int] | None = None,
    finals: list[dict[str, Any]] | None = None,
) -> ReplayResult:
    """Replay drift depths in ascending order, either skipping intermediate turns (`depth_only=True`) or
    replaying every turn in `bounds` (`depth_only=False`)."""
    send_list = list(send)
    picks_list = list(picks)
    targets_list = list(targets)
    if len(picks_list) != len(targets_list):
        raise ValueError(f"picks ({len(picks_list)}) and targets ({len(targets_list)}) must have the same length")
    if not depth_only and bounds is None:
        raise ValueError("bounds is required when depth_only=False")

    requests: list[dict[str, Any]] = []
    depth_results: list[dict[str, Any]] = []
    events_out: list[dict[str, Any]] = []
    own_rows: dict[str, list[Row]] = {}
    forced_rows: dict[str, list[Row]] = {}
    walls = {"replay_s": 0.0, "decode_s": 0.0, "score_s": 0.0}

    def request(kind: str, rid: str, prompt_len: int, call):
        t0 = time.monotonic()
        result = call()
        wall = time.monotonic() - t0
        final = result.final
        if finals is not None:
            finals.append(final)
        requests.append(
            {
                "id": rid,
                "type": kind,
                "prompt": prompt_len,
                "cached_tokens": final.get("cached_tokens", 0),
                "prefill_ms": final["timings"]["prefill_ms"],
                "wall_s": wall,
            }
        )
        return result, wall

    def generate(rid: str, n: int, max_tokens: int = 1, **extra):
        return request(
            "generate",
            rid,
            n,
            lambda: engine.complete(
                tokens=send_list[:n],
                max_tokens=max_tokens,
                temperature=0,
                cache={"history_end": n},
                id=rid,
                timeout=deadline_left(),
                **extra,
            ),
        )

    def score(rid: str, b: int, tail: list[int]):
        prompt = send_list[:b] + tail
        s, wall = request("score", rid, len(prompt), lambda: engine.score(prompt, rid, deadline_left(), start=b - 1))
        if s.final.get("cached_tokens") != b - 1:
            raise RunError(f"{rid}: restored {s.final.get('cached_tokens')} tokens, not {b - 1}")
        if [e["pos"] for e in s.events] != list(range(b - 1, b - 1 + len(tail))):
            raise RunError(f"{rid}: score positions are not {b - 1}-{b + len(tail) - 2}")
        walls["score_s"] += wall
        return s.events

    def run_depth(k: int, b: int, turn: int) -> None:
        walls["replay_s"] += generate(f"d{k}-pre", b - 1)[1]
        done, wall = generate(f"d{k}-gen", b, tokens, ignore_eos=True)
        walls["decode_s"] += wall
        d = done.tokens
        if len(d) != tokens:
            raise RunError(f"d{k}-gen: {len(d)} tokens, not {tokens} ({done.final.get('finish_reason')})")
        own = score(f"d{k}-score", b, d)
        events_out.extend(own)
        own_rows[f"d{k}"] = [row(e) for e in own]
        timings = done.final["timings"]
        result: dict[str, Any] = {
            "depth": b,
            "target": targets_list[k - 1],
            "turn": turn,
            "tokens": d,
            "finish_reason": done.final.get("finish_reason"),
            "decode_tok_s": timings.get("decode_tok_s"),
            "rows": [b - 1, b - 2 + tokens],
            "spec": spec.pool([done.final]),
        }
        if base_depths is not None:
            d_base = list(base_depths[k - 1]["tokens"])
            b_ev = (base_events or {}).get(f"d{k}-score", [])
            base = [_bare(e) for e in b_ev]
            result["first_difference"] = first_difference(d, d_base)
            result["tokens_equal"] = d == d_base
            result["rows_equal"] = [_bare(e) for e in own] == base
            rows = _rows(own)
            if d != d_base:
                forced = score(f"d{k}-forced", b, d_base)  # engine ids, as decoded
                forced_rows[f"d{k}"] = [row(e) for e in forced]
                rows = _rows(forced)
            result["forced"] = forced_metrics(_rows(b_ev), rows)
        depth_results.append(result)

    if depth_only:
        bounds_idx = {b: idx for idx, b in enumerate(bounds)} if bounds is not None else {}
        for k, b in enumerate(picks_list, start=1):
            run_depth(k, b, bounds_idx.get(b, k - 1))
    else:
        assert bounds is not None
        for turn, b in enumerate(bounds):
            if b not in picks_list:
                walls["replay_s"] += generate(f"r{turn}", b)[1]
                continue
            run_depth(picks_list.index(b) + 1, b, turn)

    return ReplayResult(requests, depth_results, events_out, own_rows, forced_rows, walls)


def run(args: argparse.Namespace) -> int:
    session = Session("drift", args)
    base_summary, base_events = (None, None) if args.baseline is None else _read_baseline(args.baseline)
    depth_only = bool(getattr(args, "depth_only", False))

    with session.engine(NAME) as r:
        engine = r.engine
        model = session.model
        if model.generation_prompt is None:
            raise RunError(f"drift: {model.served_name} has no verified generation prompt (ModelData)")
        if not (engine.ready_event or {}).get("prompt_cache"):
            raise RunError("drift: the engine's Prompt Cache is off (ready has no prompt_cache)")
        ids = _transcript(args, session)
        m = args.first or engine.ready_event["context_length"] - TAIL
        ids = ids[:m]
        m, t = len(ids), args.tokens
        bounds = boundaries(ids, model.generation_prompt)
        targets, picks = depths(bounds, args.start, m - t, args.depths)
        bounds = [b for b in bounds if b <= picks[-1]]
        plan = {
            "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "M": m,
            "S": args.start,
            "K": args.depths,
            "T": t,
            "boundaries": bounds,
            "depths": picks,
            "targets": targets,
            "depth_only": depth_only,
        }
        base_depths = None
        if base_summary is not None:
            _check_same(base_summary, plan, args.baseline)
            base_depths = base_summary["configs"][0]["results"]["depths"]
        send = fake_ids(ids) if args.fake else ids
        replay = replay_depths(
            engine,
            send,
            picks,
            targets,
            tokens=t,
            deadline_left=r.left,
            base_depths=base_depths,
            base_events=base_events,
            depth_only=depth_only,
            bounds=bounds,
        )
        config = engine.config["config"]

    requests = replay.requests
    depth_results = replay.depth_results
    events_out = replay.events_out
    own_rows = replay.own_rows
    forced_rows = replay.forced_rows
    walls = replay.walls

    out = session.out / NAME
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "rows.tsv", {f"d{k}": own_rows[f"d{k}"] for k in range(1, len(picks) + 1)}, eos=session.model.eos)
    write_text(out / "events.jsonl", "".join(json.dumps(e, sort_keys=True) + "\n" for e in events_out))
    if forced_rows:
        write_rows(out / "forced.tsv", forced_rows, eos=session.model.eos)
    compare = None
    if base_summary is not None:
        compare = _compare(depth_results, requests, base_summary, args.baseline)
        for d in depth_results:  # summary.json keeps the means, not the arrays
            f = d["forced"]
            d["forced"] = {
                "positions": f["positions"],
                "mean_kl": float(np.mean(f["kl"])),
                "agreement": float(np.mean(f["agree"])),
            }
    results = {"depths": depth_results, "requests": requests, "walls": walls}
    headline = {"depths": len(picks), "tokens": t}
    if compare is not None:
        headline.update({"bitwise_equal": compare["bitwise_equal"], "mean_kl": compare["mean_kl"]})
    summary = write_report(
        session,
        [{"name": NAME, "config": config, "results": results}],
        headline,
        _table(depth_results, compare),
        {"drift": plan, "compare": compare},
    )
    for d in summary["configs"][0]["results"]["depths"]:
        line = f"depth {d['depth']:>7}  turn {d['turn']:>4}  {d['finish_reason']}  {d['decode_tok_s']:.2f} tok/s"
        if "forced" in d:
            first = "none" if d["first_difference"] is None else d["first_difference"]
            line += f"  first difference {first}  rows equal {d['rows_equal']}  KL {d['forced']['mean_kl']:.6f}"
        print(line)
    if compare is not None:
        print(
            f"bitwise equal {compare['bitwise_equal']}  mean KL {compare['mean_kl']:.6f}  "
            f"agreement {compare['agreement']:.4f}"
        )
    print(f"wrote {session.out}")
    return 0


def _compare(depth_results: list[dict], requests: list[dict], base: dict, path: Path) -> dict:
    """The run against the baseline: per depth (in depth_results) and overall."""
    kl = np.concatenate([d["forced"]["kl"] for d in depth_results])
    agree = np.concatenate([d["forced"]["agree"] for d in depth_results])
    means = [float(np.mean(d["forced"]["kl"])) for d in depth_results]

    def cached(rs: list[dict]) -> list[int]:
        return [x["cached_tokens"] for x in rs if not x["id"].endswith("-forced")]

    cached_equal = cached(requests) == cached(base["configs"][0]["results"]["requests"])
    tokens_equal = all(d["tokens_equal"] for d in depth_results)
    rows_equal = all(d["rows_equal"] for d in depth_results)
    return {
        "baseline": str(path),
        "bitwise_equal": tokens_equal and rows_equal and cached_equal,
        "tokens_equal": tokens_equal,
        "rows_equal": rows_equal,
        "cached_tokens_equal": cached_equal,
        "positions": int(len(kl)),
        "mean_kl": float(np.mean(kl)),
        "max_depth_mean_kl": max(means),
        "agreement": float(np.mean(agree)),
    }


def _table(depth_results: list[dict], compare: dict | None) -> list[str]:
    head = ["k", "depth", "target", "turn", "finish", "decode tok/s"]
    if compare is not None:
        head += ["first difference", "tokens equal", "rows equal", "mean KL", "agreement"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for k, d in enumerate(depth_results, start=1):
        cells = [k, d["depth"], d["target"], d["turn"], d["finish_reason"], f"{d['decode_tok_s']:.2f}"]
        if compare is not None:
            first = "-" if d["first_difference"] is None else d["first_difference"]
            f = d["forced"]
            cells += [first, d["tokens_equal"], d["rows_equal"], f"{f['mean_kl']:.6f}", f"{f['agreement']:.4f}"]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    if compare is not None:
        lines += [
            "",
            f"- bitwise equal {compare['bitwise_equal']} (tokens {compare['tokens_equal']}, "
            f"rows {compare['rows_equal']}, "
            f"cached_tokens {compare['cached_tokens_equal']}); mean KL(baseline ‖ this) {compare['mean_kl']:.6f} over "
            f"{compare['positions']} positions, largest depth mean {compare['max_depth_mean_kl']:.6f}, top-1 agreement "
            f"{compare['agreement']:.4f}; baseline {compare['baseline']}",
        ]
    return lines
