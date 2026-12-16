# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval spec-identity: token-for-token identity check of --spec K against --spec 0 with top-2 margins on
divergences (docs/PERF.md § Speculation identity check)."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from ttiom import paths, tokenizer
from ttiom.eval import drift, spec
from ttiom.eval.errors import UsageError
from ttiom.eval.quality import _positive
from ttiom.eval.report import write_report, write_text
from ttiom.eval.runs import RunError, Session, fake_ids
from ttiom.quality import ids as ids_file

DEFAULT_CONTEXTS = (8192, 32768, 131072)
DEFAULT_MAX_LINES = 6
DEFAULT_TOKENS = 512
DEFAULT_MODES = ("greedy", "seeded")
DEFAULT_SEEDS = (1, 2)
DEFAULT_TIE = 1e-3

SEEDED_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 1.5}


def _int_list(text: str, minimum: int = 1) -> tuple[int, ...]:
    try:
        values = tuple(int(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a comma list of integers") from None
    if any(v < minimum for v in values):
        raise argparse.ArgumentTypeError(f"every value in {text!r} must be >= {minimum}")
    return values


def _contexts_arg(text: str) -> tuple[int, ...]:
    return _int_list(text, minimum=2)


def _seeds_arg(text: str) -> tuple[int, ...]:
    return _int_list(text, minimum=0)


def _modes_arg(text: str) -> tuple[str, ...]:
    modes = tuple(text.split(","))
    for m in modes:
        if m not in DEFAULT_MODES:
            raise argparse.ArgumentTypeError(f"{m!r} is not one of {', '.join(DEFAULT_MODES)}")
    if len(set(modes)) != len(modes):
        raise argparse.ArgumentTypeError(f"a repeated mode in {text!r}")
    return modes


def _tie_arg(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, not {value}")
    return value


def add_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--teacher-set",
        metavar="NAME",
        default=None,
        help="the Model's Teacher set of one segment (default long when running transcript cuts)",
    )
    source.add_argument("--ids", metavar="FILE", type=Path, help="an ids file of one segment instead")
    parser.add_argument(
        "--contexts",
        metavar="L,...",
        type=_contexts_arg,
        default=None,
        help=f"context lengths for transcript cuts (default {','.join(map(str, DEFAULT_CONTEXTS))})",
    )
    parser.add_argument(
        "--lines",
        metavar="FILE",
        type=Path,
        help="captured generate JSONL or server log (engine_traffic dir=in type=generate)",
    )
    parser.add_argument(
        "--max-lines",
        metavar="N",
        type=_positive,
        default=DEFAULT_MAX_LINES,
        help=f"evenly spaced lines from --lines (default {DEFAULT_MAX_LINES})",
    )
    parser.add_argument(
        "--tokens",
        metavar="T",
        type=_positive,
        default=DEFAULT_TOKENS,
        help=f"max_tokens for cuts and cap for --lines (default {DEFAULT_TOKENS})",
    )
    parser.add_argument(
        "--modes",
        metavar="M,...",
        type=_modes_arg,
        default=DEFAULT_MODES,
        help=f"sampling modes (default {','.join(DEFAULT_MODES)})",
    )
    parser.add_argument(
        "--seeds",
        metavar="S,...",
        type=_seeds_arg,
        default=DEFAULT_SEEDS,
        help=f"seeds for seeded mode (default {','.join(map(str, DEFAULT_SEEDS))})",
    )
    parser.add_argument(
        "--tie",
        metavar="M",
        type=_tie_arg,
        default=DEFAULT_TIE,
        help=f"top-2 logp margin threshold for near-tie classification (default {DEFAULT_TIE})",
    )


# --- pure helpers


def pick_cuts(ids: Sequence[int], generation_prompt: Sequence[int], contexts: Sequence[int], tokens: int) -> list[dict]:
    """For each context L, pick the last turn boundary b <= L - tokens (b >= 2) and slice ids[:b]."""
    bounds = drift.boundaries(ids, generation_prompt)
    cuts = []
    for ctx in contexts:
        limit = ctx - tokens
        below = [b for b in bounds if 2 <= b <= limit]
        if not below:
            raise RunError(f"no turn boundary at or below {limit} for context {ctx}")
        b = below[-1]
        cuts.append(
            {
                "source": {"kind": "cut", "context": ctx, "boundary": b},
                "tokens": list(ids[:b]),
                "max_tokens": tokens,
                "ignore_eos": True,
            }
        )
    return cuts


def read_lines(path: Path, max_lines: int) -> list[tuple[int, dict]]:
    """Read generate lines from a plain JSONL or a server log (engine_traffic dir=in type=generate),
    returning up to max_lines evenly spaced (original_index, line) pairs in file order."""
    found: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                continue
            if obj.get("type") == "engine_traffic":
                if obj.get("dir") != "in":
                    continue
                inner = json.loads(obj["line"])
                if isinstance(inner, dict) and inner.get("type") == "generate":
                    found.append(inner)
            elif obj.get("type") == "generate":
                found.append(obj)
    if not found:
        raise RunError(f"{path}: no generate lines found")
    n = len(found)
    if n <= max_lines:
        return list(enumerate(found))
    if max_lines == 1:
        return [(0, found[0])]
    indices = [j * (n - 1) // (max_lines - 1) for j in range(max_lines)]
    return [(i, found[i]) for i in indices]


def encode_prompt(line: dict, *, fake: bool, tok=None) -> list[int]:
    """Encode a captured generate line's prompt (tokens, parts, or text) to token ids."""
    if "tokens" in line:
        raw = list(line["tokens"])
        return fake_ids(raw) if fake and any(t >= 263 for t in raw) else raw
    if fake:
        raise UsageError("--lines: under --fake only 'tokens' prompts are accepted (found parts/text)")
    tok = tok or tokenizer.tokenizer()
    if "parts" in line:
        out: list[int] = []
        for item in line["parts"]:
            if isinstance(item, str):
                if item:
                    out.extend(tok.tokenize_segment(item, allow_special=False))
            elif isinstance(item, dict) and "special" in item:
                special = item["special"]
                if special not in tok.special_tokens:
                    raise RunError(f"unknown special token {special!r} in parts")
                out.append(tok.special_tokens[special])
            else:
                raise RunError(f"invalid parts item: {item!r}")
        return out
    if "text" in line:
        return tok.tokenize_segment(line["text"], allow_special=True)
    raise RunError("generate line has no prompt (tokens, parts, or text)")


def classify(
    tokens0: Sequence[int],
    finish0: str,
    tokens_k: Sequence[int],
    finish_k: str,
    margin: float | None,
    tie: float,
) -> tuple[str, int | None]:
    """Classify a (spec0, specK) pair into (verdict, first_difference)."""
    if list(tokens0) == list(tokens_k) and finish0 == finish_k:
        return "IDENTICAL", None
    diff = drift.first_difference(tokens0, tokens_k)
    if diff is None:
        return "DIFFERENT", None
    if margin is not None and margin < tie:
        return "DIFFERENT-after-near-tie", diff
    return "DIFFERENT", diff


def overall_verdict(verdicts: Sequence[str]) -> str:
    if "DIFFERENT" in verdicts:
        return "DIFFERENT"
    if "DIFFERENT-after-near-tie" in verdicts:
        return "DIFFERENT-after-near-tie"
    return "IDENTICAL"


# --- run


def _transcript(args: argparse.Namespace, session: Session) -> list[int]:
    if args.ids is not None:
        path = args.ids
    else:
        teacher_set = args.teacher_set or "long"
        model = session.model
        if teacher_set not in model.teacher_rows:
            raise RunError(
                f"--teacher-set {teacher_set}: {model.served_name} has the Teacher sets "
                + ", ".join(model.teacher_rows)
            )
        path = paths.data_dir() / model.teacher_rows[teacher_set] / f"{teacher_set}.ids.json"
    segments = ids_file.read_ids(path)
    if len(segments) != 1:
        raise RunError(f"{path}: {len(segments)} segments, spec-identity reads one")
    return next(iter(segments.values()))


def _mode_schedule(modes: Sequence[str], seeds: Sequence[int]) -> list[tuple[str, int | None, dict]]:
    out: list[tuple[str, int | None, dict]] = []
    for mode in modes:
        if mode == "greedy":
            out.append(("greedy", None, {"temperature": 0}))
        else:
            for s in seeds:
                out.append(("seeded", s, {**SEEDED_SAMPLING, "seed": s}))
    return out


def _prepare_lines(args: argparse.Namespace) -> list[dict]:
    if args.lines is None:
        return []
    picked = read_lines(args.lines, args.max_lines)
    tok = None
    out = []
    for idx, line in picked:
        if "tokens" not in line and not args.fake and tok is None:
            tok = tokenizer.tokenizer()
        prompt_tokens = encode_prompt(line, fake=args.fake, tok=tok)
        max_tokens = min(int(line["max_tokens"]), args.tokens) if "max_tokens" in line else args.tokens
        item: dict = {
            "source": {"kind": "line", "index": idx},
            "tokens": prompt_tokens,
            "max_tokens": max_tokens,
        }
        if "grammar" in line:
            item["grammar"] = line["grammar"]
        if "stop" in line:
            item["stop"] = line["stop"]
        out.append(item)
    return out


def _source_label(src: dict) -> str:
    if src["kind"] == "cut":
        return f"cut L={src['context']} b={src['boundary']}"
    return f"line #{src['index']}"


def _table(requests: list[dict], pooled: dict) -> list[str]:
    lines = [
        "| source | prompt | mode | seed | verdict | first diff | margin | finish (0 / K) | acceptance | mean len |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in requests:
        seed = "-" if r["seed"] is None else str(r["seed"])
        diff = "-" if r["first_difference"] is None else str(r["first_difference"])
        margin = "-" if r["margin"] is None else f"{r['margin']:.6g}"
        fin = f"{r['finish_reasons'][0]} / {r['finish_reasons'][1]}"
        s = r["spec"]
        acc = "n/a" if not s or s.get("acceptance") is None else f"{s['acceptance']:.1%}"
        mal = "n/a" if not s or s.get("mean_accepted_length") is None else f"{s['mean_accepted_length']:.2f}"
        lines.append(
            f"| {_source_label(r['source'])} | {r['prompt_tokens']} | {r['mode']} | {seed} | {r['verdict']} | "
            f"{diff} | {margin} | {fin} | {acc} | {mal} |"
        )
    lines += ["", f"- pooled spec: {spec.format_summary(pooled)}"]
    return lines


def run(args: argparse.Namespace) -> int:
    use_cuts = not (args.lines is not None and args.ids is None and args.teacher_set is None and args.contexts is None)
    # Validate and read --lines before starting any engine so usage errors fail fast.
    line_items = _prepare_lines(args)
    schedule = _mode_schedule(args.modes, args.seeds)
    session = Session("spec-identity", args)
    session.out.mkdir(parents=True, exist_ok=True)

    items: list[dict] = []
    out0: list[tuple[list[int], str, dict]] = []
    out_k: list[tuple[list[int], str, dict]] = []

    def _run_side(
        name: str, keys: list[tuple[str, object]], build_items: bool, request_spec: int | None = None
    ) -> tuple[dict, list[tuple[list[int], str, dict]]]:
        side_results: list[tuple[list[int], str, dict]] = []
        with session.engine(name, keys) as r:
            if build_items:
                if use_cuts:
                    model = session.model
                    if model.generation_prompt is None:
                        raise RunError(f"spec-identity: {model.served_name} has no verified generation prompt")
                    ids = _transcript(args, session)
                    cuts = pick_cuts(ids, model.generation_prompt, args.contexts or DEFAULT_CONTEXTS, args.tokens)
                    if args.fake:
                        for c in cuts:
                            c["tokens"] = fake_ids(c["tokens"])
                    items.extend(cuts)
                items.extend(line_items)
            req_n = 0
            for item in items:
                base = {"tokens": item["tokens"], "max_tokens": item["max_tokens"]}
                if item.get("ignore_eos"):
                    base["ignore_eos"] = True
                if "grammar" in item:
                    base["grammar"] = item["grammar"]
                if "stop" in item:
                    base["stop"] = item["stop"]
                for _mode, _seed, sampling in schedule:
                    req_n += 1
                    comp = r.engine.complete(
                        **base, **sampling, spec=request_spec, id=f"{name}-r{req_n}", timeout=r.left()
                    )
                    side_results.append((comp.tokens, comp.final.get("finish_reason", ""), comp.final))
            config = r.engine.config["config"]
        return config, side_results

    # Launch both sides with spec=args.spec and static placement (unless overridden) so Drafter KV and Hot/Cold
    # expert placement match identically, while spec0 turns speculation off per request (spec=0).
    has_policy = any(o.split("=", 1)[0] == "placement.policy" for o in session.overrides)
    engine_keys: list[tuple[str, object]] = [("spec", args.spec)]
    if not has_policy:
        engine_keys.append(("placement.policy", "static"))
    config0, out0 = _run_side("spec0", engine_keys, build_items=True, request_spec=0)
    config_k, out_k = _run_side("specK", engine_keys, build_items=False)

    # Flatten (item, mode, seed) pairs matching out0 and out_k order.
    pairs = [(item, mode, seed) for item in items for mode, seed, _ in schedule]
    divergent = [
        (idx, drift.first_difference(out0[idx][0], out_k[idx][0]))
        for idx in range(len(pairs))
        if out0[idx][0] != out_k[idx][0]
    ]

    margins: dict[int, float] = {}
    if divergent:
        with session.engine("spec0-score", engine_keys) as r:
            has_pc = bool((r.engine.ready_event or {}).get("prompt_cache"))
            for idx, diff in divergent:
                assert diff is not None
                prompt_toks = pairs[idx][0]["tokens"]
                toks0 = out0[idx][0]
                toks_k = out_k[idx][0]
                p_len = len(prompt_toks)
                if diff < len(toks0):
                    seq = [*prompt_toks, *toks0[: diff + 1]]
                else:
                    seq = [*prompt_toks, *toks0, toks_k[diff]]
                pos = p_len - 1 + diff
                if has_pc and p_len > 1:
                    r.engine.complete(
                        tokens=prompt_toks[: p_len - 1],
                        max_tokens=1,
                        temperature=0,
                        spec=0,
                        cache={"history_end": p_len - 1},
                        id=f"pre-{idx}",
                        timeout=r.left(),
                    )
                    scored = r.engine.score(seq, id=f"score-{idx}", timeout=r.left(), start=p_len - 1, keep_from=pos)
                else:
                    scored = r.engine.score(seq, id=f"score-{idx}", timeout=r.left(), keep_from=pos)
                ev = next((e for e in scored.events if e["pos"] == pos), None)
                if ev is None or len(ev.get("top", ())) < 2:
                    raise RunError(f"spec0-score: missing score row or top-2 at pos {pos}")
                margins[idx] = float(ev["top"][0][1] - ev["top"][1][1])

    request_records: list[dict] = []
    tokens_records: list[dict] = []
    for idx, (item, mode, seed) in enumerate(pairs):
        toks0, fin0, _ = out0[idx]
        toks_k, fin_k, final_k = out_k[idx]
        margin = margins.get(idx)
        verdict, diff = classify(toks0, fin0, toks_k, fin_k, margin, args.tie)
        request_records.append(
            {
                "source": item["source"],
                "prompt_tokens": len(item["tokens"]),
                "mode": mode,
                "seed": seed,
                "verdict": verdict,
                "first_difference": diff,
                "margin": margin,
                "finish_reasons": [fin0, fin_k],
                "spec": spec.pool([final_k]),
            }
        )
        tokens_records.append(
            {
                "source": item["source"],
                "mode": mode,
                "seed": seed,
                "spec0": toks0,
                "specK": toks_k,
            }
        )

    verdicts_by_mode = {
        m: overall_verdict([r["verdict"] for r in request_records if r["mode"] == m]) for m in args.modes
    }
    verdict_all = overall_verdict([r["verdict"] for r in request_records])
    pooled_0 = spec.pool([f for _, _, f in out0])
    pooled_k = spec.pool([f for _, _, f in out_k])
    results = {
        "verdict": verdict_all,
        "verdicts": verdicts_by_mode,
        "requests": request_records,
        "spec": pooled_k,
    }
    configs = [
        {"name": "spec0", "config": config0, "results": {"spec": pooled_0}},
        {"name": "specK", "config": config_k, "results": {"spec": pooled_k}},
    ]
    counts = {
        v: sum(1 for r in request_records if r["verdict"] == v)
        for v in ("IDENTICAL", "DIFFERENT-after-near-tie", "DIFFERENT")
    }
    headline = {"verdict": verdict_all, "counts": counts}
    write_text(session.out / "tokens.json", json.dumps({"requests": tokens_records}, indent=1) + "\n")
    write_report(session, configs, headline, _table(request_records, pooled_k), {"results": results})
    print(
        f"{verdict_all}  IDENTICAL={counts['IDENTICAL']}  "
        f"DIFFERENT-after-near-tie={counts['DIFFERENT-after-near-tie']}  "
        f"DIFFERENT={counts['DIFFERENT']}  ({session.out})"
    )
    return 0
