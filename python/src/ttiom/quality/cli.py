# SPDX-License-Identifier: Apache-2.0
"""Quality against the Teacher: the ids of its texts, its rows and Strata's compare."""

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable
from pathlib import Path

from ttiom import paths
from ttiom.models import MODELS, by_id
from ttiom.quality import agent_fixtures, ids, sessions, speed_ids
from ttiom.quality.metrics import compare
from ttiom.quality.rows import read_rows
from ttiom.ref.calibration import sources
from ttiom.tokenizer import PINS, tokenizer


@dataclasses.dataclass(frozen=True)
class Command:
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]  # the exit code


def _count(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, not {value}")
        return value

    return parse


# ids


_IDS_OUT = {"qwen4": "qwen4.ids.json"}


def _ids_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        choices=tuple(_IDS_OUT),
        default="qwen4",
        help="whose tokenizer: qwen4 ($TTIOM_QWEN4_CHECKPOINT_DIR, specials matched)",
    )
    parser.add_argument(
        "--set", metavar="DIR", type=Path, default=ids.TEXTS_DIR, help="the texts (default data/teacher)"
    )
    parser.add_argument("--seg-tokens", metavar="N", type=_count(2), default=ids.SEG_TOKENS, help="ids per segment")
    parser.add_argument("--out", metavar="FILE", type=Path, help="default: <set>/qwen4.ids.json")


def _encoder(model: str) -> tuple[Callable[[str], list[int]], str]:
    """The Model's tokenizer as an encode function (special texts matched) and the sha256 naming its file."""
    tok = tokenizer()
    return (lambda text: tok.tokenize_segment(text, allow_special=True)), PINS["tiktoken.model"]


def _ids(args: argparse.Namespace) -> int:
    encode, sha = _encoder(args.model)
    data = ids.make_ids(encode, sha, args.set, args.seg_tokens)
    out = args.out or args.set / _IDS_OUT[args.model]
    ids.write_ids(out, data)
    print(f"wrote {out}: {len(data['segments'])} segments of {args.seg_tokens} ids")
    return 0


# speed-ids


def _speed_ids_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        choices=MODELS,
        required=True,
        help="whose tokenizer, lead id, Teacher sets and Calibration Set (the values of ids --model)",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        choices=sorted(speed_ids.NAMES),
        default=speed_ids.TOKENS,
        help=f"the pair to write (default {speed_ids.TOKENS})",
    )
    parser.add_argument("--out", metavar="FILE", type=Path, help="default: the pair's ids file in the Model's dir")


def _speed_ids(args: argparse.Namespace) -> int:
    model = by_id(args.model)
    text, out = speed_ids.pairs(model.speed_prompts)[args.prompt_tokens]
    encode, sha = _encoder(args.model)
    data = speed_ids.model_ids(model, encode, sha, paths.data_dir(), text, args.prompt_tokens)
    out = args.out or out
    out.write_text(json.dumps(data) + "\n")
    print(f"wrote {out}: {len(data['ids'])} ids")
    return 0


# compare


def _compare_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("teacher", metavar="TEACHER", type=Path, help="the Teacher's rows (teacher.tsv)")
    parser.add_argument("runs", metavar="RUN", type=Path, nargs="+", help="rows to compare with it")
    parser.add_argument("--segments", action="store_true", help="a line per segment, not only `all`")
    parser.add_argument("--json", metavar="OUT", type=Path, help="write {RUN: result} here")


def compare_lines(path: Path, result: dict, segments: bool) -> list[str]:
    """compare's table lines of one RUN's compare() result: `all`, and with segments a line per segment."""
    return [
        f"{path.name[:40]:40s} {seg:13s} {v['positions']:5d} {100 * v['top1']:6.2f}% "
        f"{100 * v['top1_confident']:8.2f}% {v['kl']:8.5f} {v.get('kl_p99', float('nan')):8.4f} "
        f"{v['ppl']:7.3f} {v['ppl_ref']:7.3f}"
        for seg, v in result.items()
        if seg == "all" or segments
    ]


def compare_head(teacher_path: Path) -> list[str]:
    return [
        f"reference: {teacher_path}",
        f"{'run':40s} {'segment':13s} {'pos':>5s} {'top1':>7s} {'conf top1':>9s} {'KL':>8s} {'KL p99':>8s} "
        f"{'PPL':>7s} {'PPL ref':>7s}",
    ]


def _compare(args: argparse.Namespace) -> int:
    """Strata's cmd_compare (tools/quant_quality.py L323-335): its table and its JSON, plus the confident top-1."""
    teacher = read_rows(args.teacher)
    print("\n".join(compare_head(args.teacher)))
    results = {}
    for path in args.runs:
        r = results[str(path)] = compare(teacher, read_rows(path))
        for line in compare_lines(path, r, args.segments):
            print(line)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=1) + "\n")
    return 0


# long-sample


def _long_sample_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", metavar="DIR", type=Path, help="default: $TTIOM_DATA_DIR/teacher-qwen4/long")
    parser.add_argument("--record", action="store_true", help="write the result into the manifest (first build only)")


def _first_difference(got, want, where: str = "") -> str | None:
    if isinstance(got, dict) and isinstance(want, dict):
        for key in [*want, *(k for k in got if k not in want)]:
            d = _first_difference(got.get(key), want.get(key), f"{where}.{key}" if where else key)
            if d is not None:
                return d
        return None
    return None if got == want else (where or "result")


def _long_sample(args: argparse.Namespace) -> int:
    manifest = json.loads(sessions.MANIFEST.read_text())
    recipe = manifest["recipe"]
    entry = sources.FileEntry(recipe["dataset"], recipe["path"], recipe["size"], recipe["sha256"], recipe["url"])
    root = paths.data_dir() / "teacher-qwen4"
    parquet, _ = sources.fetch_file(entry, root / "sources")
    sample = sessions.long_sample(parquet, recipe["seed"], recipe["target"], recipe["effort"], recipe["filters"])
    out = args.out or root / "long"
    out.mkdir(parents=True, exist_ok=True)
    data = {"version": "v1", "seg_tokens": len(sample.ids), "tokenizer": PINS["tiktoken.model"]}
    ids.write_ids(out / "long.ids.json", {**data, "segments": [{"name": "long", "ids": sample.ids}]})
    (out / "long.txt").write_bytes(sample.text.encode("utf-8"))
    result = sessions.manifest_result(sample)
    print(f"wrote {out}: {result['repository']}, {len(result['trajectory_ids'])} trajectories, {len(sample.ids)} ids")
    if args.record:
        manifest["result"] = result
        sessions.MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"recorded the result in {sessions.MANIFEST}")
        return 0
    difference = _first_difference(result, manifest["result"])
    if difference is not None:
        print(f"ttiom-quality: error: {difference} differs from {sessions.MANIFEST}", file=sys.stderr)
        return 1
    return 0


# retrieval-sample


def _retrieval_sample_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--context-length", metavar="L", type=_count(2), required=True, help="context length L")
    parser.add_argument("--out", metavar="DIR", type=Path, help="default: $TTIOM_DATA_DIR/teacher-qwen4/retrieval/<L>")
    parser.add_argument("--record", action="store_true", help="write the result into the manifest (first build only)")


def _retrieval_sample(args: argparse.Namespace) -> int:
    manifest = json.loads(sessions.RETRIEVAL_MANIFEST.read_text())
    recipe = manifest["recipe"]
    entry = sources.FileEntry(recipe["dataset"], recipe["path"], recipe["size"], recipe["sha256"], recipe["url"])
    root = paths.data_dir() / "teacher-qwen4"
    parquet, _ = sources.fetch_file(entry, root / "sources")
    sample = sessions.retrieval_sample(
        parquet,
        recipe["seed"],
        args.context_length,
        recipe["effort"],
        recipe["filters"],
        reserve=recipe.get("reserve", 8192),
    )
    out = args.out or root / "retrieval" / str(args.context_length)
    out.mkdir(parents=True, exist_ok=True)
    data = {"version": "v1", "seg_tokens": len(sample.ids), "tokenizer": PINS["tiktoken.model"]}
    ids.write_ids(out / "prompt.ids.json", {**data, "segments": [{"name": "prompt", "ids": sample.ids}]})
    result = sessions.retrieval_manifest_result(sample)
    (out / "sample.json").write_text(json.dumps(result, indent=1) + "\n")
    print(
        f"wrote {out}: L={args.context_length}, {len(sample.ids)} ids "
        f"({result['fill_share']:.1%}), {len(sample.repositories)} repos, {len(sample.trajectory_ids)} trajectories"
    )
    key = str(args.context_length)
    if args.record:
        manifest.setdefault("results", {})[key] = result
        sessions.RETRIEVAL_MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"recorded L={args.context_length} in {sessions.RETRIEVAL_MANIFEST}")
        return 0
    expected = manifest.get("results", {}).get(key)
    if expected is None:
        print(
            f"ttiom-quality: error: no entry for L={args.context_length} in {sessions.RETRIEVAL_MANIFEST}",
            file=sys.stderr,
        )
        return 1
    difference = _first_difference(result, expected)
    if difference is not None:
        print(
            f"ttiom-quality: error: {difference} differs from {sessions.RETRIEVAL_MANIFEST} (L={args.context_length})",
            file=sys.stderr,
        )
        return 1
    return 0


# fill-ids


def _fill_ids_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tokens", metavar="N", type=_count(1), required=True, help="number of ids to write")
    parser.add_argument("--out", metavar="FILE", type=Path, required=True, help="output ids file")
    parser.add_argument("sources", metavar="SOURCE.ids.json", type=Path, nargs="+", help="input ids files in order")


def _fill_ids(args: argparse.Namespace) -> int:
    loaded = [json.loads(p.read_text(encoding="utf-8")) for p in args.sources]
    data = ids.fill_ids(loaded, args.tokens, labels=[str(p) for p in args.sources])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ids.write_ids(args.out, data)
    print(f"wrote {args.out}: {args.tokens} ids from {len(args.sources)} source(s)")
    return 0


# longgate-agent


def _depths_arg(text: str) -> tuple[str, ...]:
    depths = tuple(d.strip() for d in text.split(",") if d.strip())
    if not depths:
        raise argparse.ArgumentTypeError("at least one depth is required")
    for d in depths:
        if d not in agent_fixtures.DEPTH_LENGTHS:
            raise argparse.ArgumentTypeError(
                f"unknown depth {d!r}; expected one of {', '.join(agent_fixtures.DEPTH_LENGTHS)}"
            )
    if len(set(depths)) != len(depths):
        raise argparse.ArgumentTypeError(f"duplicate depth in {text!r}")
    return depths


def _longgate_agent_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--harness",
        choices=agent_fixtures.HARNESSES,
        required=True,
        help="agent harness name (opencode or omp)",
    )
    parser.add_argument("--log", metavar="FILE", type=Path, required=True, help="captured cache-e2e server.log")
    parser.add_argument(
        "--out", metavar="DIR", type=Path, required=True, help="output directory for .ids.json/.cuts.json"
    )
    parser.add_argument(
        "--depths",
        metavar="D,...",
        type=_depths_arg,
        default=("256k", "500k"),
        help="comma-separated depths (default 256k,500k)",
    )
    parser.add_argument(
        "--manifest",
        metavar="PATH",
        type=Path,
        default=agent_fixtures.DEFAULT_MANIFEST,
        help="fixture manifest path (default data/longgate/qwen4.json)",
    )
    parser.add_argument("--record", action="store_true", help="create/merge sha256 entries into --manifest")


def _longgate_agent(args: argparse.Namespace) -> int:
    long_manifest = json.loads(sessions.MANIFEST.read_text(encoding="utf-8"))
    recipe = long_manifest["recipe"]
    entry = sources.FileEntry(recipe["dataset"], recipe["path"], recipe["size"], recipe["sha256"], recipe["url"])
    parquet, _ = sources.fetch_file(entry, paths.data_dir() / "teacher-qwen4" / "sources")

    enc = agent_fixtures.qwen4_encoder()
    requests = agent_fixtures.parse_server_log(args.log, tok=enc.tok)
    chain, raw_ids = agent_fixtures.select_longest_chain(requests)
    log_sha = agent_fixtures.file_sha256(args.log)
    source_log = f"{args.log.parent.name}/{args.log.name}" if args.log.parent.name else args.log.name

    produced: dict[str, dict] = {}
    for depth in args.depths:
        context_length = agent_fixtures.DEPTH_LENGTHS[depth]
        fixture = agent_fixtures.build_fixture(
            harness=args.harness,
            depth=depth,
            context_length=context_length,
            chain=chain,
            raw_ids=raw_ids,
            parquet=parquet,
            effort=recipe["effort"],
            filters=recipe["filters"],
            encoder=enc,
        )
        ids_path, cuts_path = agent_fixtures.write_fixture(args.out, fixture)
        produced.update(
            agent_fixtures.manifest_entries(
                fixture,
                source_log=source_log,
                source_log_sha256=log_sha,
                chain_length=len(chain),
            )
        )
        print(
            f"wrote {ids_path} & {cuts_path}: "
            f"{fixture.ids_doc['seg_tokens']} ids, {len(fixture.cuts_doc['cuts'])} cuts, "
            f"pad={fixture.cuts_doc['pad_tokens']}"
        )

    if args.record:
        agent_fixtures.record_manifest(args.manifest, produced)
        print(f"recorded {len(produced)} entries in {args.manifest}")
        return 0

    err = agent_fixtures.verify_manifest(args.manifest, produced)
    if err is not None:
        print(f"ttiom-quality: error: {err}", file=sys.stderr)
        return 1
    return 0


# longgate-long500


def _longgate_long500_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--out",
        metavar="FILE",
        type=Path,
        default=None,
        help="output ids file (default: $TTIOM_DATA_DIR/longgate/long500.ids.json)",
    )
    parser.add_argument(
        "--manifest",
        metavar="PATH",
        type=Path,
        default=agent_fixtures.DEFAULT_MANIFEST,
        help="fixture manifest path (default data/longgate/qwen4.json)",
    )
    parser.add_argument("--record", action="store_true", help="create/merge long500_ids entry into --manifest")


def _longgate_long500(args: argparse.Namespace) -> int:
    long_manifest = json.loads(sessions.MANIFEST.read_text(encoding="utf-8"))
    recipe = long_manifest["recipe"]
    entry = sources.FileEntry(recipe["dataset"], recipe["path"], recipe["size"], recipe["sha256"], recipe["url"])
    parquet, _ = sources.fetch_file(entry, paths.data_dir() / "teacher-qwen4" / "sources")

    sample = sessions.long500_sample(
        parquet,
        recipe["seed"],
        recipe["target"],
        recipe["effort"],
        recipe["filters"],
    )
    out = args.out or paths.data_dir() / "longgate" / "long500.ids.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": "v1",
        "seg_tokens": len(sample.ids),
        "tokenizer": PINS["tiktoken.model"],
        "segments": [{"name": "long500", "ids": sample.ids}],
    }
    ids.write_ids(out, data)
    ids_sha = agent_fixtures.file_sha256(out)
    produced = sessions.long500_manifest_entry(sample, ids_sha, base_recipe=recipe)
    print(
        f"wrote {out}: {len(sample.ids)} ids, {len(sample.repositories)} repos, "
        f"{len(sample.trajectory_ids)} trajectories, preserves_long_prefix={sample.preserves_long_prefix}, "
        f"boundaries={sample.boundaries}"
    )

    if args.record:
        agent_fixtures.record_manifest(args.manifest, produced)
        print(f"recorded long500_ids in {args.manifest}")
        return 0

    err = agent_fixtures.verify_manifest(args.manifest, produced)
    if err is not None:
        print(f"ttiom-quality: error: {err}", file=sys.stderr)
        return 1
    return 0


# longgate-needles


def _int_list_arg(minimum: int) -> Callable[[str], tuple[int, ...]]:
    def parse(text: str) -> tuple[int, ...]:
        items: list[int] = []
        for part in text.split(","):
            s = part.strip()
            if not s:
                continue
            val = int(s)
            if val < minimum:
                raise argparse.ArgumentTypeError(f"must be >= {minimum}, not {val}")
            items.append(val)
        if not items:
            raise argparse.ArgumentTypeError("at least one value is required")
        if len(set(items)) != len(items):
            raise argparse.ArgumentTypeError(f"duplicate value in {text!r}")
        return tuple(items)

    return parse


def _longgate_needles_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--parquet",
        metavar="FILE",
        type=Path,
        default=None,
        help="Open-SWE-Traces parquet file (default: pinned parquet from data/teacher/qwen4-retrieval.json)",
    )
    parser.add_argument(
        "--out",
        metavar="DIR",
        type=Path,
        default=None,
        help="output directory (default: $TTIOM_DATA_DIR/longgate/needles)",
    )
    parser.add_argument(
        "--lengths",
        metavar="L,...",
        type=_int_list_arg(2),
        default=sessions.NEEDLE_LENGTHS,
        help="comma-separated context lengths (default: 262144,393216,524288)",
    )
    parser.add_argument(
        "--seeds",
        metavar="S,...",
        type=_int_list_arg(1),
        default=sessions.NEEDLE_SEEDS,
        help="comma-separated integer seeds (default: 1,2,3)",
    )
    parser.add_argument(
        "--reserve",
        metavar="N",
        type=_count(1),
        default=8192,
        help="generation reserve tokens (default: 8192)",
    )
    parser.add_argument(
        "--manifest",
        metavar="PATH",
        type=Path,
        default=agent_fixtures.DEFAULT_MANIFEST,
        help="fixture manifest path (default: data/longgate/qwen4.json)",
    )
    parser.add_argument("--record", action="store_true", help="create/merge sha256 entries into --manifest")


def _longgate_needles(args: argparse.Namespace) -> int:
    retrieval_manifest = json.loads(sessions.RETRIEVAL_MANIFEST.read_text(encoding="utf-8"))
    base_recipe = retrieval_manifest["recipe"]
    if args.parquet is not None:
        parquet = args.parquet
    else:
        entry = sources.FileEntry(
            base_recipe["dataset"],
            base_recipe["path"],
            base_recipe["size"],
            base_recipe["sha256"],
            base_recipe["url"],
        )
        parquet, _ = sources.fetch_file(entry, paths.data_dir() / "teacher-qwen4" / "sources")

    out_dir = args.out or paths.data_dir() / "longgate" / "needles"
    effort = "low"
    filters = base_recipe["filters"]
    produced: dict[str, dict] = {}

    for context_length in args.lengths:
        for seed in args.seeds:
            sample = sessions.longgate_needle_sample(
                parquet,
                seed,
                context_length,
                effort,
                filters,
                reserve=args.reserve,
            )
            sample_dir = out_dir / f"{context_length}-s{seed}"
            sample_dir.mkdir(parents=True, exist_ok=True)
            ids_path = sample_dir / "prompt.ids.json"
            meta_path = sample_dir / "sample.json"

            ids_doc = {
                "version": "v1",
                "seg_tokens": len(sample.ids),
                "tokenizer": PINS["tiktoken.model"],
                "segments": [{"name": "prompt", "ids": sample.ids}],
            }
            ids.write_ids(ids_path, ids_doc)
            meta = sessions.longgate_needle_meta(sample)
            meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")

            ids_sha = agent_fixtures.file_sha256(ids_path)
            meta_sha = agent_fixtures.file_sha256(meta_path)
            recipe = {
                "chains_count": len(sample.chains),
                "context_length": context_length,
                "dataset": base_recipe["dataset"],
                "effort": effort,
                "facts_count": len(sample.facts),
                "fill_share": meta["fill_share"],
                "pins": meta["pins"],
                "prompt_tokens": meta["prompt_tokens"],
                "repositories": sample.repositories,
                "reserve": args.reserve,
                "seed": seed,
                "seed_str": sample.seed_str,
                "trajectory_ids": sample.trajectory_ids,
            }
            prefix = f"needles_{context_length}_s{seed}"
            produced[f"{prefix}_ids"] = {
                "host": "ttb1",
                "path": f"longgate/needles/{context_length}-s{seed}/prompt.ids.json",
                "recipe": recipe,
                "root": "data_dir",
                "sha256": ids_sha,
            }
            produced[f"{prefix}_meta"] = {
                "host": "ttb1",
                "path": f"longgate/needles/{context_length}-s{seed}/sample.json",
                "recipe": recipe,
                "root": "data_dir",
                "sha256": meta_sha,
            }
            print(
                f"wrote {sample_dir}: L={context_length} s={seed}, {len(sample.ids)} ids "
                f"({meta['fill_share']:.2%}), {len(sample.facts)} facts "
                f"[{sample.facts[0].depth:.2%}..{sample.facts[-1].depth:.2%}], "
                f"{len(sample.chains)} chains"
            )

    if args.record:
        agent_fixtures.record_manifest(args.manifest, produced)
        print(f"recorded {len(produced)} entries in {args.manifest}")
        return 0

    err = agent_fixtures.verify_manifest(args.manifest, produced)
    if err is not None:
        print(f"ttiom-quality: error: {err}", file=sys.stderr)
        return 1
    return 0


COMMANDS: dict[str, Command] = {
    "ids": Command("tokenize the Teacher's texts into qwen4.ids.json", _ids_arguments, _ids),
    "speed-ids": Command(
        "tokenize a Model's speed prompt text into its ids file (ttiom-eval's speed prompts)",
        _speed_ids_arguments,
        _speed_ids,
    ),
    "long-sample": Command(
        "build the Qwen Teacher's long coding-session sample from its recipe (data/teacher/qwen4-long.json)",
        _long_sample_arguments,
        _long_sample,
    ),
    "retrieval-sample": Command(
        "build a planted-fact retrieval prompt at context length L from its recipe (data/teacher/qwen4-retrieval.json)",
        _retrieval_sample_arguments,
        _retrieval_sample,
    ),
    "fill-ids": Command(
        "concatenate and cycle source ids files to N tokens in the ttiom.quality.ids format",
        _fill_ids_arguments,
        _fill_ids,
    ),
    "longgate-agent": Command(
        "build hash-locked 256K/500K agentic replay fixtures from a cache-e2e server log",
        _longgate_agent_arguments,
        _longgate_agent,
    ),
    "longgate-long500": Command(
        "build the hash-locked >=512K Long Gate drift/probe transcript (long500.ids.json)",
        _longgate_long500_arguments,
        _longgate_long500,
    ),
    "longgate-needles": Command(
        "build hash-locked Long Gate check (c) multi-needle and two-hop prompts",
        _longgate_needles_arguments,
        _longgate_needles,
    ),
    "compare": Command(
        "top-1, KL over the Teacher's top 64 and perplexity of each RUN against TEACHER", _compare_arguments, _compare
    ),
}


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 success, 1 failure, 2 usage error."""
    parser = argparse.ArgumentParser(prog="ttiom-quality", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, command in COMMANDS.items():
        command.add_arguments(sub.add_parser(name, help=command.help, description=command.help))
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        return COMMANDS[args.command].run(args)
    except (ValueError, OSError, paths.PathNotSet) as e:  # TargetMismatch is a ValueError
        print(f"ttiom-quality: error: {e}", file=sys.stderr)
        return 1
