# SPDX-License-Identifier: Apache-2.0
"""ttiom-ref: Qwen4 Calibration Set and Usage Profile pipeline."""

import argparse
import dataclasses
import sys
from collections.abc import Callable
from pathlib import Path

from ttiom import paths
from ttiom.quality.ids import TEXTS_DIR
from ttiom.ref import calibration, resources
from ttiom.ref.calibration import sources
from ttiom.ref.profile import build as profile_build
from ttiom.ref.profile import golden as profile_golden
from ttiom.ref.profile import models as profile_models
from ttiom.ref.profile import tracing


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


def _profile_fetch_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sources", metavar="FILE", type=Path, default=sources.COMMITTED, help="the sources file")
    parser.add_argument(
        "--dir",
        metavar="DIR",
        type=Path,
        help="the set (default $TTIOM_DATA_DIR/calibration-qwen4)",
    )


def _profile_fetch(args: argparse.Namespace) -> int:
    fetched = calibration.fetch(args.sources, args.dir)
    cal = fetched.calibration
    documents = sum(ds["documents"] for ds in cal["datasets"].values())
    print(f"downloaded {fetched.downloaded} bytes; {documents} documents, {cal['tokens']} tokens")
    for name, c in cal["categories"].items():
        print(f"{name}\t{c['tokens']}\t{c['share']:.4f}\t(target {c['target_share']:.4f})")
    return 0


def _profile_check_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dir", metavar="DIR", type=Path, help="the set (default $TTIOM_DATA_DIR/calibration-qwen4)")
    parser.add_argument("--teacher-texts", metavar="DIR", type=Path, default=TEXTS_DIR, help="default data/teacher")


def _profile_check(args: argparse.Namespace) -> int:
    found = calibration.check(args.dir, args.teacher_texts)
    print(f"{found.shared} {found.what}; {found.dropped} dropped by fetch")
    for problem in found.problems:
        print(f"FAIL: {problem}")
    print(f"FAIL: {len(found.problems)} violations" if found.problems else "the set passes")
    return 1 if found.problems else 0


def _trace_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source",
        choices=("teacher",),
        help="trace source: teacher (the fp32 Qwen4 Teacher, default)",
    )
    parser.add_argument("--layers", metavar="N", type=_count(1), help="trace layers 0..N-1 (default all 40)")
    parser.add_argument("--limit-tokens", metavar="N", type=_count(1), help="the first N tokens of the set only")
    parser.add_argument(
        "--batch-tokens",
        metavar="N",
        type=_count(1),
        help="tokens per batch at most (default: the Model's batch rule)",
    )
    parser.add_argument("--traces", metavar="DIR", type=Path, help="the traces of a run other than a full one")


class _UsageError(ValueError):
    pass


def _model(cal_dir: Path | None, source: str | None = None) -> profile_models.Model:
    """The Model of the set in cal_dir (default Qwen4's set); a _UsageError for a --source it does not offer."""
    cal_dir = cal_dir if cal_dir is not None else calibration.reader.default_dir()
    model = profile_models.of_dir(cal_dir)
    if source is not None and source not in model.sources:
        offered = " or ".join(model.sources)
        raise _UsageError(f"--source {source}: {cal_dir} is {model.name}'s Calibration Set, traced by {offered}")
    return model


def _usage_errors(run: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    """Exit 2 for a _UsageError."""

    def wrapped(args: argparse.Namespace) -> int:
        try:
            return run(args)
        except _UsageError as e:
            print(f"ttiom-ref: usage error: {e}", file=sys.stderr)
            return 2

    return wrapped


def _calibration_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--calibration", metavar="DIR", type=Path, help="default $TTIOM_DATA_DIR/calibration-qwen4")


def _profile_trace_arguments(parser: argparse.ArgumentParser) -> None:
    _trace_arguments(parser)
    _calibration_argument(parser)


def _run_trace(args: argparse.Namespace) -> Path:
    return tracing.trace(
        source=args.source,
        layers=args.layers,
        limit_tokens=args.limit_tokens,
        batch_tokens=args.batch_tokens,
        traces=args.traces,
        calibration_dir=args.calibration,
    )


def _stopped(run: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    """Exit 128 + N after signal N stopped a trace run (its batch's processes are gone by then)."""

    def wrapped(args: argparse.Namespace) -> int:
        try:
            return run(args)
        except profile_golden.Signalled as e:
            print(f"ttiom-ref profile: {e}", file=sys.stderr)
            return 128 + e.signum

    return wrapped


def _profile_trace(args: argparse.Namespace) -> int:
    _model(args.calibration, args.source)
    print(f"traces in {_run_trace(args)}")
    return 0


def _out_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--out",
        metavar="DIR",
        type=Path,
        help="the profile's directory (default data/usage-profile-qwen4)",
    )


def _profile_build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--traces",
        metavar="DIR",
        type=Path,
        help="default $TTIOM_DATA_DIR/traces/calibration-qwen4",
    )
    _out_argument(parser)
    _calibration_argument(parser)


def _run_build(traces: Path | None, args: argparse.Namespace) -> int:
    traces = traces if traces is not None else paths.data_dir() / _model(args.calibration).traces
    p = profile_build.build(traces, args.out, args.calibration)
    print(f"profile: {p['layers']} layers, {p['tokens']} tokens, sha256 {p['sha256']}")
    return 0


def _profile_build(args: argparse.Namespace) -> int:
    return _run_build(args.traces, args)


def _profile_all_arguments(parser: argparse.ArgumentParser) -> None:
    _trace_arguments(parser)
    _calibration_argument(parser)
    _out_argument(parser)
    parser.add_argument("--sources", metavar="FILE", type=Path, default=sources.COMMITTED, help="fetch's sources file")
    parser.add_argument("--teacher-texts", metavar="DIR", type=Path, default=TEXTS_DIR, help="default data/teacher")


def _profile_all(args: argparse.Namespace) -> int:
    """fetch (unless the set's calibration.json exists: fetch writes it last), check, trace, and build."""
    cal_dir = args.calibration if args.calibration is not None else calibration.reader.default_dir()
    if (cal_dir / "calibration.json").is_file():
        _model(cal_dir, args.source)
    args.dir = cal_dir
    if not (cal_dir / "calibration.json").is_file():
        _profile_fetch(args)
    if _profile_check(args) != 0:
        return 1
    traces = _run_trace(args)
    return _run_build(traces, args)


PROFILE_COMMANDS: dict[str, Command] = {
    "fetch": Command(
        "download the pinned sources and write the Calibration Set", _profile_fetch_arguments, _profile_fetch
    ),
    "check": Command(
        "check the Calibration Set: ids, documents, span rules, shares, Teacher overlap",
        _profile_check_arguments,
        _profile_check,
    ),
    "trace": Command(
        "routing traces of the set, batch by batch, on the RTX 5090; resumable",
        _profile_trace_arguments,
        _usage_errors(_stopped(_profile_trace)),
    ),
    "build": Command(
        "check the traces and count them into the Usage Profile", _profile_build_arguments, _profile_build
    ),
    "all": Command(
        "fetch, check, trace and build; resumable",
        _profile_all_arguments,
        _usage_errors(_stopped(_profile_all)),
    ),
}


def _profile_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="profile_command", required=True, metavar="COMMAND")
    for name, command in PROFILE_COMMANDS.items():
        command.add_arguments(sub.add_parser(name, help=command.help, description=command.help))


def _profile(args: argparse.Namespace) -> int:
    return PROFILE_COMMANDS[args.profile_command].run(args)


COMMANDS: dict[str, Command] = {
    "profile": Command("the Calibration Set and the Usage Profile", _profile_arguments, _profile),
}


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 success, 1 failure, 2 usage error. Prints the resource summary to stderr, even after a failure."""
    parser = argparse.ArgumentParser(prog="ttiom-ref", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, command in COMMANDS.items():
        command.add_arguments(sub.add_parser(name, help=command.help, description=command.help))
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    usage = None
    try:
        with resources.sample() as usage:
            try:
                return COMMANDS[args.command].run(args)
            except (ValueError, OSError, paths.PathNotSet) as e:
                print(f"ttiom-ref: error: {e}", file=sys.stderr)
                return 1
    finally:
        if usage is not None:
            print(f"ttiom-ref: {usage.summary()}", file=sys.stderr)
