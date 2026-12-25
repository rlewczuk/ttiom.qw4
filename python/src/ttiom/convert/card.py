# SPDX-License-Identifier: Apache-2.0
"""Resumable Card File builder and `ttiom-convert card` CLI subcommand."""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing
import os
import re
from pathlib import Path

import torch

from ttiom.convert import card_gguf, card_pack, card_plan, card_profile, journal, stats
from ttiom.convert import gguf as tg
from ttiom.convert.card_gguf import CardType
from ttiom.convert.card_gguf_source import GgufCardSource
from ttiom.convert.card_plan import CardPlan, CardSource, CardTensorSpec, HfCardSource
from ttiom.convert.pack import _pwrite_all
from ttiom.convert.stats import ExpertStats


class CardBuildError(ValueError):
    """The Card File build cannot start or resume cleanly."""


def card_journal_path(output: Path | str) -> Path:
    """Per-output journal path: <output.parent>/.<stem>.ttiom-convert.card.journal."""
    out = Path(output)
    stem = out.name[:-5] if out.name.endswith(".gguf") else out.name
    return out.parent / f".{stem}.ttiom-convert.card.journal"


def _cleanup_outputs(output: Path) -> None:
    jpath = card_journal_path(output)
    jpath.unlink(missing_ok=True)
    jpath.with_name(jpath.name + ".tmp").unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    stem = output.name[:-5] if output.name.endswith(".gguf") else output.name
    shard_re = re.compile(rf"^{re.escape(stem)}-\d{{5}}-of-\d{{5}}\.gguf$")
    if output.parent.is_dir():
        for entry in output.parent.iterdir():
            if shard_re.match(entry.name):
                entry.unlink(missing_ok=True)


def _encode_private_dense(source: CardSource, spec: CardTensorSpec) -> bytes:
    assert spec.descriptor is not None
    ctype = CardType(spec.type_id)
    layout = spec.descriptor["layout"]
    banks = int(spec.descriptor["banks"])

    if ctype == CardType.TTIOM_BFP8_B:
        f32 = source.read_private_dense_f32(spec)
        tiles = card_pack.encode_bfp8_tiles(f32, name=spec.name)
        if layout == "bank_local_nmajor":
            return card_pack.stripe_bank_local_nmajor(tiles, banks=banks)
        if layout == "fused_gr_down":
            return card_pack.stripe_fused_gr_down(tiles, banks=banks)
        return tiles.tobytes()

    if ctype == CardType.TTIOM_Q8_CODE_SCALE:
        q8_raw = source.read_private_dense_q8_0_raw(spec)
        if q8_raw is not None:
            k_pad, n_pad = spec.ne
            if layout == "fused_gr_down":
                return card_pack.pack_q8_0_blocks_fused_gr_down(q8_raw, k_pad, n_pad, banks=banks, name=spec.name)
            return card_pack.pack_q8_0_blocks_bank_local(q8_raw, k_pad, n_pad, banks=banks, name=spec.name)
        bf16_u16 = source.read_private_dense_bf16_u16(spec)
        if layout == "fused_gr_down":
            return card_pack.pack_q8_code_scale_fused_gr_down(bf16_u16, banks=banks, name=spec.name)
        return card_pack.pack_q8_code_scale_bank_local(bf16_u16, banks=banks, name=spec.name)

    if ctype == CardType.TTIOM_BF16_TILED:
        bf16_u16 = source.read_private_dense_bf16_u16(spec)
        tiles = card_pack.encode_bf16_tiles(bf16_u16, name=spec.name)
        if layout == "bank_local_nmajor":
            return card_pack.stripe_bank_local_nmajor(tiles, banks=banks)
        if layout == "fused_gr_down":
            return card_pack.stripe_fused_gr_down(tiles, banks=banks)
        return tiles.tobytes()

    if ctype == CardType.TTIOM_F32_TILED:
        f32 = source.read_private_dense_f32(spec)
        tiles = card_pack.encode_f32_tiles(f32, name=spec.name)
        if layout == "bank_local_nmajor":
            return card_pack.stripe_bank_local_nmajor(tiles, banks=banks)
        if layout == "fused_gr_down":
            return card_pack.stripe_fused_gr_down(tiles, banks=banks)
        return tiles.tobytes()

    raise ValueError(f"{spec.name}: unsupported private dense type {ctype.name}")


def _write_routed_exps_card(
    source: CardSource,
    plan: CardPlan,
    spec: CardTensorSpec,
    fd: int,
    offset: int,
    expert_stats: ExpertStats | None,
) -> bytes:
    assert spec.layer is not None and spec.matrix is not None
    k_dim, n_dim, n_experts = spec.ne
    slice_bytes = spec.nbytes // n_experts
    which = "down" if spec.matrix == "down" else "gate_up"
    is_trunk = spec.layer < plan.cfg.num_hidden_layers
    use_gptq = plan.profile.gptq_enabled and is_trunk and expert_stats is not None
    expert_type = CardType(spec.type_id)

    hasher = tg.Hasher()
    for e in range(n_experts):
        raw_mxfp4 = source.read_routed_expert_mxfp4_raw(spec, e) if expert_type == CardType.TTIOM_MXFP4_CODED else None
        if raw_mxfp4 is not None:
            buf = card_pack.repack_mxfp4_blocks_to_coded(raw_mxfp4, n_dim, k_dim, name=f"{spec.name}[{e}]")
        else:
            w_nk = source.read_routed_expert_f32(spec, e)
            h_mat = expert_stats.hessian(spec.layer, e, which) if use_gptq and expert_stats is not None else None
            buf = card_pack.pack_routed_expert_matrix(
                w_nk,
                expert_type=expert_type,
                gptq_enabled=use_gptq,
                hessian=h_mat,
                name=f"{spec.name}[{e}]",
            )
        if len(buf) != slice_bytes:
            raise ValueError(f"{spec.name}[{e}]: encoded {len(buf)} bytes, expected {slice_bytes}")
        _pwrite_all(fd, buf, offset + e * slice_bytes)
        hasher.update(buf)
    return hasher.digest()


def write_card_tensor(
    source: CardSource,
    plan: CardPlan,
    shard_path: Path,
    spec: CardTensorSpec,
    offset: int,
    *,
    expert_stats: ExpertStats | None = None,
) -> bytes:
    """Write one planned Card File tensor at `offset` in `shard_path`, returning its pieced XXH3-128 digest."""
    fd = os.open(shard_path, os.O_RDWR)
    try:
        if spec.kind == "private_dense":
            buf = _encode_private_dense(source, spec)
            if len(buf) != spec.nbytes:
                raise ValueError(f"{spec.name}: encoded {len(buf)} bytes, expected {spec.nbytes}")
            _pwrite_all(fd, buf, offset)
            return tg.cs(buf)
        if spec.kind == "routed_exps":
            return _write_routed_exps_card(source, plan, spec, fd, offset, expert_stats)
        if spec.kind in ("standard_dense", "ple_embed"):
            return source.write_standard_tensor(spec, fd, offset)
        raise ValueError(f"{spec.name}: unexpected Card tensor kind {spec.kind!r}")
    finally:
        os.close(fd)


_WORKER_SOURCE: CardSource | None = None
_WORKER_PLAN: CardPlan | None = None
_WORKER_STATS: ExpertStats | None = None


def _init_worker(source: CardSource, plan: CardPlan, expert_stats: ExpertStats | None) -> None:
    global _WORKER_SOURCE, _WORKER_PLAN, _WORKER_STATS
    torch.set_num_threads(1)
    _WORKER_SOURCE = source
    _WORKER_PLAN = plan
    _WORKER_STATS = expert_stats


def _worker_task(
    shard_path: Path,
    spec: CardTensorSpec,
    index: int,
    offset: int,
) -> tuple[str, int, str, bytes]:
    assert _WORKER_SOURCE is not None and _WORKER_PLAN is not None
    digest = write_card_tensor(_WORKER_SOURCE, _WORKER_PLAN, shard_path, spec, offset, expert_stats=_WORKER_STATS)
    return shard_path.name, index, spec.name, digest


def build_card_from_source(
    source: CardSource,
    output: Path | str,
    *,
    profile: str = card_profile.DEFAULT_PROFILE,
    hessians_dir: Path | str | None = None,
    experts: str = "auto",
    shared_expert: str = card_profile.DEFAULT_SHARED_EXPERT,
    include_drafter: bool | None = None,
    split_max_size: int = card_plan.DEFAULT_SPLIT_MAX_SIZE,
    jobs: int = 1,
    restart: bool = False,
) -> list[Path]:
    """Build a GGUF v3 Card File from any CardSource with resumable journaling."""
    if jobs < 1:
        raise CardBuildError(f"jobs must be >= 1, got {jobs}")
    out = Path(output)
    jpath = card_journal_path(out)
    if restart:
        _cleanup_outputs(out)

    p = card_plan.make_card_plan(
        source,
        out,
        profile=profile,
        hessians_dir=hessians_dir,
        experts=experts,
        shared_expert=shared_expert,
        include_drafter=include_drafter,
        split_max_size=split_max_size,
    )
    expert_stats = stats.open(p.hessians_dir, p.cfg.shape_dict()) if p.hessians_dir is not None else None
    out.parent.mkdir(parents=True, exist_ok=True)

    done_headers: set[str] = set()
    done_tensors: set[tuple[str, str]] = set()
    if jpath.is_file():
        j = journal.read(jpath)
        if j.plan_hash != p.plan_hash:
            raise CardBuildError(
                f"{jpath.name}: plan hash mismatch (inputs or options changed); pass --restart to rebuild"
            )
        if j.torn:
            journal.cut_torn(jpath, j)
        shard_by_name = {s.path.name: s for s in p.shards}
        for line in j.lines:
            if isinstance(line, journal.Header):
                if line.file not in shard_by_name:
                    raise CardBuildError(f"{jpath.name}: unexpected shard {line.file}; pass --restart")
                sp = shard_by_name[line.file]
                if not sp.path.is_file() or sp.path.stat().st_size != sp.file_size:
                    raise CardBuildError(f"{sp.path}: missing or wrong size on resume; pass --restart")
                done_headers.add(line.file)
            elif isinstance(line, journal.Tensor):
                done_tensors.add((line.file, line.name))
    else:
        journal.rewrite(jpath, p.plan_hash, [])

    with journal.Writer(jpath) as jw:
        for shard in p.shards:
            if shard.path.name not in done_headers:
                header_tensors = [(t.spec.name, t.spec.type_id, t.spec.ne, t.spec.nbytes) for t in shard.tensors]
                card_gguf.write_card_header(shard.path, shard.kvs, header_tensors)
                jw.append(journal.Header(shard.path.name))
                done_headers.add(shard.path.name)
        jw.sync(force=True)

        pending = [
            (shard.path, t.spec, t.index, t.offset)
            for shard in p.shards
            for t in shard.tensors
            if (shard.path.name, t.spec.name) not in done_tensors
        ]
        if pending:
            if jobs == 1 or len(pending) == 1:
                prev_threads = torch.get_num_threads()
                torch.set_num_threads(1)
                try:
                    for shard_path, spec, index, offset in pending:
                        digest = write_card_tensor(source, p, shard_path, spec, offset, expert_stats=expert_stats)
                        jw.append(journal.Tensor(shard_path.name, index, spec.name, digest))
                finally:
                    torch.set_num_threads(prev_threads)
            else:
                ctx = multiprocessing.get_context("spawn")
                pool = concurrent.futures.ProcessPoolExecutor(
                    max_workers=jobs,
                    mp_context=ctx,
                    initializer=_init_worker,
                    initargs=(source, p, expert_stats),
                )
                try:
                    futures = [
                        pool.submit(_worker_task, shard_path, spec, index, offset)
                        for shard_path, spec, index, offset in pending
                    ]
                    for fut in concurrent.futures.as_completed(futures):
                        fname, idx, name, digest = fut.result()
                        jw.append(journal.Tensor(fname, idx, name, digest))
                except BaseException:
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
                else:
                    pool.shutdown(wait=True)

    for shard in p.shards:
        fd = os.open(shard.path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    journal.sync_dir(out.parent)
    jpath.unlink(missing_ok=True)
    jpath.with_name(jpath.name + ".tmp").unlink(missing_ok=True)
    return [s.path for s in p.shards]


def build_card(
    source_path: Path | str,
    output: Path | str,
    *,
    profile: str = card_profile.DEFAULT_PROFILE,
    hessians_dir: Path | str | None = None,
    experts: str = "auto",
    shared_expert: str = card_profile.DEFAULT_SHARED_EXPERT,
    include_drafter: bool | None = None,
    split_max_size: int = card_plan.DEFAULT_SPLIT_MAX_SIZE,
    jobs: int = 1,
    restart: bool = False,
) -> list[Path]:
    """Convert an HF BF16 checkpoint directory or portable qwen4exp GGUF into a GGUF v3 Card File."""
    src_path = Path(source_path)
    source: CardSource
    if src_path.is_dir():
        source = HfCardSource(src_path)
    elif src_path.is_file() and src_path.suffix == ".gguf":
        source = GgufCardSource(src_path)
    else:
        raise CardBuildError(f"{src_path}: expected an HF BF16 checkpoint directory or a portable qwen4exp .gguf file")
    return build_card_from_source(
        source,
        output,
        profile=profile,
        hessians_dir=hessians_dir,
        experts=experts,
        shared_expert=shared_expert,
        include_drafter=include_drafter,
        split_max_size=split_max_size,
        jobs=jobs,
        restart=restart,
    )


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "convert a Qwen4 HF BF16 checkpoint or portable GGUF into a Blackhole Card File (.card.gguf)"
    parser = subparsers.add_parser("card", help=text, description=text)
    parser.add_argument(
        "--from",
        dest="source",
        type=Path,
        required=True,
        help="HF BF16 checkpoint directory or portable qwen4exp .gguf file (or any shard of a split set)",
    )
    parser.add_argument("--out", type=Path, required=True, help="output .card.gguf path (stem for sharded output)")
    parser.add_argument(
        "--profile",
        choices=card_profile.PROFILES,
        default=card_profile.DEFAULT_PROFILE,
        help=f"Card Profile (default: {card_profile.DEFAULT_PROFILE})",
    )
    parser.add_argument(
        "--hessians",
        type=Path,
        default=None,
        help="expert statistics directory for Tensix-layout bfp4_b GPTQ calibration",
    )
    parser.add_argument(
        "--experts",
        choices=card_profile.EXPERT_MODES,
        default="auto",
        help="routed expert format/calibration mode (default: auto -> bfp4-gptq under c3-gptq)",
    )
    parser.add_argument(
        "--shared-expert",
        choices=card_profile.SHARED_EXPERT_MODES,
        default=card_profile.DEFAULT_SHARED_EXPERT,
        help=f"shared_expert format (default: {card_profile.DEFAULT_SHARED_EXPERT})",
    )
    drafter = parser.add_mutually_exclusive_group()
    drafter.add_argument(
        "--include-drafter",
        dest="include_drafter",
        action="store_true",
        default=None,
        help="include MTP Drafter layer (default: included when checkpoint has mtp.*)",
    )
    drafter.add_argument(
        "--no-drafter",
        dest="include_drafter",
        action="store_false",
        help="exclude MTP Drafter layer even if checkpoint has mtp.*",
    )
    parser.add_argument(
        "--split-max-size",
        type=int,
        default=card_plan.DEFAULT_SPLIT_MAX_SIZE,
        help=f"maximum bytes per shard (0 = single self-contained file; default: {card_plan.DEFAULT_SPLIT_MAX_SIZE})",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(os.cpu_count() or 1, 8),
        help="number of parallel worker processes",
    )
    parser.add_argument("--restart", action="store_true", help="wipe prior outputs and journal before building")
    return parser


def run(args: argparse.Namespace) -> int:
    shards = build_card(
        args.source,
        args.out,
        profile=args.profile,
        hessians_dir=args.hessians,
        experts=args.experts,
        shared_expert=args.shared_expert,
        include_drafter=args.include_drafter,
        split_max_size=args.split_max_size,
        jobs=args.jobs,
        restart=args.restart,
    )
    for path in shards:
        print(f"wrote {path} ({path.stat().st_size} B)")
    return 0
