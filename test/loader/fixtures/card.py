# SPDX-License-Identifier: Apache-2.0
"""Synthetic MiniShape Card Files for host_loader, host_host, and device Card tests."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ttiom.convert import testing as conv_testing


def write(args, record: dict) -> None:
    card_dir: Path = args.out / "card"
    card_dir.mkdir(parents=True, exist_ok=True)

    # Use a relative checkpoint path from a temporary cwd so source_file is deterministic ("mini-qwen4-ckpt")
    # across loader_fixtures and loader_fixtures_deterministic runs.
    prev_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="ttiom_card_fixtures_") as tmp:
        tmp_path = Path(tmp)
        ckpt_rel = Path("mini-qwen4-ckpt")
        hess_rel = Path("mini-qwen4-hessians")
        conv_testing.write_mini_checkpoint(tmp_path / ckpt_rel, seed=0, mtp=True)
        conv_testing.write_expert_stats(tmp_path / hess_rel, seed=0)
        # Pin mtimes so HfCardSource.source_sha256() (which hashes stat()) is byte-deterministic.
        for sub in (tmp_path / ckpt_rel, tmp_path / hess_rel):
            for p in sub.rglob("*"):
                if p.is_file():
                    os.utime(p, (0, 0))

        os.chdir(tmp_path)
        try:
            bfp4_single = conv_testing.write_mini_card_file(
                (card_dir / "mini_bfp4.card.gguf").resolve(),
                checkpoint_dir=ckpt_rel,
                hessians_dir=hess_rel,
                experts="bfp4-gptq",
                shared_expert="q8-code",
                include_drafter=True,
                split_max_size=0,
            )
            bfp4_split = conv_testing.write_mini_card_file(
                (card_dir / "mini_bfp4_split.card.gguf").resolve(),
                checkpoint_dir=ckpt_rel,
                hessians_dir=hess_rel,
                experts="bfp4-gptq",
                shared_expert="q8-code",
                include_drafter=True,
                split_max_size=1_200_000,
            )
            mxfp4_single = conv_testing.write_mini_card_file(
                (card_dir / "mini_mxfp4.card.gguf").resolve(),
                checkpoint_dir=ckpt_rel,
                hessians_dir=None,
                experts="mxfp4-coded",
                shared_expert="bf16",
                include_drafter=True,
                split_max_size=0,
            )
            bfp8_single = conv_testing.write_mini_card_file(
                (card_dir / "mini_bfp8.card.gguf").resolve(),
                checkpoint_dir=ckpt_rel,
                hessians_dir=None,
                experts="bfp8",
                shared_expert="q8-code",
                include_drafter=False,
                split_max_size=0,
            )
        finally:
            os.chdir(prev_cwd)

    out_resolved = args.out.resolve()
    record["card"] = {
        "bfp4_single": bfp4_single[0].resolve().relative_to(out_resolved).as_posix(),
        "bfp4_split": [p.resolve().relative_to(out_resolved).as_posix() for p in bfp4_split],
        "mxfp4_single": mxfp4_single[0].resolve().relative_to(out_resolved).as_posix(),
        "bfp8_single": bfp8_single[0].resolve().relative_to(out_resolved).as_posix(),
    }
