# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced Draft-1 agreement of the MTP layer against the Backbone (docs/REFDATA.md § Qwen Teacher)."""

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from ttiom_qwen4_teacher import mtp
from ttiom_qwen4_teacher.teacher import HEAD_ROWS, Teacher, usage

CONFIDENT_MARGIN = 1.0  # Backbone float64 top-1 - top-2 logit margin in nats


def _bucket(positions: int, agreed: int) -> dict:
    return {"positions": positions, "agreed": agreed, "rate": agreed / positions if positions else None}


def _segment(teacher: Teacher, ids: Sequence[int], chunk: int) -> dict:
    """Draft 1 at row p (MTP fed layer-39 out[p] and ids[p+1]) vs Backbone argmax at row p+1."""
    n = len(ids)
    if n < 2:
        return {"all": _bucket(0, 0), "confident": _bucket(0, 0)}
    ends = [*range(chunk, n, chunk), n]
    mcache = teacher.mtp_cache()
    bb_argmax: list[torch.Tensor] = []
    bb_margin: list[torch.Tensor] = []
    draft1: list[torch.Tensor] = []
    for s, e, hidden, _, h in teacher.calls(ids, ends, streams=True):
        rows = e - s
        for lo in range(0, rows, HEAD_ROWS):
            hi = min(rows, lo + HEAD_ROWS)
            logits = teacher.logits(hidden[lo:hi])
            bb_argmax.append(mtp.draft(logits).cpu())
            two = logits.double().topk(2, dim=-1).values
            bb_margin.append((two[:, 0] - two[:, 1]).cpu())
            del logits
        fill_end = min(e, n - 1)
        if fill_end > s:
            mrows = teacher.mtp_rows(h[: fill_end - s], ids[s + 1 : fill_end + 1], mcache)
            m_n = mrows.final.size(0)
            for lo in range(0, m_n, HEAD_ROWS):
                hi = min(m_n, lo + HEAD_ROWS)
                logits = teacher.logits(mrows.final[lo:hi])
                draft1.append(mtp.draft(logits).cpu())
                del logits
            del mrows
        del hidden, h
    bb_a = torch.cat(bb_argmax)[1:]
    bb_m = torch.cat(bb_margin)[1:]
    d1 = torch.cat(draft1)
    eq = d1 == bb_a
    conf = bb_m > CONFIDENT_MARGIN
    return {
        "all": _bucket(int(eq.numel()), int(eq.sum().item())),
        "confident": _bucket(int(conf.sum().item()), int((eq & conf).sum().item())),
    }


def evaluate(
    teacher: Teacher,
    segments: Mapping[str, Sequence[int]],
    variants: Sequence[str] = mtp.HNORM,
    chunk: int = 2048,
) -> dict:
    """Run teacher-forced Draft-1 agreement for each `hnorm` variant in `variants` over `segments`."""
    if chunk < 1:
        raise ValueError(f"chunk {chunk}: need >= 1")
    for v in variants:
        if v not in mtp.HNORM:
            raise ValueError(f"hnorm {v!r}: {' or '.join(mtp.HNORM)}")
    cuda = teacher.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(teacher.device)
        torch.cuda.reset_peak_memory_stats(teacher.device)
    out: dict[str, dict] = {}
    try:
        with usage() as used:
            for variant in variants:
                teacher.configure(mtp_hnorm=variant)
                segs = {name: _segment(teacher, ids, chunk) for name, ids in segments.items()}
                tot_p = sum(s["all"]["positions"] for s in segs.values())
                tot_a = sum(s["all"]["agreed"] for s in segs.values())
                tot_cp = sum(s["confident"]["positions"] for s in segs.values())
                tot_ca = sum(s["confident"]["agreed"] for s in segs.values())
                out[variant] = {
                    "segments": segs,
                    "all": {"all": _bucket(tot_p, tot_a), "confident": _bucket(tot_cp, tot_ca)},
                }
            if cuda:
                torch.cuda.synchronize(teacher.device)
    finally:
        teacher.configure()
    peak_gpu = torch.cuda.max_memory_reserved(teacher.device) if cuda else 0
    return {
        "chunk": chunk,
        "confident_margin": CONFIDENT_MARGIN,
        "wall_seconds": round(used.wall_s, 1),
        "peak_gpu_bytes": peak_gpu,
        "peak_host_bytes": used.peak_host_bytes,
        "variants": out,
    }


def write(out: Path | str, result: Mapping) -> Path:
    """Write `out/agree.json` atomically (`agree.json.tmp` -> `os.replace`)."""
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "agree.json"
    tmp = directory / "agree.json.tmp"
    tmp.write_text(json.dumps(result, indent=1) + "\n")
    os.replace(tmp, target)
    return target
