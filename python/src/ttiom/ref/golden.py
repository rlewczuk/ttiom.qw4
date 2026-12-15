# SPDX-License-Identifier: Apache-2.0
"""Golden safetensors reader and comparison metrics shared by refdata and tools/qwen4-teacher."""

from pathlib import Path

import torch
from safetensors import safe_open

TIE_TOL = 1e-2


def read(path: Path | str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """A golden safetensors file -> (tensors, metadata). Tensors stored as raw U8 bytes with the metadata key
    dtype.<name> come back in that torch dtype (FP8, FP4 packed in pairs, E8M0)."""
    with safe_open(str(path), framework="pt") as f:
        metadata = f.metadata() or {}
        tensors = {name: f.get_tensor(name) for name in f.keys()}
    for name, t in tensors.items():
        dtype = metadata.get(f"dtype.{name}")
        if dtype is not None:
            tensors[name] = t.view(getattr(torch, dtype))
    return tensors, metadata


def phase_key(phase: str, step: int | None) -> str:
    """A report's key of a model call: `prefill`, `decode/<kk>` or `chain/<i>`."""
    if phase == "prefill":
        return "prefill"
    if phase == "decode":
        return f"decode/{step:02d}"
    if phase == "chain":
        return f"chain/{step}"
    raise ValueError(f"unknown phase {phase!r}")


def _check(a: torch.Tensor, b: torch.Tensor):
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {tuple(a.shape)} and {tuple(b.shape)}")


def _finite_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """(a - b, b) in float64 over the entries finite in both, and whether a and b have their non-finite entries (inf,
    -inf, NaN) at the same places with the same values."""
    _check(a, b)
    a, b = a.double(), b.double()
    fa, fb = torch.isfinite(a), torch.isfinite(b)
    if fa.all() and fb.all():
        return a - b, b, True
    x, y = a[~fa], b[~fb]
    same = torch.equal(fa, fb) and bool(((x == y) | (x.isnan() & y.isnan())).all())
    both = fa & fb
    return a[both] - b[both], b[both], same


def kl(golden_logits: torch.Tensor, other_logits: torch.Tensor, *, chunk: int = 256) -> torch.Tensor:
    """KL(golden || other) per position (every dim but the last), in float64 from the logits, `chunk` rows at a
    time so that large logits need no huge float64 copy."""
    _check(golden_logits, other_logits)
    v = golden_logits.size(-1)
    g, o = golden_logits.reshape(-1, v), other_logits.reshape(-1, v)
    out = torch.empty(g.size(0), dtype=torch.float64)
    for i in range(0, g.size(0), chunk):
        lp, lq = g[i : i + chunk].double().log_softmax(-1), o[i : i + chunk].double().log_softmax(-1)
        out[i : i + chunk] = (lp.exp() * (lp - lq)).sum(-1)
    return out.view(golden_logits.shape[:-1])


def _membership(idx: torch.Tensor, n: int) -> torch.Tensor:
    """[R, n] bool: which of 0..n-1 each row of idx [R, K] holds (-1 ignored)."""
    out = torch.zeros(idx.size(0), n + 1, dtype=torch.bool)
    out.scatter_(1, torch.where(idx < 0, n, idx).long(), True)
    return out[:, :n]


def _ties(
    a: torch.Tensor, b: torch.Tensor, scores: torch.Tensor, tol: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For [R, N] membership masks a (golden) and b: per row whether the sets are equal modulo ties of scores [R, N],
    the largest |score - k-th score| over the symmetric difference (0 where the sets are equal), and the row's largest
    finite |score|."""
    k = a.sum(-1)
    kth = scores.sort(dim=-1, descending=True).values.gather(1, (k - 1).clamp(min=0).unsqueeze(1))
    diff = a ^ b
    dist = (scores.double() - kth.double()).abs()
    scale = torch.where(scores.isfinite(), scores.double().abs(), 0.0).amax(-1, keepdim=True)
    tied = (scores == kth) | (dist <= tol * scale)
    gap = torch.where(diff, dist, 0.0).nan_to_num(nan=0.0, posinf=0.0)
    return (k == b.sum(-1)) & (diff <= tied).all(-1), gap.amax(-1), scale.squeeze(-1)


def _set_rows(gold: torch.Tensor, own: torch.Tensor, scores: torch.Tensor | None, tol: float = 0.0) -> tuple:
    """Per row of two [R, N] membership masks: whether the sets differ, whether the difference is one the ties of
    scores [R, N] do not explain (every differing row without scores), and the largest |score - k-th score| of a
    differing index relative to the row's largest finite |score| (None without scores)."""
    unequal = (gold != own).any(-1)
    if scores is None:
        return unequal, unequal, None
    tied, gap, scale = _ties(gold, own, scores, tol)
    return unequal, ~tied, gap / scale.clamp(min=1e-30)
