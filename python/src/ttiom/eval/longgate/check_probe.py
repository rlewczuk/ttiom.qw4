# SPDX-License-Identifier: Apache-2.0
"""Long Gate check (e): QSA selection agreement, router top-8 flips, and GDN state drift."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ttiom import paths
from ttiom.eval.errors import RunError
from ttiom.eval.longgate import CheckResult, JobContext, JobSpec, verdicts
from ttiom.eval.runs import Run, fake_ids
from ttiom.quality import ids as ids_file

CHECK_ID = "e"
PROBE_DEPTHS: dict[str, int] = {
    "128k": 131_072,
    "256k": 262_144,
    "500k": 512_000,
}
REDUCED_DEPTHS: tuple[str, ...] = ("128k", "256k")
FULL_DEPTHS: tuple[str, ...] = ("128k", "256k", "500k")
SCORE_WINDOW = 16
PROBE_OFFSETS: tuple[int, ...] = (0, 5, 10, 15)

QSA_TOP_K = 512
QSA_PICK_PAD = 0xFFFFFFFF
ROUTER_TOP_K = 8
ROUTER_NEAR_TIE_MARGIN = verdicts.REORDERED_TOP2_MARGIN

_BF16_NEG_INF = np.uint16(0xFF80)
_BF16_POS_INF = np.uint16(0x7F80)
_BF16_SIGN_MASK = np.uint16(0x8000)
_BF16_ABS_MASK = np.uint16(0x7FFF)
_BF16_MAX_ORD = int(_BF16_POS_INF)


def _bf16_ordered_and_valid(scores_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map uint16 IEEE-754 bf16 values to sign-magnitude-ordered int32 and a valid (not -inf/NaN) mask."""
    u = np.asarray(scores_u16, dtype=np.uint16)
    if u.ndim != 1:
        raise ValueError(f"expected 1D uint16 bf16 score array, got shape {u.shape}")
    abs_bits = u & _BF16_ABS_MASK
    valid = (u != _BF16_NEG_INF) & (abs_bits <= _BF16_POS_INF)
    mag = abs_bits.astype(np.int32)
    ordered = np.where((u & _BF16_SIGN_MASK) != 0, -mag, mag)
    return ordered, valid


def _fp32_ordered_and_valid(scores_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Native float32 scores with a valid (finite or +inf, not -inf/NaN) mask."""
    arr = np.asarray(scores_f32, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"expected 1D float32 score array, got shape {arr.shape}")
    valid = ~np.isnan(arr) & ~np.isneginf(arr)
    return arr, valid


def _resolve_score_dtype(scores: np.ndarray, dtype: str | None) -> str:
    if dtype is not None:
        if dtype not in ("bf16", "fp32"):
            raise ValueError(f"unknown score dtype {dtype!r}; expected 'bf16' or 'fp32'")
        return dtype
    arr = np.asarray(scores)
    if np.issubdtype(arr.dtype, np.floating):
        return "fp32"
    if arr.dtype == np.uint16:
        return "bf16"
    raise ValueError(f"cannot infer score dtype from array dtype {arr.dtype}")


def _score_ordered_and_valid(scores: np.ndarray, dtype: str | None) -> tuple[np.ndarray, np.ndarray, str]:
    resolved = _resolve_score_dtype(scores, dtype)
    if resolved == "fp32":
        ordered, valid = _fp32_ordered_and_valid(scores)
    else:
        ordered, valid = _bf16_ordered_and_valid(scores)
    return ordered, valid, resolved


def _float32_to_bf16_bits(scores_f32: np.ndarray) -> np.ndarray:
    """Round float32 values to bf16 uint16 (nearest even), for baseline ULP diagnostics."""
    u = np.asarray(scores_f32, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def exact_top512_from_scores(scores: np.ndarray, dtype: str | None = None) -> np.ndarray:
    """Compute exact top-512 block indices from native bf16 (uint16) or fp32 scores.

    Orders by descending value with ties broken to the lower block index.
    `-inf` and NaN are excluded; if fewer than 512 valid blocks exist, remaining slots are padded with `0xFFFFFFFF`.
    """
    ordered, valid, resolved = _score_ordered_and_valid(scores, dtype)
    valid_idx = np.flatnonzero(valid).astype(np.uint64)
    if valid_idx.size == 0:
        return np.full(QSA_TOP_K, QSA_PICK_PAD, dtype=np.uint32)

    if resolved == "fp32":
        order = np.lexsort((valid_idx, -ordered[valid_idx]))
    else:
        desc_score = (_BF16_MAX_ORD - ordered[valid_idx]).astype(np.uint64)
        keys = (desc_score << np.uint64(32)) | valid_idx
        order = np.argsort(keys, kind="quicksort")
    top = valid_idx[order[:QSA_TOP_K]].astype(np.uint32)
    if top.size == QSA_TOP_K:
        return top
    out = np.full(QSA_TOP_K, QSA_PICK_PAD, dtype=np.uint32)
    out[: top.size] = top
    return out


def check_qsa_self_consistency(picks_u32: np.ndarray, scores: np.ndarray, dtype: str | None = None) -> bool:
    """Return True iff `picks_u32` is a valid exact top-512 set of native scores (any tie-break at the 512th)."""
    picks = np.asarray(picks_u32, dtype=np.uint32)
    if picks.ndim != 1 or picks.size != QSA_TOP_K:
        return False
    ordered, valid, _ = _score_ordered_and_valid(scores, dtype)
    valid_count = int(np.count_nonzero(valid))
    expected_count = min(QSA_TOP_K, valid_count)
    run_nonpad = picks[picks != QSA_PICK_PAD]
    if run_nonpad.size != expected_count:
        return False
    if expected_count == 0:
        return True
    unique_run = np.unique(run_nonpad)
    if unique_run.size != run_nonpad.size:
        return False
    if int(unique_run[-1]) >= int(ordered.size):
        return False
    if not bool(np.all(valid[unique_run])):
        return False
    if valid_count <= QSA_TOP_K:
        return True
    valid_ordered = ordered[valid]
    s_512 = np.partition(valid_ordered, valid_ordered.size - QSA_TOP_K)[-QSA_TOP_K]
    picked_scores = ordered[unique_run]
    if not bool(np.all(picked_scores >= s_512)):
        return False
    strictly_above_total = int(np.count_nonzero(valid_ordered > s_512))
    strictly_above_picked = int(np.count_nonzero(picked_scores > s_512))
    return strictly_above_picked == strictly_above_total


def compare_qsa_picks(
    run_picks_u32: np.ndarray,
    base_picks_u32: np.ndarray,
    base_scores: np.ndarray,
    base_dtype: str | None = None,
) -> dict[str, Any]:
    """Compare run vs baseline QSA picks and classify swapped keys using baseline BF16 score ULPs."""
    run_picks = np.asarray(run_picks_u32, dtype=np.uint32)
    base_picks = np.asarray(base_picks_u32, dtype=np.uint32)
    s_run = {int(x) for x in run_picks if int(x) != QSA_PICK_PAD}
    s_base = {int(x) for x in base_picks if int(x) != QSA_PICK_PAD}

    if not s_base:
        overlap = 1.0 if not s_run else 0.0
    else:
        denom = min(QSA_TOP_K, len(s_base))
        overlap = len(s_run & s_base) / float(denom)

    swapped = s_run ^ s_base
    if not swapped:
        return {"overlap": overlap, "near_tie_flips": 0, "non_near_tie_flips": 0}

    resolved = _resolve_score_dtype(base_scores, base_dtype)
    base_scores_u16 = _float32_to_bf16_bits(base_scores) if resolved == "fp32" else base_scores
    base_ordered, base_valid = _bf16_ordered_and_valid(base_scores_u16)
    valid_ordered = base_ordered[base_valid]
    if valid_ordered.size < QSA_TOP_K:
        return {"overlap": overlap, "near_tie_flips": 0, "non_near_tie_flips": len(swapped)}

    s_512 = int(np.sort(valid_ordered)[-QSA_TOP_K])
    n_scores = int(base_ordered.size)
    near_tie = 0
    non_near_tie = 0
    for k in swapped:
        if 0 <= k < n_scores and bool(base_valid[k]) and abs(int(base_ordered[k]) - s_512) <= 1:
            near_tie += 1
        else:
            non_near_tie += 1
    return {"overlap": overlap, "near_tie_flips": near_tie, "non_near_tie_flips": non_near_tie}


def _top_k_indices_f32(logits_f32: np.ndarray, k: int) -> np.ndarray:
    arr = np.asarray(logits_f32, dtype=np.float32)
    if arr.ndim != 1 or arr.size < k:
        raise ValueError(f"expected 1D float32 logits with at least {k} entries, got shape {arr.shape}")
    idx = np.arange(arr.size, dtype=np.int64)
    return np.lexsort((idx, -arr))[:k]


def compare_router_logits(run_logits_f32: np.ndarray, base_logits_f32: np.ndarray) -> dict[str, Any]:
    """Compare top-8 expert selection of router logits and classify flips by baseline 8th-9th margin."""
    run_arr = np.asarray(run_logits_f32, dtype=np.float32)
    base_arr = np.asarray(base_logits_f32, dtype=np.float32)
    if run_arr.shape != base_arr.shape:
        raise ValueError(f"router logits shape mismatch: run {run_arr.shape} != base {base_arr.shape}")

    run_order = _top_k_indices_f32(run_arr, ROUTER_TOP_K)
    base_k = min(ROUTER_TOP_K + 1, base_arr.size)
    base_order = _top_k_indices_f32(base_arr, base_k)

    run_top8 = {int(i) for i in run_order[:ROUTER_TOP_K]}
    base_top8 = {int(i) for i in base_order[:ROUTER_TOP_K]}
    base_margin = (
        float(base_arr[base_order[ROUTER_TOP_K - 1]]) - float(base_arr[base_order[ROUTER_TOP_K]])
        if base_arr.size > ROUTER_TOP_K
        else float("inf")
    )

    flipped = run_top8 != base_top8
    if not flipped:
        return {
            "flipped": False,
            "near_tie_flip": False,
            "non_near_tie_flip": False,
            "base_margin": base_margin,
        }
    is_near_tie = bool(np.isfinite(base_margin) and base_margin < ROUTER_NEAR_TIE_MARGIN)
    return {
        "flipped": True,
        "near_tie_flip": is_near_tie,
        "non_near_tie_flip": not is_near_tie,
        "base_margin": base_margin,
    }


def gdn_relative_frobenius(run_arr: np.ndarray, base_arr: np.ndarray) -> float:
    """Compute ||run - base||_F / ||base||_F (0.0 if both zero, inf if only base is zero)."""
    r = np.asarray(run_arr, dtype=np.float64)
    b = np.asarray(base_arr, dtype=np.float64)
    if r.shape != b.shape:
        raise ValueError(f"GDN tensor shape mismatch: run {r.shape} != base {b.shape}")
    diff_norm = float(np.linalg.norm((r - b).ravel()))
    base_norm = float(np.linalg.norm(b.ravel()))
    if base_norm == 0.0:
        return 0.0 if diff_norm == 0.0 else float("inf")
    return diff_norm / base_norm


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_probe_manifest(probe_dir: Path) -> dict[str, Any]:
    mpath = probe_dir / "manifest.json"
    if not mpath.is_file():
        raise ValueError(f"probe manifest not found: {mpath}")
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"probe manifest is not a JSON object: {mpath}")
    for key in ("positions", "qsa_layers", "moe_layers", "gdn_layers", "score_widths", "files"):
        if key not in doc:
            raise ValueError(f"probe manifest missing required key {key!r}: {mpath}")
    return doc


def _validate_manifest_compatibility(run_manifest: Mapping[str, Any], base_manifest: Mapping[str, Any]) -> None:
    for key in ("positions", "qsa_layers", "moe_layers", "gdn_layers", "score_widths"):
        if run_manifest.get(key) != base_manifest.get(key):
            raise ValueError(
                f"probe manifest mismatch for {key!r}: run={run_manifest.get(key)!r} != base={base_manifest.get(key)!r}"
            )


def _hash_manifest_files(probe_dir: Path, files: list[str]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for name in sorted(files):
        fpath = probe_dir / name
        if not fpath.is_file():
            raise ValueError(f"probe binary file listed in manifest not found: {fpath}")
        digests[name] = _sha256_file(fpath)
    return digests


def _read_u32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<u4")


def _read_u16(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<u2")


def _read_f32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<f4")


def _resolve_score_file(probe_dir: Path, manifest: Mapping[str, Any], layer: int, pos: int) -> tuple[Path, str, int]:
    """Resolve and validate one QSA score file from the run's own manifest files list."""
    base = f"qsa_l{layer}_p{pos}"
    files = set(manifest.get("files", []))
    candidates = [base + ".scores.bf16", base + ".scores.f32"]
    present = [name for name in candidates if name in files]
    if len(present) != 1:
        raise ValueError(
            f"probe manifest for layer {layer} pos {pos} must list exactly one score file "
            f"({', '.join(candidates)}), found {present}"
        )
    name = present[0]
    dtype = "fp32" if name.endswith(".f32") else "bf16"
    widths = manifest.get("score_widths", {})
    width = widths.get(str(pos)) if isinstance(widths, Mapping) else None
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        raise ValueError(f"probe manifest score_widths[{str(pos)!r}] must be a positive integer, got {width!r}")
    path = probe_dir / name
    if not path.is_file():
        raise ValueError(f"probe score file listed in manifest not found: {path}")
    elem_bytes = 4 if dtype == "fp32" else 2
    expected = width * elem_bytes
    size = path.stat().st_size
    if size != expected:
        raise ValueError(f"probe score file {name} has {size} bytes, expected {expected} ({width} {dtype} elements)")
    return path, dtype, width


def compare_probe_dirs(run_dir: Path, base_dir: Path | None) -> dict[str, Any]:
    """Analyze a run probe directory and (when `base_dir` is given) compare it against the baseline."""
    run_manifest = _load_probe_manifest(run_dir)
    run_file_hashes = _hash_manifest_files(run_dir, list(run_manifest["files"]))
    run_digest = _sha256_json(run_file_hashes)

    base_manifest: dict[str, Any] | None = None
    base_file_hashes: dict[str, str] | None = None
    base_digest: str | None = None
    mismatched_files: list[str] = []
    exact_equal: bool | None = None

    if base_dir is not None:
        base_manifest = _load_probe_manifest(base_dir)
        _validate_manifest_compatibility(run_manifest, base_manifest)
        base_file_hashes = _hash_manifest_files(base_dir, list(base_manifest["files"]))
        base_digest = _sha256_json(base_file_hashes)
        all_names = sorted(set(run_file_hashes) | set(base_file_hashes))
        mismatched_files = [n for n in all_names if run_file_hashes.get(n) != base_file_hashes.get(n)]
        exact_equal = not mismatched_files

    positions = [int(p) for p in run_manifest["positions"]]
    qsa_layers = [int(layer) for layer in run_manifest["qsa_layers"]]
    moe_layers = [int(layer) for layer in run_manifest["moe_layers"]]
    gdn_layers = [int(layer) for layer in run_manifest["gdn_layers"]]

    # QSA self-check and (optional) baseline comparison.
    qsa_by_layer: dict[str, Any] = {}
    all_overlaps: list[float] = []
    total_qsa_near = 0
    total_qsa_non_near = 0
    all_qsa_self_ok = True

    for layer in qsa_layers:
        by_pos: dict[str, Any] = {}
        layer_overlaps: list[float] = []
        layer_near = 0
        layer_non_near = 0
        layer_self_ok = True
        for pos in positions:
            picks_name = f"qsa_l{layer}_p{pos}.picks.u32"
            run_picks = _read_u32(run_dir / picks_name)
            run_scores_path, run_scores_dtype, _ = _resolve_score_file(run_dir, run_manifest, layer, pos)
            run_scores = _read_f32(run_scores_path) if run_scores_dtype == "fp32" else _read_u16(run_scores_path)
            self_ok = check_qsa_self_consistency(run_picks, run_scores, run_scores_dtype)
            layer_self_ok = layer_self_ok and self_ok
            all_qsa_self_ok = all_qsa_self_ok and self_ok

            pos_entry: dict[str, Any] = {"self_check_pass": self_ok}
            if base_dir is not None:
                base_picks = _read_u32(base_dir / picks_name)
                assert base_manifest is not None
                base_scores_path, base_scores_dtype, _ = _resolve_score_file(base_dir, base_manifest, layer, pos)
                base_scores = (
                    _read_f32(base_scores_path) if base_scores_dtype == "fp32" else _read_u16(base_scores_path)
                )
                cmp = compare_qsa_picks(run_picks, base_picks, base_scores, base_scores_dtype)
                pos_entry.update(cmp)
                layer_overlaps.append(float(cmp["overlap"]))
                all_overlaps.append(float(cmp["overlap"]))
                layer_near += int(cmp["near_tie_flips"])
                layer_non_near += int(cmp["non_near_tie_flips"])
            by_pos[str(pos)] = pos_entry

        total_qsa_near += layer_near
        total_qsa_non_near += layer_non_near
        qsa_by_layer[str(layer)] = {
            "by_pos": by_pos,
            "self_check_pass": layer_self_ok,
            "min_overlap": min(layer_overlaps) if layer_overlaps else None,
            "mean_overlap": float(np.mean(layer_overlaps)) if layer_overlaps else None,
            "near_tie_flips": layer_near if base_dir is not None else None,
            "non_near_tie_flips": layer_non_near if base_dir is not None else None,
        }

    # Router top-8 flips (requires baseline).
    router_by_layer: dict[str, Any] = {}
    total_router_flips = 0
    total_router_near = 0
    total_router_non_near = 0

    for layer in moe_layers:
        by_pos_r: dict[str, Any] = {}
        layer_flips = 0
        layer_near = 0
        layer_non_near = 0
        for pos in positions:
            if base_dir is not None:
                r_name = f"router_l{layer}_p{pos}.logits.f32"
                cmp_r = compare_router_logits(_read_f32(run_dir / r_name), _read_f32(base_dir / r_name))
                by_pos_r[str(pos)] = cmp_r
                if cmp_r["flipped"]:
                    layer_flips += 1
                if cmp_r["near_tie_flip"]:
                    layer_near += 1
                if cmp_r["non_near_tie_flip"]:
                    layer_non_near += 1
        total_router_flips += layer_flips
        total_router_near += layer_near
        total_router_non_near += layer_non_near
        router_by_layer[str(layer)] = {
            "by_pos": by_pos_r,
            "flips": layer_flips if base_dir is not None else None,
            "near_tie_flips": layer_near if base_dir is not None else None,
            "non_near_tie_flips": layer_non_near if base_dir is not None else None,
        }

    # GDN relative Frobenius error (requires baseline).
    gdn_by_layer: dict[str, Any] = {}
    rec_errs: list[float] = []
    conv_errs: list[float] = []

    for layer in gdn_layers:
        if base_dir is not None:
            rec_name = f"gdn_l{layer}.recurrent.f32"
            conv_name = f"gdn_l{layer}.conv.f32"
            rec_err = gdn_relative_frobenius(_read_f32(run_dir / rec_name), _read_f32(base_dir / rec_name))
            conv_err = gdn_relative_frobenius(_read_f32(run_dir / conv_name), _read_f32(base_dir / conv_name))
            rec_errs.append(rec_err)
            conv_errs.append(conv_err)
            gdn_by_layer[str(layer)] = {
                "recurrent_rel_frob": rec_err,
                "conv_rel_frob": conv_err,
            }
        else:
            gdn_by_layer[str(layer)] = {
                "recurrent_rel_frob": None,
                "conv_rel_frob": None,
            }

    return {
        "run_digest": run_digest,
        "base_digest": base_digest,
        "exact_equal": exact_equal,
        "mismatched_files": mismatched_files,
        "positions": positions,
        "qsa_self_check_pass": all_qsa_self_ok,
        "qsa": {
            "by_layer": qsa_by_layer,
            "self_check_pass": all_qsa_self_ok,
            "min_overlap": min(all_overlaps) if all_overlaps else None,
            "mean_overlap": float(np.mean(all_overlaps)) if all_overlaps else None,
            "near_tie_flips": total_qsa_near if base_dir is not None else None,
            "non_near_tie_flips": total_qsa_non_near if base_dir is not None else None,
        },
        "router": {
            "by_layer": router_by_layer,
            "flips": total_router_flips if base_dir is not None else None,
            "near_tie_flips": total_router_near if base_dir is not None else None,
            "non_near_tie_flips": total_router_non_near if base_dir is not None else None,
        },
        "gdn": {
            "by_layer": gdn_by_layer,
            "recurrent_max_rel_frob": max(rec_errs) if rec_errs else None,
            "recurrent_mean_rel_frob": float(np.mean(rec_errs)) if rec_errs else None,
            "conv_max_rel_frob": max(conv_errs) if conv_errs else None,
            "conv_mean_rel_frob": float(np.mean(conv_errs)) if conv_errs else None,
        },
    }


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        data_root = paths.data_dir().resolve()
        return str(resolved.relative_to(data_root))
    except (paths.PathNotSet, ValueError):
        return str(resolved)


def _resolve_stored_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    try:
        return paths.data_dir().resolve() / path
    except paths.PathNotSet:
        return path


def _depths_for_level(level: str) -> tuple[str, ...]:
    if level == "reduced":
        return REDUCED_DEPTHS
    if level == "full":
        return FULL_DEPTHS
    raise ValueError(f"unknown level {level!r}; expected 'reduced' or 'full'")


def _ordered_depth_labels(depths: Mapping[str, Any]) -> list[str]:
    ordered = [lbl for lbl in PROBE_DEPTHS if lbl in depths]
    for lbl in sorted(depths):
        if lbl not in ordered:
            ordered.append(lbl)
    return ordered


def _select_payload(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    for job_name in sorted(data):
        payload = data[job_name]
        if isinstance(payload, dict) and isinstance(payload.get("depths"), Mapping):
            return payload
    return None


def manifest_keys(level: str, cls: str) -> list[str]:
    """Return manifest keys required by check (e) for `level` ('reduced' or 'full')."""
    del cls
    _depths_for_level(level)
    return ["long500_ids"]


def run_job_part(ctx: JobContext, job_spec: JobSpec, run: Run) -> dict[str, Any]:
    """Execute probe capture on long500 at 128K/256K (reduced) or 128K/256K/500K (full)."""
    depth_labels = _depths_for_level(ctx.level)
    if "long500_ids" not in ctx.resolved_paths:
        raise RunError("check_probe: missing resolved manifest path for 'long500_ids'")

    segments = ids_file.read_ids(ctx.resolved_paths["long500_ids"])
    if len(segments) != 1:
        raise RunError(f"{ctx.resolved_paths['long500_ids']}: expected 1 segment, got {len(segments)}")
    raw_ids = next(iter(segments.values()))
    max_depth = max(PROBE_DEPTHS[lbl] for lbl in depth_labels)
    if len(raw_ids) < max_depth + 1:
        raise RunError(
            f"check_probe: long500_ids has {len(raw_ids)} tokens, need at least {max_depth + 1} for {ctx.level}"
        )

    send = fake_ids(raw_ids) if ctx.fake else raw_ids
    prompt_cache = bool((run.engine.ready_event or {}).get("prompt_cache"))
    depths_out: dict[str, Any] = {}

    for label in depth_labels:
        depth = PROBE_DEPTHS[label]
        start = depth - SCORE_WINDOW
        positions = [start + off for off in PROBE_OFFSETS]
        probe_dir = (ctx.job_dir / "probe" / label).resolve()
        probe_dir.mkdir(parents=True, exist_ok=True)

        if prompt_cache:
            comp = run.engine.complete(
                tokens=send[:start],
                max_tokens=1,
                temperature=0,
                cache={"history_end": start},
                id=f"probe-{label}-pre",
                timeout=run.left(),
            )
            ctx.finals.append(comp.final)

        sc = run.engine.score(
            send[: depth + 1],
            id=f"probe-{label}-score",
            timeout=run.left(),
            start=start if prompt_cache else 0,
            keep_from=start,
            probe={"positions": positions, "dir": str(probe_dir)},
        )
        ctx.finals.append(sc.final)

        depths_out[label] = {
            "depth": depth,
            "start": start if prompt_cache else 0,
            "positions": positions,
            "probe_dir": _portable_path(probe_dir),
            "manifest_path": _portable_path(probe_dir / "manifest.json"),
            "probe": sc.final.get("probe"),
            "cached_tokens": sc.final.get("cached_tokens"),
        }

    return {
        "job": job_spec.name,
        "level": ctx.level,
        "depths": depths_out,
    }


def evaluate(
    run_data: dict[str, Any],
    base_data: dict[str, Any] | None,
    level: str,
    cls: str,
) -> CheckResult:
    """Evaluate check (e) probe dumps against baseline and verify exact host QSA top-512 self-consistency."""
    del level
    run_payload = _select_payload(run_data)
    base_payload = _select_payload(base_data)

    run_depths: dict[str, Any] = dict((run_payload or {}).get("depths") or {})
    base_depths: dict[str, Any] = dict((base_payload or {}).get("depths") or {})

    by_depth_metrics: dict[str, Any] = {}
    exact_digests: dict[str, Any] = {}
    budget: list[dict[str, Any]] = []
    qsa_non_near_by_depth: dict[str, int] = {}
    router_non_near_by_depth: dict[str, int] = {}
    qsa_self_check_by_depth: dict[str, bool] = {}

    for label in _ordered_depth_labels(run_depths):
        rd = run_depths[label]
        bd = base_depths.get(label)
        run_probe_dir = _resolve_stored_path(rd["probe_dir"])
        base_probe_dir = _resolve_stored_path(bd["probe_dir"]) if bd and bd.get("probe_dir") else None

        try:
            cmp = compare_probe_dirs(run_probe_dir, base_probe_dir)
        except ValueError as exc:
            raise RunError(f"check_probe ({label}): {exc}") from exc

        self_ok = bool(cmp["qsa_self_check_pass"])
        qsa_self_check_by_depth[label] = self_ok
        budget.append(
            {
                "rule": "probe.qsa_self_check",
                "depth": label,
                "value": self_ok,
                "bound": "== true",
                "pass": self_ok,
            }
        )
        exact_digests[f"{label}.files"] = {
            "run": cmp["run_digest"],
            "baseline": cmp["base_digest"],
            "depth": label,
        }

        if base_probe_dir is not None:
            qsa_non_near_by_depth[label] = int(cmp["qsa"]["non_near_tie_flips"])
            router_non_near_by_depth[label] = int(cmp["router"]["non_near_tie_flips"])

        by_depth_metrics[label] = {
            "depth": rd.get("depth"),
            "positions": cmp["positions"],
            "exact_equal": cmp["exact_equal"],
            "mismatched_files": cmp["mismatched_files"],
            "qsa_self_check_pass": self_ok,
            "qsa": cmp["qsa"],
            "router": cmp["router"],
            "gdn": cmp["gdn"],
        }

    return CheckResult(
        check_id=CHECK_ID,
        metrics={"by_depth": by_depth_metrics},
        budget=budget,
        exact_digests=exact_digests,
        reordered_data={
            "qsa_non_near_tie_flips": qsa_non_near_by_depth,
            "router_non_near_tie_flips": router_non_near_by_depth,
        },
        numeric_data={"qsa_self_check": qsa_self_check_by_depth},
    )
