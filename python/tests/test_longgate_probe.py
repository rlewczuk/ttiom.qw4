# SPDX-License-Identifier: Apache-2.0
"""Tests for Long Gate check (e): QSA selection agreement, router flips, GDN drift, and verdicts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ttiom.eval.longgate import check_probe

QSA_PICK_PAD = 0xFFFFFFFF


def _f32_to_bf16_u16(values: np.ndarray) -> np.ndarray:
    """Convert float32 array to IEEE 754 bf16 uint16 (truncation, exact for clean test literals)."""
    u32 = np.asarray(values, dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype(np.uint16)


def _write_probe_dir(
    probe_dir: Path,
    *,
    positions: list[int],
    qsa_layers: list[int],
    moe_layers: list[int],
    gdn_layers: list[int],
    qsa_picks: dict[tuple[int, int], np.ndarray],
    qsa_scores: dict[tuple[int, int], np.ndarray],
    router_logits: dict[tuple[int, int], np.ndarray],
    gdn_recurrent: dict[int, np.ndarray],
    gdn_conv: dict[int, np.ndarray],
) -> Path:
    probe_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    score_widths: dict[str, int] = {}

    for layer in qsa_layers:
        for pos in positions:
            picks = np.asarray(qsa_picks[(layer, pos)], dtype="<u4")
            scores_in = np.asarray(qsa_scores[(layer, pos)])
            if np.issubdtype(scores_in.dtype, np.floating):
                scores = scores_in.astype("<f4")
                s_suffix = ".scores.f32"
            else:
                scores = scores_in.astype("<u2")
                s_suffix = ".scores.bf16"
            p_name = f"qsa_l{layer}_p{pos}.picks.u32"
            s_name = f"qsa_l{layer}_p{pos}{s_suffix}"
            (probe_dir / p_name).write_bytes(picks.tobytes())
            (probe_dir / s_name).write_bytes(scores.tobytes())
            files.extend([p_name, s_name])
            score_widths[str(pos)] = int(scores.size)

    for layer in moe_layers:
        for pos in positions:
            logits = np.asarray(router_logits[(layer, pos)], dtype="<f4")
            r_name = f"router_l{layer}_p{pos}.logits.f32"
            (probe_dir / r_name).write_bytes(logits.tobytes())
            files.append(r_name)

    for layer in gdn_layers:
        rec = np.asarray(gdn_recurrent[layer], dtype="<f4")
        conv = np.asarray(gdn_conv[layer], dtype="<f4")
        rec_name = f"gdn_l{layer}.recurrent.f32"
        conv_name = f"gdn_l{layer}.conv.f32"
        (probe_dir / rec_name).write_bytes(rec.tobytes())
        (probe_dir / conv_name).write_bytes(conv.tobytes())
        files.extend([rec_name, conv_name])

    manifest = {
        "version": 1,
        "positions": list(positions),
        "qsa_layers": sorted(qsa_layers),
        "moe_layers": sorted(moe_layers),
        "gdn_layers": sorted(gdn_layers),
        "score_widths": score_widths,
        "files": sorted(files),
    }
    (probe_dir / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    return probe_dir


def _make_standard_scores(n_blocks: int = 600) -> np.ndarray:
    """Create n_blocks bf16 scores where blocks 0..511 have strictly larger scores than 512..n-1."""
    # Use positive bf16 codes above 0x3F80 (1.0): 0x4200 + (n_blocks - 1 - i) gives strictly decreasing unique bf16.
    return np.array([0x4200 + (n_blocks - 1 - i) for i in range(n_blocks)], dtype=np.uint16)


def test_exact_top512_tie_breaking_neg_inf_and_signed_zero():
    # 520 blocks:
    # - blocks 0..509: high unique scores
    # - blocks 510..515: all tied at +0.0 (0x0000) and -0.0 (0x8000); lower indices 510, 511 must win!
    # - blocks 516..519: -inf (0xFF80) and NaN (0x7FC0) must be excluded.
    scores = np.empty(520, dtype=np.uint16)
    for i in range(510):
        scores[i] = 0x4500 - i
    scores[510] = 0x8000  # -0.0
    scores[511] = 0x0000  # +0.0
    scores[512] = 0x0000  # +0.0
    scores[513] = 0x8000  # -0.0
    scores[514] = 0x0000
    scores[515] = 0x8000
    scores[516] = 0xFF80  # -inf
    scores[517] = 0x7FC0  # NaN
    scores[518] = 0xFF80  # -inf
    scores[519] = 0x8001  # negative subnormal (< 0.0)

    top = check_probe.exact_top512_from_scores(scores)
    assert top.dtype == np.uint32
    assert top.shape == (512,)
    assert list(top) == list(range(512))

    # Fewer than 512 non-(-inf) blocks -> padded with 0xFFFFFFFF.
    small = np.array([0x3F80, 0xFF80, 0x4000, 0x4000], dtype=np.uint16)  # 1.0, -inf, 2.0, 2.0
    top_small = check_probe.exact_top512_from_scores(small)
    assert list(top_small[:3]) == [2, 3, 0]
    assert np.all(top_small[3:] == QSA_PICK_PAD)


def test_qsa_self_consistency_checks_exact_set_duplicates_and_invalid():
    scores = _make_standard_scores(600)
    expected = check_probe.exact_top512_from_scores(scores)

    # Exact match (even in reversed order) passes.
    assert check_probe.check_qsa_self_consistency(expected, scores) is True
    assert check_probe.check_qsa_self_consistency(expected[::-1].copy(), scores) is True

    # Replacing block 511 with block 512 fails.
    wrong = expected.copy()
    wrong[511] = 512
    assert check_probe.check_qsa_self_consistency(wrong, scores) is False

    # Duplicate pick fails.
    dup = expected.copy()
    dup[511] = dup[0]
    assert check_probe.check_qsa_self_consistency(dup, scores) is False

    # Out-of-range pick fails.
    oob = expected.copy()
    oob[511] = 999
    assert check_probe.check_qsa_self_consistency(oob, scores) is False


def test_qsa_self_consistency_tie_set_and_edge_cases():
    # 520 blocks:
    # - blocks 0..509: strictly above s_512 (0x4500 down to 0x4500 - 509)
    # - blocks 510..515: tied at s_512 = 0x4108 (6 blocks for 2 remaining slots)
    # - block 516: strictly below s_512 (0x4107)
    # - block 517: -inf (0xFF80)
    # - block 518: NaN (0x7FC0)
    # - block 519: negative finite (0xBF80 = -1.0)
    scores = np.empty(520, dtype=np.uint16)
    for i in range(510):
        scores[i] = 0x4500 - i
    for i in range(510, 516):
        scores[i] = 0x4108
    scores[516] = 0x4107
    scores[517] = 0xFF80  # -inf
    scores[518] = 0x7FC0  # NaN
    scores[519] = 0xBF80  # -1.0

    # Non-lowest-index tie-set (514, 515 instead of 510, 511) must be accepted.
    picks_alt_tie = np.array([*range(510), 514, 515], dtype=np.uint32)
    assert check_probe.check_qsa_self_consistency(picks_alt_tie, scores) is True

    # +0.0 (0x0000) and -0.0 (0x8000) tied at s_512 must be treated as equal.
    scores_zero_tie = scores.copy()
    scores_zero_tie[510] = 0x0000  # +0.0
    scores_zero_tie[511] = 0x8000  # -0.0
    scores_zero_tie[512] = 0x8000  # -0.0
    scores_zero_tie[513] = 0x0000  # +0.0
    scores_zero_tie[514] = 0x8000  # -0.0
    scores_zero_tie[515] = 0x0000  # +0.0
    scores_zero_tie[516] = 0x8001  # negative subnormal (< 0.0)
    picks_zero_alt = np.array([*range(510), 512, 515], dtype=np.uint32)
    assert check_probe.check_qsa_self_consistency(picks_zero_alt, scores_zero_tie) is True

    # Omitting a block strictly above s_512 (even if replaced by a tie block at s_512) must fail.
    omitted_high = np.array([*range(1, 510), 510, 511, 512], dtype=np.uint32)
    assert check_probe.check_qsa_self_consistency(omitted_high, scores) is False

    # Picking a block strictly below s_512 must fail.
    picked_low = np.array([*range(510), 510, 516], dtype=np.uint32)
    assert check_probe.check_qsa_self_consistency(picked_low, scores) is False

    # Picking -inf or NaN must fail.
    picked_neg_inf = np.array([*range(510), 510, 517], dtype=np.uint32)
    assert check_probe.check_qsa_self_consistency(picked_neg_inf, scores) is False
    picked_nan = np.array([*range(510), 510, 518], dtype=np.uint32)
    assert check_probe.check_qsa_self_consistency(picked_nan, scores) is False

    # Wrong shape or length must fail.
    assert check_probe.check_qsa_self_consistency(picks_alt_tie[:511], scores) is False
    assert check_probe.check_qsa_self_consistency(picks_alt_tie.reshape(1, 512), scores) is False

    # valid_count <= 512: all valid blocks must be picked, padded with 0xFFFFFFFF.
    small_scores = np.array([0x3F80, 0xFF80, 0x4000, 0x7FC0, 0x4000], dtype=np.uint16)  # valid: 0, 2, 4
    small_picks = np.full(512, QSA_PICK_PAD, dtype=np.uint32)
    small_picks[:3] = [4, 0, 2]
    assert check_probe.check_qsa_self_consistency(small_picks, small_scores) is True

    small_wrong_invalid = small_picks.copy()
    small_wrong_invalid[2] = 1  # -inf
    assert check_probe.check_qsa_self_consistency(small_wrong_invalid, small_scores) is False

    small_wrong_count = small_picks.copy()
    small_wrong_count[2] = QSA_PICK_PAD
    assert check_probe.check_qsa_self_consistency(small_wrong_count, small_scores) is False

    # 0 valid blocks: all-pad passes, any non-pad fails.
    no_valid_scores = np.array([0xFF80, 0x7FC0], dtype=np.uint16)
    all_pad = np.full(512, QSA_PICK_PAD, dtype=np.uint32)
    assert check_probe.check_qsa_self_consistency(all_pad, no_valid_scores) is True
    one_pick = all_pad.copy()
    one_pick[0] = 0
    assert check_probe.check_qsa_self_consistency(one_pick, no_valid_scores) is False


def test_compare_qsa_picks_overlap_and_near_tie_ulp_classification():
    # Base scores: blocks 0..510 strictly above s_512 = 0x4000 (2.0).
    # Block 511 has s_512 = 0x4000.
    # Block 512 has s_512 - 1 ulp = 0x3FFF (near-tie).
    # Block 513 has s_512 - 2 ulp = 0x3FFE (non-near-tie).
    base_scores = np.empty(520, dtype=np.uint16)
    for i in range(511):
        base_scores[i] = 0x4500 - i
    base_scores[511] = 0x4000
    base_scores[512] = 0x3FFF
    base_scores[513] = 0x3FFE
    for i in range(514, 520):
        base_scores[i] = 0x3F00 - (i - 514)

    base_picks = check_probe.exact_top512_from_scores(base_scores)

    # Identical picks -> overlap 1.0, 0 flips.
    same = check_probe.compare_qsa_picks(base_picks, base_picks, base_scores)
    assert same["overlap"] == pytest.approx(1.0)
    assert same["near_tie_flips"] == 0
    assert same["non_near_tie_flips"] == 0

    # Swap 511 <-> 512 (within 1 bf16 ulp of s_512) -> near-tie only.
    near_picks = base_picks.copy()
    near_picks[511] = 512
    near = check_probe.compare_qsa_picks(near_picks, base_picks, base_scores)
    assert near["overlap"] == pytest.approx(511 / 512)
    assert near["near_tie_flips"] == 2
    assert near["non_near_tie_flips"] == 0

    # Swap 511 <-> 513 (> 1 bf16 ulp from s_512) -> non-near-tie flip.
    far_picks = base_picks.copy()
    far_picks[511] = 513
    far = check_probe.compare_qsa_picks(far_picks, base_picks, base_scores)
    assert far["overlap"] == pytest.approx(511 / 512)
    assert far["non_near_tie_flips"] >= 1


def _rank512_fp32_tie_pair_scores() -> np.ndarray:
    """520 FP32 scores where block 511 (2.0 + 1e-4) beats block 512 (2.0) in FP32 but ties in BF16."""
    scores = np.empty(520, dtype=np.float32)
    for i in range(511):
        scores[i] = 1000.0 - float(i)
    scores[511] = 2.0 + 1e-4
    scores[512] = 2.0
    scores[513] = -np.inf
    scores[514] = np.nan
    scores[515] = -np.inf
    scores[516] = 0.5
    scores[517] = 0.25
    scores[518] = -1.0
    scores[519] = 0.125
    return scores


def test_exact_top512_fp32_native_precision_and_cutoff_tie_set():
    scores = _rank512_fp32_tie_pair_scores()
    top = check_probe.exact_top512_from_scores(scores, "fp32")
    assert top.dtype == np.uint32
    assert list(top) == [*range(511), 511]

    picks_true = np.array([*range(511), 511], dtype=np.uint32)
    picks_wrong = np.array([*range(511), 512], dtype=np.uint32)
    assert check_probe.check_qsa_self_consistency(picks_true, scores, "fp32") is True
    assert check_probe.check_qsa_self_consistency(picks_wrong, scores, "fp32") is False

    # In BF16 the pair is tied at the cutoff: both choices are valid there.
    bf16_bits = _f32_to_bf16_u16(scores)
    assert check_probe.check_qsa_self_consistency(picks_true, bf16_bits, "bf16") is True
    assert check_probe.check_qsa_self_consistency(picks_wrong, bf16_bits, "bf16") is True
    assert list(check_probe.exact_top512_from_scores(bf16_bits, "bf16")) == list(top)

    # -inf and NaN excluded; fewer than 512 valid blocks pad with 0xFFFFFFFF.
    small = np.array([1.0, -np.inf, 2.0, np.nan, 2.0], dtype=np.float32)
    top_small = check_probe.exact_top512_from_scores(small, "fp32")
    assert list(top_small[:3]) == [2, 4, 0]
    assert np.all(top_small[3:] == QSA_PICK_PAD)

    # All-equal FP32 scores: any 512 unique valid picks pass; a duplicate fails.
    flat = np.ones(520, dtype=np.float32)
    any_picks = np.arange(512, dtype=np.uint32)
    assert check_probe.check_qsa_self_consistency(any_picks, flat, "fp32") is True
    duplicate = any_picks.copy()
    duplicate[511] = 0
    assert check_probe.check_qsa_self_consistency(duplicate, flat, "fp32") is False


def test_compare_probe_dirs_fp32_run_against_bf16_baseline_and_rank512_tie_pair(tmp_path: Path):
    scores_f32 = _rank512_fp32_tie_pair_scores()
    scores_bf16 = _f32_to_bf16_u16(scores_f32)
    picks_fp32 = np.array([*range(511), 511], dtype=np.uint32)  # true FP32 winner
    picks_bf16 = np.array([*range(511), 512], dtype=np.uint32)  # valid under the BF16 tie
    logits = np.arange(16, 0, -1, dtype="<f4")
    rec = np.array([3.0, 4.0], dtype="<f4")
    conv = np.array([6.0, 8.0], dtype="<f4")
    positions = [100, 105]

    base_dir = _write_probe_dir(
        tmp_path / "base",
        positions=positions,
        qsa_layers=[3],
        moe_layers=[0],
        gdn_layers=[0],
        qsa_picks={(3, p): picks_bf16 for p in positions},
        qsa_scores={(3, p): scores_bf16 for p in positions},
        router_logits={(0, p): logits for p in positions},
        gdn_recurrent={0: rec},
        gdn_conv={0: conv},
    )
    run_dir = _write_probe_dir(
        tmp_path / "run",
        positions=positions,
        qsa_layers=[3],
        moe_layers=[0],
        gdn_layers=[0],
        qsa_picks={(3, p): picks_fp32 for p in positions},
        qsa_scores={(3, p): scores_f32 for p in positions},
        router_logits={(0, p): logits for p in positions},
        gdn_recurrent={0: rec},
        gdn_conv={0: conv},
    )

    res = check_probe.compare_probe_dirs(run_dir, base_dir)
    assert res["qsa_self_check_pass"] is True
    assert res["exact_equal"] is False
    assert "qsa_l3_p100.scores.f32" in res["mismatched_files"]
    assert "qsa_l3_p100.scores.bf16" in res["mismatched_files"]
    assert res["qsa"]["mean_overlap"] == pytest.approx(511 / 512)
    pos100 = res["qsa"]["by_layer"]["3"]["by_pos"]["100"]
    assert pos100["self_check_pass"] is True
    assert pos100["near_tie_flips"] == 2
    assert pos100["non_near_tie_flips"] == 0

    from ttiom.eval.longgate import verdicts

    run_data = {"job": {"job": "run", "depths": {"128k": {"depth": 131_072, "probe_dir": str(run_dir)}}}}
    base_data = {"job": {"job": "base", "depths": {"128k": {"depth": 131_072, "probe_dir": str(base_dir)}}}}
    res_eval = check_probe.evaluate(run_data, base_data, "reduced", "numeric")
    verdict, _ = verdicts.evaluate_verdict("numeric", {"e": res_eval})
    assert verdict == "pass"

    # Wrong FP32 pick (the BF16 tie partner) fails native self-check and Numeric.
    bad_dir = _write_probe_dir(
        tmp_path / "run_wrong",
        positions=positions,
        qsa_layers=[3],
        moe_layers=[0],
        gdn_layers=[0],
        qsa_picks={(3, p): picks_bf16 for p in positions},
        qsa_scores={(3, p): scores_f32 for p in positions},
        router_logits={(0, p): logits for p in positions},
        gdn_recurrent={0: rec},
        gdn_conv={0: conv},
    )
    bad_run_data = {"job": {"job": "run", "depths": {"128k": {"depth": 131_072, "probe_dir": str(bad_dir)}}}}
    res_bad = check_probe.evaluate(bad_run_data, base_data, "reduced", "numeric")
    verdict_bad, rows_bad = verdicts.evaluate_verdict("numeric", {"e": res_bad})
    assert verdict_bad == "fail"
    assert [r["rule"] for r in rows_bad if not r["pass"]] == ["numeric.e.qsa_self_check"]


def test_resolve_score_file_validation_errors(tmp_path: Path):
    scores = _f32_to_bf16_u16(_rank512_fp32_tie_pair_scores())
    picks = check_probe.exact_top512_from_scores(scores, "bf16")
    logits = np.arange(16, 0, -1, dtype="<f4")
    rec = np.array([3.0, 4.0], dtype="<f4")
    conv = np.array([6.0, 8.0], dtype="<f4")
    kwargs: dict[str, Any] = {
        "positions": [100],
        "qsa_layers": [3],
        "moe_layers": [0],
        "gdn_layers": [0],
        "qsa_picks": {(3, 100): picks},
        "qsa_scores": {(3, 100): scores},
        "router_logits": {(0, 100): logits},
        "gdn_recurrent": {0: rec},
        "gdn_conv": {0: conv},
    }
    base = _write_probe_dir(tmp_path / "base", **kwargs)

    # Truncated score file (size mismatch).
    trunc = _write_probe_dir(tmp_path / "trunc", **kwargs)
    (trunc / "qsa_l3_p100.scores.bf16").write_bytes((trunc / "qsa_l3_p100.scores.bf16").read_bytes()[:-2])
    with pytest.raises(ValueError, match="bytes, expected"):
        check_probe.compare_probe_dirs(trunc, base)

    # Missing score file in manifest files list (neither format listed).
    missing = _write_probe_dir(tmp_path / "missing", **kwargs)
    mpath = missing / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["files"] = [n for n in manifest["files"] if not n.startswith("qsa_l3_p100.scores.")]
    mpath.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one score file"):
        check_probe.compare_probe_dirs(missing, base)

    # Both score formats listed for one layer/position.
    both = _write_probe_dir(tmp_path / "both", **kwargs)
    (both / "qsa_l3_p100.scores.f32").write_bytes(np.zeros(520, dtype="<f4").tobytes())
    mpath = both / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["files"] = sorted([*manifest["files"], "qsa_l3_p100.scores.f32"])
    mpath.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one score file"):
        check_probe.compare_probe_dirs(both, base)

    # Missing score_widths entry.
    no_width = _write_probe_dir(tmp_path / "no_width", **kwargs)
    mpath = no_width / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["score_widths"] = {}
    mpath.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="score_widths"):
        check_probe.compare_probe_dirs(no_width, base)


def test_compare_router_logits_near_tie_boundary_and_tie_breaking():
    # 16 experts; top-8 are experts 0..7.
    base = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.9995, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype="<f4")
    # Identical -> no flip.
    same = check_probe.compare_router_logits(base, base)
    assert same["flipped"] is False
    assert same["near_tie_flip"] is False
    assert same["non_near_tie_flip"] is False

    # Flip with baseline 8th-9th margin = 0.0005 < 1e-3 -> near-tie.
    run_near = base.copy()
    run_near[7], run_near[8] = 2.9995, 3.0
    near = check_probe.compare_router_logits(run_near, base)
    assert near["flipped"] is True
    assert near["near_tie_flip"] is True
    assert near["non_near_tie_flip"] is False
    assert near["base_margin"] == pytest.approx(0.0005, abs=1e-5)

    # Flip with baseline 8th-9th margin >= 1e-3 -> non-near-tie.
    # Use 0.001 vs 0.0 (float32(0.001) = 0.0010000000475 >= 1e-3, avoiding float32(3.001)-3.0 < 1e-3 rounding).
    base_non_near = np.array(
        [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 0.001, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0],
        dtype="<f4",
    )
    run_non_near = base_non_near.copy()
    run_non_near[7], run_non_near[8] = 0.0, 0.001
    non_near = check_probe.compare_router_logits(run_non_near, base_non_near)
    assert non_near["flipped"] is True
    assert non_near["near_tie_flip"] is False
    assert non_near["non_near_tie_flip"] is True

    # Exact tie at 8th/9th: lower index (7) wins over (8).
    tied = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 3.0, 1.0], dtype="<f4")
    assert check_probe.compare_router_logits(tied, tied)["flipped"] is False


def test_gdn_relative_frobenius_analytic_and_zero_cases():
    base = np.array([3.0, 4.0], dtype="<f4")  # norm = 5.0
    run = np.array([3.0, 5.0], dtype="<f4")  # diff norm = 1.0 -> rel = 0.2
    assert check_probe.gdn_relative_frobenius(run, base) == pytest.approx(0.2)
    assert check_probe.gdn_relative_frobenius(base, base) == pytest.approx(0.0)

    zeros = np.zeros(4, dtype="<f4")
    nonzero = np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4")
    assert check_probe.gdn_relative_frobenius(zeros, zeros) == 0.0
    assert check_probe.gdn_relative_frobenius(nonzero, zeros) == float("inf")


def test_compare_probe_dirs_identical_and_manifest_mismatch(tmp_path: Path):
    scores = _make_standard_scores(520)
    picks = check_probe.exact_top512_from_scores(scores)
    logits = np.arange(16, 0, -1, dtype="<f4")
    rec = np.array([3.0, 4.0], dtype="<f4")
    conv = np.array([6.0, 8.0], dtype="<f4")

    common: dict[str, Any] = {
        "positions": [100, 105],
        "qsa_layers": [3],
        "moe_layers": [0, 3],
        "gdn_layers": [0],
        "qsa_picks": {(3, 100): picks, (3, 105): picks},
        "qsa_scores": {(3, 100): scores, (3, 105): scores},
        "router_logits": {(0, 100): logits, (0, 105): logits, (3, 100): logits, (3, 105): logits},
        "gdn_recurrent": {0: rec},
        "gdn_conv": {0: conv},
    }
    base_dir = _write_probe_dir(tmp_path / "base", **common)
    run_dir = _write_probe_dir(tmp_path / "run", **common)

    res = check_probe.compare_probe_dirs(run_dir, base_dir)
    assert res["exact_equal"] is True
    assert res["mismatched_files"] == []
    assert res["qsa_self_check_pass"] is True
    assert res["qsa"]["min_overlap"] == pytest.approx(1.0)
    assert res["qsa"]["mean_overlap"] == pytest.approx(1.0)
    assert res["qsa"]["near_tie_flips"] == 0
    assert res["qsa"]["non_near_tie_flips"] == 0
    assert res["router"]["flips"] == 0
    assert res["router"]["non_near_tie_flips"] == 0
    assert res["gdn"]["recurrent_max_rel_frob"] == pytest.approx(0.0)
    assert res["gdn"]["conv_max_rel_frob"] == pytest.approx(0.0)

    # Manifest mismatch raises ValueError.
    bad_dir = _write_probe_dir(
        tmp_path / "bad_manifest",
        **{
            **common,
            "positions": [100, 106],
            "qsa_picks": {(3, 100): picks, (3, 106): picks},
            "qsa_scores": {(3, 100): scores, (3, 106): scores},
            "router_logits": {(0, 100): logits, (0, 106): logits, (3, 100): logits, (3, 106): logits},
        },
    )
    with pytest.raises(ValueError, match="manifest"):
        check_probe.compare_probe_dirs(bad_dir, base_dir)


def test_verdict_numeric_enforces_qsa_self_check_only():
    from ttiom.eval.longgate import CheckResult, verdicts

    # Passing self-check with unbudgeted drift metrics & budget rows -> numeric passes.
    res_pass = CheckResult(
        "e",
        {"by_depth": {"128k": {"qsa_overlap": 0.5, "gdn_rel_frob": 9.0}}},
        budget=[{"rule": "probe.qsa_overlap", "depth": "128k", "value": 0.5, "bound": "n/a", "pass": False}],
        numeric_data={"qsa_self_check": {"128k": True, "256k": True}},
    )
    verdict, rows = verdicts.evaluate_verdict("numeric", {"e": res_pass})
    assert verdict == "pass"
    assert [r["rule"] for r in rows] == ["numeric.e.qsa_self_check", "numeric.e.qsa_self_check"]
    assert all(r["pass"] is True for r in rows)

    # Failing self-check at one depth -> numeric fails on numeric.e.qsa_self_check.
    res_fail = CheckResult(
        "e",
        {},
        numeric_data={"qsa_self_check": {"128k": True, "256k": False}},
    )
    verdict, rows = verdicts.evaluate_verdict("numeric", {"e": res_fail})
    assert verdict == "fail"
    failing = [r for r in rows if not r["pass"]]
    assert len(failing) == 1
    assert failing[0]["rule"] == "numeric.e.qsa_self_check"
    assert failing[0]["depth"] == "256k"


def _make_probe_scenario(
    tmp_path: Path,
    *,
    run_scores_override: np.ndarray | None = None,
    run_picks_override: np.ndarray | None = None,
    base_scores_override: np.ndarray | None = None,
    base_logits_override: np.ndarray | None = None,
    run_logits_override: np.ndarray | None = None,
    run_rec_override: np.ndarray | None = None,
    run_conv_override: np.ndarray | None = None,
    flip_one_byte_file: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    base_scores = _make_standard_scores(520) if base_scores_override is None else base_scores_override
    base_picks = check_probe.exact_top512_from_scores(base_scores)
    run_scores = base_scores.copy() if run_scores_override is None else run_scores_override
    run_picks = check_probe.exact_top512_from_scores(run_scores) if run_picks_override is None else run_picks_override

    base_logits = (
        np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype="<f4")
        if base_logits_override is None
        else base_logits_override
    )
    run_logits = base_logits.copy() if run_logits_override is None else run_logits_override

    base_rec = np.array([3.0, 4.0], dtype="<f4")
    base_conv = np.array([6.0, 8.0], dtype="<f4")
    run_rec = base_rec.copy() if run_rec_override is None else run_rec_override
    run_conv = base_conv.copy() if run_conv_override is None else run_conv_override

    base_dir = _write_probe_dir(
        tmp_path / "base" / "128k",
        positions=[131_056, 131_061],
        qsa_layers=[3, 7],
        moe_layers=[0, 3],
        gdn_layers=[0, 1],
        qsa_picks={
            (3, 131_056): base_picks,
            (3, 131_061): base_picks,
            (7, 131_056): base_picks,
            (7, 131_061): base_picks,
        },
        qsa_scores={
            (3, 131_056): base_scores,
            (3, 131_061): base_scores,
            (7, 131_056): base_scores,
            (7, 131_061): base_scores,
        },
        router_logits={
            (0, 131_056): base_logits,
            (0, 131_061): base_logits,
            (3, 131_056): base_logits,
            (3, 131_061): base_logits,
        },
        gdn_recurrent={0: base_rec, 1: base_rec},
        gdn_conv={0: base_conv, 1: base_conv},
    )
    run_dir = _write_probe_dir(
        tmp_path / "run" / "128k",
        positions=[131_056, 131_061],
        qsa_layers=[3, 7],
        moe_layers=[0, 3],
        gdn_layers=[0, 1],
        qsa_picks={
            (3, 131_056): run_picks,
            (3, 131_061): base_picks,
            (7, 131_056): base_picks,
            (7, 131_061): base_picks,
        },
        qsa_scores={
            (3, 131_056): run_scores,
            (3, 131_061): base_scores,
            (7, 131_056): base_scores,
            (7, 131_061): base_scores,
        },
        router_logits={
            (0, 131_056): run_logits,
            (0, 131_061): base_logits,
            (3, 131_056): base_logits,
            (3, 131_061): base_logits,
        },
        gdn_recurrent={0: run_rec, 1: base_rec},
        gdn_conv={0: run_conv, 1: base_conv},
    )

    if flip_one_byte_file is not None:
        fpath = run_dir / flip_one_byte_file
        raw = bytearray(fpath.read_bytes())
        raw[0] ^= 0x01
        fpath.write_bytes(bytes(raw))

    run_payload = {
        "reduced-long": {"job": "reduced-long", "depths": {"128k": {"depth": 131_072, "probe_dir": str(run_dir)}}}
    }
    base_payload = {
        "full-long": {"job": "full-long", "depths": {"128k": {"depth": 131_072, "probe_dir": str(base_dir)}}}
    }
    return run_payload, base_payload


def test_plugin_contract_registration_and_manifest_keys():
    from ttiom.eval import longgate

    assert check_probe.CHECK_ID == "e"
    assert isinstance(check_probe, longgate.CheckPlugin)
    loaded = longgate.load_builtin_checks()
    assert loaded["e"] is check_probe
    assert check_probe.manifest_keys("reduced", "exact") == ["long500_ids"]
    assert check_probe.manifest_keys("full", "numeric") == ["long500_ids"]
    with pytest.raises(ValueError, match="level"):
        check_probe.manifest_keys("bogus", "exact")


def test_evaluate_verdicts_all_acceptance_scenarios(tmp_path: Path):
    from ttiom.eval.longgate import verdicts

    # 1. Identical probe files -> exact, reordered, numeric all pass.
    run_data, base_data = _make_probe_scenario(tmp_path / "identical")
    for cls in ("exact", "reordered", "numeric"):
        res = check_probe.evaluate(run_data, base_data, "reduced", cls)
        verdict, _ = verdicts.evaluate_verdict(cls, {"e": res})
        assert verdict == "pass", cls
        d128 = res.metrics["by_depth"]["128k"]
        assert d128["qsa"]["min_overlap"] == pytest.approx(1.0)
        assert d128["qsa"]["mean_overlap"] == pytest.approx(1.0)
        assert d128["router"]["flips"] == 0
        assert d128["gdn"]["recurrent_max_rel_frob"] == pytest.approx(0.0)
        assert d128["gdn"]["conv_max_rel_frob"] == pytest.approx(0.0)
        # Verify per-layer structure required for summary.json checks["e"].
        assert "3" in d128["qsa"]["by_layer"] and "7" in d128["qsa"]["by_layer"]
        assert "0" in d128["router"]["by_layer"] and "3" in d128["router"]["by_layer"]
        assert "0" in d128["gdn"]["by_layer"] and "1" in d128["gdn"]["by_layer"]

    # 2. Single-byte diff in a binary probe file -> exact fails.
    run_data, base_data = _make_probe_scenario(tmp_path / "one_byte", flip_one_byte_file="gdn_l0.conv.f32")
    res = check_probe.evaluate(run_data, base_data, "reduced", "exact")
    verdict, rows = verdicts.evaluate_verdict("exact", {"e": res})
    assert verdict == "fail"
    assert any(not r["pass"] and r["rule"] == "exact.e.128k.files" for r in rows)
    assert res.metrics["by_depth"]["128k"]["mismatched_files"] == ["gdn_l0.conv.f32"]

    # 3. QSA near-tie swap (within 1 bf16 ulp of s_512) -> reordered passes.
    base_scores = np.empty(520, dtype=np.uint16)
    for i in range(511):
        base_scores[i] = 0x4500 - i
    base_scores[511] = 0x4000
    base_scores[512] = 0x3FFF  # 1 bf16 ulp below s_512
    base_scores[513] = 0x3FFE  # 2 bf16 ulps below s_512
    for i in range(514, 520):
        base_scores[i] = 0x3F00 - (i - 514)

    run_scores_near = base_scores.copy()
    run_scores_near[511], run_scores_near[512] = 0x3FFF, 0x4000
    run_data, base_data = _make_probe_scenario(
        tmp_path / "qsa_near", base_scores_override=base_scores, run_scores_override=run_scores_near
    )
    res = check_probe.evaluate(run_data, base_data, "reduced", "reordered")
    verdict, _ = verdicts.evaluate_verdict("reordered", {"e": res})
    assert verdict == "pass"
    assert res.metrics["by_depth"]["128k"]["qsa"]["near_tie_flips"] == 2
    assert res.metrics["by_depth"]["128k"]["qsa"]["non_near_tie_flips"] == 0

    # 4. QSA non-near-tie swap (> 1 bf16 ulp from s_512) -> reported under reordered without failing verdict.
    run_scores_far = base_scores.copy()
    run_scores_far[511], run_scores_far[513] = 0x3FFE, 0x4000
    run_data, base_data = _make_probe_scenario(
        tmp_path / "qsa_far", base_scores_override=base_scores, run_scores_override=run_scores_far
    )
    res = check_probe.evaluate(run_data, base_data, "reduced", "reordered")
    verdict, rows = verdicts.evaluate_verdict("reordered", {"e": res})
    assert verdict == "pass"
    assert [r["rule"] for r in rows] == ["reordered.e.qsa_self_check"]
    assert res.metrics["by_depth"]["128k"]["qsa"]["non_near_tie_flips"] >= 1

    # 5. QSA self-check failure (picks.u32 disagrees with run's own scores.bf16) -> fails exact, reordered, numeric.
    bad_picks = check_probe.exact_top512_from_scores(base_scores).copy()
    bad_picks[511] = 512
    run_data, base_data = _make_probe_scenario(
        tmp_path / "self_check_fail", base_scores_override=base_scores, run_picks_override=bad_picks
    )
    for cls in ("exact", "reordered", "numeric"):
        res = check_probe.evaluate(run_data, base_data, "reduced", cls)
        verdict, rows = verdicts.evaluate_verdict(cls, {"e": res})
        assert verdict == "fail", cls
        if cls in ("reordered", "numeric"):
            assert [r["rule"] for r in rows if not r["pass"]] == [f"{cls}.e.qsa_self_check"]

    # 6a. Router top-8 flip with baseline 8th-9th margin < 1e-3 -> near-tie (reordered passes).
    base_logits_near = np.array(
        [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.9995, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype="<f4"
    )
    run_logits_near = base_logits_near.copy()
    run_logits_near[7], run_logits_near[8] = 2.9995, 3.0
    run_data, base_data = _make_probe_scenario(
        tmp_path / "router_near", base_logits_override=base_logits_near, run_logits_override=run_logits_near
    )
    res = check_probe.evaluate(run_data, base_data, "reduced", "reordered")
    verdict, _ = verdicts.evaluate_verdict("reordered", {"e": res})
    assert verdict == "pass"
    assert res.metrics["by_depth"]["128k"]["router"]["near_tie_flips"] == 1
    assert res.metrics["by_depth"]["128k"]["router"]["non_near_tie_flips"] == 0

    # 6b. Router top-8 flip with baseline 8th-9th margin >= 1e-3 -> reported under reordered without failing verdict.
    base_logits_far = np.array(
        [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 0.001, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0], dtype="<f4"
    )
    run_logits_far = base_logits_far.copy()
    run_logits_far[7], run_logits_far[8] = 0.0, 0.001
    run_data, base_data = _make_probe_scenario(
        tmp_path / "router_far", base_logits_override=base_logits_far, run_logits_override=run_logits_far
    )
    res = check_probe.evaluate(run_data, base_data, "reduced", "reordered")
    verdict, rows = verdicts.evaluate_verdict("reordered", {"e": res})
    assert verdict == "pass"
    assert [r["rule"] for r in rows] == ["reordered.e.qsa_self_check"]
    assert res.metrics["by_depth"]["128k"]["router"]["non_near_tie_flips"] == 1

    # 6c. Missing baseline under reordered: no reordered.e.missing_baseline row; qsa_self_check still enforced.
    res_nobase = check_probe.evaluate(run_data, None, "reduced", "reordered")
    assert not any(b["rule"] == "reordered.e.missing_baseline" for b in res_nobase.budget)
    verdict_nb, rows_nb = verdicts.evaluate_verdict("reordered", {"e": res_nobase})
    assert verdict_nb == "pass"
    assert [r["rule"] for r in rows_nb] == ["reordered.e.qsa_self_check"]

    # 7. GDN relative Frobenius error matches analytic values and is reported (not budgeted) under numeric/reordered.
    run_data, base_data = _make_probe_scenario(
        tmp_path / "gdn_drift",
        run_rec_override=np.array([3.0, 5.0], dtype="<f4"),  # ||[0, 1]|| / ||[3, 4]|| = 0.2
        run_conv_override=np.array([6.0, 11.0], dtype="<f4"),  # ||[0, 3]|| / ||[6, 8]|| = 0.3
    )
    for cls in ("numeric", "reordered"):
        res = check_probe.evaluate(run_data, base_data, "reduced", cls)
        verdict, rows = verdicts.evaluate_verdict(cls, {"e": res})
        assert verdict == "pass", cls
        assert [r["rule"] for r in rows] == [f"{cls}.e.qsa_self_check"]
        gdn_l0 = res.metrics["by_depth"]["128k"]["gdn"]["by_layer"]["0"]
        assert gdn_l0["recurrent_rel_frob"] == pytest.approx(0.2)
        assert gdn_l0["conv_rel_frob"] == pytest.approx(0.3)


def test_run_job_part_depths_and_runner_integration(tmp_path: Path):
    from ttiom.eval.longgate import JobContext, JobSpec
    from ttiom.eval.runs import Run

    ids_path = tmp_path / "long500.ids.json"
    ids_path.write_text(json.dumps({"segments": [{"name": "long500", "ids": list(range(512_005))}]}), encoding="utf-8")

    class _FakeCompletion:
        def __init__(self, final: dict[str, Any]):
            self.final = final

    class _FakeScore:
        def __init__(self, final: dict[str, Any]):
            self.final = final

    class _FakeEngine:
        def __init__(self):
            self.ready_event = {"type": "ready", "prompt_cache": True}
            self.complete_calls: list[dict[str, Any]] = []
            self.score_calls: list[dict[str, Any]] = []

        def complete(self, text=None, tokens=None, **kwargs):
            self.complete_calls.append({"len": len(tokens), **kwargs})
            return _FakeCompletion({"type": "final", "id": kwargs.get("id"), "cached_tokens": 0})

        def score(self, tokens, id=None, timeout=None, *, start=0, keep_from=None, probe=None):  # noqa: A002
            self.score_calls.append(
                {"len": len(tokens), "id": id, "start": start, "keep_from": keep_from, "probe": probe}
            )
            return _FakeScore(
                {
                    "type": "final",
                    "id": id,
                    "cached_tokens": start,
                    "probe": {
                        "dir": probe["dir"],
                        "manifest": str(Path(probe["dir"]) / "manifest.json"),
                        "positions": list(probe["positions"]),
                        "file_count": 1,
                    },
                }
            )

    for level, expected_depths in (("reduced", ["128k", "256k"]), ("full", ["128k", "256k", "500k"])):
        eng = _FakeEngine()
        job_dir = tmp_path / f"job_{level}"
        ctx = JobContext(
            level=level,
            change_class="exact",
            run_dir=tmp_path,
            job_dir=job_dir,
            manifest={},
            resolved_paths={"long500_ids": ids_path},
            baseline_dir=None,
            record_baseline=False,
            fake=False,
            checks=("e",),
        )
        job = JobSpec(f"{level}-long", ("e",), 524_288, ("long500",))
        payload = check_probe.run_job_part(ctx, job, Run(job.name, eng, deadline=1e18))  # type: ignore[arg-type]

        assert list(payload["depths"].keys()) == expected_depths
        assert len(eng.complete_calls) == len(expected_depths)
        assert len(eng.score_calls) == len(expected_depths)
        assert len(ctx.finals) == 2 * len(expected_depths)
        for call, label in zip(eng.score_calls, expected_depths, strict=True):
            depth_val = check_probe.PROBE_DEPTHS[label]
            assert call["len"] == depth_val + 1
            assert call["start"] == depth_val - 16
            assert call["keep_from"] == depth_val - 16
            positions = call["probe"]["positions"]
            assert 1 <= len(positions) <= 16
            assert positions == sorted(positions)
            assert positions[0] >= call["start"] and positions[-1] <= depth_val - 1


def test_runner_summary_json_checks_e_layout(tmp_path: Path, monkeypatch):
    import contextlib
    import hashlib

    from ttiom.eval import cli
    from ttiom.eval.runs import Record, Run, Session

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    lg_dir = data_dir / "longgate"
    lg_dir.mkdir(parents=True)

    ids_path = lg_dir / "long500.ids.json"
    ids_path.write_text(
        json.dumps({"segments": [{"name": "long500", "ids": [1] * (262_144 + 1)}]}),
        encoding="utf-8",
    )
    ids_sha = hashlib.sha256(ids_path.read_bytes()).hexdigest()
    manifest_path = lg_dir / "qwen4.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "model_id": "qwen4",
                "entries": {
                    "long500_ids": {"root": "data_dir", "path": "longgate/long500.ids.json", "sha256": ids_sha},
                },
            }
        ),
        encoding="utf-8",
    )

    scores = _make_standard_scores(520)
    picks = check_probe.exact_top512_from_scores(scores)
    logits = np.arange(16, 0, -1, dtype="<f4")
    rec = np.array([3.0, 4.0], dtype="<f4")
    conv = np.array([6.0, 8.0], dtype="<f4")

    class _FakeCompletion:
        def __init__(self, final: dict[str, Any]):
            self.final = final

    class _FakeScore:
        def __init__(self, final: dict[str, Any]):
            self.final = final

    class _FakeEngine:
        ready_event = {"type": "ready", "prompt_cache": True}

        def complete(self, text=None, tokens=None, **kwargs):
            return _FakeCompletion({"type": "final", "id": kwargs.get("id"), "finish_reason": "done"})

        def score(self, tokens, id=None, timeout=None, *, start=0, keep_from=None, probe=None):  # noqa: A002
            pdir = Path(probe["dir"])
            positions = list(probe["positions"])
            _write_probe_dir(
                pdir,
                positions=positions,
                qsa_layers=[3],
                moe_layers=[0],
                gdn_layers=[0],
                qsa_picks={(3, p): picks for p in positions},
                qsa_scores={(3, p): scores for p in positions},
                router_logits={(0, p): logits for p in positions},
                gdn_recurrent={0: rec},
                gdn_conv={0: conv},
            )
            return _FakeScore(
                {
                    "type": "final",
                    "id": id,
                    "finish_reason": "done",
                    "cached_tokens": start,
                    "probe": {
                        "dir": str(pdir),
                        "manifest": str(pdir / "manifest.json"),
                        "positions": positions,
                        "file_count": 2 * len(positions) + len(positions) + 2 + 1,
                    },
                }
            )

    @contextlib.contextmanager
    def _fake_session_engine(self: Session, name: str, *, keys=()):
        eng = _FakeEngine()
        yield Run(name, eng, deadline=1e18)  # type: ignore[arg-type]
        self.records.append(Record(name=name, argv=["fake"], config={"build": {"git_sha": "test"}}, events=[]))

    monkeypatch.setattr(Session, "engine", _fake_session_engine)

    base_out = tmp_path / "base_run"
    run_out = tmp_path / "cand_run"
    rc_base = cli.main(
        [
            "longgate",
            "--fake",
            "--level",
            "reduced",
            "--class",
            "numeric",
            "--checks",
            "e",
            "--manifest",
            str(manifest_path),
            "--out",
            str(base_out),
        ]
    )
    assert rc_base == 0

    rc_cand = cli.main(
        [
            "longgate",
            "--fake",
            "--level",
            "reduced",
            "--class",
            "exact",
            "--checks",
            "e",
            "--manifest",
            str(manifest_path),
            "--baseline",
            str(base_out),
            "--out",
            str(run_out),
        ]
    )
    assert rc_cand == 0

    summary = json.loads((run_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["verdict"] == "pass"
    check_e = summary["checks"]["e"]
    assert set(check_e["by_depth"].keys()) == {"128k", "256k"}
    for depth in ("128k", "256k"):
        d = check_e["by_depth"][depth]
        assert d["qsa"]["by_layer"]["3"]["min_overlap"] == pytest.approx(1.0)
        assert d["router"]["by_layer"]["0"]["flips"] == 0
        assert d["gdn"]["by_layer"]["0"]["recurrent_rel_frob"] == pytest.approx(0.0)
        assert d["gdn"]["by_layer"]["0"]["conv_rel_frob"] == pytest.approx(0.0)


def test_reduced_and_full_long_restore_point_parity(tmp_path: Path):
    """Simulate Prompt Cache Restore Points across reduced-long and full-long for checks a, b, e."""
    from ttiom.eval.longgate import JobContext, runner
    from ttiom.eval.runs import Run

    ids_path = tmp_path / "long500.ids.json"
    ids_path.write_text(
        json.dumps({"segments": [{"name": "long500", "ids": [1] * (512_000 + 1)}]}),
        encoding="utf-8",
    )

    class _FakeResp:
        def __init__(self, final: dict[str, Any]):
            self.final = final

    class _FakePromptCacheEngine:
        ready_event = {"type": "ready", "prompt_cache": True}

        def __init__(self) -> None:
            self.restore_points: set[int] = set()
            self.restored_by_id: dict[str, int] = {}

        def _longest_restore_point(self, prefix_len: int) -> int:
            eligible = [rp for rp in self.restore_points if rp <= prefix_len]
            return max(eligible) if eligible else 0

        def complete(self, text=None, tokens=None, **kwargs):
            del text
            req_id = str(kwargs.get("id", ""))
            cache = kwargs.get("cache") or {}
            prefix_len = len(tokens or [])
            restored = self._longest_restore_point(prefix_len)
            self.restored_by_id[req_id] = restored
            if "history_end" in cache:
                self.restore_points.add(int(cache["history_end"]))
            return _FakeResp({"type": "final", "id": req_id, "finish_reason": "done", "cached_tokens": restored})

        def score(self, tokens, id=None, timeout=None, *, start=0, keep_from=None, probe=None):  # noqa: A002
            del timeout, keep_from, probe
            req_id = str(id or "")
            prefix_len = int(start) if start else len(tokens)
            restored = self._longest_restore_point(prefix_len)
            self.restored_by_id[req_id] = restored
            return _FakeResp({"type": "final", "id": req_id, "finish_reason": "done", "cached_tokens": restored})

    def _simulate_long_job(level: str) -> dict[str, int]:
        change_class = "exact" if level == "reduced" else "numeric"
        job = runner.build_job_plan(level, change_class, ("a", "b", "e"))[0]
        eng = _FakePromptCacheEngine()
        ctx = JobContext(
            level=level,
            change_class=change_class,
            run_dir=tmp_path,
            job_dir=tmp_path / f"parity-{level}",
            manifest={},
            resolved_paths={"long500_ids": ids_path},
            baseline_dir=None,
            record_baseline=False,
            fake=False,
            checks=job.checks,
        )
        run = Run(job.name, eng, deadline=1e18)  # type: ignore[arg-type]

        for cid in job.checks:
            if cid == "a":
                # Check (a) establishes Restore Points at 128k (129,024), 192k (194,560), 256k (261,555),
                # and in full-long also above 256k (393,216 and 510,000).
                eng.restore_points.update({129_024, 194_560, 261_555})
                if level == "full":
                    eng.restore_points.update({393_216, 510_000})
            elif cid == "b":
                # Check (b) runs 128k (130,187), 256k (261,333), 384k, 500k in full-long,
                # and 256k (261,333) only in reduced-long.
                drift_depths = [("128k", 130_187), ("256k", 261_333)] if level == "full" else [("256k", 261_333)]
                for lbl, rp in drift_depths:
                    eng.complete(tokens=[1] * rp, max_tokens=1, cache={"history_end": rp}, id=f"drift-{lbl}-pre")
            elif cid == "e":
                check_probe.run_job_part(ctx, job, run)
        return eng.restored_by_id

    red = _simulate_long_job("reduced")
    full = _simulate_long_job("full")

    assert red["probe-128k-pre"] == full["probe-128k-pre"] == 129_024
    assert red["probe-256k-pre"] == full["probe-256k-pre"] == 261_555
    assert red["drift-256k-pre"] == full["drift-256k-pre"] == 194_560
