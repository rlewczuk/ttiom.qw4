# SPDX-License-Identifier: Apache-2.0
"""Pure tests of speculation stats pooling (eval/spec.py)."""

import pytest

from ttiom.eval import spec


def _final(spec_stats: dict | None) -> dict:
    stats = {"routed_picks": 0}
    if spec_stats is not None:
        stats["spec"] = spec_stats
    return {"type": "final", "stats": stats}


def test_pool_hand_made_finals_single_and_multi():
    # AC 3: drafted 30 / accepted 18 over 10 Verify Windows with per-position accepted counts 8, 6, 4
    f = _final(
        {
            "draft_length": 3,
            "windows": 10,
            "drafted": 30,
            "accepted": 18,
            "drafted_at": [10, 10, 10],
            "accepted_at": [8, 6, 4],
            "mean_accepted_length": 2.8,
        }
    )
    pooled = spec.pool([f])
    assert list(pooled) == list(spec.FIELDS)
    assert pooled["k"] == 3
    assert pooled["drafted"] == 30
    assert pooled["accepted"] == 18
    assert pooled["verify_windows"] == 10
    assert pooled["acceptance"] == pytest.approx(0.6)
    assert pooled["acceptance_per_position"] == pytest.approx([0.8, 0.6, 0.4])
    assert pooled["mean_accepted_length"] == pytest.approx(2.8)

    # Pooled across two finals with uneven window counts and partial last-window drafts
    f1 = _final(
        {
            "draft_length": 3,
            "windows": 4,
            "drafted": 12,
            "accepted": 6,
            "drafted_at": [4, 4, 4],
            "accepted_at": [3, 2, 1],
            "mean_accepted_length": 2.5,
        }
    )
    f2 = _final(
        {
            "draft_length": 3,
            "windows": 6,
            "drafted": 18,
            "accepted": 12,
            "drafted_at": [6, 6, 6],
            "accepted_at": [5, 4, 3],
            "mean_accepted_length": 3.0,
        }
    )
    pooled2 = spec.pool([f1, f2])
    assert pooled2["k"] == 3
    assert pooled2["drafted"] == 30
    assert pooled2["accepted"] == 18
    assert pooled2["verify_windows"] == 10
    assert pooled2["acceptance"] == pytest.approx(0.6)
    assert pooled2["acceptance_per_position"] == pytest.approx([0.8, 0.6, 0.4])
    assert pooled2["mean_accepted_length"] == pytest.approx(2.8)


def test_pool_zero_drafted_score_finals():
    f = _final(
        {
            "draft_length": 0,
            "windows": 0,
            "drafted": 0,
            "accepted": 0,
            "drafted_at": [],
            "accepted_at": [],
            "mean_accepted_length": 0.0,
        }
    )
    pooled = spec.pool([f])
    assert pooled == {
        "k": 0,
        "drafted": 0,
        "accepted": 0,
        "acceptance": None,
        "acceptance_per_position": [],
        "mean_accepted_length": None,
        "verify_windows": 0,
    }


def test_pool_missing_stats_returns_null_spec():
    assert spec.pool([]) == spec.NULL_SPEC
    assert spec.pool([_final(None)]) == spec.NULL_SPEC
    assert spec.pool([{"type": "final"}]) == spec.NULL_SPEC
    assert all(v is None for v in spec.NULL_SPEC.values())
    assert list(spec.NULL_SPEC) == list(spec.FIELDS)


def test_pool_partial_position_drafts():
    # Position 2 had 0 drafts (e.g. max_tokens cut every window short at 2)
    f = _final(
        {
            "draft_length": 3,
            "windows": 2,
            "drafted": 4,
            "accepted": 2,
            "drafted_at": [2, 2, 0],
            "accepted_at": [2, 0, 0],
            "mean_accepted_length": 2.0,
        }
    )
    pooled = spec.pool([f])
    assert pooled["acceptance_per_position"] == [pytest.approx(1.0), pytest.approx(0.0), None]


def test_format_spec_summary():
    assert spec.format_summary(spec.NULL_SPEC) == "n/a"
    s = {
        "k": 3,
        "drafted": 30,
        "accepted": 18,
        "acceptance": 0.6,
        "acceptance_per_position": [0.8, 0.6, 0.4],
        "mean_accepted_length": 2.8,
        "verify_windows": 10,
    }
    text = spec.format_summary(s)
    assert "k=3" in text and "60.0%" in text and "2.80" in text
