# SPDX-License-Identifier: Apache-2.0
"""Tests for Qwen4 portable GGUF deterministic planner and sharder."""

import pytest

from ttiom.convert import plan, testing
from ttiom.convert.plan import PlanError


def test_default_plan_is_single_file_without_split_keys(mini_checkpoint, tmp_path):
    out = tmp_path / "qwen4.gguf"
    with testing.pinned(mini_checkpoint):
        p = plan.make_plan(mini_checkpoint, out, quant_mode="mxfp4")

    assert plan.DEFAULT_SPLIT_MAX_SIZE == 0
    assert len(p.shards) == 1
    assert p.shards[0].path == out
    kv_keys = [k for k, *_ in p.shards[0].kvs]
    assert "general.architecture" in kv_keys
    assert not any(k.startswith("split.") for k in kv_keys)
    assert all(t.offset % 4096 == 0 for t in p.shards[0].tensors)


def test_sharded_plan_splits_with_metadata_on_shard_0_only(mini_checkpoint, tmp_path):
    out = tmp_path / "qwen4.gguf"
    with testing.pinned(mini_checkpoint):
        p = plan.make_plan(mini_checkpoint, out, quant_mode="mxfp4", split_max_size=128 * 1024)

    assert len(p.shards) > 1
    total = p.total_tensors
    for idx, shard in enumerate(p.shards):
        assert shard.path == tmp_path / f"qwen4-{idx + 1:05d}-of-{len(p.shards):05d}.gguf"
        kvs = {k: v for k, _, v, *_ in shard.kvs}
        assert kvs["split.no"] == idx
        assert kvs["split.count"] == len(p.shards)
        assert kvs["split.tensors.count"] == total
        if idx == 0:
            assert kvs["general.architecture"] == "qwen4exp"
            assert any(k.startswith("qwen4exp.") for k in kvs)
            assert any(k.startswith("tokenizer.") for k in kvs)
        else:
            assert "general.architecture" not in kvs
            assert not any(k.startswith(("qwen4exp.", "tokenizer.")) for k in kvs)
    # Every tensor appears exactly once across shards (no tensor split across shards)
    names = [t.spec.name for s in p.shards for t in s.tensors]
    assert len(names) == len(set(names)) == total


def test_plan_hash_changes_with_quant_mode_hessians_and_split_max_size(mini_checkpoint, mini_expert_stats, tmp_path):
    out = tmp_path / "qwen4.gguf"
    with testing.pinned(mini_checkpoint):
        p_mxfp4 = plan.make_plan(mini_checkpoint, out, quant_mode="mxfp4")
        p_mxfp4_h = plan.make_plan(mini_checkpoint, out, quant_mode="mxfp4", hessians_dir=mini_expert_stats)
        p_q8 = plan.make_plan(mini_checkpoint, out, quant_mode="q8_0")
        p_bf16 = plan.make_plan(mini_checkpoint, out, quant_mode="bf16")
        p_split = plan.make_plan(mini_checkpoint, out, quant_mode="mxfp4", split_max_size=128 * 1024)

    hashes = {p_mxfp4.plan_hash, p_mxfp4_h.plan_hash, p_q8.plan_hash, p_bf16.plan_hash, p_split.plan_hash}
    assert len(hashes) == 5


def test_plan_rejects_negative_split_max_size(mini_checkpoint, tmp_path):
    with testing.pinned(mini_checkpoint), pytest.raises(PlanError, match="split_max_size"):
        plan.make_plan(mini_checkpoint, tmp_path / "qwen4.gguf", split_max_size=-1)


def test_plan_rejects_hessians_with_non_mxfp4(mini_checkpoint, mini_expert_stats, tmp_path):
    with testing.pinned(mini_checkpoint), pytest.raises(PlanError, match="hessians"):
        plan.make_plan(mini_checkpoint, tmp_path / "qwen4.gguf", quant_mode="q8_0", hessians_dir=mini_expert_stats)
