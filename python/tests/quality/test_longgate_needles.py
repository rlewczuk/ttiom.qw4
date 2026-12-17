# SPDX-License-Identifier: Apache-2.0
"""Tests for Long Gate check (c) multi-needle + two-hop prompt builder and ttiom-quality longgate-needles CLI."""

import json
import math
from collections import Counter

import pytest

from ttiom import testing
from ttiom.client.encoder import encoder
from ttiom.eval.longgate import manifest as lg_manifest
from ttiom.quality import cli, ids, sessions

from .test_sessions import row, write_parquet


def needle_corpus() -> list[dict]:
    """Synthetic corpus large enough for L=12288 so system/question are < 10% and tool messages span [0.06, 0.94]."""
    rows = []
    for r in ("o/alpha", "o/beta", "o/gamma", "o/delta"):
        for n in range(6):
            rows.append(row(f"{r.split('/')[1]}-{n}", r, think="t" * 15, result="r" * 80, steps=6))
    return rows


@pytest.fixture
def enc(tmp_path, monkeypatch):
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    return encoder(tmp_path / "ckpt")


def test_longgate_needle_sample_invariants_and_determinism(tmp_path, enc):
    parquet = write_parquet(tmp_path / "r.parquet", needle_corpus())
    L, reserve = 12288, 128

    s1 = sessions.longgate_needle_sample(parquet, 1, L, "xhigh", sessions.FILTERS, encoder=enc, reserve=reserve)
    s1_again = sessions.longgate_needle_sample(parquet, 1, L, "xhigh", sessions.FILTERS, encoder=enc, reserve=reserve)
    s2 = sessions.longgate_needle_sample(parquet, 2, L, "xhigh", sessions.FILTERS, encoder=enc, reserve=reserve)

    assert sessions.longgate_needle_meta(s1) == sessions.longgate_needle_meta(s1_again)
    assert s1.ids != s2.ids
    assert s1.seed == 1 and s2.seed == 2

    # Fill bounds: [ceil(0.95 * L), L - reserve]
    assert math.ceil(0.95 * L) <= len(s1.ids) <= L - reserve
    assert enc.tok.decode(s1.ids) == s1.text

    # 8 single-hop facts spanning <= 10% to >= 90%, cycling all 4 styles (2 per style)
    assert len(s1.facts) == 8
    style_counts = Counter(f.style for f in s1.facts)
    assert set(style_counts) == set(sessions.NEEDLE_STYLES)
    assert all(c == 2 for c in style_counts.values())
    assert s1.facts[0].depth <= 0.10
    assert s1.facts[-1].depth >= 0.90
    positions = [f.token_position for f in s1.facts]
    assert positions == sorted(positions)
    assert len(set(positions)) == 8
    for f in s1.facts:
        assert s1.text.count(f.value) == 1
        assert f.value not in s1.question
        assert f.key in s1.question
        assert f.depth == pytest.approx(f.token_position / len(s1.ids))

    # 2 two-hop chains: hop2 < 0.5 < hop1, unique values (1x) and hop2_keys (2x)
    assert len(s1.chains) == 2
    for ch in s1.chains:
        assert ch.hop2_depth < 0.50
        assert ch.hop1_depth > 0.50
        assert s1.text.count(ch.value) == 1
        assert s1.text.count(ch.hop2_key) == 2
        assert ch.value not in s1.question
        assert ch.hop2_key not in s1.question
        assert ch.key in s1.question
        assert ch.hop1_key in s1.question

    # Meta schema
    meta = sessions.longgate_needle_meta(s1)
    assert meta["context_length"] == L
    assert meta["prompt_tokens"] == len(s1.ids)
    assert meta["seed"] == 1
    assert len(meta["facts"]) == 8
    assert all({"key", "style", "value", "token_position", "depth"} <= set(f) for f in meta["facts"])
    assert len(meta["chains"]) == 2
    assert all({"key", "hop1_key", "hop1_depth", "hop2_key", "hop2_depth", "value"} <= set(c) for c in meta["chains"])


def test_longgate_needle_sample_avoids_collision_in_reasoning_content(tmp_path, enc):
    L, reserve = 12288, 128
    base_parquet = write_parquet(tmp_path / "base.parquet", needle_corpus())
    baseline = sessions.longgate_needle_sample(
        base_parquet, 1, L, "xhigh", sessions.FILTERS, encoder=enc, reserve=reserve
    )
    colliding_val = baseline.facts[0].value
    colliding_hop2 = baseline.chains[0].hop2_key

    rows = []
    for r in ("o/alpha", "o/beta", "o/gamma", "o/delta"):
        for n in range(6):
            rows.append(
                row(
                    f"{r.split('/')[1]}-{n}",
                    r,
                    think=f"t {colliding_val} {colliding_hop2}",
                    result="r" * 80,
                    steps=6,
                )
            )
    parquet = write_parquet(tmp_path / "colliding.parquet", rows)
    sample = sessions.longgate_needle_sample(parquet, 1, L, "xhigh", sessions.FILTERS, encoder=enc, reserve=reserve)

    assert sample.facts[0].value != colliding_val
    assert sample.chains[0].hop2_key != colliding_hop2
    assert sample.text.count(sample.facts[0].value) == 1
    assert sample.text.count(sample.chains[0].hop2_key) == 2


def test_longgate_needles_cli_record_and_verify(tmp_path, enc, monkeypatch, capsys):
    parquet = write_parquet(tmp_path / "r.parquet", needle_corpus())
    out_dir = tmp_path / "data" / "longgate" / "needles"
    manifest_path = tmp_path / "qwen4.json"
    manifest_path.write_text(
        json.dumps({"version": 1, "entries": {"existing_key": {"root": "repo", "path": "a", "sha256": "0" * 64}}})
        + "\n"
    )
    monkeypatch.setattr(sessions, "qwen4_encoder", lambda: enc)
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))

    base_argv = [
        "longgate-needles",
        "--parquet",
        str(parquet),
        "--out",
        str(out_dir),
        "--lengths",
        "12288",
        "--seeds",
        "1,2",
        "--reserve",
        "128",
        "--manifest",
        str(manifest_path),
    ]

    # Verify fails before recording
    assert cli.main(base_argv) == 1
    assert "missing entry" in capsys.readouterr().err

    # Record writes files and merges entries into manifest without clobbering existing_key
    assert cli.main([*base_argv, "--record"]) == 0
    doc = json.loads(manifest_path.read_text())
    assert "existing_key" in doc["entries"]
    for seed in (1, 2):
        ids_key = f"needles_12288_s{seed}_ids"
        meta_key = f"needles_12288_s{seed}_meta"
        assert doc["entries"][ids_key]["root"] == "data_dir"
        assert doc["entries"][ids_key]["path"] == f"longgate/needles/12288-s{seed}/prompt.ids.json"
        assert doc["entries"][meta_key]["root"] == "data_dir"
        assert doc["entries"][meta_key]["path"] == f"longgate/needles/12288-s{seed}/sample.json"
        ids_file = out_dir / f"12288-s{seed}" / "prompt.ids.json"
        meta_file = out_dir / f"12288-s{seed}" / "sample.json"
        assert ids_file.is_file() and meta_file.is_file()
        assert list(ids.read_ids(ids_file)) == ["prompt"]
        assert doc["entries"][ids_key]["sha256"] == lg_manifest.sha256_file(ids_file)
        assert doc["entries"][meta_key]["sha256"] == lg_manifest.sha256_file(meta_file)

    # Verify now passes
    assert cli.main(base_argv) == 0

    # Manifest verify_manifest_keys also passes
    resolved, digests = lg_manifest.verify_manifest_keys(
        doc,
        ["needles_12288_s1_ids", "needles_12288_s1_meta", "needles_12288_s2_ids", "needles_12288_s2_meta"],
        data_dir=tmp_path / "data",
    )
    assert len(resolved) == 4 and len(digests) == 4
