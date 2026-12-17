# SPDX-License-Identifier: Apache-2.0
"""Tests for long500_sample() and ttiom-quality longgate-long500."""

import hashlib
import json

import pytest

from ttiom import testing
from ttiom.client.encoder import encoder
from ttiom.quality import cli, ids, sessions
from ttiom.tokenizer import PINS

from .test_sessions import FILTERS, row, seed_with, write_parquet


@pytest.fixture
def enc(tmp_path, monkeypatch):
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    return encoder(tmp_path / "ckpt")


def _long500_corpus() -> list[dict]:
    """Synthetic corpus: o/tools reaches base_target alone, then exhausts so long500 must chain o/prose too."""
    rows = []
    for n in range(4):
        rows.append(row(f"t{n}", "o/tools", think="t", result="r" * 300, steps=2))
        rows.append(row(f"p{n}", "o/prose", think="t" * 300, result="r", steps=2))
    rows.append(row("s0", "o/short", think="t", result="r" * 300, steps=1))
    rows.append(row("bad", "o/tools", resolved=0, think="t", result="r" * 300, steps=2))
    rows.append(row("gpl", "o/gpl", license="GPL-3.0", think="t", result="r" * 300, steps=2))
    return rows


def test_long500_sample_extends_long_sample_across_repos_and_preserves_prefix(tmp_path, enc):
    seed = seed_with("o/prose", "o/tools")
    path = write_parquet(tmp_path / "swe.parquet", _long500_corpus())
    base_target = 1500
    base = sessions.long_sample(path, seed, base_target, "xhigh", FILTERS, encoder=enc)
    assert base.repository == "o/tools"

    target = 3600
    max_tokens = 4500
    drift_targets = {"128k": 900, "256k": 1800, "384k": 2700, "500k": target}

    sample = sessions.long500_sample(
        path,
        seed,
        base_target,
        "xhigh",
        FILTERS,
        target=target,
        max_tokens=max_tokens,
        drift_targets=drift_targets,
        encoder=enc,
    )

    # Starts from long_sample's exact messages and preserves token prefix
    assert sample.messages[: len(base.messages)] == base.messages
    assert sample.base_tokens == len(base.ids)
    assert sample.preserves_long_prefix is True
    assert sample.ids[: len(base.ids)] == base.ids

    # Length bounds and minimal cut at an assistant message
    assert target <= len(sample.ids) <= max_tokens
    assert sample.messages[-1]["role"] == "assistant"
    prev_asst = max(i for i, m in enumerate(sample.messages[:-1]) if m["role"] == "assistant")
    assert len(sessions.render(sample.messages[: prev_asst + 1], "xhigh", encoder=enc)[0]) < target

    # Chains remaining trajectories of winning repo then subsequent repos, keeping only one system message
    assert sample.repositories[0] == base.repository
    assert len(sample.repositories) >= 2
    assert sample.trajectory_ids[: len(base.trajectory_ids)] == base.trajectory_ids
    assert len(sample.trajectory_ids) == len(set(sample.trajectory_ids))
    assert sum(1 for m in sample.messages if m["role"] == "system") == 1

    # 4 distinct assistant turn boundaries <= each target
    assert list(sample.boundaries) == ["128k", "256k", "384k", "500k"]
    b_vals = list(sample.boundaries.values())
    assert len(set(b_vals)) == 4
    assert b_vals == sorted(b_vals)
    for label, limit in drift_targets.items():
        assert 2 <= sample.boundaries[label] <= limit

    # Determinism
    sample2 = sessions.long500_sample(
        path,
        seed,
        base_target,
        "xhigh",
        FILTERS,
        target=target,
        max_tokens=max_tokens,
        drift_targets=drift_targets,
        encoder=enc,
    )
    assert sample2.ids == sample.ids
    assert sample2.boundaries == sample.boundaries
    assert sample2.trajectory_ids == sample.trajectory_ids


def test_long500_sample_fails_on_overshoot_past_max_tokens(tmp_path, enc):
    seed = seed_with("o/prose", "o/tools")
    path = write_parquet(tmp_path / "swe.parquet", _long500_corpus())
    with pytest.raises(ValueError, match="exceeding limit"):
        sessions.long500_sample(
            path,
            seed,
            1500,
            "xhigh",
            FILTERS,
            target=3600,
            max_tokens=3600,  # strict cap forces overshoot error
            drift_targets={"128k": 900, "256k": 1800, "384k": 2700, "500k": 3600},
            encoder=enc,
        )


def test_long500_sample_fails_when_boundaries_are_not_distinct(tmp_path, enc):
    seed = seed_with("o/prose", "o/tools")
    path = write_parquet(tmp_path / "swe.parquet", _long500_corpus())
    with pytest.raises(ValueError, match="distinct"):
        sessions.long500_sample(
            path,
            seed,
            1500,
            "xhigh",
            FILTERS,
            target=3600,
            max_tokens=4500,
            drift_targets={"128k": 900, "256k": 901, "384k": 2700, "500k": 3600},
            encoder=enc,
        )


def test_longgate_long500_cli_record_and_verify(tmp_path, monkeypatch, capsys):
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    enc = encoder(tmp_path / "ckpt")
    monkeypatch.setattr(sessions, "qwen4_encoder", lambda: enc)

    seed = seed_with("o/prose", "o/tools")
    parquet = write_parquet(tmp_path / "swe.parquet", _long500_corpus())
    monkeypatch.setattr(cli.sources, "fetch_file", lambda entry, cache: (parquet, 0))
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))

    long_manifest = tmp_path / "qwen4-long.json"
    recipe = json.loads(sessions.MANIFEST.read_text())["recipe"]
    recipe.update(seed=seed, target=1500)
    long_manifest.write_text(json.dumps({"recipe": recipe, "result": None}))
    monkeypatch.setattr(sessions, "MANIFEST", long_manifest)

    # Scale defaults for synthetic corpus
    monkeypatch.setattr(sessions, "LONG500_TARGET", 3600)
    monkeypatch.setattr(sessions, "LONG500_CONTEXT_LENGTH", 4500 + 64)
    monkeypatch.setattr(sessions, "LONG500_DECODE_TOKENS", 64)
    monkeypatch.setattr(
        sessions,
        "LONG500_DRIFT_TARGETS",
        {"128k": 900, "256k": 1800, "384k": 2700, "500k": 3600},
    )

    out_path = tmp_path / "data" / "longgate" / "long500.ids.json"
    lg_manifest = tmp_path / "qwen4.json"

    # Without --record and missing manifest -> exit 1
    assert cli.main(["longgate-long500", "--out", str(out_path), "--manifest", str(lg_manifest)]) == 1
    assert "does not exist" in capsys.readouterr().err

    # --record writes long500.ids.json and manifest entry
    assert cli.main(["longgate-long500", "--out", str(out_path), "--manifest", str(lg_manifest), "--record"]) == 0
    assert out_path.is_file()
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["version"] == "v1"
    assert doc["tokenizer"] == PINS["tiktoken.model"]
    assert [s["name"] for s in doc["segments"]] == ["long500"]
    assert doc["seg_tokens"] == len(doc["segments"][0]["ids"])
    assert 3600 <= doc["seg_tokens"] <= 4500

    man = json.loads(lg_manifest.read_text(encoding="utf-8"))
    entry = man["entries"]["long500_ids"]
    assert entry["root"] == "data_dir"
    assert entry["path"] == "longgate/long500.ids.json"
    assert entry["sha256"] == hashlib.sha256(out_path.read_bytes()).hexdigest()
    rec = entry["recipe"]
    assert rec["preserves_long_prefix"] is True
    assert rec["tokens"] == doc["seg_tokens"]
    assert list(rec["boundaries"]) == ["128k", "256k", "384k", "500k"]
    assert len(rec["repositories"]) >= 2
    assert len(rec["trajectory_ids"]) >= 2
    assert ids.read_ids(out_path)["long500"] == doc["segments"][0]["ids"]

    # Re-run without --record verifies sha256 and exits 0
    assert cli.main(["longgate-long500", "--out", str(out_path), "--manifest", str(lg_manifest)]) == 0

    # Tamper with manifest sha256 -> fails
    man["entries"]["long500_ids"]["sha256"] = "0" * 64
    lg_manifest.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["longgate-long500", "--out", str(out_path), "--manifest", str(lg_manifest)]) == 1
    assert "sha256" in capsys.readouterr().err
