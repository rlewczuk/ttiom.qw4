# SPDX-License-Identifier: Apache-2.0
"""ttiom-quality retrieval-sample CLI: writes prompt.ids.json and sample.json, records and verifies manifest."""

import json

import pytest

from ttiom import testing
from ttiom.client.encoder import encoder
from ttiom.quality import cli, ids, sessions
from ttiom.ref.calibration import sources

from .test_sessions import retrieval_corpus, write_parquet


@pytest.fixture
def env(tmp_path, monkeypatch):
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    enc = encoder(tmp_path / "ckpt")
    parquet = write_parquet(tmp_path / "source.parquet", retrieval_corpus())
    manifest_path = tmp_path / "qwen4-retrieval.json"
    recipe = {
        "dataset": "nvidia/Open-SWE-Traces",
        "license": "CC-BY-4.0",
        "revision": "rev",
        "path": "source.parquet",
        "size": parquet.stat().st_size,
        "sha256": "0" * 64,
        "url": "https://example.invalid/source.parquet",
        "filters": sessions.FILTERS,
        "seed": sessions.RETRIEVAL_SEED,
        "effort": "xhigh",
        "depths": list(sessions.RETRIEVAL_DEPTHS),
        "reserve": 64,
    }
    manifest_path.write_text(json.dumps({"recipe": recipe, "results": {}}, indent=1) + "\n")
    monkeypatch.setattr(sessions, "RETRIEVAL_MANIFEST", manifest_path)
    monkeypatch.setattr(sessions, "qwen4_encoder", lambda: enc)
    monkeypatch.setattr(sources, "fetch_file", lambda entry, dest: (parquet, False))
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    return tmp_path, manifest_path


def test_retrieval_sample_cli_record_and_verify(env, capsys):
    tmp_path, manifest_path = env
    out = tmp_path / "out"
    # Without --record and with empty results, verification fails with exit 1
    assert cli.main(["retrieval-sample", "--context-length", "4000", "--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert "no entry" in err

    # --record writes prompt.ids.json, sample.json, and records results["4000"] in manifest
    assert cli.main(["retrieval-sample", "--context-length", "4000", "--out", str(out), "--record"]) == 0
    prompt_ids = ids.read_ids(out / "prompt.ids.json")
    assert list(prompt_ids) == ["prompt"]
    sample_json = json.loads((out / "sample.json").read_text())
    manifest = json.loads(manifest_path.read_text())
    assert manifest["results"]["4000"] == sample_json
    assert sample_json["context_length"] == 4000
    assert sample_json["prompt_tokens"] == len(prompt_ids["prompt"])
    assert len(sample_json["facts"]) == 3

    # Verification now succeeds with exit 0
    assert cli.main(["retrieval-sample", "--context-length", "4000", "--out", str(out)]) == 0

    # Tampering with the manifest causes exit 1 naming the differing field
    manifest["results"]["4000"]["prompt_tokens"] += 1
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    assert cli.main(["retrieval-sample", "--context-length", "4000", "--out", str(out)]) == 1
    assert "prompt_tokens" in capsys.readouterr().err


def test_retrieval_sample_cli_default_out_dir(env):
    tmp_path, _ = env
    assert cli.main(["retrieval-sample", "--context-length", "4000", "--record"]) == 0
    default_dir = tmp_path / "data" / "teacher-qwen4" / "retrieval" / "4000"
    assert (default_dir / "prompt.ids.json").is_file()
    assert (default_dir / "sample.json").is_file()
