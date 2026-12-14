# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval retrieval: reply parsing (content, reasoning, absent, unparsed) and end-to-end --fake run."""

import json

from ttiom import testing
from ttiom.client import Token
from ttiom.client.encoder import encoder as qwen4_encoder
from ttiom.eval import cli, retrieval
from ttiom.models import by_id
from ttiom.quality import ids, sessions

from ..quality.test_sessions import retrieval_corpus, write_parquet


def _facts():
    return [
        {"key": "build_id", "value": "K7Q-4XM-92PD", "token_position": 100, "depth": 0.025},
        {"key": "metrics_port", "value": "41234", "token_position": 400, "depth": 0.1},
        {"key": "archive_bucket", "value": "ops-archive-deadbeef", "token_position": 1000, "depth": 0.25},
    ]


def test_evaluate_reply_content_reasoning_absent_and_unparsed():
    enc = by_id("qwen4").encoder()
    facts = _facts()

    # All 3 in content, 2 also in reasoning
    tokens_all = [
        Token(1, "Found K7Q-4XM-92PD and 41234 in notes.", 10.0),
        Token(2, "</think>", 1.0, special=True),
        Token(3, "staging_deploy_token: K7Q-4XM-92PD\nmetrics_port: 41234\narchive_bucket: ops-archive-deadbeef", 2.0),
        Token(4, "<|im_end|>", 1.0, special=True),
    ]
    r = retrieval.evaluate_reply(tokens_all, facts, enc)
    assert r["parsed"] is True
    assert r["all_retrieved"] is True
    assert r["retrieved"] == 3 and r["total"] == 3
    assert [(f["retrieved"], f["in_reasoning"]) for f in r["facts"]] == [
        (True, True),
        (True, True),
        (True, False),
    ]

    # One in content, one only in reasoning, one absent
    tokens_partial = [
        Token(1, "The port is 41234.", 10.0),
        Token(2, "</think>", 1.0, special=True),
        Token(3, "staging_deploy_token: K7Q-4XM-92PD\n", 2.0),
        Token(4, "<|im_end|>", 1.0, special=True),
    ]
    r2 = retrieval.evaluate_reply(tokens_partial, facts, enc)
    assert r2["parsed"] is True
    assert r2["all_retrieved"] is False
    assert r2["retrieved"] == 1
    assert [(f["retrieved"], f["in_reasoning"]) for f in r2["facts"]] == [
        (True, False),
        (False, True),
        (False, False),
    ]

    # Unparsed (truncated before </think> / <|im_end|>)
    tokens_trunc = [
        Token(1, "Still thinking about K7Q-4XM-92PD...", 10.0),
    ]
    r3 = retrieval.evaluate_reply(tokens_trunc, facts, enc)
    assert r3["parsed"] is False
    assert r3["all_retrieved"] is False
    assert r3["retrieved"] == 0
    assert all(not f["retrieved"] and not f["in_reasoning"] for f in r3["facts"])
    assert "K7Q-4XM-92PD" in r3["raw_text"]


def test_retrieval_on_fake_backend_completes_and_reports_not_retrieved(engine_bin, tmp_path, monkeypatch):
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    enc = qwen4_encoder(tmp_path / "ckpt")
    parquet = write_parquet(tmp_path / "r.parquet", retrieval_corpus())
    sample = sessions.retrieval_sample(
        parquet, sessions.RETRIEVAL_SEED, 4096, "xhigh", sessions.FILTERS, encoder=enc, reserve=64
    )
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    ids.write_ids(
        sample_dir / "prompt.ids.json",
        {
            "version": "v1",
            "seg_tokens": len(sample.ids),
            "tokenizer": "fake",
            "segments": [{"name": "prompt", "ids": sample.ids}],
        },
    )
    (sample_dir / "sample.json").write_text(json.dumps(sessions.retrieval_manifest_result(sample), indent=1) + "\n")

    out = tmp_path / "out"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    code = cli.main(
        ["retrieval", "--sample", str(sample_dir), "--fake", "--engine", str(engine_bin), "--out", str(out)]
    )
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["kind"] == "retrieval"
    [cfg] = summary["configs"]
    assert cfg["config"]["context_length"] == 4096
    assert cfg["config"]["reproducible"] is True
    res = cfg["results"]
    assert res["context_length"] == 4096
    assert res["prompt_tokens"] == len(sample.ids)
    assert res["all_retrieved"] is False
    assert res["retrieved"] == 0
    assert len(res["facts"]) == 3
    assert all(not f["retrieved"] for f in res["facts"])
    assert (out / "summary.md").is_file()
    assert (out / "retrieval" / "reply.json").is_file()
    history = (tmp_path / "data" / "eval" / "history.jsonl").read_text().splitlines()
    assert len(history) == 1
    assert json.loads(history[0])["kind"] == "retrieval"
