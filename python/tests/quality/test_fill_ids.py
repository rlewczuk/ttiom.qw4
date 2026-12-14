# SPDX-License-Identifier: Apache-2.0
"""ttiom-quality fill-ids: cycling, cutting, ordering, determinism, format, and refusals."""

import json

import pytest

from ttiom.quality import cli, ids


def _source(tokenizer: str, segments: list[tuple[str, list[int]]]) -> dict:
    return {
        "version": "v1",
        "seg_tokens": max((len(s) for _, s in segments), default=0),
        "tokenizer": tokenizer,
        "segments": [{"name": name, "ids": vals} for name, vals in segments],
    }


def test_fill_ids_order_cycle_and_cut():
    src_a = _source("sha-1", [("s1", [1, 2]), ("s2", [3])])
    src_b = _source("sha-1", [("s3", [4, 5])])
    out = ids.fill_ids([src_a, src_b], 12)
    assert out == {
        "version": "v1",
        "seg_tokens": 12,
        "tokenizer": "sha-1",
        "segments": [{"name": "fill", "ids": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2]}],
    }
    # Cut shorter than sources.
    short = ids.fill_ids([src_a, src_b], 4)
    assert short["segments"] == [{"name": "fill", "ids": [1, 2, 3, 4]}]


def test_fill_ids_refuses_mismatched_tokenizers_and_bad_n():
    src_a = _source("sha-1", [("s1", [1, 2])])
    src_b = _source("sha-2", [("s2", [3, 4])])
    with pytest.raises(ValueError, match=r"a\.ids\.json.*b\.ids\.json"):
        ids.fill_ids([src_a, src_b], 4, labels=["a.ids.json", "b.ids.json"])
    with pytest.raises(ValueError, match="tokens"):
        ids.fill_ids([src_a], 0)
    with pytest.raises(ValueError, match="tokens"):
        ids.fill_ids([src_a], -5)
    with pytest.raises(ValueError, match="source"):
        ids.fill_ids([], 4)
    with pytest.raises(ValueError, match="empty"):
        ids.fill_ids([_source("sha-1", [("s1", [])])], 4)


def test_cli_fill_ids_deterministic_and_round_trips(tmp_path):
    a = tmp_path / "a.ids.json"
    b = tmp_path / "b.ids.json"
    ids.write_ids(a, _source("sha-qwen4", [("long", [10, 20, 30])]))
    ids.write_ids(b, _source("sha-qwen4", [("code", [40]), ("docs", [50, 60])]))

    out1 = tmp_path / "out1.ids.json"
    out2 = tmp_path / "out2.ids.json"
    assert cli.main(["fill-ids", "--tokens", "10", "--out", str(out1), str(a), str(b)]) == 0
    assert cli.main(["fill-ids", "--tokens", "10", "--out", str(out2), str(a), str(b)]) == 0
    assert out1.read_bytes() == out2.read_bytes()

    parsed = json.loads(out1.read_text())
    assert parsed["version"] == "v1"
    assert parsed["seg_tokens"] == 10
    assert parsed["tokenizer"] == "sha-qwen4"
    assert ids.read_ids(out1) == {"fill": [10, 20, 30, 40, 50, 60, 10, 20, 30, 40]}


def test_cli_fill_ids_refusals(tmp_path, capsys):
    a = tmp_path / "a.ids.json"
    b = tmp_path / "b.ids.json"
    ids.write_ids(a, _source("sha-1", [("s1", [1, 2])]))
    ids.write_ids(b, _source("sha-2", [("s2", [3, 4])]))
    out = tmp_path / "out.ids.json"

    assert cli.main(["fill-ids", "--tokens", "0", "--out", str(out), str(a)]) == 2
    assert cli.main(["fill-ids", "--tokens", "5", "--out", str(out), str(a), str(b)]) == 1
    err = capsys.readouterr().err
    assert str(a) in err and str(b) in err
