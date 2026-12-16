# SPDX-License-Identifier: Apache-2.0
"""Tests for ttiom.quality.agent_fixtures and the ttiom-quality longgate-agent CLI."""

import json

import pytest

from ttiom import testing
from ttiom.quality import agent_fixtures


@pytest.fixture
def tok(tmp_path, monkeypatch):
    return testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)


def _traffic_line(direction: str, payload: dict | str) -> str:
    line = payload if isinstance(payload, str) else json.dumps(payload)
    return json.dumps({"type": "engine_traffic", "dir": direction, "line": line})


def test_parse_server_log_pairs_in_out_handles_prompt_forms_and_skips_malformed(tmp_path, tok):
    im_start = tok.special_tokens["<|im_start|>"]
    im_end = tok.special_tokens["<|im_end|>"]
    r1_tokens = [im_start, *tok.tokenize_segment("user\nhi", allow_special=False), im_end]
    log = tmp_path / "server.log"
    lines = [
        "",
        "not json at all",
        json.dumps({"type": "info", "msg": "boot"}),
        _traffic_line("in", "not-json-inner"),
        _traffic_line("in", {"type": "count", "id": "c1", "tokens": [1, 2]}),
        # Request 1: tokens prompt
        _traffic_line("in", {"type": "generate", "id": "r1", "tokens": r1_tokens, "grammar": "root ::= 'a'"}),
        # Request 2: parts prompt interleaved with r1 output
        _traffic_line(
            "in",
            {
                "type": "generate",
                "id": "r2",
                "parts": [{"special": "<|im_start|>"}, "user\nhey", {"special": "<|im_end|>"}],
                "grammar": "root ::= 'b'",
            },
        ),
        _traffic_line("out", {"type": "token", "id": "r1", "token": 10, "text": "x", "ms": 1.0}),
        _traffic_line("out", {"type": "token", "id": "r2", "token": 20, "text": "y", "ms": 1.0}),
        _traffic_line("out", {"type": "token", "id": "r1", "token": 11, "text": "z", "ms": 1.0}),
        _traffic_line("out", {"type": "final", "id": "r1", "finish_reason": "stop"}),
        # Request 3: text prompt without grammar
        _traffic_line("in", {"type": "generate", "id": "r3", "text": "<|im_start|>user\nok<|im_end|>"}),
        _traffic_line("out", {"type": "token", "id": "r3", "token": 30, "text": "!", "ms": 1.0}),
        _traffic_line("out", "malformed-out"),
    ]
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    reqs = agent_fixtures.parse_server_log(log, tok=tok)
    assert [r.request_id for r in reqs] == ["r1", "r2", "r3"]
    assert reqs[0].prompt_ids == r1_tokens
    assert reqs[0].output_ids == [10, 11]
    assert reqs[0].grammar == "root ::= 'a'"
    assert reqs[1].prompt_ids == [im_start, *tok.tokenize_segment("user\nhey", allow_special=False), im_end]
    assert reqs[1].output_ids == [20]
    assert reqs[1].grammar == "root ::= 'b'"
    assert reqs[2].prompt_ids == tok.tokenize_segment("<|im_start|>user\nok<|im_end|>", allow_special=True)
    assert reqs[2].output_ids == [30]
    assert reqs[2].grammar is None


def test_select_longest_chain_picks_longest_append_only_session_among_interleaved():
    reqs = [
        agent_fixtures.LogRequest("a1", [1, 2], [3], "g1", {}),
        agent_fixtures.LogRequest("b1", [9, 8], [7], "gb1", {}),
        agent_fixtures.LogRequest("a2", [1, 2, 3, 4], [5], "g2", {}),
        agent_fixtures.LogRequest("b2", [9, 8, 7, 6], [5], "gb2", {}),
        # Fork from a1 that does not extend a2
        agent_fixtures.LogRequest("a_fork", [1, 2, 99], [100], "gf", {}),
        agent_fixtures.LogRequest("a3", [1, 2, 3, 4, 5, 6], [7, 8], "g3", {}),
    ]

    chain, raw_ids = agent_fixtures.select_longest_chain(reqs)
    assert [r.request_id for r in chain] == ["a1", "a2", "a3"]
    assert raw_ids == [1, 2, 3, 4, 5, 6, 7, 8]


def _encode_messages_with_two_systems(enc, tools, turns):
    """Render a conversation with two leading system turns (effort+tools, then harness prompt) plus turns."""
    messages = [
        {"role": "system", "content": "harness system prompt"},
        *turns,
    ]
    segs = enc.encode(messages, tools, add_generation_prompt=True, reasoning_effort="xhigh", preserve_thinking=True)
    ids: list[int] = []
    for s in segs:
        ids.extend(enc.tok.tokenize_segment(s.text, allow_special=s.allow_special))
    return ids


def test_extract_cuts_and_tool_schemas_from_two_system_conversation(tmp_path, monkeypatch):
    from ttiom.client.encoder import encoder

    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    enc = encoder(tmp_path / "ckpt")
    tok = enc.tok
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run command",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"],
                },
            },
        },
    ]

    # Turn 1: user asks -> assistant thinks + calls read_file
    p1 = _encode_messages_with_two_systems(enc, tools, [{"role": "user", "content": "inspect foo.py"}])
    out1 = tok.tokenize_segment(
        "let me read it</think>\n<tool_call>\n<function=read_file>\n"
        "<parameter=path>\nfoo.py\n</parameter>\n</function>\n</tool_call><|im_end|>",
        allow_special=True,
    )
    # Turn 2: tool result -> assistant thinks + replies with prose (no tool call)
    t1_msgs = [
        {"role": "user", "content": "inspect foo.py"},
        {
            "role": "assistant",
            "reasoning_content": "let me read it",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "foo.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "print(1)"},
    ]
    p2 = _encode_messages_with_two_systems(enc, tools, t1_msgs)
    out2 = tok.tokenize_segment("looks fine</think>All good.<|im_end|>", allow_special=True)

    # Turn 3: user follow-up -> assistant thinks + calls bash
    t2_msgs = [
        *t1_msgs,
        {"role": "assistant", "reasoning_content": "looks fine", "content": "All good."},
        {"role": "user", "content": "run tests"},
    ]
    p3 = _encode_messages_with_two_systems(enc, tools, t2_msgs)
    out3 = tok.tokenize_segment(
        "running</think>\n<tool_call>\n<function=bash>\n"
        "<parameter=cmd>\npytest\n</parameter>\n</function>\n</tool_call><|im_end|>",
        allow_special=True,
    )

    chain = [
        agent_fixtures.LogRequest("r1", p1, out1, "grammar-1", {}),
        agent_fixtures.LogRequest("r2", p2, out2, "grammar-2", {}),
        agent_fixtures.LogRequest("r3", p3, out3, "grammar-3", {}),
    ]
    raw_ids = p3 + out3

    pad_insert_pos = agent_fixtures.find_pad_insert_pos(raw_ids, tok)
    prefix_text = tok.decode(raw_ids[:pad_insert_pos])
    suffix_text = tok.decode(raw_ids[pad_insert_pos:])
    assert prefix_text.count("<|im_start|>system\n") == 2
    assert suffix_text.startswith("<|im_start|>user\n")

    schemas = agent_fixtures.extract_tool_schemas(raw_ids[:pad_insert_pos], tok)
    assert set(schemas) == {"read_file", "bash"}
    assert schemas["read_file"]["required"] == ["path"]
    assert schemas["bash"]["required"] == ["cmd"]

    cuts = agent_fixtures.extract_cuts(chain, raw_ids, schemas, tok)
    assert len(cuts) == 2
    assert [c["tool_name"] for c in cuts] == ["read_file", "bash"]
    assert cuts[0]["arguments"] == {"path": "foo.py"}
    assert cuts[1]["arguments"] == {"cmd": "pytest"}
    assert cuts[0]["grammar"] == "grammar-1"
    assert cuts[1]["grammar"] == "grammar-3"
    assert cuts[0]["tool_schemas"] == schemas
    for c in cuts:
        pos = c["position"]
        ref = c["ref_call_ids"]
        assert raw_ids[pos - 1] == tok.special_tokens["</think>"]
        assert raw_ids[pos : pos + len(ref)] == ref
        assert ref[-1] == tok.special_tokens["<|im_end|>"]


def test_select_cut_window_shrinks_when_raw_span_exceeds_depth_window():
    # L=4000, reserve=200 => cut bounds [3400, 3800], max span = 400.
    # 6 cuts spaced by 100 tokens: positions 100, 200, 300, 400, 500, 600 (total span 500 > 400).
    raw_ids = list(range(700))
    cuts = [
        {
            "cut_id": f"cut-{i:03d}",
            "position": 100 + i * 100,
            "grammar": "g",
            "tool_schemas": {},
            "ref_call_ids": [1, 2, 3],
            "tool_name": "bash",
            "arguments": {},
        }
        for i in range(6)
    ]

    window, trim_end, min_pad, max_pad = agent_fixtures.select_cut_window(
        raw_ids, cuts, context_length=4000, min_cuts=4, reserve=200
    )
    assert len(window) == 5  # 5 cuts have span 400, fitting [3400, 3800] exactly
    assert min_pad <= max_pad
    assert window[0]["position"] + min_pad >= 3400
    assert window[-1]["position"] + max_pad <= 3800
    assert trim_end + max_pad <= 4000
    assert trim_end >= window[-1]["position"] + len(window[-1]["ref_call_ids"])


def test_build_fixture_relaxes_window_by_one_cut_when_longest_window_slack_is_too_narrow(tmp_path, monkeypatch):
    from ttiom.client.encoder import encoder

    from .test_sessions import FILTERS, retrieval_corpus, write_parquet

    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    enc = encoder(tmp_path / "ckpt")
    tok = enc.tok
    parquet = write_parquet(tmp_path / "pad.parquet", retrieval_corpus())

    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
            },
        }
    ]
    turns: list[dict] = [{"role": "user", "content": "start"}]
    chain: list[agent_fixtures.LogRequest] = []
    for k in range(4):
        prompt_ids = _encode_messages_with_two_systems(enc, tools, turns)
        cmd = f"step-{k}"
        out_ids = tok.tokenize_segment(
            f"think {k}</think>\n<tool_call>\n<function=bash>\n"
            f"<parameter=cmd>\n{cmd}\n</parameter>\n</function>\n</tool_call><|im_end|>",
            allow_special=True,
        )
        chain.append(agent_fixtures.LogRequest(f"r{k}", prompt_ids, out_ids, f"g-{k}", {}))
        turns.append(
            {
                "role": "assistant",
                "reasoning_content": f"think {k}",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{k}",
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"cmd": cmd})},
                    }
                ],
            }
        )
        turns.append({"role": "tool", "tool_call_id": f"c{k}", "content": "x" * 120})

    raw_ids = chain[-1].prompt_ids + chain[-1].output_ids
    pad_insert = agent_fixtures.find_pad_insert_pos(raw_ids, tok)
    schemas = agent_fixtures.extract_tool_schemas(raw_ids[:pad_insert], tok)
    cuts = agent_fixtures.extract_cuts(chain, raw_ids, schemas, tok)
    span_4 = cuts[-1]["position"] - cuts[0]["position"]
    # Choose L and reserve so all 4 cuts fit with 0 tokens of slack (impossible for a multi-token turn boundary),
    # while 3 cuts fit with generous slack.
    L = 8192
    min_pos = int(-(-0.85 * L // 1))
    reserve = L - (min_pos + span_4)
    w4, _, min_p4, max_p4 = agent_fixtures.select_cut_window(
        raw_ids, cuts, context_length=L, min_cuts=3, reserve=reserve
    )
    assert len(w4) == 4 and min_p4 == max_p4

    fixture = agent_fixtures.build_fixture(
        harness="opencode",
        depth="4k",
        context_length=L,
        chain=chain,
        raw_ids=raw_ids,
        parquet=parquet,
        effort="xhigh",
        filters=FILTERS,
        encoder=enc,
        min_cuts=3,
        reserve=reserve,
    )
    assert len(fixture.cuts_doc["cuts"]) == 3
    padded_ids = fixture.ids_doc["segments"][0]["ids"]
    assert len(padded_ids) <= L
    for cut in fixture.cuts_doc["cuts"]:
        assert min_pos <= cut["position"] <= L - reserve
        assert padded_ids[cut["position"] : cut["position"] + len(cut["ref_call_ids"])] == cut["ref_call_ids"]


def test_build_fixture_pads_after_system_block_satisfies_bounds_and_is_deterministic(tmp_path, monkeypatch):
    from ttiom.client.encoder import encoder

    from .test_sessions import FILTERS, retrieval_corpus, write_parquet

    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    enc = encoder(tmp_path / "ckpt")
    tok = enc.tok
    parquet = write_parquet(tmp_path / "pad.parquet", retrieval_corpus())

    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
            },
        }
    ]
    # Build a 3-turn tool-call conversation with two leading system turns.
    turns: list[dict] = [{"role": "user", "content": "start"}]
    chain: list[agent_fixtures.LogRequest] = []
    for k in range(3):
        prompt_ids = _encode_messages_with_two_systems(enc, tools, turns)
        cmd = f"step-{k}"
        out_ids = tok.tokenize_segment(
            f"think {k}</think>\n<tool_call>\n<function=bash>\n"
            f"<parameter=cmd>\n{cmd}\n</parameter>\n</function>\n</tool_call><|im_end|>",
            allow_special=True,
        )
        chain.append(agent_fixtures.LogRequest(f"r{k}", prompt_ids, out_ids, f"g-{k}", {}))
        turns.append(
            {
                "role": "assistant",
                "reasoning_content": f"think {k}",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{k}",
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"cmd": cmd})},
                    }
                ],
            }
        )
        turns.append({"role": "tool", "tool_call_id": f"c{k}", "content": f"ok {k}"})

    raw_ids = chain[-1].prompt_ids + chain[-1].output_ids
    L, reserve = 4096, 128

    a = agent_fixtures.build_fixture(
        harness="opencode",
        depth="4k",
        context_length=L,
        chain=chain,
        raw_ids=raw_ids,
        parquet=parquet,
        effort="xhigh",
        filters=FILTERS,
        encoder=enc,
        min_cuts=3,
        reserve=reserve,
    )
    b = agent_fixtures.build_fixture(
        harness="opencode",
        depth="4k",
        context_length=L,
        chain=chain,
        raw_ids=raw_ids,
        parquet=parquet,
        effort="xhigh",
        filters=FILTERS,
        encoder=enc,
        min_cuts=3,
        reserve=reserve,
    )
    assert a.ids_doc == b.ids_doc
    assert a.cuts_doc == b.cuts_doc

    padded_ids = a.ids_doc["segments"][0]["ids"]
    assert a.ids_doc["version"] == "v1"
    assert a.ids_doc["seg_tokens"] == len(padded_ids)
    assert len(padded_ids) <= L
    assert a.cuts_doc["pad_tokens"] > 0

    # Leading system+tools prefix preserved verbatim; padding starts with <|im_start|>user\n
    pad_pos = a.cuts_doc["pad_insert_pos"]
    pad_len = a.cuts_doc["pad_tokens"]
    assert padded_ids[:pad_pos] == raw_ids[:pad_pos]
    pad_text = tok.decode(padded_ids[pad_pos : pad_pos + pad_len])
    assert pad_text.startswith("<|im_start|>user\n")
    assert "<|im_start|>system\n" not in pad_text

    # Every cut lies in [ceil(0.85 * L), L - reserve] and slice-matches padded_ids
    min_pos = int(-(-0.85 * L // 1))
    max_pos = L - reserve
    assert len(a.cuts_doc["cuts"]) == 3
    for cut in a.cuts_doc["cuts"]:
        pos = cut["position"]
        ref = cut["ref_call_ids"]
        assert min_pos <= pos <= max_pos
        assert padded_ids[pos - 1] == tok.special_tokens["</think>"]
        assert padded_ids[pos : pos + len(ref)] == ref
        assert cut["tool_name"] == "bash"
        assert cut["tool_name"] in cut["tool_schemas"]


def test_longgate_agent_cli_record_merge_verify_and_help(tmp_path, monkeypatch, capsys):
    import hashlib

    from ttiom.client.encoder import encoder
    from ttiom.quality import cli, ids

    from .test_sessions import retrieval_corpus, write_parquet

    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    enc = encoder(tmp_path / "ckpt")
    tok = enc.tok
    monkeypatch.setattr(agent_fixtures, "qwen4_encoder", lambda: enc)
    monkeypatch.setattr(agent_fixtures, "DEPTH_LENGTHS", {"256k": 4096, "500k": 4096})
    monkeypatch.setattr(agent_fixtures, "MIN_CUTS", 3)
    monkeypatch.setattr(agent_fixtures, "CUT_RESERVE", 128)

    parquet = write_parquet(tmp_path / "pad.parquet", retrieval_corpus())
    monkeypatch.setattr(cli.sources, "fetch_file", lambda entry, cache: (parquet, 0))
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))

    # Build a synthetic server.log with 3 tool-call turns.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
            },
        }
    ]
    turns: list[dict] = [{"role": "user", "content": "start"}]
    log_lines: list[str] = []
    for k in range(3):
        prompt_ids = _encode_messages_with_two_systems(enc, tools, turns)
        cmd = f"cmd-{k}"
        out_ids = tok.tokenize_segment(
            f"think {k}</think>\n<tool_call>\n<function=bash>\n"
            f"<parameter=cmd>\n{cmd}\n</parameter>\n</function>\n</tool_call><|im_end|>",
            allow_special=True,
        )
        log_lines.append(
            _traffic_line("in", {"type": "generate", "id": f"r{k}", "tokens": prompt_ids, "grammar": f"g-{k}"})
        )
        for tid in out_ids:
            log_lines.append(
                _traffic_line("out", {"type": "token", "id": f"r{k}", "token": tid, "text": "", "ms": 1.0})
            )
        turns.append(
            {
                "role": "assistant",
                "reasoning_content": f"think {k}",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{k}",
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"cmd": cmd})},
                    }
                ],
            }
        )
        turns.append({"role": "tool", "tool_call_id": f"c{k}", "content": f"ok {k}"})

    log_dir = tmp_path / "20261214T000000Z-opencode"
    log_dir.mkdir()
    log_path = log_dir / "server.log"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # --help works and exits 0
    assert cli.main(["longgate-agent", "--help"]) == 0
    assert "longgate-agent" in cli.COMMANDS

    out = tmp_path / "out"
    manifest = tmp_path / "qwen4.json"
    # Pre-seed an unrelated sibling entry to verify merge preserves it.
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": {
                    "other.entry": {"root": "repo", "path": "x", "sha256": "0" * 64, "host": "ttb1", "recipe": {}}
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Without --record, missing entry returns 1
    assert (
        cli.main(
            [
                "longgate-agent",
                "--harness",
                "opencode",
                "--log",
                str(log_path),
                "--out",
                str(out),
                "--depths",
                "256k",
                "--manifest",
                str(manifest),
            ]
        )
        == 1
    )

    # With --record, writes files and merges into manifest with sorted keys
    assert (
        cli.main(
            [
                "longgate-agent",
                "--harness",
                "opencode",
                "--log",
                str(log_path),
                "--out",
                str(out),
                "--depths",
                "256k",
                "--manifest",
                str(manifest),
                "--record",
            ]
        )
        == 0
    )

    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert m["version"] == 1
    assert "other.entry" in m["entries"]
    assert "agent.opencode.256k.ids" in m["entries"]
    assert "agent.opencode.256k.cuts" in m["entries"]

    ids_path = out / "opencode-256k.ids.json"
    cuts_path = out / "opencode-256k.cuts.json"
    assert hashlib.sha256(ids_path.read_bytes()).hexdigest() == m["entries"]["agent.opencode.256k.ids"]["sha256"]
    assert hashlib.sha256(cuts_path.read_bytes()).hexdigest() == m["entries"]["agent.opencode.256k.cuts"]["sha256"]
    assert m["entries"]["agent.opencode.256k.ids"]["root"] == "data_dir"
    assert m["entries"]["agent.opencode.256k.ids"]["path"] == "longgate/agent/opencode-256k.ids.json"
    assert m["entries"]["agent.opencode.256k.ids"]["host"] == "ttb1"
    assert list(ids.read_ids(ids_path)) == ["opencode-256k"]

    # Without --record, matching hashes return 0
    fresh = tmp_path / "fresh"
    assert (
        cli.main(
            [
                "longgate-agent",
                "--harness",
                "opencode",
                "--log",
                str(log_path),
                "--out",
                str(fresh),
                "--depths",
                "256k",
                "--manifest",
                str(manifest),
            ]
        )
        == 0
    )

    # Corrupted manifest hash returns 1
    m["entries"]["agent.opencode.256k.ids"]["sha256"] = "f" * 64
    manifest.write_text(json.dumps(m) + "\n", encoding="utf-8")
    capsys.readouterr()
    assert (
        cli.main(
            [
                "longgate-agent",
                "--harness",
                "opencode",
                "--log",
                str(log_path),
                "--out",
                str(fresh),
                "--depths",
                "256k",
                "--manifest",
                str(manifest),
            ]
        )
        == 1
    )
    assert "sha256" in capsys.readouterr().err
