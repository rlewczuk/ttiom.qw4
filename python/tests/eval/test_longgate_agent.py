# SPDX-License-Identifier: Apache-2.0
"""Tests for ttiom.eval.longgate.check_agent (Long Gate check (d): agentic replay)."""

from ttiom.client import Token


def _make_call_tokens(name: str, params: dict[str, str], *, include_end: bool = True) -> list[Token]:
    """Build a minimal Qwen4 post-</think> tool-call token stream for _Encoder.parse(thinking=False)."""
    toks = [Token(151657, "<tool_call>", 0.0, special=True)]
    body_parts = [f"\n<function={name}>\n"]
    for k, v in params.items():
        body_parts.append(f"<parameter={k}>\n{v}\n</parameter>\n")
    body_parts.append("</function>\n")
    toks.append(Token(100, "".join(body_parts), 0.0, special=False))
    toks.append(Token(151658, "</tool_call>", 0.0, special=True))
    if include_end:
        toks.append(Token(151645, "<|im_end|>", 0.0, special=True))
    return toks


def test_grammar_strip_think_prefix_and_preserve_rules():
    from ttiom.eval.longgate.check_agent import derive_post_think_grammar

    multi = 'root ::= .* <"</think>"> r0\nr0 ::= <"<tool_call>"> r1\nr1 ::= "ok" <"</tool_call>">\n'
    assert derive_post_think_grammar(multi) == (
        'root ::= r0\nr0 ::= <"<tool_call>"> r1\nr1 ::= "ok" <"</tool_call>">\n'
    )

    optional_calls = 'root ::= .* <"</think>"> .* r2?\nr2 ::= <"<tool_call>"> "x" <"</tool_call>">\n'
    assert derive_post_think_grammar(optional_calls) == (
        'root ::= .* r2?\nr2 ::= <"<tool_call>"> "x" <"</tool_call>">\n'
    )

    no_prefix = 'root ::= r0\nr0 ::= "hello"\n'
    assert derive_post_think_grammar(no_prefix) == no_prefix


def test_cut_selection_reduced_and_full():
    from ttiom.eval.longgate.check_agent import manifest_keys, select_cuts

    # Unsorted input to verify sorting by position
    cuts = [{"cut_id": f"cut-{i:03d}", "position": 1000 + (24 - i) * 10} for i in range(25)]
    full = select_cuts(cuts, "full")
    assert len(full) == 25
    assert [c["position"] for c in full] == sorted(c["position"] for c in cuts)

    reduced = select_cuts(cuts, "reduced")
    assert len(reduced) == 8
    # Evenly spaced indices over 0..24: [0, 3, 6, 10, 13, 17, 20, 24]
    expected_positions = [1000 + idx * 10 for idx in (0, 3, 6, 10, 13, 17, 20, 24)]
    assert [c["position"] for c in reduced] == expected_positions

    # Fewer than 8 cuts: keep all sorted
    small = cuts[:5]
    assert len(select_cuts(small, "reduced")) == 5

    # Manifest keys
    red_keys = manifest_keys("reduced", "exact")
    assert set(red_keys) == {
        "agent.opencode.256k.ids",
        "agent.opencode.256k.cuts",
        "agent.opencode.256k.teacher.tsv",
        "agent.opencode.256k.teacher.seg",
        "agent.omp.256k.ids",
        "agent.omp.256k.cuts",
        "agent.omp.256k.teacher.tsv",
        "agent.omp.256k.teacher.seg",
    }
    full_keys = manifest_keys("full", "numeric")
    assert set(full_keys) == set(red_keys) | {
        "agent.opencode.500k.ids",
        "agent.opencode.500k.cuts",
        "agent.omp.500k.ids",
        "agent.omp.500k.cuts",
    }


def test_score_reply_schema_validation_and_canonical_json():
    from ttiom.eval.longgate.check_agent import canonical_json_equal, score_reply

    schemas = {
        "read_file": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"},
                "opts": {"type": "object"},
            },
            "required": ["path"],
            "additionalProperties": False,
        }
    }
    ref_cut = {
        "tool_schemas": schemas,
        "tool_name": "read_file",
        "arguments": {"path": "a.py", "limit": 10, "opts": {"b": 2, "a": 1}},
    }

    # Canonical JSON equality: key order & whitespace invariant, bool vs int distinct
    assert canonical_json_equal({"a": 1, "b": [True, 2]}, {"b": [True, 2], "a": 1})
    assert not canonical_json_equal({"flag": True}, {"flag": 1})
    assert not canonical_json_equal({"flag": False}, {"flag": 0})

    # Valid call with reordered keys and extra whitespace in nested JSON object
    ok_tokens = _make_call_tokens("read_file", {"opts": '{ "a" : 1 , "b" : 2 }', "limit": "10", "path": "a.py"})
    res = score_reply(ok_tokens, ref_cut)
    assert res["parsed"] is True
    assert res["schema_valid"] is True
    assert res["tool_arg_match"] is True

    # Valid schema, different argument value -> schema_valid True, tool_arg_match False
    diff_arg = _make_call_tokens("read_file", {"path": "b.py", "limit": "10"})
    res_diff = score_reply(diff_arg, ref_cut)
    assert res_diff["schema_valid"] is True
    assert res_diff["tool_arg_match"] is False

    # Missing required field -> schema_valid False
    missing_req = _make_call_tokens("read_file", {"limit": "10"})
    res_miss = score_reply(missing_req, ref_cut)
    assert res_miss["parsed"] is True
    assert res_miss["schema_valid"] is False
    assert res_miss["tool_arg_match"] is False

    # Wrong type (string instead of integer) -> schema_valid False
    wrong_type = _make_call_tokens("read_file", {"path": "a.py", "limit": '"ten"'})
    res_type = score_reply(wrong_type, ref_cut)
    assert res_type["parsed"] is True
    assert res_type["schema_valid"] is False

    # Unknown tool -> schema_valid False
    unknown_tool = _make_call_tokens("delete_all", {"path": "a.py"})
    res_unk = score_reply(unknown_tool, ref_cut)
    assert res_unk["parsed"] is True
    assert res_unk["schema_valid"] is False
    assert res_unk["tool_arg_match"] is False

    # Unterminated reply (no <|im_end|>) -> parse fails
    truncated = _make_call_tokens("read_file", {"path": "a.py"}, include_end=False)
    res_trunc = score_reply(truncated, ref_cut)
    assert res_trunc["parsed"] is False
    assert res_trunc["schema_valid"] is False
    assert res_trunc["tool_arg_match"] is False


# --- Step 3: Call-token KL and evaluate() verdict rules


def _make_score_event(
    pos: int, target: int, top_lp_0: float = -0.1, top_lp_1: float = -2.5, req_id: str = "r1"
) -> dict:
    top = [[target, top_lp_0], [(target + 1) % 64 + 3, top_lp_1]]
    used = {top[0][0], top[1][0]}
    tid = 3
    while len(top) < 64:
        if tid not in used:
            top.append([tid, -10.0])
            used.add(tid)
        tid += 1
    return {
        "type": "score",
        "id": req_id,
        "pos": pos,
        "target": target,
        "logp": top_lp_0,
        "argmax": target,
        "logp_argmax": top_lp_0,
        "logp_eos": -10.0,
        "top": top,
    }


def _write_scores_jsonl(path, records: list[tuple[str, list[dict]]]) -> None:
    import json

    lines = []
    for cut_id, events in records:
        for ev in events:
            lines.append(json.dumps({"cut_id": cut_id, "event": ev}, sort_keys=True))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _make_fixture_payload(
    tmp_path,
    tag: str,
    harness: str,
    depth: str,
    cuts_spec: list[dict],
    *,
    teacher_tsv=None,
) -> dict:
    from ttiom.eval.longgate.check_agent import reply_digest, score_digest

    scores_path = tmp_path / f"{tag}-{harness}-{depth}.scores.jsonl"
    score_records: list[tuple[str, list[dict]]] = []
    cut_entries: list[dict] = []
    for spec in cuts_spec:
        cid = spec["cut_id"]
        events = spec["events"]
        score_records.append((cid, events))
        gen_tokens = list(spec["gen_tokens"])
        finish_reason = spec.get("finish_reason", "stop")
        cut_entries.append(
            {
                "cut_id": cid,
                "position": spec["position"],
                "ref_call_ids": list(spec.get("ref_call_ids", gen_tokens)),
                "gen_tokens": gen_tokens,
                "finish_reason": finish_reason,
                "gen_top2_margins": list(spec.get("gen_top2_margins", [2.4] * len(gen_tokens))),
                "schema_valid": bool(spec.get("schema_valid", True)),
                "tool_arg_match": bool(spec.get("tool_arg_match", True)),
                "reply_sha256": reply_digest(cid, gen_tokens, finish_reason),
                "score_sha256": score_digest(events),
            }
        )
    _write_scores_jsonl(scores_path, score_records)
    return {
        "harness": harness,
        "depth": depth,
        "segment_name": f"{harness}-{depth}",
        "scores_path": str(scores_path),
        "teacher_tsv": str(teacher_tsv) if teacher_tsv is not None else None,
        "cuts": cut_entries,
    }


def test_call_token_kl_vs_base_and_teacher(tmp_path):
    import pytest

    from ttiom.eval.longgate.check_agent import compute_call_token_kl, evaluate
    from ttiom.eval.scoring import row as score_row
    from ttiom.quality.rows import write_rows

    # Build a 2-cut fixture with known score events
    base_ev0 = [_make_score_event(9, 10, -0.1, -2.5), _make_score_event(10, 11, -0.2, -2.0)]
    base_ev1 = [_make_score_event(19, 12, -0.1, -2.5)]
    # Shifted distribution for run -> positive KL against baseline and teacher
    run_ev0 = [_make_score_event(9, 10, -0.5, -1.0), _make_score_event(10, 11, -0.6, -1.0)]
    run_ev1 = [_make_score_event(19, 12, -0.5, -1.0)]

    # Teacher rows match base_ev0 + base_ev1
    teacher_path = tmp_path / "teacher.tsv"
    write_rows(teacher_path, {"opencode-256k": [score_row(e) for e in [*base_ev0, *base_ev1]]}, eos=1)

    # Pure helper check: identical rows -> KL == 0, shifted rows -> KL > 0
    zero_kl, n_zero = compute_call_token_kl(
        {"cut-000": {e["pos"]: score_row(e) for e in base_ev0}},
        {"cut-000": {e["pos"]: score_row(e) for e in base_ev0}},
    )
    assert n_zero == 2 and zero_kl == pytest.approx(0.0, abs=1e-12)

    pos_kl, n_pos = compute_call_token_kl(
        {"cut-000": {e["pos"]: score_row(e) for e in run_ev0}},
        {"cut-000": {e["pos"]: score_row(e) for e in base_ev0}},
    )
    assert n_pos == 2 and pos_kl > 0.0

    # Through evaluate(): check pooled metrics vs base and vs teacher
    base_fix = _make_fixture_payload(
        tmp_path,
        "base",
        "opencode",
        "256k",
        [
            {"cut_id": "cut-000", "position": 10, "gen_tokens": [10, 11], "events": base_ev0},
            {"cut_id": "cut-001", "position": 20, "gen_tokens": [12], "events": base_ev1},
        ],
        teacher_tsv=teacher_path,
    )
    run_fix = _make_fixture_payload(
        tmp_path,
        "run",
        "opencode",
        "256k",
        [
            {"cut_id": "cut-000", "position": 10, "gen_tokens": [10, 11], "events": run_ev0},
            {"cut_id": "cut-001", "position": 20, "gen_tokens": [12], "events": run_ev1},
        ],
        teacher_tsv=teacher_path,
    )
    res = evaluate(
        {"reduced-needles-agent": {"fixtures": {"opencode-256k": run_fix}}},
        {"full-agent-opencode-256k": {"fixtures": {"opencode-256k": base_fix}}},
        "reduced",
        "numeric",
    )
    d256 = res.metrics["by_depth"]["256k"]
    assert d256["cuts"] == 2
    assert d256["call_token_kl_vs_base"] > 0.0
    assert d256["call_token_kl_vs_teacher"] == pytest.approx(d256["call_token_kl_vs_base"], rel=1e-5)


def test_evaluate_verdict_exact_reordered_numeric(tmp_path):
    from ttiom.eval.longgate import verdicts
    from ttiom.eval.longgate.check_agent import evaluate

    ev_a = [_make_score_event(9, 10, -0.1, -2.5, req_id="base-r1")]
    ev_a_same_other_id = [_make_score_event(9, 10, -0.1, -2.5, req_id="run-r99")]
    ev_a_1bit = [_make_score_event(9, 10, -0.100001, -2.5, req_id="run-r99")]

    base_fix = _make_fixture_payload(
        tmp_path,
        "base",
        "opencode",
        "256k",
        [
            {
                "cut_id": "cut-000",
                "position": 10,
                "gen_tokens": [10, 11],
                "gen_top2_margins": [0.5, 5e-4],
                "events": ev_a,
            }
        ],
    )
    base_data = {"full-agent-opencode-256k": {"fixtures": {"opencode-256k": base_fix}}}

    # 1. exact: identical reply + score (different request id ignored) -> pass
    same_fix = _make_fixture_payload(
        tmp_path,
        "same",
        "opencode",
        "256k",
        [{"cut_id": "cut-000", "position": 10, "gen_tokens": [10, 11], "events": ev_a_same_other_id}],
    )
    res_exact_ok = evaluate({"job": {"fixtures": {"opencode-256k": same_fix}}}, base_data, "reduced", "exact")
    v, _ = verdicts.evaluate_verdict("exact", {"d": res_exact_ok})
    assert v == "pass"

    # exact: 1-bit score diff -> fail
    score_diff_fix = _make_fixture_payload(
        tmp_path,
        "sdiff",
        "opencode",
        "256k",
        [{"cut_id": "cut-000", "position": 10, "gen_tokens": [10, 11], "events": ev_a_1bit}],
    )
    res_sdiff = evaluate({"job": {"fixtures": {"opencode-256k": score_diff_fix}}}, base_data, "reduced", "exact")
    v, rows = verdicts.evaluate_verdict("exact", {"d": res_sdiff})
    assert v == "fail"
    assert any("score" in r["rule"] and not r["pass"] for r in rows)

    # exact: token diff -> fail
    tok_diff_fix = _make_fixture_payload(
        tmp_path,
        "tdiff",
        "opencode",
        "256k",
        [{"cut_id": "cut-000", "position": 10, "gen_tokens": [10, 12], "events": ev_a_same_other_id}],
    )
    res_tdiff = evaluate({"job": {"fixtures": {"opencode-256k": tok_diff_fix}}}, base_data, "reduced", "exact")
    v, rows = verdicts.evaluate_verdict("exact", {"d": res_tdiff})
    assert v == "fail"
    assert any("reply" in r["rule"] and not r["pass"] for r in rows)

    # 2. reordered: wide-margin token diff passes when schema_validity == 1.0 and tool_arg_match_delta_pp >= -2.0,
    # with cut_diffs (first_difference, first_diverge_margin) reported under by_harness.
    tok_diff_0 = _make_fixture_payload(
        tmp_path,
        "tdiff0",
        "opencode",
        "256k",
        [{"cut_id": "cut-000", "position": 10, "gen_tokens": [99, 11], "events": ev_a_same_other_id}],
    )
    res_reord_ok = evaluate({"job": {"fixtures": {"opencode-256k": tok_diff_0}}}, base_data, "reduced", "reordered")
    v, rows = verdicts.evaluate_verdict("reordered", {"d": res_reord_ok})
    assert v == "pass"
    assert not any("decode_near_tie" in r["rule"] for r in rows)
    cut_diffs = res_reord_ok.metrics["by_depth"]["256k"]["by_harness"]["opencode"]["cut_diffs"]
    assert cut_diffs == [{"cut_id": "cut-000", "equal": False, "first_difference": 0, "first_diverge_margin": 0.5}]

    # reordered: schema_valid False -> fail on reordered.d.schema_validity
    tok_schema_fail = _make_fixture_payload(
        tmp_path,
        "tsfail",
        "opencode",
        "256k",
        [
            {
                "cut_id": "cut-000",
                "position": 10,
                "gen_tokens": [10, 11],
                "events": ev_a_same_other_id,
                "schema_valid": False,
            }
        ],
    )
    res_reord_sfail = evaluate(
        {"job": {"fixtures": {"opencode-256k": tok_schema_fail}}}, base_data, "reduced", "reordered"
    )
    v, rows = verdicts.evaluate_verdict("reordered", {"d": res_reord_sfail})
    assert v == "fail"
    assert [r["rule"] for r in rows if not r["pass"]] == ["reordered.d.schema_validity"]

    # reordered: tool_arg_match_delta_pp < -2.0 -> fail on reordered.d.tool_arg_match_delta_pp
    tok_match_fail = _make_fixture_payload(
        tmp_path,
        "tmfail",
        "opencode",
        "256k",
        [
            {
                "cut_id": "cut-000",
                "position": 10,
                "gen_tokens": [10, 11],
                "events": ev_a_same_other_id,
                "tool_arg_match": False,
            }
        ],
    )
    res_reord_mfail = evaluate(
        {"job": {"fixtures": {"opencode-256k": tok_match_fail}}}, base_data, "reduced", "reordered"
    )
    v, rows = verdicts.evaluate_verdict("reordered", {"d": res_reord_mfail})
    assert v == "fail"
    assert [r["rule"] for r in rows if not r["pass"]] == ["reordered.d.tool_arg_match_delta_pp"]

    # 3. numeric: 50 cuts so 1 miss = -2.0 pp (pass) and 2 misses = -4.0 pp (fail); huge KL does not fail
    base_50 = _make_fixture_payload(
        tmp_path,
        "base50",
        "opencode",
        "500k",
        [
            {
                "cut_id": f"cut-{i:03d}",
                "position": 10 + i * 2,
                "gen_tokens": [10],
                "events": [_make_score_event(9 + i * 2, 10, -0.1, -2.5)],
                "schema_valid": True,
                "tool_arg_match": True,
            }
            for i in range(50)
        ],
    )
    base_50_data = {"full-agent-opencode-500k": {"fixtures": {"opencode-500k": base_50}}}

    def _run_50(tag: str, *, invalid_count: int = 0, mismatch_count: int = 0):
        cuts = []
        for i in range(50):
            cuts.append(
                {
                    "cut_id": f"cut-{i:03d}",
                    "position": 10 + i * 2,
                    "gen_tokens": [10],
                    # Large KL shift on every cut to prove call-token KL is reported, not budgeted
                    "events": [_make_score_event(9 + i * 2, 10, -5.0, -0.05)],
                    "schema_valid": i >= invalid_count,
                    "tool_arg_match": i >= mismatch_count,
                }
            )
        fix = _make_fixture_payload(tmp_path, tag, "opencode", "500k", cuts)
        return evaluate({"job": {"fixtures": {"opencode-500k": fix}}}, base_50_data, "full", "numeric")

    # 100% schema valid, -2.0 pp match delta, large KL -> pass
    res_num_ok = _run_50("num_ok", invalid_count=0, mismatch_count=1)
    assert "call_token_kl_vs_teacher" not in res_num_ok.metrics["by_depth"]["500k"]
    assert res_num_ok.metrics["by_depth"]["500k"]["call_token_kl_vs_base"] > 1.0
    v, rows = verdicts.evaluate_verdict("numeric", {"d": res_num_ok})
    assert v == "pass"
    assert not any("call_token_kl" in r["rule"] for r in rows)

    # schema validity < 100% -> fail
    res_num_schema_fail = _run_50("num_sfail", invalid_count=1, mismatch_count=0)
    v, rows = verdicts.evaluate_verdict("numeric", {"d": res_num_schema_fail})
    assert v == "fail"
    assert [r["rule"] for r in rows if not r["pass"]] == ["numeric.d.schema_validity"]

    # match delta -4.0 pp (< -2.0 pp) -> fail
    res_num_match_fail = _run_50("num_mfail", invalid_count=0, mismatch_count=2)
    v, rows = verdicts.evaluate_verdict("numeric", {"d": res_num_match_fail})
    assert v == "fail"
    assert [r["rule"] for r in rows if not r["pass"]] == ["numeric.d.tool_arg_match_delta_pp"]


def test_numeric_missing_or_incomplete_baseline_fails_closed(tmp_path):
    from ttiom.eval.longgate import verdicts
    from ttiom.eval.longgate.check_agent import evaluate

    ev = [_make_score_event(9, 10, -0.1, -2.5)]
    run_256 = _make_fixture_payload(
        tmp_path,
        "run256",
        "opencode",
        "256k",
        [{"cut_id": "cut-000", "position": 10, "gen_tokens": [10], "events": ev, "schema_valid": True}],
    )
    run_500 = _make_fixture_payload(
        tmp_path,
        "run500",
        "opencode",
        "500k",
        [{"cut_id": "cut-000", "position": 10, "gen_tokens": [10], "events": ev, "schema_valid": True}],
    )
    run_full = {
        "full-agent-opencode-256k": {"fixtures": {"opencode-256k": run_256}},
        "full-agent-opencode-500k": {"fixtures": {"opencode-500k": run_500}},
    }

    # 1. No baseline at all -> numeric must fail closed on both depths
    res_no_base = evaluate(run_full, None, "full", "numeric")
    v, rows = verdicts.evaluate_verdict("numeric", {"d": res_no_base})
    assert v == "fail"
    failed = [(r["rule"], r["depth"]) for r in rows if not r["pass"]]
    assert failed == [
        ("numeric.d.tool_arg_match_delta_pp", "256k"),
        ("numeric.d.tool_arg_match_delta_pp", "500k"),
    ]

    # 2. Incomplete baseline (256k present, 500k missing) -> numeric fails closed on 500k
    base_256_only = {"reduced-needles-agent": {"fixtures": {"opencode-256k": run_256}}}
    res_partial = evaluate(run_full, base_256_only, "full", "numeric")
    v, rows = verdicts.evaluate_verdict("numeric", {"d": res_partial})
    assert v == "fail"
    failed = [(r["rule"], r["depth"]) for r in rows if not r["pass"]]
    assert failed == [("numeric.d.tool_arg_match_delta_pp", "500k")]

    # 3. Incomplete baseline (same depth present, but missing a cut) -> numeric fails closed
    run_two_cuts = _make_fixture_payload(
        tmp_path,
        "run2",
        "opencode",
        "256k",
        [
            {"cut_id": "cut-000", "position": 10, "gen_tokens": [10], "events": ev, "schema_valid": True},
            {
                "cut_id": "cut-001",
                "position": 20,
                "gen_tokens": [10],
                "events": [_make_score_event(19, 10)],
                "schema_valid": True,
            },
        ],
    )
    res_missing_cut = evaluate(
        {"job": {"fixtures": {"opencode-256k": run_two_cuts}}},
        base_256_only,
        "reduced",
        "numeric",
    )
    v, rows = verdicts.evaluate_verdict("numeric", {"d": res_missing_cut})
    assert v == "fail"
    failed = [(r["rule"], r["depth"]) for r in rows if not r["pass"]]
    assert failed == [("numeric.d.tool_arg_match_delta_pp", "256k")]

    # 4. Exact does not emit numeric budget rows when baseline is missing; reordered fails closed like numeric.
    res_exact_no_base = evaluate(run_full, None, "full", "exact")
    assert res_exact_no_base.budget == []
    res_reord_no_base = evaluate(run_full, None, "full", "reordered")
    v, rows = verdicts.evaluate_verdict("reordered", {"d": res_reord_no_base})
    assert v == "fail"
    failed = [(r["rule"], r["depth"]) for r in rows if not r["pass"]]
    assert failed == [
        ("reordered.d.tool_arg_match_delta_pp", "256k"),
        ("reordered.d.tool_arg_match_delta_pp", "500k"),
    ]


def test_top2_margins_short_or_missing_top_reported_in_cut_diffs(tmp_path):
    from ttiom.eval.longgate import verdicts
    from ttiom.eval.longgate.check_agent import _top2_margins, evaluate

    events = [
        {"pos": 9, "top": [[10, -0.1], [11, -0.5]]},
        {"pos": 10, "top": [[10, -0.1]]},
        {"pos": 11, "top": []},
        {"pos": 12},
    ]
    margins = _top2_margins(events)
    assert margins[0] == 0.4
    assert margins[1:] == [None, None, None]

    ev = [_make_score_event(9, 10, -0.1, -2.5)]
    base_fix = _make_fixture_payload(
        tmp_path,
        "base_m",
        "opencode",
        "256k",
        [
            {
                "cut_id": "cut-000",
                "position": 10,
                "gen_tokens": [10, 11],
                "gen_top2_margins": [0.5, None],
                "events": ev,
            }
        ],
    )
    run_fix = _make_fixture_payload(
        tmp_path,
        "run_m",
        "opencode",
        "256k",
        [{"cut_id": "cut-000", "position": 10, "gen_tokens": [10, 12], "events": ev}],
    )
    res = evaluate(
        {"job": {"fixtures": {"opencode-256k": run_fix}}},
        {"job": {"fixtures": {"opencode-256k": base_fix}}},
        "reduced",
        "reordered",
    )
    v, _ = verdicts.evaluate_verdict("reordered", {"d": res})
    assert v == "pass"
    cut_diffs = res.metrics["by_depth"]["256k"]["by_harness"]["opencode"]["cut_diffs"]
    assert cut_diffs == [{"cut_id": "cut-000", "equal": False, "first_difference": 1, "first_diverge_margin": None}]


def test_scores_path_missing_raises_and_relative_to_data_dir(tmp_path, monkeypatch):
    import pytest

    from ttiom.eval.errors import RunError
    from ttiom.eval.longgate.check_agent import _load_score_rows, _portable_path

    # Missing non-empty scores_path raises RunError instead of silently returning {}
    with pytest.raises(RunError, match="not found"):
        _load_score_rows(tmp_path / "does-not-exist.scores.jsonl")

    # Relative storage under TTIOM_DATA_DIR resolves cleanly after moving/changing TTIOM_DATA_DIR
    data_a = tmp_path / "data_a"
    scores_a = data_a / "longgate" / "baseline" / "job" / "agent-opencode-256k.scores.jsonl"
    scores_a.parent.mkdir(parents=True)
    _write_scores_jsonl(scores_a, [("cut-000", [_make_score_event(9, 10)])])

    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_a))
    rel = _portable_path(scores_a)
    assert rel == "longgate/baseline/job/agent-opencode-256k.scores.jsonl"
    loaded = _load_score_rows(rel)
    assert "cut-000" in loaded and 9 in loaded["cut-000"]

    # Copy to a second TTIOM_DATA_DIR and verify relative path resolves there
    data_b = tmp_path / "data_b"
    scores_b = data_b / rel
    scores_b.parent.mkdir(parents=True)
    scores_b.write_text(scores_a.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_b))
    loaded_b = _load_score_rows(rel)
    assert "cut-000" in loaded_b and 9 in loaded_b["cut-000"]


# --- Step 4: Plugin registration & fake-backend end-to-end replay


def test_builtin_plugin_registration(monkeypatch):
    from ttiom.eval import longgate
    from ttiom.eval.longgate import check_agent

    assert isinstance(check_agent, longgate.CheckPlugin)
    monkeypatch.setattr(longgate, "_REGISTRY", {})
    loaded = longgate.load_builtin_checks()
    assert loaded["d"] is check_agent


def _sha256_file(path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_synthetic_agent_manifest(tmp_path, data_dir):
    import json

    from ttiom.eval.scoring import row as score_row
    from ttiom.quality.rows import write_rows

    agent_dir = data_dir / "longgate" / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    tool_schemas = {
        "read_file": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        }
    }
    # Use token IDs in 3..258 so fake_ids mapping is not triggered and targets match teacher.tsv
    ref_call_ids = [10, 11, 12, 13]
    entries = {}

    for depth, n_cuts in (("256k", 10), ("500k", 4)):
        for harness in ("opencode", "omp"):
            # Build a compact ids sequence with n_cuts non-overlapping 4-token ref calls
            ids: list[int] = [5] * 20
            cuts = []
            for idx in range(n_cuts):
                pos = len(ids)
                ids.extend(ref_call_ids)
                ids.extend([6, 7])
                cuts.append(
                    {
                        "cut_id": f"cut-{idx:03d}",
                        "position": pos,
                        "grammar": 'root ::= .* <"</think>"> r0\nr0 ::= <"<tool_call>"> "ok" <"</tool_call>">\n',
                        "tool_schemas": tool_schemas,
                        "ref_call_ids": list(ref_call_ids),
                        "tool_name": "read_file",
                        "arguments": {"path": "a.py"},
                    }
                )

            seg_name = f"{harness}-{depth}"
            ids_path = agent_dir / f"{harness}-{depth}.ids.json"
            ids_path.write_text(
                json.dumps(
                    {
                        "version": "v1",
                        "seg_tokens": len(ids),
                        "tokenizer": "t",
                        "segments": [{"name": seg_name, "ids": ids}],
                    }
                ),
                encoding="utf-8",
            )
            cuts_path = agent_dir / f"{harness}-{depth}.cuts.json"
            cuts_path.write_text(
                json.dumps({"version": 1, "harness": harness, "depth": depth, "cuts": cuts}),
                encoding="utf-8",
            )
            entries[f"agent.{harness}.{depth}.ids"] = {
                "root": "data_dir",
                "path": f"longgate/agent/{harness}-{depth}.ids.json",
                "sha256": _sha256_file(ids_path),
                "host": "ttb1",
                "recipe": {},
            }
            entries[f"agent.{harness}.{depth}.cuts"] = {
                "root": "data_dir",
                "path": f"longgate/agent/{harness}-{depth}.cuts.json",
                "sha256": _sha256_file(cuts_path),
                "host": "ttb1",
                "recipe": {},
            }

            if depth == "256k":
                tdir = agent_dir / f"{harness}-256k-teacher"
                tdir.mkdir(parents=True, exist_ok=True)
                tsv_path = tdir / "teacher.tsv"
                seg_path = tdir / "teacher.tsv.seg.json"
                rows = [score_row(_make_score_event(p, ids[p + 1], -0.1, -2.5)) for p in range(len(ids) - 1)]
                write_rows(tsv_path, {seg_name: rows}, eos=1)
                entries[f"agent.{harness}.256k.teacher.tsv"] = {
                    "root": "data_dir",
                    "path": f"longgate/agent/{harness}-256k-teacher/teacher.tsv",
                    "sha256": _sha256_file(tsv_path),
                    "host": "ttb1",
                    "recipe": {},
                }
                entries[f"agent.{harness}.256k.teacher.seg"] = {
                    "root": "data_dir",
                    "path": f"longgate/agent/{harness}-256k-teacher/teacher.tsv.seg.json",
                    "sha256": _sha256_file(seg_path),
                    "host": "ttb1",
                    "recipe": {},
                }

    mpath = tmp_path / "qwen4.json"
    mpath.write_text(json.dumps({"version": 1, "entries": entries}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return mpath


_AGENT_STUB_BODY = """
stats = {
    "routed_picks": 4, "hot_picks": 4,
    "promotions": 0, "promotion_failures": 0, "evictions": 0,
}
def make_top(target):
    top = [[target, -0.1], [(target + 1) % 64 + 3, -2.5]]
    used = {top[0][0], top[1][0]}
    tid = 3
    while len(top) < 64:
        if tid not in used:
            top.append([tid, -10.0])
            used.add(tid)
        tid += 1
    return top

for line in sys.stdin:
    req = json.loads(line)
    kind = req["type"]
    rid = req["id"]
    if kind == "generate":
        if req.get("max_tokens") == 1:
            print(json.dumps({"type": "token", "id": rid, "token": 5, "text": "x", "ms": 0.1}), flush=True)
            print(json.dumps({"type": "final", "id": rid, "finish_reason": "length",
                              "prompt_tokens": len(req["tokens"]), "completion_tokens": 1, "stats": stats}), flush=True)
        else:
            grammar = req.get("grammar", "")
            assert '<"</think>">' not in grammar, f"unstripped grammar: {grammar}"
            reply = [
                (10, "<tool_call>", True),
                (11, "\\n<function=read_file>\\n<parameter=path>\\na.py\\n</parameter>\\n</function>\\n", False),
                (12, "</tool_call>", True),
                (13, "<|im_end|>", True),
            ]
            for tid, txt, spec in reply:
                print(json.dumps({"type": "token", "id": rid, "token": tid, "text": txt, "ms": 0.1, "special": spec}),
                      flush=True)
            print(json.dumps({"type": "final", "id": rid, "finish_reason": "stop",
                              "prompt_tokens": len(req["tokens"]), "completion_tokens": len(reply), "stats": stats}),
                  flush=True)
    elif kind == "score":
        toks = req["tokens"]
        start = req.get("start", 0)
        for p in range(start, len(toks) - 1):
            tgt = toks[p + 1]
            print(json.dumps({
                "type": "score", "id": rid, "pos": p, "target": tgt,
                "logp": -0.1, "argmax": tgt, "logp_argmax": -0.1, "logp_eos": -10.0,
                "top": make_top(tgt),
            }), flush=True)
        print(json.dumps({"type": "final", "id": rid, "finish_reason": "done",
                          "cached_tokens": start, "positions": len(toks) - 1 - start, "stats": stats}), flush=True)
"""


def test_e2e_longgate_agent_reduced_and_full(tmp_path, monkeypatch):
    import json

    import pytest

    from ttiom.eval import cli, longgate

    from .conftest import write_stub

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath = _build_synthetic_agent_manifest(tmp_path, data_dir)
    stub = write_stub(tmp_path / "agent-stub", _AGENT_STUB_BODY)

    monkeypatch.setattr(longgate, "_REGISTRY", {})

    # 1. Record full baseline (256K: 10 cuts/harness, 500K: 4 cuts/harness)
    base_dir = tmp_path / "baseline"
    rc_full = cli.main(
        [
            "longgate",
            "--level",
            "full",
            "--checks",
            "d",
            "--record-baseline",
            "--fake",
            "--engine",
            str(stub),
            "--manifest",
            str(mpath),
            "--out",
            str(base_dir),
        ]
    )
    assert rc_full == 0
    s_full = json.loads((base_dir / "summary.json").read_text())
    assert s_full["verdict"] == "pass"
    assert [j["name"] for j in s_full["jobs"]] == [
        "full-agent-opencode-256k",
        "full-agent-omp-256k",
        "full-agent-opencode-500k",
        "full-agent-omp-500k",
    ]
    d_full = s_full["checks"]["d"]["by_depth"]
    assert d_full["256k"]["cuts"] == 20
    assert d_full["256k"]["schema_valid_rate"] == 1.0
    assert d_full["256k"]["tool_arg_match_rate"] == 1.0
    assert d_full["256k"]["call_token_kl_vs_teacher"] == pytest.approx(0.0, abs=1e-6)
    assert d_full["500k"]["cuts"] == 8
    assert "call_token_kl_vs_teacher" not in d_full["500k"]

    # 2. Reduced exact run against full baseline (8 cuts/harness at 256K only)
    red_dir = tmp_path / "reduced"
    rc_red = cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--checks",
            "d",
            "--baseline",
            str(base_dir),
            "--fake",
            "--engine",
            str(stub),
            "--manifest",
            str(mpath),
            "--out",
            str(red_dir),
        ]
    )
    assert rc_red == 0
    s_red = json.loads((red_dir / "summary.json").read_text())
    assert s_red["verdict"] == "pass"
    assert [j["name"] for j in s_red["jobs"]] == ["reduced-needles-agent"]
    d_red = s_red["checks"]["d"]["by_depth"]
    assert list(d_red.keys()) == ["256k"]
    assert d_red["256k"]["cuts"] == 16
    assert d_red["256k"]["by_harness"]["opencode"]["cuts"] == 8
    assert d_red["256k"]["by_harness"]["omp"]["cuts"] == 8
    assert d_red["256k"]["schema_valid_rate"] == 1.0
    assert d_red["256k"]["tool_arg_match_rate"] == 1.0
    assert d_red["256k"]["call_token_kl_vs_base"] == pytest.approx(0.0, abs=1e-12)
    assert d_red["256k"]["call_token_kl_vs_teacher"] == pytest.approx(0.0, abs=1e-6)


_CHUNK_SENSITIVE_AGENT_STUB_BODY = """
import os

stats = {
    "routed_picks": 4, "hot_picks": 4,
    "promotions": 0, "promotion_failures": 0, "evictions": 0,
}
log_path = os.environ.get("STUB_LOG_PATH")
rps = {}
resident = {}
unflushed = {}

def rp_sig(stream, limit):
    hist = sorted({h for h in rps.get(stream, []) if h <= limit})
    stale = sorted({h for h in unflushed.get(stream, []) if h <= limit})
    return sum(h * (i + 1) for i, h in enumerate(hist)) + sum(h * 1009 for h in stale)

def make_top(target, logp):
    top = [[target, logp], [(target + 1) % 64 + 3, -2.5]]
    used = {top[0][0], top[1][0]}
    tid = 3
    while len(top) < 64:
        if tid not in used:
            top.append([tid, -10.0])
            used.add(tid)
        tid += 1
    return top

for line in sys.stdin:
    req = json.loads(line)
    kind = req["type"]
    rid = req["id"]
    stream = "-".join(rid.split("-")[:3])
    cache = req.get("cache") or {}
    history_end = cache.get("history_end")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "type": kind,
                "id": rid,
                "len": len(req["tokens"]),
                "max_tokens": req.get("max_tokens"),
                "history_end": history_end,
                "has_grammar": "grammar" in req,
                "start": req.get("start"),
            }) + "\\n")

    if kind == "generate":
        if req.get("max_tokens") == 1:
            if resident.get(stream):
                unflushed.setdefault(stream, []).append(int(history_end or len(req["tokens"])))
            resident[stream] = True
            if history_end is not None:
                rps.setdefault(stream, []).append(int(history_end))
            print(json.dumps({"type": "token", "id": rid, "token": 5, "text": "x", "ms": 0.1}), flush=True)
            print(json.dumps({"type": "final", "id": rid, "finish_reason": "length",
                              "prompt_tokens": len(req["tokens"]), "completion_tokens": 1, "stats": stats}), flush=True)
        else:
            resident[stream] = True
            pos = len(req["tokens"])
            sig = rp_sig(stream, pos - 1)
            grammar = req.get("grammar", "")
            assert '<"</think>">' not in grammar, f"unstripped grammar: {grammar}"
            body_txt = "\\n<function=read_file>\\n<parameter=path>\\na.py\\n</parameter>\\n</function>\\n"
            reply = [
                (10, "<tool_call>", True),
                (100 + (sig % 17), body_txt, False),
                (12, "</tool_call>", True),
                (13, "<|im_end|>", True),
            ]
            if history_end is not None:
                rps.setdefault(stream, []).append(int(history_end))
                rps.setdefault(stream, []).append(int(history_end) + len(reply) - 1)
            for tid, txt, spec in reply:
                print(json.dumps({"type": "token", "id": rid, "token": tid, "text": txt, "ms": 0.1, "special": spec}),
                      flush=True)
            print(json.dumps({"type": "final", "id": rid, "finish_reason": "stop",
                              "prompt_tokens": len(req["tokens"]), "completion_tokens": len(reply), "stats": stats}),
                  flush=True)
    elif kind == "score":
        resident[stream] = False
        toks = req["tokens"]
        start = req.get("start", 0)
        sig = rp_sig(stream, start)
        logp = round(-0.1 - (sig % 97) * 0.001, 6)
        for p in range(start, len(toks) - 1):
            tgt = toks[p + 1]
            print(json.dumps({
                "type": "score", "id": rid, "pos": p, "target": tgt,
                "logp": logp, "argmax": tgt, "logp_argmax": logp, "logp_eos": -10.0,
                "top": make_top(tgt, logp),
            }), flush=True)
        print(json.dumps({"type": "final", "id": rid, "finish_reason": "done",
                          "cached_tokens": start, "positions": len(toks) - 1 - start, "stats": stats}), flush=True)
"""


def test_e2e_longgate_agent_prompt_cache_restore_points(tmp_path, monkeypatch):
    import json

    import pytest

    from ttiom.eval import cli, longgate
    from ttiom.eval.longgate.check_agent import MAX_GEN_TOKENS

    from .conftest import STUB_HEAD, write_stub

    prompt_cache_head = STUB_HEAD.replace(
        '{"type": "ready", "startup_ms": 0.0}',
        '{"type": "ready", "startup_ms": 0.0, "prompt_cache": {"enabled": True}}',
    )
    assert prompt_cache_head != STUB_HEAD

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    mpath = _build_synthetic_agent_manifest(tmp_path, data_dir)
    cached_stub = write_stub(tmp_path / "agent-cached-stub", _CHUNK_SENSITIVE_AGENT_STUB_BODY, head=prompt_cache_head)
    uncached_stub = write_stub(tmp_path / "agent-uncached-stub", _CHUNK_SENSITIVE_AGENT_STUB_BODY, head=STUB_HEAD)

    def read_log(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    monkeypatch.setattr(longgate, "_REGISTRY", {})

    # 1. Record full baseline with prompt_cache enabled
    full_log = tmp_path / "full.log.jsonl"
    monkeypatch.setenv("STUB_LOG_PATH", str(full_log))
    base_dir = tmp_path / "baseline"
    rc_full = cli.main(
        [
            "longgate",
            "--level",
            "full",
            "--checks",
            "d",
            "--record-baseline",
            "--fake",
            "--engine",
            str(cached_stub),
            "--manifest",
            str(mpath),
            "--out",
            str(base_dir),
        ]
    )
    assert rc_full == 0
    full_reqs = read_log(full_log)
    assert not any(r["id"].endswith("-adv") or r["id"].endswith("-flush") for r in full_reqs)
    full_oc_256k = [r for r in full_reqs if r["id"].startswith("d-opencode-256k-")]
    # 10 cuts * (pre + gen + score + gscore) = 40 requests
    assert len(full_oc_256k) == 40

    # 2. Reduced exact run with prompt_cache enabled must advance through skipped Restore Points (cut-004, cut-008)
    red_cached_log = tmp_path / "red-cached.log.jsonl"
    monkeypatch.setenv("STUB_LOG_PATH", str(red_cached_log))
    red_dir = tmp_path / "reduced-cached"
    rc_red = cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--class",
            "exact",
            "--checks",
            "d",
            "--baseline",
            str(base_dir),
            "--fake",
            "--engine",
            str(cached_stub),
            "--manifest",
            str(mpath),
            "--out",
            str(red_dir),
        ]
    )
    assert rc_red == 0
    s_red = json.loads((red_dir / "summary.json").read_text(encoding="utf-8"))
    assert s_red["verdict"] == "pass"
    d_red = s_red["checks"]["d"]["by_depth"]["256k"]
    assert d_red["cuts"] == 16
    assert d_red["by_harness"]["opencode"]["cuts"] == 8
    assert d_red["by_harness"]["omp"]["cuts"] == 8
    assert d_red["call_token_kl_vs_base"] == pytest.approx(0.0, abs=1e-12)
    budget_by_rule = {row["rule"]: row for row in s_red["budget"]}
    for harness in ("opencode", "omp"):
        for kind in ("reply", "score"):
            assert budget_by_rule[f"exact.d.{harness}.256k.{kind}"]["pass"] is True

    red_cached_reqs = read_log(red_cached_log)
    for harness in ("opencode", "omp"):
        h_reqs = [r for r in red_cached_reqs if r["id"].startswith(f"d-{harness}-256k-")]
        # 8 selected cuts * (pre + gen + score + gscore) + 2 skipped cuts * (pre + gen + flush) = 38
        assert len(h_reqs) == 38
        skipped = [r for r in h_reqs if "-cut-004-" in r["id"] or "-cut-008-" in r["id"]]
        assert [
            (r["type"], r["id"], r["len"], r["max_tokens"], r["history_end"], r["has_grammar"], r["start"])
            for r in skipped
        ] == [
            ("generate", f"d-{harness}-256k-cut-004-pre", 43, 1, 43, False, None),
            ("generate", f"d-{harness}-256k-cut-004-gen", 44, MAX_GEN_TOKENS, 44, True, None),
            ("score", f"d-{harness}-256k-cut-004-flush", 45, None, None, False, 43),
            ("generate", f"d-{harness}-256k-cut-008-pre", 67, 1, 67, False, None),
            ("generate", f"d-{harness}-256k-cut-008-gen", 68, MAX_GEN_TOKENS, 68, True, None),
            ("score", f"d-{harness}-256k-cut-008-flush", 69, None, None, False, 67),
        ]
        # Restore Point sequence (prompt_end + generation_end via max_tokens) for reduced matches full exactly
        full_rps = [
            (r["history_end"], r["max_tokens"], r["has_grammar"])
            for r in full_reqs
            if r["id"].startswith(f"d-{harness}-256k-") and r["history_end"] is not None
        ]
        red_rps = [
            (r["history_end"], r["max_tokens"], r["has_grammar"]) for r in h_reqs if r["history_end"] is not None
        ]
        assert red_rps == full_rps

    # 3. Reduced run with prompt_cache disabled must not issue requests for skipped cuts
    red_uncached_log = tmp_path / "red-uncached.log.jsonl"
    monkeypatch.setenv("STUB_LOG_PATH", str(red_uncached_log))
    red_uncached_dir = tmp_path / "reduced-uncached"
    rc_uncached = cli.main(
        [
            "longgate",
            "--level",
            "reduced",
            "--class",
            "numeric",
            "--checks",
            "d",
            "--baseline",
            str(base_dir),
            "--fake",
            "--engine",
            str(uncached_stub),
            "--manifest",
            str(mpath),
            "--out",
            str(red_uncached_dir),
        ]
    )
    assert rc_uncached == 0
    red_uncached_reqs = read_log(red_uncached_log)
    assert not any("-cut-004-" in r["id"] or "-cut-008-" in r["id"] for r in red_uncached_reqs)
    assert not any(r["id"].endswith("-adv") or r["id"].endswith("-flush") for r in red_uncached_reqs)
