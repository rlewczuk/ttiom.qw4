# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval spec-identity: pure helpers (cuts, lines, verdict), --fake end to end, and stub divergence margins."""

import json

import pytest

from ttiom.eval import cli, spec
from ttiom.eval.runs import RunError
from ttiom.models import by_id

from .conftest import STUB_HEAD, write_stub

G = list(by_id("qwen4").generation_prompt)


def _transcript() -> list[int]:
    """600 ids: a turn every 37 filler ids, each turn's prompt ending with G (boundaries at 41, 82, 123, ...)."""
    ids, k = [], 0
    while len(ids) < 600:
        ids += [1000 + (k * 13 + j) % 200 for j in range(37)] + G
        k += 1
    return ids[:600]


def test_pick_cuts_and_missing_boundary():
    from ttiom.eval import spec_identity

    ids = _transcript()
    cuts = spec_identity.pick_cuts(ids, G, contexts=(120, 360), tokens=16)
    # 120 - 16 = 104 -> boundary 82; 360 - 16 = 344 -> boundary 328
    assert [(c["source"]["context"], c["source"]["boundary"], len(c["tokens"])) for c in cuts] == [
        (120, 82, 82),
        (360, 328, 328),
    ]
    assert cuts[0]["tokens"][-len(G) :] == G
    with pytest.raises(RunError, match="no turn boundary"):
        spec_identity.pick_cuts(ids, G, contexts=(30,), tokens=16)


def test_read_lines_jsonl_and_server_log_and_evenly_spaced(tmp_path):
    from ttiom.eval import spec_identity

    # Plain JSONL with 7 generate lines and 1 non-generate line
    jsonl = tmp_path / "plain.jsonl"
    raw = [{"type": "count", "id": "c0", "tokens": [3, 4]}]
    raw += [{"type": "generate", "id": f"r{i}", "tokens": [3, 4, 5 + i], "max_tokens": 32} for i in range(7)]
    jsonl.write_text("".join(json.dumps(x) + "\n" for x in raw))
    picked = spec_identity.read_lines(jsonl, max_lines=3)
    assert [idx for idx, _ in picked] == [0, 3, 6]
    assert [line["tokens"][-1] for _, line in picked] == [5, 8, 11]

    # Server log: only engine_traffic dir=in type=generate
    log = tmp_path / "server.log"
    events = [
        {"type": "listening", "port": 8080},
        {"type": "engine_traffic", "dir": "out", "line": json.dumps({"type": "token", "token": 3})},
        {"type": "engine_traffic", "dir": "in", "line": json.dumps({"type": "score", "id": "s1", "tokens": [3, 4]})},
    ]
    for i in range(7):
        gen = {"type": "generate", "id": f"g{i}", "tokens": [3, 4, 10 + i], "max_tokens": 64}
        events.append({"type": "engine_traffic", "dir": "in", "line": json.dumps(gen)})
    log.write_text("".join(json.dumps(x) + "\n" for x in events))
    picked_log = spec_identity.read_lines(log, max_lines=3)
    assert [idx for idx, _ in picked_log] == [0, 3, 6]
    assert [line["tokens"][-1] for _, line in picked_log] == [10, 13, 16]


def test_classify_and_overall_verdict():
    from ttiom.eval import spec_identity

    assert spec_identity.classify([1, 2, 3], "length", [1, 2, 3], "length", None, 1e-3) == ("IDENTICAL", None)
    assert spec_identity.classify([1, 2, 3], "stop", [1, 2, 3], "length", None, 1e-3) == ("DIFFERENT", None)
    assert spec_identity.classify([1, 2, 3], "length", [1, 9, 3], "length", 4e-4, 1e-3) == (
        "DIFFERENT-after-near-tie",
        1,
    )
    assert spec_identity.classify([1, 2, 3], "length", [1, 9, 3], "length", 0.02, 1e-3) == ("DIFFERENT", 1)
    assert spec_identity.overall_verdict(["IDENTICAL", "IDENTICAL"]) == "IDENTICAL"
    assert spec_identity.overall_verdict(["IDENTICAL", "DIFFERENT-after-near-tie"]) == "DIFFERENT-after-near-tie"
    assert spec_identity.overall_verdict(["DIFFERENT-after-near-tie", "DIFFERENT"]) == "DIFFERENT"


def test_spec_identity_usage_errors(tmp_path):
    assert cli.main(["spec-identity", "--spec", "0"]) == 2
    parts_file = tmp_path / "parts.jsonl"
    parts_file.write_text(json.dumps({"type": "generate", "id": "r1", "parts": ["hello"]}) + "\n")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
        assert cli.main(["spec-identity", "--fake", "--lines", str(parts_file), "--out", str(tmp_path / "o")]) == 2


def test_spec_identity_fake_end_to_end(engine_bin, tmp_path, capsys):
    ids_path = tmp_path / "t.ids.json"
    ids_path.write_text(json.dumps({"version": "v1", "segments": [{"name": "t", "ids": _transcript()}]}))
    out = tmp_path / "out"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
        code = cli.main(
            [
                "spec-identity",
                "--fake",
                "--engine",
                str(engine_bin),
                "--spec",
                "3",
                "--ids",
                str(ids_path),
                "--contexts",
                "120,360",
                "--tokens",
                "16",
                "--set",
                "fake.draft_hits=[2,1]",
                "--out",
                str(out),
            ]
        )
    assert code == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["configs"][0]["config"]["spec"] == 3
    assert s["configs"][0]["config"]["placement.policy"] == "static"
    assert s["configs"][0]["results"]["spec"]["drafted"] == 0
    assert s["configs"][0]["results"]["spec"]["verify_windows"] == 0
    assert s["configs"][1]["config"]["spec"] == 3
    assert s["configs"][1]["config"]["placement.policy"] == "static"
    r = s["results"]
    assert r["verdict"] == "IDENTICAL"
    assert r["verdicts"] == {"greedy": "IDENTICAL", "seeded": "IDENTICAL"}
    assert len(r["requests"]) == 2 * (1 + 2)  # 2 contexts x (greedy + seeds 1,2)
    assert [req["source"]["boundary"] for req in r["requests"][:3]] == [82, 82, 82]
    assert [req["source"]["boundary"] for req in r["requests"][3:]] == [328, 328, 328]
    assert list(r["spec"]) == list(spec.FIELDS)
    assert r["spec"]["k"] == 3 and r["spec"]["drafted"] > 0 and r["spec"]["verify_windows"] > 0
    assert 0.0 < r["spec"]["acceptance"] < 1.0
    for req in r["requests"]:
        assert req["verdict"] == "IDENTICAL" and req["first_difference"] is None and req["margin"] is None
        assert req["spec"]["k"] == 3 and req["spec"]["drafted"] > 0
    tokens_data = json.loads((out / "tokens.json").read_text())
    assert len(tokens_data["requests"]) == 6
    assert "IDENTICAL" in capsys.readouterr().out


DIVERGE_STUB = """
spec_k = 0
policy = None
for i, a in enumerate(sys.argv):
    if a == "--set" and i + 1 < len(sys.argv):
        kv = sys.argv[i + 1]
        if kv.startswith("spec="):
            spec_k = int(kv.split("=", 1)[1])
        elif kv.startswith("placement.policy="):
            policy = kv.split("=", 1)[1]
assert spec_k == 3, f"expected engine launched with spec=3, got {spec_k}"
assert policy == "static", f"expected placement.policy=static, got {policy!r}"
for line in sys.stdin:
    req = json.loads(line)
    if req["type"] == "generate":
        eff_spec = req.get("spec", spec_k)
        toks = [10, 11, 12, 13, 14, 15, 16, 17] if eff_spec == 0 else [10, 11, 12, 13, 14, 99, 16, 17]
        for t in toks:
            print(json.dumps({"type": "token", "id": req["id"], "token": t, "text": "a", "ms": 1.0}), flush=True)
        print(json.dumps({"type": "final", "id": req["id"], "finish_reason": "length",
                          "prompt_tokens": len(req["tokens"]), "completion_tokens": len(toks),
                          "stats": {"routed_picks": 0}}), flush=True)
    elif req["type"] == "score":
        t = req["tokens"]
        # First line has prompt[0] == 30 (margin 4e-4); second has prompt[0] == 40 (margin 0.02)
        margin = 4e-4 if t[0] == 30 else 0.02
        top = [[15, -0.5], [99, -0.5 - margin]] + [[i, -5.0] for i in range(2, 64)]
        for p in range(len(t) - 1):
            print(json.dumps({"type": "score", "id": req["id"], "pos": p, "target": t[p + 1],
                              "logp": -0.5, "argmax": 15, "logp_argmax": -0.5, "logp_eos": -5.0,
                              "top": top}), flush=True)
        print(json.dumps({"type": "final", "id": req["id"], "finish_reason": "done",
                          "positions": len(t) - 1, "stats": {"routed_picks": 0}}), flush=True)
"""


def test_spec_identity_stub_divergence_margins(tmp_path):
    stub = write_stub(tmp_path / "diverge-stub", DIVERGE_STUB, head=STUB_HEAD)
    lines_file = tmp_path / "lines.jsonl"
    lines_file.write_text(
        "".join(
            json.dumps({"type": "generate", "id": f"r{i}", "tokens": [p0, 5, 6, 7], "max_tokens": 8}) + "\n"
            for i, p0 in enumerate((30, 40))
        )
    )
    out = tmp_path / "out"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
        code = cli.main(
            [
                "spec-identity",
                "--fake",
                "--engine",
                str(stub),
                "--spec",
                "3",
                "--lines",
                str(lines_file),
                "--modes",
                "greedy",
                "--out",
                str(out),
            ]
        )
    assert code == 0
    r = json.loads((out / "summary.json").read_text())["results"]
    assert r["verdict"] == "DIFFERENT"
    assert r["verdicts"] == {"greedy": "DIFFERENT"}
    req0, req1 = r["requests"]
    assert req0["verdict"] == "DIFFERENT-after-near-tie"
    assert req0["first_difference"] == 5 and req0["margin"] == pytest.approx(4e-4)
    assert req1["verdict"] == "DIFFERENT"
    assert req1["first_difference"] == 5 and req1["margin"] == pytest.approx(0.02)
    assert req0["spec"] == spec.NULL_SPEC and r["spec"] == spec.NULL_SPEC


def test_spec_identity_placement_policy_override(engine_bin, tmp_path):
    ids_path = tmp_path / "t.ids.json"
    ids_path.write_text(json.dumps({"version": "v1", "segments": [{"name": "t", "ids": _transcript()}]}))
    out = tmp_path / "out"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
        code = cli.main(
            [
                "spec-identity",
                "--fake",
                "--engine",
                str(engine_bin),
                "--spec",
                "3",
                "--ids",
                str(ids_path),
                "--contexts",
                "120",
                "--tokens",
                "8",
                "--modes",
                "greedy",
                "--set",
                "placement.policy=tiered",
                "--out",
                str(out),
            ]
        )
    assert code == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["configs"][0]["config"]["placement.policy"] == "tiered"
    assert s["configs"][1]["config"]["placement.policy"] == "tiered"
