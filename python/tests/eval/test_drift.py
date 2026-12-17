# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval drift (LONG-CHECK spec § Drift kind): the turn boundaries and depth picks, the forced-row metrics on
hand-made rows, and the kind on --fake --set fake.model=qwen4 over a synthetic transcript."""

import json
import math
import shutil
from pathlib import Path

import pytest

from ttiom.eval import cli, spec
from ttiom.eval.drift import boundaries, depths, first_difference, forced_metrics
from ttiom.eval.runs import RunError
from ttiom.models import by_id
from ttiom.quality.rows import Row, read_rows

G = list(by_id("qwen4").generation_prompt)


def _transcript() -> list[int]:
    """600 ids: a turn every 37 filler ids, each turn's prompt ending with G."""
    ids, k = [], 0
    while len(ids) < 600:
        ids += [1000 + (k * 13 + j) % 200 for j in range(37)] + G
        k += 1
    return ids[:600]


def test_boundaries_follow_each_generation_prompt():
    ids = [5, *G, 7, 8, *G, *G[:3]]
    assert boundaries(ids, G) == [5, 11]
    assert boundaries(_transcript(), G) == [41 * (n + 1) for n in range(14)]


def test_depths_take_the_last_boundary_at_or_below_each_target():
    targets, picks = depths([41 * (n + 1) for n in range(14)], 100, 584, 3)
    assert targets == [100, 342, 584]
    assert picks == [82, 328, 574]
    assert depths([10, 20], 15, 15, 1) == ([15], [10])


def test_depths_fail_without_k_distinct_boundaries():
    with pytest.raises(RunError, match="not 3 distinct"):
        depths([10, 100], 20, 40, 3)
    with pytest.raises(RunError, match="no turn boundary"):
        depths([50, 100], 20, 120, 2)


def _row(pos: int, top: tuple) -> Row:
    return Row(pos, top[0][0], top[0][1], top[0][0], top[0][1], -9.0, top)


def test_forced_metrics_identical_rows_and_a_two_token_closed_form():
    a = {p: _row(p, ((3, math.log(0.7)), (4, math.log(0.3)))) for p in range(5)}
    m = forced_metrics(a, a)
    assert m["positions"] == 5 and max(m["kl"]) == 0 and min(m["agree"]) == 1
    base = {0: _row(0, ((1, math.log(0.5)), (2, math.log(0.5))))}
    run = {0: Row(0, 1, math.log(0.8), 1, math.log(0.8), -9.0, ((1, math.log(0.8)), (2, math.log(0.2))))}
    m = forced_metrics(base, run)
    assert m["kl"][0] == pytest.approx(0.5 * math.log(0.5 / 0.8) + 0.5 * math.log(0.5 / 0.2), abs=1e-12)
    assert m["agree"][0] == 1


def test_first_difference():
    assert first_difference([1, 2, 3], [1, 2, 3]) is None
    assert first_difference([1, 2, 3], [1, 9, 3]) == 1
    assert first_difference([1, 2], [1, 2, 3]) == 2


ARGS = ["--first", "600", "--start", "100", "--depths", "3", "--tokens", "16"]
SETS = ["prompt_cache.min_tokens=16"]


def _drift(tmp: Path, ids: Path, out: Path, *extra: str) -> int:
    argv = ["drift", "--fake", "--ids", str(ids), "--out", str(out), *ARGS, *extra]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp / "data"))
        return cli.main(argv + [x for s in SETS for x in ("--set", s)])


@pytest.fixture(scope="module")
def first(engine_bin, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("drift")
    ids = tmp / "t.ids.json"
    ids.write_text(json.dumps({"version": "v1", "segments": [{"name": "t", "ids": _transcript()}]}))
    assert _drift(tmp, ids, tmp / "a") == 0
    return tmp, ids, tmp / "a"


def test_a_run_replays_every_turn_and_decodes_at_each_depth(first):
    _, _, out = first
    s = json.loads((out / "summary.json").read_text())
    assert s["drift"]["depths"] == [82, 328, 574] and s["compare"] is None
    r = s["configs"][0]["results"]
    ids = [q["id"] for q in r["requests"]]
    assert ids[:5] == ["r0", "d1-pre", "d1-gen", "d1-score", "r2"]
    assert len(ids) == 14 + 3 * 2  # one request per turn, a depth's three instead of one
    cached = {q["id"]: q["cached_tokens"] for q in r["requests"]}
    assert cached["d2-score"] == 327 and cached["d3-score"] == 573 and cached["r2"] == 82
    assert [len(d["tokens"]) for d in r["depths"]] == [16] * 3
    rows = read_rows(out / "default" / "rows.tsv")
    assert list(rows) == ["d1", "d2", "d3"] and list(rows["d2"]) == list(range(327, 343))
    assert len((out / "default" / "events.jsonl").read_text().splitlines()) == 48


def test_against_itself_all_equal(first):
    tmp, ids, a = first
    assert _drift(tmp, ids, tmp / "b", "--baseline", str(a)) == 0
    c = json.loads((tmp / "b" / "summary.json").read_text())["compare"]
    assert c["bitwise_equal"] and c["mean_kl"] == 0 and c["agreement"] == 1 and c["positions"] == 48
    assert not (tmp / "b" / "default" / "forced.tsv").exists()


def test_a_planted_token_and_row_value(first):
    tmp, ids, a = first
    base = tmp / "planted"
    shutil.copytree(a, base)
    s = json.loads((base / "summary.json").read_text())
    d2 = s["configs"][0]["results"]["depths"][1]
    planted = 3 + (d2["tokens"][5] + 1) % 250
    d2["tokens"][5] = planted
    (base / "summary.json").write_text(json.dumps(s))
    lines = [json.loads(x) for x in (base / "default" / "events.jsonl").read_text().splitlines()]
    for e in lines:
        if e["id"] == "d2-score" and e["pos"] == 327 + 5:
            e["target"] = planted  # the baseline's rows follow its tokens
        if e["id"] == "d1-score" and e["pos"] == 81:
            e["logp"] += 0.25
    (base / "default" / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in lines))
    out = tmp / "c"
    assert _drift(tmp, ids, out, "--baseline", str(base)) == 0
    s = json.loads((out / "summary.json").read_text())
    c, depths_ = s["compare"], s["configs"][0]["results"]["depths"]
    assert [d["first_difference"] for d in depths_] == [None, 5, None]
    assert [d["rows_equal"] for d in depths_] == [False, False, True]
    assert not c["bitwise_equal"] and c["mean_kl"] > 0 and depths_[1]["forced"]["mean_kl"] > 0
    assert "d2-forced" in [q["id"] for q in s["configs"][0]["results"]["requests"]]
    assert list(read_rows(out / "default" / "forced.tsv")) == ["d2"]


def test_another_depth_plan_is_refused(first, capsys):
    tmp, ids, a = first
    assert _drift(tmp, ids, tmp / "d", "--baseline", str(a), "--tokens", "8") == 1
    assert "another T" in capsys.readouterr().err


def test_two_depths_closer_than_t_keep_their_own_rows(first, tmp_path):
    _, ids, _ = first
    # targets 250 and 296 (M 360 - T 64) pick boundaries 246 and 287: rows 245-308 and 286-349 overlap
    assert (
        _drift(tmp_path, ids, tmp_path / "o", "--first", "360", "--start", "250", "--depths", "2", "--tokens", "64")
        == 0
    )
    out = tmp_path / "o" / "default"
    assert json.loads((tmp_path / "o" / "summary.json").read_text())["drift"]["depths"] == [246, 287]
    events = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
    rows = read_rows(out / "rows.tsv")
    for k, first_pos in ((1, 245), (2, 286)):
        own = [(e["pos"], e["target"]) for e in events if e["id"] == f"d{k}-score"]
        assert [(r.pos, r.target) for r in rows[f"d{k}"].values()] == own
        assert [p for p, _ in own] == list(range(first_pos, first_pos + 64))


@pytest.mark.parametrize(
    ("sets", "message"),
    [
        (["prompt_cache.host.mib=0"], "Prompt Cache is off"),
    ],
)
def test_refused_without_a_generation_prompt_or_the_prompt_cache(first, tmp_path, capsys, sets, message):
    _, ids, _ = first
    argv = ["drift", "--fake", "--ids", str(ids), "--out", str(tmp_path / "o"), *ARGS]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
        assert cli.main(argv + [x for s in sets for x in ("--set", s)]) == 1
    assert message in capsys.readouterr().err


def test_drift_spec_3_records_spec_per_depth(first, tmp_path):
    _, ids, _ = first
    out = tmp_path / "spec3"
    assert _drift(tmp_path, ids, out, "--spec", "3") == 0
    s = json.loads((out / "summary.json").read_text())
    depths_ = s["configs"][0]["results"]["depths"]
    assert len(depths_) == 3
    for d in depths_:
        assert list(d["spec"]) == list(spec.FIELDS)
        assert d["spec"]["k"] == 3 and d["spec"]["drafted"] > 0 and d["spec"]["verify_windows"] > 0


def test_snap_depths_arbitrary_targets_and_errors():
    from ttiom.eval.drift import snap_depths

    bounds = [41 * (n + 1) for n in range(14)]
    assert snap_depths(bounds, [100, 342, 584]) == [82, 328, 574]
    with pytest.raises(RunError, match="no turn boundary"):
        snap_depths([50, 100], [20, 90])
    with pytest.raises(RunError, match="not 2 distinct"):
        snap_depths([40, 100], [50, 60])


def test_depth_only_skips_intermediate_turns_and_supports_forced_compare(first, tmp_path):
    _, ids, _ = first
    out = tmp_path / "depth_only"
    assert _drift(tmp_path, ids, out, "--depth-only") == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["drift"]["depth_only"] is True
    assert s["drift"]["depths"] == [82, 328, 574]
    reqs = s["configs"][0]["results"]["requests"]
    req_ids = [q["id"] for q in reqs]
    assert req_ids == [
        "d1-pre",
        "d1-gen",
        "d1-score",
        "d2-pre",
        "d2-gen",
        "d2-score",
        "d3-pre",
        "d3-gen",
        "d3-score",
    ]
    assert not any(rid.startswith("r") for rid in req_ids)
    cached = {q["id"]: q["cached_tokens"] for q in reqs}
    assert cached["d1-score"] == 81 and cached["d2-score"] == 327 and cached["d3-score"] == 573

    # Self-compare in depth-only mode is bitwise equal
    out_self = tmp_path / "depth_only_self"
    assert _drift(tmp_path, ids, out_self, "--depth-only", "--baseline", str(out)) == 0
    c = json.loads((out_self / "summary.json").read_text())["compare"]
    assert c["bitwise_equal"] and c["mean_kl"] == 0 and c["agreement"] == 1

    # Planted token triggers d2-forced in depth-only mode
    planted_base = tmp_path / "depth_only_planted"
    shutil.copytree(out, planted_base)
    ps = json.loads((planted_base / "summary.json").read_text())
    d2 = ps["configs"][0]["results"]["depths"][1]
    planted_tok = 3 + (d2["tokens"][4] + 1) % 250
    d2["tokens"][4] = planted_tok
    (planted_base / "summary.json").write_text(json.dumps(ps))
    ev_lines = [json.loads(x) for x in (planted_base / "default" / "events.jsonl").read_text().splitlines()]
    for ev in ev_lines:
        if ev["id"] == "d2-score" and ev["pos"] == 327 + 4:
            ev["target"] = planted_tok
    (planted_base / "default" / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev_lines))

    out_cmp = tmp_path / "depth_only_cmp"
    assert _drift(tmp_path, ids, out_cmp, "--depth-only", "--baseline", str(planted_base)) == 0
    cs = json.loads((out_cmp / "summary.json").read_text())
    assert cs["configs"][0]["results"]["depths"][1]["first_difference"] == 4
    assert "d2-forced" in [q["id"] for q in cs["configs"][0]["results"]["requests"]]
    assert not any(q["id"].startswith("r") for q in cs["configs"][0]["results"]["requests"])
    assert list(read_rows(out_cmp / "default" / "forced.tsv")) == ["d2"]
