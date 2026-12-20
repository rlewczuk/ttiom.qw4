# SPDX-License-Identifier: Apache-2.0
"""Engine.score's start and keep_from against build/ttiom --fake-backend (protocol 6, docs/ENGINE-JSONL.md § Requests):
what goes on the wire, which events are held, and the restore a start makes."""

import json
import os

import pytest

from ttiom.client import Engine, RequestError

from .conftest import T, fake_step_cpu_sets, timeout_seconds

IDS = [3 + (k * 7) % 250 for k in range(300)]


@pytest.fixture(scope="module")
def engine(engine_bin):
    sets = ["prompt_cache.min_tokens=16", *fake_step_cpu_sets()]
    with Engine(engine=engine_bin, fake=True, sets=sets) as engine:
        engine.wait_ready(timeout=T)
        yield engine


@pytest.fixture
def sent(engine, monkeypatch) -> list:
    lines = []
    write = Engine._write

    def record(self, message):
        lines.append(json.loads(json.dumps(message)))
        write(self, message)

    monkeypatch.setattr(Engine, "_write", record)
    return lines


def test_plain_score_sends_no_start_and_keeps_every_row(engine, sent):
    s = engine.score(IDS, timeout=T)
    assert "start" not in sent[-1]
    assert "probe" not in sent[-1]
    assert "probe" not in s.final
    assert [e["pos"] for e in s.events] == list(range(299))
    assert s.dropped == 0 and s.final["positions"] == 299


def test_keep_from_counts_the_rows_below_it_and_holds_none(engine, sent):
    s = engine.score(IDS, timeout=T, keep_from=250)
    assert "start" not in sent[-1]
    assert [e["pos"] for e in s.events] == list(range(250, 299))
    assert s.dropped == 250 and s.final["positions"] == 299


def test_start_restores_the_prefix_and_writes_from_it(engine, sent):
    engine.complete(tokens=IDS[:200], max_tokens=1, temperature=0, cache={"history_end": 200}, timeout=T)
    full = engine.score(IDS, timeout=T)
    s = engine.score(IDS, timeout=T, start=200, keep_from=200)
    assert sent[-1]["start"] == 200
    assert s.final["cached_tokens"] == 200 and s.final["positions"] == 99 and s.dropped == 0
    strip = [{k: v for k, v in e.items() if k != "id"} for e in s.events]
    assert strip == [{k: v for k, v in e.items() if k != "id"} for e in full.events[200:]]


def test_a_bad_start_is_the_request_s_error(engine):
    with pytest.raises(RequestError, match="start"):
        engine.score(IDS[:3], timeout=T, start=2)


def test_probe_sends_field_and_returns_final_probe(engine, sent, tmp_path):
    probe_dir = tmp_path / "probe"
    req_probe = {"positions": [2, 20], "dir": str(probe_dir)}
    s = engine.score(IDS[:30], timeout=T, probe=req_probe)
    assert sent[-1]["probe"] == req_probe
    assert s.final["probe"] == {
        "dir": str(probe_dir),
        "manifest": str(probe_dir / "manifest.json"),
        "positions": [2, 20],
        "file_count": 1,
    }
    manifest = json.loads((probe_dir / "manifest.json").read_text())
    assert manifest["version"] == 1
    assert manifest["positions"] == [2, 20]


def test_bad_probe_is_request_error(engine, tmp_path):
    with pytest.raises(RequestError, match="probe"):
        engine.score(IDS[:10], timeout=T, probe={"positions": [], "dir": str(tmp_path / "p")})


def test_fake_step_cpu_sets_avoids_core0_when_other_cpus_are_allowed():
    assert fake_step_cpu_sets(allowed={0}, core0_siblings={0, 16}) == ()
    assert fake_step_cpu_sets(allowed=set(), core0_siblings={0, 16}) == ()
    assert fake_step_cpu_sets(allowed={0, 16}, core0_siblings={0, 16}) == ("threads.step_cpu=16",)
    sets = fake_step_cpu_sets(allowed={0, 1, 2, 16}, core0_siblings={0, 16})
    assert len(sets) == 1 and sets[0] in {"threads.step_cpu=1", "threads.step_cpu=2"}


def test_score_engine_runs_off_cpu0_when_allowed(engine):
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) > 1:
        assert engine.config["config"]["threads.step_cpu"] != 0


def test_timeout_seconds_scales_with_timeout_factor(monkeypatch):
    monkeypatch.delenv("TTIOM_TEST_TIMEOUT_FACTOR", raising=False)
    assert timeout_seconds() == 30.0
    monkeypatch.setenv("TTIOM_TEST_TIMEOUT_FACTOR", "3")
    assert timeout_seconds() == 90.0
    monkeypatch.setenv("TTIOM_TEST_TIMEOUT_FACTOR", "0.5")
    assert timeout_seconds() == 30.0
    monkeypatch.setenv("TTIOM_TEST_TIMEOUT_FACTOR", "not-a-number")
    assert timeout_seconds() == 30.0
