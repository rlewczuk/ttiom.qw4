# SPDX-License-Identifier: Apache-2.0
"""tools/server-acceptance's Model-neutral seams: the served name from `/v1/models`, the per-Model tables and client
entries of the real docs/SERVER.md, the harness configs built for one served name, the effort-line and penalty
checks on hand-made `engine_traffic` lines, and cache_report's `post-side` class and Tier summary. No server runs."""

import argparse
import http.server
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "server-acceptance"
sys.path.insert(0, str(TOOLS))

import agent_task  # noqa: E402
import cache_e2e  # noqa: E402
import cache_report as cr  # noqa: E402
import penalty_check  # noqa: E402
import serverrun  # noqa: E402

QWEN = "qwen4-35b-a3b"
SERVED = (QWEN,)
EFFORT_ROWS = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "none given"]


# -- the served name -------------------------------------------------------------------------------------------------
def test_served_model_reads_the_first_models_id():
    seen = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server's name
            seen["path"], seen["auth"] = self.path, self.headers.get("Authorization")
            body = json.dumps({"object": "list", "data": [{"id": QWEN, "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        assert serverrun.served_model(base, "k1") == QWEN
    finally:
        server.shutdown()
    assert seen == {"path": "/v1/models", "auth": "Bearer k1"}


def test_set_is_repeatable_and_appended_to_the_engine_set(tmp_path, monkeypatch):
    parser = argparse.ArgumentParser()
    serverrun.add_run_args(parser)
    args = parser.parse_args(["--set", "fake.salt=1", "--set", "sessions=1"])
    assert args.engine_set == ["fake.salt=1", "sessions=1"]
    assert parser.parse_args([]).engine_set == []
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    run = serverrun.Run("set-test", fake=True, fake_keys={"step_ms": 20}, engine_set=args.engine_set)
    assert run.build_config()["engine"]["set"] == ["fake.step_ms=20", "fake.salt=1", "sessions=1"]


def test_no_served_name_in_the_tools():
    for path in sorted(TOOLS.glob("*.py")):
        text = path.read_text()
        for name in SERVED:
            assert name not in text, f"{path.name} names {name}"


def test_the_tool_project_does_not_depend_on_ttiom():
    deps = re.search(r"dependencies = \[(.*?)\]", (TOOLS / "pyproject.toml").read_text(), re.S).group(1)
    assert "ttiom" not in deps


# -- docs/SERVER.md's tables and entries -----------------------------------------------------------------------------
def test_effort_table_has_every_row_for_qwen():
    table = serverrun.effort_table()
    assert list(table) == EFFORT_ROWS
    for cells in table.values():
        assert set(cells) == set(SERVED)
    qwen = {row: cells[QWEN] for row, cells in table.items()}
    assert qwen["none"] == qwen["minimal"] == ("Reasoning effort is set to off.", False)
    assert qwen["low"] == ("Reasoning effort is set to low.", True)
    assert qwen["medium"] == ("Reasoning effort is set to high.", True)
    for row in ("high", "xhigh", "max", "ultra", "none given"):
        assert qwen[row] == ("Reasoning effort is set to xhigh.", True)


def test_sampling_table_has_both_modes_for_qwen():
    table = serverrun.sampling_table()
    assert set(table) == set(SERVED)
    for modes in table.values():
        assert set(modes) == {"chat", "thinking"}
    assert table[QWEN]["chat"] == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    assert table[QWEN]["thinking"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": None}


@pytest.mark.parametrize("served", SERVED)
def test_client_entries_for_qwen(served):
    opencode = json.loads(serverrun.client_entry("### opencode", served))
    assert opencode["limit"] == {"context": 131072, "output": 32768}
    omp = serverrun.client_entry("### omp", served)
    assert omp.lstrip().startswith(f"- id: {served}\n")
    assert omp.count("- id:") == 1
    assert "interleaved" in opencode
    assert "thinkingFormat: openai" in omp


# -- harness configs per served name ------------------------------------------------------------------------------
@pytest.mark.parametrize("served", SERVED)
def test_opencode_config_holds_only_the_served_entry(served):
    harness = agent_task.make_harness("opencode", "local", "http://127.0.0.1:1/v1", served)
    config = json.loads(harness.home_files[".config/opencode/opencode.json"])
    assert list(config["provider"]["ttiom"]["models"]) == [served]
    assert config["model"] == config["small_model"] == f"ttiom/{served}"
    if served == QWEN:
        assert config["provider"]["ttiom"]["models"][QWEN]["interleaved"] == {"field": "reasoning_content"}
    argv, _ = harness.argv("task", "x")
    assert argv[1:3] == ["--standalone", "run"] and f"ttiom/{served}" in argv
    assert harness.env == [agent_task.OPENCODE_NO_FETCH]


@pytest.mark.parametrize("served", SERVED)
@pytest.mark.parametrize("case", ["local", "responses"])
def test_omp_models_yml_holds_only_the_served_entry(served, case):
    text = agent_task.omp_models_yml("http://127.0.0.1:1/v1", case, served)
    assert re.findall(r"- id: (\S+)", text) == [served]
    assert "baseUrl: http://127.0.0.1:1/v1" in text
    compat = re.findall(r"^ *compat: \{(.*)\}$", text, re.M)
    want = (["thinkingFormat: openai"] if served == QWEN else []) + (
        ["streamFirstEventTimeoutMs: 1800000", "streamIdleTimeoutMs: 1800000"] if case != "local" else []
    )
    assert [k.strip() for c in compat for k in c.split(",")] == want
    assert len(compat) == (1 if want else 0)


@pytest.mark.parametrize("served", SERVED)
def test_omp_config_and_flags_name_the_served_model(served):
    harness = agent_task.make_harness("omp", "local", "http://127.0.0.1:1/v1", served)
    assert f"default: ttiom/{served}\n" in harness.home_files[".omp/agent/config.yml"]
    assert (
        "disabledProviders: [llama.cpp, lm-studio, ollama, factory-droid,"
        in harness.home_files[".omp/agent/config.yml"]
    )
    assert agent_task.OMP_CODEX_VERSION_FILE in harness.home_files
    argv, _ = harness.argv("task", "x")
    assert argv[argv.index("--model") + 1] == served


@pytest.mark.parametrize("served", SERVED)
def test_cache_e2e_merges_its_compat_into_the_entry(tmp_path, served):
    _, files, _ = cache_e2e.harness_setup("omp-chat", "http://127.0.0.1:1/v1", tmp_path, False, served)
    compat = re.findall(r"^ *compat: \{(.*)\}$", files[".omp/agent/models.yml"], re.M)
    assert len(compat) == 1
    assert "supportsPromptCacheKey: true" in compat[0]
    assert ("thinkingFormat: openai" in compat[0]) == (served == QWEN)


# -- effort lines on the engine's generate line ----------------------------------------------------------------------
def traffic(direction, event):
    return {"type": "engine_traffic", "dir": direction, "line": json.dumps(event)}


QWEN_GENERATE = {
    "type": "generate",
    "id": "b-7",
    "parts": [
        {"special": "<|im_start|>"},
        "system\nReasoning effort is set to low.",
        {"special": "<|im_end|>"},
        "\n",
        {"special": "<|im_start|>"},
        "user\nWhat is 17 * 23?",
    ],
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
}


def test_generate_line_and_effort_line_check():
    lines = [traffic("in", {"type": "count", "id": "b-7", "parts": []}), traffic("in", QWEN_GENERATE)]
    lines += [{"type": "access", "id": "b-7"}]
    table = serverrun.effort_table()
    qwen = serverrun.prompt_text(serverrun.generate_line(lines, "b-7"))
    qwen_prefix = serverrun.effort_prefix([c[QWEN][0] for c in table.values()])
    assert qwen_prefix == "Reasoning effort is set to "
    assert serverrun.effort_line_check(qwen, table["low"][QWEN][0], qwen_prefix)
    assert not serverrun.effort_line_check(qwen, table["medium"][QWEN][0], qwen_prefix)
    assert not serverrun.effort_line_check(qwen, None, qwen_prefix)
    assert serverrun.effort_line_check("hello without effort", None, qwen_prefix)
    assert serverrun.generate_line(lines, "b-9") is None


# -- penalty_check's helpers -------------------------------------------------------------------------------------
def test_repeats_from_token_events():
    lines = [traffic("out", {"type": "token", "id": "b-1", "token": t, "text": "x"}) for t in (5, 6, 5, 5, 7)]
    lines += [traffic("out", {"type": "token", "id": "b-2", "token": 5, "text": "x"})]
    lines += [traffic("out", {"type": "final", "id": "b-1", "finish_reason": "length"})]
    ids = penalty_check.completion_ids(lines, "b-1")
    assert ids == [5, 6, 5, 5, 7]
    assert penalty_check.repeats(ids) == 2
    assert penalty_check.repeats([]) == 0


def test_repetition_prompt_only_when_the_story_misses_the_precondition():
    m = penalty_check.MIN_REPEATS
    assert not penalty_check.use_repetition_prompt(False, m)
    assert penalty_check.use_repetition_prompt(False, m - 1)
    assert penalty_check.use_repetition_prompt(True, m + 10)


def test_penalty_fields_present_only_when_nonzero():
    assert penalty_check.penalty_fields_ok({"temperature": 0}, 0, 0)
    assert penalty_check.penalty_fields_ok({"frequency_penalty": 2}, 2, 0)
    assert not penalty_check.penalty_fields_ok({"frequency_penalty": 2, "presence_penalty": 0}, 2, 0)
    assert not penalty_check.penalty_fields_ok({}, 0, 2)


def test_defaults_against_the_sampling_table():
    table = serverrun.sampling_table()
    qwen_chat = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    assert penalty_check.defaults_diff(qwen_chat, table[QWEN]["chat"]) == []
    assert penalty_check.defaults_diff({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, table[QWEN]["thinking"]) == []
    assert penalty_check.defaults_diff(qwen_chat, table[QWEN]["thinking"]) != []
    assert penalty_check.defaults_diff({"temperature": 1.0, "top_p": 0.95}, table[QWEN]["thinking"]) == [
        "top_k absent (table 20.0)"
    ]


def test_overridden_ids_from_the_engine_warnings():
    warn = {"type": "warning", "code": "sampling_overridden", "message": "b-3: Reproducible Mode samples greedily"}
    lines = [traffic("err", warn), traffic("err", {"type": "diag", "id": "b-4"})]
    assert penalty_check.overridden_ids(lines) == {"b-3"}


# -- cache_report: the side Request and the Tiers ------------------------------------------------------------------
def access(conn, t, rid, system, prompt, cached, tier, restore_ms):
    body = json.dumps({"messages": [{"role": "system", "content": system}, {"role": "user", "content": "x"}]})
    return [
        {"t": t, "type": "traffic", "conn": conn, "dir": "in", "method": "POST", "path": "/v1/chat/completions",
         "body": body},
        {"t": t + 1, "type": "access", "conn": conn, "id": rid, "method": "POST", "path": "/v1/chat/completions",
         "status": 200, "prompt_tokens": prompt, "completion_tokens": 10, "cached_tokens": cached,
         "cache_tier": tier, "restore_ms": restore_ms},
    ]  # fmt: skip


def test_post_side_is_counted_and_tiers_are_summarized():
    lines = access(1, 10, "b-1", "agent", 1000, 0, None, None)
    lines += access(2, 20, "b-2", "agent", 1100, 1000, "device", 1.0)
    lines += access(3, 30, "b-3", "You summarize text.", 2000, 0, None, None)
    lines += access(4, 40, "b-4", "agent", 1200, 1100, "host", 50.0)
    lines += access(5, 60, "b-5", "agent", 1300, 1200, "ssd", 300.0)
    lines += access(6, 70, "b-6", "agent", 1400, 1300, "device", 3.0)
    events = [
        {"t": 29, "event": "side_start"},
        {"t": 35, "event": "side_end"},
        {"t": 50, "event": "restart_start"},
        {"t": 55, "event": "restart_end"},
    ]
    result = cr.analyze(lines, events, [], [])
    assert [r["cls"] for r in result["requests"]] == ["main", "main", "side", "post-side", "post-restart", "main"]
    assert result["hit_ratio"]["requests"] == 4  # the first main is not counted, the side Request never
    assert result["tiers"] == {
        "device": {"requests": 2, "counted": 2, "cached": 2300, "restore_ms_median": 2.0},
        "host": {"requests": 1, "counted": 1, "cached": 1100, "restore_ms_median": 50.0},
        "miss": {"requests": 2, "counted": 0, "cached": 0, "restore_ms_median": None},
        "ssd": {"requests": 1, "counted": 1, "cached": 1200, "restore_ms_median": 300.0},
    }
    assert result["tier_checks"] == [
        {"check": "post-side", "n": 4, "id": "b-4", "tier": "host", "cached_tokens": 1100},
        {"check": "post-restart", "n": 5, "id": "b-5", "tier": "ssd", "cached_tokens": 1200},
    ]
    report = cr.render_report(result, {"name": "x"})
    assert "| host | 1 | 1 | 1100 | 50 |" in report
    assert "- post-side: #4 `b-4` tier host, cached 1100" in report


# -- checkout_name() and git_state() ---------------------------------------------------------------------------------
def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _init_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "tracked.txt").write_text("v1\n")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-m", "init")
    return _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (
            "/home/u/.cswtmp/ttiom/SERVER-ACCEPTANCE-CHECKOUT-NAME/ttiom.qw4",
            "SERVER-ACCEPTANCE-CHECKOUT-NAME--ttiom.qw4",
        ),
        ("/home/u/.cswtmp/ttiom/007-QWEN4-35B/SUB/ttiom.qw4", "007-QWEN4-35B--SUB--ttiom.qw4"),
        (
            "/home/u/proj/.cswd/work/SERVER-ACCEPTANCE-CHECKOUT-NAME/ttiom.qw4",
            "SERVER-ACCEPTANCE-CHECKOUT-NAME--ttiom.qw4",
        ),
        ("/home/u/proj/.cswd/work/007-QWEN4-35B/SUB/ttiom.qw4", "007-QWEN4-35B--SUB--ttiom.qw4"),
        ("/home/u/proj/src/ttiom.qw4", "ttiom.qw4"),
        ("/home/u/.cswtmp/ttiom", "ttiom"),
        ("/home/u/.cswd/work", "work"),
    ],
)
def test_checkout_name_flattens_csw_mirrors_and_worktrees(path, expected):
    assert serverrun.checkout_name(path) == expected


def test_checkout_name_defaults_to_serverrun_repo(tmp_path, monkeypatch):
    mirror = tmp_path / ".cswtmp" / "ttiom" / "007-QWEN4-35B" / "SUB" / "ttiom.qw4"
    mirror.mkdir(parents=True)
    monkeypatch.setattr(serverrun, "REPO", mirror)
    assert serverrun.checkout_name() == "007-QWEN4-35B--SUB--ttiom.qw4"


def test_git_state_in_gitless_mirror_ignores_enclosing_git(tmp_path, monkeypatch):
    _init_repo(tmp_path)
    mirror = tmp_path / ".cswtmp" / "ttiom" / "ISSUE" / "ttiom.qw4"
    mirror.mkdir(parents=True)
    (mirror / "README.md").write_text("mirror\n")
    monkeypatch.setattr(serverrun, "REPO", mirror)
    assert serverrun.git_state() == {"commit": "unknown", "dirty": False}


def test_git_state_tracks_clean_dirty_and_linked_worktree(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    monkeypatch.setattr(serverrun, "REPO", repo)
    assert serverrun.git_state() == {"commit": sha, "dirty": False}

    (repo / "untracked.txt").write_text("u\n")
    assert serverrun.git_state() == {"commit": sha, "dirty": False}

    (repo / "tracked.txt").write_text("v2\n")
    assert serverrun.git_state() == {"commit": sha, "dirty": True}
    (repo / "tracked.txt").write_text("v1\n")

    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", "--detach", str(wt))
    assert (wt / ".git").is_file()
    monkeypatch.setattr(serverrun, "REPO", wt)
    assert serverrun.git_state() == {"commit": sha, "dirty": False}
    (wt / "tracked.txt").write_text("v3\n")
    assert serverrun.git_state() == {"commit": sha, "dirty": True}


def test_git_state_on_live_repo():
    state = serverrun.git_state()
    if (serverrun.REPO / ".git").exists():
        assert re.fullmatch(r"[0-9a-f]{40}", state["commit"])
        assert isinstance(state["dirty"], bool)
    else:
        assert state == {"commit": "unknown", "dirty": False}


def test_init_scratch_git_creates_clean_repo_for_gitless_clone(tmp_path):
    clone = tmp_path / "clone"
    clone.mkdir()
    glossary = clone / "GLOSSARY.md"
    glossary.write_text("**Cache Group**: original.\n")

    cache_e2e.init_scratch_git(clone)
    assert (clone / ".git").is_dir()
    assert _git(clone, "status", "--short") == ""
    log_lines = _git(clone, "log", "--oneline", "-5").splitlines()
    assert len(log_lines) == 1

    glossary.write_text("**Cache Group**: edited.\n")
    assert "GLOSSARY.md" in _git(clone, "diff", "--stat")
    _git(clone, "checkout", "--", "GLOSSARY.md")
    assert glossary.read_text() == "**Cache Group**: original.\n"
    assert _git(clone, "diff", "--stat") == ""

    # Already-initialized clone is left untouched.
    cache_e2e.init_scratch_git(clone)
    assert len(_git(clone, "log", "--oneline", "-5").splitlines()) == 1


@pytest.mark.parametrize("fake", [False, True])
def test_cache_e2e_run_main_works_in_gitless_mirror(tmp_path, monkeypatch, fake):
    _init_repo(tmp_path)
    mirror = tmp_path / ".cswtmp" / "ttiom" / "ISS" / "ttiom.qw4"
    mirror.mkdir(parents=True)
    (mirror / "GLOSSARY.md").write_text("**Cache Group**: original.\n")
    monkeypatch.setattr(serverrun, "REPO", mirror)
    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TTIOM_TMP_DIR", str(tmp_path / "tmp"))

    seen: dict[str, object] = {}

    class StubRun:
        def __init__(self, name, **kwargs):
            seen["scope_gib"] = kwargs.get("scope_gib")
            self.name = name
            self.dir = data_dir / "cache-e2e" / name
            self.dir.mkdir(parents=True, exist_ok=True)
            self.api_key = "test-key"
            self.base_url = "http://127.0.0.1:1/v1"
            self.engine_set = list(kwargs.get("engine_set") or [])

        def say(self, msg):
            pass

        def engine_write_bytes(self):
            return 0

    monkeypatch.setattr(cache_e2e, "quiet_gate", lambda wait_s, say: {"mem_available_gib": 54.0, "waited_s": 0})
    monkeypatch.setattr(cache_e2e, "Run", StubRun)
    monkeypatch.setattr(serverrun, "run_script", lambda run, body: 0)
    monkeypatch.setattr(
        cache_e2e.cache_report,
        "report",
        lambda run_dir: {
            "hit_ratio": {"ratio": 1.0, "cached": 100, "prompt": 100, "requests": 1},
            "recomputed": {"sum": 0, "requests": []},
        },
    )

    args = argparse.Namespace(
        run="omp-chat", parts="p1-1", fake=fake, gate_wait=1, pause_s=0, no_pruning=False, engine_set=[]
    )
    assert cache_e2e.run_main(args) == 0
    assert seen["scope_gib"] == (None if fake else cache_e2e.SCOPE_GIB)

    clone = agent_task.scratch_root().parent / "cache-e2e" / "omp"
    assert (clone / ".git").is_dir()
    assert _git(clone, "status", "--short") == ""
    assert len(_git(clone, "log", "--oneline", "-5").splitlines()) == 1
