# SPDX-License-Identifier: Apache-2.0
import copy
import gzip
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ttiom.ref import cli
from ttiom.ref.calibration import adapters, sample, sources

REPO = Path(__file__).resolve().parents[3]
REV = "0123456789abcdef0123456789abcdef01234567"
QWEN_CATEGORIES = (*sources.CATEGORIES, sources.CODING_SESSION)


def test_git_commit_is_the_checkout_head_or_unknown_outside_git(monkeypatch, tmp_path):
    if (REPO / ".git").exists():
        head, dirty = sample.git_commit()
        assert re.fullmatch(r"[0-9a-f]{40}", head) and isinstance(dirty, bool)
    else:
        assert sample.git_commit() == ("unknown", True)

    # Enclosing git repo at tmp_path must never hijack a git-less Mirror inside it.
    outer = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    (tmp_path / "outer.txt").write_text("outer\n")
    for args in (["init", "-q"], ["add", "outer.txt"], ["commit", "-qm", "outer"]):
        subprocess.run([*outer, *args], check=True, capture_output=True)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    monkeypatch.setattr(sample, "_REPO", mirror)
    assert sample.git_commit() == ("unknown", True)

    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    (repo / "f.txt").write_text("clean\n")
    for args in (["init", "-q"], ["add", "f.txt"], ["commit", "-qm", "init"]):
        subprocess.run([*git, *args], check=True, capture_output=True)
    monkeypatch.setattr(sample, "_REPO", repo)
    head, dirty = sample.git_commit()
    assert re.fullmatch(r"[0-9a-f]{40}", head) and dirty is False
    (repo / "f.txt").write_text("dirty\n")
    assert sample.git_commit() == (head, True)


def _file_entry(tmp_path, repo, path, data: bytes, **extra):
    served = tmp_path / "served" / repo / path
    served.parent.mkdir(parents=True, exist_ok=True)
    served.write_bytes(data)
    return {
        "path": path,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "url": served.as_uri(),
        **extra,
    }


def _sources_doc(datasets, seed="s1", categories=None):
    return {
        "name": "test-calibration",
        "seed": seed,
        "limits": {
            "max_tokens": 8192,
            "long_tokens": [8193, 24576],
            "total_tokens": [1, 10**9],
            "share_tolerance": 1.0,
            "language_share": [0.0, 1.0],
            "min_languages": 0,
            "required_languages": [],
        },
        "categories": categories
        or {c: sum(d["target"] for d in datasets if d["category"] == c) for c in QWEN_CATEGORIES},
        "datasets": datasets,
    }


def _dataset(key, category, files, target, **extra):
    return {
        "key": key,
        "category": category,
        "repo": f"org/{key}",
        "revision": REV,
        "license": ["Apache-2.0"],
        "url": f"https://huggingface.co/datasets/org/{key}",
        "provenance": "test rows",
        "filters": {},
        "target": target,
        "stop_gap": 1,
        "files": files,
        **extra,
    }


def _write(tmp_path, doc, name="sources.json"):
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return path


@pytest.fixture
def one_file(tmp_path):
    entry = _file_entry(tmp_path, "org/code", "data/a.jsonl", b'{"code": "x"}\n')
    stop = _file_entry(tmp_path, "org/swe", "a.parquet", b"y")
    block = {"repo": "org/swe", "revision": REV, "rows": 2, "min_docs": 3, "max_tokens": 9, "max_exempt_share": 0.05}
    doc = _sources_doc([_dataset("code", "code", [entry], 10)]) | {"model": "qwen4", "stoplist": block | stop}
    return doc, entry


# sources


def test_sources_load_gives_the_datasets_and_files(tmp_path, one_file):
    doc, entry = one_file
    src = sources.load(_write(tmp_path, doc))
    assert src.name == "test-calibration" and src.seed == "s1"
    (ds,) = src.datasets
    assert ds.key == "code" and ds.revision == REV and ds.license == ("Apache-2.0",)
    assert ds.files[0].path == "data/a.jsonl" and ds.files[0].sha256 == entry["sha256"]
    assert src.sha256 == hashlib.sha256((tmp_path / "sources.json").read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["datasets"][0].update(revision="main"), "revision"),
        (lambda d: d["datasets"][0].update(license=["CC-BY-NC"]), "CC-BY-NC"),
        (lambda d: d["datasets"][0].update(url="https://example.com/org/code"), "url"),
        (lambda d: d["datasets"][0]["files"][0].update(url="https://huggingface.co/datasets/org/code/a"), "url"),
        (lambda d: d["datasets"][0]["files"][0].update(sha256="abc"), "sha256"),
        (lambda d: d["datasets"][0].update(category="poetry"), "poetry"),
        (lambda d: d["categories"].update(code=11), "target"),
    ],
)
def test_sources_load_refuses_a_bad_field(tmp_path, one_file, change, message):
    doc = copy.deepcopy(one_file[0])
    change(doc)
    with pytest.raises(ValueError, match=message):
        sources.load(_write(tmp_path, doc))


def test_sources_accept_the_hub_url_form(tmp_path, one_file):
    doc = copy.deepcopy(one_file[0])
    doc["datasets"][0]["files"][0]["url"] = f"https://huggingface.co/datasets/org/code/resolve/{REV}/data/a.jsonl"
    assert sources.load(_write(tmp_path, doc)).datasets[0].files[0].url.startswith("https://huggingface.co/")


def test_sources_fetch_file_downloads_and_checks(tmp_path, one_file):
    doc, _ = one_file
    entry = sources.load(_write(tmp_path, doc)).datasets[0].files[0]
    path, downloaded = sources.fetch_file(entry, tmp_path / "cache")
    assert path == tmp_path / "cache" / "org/code" / "data/a.jsonl"
    assert path.read_bytes() == b'{"code": "x"}\n' and downloaded == entry.size
    assert sources.fetch_file(entry, tmp_path / "cache") == (path, 0)  # cached and checked


def test_sources_fetch_file_refuses_one_changed_byte(tmp_path, one_file):
    doc, _ = one_file
    entry = sources.load(_write(tmp_path, doc)).datasets[0].files[0]
    (tmp_path / "served/org/code/data/a.jsonl").write_bytes(b'{"code": "y"}\n')
    with pytest.raises(ValueError, match="data/a.jsonl"):
        sources.fetch_file(entry, tmp_path / "cache")
    assert not any((tmp_path / "cache").rglob("*.jsonl*"))


def test_sources_a_corrupted_cached_file_is_fetched_again(tmp_path, one_file):
    doc, _ = one_file
    entry = sources.load(_write(tmp_path, doc)).datasets[0].files[0]
    path, _ = sources.fetch_file(entry, tmp_path / "cache")
    path.write_bytes(b'{"code": "z"}\n')
    assert sources.fetch_file(entry, tmp_path / "cache") == (path, entry.size)
    assert path.read_bytes() == b'{"code": "x"}\n'


# adapters

ERROR = r"(?i)^\s*(error|failed)\b"


TOUCAN = {"error_pattern": ERROR, "generator_models": ["oss120b"], "judge_steps": ["3.2"]}


def _toucan_row(messages, tools=None, models=(("1.2", "oss120b"), ("3.2", "kimik2w4a16"))):
    tools = tools or [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    configs = [{"model": m, "generation_params": {"step": step}} for step, m in models]
    metadata = {"synthetic_data_gen_configs": configs}
    return {"messages": json.dumps(messages), "available_tools": json.dumps(tools), "metadata": json.dumps(metadata)}


def _call(name, args, call_id):
    return {"role": "assistant", "content": "", "function_call": {"name": name, "arguments": args, "call_id": call_id}}


def test_adapter_toucan_merges_assistant_messages_into_turns():
    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    row = _toucan_row(
        [
            {"role": "system", "content": "# Tools\n<tools>...</tools>"},
            {"role": "user", "content": "Find cats."},
            {"role": "assistant", "content": "", "reasoning_content": "Search."},
            _call("search", '{"q": "cats"}', "c1"),
            _call("search", '{"q": "kittens"}', "c2"),
            {"role": "function", "content": "3 cats", "name": "search"},
            {"role": "function", "content": "Error: rate limit", "name": "search"},
            {"role": "assistant", "content": "", "reasoning_content": "Summarize."},
            {"role": "assistant", "content": "Three cats."},
            {"role": "user", "content": "Thanks"},
        ],
        tools,
    )
    assert adapters.toucan(row, TOUCAN) == adapters.Sample(
        messages=[
            {"role": "system", "content": "", "tools": tools},
            {"role": "user", "content": "Find cats."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Search.",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"q": "cats"}'}},
                    {"id": "c2", "type": "function", "function": {"name": "search", "arguments": '{"q": "kittens"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "3 cats"},
            {"role": "tool", "tool_call_id": "c2", "content": "Error: rate limit"},
            {"role": "assistant", "content": "Three cats.", "reasoning_content": "Summarize."},
        ]
    )


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],  # no tool result
        [
            {"role": "user", "content": "Find cats."},
            _call("search", "{}", "c1"),
            {"role": "function", "content": '{"type":"text","text":"Error: no route"}', "name": "search"},
            _call("search", "{}", "c2"),
            {"role": "function", "content": "failed to connect", "name": "search"},
            {"role": "assistant", "content": "Sorry."},
        ],  # every tool result is an error
    ],
)
def test_adapter_toucan_filters_sessions_without_a_good_tool_result(messages):
    assert adapters.toucan(_toucan_row(messages), TOUCAN) == adapters.FILTER


def test_adapter_toucan_filters_text_from_a_model_outside_the_generators():
    messages = [
        {"role": "user", "content": "Find cats."},
        _call("search", "{}", "c1"),
        {"role": "function", "content": "3 cats", "name": "search"},
        {"role": "assistant", "content": "Three."},
    ]
    assert adapters.toucan(_toucan_row(messages), TOUCAN) != adapters.FILTER  # a judge step may use any model
    assert adapters.toucan(_toucan_row(messages, models=[("1.2", "kimik2w4a16")]), TOUCAN) == adapters.FILTER


def test_adapter_github_code_keeps_the_listed_licences():
    f = {"licenses": ["mit", "apache-2.0"]}
    assert adapters.github_code({"code": "int x;\n", "license": "mit"}, f) == adapters.Sample(text="int x;\n")
    assert adapters.github_code({"code": "int x;\n", "license": "gpl-3.0"}, f) == adapters.FILTER


def _node(text, role, rank=None, mid="m", replies=()):
    return {"text": text, "role": role, "rank": rank, "message_id": mid, "replies": list(replies)}


def test_adapter_oasst2_walks_the_best_ranked_path():
    tree = {
        "prompt": _node(
            "Q1",
            "prompter",
            mid="p",
            replies=[
                _node("unranked", "assistant", None, "a0"),
                _node("second", "assistant", 1, "a1"),
                _node("tie-later", "assistant", 0, "b9", [_node("Q2", "prompter", 0, "x")]),
                _node("best", "assistant", 0, "b1", [_node("Q2 best", "prompter", 0, "c", [])]),
            ],
        )
    }
    assert adapters.oasst2(tree, {}) == adapters.Sample(
        messages=[{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "best"}]
    )  # the trailing user turn is dropped
    assert adapters.oasst2({"prompt": _node("Q", "prompter")}, {}) == adapters.FILTER


def test_adapter_openr1_math_splits_the_first_verified_complete_generation():
    row = {
        "problem": "1+1?",
        "generations": ["<think>\nguess\n</think>\n3", "<think>\ncut", "<think>\nadd\n</think>\n\n**2**"],
        "correctness_math_verify": [False, True, True],
        "is_reasoning_complete": [True, False, True],
    }
    assert adapters.openr1_math(row, {}) == adapters.Sample(
        messages=[
            {"role": "user", "content": "1+1?"},
            {"role": "assistant", "content": "**2**", "reasoning_content": "add"},
        ]
    )
    row["correctness_math_verify"] = [False, True, False]
    assert adapters.openr1_math(row, {}) == adapters.FILTER


def test_adapter_wikipedia_joins_title_and_text():
    assert adapters.wikipedia({"title": "Paris", "text": "Capital."}, {}) == adapters.Sample(text="Paris\n\nCapital.")


def test_adapter_arxiv_keeps_the_listed_licences():
    f = {"licenses": ["CC BY 4.0"]}
    assert adapters.arxiv({"text": "Paper", "metadata": {"license": "CC BY 4.0"}}, f) == adapters.Sample(text="Paper")
    assert adapters.arxiv({"text": "Paper", "metadata": {"license": "Public Domain"}}, f) == adapters.FILTER


def test_adapter_registry_covers_the_six_keys():
    assert set(adapters.ADAPTERS) == {"toucan", "github-code-clean", "oasst2", "openr1-math", "wikipedia", "arxiv"}


# synthetic row helpers shared with test_calibration_qwen.py

TEACHER = "The quick brown fox jumps over the lazy dog near the riverbank.\n"
PLANTED = "x = 'quick brown fox jumps'\n"  # 13+ bytes of the Teacher text, so 13+ shared ids


def _parquet(rows):
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buf)
    return buf.getvalue()


def _jsonl_gz(rows):
    return gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode(), mtime=0)


def _synthetic_rows():
    code = [{"code": f"def f{i}():\n    return {i}\n", "license": "mit" if i % 4 else "gpl-3.0"} for i in range(40)]
    code[5] = {"code": PLANTED, "license": "mit"}
    code[6] = code[7] = {"code": "dup = 1\n", "license": "apache-2.0"}
    chat = [
        {"prompt": _node(f"Question {i}?", "prompter", mid=f"p{i}", replies=[_node(f"Answer {i}.", "assistant", 0)])}
        for i in range(30)
    ]
    agent = []
    for i in range(20):
        result = "Error: down" if i % 5 == 0 else f"result {i}"
        messages = [
            {"role": "user", "content": f"Look up {i}."},
            {"role": "assistant", "content": "", "reasoning_content": "Use the tool."},
            _call("search", json.dumps({"q": str(i)}), f"c{i}"),
            {"role": "function", "content": result, "name": "search"},
            {"role": "assistant", "content": f"Found {i}."},
        ]
        agent.append(_toucan_row(messages))
    math = [
        {
            "problem": f"{i}+1?",
            "generations": [f"<think>\n{i} plus one\n</think>\n{i + 1}"],
            "correctness_math_verify": [True],
            "is_reasoning_complete": [True],
        }
        for i in range(20)
    ]
    wiki = {lang: [{"title": f"{lang} {i}", "text": f"Article {i} in {lang}.\n"} for i in range(20)] for lang in "ab"}
    paper = "".join(f"Line {k} of the paper body.\n" for k in range(3))
    arxiv = [{"text": f"Paper {i}\n" + paper * (1 + i % 3), "metadata": {"license": "CC BY"}} for i in range(15)]
    return code, chat, agent, math, wiki, arxiv


# cli


def test_cli_exposes_only_profile_and_lists_fetch_and_check(capsys):
    assert list(cli.COMMANDS) == ["profile"]
    assert {"fetch", "check", "trace", "build", "all"} == set(cli.PROFILE_COMMANDS)
    assert cli.main(["profile", "--help"]) == 0
    out = capsys.readouterr().out
    assert "fetch" in out and "check" in out
