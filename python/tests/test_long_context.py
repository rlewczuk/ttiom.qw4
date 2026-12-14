# SPDX-License-Identifier: Apache-2.0
"""Long-context fill runs F1-F4 (model, opt-in) and their fake-backend glue test (host).

Run a single fill test on ttb1 (one at a time; ttiom-eval takes device + ram locks via device-run):
  TTIOM_DEVICE_WAIT=3600 uv run --project python pytest -m model 'python/tests/test_long_context.py::test_fill[131072]'
"""

import json
import os
from pathlib import Path

import pytest

from ttiom.eval import cli as eval_cli
from ttiom.quality import cli as quality_cli
from ttiom.quality import ids as quality_ids

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "build" / "ttiom"
DECODE_TOKENS = 257  # ttiom-eval speed asks 257 tokens (1st ends prefill, then 256 decode steps)

# (context_length, timeout_s) for F1-F4: 20, 30, 50, 90 min.
FILL_CASES = [
    pytest.param(131_072, 1200, id="131072"),
    pytest.param(262_144, 1800, id="262144"),
    pytest.param(524_288, 3000, id="524288"),
    pytest.param(1_048_576, 5400, id="1048576"),
]


def _jsonl(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _run_fill(
    tmp_path: Path,
    *,
    context_length: int,
    sources: list[Path],
    fake: bool,
    timeout_s: int,
    out_dir: Path | None = None,
    model_dir: Path | None = None,
) -> tuple[dict, dict, list[dict]]:
    if not ENGINE.is_file():
        pytest.skip("build/ttiom not built (cmake --build build)")
    fill_path = tmp_path / f"fill-{context_length}.ids.json"
    prompt_tokens = context_length - DECODE_TOKENS
    rc = quality_cli.main(
        ["fill-ids", "--tokens", str(prompt_tokens), "--out", str(fill_path), *(str(s) for s in sources)]
    )
    assert rc == 0
    fill_tokens = quality_ids.read_ids(fill_path)["fill"]
    assert len(fill_tokens) == prompt_tokens

    prompt_path = tmp_path / f"prompt-{context_length}.json"
    prompt_path.write_text(json.dumps({"ids": fill_tokens}, separators=(",", ":")) + "\n", encoding="utf-8")

    report_dir = out_dir if out_dir is not None else tmp_path / f"eval-{context_length}"
    argv = [
        "speed",
        "--engine",
        str(ENGINE),
        "--ids",
        str(prompt_path),
        "--out",
        str(report_dir),
        "--set",
        f"context_length={context_length}",
        "--timeout",
        str(timeout_s),
    ]
    if fake:
        argv.append("--fake")
    else:
        assert model_dir is not None
        argv += [
            "--model-dir",
            str(model_dir),
            "--set",
            "qwen4.kv_format=bfp8_b",
            "--cap-gib",
            "default",
        ]
    assert eval_cli.main(argv) == 0

    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    events = _jsonl(report_dir / "default" / "events.jsonl")
    stderr = _jsonl(report_dir / "default" / "engine.stderr.jsonl")

    ready = next((e for e in stderr if e.get("type") == "ready"), None)
    assert ready is not None
    assert ready["context_length"] == context_length
    assert not [e for e in stderr if e.get("type") == "error"]
    assert not [e for e in events if e.get("type") == "error"]

    finals = [e for e in events if e.get("type") == "final"]
    assert len(finals) == 1
    final = finals[0]
    assert final["finish_reason"] == "length"
    assert final["prompt_tokens"] == prompt_tokens
    assert final["completion_tokens"] == DECODE_TOKENS
    assert final["prompt_tokens"] + final["completion_tokens"] == context_length
    cache = final.get("cache") or {}
    assert isinstance(cache.get("entry"), str) and cache["entry"], f"expected Prompt Cache entry, got {cache!r}"
    assert cache.get("stored_tokens", 0) > 0, f"expected stored_tokens > 0, got {cache!r}"
    if not fake:
        mem = summary["configs"][0].get("memory")
        assert mem is not None and mem["cap_honoured"] is True
    return summary, final, stderr


def test_fill_glue_fake(tmp_path):
    """Host twin of F1-F4 on build/ttiom --fake-backend at context_length=4,096."""
    src = tmp_path / "src.ids.json"
    quality_ids.write_ids(
        src,
        {
            "version": "v1",
            "seg_tokens": 64,
            "tokenizer": "fake",
            "segments": [{"name": "s", "ids": list(range(10, 74))}],
        },
    )
    _run_fill(tmp_path, context_length=4096, sources=[src], fake=True, timeout_s=60)


@pytest.mark.model
@pytest.mark.needs("TTIOM_QWEN4_MODEL_DIR", "TTIOM_DATA_DIR")
@pytest.mark.parametrize(("context_length", "timeout_s"), FILL_CASES)
def test_fill(tmp_path, context_length, timeout_s):
    """Fill run F1-F4 at context_length C (MXFP4, BFP8_b KV, 1 Session).

    Prompt has C - 257 fill ids (long.ids.json then qwen4.ids.json) + 257 tokens (1st ends prefill, 256 decode steps)
    so prompt + completion = C, finish length.
    Measured on ttb1 (2026-12-14, commit 2d1b85c6, warm kernel cache):
      - F1 (131,072):   2m11s (131 s), 6.8 MiB written (report 79 KiB)
      - F2 (262,144):  11m29s (689 s incl. ~7.5m lock wait; 229 s engine), 8.2 MiB written (report 128 KiB)
      - F3 (524,288):  17m19s (1,039 s incl. ~9m lock wait; 497 s engine), 11.3 MiB written (report 176 KiB)
      - F4 (1,048,576): 22m45s (1,365 s; 1,237 s engine), 18.7 MiB written (report 265 KiB)
    """
    model_dir = Path(os.environ["TTIOM_QWEN4_MODEL_DIR"])
    data_dir = Path(os.environ["TTIOM_DATA_DIR"])
    sources = [
        data_dir / "teacher-qwen4" / "long" / "long.ids.json",
        ROOT / "data" / "teacher" / "qwen4.ids.json",
    ]
    out_dir = data_dir / "eval" / f"LONG-CONTEXT-F-{context_length}"
    _run_fill(
        tmp_path,
        context_length=context_length,
        sources=sources,
        fake=False,
        timeout_s=timeout_s,
        out_dir=out_dir,
        model_dir=model_dir,
    )
