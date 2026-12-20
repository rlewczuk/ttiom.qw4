# SPDX-License-Identifier: Apache-2.0
"""Long-context client and fake-backend tests (007-QWEN4-35B/QWEN-RUNS/LONG-CONTEXT)."""

import os
import time

import pytest

from ttiom.client import Engine, RequestError

from .conftest import T

MAX_CONTEXT = 1_048_576
MAX_LINE_BYTES = 8_388_608


def test_compact_json_fits_max_line_bytes():
    """1,048,575 six-digit ids serialized by Engine fit inside input.max_line_bytes (8 MiB)."""
    message = {"type": "generate", "id": "r1", "tokens": [100_000] * (MAX_CONTEXT - 1)}
    line = Engine._encode(message).encode("utf-8")
    assert len(line) <= MAX_LINE_BYTES


def test_line_too_long_fails_request_without_hanging(engine_bin):
    """An id-less line_too_long error fails the pending request promptly instead of hanging."""
    with Engine(engine=engine_bin, fake=True, sets=[("input.max_line_bytes", 4096)]) as engine:
        engine.wait_ready(timeout=T)
        start = time.monotonic()
        with pytest.raises(RequestError) as caught:
            engine.complete(tokens=[100] * 2000, max_tokens=2, timeout=T)
        assert time.monotonic() - start < T
        assert caught.value.final["error"]["code"] == "line_too_long"
        # The engine stays usable for subsequent requests.
        done = engine.complete(tokens=[1, 2, 3], max_tokens=2, timeout=T)
        assert done.final["finish_reason"] == "length"
        assert len(done.tokens) == 2


def test_fake_engine_serves_1m_context(engine_bin):
    """Fake engine at context_length=1,048,576 serves 1,048,568+8 and 1,048,575+1, and refuses 1,048,576."""
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    # Disable Prompt Cache (avoids ~230 MiB of wasted 1M-token fake KV hashing/allocation) and move the Step Thread off
    # CPU 0 (and off low CPUs used by concurrent device engines' Step Thread, reader, and Cold Expert pool).
    sets = [
        ("context_length", MAX_CONTEXT),
        ("fake.eos_after", -1),
        ("prompt_cache.host.mib", 0),
    ]
    if len(cpus) > 1:
        sets.append(("threads.step_cpu", cpus[-1]))
    with Engine(engine=engine_bin, fake=True, sets=sets) as engine:
        ready = engine.wait_ready(timeout=T)
        assert ready["context_length"] == MAX_CONTEXT
        assert "prompt_cache" not in ready
        if len(cpus) > 1:
            assert engine.config["config"]["threads.step_cpu"] != cpus[0]

        # 1,048,568 prompt ids + 8 decode steps = 1,048,576, finish_reason length.
        prompt = [100] * (MAX_CONTEXT - 8)
        done = engine.complete(tokens=prompt, max_tokens=8, timeout=20)
        assert "cache" not in done.final
        assert done.final["finish_reason"] == "length"
        assert done.final["prompt_tokens"] == MAX_CONTEXT - 8
        assert done.final["completion_tokens"] == 8
        assert done.final["prompt_tokens"] + done.final["completion_tokens"] == MAX_CONTEXT

        # Boundary: C - 1 ids served (clamped to 1 decode step), C ids refused with context_length_exceeded.
        prompt.extend([100] * 7)
        assert len(prompt) == MAX_CONTEXT - 1
        edge = engine.complete(tokens=prompt, max_tokens=8, timeout=20)
        assert "cache" not in edge.final
        assert edge.final["finish_reason"] == "length"
        assert edge.final["prompt_tokens"] == MAX_CONTEXT - 1
        assert edge.final["completion_tokens"] == 1

        prompt.append(100)
        assert len(prompt) == MAX_CONTEXT
        with pytest.raises(RequestError) as caught:
            engine.complete(tokens=prompt, max_tokens=8, timeout=20)
        assert caught.value.final["error"]["code"] == "context_length_exceeded"
