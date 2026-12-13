# SPDX-License-Identifier: Apache-2.0
"""The chat CLI: run_session on one build/ttiom --fake-backend engine (fake.model=qwen4, fake.eos_after=8: 8 byte
pieces, then the EOS), with generate wrapped to record each request's parts; one subprocess run of
python -m ttiom.client.chat."""

import io
import os
import subprocess
import sys

import pytest

from ttiom.client import Engine, Token
from ttiom.client.chat import main, run_session
from ttiom.models import model_data

from .conftest import T

SETS = ["fake.model=qwen4", "fake.eos_after=8"]
ENCODER = model_data("qwen4-35b-a3b").encoder()
EOS = ENCODER.ends[0]


def user(content: str) -> dict:
    return {"role": "user", "content": content}


@pytest.fixture(scope="module")
def engine(engine_bin):
    with Engine(engine=engine_bin, fake=True, sets=SETS) as engine:
        engine.wait_ready(timeout=T)
        yield engine
        assert engine.close(timeout=T) == 0


@pytest.fixture
def sent(engine, monkeypatch):
    """(parts, Generation) of each generate request, and the cancel calls (their Generation ids)."""
    record = {"requests": [], "cancels": []}
    generate = engine.generate

    def recording(text=None, *, parts=None, **kwargs):
        generation = generate(text, parts=parts, timeout=T, **kwargs)
        cancel = generation.cancel

        def recording_cancel():
            record["cancels"].append(generation.id)
            cancel()

        generation.cancel = recording_cancel
        record["requests"].append((parts, generation))
        return generation

    monkeypatch.setattr(engine, "generate", recording)
    return record


def joined(generation) -> str:
    return "".join(t.text for t in generation.tokens)


def test_two_turns_keep_parsed_replies(engine, sent):  # AC 3 a-b
    out, err = io.StringIO(), io.StringIO()
    history = run_session(engine, ["Hi\n", "\n", "again\n"], out, err=err)
    (parts1, gen1), (parts2, gen2) = sent["requests"]
    assert gen1.final["finish_reason"] == gen2.final["finish_reason"] == "stop"
    reply1 = ENCODER.parse(gen1.tokens, thinking=False)
    reply2 = ENCODER.parse(gen2.tokens, thinking=False)
    assert history == [user("Hi"), reply1, user("again"), reply2]
    assert parts1 == ENCODER.prompt([user("Hi")], thinking=False)["parts"]
    assert parts2 == ENCODER.prompt([user("Hi"), reply1, user("again")], thinking=False)["parts"]
    # Every piece but the EOS, then a newline, per reply.
    assert gen1.tokens[-1].text.endswith(EOS)
    assert out.getvalue() == joined(gen1).removesuffix(EOS) + "\n" + joined(gen2).removesuffix(EOS) + "\n"
    assert err.getvalue() == ""


class OneReply:
    """An engine whose generate yields these pieces, then a final with finish_reason stop."""

    ready_event = {"model": "qwen4-35b-a3b"}

    def __init__(self, pieces):
        self.pieces = pieces
        self.tokens = []
        self.final = None

    def generate(self, text=None, **kwargs):
        return self

    def __iter__(self):
        for i, piece in enumerate(self.pieces):
            self.tokens.append(Token(i, piece, 0.0, special=piece.endswith(EOS)))
            yield self.tokens[-1]
        self.final = {"finish_reason": "stop"}


def test_eos_after_incomplete_bytes_is_not_printed():
    # ByteCodec flushes bytes left incomplete as U+FFFD into the EOS piece; the EOS itself is never printed.
    out = io.StringIO()
    history = run_session(OneReply(["a", "b", "\ufffd" + EOS]), ["Hi"], out, err=io.StringIO())
    assert out.getvalue() == "ab\ufffd\n"
    assert history[1]["content"] == "ab\ufffd"


def test_thinking_with_effort_renders_it(engine, sent):  # AC 4
    err = io.StringIO()
    history = run_session(engine, ["Hi"], io.StringIO(), thinking=True, effort="high", err=err)
    [(parts, _)] = sent["requests"]
    assert parts == ENCODER.prompt([user("Hi")], thinking=True, effort="high")["parts"]
    assert any(isinstance(p, str) and "Reasoning effort is set to high." in p for p in parts)
    assert parts[-1] == {"special": "<think>"}
    # The fake never ends its thinking with </think>, so the parser rejects the reply.
    assert history == [] and err.getvalue().startswith("[reply not kept: parse")


def test_reply_cut_by_max_tokens_is_not_kept(engine, sent):  # AC 5
    err = io.StringIO()
    history = run_session(engine, ["Hi", "again"], io.StringIO(), max_tokens=4, err=err)
    (_, gen1), (parts2, gen2) = sent["requests"]
    assert gen1.final["finish_reason"] == "length" and len(gen1.tokens) == 4
    assert parts2 == ENCODER.prompt([user("again")], thinking=False)["parts"]
    assert history == []
    assert err.getvalue() == "[reply not kept: length]\n" * 2


def test_system_message_is_first_and_stays(engine, sent):
    history = run_session(engine, ["Hi"], io.StringIO(), system="Be brief.", max_tokens=4, err=io.StringIO())
    system = {"role": "system", "content": "Be brief."}
    assert sent["requests"][0][0] == ENCODER.prompt([system, user("Hi")], thinking=False)["parts"]
    assert history == [system]


class InterruptOnce(io.StringIO):
    """Its first write raises KeyboardInterrupt, as a Ctrl-C while the reply streams would."""

    def __init__(self):
        super().__init__()
        self.interrupted = False

    def write(self, s):
        if not self.interrupted:
            self.interrupted = True
            raise KeyboardInterrupt
        return super().write(s)


def test_interrupt_cancels_and_the_session_goes_on(engine, sent):
    out, err = InterruptOnce(), io.StringIO()
    history = run_session(engine, ["Hi", "again"], out, err=err)
    (_, gen1), (parts2, gen2) = sent["requests"]
    assert sent["cancels"] == [gen1.id]
    assert gen1.final is not None  # drained: the fake may finish before the cancel lands
    assert parts2 == ENCODER.prompt([user("again")], thinking=False)["parts"]
    assert history == [user("again"), ENCODER.parse(gen2.tokens, thinking=False)]
    assert err.getvalue() == "[reply not kept: cancel]\n"
    # Nothing of the cancelled reply was printed but its newline.
    assert out.getvalue() == "\n" + joined(gen2).removesuffix(EOS) + "\n"


def test_request_error_is_reported_and_the_session_goes_on(engine, sent):
    err = io.StringIO()
    history = run_session(engine, ["Hi", "again"], io.StringIO(), temperature=-1, err=err)
    assert len(sent["requests"]) == 2
    assert history == []
    lines = err.getvalue().splitlines()
    assert len(lines) == 2 and "temperature" in lines[0]


@pytest.mark.parametrize(
    "argv",
    [
        ["--fake", "--set", "fake.model=qwen4", "--effort", "high"],
        ["--fake", "--set", "fake.model=qwen4", "--thinking", "--effort", "0"],
    ],
)
def test_bad_effort_is_a_usage_error(argv, capsys, engine_bin):  # AC 4: without --thinking before the engine starts;
    # a value the Model refuses once it is ready
    with pytest.raises(SystemExit) as exit_:
        main([*argv, "--engine", str(engine_bin)])
    assert exit_.value.code == 2
    assert "--effort" in capsys.readouterr().err


def test_cli_piped_session(engine, engine_bin):  # AC 3 c
    # --temperature 0, so that the output equals an in-process greedy session's (the default draws a seed).
    lines = ["Hi", "again"]
    expected = io.StringIO()
    run_session(engine, lines, expected, temperature=0, err=io.StringIO())
    argv = ["--fake", "--engine", str(engine_bin), "--temperature", "0", *[a for s in SETS for a in ("--set", s)]]
    run = subprocess.run(
        [sys.executable, "-m", "ttiom.client.chat", *argv],
        input="".join(line + "\n" for line in lines),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=T,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout == expected.getvalue()
    assert run.stdout.count("\n") == 2
