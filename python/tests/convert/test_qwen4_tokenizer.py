# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.qwen4_tokenizer: the tokenizer.ggml.* keys of Qwen4's tokenizer, on synthetic and real files."""

import os
from pathlib import Path

import gguf
import pytest

from ttiom import testing
from ttiom import tokenizer as module
from ttiom.convert import qwen4_tokenizer as builder

N = len(testing.BASE)
ADDED = {
    N: ("<|endoftext|>", True),
    N + 1: ("<|im_end|>", True),
    N + 2: ("<|fim_prefix|>", False),
}


def checkpoint(tmp_path, monkeypatch, **kwargs) -> Path:
    kwargs.setdefault("added", ADDED)
    pins, size = testing.write_checkpoint(tmp_path / "ckpt", **kwargs)
    monkeypatch.setattr(module, "PINS", pins)
    monkeypatch.setattr(module, "VOCAB_SIZE", size)
    return tmp_path / "ckpt"


def keys(kvs) -> dict:
    return {key: value for key, _, value, *_ in kvs}


def test_the_keys_of_a_synthetic_checkpoint(tmp_path, monkeypatch):
    kv = keys(builder.metadata(checkpoint(tmp_path, monkeypatch)))
    assert kv["tokenizer.ggml.model"] == "gpt2"
    assert kv["tokenizer.ggml.pre"] == "qwen4"
    assert kv["tokenizer.ggml.merges"] == []
    tokens = kv["tokenizer.ggml.tokens"]
    assert len(tokens) == N + testing.RESERVED
    assert tokens[255 - ord(" ")] == "Ġ"  # byte-level form
    assert tokens[N - 2] == "ab"
    assert tokens[N:] == ["<|endoftext|>", "<|im_end|>", "<|fim_prefix|>", f"<|reserved_token_{N + 3}|>"]
    assert kv["tokenizer.ggml.token_type"] == [1] * N + [3, 3, 4, 3]
    assert kv["tokenizer.ggml.bos_token_id"] == N
    assert kv["tokenizer.ggml.eos_token_id"] == N + 1


def test_the_cli_writes_a_header_only_gguf(tmp_path, monkeypatch):
    out = tmp_path / "tokenizer.gguf"
    assert builder.main([str(checkpoint(tmp_path, monkeypatch)), str(out)]) == 0
    reader = gguf.GGUFReader(out)
    assert len(reader.tensors) == 0
    assert reader.fields["tokenizer.ggml.pre"].contents() == "qwen4"
    merges_field = reader.fields["tokenizer.ggml.merges"]
    assert merges_field.types[0] == gguf.GGUFValueType.ARRAY
    assert gguf.GGUFValueType(int(merges_field.parts[3][0])) == gguf.GGUFValueType.STRING
    assert int(merges_field.parts[4][0]) == 0


def test_loads_merges_from_tokenizer_compat_over_root(tmp_path, monkeypatch):
    directory = checkpoint(tmp_path, monkeypatch)
    compat = directory / "tokenizer-compat"
    compat.mkdir()
    (compat / "merges.txt").write_text("a b\nc d\n", encoding="utf-8")
    (directory / "merges.txt").write_text("x y\n", encoding="utf-8")
    kv = keys(builder.metadata(directory))
    assert kv["tokenizer.ggml.merges"] == ["a b", "c d"]


def test_loads_merges_from_root_when_tokenizer_compat_absent(tmp_path, monkeypatch):
    directory = checkpoint(tmp_path, monkeypatch)
    (directory / "merges.txt").write_text("x y\nz w\n", encoding="utf-8")
    kv = keys(builder.metadata(directory))
    assert kv["tokenizer.ggml.merges"] == ["x y", "z w"]


def test_merges_skips_leading_header_and_blank_lines_but_keeps_hash_tokens(tmp_path, monkeypatch):
    directory = checkpoint(tmp_path, monkeypatch)
    (directory / "merges.txt").write_text("#version: 0.2\n\n  \na b\n# c\n  d   e  \n\n", encoding="utf-8")
    kv = keys(builder.metadata(directory))
    assert kv["tokenizer.ggml.merges"] == ["a b", "# c", "d e"]


@pytest.mark.parametrize("bad_line", ["onlyone", "a b c"], ids=["one_token", "three_tokens"])
def test_refuses_malformed_merge_lines(tmp_path, monkeypatch, bad_line):
    directory = checkpoint(tmp_path, monkeypatch)
    (directory / "merges.txt").write_text(f"a b\n{bad_line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        builder.metadata(directory)


def test_refuses_a_regex_other_than_ttioms(tmp_path, monkeypatch):
    other = module.PAT_STR.replace(r"|\p{N}", r"|\p{N}{1,3}")
    directory = checkpoint(tmp_path, monkeypatch, oracle=testing.oracle_source(other), regex=other)
    with pytest.raises(ValueError, match="pat_str differs"):
        builder.metadata(directory)


def test_refuses_another_vocabulary_size(tmp_path, monkeypatch):
    directory = checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "VOCAB_SIZE", 248_320)
    with pytest.raises(ValueError, match="248320"):
        builder.metadata(directory)


def test_refuses_a_missing_single_byte_rank(tmp_path, monkeypatch):
    base = [t for t in testing.BASE if t != b"\x07"]
    added = {N - 1: ("<|endoftext|>", True), N: ("<|im_end|>", True)}
    with pytest.raises(ValueError, match="byte 7"):
        builder.metadata(checkpoint(tmp_path, monkeypatch, base=base, added=added))


def test_refuses_a_repeated_token_text(tmp_path, monkeypatch):
    added = {**ADDED, N + 2: ("ab", True)}  # the text of base token "ab"
    with pytest.raises(ValueError, match="repeats"):
        builder.metadata(checkpoint(tmp_path, monkeypatch, added=added))


@pytest.mark.parametrize(
    ("third", "why"), [("<|im_end|>x", "contains"), ("|>a", "overlaps"), ("t|><x", "overlaps")], ids=str
)
def test_refuses_a_special_that_contains_or_overlaps_another(tmp_path, monkeypatch, third, why):
    added = {**ADDED, N + 2: (third, True)}
    with pytest.raises(ValueError, match=why):
        builder.metadata(checkpoint(tmp_path, monkeypatch, added=added))


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    # Writes the real 248,320-token + 247,587-merge tokenizer.gguf (~11 MiB > 8 MiB norm) to check GGUF output.
    root = Path(os.environ["TTIOM_QWEN4_CHECKPOINT_DIR"])
    out = tmp_path_factory.mktemp("qwen4") / "tokenizer.gguf"
    builder.write(root, out)
    return root, out


@pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR")
def test_the_real_checkpoint(real):
    root, out = real
    kv = keys(builder.metadata(root))
    tok = module.tokenizer(root)
    decoder = {c: b for b, c in builder.bytes_to_unicode().items()}
    tokens, types = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"]
    assert len(tokens) == 248_320
    for token_id, text in enumerate(tokens):
        raw = bytes(decoder[c] for c in text) if types[token_id] == 1 else text.encode()
        assert raw == tok.encoding.decode_single_token_bytes(token_id), token_id
    assert types.count(1) == 248_044
    assert [i for i, t in enumerate(types) if t == 4] == list(range(248_060, 248_066))
    assert kv["tokenizer.ggml.bos_token_id"] == 248_044
    assert kv["tokenizer.ggml.eos_token_id"] == 248_046
    merges = kv["tokenizer.ggml.merges"]
    assert len(merges) == 247_587
    assert all(len(m.split(" ")) == 2 for m in merges)
    reader = gguf.GGUFReader(out)
    merges_field = reader.fields["tokenizer.ggml.merges"]
    assert merges_field.types == [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING]
    assert int(merges_field.parts[4][0]) == 247_587
    assert out.stat().st_size <= 16 << 20
