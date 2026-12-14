# SPDX-License-Identifier: Apache-2.0
"""The Teacher's texts and their ids file (qwen4.ids.json): Strata's format (tools/quant_quality.py cmd_ids) plus
the sha256 of the tokenizer file that made it."""

import json
from collections.abc import Callable
from pathlib import Path

SEGMENTS = ("code", "docs", "english", "multilingual", "agent")
# the editable install keeps the package inside the checkout: python/src/ttiom/quality/ids.py
TEXTS_DIR = Path(__file__).resolve().parents[4] / "data" / "teacher"
SEG_TOKENS = 1000


def make_ids(
    encode: Callable[[str], list[int]], tokenizer_sha: str, set_dir: Path = TEXTS_DIR, seg_tokens: int = SEG_TOKENS
) -> dict:
    """The first seg_tokens ids of each text by `encode` (no BOS; the special texts in it matched); `tokenizer_sha`
    names the tokenizer file. A text with fewer ids raises ValueError."""
    segments = []
    for name in SEGMENTS:
        ids = encode((set_dir / f"{name}.txt").read_text(encoding="utf-8"))
        if len(ids) < seg_tokens:
            raise ValueError(f"{name}: only {len(ids)} tokens (< {seg_tokens})")
        segments.append({"name": name, "ids": ids[:seg_tokens]})
    return {"version": "v1", "seg_tokens": seg_tokens, "tokenizer": tokenizer_sha, "segments": segments}


def write_ids(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data) + "\n")


def read_ids(path: Path) -> dict[str, list[int]]:
    """An ids file -> {segment: ids}, in its order."""
    return {s["name"]: s["ids"] for s in json.loads(path.read_text())["segments"]}


def fill_ids(sources: list[dict], n: int, *, labels: list[str] | None = None) -> dict:
    """Concatenate the sources' segments in order, cycle until n ids, and cut at n into one 'fill' segment.
    Refuses n < 1, empty sources, empty combined ids, or mismatched source tokenizers."""
    if n < 1:
        raise ValueError(f"tokens must be >= 1, not {n}")
    if not sources:
        raise ValueError("at least one source ids file is required")
    names = labels if labels is not None else [f"source[{i}]" for i in range(len(sources))]
    tokenizer = sources[0].get("tokenizer")
    pool: list[int] = []
    for i, src in enumerate(sources):
        tok = src.get("tokenizer")
        if tok != tokenizer:
            raise ValueError(f"tokenizer mismatch: {names[0]} ({tokenizer!r}) vs {names[i]} ({tok!r})")
        for seg in src["segments"]:
            pool.extend(seg["ids"])
    if not pool:
        raise ValueError("sources contain an empty id sequence")
    reps, rem = divmod(n, len(pool))
    filled = pool * reps + pool[:rem]
    return {"version": "v1", "seg_tokens": n, "tokenizer": tokenizer, "segments": [{"name": "fill", "ids": filled}]}
