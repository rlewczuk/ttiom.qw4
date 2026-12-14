# SPDX-License-Identifier: Apache-2.0
"""Simulated agentic coding sessions from Open-SWE-Traces (Qwen3.8-Flash-Next rollouts on SWE-rebench-V2 tasks),
rendered with Qwen's shipped chat encoder: one trajectory as a Sample (CALIB), and the long sample, trajectories of
one repository chained (the Qwen Teacher's long text, data/teacher/qwen4-long.json).

Ids always come from the encoder's segments, each tokenized with its own allow_special: tokenizing the joined text
in one pass gives other ids (a tool result ending in "\\n" merges with the encoder's "\\n")."""

import dataclasses
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from ttiom.client.encoder import PIN as ENCODER_PIN
from ttiom.client.encoder import encoder as qwen4_encoder
from ttiom.quality.ids import TEXTS_DIR
from ttiom.ref.calibration.adapters import FILTER, Sample
from ttiom.ref.calibration.sample import visit_order
from ttiom.tokenizer import PINS as TOKENIZER_PINS

ALLOWED_LICENSES = ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause")
FILTERS = {"resolved": 1, "licenses": list(ALLOWED_LICENSES)}
# Token categories by the encoder's segment tags.
CATEGORIES = ("system", "user", "tool_result", "reasoning", "content", "tool_call", "frame")
TAIL = 2048  # the positions the eval scores: the manifest records their composition
MANIFEST = TEXTS_DIR / "qwen4-long.json"  # the long sample's recipe and result
RETRIEVAL_MANIFEST = TEXTS_DIR / "qwen4-retrieval.json"  # the retrieval samples' recipe and results
RETRIEVAL_SEED = "ttiom-qwen4-retrieval-1"
RETRIEVAL_DEPTHS = (0.02, 0.10, 0.25)
RETRIEVAL_FACTS = (
    ("build_id", "build id"),
    ("metrics_port", "metrics port"),
    ("archive_bucket", "archive bucket"),
)
RETRIEVAL_QUESTION = (
    "From the session notes above, report the exact value for each key, one per line as `key: value`:\n"
    "- build_id (build id)\n"
    "- metrics_port (metrics port)\n"
    "- archive_bucket (archive bucket)"
)
_TOKEN_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_COLUMNS = ("repo", "license", "resolved", "trajectory_id")


def category(tag: str) -> str:
    if tag.startswith(("sys/", "tools/")):
        return "system"
    if tag.startswith("tc/"):
        return "tool_call"
    return {
        "user/content": "user",
        "tool/content": "tool_result",
        "asst/think": "reasoning",
        "asst/content": "content",
    }.get(tag, "frame")  # role frames: <|im_start|>role, <|im_end|>


def _tool(spec: dict) -> dict:
    """A tool in OpenAI form; Anthropic's {name, description, input_schema} (the claudecode files) converted."""
    if spec.get("type") == "function" and "function" in spec:
        return spec
    function = {"name": spec["name"], "description": spec.get("description", "")}
    function["parameters"] = spec.get("input_schema", spec.get("parameters", {"type": "object", "properties": {}}))
    return {"type": "function", "function": function}


def _passes(row: dict, filters: dict) -> bool:
    return row["resolved"] == filters["resolved"] and row["license"] in filters["licenses"]


def trajectory(row: dict, filters: dict) -> Sample | str:
    """One Open-SWE-Traces row -> a Sample of OpenAI-form messages ending at the last assistant message, or FILTER
    unless `resolved` and the repository's `license` pass `filters`. The tools ride on the system message, as the
    Toucan adapter's do; tool messages (no ids in the source) get the ids of the preceding assistant's calls in
    order."""
    if not _passes(row, filters):
        return FILTER
    tools = [_tool(json.loads(s)) for s in row.get("tools") or []]
    out: list[dict] = []
    pending: list[str] = []
    for m in row["messages"]:
        role = m["role"]
        if role == "assistant":
            calls = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]},
                }
                for c in m.get("tool_calls") or []
            ]
            message = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                message["reasoning_content"] = m["reasoning_content"]
            if calls:
                message["tool_calls"] = calls
            pending = [c["id"] for c in calls]
            out.append(message)
        elif role == "tool":
            message = {"role": "tool", "content": m.get("content") or ""}
            if pending:
                message["tool_call_id"] = pending.pop(0)
            out.append(message)
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    if tools:
        if out and out[0]["role"] == "system":
            out[0]["tools"] = tools
        else:
            out.insert(0, {"role": "system", "content": "", "tools": tools})
    last = max((i for i, m in enumerate(out) if m["role"] == "assistant"), default=-1)
    return Sample(messages=out[: last + 1]) if last >= 0 else FILTER


@dataclasses.dataclass(frozen=True)
class Rendered:
    ids: list[int]
    text: str
    tags: list[str]  # the segment tag of each id


def encoder_inputs(messages: list[dict]) -> tuple[list[dict], list[dict] | None]:
    """The encoder's (messages, tools): the system messages' `tools` taken off them, a system message left empty
    dropped."""
    tools: list[dict] = []
    plain: list[dict] = []
    for m in messages:
        if m["role"] == "system":
            tools += m.get("tools") or []
            m = {k: v for k, v in m.items() if k != "tools"}
            if not m.get("content"):
                continue
        plain.append(m)
    return plain, tools or None


def render_tagged(
    messages: list[dict], reasoning_effort: str, *, encoder=None, add_generation_prompt: bool = False
) -> Rendered:
    """`render` with the segment tag of every id."""
    enc = encoder or qwen4_encoder()
    plain, tools = encoder_inputs(messages)
    segments = enc.encode(
        plain,
        tools,
        add_generation_prompt=add_generation_prompt,
        reasoning_effort=reasoning_effort,
        preserve_thinking=True,
    )
    ids: list[int] = []
    tags: list[str] = []
    for s in segments:
        t = enc.tok.tokenize_segment(s.text, allow_special=s.allow_special)
        ids += t
        tags += [s.tag] * len(t)
    return Rendered(ids, "".join(s.text for s in segments), tags)


def render(messages: list[dict], reasoning_effort: str, *, encoder=None) -> tuple[list[int], str]:
    """Messages (a system message's `tools` go to the encoder's tools; a system message left empty is dropped) ->
    (ids, text) by the shipped encoder, thinking preserved, no generation prompt. `encoder`: default
    ttiom.client.encoder.encoder()."""
    r = render_tagged(messages, reasoning_effort, encoder=encoder)
    return r.ids, r.text


def shares(tags: list[str]) -> dict[str, float]:
    """The share of each category among the ids of `tags`, in CATEGORIES order."""
    counts = Counter(category(t) for t in tags)
    return {c: counts[c] / len(tags) for c in CATEGORIES}


def composition_ok(s: dict[str, float]) -> bool:
    """ "Tool calls, not prose": tool results the largest category and >= 40 %, tool results plus calls >= 50 %."""
    results = s["tool_result"]
    return results >= max(s.values()) and results >= 0.40 and results + s["tool_call"] >= 0.50


@dataclasses.dataclass(frozen=True)
class LongSample:
    repository: str
    trajectory_ids: list[str]  # those used, in order
    messages: list[dict]
    ids: list[int]
    text: str
    tags: list[str]


def _chain(samples: list[Sample]) -> tuple[list[dict], list[int]]:
    """The first trajectory whole, each later one from its first user message; and where each one starts."""
    messages, starts = [], []
    for n, sample in enumerate(samples):
        m = sample.messages
        first = 0 if n == 0 else next(i for i, x in enumerate(m) if x["role"] == "user")
        starts.append(len(messages))
        messages += m[first:]
    return messages, starts


def _cut(messages: list[dict], target: int, effort: str, enc) -> tuple[int, Rendered] | None:
    """The number of messages up to the first assistant message at which the render reaches `target` ids, and that
    render; None when the whole does not reach it."""
    ends = [i + 1 for i, m in enumerate(messages) if m["role"] == "assistant"]
    best = render_tagged(messages[: ends[-1]], effort, encoder=enc)
    if len(best.ids) < target:
        return None
    lo, hi = 0, len(ends) - 1  # best is the render up to ends[hi]
    while lo < hi:
        mid = (lo + hi) // 2
        r = render_tagged(messages[: ends[mid]], effort, encoder=enc)
        if len(r.ids) >= target:
            hi, best = mid, r
        else:
            lo = mid + 1
    return ends[lo], best


def long_sample(parquet: Path, seed: str, target: int, effort: str, filters: dict, *, encoder=None) -> LongSample:
    """The long sample of an Open-SWE-Traces parquet file: repositories in visit_order(seed, "repo", ...), their kept
    trajectories in visit_order(seed, repo, ...); the first repository whose chained session, cut after the first
    assistant message reaching `target` ids, passes composition_ok. ValueError when none does."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    enc = encoder or qwen4_encoder()
    table = pq.read_table(parquet, columns=[*_COLUMNS, "messages", "tools"])
    keys = table.select(list(_COLUMNS)).to_pylist()
    kept: dict[str, list[str]] = {}
    for k in keys:
        if _passes(k, filters):
            kept.setdefault(k["repo"], []).append(k["trajectory_id"])
    repos = sorted(kept)
    for r in visit_order(seed, "repo", repos):
        repo = repos[r]
        tids = kept[repo]
        order = [tids[i] for i in visit_order(seed, repo, tids)]
        rows = {x["trajectory_id"]: x for x in table.filter(pc.field("repo") == repo).to_pylist()}
        samples = [trajectory(rows[t], filters) for t in order]
        pairs = [(t, s) for t, s in zip(order, samples, strict=True) if s is not FILTER]
        messages, starts = _chain([s for _, s in pairs])
        cut = _cut(messages, target, effort, enc)
        if cut is None or not composition_ok(shares(cut[1].tags)):
            continue
        n, rendered = cut
        used = [t for (t, _), start in zip(pairs, starts, strict=True) if start < n]
        return LongSample(repo, used, messages[:n], rendered.ids, rendered.text, rendered.tags)
    raise ValueError(f"{parquet}: no repository reaches {target} tokens with tool results dominating")


def _share_table(tags: list[str]) -> dict:
    tag_counts = Counter(tags)
    return {
        "categories": {c: round(v, 6) for c, v in shares(tags).items()},
        "tags": {t: round(tag_counts[t] / len(tags), 6) for t in sorted(tag_counts)},
    }


def ids_bytes(ids: list[int]) -> bytes:
    """The ids as u32 little-endian, the form the manifest's ids sha256 is of."""
    return np.asarray(ids, dtype="<u4").tobytes()


def manifest_result(sample: LongSample) -> dict:
    """The manifest's `result`: what the build made, with the sha256 of long.txt (UTF-8) and of the ids."""
    return {
        "repository": sample.repository,
        "trajectory_ids": sample.trajectory_ids,
        "messages": len(sample.messages),
        "tokens": len(sample.ids),
        "shares": {"whole": _share_table(sample.tags), f"last_{TAIL}": _share_table(sample.tags[-TAIL:])},
        "sha256": {
            "long.txt": hashlib.sha256(sample.text.encode()).hexdigest(),
            "ids_u32le": hashlib.sha256(ids_bytes(sample.ids)).hexdigest(),
        },
        "pins": {
            "tiktoken.model": TOKENIZER_PINS["tiktoken.model"],
            "tokenizer_config.json": TOKENIZER_PINS["tokenizer_config.json"],
            "encoding_qwen4.py": ENCODER_PIN,
            "tokenization_qwen4.py": TOKENIZER_PINS["tokenization_qwen4.py"],
        },
    }


@dataclasses.dataclass(frozen=True)
class RetrievalFact:
    key: str
    value: str
    token_position: int
    depth: float


@dataclasses.dataclass(frozen=True)
class RetrievalSample:
    context_length: int
    repositories: list[str]
    trajectory_ids: list[str]
    messages: list[dict]
    ids: list[int]
    text: str
    facts: tuple[RetrievalFact, ...]
    question: str


def _fact_value(seed: str, key: str, attempt: int) -> str:
    digest = hashlib.sha256(f"{seed}/fact/{key}/{attempt}".encode()).digest()
    if key == "build_id":
        chars = "".join(_TOKEN_ALPHABET[b % len(_TOKEN_ALPHABET)] for b in digest[:10])
        return f"{chars[:3]}-{chars[3:6]}-{chars[6:10]}"
    if key == "metrics_port":
        return str(20000 + int.from_bytes(digest[:4], "big") % 40000)
    if key == "archive_bucket":
        return f"ops-archive-{digest[:4].hex()}"
    raise ValueError(f"unknown fact key: {key!r}")


def _tool_end_offsets(messages: list[dict], effort: str, enc) -> tuple[list[tuple[int, int]], str]:
    """(msg_index, end_token_offset) for each role=='tool' message, plus the base rendered text."""
    plain, tools = encoder_inputs(messages)
    segments = enc.encode(plain, tools, reasoning_effort=effort, preserve_thinking=True)
    tool_indices = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    offsets: list[tuple[int, int]] = []
    pos = 0
    tool_k = 0
    for s in segments:
        t = enc.tok.tokenize_segment(s.text, allow_special=s.allow_special)
        pos += len(t)
        if s.tag == "tool/role" and "<|im_end|>" in s.text:
            offsets.append((tool_indices[tool_k], pos))
            tool_k += 1
    return offsets, "".join(s.text for s in segments)


def _locate_facts(
    messages: list[dict],
    effort: str,
    enc,
    planted: dict[int, tuple[str, str, str]],
) -> tuple[Rendered, dict[str, int]]:
    """Render `messages` with generation prompt and locate the exact start token of each planted fact."""
    plain, tools = encoder_inputs(messages)
    segments = enc.encode(
        plain,
        tools,
        add_generation_prompt=True,
        reasoning_effort=effort,
        preserve_thinking=True,
    )
    tool_indices = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    ids: list[int] = []
    tags: list[str] = []
    positions: dict[str, int] = {}
    tool_k = -1
    for s in segments:
        if s.tag == "tool/role" and "<|im_start|>" in s.text:
            tool_k += 1
        seg_start = len(ids)
        t = enc.tok.tokenize_segment(s.text, allow_special=s.allow_special)
        if s.tag == "tool/content" and tool_k >= 0 and tool_indices[tool_k] in planted:
            key, label, value = planted[tool_indices[tool_k]]
            needle = f"# session note: the {label} is {value}"
            if needle in s.text:
                j = len(t)
                while j > 0 and needle not in enc.tok.decode(t[j:]):
                    j -= 1
                positions[key] = seg_start + j
        ids += t
        tags += [s.tag] * len(t)
    return Rendered(ids, "".join(s.text for s in segments), tags), positions


def _cut_retrieval(messages: list[dict], question_msg: dict, target: int, effort: str, enc) -> tuple[int, Rendered]:
    """First assistant message end at which messages[:end] + [question_msg] + gen_prompt reaches `target` ids."""
    ends = [i + 1 for i, m in enumerate(messages) if m["role"] == "assistant"]
    best = render_tagged([*messages[: ends[-1]], question_msg], effort, encoder=enc, add_generation_prompt=True)
    if len(best.ids) < target:
        raise ValueError(f"session reaches only {len(best.ids)} tokens, below fill target {target}")
    lo, hi = 0, len(ends) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        r = render_tagged([*messages[: ends[mid]], question_msg], effort, encoder=enc, add_generation_prompt=True)
        if len(r.ids) >= target:
            hi, best = mid, r
        else:
            lo = mid + 1
    return ends[lo], best


def retrieval_sample(
    parquet: Path,
    seed: str,
    context_length: int,
    effort: str,
    filters: dict,
    *,
    encoder=None,
    reserve: int = 8192,
) -> RetrievalSample:
    """Build a planted-fact retrieval prompt filling [ceil(0.95 * L), L - reserve] from Open-SWE-Traces."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    target = math.ceil(0.95 * context_length)
    max_tokens = context_length - reserve
    if target > max_tokens:
        raise ValueError(f"context_length {context_length} with reserve {reserve}: target {target} > max {max_tokens}")

    enc = encoder or qwen4_encoder()
    table = pq.read_table(parquet, columns=[*_COLUMNS, "messages", "tools"])
    keys = table.select(list(_COLUMNS)).to_pylist()
    kept: dict[str, list[str]] = {}
    for k in keys:
        if _passes(k, filters):
            kept.setdefault(k["repo"], []).append(k["trajectory_id"])
    repos = sorted(kept)
    question_msg = {"role": "user", "content": RETRIEVAL_QUESTION}

    all_messages: list[dict] = []
    entries: list[tuple[str, str, int]] = []  # (repo, trajectory_id, start_msg_index)
    last_len = 0
    for r in visit_order(seed, "repo", repos):
        repo = repos[r]
        tids = kept[repo]
        order = [tids[i] for i in visit_order(seed, repo, tids)]
        rows = {x["trajectory_id"]: x for x in table.filter(pc.field("repo") == repo).to_pylist()}
        added = False
        for tid in order:
            s = trajectory(rows[tid], filters)
            if s is FILTER:
                continue
            m = s.messages
            first = 0 if not all_messages else next((i for i, x in enumerate(m) if x["role"] == "user"), None)
            if first is None:
                continue
            entries.append((repo, tid, len(all_messages)))
            all_messages.extend(m[first:])
            added = True
        if not added:
            continue
        rendered_check = render_tagged([*all_messages, question_msg], effort, encoder=enc, add_generation_prompt=True)
        last_len = len(rendered_check.ids)
        if last_len >= target:
            break

    if last_len < target:
        raise ValueError(f"{parquet}: chained repositories reach only {last_len} tokens, below {target}")

    tool_offsets, base_text = _tool_end_offsets(all_messages, effort, enc)
    planted_messages = [dict(m) for m in all_messages]
    planted_meta: dict[int, tuple[str, str, str]] = {}
    chosen_specs: list[tuple[str, str, str, int]] = []  # (key, label, value, msg_idx)
    prev_msg_idx = -1
    used_values: set[str] = set()
    for (key, label), depth in zip(RETRIEVAL_FACTS, RETRIEVAL_DEPTHS, strict=True):
        min_tok = depth * target
        chosen = next(((idx, end) for idx, end in tool_offsets if end >= min_tok and idx > prev_msg_idx), None)
        if chosen is None:
            raise ValueError(f"no distinct tool message at or after {depth:.0%} of {target} tokens for {key}")
        msg_idx, _ = chosen
        attempt = 0
        while True:
            value = _fact_value(seed, key, attempt)
            if value not in base_text and value not in RETRIEVAL_QUESTION and value not in used_values:
                break
            attempt += 1
        used_values.add(value)
        planted_messages[msg_idx]["content"] = (
            f"{planted_messages[msg_idx]['content']}\n# session note: the {label} is {value}"
        )
        planted_meta[msg_idx] = (key, label, value)
        chosen_specs.append((key, label, value, msg_idx))
        prev_msg_idx = msg_idx

    n, _ = _cut_retrieval(planted_messages, question_msg, target, effort, enc)
    final_messages = [*planted_messages[:n], question_msg]
    rendered, positions = _locate_facts(final_messages, effort, enc, planted_meta)

    if len(rendered.ids) > max_tokens:
        cut_entry = next((e for e in reversed(entries) if e[2] < n), ("?", "?", 0))
        raise ValueError(
            f"message {n - 1} (trajectory {cut_entry[1]} in {cut_entry[0]}) pushes prompt to "
            f"{len(rendered.ids)} tokens, exceeding limit {max_tokens} (L={context_length}, reserve={reserve})"
        )

    facts: list[RetrievalFact] = []
    for key, _label, value, msg_idx in chosen_specs:
        if msg_idx >= n or key not in positions:
            raise ValueError(f"planted fact {key} at message {msg_idx} fell outside cut {n}")
        if rendered.text.count(value) != 1:
            raise ValueError(f"fact {key}={value!r} occurs {rendered.text.count(value)} times in prompt, expected 1")
        pos = positions[key]
        facts.append(RetrievalFact(key=key, value=value, token_position=pos, depth=pos / len(rendered.ids)))

    used_repos: list[str] = []
    used_tids: list[str] = []
    for repo, tid, start in entries:
        if start < n:
            if repo not in used_repos:
                used_repos.append(repo)
            used_tids.append(tid)

    return RetrievalSample(
        context_length=context_length,
        repositories=used_repos,
        trajectory_ids=used_tids,
        messages=final_messages,
        ids=rendered.ids,
        text=rendered.text,
        facts=tuple(facts),
        question=RETRIEVAL_QUESTION,
    )


def retrieval_manifest_result(sample: RetrievalSample) -> dict:
    """The retrieval sample's manifest entry and sample.json payload."""
    return {
        "context_length": sample.context_length,
        "prompt_tokens": len(sample.ids),
        "fill_share": round(len(sample.ids) / sample.context_length, 6),
        "facts": [
            {
                "key": f.key,
                "value": f.value,
                "token_position": f.token_position,
                "depth": round(f.depth, 6),
            }
            for f in sample.facts
        ],
        "question": sample.question,
        "repositories": sample.repositories,
        "trajectory_ids": sample.trajectory_ids,
        "messages": len(sample.messages),
        "sha256": {
            "ids_u32le": hashlib.sha256(ids_bytes(sample.ids)).hexdigest(),
        },
        "pins": {
            "tiktoken.model": TOKENIZER_PINS["tiktoken.model"],
            "tokenizer_config.json": TOKENIZER_PINS["tokenizer_config.json"],
            "encoding_qwen4.py": ENCODER_PIN,
            "tokenization_qwen4.py": TOKENIZER_PINS["tokenization_qwen4.py"],
        },
    }
