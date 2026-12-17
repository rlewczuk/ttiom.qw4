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

NEEDLE_LENGTHS: tuple[int, ...] = (262144, 393216, 524288)
NEEDLE_SEEDS: tuple[int, ...] = (1, 2, 3)
NEEDLE_SEED_PREFIX = "ttiom-qwen4-longgate-needles"
NEEDLE_STYLES: tuple[str, ...] = ("session_note", "code_constant", "json_value", "log_line")
NEEDLE_FACTS: tuple[tuple[str, str, str], ...] = (
    ("build_tag", "build tag", "session_note"),
    ("release_code", "release code", "code_constant"),
    ("cluster_zone", "cluster zone", "json_value"),
    ("shard_token", "shard token", "log_line"),
    ("deploy_ticket", "deploy ticket", "session_note"),
    ("vault_alias", "vault alias", "code_constant"),
    ("route_marker", "route marker", "json_value"),
    ("audit_stamp", "audit stamp", "log_line"),
)
NEEDLE_FACT_DEPTHS: tuple[float, ...] = tuple((k + 0.5) / len(NEEDLE_FACTS) for k in range(len(NEEDLE_FACTS)))
NEEDLE_CHAINS: tuple[tuple[str, str, float, float], ...] = (
    ("chain_0", "chain_0_ref", 0.62, 0.22),
    ("chain_1", "chain_1_ref", 0.78, 0.38),
)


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


LONG500_TARGET = 512_000
LONG500_CONTEXT_LENGTH = 524_288
LONG500_DECODE_TOKENS = 512
LONG500_DRIFT_TARGETS: dict[str, int] = {
    "128k": 131_072,
    "256k": 262_144,
    "384k": 393_216,
    "500k": 512_000,
}


@dataclasses.dataclass(frozen=True)
class LongSample:
    repository: str
    trajectory_ids: list[str]  # those used, in order
    messages: list[dict]
    ids: list[int]
    text: str
    tags: list[str]


@dataclasses.dataclass(frozen=True)
class Long500Sample:
    repositories: list[str]
    trajectory_ids: list[str]
    messages: list[dict]
    ids: list[int]
    text: str
    tags: list[str]
    base_tokens: int
    preserves_long_prefix: bool
    boundaries: dict[str, int]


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


def _assistant_boundaries(token_ids: list[int], gen_prompt: list[int]) -> list[int]:
    n = len(gen_prompt)
    return [
        i + n
        for i in range(len(token_ids) - n + 1)
        if token_ids[i] == gen_prompt[0] and token_ids[i : i + n] == gen_prompt
    ]


def long500_sample(
    parquet: Path,
    seed: str,
    base_target: int,
    effort: str,
    filters: dict,
    *,
    target: int | None = None,
    max_tokens: int | None = None,
    drift_targets: dict[str, int] | None = None,
    encoder=None,
) -> Long500Sample:
    """Build the >=512K Long Gate transcript starting from `long_sample`'s exact messages.

    Appends remaining kept trajectories from the winning repository (skipping already-used trajectory IDs,
    starting each from its first `user` message), then subsequent repositories in `visit_order(seed, "repo", ...)`,
    cutting at the first assistant message reaching `target` ids (<= `max_tokens`).
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    enc = encoder or qwen4_encoder()
    resolved_target = LONG500_TARGET if target is None else target
    resolved_max = (LONG500_CONTEXT_LENGTH - LONG500_DECODE_TOKENS) if max_tokens is None else max_tokens
    targets_map = LONG500_DRIFT_TARGETS if drift_targets is None else drift_targets

    base = long_sample(parquet, seed, base_target, effort, filters, encoder=enc)

    table = pq.read_table(parquet, columns=[*_COLUMNS, "messages", "tools"])
    keys = table.select(list(_COLUMNS)).to_pylist()
    kept: dict[str, list[str]] = {}
    for k in keys:
        if _passes(k, filters):
            kept.setdefault(k["repo"], []).append(k["trajectory_id"])
    repos = sorted(kept)

    all_messages: list[dict] = list(base.messages)
    used_base_tids = set(base.trajectory_ids)
    # Track (repo, tid, start_msg_idx) for newly appended trajectories.
    appended: list[tuple[str, str, int]] = []
    last_len = len(base.ids)

    def _append_repo(repo: str, skip_tids: set[str]) -> bool:
        tids = kept[repo]
        order = [tids[i] for i in visit_order(seed, repo, tids)]
        rows = {x["trajectory_id"]: x for x in table.filter(pc.field("repo") == repo).to_pylist()}
        added = False
        for tid in order:
            if tid in skip_tids:
                continue
            s = trajectory(rows[tid], filters)
            if s is FILTER:
                continue
            m = s.messages
            first = next((i for i, x in enumerate(m) if x["role"] == "user"), None)
            if first is None:
                continue
            appended.append((repo, tid, len(all_messages)))
            all_messages.extend(m[first:])
            added = True
        return added

    if last_len < resolved_target:
        if _append_repo(base.repository, used_base_tids):
            last_len = len(render_tagged(all_messages, effort, encoder=enc).ids)
        if last_len < resolved_target:
            for r in visit_order(seed, "repo", repos):
                repo = repos[r]
                if repo == base.repository:
                    continue
                if not _append_repo(repo, set()):
                    continue
                last_len = len(render_tagged(all_messages, effort, encoder=enc).ids)
                if last_len >= resolved_target:
                    break

    cut = _cut(all_messages, resolved_target, effort, enc)
    if cut is None:
        raise ValueError(f"{parquet}: chained repositories reach only {last_len} tokens, below {resolved_target}")
    n, rendered = cut

    if len(rendered.ids) > resolved_max:
        cut_repo, cut_tid = base.repository, base.trajectory_ids[-1]
        for repo, tid, start in reversed(appended):
            if start < n:
                cut_repo, cut_tid = repo, tid
                break
        raise ValueError(
            f"message {n - 1} (trajectory {cut_tid} in {cut_repo}) pushes long500 to "
            f"{len(rendered.ids)} tokens, exceeding limit {resolved_max}"
        )

    preserves_long_prefix = rendered.ids[: len(base.ids)] == base.ids
    gen_prompt = enc.tok.tokenize_segment("<|im_start|>assistant\n<think>", allow_special=True)
    bounds = _assistant_boundaries(rendered.ids, gen_prompt)
    snapped: dict[str, int] = {}
    for label, limit in targets_map.items():
        below = [b for b in bounds if b <= limit]
        if not below or below[-1] < 2:
            raise ValueError(f"no assistant turn boundary at or below {label} ({limit})")
        snapped[label] = below[-1]
    if len(set(snapped.values())) != len(snapped):
        raise ValueError(f"long500 drift boundaries are not {len(snapped)} distinct: {snapped}")

    used_repos: list[str] = [base.repository]
    used_tids: list[str] = list(base.trajectory_ids)
    for repo, tid, start in appended:
        if start < n:
            if repo not in used_repos:
                used_repos.append(repo)
            used_tids.append(tid)

    return Long500Sample(
        repositories=used_repos,
        trajectory_ids=used_tids,
        messages=all_messages[:n],
        ids=rendered.ids,
        text=rendered.text,
        tags=rendered.tags,
        base_tokens=len(base.ids),
        preserves_long_prefix=preserves_long_prefix,
        boundaries=snapped,
    )


def long500_manifest_entry(
    sample: Long500Sample,
    ids_sha256: str,
    *,
    base_recipe: dict,
    rel_path: str = "longgate/long500.ids.json",
) -> dict[str, dict]:
    """Build the `long500_ids` manifest entry for `data/longgate/qwen4.json`."""
    return {
        "long500_ids": {
            "host": "ttb1",
            "path": rel_path,
            "recipe": {
                "base_tokens": sample.base_tokens,
                "boundaries": dict(sample.boundaries),
                "dataset": base_recipe["dataset"],
                "effort": base_recipe["effort"],
                "filters": base_recipe["filters"],
                "path": base_recipe["path"],
                "pins": {
                    "encoding_qwen4.py": ENCODER_PIN,
                    "tiktoken.model": TOKENIZER_PINS["tiktoken.model"],
                    "tokenization_qwen4.py": TOKENIZER_PINS["tokenization_qwen4.py"],
                    "tokenizer_config.json": TOKENIZER_PINS["tokenizer_config.json"],
                },
                "preserves_long_prefix": sample.preserves_long_prefix,
                "repositories": sample.repositories,
                "revision": base_recipe["revision"],
                "seed": base_recipe["seed"],
                "sha256": base_recipe["sha256"],
                "target": LONG500_TARGET,
                "tokens": len(sample.ids),
                "trajectory_ids": sample.trajectory_ids,
            },
            "root": "data_dir",
            "sha256": ids_sha256,
        }
    }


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


def _locate_lines(
    messages: list[dict],
    effort: str,
    enc,
    planted: dict[int, tuple[str, str]],
) -> tuple[Rendered, dict[str, int]]:
    """Render `messages` with generation prompt and locate the exact start token of each planted line."""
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
            item_id, needle = planted[tool_indices[tool_k]]
            if needle in s.text:
                j = len(t)
                while j > 0 and needle not in enc.tok.decode(t[j:]):
                    j -= 1
                positions[item_id] = seg_start + j
        ids += t
        tags += [s.tag] * len(t)
    return Rendered(ids, "".join(s.text for s in segments), tags), positions


def _locate_facts(
    messages: list[dict],
    effort: str,
    enc,
    planted: dict[int, tuple[str, str, str]],
) -> tuple[Rendered, dict[str, int]]:
    """Render `messages` with generation prompt and locate the exact start token of each planted fact."""
    return _locate_lines(
        messages,
        effort,
        enc,
        {idx: (key, f"# session note: the {label} is {value}") for idx, (key, label, value) in planted.items()},
    )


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


def _chain_retrieval_messages(
    parquet: Path,
    seed: str,
    target: int,
    question_msg: dict,
    effort: str,
    filters: dict,
    enc,
) -> tuple[list[dict], list[tuple[str, str, int]], str]:
    """Chain filtered Open-SWE-Traces trajectories deterministically until `target` tokens are reached."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=[*_COLUMNS, "messages", "tools"])
    keys = table.select(list(_COLUMNS)).to_pylist()
    kept: dict[str, list[str]] = {}
    for k in keys:
        if _passes(k, filters):
            kept.setdefault(k["repo"], []).append(k["trajectory_id"])
    repos = sorted(kept)

    all_messages: list[dict] = []
    entries: list[tuple[str, str, int]] = []  # (repo, trajectory_id, start_msg_index)
    last_len = 0
    base_text = ""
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
        base_text = rendered_check.text
        if last_len >= target:
            break

    if last_len < target:
        raise ValueError(f"{parquet}: chained repositories reach only {last_len} tokens, below {target}")
    return all_messages, entries, base_text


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
    target = math.ceil(0.95 * context_length)
    max_tokens = context_length - reserve
    if target > max_tokens:
        raise ValueError(f"context_length {context_length} with reserve {reserve}: target {target} > max {max_tokens}")

    enc = encoder or qwen4_encoder()
    question_msg = {"role": "user", "content": RETRIEVAL_QUESTION}
    all_messages, entries, _ = _chain_retrieval_messages(parquet, seed, target, question_msg, effort, filters, enc)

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


@dataclasses.dataclass(frozen=True)
class NeedleFact:
    key: str
    style: str
    value: str
    token_position: int
    depth: float


@dataclasses.dataclass(frozen=True)
class NeedleChain:
    key: str
    hop1_key: str
    hop1_depth: float
    hop2_key: str
    hop2_depth: float
    value: str
    hop1_position: int
    hop2_position: int


@dataclasses.dataclass(frozen=True)
class LongGateNeedleSample:
    context_length: int
    seed: int
    seed_str: str
    repositories: list[str]
    trajectory_ids: list[str]
    messages: list[dict]
    ids: list[int]
    text: str
    facts: tuple[NeedleFact, ...]
    chains: tuple[NeedleChain, ...]
    question: str


def _needle_value(seed_str: str, key: str, attempt: int) -> str:
    digest = hashlib.sha256(f"{seed_str}/needle/{key}/{attempt}".encode()).digest()
    chars = "".join(_TOKEN_ALPHABET[b % len(_TOKEN_ALPHABET)] for b in digest[:12])
    return f"{chars[:4]}-{chars[4:8]}-{chars[8:12]}"


def _chain_hop2_key(seed_str: str, chain_key: str, attempt: int) -> str:
    digest = hashlib.sha256(f"{seed_str}/hop2key/{chain_key}/{attempt}".encode()).digest()
    return f"hop_ref_{digest[:4].hex()}"


def _format_needle(key: str, label: str, style: str, value: str) -> str:
    if style == "session_note":
        return f"# session note: the {label} is {value}"
    if style == "code_constant":
        return f'{key.upper()} = "{value}"'
    if style == "json_value":
        return json.dumps({key: value})
    if style == "log_line":
        return f"INFO config {key}={value}"
    raise ValueError(f"unknown needle style: {style!r}")


def _needle_question() -> str:
    lines = [
        "Each key below was explicitly recorded earlier in the tool outputs of this session "
        '(as a `# session note:`, a `KEY = "..."` constant, a JSON object, or an `INFO config` log line). '
        "Recall and report the exact value for each key and two-hop chain, one per line as `key: value`. "
        "Keep your reasoning brief; if a value cannot be recalled immediately, write `key: NOT_FOUND` and move on:"
    ]
    for key, label, _style in NEEDLE_FACTS:
        lines.append(f"- {key} ({label})")
    for chain_key, hop1_key, _d1, _d2 in NEEDLE_CHAINS:
        lines.append(f"- {chain_key} (follow {hop1_key} to its referenced key and report that key's value)")
    return "\n".join(lines)


def _pick_tool_message(
    tool_offsets: list[tuple[int, int]],
    target_tok: float,
    used: set[int],
    *,
    lo_tok: float | None = None,
    hi_tok: float | None = None,
    strict_bounds: bool = False,
) -> int:
    """Pick the unused tool message index closest to `target_tok`, preferring [lo_tok, hi_tok]."""
    candidates = [
        (idx, end)
        for idx, end in tool_offsets
        if idx not in used and (lo_tok is None or end >= lo_tok) and (hi_tok is None or end <= hi_tok)
    ]
    if not candidates and not strict_bounds:
        candidates = [(idx, end) for idx, end in tool_offsets if idx not in used]
    if not candidates:
        raise ValueError(f"no unused tool message available near token {target_tok:.0f} (bounds [{lo_tok}, {hi_tok}])")
    idx, _ = min(candidates, key=lambda pair: (abs(pair[1] - target_tok), pair[0]))
    used.add(idx)
    return idx


def longgate_needle_sample(
    parquet: Path,
    seed: int,
    context_length: int,
    effort: str,
    filters: dict,
    *,
    encoder=None,
    reserve: int = 8192,
) -> LongGateNeedleSample:
    """Build a Long Gate check (c) multi-needle + two-hop prompt filling [ceil(0.95 * L), L - reserve]."""
    seed_str = f"{NEEDLE_SEED_PREFIX}-{seed}"
    target = math.ceil(0.95 * context_length)
    max_tokens = context_length - reserve
    if target > max_tokens:
        raise ValueError(f"context_length {context_length} with reserve {reserve}: target {target} > max {max_tokens}")

    enc = encoder or qwen4_encoder()
    question = _needle_question()
    question_msg = {"role": "user", "content": question}
    all_messages, entries, base_text = _chain_retrieval_messages(
        parquet, seed_str, target, question_msg, effort, filters, enc
    )

    used_strings: set[str] = set()

    def _unique_value(key: str) -> str:
        attempt = 0
        while True:
            val = _needle_value(seed_str, key, attempt)
            if val not in base_text and val not in question and val not in used_strings:
                used_strings.add(val)
                return val
            attempt += 1

    def _unique_hop2_key(chain_key: str) -> str:
        attempt = 0
        while True:
            h2 = _chain_hop2_key(seed_str, chain_key, attempt)
            if h2 not in base_text and h2 not in question and h2 not in used_strings:
                used_strings.add(h2)
                return h2
            attempt += 1

    fact_specs: list[tuple[str, str, str, str]] = []  # (key, style, value, line)
    for key, label, style in NEEDLE_FACTS:
        value = _unique_value(key)
        fact_specs.append((key, style, value, _format_needle(key, label, style, value)))

    # (key, hop1_key, hop2_key, value, hop1_line, hop2_line)
    chain_specs: list[tuple[str, str, str, str, str, str]] = []
    for chain_key, hop1_key, _d1, _d2 in NEEDLE_CHAINS:
        hop2_key = _unique_hop2_key(chain_key)
        value = _unique_value(chain_key)
        hop1_line = f"# session note: {hop1_key} refers to {hop2_key}"
        hop2_line = f"# session note: the value of {hop2_key} is {value}"
        chain_specs.append((chain_key, hop1_key, hop2_key, value, hop1_line, hop2_line))

    all_lines = [line for _, _, _, line in fact_specs] + [
        line for _, _, _, _, h1_line, h2_line in chain_specs for line in (h1_line, h2_line)
    ]
    plant_tokens = sum(len(enc.tok.tokenize_segment(f"\n{line}", allow_special=False)) for line in all_lines)

    # Pre-cut on base messages (accounting for planted lines) so all 12 planted items land inside the prompt.
    base_target = max(1, target - plant_tokens)
    n_base, base_rendered = _cut_retrieval(all_messages, question_msg, base_target, effort, enc)
    tool_offsets, _ = _tool_end_offsets(all_messages[:n_base], effort, enc)
    total_items = len(NEEDLE_FACTS) + 2 * len(NEEDLE_CHAINS)
    if len(tool_offsets) < total_items:
        raise ValueError(f"need at least {total_items} tool messages before cut {n_base}, found {len(tool_offsets)}")

    base_total = len(base_rendered.ids)
    used_msgs: set[int] = set()
    fact_msg_indices: dict[int, int] = {}

    # Pick extreme facts first so fact[0] <= 10% and fact[-1] >= 90% are guaranteed.
    fact_msg_indices[0] = _pick_tool_message(
        tool_offsets, NEEDLE_FACT_DEPTHS[0] * base_total, used_msgs, hi_tok=0.10 * base_total
    )
    last_idx = len(NEEDLE_FACTS) - 1
    fact_msg_indices[last_idx] = _pick_tool_message(
        tool_offsets, NEEDLE_FACT_DEPTHS[last_idx] * base_total, used_msgs, lo_tok=0.90 * base_total
    )
    for k in range(1, last_idx):
        fact_msg_indices[k] = _pick_tool_message(tool_offsets, NEEDLE_FACT_DEPTHS[k] * base_total, used_msgs)

    chain_msg_indices: list[tuple[int, int]] = []  # (hop1_msg_idx, hop2_msg_idx)
    half_tok = 0.50 * base_total
    for _chain_key, _hop1_key, d1, d2 in NEEDLE_CHAINS:
        hop2_idx = _pick_tool_message(tool_offsets, d2 * base_total, used_msgs, hi_tok=half_tok - 1, strict_bounds=True)
        hop1_idx = _pick_tool_message(tool_offsets, d1 * base_total, used_msgs, lo_tok=half_tok + 1, strict_bounds=True)
        chain_msg_indices.append((hop1_idx, hop2_idx))

    planted_messages = [dict(m) for m in all_messages]
    planted_lines: dict[int, tuple[str, str]] = {}

    chosen_facts: list[tuple[str, str, str, int]] = []  # (key, style, value, msg_idx)
    for k, (key, style, value, line) in enumerate(fact_specs):
        msg_idx = fact_msg_indices[k]
        planted_messages[msg_idx]["content"] = f"{planted_messages[msg_idx]['content']}\n{line}"
        planted_lines[msg_idx] = (f"fact:{key}", line)
        chosen_facts.append((key, style, value, msg_idx))

    chosen_chains: list[tuple[str, str, str, str, int, int]] = []
    for (chain_key, hop1_key, hop2_key, value, hop1_line, hop2_line), (hop1_idx, hop2_idx) in zip(
        chain_specs, chain_msg_indices, strict=True
    ):
        planted_messages[hop1_idx]["content"] = f"{planted_messages[hop1_idx]['content']}\n{hop1_line}"
        planted_messages[hop2_idx]["content"] = f"{planted_messages[hop2_idx]['content']}\n{hop2_line}"
        planted_lines[hop1_idx] = (f"chain_hop1:{chain_key}", hop1_line)
        planted_lines[hop2_idx] = (f"chain_hop2:{chain_key}", hop2_line)
        chosen_chains.append((chain_key, hop1_key, hop2_key, value, hop1_idx, hop2_idx))

    final_messages = [*planted_messages[:n_base], question_msg]
    rendered, positions = _locate_lines(final_messages, effort, enc, planted_lines)
    if len(rendered.ids) < target:
        n_base, _ = _cut_retrieval(planted_messages, question_msg, target, effort, enc)
        final_messages = [*planted_messages[:n_base], question_msg]
        rendered, positions = _locate_lines(final_messages, effort, enc, planted_lines)

    if len(rendered.ids) < target:
        raise ValueError(f"rendered prompt has {len(rendered.ids)} tokens, below target {target}")
    if len(rendered.ids) > max_tokens:
        cut_entry = next((e for e in reversed(entries) if e[2] < n_base), ("?", "?", 0))
        raise ValueError(
            f"message {n_base - 1} (trajectory {cut_entry[1]} in {cut_entry[0]}) pushes prompt to "
            f"{len(rendered.ids)} tokens, exceeding limit {max_tokens} (L={context_length}, reserve={reserve})"
        )

    total_tokens = len(rendered.ids)
    facts: list[NeedleFact] = []
    for key, style, value, _msg_idx in chosen_facts:
        item_id = f"fact:{key}"
        if item_id not in positions:
            raise ValueError(f"planted fact {key} not located in rendered prompt")
        if rendered.text.count(value) != 1:
            raise ValueError(f"fact {key}={value!r} occurs {rendered.text.count(value)} times in prompt, expected 1")
        pos = positions[item_id]
        facts.append(NeedleFact(key=key, style=style, value=value, token_position=pos, depth=pos / total_tokens))

    if facts[0].depth > 0.10:
        raise ValueError(f"first fact {facts[0].key} depth {facts[0].depth:.4f} > 0.10")
    if facts[-1].depth < 0.90:
        raise ValueError(f"last fact {facts[-1].key} depth {facts[-1].depth:.4f} < 0.90")

    chains: list[NeedleChain] = []
    for chain_key, hop1_key, hop2_key, value, _h1_idx, _h2_idx in chosen_chains:
        h1_id = f"chain_hop1:{chain_key}"
        h2_id = f"chain_hop2:{chain_key}"
        if h1_id not in positions or h2_id not in positions:
            raise ValueError(f"planted chain {chain_key} hops not located in rendered prompt")
        if rendered.text.count(value) != 1:
            raise ValueError(
                f"chain {chain_key} value {value!r} occurs {rendered.text.count(value)} times in prompt, expected 1"
            )
        if rendered.text.count(hop2_key) != 2:
            raise ValueError(
                f"chain {chain_key} hop2_key {hop2_key!r} occurs {rendered.text.count(hop2_key)} times, expected 2"
            )
        h1_pos = positions[h1_id]
        h2_pos = positions[h2_id]
        h1_depth = h1_pos / total_tokens
        h2_depth = h2_pos / total_tokens
        if not (h2_depth < 0.50 < h1_depth):
            raise ValueError(f"chain {chain_key} violates hop2 < 0.5 < hop1: hop2={h2_depth:.4f}, hop1={h1_depth:.4f}")
        chains.append(
            NeedleChain(
                key=chain_key,
                hop1_key=hop1_key,
                hop1_depth=h1_depth,
                hop2_key=hop2_key,
                hop2_depth=h2_depth,
                value=value,
                hop1_position=h1_pos,
                hop2_position=h2_pos,
            )
        )

    used_repos: list[str] = []
    used_tids: list[str] = []
    for repo, tid, start in entries:
        if start < n_base:
            if repo not in used_repos:
                used_repos.append(repo)
            used_tids.append(tid)

    return LongGateNeedleSample(
        context_length=context_length,
        seed=seed,
        seed_str=seed_str,
        repositories=used_repos,
        trajectory_ids=used_tids,
        messages=final_messages,
        ids=rendered.ids,
        text=rendered.text,
        facts=tuple(facts),
        chains=tuple(chains),
        question=question,
    )


def longgate_needle_meta(sample: LongGateNeedleSample) -> dict:
    """The sample.json payload for a Long Gate check (c) needle/two-hop prompt."""
    return {
        "context_length": sample.context_length,
        "prompt_tokens": len(sample.ids),
        "fill_share": round(len(sample.ids) / sample.context_length, 6),
        "seed": sample.seed,
        "seed_str": sample.seed_str,
        "facts": [
            {
                "key": f.key,
                "style": f.style,
                "value": f.value,
                "token_position": f.token_position,
                "depth": round(f.depth, 6),
            }
            for f in sample.facts
        ],
        "chains": [
            {
                "key": c.key,
                "hop1_key": c.hop1_key,
                "hop1_depth": round(c.hop1_depth, 6),
                "hop2_key": c.hop2_key,
                "hop2_depth": round(c.hop2_depth, 6),
                "value": c.value,
            }
            for c in sample.chains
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
