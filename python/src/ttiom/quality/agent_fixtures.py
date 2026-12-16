# SPDX-License-Identifier: Apache-2.0
"""Agentic replay fixtures for Long Gate: extract append-only tool-call conversations from server logs,
pad them to 256K/500K with Open-SWE-Traces turns, and emit hash-locked .ids.json and .cuts.json files."""

import codecs
import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

from ttiom import models, tokenizer
from ttiom.client import Token
from ttiom.client.encoder import encoder as qwen4_encoder
from ttiom.quality import sessions
from ttiom.ref.calibration.adapters import FILTER
from ttiom.ref.calibration.sample import visit_order

DEPTH_LENGTHS: dict[str, int] = {"256k": 262_144, "500k": 524_288}
HARNESSES = ("opencode", "omp")
CUT_MIN_FRAC = 0.85
CUT_RESERVE = 4096
MIN_CUTS = 25
DEFAULT_MANIFEST = Path(__file__).resolve().parents[4] / "data" / "longgate" / "qwen4.json"


@dataclasses.dataclass(frozen=True)
class LogRequest:
    request_id: str
    prompt_ids: list[int]
    output_ids: list[int]
    grammar: str | None
    prompt_line: dict


def parse_server_log(path: Path, *, tok=None) -> list[LogRequest]:
    """Read engine_traffic dir=in generate and dir=out token lines, pairing outputs by request id.
    Blank and non-JSON outer or inner lines are skipped."""
    from ttiom.eval.spec_identity import encode_prompt

    pending: list[tuple[str, list[int], list[int], str | None, dict]] = []
    by_id: dict[str, list[int]] = {}
    resolved_tok = tok

    with open(path, encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict) or obj.get("type") != "engine_traffic":
                continue
            inner_raw = obj.get("line")
            if not isinstance(inner_raw, str):
                continue
            try:
                inner = json.loads(inner_raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(inner, dict):
                continue
            direction = obj.get("dir")
            if direction == "in" and inner.get("type") == "generate":
                req_id = inner.get("id")
                if not isinstance(req_id, str):
                    continue
                if "tokens" not in inner and resolved_tok is None:
                    resolved_tok = tokenizer.tokenizer()
                prompt_ids = encode_prompt(inner, fake=False, tok=resolved_tok)
                out_ids: list[int] = []
                by_id[req_id] = out_ids
                grammar = inner.get("grammar")
                pending.append((req_id, prompt_ids, out_ids, grammar if isinstance(grammar, str) else None, inner))
            elif direction == "out" and inner.get("type") == "token":
                req_id = inner.get("id")
                token_id = inner.get("token")
                if isinstance(req_id, str) and isinstance(token_id, int) and req_id in by_id:
                    by_id[req_id].append(token_id)

    return [LogRequest(*item) for item in pending]


def select_longest_chain(requests: Sequence[LogRequest]) -> tuple[list[LogRequest], list[int]]:
    """Return the longest append-only chain (strict token-prefix extension) and raw_ids = prompt[-1] + output[-1]."""
    if not requests:
        raise ValueError("no generate requests found")
    n = len(requests)
    dp = [1] * n
    parent = [-1] * n
    for j in range(n):
        pj = requests[j].prompt_ids
        lj = len(pj)
        for i in range(j):
            pi = requests[i].prompt_ids
            li = len(pi)
            if li < lj and pj[:li] == pi and dp[i] + 1 > dp[j]:
                dp[j] = dp[i] + 1
                parent[j] = i

    best = max(range(n), key=lambda k: (dp[k], len(requests[k].prompt_ids) + len(requests[k].output_ids)))
    chain: list[LogRequest] = []
    cur = best
    while cur != -1:
        chain.append(requests[cur])
        cur = parent[cur]
    chain.reverse()
    raw_ids = list(chain[-1].prompt_ids) + list(chain[-1].output_ids)
    return chain, raw_ids


def find_pad_insert_pos(raw_ids: Sequence[int], tok) -> int:
    """Return the token index of the first `<|im_start|>user\\n` turn (immediately after all leading system turns)."""
    im_start = tok.special_tokens["<|im_start|>"]
    user_nl = tok.tokenize_segment("user\n", allow_special=False)
    n = len(raw_ids)
    for i in range(n):
        if raw_ids[i] != im_start:
            continue
        if list(raw_ids[i + 1 : i + 1 + len(user_nl)]) == user_nl:
            return i
        if tok.decode(raw_ids[i + 1 : min(n, i + 8)]).startswith("user\n"):
            return i
    raise ValueError("could not find first <|im_start|>user\\n boundary in conversation")


def _extract_tool_entry(obj: dict, schemas: dict[str, dict]) -> None:
    fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        return
    params = fn.get("parameters", fn.get("input_schema"))
    if isinstance(params, dict):
        schemas[name] = params
    elif "parameters" not in fn and "input_schema" not in fn:
        schemas[name] = {"type": "object", "properties": {}}


def _parse_json_objects(text: str, schemas: dict[str, dict]) -> None:
    dec = json.JSONDecoder()
    idx = 0
    n = len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = dec.raw_decode(text, idx)
        except json.JSONDecodeError:
            # Skip to the next line on unexpected prose inside a block.
            nl = text.find("\n", idx)
            if nl == -1:
                break
            idx = nl + 1
            continue
        if isinstance(obj, dict):
            _extract_tool_entry(obj, schemas)
        idx = end


def extract_tool_schemas(prefix_ids: Sequence[int], tok, *, parts: Sequence | None = None) -> dict[str, dict]:
    """Extract `{tool_name: parameters_schema}` from `<tools>...</tools>` in the leading system block."""
    schemas: dict[str, dict] = {}
    prefix_text = tok.decode(prefix_ids)
    for block in re.findall(r"<tools>\s*(.*?)\s*</tools>", prefix_text, flags=re.DOTALL):
        _parse_json_objects(block, schemas)
    if not schemas and parts is not None:
        for item in parts:
            if not isinstance(item, str):
                continue
            s = item.strip()
            if not s.startswith("{"):
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and (obj.get("type") == "function" or "parameters" in obj):
                _extract_tool_entry(obj, schemas)
    return schemas


def decode_tokens(token_ids: Sequence[int], tok) -> list[Token]:
    """Decode token IDs to `Token` instances matching ByteCodec's incremental UTF-8 + special-flush rules."""
    special_by_id = {tid: text for text, tid in tok.special_tokens.items()}
    utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
    out: list[Token] = []
    for tid in token_ids:
        if tid in special_by_id:
            flushed = utf8.decode(b"", final=True)
            utf8.reset()
            out.append(Token(tid, flushed + special_by_id[tid], 0.0, special=True))
        else:
            raw_bytes = tok.encoding.decode_single_token_bytes(tid)
            out.append(Token(tid, utf8.decode(raw_bytes, final=False), 0.0, special=False))
    return out


def extract_cuts(
    chain: Sequence[LogRequest],
    raw_ids: Sequence[int],
    tool_schemas: dict[str, dict],
    tok,
) -> list[dict]:
    """Extract post-`</think>` cuts for every assistant tool-call turn in `chain`."""
    think_end_id = tok.special_tokens["</think>"]
    call_open_id = tok.special_tokens["<tool_call>"]
    end_ids = {tok.special_tokens[e] for e in models.ENDS if e in tok.special_tokens}
    chat_encoder = models._Encoder()

    cuts: list[dict] = []
    n = len(raw_ids)
    for req in chain:
        if not req.grammar:
            continue
        if think_end_id not in req.output_ids or call_open_id not in req.output_ids:
            continue
        start = len(req.prompt_ids)
        turn_end = next((i for i in range(start, n) if raw_ids[i] in end_ids), None)
        if turn_end is None:
            continue
        think_end_pos = next((i for i in range(start, turn_end) if raw_ids[i] == think_end_id), None)
        if think_end_pos is None:
            continue
        position = think_end_pos + 1
        ref_call_ids = list(raw_ids[position : turn_end + 1])
        parsed = chat_encoder.parse(decode_tokens(ref_call_ids, tok), thinking=False)
        if parsed is None or not parsed.get("tool_calls"):
            continue
        first_call = parsed["tool_calls"][0]
        tool_name = first_call["function"]["name"]
        try:
            arguments = json.loads(first_call["function"]["arguments"])
        except json.JSONDecodeError as exc:
            raise ValueError(f"request {req.request_id}: tool {tool_name!r} arguments not valid JSON") from exc
        if not isinstance(arguments, dict):
            raise ValueError(f"request {req.request_id}: tool {tool_name!r} arguments not a JSON object")
        if tool_name not in tool_schemas:
            raise ValueError(f"request {req.request_id}: tool {tool_name!r} missing from tool_schemas")
        cuts.append(
            {
                "cut_id": f"cut-{len(cuts):03d}",
                "position": position,
                "grammar": req.grammar,
                "tool_schemas": tool_schemas,
                "ref_call_ids": ref_call_ids,
                "tool_name": tool_name,
                "arguments": arguments,
            }
        )
    return cuts


@dataclasses.dataclass(frozen=True)
class PaddingResult:
    ids: list[int]
    repositories: list[str]
    trajectory_ids: list[str]
    messages: int


@dataclasses.dataclass(frozen=True)
class AgentFixture:
    harness: str
    depth: str
    context_length: int
    ids_doc: dict
    cuts_doc: dict
    ids_sha256: str
    cuts_sha256: str
    padding: PaddingResult
    seed: str


def _candidate_cut_windows(
    raw_ids: Sequence[int],
    cuts: Sequence[dict],
    context_length: int,
    *,
    min_cuts: int = MIN_CUTS,
    reserve: int = CUT_RESERVE,
) -> list[tuple[list[dict], int, int, int]]:
    """Return feasible `(window, trim_end, min_pad, max_pad)` tuples, one best (max slack) per cut count,
    ordered from largest cut count down to `min_cuts`."""
    if len(cuts) < min_cuts:
        raise ValueError(f"only {len(cuts)} cuts available, need at least {min_cuts}")
    min_pos = math.ceil(CUT_MIN_FRAC * context_length)
    max_pos = context_length - reserve
    if min_pos > max_pos:
        raise ValueError(f"empty cut window for L={context_length}, reserve={reserve}: {min_pos} > {max_pos}")

    best_by_count: dict[int, tuple[tuple[int, int], tuple[int, int, int, int, int]]] = {}
    m = len(cuts)
    raw_len = len(raw_ids)

    for lo in range(m):
        min_pad = max(0, min_pos - cuts[lo]["position"])
        for hi in range(lo + min_cuts - 1, m):
            last_end = cuts[hi]["position"] + len(cuts[hi]["ref_call_ids"])
            max_pad_pos = max_pos - cuts[hi]["position"]
            max_pad_full = min(max_pad_pos, context_length - raw_len)
            max_pad_trim = min(max_pad_pos, context_length - last_end)
            if min_pad > max_pad_trim:
                break
            if min_pad <= max_pad_full and max_pad_full == max_pad_trim:
                trim_end = raw_len
                max_pad = max_pad_full
            else:
                trim_end = last_end
                max_pad = max_pad_trim
            count = hi - lo + 1
            rank = (max_pad - min_pad, -lo)
            prev = best_by_count.get(count)
            if prev is None or rank > prev[0]:
                best_by_count[count] = (rank, (lo, hi, trim_end, min_pad, max_pad))

    if not best_by_count:
        raise ValueError(
            f"no contiguous window of >= {min_cuts} cuts fits [{min_pos}, {max_pos}] for L={context_length}"
        )
    out: list[tuple[list[dict], int, int, int]] = []
    for count in sorted(best_by_count, reverse=True):
        lo, hi, trim_end, min_pad, max_pad = best_by_count[count][1]
        out.append((list(cuts[lo : hi + 1]), trim_end, min_pad, max_pad))
    return out


def select_cut_window(
    raw_ids: Sequence[int],
    cuts: Sequence[dict],
    context_length: int,
    *,
    min_cuts: int = MIN_CUTS,
    reserve: int = CUT_RESERVE,
) -> tuple[list[dict], int, int, int]:
    """Select the longest contiguous sub-window of >= `min_cuts` cuts fitting `[ceil(0.85 * L), L - reserve]`
    with `trim_end + pad_tokens <= L`. Returns `(window, trim_end, min_pad, max_pad)`."""
    return _candidate_cut_windows(raw_ids, cuts, context_length, min_cuts=min_cuts, reserve=reserve)[0]


def _strip_system_prefix(rendered: sessions.Rendered) -> list[int]:
    first_user = next((i for i, tag in enumerate(rendered.tags) if tag == "user/role"), None)
    if first_user is None:
        return []
    return rendered.ids[first_user:]


def _search_boundary(
    messages: list[dict],
    ends: list[int],
    min_pad: int,
    max_pad: int,
    effort: str,
    enc,
) -> tuple[int, list[int]] | None:
    if not ends:
        return None
    full = _strip_system_prefix(sessions.render_tagged(messages[: ends[-1]], effort, encoder=enc))
    if len(full) < min_pad:
        return None
    lo, hi = 0, len(ends) - 1
    best_ids = full
    while lo < hi:
        mid = (lo + hi) // 2
        ids = _strip_system_prefix(sessions.render_tagged(messages[: ends[mid]], effort, encoder=enc))
        if len(ids) >= min_pad:
            hi, best_ids = mid, ids
        else:
            lo = mid + 1
    if min_pad <= len(best_ids) <= max_pad:
        return ends[lo], best_ids
    return None


def build_padding_turns(
    parquet: Path,
    seed: str,
    min_pad: int,
    max_pad: int,
    effort: str,
    filters: dict,
    *,
    encoder=None,
) -> PaddingResult:
    """Render chained Open-SWE-Traces turns (stripping leading system/tools) with length in [min_pad, max_pad]."""
    if min_pad > max_pad:
        raise ValueError(f"invalid padding bounds: min_pad={min_pad} > max_pad={max_pad}")
    if min_pad == 0:
        return PaddingResult([], [], [], 0)

    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    enc = encoder or qwen4_encoder()
    table = pq.read_table(parquet, columns=["repo", "license", "resolved", "trajectory_id", "messages", "tools"])
    keys = table.select(["repo", "license", "resolved", "trajectory_id"]).to_pylist()
    kept: dict[str, list[str]] = {}
    for k in keys:
        if k["resolved"] == filters["resolved"] and k["license"] in filters["licenses"]:
            kept.setdefault(k["repo"], []).append(k["trajectory_id"])
    repos = sorted(kept)

    all_messages: list[dict] = []
    entries: list[tuple[str, str, int]] = []
    last_len = 0
    for r in visit_order(seed, "repo", repos):
        repo = repos[r]
        tids = kept[repo]
        order = [tids[i] for i in visit_order(seed, repo, tids)]
        rows = {x["trajectory_id"]: x for x in table.filter(pc.field("repo") == repo).to_pylist()}
        added = False
        for tid in order:
            s = sessions.trajectory(rows[tid], filters)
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
        last_len = len(_strip_system_prefix(sessions.render_tagged(all_messages, effort, encoder=enc)))
        if last_len >= min_pad:
            break

    if last_len < min_pad:
        raise ValueError(f"{parquet}: chained padding reaches only {last_len} tokens, below min_pad={min_pad}")

    asst_ends = [i + 1 for i, m in enumerate(all_messages) if m["role"] == "assistant"]
    found = _search_boundary(all_messages, asst_ends, min_pad, max_pad, effort, enc)
    if found is None:
        first_user_msg = next(i for i, m in enumerate(all_messages) if m["role"] == "user")
        any_ends = list(range(first_user_msg + 1, len(all_messages) + 1))
        found = _search_boundary(all_messages, any_ends, min_pad, max_pad, effort, enc)
    if found is None:
        raise ValueError(
            f"{parquet}: could not land padding turn boundary inside [{min_pad}, {max_pad}] (seed={seed!r})"
        )

    n_msgs, pad_ids = found
    used_repos: list[str] = []
    used_tids: list[str] = []
    for repo, tid, start in entries:
        if start < n_msgs:
            if repo not in used_repos:
                used_repos.append(repo)
            used_tids.append(tid)
    return PaddingResult(pad_ids, used_repos, used_tids, n_msgs)


def _json_sha256(doc: dict, *, indent: int | None = None) -> str:
    payload = (json.dumps(doc, indent=indent) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_fixture(
    *,
    harness: str,
    depth: str,
    context_length: int,
    chain: Sequence[LogRequest],
    raw_ids: Sequence[int],
    parquet: Path,
    effort: str,
    filters: dict,
    encoder=None,
    min_cuts: int | None = None,
    reserve: int | None = None,
    seed: str | None = None,
) -> AgentFixture:
    """Assemble one `(harness, depth)` agentic replay fixture pair (`ids_doc`, `cuts_doc`)."""
    enc = encoder or qwen4_encoder()
    tok = enc.tok
    pad_insert_pos = find_pad_insert_pos(raw_ids, tok)
    parts = chain[0].prompt_line.get("parts") if chain else None
    tool_schemas = extract_tool_schemas(raw_ids[:pad_insert_pos], tok, parts=parts)
    all_cuts = extract_cuts(chain, raw_ids, tool_schemas, tok)
    candidates = _candidate_cut_windows(
        raw_ids,
        all_cuts,
        context_length,
        min_cuts=MIN_CUTS if min_cuts is None else min_cuts,
        reserve=CUT_RESERVE if reserve is None else reserve,
    )
    pad_seed = seed or f"ttiom-longgate-agent-{harness}-{depth}"
    chosen: tuple[list[dict], int, PaddingResult] | None = None
    last_err: ValueError | None = None
    for window, trim_end, min_pad, max_pad in candidates:
        try:
            padding = build_padding_turns(parquet, pad_seed, min_pad, max_pad, effort, filters, encoder=enc)
        except ValueError as exc:
            last_err = exc
            continue
        chosen = (window, trim_end, padding)
        break
    if chosen is None:
        assert last_err is not None
        raise last_err
    window, trim_end, padding = chosen
    pad_tokens = len(padding.ids)
    padded_ids = list(raw_ids[:pad_insert_pos]) + padding.ids + list(raw_ids[pad_insert_pos:trim_end])

    tok_sha = tokenizer.PINS["tiktoken.model"]
    ids_doc = {
        "version": "v1",
        "seg_tokens": len(padded_ids),
        "tokenizer": tok_sha,
        "segments": [{"name": f"{harness}-{depth}", "ids": padded_ids}],
    }
    ids_sha256 = _json_sha256(ids_doc)

    shifted_cuts = [
        {
            "cut_id": f"cut-{i:03d}",
            "position": c["position"] + pad_tokens,
            "grammar": c["grammar"],
            "tool_schemas": c["tool_schemas"],
            "ref_call_ids": c["ref_call_ids"],
            "tool_name": c["tool_name"],
            "arguments": c["arguments"],
        }
        for i, c in enumerate(window)
    ]
    cuts_doc = {
        "version": 1,
        "harness": harness,
        "depth": depth,
        "context_length": context_length,
        "ids_sha256": ids_sha256,
        "tokenizer": tok_sha,
        "pad_insert_pos": pad_insert_pos,
        "pad_tokens": pad_tokens,
        "cuts": shifted_cuts,
    }
    cuts_sha256 = _json_sha256(cuts_doc, indent=1)
    return AgentFixture(
        harness=harness,
        depth=depth,
        context_length=context_length,
        ids_doc=ids_doc,
        cuts_doc=cuts_doc,
        ids_sha256=ids_sha256,
        cuts_sha256=cuts_sha256,
        padding=padding,
        seed=pad_seed,
    )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_fixture(out_dir: Path, fixture: AgentFixture) -> tuple[Path, Path]:
    """Write `<harness>-<depth>.ids.json` and `<harness>-<depth>.cuts.json` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{fixture.harness}-{fixture.depth}"
    ids_path = out_dir / f"{stem}.ids.json"
    cuts_path = out_dir / f"{stem}.cuts.json"
    ids_path.write_text(json.dumps(fixture.ids_doc) + "\n", encoding="utf-8")
    cuts_path.write_text(json.dumps(fixture.cuts_doc, indent=1) + "\n", encoding="utf-8")
    return ids_path, cuts_path


def manifest_entries(
    fixture: AgentFixture,
    *,
    source_log: str,
    source_log_sha256: str,
    chain_length: int,
) -> dict[str, dict]:
    """Build the `agent.<harness>.<depth>.{ids,cuts}` manifest entries for `data/longgate/qwen4.json`."""
    recipe = {
        "chain_length": chain_length,
        "context_length": fixture.context_length,
        "cut_count": len(fixture.cuts_doc["cuts"]),
        "depth": fixture.depth,
        "harness": fixture.harness,
        "pad_tokens": fixture.cuts_doc["pad_tokens"],
        "padding_repositories": fixture.padding.repositories,
        "padding_seed": fixture.seed,
        "padding_trajectories": fixture.padding.trajectory_ids,
        "source_log": source_log,
        "source_log_sha256": source_log_sha256,
    }
    stem = f"{fixture.harness}-{fixture.depth}"
    prefix = f"agent.{fixture.harness}.{fixture.depth}"
    return {
        f"{prefix}.ids": {
            "host": "ttb1",
            "path": f"longgate/agent/{stem}.ids.json",
            "recipe": recipe,
            "root": "data_dir",
            "sha256": fixture.ids_sha256,
        },
        f"{prefix}.cuts": {
            "host": "ttb1",
            "path": f"longgate/agent/{stem}.cuts.json",
            "recipe": recipe,
            "root": "data_dir",
            "sha256": fixture.cuts_sha256,
        },
    }


def record_manifest(manifest_path: Path, entries: dict[str, dict]) -> None:
    """Create or merge `entries` into `manifest_path` with sorted keys."""
    if manifest_path.exists():
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        if doc.get("version") != 1 or not isinstance(doc.get("entries"), dict):
            raise ValueError(f"{manifest_path}: expected version 1 manifest with entries dict")
    else:
        doc = {"version": 1, "entries": {}}
    doc["entries"].update(entries)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def verify_manifest(manifest_path: Path, entries: dict[str, dict]) -> str | None:
    """Return None when every key in `entries` matches `manifest_path`'s sha256, else an error message."""
    if not manifest_path.exists():
        return f"manifest {manifest_path} does not exist (pass --record to create)"
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing = doc.get("entries", {})
    for key, got in entries.items():
        want = existing.get(key)
        if want is None:
            return f"missing entry {key!r} in {manifest_path}"
        if want.get("sha256") != got["sha256"]:
            return f"{key}: sha256 {got['sha256']} differs from {manifest_path} ({want.get('sha256')})"
    return None
