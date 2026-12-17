# SPDX-License-Identifier: Apache-2.0
"""Long Gate check (d): agentic post-</think> tool-call replay, scoring, call-token KL, and verdicts."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

from ttiom import models, paths
from ttiom.client import Token
from ttiom.eval import report
from ttiom.eval.drift import _bare, first_difference
from ttiom.eval.errors import RunError
from ttiom.eval.longgate import CheckResult, JobContext, JobSpec
from ttiom.eval.runs import Run, fake_ids
from ttiom.eval.scoring import row as score_row
from ttiom.quality import ids as ids_file
from ttiom.quality.metrics import per_position
from ttiom.quality.rows import Row, read_rows

CHECK_ID = "d"
HARNESSES: tuple[str, ...] = ("opencode", "omp")
REDUCED_CUTS_PER_HARNESS = 8
MAX_GEN_TOKENS = 1024
_FAKE_VOCAB_BOUND = 259

_ROOT_THINK_PREFIX_RE = re.compile(
    r'^(?P<head>[ \t]*root[ \t]*::=[ \t]*)\.\*[ \t]+<"</think>">[ \t]+',
    re.MULTILINE,
)
_FIXTURE_ID_RE = re.compile(r"^agent-(?P<harness>[a-z0-9_]+)-(?P<depth>[a-z0-9]+)$")


def manifest_keys(level: str, cls: str) -> list[str]:
    """Return manifest keys required by check (d) for `level` ('reduced' or 'full')."""
    del cls
    keys: list[str] = []
    for harness in HARNESSES:
        keys.extend(
            [
                f"agent.{harness}.256k.ids",
                f"agent.{harness}.256k.cuts",
                f"agent.{harness}.256k.teacher.tsv",
                f"agent.{harness}.256k.teacher.seg",
            ]
        )
        if level == "full":
            keys.extend(
                [
                    f"agent.{harness}.500k.ids",
                    f"agent.{harness}.500k.cuts",
                ]
            )
    return keys


def select_cuts(cuts: Sequence[Mapping[str, Any]], level: str) -> list[dict[str, Any]]:
    """Select cuts sorted by position: all for 'full', 8 evenly spaced for 'reduced'."""
    ordered = [dict(c) for c in sorted(cuts, key=lambda c: int(c["position"]))]
    if level == "reduced" and len(ordered) > REDUCED_CUTS_PER_HARNESS:
        n = len(ordered)
        k = REDUCED_CUTS_PER_HARNESS
        return [ordered[j * (n - 1) // (k - 1)] for j in range(k)]
    return ordered


def derive_post_think_grammar(grammar: str) -> str:
    """Strip the leading `.* <"</think>">` prefix from the `root` rule, preserving all other rules."""
    return _ROOT_THINK_PREFIX_RE.sub(r"\g<head>", grammar, count=1)


def canonical_json_equal(a: Any, b: Any) -> bool:
    """Canonical JSON equality: ignores key order and whitespace, distinguishes bool from int."""
    return json.dumps(a, sort_keys=True, separators=(",", ":")) == json.dumps(b, sort_keys=True, separators=(",", ":"))


def score_reply(
    tokens: Sequence[Token],
    cut: Mapping[str, Any],
    encoder: models._Encoder | None = None,
) -> dict[str, Any]:
    """Parse a post-</think> reply with Qwen4's detector and score schema validity and tool/arg match."""
    enc = encoder if encoder is not None else models._Encoder()
    parsed = enc.parse(tokens, thinking=False)
    if parsed is None:
        return {
            "parsed": False,
            "schema_valid": False,
            "tool_arg_match": False,
            "tool_name": None,
            "arguments": None,
            "call_count": 0,
            "error": "parse_failed",
        }

    calls = parsed.get("tool_calls") or []
    if not calls:
        return {
            "parsed": True,
            "schema_valid": False,
            "tool_arg_match": False,
            "tool_name": None,
            "arguments": None,
            "call_count": 0,
            "error": "no_tool_calls",
        }

    tool_schemas: Mapping[str, Any] = cut.get("tool_schemas", {})
    schema_valid = True
    first_name: str | None = None
    first_args: Any = None
    first_error: str | None = None

    for idx, call in enumerate(calls):
        fn = call.get("function", {})
        name = fn.get("name")
        raw_args = fn.get("arguments", "")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as exc:
            schema_valid = False
            if first_error is None:
                first_error = f"invalid_json: {exc}"
            if idx == 0:
                first_name = name
            continue

        if idx == 0:
            first_name = name
            first_args = args

        schema = tool_schemas.get(name) if isinstance(name, str) else None
        if schema is None:
            schema_valid = False
            if first_error is None:
                first_error = f"unknown_tool: {name!r}"
            continue

        try:
            jsonschema.validate(instance=args, schema=schema)
        except jsonschema.ValidationError as exc:
            schema_valid = False
            if first_error is None:
                first_error = f"schema_error: {exc.message}"

    tool_arg_match = (
        first_name == cut.get("tool_name")
        and first_args is not None
        and canonical_json_equal(first_args, cut.get("arguments"))
    )

    return {
        "parsed": True,
        "schema_valid": schema_valid,
        "tool_arg_match": tool_arg_match,
        "tool_name": first_name,
        "arguments": first_args,
        "call_count": len(calls),
        "error": first_error,
    }


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def reply_digest(cut_id: str, gen_tokens: Sequence[int], finish_reason: str | None) -> str:
    """Bitwise SHA-256 digest of a cut's generated token IDs and finish reason."""
    return _sha256_json({"cut_id": cut_id, "gen_tokens": list(gen_tokens), "finish_reason": finish_reason})


def score_digest(events: Sequence[Mapping[str, Any]]) -> str:
    """Bitwise SHA-256 digest of a cut's score events with request IDs stripped."""
    return _sha256_json([_bare(dict(e)) for e in events])


def _portable_path(path: Path) -> str:
    """Store `path` relative to `TTIOM_DATA_DIR` when under it, else as a resolved absolute path."""
    resolved = path.resolve()
    try:
        data_root = paths.data_dir().resolve()
        return str(resolved.relative_to(data_root))
    except (paths.PathNotSet, ValueError):
        return str(resolved)


def _resolve_stored_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    try:
        return paths.data_dir().resolve() / path
    except paths.PathNotSet:
        return path


def _load_score_rows(scores_path: str | Path | None) -> dict[str, dict[int, Row]]:
    """Read an externalized `.scores.jsonl` file into `{cut_id: {pos: Row}}`."""
    if not scores_path:
        return {}
    path = _resolve_stored_path(scores_path)
    if not path.is_file():
        raise RunError(f"agent score rows file not found: {path}")
    by_cut: dict[str, dict[int, Row]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ev = rec["event"]
            by_cut.setdefault(rec["cut_id"], {})[int(ev["pos"])] = score_row(ev)
    return by_cut


def _load_teacher_rows_for_cuts(
    teacher_tsv: str | Path | None,
    segment_name: str,
    cuts: Sequence[Mapping[str, Any]],
) -> dict[str, dict[int, Row]]:
    """Load 256K Teacher rows covering each cut's `[position - 1, position + len(ref_call_ids) - 2]`."""
    if not teacher_tsv or not cuts:
        return {}
    path = Path(teacher_tsv)
    if not path.is_file():
        return {}
    min_pos = min(int(c["position"]) - 1 for c in cuts)
    max_pos = max(int(c["position"]) - 1 + len(c.get("ref_call_ids", ())) for c in cuts)
    if max_pos <= min_pos:
        return {}
    loaded = read_rows(path, keep={segment_name: range(min_pos, max_pos)})
    seg_rows = loaded.get(segment_name)
    if seg_rows is None and len(loaded) == 1:
        seg_rows = next(iter(loaded.values()))
    if not seg_rows:
        return {}
    out: dict[str, dict[int, Row]] = {}
    for c in cuts:
        p0 = int(c["position"]) - 1
        p1 = p0 + len(c.get("ref_call_ids", ()))
        out[str(c["cut_id"])] = {pos: seg_rows[pos] for pos in range(p0, p1) if pos in seg_rows}
    return out


def compute_call_token_kl(
    run_rows_by_cut: Mapping[str, Mapping[int, Row]],
    ref_rows_by_cut: Mapping[str, Mapping[int, Row]],
) -> tuple[float | None, int]:
    """Compute position-weighted mean masked KL(ref || run) over all shared call-token positions."""
    chunks: list[np.ndarray] = []
    for cut_id, run_rows in run_rows_by_cut.items():
        ref_rows = ref_rows_by_cut.get(cut_id)
        if not ref_rows or not run_rows:
            continue
        kls = per_position(cut_id, dict(ref_rows), dict(run_rows))["kl"]
        if len(kls):
            chunks.append(kls)
    if not chunks:
        return None, 0
    all_kls = np.concatenate(chunks)
    return float(np.mean(all_kls)), int(len(all_kls))


def _flatten_fixtures(data: Mapping[str, Any] | None) -> dict[tuple[str, str], dict[str, Any]]:
    """Collect `{(depth, harness): fixture_payload}` across all job payloads."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if not data:
        return out
    for job_payload in data.values():
        if not isinstance(job_payload, Mapping):
            continue
        fixtures = job_payload.get("fixtures")
        if not isinstance(fixtures, Mapping):
            continue
        for fix in fixtures.values():
            if isinstance(fix, Mapping) and "depth" in fix and "harness" in fix:
                out[(str(fix["depth"]), str(fix["harness"]))] = dict(fix)
    return out


def _map_tokens(tokens: Sequence[int], fake: bool) -> list[int]:
    if fake and any(t >= _FAKE_VOCAB_BOUND for t in tokens):
        return fake_ids(tokens)
    return list(tokens)


def _top2_margins(events: Sequence[Mapping[str, Any]]) -> list[float | None]:
    margins: list[float | None] = []
    for ev in events:
        top = ev.get("top") or ()
        if len(top) >= 2:
            margins.append(float(top[0][1]) - float(top[1][1]))
        else:
            margins.append(None)
    return margins


def run_job_part(ctx: JobContext, job_spec: JobSpec, run: Run) -> dict[str, Any]:
    """Replay every `agent-<harness>-<depth>` fixture in `job_spec.fixture_ids`."""
    encoder = models._Encoder()
    prompt_cache_enabled = bool(run.engine.ready_event and "prompt_cache" in run.engine.ready_event)
    fixtures_out: dict[str, Any] = {}

    for fixture_id in job_spec.fixture_ids:
        match = _FIXTURE_ID_RE.match(fixture_id)
        if match is None:
            continue
        harness = match.group("harness")
        depth = match.group("depth")
        ids_key = f"agent.{harness}.{depth}.ids"
        cuts_key = f"agent.{harness}.{depth}.cuts"
        if ids_key not in ctx.resolved_paths or cuts_key not in ctx.resolved_paths:
            raise RunError(f"missing resolved manifest paths for {fixture_id} ({ids_key}, {cuts_key})")

        segments = ids_file.read_ids(ctx.resolved_paths[ids_key])
        if len(segments) != 1:
            raise RunError(f"{ctx.resolved_paths[ids_key]}: expected 1 segment, got {len(segments)}")
        segment_name, raw_ids = next(iter(segments.items()))
        cuts_doc = json.loads(ctx.resolved_paths[cuts_key].read_text(encoding="utf-8"))
        all_cuts = [dict(c) for c in sorted(cuts_doc["cuts"], key=lambda c: int(c["position"]))]
        selected_cuts = select_cuts(all_cuts, ctx.level)
        selected_ids = {str(c["cut_id"]) for c in selected_cuts}
        last_selected = max((i for i, c in enumerate(all_cuts) if str(c["cut_id"]) in selected_ids), default=-1)
        cuts_to_visit = all_cuts[: last_selected + 1] if last_selected >= 0 else []
        send_ids = _map_tokens(raw_ids, ctx.fake)

        score_lines: list[str] = []
        cut_entries: list[dict[str, Any]] = []

        for cut in cuts_to_visit:
            cut_id = str(cut["cut_id"])
            pos = int(cut["position"])
            selected = cut_id in selected_ids
            if not selected and not (prompt_cache_enabled and ctx.level == "reduced"):
                continue
            if pos < 2 or pos > len(send_ids):
                raise RunError(f"{fixture_id} {cut_id}: invalid cut position {pos} for {len(send_ids)} tokens")
            derived_grammar = derive_post_think_grammar(str(cut["grammar"]))

            # 1-token prefill establishes a Prompt Cache Restore Point at pos - 1
            pre = run.engine.complete(
                tokens=send_ids[: pos - 1],
                max_tokens=1,
                temperature=0,
                cache={"history_end": pos - 1},
                id=f"d-{harness}-{depth}-{cut_id}-pre",
                timeout=run.left(),
            )
            ctx.finals.append(pre.final)

            # Greedy post-</think> generation with derived grammar (also establishes prompt_end & generation_end)
            gen = run.engine.generate(
                tokens=send_ids[:pos],
                max_tokens=MAX_GEN_TOKENS,
                temperature=0,
                grammar=derived_grammar,
                cache={"history_end": pos},
                id=f"d-{harness}-{depth}-{cut_id}-gen",
                timeout=run.left(),
            )
            for _ in gen:
                pass
            if gen.final is None:
                raise RunError(f"{fixture_id} {cut_id}: generate ended without final event")
            ctx.finals.append(gen.final)
            if not selected:
                # 1-token score flushes the resident Session via PromptCache::forget(session)
                flush = run.engine.score(
                    send_ids[:pos] + [send_ids[0]],
                    id=f"d-{harness}-{depth}-{cut_id}-flush",
                    timeout=run.left(),
                    start=pos - 1,
                )
                ctx.finals.append(flush.final)
                if prompt_cache_enabled and flush.final.get("cached_tokens") != pos - 1:
                    raise RunError(
                        f"{fixture_id} {cut_id}: flush restored {flush.final.get('cached_tokens')} tokens, "
                        f"not {pos - 1}"
                    )
                continue

            ref_send = _map_tokens(cut["ref_call_ids"], ctx.fake)
            gen_tokens = [t.token for t in gen.tokens]
            finish_reason = gen.final.get("finish_reason")
            scored = score_reply(gen.tokens, cut, encoder=encoder)

            # Teacher-forced call-token score over ref_call_ids restoring pos - 1
            ref_sc = run.engine.score(
                send_ids[:pos] + ref_send,
                id=f"d-{harness}-{depth}-{cut_id}-score",
                timeout=run.left(),
                start=pos - 1,
            )
            ctx.finals.append(ref_sc.final)
            if prompt_cache_enabled and ref_sc.final.get("cached_tokens") != pos - 1:
                raise RunError(
                    f"{fixture_id} {cut_id}: score restored {ref_sc.final.get('cached_tokens')} tokens, not {pos - 1}"
                )
            expected_positions = list(range(pos - 1, pos - 1 + len(ref_send)))
            if [e["pos"] for e in ref_sc.events] != expected_positions:
                raise RunError(f"{fixture_id} {cut_id}: score positions are not {pos - 1}-{pos - 2 + len(ref_send)}")
            for ev in ref_sc.events:
                score_lines.append(json.dumps({"cut_id": cut_id, "event": ev}, sort_keys=True))

            # Top-2 logp margins at each generated position for reordered near-tie checks
            if gen_tokens == ref_send:
                gen_margins = _top2_margins(ref_sc.events)
            elif gen_tokens:
                gen_sc = run.engine.score(
                    send_ids[:pos] + gen_tokens,
                    id=f"d-{harness}-{depth}-{cut_id}-gscore",
                    timeout=run.left(),
                    start=pos - 1,
                )
                ctx.finals.append(gen_sc.final)
                if prompt_cache_enabled and gen_sc.final.get("cached_tokens") != pos - 1:
                    raise RunError(
                        f"{fixture_id} {cut_id}: gen-score restored {gen_sc.final.get('cached_tokens')} tokens, "
                        f"not {pos - 1}"
                    )
                gen_margins = _top2_margins(gen_sc.events)
            else:
                gen_margins = []

            cut_entries.append(
                {
                    "cut_id": cut_id,
                    "position": pos,
                    "ref_call_ids": list(cut["ref_call_ids"]),
                    "gen_tokens": gen_tokens,
                    "finish_reason": finish_reason,
                    "gen_top2_margins": gen_margins,
                    "schema_valid": scored["schema_valid"],
                    "tool_arg_match": scored["tool_arg_match"],
                    "reply_sha256": reply_digest(cut_id, gen_tokens, finish_reason),
                    "score_sha256": score_digest(ref_sc.events),
                }
            )

        scores_path = (ctx.job_dir / f"agent-{harness}-{depth}.scores.jsonl").resolve()
        report.write_text(scores_path, "\n".join(score_lines) + ("\n" if score_lines else ""))

        teacher_tsv_path = ctx.resolved_paths.get(f"agent.{harness}.256k.teacher.tsv") if depth == "256k" else None
        fixtures_out[f"{harness}-{depth}"] = {
            "harness": harness,
            "depth": depth,
            "segment_name": segment_name,
            "scores_path": _portable_path(scores_path),
            "teacher_tsv": str(teacher_tsv_path) if teacher_tsv_path is not None else None,
            "cuts": cut_entries,
        }

    return {"job": job_spec.name, "fixtures": fixtures_out}


def evaluate(
    run_data: dict[str, Any],
    base_data: dict[str, Any] | None,
    level: str,
    cls: str,
) -> CheckResult:
    """Evaluate check (d) metrics and exact/reordered/numeric verdict payloads."""
    del level
    run_fixtures = _flatten_fixtures(run_data)
    base_fixtures = _flatten_fixtures(base_data)

    depths = sorted({depth for depth, _ in run_fixtures})
    by_depth_metrics: dict[str, Any] = {}
    exact_digests: dict[str, Any] = {}
    decoded_sequences: list[dict[str, Any]] = []
    numeric_by_depth: dict[str, Any] = {}
    budget: list[dict[str, Any]] = []

    for depth in depths:
        harnesses = [h for h in HARNESSES if (depth, h) in run_fixtures]
        for d, h in sorted(run_fixtures):
            if d == depth and h not in harnesses:
                harnesses.append(h)

        by_harness_metrics: dict[str, Any] = {}
        depth_cuts = 0
        depth_valid = 0
        depth_match = 0
        depth_base_cuts = 0
        depth_base_match = 0
        depth_base_complete = bool(base_fixtures)
        depth_kl_base_sum = 0.0
        depth_kl_base_n = 0
        depth_kl_teacher_sum = 0.0
        depth_kl_teacher_n = 0

        for harness in harnesses:
            run_fix = run_fixtures[(depth, harness)]
            base_fix = base_fixtures.get((depth, harness))
            run_cuts: list[dict[str, Any]] = list(run_fix.get("cuts", ()))
            base_cuts_map = {str(c["cut_id"]): c for c in base_fix.get("cuts", ())} if base_fix is not None else {}

            n_cuts = len(run_cuts)
            n_valid = sum(1 for c in run_cuts if c.get("schema_valid"))
            n_match = sum(1 for c in run_cuts if c.get("tool_arg_match"))
            depth_cuts += n_cuts
            depth_valid += n_valid
            depth_match += n_match

            # Exact digests over the selected cuts
            run_reply_pairs = [[str(c["cut_id"]), c["reply_sha256"]] for c in run_cuts]
            run_score_pairs = [[str(c["cut_id"]), c["score_sha256"]] for c in run_cuts]
            if base_fix is not None and all(str(c["cut_id"]) in base_cuts_map for c in run_cuts):
                base_reply_pairs = [
                    [str(c["cut_id"]), base_cuts_map[str(c["cut_id"])]["reply_sha256"]] for c in run_cuts
                ]
                base_score_pairs = [
                    [str(c["cut_id"]), base_cuts_map[str(c["cut_id"])]["score_sha256"]] for c in run_cuts
                ]
                base_reply_dig: str | None = _sha256_json(base_reply_pairs)
                base_score_dig: str | None = _sha256_json(base_score_pairs)
                depth_base_cuts += n_cuts
                depth_base_match += sum(1 for c in run_cuts if base_cuts_map[str(c["cut_id"])].get("tool_arg_match"))
            else:
                base_reply_dig = None
                base_score_dig = None
                depth_base_complete = False

            exact_digests[f"{harness}.{depth}.reply"] = {
                "run": _sha256_json(run_reply_pairs),
                "baseline": base_reply_dig,
                "depth": depth,
            }
            exact_digests[f"{harness}.{depth}.score"] = {
                "run": _sha256_json(run_score_pairs),
                "baseline": base_score_dig,
                "depth": depth,
            }

            # Per-cut decode diffs/margins for diagnostic reporting and decoded_sequences
            cut_diffs: list[dict[str, Any]] = []
            for c in run_cuts:
                cid = str(c["cut_id"])
                bc = base_cuts_map.get(cid)
                if bc is None:
                    decoded_sequences.append(
                        {
                            "name": f"{harness}_{depth}_{cid}",
                            "depth": depth,
                            "equal": False,
                            "first_diverge_margin": None,
                        }
                    )
                    cut_diffs.append(
                        {"cut_id": cid, "equal": False, "first_difference": None, "first_diverge_margin": None}
                    )
                    continue
                r_toks = list(c.get("gen_tokens", ()))
                b_toks = list(bc.get("gen_tokens", ()))
                diff_idx = first_difference(r_toks, b_toks)
                if diff_idx is None:
                    decoded_sequences.append(
                        {"name": f"{harness}_{depth}_{cid}", "depth": depth, "equal": True, "first_diverge_margin": 0.0}
                    )
                    cut_diffs.append(
                        {"cut_id": cid, "equal": True, "first_difference": None, "first_diverge_margin": 0.0}
                    )
                else:
                    margins = bc.get("gen_top2_margins") or ()
                    raw_margin = margins[diff_idx] if diff_idx < len(margins) else None
                    margin = float(raw_margin) if raw_margin is not None else None
                    decoded_sequences.append(
                        {
                            "name": f"{harness}_{depth}_{cid}",
                            "depth": depth,
                            "equal": False,
                            "first_diverge_margin": margin,
                        }
                    )
                    cut_diffs.append(
                        {"cut_id": cid, "equal": False, "first_difference": diff_idx, "first_diverge_margin": margin}
                    )

            # Call-token KL vs baseline and (at 256k) vs Teacher
            run_rows = _load_score_rows(run_fix.get("scores_path"))
            base_rows = _load_score_rows(base_fix.get("scores_path")) if base_fix is not None else {}
            kl_base, n_base = compute_call_token_kl(run_rows, base_rows)
            if kl_base is not None and n_base > 0:
                depth_kl_base_sum += kl_base * n_base
                depth_kl_base_n += n_base

            h_metrics: dict[str, Any] = {
                "cuts": n_cuts,
                "schema_valid_rate": n_valid / n_cuts if n_cuts else 0.0,
                "tool_arg_match_rate": n_match / n_cuts if n_cuts else 0.0,
                "call_token_kl_vs_base": kl_base,
                "cut_diffs": cut_diffs,
            }
            if depth == "256k":
                seg_name = str(run_fix.get("segment_name") or f"{harness}-{depth}")
                teacher_rows = _load_teacher_rows_for_cuts(run_fix.get("teacher_tsv"), seg_name, run_cuts)
                kl_teacher, n_teacher = compute_call_token_kl(run_rows, teacher_rows)
                if kl_teacher is not None and n_teacher > 0:
                    depth_kl_teacher_sum += kl_teacher * n_teacher
                    depth_kl_teacher_n += n_teacher
                h_metrics["call_token_kl_vs_teacher"] = kl_teacher

            by_harness_metrics[harness] = h_metrics

        schema_rate = depth_valid / depth_cuts if depth_cuts else 0.0
        match_rate = depth_match / depth_cuts if depth_cuts else 0.0
        d_metrics: dict[str, Any] = {
            "cuts": depth_cuts,
            "schema_valid_rate": schema_rate,
            "tool_arg_match_rate": match_rate,
            "call_token_kl_vs_base": (depth_kl_base_sum / depth_kl_base_n) if depth_kl_base_n else None,
            "by_harness": by_harness_metrics,
        }
        if depth == "256k":
            d_metrics["call_token_kl_vs_teacher"] = (
                (depth_kl_teacher_sum / depth_kl_teacher_n) if depth_kl_teacher_n else None
            )
        by_depth_metrics[depth] = d_metrics

        num_entry: dict[str, Any] = {"schema_validity": schema_rate}
        if depth_base_complete and depth_base_cuts > 0:
            base_match_rate = depth_base_match / depth_base_cuts
            num_entry["tool_arg_match_delta_pp"] = round(100.0 * (match_rate - base_match_rate), 9)
        elif cls in ("numeric", "reordered"):
            budget.append(
                {
                    "rule": f"{cls}.d.tool_arg_match_delta_pp",
                    "depth": depth,
                    "value": None,
                    "bound": ">= -2.0 (missing baseline)",
                    "pass": False,
                }
            )
        numeric_by_depth[depth] = num_entry

    return CheckResult(
        check_id=CHECK_ID,
        metrics={"by_depth": by_depth_metrics},
        budget=budget,
        exact_digests=exact_digests,
        reordered_data={"decoded_sequences": decoded_sequences},
        numeric_data={"by_depth": numeric_by_depth},
    )
