# SPDX-License-Identifier: Apache-2.0
"""Long Gate check (c): multi-needle and two-hop retrieval evaluation across 256K/384K/500K."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from ttiom import models
from ttiom.client import Token
from ttiom.eval import report, retrieval
from ttiom.eval.errors import RunError
from ttiom.eval.longgate import CheckResult, JobContext, JobSpec
from ttiom.eval.runs import Run, fake_ids
from ttiom.quality import ids as ids_file

CHECK_ID = "c"
LENGTHS: tuple[int, ...] = (262144, 393216, 524288)
SEEDS: tuple[int, ...] = (1, 2, 3)
MAX_TOKENS = 8192
FORCED_ANSWER_MAX_TOKENS = 1024
# Qwen4 close-thinking sequence (\n</think>\n); 248069 verified from data/teacher/qwen4.ids.json.
THINK_CLOSE_TOKENS: tuple[tuple[int, str, bool], ...] = (
    (198, "\n", False),
    (248069, "</think>", True),
    (198, "\n", False),
)

DEPTH_TO_LENGTH: dict[str, int] = {"256k": 262144, "384k": 393216, "500k": 524288}
LENGTH_TO_DEPTH: dict[int, str] = {v: k for k, v in DEPTH_TO_LENGTH.items()}
_FIXTURE_RE = re.compile(r"^needles-(256k|384k|500k)-s(\d+)$")


def selected_prompts(level: str, cls: str) -> list[tuple[int, int]]:
    """Return ordered (context_length, seed) pairs in scope for `(level, cls)`."""
    if level == "full":
        return [(length, seed) for length in LENGTHS for seed in SEEDS]
    if cls == "reordered":
        return [(262144, 1), (524288, 1)]
    return [(262144, 1)]


def manifest_keys(level: str, cls: str) -> list[str]:
    """Return manifest keys required by check (c) for `(level, cls)`."""
    keys: list[str] = []
    for length, seed in selected_prompts(level, cls):
        keys.append(f"needles_{length}_s{seed}_ids")
        keys.append(f"needles_{length}_s{seed}_meta")
    return keys


def _parse_job_fixtures(job_spec: JobSpec) -> list[tuple[int, int]]:
    prompts: list[tuple[int, int]] = []
    for fid in job_spec.fixture_ids:
        m = _FIXTURE_RE.match(fid)
        if m:
            prompts.append((DEPTH_TO_LENGTH[m.group(1)], int(m.group(2))))
    if not prompts:
        raise RunError(f"job {job_spec.name!r} has no needles-* fixtures for check (c)")
    return prompts


def _tokens_sha256(token_ids: list[int]) -> str:
    raw = json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _retrieved_items(prompt_record: Mapping[str, Any]) -> list[str]:
    if isinstance(prompt_record.get("retrieved_items"), list):
        return sorted(str(x) for x in prompt_record["retrieved_items"])
    items: list[str] = []
    for fact in prompt_record.get("facts", ()):
        if fact.get("retrieved"):
            items.append(f"fact:{fact['key']}")
    for chain in prompt_record.get("chains", ()):
        if chain.get("retrieved"):
            items.append(f"chain:{chain['key']}")
    return sorted(items)


def _retrieved_facts(prompt_record: Mapping[str, Any]) -> list[str]:
    return [item for item in _retrieved_items(prompt_record) if item.startswith("fact:")]


def _retrieved_chains(prompt_record: Mapping[str, Any]) -> list[str]:
    return [item for item in _retrieved_items(prompt_record) if item.startswith("chain:")]


def _flatten_prompts(data: Mapping[str, Any] | None) -> dict[tuple[int, int], dict[str, Any]]:
    by_key: dict[tuple[int, int], dict[str, Any]] = {}
    if not data:
        return by_key
    for payload in data.values():
        if not isinstance(payload, Mapping):
            continue
        for entry in payload.get("prompts", ()):
            if not isinstance(entry, Mapping):
                continue
            key = (int(entry["context_length"]), int(entry["seed"]))
            by_key[key] = dict(entry)
    return by_key


def _has_think_end(tokens: Sequence[Token], think_end: str) -> bool:
    return any(t.special and t.text.endswith(think_end) for t in tokens)


def run_job_part(ctx: JobContext, job_spec: JobSpec, run: Run) -> dict[str, Any]:
    """Run one greedy generation per needle prompt in `job_spec` and score facts + two-hop chains."""
    model_data = models.by_id("qwen4")
    encoder = model_data.encoder()
    prompt_records: list[dict[str, Any]] = []

    for length, seed in _parse_job_fixtures(job_spec):
        ids_key = f"needles_{length}_s{seed}_ids"
        meta_key = f"needles_{length}_s{seed}_meta"
        if ids_key not in ctx.resolved_paths or meta_key not in ctx.resolved_paths:
            raise RunError(f"missing resolved manifest paths for {ids_key!r} / {meta_key!r}")

        segments = ids_file.read_ids(ctx.resolved_paths[ids_key])
        if "prompt" not in segments:
            raise RunError(f"{ctx.resolved_paths[ids_key]}: missing 'prompt' segment")
        prompt_ids = segments["prompt"]
        meta = json.loads(ctx.resolved_paths[meta_key].read_text(encoding="utf-8"))

        max_tokens = min(MAX_TOKENS, length - len(prompt_ids))
        if max_tokens <= 0:
            raise RunError(f"{ids_key}: prompt_tokens {len(prompt_ids)} >= context_length {length}")

        send_ids = fake_ids(prompt_ids) if ctx.fake else prompt_ids
        gen = run.engine.generate(tokens=send_ids, temperature=0, max_tokens=max_tokens, timeout=run.left())
        for _ in gen:
            pass
        if gen.final is not None:
            ctx.finals.append(gen.final)

        all_tokens: list[Token] = list(gen.tokens)
        finish_reason = (gen.final or {}).get("finish_reason")
        final_event = gen.final
        forced_think_close = False
        phase1_completion_tokens = len(gen.tokens)
        phase2_completion_tokens = 0

        if finish_reason == "length" and not _has_think_end(gen.tokens, model_data.think_end):
            remaining = length - len(prompt_ids) - len(gen.tokens) - len(THINK_CLOSE_TOKENS)
            if remaining > 0:
                close_ids = [tok_id for tok_id, _, _ in THINK_CLOSE_TOKENS]
                phase2_ids = [
                    *send_ids,
                    *(t.token for t in gen.tokens),
                    *(fake_ids(close_ids) if ctx.fake else close_ids),
                ]
                gen2 = run.engine.generate(
                    tokens=phase2_ids,
                    temperature=0,
                    max_tokens=min(FORCED_ANSWER_MAX_TOKENS, remaining),
                    timeout=run.left(),
                )
                for _ in gen2:
                    pass
                if gen2.final is not None:
                    ctx.finals.append(gen2.final)
                synthetic_close_tokens = [
                    Token(tok_id, text, 0.0, special) for tok_id, text, special in THINK_CLOSE_TOKENS
                ]
                all_tokens = [*gen.tokens, *synthetic_close_tokens, *gen2.tokens]
                finish_reason = (gen2.final or {}).get("finish_reason")
                final_event = gen2.final
                forced_think_close = True
                phase2_completion_tokens = len(gen2.tokens)

        evaluation = retrieval.evaluate_reply(all_tokens, meta["facts"], encoder, chains=meta.get("chains", ()))
        token_ids = [t.token for t in all_tokens]
        tok_sha = _tokens_sha256(token_ids)
        ttft_ms = gen.tokens[0].ms if gen.tokens else (gen.final or {}).get("timings", {}).get("prefill_ms")

        reply_payload = {
            "context_length": length,
            "depth": LENGTH_TO_DEPTH[length],
            "seed": seed,
            "parsed": evaluation["parsed"],
            "finish_reason": finish_reason,
            "forced_think_close": forced_think_close,
            "phase1_completion_tokens": phase1_completion_tokens,
            "phase2_completion_tokens": phase2_completion_tokens,
            "completion_tokens": len(token_ids),
            "ttft_ms": ttft_ms,
            "facts": evaluation["facts"],
            "chains": evaluation["chains"],
            "answer": evaluation["answer"],
            "reasoning": evaluation["reasoning"],
            "raw_text": evaluation["raw_text"],
            "tokens": token_ids,
            "tokens_sha256": tok_sha,
            "final": final_event,
        }
        report.write_text(
            ctx.job_dir / f"needles-{length}-s{seed}.reply.json",
            json.dumps(reply_payload, indent=1, sort_keys=True) + "\n",
        )

        record = {
            "context_length": length,
            "depth": LENGTH_TO_DEPTH[length],
            "seed": seed,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(token_ids),
            "finish_reason": finish_reason,
            "forced_think_close": forced_think_close,
            "parsed": evaluation["parsed"],
            "facts_retrieved": evaluation["retrieved"],
            "facts_total": evaluation["total"],
            "chains_retrieved": evaluation["chains_retrieved"],
            "chains_total": evaluation["chains_total"],
            "all_retrieved": evaluation["all_retrieved"],
            "facts": evaluation["facts"],
            "chains": evaluation["chains"],
            "retrieved_items": sorted(
                [f"fact:{f['key']}" for f in evaluation["facts"] if f["retrieved"]]
                + [f"chain:{c['key']}" for c in evaluation["chains"] if c["retrieved"]]
            ),
            "tokens": token_ids,
            "tokens_sha256": tok_sha,
        }
        prompt_records.append(record)

    return {"prompts": prompt_records}


def _budget_row(rule: str, depth: str, value: Any, bound: Any, passed: bool) -> dict[str, Any]:
    return {"rule": rule, "depth": depth, "value": value, "bound": bound, "pass": bool(passed)}


def evaluate(
    run_data: dict[str, Any],
    base_data: dict[str, Any] | None,
    level: str,
    cls: str,
) -> CheckResult:
    """Evaluate check (c) across exact, reordered, and numeric Change Classes."""
    run_by_key = _flatten_prompts(run_data)
    base_by_key = _flatten_prompts(base_data)
    expected = selected_prompts(level, cls)

    per_prompt_metrics: dict[str, dict[str, Any]] = {}
    total_facts_ret = 0
    total_facts = 0
    total_chains_ret = 0
    total_chains = 0
    for length, seed in expected:
        depth = LENGTH_TO_DEPTH[length]
        label = f"{depth}_s{seed}"
        rp = run_by_key.get((length, seed))
        if rp is None:
            per_prompt_metrics[label] = {"missing": True}
            continue
        f_ret = int(rp["facts_retrieved"])
        f_tot = int(rp["facts_total"])
        c_ret = int(rp["chains_retrieved"])
        c_tot = int(rp["chains_total"])
        total_facts_ret += f_ret
        total_facts += f_tot
        total_chains_ret += c_ret
        total_chains += c_tot
        per_prompt_metrics[label] = {
            "facts_retrieved": f_ret,
            "facts_total": f_tot,
            "chains_retrieved": c_ret,
            "chains_total": c_tot,
            "all_retrieved": bool(rp["all_retrieved"]),
            "parsed": bool(rp["parsed"]),
            "completion_tokens": int(rp["completion_tokens"]),
        }

    metrics: dict[str, Any] = {
        "prompts": len(expected),
        "facts_retrieved": total_facts_ret,
        "facts_total": total_facts,
        "chains_retrieved": total_chains_ret,
        "chains_total": total_chains,
        "by_prompt": per_prompt_metrics,
    }

    exact_digests: dict[str, Any] = {}
    reordered_data: dict[str, Any] = {}
    numeric_data: dict[str, Any] = {}
    budget: list[dict[str, Any]] = []

    if cls == "exact":
        for length, seed in expected:
            depth = LENGTH_TO_DEPTH[length]
            label = f"{depth}_s{seed}"
            rp = run_by_key.get((length, seed))
            bp = base_by_key.get((length, seed))
            run_sha = None if rp is None else rp.get("tokens_sha256")
            base_sha = None if bp is None else bp.get("tokens_sha256")
            exact_digests[label] = {"run": run_sha, "baseline": base_sha, "depth": depth}

    elif cls == "reordered":
        for length, seed in expected:
            depth = LENGTH_TO_DEPTH[length]
            label = f"{depth}_s{seed}"
            rp = run_by_key.get((length, seed))
            bp = base_by_key.get((length, seed))
            is_smoke_500k = (length, seed) == (524288, 1)
            if rp is None or bp is None:
                rule = "reordered.c.smoke_500k_needles" if is_smoke_500k else f"reordered.c.needles_{depth}_s{seed}"
                reason = "missing baseline" if bp is None else "missing run"
                budget.append(_budget_row(rule, depth, reason, "== 0", False))
                continue
            base_facts = _retrieved_facts(bp)
            run_facts = _retrieved_facts(rp)
            missed_facts = sorted(set(base_facts) - set(run_facts))
            base_chains = _retrieved_chains(bp)
            run_chains = _retrieved_chains(rp)
            missed_chains = sorted(set(base_chains) - set(run_chains))
            per_prompt_metrics[label]["missed_chains"] = missed_chains
            if is_smoke_500k:
                reordered_data["smoke_500k"] = {
                    "baseline_retrieved": base_facts,
                    "run_retrieved": run_facts,
                    "missed": missed_facts,
                    "missed_baseline_needles": len(missed_facts),
                    "baseline_chains": base_chains,
                    "run_chains": run_chains,
                    "missed_chains": missed_chains,
                }
            else:
                budget.append(
                    _budget_row(
                        f"reordered.c.needles_{depth}_s{seed}",
                        depth,
                        len(missed_facts),
                        "== 0",
                        len(missed_facts) == 0,
                    )
                )

    else:  # numeric
        needles_rows: list[dict[str, Any]] = []
        for length, seed in expected:
            depth = LENGTH_TO_DEPTH[length]
            rp = run_by_key.get((length, seed))
            bp = base_by_key.get((length, seed))
            if rp is None or bp is None:
                reason = "missing baseline" if bp is None else "missing run"
                budget.append(_budget_row(f"numeric.c.needles_s{seed}", depth, reason, "== 0", False))
                continue
            base_items = _retrieved_items(bp)
            run_items = _retrieved_items(rp)
            missed = sorted(set(base_items) - set(run_items))
            needles_rows.append(
                {
                    "depth": depth,
                    "seed": seed,
                    "baseline_retrieved": base_items,
                    "run_retrieved": run_items,
                    "missed": missed,
                    "missed_baseline_needles": len(missed),
                }
            )
        if needles_rows:
            numeric_data["needles"] = needles_rows

    return CheckResult(
        check_id=CHECK_ID,
        metrics=metrics,
        budget=budget,
        exact_digests=exact_digests,
        reordered_data=reordered_data,
        numeric_data=numeric_data,
    )
