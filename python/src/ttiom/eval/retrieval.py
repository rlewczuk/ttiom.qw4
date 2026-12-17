# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval retrieval: planted-fact retrieval at long context in Reproducible Mode."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from ttiom.client import Token
from ttiom.eval.report import write_report, write_text
from ttiom.eval.runs import Session, fake_ids
from ttiom.models import ChatEncoder
from ttiom.quality import ids

NAME = "retrieval"
MAX_TOKENS = 8192


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sample",
        metavar="DIR",
        type=Path,
        required=True,
        help="retrieval sample directory containing sample.json and prompt.ids.json",
    )


def evaluate_reply(
    tokens: Sequence[Token],
    facts: Sequence[dict],
    encoder: ChatEncoder,
    chains: Sequence[dict] | None = None,
) -> dict:
    """Parse `tokens` as a thinking assistant turn and check each planted fact (and optional chains)."""
    parsed = encoder.parse(tokens, thinking=True)
    raw_text = "".join(t.text for t in tokens)
    content = None if parsed is None else parsed["content"]
    reasoning = None if parsed is None else parsed["reasoning_content"]
    fact_results = []
    for fact in facts:
        val = fact["value"]
        entry = {
            "key": fact["key"],
            "value": val,
            "token_position": fact["token_position"],
            "depth": fact["depth"],
            "retrieved": content is not None and val in content,
            "in_reasoning": reasoning is not None and val in reasoning,
        }
        if "style" in fact:
            entry["style"] = fact["style"]
        fact_results.append(entry)
    retrieved = sum(1 for f in fact_results if f["retrieved"])
    result = {
        "parsed": parsed is not None,
        "facts": fact_results,
        "retrieved": retrieved,
        "total": len(fact_results),
        "all_retrieved": bool(fact_results) and retrieved == len(fact_results),
        "answer": content,
        "reasoning": reasoning,
        "raw_text": raw_text,
    }
    if chains is not None:
        chain_results = []
        for chain in chains:
            val = chain["value"]
            entry = {
                "key": chain["key"],
                "value": val,
                "retrieved": content is not None and val in content,
                "in_reasoning": reasoning is not None and val in reasoning,
            }
            for field in ("hop1_key", "hop1_depth", "hop2_key", "hop2_depth"):
                if field in chain:
                    entry[field] = chain[field]
            chain_results.append(entry)
        chains_retrieved = sum(1 for c in chain_results if c["retrieved"])
        result["chains"] = chain_results
        result["chains_retrieved"] = chains_retrieved
        result["chains_total"] = len(chain_results)
        result["all_retrieved"] = (
            bool(fact_results or chain_results)
            and retrieved == len(fact_results)
            and chains_retrieved == len(chain_results)
        )
    return result


def _load_sample(sample_dir: Path) -> tuple[dict, list[int]]:
    sample = json.loads((sample_dir / "sample.json").read_text(encoding="utf-8"))
    segments = ids.read_ids(sample_dir / "prompt.ids.json")
    if "prompt" not in segments:
        raise ValueError(f"{sample_dir / 'prompt.ids.json'}: missing 'prompt' segment")
    prompt_ids = segments["prompt"]
    context_length = int(sample["context_length"])
    if len(prompt_ids) != int(sample["prompt_tokens"]):
        raise ValueError(
            f"{sample_dir}: prompt.ids.json has {len(prompt_ids)} ids, sample.json says {sample['prompt_tokens']}"
        )
    if not (0 < len(prompt_ids) < context_length):
        raise ValueError(f"{sample_dir}: prompt_tokens {len(prompt_ids)} not in (0, {context_length})")
    return sample, prompt_ids


def _summary_table(results: dict) -> list[str]:
    ttft = "n/a" if results["ttft_ms"] is None else f"{results['ttft_ms']:.1f} ms"
    lines = [
        f"- context_length {results['context_length']}, prompt {results['prompt_tokens']} tokens "
        f"({results['fill_share']:.2%}), retrieved {results['retrieved']}/{results['total']}, "
        f"completion {results['completion_tokens']} tokens, finish_reason {results['finish_reason']}, "
        f"TTFT {ttft}, parsed {'yes' if results['parsed'] else 'NO'}",
        "",
        "| key | depth | retrieved | in reasoning |",
        "|---|---|---|---|",
    ]
    for f in results["facts"]:
        lines.append(
            f"| {f['key']} | {f['depth']:.2%} | {'yes' if f['retrieved'] else 'NO'} | "
            f"{'yes' if f['in_reasoning'] else 'no'} |"
        )
    lines.append("")
    lines.append("## Answer")
    lines.append("")
    if results["parsed"]:
        lines.append(results["answer"] or "(empty)")
    else:
        lines.append("(unparsed reply; see retrieval/reply.json)")
    return lines


def run(args: argparse.Namespace) -> int:
    sample, prompt_ids = _load_sample(args.sample)
    context_length = int(sample["context_length"])
    max_tokens = min(MAX_TOKENS, context_length - len(prompt_ids))
    session = Session("retrieval", args)
    keys = (("context_length", context_length), ("reproducible", True))

    with session.engine(NAME, keys) as r:
        send_ids = fake_ids(prompt_ids) if args.fake else prompt_ids
        gen = r.engine.generate(tokens=send_ids, temperature=0, max_tokens=max_tokens, timeout=r.left())
        for _ in gen:
            pass
        config = r.engine.config["config"]
        encoder = session.model.encoder()

    evaluation = evaluate_reply(gen.tokens, sample["facts"], encoder)
    ttft_ms = gen.tokens[0].ms if gen.tokens else (gen.final or {}).get("timings", {}).get("prefill_ms")
    finish_reason = (gen.final or {}).get("finish_reason")
    completion_tokens = len(gen.tokens)

    reply_payload = {
        "parsed": evaluation["parsed"],
        "finish_reason": finish_reason,
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft_ms,
        "facts": evaluation["facts"],
        "answer": evaluation["answer"],
        "reasoning": evaluation["reasoning"],
        "raw_text": evaluation["raw_text"],
        "tokens": [t.token for t in gen.tokens],
        "final": gen.final,
    }
    write_text(session.out / NAME / "reply.json", json.dumps(reply_payload, indent=1) + "\n")

    fill_share = len(prompt_ids) / context_length
    results = {
        "context_length": context_length,
        "prompt_tokens": len(prompt_ids),
        "fill_share": fill_share,
        "facts": evaluation["facts"],
        "retrieved": evaluation["retrieved"],
        "total": evaluation["total"],
        "all_retrieved": evaluation["all_retrieved"],
        "parsed": evaluation["parsed"],
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "ttft_ms": ttft_ms,
        "answer": evaluation["answer"],
    }
    headline = {
        "context_length": context_length,
        "prompt_tokens": len(prompt_ids),
        "fill_share": round(fill_share, 4),
        "retrieved": evaluation["retrieved"],
        "total": evaluation["total"],
        "all_retrieved": evaluation["all_retrieved"],
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "ttft_ms": None if ttft_ms is None else round(ttft_ms, 1),
    }
    write_report(
        session,
        [{"name": NAME, "config": config, "results": results}],
        headline,
        _summary_table(results),
        extra={"sample": str(args.sample)},
    )
    print(
        f"L={context_length}: retrieved {evaluation['retrieved']}/{evaluation['total']} "
        f"(completion {completion_tokens}, finish_reason={finish_reason})"
    )
    print(f"wrote {session.out}")
    return 0
