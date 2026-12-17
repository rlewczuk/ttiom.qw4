# SPDX-License-Identifier: Apache-2.0
"""Change Class verdict rules (exact, reordered, numeric) for ttiom-eval longgate."""

from typing import Any

from ttiom.eval.longgate import CheckResult

CHANGE_CLASSES: tuple[str, ...] = ("exact", "reordered", "numeric")

REORDERED_TOP2_MARGIN = 1e-3
NUMERIC_KL_RATIO_MAX = 1.25
NUMERIC_TOP1_DELTA_MIN = -0.5
NUMERIC_CONF_TOP1_DELTA_MIN = -0.2
NUMERIC_PPL_DELTA_PCT_MAX = 1.0
NUMERIC_AGENT_SCHEMA_VALIDITY_MIN = 1.0
NUMERIC_AGENT_TOOL_ARG_DELTA_MIN = -2.0
NUMERIC_DRIFT_R_MULTIPLIER = 2.0
NUMERIC_DRIFT_BUDGET_DEPTHS: tuple[str, ...] = ("256k", "384k", "500k")


def _row(rule: str, depth: str, value: Any, bound: Any, passed: bool) -> dict[str, Any]:
    return {"rule": rule, "depth": depth, "value": value, "bound": bound, "pass": bool(passed)}


def _missed_needles(entry: dict[str, Any]) -> int:
    if "missed_baseline_needles" in entry:
        return int(entry["missed_baseline_needles"])
    if "missed" in entry:
        val = entry["missed"]
        return len(val) if isinstance(val, (list, tuple, set)) else int(val)
    base = set(entry.get("baseline_retrieved", ()))
    run = set(entry.get("run_retrieved", ()))
    return len(base - run)


def _eval_exact(
    check_results: dict[str, CheckResult],
    baseline_meta: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base_digests = (baseline_meta or {}).get("exact_digests", {})
    for cid in sorted(check_results):
        res = check_results[cid]
        for key in sorted(res.exact_digests):
            entry = res.exact_digests[key]
            if isinstance(entry, dict) and "run" in entry and "baseline" in entry:
                run_val = entry["run"]
                base_val = entry["baseline"]
                depth = str(entry.get("depth", "all"))
                passed = run_val is not None and base_val is not None and run_val == base_val
            elif isinstance(entry, dict) and "equal" in entry:
                run_val = entry.get("run", entry["equal"])
                base_val = entry.get("baseline", True)
                depth = str(entry.get("depth", "all"))
                passed = bool(entry["equal"])
            else:
                run_val = entry
                base_val = base_digests.get(cid, {}).get(key)
                depth = "all"
                passed = run_val is not None and base_val is not None and run_val == base_val
            rows.append(_row(f"exact.{cid}.{key}", depth, run_val, base_val, passed))
        rows.extend(res.budget)
    return rows


def _eval_reordered(check_results: dict[str, CheckResult]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cid in sorted(check_results):
        res = check_results[cid]
        data = res.reordered_data

        if cid == "a":
            for depth, metrics in sorted(data.get("paired_cis", {}).items()):
                for metric in ("kl", "top1", "conf_top1"):
                    if metric not in metrics:
                        continue
                    lo, hi = metrics[metric]
                    passed = float(lo) <= 0.0 <= float(hi)
                    rows.append(
                        _row(f"reordered.a.{metric}_ci95_contains_0", str(depth), [lo, hi], "contains 0", passed)
                    )

        for seq in data.get("decoded_sequences", ()):
            name = str(seq["name"])
            depth = str(seq.get("depth", "all"))
            equal = bool(seq.get("equal", False))
            margin = seq.get("first_diverge_margin")
            if equal:
                passed = True
                val: Any = 0.0
            else:
                passed = margin is not None and float(margin) < REORDERED_TOP2_MARGIN
                val = margin
            rows.append(
                _row(f"reordered.{cid}.decode_near_tie.{name}", depth, val, f"< {REORDERED_TOP2_MARGIN}", passed)
            )

        if cid == "c" and "smoke_500k" in data:
            missed = _missed_needles(data["smoke_500k"])
            rows.append(_row("reordered.c.smoke_500k_needles", "500k", missed, "== 0", missed == 0))

        if cid == "e":
            for field in ("router_non_near_tie_flips", "qsa_non_near_tie_flips"):
                if field not in data:
                    continue
                val = data[field]
                if isinstance(val, dict):
                    for depth, count in sorted(val.items()):
                        c = int(count)
                        rows.append(_row(f"reordered.e.{field}", str(depth), c, "== 0", c == 0))
                else:
                    c = int(val)
                    rows.append(_row(f"reordered.e.{field}", "all", c, "== 0", c == 0))

        rows.extend(res.budget)
    return rows


def _eval_numeric(
    check_results: dict[str, CheckResult],
    baseline_meta: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    r_by_depth_meta = (baseline_meta or {}).get("r_by_depth", {})

    for cid in sorted(check_results):
        res = check_results[cid]
        data = res.numeric_data

        # Check (e) drift metrics are reported, never budgeted in numeric mode;
        # the exact host top-512 self-check is still enforced.
        if cid == "e":
            for depth, ok in sorted(data.get("qsa_self_check", {}).items()):
                passed = bool(ok)
                rows.append(_row("numeric.e.qsa_self_check", str(depth), passed, "== true", passed))
            continue

        if cid == "a":
            for scope, val in sorted(data.get("kl_ratio", {}).items()):
                v = float(val)
                rows.append(
                    _row(
                        "numeric.a.masked_kl_ratio",
                        str(scope),
                        v,
                        f"<= {NUMERIC_KL_RATIO_MAX}",
                        v <= NUMERIC_KL_RATIO_MAX,
                    )
                )
            for scope, val in sorted(data.get("top1_delta_pp", {}).items()):
                v = float(val)
                rows.append(
                    _row(
                        "numeric.a.top1_delta_pp",
                        str(scope),
                        v,
                        f">= {NUMERIC_TOP1_DELTA_MIN}",
                        v >= NUMERIC_TOP1_DELTA_MIN,
                    )
                )
            for scope, val in sorted(data.get("conf_top1_delta_pp", {}).items()):
                v = float(val)
                rows.append(
                    _row(
                        "numeric.a.conf_top1_delta_pp",
                        str(scope),
                        v,
                        f">= {NUMERIC_CONF_TOP1_DELTA_MIN}",
                        v >= NUMERIC_CONF_TOP1_DELTA_MIN,
                    )
                )
            for scope, val in sorted(data.get("ppl_delta_pct", {}).items()):
                v = float(val)
                rows.append(
                    _row(
                        "numeric.a.ppl_delta_pct",
                        str(scope),
                        v,
                        f"<= {NUMERIC_PPL_DELTA_PCT_MAX}",
                        v <= NUMERIC_PPL_DELTA_PCT_MAX,
                    )
                )

        elif cid == "b":
            r_map = {**data.get("r_by_depth", {}), **r_by_depth_meta}
            for depth, val in sorted(data.get("drift_by_depth", {}).items()):
                if str(depth) not in NUMERIC_DRIFT_BUDGET_DEPTHS:
                    continue
                v = float(val)
                r_val = r_map.get(str(depth))
                if r_val is None:
                    rows.append(_row("numeric.b.drift_kl", str(depth), v, "missing R", False))
                else:
                    limit = NUMERIC_DRIFT_R_MULTIPLIER * float(r_val)
                    rows.append(_row("numeric.b.drift_kl", str(depth), v, f"<= {limit:.6g} (2*R)", v <= limit))

        elif cid == "c":
            for entry in data.get("needles", ()):
                depth = str(entry["depth"])
                seed = entry["seed"]
                missed = _missed_needles(entry)
                rows.append(_row(f"numeric.c.needles_s{seed}", depth, missed, "== 0", missed == 0))

        elif cid == "d":
            for depth, metrics in sorted(data.get("by_depth", {}).items()):
                if "schema_validity" in metrics:
                    sv = float(metrics["schema_validity"])
                    rows.append(
                        _row(
                            "numeric.d.schema_validity",
                            str(depth),
                            sv,
                            f"== {NUMERIC_AGENT_SCHEMA_VALIDITY_MIN}",
                            sv >= NUMERIC_AGENT_SCHEMA_VALIDITY_MIN,
                        )
                    )
                if "tool_arg_match_delta_pp" in metrics:
                    tam = float(metrics["tool_arg_match_delta_pp"])
                    rows.append(
                        _row(
                            "numeric.d.tool_arg_match_delta_pp",
                            str(depth),
                            tam,
                            f">= {NUMERIC_AGENT_TOOL_ARG_DELTA_MIN}",
                            tam >= NUMERIC_AGENT_TOOL_ARG_DELTA_MIN,
                        )
                    )
                # call_token_kl is reported, never budgeted.

        # Append any plugin-emitted budget rows, filtering out unbudgeted call_token_kl.
        for b_row in res.budget:
            if "call_token_kl" in str(b_row.get("rule", "")):
                continue
            rows.append(b_row)

    return rows


def evaluate_verdict(
    change_class: str,
    check_results: dict[str, CheckResult],
    baseline_meta: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Evaluate Change Class verdict rules across check results.

    Returns (verdict, budget_rows) where verdict is "pass" or "fail".
    """
    if change_class not in CHANGE_CLASSES:
        raise ValueError(f"Unknown change class {change_class!r}; expected one of {', '.join(CHANGE_CLASSES)}")
    if change_class == "exact":
        rows = _eval_exact(check_results, baseline_meta)
    elif change_class == "reordered":
        rows = _eval_reordered(check_results)
    else:
        rows = _eval_numeric(check_results, baseline_meta)
    has_budgeted = any(cid != "e" for cid in check_results) if change_class == "numeric" else bool(check_results)
    if not rows and has_budgeted:
        rows.append(_row(f"{change_class}.empty", "all", 0, ">= 1 budget row", False))
    verdict = "pass" if all(r.get("pass", False) for r in rows) else "fail"
    return verdict, rows
