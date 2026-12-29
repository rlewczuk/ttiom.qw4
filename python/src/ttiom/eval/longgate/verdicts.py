# SPDX-License-Identifier: Apache-2.0
"""Change Class verdict rules (exact, reordered, numeric) for ttiom-eval longgate."""

import math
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


def _missed_needles(entry: dict[str, Any], *, ignore_chains: bool = False) -> int:
    if "missed_baseline_needles" in entry:
        return int(entry["missed_baseline_needles"])
    if "missed" in entry:
        val = entry["missed"]
        if isinstance(val, (list, tuple, set)):
            items = [str(x) for x in val]
            if ignore_chains:
                items = [x for x in items if not x.startswith("chain:")]
            return len(items)
        return int(val)
    base = {str(x) for x in entry.get("baseline_retrieved", ())}
    run = {str(x) for x in entry.get("run_retrieved", ())}
    if ignore_chains:
        base = {x for x in base if not x.startswith("chain:")}
        run = {x for x in run if not x.startswith("chain:")}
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


def _eval_drift_budget(
    prefix: str,
    numeric_data: dict[str, Any],
    r_by_depth_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    r_map = {**numeric_data.get("r_by_depth", {}), **r_by_depth_meta}
    for depth, val in sorted(numeric_data.get("drift_by_depth", {}).items()):
        if str(depth) not in NUMERIC_DRIFT_BUDGET_DEPTHS:
            continue
        v = float(val)
        r_val = r_map.get(str(depth))
        if r_val is None:
            rows.append(_row(f"{prefix}.b.drift_kl", str(depth), v, "missing R", False))
        else:
            limit = NUMERIC_DRIFT_R_MULTIPLIER * float(r_val)
            rows.append(_row(f"{prefix}.b.drift_kl", str(depth), v, f"<= {limit:.6g} (2*R)", v <= limit))
    return rows


def _eval_agent_budget(prefix: str, numeric_data: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for depth, metrics in sorted(numeric_data.get("by_depth", {}).items()):
        if "schema_validity" in metrics:
            sv = float(metrics["schema_validity"])
            rows.append(
                _row(
                    f"{prefix}.d.schema_validity",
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
                    f"{prefix}.d.tool_arg_match_delta_pp",
                    str(depth),
                    tam,
                    f">= {NUMERIC_AGENT_TOOL_ARG_DELTA_MIN}",
                    tam >= NUMERIC_AGENT_TOOL_ARG_DELTA_MIN,
                )
            )
        # call_token_kl is reported, never budgeted.
    return rows


def _eval_probe_self_check(prefix: str, res: CheckResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    qsa_self = (
        res.numeric_data["qsa_self_check"]
        if "qsa_self_check" in res.numeric_data
        else (res.reordered_data.get("qsa_self_check", {}) if prefix == "reordered" else {})
    )
    for depth, ok in sorted(qsa_self.items()):
        passed = bool(ok)
        rows.append(_row(f"{prefix}.e.qsa_self_check", str(depth), passed, "== true", passed))
    return rows


def _eval_reordered(
    check_results: dict[str, CheckResult],
    baseline_meta: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    r_by_depth_meta = (baseline_meta or {}).get("r_by_depth", {})

    for cid in sorted(check_results):
        res = check_results[cid]
        data = res.reordered_data

        # Check (e) drift and router/QSA flip counts are reported, never budgeted in reordered mode;
        # the exact host top-512 self-check is still enforced.
        if cid == "e":
            rows.extend(_eval_probe_self_check("reordered", res))
            continue

        if cid == "a":
            for depth, metrics in sorted(data.get("paired_cis", {}).items()):
                for metric in ("kl", "top1", "conf_top1"):
                    if metric not in metrics:
                        continue
                    lo, hi = metrics[metric]
                    lo_f, hi_f = float(lo), float(hi)
                    non_nan = not (math.isnan(lo_f) or math.isnan(hi_f))
                    if metric == "kl":
                        passed = non_nan and lo_f <= 0.0
                        bound = "<= 0 (no degradation)"
                    else:
                        passed = non_nan and hi_f >= 0.0
                        bound = ">= 0 (no degradation)"
                    rows.append(_row(f"reordered.a.{metric}_ci95_no_degradation", str(depth), [lo, hi], bound, passed))

        elif cid == "b":
            rows.extend(_eval_drift_budget("reordered", res.numeric_data, r_by_depth_meta))

        elif cid == "c" and "smoke_500k" in data:
            missed = _missed_needles(data["smoke_500k"], ignore_chains=True)
            rows.append(_row("reordered.c.smoke_500k_needles", "500k", missed, "== 0", missed == 0))

        elif cid == "d":
            rows.extend(_eval_agent_budget("reordered", res.numeric_data))

        for b_row in res.budget:
            if "call_token_kl" in str(b_row.get("rule", "")):
                continue
            rows.append(b_row)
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
            rows.extend(_eval_probe_self_check("numeric", res))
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
            rows.extend(_eval_drift_budget("numeric", data, r_by_depth_meta))

        elif cid == "c":
            for entry in data.get("needles", ()):
                depth = str(entry["depth"])
                seed = entry["seed"]
                missed = _missed_needles(entry)
                rows.append(_row(f"numeric.c.needles_s{seed}", depth, missed, "== 0", missed == 0))

        elif cid == "d":
            rows.extend(_eval_agent_budget("numeric", data))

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
        rows = _eval_reordered(check_results, baseline_meta)
    else:
        rows = _eval_numeric(check_results, baseline_meta)
    has_budgeted = (
        any(cid != "e" for cid in check_results) if change_class in ("numeric", "reordered") else bool(check_results)
    )
    if not rows and has_budgeted:
        rows.append(_row(f"{change_class}.empty", "all", 0, ">= 1 budget row", False))
    verdict = "pass" if all(r.get("pass", False) for r in rows) else "fail"
    return verdict, rows
