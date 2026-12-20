# SPDX-License-Identifier: Apache-2.0
"""A final event's streaming counters as 21 flat fields (docs/PERF.md § Telemetry): Hot, Host and Offline pick rates
for the request and per phase, SSD bytes per token, demand read and queue means, stall times. Each value is a float, or
None when an input field is absent (an older build) or the divisor is 0."""

import numpy as np

PICKS = ("hot", "host", "offline")
CLASSES = ("demand", "promotion", "prefetch")
PHASES = ("decode", "prefill")  # decode first, as the tables show them
FIELDS = (
    *(f"{p}_rate" for p in PICKS),
    *(
        name
        for phase in PHASES
        for name in (
            *(f"{phase}_{p}_rate" for p in PICKS),
            *(f"{phase}_ssd_{c}_bytes_per_token" for c in CLASSES),
            f"{phase}_demand_read_ms_mean",
            f"{phase}_demand_queue_ms_mean",
        )
    ),
    "decode_stall_ms_per_step",
    "prefill_stall_ms",
)
# The rate fields and their (numerator, divisor) paths in a final: what pooled() sums.
RATES = {
    **{f"{p}_rate": (("stats", f"{p}_picks"), ("stats", "routed_picks")) for p in PICKS},
    **{
        f"{phase}_{p}_rate": (
            ("timings", "breakdown", phase, f"{p}_picks"),
            ("timings", "breakdown", phase, "routed_picks"),
        )
        for phase in PHASES
        for p in PICKS
    },
}


def _get(d: dict, path: tuple):
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return None
        d = d[key]
    return d


def _ratio(num, div) -> float | None:
    return None if num is None or div is None or div == 0 else float(num / div)


def telemetry(final: dict) -> dict:
    """The 21 FIELDS of one final event, in order; a missing key at any level gives None."""
    t = {k: _ratio(_get(final, n), _get(final, d)) for k, (n, d) in RATES.items()}
    out = {k: t.get(k) for k in FIELDS}
    for phase in PHASES:
        bd = ("timings", "breakdown", phase)
        tokens = _get(final, (*bd, "steps")) if phase == "decode" else _get(final, ("prompt_tokens",))
        for c in CLASSES:
            out[f"{phase}_ssd_{c}_bytes_per_token"] = _ratio(_get(final, (*bd, f"ssd_{c}_bytes")), tokens)
        reads = _get(final, (*bd, "demand_reads"))
        out[f"{phase}_demand_read_ms_mean"] = _ratio(_get(final, (*bd, "demand_read_ms")), reads)
        out[f"{phase}_demand_queue_ms_mean"] = _ratio(_get(final, (*bd, "demand_queue_ms")), reads)
    dec = ("timings", "breakdown", "decode")
    out["decode_stall_ms_per_step"] = _ratio(_get(final, (*dec, "stall_ms")), _get(final, (*dec, "steps")))
    stall = _get(final, ("timings", "breakdown", "prefill", "stall_ms"))
    out["prefill_stall_ms"] = None if stall is None else float(stall)
    return out


def median(rows: list[dict]) -> dict:
    """Per field the median over the rows; None if any row's is None."""
    out = {}
    for k in FIELDS:
        values = [r[k] for r in rows]
        out[k] = None if any(v is None for v in values) else float(np.median(values))
    return out


def pooled(finals: list[dict]) -> dict:
    """The rate fields from the finals' summed picks (None if any final lacks a field or no pick was routed), every
    other field the median of the per-final values."""
    out = median([telemetry(f) for f in finals])
    for k, (n, d) in RATES.items():
        nums, divs = [_get(f, n) for f in finals], [_get(f, d) for f in finals]
        out[k] = None if any(v is None for v in (*nums, *divs)) else _ratio(sum(nums), sum(divs))
    return out


def fmt(field: str, value: float | None) -> str:
    """A field's value with its unit: rates in %, bytes per token in MB (10^6 B), the rest in ms; None as n/a."""
    if field not in FIELDS:
        raise ValueError(f"{field!r} is not a telemetry field")
    if value is None:
        return "n/a"
    if field.endswith("_rate"):
        return f"{100 * value:.1f}%"
    if field.endswith("_bytes_per_token"):
        return f"{value / 1e6:.1f} MB"
    return f"{value:.2f} ms"


def table(columns: list[tuple[str, dict]]) -> list[str]:
    """A markdown table: one row per field, one column per (name, telemetry dict)."""
    return [
        "| field | " + " | ".join(name for name, _ in columns) + " |",
        "|---|" + "---|" * len(columns),
        *(f"| {k} | " + " | ".join(fmt(k, t[k]) for _, t in columns) + " |" for k in FIELDS),
    ]


COUNTER_FIELDS = ("replays", "readbacks", "writes", "write_bytes", "readback_bytes", "resident_layers", "fast_layers")
DEVICE_MEMORY_FIELDS = (
    "weights",
    "drafter_weights",
    "kv",
    "kv_tile",
    "kv_session",
    "kv_shared",
    "activations",
    "drafter_fill",
    "sweep_store",
    "trace_region",
    "trace_used",
    "cache_bytes",
    "cache_slots",
    "free_dram",
    "largest_free_dram_block",
)


def step_counters(final: dict, phase: str = "decode") -> dict:
    """Per-step means of COUNTER_FIELDS from final.timings.breakdown[phase]; None when absent or steps == 0."""
    bd = ("timings", "breakdown", phase)
    steps = _get(final, (*bd, "steps"))
    out: dict[str, float | None] = {}
    for k in COUNTER_FIELDS:
        v = _get(final, (*bd, k))
        if k in ("resident_layers", "fast_layers"):
            out[k] = None if v is None or not steps else float(v)
        else:
            out[k] = _ratio(v, steps)
    return out


def counters_median(rows: list[dict]) -> dict:
    """Per counter field the median over the rows; None if any row's is None."""
    out = {}
    for k in COUNTER_FIELDS:
        values = [r[k] for r in rows]
        out[k] = None if not values or any(v is None for v in values) else float(np.median(values))
    return out


def counters_pooled(finals: list[dict], phase: str = "decode") -> dict:
    """Median of per-final step_counters over finals."""
    return counters_median([step_counters(f, phase) for f in finals])


def device_memory(events: list[dict]) -> dict | None:
    """The last `device_memory` diag payload from an engine's stderr events; None when absent."""
    diags = [e["device_memory"] for e in events if isinstance(e.get("device_memory"), dict)]
    return dict(diags[-1]) if diags else None


def fmt_counter(field: str, value: float | int | None) -> str:
    if value is None:
        return "n/a"
    if field in ("write_bytes", "readback_bytes"):
        return f"{value / 1024:.1f} KiB"
    if field == "cache_slots":
        return f"{int(value)}"
    if field in DEVICE_MEMORY_FIELDS:
        return f"{value / (1024 * 1024):.1f} MiB"
    return f"{value:.2f}"


def counters_table(
    columns: list[tuple[str, dict]], mem_columns: list[tuple[str, dict | None]] | None = None
) -> list[str]:
    """A markdown table of per-step counters and (when present) device_memory fields."""
    lines = [
        "| counter | " + " | ".join(name for name, _ in columns) + " |",
        "|---|" + "---|" * len(columns),
        *(f"| {k} | " + " | ".join(fmt_counter(k, c.get(k)) for _, c in columns) + " |" for k in COUNTER_FIELDS),
    ]
    if mem_columns and any(m is not None for _, m in mem_columns):
        keys = [k for k in DEVICE_MEMORY_FIELDS if any(m is not None and k in m for _, m in mem_columns)]
        for k in keys:
            vals = [fmt_counter(k, None if m is None else m.get(k)) for _, m in mem_columns]
            lines.append(f"| {k} | " + " | ".join(vals) + " |")
    return lines
