# SPDX-License-Identifier: Apache-2.0
"""Pure speculation-stats pooling and formatting from engine final events (docs/ENGINE-JSONL.md § stdout)."""

from collections.abc import Iterable

FIELDS = (
    "k",
    "drafted",
    "accepted",
    "acceptance",
    "acceptance_per_position",
    "mean_accepted_length",
    "verify_windows",
)

NULL_SPEC: dict = dict.fromkeys(FIELDS)


def pool(finals: Iterable[dict]) -> dict:
    """Pool final['stats']['spec'] across finals into the seven-field spec record.

    Returns NULL_SPEC (all fields None) when no final carries stats.spec (e.g. a build before ENGINE-SPEC).
    """
    entries = []
    for final in finals:
        if not isinstance(final, dict):
            continue
        stats = final.get("stats")
        if isinstance(stats, dict) and isinstance(stats.get("spec"), dict):
            entries.append(stats["spec"])
    if not entries:
        return dict(NULL_SPEC)

    k = max(int(s.get("draft_length", 0)) for s in entries)
    windows = sum(int(s.get("windows", 0)) for s in entries)
    drafted = sum(int(s.get("drafted", 0)) for s in entries)
    accepted = sum(int(s.get("accepted", 0)) for s in entries)

    per_pos: list[float | None] = []
    for i in range(k):
        d_i = sum(int(s["drafted_at"][i]) for s in entries if i < len(s.get("drafted_at") or ()))
        a_i = sum(int(s["accepted_at"][i]) for s in entries if i < len(s.get("accepted_at") or ()))
        per_pos.append(a_i / d_i if d_i > 0 else None)

    if windows > 0:
        total_emitted = sum(
            (
                float(s["mean_accepted_length"]) * int(s.get("windows", 0))
                if s.get("mean_accepted_length") is not None
                else int(s.get("accepted", 0)) + int(s.get("windows", 0))
            )
            for s in entries
        )
        mean_accepted_length = total_emitted / windows
    else:
        mean_accepted_length = None

    return {
        "k": k,
        "drafted": drafted,
        "accepted": accepted,
        "acceptance": accepted / drafted if drafted > 0 else None,
        "acceptance_per_position": per_pos,
        "mean_accepted_length": mean_accepted_length,
        "verify_windows": windows,
    }


def format_summary(s: dict | None) -> str:
    """One-line summary of a spec record for summary.md."""
    if not s or s.get("k") is None:
        return "n/a"
    acc = "n/a" if s["acceptance"] is None else f"{s['acceptance']:.1%}"
    mal = "n/a" if s["mean_accepted_length"] is None else f"{s['mean_accepted_length']:.2f}"
    per_pos = s.get("acceptance_per_position") or []
    pos_str = ", ".join("n/a" if p is None else f"{p:.1%}" for p in per_pos)
    parts = [
        f"k={s['k']}",
        f"accepted {s['accepted']}/{s['drafted']} ({acc})",
        f"mean accepted length {mal}",
        f"windows {s['verify_windows']}",
    ]
    if pos_str:
        parts.append(f"per position [{pos_str}]")
    return ", ".join(parts)
