# SPDX-License-Identifier: Apache-2.0
"""Section reader for docs/formats.md (local copy for python/tests/deepseek/convert/)."""

import re
from pathlib import Path

FORMATS_MD = Path(__file__).resolve().parents[4] / "docs" / "formats.md"


def section(title: str) -> str:
    """The text from the `## `/`### ` heading `title` to the next heading of the same or a higher level."""
    lines = FORMATS_MD.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"(#{2,3}) (.*)$", line)
        if m and m.group(2).strip() == title:
            level = len(m.group(1))
            end = next(
                (j for j in range(i + 1, len(lines)) if re.match(rf"#{{1,{level}}} ", lines[j])),
                len(lines),
            )
            return "\n".join(lines[i + 1 : end])
    raise AssertionError(f"no heading {title!r} in {FORMATS_MD}")
