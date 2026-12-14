# SPDX-License-Identifier: Apache-2.0
"""Writes the mini Qwen4 sources and the Model Directory ttiom-convert build makes of them into OUT (OUT/model), and
OUT/model_shape.json, the ModelShape of the mini sources.

    uv run --project python --frozen python -B test/convert/make_mini_dir.py OUT

OUT is deleted first.
"""

import json
import shutil
import sys
from pathlib import Path

from ttiom.convert import build
from ttiom.qwen4.convert import testing


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    shutil.rmtree(out, ignore_errors=True)
    checkpoint = out / "checkpoint"
    stats = out / "expert-stats"
    profile = out / "usage-profile.shipped"
    model = out / "model"
    testing.write_mini_checkpoint(checkpoint)
    testing.write_expert_stats(stats)
    testing.write_mini_profile(profile)
    with testing.pinned(checkpoint):
        build.build(checkpoint, model, 2, False, dirs={"expert-stats": stats}, profile=profile)
    s = testing.DEFAULT_SHAPE
    shape = {
        "layers": s.layers,
        "experts": s.experts,
        "hidden": s.hidden,
        "intermediate": s.intermediate,
    }
    (out / "model_shape.json").write_text(json.dumps(shape, indent=2) + "\n")
    return 0


# The build's workers are spawned: they import this file as __mp_main__, which must not build again.
if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
