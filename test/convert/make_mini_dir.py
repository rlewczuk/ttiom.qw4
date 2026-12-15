# SPDX-License-Identifier: Apache-2.0
"""Creates OUT/model symlinked to the legacy qwen4-model-bf16 loader fixture and OUT/model_shape.json.

    uv run --project python --frozen python -B test/convert/make_mini_dir.py OUT MODEL_SRC

OUT is deleted first. Temporary bridge until LEGACY-CLEANUP removes legacy ModelDir tests.
"""

import json
import os
import shutil
import sys
from pathlib import Path

from ttiom.convert import testing


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    model_src = Path(argv[1]).resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    os.symlink(model_src, out / "model")
    s = testing.DEFAULT_SHAPE
    shape = {
        "layers": s.layers,
        "experts": s.experts,
        "hidden": s.hidden,
        "intermediate": s.intermediate,
    }
    (out / "model_shape.json").write_text(json.dumps(shape, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
