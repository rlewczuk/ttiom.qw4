# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 Calibration Set rule: adapters, default renderer, reference grams with template stoplist, extra drop
keys, and calibration.json's overlap block (007-QWEN4-35B/CALIB spec § Overlap)."""

import dataclasses
from collections.abc import Iterable
from pathlib import Path

from ttiom.ref.calibration import adapters, overlap, sources
from ttiom.ref.calibration.overlap import Overlap, Shared
from ttiom.ref.calibration.reader import sha256_file

REFERENCE = "reference"  # the drop key of a reserved reference session (Qwen)


@dataclasses.dataclass(frozen=True)
class Reference:
    """What a document is checked against: the overlap, the rows never taken, and the stoplist block's computed part
    (reference, grams, grams_sha256)."""

    overlap: Overlap
    reserved: frozenset[str] = frozenset()
    stoplist: dict = dataclasses.field(default_factory=dict)


class QwenRule:
    """Qwen's: the Teacher texts and the long sample, minus the template stoplist; its claudecode reference sessions
    are never documents."""

    method = overlap.QWEN_OVERLAP_METHOD
    what = "token 13-grams outside the stoplist shared with the Teacher texts and the long sample"
    adapters = adapters.ADAPTERS | adapters.SESSION_ADAPTERS
    extra_drops = (REFERENCE,)

    def __init__(self, teacher_dir: Path, long_ids: Path | None = None):
        self.teacher_dir = Path(teacher_dir)
        self.long_ids = Path(long_ids) if long_ids is not None else overlap.default_long_ids()

    def production(self):
        from ttiom.ref.calibration import render_qwen  # loads tiktoken and the encoder

        return render_qwen.production()

    def checker(self):
        return self.production()

    def teacher(self) -> list[dict]:
        """calibration.json's overlap.teacher: the reference files and their sha256."""
        return [
            *({"file": f.name, "sha256": sha256_file(f)} for f in overlap.teacher_texts(self.teacher_dir)),
            {"file": self.long_ids.name, "sha256": sha256_file(self.long_ids)},
        ]

    def reference(self, renderer, seed: str, stoplist: dict | None, datasets: dict, cache: Path) -> Reference:
        manifest = overlap.read_manifest(self.teacher_dir)
        session = next(ds for ds in datasets.values() if ds["category"] == sources.CODING_SESSION)
        inputs = overlap.stoplist_inputs(seed, stoplist, session, manifest, cache)
        grams = overlap.qwen_reference(self.teacher_dir, self.long_ids, renderer)
        stop = overlap.build_stoplist(inputs, renderer)
        computed = {"reference": stop.reference, "grams": len(stop.grams), "grams_sha256": stop.sha256}
        return Reference(Overlap(grams, stop.grams), stop.reserved, computed)

    def block(self, ref: Reference, stoplist: dict | None) -> dict:
        return {"method": self.method, "teacher": self.teacher(), "stoplist": stoplist | ref.stoplist}

    def summary(self, found: Iterable[Shared], total: int) -> dict:
        return {"exempt": overlap.exempt(list(found), total)}


Rule = QwenRule


def for_model(model: str | None, teacher_dir: Path, long_ids: Path | None = None) -> QwenRule:
    """The rule of `model` (qwen4 only); long_ids is the long sample's long.ids.json (default its own)."""
    if model != sources.QWEN4:
        raise ValueError(f"unsupported calibration model {model!r}; expected {sources.QWEN4!r}")
    return QwenRule(teacher_dir, long_ids)
