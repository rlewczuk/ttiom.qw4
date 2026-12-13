# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 constants of the profile pipeline, keyed by calibration.json's `model` (`qwen4`).

Every Model-specific constant of trace and build is here: the routing shape and its weight sum, the Model's name in
the files' headers, the trace source, where a full run's traces go, the committed profile's directory, and the batch
rule's inputs."""

import dataclasses
import json
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class Model:
    key: str  # calibration.json's model
    layers: int
    experts: int
    k: int
    weight_sum: float  # every row's gate weights sum to this, +- WEIGHT_TOL
    name: str  # the header's model in traces and the profile
    sources: tuple[str, ...]  # trace sources offered, the default first; only the first makes a full run
    traces: str  # the full run's traces, under $TTIOM_DATA_DIR
    profile_out: str  # the committed profile's directory (build's default --out), under the checkout
    max_document_tokens: int
    batch_s: int  # the batch rule aims at this many seconds of lock time per batch
    fixed_s: int
    tokens_per_s: int
    batch_rule_inputs: str
    timeout_s: int  # one batch's timeout

    @property
    def batch_rule(self) -> dict:
        return {
            "batch_rule": f"({self.batch_s} s - fixed_s) * tokens_per_s",
            "fixed_s": self.fixed_s,
            "tokens_per_s": self.tokens_per_s,
            "batch_rule_inputs": self.batch_rule_inputs,
        }

    @property
    def default_batch_tokens(self) -> int:
        return (self.batch_s - self.fixed_s) * self.tokens_per_s

    @property
    def label(self) -> str:
        return self.key


WEIGHT_TOL = 1e-3

QWEN4 = Model(
    key="qwen4",
    layers=40,
    experts=256,
    k=8,
    weight_sum=1.0,
    name="Qwen4-35B-A3B",
    sources=("teacher",),
    traces="traces/calibration-qwen4",
    profile_out="data/usage-profile-qwen4",
    max_document_tokens=32_768,  # TEACHER's memory bound
    # Batches of 900 s of lock time on average, the Teacher's load included, the timeout 3 x that. The smoke run's
    # sidecars: wall - forward 131-135 s; the forward ~3.0 s a call whatever its length (each call streams every
    # layer's experts), so the set's 2,145,274 tokens in 2,787 calls run at ~250 tok/s. The cost is per call, not per
    # token: the full run's batches took 323-1,327 s (0.4-1.5 x 900 s; USAGE-PROFILE runs-log.md § step 6).
    batch_s=900,
    fixed_s=135,
    tokens_per_s=250,
    batch_rule_inputs="QWEN-RUNS/USAGE-PROFILE runs-log.md: 3 smoke sidecars (fixed 131-135 s, ~3.0 s a call)",
    timeout_s=2700,
)

MODELS = {QWEN4.key: QWEN4}


def of(calibration_json: dict) -> Model:
    """The Model of a set's calibration.json; ValueError for a Model the pipeline does not know."""
    key = calibration_json.get("model")
    if key not in MODELS:
        known = ", ".join(m.label for m in MODELS.values())
        raise ValueError(f"calibration.json names model {key!r}: the profile pipeline knows {known}")
    return MODELS[key]


def of_dir(cal_dir: Path) -> Model:
    """The Model of the set in cal_dir; Qwen4 when it has no calibration.json yet (before fetch)."""
    path = Path(cal_dir) / "calibration.json"
    return of(json.loads(path.read_text())) if path.is_file() else QWEN4
