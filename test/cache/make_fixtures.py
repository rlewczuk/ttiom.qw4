# SPDX-License-Identifier: Apache-2.0
"""Generate synthetic portable qwen4exp MXFP4 GGUF fixtures for test/cache/."""

from __future__ import annotations

import argparse
from pathlib import Path

import gguf
import numpy as np

from ttiom.convert.gguf import ALIGNMENT, write_portable_header

MXFP4_BLOCK_ELEMS = 32
MXFP4_BLOCK_BYTES = 17
MIN_VALID_SCALE = 3
MAX_VALID_SCALE = 252


def _mxfp4_tensor_bytes(cols: int, rows: int, experts: int) -> int:
    if cols % MXFP4_BLOCK_ELEMS != 0:
        raise ValueError(f"cols ({cols}) must be a multiple of {MXFP4_BLOCK_ELEMS}")
    return experts * rows * (cols // MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES


def write_fixture(output_dir: Path, layers: int, experts: int, hidden: int, intermediate: int, seed: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "model.gguf"

    kvs = [
        ("general.architecture", gguf.GGUFValueType.STRING, "qwen4exp"),
        ("qwen4exp.block_count", gguf.GGUFValueType.UINT32, layers),
        ("qwen4exp.expert_count", gguf.GGUFValueType.UINT32, experts),
        ("qwen4exp.embedding_length", gguf.GGUFValueType.UINT32, hidden),
        ("qwen4exp.expert_feed_forward_length", gguf.GGUFValueType.UINT32, intermediate),
    ]

    gate_up_bytes = _mxfp4_tensor_bytes(hidden, intermediate, experts)
    down_bytes = _mxfp4_tensor_bytes(intermediate, hidden, experts)
    tensors: list[tuple[str, gguf.GGMLQuantizationType, tuple[int, int, int], int]] = []
    for layer in range(layers):
        prefix = f"blk.{layer}."
        tensors.append(
            (f"{prefix}ffn_gate_exps.weight", gguf.GGMLQuantizationType.MXFP4, (hidden, intermediate, experts), gate_up_bytes)
        )
        tensors.append(
            (f"{prefix}ffn_up_exps.weight", gguf.GGMLQuantizationType.MXFP4, (hidden, intermediate, experts), gate_up_bytes)
        )
        tensors.append(
            (f"{prefix}ffn_down_exps.weight", gguf.GGMLQuantizationType.MXFP4, (intermediate, hidden, experts), down_bytes)
        )

    offsets = write_portable_header(out_path, kvs, tensors, alignment=ALIGNMENT)
    rng = np.random.default_rng(seed)

    with open(out_path, "r+b") as f:
        for offset, (_, _, _, nbytes) in zip(offsets, tensors, strict=True):
            n_blocks = nbytes // MXFP4_BLOCK_BYTES
            blocks = rng.integers(0, 256, size=(n_blocks, MXFP4_BLOCK_BYTES), dtype=np.uint8)
            blocks[:, 0] = rng.integers(MIN_VALID_SCALE, MAX_VALID_SCALE + 1, size=n_blocks, dtype=np.uint8)
            f.seek(offset)
            f.write(blocks.tobytes())

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic portable qwen4exp MXFP4 GGUF cache fixtures.")
    parser.add_argument("output_dir", type=Path, help="Directory in which model.gguf will be written.")
    parser.add_argument("--layers", type=int, default=4, help="Number of MoE layers.")
    parser.add_argument("--experts", type=int, default=32, help="Number of routed experts per layer.")
    parser.add_argument("--hidden", type=int, default=512, help="Model embedding length (hidden size).")
    parser.add_argument("--intermediate", type=int, default=256, help="Expert FFN intermediate size.")
    parser.add_argument("--seed", type=int, default=0x51573443, help="Deterministic RNG seed.")
    args = parser.parse_args()

    write_fixture(args.output_dir, args.layers, args.experts, args.hidden, args.intermediate, args.seed)


if __name__ == "__main__":
    main()
