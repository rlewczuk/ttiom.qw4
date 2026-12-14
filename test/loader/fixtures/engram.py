# SPDX-License-Identifier: Apache-2.0
"""The synthetic version-2 Engram File (docs/formats.md § Engram File) for EngramFile, its row oracle and faulty copies.

Writes OUT/model/engram.gguf (version 2, q8_0, layer 1, 1,009 rows), OUT/engram-rows/layer-1.bin (each row at a 136-B
stride), OUT/engram-bad/*.gguf (one broken rule each, including version1.gguf), and OUT/engram-other-format.gguf (a
valid version-2 file with row_format="other", 64 values, 68 B for format-mismatch refusal tests), and sets
record["engram"].
"""

import argparse
from pathlib import Path

import gguf
import numpy as np

from . import common

V = gguf.GGUFValueType
T = gguf.GGMLQuantizationType
ARCH = "ttiom-engram"
D = 65536
BLOCK_BYTES = 4096

LAYER = 1
NUM_EMBEDDINGS = 1009  # not a multiple of 30: the last block holds 19 of 30
ROW_VALUES, ROW_BYTES = 128, 136
ROWS_PER_BLOCK = BLOCK_BYTES // ROW_BYTES  # 30
N_COLUMNS = 16  # 2 n-gram sizes x 8 heads
N_MULTIPLIERS = 3
MAX_MULTIPLIER = (2**63 - 1) // 248320  # HashPolicy::kMaxMultiplier
SOURCE_FILES = ["model-00011-of-00033.safetensors"]
HASH_TABLES = ["engram_multipliers.weight", "engram_primes.weight", "engram_offsets.weight"]
CHECKSUM_KEY = f"{ARCH}.tensor.checksum"

# The faulty variants: file -> (the one change, the word the reader's error must name).
BAD = {
    "version1.gguf": ("version1", "version_major"),
    "major3.gguf": ("major3", "version_major"),
    "rows-per-block.gguf": ("rows_per_block", "rows_per_block"),
    "short-table.gguf": ("short_table", f"layers.{LAYER}.engram.rows"),
    "no-row-format.gguf": ("no_row_format", "row_format"),
    "bucket.gguf": ("bucket", "engram_offsets.weight"),
}


def _blocks(rows: int, rpb: int = ROWS_PER_BLOCK) -> int:
    return -(-rows // rpb)


def _primes_below(n: int) -> list[int]:
    sieve = np.ones(n, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(n**0.5) + 1):
        if sieve[p]:
            sieve[p * p :: p] = False
    return [int(p) for p in np.flatnonzero(sieve)]


def _data(rng: np.random.Generator, n_rows: int = NUM_EMBEDDINGS, row_bytes: int = ROW_BYTES) -> dict:
    """Rows and hash tables: 16 distinct primes whose buckets fit n_rows, odd multipliers <= MAX_MULTIPLIER."""
    candidates = _primes_below(128)
    while True:
        primes = sorted(int(x) for x in rng.choice(candidates, N_COLUMNS, replace=False))
        if sum(primes) <= n_rows:
            break
    offsets = [int(x) for x in np.concatenate([[0], np.cumsum(primes)[:-1]])]
    multipliers = [int(x) | 1 for x in rng.integers(1, MAX_MULTIPLIER, N_MULTIPLIERS)]
    return {
        "rows": rng.integers(0, 256, (n_rows, row_bytes), dtype=np.uint8),
        "multipliers": multipliers,
        "primes": primes,
        "offsets": offsets,
    }


def _table(rows: np.ndarray, blocks: int, row_bytes: int = ROW_BYTES, rpb: int = ROWS_PER_BLOCK) -> bytes:
    """rows (n, row_bytes) placed rpb per zeroed 4 KiB block, blocks blocks long (cut short if fewer than needed)."""
    full = _blocks(len(rows), rpb)
    table = np.zeros((full, BLOCK_BYTES), dtype=np.uint8)
    slots = np.zeros((full * rpb, row_bytes), dtype=np.uint8)
    slots[: len(rows)] = rows
    table[:, : rpb * row_bytes] = slots.reshape(full, -1)
    return table[:blocks].tobytes()


def _build(
    data: dict,
    change: str | None,
    *,
    row_format: str = "q8_0",
    row_values: int = ROW_VALUES,
    row_bytes: int = ROW_BYTES,
) -> tuple[list, list]:
    """kvs and tensors of a version-2 Engram File; change names the one rule a faulty variant breaks."""
    n_rows = len(data["rows"])
    rpb = BLOCK_BYTES // row_bytes
    blocks = _blocks(n_rows, rpb) - (change == "short_table")
    offsets = list(data["offsets"])
    if change == "bucket":
        offsets[-1] = n_rows - data["primes"][-1] + 1  # its bucket ends past the table
    major = 1 if change == "version1" else 3 if change == "major3" else 2
    names = [f"layers.{LAYER}.engram.rows", *HASH_TABLES]
    kvs = [
        ("general.name", V.STRING, "Qwen4-35B-A3B"),
        (f"{ARCH}.version_major", V.UINT32, major),
        (f"{ARCH}.version_minor", V.UINT32, 0),
        (f"{ARCH}.converter", V.STRING, "ttiom-convert 0.0.0+gsynthetic"),
        (f"{ARCH}.layer_ids", V.ARRAY, [LAYER], V.INT32),
        (f"{ARCH}.num_embeddings", V.ARRAY, [n_rows], V.INT32),
        (f"{ARCH}.hash_family", V.STRING, "qwen4"),
        (f"{ARCH}.row_values", V.UINT32, row_values),
        *([] if change == "no_row_format" else [(f"{ARCH}.row_format", V.STRING, row_format)]),
        (f"{ARCH}.row_bytes", V.UINT32, row_bytes),
        (f"{ARCH}.rows_per_block", V.UINT32, rpb + (change == "rows_per_block")),
        (f"{ARCH}.block_bytes", V.UINT32, BLOCK_BYTES),
        (f"{ARCH}.source.files", V.ARRAY, SOURCE_FILES, V.STRING),
        (f"{ARCH}.tensor.source", V.ARRAY, ["shards", *HASH_TABLES], V.STRING),
        (f"{ARCH}.tensor.source_file", V.ARRAY, [0, 0, 0, 0], V.UINT16),
        (CHECKSUM_KEY, V.ARRAY, [0] * 2 * len(names), V.UINT64),
    ]
    tensors = [
        (names[0], T.I8, [BLOCK_BYTES, blocks], _table(data["rows"], blocks, row_bytes, rpb)),
        (names[1], T.I64, [N_MULTIPLIERS, 1], np.array(data["multipliers"], dtype="<i8").tobytes()),
        (names[2], T.I64, [N_COLUMNS, 1], np.array(data["primes"], dtype="<i8").tobytes()),
        (names[3], T.I64, [N_COLUMNS, 1], np.array(offsets, dtype="<i8").tobytes()),
    ]
    return kvs, tensors


def _fail(path: Path, reason: str) -> None:
    raise SystemExit(f"{path}: {reason}")


def _check(path: Path, described: dict, kv_records: list[dict], tensors: list, data: dict) -> None:
    """Re-reads the file with gguf-py and asserts docs/formats.md's rules, independently of the C++ reader."""
    reader = gguf.GGUFReader(path)
    if int(reader.data_offset) != D:
        _fail(path, f"data offset {reader.data_offset}, not D = {D}")
    keys = [field.name for field in reader.fields.values() if not field.name.startswith("GGUF.")]
    if keys != [kv["key"] for kv in kv_records] or len(keys) != 19:
        _fail(path, f"keys {keys} differ from the record's 19")
    offset = D
    for info, (name, *_, payload) in zip(described["tensors"], tensors, strict=True):
        if info["name"] != name or info["offset"] != offset or info["size"] != len(payload):
            _fail(path, f"tensor {info} is not {name} at {offset}, {len(payload)} B")
        offset += -(-len(payload) // BLOCK_BYTES) * BLOCK_BYTES
    if described["size"] != offset:
        _fail(path, f"size {described['size']}, the tensors end at {offset}")
    checksums = [int(x) for x in reader.get_field(CHECKSUM_KEY).contents()]
    if checksums != [v for *_, payload in tensors for v in common.cs_lohi(payload)]:
        _fail(path, f"{CHECKSUM_KEY} {checksums} differs from cs() of the payloads")
    file = np.fromfile(path, dtype=np.uint8)
    info = described["tensors"][0]
    blocks = file[info["offset"] : info["offset"] + info["size"]].reshape(-1, BLOCK_BYTES)
    slots = blocks[:, : ROWS_PER_BLOCK * ROW_BYTES].reshape(-1, ROW_BYTES)
    if blocks[:, ROWS_PER_BLOCK * ROW_BYTES :].any() or slots[len(data["rows"]) :].any():
        _fail(path, f"{info['name']}: block padding bytes or slots after the last row are not zero")
    if not np.array_equal(slots[: len(data["rows"])], data["rows"]):
        _fail(path, f"{info['name']}: rows differ from the oracle")


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    for sub in ("model", "engram-rows", "engram-bad"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    data = _data(np.random.default_rng(0xE6A4))

    path = out / "model" / "engram.gguf"
    kvs, tensors = _build(data, None)
    described = common.write_fixed_d(path, ARCH, D, kvs, tensors, CHECKSUM_KEY, out=out)
    checksums = [v for t in described["tensors"] for v in common.lohi(bytes.fromhex(t["checksum"]))]
    kvs[-1] = (*kvs[-1][:2], checksums, V.UINT64)
    pad = gguf.GGUFReader(path).get_field(f"{ARCH}.header_pad").contents()
    kv_records = [
        common.kv_record("general.architecture", V.STRING, ARCH),
        common.kv_record("general.alignment", V.UINT32, BLOCK_BYTES),
        *(common.kv_record(*kv) for kv in kvs),
        common.kv_record(f"{ARCH}.header_pad", V.STRING, pad),
    ]
    _check(path, described, kv_records, tensors, data)

    oracle = out / "engram-rows" / f"layer-{LAYER}.bin"
    oracle.write_bytes(data["rows"].tobytes())

    bad = {}
    for name, (change, word) in BAD.items():
        bad_path = out / "engram-bad" / name
        common.write_fixed_d(bad_path, ARCH, D, *_build(data, change), CHECKSUM_KEY, out=out)
        bad[bad_path.relative_to(out).as_posix()] = word

    # A valid version-2 file with another row_format/size for RowReader and Lookup mismatch refusal tests.
    other_path = out / "engram-other-format.gguf"
    other_data = _data(np.random.default_rng(0xE6A5), n_rows=NUM_EMBEDDINGS, row_bytes=68)
    other_kvs, other_tensors = _build(other_data, None, row_format="other", row_values=64, row_bytes=68)
    common.write_fixed_d(other_path, ARCH, D, other_kvs, other_tensors, CHECKSUM_KEY, out=out)

    record["engram"] = described | {
        "kv": kv_records,
        "layer": LAYER,
        "primes": data["primes"],
        "offsets": data["offsets"],
        "multipliers": data["multipliers"],
        "rows": {str(LAYER): oracle.relative_to(out).as_posix()},
        "bad": bad,
        "other_format": other_path.relative_to(out).as_posix(),
    }
