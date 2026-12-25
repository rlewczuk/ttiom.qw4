# SPDX-License-Identifier: Apache-2.0
"""GGUF v3 binary header writer/reader with private Card File tensor types (0x8000-0x8005)."""

from __future__ import annotations

import dataclasses
import enum
import math
import os
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

import gguf
from gguf import GGMLQuantizationType, GGUFValueType

ALIGNMENT = 4096
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
CARD_TYPE_BASE = 0x8000
Q8_SCALE_STRIP_BYTES = 64
F8_E4M3_TYPE_ID = 43

VT = GGUFValueType


class CardType(enum.IntEnum):
    """Private GGUF tensor type IDs for Blackhole Card Files."""

    TTIOM_BFP8_B = 0x8000
    TTIOM_BFP4_B = 0x8001
    TTIOM_MXFP4_CODED = 0x8002
    TTIOM_Q8_CODE_SCALE = 0x8003
    TTIOM_BF16_TILED = 0x8004
    TTIOM_F32_TILED = 0x8005


TILE_BYTES_BY_TYPE: dict[CardType, int] = {
    CardType.TTIOM_BFP8_B: 1088,
    CardType.TTIOM_BFP4_B: 576,
    CardType.TTIOM_MXFP4_CODED: 1088,
    CardType.TTIOM_Q8_CODE_SCALE: 1088,
    CardType.TTIOM_BF16_TILED: 2048,
    CardType.TTIOM_F32_TILED: 4096,
}

_CARD_TYPE_VALUES = frozenset(int(t) for t in CardType)

_SCALAR_STRUCT: dict[GGUFValueType, struct.Struct] = {
    VT.UINT8: struct.Struct("<B"),
    VT.INT8: struct.Struct("<b"),
    VT.UINT16: struct.Struct("<H"),
    VT.INT16: struct.Struct("<h"),
    VT.UINT32: struct.Struct("<I"),
    VT.INT32: struct.Struct("<i"),
    VT.FLOAT32: struct.Struct("<f"),
    VT.BOOL: struct.Struct("<?"),
    VT.UINT64: struct.Struct("<Q"),
    VT.INT64: struct.Struct("<q"),
    VT.FLOAT64: struct.Struct("<d"),
}

_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")


def is_card_type(type_id: int) -> bool:
    return type_id >= CARD_TYPE_BASE


def known_card_type(type_id: int) -> bool:
    return type_id in _CARD_TYPE_VALUES


def type_name(type_id: int) -> str:
    if type_id in _CARD_TYPE_VALUES:
        return CardType(type_id).name
    if type_id == F8_E4M3_TYPE_ID:
        return "F8_E4M3"
    try:
        return GGMLQuantizationType(type_id).name
    except ValueError:
        return f"0x{type_id:04x}"


def align_up(n: int, alignment: int = ALIGNMENT) -> int:
    return (n + alignment - 1) // alignment * alignment


def standard_tensor_nbytes(type_id: int, ne: Sequence[int]) -> int:
    if type_id == F8_E4M3_TYPE_ID:
        if not ne:
            raise ValueError("ne must be non-empty for F8_E4M3")
        return math.prod(ne)
    ttype = GGMLQuantizationType(type_id)
    block_elems, block_bytes = gguf.GGML_QUANT_SIZES[ttype]
    if not ne or ne[0] % block_elems != 0:
        raise ValueError(f"ne[0]={ne[0] if ne else None} is not a multiple of {ttype.name} block size {block_elems}")
    return math.prod(ne) // block_elems * block_bytes


@dataclasses.dataclass(frozen=True)
class GgufKv:
    key: str
    vtype: GGUFValueType
    value: Any
    sub_type: GGUFValueType | None = None


@dataclasses.dataclass(frozen=True)
class CardTensorInfo:
    name: str
    type_id: int
    ne: tuple[int, ...]
    rel_offset: int
    data_offset: int


@dataclasses.dataclass(frozen=True)
class GgufHeader:
    version: int
    alignment: int
    has_alignment_key: bool
    kvs: dict[str, GgufKv]
    tensors: list[CardTensorInfo]
    header_end: int
    data_offset: int
    file_size: int

    def kv_value(self, key: str, default: Any = None) -> Any:
        kv = self.kvs.get(key)
        return default if kv is None else kv.value

    def is_card_file(self) -> bool:
        return "ttiom.card.layout_version" in self.kvs or any(is_card_type(t.type_id) for t in self.tensors)


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return _U64.pack(len(raw)) + raw


def _pack_value(val: Any, vtype: GGUFValueType, sub_type: GGUFValueType | None = None) -> bytes:
    if vtype == VT.STRING:
        return _pack_string(str(val))
    if vtype == VT.ARRAY:
        if sub_type is None:
            raise ValueError("ARRAY KV requires explicit sub_type")
        items = list(val)
        out = bytearray(_U32.pack(int(sub_type)))
        out.extend(_U64.pack(len(items)))
        if sub_type == VT.STRING:
            for item in items:
                out.extend(_pack_string(str(item)))
        elif sub_type in _SCALAR_STRUCT:
            st = _SCALAR_STRUCT[sub_type]
            for item in items:
                out.extend(st.pack(bool(item) if sub_type == VT.BOOL else item))
        else:
            raise ValueError(f"unsupported GGUF array element type {sub_type}")
        return bytes(out)
    st = _SCALAR_STRUCT.get(vtype)
    if st is None:
        raise ValueError(f"unsupported GGUF value type {vtype}")
    return st.pack(bool(val) if vtype == VT.BOOL else val)


def _prepare_kvs(kvs: Sequence[tuple], alignment: int) -> list[tuple[str, GGUFValueType, Any, GGUFValueType | None]]:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    prepared: list[tuple[str, GGUFValueType, Any, GGUFValueType | None]] = [
        ("general.alignment", VT.UINT32, alignment, None)
    ]
    seen = {"general.alignment"}
    for entry in kvs:
        key, vtype, value, *rest = entry
        if key == "general.alignment":
            continue
        if key in seen:
            raise ValueError(f"duplicate GGUF metadata key {key!r}")
        seen.add(key)
        sub_type = rest[0] if rest else None
        prepared.append((key, vtype, value, sub_type))
    return prepared


def _serialize_header(
    kvs: Sequence[tuple],
    tensors: Sequence[tuple[str, int, Sequence[int], int]],
    alignment: int = ALIGNMENT,
) -> tuple[bytes, int, list[int], int]:
    """Build raw GGUF v3 header bytes and compute (data_offset, tensor_offsets, file_size)."""
    prepared_kvs = _prepare_kvs(kvs, alignment)
    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(_U32.pack(GGUF_VERSION))
    buf.extend(_U64.pack(len(tensors)))
    buf.extend(_U64.pack(len(prepared_kvs)))

    for key, vtype, value, sub_type in prepared_kvs:
        buf.extend(_pack_string(key))
        buf.extend(_U32.pack(int(vtype)))
        buf.extend(_pack_value(value, vtype, sub_type))

    rel_offsets: list[int] = []
    rel_pos = 0
    seen_names: set[str] = set()
    for name, raw_type, ne, nbytes in tensors:
        if name in seen_names:
            raise ValueError(f"duplicate tensor name {name!r}")
        seen_names.add(name)
        name_bytes = name.encode("utf-8")
        if len(name_bytes) > 63:
            raise ValueError(f"tensor name {name!r} exceeds 63 bytes")
        type_id = int(raw_type)
        if type_id < 0 or type_id > 0xFFFFFFFF:
            raise ValueError(f"{name}: type_id {type_id} out of uint32 range")
        if not is_card_type(type_id):
            expected = standard_tensor_nbytes(type_id, ne)
            if nbytes != expected:
                raise ValueError(f"{name}: nbytes is {nbytes}, expected {expected} for {type_name(type_id)} {list(ne)}")
        elif nbytes < 0:
            raise ValueError(f"{name}: negative nbytes {nbytes}")

        buf.extend(_U64.pack(len(name_bytes)))
        buf.extend(name_bytes)
        buf.extend(_U32.pack(len(ne)))
        for dim in ne:
            buf.extend(_U64.pack(int(dim)))
        buf.extend(_U32.pack(type_id))
        buf.extend(_U64.pack(rel_pos))
        rel_offsets.append(rel_pos)
        rel_pos += align_up(nbytes, alignment)

    data_offset = align_up(len(buf), alignment)
    if data_offset > len(buf):
        buf.extend(b"\x00" * (data_offset - len(buf)))
    abs_offsets = [data_offset + r for r in rel_offsets]
    file_size = data_offset + rel_pos
    return bytes(buf), data_offset, abs_offsets, file_size


def card_layout(
    kvs: Sequence[tuple],
    tensors: Sequence[tuple[str, int, Sequence[int], int]],
    alignment: int = ALIGNMENT,
) -> tuple[int, list[int], int]:
    """Return (data_offset, tensor_offsets, file_size) for a Card File GGUF v3 shard."""
    _, data_offset, offsets, file_size = _serialize_header(kvs, tensors, alignment=alignment)
    return data_offset, offsets, file_size


def write_card_header(
    path: Path | str,
    kvs: Sequence[tuple],
    tensors: Sequence[tuple[str, int, Sequence[int], int]],
    alignment: int = ALIGNMENT,
) -> list[int]:
    """Write a Card File GGUF v3 header (raw uint32 tensor type IDs) and truncate to final size."""
    header_bytes, _, offsets, file_size = _serialize_header(kvs, tensors, alignment=alignment)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(header_bytes)
    os.truncate(out, file_size)
    return offsets


def _read_exact(f: BinaryIO, n: int, what: str) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"unexpected EOF while reading {what} (got {len(data)} of {n} bytes)")
    return data


def _read_string(f: BinaryIO, what: str) -> str:
    (length,) = _U64.unpack(_read_exact(f, 8, f"{what} length"))
    if length > (64 << 20):
        raise ValueError(f"{what} length {length} exceeds 64 MiB sanity limit")
    raw = _read_exact(f, length, what)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ValueError(f"{what}: invalid UTF-8 string: {err}") from err


def _read_value(f: BinaryIO, vtype: GGUFValueType, what: str) -> tuple[Any, GGUFValueType | None]:
    if vtype == VT.STRING:
        return _read_string(f, what), None
    if vtype == VT.ARRAY:
        (raw_sub,) = _U32.unpack(_read_exact(f, 4, f"{what} array sub_type"))
        try:
            sub_type = GGUFValueType(raw_sub)
        except ValueError as err:
            raise ValueError(f"{what}: unknown GGUF array sub_type {raw_sub}") from err
        (count,) = _U64.unpack(_read_exact(f, 8, f"{what} array count"))
        if count > (1 << 24):
            raise ValueError(f"{what}: array count {count} exceeds sanity limit")
        if sub_type == VT.STRING:
            return [_read_string(f, f"{what}[{i}]") for i in range(count)], sub_type
        if sub_type in _SCALAR_STRUCT:
            st = _SCALAR_STRUCT[sub_type]
            raw = _read_exact(f, count * st.size, f"{what} array data")
            return [x[0] for x in st.iter_unpack(raw)], sub_type
        raise ValueError(f"{what}: unsupported GGUF array element type {sub_type}")
    st = _SCALAR_STRUCT.get(vtype)
    if st is None:
        raise ValueError(f"{what}: unsupported GGUF value type {vtype}")
    return st.unpack(_read_exact(f, st.size, what))[0], None


def read_gguf_header(path: Path | str) -> GgufHeader:
    """Parse any GGUF v3 header, preserving raw uint32 tensor type IDs including 0x8000+."""
    p = Path(path)
    file_size = p.stat().st_size
    with open(p, "rb") as f:
        magic = _read_exact(f, 4, "GGUF magic")
        if magic != GGUF_MAGIC:
            raise ValueError(f"{p.name}: invalid GGUF magic {magic!r}")
        (version,) = _U32.unpack(_read_exact(f, 4, "GGUF version"))
        if version != GGUF_VERSION:
            raise ValueError(f"{p.name}: expected GGUF version 3, got {version}")
        (n_tensors,) = _U64.unpack(_read_exact(f, 8, "tensor count"))
        (n_kv,) = _U64.unpack(_read_exact(f, 8, "kv count"))

        kvs: dict[str, GgufKv] = {}
        for i in range(n_kv):
            key = _read_string(f, f"kv[{i}] key")
            (raw_vtype,) = _U32.unpack(_read_exact(f, 4, f"kv[{key}] type"))
            try:
                vtype = GGUFValueType(raw_vtype)
            except ValueError as err:
                raise ValueError(f"{p.name}: kv {key!r} has unknown GGUF value type {raw_vtype}") from err
            value, sub_type = _read_value(f, vtype, f"kv[{key}]")
            kvs[key] = GgufKv(key=key, vtype=vtype, value=value, sub_type=sub_type)

        raw_tensors: list[tuple[str, int, tuple[int, ...], int]] = []
        for i in range(n_tensors):
            name = _read_string(f, f"tensor[{i}] name")
            (n_dims,) = _U32.unpack(_read_exact(f, 4, f"tensor[{name}] n_dims"))
            if n_dims > 8:
                raise ValueError(f"{p.name}: tensor {name!r} has invalid n_dims {n_dims}")
            ne_raw = _read_exact(f, 8 * n_dims, f"tensor[{name}] ne")
            ne = tuple(x[0] for x in _U64.iter_unpack(ne_raw))
            (type_id,) = _U32.unpack(_read_exact(f, 4, f"tensor[{name}] type_id"))
            (rel_offset,) = _U64.unpack(_read_exact(f, 8, f"tensor[{name}] offset"))
            raw_tensors.append((name, type_id, ne, rel_offset))

        header_end = f.tell()

    align_kv = kvs.get("general.alignment")
    if align_kv is not None:
        alignment = int(align_kv.value)
        has_alignment_key = True
    else:
        alignment = 32
        has_alignment_key = False
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"{p.name}: invalid general.alignment {alignment}")

    data_offset = align_up(header_end, alignment)
    tensors = [
        CardTensorInfo(name=name, type_id=type_id, ne=ne, rel_offset=rel, data_offset=data_offset + rel)
        for name, type_id, ne, rel in raw_tensors
    ]
    return GgufHeader(
        version=version,
        alignment=alignment,
        has_alignment_key=has_alignment_key,
        kvs=kvs,
        tensors=tensors,
        header_end=header_end,
        data_offset=data_offset,
        file_size=file_size,
    )


def _req_int(desc: dict[str, Any], key: str, *, min_val: int = 0) -> int:
    if key not in desc:
        raise ValueError(f"descriptor missing required field {key!r}")
    val = desc[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"descriptor field {key!r} must be an int >= {min_val}, got {val!r}")
    return val


def expected_bytes(
    descriptor: dict[str, Any],
    type_id: int | None = None,
    ne: Sequence[int] | None = None,
) -> int:
    """Validate a Card tensor descriptor and return its exact payload byte size."""
    if not isinstance(descriptor, dict):
        raise ValueError("tensor descriptor must be a JSON object")
    layout = descriptor.get("layout")
    if layout not in ("bank_local_nmajor", "fused_gr_down", "rotating_bank", "slot_pages", "interleaved_tiles"):
        raise ValueError(f"unknown tensor descriptor layout {layout!r}")

    banks = _req_int(descriptor, "banks", min_val=1)
    kt = _req_int(descriptor, "kt", min_val=1)
    nt = _req_int(descriptor, "nt", min_val=1)
    nt_per_bank = _req_int(descriptor, "nt_per_bank", min_val=1)
    bank_stride_bytes = _req_int(descriptor, "bank_stride_bytes", min_val=1)
    tile_bytes = _req_int(descriptor, "tile_bytes", min_val=1)
    scale_offset_bytes = _req_int(descriptor, "scale_offset_bytes", min_val=0)
    group_k_tiles = _req_int(descriptor, "group_k_tiles", min_val=0)
    _req_int(descriptor, "cols_per_worker", min_val=0)
    transforms = descriptor.get("transforms")
    if not isinstance(transforms, list) or not all(isinstance(t, str) for t in transforms):
        raise ValueError("descriptor field 'transforms' must be a list of strings")

    if type_id is not None:
        if not known_card_type(type_id):
            raise ValueError(f"unknown private Card type ID 0x{type_id:04x}")
        want_tile = TILE_BYTES_BY_TYPE[CardType(type_id)]
        if tile_bytes != want_tile:
            raise ValueError(f"tile_bytes {tile_bytes} != {want_tile} for {CardType(type_id).name}")
        if type_id == CardType.TTIOM_Q8_CODE_SCALE and layout not in ("bank_local_nmajor", "fused_gr_down"):
            raise ValueError(
                f"TTIOM_Q8_CODE_SCALE requires layout 'bank_local_nmajor' or 'fused_gr_down', got {layout!r}"
            )

    if ne is not None:
        want_rank = 3 if layout == "slot_pages" else 2
        if len(ne) != want_rank:
            raise ValueError(f"{layout} requires {want_rank}-D ne, got {list(ne)}")
        if int(ne[0]) != kt * 32:
            raise ValueError(f"ne[0] {ne[0]} != kt*32 ({kt * 32})")
        if int(ne[1]) != nt * 32:
            raise ValueError(f"ne[1] {ne[1]} != nt*32 ({nt * 32})")

    if layout == "bank_local_nmajor":
        want_nt_per_bank = (nt + banks - 1) // banks
        if nt_per_bank != want_nt_per_bank:
            raise ValueError(f"nt_per_bank {nt_per_bank} != ceil({nt}/{banks}) = {want_nt_per_bank}")
        code_bytes = kt * nt_per_bank * tile_bytes
        is_q8 = type_id == CardType.TTIOM_Q8_CODE_SCALE or (type_id is None and scale_offset_bytes > 0)
        if is_q8:
            want_scale_off = align_up(code_bytes, ALIGNMENT)
            if scale_offset_bytes != want_scale_off:
                raise ValueError(f"scale_offset_bytes {scale_offset_bytes} != {want_scale_off}")
            scale_bytes = kt * nt_per_bank * Q8_SCALE_STRIP_BYTES
            want_stride = want_scale_off + align_up(scale_bytes, ALIGNMENT)
        else:
            if scale_offset_bytes != 0:
                raise ValueError(f"scale_offset_bytes must be 0 for non-Q8 layout, got {scale_offset_bytes}")
            want_stride = align_up(code_bytes, ALIGNMENT)
        if bank_stride_bytes != want_stride:
            raise ValueError(f"bank_stride_bytes {bank_stride_bytes} != expected {want_stride}")
        return banks * bank_stride_bytes

    if layout == "fused_gr_down":
        if kt % banks != 0:
            raise ValueError(f"fused_gr_down requires kt ({kt}) divisible by banks ({banks})")
        if nt_per_bank != nt:
            raise ValueError(f"fused_gr_down requires nt_per_bank ({nt_per_bank}) == nt ({nt})")
        kt_per_bank = kt // banks
        code_bytes = nt * kt_per_bank * tile_bytes
        is_q8 = type_id == CardType.TTIOM_Q8_CODE_SCALE or (type_id is None and scale_offset_bytes > 0)
        if is_q8:
            want_scale_off = align_up(code_bytes, ALIGNMENT)
            if scale_offset_bytes != want_scale_off:
                raise ValueError(f"scale_offset_bytes {scale_offset_bytes} != {want_scale_off}")
            scale_bytes = nt * kt_per_bank * Q8_SCALE_STRIP_BYTES
            want_stride = want_scale_off + align_up(scale_bytes, ALIGNMENT)
        else:
            if scale_offset_bytes != 0:
                raise ValueError(f"scale_offset_bytes must be 0 for non-Q8 layout, got {scale_offset_bytes}")
            want_stride = align_up(code_bytes, ALIGNMENT)
        if bank_stride_bytes != want_stride:
            raise ValueError(f"bank_stride_bytes {bank_stride_bytes} != expected {want_stride}")
        return banks * bank_stride_bytes

    if layout == "interleaved_tiles":
        if banks != 1 or nt_per_bank != nt or scale_offset_bytes != 0:
            raise ValueError("interleaved_tiles requires banks=1, nt_per_bank=nt, scale_offset_bytes=0")
        total = kt * nt * tile_bytes
        if bank_stride_bytes != total:
            raise ValueError(f"bank_stride_bytes {bank_stride_bytes} != expected {total}")
        return total

    if layout == "slot_pages":
        if scale_offset_bytes != 0:
            raise ValueError(f"slot_pages requires scale_offset_bytes=0, got {scale_offset_bytes}")
        if "experts" in descriptor:
            experts = _req_int(descriptor, "experts", min_val=1)
        elif ne is not None and len(ne) == 3:
            experts = int(ne[2])
        else:
            raise ValueError("slot_pages descriptor requires 'experts' field")
        if ne is not None and len(ne) == 3 and int(ne[2]) != experts:
            raise ValueError(f"slot_pages experts {experts} != ne[2] {ne[2]}")
        if type_id == CardType.TTIOM_MXFP4_CODED:
            if kt % 2 != 0:
                raise ValueError(f"TTIOM_MXFP4_CODED requires even kt, got {kt}")
            want_pages = (kt * nt) // 2
        elif type_id in (CardType.TTIOM_BFP4_B, CardType.TTIOM_BFP8_B):
            want_pages = kt * nt
        else:
            want_pages = _req_int(descriptor, "pages_per_slot", min_val=1)
        if "pages_per_slot" in descriptor:
            pages_per_slot = _req_int(descriptor, "pages_per_slot", min_val=1)
        else:
            pages_per_slot = want_pages
        if pages_per_slot != want_pages:
            raise ValueError(f"pages_per_slot {pages_per_slot} != expected {want_pages}")
        slot_bytes = pages_per_slot * tile_bytes
        if bank_stride_bytes != slot_bytes:
            raise ValueError(f"bank_stride_bytes {bank_stride_bytes} != slot_bytes {slot_bytes}")
        return experts * slot_bytes

    # rotating_bank
    if group_k_tiles <= 0 or kt % (banks * group_k_tiles) != 0:
        raise ValueError(f"rotating_bank requires kt ({kt}) divisible by banks*group_k_tiles ({banks}*{group_k_tiles})")
    if scale_offset_bytes != 0:
        raise ValueError(f"rotating_bank requires scale_offset_bytes=0, got {scale_offset_bytes}")
    total = kt * nt * tile_bytes
    if bank_stride_bytes != total:
        raise ValueError(f"bank_stride_bytes {bank_stride_bytes} != expected {total}")
    return total
