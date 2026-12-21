# Third-party notices

ttiom copies some files from other projects and links against others. Each
section below names the component, the files taken from it, the upstream URL,
the commit and the changes, and the license that applies. Copied files also
name their source and commit in a header comment, except upstream files kept
byte for byte under `third_party/<Repo>/`, which a `PROVENANCE` file there
lists instead.

## tt-metal

https://github.com/tenstorrent/tt-metal

- `.clang-format` is copied from tt-metal's `.clang-format` at commit
  `962a1f71e69d4c9a67947f5932b4158a9bc6c134`. Its content is unchanged; only a
  comment line naming the source and the commit is added at the top.
- `test/support/ref_dump.hpp` adapts tt-train's
  `tt-train/sources/ttml/serialization/safetensors.cpp` at the same commit:
  the safetensors header parse and range checks of `visit_safetensors_file`,
  `le64`, and the BF16 widening of `bytes_to_float_vec`. They are turned into a
  class that keeps the file mapped, with `fmt` and `ttsl::make_cleanup`
  replaced by the standard library and RAII, and with size, dtype, alignment
  and metadata checks added.
- `src/ops/head_topk/plan.cpp` and `src/ops/head_topk/kernels/scan_common.cpp`
  (prepended to `writer.cpp` and `helper_scan.cpp`) follow `argmax_float32_greater`
  from `ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/argmax_common.hpp:120-128`
  for exact `ttnn::argmax` NaN / ±0 / tie semantics.
- TT-Metalium and TTNN, the libraries ttiom builds against, are linked, not
  vendored: ttiom uses the installed tt-metal packages, and no other tt-metal
  source is committed to this repository.

tt-metal is licensed under the Apache License 2.0. This repository's `LICENSE`
contains the applicable Apache 2.0 text. tt-metal's `NOTICE` carries this
attribution:

> tt-metal
> Copyright 2026 Tenstorrent USA, Inc.

## Qwen

https://huggingface.co/Qwen/Qwen4-35B-A3B

Qwen4-35B-A3B's chat-encoder and tool-call detector code ships with the
checkpoint and has no git commit, so each file is named by its sha256.

- `encoding_qwen4.py` (sha256
  `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7`) →
  `python/src/ttiom/client/encoding_qwen4.py`: unchanged, with a header added.
  `ttiom.client.encoder` checks the bytes after the header against that
  sha256 before importing it.
- `qwen4_detector.py` (sha256
  `c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05`) →
  `python/src/ttiom/client/qwen4_detector.py`: unchanged, with a header added.
  `ttiom.client.detector` checks the bytes after the header against that
  sha256 before importing it; when SGLang is not installed it supplies
  minimal stand-ins for SGLang's base types (`BaseFormatDetector`,
  `StreamingParseResult`, `ToolCallItem`) while the file executes.

The checkpoint is licensed under the Apache License 2.0 (its `LICENSE`). This
repository's `LICENSE` contains the applicable Apache 2.0 text.

### Open-SWE-Traces

https://huggingface.co/datasets/nvidia/Open-SWE-Traces

- The Qwen Teacher's long coding-session sample is built from
  `data/opencode/qwen38_flash_next/swe-rebench-v2/train-00000-of-00009.parquet`
  at revision `4fa4c2ae9afc6b397bc50391d43450c79993c138` by
  `ttiom-quality long-sample`. Only its recipe and manifest
  (`data/teacher/qwen4-long.json`) are committed; the sample's text and ids
  are not.

The dataset is licensed under CC-BY-4.0 (NVIDIA Corporation).

## Strata

https://github.com/Niko1221/Strata

- `data/teacher/{code,docs,english,multilingual,agent}.txt` are copied from
  Strata's `data/quant_quality/v1/` at commit
  `46c152a1310f77cd2f0ce2c7cd213962df14fe83`, unchanged: the Teacher's
  quality texts. `test/data/tokenizer/qwen4/cases.jsonl` holds them again, as
  tokenizer test texts.
- `python/tests/oracle/strata_quant_quality.py` is `TOPK`, `read_run` and
  `compare` of `tools/quant_quality.py` at the same commit, unchanged apart
  from a header naming the source and the imports they need. It is the test
  oracle of `ttiom.quality`.
- `ttiom.quality` reimplements Strata's quality row format (the row writer of
  `src/dsv41/ds4_main.cpp` and its `.seg.json`), the ids file format and
  `compare` (`tools/quant_quality.py`).
- `src/placement/strata_policy.cpp` ports Strata's Expert Cache policy from
  `src/dsv41/ds4_model.cu` at the same commit: the initial placement of
  `place_experts` (L4452-4538) and the Expert Cache part of
  `cache_tick_swaps` (L7000-7107), with the heat updates of L7264-7281,
  L8176-8184 and L10196-10204 and the constants of L1108-1114.
  `test/placement/strata_oracle.py` transcribes the same lines in numpy as the
  port's test oracle. No other Strata code is copied.

Strata is licensed under the MIT License:

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## llama.cpp

https://github.com/ggml-org/llama.cpp

- `src/loader/gguf.cpp` ports `ggml/src/gguf.cpp` at commit
  `8642541b255bfb5dc39cd351a178be09013a55d6`: the GGUF type sizes (L94) and
  `gguf_reader` with `gguf_init_from_file_impl` (L232-800). Changed: it
  throws `gguf::Error` instead of logging and returning null, reads the header
  through a 1 MiB `pread` window, checks every count and string length
  against the bytes left before allocating, accepts only GGUF version 3 and the
  tensor types of `gguf::Type`, checks that every tensor lies inside the file,
  and keeps the key-value pairs and tensor infos but no payloads.
- `src/tokenizer/` copies the tokenizer code at the same commit, each file
  with a header naming its source and changes; all are in namespace
  `ttiom::tokenizer_detail`:
  - `unicode.h` and `unicode.cpp` from `src/unicode.{h,cpp}`: UTF-8 and
    codepoint helpers, the category flags and GPT-2's byte map. Removed: every
    custom splitter, the `std::regex`/`std::wregex` fallback, NFD/NFC, the case
    maps, the UTF-16 helpers and `unicode_regex_split`; surrogates are
    rejected. New: the Qwen4 splitter `split_qwen4`, in the style of
    `unicode_regex_split_custom_qwen35`, with the classes and case folds of
    tiktoken's engine from the generated `unicode-overrides-qwen4.inc`.
  - `unicode-data.h` and `unicode-data.cpp` from `src/unicode-data.{h,cpp}`
    (generated by its `scripts/gen-unicode-data.py`): the flag ranges and the
    whitespace set only.
  - `bpe.hpp` and `bpe.cpp` from `src/llama-vocab.cpp`: `llm_symbol`,
    `llm_bigram_bpe`, `llama_priority_queue` (L242-280), the merge loop of
    `llm_tokenizer_bpe_session` (L603-853) and `tokenizer_st_partition`
    (L3632-3749), over a small `Vocab` struct instead of `llama_vocab`, for the
    Qwen4 pre-tokenizer (`ignore_merges` and tiktoken's ranks), without
    LSTRIP/RSTRIP, and with the partition's quadratic `std::next` replaced by
    tracking the previous fragment.
- `test/host/ggml/ref_mxfp4.c` copies `quantize_row_q8_0_ref` from
  `ggml/src/ggml-quants.c` and `ggml_vec_dot_mxfp4_q8_0_generic` from
  `ggml/src/ggml-cpu/quants.c` at the same commit, unchanged, as the reference
  of the MXFP4 kernel's ggml check, with the helpers they use from `ggml.h`,
  `ggml-impl.h` (the fp32 to fp16 and E8M0 conversions) and `quants.c`; only the
  includes differ, and its header names the source lines. `ref_mxfp4.h`
  declares them with C linkage and void pointers for the blocks.
- `third_party/ggml/ggml-common.h` is copied from `ggml/src/ggml-common.h` at
  commit `8642541b255bfb5dc39cd351a178be09013a55d6`, unchanged but for its
  header comment and `NOLINTBEGIN`/`NOLINTEND` markers.
- `third_party/ggml/ggml-shim.h` provides `GGML_RESTRICT`, `GGML_UNUSED`,
  `GGML_ASSERT`, `MIN`, and FP16-to-FP32 conversion (`ggml.h`, `ggml-impl.h`,
  `ggml-cpu/simd-mappings.h`), rewritten for standalone builds.
- `src/loader/gguf_dequant.cpp` ports `dequantize_row_*` for all 20 GGML quant
  types from `ggml/src/ggml-quants.c` and `ggml_e8m0_to_fp32_half` /
  `ggml_f8_e4m3_to_fp32` from `ggml/src/ggml-impl.h` into a single C++ entry
  point `ttiom::gguf::dequantize_row`.
- gguf-py at the same commit (`gguf-py/`, package `gguf` 0.19.0) is a Python
  dependency pinned in `python/pyproject.toml`, not vendored.

llama.cpp's `LICENSE`:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ds4

https://github.com/antirez/ds4

- `src/loader/io.cpp` (`io::DirectReader`) follows `ds4_cuda.cu` at commit
  `ee7e8405232c8971000cc7ba2b945b00bf6d20d3`: the second, `O_DIRECT` fd opened
  through `/proc/self/fd` with the alignment from `st_blksize` (at least 512)
  (L4675-4700), and `cuda_pread_full` with `cuda_model_stage_read_from`
  (L2265-2290): reads rounded out to the alignment, partial and `EINTR` reads
  retried, a range reaching past the file end read buffered, and a fallback to
  buffered reads on `EINVAL`, `EFAULT`, `ENOTSUP` or `EOPNOTSUPP`. Changed:
  C++ with exceptions; reads go into a caller's `AlignedBuffer` or any span
  instead of a CUDA staging buffer; the fallback clears an atomic flag and
  leaves the direct fd open until the reader is destroyed, so concurrent reads
  never see a reused fd.

ds4's `LICENSE`:

```text
MIT License

Copyright (c) 2026 The ds4.c authors
Copyright (c) 2023-2026 The ggml authors
Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## xxHash

https://github.com/Cyan4973/xxHash

- `third_party/xxhash/xxhash.h` is xxHash's `xxhash.h` at tag v0.8.3 (commit
  `e626a72bc2321cd320e953a0ccf1584cad60f363`), downloaded from
  `https://raw.githubusercontent.com/Cyan4973/xxHash/v0.8.3/xxhash.h`. Its
  content is unchanged; only a comment line naming the source, the tag and the
  commit is added at the top. Without that line the file has the sha256
  `17973c0dc49d9854ca26caa191f0e12f7a424b68858d9a78de3860d959d85e4b`.
  `src/loader/checksum.cpp` includes it with `XXH_INLINE_ALL`.

xxHash's `xxhash.h` is licensed under the BSD 2-Clause License, as stated in
its header:

```text
xxHash - Extremely Fast Hash algorithm
Header File
Copyright (C) 2012-2023 Yann Collet

BSD 2-Clause License (https://www.opensource.org/licenses/bsd-license.php)

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   * Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above
     copyright notice, this list of conditions and the following disclaimer
     in the documentation and/or other materials provided with the
     distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Open Responses

https://github.com/openresponses/openresponses

- `third_party/openresponses/` holds the compliance suite at commit
  `dce9ddb91921427c2ba06901c7dfaf0cc7056799`, unchanged:
  `bin/compliance-test.ts` and the files it imports (`src/lib/` and
  `src/generated/kubb/zod/`), listed with their sha256 in its `PROVENANCE`.
  `test/server/or_compliance.sh` and `tools/server-acceptance/or_suite.py` run
  it against the server. Its `package.json` and `bun.lock` are ttiom's own.

Open Responses is licensed under the Apache License 2.0. This repository's
`LICENSE` contains the applicable Apache 2.0 text, and
`third_party/openresponses/LICENSE` is upstream's copy. Open Responses has no
`NOTICE` file at that commit.

## Pride and Prejudice

https://www.gutenberg.org/ebooks/1342 (text file:
https://www.gutenberg.org/cache/epub/1342/pg1342.txt)

- `test/data/engine/passage.txt` is Chapter 1 of Jane Austen, *Pride and
  Prejudice* (1813), as in Project Gutenberg eBook #1342, downloaded on
  2026-11-08.
  Changes: Chapter 1 only (the whole chapter, every paragraph), without the
  eBook's header, footer, chapter heading and illustration captions; each
  paragraph unwrapped to one line, paragraphs separated by one blank line, LF
  line ends; the underscores marking italics removed.

The work is in the public domain.

## Three Men in a Boat

https://www.gutenberg.org/ebooks/308 (text file:
https://www.gutenberg.org/cache/epub/308/pg308.txt)

- The prose of `python/src/ttiom/eval/data/qwen4/speed-prompt.txt`
  is Chapters II
  and XVI of Jerome K. Jerome, *Three Men in a Boat (to Say Nothing of the
  Dog)* (1889), as in Project Gutenberg eBook #308, downloaded on 2026-11-08.
  Changes: those two chapters only (each whole, with its heading and synopsis),
  without the eBook's header and footer; each paragraph unwrapped to one line,
  paragraphs separated by one blank line, LF line ends. The underscores marking
  italics are kept. The rest of the file is ttiom's own code
  (`src/engine/generate.cpp`, `score.cpp`, `watchdog.cpp`).
- The prose of `python/src/ttiom/eval/data/qwen4/speed-prompt-32k.txt`
  is Chapters I to V of the same eBook, downloaded on 2026-11-24 (from the Project
  Gutenberg mirror https://gutenberg.pglaf.org/cache/epub/308/pg308.txt).
  Changes: as above, those five chapters only, each followed by one of
  ttiom's own code files (`src/engine/fake_backend.cpp`,
  `src/cache/expert_cache.cpp`, `src/host/thread_pool.cpp`,
  `src/engine/memory_ledger.cpp`) except the last; the 32,768-id prompt is cut
  inside `memory_ledger.cpp` (before Chapter V).

The work is in the public domain.

## Exit (`qwen4-35b-p150x1-4`)

Adapted from `src.ref/tenstorrent/qwen4-35b-p150x1-4` (Apache License 2.0):

- `src/ops/dense_stream/kernels/nmajor_reader.cpp`, `nmajor_writer.cpp`, and
  `nmajor_compute.cpp` adapt the dual-NoC (`NOC_0` DRAM weight streaming /
  `NOC_1` 2-level activation fanout and output writeback) N-major streaming
  pattern and `Direct16c` core placement from `port/mega_dram_mm_pc.py` and
  `port/kernels_mega/direct_nmajor_{dm,compute}.cpp` at commit
  `cf231d1652151cb8c67df40687ffa24e0b219320`.
  Changes: ported to a native C++ `ttnn::device_operation::launch` op with
  `TensorAccessor`, 64-byte-aligned compact live-row (`M_live = 1..4`)
  activation fanout, BF16/FP32 I/O, balanced non-multiple-of-8 `nt` bank
  partitioning, optional TRID-ring with short-job guard, `Spread10` placement,
  and `DeviceZoneScopedN` profiler zones.
- `src/ops/q8_code_matmul/kernels/nmajor_reader.cpp`, `nmajor_writer.cpp`, and
  `nmajor_compute.cpp` reuse `src/ops/dense_stream/kernels/nmajor_*.cpp`'s
  dual-NoC bank-order streaming, 2-level activation fanout, compact live-row
  (`M_live = 1..4`) scatter and output writeback, adding per-K-tile scale
  strips and a 32-row batch offset; `kernels/scale_read_helper.cpp` follows
  `src/ops/block_norm/kernels/reader.cpp`'s exact row-0 widening into an FP32
  tile.
- `src/ops/gdn_proj/kernels/writer.cpp` reuses the 2-level activation fanout
  and compact `M_live <= 4` live-row scatter pattern from
  `src/ops/dense_stream/kernels/nmajor_writer.cpp` for multi-block GDN input
  projections.
- `src/ops/head_topk/kernels/{reader,compute,writer}.cpp` reuse the dual-NoC
  (`NOC_0` bank-order DRAM weight streaming / `NOC_1` 2-level activation fanout)
  and `Direct16c` placement from `src/ops/dense_stream/kernels/nmajor_*.cpp` and
  `src/ops/gdn_proj/kernels/stream_*.cpp` for multi-chunk fused LM head and
  top-k reduction.
- `src/ops/qsa_attention/kernels/dataflow_groups.cpp` adapts the dual-DM 4-token
  BFP8_b sub-block offset layout and group-gather structure from
  `port/kernels/longkv/qsa_sparse_gather_bf8_dm.cpp` at commit
  `cf231d1652151cb8c67df40687ffa24e0b219320`.
  Changes: integrated into ttiom's 128-entry piece and fan-in-3 combine tree
  paired with `src/ops/qsa_attention/kernels/compute.cpp`, with zero-copy
  aligned-tile reads, within-chunk source-tile deduplication (`576 B` /
  `1,088 B` slices), direct 64-B FP32 Q reads, and `live_rows_table` active-row
  gating.
- `src/ops/expert_down/kernels/{reader,writer,compute}.cpp` adapt the `bsfp4`
  SFPU decode (`SFPLUTFP32` via `SFPLOADMACRO` macro 0 with `+2` store latency,
  forced-exponent unpack `THCON_SEC0_REG2_Force_shared_exp` +
  `UNP0_FORCED_SHARED_EXP=128` with unpacker stalls, operand swap `W` in `srcB`
  for exact HiFi2 with `transpose_dest<32-bit>`, `subvec_transp` column
  reduction, `PK=2` token-pair group-split activation layout, and plain
  `noc_async_read_barrier()` avoiding short-job `_with_trid` stale L1) from
  `port/bsfp4/kernels/emm4_{dm,compute}.cpp` and
  `port/bsfp4/kernels/emmv_compute.cpp` at commit
  `cf231d1652151cb8c67df40687ffa24e0b219320`.
  Changes: ported to a native C++ `ttnn::device_operation::launch` op over
  ttiom's `[1, S, P, 272]` MXFP4 Coded Form pages (`5 <-> 6` nibble LUT
  `s45=(4,6), i45=(-6,-15)` and direct BF16 32-element E8M0 scale tiles), with
  column-owning `Spread10` core placement, dual-NoC isolation (`NOC_0`
  double-buffered Coded Form reads / `NOC_1` 2-level compact activation fanout
  and direct `Direct16c` L1 or DRAM FP32 output writeback), `live_rows_table`
  `M_live = 1..32` support, `0xFFFF` padding, and strict ascending-slot FP32
  accumulation from `+0.0f`.
- `src/ops/expert_gate_up/kernels/{reader,writer,compute}.cpp` adapt the `bsfp4`
  FP4 decode and group-split expert matmul kernels from
  `port/bsfp4/kernels/emm4_{dm,compute}.cpp` at commit
  `cf231d1652151cb8c67df40687ffa24e0b219320`: forced shared exponent unpack
  (`UNP0_FORCED_SHARED_EXP=128`, `THCON_SEC0_REG2_Force_shared_exp=1` with
  unpacker stalls), `SFPLUTFP32` via `SFPLOADMACRO` (macro 0, `+2` cycle store
  latency, `ADDR_MOD_6`), 32-element post-matmul scale apply (`bs_sapply`),
  operand-swapped `HiFi2` matmul with `transpose_dest<true, true>`,
  `subvec_transp` column reduction (`bs_colacc`), doubling zero-fill group-split
  activation builder, and plain `noc_async_read_barrier()` (avoiding the
  short-job `noc_async_read_barrier_with_trid` stale-L1 bug).
  Changes: adapted to ttiom's `1,088 B` Coded Form pages (`5 <-> 6` nibble remap
  LUT `s45=(4,6), i45=(-6,-15)`), direct RV32 E8M0-to-BF16 `S^T` unpack,
  32-element MXFP4 super-octets, multi-row (`M_live=1..32`) cached/chunked `cb_a`
  and Dest row insertion, `Direct16c` L1 / DRAM `x` multicast, FP32 `gate`
  parking, and fused accurate FP32 SwiGLU × routing weight into BF16 `out_h`.
- `src/ops/router_proj/kernels/{reader,writer,compute}.cpp` adapt the merged
  9-tile (`256` router + `1` shared-expert gate column) split-K router layout
  and compact live-row partial scatter from `port/kernels_rt9/rt9_dm.cpp` at
  commit `cf231d1652151cb8c67df40687ffa24e0b219320`.
  Changes: uses dynamic 16-core `Direct16c` worker placement from
  `dense_stream_device_info` instead of 72 fixed coordinates, worker-contiguous
  K-sharded `WIDTH_SHARDED` DRAM weights (`bf16` and `bfp8_b`), zero-copy
  `Direct16c` L1 / DRAM `x` modes, pure FP32 logits and distributed FP32 SFPU
  softmax (no BF16 logit truncation), dynamic `live_rows_table` (`M_live` in
  `[1, 32]`), optional FP32 `logits_out`, and exact `+0.0f` unused-row zeroing.

Licensed under the Apache License 2.0. This repository's `LICENSE` contains the
applicable Apache 2.0 text.

## Xylolabs (`tensix-kernels`)

Adapted from `src.ref/tensix-kernels` (Apache License 2.0, Copyright (c) 2026
Jiyong Youn (hletrd), Xylolabs Inc.):

- `src/ops/router_proj/kernels/{reader,writer,compute}.cpp` and
  `src/ops/router_proj/{plan,pack,router_proj}.cpp` adapt the bank-local
  subblock-batched split-K router matmul and worker-contiguous DRAM packing
  pattern from `moe/router_fused.py` and `moe/kernels/moe_router_fused_{reader,writer,compute}.cpp`
  at commit `bee5b52e26cae4ab53eaf687013517088f8be0f5`.
  Changes: ported to a native C++ `ttnn::device_operation::launch` op with
  in-place 1-tile-scratch host packing (`bf16` and `bfp8_b`), plain
  `noc_async_read_barrier()` (immune to short-job TRID stale L1), `Direct16c`
  L1 / DRAM `x` input modes, pure FP32 split-K reduction and distributed 8-core
  FP32 SFPU softmax (exact `exp_tile<false>`, SFPU col-bcast `sub`/`mul`,
  3-step Newton-Raphson FP32 reciprocal; replacing Q30 fixed-point top-k),
  dynamic `live_rows_table` (`M_live` in `[1, 32]`), optional FP32 `logits_out`,
  and exact `+0.0f` unused-row zeroing.

Licensed under the Apache License 2.0. This repository's `LICENSE` contains the
applicable Apache 2.0 text.

## Lottolabs (`Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model`)

Adapted from `src.ref/Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model` (Apache License 2.0):

- `src/ops/dense_stream/pack.cpp` (`pack_rotating_bank_inplace`) and
  `src/ops/dense_stream/kernels/rotating_reader.cpp` adapt the worker-major,
  group-K4 rotating-bank weight layout from
  `code/models/demos/blackhole/qwen36/tt/packed_matmul.py` at commit
  `c493aefb6a9ebdacf03690d87be5b30199663787`.
  Changes: implemented as an in-place cycle-following host tile permutation and
  a standalone C++ TTNN device op kernel with FP32 partial accumulation.
- `src/ops/qsa_attention/kernels/dataflow_groups.cpp` adapts the pipelined,
  deduplicated 4-token BFP8_b source-tile gather pattern from
  `code/models/demos/blackhole/qwen4/qsa_bfp8_gather_kernel.cpp` at commit
  `c493aefb6a9ebdacf03690d87be5b30199663787`.
  Changes: combined with dual-DM K/V streaming (`NOC_0` / `NOC_1`), interleaved
  local NoC DMA + RV32 exponent scatter, and `qsa_attention`'s exact combine
  tree for bitwise parity with `qsa_index_list` + `qsa_attention`.
- `src/ops/qsa_topk/kernels/radix_topk_master.cpp` and
  `src/ops/qsa_topk/kernels/radix_topk_helper.cpp` adapt the 2-RISC exact
  MSB-first radix top-512 selection pattern from
  `code/models/demos/blackhole/qwen4/qsa_radix_topk512_32c_2r_{brisc,ncrisc}.cpp`
  and `code/models/demos/blackhole/qwen4/qsa_radix_topk512_32c.cpp` at commit
  `c493aefb6a9ebdacf03690d87be5b30199663787`.
  Changes: unified rectangular power-of-2 grid (up to 8x8 = 64 cores / 128
  RISCs) with dynamic `live_rows_table` group partitioning, 2-level 32-bit
  histogram tree reduction and `NOC_0` rectangular multicast, BFLOAT16 (2-pass)
  and FLOAT32 (4-pass) monotonic key conversion across all 256 bins with
  `-inf`/NaN exclusion, 64 B-aligned DRAM reads with arbitrary window start
  clamping, streaming fallback above 16,384 keys/core, per-row all-visible
  shortcut with optional `stats_out` counters, `DescendingScore` iterative
  heapsort, parallel inactive-row `0xFFFFFFFF` sentinel fill, Blackhole L1
  D-cache invalidation, and clean trace-replay semaphore reset.

Licensed under the Apache License 2.0. This repository's `LICENSE` contains the
applicable Apache 2.0 text.
