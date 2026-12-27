# Model and engine file formats

The byte-level formats of the portable `qwen4exp` GGUF model, the Usage Profile, the Prompt Cache's SSD files, and the Routing Trace. A writer and a reader that both follow this document need no further agreement.

- Terms are those of `GLOSSARY.md`.
- Numbers use `,` as the thousands separator. Byte ranges are half-open: `[a, b)`.
- All GGUF `ne` shapes are listed in GGUF order (`ne[0]` fastest / innermost dimension, matching `gguf::TensorInfo::ne`).

## Writers and readers

| Format | Writers | Readers |
|---|---|---|
| Portable `qwen4exp` GGUF (`--model`) | `ttiom-convert` (`build`), or external (`llama.cpp`, Unsloth) | `LOADER` (`GgufSet`), `ttiom-convert verify`, standard GGUF tools |
| Card File (`*.card.gguf`, `--model`) | `ttiom-convert card` (from HF BF16 or loadable GGUF) | `LOADER` (`GgufSet`, `validate_card_file`), `ttiom-convert verify` |
| Usage Profile, `usage-profile.shipped` | `PROFILE` | `POLICY` (`UsageProfile::load`), `PROFILE` (`compare`) |
| Usage Profile, `usage-profile.learned` | `POLICY` (`UsageProfile::save`, run by the engine) | `POLICY` |
| Prompt Cache files (`prompt_cache.ssd.dirs`) | `SsdTier` writer | `SsdTier` startup scan and `fetch` |
| Routing trace (`placement.trace`) | `PROFILE` (REF traces), `POLICY` (`TraceRecorder`) | `POLICY` (`TraceReader`), `PROFILE` (`ttiom.ref.traces`), `PLACEMENT` |

`DENSE`, `CACHE`, `HOSTEXP`, `ENGRAM`, `TOKENIZER`, `READER`, `HOST-CACHE`, and `ENGINE` never parse GGUF files directly: they access model metadata, tensor ranges, and shards through `LOADER` (`ttiom::GgufSet` and `ttiom::gguf::Reader`), and usage/trace files through `POLICY`.

## Common rules

### Magic and version

| Format | Magic | Version |
|---|---|---|
| Portable `qwen4exp` GGUF | GGUF v3, `general.architecture` = `qwen4exp` (shard 0 only) | GGUF format version 3 |
| Card File (`*.card.gguf`) | GGUF v3, `general.architecture` = `qwen4exp` + `ttiom.card.layout_version` | GGUF v3, `ttiom.card.layout_version` = 2 |
| Usage Profile | bytes 0–7 = ASCII `TTIOM-UP` | u16 major at byte 8 = 1, u16 minor at byte 10 = 0 |
| Prompt Cache object, Entry file | bytes 0–7 = ASCII `ttiompc1`, `ttiompe1` | u32 at byte 8 = 1 |
| Routing trace | bytes 0–7 = ASCII `TTIOM-RT` | u16 major at byte 8 = 2, u16 minor at byte 10 = 1 (REF traces: 1.0) |

- **Readers** reject a file whose magic or `general.architecture` differs, or whose major version they do not know. They accept any minor version of a major they know and ignore unknown GGUF keys, unknown trace record types (skipped by their size), and binary header bytes beyond the fields they know.
- **Writers** raise the minor version for additions an older reader can safely ignore, and the major version for breaking changes.

### Byte order and GGUF rules

- Little-endian everywhere: GGUF fields, payloads, binary headers, counts, and trace records. JSON is UTF-8 text.
- GGUF files are version 3, written with `gguf-py`'s `GGUFWriter` (the pinned `gguf` package in `python/pyproject.toml`). They must open with `gguf-py`'s `GGUFReader`, `ttiom::gguf::Reader`, and `llama.cpp`'s `gguf.cpp`.
- Tensor names are at most 63 bytes (`GGML_MAX_NAME` 64).
- `general.alignment` is `4096` (`UINT32`) in every portable GGUF written by `ttiom-convert`, so every tensor starts on a 4 KiB boundary for zero-copy `O_DIRECT` reads. Unmodified upstream GGUFs may omit `general.alignment` (defaulting to GGUF's 32 bytes) or use another power-of-two alignment; the engine handles alignment `< 4096` transparently via 4 KiB `O_DIRECT` widening (§ Unaligned `O_DIRECT` widening).
- No `header_pad` filler keys and no `ttiom-*` metadata keys appear in portable GGUF files. The data section begins immediately at the header end rounded up to `general.alignment`.

### Checksum

Prompt Cache files and verification tools use **pieced XXH3-128**:

- XXH3-128 from xxHash 0.8, seed 0, default secret.
- Pieces of P = 2^28 B (256 MiB). For bytes `b` of length n:
  - n ≤ P: `cs(b) = XXH3_128(b)`, the plain hash;
  - n > P: `cs(b) = XXH3_128(d_0 ‖ d_1 ‖ … ‖ d_{m−1})`, where m = ⌈n / P⌉ and `d_i` is the 16-byte canonical digest of `XXH3_128(b[i·P, min((i+1)·P, n)))`.
- The canonical digest is the 128-bit value in big-endian order: the high 64 bits, then the low 64 bits, each big-endian (`XXH128_canonicalFromHash`). Its **hex form** is 32 lowercase hex digits.
- Test vectors:

  | Input | `cs` (hex form) |
  |---|---|
  | empty | `99aa06d3014798d86001c324468d497f` |
  | ASCII `ttiom` | `cd64e49d26e81f0e365ce8d3160d61be` |
  | 2^28 zero bytes (one piece) | `e7e6e2cfd0fb193c998e510addb2da2d` |
  | 2^28 + 1 zero bytes (two pieces) | `ab48184653c398f724ecb9e333a6902c` |

- Implementations: PyPI `xxhash` (`python/pyproject.toml`) and vendored single-header `xxhash.h` v0.8.3 (`XXH_INLINE_ALL`, BSD-2-Clause, listed in `THIRD_PARTY_NOTICES.md`).

## Portable `qwen4exp` GGUF (`--model`)

One self-contained, standard `llama.cpp`-compatible `qwen4exp` GGUF v3 file (single file or `split.*` shard set) holds all weights, hyperparameters, tokenizer tables, and PLE n-gram embeddings. Both `ttiom-convert` outputs (`--quant mxfp4`, `--quant q8_0`, `--quant bf16`) and unmodified upstream `llama.cpp` / Unsloth `qwen4exp` GGUFs use this exact schema.

### Sharding and discovery

- **Single-file default**: `ttiom-convert` defaults to a single self-contained `.gguf` file (`--split-max-size 0`, omitting `split.no`, `split.count`, and `split.tensors.count`; ~44.8 GB for Qwen4-35B-A3B MXFP4).
- **Multi-shard set**: uses standard `llama.cpp` shard naming `<prefix>-<NNNNN>-of-<MMMMM>.gguf` (1-based 5-digit zero-padded indices) and carries three metadata keys on every shard:
  - `split.no` (`UINT16`): 0-based shard index `0 .. split.count - 1`.
  - `split.count` (`UINT16`): total shard count (`MMMMM`).
  - `split.tensors.count` (`INT32`): total tensor count summed across all shards.
- **Discovery**: `GgufSet` accepts any shard path (or a single-file path). It reads that file's GGUF header first; if `split.count` is absent or `<= 1`, `shard_count == 1`. Otherwise it parses `<prefix>-<NNNNN>-of-<MMMMM>.gguf`, resolves sibling paths `00001 .. MMMMM` in the same directory, and opens every shard header.
- **Metadata placement**: `general.architecture`, `qwen4exp.*`, `qwen4exp.ple.*`, and `tokenizer.ggml.*` appear on **shard 0 (`split.no == 0`) only**. Shards `1 .. split.count - 1` carry only `general.alignment` (if non-default) and `split.*`.
- **Header validation**: `GgufSet` checks before returning:
  1. Every shard parses as GGUF v3 with matching `split.count` and `split.tensors.count`, and `split.no` equal to its 0-based filename index.
  2. The sum of per-shard tensor counts equals `split.tensors.count` (for multi-shard sets).
  3. No tensor name is duplicated across shards.
  4. Shard 0 has `general.architecture == "qwen4exp"`; shards `> 0` have neither `general.architecture` nor any `qwen4exp.*` key.
  5. `qwen4exp.block_count`, `qwen4exp.expert_count`, `qwen4exp.embedding_length`, and `qwen4exp.expert_feed_forward_length` are positive; trunk layer count `n_layer = block_count - nextn_predict_layers > 0`; `nextn_predict_layers` above 1 is refused (one MTP layer only). With `nextn_predict_layers` 1, layer `D = n_layer` is the **Drafter layer** when `blk.<D>.nextn.eh_proj.weight` exists (`GgufSet::drafter_layer()`); `layers()` stays `n_layer`.
  6. Every trunk layer `L ∈ 0 .. n_layer - 1`, and the Drafter layer when there is one, has `blk.<L>.ffn_down_exps.weight` (`ne = [moe_inter, hidden, experts]`) and either fused `blk.<L>.ffn_gate_up_exps.weight` (`ne = [hidden, 2 * moe_inter, experts]`) or split `blk.<L>.ffn_gate_exps.weight` + `blk.<L>.ffn_up_exps.weight` (`ne = [hidden, moe_inter, experts]` each).

### Metadata keys

Shard 0 carries the standard `general.*`, `qwen4exp.*`, `qwen4exp.ple.*`, and `tokenizer.ggml.*` keys verified against `src.ref/llama.cpp` (`conversion/qwen4exp.py`, `conversion/qwen.py`, `src/models/qwen4exp.cpp`, `gguf-py/gguf/constants.py`).

#### General keys

| Key | ValueType | Value / Semantics |
|---|---|---|
| `general.architecture` | `STRING` | `"qwen4exp"` |
| `general.type` | `STRING` | `"model"` |
| `general.name` | `STRING` | `"Qwen4-35B-A3B"` (or upstream model name) |
| `general.alignment` | `UINT32` | `4096` on `ttiom-convert` outputs; arbitrary power of two (default `32` if omitted) on upstream GGUFs |

#### `Qwen4Args` hyperparameter keys (all fields of `src/model/dense/args.hpp`)

Every field of `Qwen4Args` is mapped below. Fields marked **fixed/derived** have no dedicated GGUF key in `qwen4exp` and are derived deterministically by `Qwen4Args::from_gguf`.

| `Qwen4Args` field | GGUF key | ValueType | Qwen4-35B-A3B value / Semantics |
|---|---|---|---|
| `hidden_size` | `qwen4exp.embedding_length` | `UINT32` | `2048` |
| `hc_count` | `qwen4exp.hyper_connection.count` | `UINT32` | `4` (must be `> 1`) |
| `hc_lowrank` | `qwen4exp.hyper_connection.low_rank` | `UINT32` | `256` |
| `rms_norm_eps` | `qwen4exp.attention.layer_norm_rms_epsilon` | `FLOAT32` | `1e-6` |
| `vocab_size` | `qwen4exp.vocab_size` (optional) | `UINT32` | `248320`; falls back to `len(tokenizer.ggml.tokens)` or `token_embd.weight` `ne[1]` |
| `num_hidden_layers` | `qwen4exp.block_count` (minus `qwen4exp.nextn_predict_layers`) | `UINT32` | `40` (`qwen4exp.nextn_predict_layers` is optional `UINT32`, default `0`; when a GGUF includes an MTP block, `block_count = 41` and `nextn_predict_layers = 1`, giving `40` trunk layers; `ttiom-convert` writes exactly that when the checkpoint has `mtp.*` tensors, § Drafter (MTP) tensors, and `block_count = 40` without `nextn_predict_layers` otherwise) |
| `layer_types` | `qwen4exp.attention.recurrent_layers` (or `qwen4exp.full_attention_interval`) | `ARRAY[BOOL]` / `UINT32` | First `num_hidden_layers` entries: `true` → `"linear_attention"` (GDN), `false` → `"full_attention"` (QSA). If absent, falls back to `qwen4exp.full_attention_interval` (default `4`: `(i + 1) % interval != 0` is linear) |
| `tie_word_embeddings` | _(derived from tensors)_ | — | `false` when `output.weight` is present; `true` when absent (tied to `token_embd.weight`) |
| `linear_num_key_heads` | `qwen4exp.ssm.group_count` | `UINT32` | `16` |
| `linear_num_value_heads` | `qwen4exp.ssm.time_step_rank` | `UINT32` | `32` |
| `linear_key_head_dim` | `qwen4exp.ssm.state_size` | `UINT32` | `128` |
| `linear_value_head_dim` | `qwen4exp.ssm.inner_size` | `UINT32` | Derived as `ssm.inner_size / ssm.time_step_rank` (`4096 / 32 = 128`) |
| `linear_conv_kernel_dim` | `qwen4exp.ssm.conv_kernel` | `UINT32` | `4` |
| `num_attention_heads` | `qwen4exp.attention.head_count` | `UINT32` | `16` |
| `num_key_value_heads` | `qwen4exp.attention.head_count_kv` | `UINT32` | `2` |
| `head_dim` | `qwen4exp.attention.key_length` | `UINT32` | `256` (`qwen4exp.attention.value_length` carries the same value) |
| `rope_theta` | `qwen4exp.rope.freq_base` | `FLOAT32` | `10000000.0` |
| `partial_rotary_factor` | `qwen4exp.rope.dimension_count` | `UINT32` | Derived as `rope.dimension_count / attention.key_length` (`64 / 256 = 0.25`); `qwen4exp.rope.dimension_sections` (`ARRAY[INT32]`, `[11, 11, 10, 0]`) is also written for `llama.cpp` |
| `output_gate_type` | _(fixed by `qwen4exp`)_ | — | `"elementwise"` (head-interleaved `[q ‖ gate]` inside `blk.L.attn_q.weight`) |
| `indexer_n_heads` | `qwen4exp.attention.indexer.head_count` | `UINT32` | `4` |
| `indexer_kv_heads` | _(fixed by `qwen4exp`)_ | — | `1` (matches `blk.L.indexer.k_proj.weight` `ne[1] = indexer_head_dim`) |
| `indexer_head_dim` | `qwen4exp.attention.indexer.key_length` | `UINT32` | `128` |
| `indexer_compress_ratio` | `qwen4exp.attention.compress_ratios` | `ARRAY[INT32]` | Length ≥ `num_hidden_layers`; `0` on GDN layers, uniform `r > 1` (`4`) on QSA layers |
| `indexer_budget` | `qwen4exp.attention.indexer.top_k` | `UINT32` | `1024` (must be divisible by `indexer_compress_ratio`) |
| `num_experts` | `qwen4exp.expert_count` | `UINT32` | `256` |
| `num_experts_per_tok` | `qwen4exp.expert_used_count` | `UINT32` | `8` |
| `moe_intermediate_size` | `qwen4exp.expert_feed_forward_length` | `UINT32` (or uniform `ARRAY[UINT32]`) | `512` |
| `shared_expert_intermediate_size` | `qwen4exp.expert_shared_feed_forward_length` | `UINT32` | `512` |
| `hidden_act` | _(fixed by `qwen4exp`)_ | — | `"silu"` |
| `norm_topk_prob` | _(fixed by `qwen4exp`)_ | — | `true` |
| `ple_layer_ids` / `engram_layers` | `qwen4exp.ple.layers` | `ARRAY[INT32]` or `ARRAY[UINT32]` | 0-based `[1]` (empty / absent when no PLE table). `engram_layers` equals `qwen4exp.ple.layers`; HF 1-based `ple_layer_ids` is each entry `+ 1` (`[2]`) |
| `ple_embed_dim` | `qwen4exp.embedding_length_per_layer_input` | `UINT32` | Key stores per-head row dim (`128`); `ple_embed_dim = ple_head_dim × (ngram_size - 1) × heads_per_ngram` (`128 × 16 = 2048`) |
| `ple_conv_kernel_size` | `qwen4exp.ple.conv_kernel` | `UINT32` | `4` |
| `ngram_size` | `qwen4exp.ple.ngram_size` | `UINT32` | `3` |
| `heads_per_ngram` | `qwen4exp.ple.heads_per_ngram` | `UINT32` | `8` (`ple_n_heads = (ngram_size - 1) × heads_per_ngram = 16`) |
| `eos_token_id` | `qwen4exp.ple.eos_token_id` | `UINT32` | `248044` (`<|endoftext|>`, primary n-gram reset token) |
| `qsa_layers` | _(derived)_ | — | Indices `i` where `layer_types[i] == "full_attention"` (`[3, 7, ..., 39]`) |
| `ngram_vocab_size_base`, `make_ngram_vocab_size_divisible_by`, `split_ngram_parts` | _(superseded by `qwen4exp.ple.*` hash arrays)_ | — | HF-only checkpoint build parameters; runtime reads exact `head_offsets` and `head_vocab_sizes` below |

Additional `qwen4exp.*` metadata keys written by `ttiom-convert` for `llama.cpp` compatibility: `qwen4exp.context_length` (`UINT32`, `262144`), `qwen4exp.attention.value_length` (`UINT32`, `256`), `qwen4exp.full_attention_interval` (`UINT32`, `4`), and `qwen4exp.rope.dimension_sections` (`ARRAY[INT32]`, `[11, 11, 10, 0]`). With an MTP layer (`mtp.*` in the checkpoint, `text_config.mtp_num_hidden_layers` = 1) it also writes `qwen4exp.nextn_predict_layers` (`UINT32`, `1`, right after `qwen4exp.block_count`) and gives `qwen4exp.attention.recurrent_layers` and `qwen4exp.attention.compress_ratios` `41` entries, the last `false` and `4` (the MTP layer is QSA), as `src.ref/llama.cpp`'s converter does.

#### PLE (`qwen4exp.ple.*`) hash-constant keys

Present whenever `qwen4exp.ple.layers` is non-empty:

| GGUF key | ValueType | Qwen4-35B-A3B value / Semantics |
|---|---|---|
| `qwen4exp.ple.layers` | `ARRAY[INT32]` or `ARRAY[UINT32]` | `[1]` (0-based linear-attention layer index; single PLE layer supported) |
| `qwen4exp.ple.ngram_size` | `UINT32` | `3` |
| `qwen4exp.ple.heads_per_ngram` | `UINT32` | `8` |
| `qwen4exp.ple.conv_kernel` | `UINT32` | `4` |
| `qwen4exp.ple.eos_token_id` | `UINT32` | `248044` (`<|endoftext|>`) |
| `qwen4exp.ple.image_token_id` | `UINT32` | Optional; if absent or `0`, falls back to `qwen4exp.ple.eos_token_id` |
| `qwen4exp.embedding_length_per_layer_input` | `UINT32` | `128` (values per PLE table row = `ple_head_dim`) |
| `qwen4exp.ple.layer_multipliers` | `ARRAY[UINT64]` | Length `ngram_size` (`3`); 45-bit odd positive hash multipliers stored as `UINT64` |
| `qwen4exp.ple.head_offsets` | `ARRAY[UINT64]` | Length `ple_n_heads` (`16`); cumulative row offsets into `per_layer_token_embd.weight` |
| `qwen4exp.ple.head_vocab_sizes` | `ARRAY[UINT64]` | Length `ple_n_heads` (`16`); prime bucket counts per head; for every head `h`, `head_vocab_sizes[h] > 0` and `head_offsets[h] + head_vocab_sizes[h] <= per_layer_token_embd.weight ne[1]` |

#### Tokenizer metadata keys

| GGUF key | ValueType | Value / Semantics |
|---|---|---|
| `tokenizer.ggml.model` | `STRING` | `"gpt2"` |
| `tokenizer.ggml.pre` | `STRING` | `"qwen4"` |
| `tokenizer.ggml.tokens` | `ARRAY[STRING]` | `vocab_size` (`248320`) token strings: base IDs `0..248043` in GPT-2 byte-to-unicode form, 276 specials as raw text, unnamed slots as `<|reserved_token_<id>|>` |
| `tokenizer.ggml.token_type` | `ARRAY[INT32]` | `vocab_size` token type codes (`1` base, `3` special/reserved, `4` control/FIM) |
| `tokenizer.ggml.merges` | `ARRAY[STRING]` | BPE merge pairs (`"<left> <right>"`) loaded from `tokenizer-compat/merges.txt` (falling back to root `merges.txt`, or `[]` when absent; 247,587 entries for Qwen4-35B-A3B), emitted for `llama.cpp` compatibility |
| `tokenizer.ggml.bos_token_id` | `UINT32` | `248044` (`<|endoftext|>`; nothing prepends it) |
| `tokenizer.ggml.eos_token_id` | `UINT32` | `248046` (`<|im_end|>`) |
| `tokenizer.chat_template` | `STRING` | Optional Jinja chat template from `tokenizer_config.json` |

`tokenizer.ggml.merges` is emitted for `llama.cpp` compatibility (`llama_vocab` requires it when `tokenizer.ggml.model == "gpt2"`). `ttiom::Tokenizer` ignores `tokenizer.ggml.merges`: Qwen4 is tiktoken-encoded (`ignore_merges = true`), where a pair's merge rank is the token ID of its concatenation.

### Tensors

All tensor names match `src.ref/llama.cpp`'s `qwen4exp` model definition. Loaders accept dense weights in `F32`, `F16`, `BF16`, or any of the 20 GGML quant types (§ Supported GGML types) and dequantize/convert them losslessly in flight during CQ0 startup upload. `ttiom-convert` emits dense linears and embeddings in `BF16` and 1-D norms / `ssm_a` / `ssm_dt.bias` / `conv1d` in `F32` (with `-0` canonicalized to `+0` and non-finite values rejected).

#### Dense, embedding, and head tensors

| GGUF tensor name | HF checkpoint source (under `model.language_model.`) | Layers | `ttiom-convert` type | GGUF `ne` (Qwen4-35B-A3B) | On-the-fly upload |
|---|---|---|---|---|---|
| `token_embd.weight` | `embed_tokens.weight` | — | `BF16` | `[2048, 248320]` | CPU `EmbeddingTable` (row-major `bf16`) |
| `output.weight` _(optional; if absent, tied to `token_embd.weight`)_ | `lm_head.weight` | — | `BF16` | `[2048, 248320]` | `kn`, `bf16`, DRAM-sharded |
| `output_hc_norm.weight` | `hyper_connection_mixer.hc_norm.weight` | — | `F32` | `[2048, 4]` or `[8192]` | `nk` `[1, 8192]`, `bf16` |
| `output_hc_down.weight` | `hyper_connection_mixer.input_mix_weight_down.weight` | — | `BF16` | `[8192, 256]` | `kn`, `bf16` |
| `output_hc_up.weight` | `hyper_connection_mixer.input_mix_weight_up.weight` | — | `BF16` | `[256, 8192]` | `kn`, `bf16` |
| `blk.L.hc_attn_norm.weight` | `layers.L.attn_hyper_connection.hc_norm.weight` | 0–39 | `F32` | `[2048, 4]` or `[8192]` | `nk` `[1, 8192]`, `bf16` |
| `blk.L.hc_attn_down_inject.weight` _(fused)_ or `blk.L.hc_attn_down.weight` + `blk.L.hc_attn_inject.weight` _(split)_ | `layers.L.attn_hyper_connection.{input_mix_weight_down,block_inject_weight}.weight` | 0–39 | `BF16` | `[8192, 260]` _(fused)_ or `[8192, 256]` + `[8192, 4]` _(split)_ | fused/padded `kn` `[8192, 384]`, `bf16` |
| `blk.L.hc_attn_up.weight` | `layers.L.attn_hyper_connection.input_mix_weight_up.weight` | 0–39 | `BF16` | `[256, 8192]` | `kn`, `bf16` |
| `blk.L.hc_ffn_norm.weight` | `layers.L.mlp_hyper_connection.hc_norm.weight` | 0–39 | `F32` | `[2048, 4]` or `[8192]` | `nk` `[1, 8192]`, `bf16` |
| `blk.L.hc_ffn_down_inject.weight` _(fused)_ or `blk.L.hc_ffn_down.weight` + `blk.L.hc_ffn_inject.weight` _(split)_ | `layers.L.mlp_hyper_connection.{input_mix_weight_down,block_inject_weight}.weight` | 0–39 | `BF16` | `[8192, 260]` _(fused)_ or `[8192, 256]` + `[8192, 4]` _(split)_ | fused/padded `kn` `[8192, 384]`, `bf16` |
| `blk.L.hc_ffn_up.weight` | `layers.L.mlp_hyper_connection.input_mix_weight_up.weight` | 0–39 | `BF16` | `[256, 8192]` | `kn`, `bf16` |
| `blk.L.attn_qkv_gate.weight` _(fused)_ or `blk.L.attn_qkv.weight` + `blk.L.attn_gate.weight` _(split)_ | `layers.L.linear_attn.{in_proj_qkv,in_proj_z}.weight` | GDN (`L mod 4 ≠ 3`) | `BF16` | `[2048, 12288]` _(fused)_ or `[2048, 8192]` + `[2048, 4096]` _(split)_ | split into `qkv` `kn` `[2048, 8192]` + `z` `kn` `[2048, 4096]`, `bf16` |
| `blk.L.ssm_conv1d.weight` | `layers.L.linear_attn.conv1d.weight` | GDN | `F32` | `[4, 8192]` | transpose GGUF `[8192, 4]` → tap-major `[4, 8192]`, `bf16` |
| `blk.L.ssm_dt.bias` | `layers.L.linear_attn.dt_bias` | GDN | `F32` | `[32]` | `nk` `[1, 32]`, `bf16` |
| `blk.L.ssm_a` | `layers.L.linear_attn.A_log` (stored as `-exp(A_log)`) | GDN | `F32` | `[32]` | `nk` `[1, 32]`, `bf16` |
| `blk.L.ssm_beta_alpha.weight` _(fused)_ or `blk.L.ssm_beta.weight` + `blk.L.ssm_alpha.weight` _(split)_ | `layers.L.linear_attn.{in_proj_b,in_proj_a}.weight` | GDN | `BF16` | `[2048, 64]` _(fused)_ or `[2048, 32]` + `[2048, 32]` _(split)_ | split into `b` `kn` `[2048, 32]` + `a` `kn` `[2048, 32]`, `bf16` |
| `blk.L.ssm_norm.weight` | `layers.L.linear_attn.norm.weight` | GDN | `F32` | `[128]` | `nk` `[1, 128]`, `bf16` |
| `blk.L.ssm_out.weight` | `layers.L.linear_attn.out_proj.weight` | GDN | `BF16` | `[4096, 2048]` | `kn`, `bf16` |
| `blk.L.attn_qkv.weight` _(fused)_ or `blk.L.attn_q.weight` + `blk.L.attn_k.weight` + `blk.L.attn_v.weight` _(split)_ | `layers.L.self_attn.{q_proj,k_proj,v_proj}.weight` | QSA (`L mod 4 = 3`) | `BF16` | `[2048, 9216]` _(fused)_ or `[2048, 8192]` + `[2048, 512]` + `[2048, 512]` _(split)_ | TT RoPE-permute `q` (q-half) and `k`; upload `q`, `k`, `v` `kn`, `bf16` |
| `blk.L.attn_output.weight` | `layers.L.self_attn.o_proj.weight` | QSA | `BF16` | `[4096, 2048]` | `kn`, `bf16` |
| `blk.L.attn_q_norm.weight` | `layers.L.self_attn.q_norm.weight` | QSA | `F32` | `[256]` | TT RoPE-permute; `nk` `[1, 256]`, `bf16` |
| `blk.L.attn_k_norm.weight` | `layers.L.self_attn.k_norm.weight` | QSA | `F32` | `[256]` | TT RoPE-permute; `nk` `[1, 256]`, `bf16` |
| `blk.L.indexer.q_proj.weight` | `layers.L.self_attn.indexer.index_qk_proj.weight[:512]` | QSA | `BF16` | `[2048, 512]` | concatenate with `k_proj`, TT RoPE-permute; `kn` `[2048, 640]`, `bf16` |
| `blk.L.indexer.k_proj.weight` | `layers.L.self_attn.indexer.index_qk_proj.weight[512:]` | QSA | `BF16` | `[2048, 128]` | concatenated after `q_proj` above |
| `blk.L.indexer.q_norm.weight` | `layers.L.self_attn.indexer.q_layernorm.weight` | QSA | `F32` | `[128]` | TT RoPE-permute; `nk` `[1, 128]`, `bf16` |
| `blk.L.indexer.k_norm.weight` | `layers.L.self_attn.indexer.k_layernorm.weight` | QSA | `F32` | `[128]` | TT RoPE-permute; `nk` `[1, 128]`, `bf16` |
| `blk.L.ple_key.weight` | `layers.L.ple.key_proj.weight` | PLE (`1`) | `BF16` | `[2048, 8192]` | `kn`, `bf16` |
| `blk.L.ple_value.weight` | `layers.L.ple.value_proj.weight` | PLE (`1`) | `BF16` | `[2048, 2048]` | `kn`, `bf16` |
| `blk.L.ple_norm_key.weight` | `layers.L.ple.norm_key.weight` | PLE (`1`) | `F32` | `[2048, 4]` or `[8192]` | `nk` `[1, 8192]`, `bf16` |
| `blk.L.ple_norm_query.weight` | `layers.L.ple.norm_query.weight` | PLE (`1`) | `F32` | `[2048, 4]` or `[8192]` | `nk` `[1, 8192]`, `bf16` |
| `blk.L.ple_norm_conv.weight` | `layers.L.ple.norm_conv.weight` | PLE (`1`) | `F32` | `[2048, 4]` or `[8192]` | `nk` `[1, 8192]`, `bf16` |
| `blk.L.ple_conv1d.weight` | `layers.L.ple.conv1d.weight` | PLE (`1`) | `F32` | `[4, 1, 8192]` or `[4, 8192]` | transpose GGUF `[8192, 4]` → tap-major `[4, 8192]`, `bf16` |
| `blk.L.ffn_gate_inp.weight` | `layers.L.mlp.gate.weight` | 0–39 | `BF16` | `[2048, 256]` | `kn`, `bf16` |
| `blk.L.ffn_gate_inp_shexp.weight` | `layers.L.mlp.shared_expert_gate.weight` | 0–39 | `F32` or `BF16` | `[2048]` or `[2048, 1]` | `kn` `[2048, 1]` (padded `[2048, 32]`), `bf16` |
| `blk.L.ffn_gate_shexp.weight` | `layers.L.mlp.shared_expert.gate_proj.weight` | 0–39 | `BF16` | `[2048, 512]` | `kn`, `bf16` |
| `blk.L.ffn_up_shexp.weight` | `layers.L.mlp.shared_expert.up_proj.weight` | 0–39 | `BF16` | `[2048, 512]` | `kn`, `bf16` |
| `blk.L.ffn_down_shexp.weight` | `layers.L.mlp.shared_expert.down_proj.weight` | 0–39 | `BF16` | `[512, 2048]` | `kn`, `bf16` |

- **Fused vs split variants**: All five fused/split tensor pairs must be accepted by `GgufSet` and `DENSE`:
  1. `blk.L.attn_qkv_gate.weight` vs `blk.L.attn_qkv.weight` + `blk.L.attn_gate.weight` (GDN layers).
  2. `blk.L.hc_{attn,ffn}_down_inject.weight` vs `blk.L.hc_{attn,ffn}_down.weight` + `blk.L.hc_{attn,ffn}_inject.weight` (all layers).
  3. `blk.L.ssm_beta_alpha.weight` vs `blk.L.ssm_beta.weight` + `blk.L.ssm_alpha.weight` (GDN layers).
  4. `blk.L.attn_qkv.weight` vs `blk.L.attn_q.weight` + `blk.L.attn_k.weight` + `blk.L.attn_v.weight` (QSA layers).
  5. `blk.L.ffn_gate_up_exps.weight` vs `blk.L.ffn_gate_exps.weight` + `blk.L.ffn_up_exps.weight` (routed experts, below).
- **Optional tied `output.weight`**: if `output.weight` is absent, `DENSE` loads `token_embd.weight` as the LM head weight.
- **The Drafter layer** (Qwen4's MTP layer, `blk.40.*`) is loaded from `--drafter`'s file when set, else from `--model`'s own Drafter layer, else not at all (`docs/engine.md` § Command line `--drafter`). A `--drafter` file opens **Drafter-only** (`GgufSet::Contents::drafter`): llama.cpp's MTP-only layout (Unsloth's `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`: `block_count` 41, `nextn_predict_layers` 1, only `blk.40.*`, `token_embd` and `output`) or a full GGUF, with the trunk checks of 6 skipped and the Drafter layer's experts checked; a file without a Drafter layer is refused. Its QSA layer tensors load as a Backbone QSA layer's (`layers.40.*`, the same transforms); `nextn.eh_proj` [2h, h] splits into `mtp.fc_embedding` (input columns 0 … h−1) and `mtp.fc_hidden` (h … 2h−1); `nextn.enorm` → `mtp.pre_fc_norm_embedding`, `nextn.hnorm` → `mtp.pre_fc_norm_hidden`, `nextn.hc_head_*` → `mtp.hyper_connection_mixer.*` (norms − 1 as the Backbone's); its routed experts go on the device as `DrafterExperts` (`docs/EXPERT-PLACEMENT.md` § 1). The Drafter's `token_embd`, `output` and any `nextn.embed_tokens` / `nextn.shared_head_*` are never loaded: it uses the Backbone's. Vision tensors (`model.visual.*`) are excluded by `ttiom-convert`.

#### Drafter (MTP) tensors

When the checkpoint has `mtp.*` tensors, `ttiom-convert` writes the Drafter as layer `blk.40` (`L` = `num_hidden_layers`), with llama.cpp's names and shapes (`src.ref/llama.cpp/conversion/qwen4exp.py`, `src/models/qwen4exp.cpp`), after layer 39's tensors and before `per_layer_token_embd.weight`: 30 tensors, the 24 a trunk QSA layer has (no PLE) from `mtp.layers.0.*`, converted exactly as the trunk's (`blk.40.<t>` from `mtp.layers.0.<s>` wherever `blk.L.<t>` comes from `layers.L.<s>`; its Routed Experts in the Backbone's type, `MXFP4` by RTN even with `--hessians`, whose expert statistics cover layers 0–39 only), plus six of its own:

| GGUF tensor name | HF checkpoint source | `ttiom-convert` type | GGUF `ne` (Qwen4-35B-A3B) | Transform |
|---|---|---|---|---|
| `blk.40.nextn.eh_proj.weight` | `mtp.fc_embedding.weight`, `mtp.fc_hidden.weight` (`[2048, 2048]` each) | `BF16` | `[4096, 2048]` | `cat([fc_embedding, fc_hidden], dim=1)`: input columns `0..2047` the embedding, `2048..4095` the hidden state |
| `blk.40.nextn.enorm.weight` | `mtp.pre_fc_norm_embedding.weight` | `F32` | `[2048]` | `+1` |
| `blk.40.nextn.hnorm.weight` | `mtp.pre_fc_norm_hidden.weight` | `F32` | `[8192]` | `+1` |
| `blk.40.nextn.hc_head_norm.weight` | `mtp.hyper_connection_mixer.hc_norm.weight` | `F32` | `[8192]` | `+1` |
| `blk.40.nextn.hc_head_down.weight` | `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | `BF16` | `[8192, 256]` | verbatim |
| `blk.40.nextn.hc_head_up.weight` | `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | `BF16` | `[256, 8192]` | verbatim |

Every `mtp.*` checkpoint tensor maps to exactly one output tensor: `ttiom-convert` rejects an unmapped one, a missing one, or an MTP layer count other than `1`.

#### Stacked Routed Expert tensors

Each trunk layer `L ∈ 0..39` stores stacked 3-D expert tensors packing experts `E = 0..255` back to back:

| GGUF tensor name | HF checkpoint source (`E = 0..255`) | `ttiom-convert` type (`mxfp4` / `q8_0` / `bf16`) | GGUF `ne` | Slice bytes / expert (`MXFP4`) |
|---|---|---|---|---|
| `blk.L.ffn_gate_exps.weight` | `layers.L.mlp.experts.gate_up_proj[E, 0:512]` | `MXFP4` / `Q8_0` / `BF16` | `[2048, 512, 256]` | `557,056` |
| `blk.L.ffn_up_exps.weight` | `layers.L.mlp.experts.gate_up_proj[E, 512:1024]` | `MXFP4` / `Q8_0` / `BF16` | `[2048, 512, 256]` | `557,056` |
| `blk.L.ffn_gate_up_exps.weight` _(fused alternative)_ | `layers.L.mlp.experts.gate_up_proj[E]` | _(accepted on read)_ | `[2048, 1024, 256]` | `1,114,112` (`557,056` gate + `557,056` up) |
| `blk.L.ffn_down_exps.weight` | `layers.L.mlp.experts.down_proj[E]` | `MXFP4` / `Q8_0` / `BF16` | `[512, 2048, 256]` | `557,056` |

- **`block_mxfp4` (17 B per 32 weights along `K`)**: byte 0 is the shared E8M0 scale `e`; bytes `1..16` are 32 packed FP4 E2M1 nibbles, where byte `1 + j` (`j = 0..15`) holds element `j` in its low nibble (`bits 0..3`) and element `16 + j` in its high nibble (`bits 4..7`), matching `ggml`'s `block_mxfp4`. `ttiom-convert --quant mxfp4` canonicalizes `-0` nibbles (`0x8`) to `+0` (`0x0`) and rejects E8M0 `0xFF` (NaN).
- **Qwen4 MXFP4 expert size**: each matrix is `557,056 B` (`136 × 4,096 B`, naturally 4 KiB-aligned), giving `1,671,168 B` per expert and `17,112,760,320 B` across all 10,240 experts.

#### PLE / Engram table tensors

| GGUF tensor name | HF checkpoint source | `ttiom-convert` type | GGUF `ne` | Bytes (`Q8_0`) |
|---|---|---|---|---|
| `per_layer_token_embd.weight` | `layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` concatenated along dim 0 | `Q8_0` (for `mxfp4`/`q8_0`) or `BF16` (for `bf16`); loader accepts `Q8_0`, `F8_E4M3` (43), `BF16`, `F16`, or any supported GGML quant type whose `block_elems` divides `ple_head_dim` | `[128, 160003584]` (`[ple_head_dim, ple_rows]`) | `21,760,487,424` |
| `per_layer_token_embd.scale` _(optional)_ | `layers.1.ple.ple_embedding.ngram_embedding.weight_scale` | _(omitted unless `F8_E4M3`)_ | `[1]` (`F32`) | `4` |

- **Unpadded 1-`pread`/row layout**: no 4 KiB block padding between rows. Requires `ple_head_dim % b == 0` (256-element super-block quants such as `Q2_K`–`Q6_K`, `IQ1_*`–`IQ3_*`, and `IQ4_XS` do not apply when `ple_head_dim = 128`; loaders reject any tensor where `ne[0] % b != 0`). With row byte width `row_bytes = (ple_head_dim / b) * s` (`136 B` for `Q8_0`, `128 B` for `F8_E4M3`, `256 B` for `BF16`/`F16`), row `r` starts at shard byte offset `tensor_data_offset + r * row_bytes` and is fetched by a single `pread` per distinct row ID.
- **FP8 scale**: when `per_layer_token_embd.weight` has type `F8_E4M3` (`43`) and `per_layer_token_embd.scale` (`F32`, `[1]`) is present, `RowReader` multiplies every dequantized row element by the scalar scale before narrowing to `bf16`.

#### Supported GGML types and stacked-slice offset formula

`ttiom::gguf::Type` supports all 20 GGML quantization types plus dense/PLE types (`F32 = 0`, `F16 = 1`, `I8 = 24`, `I32 = 26`, `I64 = 27`, `BF16 = 30`, `F8_E4M3 = 43`):

| Family | `gguf::Type` | ID | `block_elems` (`b`) | `block_bytes` (`s`) |
|---|---|---:|---:|---:|
| Unquantized | `F32` | 0 | 1 | 4 |
| Unquantized | `F16` | 1 | 1 | 2 |
| Unquantized | `BF16` | 30 | 1 | 2 |
| FP8 (PLE) | `F8_E4M3` | 43 | 1 | 1 |
| MXFP4 | `MXFP4` | 39 | 32 | 17 |
| Legacy / simple quants | `Q4_0` | 2 | 32 | 18 |
| Legacy / simple quants | `Q4_1` | 3 | 32 | 20 |
| Legacy / simple quants | `Q5_0` | 6 | 32 | 22 |
| Legacy / simple quants | `Q5_1` | 7 | 32 | 24 |
| Legacy / simple quants | `Q8_0` | 8 | 32 | 34 |
| K-quants | `Q2_K` | 10 | 256 | 84 |
| K-quants | `Q3_K` | 11 | 256 | 110 |
| K-quants | `Q4_K` | 12 | 256 | 144 |
| K-quants | `Q5_K` | 13 | 256 | 176 |
| K-quants | `Q6_K` | 14 | 256 | 210 |
| I-quants | `IQ2_XXS` | 16 | 256 | 66 |
| I-quants | `IQ2_XS` | 17 | 256 | 74 |
| I-quants | `IQ3_XXS` | 18 | 256 | 98 |
| I-quants | `IQ1_S` | 19 | 256 | 50 |
| I-quants | `IQ4_NL` | 20 | 32 | 18 |
| I-quants | `IQ3_S` | 21 | 256 | 110 |
| I-quants | `IQ2_S` | 22 | 256 | 82 |
| I-quants | `IQ4_XS` | 23 | 256 | 136 |
| I-quants | `IQ1_M` | 29 | 256 | 56 |

**Stacked-slice offset formula.** For a stacked tensor of type `T` with `ne = [K, N, experts]` and block traits `(b, s)` (requiring `K % b == 0`; loaders reject any tensor where `ne[0] % b != 0`), `row_bytes = (K / b) * s`, `slice_bytes = N * row_bytes`, and `A = tensor.offset` (absolute byte offset in its shard):

- **Split (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`)**: expert `E` occupies `[A + E * slice_bytes, A + (E + 1) * slice_bytes)`.
- **Fused (`ffn_gate_up_exps`, `N = 2 * moe_inter`)**: let `half_bytes = moe_inter * row_bytes`; expert `E`'s gate occupies `[A + E * 2 * half_bytes, A + E * 2 * half_bytes + half_bytes)` and up occupies `[A + E * 2 * half_bytes + half_bytes, A + (E + 1) * 2 * half_bytes)`.

A layer's three expert matrices may reside in different shards and may have different quant types (per-layer, per-matrix mixed quants, as in Unsloth dynamic GGUFs). A Host Cache slot stores an expert's three slices contiguously `[gate | up | down]`, rounded up to a 4 KiB multiple for its `Size Class`.

### Unaligned `O_DIRECT` widening

Upstream GGUFs commonly use `general.alignment = 32` (GGUF's default), so stacked expert slices can start or end off 4 KiB boundaries. `reader::Reader` handles alignment transparently:

- When `offset % 4096 == 0`, `size % 4096 == 0`, and `dst` is 4 KiB-aligned, `Reader` performs a zero-copy `O_DIRECT` `pread` directly into `dst`.
- Otherwise, when `ceil_4k(offset + size) <= file_size`, `Reader` widens the read to `[floor_4k(offset), ceil_4k(offset + size))` (a 4 KiB-multiple count), reads via `O_DIRECT` into a per-worker 4 KiB-aligned scratch buffer, and copies the exact requested sub-range `[offset, offset + size)` into `dst`.
- When `ceil_4k(offset + size) > file_size` (a slice touching a final partial 4 KiB block of an unaligned file), `Reader` falls back to buffered `pread` for `[offset, offset + size)` so Linux `O_DIRECT` never fails with `EINVAL` on a non-block-multiple count.

### Weight conventions vs HF checkpoint

To remain byte-compatible with `src.ref/llama.cpp` (`conversion/qwen4exp.py`, `conversion/qwen.py`), `qwen4exp` GGUFs apply four weight conventions on disk relative to the HF BF16 checkpoint:

1. **Norm gammas (`+1` folded)**: Gemma-style zero-centred gammas are stored with `+1` already applied on disk for every norm (`output_hc_norm`, `blk.L.hc_{attn,ffn}_norm`, `blk.L.attn_{q,k}_norm`, `blk.L.indexer.{q,k}_norm`, `blk.L.ple_norm_{key,query,conv}`, `blk.40.nextn.{enorm,hnorm,hc_head_norm}`) **except** `blk.L.ssm_norm.weight` (`linear_attn.norm.weight`), which is stored verbatim (it is already centred on 1 in HF). `DENSE` therefore uses GGUF norm gammas directly without adding `+1`.
2. **`ssm_a` stored as `-exp(A_log)`**: `blk.L.ssm_a` holds `-exp(linear_attn.A_log)` (already negative decay rate). `DENSE` loads `ssm_a` directly (or converts if a stage expects `A_log`, preserving the exact math).
3. **Linear-attention V-head tiled broadcast reorder**: when `linear_num_key_heads != linear_num_value_heads` (`16` vs `32`, `r = num_v / num_k = 2`), HF stores V heads grouped by K head `[G0_v0..v{r-1}, G1_v0..v{r-1}, ...]` while `qwen4exp` GGUF stores them in tiled broadcast order `[G0_v0, G1_v0, ..., G0_v1, G1_v1, ...]` (permuting axes `(num_k_heads, num_v_per_k, head_dim) -> (num_v_per_k, num_k_heads, head_dim)`) across all GDN tensors:
   - V output rows of `blk.L.attn_qkv.weight` (or the V slice of `blk.L.attn_qkv_gate.weight`);
   - output rows of `blk.L.attn_gate.weight` (or the gate slice of `blk.L.attn_qkv_gate.weight`);
   - V channels of `blk.L.ssm_conv1d.weight`;
   - elements of `blk.L.ssm_a` and `blk.L.ssm_dt.bias`;
   - output rows of `blk.L.ssm_beta.weight`, `blk.L.ssm_alpha.weight` (or both halves of `blk.L.ssm_beta_alpha.weight`);
   - input columns of `blk.L.ssm_out.weight`.
   `DENSE` either consumes tiled order or un-reorders V heads back to grouped order during startup upload so GDN device stages match HF numerics identically.
4. **Non-TT-permuted RoPE on disk**: QSA `attn_q`, `attn_k`, `attn_q_norm`, `attn_k_norm`, `indexer.q_proj`, `indexer.k_proj`, `indexer.q_norm`, and `indexer.k_norm` are stored in standard upstream HF order on disk (`rotate_half` on the first `r = head_dim * partial_rotary_factor = 64` dims). TT's device RoPE permutation — moving non-rotary dims first and interleaving adjacent rotary pairs at the end (`new[j] = old[r + j]` for `j < d - r`, `new[d - r + 2i] = old[i]`, `new[d - r + 2i + 1] = old[i + r/2]` for `i < r/2`) — is applied on the fly by `DENSE` during startup upload.

### In-memory device layouts

These layouts exist only in host staging/upload buffers and device DRAM — never on disk and never in the Host Cache:

#### Dense `TILED_NFACES` tile layout (`DENSE`)

During startup upload, `DENSE` dequantizes/converts each GGUF dense tensor losslessly to `fp32`/`bf16`, applies its in-flight transforms (TT RoPE permutation on QSA/indexer `q`/`k` weights and norms; `down_inject` fusion placing the 4 `hc_*_inject` rows at tile-aligned columns `256, 288, 320, 352` of `kn [8192, 384]`; V-head reorder if needed; transpose to `kn` for linear weights and transpose `ssm_conv1d.weight` / `ple_conv1d.weight` from GGUF channel-major `[8192, 4]` to tap-major `[4, 8192]`; 1-D `[C]` treated as `[1, C]` `nk`), zero-pads `R` and `C` to multiples of 32 (`Rt = ⌈R/32⌉`, `Ct = ⌈C/32⌉`), and packs each 32×32 tile into 4 × 16×16 faces in tt-metal's `TILED_NFACES` order:

- Element `(r, c)`: tile `t = ⌊r/32⌋·Ct + ⌊c/32⌋`, local `(i, j) = (r mod 32, c mod 32)`, face `f = 2·⌊i/16⌋ + ⌊j/16⌋` (0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right), face row `fr = i mod 16`, face column `fc = j mod 16`, in-tile index `m = 256·f + 16·fr + fc`.
- `bf16`: `2,048 B/tile`, element at `t·2048 + 2m`. `fp32`: `4,096 B/tile`, element at `t·4096 + 4m`.

#### Coded Form `bfp4_b` `1,088 B` page layout (`CACHE`, all-`MXFP4` models)

When every routed expert tensor in the GGUF has type `GGML_TYPE_MXFP4`, `CACHE` converts raw `block_mxfp4` matrices `W [N, K]` (`N % 32 == 0`, `K % 64 == 0`, `Rt = N/32`, `Ct = K/32`) via AVX-512 SIMD in the Promotion staging buffer into `P = Rt·Ct / 2 = 512` pages of `1,088 B` (`557,056 B`/matrix, `1,671,168 B`/expert) for `ttiom::ops::mxfp4_matmul`:

- Page `p` (`0 ≤ p < P`) holds adjacent 32×32 tiles `A = (tr, tc)` and `B = (tr, tc + 1)` (`tr = ⌊2p / Ct⌋`, `tc = 2p mod Ct`):

  | Page bytes | Content |
  |---|---|
  | `0..511` | Tile A codes in `bfp4_b` face order: byte `128f + 8fr + b` (`b = 0..7`) holds elements `m = 256f + 16fr + 2b` (low nibble) and `m + 1` (high nibble) |
  | `512..543` | Tile A exponents: byte `512 + i` holds `e[i] = s + 1` for tile row `i = 0..31` |
  | `544..575` | Tile B exponents: byte `544 + i` holds `e[i] = s + 1` for tile row `i = 0..31` |
  | `576..1087` | Tile B codes in `bfp4_b` face order |

- **Nibble remap**: `5 ↔ 6`, `13 ↔ 14` (so the device decode identifies magnitudes 4.0 and 6.0 from mantissa bit 21 alone), `8 (−0) → 0 (+0)` (Blackhole's `bfp4_b` unpacker reads sign-1 magnitude-0 as `−inf`); all other nibbles unchanged.
- **Scale bounds**: any E8M0 scale byte `s < 3 || s > 252` fails the Promotion naming the matrix.

#### Uniform `bfp8_b` `1,088 B` tile layout (`CACHE`, non-`MXFP4` or mixed-quant models)

When any routed expert tensor in the GGUF is non-`MXFP4` (e.g. `Q8_0`, `Q6_K`, `Q4_K`, `BF16`, `F16`, or Unsloth mixed quants), `CACHE` dequantizes each promoted expert matrix `W [N, K]` (`nk` orientation, `N` and `K` multiples of 32) and packs it via AVX-512 SIMD in Promotion staging into `P = Rt·Ct = N·K / 1024 = 1,024` tiles of `1,088 B` (`1,114,112 B`/matrix, `3,342,336 B`/expert) for `ttiom::ops::bfp8_slot_matmul` (`HiFi4`):

| Page bytes | Content |
|---|---|
| `0..63` | Shared exponent `e` of face row `(f, fr)` at byte `16f + fr`: largest biased fp32 exponent of its 16 values along `K`; `0` for an all-zero row |
| `64..1087` | Element `m` at byte `64 + m`: bit 7 sign, bits `0..6` magnitude `q` (no hidden bit); `0x80` (`−0`) canonicalized to `0x00` |

- **Value**: `(−1)^sign · q · 2^(e − 133)`, with nonzero face-row exponent `e ∈ [7, 254]`.
- **Slot tensors**: one per `(layer, matrix)`, `[1, S_l, P, 272]` `UINT32`, `ROW_MAJOR`, DRAM-interleaved, one `1,088 B` page per row (`P = 512` for `bfp4_b`, `P = 1,024` for `bfp8_b`), keeping `ExpertCache` and Promotion staging form-agnostic.

#### Q8 code + scale layout (`OP-Q8-CODE-MATMUL`)

`ttiom::ops::q8_code_matmul` stores a Q8_0 weight chunk `W [K, N]` (K and N multiples of 32) as bank-local N-major `BFLOAT8_B` `kn` tiles (`1,088 B`; `kn` = 32 K rows × 32 N columns per tile) plus one 64-byte scale strip per code tile:

- **Code tile** `(K-tile, N-tile)`: 32 K rows × 32 N columns in the `bfp8_b` 1,088 B layout (exponents `0..63`, element bytes `64..1087`). A face-row group (16 outputs at one K, one face column half) shares one exponent `e`; element byte bit 7 is the sign and bits `0..6` the magnitude `q`:
  - `e = 133`: value `(-1)^sign · q`, exact for int8 codes `|q| <= 127`;
  - `e = 134`: value `(-1)^sign · 2q`, used when a group contains `-128` and all 16 codes are even (`-128` becomes magnitude `64`);
  - `e = 0`: all-zero group (zero bytes).
  A group containing `-128` next to an odd code is rejected (`Q8CodeError::NonRepresentableGroup`) without modifying codes.
- **Scale strip**: 32 little-endian binary16 words in output order (`n = 0..31` of the N-tile) for that K-tile (`64 B`). Scales are stored bit-exactly and widened to FP32 exactly on device (subnormals included).
- **Bank-local order**: logical tiles `(k_tile, n_tile)` are permuted by `pack_bank_local_nmajor_inplace` into `nt_per_bank` rows of `banks * kt` tile slots; padding tiles are zero. The code tensor is `[1, 1, nt_per_bank · 32, banks · K]` `BFLOAT8_B` TILE `WIDTH_SHARDED` DRAM; the scale tensor is `[1, 1, nt_per_bank, banks · kt · 32]` `UINT16` ROW_MAJOR `WIDTH_SHARDED` DRAM over the same DRAM grid (shard `{nt_per_bank, kt · 32}`), so both use the same `(nl · kt + k)` tile offset per bank.
- **Head chunks**: a chunked `lm_head.weight` is one code allocation plus its scale partner per head chunk, each at the table's chunk width (`chunk_tiles · 32` columns, `pack_q8_0_bank_local` over that chunk's columns with the remaining tail columns zero-padded and counting toward `padded_bytes`). Chunk `c` covers logical columns `[c · chunk_cols, (c + 1) · chunk_cols)`.
- **Fused GR down (K-sharded)**: the fused `down_inject`/final-down matrix stores code `[1, 1, N_packed, K]` `BFLOAT8_B` TILE `WIDTH_SHARDED` DRAM (the existing `gr_down_weight_memory_config` shape) in `pack_gr_down_inplace` `[nt, kt]` K-sharded page order, and a scale partner `[1, 1, N_packed / 32, K]` `UINT16` ROW_MAJOR `WIDTH_SHARDED` DRAM (shard `{N_packed / 32, K / banks}`) holding one 32-word strip per local code tile in the same `[nt, kt]` order. The original binary16 `d` is stored; `gr_down` applies its 1/4 factor after widening, and codes are never pre-folded or cast through BF16.
- **Sizes**: `q8_code_geometry(k, n, banks)` and `q8_code_checked_bytes(k, n, banks, code_bytes, scale_bytes)` validate every chunk and report useful vs padded tiles/bytes. Useful traffic is `1,088 + 64 = 1,152 B` per 1,024 weights = **`1.125 B/weight` (`9.0 bpw`)**, before padding. `pack_q8_0_bank_local` packs raw GGML `block_q8_0` (`34 B`: fp16 `d` + 32 int8 `q`) blocks preserving file values; `pack_bf16_bank_local` is the numeric opt-in BF16 carrier (`amax/127`, RNE); `Q8CodeReader` decodes packed chunks on the host. Zero padding (padding bank slots, GR inject gaps, head tails) is deterministic, and a non-representable group falls back to the matrix's stored legacy producer/plan rather than clamping `-128`.

### Dense weight upload policy and byte accounting

Measured defaults for Qwen4-35B-A3B (`015-QW4-PERF/WEIGHTS/WEIGHTS-SWEEP`; `docs/engine.md` § Configuration, `docs/BENCHMARKS.md` § Portable GGUF dense sweep):

| Config key | Default | Scope / Effect |
|:--|:--|:--|
| `qwen4.dense_stream` | `true` | Routes eligible standalone whole-tile dense projections through `ttiom::ops::dense_stream` on `BankLocalNMajor` weights (Exact order by default for mixer sites; `false` restores legacy `ds::Linear`/`ttnn::matmul` bitwise) |
| `qwen4.dense_reordered` | `false` | Opt-in Reordered K-order for the five `STREAM-REST` standalone families (`ple.kv_proj` under `engram_fused=true` or `ple.key_proj`/`ple.value_proj` under `engram_fused=false`, unfused `q_proj`, unfused `*input_mix_weight_up`, Drafter `mtp.fc_*`); kept `false` by default (`FINAL-BENCH-GATE` verified `33/33` PASS on Full 500K Long Gate with `false`; enabling it caused `7/33` full Long Gate failures) |
| `qwen4.dense_auto_bfp8` | `true` | Automatically packs eligible pre-quantized dense sources (`Q6_K`, `Q5_K`, `Q4_K`, `MXFP4`) into `bfp8_b` from FP32 at existing fidelity, leaving protected families (`router`, `engram`, `qsa_indexer`, `gdn_ab`, `norm`, `conv`, `mtp`), `Q8_0`, `BF16`/`F16`/`F32`, and I-quants unchanged |
| `qwen4.dense_q8_codes` | `false` | Opt-in exact `Q8Code` (`BFLOAT8_B` code + binary16 scale, `HiFi4`) for eligible `Q8_0` dense sources (`docs/BENCHMARKS.md` § Q8_0 code gate) |
| `qwen4.dense_lossy` / `qwen4.dense_lossy_fidelity` | `""` / `""` | Opt-in Numeric BF16 dense families and fidelity overrides; both remain off by default (`docs/perf/exp/261223-LOSSY-DENSE.md`) |

Backbone (excluding `mtp.*` and Drafter `layers.40.*`) logical useful bytes vs tile, chunk, and bank padding (`device_memory.dense_plan`, `0` extra reads on all six files). With `qwen4.engram_fused=true` (default), `ple.kv_proj` replaces separate `ple.key_proj` + `ple.value_proj` (`809` backbone matrices; primary default digest **`4427788f1e7e9022cce21fdbabe671ef`** with identical byte totals `4,633.59` useful / `4,748.81` padded MB/tok and `4,530.0 MiB` `weights`). Setting `qwen4.engram_fused=false` (`810` backbone matrices) reproduces the `weights-sweep-r1` campaign digests listed below:

| File / Plan | Digest (`engram_fused=false`; `HEAD` default) | Useful MB/tok | Tile pad MB | Chunk pad MB | Bank pad MB | Total padded MB/tok | Device `weights` |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Primary MXFP4 (`default`) | `3ae2d6e6…` (`HEAD`: `4427788f1e7e9022cce21fdbabe671ef`) | 4,633.59 | +99.49 | +0.40 | +15.33 | 4,748.81 | 4,530.0 MiB |
| `UD-Q4_K_XL` (`all-off`) | `afbe808b43d1877496b353c10de84d53` | 4,633.59 | +99.49 | +0.40 | +15.33 | 4,748.81 | 4,636.3 MiB |
| `UD-Q4_K_XL` (`default`, `auto_bfp8`) | `9eac8d270fa106ad1c5ffedea494aa32` | **4,156.81** (−476.77) | +99.50 | +0.21 | +10.60 | 4,267.12 | 4,138.1 MiB |
| `UD-Q4_K_XL` (`q8_codes + auto_bfp8`) | `5c2d0dc8e6ffdea44fea43dfd8dc5394` | **2,627.79** (−2,005.80) | +83.44 | +0.21 | +10.60 | 2,722.05 | 2,664.6 MiB |
| `UD-IQ4_XS` (`default`, `auto_bfp8`) | `0f852739948aef56517e94899c909446` | **3,291.74** (−1,341.85) | +99.49 | +0.21 | +10.60 | 3,402.05 | 3,313.1 MiB |
| `UD-Q6_K_XL` (`default`) | `b8191c5affe0ee0ba8ae08a51963b822` | 4,633.59 | +99.49 | +0.40 | +15.33 | 4,748.81 | 4,636.3 MiB |
| `UD-Q8_K_XL` (`default`) | `b8191c5affe0ee0ba8ae08a51963b822` | 4,633.59 | +99.49 | +0.40 | +15.33 | 4,748.81 | 4,636.3 MiB |
| `ggml-org Q8_0` (`default`) | `3ae2d6e6…` (`HEAD`: `4427788f1e7e9022cce21fdbabe671ef`) | 4,633.59 | +99.49 | +0.40 | +15.33 | 4,748.81 | 4,530.0 MiB |

Per-family backbone useful vs padded byte breakdown (`uv run --project python python -m ttiom.perf.weights_sweep --dump-plan <engine.stderr.jsonl>`; `0.00 MB` extra reads in all families; `engram` has `5` matrices under `engram_fused=true` / `6` under `engram_fused=false` with identical bytes):

| Family | Matrices | Primary / `Q8_0` / `Q6_K` / `Q8_K` useful / padded MB (pad breakdown) | `UD-Q4_K_XL` `def` useful / padded MB | `UD-IQ4_XS` `def` useful / padded MB | `UD-Q4_K_XL` `q8+auto` useful / padded MB |
|:--|--:|:--|--:|--:|--:|
| `gdn_qkv` | 30 | `1,006.63` / `1,006.63` | `1,006.63` / `1,006.63` | `534.77` / `534.77` | `566.23` / `566.23` |
| `lm_head` | 1 | `1,017.12` / `1,027.60` (`+0.39` chunk, `+10.09` bank) | `540.34` / `545.91` | `540.34` / `545.91` | `540.34` / `545.91` |
| `gr_hc` | 162 | `684.72` / `721.42` (`+36.70` tile) | `684.72` / `721.42` | `527.43` / `564.13` | `385.16` / `405.80` |
| `gdn_out` | 30 | `503.32` / `503.32` | `503.32` / `503.32` | `503.32` / `503.32` | `283.12` / `283.12` |
| `gdn_z` | 30 | `503.32` / `503.32` | `503.32` / `503.32` | `267.39` / `267.39` | `283.12` / `283.12` |
| `qsa_q` | 10 | `335.54` / `335.54` | `335.54` / `335.54` | `335.54` / `335.54` | `188.74` / `188.74` |
| `shared` | 120 | `251.66` / `251.66` | `251.66` / `251.66` | `251.66` / `251.66` | `141.56` / `141.56` |
| `qsa_o` | 10 | `167.77` / `167.77` | `167.77` / `167.77` | `167.77` / `167.77` | `94.37` / `94.37` |
| `router` | 80 | `42.11` / `47.19` (`+5.08` tile) | `42.11` / `47.19` | `42.11` / `47.19` | `42.11` / `47.19` |
| `engram` | 5 (6) | `42.06` / `44.04` (`+1.98` tile) | `42.06` / `44.04` | `42.06` / `44.04` | `42.06` / `44.04` |
| `qsa_indexer` | 30 | `26.22` / `31.62` (`+0.16` tile, `+5.24` bank) | `26.22` / `31.62` | `26.22` / `31.62` | `26.22` / `31.62` |
| `qsa_k` | 10 | `20.97` / `20.97` | `20.97` / `20.97` | `20.97` / `20.97` | `11.80` / `11.80` |
| `qsa_v` | 10 | `20.97` / `20.97` | `20.97` / `20.97` | `20.97` / `20.97` | `11.80` / `11.80` |
| `gdn_ab` | 120 | `7.87` / `7.99` (`+0.12` tile) | `7.87` / `7.99` | `7.87` / `7.99` | `7.87` / `7.99` |
| `conv` | 30 | `1.97` / `15.73` (`+13.76` tile) | `1.97` / `15.73` | `1.97` / `15.73` | `1.97` / `15.73` |
| `norm` | 131 | `1.35` / `43.04` (`+41.70` tile) | `1.35` / `43.04` | `1.35` / `43.04` | `1.35` / `43.04` |
| **Backbone total** | **809 (810)** | **`4,633.59` / `4,748.81`** | **`4,156.81` / `4,267.12`** | **`3,291.74` / `3,402.05`** | **`2,627.79` / `2,722.05`** |

## Card File (`*.card.gguf`)

A Card File is a Tenstorrent-native GGUF v3 model container written by `ttiom-convert card` (from HF BF16 or any loadable portable `qwen4exp` GGUF) and loaded via straight-copy `O_DIRECT` DMA without on-the-fly weight repacking (`docs/adr/015-qw4-perf.md`, "C3-GPTQ-v1 is the primary Card Profile and Card Files use private 0x8000+ bank-order GGUF types"). Standard `qwen4exp` portable GGUFs remain unchanged and continue to load as Tier-1 references.

### Private tensor types (`0x8000`–`0x8005`)

All device transforms (kn transpose, TT RoPE permutation on QSA/indexer `q`/`k`, fused `gr_down` / `qsa_proj` / `ple.kv_proj`, GDN V-head grouped reorder, and `conv1d` tap-major transpose) are baked into the Card File at conversion time.

| `ttiom::gguf::Type` | ID (hex / dec) | Tile / page bytes | Logical `ne` | Payload byte layout (little-endian, DRAM bank / slot order) |
|---|---:|---:|---|---|
| `TTIOM_BFP8_B` | `0x8000` / `32768` | `1,088 B` / 32×32 tile | `[K_pad, N_pad]` or `[K, N, E]` | TT `Bfp8_b` `TILED_NFACES` tiles (`64 B` face-row shared exponents + `1,024 B` sign-mag bytes, `-0` canonicalized to `0x00`), ordered per tensor's bank descriptor (`bank_local_nmajor`, `fused_gr_down`, `rotating_bank`, `interleaved_tiles`, or `slot_pages`). |
| `TTIOM_BFP4_B` | `0x8001` / `32769` | `576 B` / 32×32 tile | `[K_pad, N_pad]` or `[K, N, E]` | TT `Bfp4_b` `TILED_NFACES` tiles (`64 B` face-row shared exponents + `512 B` packed 4-bit sign-mag nibbles, `-0` `0x8 → 0x0`). For routed experts (`[K, N, E]`), stored as `E` back-to-back slices of `P = (K/32)·(N/32) = 1,024` single-tile `576 B` slot pages (`589,824 B`/matrix = `144 × 4,096 B`, naturally 4 KiB-aligned; `1,769,472 B`/expert) in N-major `kn` order for `ops::bfp4_slot_matmul`, `ops::bfp4_expert_gate_up`, and `ops::bfp4_expert_down` (`LoFi`). |
| `TTIOM_MXFP4_CODED` | `0x8002` / `32770` | `1,088 B` / 2-tile page | `[K, N, E]` | Pre-packed Coded Form `bfp4_b` `1,088 B` pages (`P = 512` pages = `557,056 B`/matrix = `136 × 4,096 B`, naturally 4 KiB-aligned) for zero-repack `ops::mxfp4_matmul`. |
| `TTIOM_Q8_CODE_SCALE` | `0x8003` / `32771` | `1,088 B` code + `64 B` scale (`1,152 B`/tile) | `[K_pad, N_pad]` | Packed for `ops::q8_code_matmul` (`WeightFormat::Q8Code`): per bank shard, contiguous `bfp8_b` int8-code tiles followed at `scale_offset_bytes` by per-`(n, kt)` binary16 scale strips (`64 B` each), padded to 4 KiB. |
| `TTIOM_BF16_TILED` | `0x8004` / `32772` | `2,048 B` / 32×32 tile | `[K_pad, N_pad]` | Pre-tiled `bf16` `TILED_NFACES` tiles in bank order (used for `C3-GPTQ-v1` `shared_expert` `HiFi4` concurrent with `ops::bfp4_expert_down`, and protected dense tensors). |
| `TTIOM_F32_TILED` | `0x8005` / `32773` | `4,096 B` / 32×32 tile | `[K_pad, N_pad]` | Pre-tiled `fp32` tiles in bank order (reserved for FP32 tiled weights). |

### Card metadata keys (`ttiom.card.*`, shard 0 only)

Standard `general.*`, `qwen4exp.*`, `qwen4exp.ple.*`, and `tokenizer.ggml.*` keys stay identical to portable `qwen4exp` GGUF (`tokenizer.ggml.bos_token_id` is optional when absent in a GGUF source such as `UD-Q4_K_XL`). Card Files add five required keys:

| Key | GGUF ValueType | Semantics |
|---|---|---|
| `ttiom.card.layout_version` | `UINT32` | Format major version (`kSupportedCardLayoutVersion = 2`). Any mismatch is a hard refusal. |
| `ttiom.card.profile` | `STRING` (JSON) | Canonical Card Profile: `profile_name`, `cli_profile`, `dense_dtype`, `expert_dtype`, `shared_expert_dtype`, `kv_dtype`, `index_dtype`, `fp32_parts`, per-family `fidelity`, per-tensor `overrides`, and `profile_sha256` (fed into Prompt Cache `kv_identity`). |
| `ttiom.card.device` | `STRING` (JSON) | Target hardware contract: `arch` (`"blackhole"`), `dram_banks` (`8`), `worker_grid` (`[11, 10]`), `harvesting` (`"p150a_11x10"`), `page_alignment` (`4096`). |
| `ttiom.card.source` | `STRING` (JSON) | Provenance: `source_file`, `source_format` (`"hf_bf16"` \| `"gguf"`), `source_sha256`, `converter_commit`, and `gptq` (`enabled`, `damp`, `dead_policy`, `exp_search`, `hessian_sha256`, `calibration_tokens`, `agentic_weight`). |
| `ttiom.card.tensors` | `STRING` (JSON) | Per-tensor bank descriptor map keyed by GGUF tensor name for every private-type tensor (`>= 0x8000`). |

### Per-tensor bank descriptors and alignment

- `general.alignment` is `4096` (`UINT32`), so every tensor payload starts on a 4 KiB boundary for zero-copy `O_DIRECT` reads.
- Each `ttiom.card.tensors[<name>]` entry carries `layout` (`"bank_local_nmajor"`, `"fused_gr_down"`, `"rotating_bank"`, `"slot_pages"`, or `"interleaved_tiles"`), `banks`, `kt`, `nt`, `nt_per_bank`, `bank_stride_bytes`, `tile_bytes`, `scale_offset_bytes`, `group_k_tiles`, `cols_per_worker`, `experts`, `pages_per_slot`, and `transforms`.
- For `bank_local_nmajor` (`WIDTH_SHARDED` across `banks = 8` DRAM channels), bank `b` occupies `[b * bank_stride_bytes, b * bank_stride_bytes + kt * nt_per_bank * tile_bytes)` with `bank_stride_bytes = ceil_4k(kt * nt_per_bank * tile_bytes)` and zero-padded trailing columns.
- For `slot_pages`, `TTIOM_BFP4_B` stores `pages_per_slot = 1,024` `576 B` pages (`589,824 B`/matrix, naturally 4 KiB-aligned) and `TTIOM_MXFP4_CODED` stores `pages_per_slot = 512` `1,088 B` pages (`557,056 B`/matrix, naturally 4 KiB-aligned) with zero inter-expert padding.
- Standard-type tensors remain standard GGUF types: 1-D norms, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`, `ple_conv1d` (`F32`); router `blk.L.ffn_gate_inp.weight` (`BF16`) and `blk.L.ffn_gate_inp_shexp.weight` (`F32`); host `token_embd.weight` (`BF16`) and `per_layer_token_embd.weight` (`Q8_0` / `F8_E4M3`); tokenizer metadata.

### Mismatch refusal message

`validate_card_file()` (`src/loader/card.cpp`) checks `layout_version`, `device.arch`, `device.dram_banks`, `profile` dtypes/fidelities, unknown private type IDs, descriptor byte-size equality (`info.size == ceil_align(expected_bytes)`), uniform routed-expert Card type within backbone/drafter, and `rotating_bank` `cols_per_worker` divisibility before allocating device DRAM. Any mismatch aborts startup (exit 3) with:

```text
error: incompatible Card File '<model_path>': <reason>
  file:   layout_version=<file_ver>, device=<file_arch>/<file_banks>banks, profile=<file_profile>
  engine: layout_version=<eng_ver>, device=<eng_arch>/<eng_banks>banks (commit <eng_commit>)
  source: <source_file> (sha256:<source_sha256_prefix>)
rebuild with:
  ttiom-convert card --from <source_file> --profile <file_profile> --out <model_path>
```

When `gptq.enabled == true` in `ttiom.card.source`, the rebuild line appends ` --hessians <hessian_dir>`.

## Usage Profile

The shipped profile (`usage-profile.shipped`) and the engine's `usage-profile.learned` live outside the GGUF weights as separate local files (`placement.profile.shipped` defaults to `<dir-of-model>/usage-profile.shipped`, optional with uniform-heat fallback when absent; `placement.profile.learned` defaults to `~/.cache/ttiom/<model-stem>.usage-profile.learned`). Both share one format: a 128-byte header, then one count per (layer, expert).

| Offset | Type | Field | v1 value |
|---|---|---|---|
| 0 | u8[8] | magic | ASCII `TTIOM-UP` |
| 8 | u16 | version major | 1 |
| 10 | u16 | version minor | 0 |
| 12 | u32 | header_bytes: where the counts start | 128 |
| 16 | u32 | layers | 40 |
| 20 | u32 | experts per layer | 256 |
| 24 | u32 | count type | 1 = u64 (the only value in v1) |
| 28 | u32 | picks per token, k | 8 |
| 32 | u64 | tokens counted | |
| 40 | char[56] | source, UTF-8, NUL-padded | e.g. `ttiom-calibration-qwen4-1` or `learned` |
| 96 | char[32] | model name, UTF-8, NUL-padded | `Qwen4-35B-A3B` |
| 128 | u64[layers × experts] | counts, layer-major | |

- The count of expert e in layer l is the u64 at `header_bytes + 8 · (l · experts + e)`.
- The file size is exactly `header_bytes + 8 · layers · experts`: 82,048 B.
- Rows 0–39 are the Backbone layers; row 40 is the Drafter's statistics. Files have 40 rows, and learned files written with a Drafter loaded (`ProfileOptions::drafter_layers` 1) have 41; a 40-row file loads with row 40 zero when there is a Drafter, and a 41-row one without a Drafter keeps rows 0–39 (its next save drops row 40). The Placement Policy reads rows 0–39 only. A reader takes the layers and experts from `MoeShape` (Python's `usage_profile.check(path, layers, experts)`), uses rows 0 … layers − 1 and rejects files with fewer rows or other experts.
- Source: from the fp32 Teacher's router over Qwen's Calibration Set (`data/usage-profile-qwen4/`, source `ttiom-calibration-qwen4-1`; `docs/REFDATA.md` § Routing traces).
- Every layer sums to k · tokens.
- A newer minor version may enlarge the header; readers find the counts through `header_bytes`.
- The engine replaces `usage-profile.learned` atomically: it writes `<learned-path>.tmp`, syncs it and renames it (POLICY § UsageProfile).

**Decision:** u64 counts, as the Spec proposed. *Why:* learned counts grow without bound, and u32 would wrap after 4.3 billion picks of one expert. *Rejected:* u32, Strata's type.

**Decision:** a fixed binary header with fixed-length strings. *Why:* one struct read in C++, one `np.frombuffer` in Python, nothing to parse. *Rejected:* a JSON or GGUF header.

**Example:** 2 layers × 4 experts, k = 2, 4 tokens, source `example`, model `example-2x4`, counts [[3, 0, 4, 1], [2, 2, 0, 4]], each layer summing to 2 · 4 = 8. The 192-byte file:

```
00000000  54 54 49 4f 4d 2d 55 50  01 00 00 00 80 00 00 00  |TTIOM-UP........|
00000010  02 00 00 00 04 00 00 00  01 00 00 00 02 00 00 00  |................|
00000020  04 00 00 00 00 00 00 00  65 78 61 6d 70 6c 65 00  |........example.|
00000030  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000040  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000050  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000060  65 78 61 6d 70 6c 65 2d  32 78 34 00 00 00 00 00  |example-2x4.....|
00000070  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000080  03 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000090  04 00 00 00 00 00 00 00  01 00 00 00 00 00 00 00  |................|
000000a0  02 00 00 00 00 00 00 00  02 00 00 00 00 00 00 00  |................|
000000b0  00 00 00 00 00 00 00 00  04 00 00 00 00 00 00 00  |................|
```

## Prompt Cache files

The Prompt Cache's SSD Tier (`include/ttiom/prompt_cache/ssd.hpp`) keeps one file per Cache Block, Restore Point and Cache Entry in each directory of `prompt_cache.ssd.dirs`. They are a cache: a file that fails any check below is deleted and counts as a miss. Every directory and file is private (prompts are stored in clear text): directories mode 0700, files 0600.

```
<dir>/<ns>/blocks/<key>-<position>-<payload_bytes>.blk
<dir>/<ns>/points/<key>-<position>-<payload_bytes>.pt
<dir>/<ns>/entries/<XXH3-128(id)>.ent
<dir>/<ns>/tmp/<name>.<seq>.tmp
```

- `<ns>` is the namespace key and `<key>` the object's position key (the Block's at(p), the point's at(R)), both as 32 lowercase hex digits (§ Checksum, hex form); `<position>` (p or R) and `<payload_bytes>` are decimal, with no sign or leading zeros. The startup scan builds the index from these names alone: no object file is opened before its first load. A name that does not parse is deleted.
- The Entry file name is the hex form of XXH3-128 of the Entry id's UTF-8 bytes.
- Every file is written as a temp file in `tmp/`, then renamed into place, so a crash leaves only whole files and temp files; `tmp/` is emptied at startup. With `prompt_cache.ssd.fsync` the file is fsynced before the rename and its directory after it.
- Other namespaces' directories (any 32-hex-digit name beside `<ns>`) belong to other models, formats, or Drafter configurations: with speculation on, `kv_format` 4 (`bfp8_b`) / 5 (`bf16`) and the Drafter's identity (`drafter:<file>:<size>:<header XXH3-128>` or `drafter=model`) are hashed into `<ns>`, so format-2/3 entries and entries from another Drafter live in separate namespaces. Old namespaces are left unread, and their files are the first deleted when a directory is over its limit. The object (`ttiompc1` version 1) and Entry (`ttiompe1` version 1) file formats are unchanged.

**Decision:** the index lives in the file names. *Why:* a crash can never leave an index file and the object files disagreeing, and the scan of ~10^5 names needs no reads. *Rejected:* an index file beside the objects, which needs its own crash recovery.

### Object file

A header of H = round_up(96 + 4·B, 4096) bytes (B = the namespace's block tokens; 4,096 for B ≤ 1,000), then the payload zero-padded to a 4,096 multiple: the file is H + round_up(payload_bytes, 4096) bytes and every read is O_DIRECT-aligned. A file of any other size is corrupt.

| Offset | Type | Field | Value |
|---|---|---|---|
| 0 | u8[8] | magic | ASCII `ttiompc1` |
| 8 | u32 | format version | 1 |
| 12 | u8 | kind | 0 Block, 1 Restore Point |
| 13 | u8[3] | zero | |
| 16 | u32 | H | the header bytes |
| 20 | u8[16] | ns | the namespace key, canonical digest |
| 36 | u8[16] | key | the object's position key, canonical digest |
| 52 | i32 | position | a Block's end p, a point's R |
| 56 | i32 | first token position | a Block's p − B, a point's ⌊R/B⌋·B |
| 60 | i32 | token count | position − first: B for a Block |
| 64 | u64 | payload bytes | |
| 72 | u8[16] | checksum | canonical digest of XXH3-128 over the H header bytes with this field zeroed, then the padded payload |
| 88 | u8[8] | zero | |
| 96 | i32[count] | token ids | the ids [first, position) |
| 96 + 4·count | | zero | to H |

A load checks magic, version, kind, H, ns, key, position, first, payload bytes (against the name), the token ids (against the chain being restored) and the checksum. The checksum is plain XXH3-128 (one piece: payloads are far below 256 MiB).

### Entry file

Magic `ttiompe1`, u32 version 1, then every field of `Entry` (`include/ttiom/prompt_cache/store.hpp`) in declaration order, then the canonical XXH3-128 of all bytes before it. A string is u32 length + bytes; an array u32 count + items; i32 and f64 (times, TTL seconds) little-endian; enums u8.

| Field | Encoding |
|---|---|
| id, group, parent | strings |
| tokens | array of i32 |
| prompt_tokens, kv_tokens | i32 |
| segments | array of {begin, end, message: i32; kind, tool: strings} |
| marks | array of i32 |
| ttl | mode u8 (0 inherit, 1 fixed, 2 never), seconds f64 |
| created, last_used | f64, Unix seconds |
| turns | array of {prompt_end, prompt_tokens, generation_end, matched: i32} |
| points | array of {position i32, kind u8 (0 segment, 1 mark, 2 prompt_end, 3 generation_end, 4 render), turn i32} |

A bad magic, version or checksum, a length running past the end, or bytes left over make the file corrupt: it is deleted with warning `prompt_cache_entry_corrupt`. The writer rewrites the whole file at each change of the Entry and deletes it when the Entry goes.

## Routing trace

A routing trace records, per step and layer, what the Placement Policy observed, and every Placement Policy tick with its decisions for both caches and the Promotions and Host Cache loads that finished. POLICY's `TraceRecorder` writes it from the engine (`placement.trace`), PROFILE writes REF traces from the Calibration Set, and POLICY's `TraceReader`, PROFILE's `ttiom.ref.traces` and PLACEMENT read it.

- **Binary and append-only.** A writer creates the file (replacing any old one), writes the header, then appends one record per call in call order and never seeks back.
- **Records** start with `u32 size` (the whole record in bytes, a multiple of 8) and `u16 type`. Readers skip unknown types by their size. With the 128-byte header, every record starts 8-byte aligned.
- **Valid records.** A reader stops (or rejects the file) at the first record whose `size`:
  - is below 8 or not a multiple of 8;
  - runs past the end of the file;
  - or, for a known type, is smaller than the type's fixed part plus the arrays its counts give (40 + 6n, plus n with `on_device`, for a step record, with flag bit 2 that rounded up to 8 plus 13T, and with flag bit 3 that rounded up to 8 plus n; 40 + 32 · n_results + 24 · n_hints + 12 · n_promote + 4 · (n_evict + n_prefetch + n_cancel) for a tick; 48 + 8 · n_drives + 4 · (n_prefetch + n_transients + n_admit + n_host_evict + n_release + n_tail_set + n_tail_clear) for a Host tick).
- **Crash-safe.** A crash leaves a valid prefix. A truncated last record, a zero-filled tail (`size` 0) and a corrupt `size` all end the trace there. A reader never loops on `size` 0 and never reads past a record.
- Readable with numpy (`np.frombuffer`, below) and from C++ by copying each fixed part into a packed struct.

### File header (128 B)

| Offset | Type | Field | Value |
|---|---|---|---|
| 0 | u8[8] | magic | ASCII `TTIOM-RT` |
| 8 | u16 | version major | engine: 2; REF: 1 |
| 10 | u16 | version minor | engine: 1; REF: 0 |
| 12 | u32 | header_bytes: where the records start | 128 |
| 16 | u64 | start_unix_ns: wall-clock time at open, nanoseconds since the Unix epoch, UTC; 0 = not recorded | engine: the time; REF: 0 |
| 24 | u16 | layers | 40 |
| 26 | u16 | experts per layer | 256 |
| 28 | u32 | reserved | 0 |
| 32 | char[32] | model, UTF-8, NUL-padded | `Qwen4-35B-A3B` |
| 64 | char[64] | writer, UTF-8, NUL-padded | e.g. `ttiom 0.1.0 placement.policy=strata`, `ttiom.ref teacher` |

**Decision:** REF traces write `start_unix_ns` = 0. *Why:* a REF trace then depends only on its inputs, so a rerun, or a run restarted after a kill, gives a byte-identical file, as PROFILE's proposed restart criterion asks (`PROFILE/spec.md` open question 2). `t_ns` counts from the open, so it never needs the wall-clock time. *Rejected:* the wall-clock time in every header, which makes two runs over the same input differ in 8 bytes; and no time at all, which loses when an engine trace was taken.

### Step record (type 1)

One per `TraceRecorder::step(LayerStep, LayerTiming)`, that is one per step and layer. It mirrors POLICY's `LayerStep` and `LayerTiming` field for field; n = T · k. The scalars (phase, pos, session) are row 0's; a step whose rows are not uniform (several request numbers or phases, or positions other than pos + i; `docs/architecture.md` § 8.1.4) adds the per-row arrays.

| Offset | Type | Field |
|---|---|---|
| 0 | u32 | size = 40 + 6n, plus n if `on_device` is present, rounded up to 8; with flag bit 2, plus 13T, rounded up to 8; with flag bit 3, plus n, rounded up to 8 |
| 4 | u16 | type = 1 |
| 6 | u8 | phase: 0 prefill, 1 decode, 2 score (POLICY's `Phase`; `plan.md` decision 5) |
| 7 | u8 | flags: bit 0 = `on_device` present, bit 1 = timings present, bit 2 = per-row arrays present (2.0), bit 3 = tiers present (2.1) |
| 8 | u64 | pos: position of the step's first token |
| 16 | u32 | session: the engine's request sequence number; REF traces: the document index |
| 20 | u32 | tokens T: 1 per decode step, ≤ 16 per score window, the chunk length in prefill; up to 32 in a step of several Sessions |
| 24 | u16 | layer, 0–39 |
| 26 | u16 | k: picks per token, 8 |
| 28 | f32 | cpu_ms |
| 32 | f32 | device_ms |
| 36 | f32 | layer_ms |
| 40 | f32[T][k] | weights: the gate weights as applied |
| 40 + 4n | i16[T][k] | experts: the picks, tokens in order, each in router order |
| 40 + 6n | u8[T][k] | on_device: 1 = ran from the Expert Cache, 0 = ran on the CPU; only if flag bit 0 |
| … | | zero padding to a multiple of 8 |
| A = that offset | u64[T] | pos: each row's position in its request; only if flag bit 2 |
| A + 8T | u32[T] | session: each row's request sequence number; only if flag bit 2 |
| A + 12T | u8[T] | phase: each row's phase; only if flag bit 2 |
| … | | zero padding to a multiple of 8 |
| B = that offset | u8[T][k] | tier: each pick's tier, 0 device, 1 host, 2 offline, 3 skipped (POLICY's `Tier`, `docs/architecture.md` § 10.2); only if flag bit 3 |
| … | | zero padding to a multiple of 8 |

Without flag bit 2, every row has the scalar session and phase and sits at pos + i (every 1.x record, every REF record, and every one-session engine record).

Together these are the fields of `spec.md` § Memory and placement: session, phase, token position or chunk start and length, layer, picked experts per row, gate weights, residency per pick, and the CPU, device and whole-layer timings.

**"Empty" for REF traces.** REF has no residency and no timings, so its records have flags = 0:
- with bit 0 clear, the `on_device` array is absent and the record is n bytes shorter;
- with bit 1 clear, the three timing fields hold a quiet NaN (`0x7FC00000`), and readers ignore them.

Flag bits 4–7 are 0. A minor version may use them for data appended after the arrays, which older readers skip through `size`.

- **Tiers (2.1).** The engine sets flag bit 3 whenever its `LayerStep` carries tiers, and keeps flag bit 0 with it: `on_device` is 1 exactly where the tier is device, so a 2.0 reader still sees the residency. Without flag bit 3 a reader takes the tier from `on_device`: device where it is 1, host where it is 0, as POLICY does for an empty `LayerStep::tiers`.

**Decision:** the per-row arrays raise the major version to 2. *Why:* a 1.x reader would read every row of a mixed record as row 0's session and phase, so the scalars would change meaning for it (§ Magic and version), and a replay needs the per-row phases (StrataPolicy treats a prefill run apart from decode rows). Readers of 2.0 read 1.x files as 2.0 without flag bit 2. REF's `TraceWriter` keeps writing 1.0, so REF reruns stay byte-identical to the Calibration Set's files. *Rejected:* a minor version with bit 2 data appended, which a 1.x reader would misread silently.

**Decision:** "empty" means absent, signalled per record. *Why:*
- A sentinel byte per pick would add 240 B per token to REF traces, about 430 MB per Calibration Set of bytes that carry nothing, and invites being read as data.
- The timings keep their 12 bytes, so the fixed part has one layout.
- The flags byte costs nothing (it fills alignment), and one reader handles engine and REF records alike.

*Rejected:* sentinel values (0xFF residency, NaN timings) in every record; a per-file flag, which saves nothing and stops a tool from merging traces.

### Tick record (type 2)

One per `TraceRecorder::tick(Tick, Decisions, session)`. It mirrors POLICY's `Tick` (phase, tokens, results, hints) and `Decisions` (promote, evict, prefetch, cancel), and adds the tick's time and session. The rest of `Tick` and `Decisions` is in the Host tick record that follows it (2.1).

| Offset | Type | Field |
|---|---|---|
| 0 | u32 | size |
| 4 | u16 | type = 2 |
| 6 | u8 | phase (`Tick.phase`) |
| 7 | u8 | reserved, 0 |
| 8 | u64 | t_ns: nanoseconds from opening the trace to the tick (steady clock) |
| 16 | u32 | session: the request number the tick belongs to: a decode or score step's tick, its first decode or score row's; a prompt's tick (`end_prompt`), that prompt's |
| 20 | u32 | tokens (`Tick.tokens`) |
| 24 | u16 | n_results |
| 26 | u16 | n_promote |
| 28 | u16 | n_evict |
| 30 | u16 | n_prefetch |
| 32 | u16 | n_cancel |
| 34 | u16 | n_hints |
| 36 | u32 | reserved, 0 |
| 40 | Result[n_results] | 32 B each |
| | Hint[n_hints] | 24 B each |
| | Promotion[n_promote] | 12 B each |
| | Eviction[n_evict] | 4 B each |
| | Prefetch[n_prefetch] | 4 B each |
| | u32[n_cancel] | the withdrawn Promotion and prefetch ids |
| … | | zero padding to a multiple of 8 |

| Element | Layout (offset: type field) |
|---|---|
| Result | 0: u64 bytes, 8: u32 id, 12: f32 queue_ms, 16: f32 read_ms, 20: f32 upload_ms, 24: u8 status (0 done, 1 failed, 2 cancelled), 25–31: zero |
| Hint | 0: u64 use_pos, 8: f32 confidence, 12: u16 layer, 14: i16 expert, 16: u8 origin, 17–23: zero |
| Promotion | 0: u32 id, 4: u16 layer, 6: i16 expert, 8: i16 replaces (−1 = none), 10: u8 card (2.1; 2.0 writes 0, which is card 0), 11: zero |
| Eviction, Prefetch | 0: u16 layer, 2: i16 expert |

- The Results are the outcomes of finished Promotions with their transfer costs: bytes moved, and time queued, reading and uploading. They are recorded at the tick that received them. From 2.1 they include the Host Cache's: one per finished prefetch and per fill record (`Placement.host_loads`), with `upload_ms` 0; their ids come from the Promotions' id space, so an id tells which cache it was.
- An Eviction's `card` is not recorded: v1 has one card. A multi-card writer adds it in a later minor version (a per-Eviction byte array in the Host tick record).
- Records keep POLICY's call order: the step records of a step's 40 layers, then the tick that follows the step. A tick follows every step with at least one decode or score row, and one tick follows each whole prompt, never one between prefill chunks (POLICY § Policy contract, `docs/architecture.md` § 8.1.4).
- That order is the replay contract of `research/expert-placement-policies.md` § 5: causal events in engine order, the residency each pick actually had, and each Promotion's measured cost and the tick at which it landed. PLACEMENT can replay other policies without a format change.

### Host tick record (type 3)

One per tick record, right after it, in 2.1 engine traces. It holds the rest of POLICY's `Tick` (`transients`, `io`) and `Decisions` (`admit`, `host_evict`, `release`, `tail_set`, `tail_clear`, the prefetch ids), `docs/architecture.md` § 10.2. A tick record without one after it (2.0) has no Host Cache input or decision.

| Offset | Type | Field |
|---|---|---|
| 0 | u32 | size = 48 + 8 · n_drives + 4 · (n_prefetch + n_transients + n_admit + n_host_evict + n_release + n_tail_set + n_tail_clear), rounded up to 8 |
| 4 | u16 | type = 3 |
| 6 | u16 | n_drives |
| 8 | u64 | `io.queued` demand: unstarted demand bytes |
| 16 | u64 | `io.queued` Promotion: unstarted Promotion bytes |
| 24 | u64 | `io.queued` prefetch: unstarted prefetch and fill bytes |
| 32 | u16 | n_transients |
| 34 | u16 | n_admit |
| 36 | u16 | n_host_evict |
| 38 | u16 | n_release |
| 40 | u16 | n_prefetch, equal to the tick record's |
| 42 | u16 | n_tail_set |
| 44 | u16 | n_tail_clear |
| 46 | u16 | reserved, 0 |
| 48 | f64[n_drives] | `io.drive_rate_bps`: each drive's measured rate, B/s, in `Budgets.drives` order |
| | u32[n_prefetch] | the ids of the tick record's Prefetches, in their order |
| | ExpertRef[n_transients] | `Tick.transients`, in reuse order |
| | ExpertRef[n_admit] | `Decisions.admit` |
| | ExpertRef[n_host_evict] | `Decisions.host_evict` |
| | ExpertRef[n_release] | `Decisions.release` |
| | ExpertRef[n_tail_set] | `Decisions.tail_set` |
| | ExpertRef[n_tail_clear] | `Decisions.tail_clear` |
| … | | zero padding to a multiple of 8 |

ExpertRef is 4 B: 0: u16 layer, 2: i16 expert. The f64 array starts at 48, so it is 8-byte aligned.

**Decision:** the trace records the tiers and the Host Cache's inputs and decisions, as minor version 2.1. *Why:* TRACE-REPLAY's recorded mode and POLICY-TIERED's property test "decisions are a function of the recorded inputs" need every input the Policy sees, and a 2.0 reader loses nothing: it skips record type 3 by its size, never reaches the tier array (behind its arrays, inside `size`), and reads byte 10 of a Promotion as padding. `heat()` is not recorded: it is an output, recomputed by replay. *Rejected:* a major version, which would make 2.0 readers refuse files they can read; packing the fields into the tick record's reserved bytes, 8 of them, too few for lists.

**Decision:** one record per (step, layer), mirroring `LayerStep` and `LayerTiming`. *Why:* `TraceRecorder::step` writes what it is given and keeps no state, a reader sees exactly what `observe()` saw, and the size stays under 4 KiB for a decoded token with few decisions: in 2.0 one with up to 12 Results and Promotions, in 2.1 one without swaps whose 12 Offline picks are listed and released, or one with a single swap and no Offline pick (§ Size per decoded token). A token with more decisions exceeds it by their bytes, 4 to 32 B each, which only the rare ticks with many swaps or Host Cache decisions carry. *Rejected:* a per-step record holding session, phase and position for its 40 layer records. It saves 640 B per decoded token but makes records depend on each other; it is the fallback if the common token ever exceeds the budget.

**Decision:** binary records framed by size and type. *Why:* append-only and crash-tolerant, read by numpy and plain C++, extensible by new record types. *Rejected:* JSONL, several times larger and slow to parse for 1.8 M tokens × 40 layers; Strata's `DS4_TRACE` records, which have no session, phase, weights, residency or timings.

### Size per decoded token

With StrataPolicy and its default constants:

| Part | Bytes |
|---|---|
| step record, T = 1, k = 6, both flags: 40 + 24 + 12 + 6 = 82, rounded to 88 | 88 |
| × 40 layers | 3,520 |
| tick record: 40, plus 32 per Result and 12 per Promotion | 40 – 1,448 |
| **per decoded token** | **3,560 – 4,968**; ≤ 4,096 with at most 12 Results and Promotions in its tick; 2.1: from 3,936, below |

- StrataPolicy has at most `placement.strata.max_inflight` = 32 Promotions in flight, so a tick carries at most 32 Results and 32 Promotions: 40 + 32 · 32 + 32 · 12 = 1,448. Such ticks are rare: a speed run's 256 decode tokens decide about 2.7 swaps each, and its trace is ≈ 14.7 MB with the 8,192-token prompt. It emits no Evictions, prefetches, cancellations or hints.
- A token without swaps costs 3,560 B; one with one Result and one Promotion costs 3,608 B.
- Score windows (T = 16): 712 B per step record, at most 1,805 B per token.
- A 32-row step of 32 decode rows (32 Sessions, flag bit 2): 1,384 + 416 = 1,800 B per step record, 72,000 B per step, ≈ 2,250 B per token plus the tick.
- REF traces: 40 + 36 · T bytes per layer record, about 1,440 B per token, so about 2.6 GB for a 1.8 M-token Calibration Set.
- One exception: the ticks right after startup carry the Results of the initial background load, one per loaded expert, 32 B each, and, from 2.1, of the Host Cache fill, one per record.
- **2.1 engine traces** (flag bit 3 and a Host tick record): a decode step record takes 94, rounded to 96 B, so 3,840 B per token for the 40 layers; the Host tick record takes 56 B with one drive, plus 4 B per prefetch id, transient, admission, Host eviction, release and tail entry, rounded up to 8. A token without swaps or Host Cache decisions costs 3,936 B; one whose 12 Offline picks are listed and released at the tick 4,032 B; that token with one Result and one Promotion besides 4,076 B, and with two of each 4,120 B, past 4 KiB. The tail duplicates cost only their changes, 4 B each, as `tail_set` and `tail_clear` (restating the 40 at every tick would add 160 B to every token). A score window's step record takes 808 B, a 32-row step of 32 decode rows 1,992 B.

### Python reading example

`read_trace(path)` reads 1.x, 2.0 and 2.1 files; it skips the Host tick record and ignores the tier array, but checks that the tier array fits its record. It yields `("step", header, experts, weights, on_device, rows)` and `("tick", header, results, promotions)` in file order, and stops at the first record that is not valid (§ Routing trace).

- `header` is the record's fixed part as a dict of Python ints and floats. Offsets and sizes computed from its counts therefore never overflow. Under NumPy 2, a NumPy `uint16` count combined with a Python int stays a `uint16`, which wraps or raises `OverflowError` past 65,535.
- `on_device` is `None` when absent; `rows` is `None` without flag bit 2, else a structured array of (pos, session, phase), one entry per row.
- A tick's Hints sit between its Results and its Promotions; its Evictions, prefetches and cancellations follow the Promotions, as tabled above.

```python
import numpy as np
u = lambda b, o, n: int.from_bytes(b[o:o + n], "little")
dt = lambda names, formats, **kw: np.dtype({"names": names.split(), "formats": formats.split(), **kw})
STEP = dt("size type phase flags pos session tokens layer k   cpu_ms device_ms layer_ms",
          "<u4  <u2  u1    u1    <u8 <u4     <u4    <u2   <u2 <f4    <f4       <f4")
TICK = dt("size type phase _r t_ns session tokens n_results n_promote n_evict n_prefetch n_cancel n_hints",
          "<u4  <u2  u1    u1 <u8  <u4     <u4    <u2       <u2       <u2     <u2        <u2      <u2")
RESULT = dt("bytes id queue_ms read_ms upload_ms status", "<u8 <u4 <f4 <f4 <f4 u1", itemsize=32)
PROMOTION = dt("id layer expert replaces", "<u4 <u2 <i2 <i2", itemsize=12)
ROW = dt("pos session phase", "<u8 <u4 u1")
fixed = lambda b, t, o: dict(zip(t.names, np.frombuffer(b, t, 1, o)[0].item()))  # Python ints and floats
def read_trace(path):
    b = open(path, "rb").read()
    assert b[:8] == b"TTIOM-RT" and (major := u(b, 8, 2)) in (1, 2), "not a 1.x or 2.x routing trace"
    off = u(b, 12, 4)
    while off + 8 <= len(b) and 8 <= (size := u(b, off, 4)) <= len(b) - off and size % 8 == 0:
        if u(b, off + 4, 2) in (1, 2) and size < 40: break  # fixed part past the record: corrupt
        if u(b, off + 4, 2) == 1:
            h = fixed(b, STEP, off)
            n, k = h["tokens"] * h["k"], h["k"]
            end, t = 40 + 6 * n + n * (h["flags"] & 1), h["tokens"]
            a, per_row = (end + 7) // 8 * 8, major >= 2 and h["flags"] & 4  # A: the per-row arrays
            if size < end or (per_row and size < a + 13 * t): break  # arrays past the record: corrupt
            tiers = (a + 13 * t + 7) // 8 * 8 if per_row else a  # B: the tier array (2.1, flag bit 3), not read here
            if major >= 2 and h["flags"] & 8 and size < tiers + n: break
            w = np.frombuffer(b, "<f4", n, off + 40).reshape(-1, k)
            e = np.frombuffer(b, "<i2", n, off + 40 + 4 * n).reshape(-1, k)
            on = np.frombuffer(b, "u1", n, off + 40 + 6 * n).reshape(-1, k) if h["flags"] & 1 else None
            rows = None
            if per_row:
                rows = np.empty(t, ROW)
                for name, f, at in (("pos", "<u8", 0), ("session", "<u4", 8 * t), ("phase", "u1", 12 * t)):
                    rows[name] = np.frombuffer(b, f, t, off + a + at)
            yield "step", h, e, w, on, rows
        elif u(b, off + 4, 2) == 2:
            h = fixed(b, TICK, off)
            pro = off + 40 + 32 * h["n_results"] + 24 * h["n_hints"]  # Promotions follow Results and Hints
            if off + size < pro + 12 * h["n_promote"] + 4 * (h["n_evict"] + h["n_prefetch"] + h["n_cancel"]): break
            res = np.frombuffer(b, RESULT, h["n_results"], off + 40)
            yield "tick", h, res, np.frombuffer(b, PROMOTION, h["n_promote"], pro)
        off += size  # unknown record types are skipped
```
