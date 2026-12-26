# Golden reference data (refdata-qwen4)

`$TTIOM_DATA_DIR/refdata-qwen4/` holds the Qwen4-35B-A3B fp32 Teacher's values per layer and per op for small prompts, taken in HF transformers 5.26.0 on the RTX 5090 (`tools/qwen4-teacher/`), together with HF's cache state at every call end and ceiling reports at `bf16+fp32:hc,qsa,indexer,router`. Device and host engine tests compare against this data (`§ Golden first`).

The RTX card leaves this machine after v1. From then on the data **cannot be regenerated**, and these files stay the reference. The data is written once and made read-only (`ttiom.refdata`: files 0444, directories 0555, listed in `SHA256SUMS`); backing it up is the user's job.

## Layout

```
refdata-qwen4/
  SHA256SUMS            every file except itself, by relative path
  model/<set>/          manifest.json, ids.json, prefill/L{ll}.safetensors, prefill/top.safetensors,
                        decode/{kk}/L{ll}.safetensors, decode/{kk}/top.safetensors,
                        state/{RRRRR}/L{ll}.safetensors (one per layer and R of state_at, R in 5 digits)
  reports/ceiling/      manifest.json, <set>.json: each set's ceiling report (§ Ceiling report)
  reports/mtp-xcheck/   <set>.json: llama.cpp draft-mtp cross-check reports (§ MTP cross-check)
```

`ttiom.refdata` manages the write-once tree (`SetWriter`, `write_set`, `write_file`, `verify`, `adopt`). Integrity verification (`scripts/qwen4-teacher golden verify`, or `cd $TTIOM_DATA_DIR/refdata-qwen4 && sha256sum -c SHA256SUMS`) fails on a changed, missing, or unlisted file, a leftover `*.tmp/`, or a writable set.

## Qwen Teacher

Every Qwen quality number (Teacher rows, ceiling, quantization studies, later eval and golden data) comes from one code path: `tools/qwen4-teacher/`, Qwen4-35B-A3B's bf16 checkpoint teacher-forced in HF transformers 5.26.0 on the RTX 5090 and host RAM, writing `ttiom.quality` rows (`teacher.tsv`, `.seg.json`, `manifest.json` written last). Its own uv project (torch 2.11.0+cu130, transformers 5.26.0, accelerate for `from_pretrained(device_map="cpu")`; no flash-linear-attention, fla-core or causal-conv1d), run through `scripts/qwen4-teacher`: `tool_run` in `scripts/lib/machine.sh` syncs the shared venv `<main checkout>/.cswd/venv/qwen4-teacher` in the main checkout, and runs a Worktree unsynced against it with the Worktree's `tools/qwen4-teacher/src` first on `PYTHONPATH` (or syncs `$TTIOM_TMP_DIR/<tree>/qwen4-teacher-venv`, ~5 GB once; `scripts/clean-tmp` removes it), guarded by `TTIOM_QWEN4_TEACHER_TREE`. `scripts/qwen4-teacher run CMD [ARGS...]` runs CMD in place of the Teacher, in the same venv and environment. The shared venv's editable paths point only into the main checkout (`test_tool.py::test_the_shared_venv_points_only_at_the_main_checkout`). The checkpoint is `TTIOM_QWEN4_CHECKPOINT_DIR` (`.cswd/machine.env`) unless `--checkpoint` names one.

```sh
scripts/qwen4-teacher env                                    # provenance JSON; no model, no locks
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 1800 \
    scripts/qwen4-teacher rows --ids FILE --out DIR [--last N] [--chunk 2048] [--compute fp32|bf16] \
                               [--fp32 PART[,PART...]] [--qsa sparse|hf] [--quant CLASS=FORMAT[,...]] [--checkpoint DIR]
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 \
    scripts/qwen4-teacher batch PLAN.json [--checkpoint DIR]  # {"ids": FILE, "runs": [{"out": DIR, <rows options>}, ...]}
systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \
    flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3900 \
    scripts/qwen4-teacher expert-stats [--out DIR] [--calibration DIR] [--tokens 240000] [--checkpoint DIR]
systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \
    flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 1800 \
    scripts/qwen4-teacher mtp-agree --ids FILE --out DIR [--hnorm VARIANT] [--checkpoint DIR] [--source-commit SHA]
```

- Model commands take the `ram`, then the `gpu` lock, never beside builds or other full-model jobs. Exit codes 0 / 1 failure / 2 usage (also a missing checkpoint).
- `--compute fp32` (default) is the Teacher: bf16 weights upcast on the GPU, every part fp32, the torch GDN path (fp32 state). bf16 compute is noisy for this model (§ measured below), so its rows are never the Teacher's. `--compute bf16 --fp32 PART,...` keeps parts fp32: `hc` (the residual stream and its mixers; `embed_tokens` takes its dtype), `qsa`, `indexer`, `router`, `gdn`, `moe` (routed and shared experts), `engram` (the Engram layer, with the table lookup's output), `head`; `all`. A part's inputs are cast to its dtype at its entry and its outputs to the stream's dtype (fp32 when `hc` is) at its exit; the RoPE tables are fp32.
- `--chunk` (default 2,048) positions per forward, the cache carried between chunks; each segment starts a fresh cache. Rows are made per ≤ 1,024-row `lm_head` slice (float64 log-softmax), positions numbered from each segment's start; `--last N` writes each segment's last N rows (the forward still runs every position), equal to the full run's. Rows' eos is 248046 (`<|im_end|>`); the n-gram EOS cut stays HF's config eos 248044.
- `batch` loads once (load dominates) and skips a run whose `manifest.json` exists, so it resumes; relative paths resolve against the plan's directory.
- Placement (accelerate's fails on the 41 GB n-gram table): Routed Experts pinned bf16 on the host, streamed to the GPU per layer; the n-gram table and `embed_tokens` on the host (lookups there); everything else resident on the GPU in its part's dtype, with pristine bf16 host copies so a new configuration takes seconds. QSA attends only each query's selected KV entries (an `AttentionInterface` function; `--qsa hf` is HF's dense-mask SDPA, for validation only).
- Load checks: missing or unexpected text keys (`model.visual.*` ignored; `mtp.*` is checked by the MTP load below), `lm_head` untied and bit-equal to the checkpoint's tensor (the class declares it tied), the GDN kernels on transformers' torch fallbacks.
- **MTP layer** (`mtp.py`; HF has no MTP forward and `from_pretrained` drops `mtp.*`): `Mtp` is made only of HF's classes under the checkpoint's submodule names, so its parameter `<name>` is the key `mtp.<name>`: `pre_fc_norm_hidden` and `pre_fc_norm_embedding` (the `(1+w)` RMSNorm), `fc_hidden` and `fc_embedding` (`nn.Linear`, GGUF `eh_proj` fuses the two), `layers.0` (a `Qwen4MoeTextDecoderLayer` at layer index L = `num_hidden_layers`, 40 on the real model; kind `full_attention` i.e. QSA with its own indexer, no Engram) and `hyper_connection_mixer` (the `GatedResidual` without `block_inject_weight`). `load_model` attaches it as `model.mtp` (bf16, CPU), so the Teacher's loops cover it with no MTP branch: precision parts (`layers.0` as the Backbone's layers; the fusion's own norms and `fc_*` are part `hc`, as `embed_tokens`), cast hooks, quant classes (`mtp_fc` for the two `fc_*`, in no alias, so `dense=` and the other specs transform the same tensors as before), placement, `configure`. Its Routed Experts are streamed like the Backbone's (no GPU memory goes to them in runs that never use the MTP). `trace.routers` and `expert_stats` read the Backbone's layers only. A checkpoint config with `mtp_num_hidden_layers` other than 1 is refused.
  - Load check (`mtp.load`): the checkpoint's `mtp.*` keys and shapes are read from the safetensors headers; a `LoadError` names every missing key, every key neither used nor on `mtp.IGNORE = {key: reason}`, every wrongly shaped key, and a checkpoint with no `mtp.*` key at all. `IGNORE` is empty: all 31 keys of Qwen4-35B-A3B (read 2026-12-15) are parameters of HF's classes, and its mixer has no `block_inject_weight` (the weight vLLM drops), so nothing needs ignoring.
  - Row at position `p`: `h` [4·hidden] (the Backbone's layer-39 `out`, or the MTP's own previous `out` on chains) and the token `t`; `in[s] = fc_hidden(hnorm(h)[s]) + fc_embedding(enorm(embed(t)))` for each of the 4 streams `s`, then the layer (RoPE position `p` through the Backbone's rotary module, so the indexer's fp32 tables apply) and the mixer; the embedding and `lm_head` are the Backbone's. `mtp_hnorm` (`configure`): `flat` (default, and the engine's only mode after `QUALITY-BENCH` removed the grouped variant) is one RMS over the 8,192 values; the Teacher also retains the historical grouped-stream variant (one RMS per 2,048-wide stream with the weight slice `[2048·s, 2048·(s+1))`, HF's norm with `group_size = hidden_size`).
  - Cache and positions: `mtp_cache()` is a cache of the Backbone's layer layout in which only index L is used (`get_seq_length(L)`; a `QuantCache` under a quant spec); `mtp_rows` continues from its length and writes it, so two calls over consecutive rows equal one call (fp32 noise). Fill: MTP row `p` = (the Backbone's layer-39 `out` at `p`, token `p+1`), the prompt's last row taking the first greedy id, call by call beside the Backbone's calls (`calls(..., streams=True)` gives the layer-39 `out` as a 5th item); there is no zero-pairing row at position 0 (llama.cpp has one). The pairing stays the caller's.
  - Chains: `mtp_chain(cache, last, draft, steps)` runs on a deep copy of the MTP cache, which holds exactly the rows `[0, A]` (`last` is the 1-row `MtpRows` at `A`): step `i` is one row at `A+i-1`, fed the MTP's own `out` of step `i-1` and Draft `i-1` (`mtp.draft`: the lowest id among the maxima). **No IndexShare**: every row, also on chain steps, runs the MTP layer's own indexer, as llama.cpp does (vLLM and SGLang share the indexer across steps).
- **Fake quantization** (`--quant CLASS=FORMAT[,CLASS=FORMAT...]`, `"quant"` in a `batch` run, `configure(quant=)`): round-to-nearest, through the codecs of `ttiom.convert.rtn` (torch, CPU and CUDA; also Qwen's converters), blocks along the HF tensor's last dim (K of every Linear and of the fused expert tensors, the row of `embed_tokens` and of Engram rows, head_dim of K/V and index keys). Entries apply left to right, so `dense=bfp8,lm_head=bf16` works; an unknown class or format is a usage error. The manifest's `quant` lists every class's format (`null` without `--quant`).
  - Formats: `bf16` (no change); `mxfp4` (E2M1 + E8M0 per 32, OCP floor rule 2^(⌊log2 amax⌋−2), saturating, ties to even; scale bytes 3–252, an all-zero block 3; `ttiom.convert.coded.pages`' input); `mxfp4s` (per block the lower-SSE of that scale and the next one up); `bfp8` (BFP8_b as tt-metal's host packer `convert_u32_to_bfp<Bfp8_b,false>`: shared exponent per 16, mantissa shifted with the dropped bits lost, then ties to even, clamp 127); `bfp8tc` (the device's `ttnn::typecast` to BFLOAT8_B: the same with ties away from zero, from fp32 and bf16 alike); `e4m3` (E4M3 + E8M0 per 32); `q8_0` (gguf-py's, bitwise); `iq4_nl` (GGUF IQ4_NL, llama.cpp's `quantize_row_iq4_nl_impl` without imatrix as the research port does it: unweighted 15-candidate scale search with least-squares refit). All but `q8_0` and `iq4_nl` are exact in bf16; those two are rounded to bf16 at a bf16 part's cast. Oracles and fixtures: `python/tests/convert/test_rtn.py`, `test/data/rtn/` (generators `python/tests/convert/rtn_fixtures.py`, `test/convert/rtn_fixtures.cpp`).
  - Weight classes (by owning module and attribute): `expert_gate`, `expert_up`, `expert_down` (the fused `gate_up_proj`'s first and second half of rows quantized separately), `shared_gate`, `shared_up`, `shared_down`, `router`, `shared_expert_gate`, `hc_mix_down`, `hc_mix_up`, `hc_block_inject`, `gdn_qkv`, `gdn_z`, `gdn_a`, `gdn_b`, `gdn_out`, `qsa_q`, `qsa_k`, `qsa_v`, `qsa_o`, `indexer_qk`, `engram_key`, `engram_value`, `lm_head`, `embed`, `mtp_fc` (the MTP's `fc_hidden` and `fc_embedding`; in no alias). Never quantized: norms, `conv1d`, `A_log`, `dt_bias`, buffers. Activation classes: `kv` (QSA K after norm and RoPE, and V, as the cache stores them, so every read, also of the same chunk, sees the stored form), `index_keys` (pooled indexer keys, as cached), `engram` (the n-gram table's gathered rows, equal to quantizing the table).
  - Aliases: `experts` (expert_*), `shared` (shared_gate/up/down), `engram_proj` (engram_key, engram_value), `dense` (`qsa_*`, `indexer_qk`, `gdn_qkv`, `gdn_z`, `gdn_out`, `shared`, `hc_mix_down`, `hc_mix_up`, `engram_proj`, `lm_head`).
  - Weight classes are one weight transform, composed with the caller's: Routed Experts are quantized on the GPU from the pristine bf16 copy at every stream-in, so a new spec needs no reload; every tensor is quantized in dim-0 slices of ≤ 32 M elements, which bounds the GPU temporaries. A tensor changed by both the spec and the caller's transform raises: a resident one at `configure` (rolled back), a Routed Expert at its first stream-in.
- **`expert-stats`**: the statistics of Qwen's Coded Pack quantizer (M2, QUANT-METHODS): the fp32 Teacher (sparse QSA) over QUANT-METHODS' stratified sample of the Qwen Calibration Set (`--calibration`, default `$TTIOM_DATA_DIR/calibration-qwen4`; per category its share of `--tokens`, seed 0, each document cut at 16,384 tokens, a fresh cache each, calls of 2,048: 276 documents, 240,409 tokens), every Routed Experts module's input rows rounded to bf16 and its top-8 experts dumped (`DIR/dump/`, ≈ 39.4 GB, deleted at the end), then per MoE layer on the GPU (TF32 off) the unweighted per-expert Hessians: `gate_up` = XᵀX/n of the expert's rows, `down` = AᵀA/n with A = silu(X W_gᵀ) ⊙ (X W_uᵀ) in fp32 from the checkpoint's `gate_up_proj`; an expert with < 256 rows holds the mean of the layer's experts with ≥ 256. Output (`--out`, default `$TTIOM_DATA_DIR/expert-stats-qwen4`): `layer-LL.safetensors` (LL 00–39: `experts.E.gate_up` fp32 [2048, 2048], `experts.E.down` fp32 [512, 512], `rows` int64 [256], the true counts) and `manifest.json` last (`method` `m2`, `statistic` `hessian`, `layers`, `experts`, `calibration` the sha256 of the set's `calibration.json`, `tokens`, `teacher` the ttiom commit, the shapes, the documents, the recipe, provenance, wall and peaks); the format is fixed by `QWEN-EXPERT-PACKS`' plan (§ Expert statistics format), and `ttiom-convert build` reads it. Resumes: a present `manifest.json` is a no-op; a complete dump (`dump/done.json`) skips the Teacher and computes the missing layer files; an incomplete one is captured again. Exits 1 before the load when the file system lacks room for the dump and the files (≈ 222 GB on Qwen; run it on /v/data1). Memory slice first (150G), then the `ram` and `gpu` locks; never beside a build or another full-model job, and no Verification or Recheck while it writes. Budgets: wall ≤ 60 min (the measured 3,163 s below + 14 % for load; the user's decision Q1 of 2026-12-07), peak host ≤ 150 GB, GPU ≤ 30 GiB; writes ≈ 39.4 GB dump + 182.5 GB kept. Measured (REAL-BUILD, 2026-12-07, load ≈ 11, checkpoint mostly cold): 3,163 s (52.7 min: load 107 s, Teacher capture 954 s, the Hessian layer phase 2,090 s at 20.5–66 s a layer), peak host 143.4 GB, GPU 14.5 GiB, reads 361 GB, writes 222.0 GB; 23 experts take the fallback. The ≈ 170 GiB of layer files are deleted after the real build (`manifest.json` kept: the Coded Pack records its sha256).
- Python API (`ttiom_qwen4_teacher`): `Teacher.load(checkpoint, device)`; `configure(precision=Precision(...), qsa=, transform=, transform_label=, quant=, mtp_hnorm=)` (the weight transform `(name, pristine bf16 on the device) -> values or None`, called at `configure` for resident tensors and at every stream-in for Routed Experts); `forward(ids, chunk)`; `calls(ids, ends, cache=None, *, streams=False)` (`(start, end, hidden, cache)` per call: the calls ending at `ends` on one cache, a given cache continued at the positions it holds; `forward` is `calls` with uniform ends; `streams=True` adds the layer-39 `out` [rows, 8192] as a 5th item); the MTP: `Teacher.mtp` (the `Mtp` module), `configure(..., mtp_hnorm=...)` (`"flat"` or the historical grouped-stream mode), `mtp_cache()`, `mtp_rows(h, ids, cache) -> MtpRows` (`start`, `h`, `ids`, `out` [T, 8192] pre-mixer, `final` [T, 2048]; `teacher.logits(final)` are the Draft logits), `mtp_chain(cache, last, draft, steps=2) -> [MtpRows]`, `mtp.draft(logits)`; `rows(segments, chunk, last)`; `write(out, ids_file, rows)`; `model` for forward hooks (our cast hooks come first, so a hook on a part module sees its inputs in the part's dtype).
- Tests (`Q` is the prefix; the default ones run a tiny random checkpoint on the CPU in ~3 s and are not in the Quickcheck):
  `set -a; . .cswd/machine.env; set +a; Q="scripts/qwen4-teacher run"; systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=16G -- $Q python -m pytest tools/qwen4-teacher/tests` (safe from the main checkout and from Worktrees)
  `flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model.py -v -s` (one in-process load; single cases by node ID, still with `-m model`)
  `flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_cli.py -v -s` (subprocesses; never beside the other)
  `systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 4500 $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_expert_stats.py -v -s` (the real `expert-stats` capture into the default directory, which the Qwen build reads; a complete directory is only checked: files, shapes, 276 documents and 240,409 tokens, Σ rows = tokens × 8, finite H with a non-negative diagonal, the fallback means, the budgets)
  `systemd-run --user --scope -p MemoryMax=150G flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 900 $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_quant.py -v -s` (the starting quant mix against fp32, one load)
  `N=$TTIOM_TMP_DIR/qwen4-pack.npz; uv run --project python python -m ttiom.convert.unpack $TTIOM_QWEN4_MODEL_DIR $TTIOM_QWEN4_CHECKPOINT_DIR $N && systemd-run --user --scope -p MemoryMax=150G flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 env TTIOM_QWEN4_PACK_NPZ=$N $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_pack.py -v -s; rm $N` (the pack check: Qwen's Device Pack, decoded and un-transformed by `ttiom.convert.unpack` (5.7 GB of bf16 bits, 65 s, 20 GB peak), as the weight transform, against the mix it stores faked by `--quant`, both against fp32 on the Teacher set, one load; fails when the Pack is significantly worse by QUANT-FORMATS' decision rule)
  `$Q python -m pytest tools/qwen4-teacher/tests/test_teacher.py -k plain_hf` (default: the Teacher's CPU path against a plain `from_pretrained` fp32 forward of the tiny checkpoint in the same calls, eos and special ids at the start and in the middle)
  `systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- flock -w 600 .cswd/locks/ram.lock timeout 3600 nice -n 10 $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_reference.py -v -s` (no gpu lock, ~2.5 min, ~100 GB host: plain HF bf16 on the CPU, no Teacher code, over the long sample's first 2,048 ids against `long/teacher.tsv`; bounds from the Teacher's own bf16-vs-fp32 noise there, § Qwen Teacher data)

Measured (2026-12-05, RTX 5090, warm page cache; ids from the repository's tracked `docs/` and `src/` text, test input only; the QSA and chunking rows at the fixed revision `TEXT_REVISION` 6319a689 of `tools/qwen4-teacher/tests/conftest.py`, earlier runs read the working tree):

| What | Result |
|---|---|
| Load (text-only, checks, placement, pinning) | 44–90 s; host peak 98.7–100.6 GiB (RssAnon + RssShmem: the n-gram table ~38 GiB anonymous, the pinned Routed Experts ~60 GiB shared) |
| Teacher set, 5 × 1,000 positions, fp32, one `batch` | 86 s wall including a 54 s load; rows 23 s |
| 262,144 positions, fp32, `--last 2048`, chunk 2,048 | 518 s wall (load 60 s, rows 449 s); GPU peak 27.5 GiB reserved (`embed_tokens` on the host; 30.35 GiB with it on the GPU); host peak 100.6 GiB; 2.0 MiB written |
| Determinism: two fp32 runs of 2,048 positions in one load | byte-identical `teacher.tsv` |
| bf16 compute against fp32, 2,048 positions | top-1 93.5 %, KL 0.0153 |
| QSA patch against HF's dense-mask SDPA, 65,536 positions, fp32, 2,048-position chunks | layer 3 (first QSA layer): identical selections at every position, attention output max relative difference 1.9e-6; end to end top-1 98.68 %, KL 0.0019, max \|Δlogp(target)\| 1.94, 60,257 positions whose selection differs in some QSA layer (fixed revision; working-tree runs: 98.71–98.78 %, KL 0.0014–0.0019); ~400 s for both modes |
| One-shot 8,192 against 4 × 2,048, fp32 | top-1 99.50 %, KL 6.1e-4 (fixed revision; working tree: 99.48 %, 7.4e-4) |
| Pack check (2026-12-06, QWEN-PACKS): Qwen's Device Pack (QUANT-FORMATS' mix, BFP8_b along N) against `--quant dense=bfp8,qsa_o=bf16,gdn_qkv=bf16,gdn_out=bf16,hc_mix_down=bf16` (along K), Teacher set, 4,995 positions, one load | Pack top-1 93.75 %, KL 0.0364; mix 93.89 %, KL 0.0451; Pack − mix Δtop-1 −0.14 pp [−0.75, +0.45], ΔKL −0.0086 [−0.0163, −0.0007] (95 % block bootstrap): not worse, KL lower; 891 transformed tensors; wall 218 s |
| `--quant experts=mxfp4s,dense=bfp8,kv=bfp8tc,index_keys=bfp8tc,engram=e4m3` against fp32 rows, 2,048 positions (fixed revision), one load | top-1 91.74 %, KL 0.0299; wall 123 s with a 92 s load; configure 1.2 s; rows 20.8 s against fp32's 7.1 s, so the stream-in quantization (`mxfp4s` of every Routed Expert, every chunk) is 66 % of the quantized rows' time |
| Real MTP load check (2026-12-15, `MTP-GOLDENS`, commit `1ad2d04a`): `pytest -m model tools/qwen4-teacher/tests/test_model.py::test_mtp_load_checks -v -s` | 31 `mtp.*` keys loaded (0 missing, 0 unused, 0 ignored), all pristine tensors bit-equal to checkpoint; load 123.6 s, peak host 102.9 GiB |
| `mtp-agree` (2026-12-15, `MTP-GOLDENS`, commit `1ad2d04a`): `scripts/qwen4-teacher mtp-agree --ids data/teacher/qwen4.ids.json --out $TTIOM_DATA_DIR/teacher-qwen4/mtp-agree --source-commit 1ad2d04a3b346ea86ecdb6a579855810d41523f7` | wall 145.0 s (load 110.9 s, eval 34.1 s for both variants), peak GPU 13.5 GiB, peak host 105.0 GiB; `flat` all 71.91 %, confident 83.08 % (≥ 60 % bound); grouped-stream all 73.13 %, confident 84.10 % |

`mtp-agree` per segment on `data/teacher/qwen4.ids.json` (teacher-forced Draft 1 at row `p` vs Backbone argmax at `p + 1`; confident = Backbone float64 top-1 − top-2 margin at `p + 1` > 1 nat; saved in `$TTIOM_DATA_DIR/teacher-qwen4/mtp-agree/agree.json`):

| Segment | `flat` all | `flat` confident | grouped-stream all | grouped-stream confident |
|---|---|---|---|---|
| `code` | 878 / 999 (87.89 %) | 811 / 853 (95.08 %) | 898 / 999 (89.89 %) | 821 / 853 (96.25 %) |
| `docs` | 697 / 999 (69.77 %) | 448 / 520 (86.15 %) | 711 / 999 (71.17 %) | 455 / 520 (87.50 %) |
| `english` | 643 / 999 (64.36 %) | 455 / 566 (80.39 %) | 662 / 999 (66.27 %) | 470 / 566 (83.04 %) |
| `multilingual` | 816 / 999 (81.68 %) | 718 / 794 (90.43 %) | 823 / 999 (82.38 %) | 723 / 794 (91.06 %) |
| `agent` | 558 / 999 (55.86 %) | 495 / 790 (62.66 %) | 559 / 999 (55.96 %) | 494 / 790 (62.53 %) |
| `all` | 3,592 / 4,995 (71.91 %) | 2,927 / 3,523 (83.08 %) | 3,653 / 4,995 (73.13 %) | 2,963 / 3,523 (84.10 %) |

**Noise floor.** The QSA patch and one-shot rows are the fp32 Teacher's own reduction-order noise on non-memorised text, not a patch error: about 0.5–1.3 % top-1 (KL 6e-4–1.9e-3) at 8k–64k positions. In the first QSA layer (layer 3) the patched and HF attention select identical entries at every position and their outputs differ by ≤ 1.9e-6 (relative; the opt-in test bounds it at 1e-5). Deeper layers' indexers then flip near-tie top-k choices on such differences, and the flips compound with depth (at 8,192 positions: 2 positions in layer 7, 1,522 in layer 39); chunking alone does the same from layer 3 on, through the GDN layers' chunked recurrence. fp32 GEMM, SDPA and grouped expert GEMM are IEEE fp32 (no TF32; relative error ≤ 7e-7 against float64). The feasibility study's 99.94 % was a memorised text with far larger margins. CEILING and QUANT-* read their long-sample numbers against this floor; the Epic's targets are unchanged. The opt-in tests bound it: QSA end to end top-1 ≥ 98.5 %, KL ≤ 2e-3; chunking top-1 ≥ 99.0 %, KL ≤ 1.5e-3.

### Qwen Teacher data

What Qwen's quality is measured on (CEILING, QUANT-*, CALIB, QWEN-RUNS read it):

| File | What |
|---|---|
| `data/teacher/qwen4.ids.json` | the five Teacher texts' first 1,000 Qwen ids each (JSON map of segment name to token-id lists; every special text matched, so `agent`'s `<\|im_start\|>`, `<\|im_end\|>`, `<tool_call>` are single ids; `tokenizer` = the `tiktoken.model` sha256): `ttiom-quality ids --model qwen4` |
| `data/teacher/qwen4-long.json` | the long sample's recipe (Open-SWE-Traces' opencode shard 0 pinned by revision, size and sha256; filters `resolved` 1 and MIT/Apache-2.0/BSD; seed, target 262,144, effort xhigh) and its recorded result (repository, trajectory ids, tokens, shares by category and segment tag for the whole and the last 2,048 positions, sha256 of `long.txt` and of the ids as u32 LE, the four tokenizer and encoder pins) |
| `$TTIOM_DATA_DIR/teacher-qwen4/sources/` | the pinned parquet (194 MB) |
| `$TTIOM_DATA_DIR/teacher-qwen4/long/` | `long.ids.json` (one segment `long`), `long.txt` (for reading only: never re-tokenize it), and their Teacher rows |
| `data/teacher/qwen4-retrieval.json` | the planted-fact retrieval samples' recipe (same pinned parquet and filters, seed `ttiom-qwen4-retrieval-1`, effort `xhigh`, depths 2/10/25 %, reserve 8,192) and recorded results for 524,288 and 1,048,576 (prompt tokens, fill share, facts with key/value/position/depth, question, repositories and trajectory ids in order, ids u32 LE sha256, pins) |
| `$TTIOM_DATA_DIR/teacher-qwen4/retrieval/<L>/` | `prompt.ids.json` (one segment `prompt`) and `sample.json` for `ttiom-eval retrieval --sample DIR` |
| `$TTIOM_DATA_DIR/teacher-qwen4/set/` | the Teacher rows of `qwen4.ids.json` |
| `$TTIOM_DATA_DIR/teacher-qwen4/mtp-agree/` | `agree.json`: Teacher-forced MTP Draft-1 agreement on `qwen4.ids.json` for `flat` and grouped-stream `hnorm` (`scripts/qwen4-teacher mtp-agree`) |
| `$TTIOM_DATA_DIR/teacher-qwen4/ceiling/{set,long}/` | CEILING's four-part ceiling rows, copied unchanged from its runs `set-r3-four` and `long-r3-four`: precision `bf16+fp32:hc,qsa,indexer,router` (bf16 compute, fp32 for hc, qsa, indexer and router); long with `--last 2048`. The quantized target is paired against them (`ttiom-eval quality --baseline`, `docs/PERF.md` § Quality fields) |
| `$TTIOM_DATA_DIR/expert-packs-qwen4/` | REAL-BUILD's records of the real Coded Packs: `fixture-m2d1/` (QUANT-METHODS' GPU fixture of M2, four `L{ll}.E{eee}.npz` and `README.json`; `python/tests/convert/test_expert_packs_model.py`'s fixture check), `expert-stats.manifest.json` (the statistics' manifest; its sha256 is `coded-pack.gguf`'s `ttiom-coded.quant`), `rows/<run>/` (Teacher rows of the checkpoint with each pack's decoded experts, `decoded_checkpoint.py`: `mx-*` `coded-pack.gguf`, `b8-*` `coded-pack-bfp8.gguf`; `-set-fp32`, `-set-ceil`, `-long-ceil`; `decoded.json` beside each) and the `batch` plans |
| `data/teacher/qwen4-ceiling.json` | per `set` and `long`: the source run, `precision`, `ids_sha256` and `last` from its manifest, and `teacher_tsv_sha256` |
| `$TTIOM_DATA_DIR/longgate/agent/opencode-256k-teacher/` | fp32 Teacher rows (`teacher.tsv`, `teacher.tsv.seg.json`, `manifest.json`) for `opencode-256k.ids.json` (`--last 32593`, covering all 35 cuts; hashes in `data/longgate/qwen4.json`) |
| `$TTIOM_DATA_DIR/longgate/agent/omp-256k-teacher/` | fp32 Teacher rows (`teacher.tsv`, `teacher.tsv.seg.json`, `manifest.json`) for `omp-256k.ids.json` (`--last 32004`, covering all 27 cuts; hashes in `data/longgate/qwen4.json`) |

### Long Gate fixtures (`015-QW4-PERF/LONG-GATE`)

Hash-locked fixtures and Teacher rows verified by `ttiom-eval longgate` against `data/longgate/qwen4.json` before starting any engine. All runtime fixtures live under `$TTIOM_DATA_DIR/` on `ttb1` (files built on `beha` are copied to `ttb1` and hash-checked); only the manifests are committed.

| Artifact | Path | Builder command | Build / storage host |
|---|---|---|---|
| Fixture & Teacher hash manifest (committed) | `data/longgate/qwen4.json` | updated by builders (`--record`) | committed in git |
| Baseline record (committed, portable MXFP4 Tier-1 reference) | `data/longgate/qwen4-baseline.json` | `ttiom-eval longgate --level full --record-baseline` | committed in git (points to `ttb1:$TTIOM_DATA_DIR/longgate/baseline/9fc39965225d-e64ad2bb/`) |
| Baseline record (committed, `C3-GPTQ-v1` primary Card File) | `data/longgate/qwen4-c3-gptq-v1-baseline.json` | `ttiom-eval longgate --level full --record-baseline` | committed in git (points to `ttb1` & `beha`: `$TTIOM_DATA_DIR/longgate/baseline/6f1eb7b00447-725e5543/`) |
| Reused Teacher set | `data/teacher/qwen4.ids.json`, `$TTIOM_DATA_DIR/teacher-qwen4/set/` | `ttiom-quality ids --model qwen4`; `scripts/qwen4-teacher rows` | `beha` / `ttb1` |
| Reused long sample + Teacher rows | `$TTIOM_DATA_DIR/teacher-qwen4/long/{long.ids.json,teacher.tsv}` | `ttiom-quality long-sample`; `scripts/qwen4-teacher rows` | `beha` / `ttb1` |
| 500K drift & probe transcript (`long500`, 512,154 ids) | `$TTIOM_DATA_DIR/longgate/long500.ids.json` | `ttiom-quality longgate-long500` (extends `long.ids.json`, preserving its 263,604-id prefix) | `ttb1` / `ttb1` |
| 9 needle prompts (8 facts + 2 chains; `262144`, `393216`, `524288` × `s1..s3`) | `$TTIOM_DATA_DIR/longgate/needles/<L>-s<S>/{prompt.ids.json,sample.json}` | `ttiom-quality longgate-needles` | `ttb1` / `ttb1` |
| 4 agentic replay fixtures (`opencode` 35/36 cuts, `omp` 27/27 cuts; 256K & 500K) | `$TTIOM_DATA_DIR/longgate/agent/{opencode,omp}-{256k,500k}.{ids,cuts}.json` | `ttiom-quality longgate-agent` (from `beha:/v/data1/ttiom/cache-e2e/*/{opencode,omp-chat}/server.log`) | `beha` (CPU) / `ttb1` |
| 256K agentic Teacher rows (`opencode`, `omp`) | `$TTIOM_DATA_DIR/longgate/agent/{opencode,omp}-256k-teacher/{teacher.tsv,teacher.tsv.seg.json,manifest.json}` | `scripts/qwen4-teacher rows --ids ... --out ... --last <N> --compute fp32 --chunk 2048` (`--lock ram --lock gpu`) | `beha` (GPU) / `ttb1` |

The long sample (`ttiom.quality.sessions`) chains the kept trajectories of one repository, rendered by Qwen's shipped encoder (`ttiom.models.by_id("qwen4").encoder()`, backed by `python/src/ttiom/client/encoding_qwen4.py`) with ids from its segments: repositories in `visit_order(seed, "repo", …)`, the first whose chained session, cut after the first assistant message reaching 262,144 ids, has tool results as its largest category (≥ 40 %) and tool results plus calls ≥ 50 %. It is getmoto/moto: 263,604 ids, 10 trajectories, tool results 53.5 %, calls 13.2 %, reasoning 24.9 %; its last 2,048 positions are reasoning (1,947), a tool call (73) and content.

```sh
uv run --project python ttiom-quality long-sample [--out DIR]   # fetch, build, write long.ids.json and long.txt (~10 s);
                                                               # exit 1 naming the first field that differs from the manifest
uv run --project python ttiom-quality retrieval-sample --context-length L [--out DIR] [--record]
                                                               # build prompt.ids.json and sample.json for L (524288, 1048576);
                                                               # verifies against data/teacher/qwen4-retrieval.json
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 1200 \
    scripts/qwen4-teacher rows --ids data/teacher/qwen4.ids.json --out $TTIOM_DATA_DIR/teacher-qwen4/set
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 \
    scripts/qwen4-teacher rows --ids $TTIOM_DATA_DIR/teacher-qwen4/long/long.ids.json --out $TTIOM_DATA_DIR/teacher-qwen4/long
# the ceiling rows (regenerate only if lost; then record the new sha256 in data/teacher/qwen4-ceiling.json)
systemd-run --user --scope --slice=ttiom-jobs.slice -p MemoryMax=150G -- flock -w 600 .cswd/locks/ram.lock \
    flock -w 600 .cswd/locks/gpu.lock timeout 2400 scripts/qwen4-teacher rows --ids data/teacher/qwen4.ids.json \
    --out $TTIOM_DATA_DIR/teacher-qwen4/ceiling/set --compute bf16 --fp32 hc,qsa,indexer,router
systemd-run --user --scope --slice=ttiom-jobs.slice -p MemoryMax=150G -- flock -w 600 .cswd/locks/ram.lock \
    flock -w 600 .cswd/locks/gpu.lock timeout 3600 scripts/qwen4-teacher rows --ids $TTIOM_DATA_DIR/teacher-qwen4/long/long.ids.json \
    --out $TTIOM_DATA_DIR/teacher-qwen4/ceiling/long --last 2048 --compute bf16 --fp32 hc,qsa,indexer,router
# 256K agentic Long Gate Teacher rows (beha via cswremote --lock ram --lock gpu; N = len(ids) - min(cut.position))
scripts/qwen4-teacher rows --ids $TTIOM_DATA_DIR/longgate/agent/<harness>-256k.ids.json \
    --out $TTIOM_DATA_DIR/longgate/agent/<harness>-256k-teacher --last <N> --compute fp32 --chunk 2048
```

- Both are fp32 rows for every position (no `--last`), one at a time, never beside a build, the Quickcheck or another full-model job (≤ 110 GB host). Budgets: set ≤ 20 min, long ≤ 60 min (measured below).
- `ttiom-eval quality` (QWEN-RUNS) reads them through `--ids` and `--teacher`: `data/teacher/qwen4.ids.json` with `set/teacher.tsv`; `long/long.ids.json` with `long/teacher.tsv`, scoring the last 2,048 positions.
- Measured (2026-12-06, fp32, chunk 2,048, quiet machine): set 2 min 12 s wall (load 100 s, rows 21 s), peak host 103.0 GiB; long 16 min 43 s wall (load 99 s, rows 890 s), peak host 105.1 GiB, GPU 27.5 GiB, `teacher.tsv` 273 MB. Teacher ppl / top-1: code 1.95 / 85.5 %, docs 8.90 / 51.2 %, english 5.41 / 56.2 %, multilingual 3.03 / 76.3 %, agent 35.5 / 56.3 %; long sample, last 2,048 positions 2.65 / 69.9 %, whole 126 / 46.3 % (by the target's category below).
- Measured 256K agentic Teacher rows (2026-12-16, `beha`, fp32, chunk 2,048): `opencode-256k` (`--last 32593`) 480.5 s wall (load 112.5 s), peak host 104.8 GiB, GPU 26.4 GiB, `teacher.tsv` 33 MB; `omp-256k` (`--last 32004`) 480.0 s wall (load 86.9 s), peak host 104.8 GiB, GPU 26.4 GiB, `teacher.tsv` 32 MB.
- **The model predicts other roles' text badly inside a chat** (007-QWEN4-35B/TEACHER-NON-ASSISTANT-PPL). Long sample by target category, Teacher ppl / top-1: system 1,031 / 19.5 %, user 1,092 / 28.1 %, tool results 1,900 / 24.9 %, role frames 28,708 / 22.3 %; reasoning 2.64 / 70.3 %, content 1.78 / 80.0 %, tool calls 1.12 / 96.1 %. It is the checkpoint, not the Teacher: on the first 2,048 ids (all system prompt) the Teacher's fp32 rows (ppl 947), its bf16 rows (897), a plain HF forward without Teacher code (956) and tt-llama.cpp's own implementation and conversion (826, MXFP4 experts, CPU) agree. What sets it is a chat frame at the sequence's start, for the whole sequence after it: the same 500 tool-schema ids score 2.05 alone, 357 after `<|im_start|>system\n` (llama.cpp 364), 292 after `<|im_start|>user\n`, but 3.35 when 64 plain ids precede the frame, and the whole prefix scores 13.9 after 1,024 mid-session ids; `<|endoftext|>` ahead does not help. Generation is coherent. This fits post-training loss on the assistant's tokens only.
- Positions for CEILING and QUANT-*: unchanged, the user's metric of 2026-12-06 (top-1 on the confident positions, margin > 1 nat; KL over all positions) on the set's positions and the long sample's last 2,048, which are model-written (reasoning 1,947, a tool call 73, content). These are paired comparisons, fidelity to the Teacher's distribution, not text prediction, so the badly predicted spans are still valid positions: a quantized model must reproduce the Teacher's predictions there too, and most of them pass the confident filter (tool results 81 %, user 77 %, system 49 %: the model is confidently wrong about the text, not unsure). Read absolute ppl and top-1 only on model-written spans (the long sample's last 2,048, the set's plain texts); `agent`'s 35.5 and the long sample's whole 126 measure this behaviour.
- Tests: `python/tests/quality/test_qwen4_data.py` (the manifests; the built files where present; the ceiling copies' sha256, and `pair` reproducing QUANT-METHODS' `set-ceil` row: top-1 94.23 [93.24, 95.20] %, conf. top-1 99.49 [99.10, 99.80] %, KL 0.0381 [0.0244, 0.0545]), `python/tests/test_shipped.py` (opt-in `model`: the shipped transformers tokenizer gives the same ids).

### Qwen golden data

`$TTIOM_DATA_DIR/refdata-qwen4/` holds the fp32 Teacher's values per layer and per op for small prompts, taken through forward hooks and pre-hooks on HF's modules and wrappers of the module-level functions HF's layers call (`ttiom_qwen4_teacher.golden`), plus HF's cache state at every call end: QWEN-STACK's stage and layer tests compare the device against them.

```sh
systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \
    flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 \
    scripts/qwen4-teacher golden model --ceiling SPEC [--sets s1,l1] [--force] [--root DIR] [--checkpoint DIR] [--source-commit SHA]
scripts/qwen4-teacher golden verify [--root DIR]               # SHA256SUMS, read-only modes, every set's ceiling report
systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \
    flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 1800 \
    scripts/qwen4-teacher golden xcheck --llama-bin BIN --gguf FILE [--sets mtp-s1,mtp-l1] [--force] \
        [--root DIR] [--source-commit SHA] [--llama-arg=ARG ...]
```

- `--ceiling SPEC` (required) is CEILING's precision as the `precision` string (`bf16`, `bf16+fp32:hc,qsa,indexer,router`), parsed by `Precision.parse`; a malformed or fp32 SPEC, or an unknown set, is a usage error (exit 2). Each set written records it as `ceiling`, and is rerun at it for its ceiling report (§ Ceiling report below).
- `--source-commit SHA` (`golden.source_commit`): remote Mirrors synced by `cswremote` have no `.git`. On a checkout without its own `.git`, the default root requires `--source-commit` (40-hex SHA; exit 2 without it or if malformed) and runs no `git`, recording `SHA` as the files' `commit` metadata and the manifests' `versions.ttiom_commit` (non-default `--root` without the flag falls back to `unknown`). With its own `.git`, uncommitted changes (untracked files too) under `tools/qwen4-teacher/` or `python/src/ttiom/` exit 1 on the default root, and `--source-commit` (if given) must equal `HEAD` (else exit 2). When running from a git-less Mirror, the Worker checks locally that `git status --porcelain -- tools/qwen4-teacher python/src/ttiom` is empty, syncs the Mirror after that commit, and passes the Worktree's `HEAD` to `--source-commit`.
- Before the model loads: the plans are resolved against the checkpoint's `config.json` (vocabulary, eos position, layer kinds, calls; a mismatch exits 1 naming the field); a root whose `reports/ceiling/manifest.json` names another `ceiling` exits 1 (a new SPEC needs a new root); existing sets are skipped when their ceiling report exists too (`--force` replaces one, the old set staying until the new one is complete); a set whose estimate exceeds its budget, or whose held values exceed 4 GiB, exits 1 with nothing written; for MTP sets, the base set must exist in the root (or earlier in `--sets`) with its `manifest.json` and prompt ids matching what the base plan resolves to (else exit 1 with nothing written). During an MTP capture, if the Backbone's greedy decode ids differ from the base set's `ids.json`, the capture aborts and exits 1 with nothing written.
- The Teacher runs `configure()`d: fp32, sparse QSA, no quant or transform. Memory slice first, then the `ram` and `gpu` locks; never beside builds or other full-model jobs.
- Safetensors dump layout (`ttiom.ref.dump` / `ttiom::test::RefDump`): Tensors drop B (`B = 1`) and keep fp32 in HF's layout (heads and dims as HF's modules hold them); `router.picks`, `engram.ids`, `ids` and `argmax` are I64, `indexer.topk` I32; one row per position from `first_pos` (`first_pos.<point>` where a point starts later in the same file). `ids.json` stores `{"prompt", "decode"}` with `n_decode + 1` greedy ids (lowest id on ties). File metadata: `fixture` (`model/<set>`), `prompt`, `phase`, `step` (empty in the prefill), `start_pos`, `first_pos`, `layer` (`0`… or `top`), `precision` = `fp32`, `commit`, `source` = `teacher`. State files: § State below.
- `manifest.json`: `set`; `prompt` (`name`, `n_tokens`, `n_decode`, `sources`: the ids files with their sha256 and slices); `calls` (the prefill calls); `plan` (the rules); `select` (`{"prefill" | "decode" | "chain/2" | "chain/3": {"L00" … | "top": {point: first_pos}}}`, `decode` being step 0's; step k holds the same points from n + k); `points`; `logits_rows` (half-open, absolute positions); `state_at` (ascending R); `absent` and `derived` (`{point: reason}`, below the points table); `cache_layout` (§ State); `budget`, `estimate_bytes` (from the points' and state points' shapes, equal to the tensor bytes written), `bytes`; `ceiling`; for MTP sets, `base`, `base_manifest_sha256`, `hnorm` (`flat` or historical grouped-stream), and `anchors`; the run: `wall_seconds`, `peak_gpu_bytes`, `peak_host_bytes`, `load`, `argv`, and the Teacher's `tool`, `checkpoint`, `precision`, `qsa`, `versions` (with `ttiom_commit`).

| Set | Prompt ids / Base | Calls | Decode | Points | Budget |
|---|---|---|---|---|---|
| `s1` | 96: `qwen4.ids.json` `agent`[:63], 248044 (HF's eos, the Engram's cut, at 63), `code`[:32] | [0, 64), [64, 96) | 8 | `core` at every layer, `kv` at the QSA layers, top every row; `all` at layers 0, 1, 2, 3, 7, 38, 39 every row | 1.5 GB (estimate 1.12 GB) |
| `l1` | 2,560: `long.ids.json` `long`[:2560] | [0, 2048), [2048, 2496), [2496, 2560) | 8 | `kv` at the QSA layers every row; `core` at the QSA layers from 2,048, at the GDN layers from 2,496; `ids` every row; `embed`, `final.x`, `logits`, `argmax` from 2,496; the QSA and indexer points of `all` at the QSA layers from 2,048 (no GR: with it, 2.77 GB) | 2.5 GB (estimate 2.08 GB) |
| `tiny` | 48 ids of the tiny test checkpoint, `torch.randint(0, 290, seed 0)` with its eos 300 at 14 | [0, 16), [16, 48) | 3 | `core`, `kv`, top as `s1`; `all` at layers 1, 2, 3 from 40 (11 rows, all sparse, so the set and its ceiling report fit the committed 2 MiB) | 2 MiB |
| `mtp-s1` | base `s1`, `hnorm` = `flat`, anchors 0..103 | as `s1` | 8 | `core`, `kv`, `all`, `mtp` at L40, MTP top: every row (prefill, decode, `chain/2`, `chain/3`) | 1 GB |
| `mtp-s1-ps` | base `s1`, historical grouped-stream `hnorm`, anchors 0..103 | as `s1` | 8 | as `mtp-s1` | 1 GB |
| `mtp-l1` | base `l1`, `hnorm` = `flat`, anchors 2,496..2,567 | as `l1` | 8 | `kv` at L40 every row; `core`, `mtp`, QSA/indexer points of `all` at L40 from 2,048; MTP top from 2,496 (plus `chain/2`, `chain/3` at anchors) | 1 GB |
| `mtp-tiny`, `mtp-tiny-ps` | base `tiny`, `flat` / historical grouped-stream `hnorm`, anchors 44..50 | as `tiny` | 3 | `kv` at L04 every row; `core`, `mtp`, `all` at L04 and MTP top from 40 + decode (plus `chain/2`, `chain/3` at anchors) | 512 KiB each (≤ 1 MiB together) |

The decode steps are 1-position calls on the same cache, each fed the previous argmax (HF runs GDN's recurrent rule there, as the device's decode). Points (T rows; per-row shapes in the real dims; `in`/`out` and the other stream points are hc_count × hidden = 8,192 wide):

| Tier | Points (shape; site) |
|---|---|
| `core` | `in`, `out` [T, 8192] (decoder layer input, before the Engram at layer 1, and output); `attn.x` [T, 2048], `attn.post` [T, 4] (`attn_hyper_connection` outputs 0 and 2); `attn.y` [T, 2048] (mixer output); `mid` [T, 8192] (`mlp_hyper_connection` input); `ffn.x`, `ffn.post` (`mlp_hyper_connection` outputs 0 and 2); `router.logits` [T, 256], `router.weights` [T, 8], `router.picks` [T, 8] (`mlp.gate` outputs 0, 1, 2); `shared.out` [T, 2048] (`shared_expert`); `shared.gate` [T, 1] (`shared_expert_gate`, before sigmoid); `routed.out` [T, 2048] (`mlp.experts`); `ffn.y` [T, 2048] (`mlp` output) |
| `core`, Engram layer 1 | `engram.ids` [T, 16] (`ngram_embedding` input); `engram.rows` [T, 2048] (`ple_embedding` output); `engram.key`, `engram.query` [T, 8192] (`norm_key`, `norm_query` outputs); `engram.value` [T, 2048] (`value_proj`); `engram.gated` [T, 8192] (`norm_conv` input); `engram.conv_in` [T, 8192] (`norm_conv` output); `engram.out` [T, 8192] (`ple` output) |
| `kv` | `qsa.k`, `qsa.v` [T, 2, 256]: the QSA layer's cache after each call, rows [start, end), after norm and RoPE (as cached) |
| `all`: GR, h in `attn`, `ffn` | `h.gr.norm` [T, 8192] (`hc_norm`); `h.gr.down` [T, 256] (`input_mix_weight_down`, before `/ hc_count` and SiLU); `h.gr.up` [T, 8192] (`input_mix_weight_up`, before sigmoid); `h.gr.inject` [T, 4] (`block_inject_weight`, before `/ hc_count` and sigmoid); every layer |
| `all`: GDN | `gdn.qkv` [T, 8192], `gdn.z` [T, 4096], `gdn.a`, `gdn.b` [T, 32] (in-projections); `gdn.q`, `gdn.k` [T, 16, 128], `gdn.v` [T, 32, 128], `gdn.g`, `gdn.beta` [T, 32] (the inputs of `torch_chunk_gated_delta_rule` in the prefill, `torch_recurrent_gated_delta_rule` in decode: after conv and SiLU, before the kernel's L2 norm); `gdn.core` [T, 32, 128] (the rule's output 0); `gdn.normed` [T, 4096] (`out_proj` input) |
| `all`: QSA | `qsa.q_normed` [T, 16, 256], `qsa.k_normed` [T, 2, 256] (`q_norm`, `k_norm` outputs, before RoPE); `qsa.q` [T, 16, 256] (the attention function's query, after RoPE); `qsa.gate` [T, 4096] (`q_proj` output, each head's second half of 2 × 256, as HF's chunk); `qsa.attn` [T, 16, 256] (the attention function's output); `qsa.gated` [T, 4096] (`o_proj` input) |
| `all`: indexer | `indexer.qk` [T, 640] (`index_qk_proj`); `indexer.q_normed` [T, 4, 128] (`q_layernorm`); `indexer.scores` [T, ⌈end / 4⌉] (`select_compression_indices`' `scores`, unmasked; `end` is the file's end, rows of an earlier call right-padded with 0: a reader masks blocks b ≥ (p + 1) // 4 for row p); `indexer.topk` [T, 2051] I32 (its result: positions of the top ≤ 512 blocks in HF's order, then the unfinished block's positions; −1 for none) |
| `mtp` (L40 / L04) | `mtp.h` [T, 8192] (`pre_fc_norm_hidden` input: Backbone layer-39 `out` on fill/decode rows, the MTP's own previous `out` on chain rows); `mtp.hnorm` [T, 8192] (`pre_fc_norm_hidden` output); `mtp.enorm` [T, 2048] (`pre_fc_norm_embedding` output); `mtp.emb` [T, 2048] (`fc_embedding` output); followed by `in` (fused streams, `eh_proj` output) and the `core`, `kv`, `all` tiers on `Mtp.layer` |
| top | `ids` [T] (what the model or MTP was fed); `embed` [T, 2048] (`embed_tokens`); `final.x` [T, 2048] (`hyper_connection_mixer` output: the Backbone's or, in MTP sets, `Mtp.hyper_connection_mixer`'s); `logits` [T, 248320] (`lm_head` on ≤ 1,024-row slices from each call's start, as the Teacher's rows); `argmax` [T] (the lowest id among the maxima; the Draft in MTP sets) |

- **MTP phases, anchors and `drafts.json`**: MTP sets hold only L40 (L04 on tiny) and MTP top points (no Backbone layer files). Phases are `prefill/` (fill rows `[0, n)`, fed Backbone layer-39 `out` and token `p + 1`, the prompt's last row taking the first greedy id), `decode/{kk}/` (catch-up row at `n + k`, fed Backbone decode `out` and greedy id `k + 1`), and `chain/{i}/` (`i` = 2, 3: one row per anchor `A` in `anchors` order at position `A + i − 1`, `start_pos` = `first_pos` = `anchors[0] + i − 1`, `end` = `anchors[-1] + i`). Draft 1 at anchor `A` is the `argmax` of the fill/decode row at `A`; chain step `i` feeds (`out` of step `i − 1`, Draft `i − 1`), so `chain/2`'s `mtp.h` equals the fill/decode `out` at `A` bitwise. For each anchor `A` in a call `[s, e)`, the chain runs after the fill call (so fill files are bitwise untouched) on a copy of the MTP cache holding rows `[0, A]`: when `A == e − 1` (every decode step and call end) a copy of the fill cache; when `A < e − 1` (a mid-call anchor) a copy of the pre-call MTP cache at `s` advanced by one partial call on `[s, A + 1)` with hooks gated off. `drafts.json` at the set root stores `{"anchors": [...], "drafts": [[d1, d2, d3], ...], "margins": [[m1, m2, m3], ...]}` (Drafts 1–3 and the float64 top-1 − top-2 logit margin in nats per step).

- `absent`: `routed.each` (HF's grouped expert kernel has no per-expert site), `indexer.q` (the indexer's q after RoPE, computed inline). `derived` (readers compute them): `router.probs` (fp32 softmax of `router.logits`), `indexer.blocks` (`indexer.topk`'s first 2,048 entries ≥ 0, divided by 4), `attn.gr.in` (the attention GR's input: `in` + `engram.out` at layer 1, `in` elsewhere).
- The function sites are wrappers installed only while a point of them is attached (`sites.attach`), the original put back by the last handle; a forward pre-hook on the owner (`linear_attn`, `self_attn.indexer`, `self_attn`) tells the wrapper its layer. `Teacher.configure()` re-registers the QSA attention function, so attach after configuring.
- Every set dumps the state at each call end and after decode: `state_at` = the calls' ends and n + n_decode (`s1` 64, 96, 104; `l1` 2,048, 2,496, 2,560, 2,568; `tiny` 16, 48, 51), about 70 MB per R in the real dims.
- Tests: `tools/qwen4-teacher/tests/test_golden.py` (the tiny set and its ceiling report through `golden model` on the CPU, with 1 torch thread; both ceiling modes at fp32 reproducing the capture bitwise; the committed `golden-tiny`'s currency; `s1`/`l1` resolved against the real `config.json` and ids files, skipped without them). The tiny checkpoint is `ttiom_qwen4_teacher.tiny` (seeded, byte-identical on every build).

#### State

`state/{RRRRR}/L{ll}.safetensors` holds HF's cache after the call that ends at R (after decode: after the last step), in HF's layout without B and in its cached dtype. Metadata: `fixture`, `prompt`, `phase` = `state`, `step` = "", `layer`, `position` = R, `precision`, `commit`, `source`; no `start_pos` or `first_pos`.

| Layers | Points (shape; HF getter) |
|---|---|
| GDN (30) | `gdn.state` [32, 128, 128] (`get_recurrent_state(l, 0)`); `gdn.conv` [8192, 4] (`get_conv_state(l, 0)`, the conv state of qkv's channels, HF's stored width w = 4) |
| Engram layer 1 (also GDN) | `engram.conv` [8192, 9] (`get_conv_state(1, 1)`: (kernel − 1) × dilation 3 positions); `engram.history` [2] I64 (`get_conv_state(1, 2)`: the last 2 ids) |
| QSA (10) | `indexer.keys` [⌊R/4⌋, 128] (`layers[l].compressed_states["indexer"]`, the complete groups' pooled keys; HF may keep a partial group's pool and padding past them, which the next call overwrites before reading); `indexer.tail` [4, 256] (`get_compression_tail(l, "indexer")`: the unfinished group's raw keys with HF's cos/sin columns, 128 + 2 × 64) |

- QSA K and V at R are the `kv` rows [0, R) of the prefill and decode files; they are not stored again.
- `cache_layout` in the manifest holds per state point `layers`, `get`, `set` (the setter call), `shape` (`"R // 4"` for `indexer.keys`) and `dtype`; `kv` (rows [0, R) of `qsa.k` / `qsa.v`, set through `update`); `from_R` (each attribute set from R, with its rule).
- `ttiom_qwen4_teacher.golden.restore(set_dir, R, model)` → `DynamicCache(config=model.config)` (or `DynamicCache(config=model.mtp.config)` for MTP sets, where `"base" in manifest`), filled through HF's setters (each state point's `set`, run by its `write` in `golden.sites.STATE`; the `kv` and GDN layers from the manifest's `cache_layout`), whose first-update branch stores the given tensor: per GDN layer `update_conv_state(gdn.conv[None], l, state_idx=0, conv_kernel_size=w)` then `update_recurrent_state(gdn.state[None], l, state_idx=0)`; at layer 1 also `update_conv_state` of `engram.conv` (state 1, w 9) and `engram.history` (state 2, w 2); per QSA layer (or L40/L04 in MTP sets) `update(k, v, l)` with the `kv` rows as [1, 2, R, 256], then `update_compressed_states(indexer.keys[None], l, None, R, group_size=4, name="indexer", tail=indexer.tail[None])`. Last, for Backbone sets, every GDN layer's `cumulative_length_linear` is set to R: `update_conv_state` adds w, and `get_seq_length()` reads layer 0's counter, from which HF's positions and masks come (MTP caches have no GDN layers and read `get_seq_length(L)` from `layers[L].keys`). A cache rebuilt from `state/{R}` and the `kv` rows reproduces the next calls bitwise (default tests from R = 16 of `tiny` and every `state_at` R of `mtp-tiny`).

#### Ceiling report

After a set's fp32 capture, `golden model` configures the Teacher to `--ceiling` and reruns the set's calls (decode fed `ids.json`'s ids, sparse QSA) twice, then configures it back to fp32 (`ttiom_qwen4_teacher.golden.ceiling`). Each mode measures the run's own value at every point the set holds against the set's files, before any forcing; the device bounds of TESTKIT and QWEN-STACK are set from these numbers.

| Mode | Forced to the fp32 capture's value | Measures |
|---|---|---|
| `per-layer` | each layer's `in` (cast to the stream's dtype); `router.picks` (each `mlp.gate`'s `forward` is wrapped: it records HF's own picks and fp32 probs, then returns the held picks with weights = the own probs gathered at them, divided by their sum, cast to the logits' dtype, as `Qwen4MoeTextTopKRouter.forward`); `indexer.topk` (the `select_compression_indices` wrapper: the own result is recorded, then the held one returned) | one layer at the ceiling on the fp32 input and choices |
| `free` | nothing | the drift of a free run |

- Held values: during the fp32 capture, observers keep on the host `in` (F32), `router.picks` (I64) and, at QSA layers, `indexer.topk` (I32) of every layer and position, prompt and decode, whatever the plan's files hold; they are freed after the set's report. `Resolved.held_bytes()` estimates them from the shapes (`l1` 3.3 GiB, `s1` 0.14 GiB); a set over 4 GiB is refused before the load. Golden values are read from the staged set one file at a time.
- Compared: every point the set's files hold at that phase, layer and row except `ids`, `engram.ids`, `argmax`, `logits` (their own section), the state files, and `in` in `per-layer`. Float points: `rel_l2` and `max_abs` (float64, over the entries finite in both) over the phase's rows; a phase spanning calls has `max_abs` the calls' maximum and `rel_l2` = √(Σ_c ‖d_c‖²) / √(Σ_c ‖g_c‖²) (`inf` when a call's golden norm is 0 and its difference is not). `indexer.scores` is compared on each row's complete blocks only, b < (p + 1) // 4 (the others zeroed on both sides; HF masks them before the selection).
- Set points, compared as sets of valid indices modulo ties of the run's own scores (a differing index is allowed when its score lies within `tie_tol` of the k-th largest score, relative to the row's largest `|score|`): `router.picks` on the own fp32 probs, ties exact (`0.0`); `indexer.topk` on its blocks (the first 16 entries in the tiny dims, 2,048 in the real ones, ≥ 0, divided by 4) and the own `indexer.scores` with the incomplete blocks −inf, ties within `TIE_TOL` = 1e-2; its last 3 (tail) entries must be equal, or the row is unequal and untied. `gap` is the largest relative gap over the untied rows (0 without one).
- Logits on `logits_rows` and every decode step, from the run's own head on the capture's slices: KL(fp32 ‖ ceiling) and top-1 (lowest id on ties) per position, and the Teacher's margin per position: the golden logits' top-1 minus top-2 value in nats (float64). A position is confident when its margin is over `confident_margin` = 1 nat; `confident_top1_agreement` is the top-1 over the confident positions (the user's decision of 2026-12-06: the ceiling's top-1 is scored there only), beside the KL over all positions.

`reports/ceiling/<set>.json`, strict JSON (a non-finite metric is the string `"inf"`, `"-inf"` or `"nan"`):

```
{ "format": 1, "set": "s1", "ceiling": "<SPEC>", "golden": "fp32", "qsa": "sparse",
  "n_tokens": 96, "n_decode": 8, "calls": [[0, 64], [64, 96]], "logits_rows": <the set manifest's>,
  "tie_tol": {"router.picks": 0.0, "indexer.topk": 0.01}, "confident_margin": 1.0,
  "modes": {
    "per-layer": {
      "forced": ["in", "router.picks", "indexer.topk"], "wall_seconds": <float>,
      "points": {<phase>: {<layer>: {<point>: <metrics>}}},
      "logits": {<phase or "decode">: {"positions": [int], "kl": [float], "top1": [0|1], "margin": [float],
                                       "mean_kl": f, "max_kl": f, "top1_agreement": f,
                                       "confident": int, "confident_top1_agreement": f}}},
    "free": { "forced": [], ... the same keys ... } } }
```

- `<phase>`: `prefill`, `decode/kk`, or (for MTP sets) `chain/2`, `chain/3`; in `logits`, `decode` gathers every decode step. `<layer>`: `"0"`… (or `"40"` / `"4"` for MTP sets) or `"top"` (`embed`, `final.x`). `<metrics>`: `{"rows", "rel_l2", "max_abs"}` for a float point, `{"rows", "unequal", "untied", "gap"}` for `router.picks` and `indexer.topk`. An entry appears exactly where the set holds the point and the mode compares it; `positions` are absolute (a row's logits predict the next id).
- **MTP ceiling reports**: `per-layer` forces `mtp.h`, L40 `router.picks` and L40 `indexer.topk` (also during mid-call partial-call cache rebuilds with the comparer paused), skips `mtp.h` in `points`, and records `forced: ["mtp.h", "router.picks", "indexer.topk"]`; `free` runs the Backbone and MTP free at the ceiling precision and compares `mtp.h`. Both modes feed the golden tokens and the golden Drafts from `drafts.json` on chain rows (so rows stay comparable; the run's own Drafts appear as logits top-1), and add `base`, `hnorm`, `anchors` to the report JSON and `chain/2`, `chain/3` to `points` and `logits`.
- In `per-layer`, `router.weights` is compared as the gate returns it (the own probs at the held picks), and `router.picks` on the wrapper's record of the own picks.
- `reports/ceiling/manifest.json`: `format`, `ceiling`; `findings` (`{"issue": "007-QWEN4-35B/CEILING", "file": "findings.md", "precision": "bf16+fp32:hc,qsa,indexer,router"}`) and `matches_findings` (`ceiling` equals it); `sets` (`{set: {"file", "wall_seconds" (both modes), "held_bytes"}}`); the last run's `peak_gpu_bytes`, `peak_host_bytes`, `argv`, and the Teacher's `tool`, `checkpoint`, `versions` (with `ttiom_commit`), `load`.
- Files: the report and the rewritten manifest are written read-only through `ttiom.refdata.write_file` and listed in `SHA256SUMS`, then the set is adopted. `reports/ceiling/` is 0555 except while a report is written (`refdata.verify` fails on a write bit under a `manifest.json`). A set counts as present only with its report: a `model/<set>/` without one is redone. `golden verify` also exits 1 when a `model/<set>/` has no `reports/ceiling/<set>.json` or no entry in the manifest.

`test/data/qwen4/golden-tiny/` (`model/{tiny,mtp-tiny,mtp-tiny-ps}/`, `reports/ceiling/` at `bf16`, `SHA256SUMS`; `tiny` ≤ 2 MiB plus `mtp-tiny{,-ps}` ≤ 1 MiB, committed) is TESTKIT's fixture. Its currency test (`test_the_committed_golden_tiny_is_current`) compares it with the same command run in-process on the session's tiny checkpoint: tensors bitwise, metadata but `commit`, manifests and reports without `wall_seconds`, `versions`, `argv`, `load`, `peak_*`, `checkpoint.dir`, and `base_manifest_sha256`. CPU matmul bits can depend on the thread count, so both run with 1 thread. Regenerate it after a change to the capture, the metrics or the tiny checkpoint (each command in the memory slice, `systemd-run … -p MemoryMax=16G --`):

```sh
T=$(mktemp -d -p /v/data1/tmp)
$Q python -m ttiom_qwen4_teacher.tiny $T/tiny     # $Q: § Qwen Teacher's test command; writes the tiny checkpoint
rm -rf test/data/qwen4/golden-tiny
TTIOM_QWEN4_TEACHER_DEVICE=cpu OMP_NUM_THREADS=1 scripts/qwen4-teacher golden model \
    --sets tiny,mtp-tiny,mtp-tiny-ps --ceiling bf16 \
    --root test/data/qwen4/golden-tiny --checkpoint $T/tiny
chmod -R u+w test/data/qwen4/golden-tiny                    # 0555 directories block git's checkout and rm
rm -rf $T
```

#### Reading it (C++)

`ttiom_qwen4_testkit` (`test/support/model/`, namespace `ttiom::test::qwen4`, headers included as `"model/<name>.hpp"`) is the host-only kit through which QWEN-STACK's tests read these sets (`ttiom::test::RefDump` handles the underlying safetensors dump layout). It uses `ttiom_dense_testkit`'s `dense/metrics.hpp` (metrics and tie rule) and does not copy it.

- `Golden` reads by absolute position, as `RefDump` does: p < n from `prefill/` (row p − `first_pos`, or `first_pos.<point>`), else `decode/{p − n}/` row 0. Layers and points come from the set's files and manifest, never hardcoded constants, so the tiny set reads the same way.
- `kv` rows [0, R) of `qsa.k`/`qsa.v` are QSA's cache at R; `state(R, …)` reads `state/{R}/L{ll}` per R.
- `router_probs` is the derived `router.probs`, a float64 softmax of `router.logits` rounded to fp32; the other two derived points are left to the consumer.
- `CeilingReport` (`ceiling_report.hpp`) is the source of every c below.
- Tests: `host_qwen4_testkit` (`host`) checks the kit on the committed `golden-tiny`. `host_qwen4_testkit_golden` (`host`, `NEEDS TTIOM_DATA_DIR`) checks the real sets and selections; without `refdata-qwen4/` it prints `skipped: no <path>` and exits 77, which ctest reports as skipped.

#### Device bounds (Qwen)

A device bound is set by the ceiling report's number for the same set, mode, phase, layer, and point (`model/bounds.hpp`), never against zero; for decode, `per-layer` takes the worst step and the chained bound takes the report's gathered `decode` entry. A device test prints `c` beside its own (`report_line`), and a missing `c` throws. No test relaxes a bound: a QWEN-STACK test that misses one stops and reports, and the user sets it.

| Check | Bound |
|---|---|
| `per-layer` (golden `in` / `mtp.h`, picks and `indexer.topk` fed): `mtp.h`, `in`, `mid`, `out` rel L2 | ≤ max(8.8e-2, 4c) (`point_bound`) |
| `per-layer`: every other float point | ≤ max(5e-2, 4c) |
| `routed.out`, `ffn.y` | reported only (MXFP4 is not in the ceiling; QWEN-STACK/MOE bounds them against `ttiom_devexp_testkit`) |
| own `router.picks`, `indexer.topk` before feeding | untied rows ≤ max(1 %, 2 × c's untied fraction) (`untied_bound`; 0 rows: 1 %; stage-level on golden `ffn.x` / `attn.x`, whole-layer own `router.picks` reported only per LAYERS rounds 1–3) |
| Drafter `per-layer` logits per phase (`prefill`, `decode`, `chain/2`, `chain/3`) | `chained_bound` on the MTP report's `per-layer` entry (`mean_kl ≤ max(0.05, 2c)`, confident top-1 disagreement `≤ max(15 %, 2(1 − c))`) |
| chained (`free`), per set and phase (decode: every step's positions) | mean KL over all positions ≤ max(0.05, 2 × c's mean KL); top-1 disagreement on the confident positions (report `margin` > 1 nat, `ChainedBound::top1_positions`) ≤ max(15 %, 2 × (1 − c's `confident_top1`)), the 15 % floor alone where the report has no confident position (`chained_bound`; user decision of 2026-12-06) |
| chained (`free`) with real MXFP4 Routed Experts (`qwen4_layers_full`) | mean KL ≤ max(0.05, 2 × max(c, h)), h the same Coded Pack's host reference: the ceiling's free mode on the pack's decoded checkpoint with the device's dense, KV and Engram mix (`test/model/free_mxfp4_ref.py`; `free_kl_bound`; h with the pack identity and the c it was measured beside in `test/model/support/layer_drivers.cpp`, and another pack or c is a miss; 007-QWEN4-35B/QWEN-STACK/FREE-KL-GAP); top-1 as above, on c |

A NaN or infinite c is never replaced by the floor: a NaN c gives a NaN bound, which fails the device test, and `host_qwen4_testkit_golden` rejects any non-finite bound before a device test runs.

The selections (`model/selection.hpp`; a schedule may start at a state R: restore `state/{R}` and the `kv` rows [0, R), then compare the positions the set holds):

| Selection | Label | Runs |
|---|---|---|
| `qwen4-fast` | `device` | `s1` per-layer at layers 0, 1, 2, 3, 39: Chunk [0, 96) + Decode, and Rows32 [0, 64) + Score16 [64, 96) + Decode; `l1` per-layer at 3, 39 from state 2,048: Chunk [2048, 2560) + Decode; Drafter (`Selection::drafter_runs`): `mtp-s1` per-layer (prefill [0, 96), decode, `chain/2`, `chain/3`, `qwen4_drafter_stage`) |
| `qwen4-full` | `model` | `s1` per-layer at every layer (both schedules); `l1` per-layer at the QSA layers from 2,048 and at every layer from 2,496 (Chunk [2496, 2560) + Decode); `s1` and `l1` free, Chunk [0, n) + Decode; Drafter (`Selection::drafter_runs`): `mtp-l1` per-layer from state 2,048, `mtp-s1` free on `qwen4-35b-a3b-q8_0.gguf` (matching the bf16 ceiling without MXFP4 `FREE-KL-GAP`; user decision `DRAFTER` Round 1 Q1), and `mtp-l1` free on `qwen4-35b-a3b-mxfp4.gguf` (`qwen4_drafter_stage_full`) |

Measured Drafter free-run numbers on `beha` (`014-QW4-MTP/DRAFTER`, 2026-12-15, golden Drafts fed on `chain/2` and `chain/3` matching the ceiling report's `free` mode):

| Set / Backbone | Phase | Mean KL | Bound (`2c`) | Conf. top-1 disagree | Bound | Result |
|---|---|---:|---:|---:|---:|---|
| `mtp-s1` / `q8_0` | `prefill` | 0.166 | 0.299 | 1/40 (2.5 %) | 15 % | PASS |
| `mtp-s1` / `q8_0` | `decode` | 0.085 | 0.126 | 0/3 (0.0 %) | 15 % | PASS |
| `mtp-s1` / `q8_0` | `chain/2` | 0.266 | 0.383 | 4/35 (11.4 %) | 15 % | PASS |
| `mtp-s1` / `q8_0` | `chain/3` | 0.291 | 0.485 | 2/35 (5.7 %) | 15 % | PASS |
| `mtp-s1` / `mxfp4` *(info, `FREE-KL-GAP`)* | `prefill` | 0.435 | 0.299 | 4/40 (10.0 %) | 15 % | MXFP4 Backbone gap (`s1` `h = 0.457`) |
| `mtp-s1` / `mxfp4` *(info, `FREE-KL-GAP`)* | `decode` | 0.113 | 0.126 | 0/3 (0.0 %) | 15 % | PASS |
| `mtp-s1` / `mxfp4` *(info, `FREE-KL-GAP`)* | `chain/2` | 0.592 | 0.383 | 9/35 (25.7 %) | 15 % | MXFP4 Backbone gap |
| `mtp-s1` / `mxfp4` *(info, `FREE-KL-GAP`)* | `chain/3` | 0.614 | 0.485 | 6/35 (17.1 %) | 15 % | MXFP4 Backbone gap |
| `mtp-l1` / `mxfp4` | `prefill` | 0.499 | 0.718 | 3/27 (11.1 %) | 15 % | PASS |
| `mtp-l1` / `mxfp4` | `decode` | 0.305 | 0.449 | 0/3 (0.0 %) | 15 % | PASS |
| `mtp-l1` / `mxfp4` | `chain/2` | 0.578 | 0.937 | 7/32 (21.9 %) | 25 % | PASS |
| `mtp-l1` / `mxfp4` | `chain/3` | 0.596 | 1.021 | 5/30 (16.7 %) | 40 % | PASS |

#### Device points (Qwen's program)

The points Qwen's program emits through its `PointSink` (`ShapeEnv::point`), at QWEN-GOLDEN's names; the stage-test driver (`test/model/support/driver.hpp`) captures them through `dense::EagerMode` in the golden layout and compares them per shape bucket with the bounds above. GR's:

- `in`, `mid`, `out`: the program's `streams` and `mid` [R, 8,192] fp32 (stream s in columns s · 2,048); `in` at layer 0 is E0's rows, four times.
- `h.x` (h = `attn`, `ffn`): `x32` [R, 2,048] fp32, before its cast into the bf16 `x`, so an override reaches both.
- `h.post`, `h.gr.inject`: [R, 128] fp32 with stream s at column 32s, [T, 4] through a `PointMap{4, kColumnPitch}`; `h.gr.inject` before `/ 4`.
- `h.gr.norm` [R, 8,192] (bf16, or fp32 under `Precision::hc`); `h.gr.down` [R, 256] fp32 before `/ 4` and SiLU; `h.gr.up` [R, 8,192] fp32 before sigmoid.
- `routed.out`, `ffn.y` [R, 2,048] fp32 (the program's, around `ffn_combine`).

The top points, at layer `kTop` (−1):

- `embed`: the program's `e0` [R, 2,048] bf16 (ROW_MAJOR), every row in both shapes; emitted by the Runtime after its E0 write (`src/dense/layer_stack.cpp`), not by the program; the driver writes E0 itself and checks `in` at layer 0 instead.
- `final.x`: the final mix's `x32` [R, 2,048] fp32, every row in both shapes.
- `logits`: the head's fp32 TILE logits [rows, 248,320] (their vocabulary page view) at R 32 (the step's rows); at a chunk (R > 32) one row, the chunk's last valid row. An override feeds H's head-row read and the fill of `logits_rm` outside H.
- `argmax`: [1] u32, the head row's argmax.

The MTP Drafter points, at layer 40 (`kDrafterLayer` = 40; top points `final.x`, `logits`, `argmax` at `kTop`):

- `mtp.h` [R, 8,192] fp32 TILE (the Backbone or previous Drafter streams copied into `h_in_rm_` and tilized; overridden in per-layer tests); `mtp.enorm` [R, 2,048] (`enorm(e)`); `mtp.hnorm` [R, 8,192] (`hnorm(h)`, flat 8,192-wide RMS); `mtp.emb` [R, 2,048] (`fc_embedding(enorm(e))`);
- layer-40 core points: `in`, `attn.x`, `attn.post`, `attn.y`, `mid`, `ffn.x`, `ffn.post`, `router.logits`, `router.probs`, `shared.out`, `shared.gate`, `routed.out`, `ffn.y`, `out`, plus `indexer.own_picks` and `indexer.own_scores` (layer-10 QSA);
- top points: `final.x` (`hc_head_` output), `logits`, `argmax` (via `HeadStage::run_drafter`).

#### Measured

The run that wrote `refdata-qwen4/` (2026-12-06, commit `b4f94a8d` on main, RTX 5090; one attempt, exit 0, no resume):

```sh
systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \
    flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 \
    scripts/qwen4-teacher golden model --ceiling bf16+fp32:hc,qsa,indexer,router
scripts/qwen4-teacher golden verify            # 1025 files verified
```

| Part | Wall | Peak host | Peak GPU | Size (`du -sb`) |
|---|---|---|---|---|
| load | 108.3 s | 100.6 GiB | | |
| `s1` capture + ceiling report | 26.7 s + 51.2 s | 102.4 GiB | 12.5 GiB | 1,123,892,289 B |
| `l1` capture + ceiling report | 61.7 s + 122.4 s | 110.1 GiB (report run; capture 107.0) | 14.7 GiB | 2,083,055,312 B |
| `reports/ceiling/` | | | | 3,168,585 B |
| in all | 370.3 s (6 min 47 s with venv sync and imports) | 110.1 GiB | 14.7 GiB | 3,210,220,022 B |

Peak host is the tool's measure (RssAnon + RssShmem); max RSS was 138.5 GiB, the mapped checkpoint pages included.

The ceiling report's headline numbers. `per-layer`, worst rel L2 over layers and phases (layer, phase):

| Point | `s1` | `l1` |
|---|---|---|
| `out` | 4.67e-3 (L25, decode/04) | 4.25e-3 (L25, decode/05) |
| `attn.x` | 8.76e-3 (L1, decode/02) | 4.10e-3 (L1, decode/03) |
| `attn.y`, GDN layers | 1.02e-2 (L30, decode/01) | 1.04e-2 (L30, decode/00) |
| `attn.y`, QSA layers | 0 | 0 |
| `mid` | 4.67e-3 (L25, decode/04) | 4.25e-3 (L25, decode/05) |
| `ffn.x` | 6.35e-3 (L0, decode/03) | 6.38e-3 (L0, decode/05) |
| `routed.out` | 1.15e-2 (L1, decode/02) | 1.01e-2 (L37, decode/00) |
| `ffn.y` | 1.12e-2 (L1, decode/02) | 1.01e-2 (L37, decode/00) |
| `engram.out` | 8.41e-3 (L1, decode/02) | 1.01e-2 (L1, decode/03) |
| `final.x` | 4.10e-3 (top, decode/05) | 3.77e-3 (top, decode/00) |
| `router.picks` untied, prefill | 4.2 % (L30, 4/96); 48/3,840 in all | 9.4 % (L36, 6/64); 138/7,040 in all |
| `router.picks` untied, decode | 1/1 at 2 of 320 (step, layer): L0, L6 | 1/1 at 5 of 320 (step, layer): L11, L22, L25, L36 |
| `indexer.topk` untied | 0 / 312 | 0 / 5,200 |

At the QSA layers every point of the attention side (`attn.x`, `attn.y`, the `qsa.` and `indexer.` points) is bitwise the fp32 capture's: the ceiling keeps hc, QSA and the indexer at fp32.

`free` logits, with the chained bounds and the device's confident top-1 floor they give:

| Set | Phase | Positions | Mean KL | Top-1 | Confident | Confident top-1 | KL bound | Device confident top-1 floor |
|---|---|---|---|---|---|---|---|---|
| `s1` | prefill | 96 | 0.166 | 86.5 % | 46 | 95.7 % | 0.331 | 85 % |
| `s1` | decode | 8 | 0.153 | 75.0 % | 3 | 100 % | 0.306 | 85 % |
| `l1` | prefill | 64 | 0.597 | 43.8 % | 27 | 74.1 % | 1.19 | 48.1 % |
| `l1` | decode | 8 | 0.418 | 50.0 % | 2 | 50.0 % | 0.837 | 0 % |

- Per-layer bounds: every float point's c stays under its floor's quarter, so every `per-layer` bound is its floor (8.8e-2 for `out`, `mid`; 5e-2 for the rest). `routed.out` and `ffn.y` are reported only.
- Untied bounds: `router.picks` prefill at its worst layer 8.3 % (`s1` L30) and 18.8 % (`l1` L36), above the 1 % floor at the layers with an untied row; in decode a step holds one row, so a layer whose worst step has an untied row gets 200 %, i.e. no check. `indexer.topk`: 1 %.
- Chained: `l1`'s decode has 2 confident positions, one of them disagreeing, so its top-1 bound is 100 % (no check); its KL bound still applies.

The MTP capture run that added `mtp-s1`, `mtp-s1-ps`, and `mtp-l1` to `refdata-qwen4/` (2026-12-15, `MTP-GOLDENS`, commit `1ad2d04a`, RTX 5090 on `beha`; one attempt, exit 0, no resume):

```sh
systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \
    scripts/qwen4-teacher golden model --ceiling bf16+fp32:hc,qsa,indexer,router \
    --sets mtp-s1,mtp-s1-ps,mtp-l1 --source-commit 1ad2d04a3b346ea86ecdb6a579855810d41523f7
scripts/qwen4-teacher golden verify              # 1113 files verified
scripts/qwen4-teacher run python -m pytest tools/qwen4-teacher/tests/test_golden.py -k mtp_h_equals_base -v  # PASS
```

| Part | Wall | Peak host | Peak GPU | Size (`du -sb`) |
|---|---|---|---|---|
| load | 97.3 s | 102.3 GiB | | |
| `mtp-s1` capture + ceiling report | 47.7 s + 88.5 s | 105.8 GiB (report run; capture 103.4) | 13.5 GiB | 460,110,394 B |
| `mtp-s1-ps` capture + ceiling report | 44.5 s + 87.3 s | 105.6 GiB (report run; capture 103.7) | 13.5 GiB | 460,110,587 B |
| `mtp-l1` capture + ceiling report | 42.6 s + 85.8 s | 106.2 GiB (report run; capture 103.9) | 15.0 GiB | 449,572,112 B |
| `reports/ceiling/` (all 5 sets) | | | | 3,600,989 B |
| MTP run in all | 493.7 s (8 min 36 s end to end) | 106.2 GiB | 15.0 GiB | 1,369,793,093 B (3 MTP sets) |

MTP ceiling reports' headline numbers. `per-layer` at L40 / top, worst rel L2 over phases (phase):

| Point | `mtp-s1` | `mtp-s1-ps` | `mtp-l1` |
|---|---|---|---|
| `out` | 4.62e-3 (decode/00) | 4.10e-3 (decode/01) | 4.19e-3 (decode/00) |
| `mtp.hnorm`, `mtp.enorm`, `mtp.emb`, `in`, `attn.x`, `attn.y`, `mid`, `ffn.x` | 0 | 0 | 0 |
| `routed.out` | 5.70e-3 (decode/05) | 5.46e-3 (chain/3) | 5.66e-3 (decode/01) |
| `ffn.y` | 6.64e-3 (decode/00) | 6.39e-3 (decode/01) | 6.35e-3 (decode/04) |
| `final.x` | 5.64e-3 (decode/00) | 4.58e-3 (prefill) | 5.98e-3 (decode/04) |
| `router.picks` untied (prefill / decode / `chain/2` / `chain/3`) | 0/96 / 1/8 / 2/104 / 1/104 | 1/96 / 0/8 / 3/104 / 6/104 | 8/512 / 0/8 / 1/72 / 0/72 |
| `indexer.topk` untied | 0 / 312 | 0 / 312 | 0 / 664 |

MTP `free` logits (prefill, decode, `chain/2`, `chain/3`):

| Set | Phase | Positions | Mean KL | Top-1 | Confident | Confident top-1 | KL bound | Device confident top-1 floor |
|---|---|---|---|---|---|---|---|---|
| `mtp-s1` | prefill | 96 | 0.149 | 85.4 % | 40 | 95.0 % | 0.299 | 85 % |
| `mtp-s1` | decode | 8 | 0.0632 | 87.5 % | 3 | 100 % | 0.126 | 85 % |
| `mtp-s1` | `chain/2` | 104 | 0.191 | 76.9 % | 35 | 94.3 % | 0.383 | 85 % |
| `mtp-s1` | `chain/3` | 104 | 0.243 | 71.2 % | 35 | 97.1 % | 0.485 | 85 % |
| `mtp-s1-ps` | prefill | 96 | 0.182 | 83.3 % | 46 | 89.1 % | 0.364 | 78.3 % |
| `mtp-s1-ps` | decode | 8 | 0.154 | 87.5 % | 2 | 50.0 % | 0.308 | 0 % |
| `mtp-s1-ps` | `chain/2` | 104 | 0.292 | 68.3 % | 32 | 93.8 % | 0.584 | 85 % |
| `mtp-s1-ps` | `chain/3` | 104 | 0.465 | 58.7 % | 32 | 78.1 % | 0.930 | 56.2 % |
| `mtp-l1` | prefill | 64 | 0.359 | 64.1 % | 27 | 96.3 % | 0.718 | 85 % |
| `mtp-l1` | decode | 8 | 0.224 | 62.5 % | 3 | 100 % | 0.449 | 85 % |
| `mtp-l1` | `chain/2` | 72 | 0.468 | 59.7 % | 32 | 87.5 % | 0.937 | 75.0 % |
| `mtp-l1` | `chain/3` | 72 | 0.510 | 66.7 % | 30 | 80.0 % | 1.02 | 60.0 % |

#### MTP cross-check (`golden xcheck`)

`scripts/qwen4-teacher golden xcheck` (`ttiom_qwen4_teacher.golden.xcheck`) checks the Teacher's flat-`hnorm` MTP Drafts in `mtp-s1` and `mtp-l1` against llama.cpp's independent `draft-mtp` implementation, via the standalone C++17 harness `tools/llamacpp-mtp-drafts/` (built out-of-tree on `beha` only; excluded from ttiom's CMake, Quickcheck and CI). Reports are written read-only (`0444`, listed in `SHA256SUMS`) to `reports/mtp-xcheck/<set>.json` via `ttiom.refdata.write_file` (write-once; `--force` replaces an existing report; non-`flat` sets such as `mtp-s1-ps` are refused; `--source-commit` follows the same git-less Mirror rule as `golden model`).

- **Position convention against llama.cpp:**
  - Teacher: MTP row `p` pairs `(Backbone layer-39 out at p, token p + 1)` at RoPE position `p` (`p = 0` starts with `(h_0, x_1)`), with no row at position 0 paired with zeros. Chain steps `i = 2, 3` at anchor `A` run at RoPE `A + i - 1`.
  - llama.cpp (`common_speculative_impl_draft_mtp`): during catch-up, position `0` in `ctx_dft` pairs `(pending_h = 0, x_0)` (a junk row), and position `p >= 1` pairs `(h_{p-1}, x_p)` at RoPE position `p`. Drafting at anchor `A` (after evaluating `[0, A + 1)` on `ctx_tgt`, so `pending_h = h_A`) runs step 0 on `(h_A, x_{A+1})` at `pos0 = A + 1`, and steps 1–2 at `A + 2`, `A + 3` using the MTP's own output residual.
  - Because RoPE is relative within the single MTP attention layer, the constant `+1` position offset is RoPE-neutral, so Drafts 1–3 compare directly. The only structural difference is llama.cpp's extra zero-paired junk row at position `0`, which both adds one low-weight key and shifts QSA's 4-token k-pool group boundaries by 1 token relative to the Teacher (negligible on short prompts, a small source of indexer/attention drift on long contexts).
- **llama.cpp build on `beha`:** reused `beha:/v/data1/tmp/llama-cpp-e2e/build` (`GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=120`; source `/v/data1/tmp/llama-cpp-e2e/src` verified byte-identical on `src/models/qwen4exp.cpp` and `common/speculative.cpp` to `src.ref/llama.cpp` commit `1c67757a4997c0942977c612328d8d9118549994`, which includes the flat `hnorm` fix `0a069810e`).
- **Harness build on `beha` (`--lock ram`):**
  ```sh
  cmake -S tools/llamacpp-mtp-drafts -B "$TTIOM_TMP_DIR/llamacpp-mtp-drafts-build" \
      -DLLAMA_SRC_DIR=/v/data1/tmp/llama-cpp-e2e/src \
      -DLLAMA_BUILD_DIR=/v/data1/tmp/llama-cpp-e2e/build \
      -DLLAMA_COMMIT_OVERRIDE=1c67757a4997c0942977c612328d8d9118549994
  cmake --build "$TTIOM_TMP_DIR/llamacpp-mtp-drafts-build" -j
  ```
  CLI: `llamacpp-mtp-drafts --model GGUF --ids FILE --anchors FILE [--n-max 3] [llama.cpp options...]` → JSON on stdout (`{"llama_commit", "gguf", "anchors": [{"anchor", "drafts"}]}`; llama.cpp logs routed to stderr). Advances `ctx_tgt` + `common_speculative_process` sequentially in ascending anchor order (chunked to `n_batch`), drafts at `(pos0 = A + 1, id_last = ids[A + 1])`, and removes only the draft KV entries (`llama_memory_seq_rm(mem_dft, 0, A + 1, -1)`).
- **Cross-checked Unsloth GGUF (named for `DRAFTER`'s host/device tests):** `/nfs/s01/qwen4-35b-a3b/unsloth/Qwen4-35B-A3B-GGUF/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf` (3-shard BF16 GGUF; shard 2 holds all 30 `blk.40.*` tensors, verified bit-identical to the HF checkpoint's `mtp.*` weights; note `MTP/mtp-Qwen4-35B-A3B-BF16.gguf` in that repo is Unsloth's Dec 7 separately updated MTP and differs from the HF checkpoint):
  - `Qwen4-35B-A3B-BF16-00001-of-00003.gguf`: `395c2816afa6350a6ad980d892c562912962d59c3057bde68c186536ead23bf1`
  - `Qwen4-35B-A3B-BF16-00002-of-00003.gguf`: `9a246475f213489e57de82cea4838838f71d82c18dd084ac237107172d21d61f`
  - `Qwen4-35B-A3B-BF16-00003-of-00003.gguf`: `44bd68cdb9d018921156a0f8616163ca89876c37f61152f8ecb88f6496d11dc9`
- **Offload options:** `--cpu-moe -ngl 99` (routed experts on host RAM, dense layers + KV on the 32 GB RTX 5090; forwarded via `--llama-arg=--cpu-moe --llama-arg=-ngl --llama-arg 99`).
- **Bounds:** per step, evaluated on confident anchors (Teacher float64 margin > 1 nat at that step), with steps 2–3 gated on all earlier Drafts agreeing; every disagreement is listed with its Teacher margin; zero confident anchors never pass; a miss writes the report and exits 1. Bounds: Draft 1 ≥ 95 % on both sets; Drafts 2–3 ≥ 90 % on `mtp-s1` and ≥ 80 % on `mtp-l1` (user decision Q1 Option A of 2026-12-15: grounded in `mtp-l1`'s 87.5 % / 80.0 % Teacher long-context free ceiling and small gated sample sizes of 24 / 14 confident anchors, since drafter mismatches only affect decode speed, not verification or output accuracy).
- **Measured** (2026-12-15, `MTP-XCHECK`, commit `4904d63b`, `beha` RTX 5090, warm page cache, exit 0):
  ```sh
  systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \
      scripts/qwen4-teacher golden xcheck \
      --llama-bin "$TTIOM_TMP_DIR/llamacpp-mtp-drafts-build/llamacpp-mtp-drafts" \
      --gguf /nfs/s01/qwen4-35b-a3b/unsloth/Qwen4-35B-A3B-GGUF/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
      --sets mtp-s1,mtp-l1 --source-commit 4904d63bf2a67e26a3a9c54beb846a8440290876 \
      --llama-arg=--cpu-moe --llama-arg=-ngl --llama-arg 99
  scripts/qwen4-teacher golden verify              # 1115 files verified
  ```

| Set | Wall | Draft 1 (all / confident) | Draft 2 (all / confident) | Draft 3 (all / confident) | Confident disagreements (anchor, Teacher margin) |
|---|---|---|---|---|---|
| `mtp-s1` | 9.8 s | 91/104 (87.5 %) / **43/43 (100.0 %)** | 65/91 (71.4 %) / **27/29 (93.1 %)** | 44/65 (67.7 %) / **25/25 (100.0 %)** | d2: A=39 (1.76), A=103 (1.07) |
| `mtp-l1` | 23.8 s | 52/72 (72.2 %) / **29/30 (96.7 %)** | 35/52 (67.3 %) / **20/24 (83.3 %)** | 24/35 (68.6 %) / **12/14 (85.7 %)** | d1: A=2497 (1.66); d2: A=2506 (1.06), A=2525 (1.83), A=2530 (1.56), A=2561 (1.36); d3: A=2507 (1.31), A=2544 (1.13) |

  A diagnostic `mtp-l1` run with F32 KV cache and flash-attention disabled (`-ctk f32 -ctv f32 -ctkd f32 -ctvd f32 -fa off`) gave 29/30 (96.7 %) / 19/20 (95.0 %) / 12/15 (80.0 %), confirming the `mtp-l1` step 2–3 gap is long-context BF16/GDN/indexer drift + pos-0 k-pool shift rather than KV quantization.
- **Tests:** `tools/qwen4-teacher/tests/test_xcheck.py` (default CPU tests on synthetic Drafts and a mock harness: agreement per step, strict `> 1.0` confident filter, step 2–3 earlier-Drafts gating, per-set bounds and exit code 0 vs 1, write-once / `--force`, non-`flat` rejection, `--source-commit` validation).

## Calibration Sets

The documents the Usage Profile and the quantizers calibrate on (`ttiom.ref.calibration`, `$TTIOM_DATA_DIR/calibration-qwen4/`): `ids.u32`, `documents.jsonl`, and `calibration.json` (`calibration.load` reads either), with its pinned downloads in `sources/` from `python/src/ttiom/ref/calibration_sources_qwen4.json` (`"model": "qwen4"`). It contains 2.11–2.21M tokens (code, chat, agent, multilingual, math, long, and `coding-session` from Open-SWE-Traces claudecode shard 0, 360,000 tokens, documents ≤ 32,768), rendered with Qwen4's shipped encoder (chat at effort off, thinking at xhigh), raw text with no BOS and no control ids.

```sh
uv run --project python ttiom-ref profile fetch
uv run --project python ttiom-ref profile check
```

- `fetch` (CPU only) samples deterministically: a rerun gives byte-identical `ids.u32` and `documents.jsonl`, and `calibration.json` equal but for `commit` and `dirty` (the opt-in tests of `python/tests/ref/test_calibration_qwen.py` rerun it). Budgets: ≤ 60 min, ≤ 16 GB, writes ≤ 20 MB besides the download; measured 2026-12-06 with a warm cache: 27 s and 6.3 GB peak RSS.
- **Overlap with the Teacher, by token 13-grams:** the reference grams are the five Teacher texts' (tokenized as `qwen4.ids.json`) and the long sample's (`long.ids.json`, checked against `qwen4-long.json`). Every coding session shares the chat template and the SWE-rebench task boilerplate with the long sample, so grams of a template stoplist are exempt: the 13-grams in ≥ 3 of 400 reference sessions (the first 200 kept rows of the long sample's opencode file outside its repository, and of the claudecode file, in seed order, rendered at xhigh and cut to 32,768). The 200 claudecode rows are never documents (`drops.reference`). Any other shared 13-gram drops a document; the tokens the exempt grams cover stay ≤ 5 % of the set (`overlap.exempt`), and `check` rebuilds the stoplist from the pin-checked files in `sources/` (a missing or changed file is a problem; `check` never downloads) and compares its sha256.

## Routing traces

`ttiom-ref profile trace --calibration $TTIOM_DATA_DIR/calibration-qwen4` (`--source teacher`, the only source) traces the fp32 Teacher's router over Qwen's Calibration Set into `$TTIOM_DATA_DIR/traces/calibration-qwen4/` (`manifest.json` last; a rerun skips finished batches, and one with a manifest has nothing to do), for `data/usage-profile-qwen4/usage-profile.shipped`. `ttiom-ref profile all` runs `fetch`, `check`, `trace`, and `build`.

- Each batch is one `scripts/qwen4-teacher trace --batch FILE --out NNNN.trace [--layers N] [--chunk 2048]` under the `ram` lock, then the `gpu` lock, then `timeout` (2,700 s). Every document is prefilled in calls of at most `--chunk` tokens. Forward hooks on each layer's router record the picks as a softmax in fp32, a stable descending sort (ties go to the lower expert id), the first 8, and weights renormalized to sum 1. The sidecar (`NNNN.json`) counts `ties_order_rows` (rows whose order differs from HF's `router_indices`) and `ties_set_rows` (rows whose set differs; only these change the profile). Trace header: writer `ttiom.ref teacher`, model `Qwen4-35B-A3B`, 256 experts, k 8 (`docs/formats.md` § Routing trace).
- The sidecar: `batch`, `layers`, `documents`, `tokens`, `wall_s`, `load_s`, `forward_s`, `tokens_per_s`, `forward_tokens_per_s`, `chunk`, `peak_gpu_bytes`, `peak_host_bytes`, the two tie counts, `trace_sha256`, `provenance`.
- Cost (QWEN-RUNS/USAGE-PROFILE runs-log.md, smoke run of 60,000 tokens): the Teacher's load is ~110–135 s per batch. The forward is ~3.0 s per call whatever its length, because every call streams each layer's bf16 experts to the GPU. Peak host is 109 GB, peak GPU 16.6 GB.
- The full run (2026-12-11, QWEN-RUNS/USAGE-PROFILE runs-log.md § step 6; budget ~3 h of lock time, the user's decision over the Spec's 2 h): 12 batches, 2,145,274 tokens in 2,787 calls, **9,064 s ≈ 2.52 h of lock time** (9,847 s elapsed), 4.14 GB written, tie rows 1,296 in order and 0 as sets; a rerun of batch 0011 is byte-identical. The batch rule (`python/src/ttiom/ref/profile/models.py`: 900 s from 135 s fixed and 250 tok/s) is per token, but the cost is per call: batches of many short documents took up to 1,327 s and those of long ones down to 323 s (0.4–1.5 × 900 s), all within the 2,700 s timeout. A per-call rule would fit better if the run is repeated.
- `ttiom-ref profile build` builds the 40 × 256, k 8 profile from the full run (default out `data/usage-profile-qwen4/usage-profile.shipped`, only from the full-run traces with `manifest.json`).

## Golden first

Running HF transformers on CPU/GPU per test is slow and requires the checkpoint, and `refdata-qwen4/` is write-once:

- Device and host tests compare against the committed `test/data/qwen4/golden-tiny/` fixture (fast default checks) and `$TTIOM_DATA_DIR/refdata-qwen4/` via `ttiom_qwen4_testkit` (`test/support/model/`, namespace `ttiom::test::qwen4`) and `ttiom::test::RefDump` (`test/support/ref_dump.hpp`), using § Device bounds (Qwen).
- Quality evaluation compares against the pre-captured Teacher rows (`$TTIOM_DATA_DIR/teacher-qwen4/{set,long}/` and `ceiling/{set,long}/`) rather than running HF transformers live.
