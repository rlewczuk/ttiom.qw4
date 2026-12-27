# ttiom

ttiom is an inference engine for Qwen4-35B-A3B on a PC with one 32 GB Tenstorrent Blackhole card (p150a) and a Zen 5 CPU. It loads either a Tenstorrent-native **Card File** (`*.card.gguf`, primary `C3-GPTQ-v1` profile) or a standard portable **`qwen4exp` GGUF** file (single file or `split.*` shard set, including upstream Unsloth / `llama.cpp` GGUFs) and serves one user at a time, or up to 32 concurrent requests.

When Routed Experts exceed device memory (e.g. in mixed-quant / `bfp8_b` GGUFs or at 1M context), an Expert Cache in device memory holds the Hot Experts, the CPU computes the rest from copies in RAM, and those that do not fit in RAM are read from the SSD on demand. With `C3-GPTQ-v1` or portable MXFP4 and `bfp8_b` KV up to 512K context, all 10,240 Routed Experts stay resident in the Expert Cache on the card (`40/40` Fast-path Layers, `1` unified decode trace per step).

- `build/ttiom` is the engine process: requests as JSON lines on stdin, tokens on stdout (`docs/ENGINE-JSONL.md`).
- `build/ttiom-server` runs the engine and serves it through the OpenAI Chat Completions, Responses and Models APIs (`docs/SERVER.md`).

Status: active development. Terms are in `GLOSSARY.md`.

## Requirements

- Linux (developed on Ubuntu 24.04) with one Tenstorrent Blackhole card and its driver and firmware.
- A CPU with AVX-512 (F, BW, DQ, VL, VNNI, BF16), e.g. Zen 5.
- RAM: 64 GB or more (peak RSS is 18–23 GiB for `C3-GPTQ-v1` and MXFP4 up to 512K; 64 GB+ recommended for mixed-quant / `Q8_0` GGUFs or large Host Cache / Prompt Cache workloads; § Sizing).
- Disk: ≈ 41–42 GiB on an NVMe SSD per model file (`C3-GPTQ-v1` Card File `41.06 GiB` or portable MXFP4 GGUF `41.48 GiB`), plus ≈ 106 GB for the HF BF16 checkpoint download during conversion.
- CMake ≥ 3.22, Ninja, a C++20 compiler, and the development packages of nlohmann-json (≥ 3.11), OpenSSL (≥ 3.0), zlib and doctest (Ubuntu: `sudo apt install nlohmann-json3-dev libssl-dev zlib1g-dev doctest-dev`).
- [uv](https://docs.astral.sh/uv/), for the conversion and evaluation tools.
- The tt-metal packages (below).

## Installing tt-metal

ttiom needs fixes that are not in upstream tt-metal yet. Build tt-metal from the branch [`ttiom/main`](https://github.com/rlewczuk/tt-metal/tree/ttiom/main) of the fork. **This is temporary**, until the changes land in [upstream tt-metal](https://github.com/tenstorrent/tt-metal).

1. Install the driver and firmware as tt-metal's `INSTALLING.md` says.
2. Fetch, and build the packages:

   ```sh
   git clone --recurse-submodules -b ttiom/main https://github.com/rlewczuk/tt-metal.git
   cd tt-metal
   sudo ./install_dependencies.sh
   ./build_metal.sh --build-type RelWithDebInfo --build-packages
   ```

3. Install them (the build directory is `build_RelWithDebInfo`, with `build` a link to it):

   ```sh
   sudo apt install ./build/*.deb
   ```

ttiom builds against the installed packages, never against a source tree; CMake finds them without a prefix path. To update, pull `ttiom/main` with its submodules, rebuild and reinstall the packages, then rebuild ttiom.

## Quick start

1. Install tt-metal (above) and build ttiom:

   ```sh
   cmake --preset default
   cmake --build --preset default --target ttiom ttiom-server
   ```

2. Prepare a Qwen4-35B-A3B model file (§ Preparing the model files).
3. Raise the locked-memory limit to the size of your RAM (`docs/SETUP.md` § Locked-memory limit). The engine locks its Host Cache in RAM, and a distribution's default limit of a few MiB makes it fail at startup.
4. Calibrate the SSD, once, on an idle machine (≈ 80 s per drive):

   ```sh
   export TTIOM_MODEL=<path-to-model.card.gguf-or-model.gguf>
   build/ttiom --calibrate-reader
   ```

5. Start the server and send a request:

   ```sh
   build/ttiom-server                      # 127.0.0.1:8080
   curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello"}]}'
   ```

   `curl http://127.0.0.1:8080/v1/models` lists `qwen4-35b-a3b`. `docs/SERVER.md` § Clients has the opencode, omp and openai SDK configs.

A `C3-GPTQ-v1` Card File reaches `ready` in ≈ 4.5 s and finishes loading all 10,240 Hot Experts in ≈ 7.7 s combined (`≈ 15.5 s` for a portable MXFP4 GGUF; longer when tt-metal compiles its kernels for the first time).

Only one engine process may use the card. If other programs or people share it, run the engine through `scripts/device-run --device --ram -- build/ttiom …`, which takes a lock and resets the device after a failure (`docs/DEVEL.md` § Shared machine); `docs/SERVER.md` § On this machine shows the server's config for that. To let the server reset the card itself, set `engine.reset_command` (`docs/SERVER.md` § Production). To try the server without a card or model, add `--set 'engine.command=["build/ttiom","--fake-backend"]'`.

## Preparing the model files

The engine loads the file given by `--model FILE` (or `$TTIOM_MODEL`): either a Tenstorrent-native **Card File** (`*.card.gguf`, fastest load and decode) or a standard portable **`qwen4exp` GGUF** (single file or any shard of a `split.*` shard set, including unmodified Unsloth / `llama.cpp` GGUFs). Format specifications are in `docs/formats.md`.

### Primary: `C3-GPTQ-v1` Card File

`C3-GPTQ-v1` pre-tiles all dense weights (`bfp8_b` bulk dense & `lm_head`, `BF16` `shared_expert`) and all 10,240 routed experts (`bfp4_b` GPTQ) in Blackhole DRAM bank order (`layout_version = 2`), with the MTP Drafter embedded.

1. **Download** the BF16 checkpoint [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (33 shards, ≈ 106 GB, with its tokenizer files):

   ```sh
   hf download Qwen/Qwen4-35B-A3B --local-dir <qwen-checkpoint-dir>
   ```

2. **Build the Card File** from HF BF16 (with GPTQ Hessians) or from any loadable portable GGUF:

   ```sh
   uv run --project python ttiom-convert card \
     --from <qwen-checkpoint-dir> --profile c3-gptq \
     --hessians <hessian-dir> --out <path>/qwen4-35b-a3b-c3-gptq-v1.card.gguf
   ```

   You can also build a Card File from an upstream GGUF (such as Unsloth `UD-Q4_K_XL`) with `--experts bfp4-gptq --hessians <hessian-dir>` so all 10,240 experts fit on the card at 512K.

### Portable `qwen4exp` GGUF

To build a portable `llama.cpp`-compatible `qwen4exp` GGUF from HF BF16 (`--quant mxfp4`, `q8_0`, or `bf16`):

```sh
uv run --project python ttiom-convert build \
  --checkpoint-dir <qwen-checkpoint-dir> --quant mxfp4 \
  --hessians <hessian-dir> --output <path>/qwen4-35b-a3b-mxfp4.gguf
```

Verify any Card File or portable GGUF with `uv run --project python ttiom-convert verify <file>`.

## Configuration

Both programs take `--config FILE` (one JSON object, prefixes as nested objects) and `--set KEY=VALUE` (repeatable, wins over the file); `--print-config` shows every key with its value and where it came from. Every key: `docs/engine.md` § Configuration keys (engine), `docs/SERVER.md` § Configuration (server).

```json
{"context_length": 131072, "memory": {"cap_mib": "auto"}, "log": {"level": "info"}}
```

```sh
build/ttiom --model <model.card.gguf> --config engine.json --spec 3 < requests.jsonl
build/ttiom-server --config server.json --set 'engine.set=["sessions=2","spec=0"]'
```

The engine's flags: `--model FILE`, `--drafter FILE`, `--config FILE`, `--spec K`, `--set KEY=VALUE`, `--print-config`, `--calibrate-reader`, `--fake-backend`, `--version`, `--help`. The server's engine takes its keys from `engine.set` and `engine.config`.

The engine keys to know:

| Key | Default | Meaning |
|---|---|---|
| `model` | `$TTIOM_MODEL` | path to a Card File (`*.card.gguf`), portable `qwen4exp` GGUF, or shard of a `split.*` set |
| `drafter` | `""` | optional separate MTP Drafter GGUF; empty uses `--model`'s embedded `blk.40.*` layer if present |
| `spec` | `3` | speculative decoding Draft Length `k` (`0` disables speculation; `3` is optimal) |
| `qwen4.kv_format` | `bfp8_b` | QSA K/V and pooled index-key dtype: `bfp8_b` or `bf16` |
| `qwen4.fp32` | `hc,qsa,indexer,router` | stage parts running with fp32 activations (subset of `hc,qsa,indexer,router`) |
| `qwen4.dense_auto_bfp8` | `true` | auto-packs eligible pre-quantized GGUF dense weights (`Q6_K`/`Q5_K`/`Q4_K`/`MXFP4`) to `bfp8_b` |
| `moe.fast_path` | `true` | device-side routing and 1 unified decode trace `U` on fully resident layers |
| `memory.cap_mib` | `"auto"` | all host RAM the engine uses; auto = min(locked-memory limit, available RAM − 8 GiB) |
| `memory.lock_host_variants` | `true` | lock the Host Cache in RAM; `false` allows a cap above the locked-memory limit |
| `cache.budget_mib` | `"auto"` | device memory of the Expert Cache; auto = what the weights and KV leave; 0 = all experts on CPU |
| `context_length` | `131072` | tokens per Session (maximum `1048576`) |
| `sessions` | `1` | concurrent requests, up to 32 (capped at ⌊32 / (`spec` + 1)⌋ when `spec > 0`) |
| `prefill.sweep_tokens` | `"auto"` | prompt tokens processed per SSD pass (hardware table default) |
| `prompt_cache.host.mib` | `"auto"` | RAM of the Prompt Cache; 0 turns the cache off |
| `prompt_cache.ssd.dirs` | `[]` | SSD directories of the Prompt Cache, with limits (`docs/PROMPT-CACHE.md`) |
| `reader.replica_dirs` | `[]` | copies of the model GGUF/shards on other drives, read in parallel |
| `reproducible` | `false` | greedy and repeatable: the same request gives the same tokens |

The hardware table defaults depend on CPU cores, memory cap, and auto-detected device expert form (`docs/engine.md` § Hardware defaults).

### Path options

Machine paths are environment variables, which the tools and scripts read:

| Variable | Holds |
|---|---|
| `TTIOM_MODEL` | default `--model` path (Card File or portable `qwen4exp` GGUF) |
| `TTIOM_QWEN4_CHECKPOINT_DIR` | the original Qwen4-35B-A3B BF16 checkpoint (conversion & tokenizer/test fixtures) |
| `TTIOM_LOCK_DIR` | the lock files of `scripts/device-run` |
| `TTIOM_DEVICE_RESET` | the device reset command of `scripts/device-run` |

tt-metal's variable `TT_METAL_RUNTIME_ROOT` overrides the runtime root, which is otherwise found from the packages. The development variables, and the CMake options of the same names, are in `docs/DEVEL.md` § Path options.

## Sizing

**RAM.** The engine takes one cap (`memory.cap_mib`), sets aside fixed host buffers (Engram's page cache, prompt buffers, the Prompt Cache host Tier) and gives the rest to the Host Cache for Cold Experts when experts do not fit in device memory.

- **All-resident up to 512K (`C3-GPTQ-v1` and portable MXFP4):** With `qwen4.kv_format=bfp8_b`, all 10,240 Routed Experts fit in the 32 GB Blackhole card's Expert Cache up to 512K context (`100%` Hot picks, `40/40` Fast-path Layers, `0` evictions), leaving `2,739 MiB` contiguous free DRAM on `C3-GPTQ-v1` and `2,936 MiB` on portable MXFP4 at 512K. Measured peak RSS on `ttb1` (60.4 GiB RAM): **17.6–18.7 GiB** at 8K–256K and **20.5–22.7 GiB** at filled 500K. Each Session's KV + Recurrent State grows with `context_length` (`bfp8_b`: `1.55 GB` at 128K, `3.02 GB` at 256K, `5.96 GB` at 512K, `11.84 GB` at 1M).
- **Mixed-quant / `bfp8_b` GGUFs (e.g. `UD-Q4_K_XL`, `Q8_0`):** Non-MXFP4 routed experts promote into `bfp8_b` device slots (`3,342,336 B`/expert), keeping ~6,857–7,358 experts Hot on card at 128K–256K and the rest in Host Cache RAM (peak RSS `21.6–24.4 GiB` on `UD-Q4_K_XL`, `~33.5 GiB` on `Q8_0`).
- **Locked-memory limit:** the cap cannot exceed `RLIMIT_MEMLOCK` under `"auto"`. Set it to your RAM size (`docs/SETUP.md`), or set `memory.cap_mib` and `memory.lock_host_variants=false`. Leave RAM for the rest of the system: `"auto"` keeps 8 GiB free.
- **SSD & Replicas:** use a fast NVMe for the model file; when Cold Experts are Offline, copying the GGUF file/shards to other drives and naming them in `reader.replica_dirs` spreads reads. Calibrate again after changing drives.
- **Prompt Cache:** the host Tier is RAM: 1 GiB holds multiple long-prefix Cache Entries. Give it an SSD directory too, on a drive that holds no model file (`docs/PROMPT-CACHE.md`).
- **Concurrency:** with several Sessions, `prefill.shared_chunk_tokens=512` keeps a running request's wait for another's prompt short.

`docs/EXPERT-PLACEMENT.md` explains how the experts move between the card, RAM and SSD.

## Benchmarks

On a Ryzen 9 9950X with one Blackhole p150a (`ttb1`, 16 cores, `qwen4.kv_format=bfp8_b`, `--cold --runs 3`, 256 decode steps):

| Tier / Model | 8K plain decode (`--spec 0`) | 256K filled (`--spec 0`) | 500K filled (`--spec 0`) | 8K `--spec 3` | 8K prefill |
|:--|--:|--:|--:|--:|--:|
| **Tier 2: `C3-GPTQ-v1` Card File** (primary) | **75.00 tok/s** | **71.98 tok/s** | **69.16 tok/s** | **95.33 tok/s** | 1,854.9 tok/s |
| **Tier 1: Portable MXFP4 GGUF** (Numeric off) | **51.95 tok/s** | **50.47 tok/s** | **49.00 tok/s** | **66.11 tok/s** | 2,054.3 tok/s |
| **Unsloth `UD-Q4_K_XL`** (partial residency) | **31.84 tok/s** | **31.01 tok/s** | — | — | 926.8 tok/s |

Full Tier 1 & Tier 2 tables, model SHA-256 hashes, paired `abba` gains, multi-session `batch-speed` (`88.52` / `123.73 tok/s` at 2 / 4 Sessions), Full 500K Long Gate results, and 512K soak measurements are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## Documentation

- Running: `docs/SERVER.md`, `docs/engine.md`, `docs/PROMPT-CACHE.md`, `docs/EXPERT-PLACEMENT.md`, `docs/SETUP.md`, `docs/BENCHMARKS.md`
- Developing: `docs/DEVEL.md`, `docs/TESTING_MANUAL.md`, `docs/architecture.md`, `docs/formats.md`, `docs/DEBUGGING.md`, `docs/PERF.md`

## License

Apache License 2.0: `LICENSE` and `NOTICE`. Copied and linked third-party code, with its licenses: `THIRD_PARTY_NOTICES.md`.
