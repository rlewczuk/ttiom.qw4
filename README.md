# ttiom

ttiom is an inference engine for Qwen4-35B-A3B on a PC with one 32 GB Tenstorrent Blackhole card (p150a) and a Zen 5 CPU. It loads its Model Directory and serves one user at a time, or up to 32 concurrent requests.

When Routed Experts exceed device memory (e.g. in `bfp8_b` or at long context lengths), an Expert Cache in device memory holds the Hot Experts, the CPU computes the rest from copies in RAM, and those that don't fit in RAM are read from the SSD on demand. With MXFP4 and BFP8_b KV up to 512k context, all 10,240 Routed Experts fit in the Expert Cache on the card.

- `build/ttiom` is the engine process: requests as JSON lines on stdin, tokens on stdout (`docs/ENGINE-JSONL.md`).
- `build/ttiom-server` runs the engine and serves it through the OpenAI Chat Completions, Responses and Models APIs (`docs/SERVER.md`).

Status: early development. Terms are in `GLOSSARY.md`.

## Requirements

- Linux (developed on Ubuntu 24.04) with one Tenstorrent Blackhole card and its driver and firmware.
- A CPU with AVX-512 (F, BW, DQ, VL, VNNI, BF16), e.g. Zen 5.
- RAM: 64 GB or more (128 GB+ recommended for `host.form=bfp8_b` or large Host Cache / Prompt Cache workloads; § Sizing).
- Disk: ≈ 78 GB on an NVMe SSD for the Model Directory (both Coded Packs), plus ≈ 106 GB for the checkpoint download during conversion.
- CMake ≥ 3.22, Ninja, a C++20 compiler, and the development packages of nlohmann-json (≥ 3.11), OpenSSL (≥ 3.0), zlib and doctest (Ubuntu: `sudo apt install nlohmann-json3-dev libssl-dev zlib1g-dev doctest-dev`).
- [uv](https://docs.astral.sh/uv/), for the conversion tool.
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

2. Prepare the Qwen4-35B-A3B model files (§ Preparing the model files).
3. Raise the locked-memory limit to the size of your RAM (`docs/SETUP.md` § Locked-memory limit). The engine locks its expert copies in RAM, and a distribution's default limit of a few MiB makes it fail at startup.
4. Calibrate the SSD, once, on an idle machine (≈ 80 s per drive):

   ```sh
   export TTIOM_QWEN4_MODEL_DIR=<qwen-model-dir>
   export TTIOM_MODEL_DIR=$TTIOM_QWEN4_MODEL_DIR
   build/ttiom --calibrate-reader
   ```

5. Start the server and send a request:

   ```sh
   build/ttiom-server                      # 127.0.0.1:8080
   curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello"}]}'
   ```

   `curl http://127.0.0.1:8080/v1/models` lists `qwen4-35b-a3b`. `docs/SERVER.md` § Clients has the opencode, omp and openai SDK configs.

The engine is ready in ≈ 17 s (longer when tt-metal compiles its kernels for the first time) and then loads the expert copies in the background, so it is slower at first.

Only one engine process may use the card. If other programs or people share it, run the engine through `scripts/device-run --device --ram -- build/ttiom …`, which takes a lock and resets the device after a failure (`docs/DEVEL.md` § Shared machine); `docs/SERVER.md` § On this machine shows the server's config for that. To let the server reset the card itself, set `engine.reset_command` (`docs/SERVER.md` § Production). To try the server without a card or model, add `--set 'engine.command=["build/ttiom","--fake-backend"]'`.

## Preparing the model files

The Qwen4-35B-A3B Model Directory is built by `ttiom-convert build` from the original checkpoint. The engine reads the directory given by `TTIOM_QWEN4_MODEL_DIR` / `TTIOM_MODEL_DIR` (or `--model-dir`).

1. **Download** the bf16 checkpoint [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (33 shards, ≈ 106 GB, with its tokenizer files `tiktoken.model`, `tokenizer_config.json` and `tokenization_qwen4.py`):

   ```sh
   hf download Qwen/Qwen4-35B-A3B --local-dir <qwen-checkpoint-dir>
   ```

2. **Expert statistics**, the input of the MXFP4 Coded Pack's quantizer (`docs/REFDATA.md` § Qwen Teacher, `expert-stats`): the full-precision model run on a CUDA GPU over a calibration sample, ≈ 1 h. Without a GPU, use statistics someone else made.
3. **Convert** into the Model Directory: the Device Pack, the Engram File (its 41 GB n-gram table) and the MXFP4 Coded Pack, then optionally the BFP8_b Coded Pack (for `host.form=bfp8_b`, 34 GB):

   ```sh
   uv run --project python ttiom-convert build \
     --checkpoint-dir <qwen-checkpoint-dir> --expert-stats-dir <stats-dir> --model-dir <qwen-model-dir>
   uv run --project python ttiom-convert coded-pack-bfp8 --model-dir <qwen-model-dir> --checkpoint-dir <qwen-checkpoint-dir>
   ```

   The directory is ≈ 78 GB with both Coded Packs; the build took 35 min at 16 jobs here, reading 337 GB and writing 44 GB.
   - **Resuming:** after a crash or a kill, run the same command again. It refuses if a source or the converter changed since it started; `--restart` deletes the outputs and starts afresh.
   - **Done:** `manifest.json` is written last, after the build's own check. A directory without it is incomplete. A rerun of a complete directory prints `up to date` (`docs/formats.md` § Model Directory, § Manifest).

## Configuration

Both programs take `--config FILE` (one JSON object, prefixes as nested objects) and `--set KEY=VALUE` (repeatable, wins over the file); `--print-config` shows every key with its value and where it came from. Every key: `docs/engine.md` § Configuration keys (engine), `docs/SERVER.md` § Configuration (server).

```json
{"context_length": 32768, "memory": {"cap_mib": "auto"}, "log": {"level": "info"}}
```

```sh
build/ttiom --model-dir <qwen-model-dir> --config engine.json --set host.form=bfp8_b < requests.jsonl
build/ttiom-server --config server.json --set 'engine.set=["host.form=bfp8_b","sessions=2"]'
```

The engine's flags: `--model-dir DIR`, `--config FILE`, `--set KEY=VALUE`, `--print-config`, `--calibrate-reader`, `--fake-backend`, `--version`, `--help`. The server's engine takes its keys from `engine.set` and `engine.config`.

The engine keys to know:

| Key | Default | Meaning |
|---|---|---|
| `host.form` | `mxfp4` | form of the Routed Experts on device and in RAM: `mxfp4` (17.11 GB total) or `bfp8_b` (34.23 GB total, requires `coded-pack-bfp8.gguf`) |
| `qwen4.kv_format` | `bfp8_b` | QSA K/V and pooled index-key dtype: `bfp8_b` or `bf16` |
| `qwen4.fp32` | `hc,qsa,indexer,router` | stage parts running with fp32 activations (subset of `hc,qsa,indexer,router`) |
| `memory.cap_mib` | `"auto"` | all host RAM the engine uses; auto = min(locked-memory limit, available RAM − 8 GiB) |
| `memory.lock_host_variants` | `true` | lock the expert copies in RAM; `false` allows a cap above the locked-memory limit |
| `cache.budget_mib` | `"auto"` | device memory of the Expert Cache; auto = what the weights and the KV leave; 0 = all experts on the CPU |
| `context_length` | `131072` | tokens per Session (maximum `1048576`) |
| `sessions` | `1` | concurrent requests, up to 32 |
| `prefill.sweep_tokens` | `"auto"` | prompt tokens processed per SSD pass |
| `prompt_cache.host.mib` | `"auto"` | RAM of the Prompt Cache; 0 turns the cache off |
| `prompt_cache.ssd.dirs` | `[]` | SSD directories of the Prompt Cache, with limits (`docs/PROMPT-CACHE.md`) |
| `reader.replica_dirs` | `[]` | copies of the expert packs on other drives, read in parallel |
| `reproducible` | `false` | greedy and repeatable: the same request gives the same tokens |

The defaults marked "by hardware" depend on the CPU cores and the memory cap (`docs/engine.md` § Hardware defaults).

### Path options

Machine paths are environment variables, which the tools and scripts read:

| Variable | Holds |
|---|---|
| `TTIOM_QWEN4_MODEL_DIR` | Qwen4-35B-A3B's Model Directory (dev/test scripts; runtime also accepts `TTIOM_MODEL_DIR`) |
| `TTIOM_MODEL_DIR` | generic runtime Model Directory fallback (`--model-dir` wins) |
| `TTIOM_QWEN4_CHECKPOINT_DIR` | the original Qwen4-35B-A3B bf16 checkpoint (conversion & tokenizer/test fixtures) |
| `TTIOM_QWEN4_EXPERT_STATS_DIR` | Qwen4-35B-A3B's expert statistics, the input of its MXFP4 Coded Pack (`ttiom-convert build --expert-stats-dir`) |
| `TTIOM_LOCK_DIR` | the lock files of `scripts/device-run` |
| `TTIOM_DEVICE_RESET` | the device reset command of `scripts/device-run` |

tt-metal's variable `TT_METAL_RUNTIME_ROOT` overrides the runtime root, which is otherwise found from the packages. The development variables, and the CMake options of the same names, are in `docs/DEVEL.md` § Path options.

## Sizing

**RAM.** The engine takes one cap (`memory.cap_mib`), sets aside fixed host buffers (Engram's page cache, prompt buffers, the Prompt Cache host Tier) and gives the rest to the Host Cache for Cold Experts when experts do not fit in device memory.

- **Qwen4-35B-A3B:** At `host.form=mxfp4` with `qwen4.kv_format=bfp8_b`, all 10,240 Routed Experts (17.11 GB) fit in the 32 GB Blackhole card's Expert Cache up to 512k context (`131072` leaves ≈ 9.27 GB spare; 100 % Hot picks through 512k, 96.1–96.2 % Hot at 1M), so extra RAM does not buy decode speed in MXFP4. Measured peak RSS on `ttb1` (clean build `adabe770`, 2026-12-14): **17.6–17.7 GiB** at both 128 GiB and 160 GiB caps for 8k prompts (128k–1M) and filled 128k–256k, **21.5 GiB** at filled 512k, and **28.0 GiB** at filled 1M (`cap_honoured` true in every run, max `peak RSS / cap` = 0.262). Each Session's KV + Recurrent State grows with `context_length` (`bfp8_b`: 1.55 GB at 128k, 3.02 GB at 256k, 5.96 GB at 512k, 11.84 GB at 1M; `bf16` at 1M takes 22.22 GB and moves 58.1 % of routed picks to the host). Switching to `host.form=bfp8_b` (34.23 GB total) raises peak RSS to **33.6 GiB** (128 and 160 GiB caps), keeps ≈ 23 % of experts Cold in RAM (11.0 % Host picks on the 8k prompt), and trades speed (decode 20.33 vs 23.44 tok/s, prefill 1,274 vs 1,856 tok/s) for higher quality (KL +0.0098 vs ceiling against `mxfp4`'s +0.0631; `docs/BENCHMARKS.md` § Qwen quality).
- **Locked-memory limit:** the cap can't exceed `RLIMIT_MEMLOCK` under `"auto"`. Set it to your RAM size (`docs/SETUP.md`), or set `memory.cap_mib` and `memory.lock_host_variants=false`. Leave RAM for the rest of the system: `"auto"` keeps 8 GiB free.
- **SSD & Replicas:** use a fast NVMe for the Model Directory; when Cold Experts are Offline, copying the Coded Pack to other drives and naming them in `reader.replica_dirs` spreads reads. Calibrate again after changing drives.
- **Prompt Cache:** the host Tier is RAM: 1 GiB holds multiple long-prefix Cache Entries. Give it an SSD directory too, on a drive that holds no expert pack (`docs/PROMPT-CACHE.md`).
- **Concurrency:** with several Sessions, `prefill.shared_chunk_tokens=512` keeps a running request's wait for another's prompt short.

`docs/EXPERT-PLACEMENT.md` explains how the experts move between the card, RAM and SSD.

## Benchmarks

On a Ryzen 9 9950X with one Blackhole p150a (clean build `adabe770`, 2026-12-14, `host.form=mxfp4`, `qwen4.kv_format=bfp8_b`, 16 cores, 160 GiB cap, `--cold --runs 3`), Qwen4-35B-A3B prefilled at **1,856.0 tok/s** and decoded at **23.44 tok/s** on the 8,192-token prompt at 128k context, and at **1,716.1 tok/s** prefill / **21.68 tok/s** decode on the filled 256k prompt (260,096 tokens, 100 % Hot); full speed, context-length, hardware-cell, comparison, and quality tables are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## Documentation

- Running: `docs/SERVER.md`, `docs/engine.md`, `docs/PROMPT-CACHE.md`, `docs/EXPERT-PLACEMENT.md`, `docs/SETUP.md`, `docs/BENCHMARKS.md`
- Developing: `docs/DEVEL.md`, `docs/TESTING_MANUAL.md`, `docs/architecture.md`, `docs/formats.md`, `docs/DEBUGGING.md`, `docs/PERF.md`

## License

Apache License 2.0: `LICENSE` and `NOTICE`. Copied and linked third-party code, with its licenses: `THIRD_PARTY_NOTICES.md`.
