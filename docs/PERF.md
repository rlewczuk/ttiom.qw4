# Performance tools

The committed tools for measuring and profiling ttiom's speed: how to prepare and run each one and how to read its results. Speed runs and benchmarks use a build configured from the `default` preset (RelWithDebInfo; check `grep CMAKE_BUILD_TYPE build/CMakeCache.txt`), on a quiet machine (1-minute load under 16, `/proc/pressure/io` `full avg60` under 5), and take both locks.

> **Recording new experiments:** Write new Tenstorrent experiments to `src.kb/tenstorrent.kb/experiments/{good,bad}/YYYYMMDD-<slug>/` (or `src.kb/{cpu,inference}.kb/experiments/{good,bad}/YYYYMMDD-<slug>/` for host CPU / hardware-agnostic work) via skill `csw-kb-import` and validate with `.csk/bin/cskctl reindex` + `.csk/bin/cskctl validate` (full OKF and mixed-arm rules in workspace root `AGENTS.md` § Experiments (Knowledge Base)). Existing `docs/perf/exp` links below are historical archives only — never write new experiments there or in `ttic/perf/experiments`.

## Breakdown

The engine splits each request's prefill, decode and score time into components measured by host-side timers on the Step Thread (`perf::Breakdown`, `include/ttiom/perf/breakdown.hpp`). They come in every `final` as `timings.breakdown` (fields: `docs/ENGINE-JSONL.md` § stdout) and in `ttiom-eval speed`'s report as `results.breakdown` and `per_run[i].breakdown` (`docs/BENCHMARKS.md` § Running benchmarks).

### Running

- On by default (`perf.breakdown=true`). Its cost is ≤ 1 % of a decode step. `--set perf.breakdown=false` turns the timers off; the counts stay.
- `uv run --project python ttiom-eval speed --timeout 1350`: the report's `summary.md` has the table, `summary.json` the numbers, `default/events.jsonl` every `final`.
- `--set perf.sync_segments=true` (diagnosis only): a `Finish` on CQ0 after every segment, so each segment kind's device time is exact and each readback's time is pure transfer. The engine warns `perf_sync_segments` at startup and writes one `diag` `perf_layers` per phase after each `final`, into the report's `default/engine.stderr.jsonl`: per-layer medians of A_L and B_L and the H time, in ms. Decode is slower (the Cold Experts no longer overlap B_L), so its numbers are never speed results.

### Components

Each timer is a scope on the Step Thread; an inner scope pauses the outer one, so no interval counts twice, and what no scope covers is `other_ms`.

| Component | What it times |
|---|---|
| `device_a_ms`, `device_b_ms`, `device_h_ms` | the host waiting for the device, by the segment whose output it waits for: the whole blocking L1 (staging) readback after A_L, wait and transfer together; MOE's `wait_device` with `overlap` off, or the `perf.sync_segments` Finish after B_L; the Finish before the T (argmax) readback or the logits |
| `dispatch_ms` | enqueueing a segment: the trace replay in decode; the eager ops' host dispatch in prefill chunks and score windows, which overlaps the device's execution (an op that blocks on a full queue counts here) |
| `cold_ms` | the Step Thread's part of the Cold Experts: the `x` conversion and the job's start in MoE `route`, the wait for the job in `cold`; the pool's work between them, alongside the L2 write and B_L's dispatch, is not charged (`dispatch_ms` and `sync_ms` keep those) |
| `promotion_ms` | the Expert Cache's write gate (`pause_writes`, `resume_writes`), `commit()` in `begin` and `apply()` in the tick |
| `engram_ms` | `EngramStage::begin` (starting the lookup) and `upload`'s wait for the layer's rows |
| `sync_ms` | host → device writes (P tables with their computation, E0 with the embedding gather, E, L2 pick tables, L3 Cold staging) and the T, logits and score readbacks' copies once the head's Finish has ended (under `perf.sync_segments` also the L1 readbacks, then pure transfers) |
| `routing_ms` | the router's host `pick`, MOE's Hot/Cold split, the Policy's `observe` and `tick`, `UsageProfile::count`, the routing trace |
| `sampling_ms` | host sampling (`temperature` > 0); a score request's host log-softmax and top-64 |
| `drafter_ms` | top-level scope over `Backend::draft` (`Drafter::catch_up` and `Drafter::draft`, including device waits and transfers inside them; 0 with `--spec 0` or on `FakeBackend`) |
| `verify_ms` | top-level scope over `Backend::commit` and `Backend::verify` excluding `verify`'s host sampling (`sampling_ms`) and readback copies (`sync_ms`); device waits and `rows_argmax` inside `verify` and `commit` count here (0 with `--spec 0` or on `FakeBackend`) |
| `other_ms` | the rest: request handling, events, a score window's logits copy |

- **`engram_ms` in Decode** is layer 1's wait. `begin` issues both layers' reads at the step's head, and layer 1's rows are due at its `upload`, after A_0, routing, B_0 and `cold(0)` (≈ 2.3 ms); layer 14's come ≈ 40 ms later and never wait. The 48 rows a step reads are in the page cache or come from the SSD (nvme0) that also holds the pack the Promotions read with O_DIRECT (≈ 0.6–0.9 GB/s over the first ≈ 190 steps after an 8,192-token prefill). Each reader hints all rows of its task with `POSIX_FADV_WILLNEED` before its preads, so a cold step's rows are in flight at once, and `reader.part_kib` caps each Promotion read (a part, 4,177,920 B at the default 4096: 32 requests of 128 KiB; `cache.staging_mib` 1 gave 8 until PROMOTION-READS) queued ahead of them. With 16 MiB reads and serial preads a cold step waited ≈ 11.5 ms (decode 7.52 tok/s), with the hint alone 3.75 ms, with both 0.11 ms (8.42 tok/s; ENGRAM-DECODE-WAIT's `runs-log.md`). With 4,177,920 B parts it is ≈ 1 ms, with no change in decode tok/s (§ Promotions through the reader).
- **A speed run repeated back to back finds its rows cached** (the greedy tokens are the same up to step ≈ 140–190), so its `engram_ms` is ≈ 0 whatever the reads cost. New prompts read new rows: a run after a file-scoped `POSIX_FADV_DONTNEED` on the model GGUF (`--cold`) is the honest one. Prefill `engram_ms` tells them apart: ≈ 15 ms when the prompt's rows are cached, hundreds of ms when they are not.
- **`cold_ms` and the pool size.** Decode `cold_ms` is DRAM-bound from 8 workers up: 44.7 ms per step at 14, 46.1 at 8, 48–49 at 6, 65–66 at 4 (the branch squashed into 83772b5), 42.0 at the default 16 against 42.7 at 14 (64fa5a7); prefill's scales with the workers (§ Host kernels, Pool size and placement).

- **`stall_ms`** (MOE's miss path, `docs/engine.md` § Request statistics) lies inside `cold_ms`: the part of each layer's Cold wait spent past the job's resident work, waiting for Offline Experts' reads. It is not a component of its own, so `other_ms` does not subtract it; `cold_ms` − `stall_ms` is the wait the Cold Experts' compute alone would give. At the default cap with the fill done it is ≈ 0.

Counts beside them: `writes`, `write_bytes`, `readbacks` (blocking reads), `readback_bytes` and `replays`, plus per-phase Expert Cache residency at `MoeStep::begin`: `resident_layers` (mean over the phase's steps of layers with all experts resident), `resident_layers_min`, `resident_experts` (last step's resident experts), and `fast_layers` (mean layers running on device-side Fast-path routing). Right after `cache_loaded` (at `log.level` `info` or `debug`), the engine emits one `diag` `{"device_memory": {…}}` with `MemoryReport`, Expert Cache bytes/slots, `trace_used`, `free_dram` and `largest_free_dram_block`. `ttiom-eval speed` and `batch-speed` put the per-step counters and `device_memory` fields into `summary.json` and a `Counters` table in `summary.md`. On all-resident 1-row decode (`40/40` Fast-path Layers, `moe.fast_path=true`, `C3-GPTQ-v1` or portable MXFP4 up to 512K), the entire 40-layer backbone plus head runs as **1 unified decode trace `U`** (`replays == 1.00`, `readbacks == 1.00` for the 520 B token record `T`, `writes == 2.01` = 1 batched `StepTables` `P` + `E` Engram write, with `DEMB` device embedding and `Q4_DPOS` device position update; `457` ops/step on `C3-GPTQ-v1`). On partially resident models (such as `UD-Q4_K_XL` or `moe.fast_path=false`), non-Fast-path Layers fall back to 2 · layers + 1 = 81 replays (A_L and B_L per layer, H), layers + 1 = 41 readbacks (L1 per layer, one T), and at most 1 batched P + 1 E0 + 1 E + 40 × (2 L2 + 1 L3) = 123 writes per step (skipping P, L2 and L3 writes whose bytes are unchanged, reported in `perf_writes` diags). A prefill chunk makes an L1 per layer (the scores only, at 128 rows or more) plus one more per layer with a Cold pick (its x rows, `docs/architecture.md` § 3.2 step 2), and T for the prompt's last chunk. The miss path's counts are `demand_reads` and `demand_bytes` (MOE's demand and wave reads of Offline Experts), with `demand_queue_ms` and `demand_read_ms`: sums over the reads of each read's queue and service time, so they are not shares of the wall time (reads overlap each other and the step). `demand_read_ms` ÷ `demand_reads` is the mean service time, which the drive's calibrated `record_latency_ms` at `demand_bytes` ÷ `demand_reads` bounds.

### Reading the numbers

- The L1 readback's transfer is inside `device_a_ms`. Splitting it off takes an event recorded after A_L and waited on before the read, which was left out of normal mode so that normal runs stay free of extra per-layer waits; the exact split is `perf.sync_segments`' (its `sync_ms` holds the pure transfers).

- Attribution: in normal mode B_L's device tail, the L3 write and layer L's combine show up in A_{L+1}'s wait, so `device_b_ms` is ≈ 0 and `device_a_ms` holds nearly all device compute. Promotion traffic on CQ1 and on the link shows up in the device and sync times, not in `promotion_ms`, which times only the Step Thread's gate calls; the Promotions' reads and uploads run off the Step Thread and are not components.
- The first sample after prefill counts in `decode`, as `decode_ms` does: per-step decode values are over 256 windows and 257 samples.
- `summary.md`'s table: one row per component, prefill ms over the whole 8,192-token prompt with its share of prefill's `total_ms`, decode ms per step with its share; then the counts (prefill: over the prompt, decode: per step). The median over runs, per component.
- `perf_layers` (sync_segments) and `perf_events` (layer_events): their per-layer arrays hold one entry per layer (40). `a_ms[L]` is A_L from its enqueue to the end of its Finish, layer L−1's combine at its head; `b_ms[L]` the Shared Expert and the Hot Experts; the gap between `device_a_ms` per step and Σ `a_ms` is what the normal mode overlaps.
- Per-class writes (`perf_writes` diag after each request's `final` when `perf.breakdown` is on and `log.level` is `info`): `{"id", "perf_writes": {"phase", "steps", "p", "l2", "l3", "e0", "e"}}`, each the mean writes per step (`docs/ENGINE-JSONL.md` § stderr): P step tables, L2 Hot pick tables, L3 Cold sum staging, E0 embedding rows, E Engram rows (`docs/architecture.md` § 3.5).
- Sub-term timers (`perf_subterms` diag, emitted right after `perf_writes` when `perf.breakdown` is on and `log.level` is `info`): `{"id", "perf_subterms": {"phase", "steps", "engram_hash_ms", "engram_issue_ms", "engram_wait_ms", "engram_wait_samples", "engram_wait_p50_ms", "engram_wait_p99_ms", "sync_p_compute_ms", "sync_p_write_ms", "sync_e0_ms", "sync_e_ms", "sync_l2_ms", "sync_l3_ms", "sync_head_read_ms", "sync_l1_read_ms", "routing_pick_ms", "routing_split_ms", "routing_observe_ms", "routing_count_ms", "routing_tick_ms", "routing_trace_ms"}}`, phase-total ms splitting `engram_ms`, `sync_ms` and `routing_ms` exclusively (`include/ttiom/perf/breakdown.hpp`), plus per-step `engram_wait` sample count and microsecond-resolution median/p99 (`null` when 0 samples).

### Engine-level prefill extras

How to measure and repeat the engine-vs-runner 8,192-id prefill breakdown (`007-QWEN4-35B/QWEN-PERF/FIXES/PREFILL-HOST-EXTRAS`, repeatable by `REMEASURE`):

- **Commands and configuration** (on `ttb1`, `RelWithDebInfo`, `memory.cap_mib=49152`, quiet machine `load1 < 16`, `io full avg60 < 5`, inside `scripts/device-run --device --ram`):
  1. Runner baseline (4 chunks, `P = 0`, profiler off):
     ```sh
     build/test/perf/test_segment_profile --model "$TTIOM_MODEL" \
       --mode prefill --chunks 4 --profiler off --out "$TTIOM_TMP_DIR/prefill-runner"
     ```
  2. Engine 8k warm (`--runs 2`) and cold (`--runs 1 --cold`):
     ```sh
     uv run --project python ttiom-eval speed --model "$TTIOM_MODEL" \
       --runs 2 --set memory.cap_mib=49152 --timeout 1200 --out "$TTIOM_TMP_DIR/prefill-warm"
     uv run --project python ttiom-eval speed --model "$TTIOM_MODEL" \
       --runs 1 --cold --set memory.cap_mib=49152 --timeout 1200 --out "$TTIOM_TMP_DIR/prefill-cold"
     ```
  3. CQ back-pressure & pure L1 transfer isolation (`perf.sync_segments=true`):
     ```sh
     uv run --project python ttiom-eval speed --model "$TTIOM_MODEL" \
       --runs 1 --set memory.cap_mib=49152 --set perf.sync_segments=true --timeout 1200 \
       --out "$TTIOM_TMP_DIR/prefill-sync"
     ```
  4. First-sight program compiles: send the 8,192-id speed prompt (`python/src/ttiom/eval/data/qwen4/speed-prompt.ids.json`, `max_tokens=1`, `temperature=0`) twice to one `build/ttiom --set memory.cap_mib=49152 --set prompt_cache.host.mib=0 --set placement.profile.shipped_only=true` process after waiting for `ready`, `cache_loaded` and `host_cache_loaded`; `r1 − r2` `dispatch_ms` isolates first-sight program compiles.
- **Reading the table:** extract `engram_*`, `sync_*` and `routing_*` from the `perf_subterms` diags in `default/engine.stderr.jsonl`, `sync_l1_read_ms` and base `sync_l2_ms` from the `perf.sync_segments=true` run, and first-sight compiles from `r1 − r2`.

Baseline on `main` `f13c8ee5` + `perf_subterms` (`bca9fc00`, `ttb1`, 2026-12-14, warm median unless marked; gap vs 4 × clean runner chunks 0–2 mean `6,369.9 ms`, raw 4-chunk sum `6,753.5 ms` with chunk 3's +423 ms compile spike):

| term | ms per 8k | what | after |
|---|---:|---|---|
| **Totals: engine prefill `total_ms`** | **6,347.8** | `ttiom-eval speed --runs 2` warm median (`1,290.5 tok/s`; decode `22.63 tok/s`) | n/a (Deliverable 1 only: `H < 300 ms`) |
| **Totals: 4 × runner chunk wall** | **6,369.9** | `test_segment_profile --mode prefill --chunks 4 --profiler off` (4 × chunks 0–2 mean; raw 4-chunk sum `6,753.5`) | — |
| **Totals: gap (engine − 4 × runner)** | **−22.1** | `6,347.8 − 6,369.9` (`−405.7` vs raw 4-chunk sum) | — |
| `engram`: hash | 0.20 | `Lookup::begin` (`src/engram/lookup.cpp`) — host-overlappable | — |
| `engram`: issue | 4.24 | `EngramStage::begin` / `RowReader::issue` (`src/engram/stage.cpp`) — host-overlappable | — |
| `engram`: read wait, warm | 28.08 | `EngramStage::upload_rows` (`src/engram/stage.cpp`; run 1 `56.16`, run 2 `0.004`) — host-overlappable | — |
| `engram`: read wait, `--cold` *(outside warm sum)* | 16.84 | `EngramStage::upload_rows` under `--cold` (total cold `engram_ms` `21.12`) — host-overlappable | — |
| `sync`: P tables compute | 0.20 | `Runtime::run` `tables()` (`src/dense/layer_stack.cpp`) — host-overlappable | — |
| `sync`: P tables write | 0.26 | `Runtime::run` `write_tables()` (`src/dense/layer_stack.cpp`) — host-overlappable | — |
| `sync`: E0 gather + write | 3.54 | `Runtime::write_e0` (`src/dense/layer_stack.cpp`) — host-overlappable | — |
| `sync`: E upload write | 1.72 | `EngramStage::upload_rows` (`src/engram/stage.cpp`) — host-overlappable | — |
| `sync`: L2 and pass tables (base) | 61.43 | `MoeStep::route_body` `write_picks` (`src/moe/moe_step.cpp`; `sync_segments` value; runner `sync` `64.3`) — device work | — |
| `sync`: L2 CQ back-pressure | 20.81 | Excess `sync_l2_ms` (`82.24 − 61.43`) — back-pressure | — |
| `sync`: L3 Cold staging | 0.01 | `MoeStep::write_cold_rows` (`src/moe/moe_step.cpp`, 0 writes, 100% Hot) — host-removable | — |
| `sync`: readbacks after head | 0.00 | `HeadReadback` (`src/dense/head_readback.cpp`; first sample in decode) — device work | — |
| `sync`: L1 transfer *(under `sync_segments`)* | 57.34 | `Runtime::read_staging` (`src/dense/layer_stack.cpp`, 160 readbacks) — device work | — |
| `routing`: router `pick` | 226.86 | `Runtime::route_rows` (`src/dense/layer_stack.cpp`; shared with runner, `PREFILL-ROUTE-REST`) — shared with runner | — |
| `routing`: Hot/Cold split | 14.51 | `MoeStep::route` (`src/moe/moe_step.cpp`; shared with runner) — shared with runner | — |
| `routing`: Policy `observe` | 3.23 | `MoeStep::observe` → `Policy::observe` (`src/moe/moe_step.cpp`) — host-overlappable | — |
| `routing`: `UsageProfile::count` | 0.02 | `MoeStep::observe` → `profile.count` (`src/moe/moe_step.cpp`) — host-overlappable | — |
| `routing`: Policy `tick` / release | 0.29 | `MoeStep::tick` / `end` (`src/moe/moe_step.cpp`) — host-removable | — |
| `routing`: routing trace | 0.00 | `TraceRecorder` (`src/moe/moe_step.cpp`; off) — host-removable | — |
| `dispatch` over runner: first-sight compiles | 72.10 | `r1 − r2` `dispatch_ms` (`483.6 − 411.5`; net wall `22.4 ms`) — host-removable | — |
| `dispatch` over runner: CQ back-pressure | 180.30 | Excess `dispatch_ms` (`665.8 − 413.4 − 72.1`) — back-pressure | — |
| `promotion_ms` | 6.50 | `MoeStep::begin` initial-load `commit()` (`src/moe/moe_step.cpp`; `0.02 ms` on `r2`) — host-removable | — |
| `device_a` difference | −141.50 | `5,309.2 − 5,450.7` (shifted into CQ back-pressure) — back-pressure / device work | — |
| `other` difference | −185.70 | `1.0 − 186.7` (runner untimed Engram + harness) — runner-only | — |

Component Δ sum: `−21.9 ms` vs measured gap `−22.1 ms` (within 0.2 ms). **`H` (host-removable + host-overlappable engine-level extras) = `121.4 ms` per 8k** (`< 300 ms` gate; Orchestrator decision 2026-12-14: finish with Deliverable 1 only, no prefill host path changes).

## MTP Drafter (`014-QW4-MTP/DRAFTER`)

Measured on `beha` (2026-12-15, `RelWithDebInfo`, 1 Session, 128k context, `qwen4-35b-a3b-mxfp4.gguf` + Unsloth BF16 Drafter, traced, 250 repetitions after 20 warm-up repetitions, `build/test/model/test_drafter_stage --no-skip --test-suite=bench`):

| Measurement | p50 | p90 | Notes |
|---|---:|---:|---|
| `catch_up(4 rows, draft = true)` | 4.63 ms | 4.70 ms | 1 Drafter forward (4 KV rows, 1 MoE/head row) |
| `draft(k = 3)` (2 chain forwards) | 9.02 ms | 9.05 ms | **4.51 ms p50 / 4.52 ms p90** per single Drafter forward |
| Combined `catch_up(4, draft = true) + draft(k = 3)` | **13.65 ms** | 13.75 ms | `≤ 15 ms` bound |
| Plain decode (1 Session, 128k, MXFP4, 250 reps) | 43.71 ms/tok | — | `22.88 tok/s` vs `22.84 tok/s` (`43.78 ms/tok`) without Drafter (`−0.16 %`, within 2 %) |

### Drafter prefill (`014-QW4-MTP/DRAFTER-PREFILL`)

Measured on quiet `beha` (2026-12-16, `RelWithDebInfo`, 1 Session, 16k context, `chunk_tokens = 2,048`, `sweep_tokens = 8,192`, `qwen4-35b-a3b-mxfp4.gguf` + Unsloth BF16 Drafter, warm median of 3, `build/test/model/test_drafter_prefill_model --test-case='*speed and DRAM*'`; 1-minute load `0.77 → 1.37`, `/proc/pressure/io` `full avg60` `3.82` at start, rising to `8.01` after loading the 5 GiB model twice in-process). With `drafter_fill = false`, `Runtime::run`, `Runtime::sweep`, and `Traces::capture` take `main`'s path with 0 `drafter_fill` bytes and no `D_F` segment; the fill-off 2,048-row chunk rate (`1,863.56 tok/s`) matches `main`'s prefill baseline (`1,863.9 tok/s`, `−0.02%`, within 2%):

| Measurement | Fill off | Fill on | Ratio / Delta | Budget |
|---|---:|---:|---:|---|
| 2,048-row chunk at `P = 0` | 1,098.97 ms (`1,863.6 tok/s`) | 1,107.94 ms (`1,848.5 tok/s`) | **0.9919×** (`+8.97 ms`) | `≥ 0.97×` |
| 8,192-id Prefill Sweep (`W = 4`) | 4,565.24 ms (`1,794.4 tok/s`) | 4,553.68 ms (`1,799.0 tok/s`) | **1.0025×** (`−11.56 ms`) | `≥ 0.97×` |
| 21-row prompt part (32-row step) | 86.04 ms | 87.15 ms | **+1.12 ms** | `≤ +2.0 ms` |
| Extra chunk-shape DRAM (`MemoryReport::drafter_fill`) | 0 B | **51,758,080 B (49.4 MiB)** | `+49.4 MiB` (`sweep_store` `+0 B`) | `≤ 64 MiB` |

### Drafter head vocabulary prefix (`014-QW4-MTP/DRAFT-VOCAB`)

Measured on quiet `ttb1` (2026-12-16, `RelWithDebInfo`, commit `7071f5d9`, `qwen4-35b-a3b-mxfp4.gguf` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`, `--spec 3`, `--cold`, `ttiom-eval abba --kind speed --rounds 3`; 8k: committed `speed-prompt.ids.json`, 128k: `--set context_length=131072` with first 130,048 ids of `/v/data1/ttiom/teacher-qwen4/long/long.ids.json`; max end `load1` ≤ 2.77 across all 48 runs). Arm A is `qwen4.drafter.head_vocab=0` (7 bf16 `lm_head` chunks, 248,320 ids; chunk width 35,840 ids), Arm B is `qwen4.drafter.head_vocab=N`.

| Context | N | Chunks (ids) | `decode_tok_s_rate` A / B (median) | `gain` | `noise` | `beyond_noise` | Mean Accepted Length A / B | Acceptance per pos A / B | Report |
|---|---:|---|---:|---:|---:|---|---|---|---|
| 8k | 65,536 | 2 / 7 (71,680) | 35.38 / 37.50 | +6.45 % | 1.49 % | true | 2.560 / 2.535 | 0.840, 0.550, 0.172 / 0.832, 0.535, 0.170 | `/v/data1/ttiom/eval/draft-vocab-8k-65536` |
| 8k | **98,304** | **3 / 7 (107,520)** | **35.38 / 37.64** | **+6.56 %** | **1.42 %** | **true** | **2.560 / 2.560** | **0.840, 0.550, 0.172 / 0.840, 0.550, 0.172** | `/v/data1/ttiom/eval/draft-vocab-8k-98304` |
| 128k | 65,536 | 2 / 7 (71,680) | 33.10 / 32.48 | −1.93 % | 1.40 % | true | 2.525 / 2.297 | 0.852, 0.475, 0.200 / 0.739, 0.405, 0.155 | `/v/data1/ttiom/eval/draft-vocab-128k-65536` |
| 128k | **98,304** | **3 / 7 (107,520)** | **33.22 / 34.78** | **+5.19 %** | **1.40 %** | **true** | **2.525 / 2.500** | **0.852, 0.475, 0.200 / 0.833, 0.471, 0.198** | `/v/data1/ttiom/eval/draft-vocab-128k-98304` |

**Decision: kept with default `qwen4.drafter.head_vocab = 98304`** (3 bf16 chunks = 107,520 ids): `gain > 0` and `beyond_noise` at both 8k (+6.56 %, zero acceptance loss) and 128k (+5.19 %, −0.025 mean accepted length). At 65,536 (2 chunks), the 128k acceptance drop (−0.228 mean accepted length) outweighed the smaller head (−1.93 %).

### Head integration: `ops::head_topk`, bounded sampling & § 6C shortlist+rescore (`015-QW4-PERF/HEAD`)

Measured on `ttb1` with `qwen4-35b-a3b-mxfp4.gguf` (`--spec 0`, `tt-metal` `e2c005851b`, `device.trace_region_mib = 256`). Pre-GR `P1` `stage_table` (`segment_profile_qwen4 --mode step --position 8192`) and `perf.sync_segments=true` are apples-to-apples against baseline `90aff134` (identical to `REBASELINE-prof/P1`); post-`GR-DRAFTER` (`ff29570a` → `0307e9cb`, default `qwen4.gr.fused=true`, 7 `lm_head` chunks for all dtypes so `Program::head_only()` fits below `FusedGrScratch` at L1 `684,032`, including `GR-FFN-ATTN` `db0e83a1` and `GR-DEFERRED-NORM` `7fda65b3cf0a`) measurements are in the second table:

| Mode (pre-GR vs `90aff134`) | `P1` `head` stage | `device_h_ms` (`sync_segments=true`) | Δ vs baseline (`2.729 ms` sync / `2.524 ms` P1) | `sampling_ms` | 8k decode (pre-GR) | `weights` DRAM | `free_dram` (8k) | `trace_used` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`ds::Linear` + `read_tile_rows` + `argmax`) | 2.524 ms | 2.729 ms | — | 0.000 ms | 22.65 tok/s | 4,820.0 MiB | 7,752.4 MiB | 175.6 MiB |
| **Exact BF16 (`qwen4.head.shortlist_rescore=off`, default)** | **2.133 ms** | **2.352 ms** | **−0.391 ms P1 / −0.377 ms sync** (−0.408 ms profiler-off step wall) | 0.000 ms | **22.86 tok/s** (+0.93 %) | 4,820.0 MiB | 7,752.4 MiB | 175.8 MiB (+0.2 MiB) |
| **§ 6C `bfp8` + exact FP32 CPU rescore** (opt-in Numeric) | — | **1.512 ms** | **−1.217 ms (−44.6 %)** | 0.033 ms | **23.28 tok/s** (+2.78 %) | 4,355.3 MiB | 8,217.7 MiB | 175.8 MiB |
| **§ 6C `bfp4` + exact FP32 CPU rescore** (opt-in Numeric) | — | **1.113 ms** | **−1.616 ms (−59.2 %)** | 0.033 ms | **23.50 tok/s** (+3.75 %) | 4,112.8 MiB | 8,460.2 MiB | 175.8 MiB |

| Mode (post-`GR-DRAFTER` vs `ff29570a`, `qwen4.gr.fused=true`, 7 chunks) | `P1` `head` stage | `device_h_ms` (`sync_segments=true`) | Δ vs baseline (`2.621 ms` sync / `2.523 ms` P1) | 8k decode (`p50`) | `weights` DRAM | `free_dram` (8k) | `trace_used` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`ff29570a`) | 2.523 ms | 2.621 ms | — | 29.20 tok/s (`34.24 ms`) | 4,540.0 MiB | 8,098.1 MiB | 165.5 MiB |
| **Exact BF16 (`off`, default)** | **2.150 ms** | **2.258 ms** | **−0.373 ms P1 / −0.363 ms sync** | **29.48 tok/s** (`33.92 ms`, +0.96 %) | 4,540.0 MiB | 8,105.5 MiB | 165.6 MiB (+0.1 MiB) |
| **§ 6C `bfp8` + exact FP32 CPU rescore** | — | **1.406 ms** | **−1.215 ms sync** (−0.852 ms vs Exact BF16) | **30.24 tok/s** (`33.06 ms`, +3.56 %) | 4,080.7 MiB | 8,564.8 MiB | 165.6 MiB |
| **§ 6C `bfp4` + exact FP32 CPU rescore** | — | **0.992 ms** | **−1.629 ms sync** (−1.266 ms vs Exact BF16) | **30.12 tok/s** (`32.76 ms`, +3.15 %) | 3,835.7 MiB | 8,809.8 MiB | 165.6 MiB |

- **Exact BF16 stage-table note:** `P1` `stage_table` measures `head` at `2.133 ms` (`−0.391 ms` vs `2.524 ms` pre-GR) and `2.150 ms` vs `2.523 ms` (`−0.373 ms`, `H` segment `2.595 → 2.221 ms`, `−0.374 ms`) post-`GR-DRAFTER` (`ff29570a`), clearing the `≥ 0.35 ms` target (`m_live = 1` at `2.134 ms` and `m_live = 4` at `2.163 ms` confirmed `2.133 ms` is the floor of the untouched `OP-HEAD-TOPK` kernel inside `segment_profile`).
- **Trace region:** adding `Hv1` (`H_logits`) adds **+0.1 to +0.2 MiB** (`175.6 → 175.8 MiB` pre-GR; `165.5 → 165.6 MiB` post-`GR-DRAFTER`), leaving `device.trace_region_mib = 256` unchanged.
- **Hint rule (`Step::head_logits`):** `Generate::needs_head_logits()` hints **unbounded sampled rows** (`temperature > 0` with `top_k == 0` or `> 64`) **and masked rows** (`matcher_` present). On `constrained-speed` (vs `ff29570a`), tool requests fell back on **14 / 63 decode steps (22.2 % `mask`, 0 % `no_hint`, 0 eager passes when hinted)** (`25.66 tok/s` vs `25.05 tok/s` baseline, +2.42 %); JSON requests had **0 / 423 (0.0 %)** fallbacks (`27.48 tok/s` vs `27.02 tok/s`, +1.70 %).
- **Sampled 8k run** (`temperature=0.7, top_k=20, top_p=0.95, presence_penalty=1.5`, 256 tokens, vs `ff29570a`): **29.62 tok/s** (+2.58 % vs `28.87 tok/s`), **255 / 255 (100.0 %)** bounded, **0.0 %** fallback (`mask=0, penalty=0, unbounded=0, non_finite=0, no_hint=0`, 0 eager passes, `sampling_ms` `74.02 → 1.10 ms`).
- **End-to-end speed & residency (`--spec 0`, Exact BF16, post-`GR-DRAFTER` `ff29570a` → `0307e9cb`):**
  - 8k decode: **29.48 tok/s** (`p50 33.92 ms`) vs `29.20 tok/s` (**+0.96 %**); cold `abba` (on `GR-ATTN-FFN` `9eee9b85`): **27.52 tok/s** vs `27.25 tok/s` (**+1.02 %**, noise 0.10 %, beyond noise).
  - 256k filled (`fill-260096.prompt.json`): **26.77 tok/s** (`p50 37.36 ms`, `free_dram 6,638.8 MiB`) vs `26.50 tok/s` (**+1.02 %**).
  - `--spec 3` (`qwen4-35b-a3b-mxfp4-mtp.gguf`): **45.98 tok/s** (`p90 55.58 ms`, `mean_accepted_length 2.52`) vs `44.22 tok/s` (**+3.98 %**).
  - `batch-speed`: 2 Sessions **52.14 tok/s** (+7.02 % vs `48.72`, TTFT p50 1.5 s); 4 Sessions **83.03 tok/s** (+4.74 % vs `79.27`, TTFT p50 2.5 s).
  - Exactness: `quality --configs default` `run.tsv` byte-identical (`cmp`), `repro` `identical`, `spec-identity --spec 3` `9/9 IDENTICAL` (`0` differences), 256-step 8k greedy tokens `257/257` identical.
  - 512K all-resident (`context_length=524288`, `reproducible=true`, 1,000 tokens): **29.79 tok/s**, **10,240** experts resident (`resident_layers_min = 40`), **0** promotions, **0** evictions, **0** promotion failures, **3,705.4 MiB** `free_dram` headroom.
- **§ 6C shortlist+rescore Long Gate & status:** `qwen4.head.shortlist_rescore=bfp8` passes `ttiom-eval longgate --level reduced --class numeric` against baseline `9fc39965225d-e64ad2bb` (**verdict `pass`**, **20 / 20** budget rules passed; `reduced-long` `371.6 s`, `peak_rss 22.23 GiB`, `cap_honoured = true`; `reduced-needles-agent` `857.8 s`, `peak_rss 38.75 GiB`, `cap_honoured = true`; `spans_all` KL delta `−0.000915`, `top1` delta `−0.00049`, `top1_confident` delta `−0.00021`, `0` router/indexer flips; `MemoryLedger` accounts for the ~970 MiB host BF16 copy with `ledger ratio 0.999, cap_honoured = true`). Ships default-off (`"off"`); full 500K Long Gate (`--level full`) + user sign-off required before enabling by default.

### Fused GR (`015-QW4-PERF/GR`)

Closing verification (`docs/perf/exp/261219-GR-GATE.md`) measured `2026-12-19` on `ttb1` (`ttiom.qw4` `dc67b124`, `tt-metal` `e2c005851b`, `qwen4-35b-a3b-mxfp4.gguf`, `--spec 0`, 1 Session, greedy, `bfp8_b` KV, default `qwen4.gr.fused=true`, `qwen4.gr.deferred_norm=false`, `--cores 16 --cap-gib default`) against `REBASELINE` (`261217-REBASELINE.md`, `85a1d0bb`). Note: `dc67b124` also includes `015-QW4-PERF/HEAD` (`−0.373 ms` on `head`); both the isolated GR stage delta and unified end-to-end tok/s are shown below.

#### Post-GR 8K `P1` stage table (`segment_profile_qwen4 --mode step --context 131072 --position 8192 --position-fill jump`)

| Stage / Group | `REBASELINE` Ops | `REBASELINE` Total ms | Post-GR Ops | Post-GR Device ms | Post-GR Gap ms | Post-GR Total ms (Share) | Δ Total ms |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **GR** | 1,520 | 14.066 (30.6%) | **242** | **3.499** | **0.921** | **4.420** (12.6%) | **−9.646 ms (−68.6%)** |
| &nbsp;&nbsp;`gr_read_attn` | 720 | 5.843 | 82 | 1.216 | 0.538 | 1.754 (5.0%) | −4.089 ms |
| &nbsp;&nbsp;`gr_read_ffn` | 720 | 5.828 | 80 | 1.202 | 0.299 | 1.501 (4.3%) | −4.327 ms |
| &nbsp;&nbsp;`gr_write_attn` | 40 | 1.198 | 40 | 0.496 | 0.074 | 0.570 (1.6%) | −0.628 ms |
| &nbsp;&nbsp;`gr_write_ffn` | 40 | 1.197 | 40 | 0.585 | 0.010 | 0.595 (1.7%) | −0.602 ms |
| **MoE** | 1,320 | 12.475 (27.1%) | 1,320 | 10.563 | 1.600 | **12.163** (34.6%) | −0.312 ms |
| **GDN** (`gdn`) | 420 | 8.018 (17.4%) | 420 | 7.715 | 0.150 | **7.865** (22.4%) | −0.153 ms |
| **QSA** (`qsa`) | 1,210 | 7.125 (15.5%) | 1,210 | 6.150 | 0.930 | **7.080** (20.1%) | −0.045 ms |
| **head** (`head`) | 17 | 2.524 (5.5%) | **1** | 2.135 | 0.016 | **2.151** (6.1%) | −0.373 ms (`HEAD`) |
| **other** (`final_mix` 0.031 ms, `ffn_combine` absorbed) | 215 | 1.824 (4.0%) | **126** | 1.174 | 0.299 | **1.473** (4.2%) | −0.351 ms |
| **Σ device + Σ gap** | **4,702** | **46.033** | **3,319** | **31.236** | **3.917** | **35.153** | **−10.880 ms (−23.6%)** |
| **Profiler-off step wall** | — | 44.124 ms | — | — | — | **33.489 ms** | **−10.635 ms (−24.1%)** |

- Meets BF16/HiFi4 3-op GR targets (`device 3.499 ms ≤ 3.6 ms`, `total incl. gaps 4.420 ms ≤ 4.6 ms`, every fused decode-shape GR site ≤ 4 device ops: 3 ops per site on `A_0`, `A_2..A_39`, `H`, and Drafter `D_A`/`D_H`/`D_F`; 4 ops across layer 1's Engram split). Including `final_mix` (`−0.092 ms`) and absorbed `ffn_combine` (`−0.251 ms`), fused GR saves **−9.989 ms/step** and removes **1,367 ops/step**.

#### Per-depth decode tok/s gain & non-regression (median of 3 cold runs on `ttb1`)

| Workload | Context / Prompt | `REBASELINE` Decode | Post-GR Decode (range) | Δ Decode | `REBASELINE` Prefill / TTFT | Post-GR Prefill / TTFT | Δ Prefill / TTFT |
|:--|:--|--:|:--|--:|:--|:--|:--|
| **S1** (8K, `--spec 0`) | 131,072 / 8,192 | 22.64 tok/s | **29.66 tok/s** (29.64–29.67) | **+31.0%** (+7.02) | 1,853.1 / 4.42 s | **2,032.5** / **4.03 s** | +9.7% / −8.8% |
| **S2** (256K, `--spec 0`) | 262,144 / 260,096 | 21.00 tok/s | **26.89 tok/s** (24.00–26.89) | **+28.0%** (+5.89) | 1,712.4 / 151.89 s | **1,848.4** / **140.71 s** | +7.9% / −7.4% |
| **S3** (500K, `--spec 0`) | 524,288 / 522,240 | 19.47 tok/s | **24.50 tok/s** (23.87–24.50) | **+25.8%** (+5.03) | 1,463.5 / 356.84 s | **1,566.2** / **333.45 s** | +7.0% / −6.6% |
| **N1** (8K, `--spec 3`) | 131,072 / 8,192 | 37.20 tok/s | **47.75 tok/s** (47.65–47.75) | **+28.4%** (+10.55) | 1,852.2 / 4.42 s | **2,031.9** / **4.03 s** | +9.7% / −8.8% |
| **N2 (2S)** (`--spec 0`) | 65,536 / 2×4K | 39.07 tok/s | **51.91 tok/s** (51.21–52.37) | **+32.9%** (+12.84) | — / 1.17 s | — / **1.02 s** | — / −13.2% |
| **N2 (4S)** (`--spec 0`) | 32,768 / 4×4K | 65.50 tok/s | **83.33 tok/s** (82.05–83.47) | **+27.2%** (+17.83) | — / 2.02 s | — / **1.77 s** | — / −12.2% |

- **DRAM & 512K residency:** `weights = 4,540.0 MiB` (`−280.0 MiB` vs REBASELINE `4,820.0 MiB`; `gr_down_bytes_per_site = 4,718,592 B` = 288 cols, `gr_final_down_bytes = 4,194,304 B` = 256 cols, `gr_up_bytes_per_site = 4,194,304 B`, zero second copy). At 512K (`S3`), all **10,240** experts stay resident with **`3,703.4 MiB`** contiguous `free_dram` (`+358.4 MiB` vs REBASELINE `3,345.0 MiB`); a 1,000-token decode at 512K (`522,240 + 1,000`) completed at **24.53 tok/s** with `10,240` resident experts, `40/40` resident layers, `0` Cold picks, `0` placement changes, and `0` allocation failures.
- **Quality & fallback:** `qwen4.gr.fused=false` is bitwise identical to pre-`GR-ATTN-FFN` `b7b0e339` over 256 tokens at 8K (`mean KL 0.000000`, `agreement 1.0000`). Fused default passes `qwen4_gr_full`, `qwen4_layers_full`, `qwen4_drafter_stage_full`, and `ttiom-eval longgate --level reduced --class reordered` (**13 / 13** rules). Opt-in Numeric toggle `qwen4.gr.deferred_norm` stays **`false`** (`docs/perf/exp/261218-GR-DEFERRED-NORM.md`: `−2.88%` decode slowdown and 9/33 full Long Gate failures).

### Fused GDN (`015-QW4-PERF/GDN-WIRE`)

Measured `2026-12-19`–`2026-12-20` on `ttb1` (`ttiom.qw4` `csw/015-QW4-PERF.GDN-WIRE` commit `37165795` on `main@de993629`, `tt-metalium` `0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`, `RelWithDebInfo`, `qwen4-35b-a3b-mxfp4.gguf` and `qwen4-35b-a3b-mxfp4-mtp.gguf`, 1 Session unless noted, greedy, `bfp8_b` KV, `--cores 16 --cap-gib default`, default `qwen4.gdn_fuse=proj,gates,norm` with persistent L1 `WIDTH_SHARDED` `normed_` handoff into `out_mm_.run_sharded` against split `qwen4.gdn_fuse=""` and `REBASELINE` `1d6e48f8` / `85a1d0bb`).

#### Per-part Change Classes and accuracy evidence

| Part | Class | `kv_identity` | Evidence |
|:--|:--|:--|:--|
| `proj` | **Reordered** vs `""` (Exact vs `ds::Linear`) | Included (`gdn_fuse=…`) | `ops::gdn_proj` (`in0_block_w = 0`, `HiFi4`, `GdnVariant::A` only): 0-diff vs `""` on `z`, `a`, `b`; 83/131,072 1-ULP bf16 diffs (`max_abs = 0.03125`) on `qkv` even at `in0_block_w = 64` because interleaved `ttnn::matmul` uses `packer_l1_acc` K-chunking whereas `gdn_proj` accumulates continuously in FP32 Dest. Passes `qwen4_gdn_stage` & `qwen4_gdn_full` golden bounds |
| `gates` | **Exact** | Omitted | `ops::GdnGates` inside `ops::gdn_step`: 0 differing bits vs `""` across all 7 shared points and both states in `qwen4_gdn_stage`; bitwise equal (`mean KL 0.000000`, `agreement 1.0000`) on 8K 256-token `drift` vs pre-change `main@de993629`; bitwise identical `tokens_sha256` to `""` on both `needles-262144-s1` and `needles-524288-s1` |
| `norm` | **Reordered** | Included (`gdn_fuse=…`) | `ops::GdnNorm` (`SplitCol`, FP32 SFPU) into persistent L1 `WIDTH_SHARDED` `normed_` (32 KiB/core on 8 cores) → `out_mm_.run_sharded`: 3.3× closer to golden `gdn.normed` than `sigmoid_gated_rms_norm`; zero L1 CB clashes alongside `FusedGrScratch`, `QSA`, and `head` across `qwen4_verify_window` (607/607), `qwen4_gdn_full`, `qwen4_layers_full` (`TT_METAL_TRACE_ALLOC_TRACKING=1`, 18/18; `l1 free decode` mean KL `0.8356` vs `GR-GATE`'s `0.8903`), and `TT_METAL_WATCHER=1 qwen4_gdn_stage` (12/12, 491/491) |

- **Bitwise fallback & Exact-only (`ttiom-eval drift`, 8K, 256 tokens vs pre-change `main@de993629`, `reproducible=true`):** both `qwen4.gdn_fuse=""` (`29.83` vs `29.85 tok/s`) and `qwen4.gdn_fuse=gates` (`30.03 tok/s`) are **`bitwise equal True`** (`mean KL 0.000000`, `agreement 1.0000`, `first difference none`, `rows equal True`).
- **Speculative identity (`ttiom-eval spec-identity --contexts 8192,32768,131072 --spec 3`, default `proj,gates,norm`):** **`IDENTICAL=9`**, `DIFFERENT-after-near-tie=0`, `DIFFERENT=0`.
- **Reduced Long Gate (`ttiom-eval longgate --level reduced --class reordered --baseline /v/data1/ttiom/longgate/baseline/9fc39965225d-e64ad2bb`, default `proj,gates,norm`):** **11 / 13** non-chain rules PASS (`reordered.a` 8K KL `[-0.01626, +0.00842]`, top1 `[-0.02734, +0.00001]`, conf_top1 `[-0.01986, +0.00693]`; 263K KL `[-0.00065, +0.00083]`, top1 `[-0.00782, +0.00391]`, conf_top1 `[-0.00216, +0.00212]`; `reordered.b` 256K drift KL `0.002853 ≤ 0.014338` vs `GR-GATE`'s `0.002822`; `reordered.d` 256K agentic schema `100.0%`, tool/arg match `0.0 pp`; `reordered.e` 128K & 256K `qsa_self_check = true`, GDN max `recurrent_rel_frob = 0.1258`) and **16 / 16** direct needle facts pass.
- **5-way check (c) bisect (`needles-262144-s1` and `needles-524288-s1`; Round 1 Q1 a waiver):** Both prompts execute 100% of prefill (`249,276` = 122 chunks; `499,403` = 244 chunks) in `GdnChunk` (`R = 2048`), which is bitwise identical across all settings (`qkv_mm_` unshards to interleaved at `R > 32`). On `500k_s1`, both independent higher-precision Reordered parts (`proj` alone and `norm` alone) flip the identical decode token 8 (`"recall the keys"` → `"recall the values"`), steering single-seed greedy `<think>` onto a trajectory that recalls all 8 direct facts but misses 2-hop chains (the pre-GR baseline itself retrieves only 10/18 chains across `s1..s3`, failing chains on `256k_s2`, `384k_s2`, `384k_s3`, `500k_s3`). Per Round 1 Q1 a, single-seed `s1` greedy 2-hop chain flips in `reordered.c` are waived as non-blocking and default stays `proj,gates,norm`:

| `qwen4.gdn_fuse` | `256k_s1` (facts / chains / toks) | `500k_s1` (facts / chains / toks) | First diff vs `""` |
|:--|:--|:--|:--|
| `""` (control) | 8/8, **2/2** (1,159) | 8/8, **2/2** (1,146) | — |
| `gates` (Exact) | 8/8, **2/2** (1,159) | 8/8, **2/2** (1,146) | **0 diffs** (identical `tokens_sha256`) |
| `proj,gates` | 8/8, **2/2** (1,509) | 8/8, **0/2** (8,410, forced close) | tok 513 / **tok 8** (`values` vs `keys`) |
| `gates,norm` | 8/8, **1/2** (1,341) | 8/8, **1/2** (8,333, forced close) | tok 10 / **tok 8** (`values` vs `keys`) |
| `proj,gates,norm` | 8/8, **1/2** (1,141) | 8/8, **0/2** (2,267) | tok 44 / **tok 8** (`values` vs `keys`) |

#### 8K `P1` GDN stage profile (`segment_profile_qwen4 --mode step --context 131072 --position 8192 --position-fill jump` + `stage_table`)

| `qwen4.gdn_fuse` | GDN Ops | GDN Device ms | GDN Gap ms | GDN Total ms | Δ GDN Total ms | Step Σ ms (Total ops) | Profiler-off step wall |
|:--|--:|--:|--:|--:|--:|--:|--:|
| `""` (split) | 420 | 7.713 | 0.149 | 7.862 | — | 35.155 (3,319) | 33.452 ms |
| `proj` | 300 | 6.510 | 0.250 | 6.760 | −1.102 ms | — | — |
| `gates` | 300 | 7.461 | 0.185 | 7.646 | −0.216 ms | — | — |
| `norm` | 360 | 7.265 | 0.251 | 7.515 | −0.347 ms | — | — |
| **`proj,gates,norm`** | **120** (4/layer) | **5.740** | **0.368** | **6.108** | **−1.754 ms** (−1.973 dev) | **33.431** (3,019) | **31.866 ms** (−1.586 ms) |

- Clears the `≥ 1.7 ms/step` GDN cut bar (`−1.754 ms` total incl. gaps, `−1.973 ms` device); `dense traces`: `156.9 MiB / 256.0 MiB`.

#### Cold `abba` speed (`ttiom-eval abba --kind speed --rounds 3 --cold`, `ttb1`, `--spec 0`, 1 Session)

| Context / Prompt | Arm A (`""`) decode med / rate | Arm B (`proj,gates,norm`) decode med / rate | `decode_tok_s_median` gain (noise, `beyond_noise`) | `decode_tok_s_rate` gain (noise, `beyond_noise`) | Prefill A / B (gain, noise) |
|:--|:--|:--|:--|:--|:--|
| **8K** (131,072 / 8,192) | 29.66 / 29.65 tok/s (29.63–29.67) | **31.06 / 31.05 tok/s** (31.01–31.07) | **+4.73%** (`0.12%`, **`true`**) | **+4.64%** (`0.14%`, **`true`**) | 2,039.0 / 2,028.7 tok/s (**−0.50%**, `0.10%`) |
| **256K filled** (`fill-260096`) | 26.91 / 26.90 tok/s (26.90–26.91) | **28.05 / 28.05 tok/s** (28.05–28.06) | **+4.27%** (`0.06%`, **`true`**) | **+4.29%** (`0.11%`, **`true`**) | 1,851.2 / 1,835.8 tok/s (**−0.81%**, `0.05%`) |

- Every run of both `abba` tables ran at `100.0%` Hot, `0.00 ms` stall; 8K TTFT `4.02 → 4.04 s` (`+0.50%`), 256K TTFT `140.50 → 141.68 s` (`+0.84%`), both well within `≤ 2%`.

#### Non-regression (`ttb1`, median of 3 runs) and 512K 1,000-token residency

| Workload | `REBASELINE` (`1d6e48f8`) | Split (`qwen4.gdn_fuse=""`) | Default (`proj,gates,norm`) | Δ vs `""` | Δ vs `REBASELINE` | `trace_used` |
|:--|:--|--:|--:|--:|--:|--:|
| **8K `--spec 0`** (`abba`) | 22.64 tok/s (prefill 1,853.1) | 29.66 tok/s (2,039.0) | **31.06 tok/s** (2,028.7) | **+4.73%** (−0.50% prefill) | **+37.2%** (+9.5% prefill) | 165.5 / 256 MiB |
| **256K `--spec 0`** (`abba`) | 21.00 tok/s (prefill 1,712.4) | 26.91 tok/s (1,851.2) | **28.05 tok/s** (1,835.8) | **+4.27%** (−0.81% prefill) | **+33.6%** (+7.2% prefill) | 165.5 / 256 MiB |
| **8K `--spec 3`** (`M_MTP`) | 37.20 tok/s (prefill 1,852.2) | 47.76 tok/s (2,028.2, accept 2.60) | **50.72 tok/s** (2,019.0, accept 2.67) | **+6.20%** (−0.45% prefill) | **+36.3%** (+9.0% prefill) | 169.1 / 256 MiB |
| **`batch-speed` 2S** (`--spec 0`) | 39.07 tok/s (TTFT 1.17 s) | 52.33 tok/s (TTFT 1.0 s) | **54.34 tok/s** (54.23–54.36, TTFT 1.0 s) | **+3.84%** (TTFT 0%) | **+39.1%** (TTFT −14.5%) | 165.5 / 256 MiB |
| **`batch-speed` 4S** (`--spec 0`) | 65.50 tok/s (TTFT 2.02 s) | 83.40 tok/s (TTFT 1.8 s) | **86.96 tok/s** (86.06–86.96, TTFT 1.8 s) | **+4.27%** (TTFT 0%) | **+32.8%** (TTFT −10.9%) | 165.5 / 256 MiB |
| **512K 1,000-tok residency** | 19.47 tok/s (`free_dram` 3,345.0 MiB) | — (`GR-GATE`: 24.53 tok/s, 3,702.1 MiB) | **25.48 tok/s** (`prefill` 1,559.0, `free_dram` **3,704.1 MiB** contiguous) | — | **+30.9%** (+359.1 MiB) | 165.5 / 256 MiB |

- **512K residency details (`context_length=524288`, `fill-522240.prompt.json`, `reproducible=true`, 1,000 decode tokens):** `weights = 4,540.0 MiB`, `cache_slots = 10,240`, `resident_experts = 10,240`, `resident_layers = 40.0` (`min = 40`), `319,680` Hot / `0` Host / `0` Offline picks (`100.0%` Hot), `0` promotions (`ssd_promotion_bytes = 0`), `0` evictions, `0` promotion failures, `0` errors, `free_dram = largest_free_dram_block = 3,704.1 MiB`.
- **Commands (`ttb1`):**
  ```sh
  # Stage profile (repeat with --gdn-fuse none|proj|gates|norm|proj,gates,norm; twin with --profiler off)
  TTIOM_MODEL="$M" scripts/device-run --device --ram --timeout 900 -- \
    build/test/perf/segment_profile_qwen4 --model "$M" --mode step --segments all \
    --context 131072 --position 8192 --position-fill jump --gdn-fuse proj,gates,norm --out "$OUT"
  uv run --project python python -m ttiom.perf.segment_report "$OUT"
  uv run --project python python -m ttiom.perf.stage_table "$OUT"
  # Cold ABBA (8K; 256K adds --set context_length=262144 and --{a,b}-arg="--ids=$TTIOM_DATA_DIR/eval/fills/fill-260096.prompt.json")
  uv run --project python ttiom-eval abba --kind speed --rounds 3 --cold \
    --model "$M" --spec 0 --cores 16 --cap-gib default --timeout 1350 \
    --a qwen4.gdn_fuse= --b qwen4.gdn_fuse=proj,gates,norm --out "$OUT"
  # Reduced Long Gate (reordered) & spec-identity
  uv run --project python ttiom-eval longgate --level reduced --class reordered --jobs 1 \
    --model "$M" --baseline /v/data1/ttiom/longgate/baseline/9fc39965225d-e64ad2bb \
    --set qwen4.gdn_fuse=proj,gates,norm --out "$OUT"
  uv run --project python ttiom-eval spec-identity --contexts 8192,32768,131072 \
    --model "$M_MTP" --spec 3 --set qwen4.gdn_fuse=proj,gates,norm --out "$OUT"
  ```

### Fused QSA (`015-QW4-PERF/QSA`)

Closing verification (`docs/perf/exp/261222-QSA-SWEEP.md`) measured `2026-12-22` (Round 2) and `2026-12-23` (Round 3 rework on `ttb1` at rebased `c2fe9b58` over `main@caac4cae`, after `QSA-CONSTANT-FILL` `c5bdf6b5`, `LONGGATE-NEEDLES-500K-S1` `9becfad3`, and `STREAM-MIXERS` `76dc5d03`). Settings: `qwen4-35b-a3b-mxfp4.gguf`, `--spec 0`, 1 Session, greedy, `qwen4.kv_format=bfp8_b`, `qwen4.qsa.fused=true` (new default), `qwen4.qsa.score_fp32=false`, `--cores 16 --cap-gib default`. Baselines: `261217-REBASELINE.md` (`85a1d0bb`) and Long Gate `9fc39965225d-e64ad2bb`.

#### Stage profiles and per-op QSA split (`ttb1`, `segment_profile_qwen4 --mode step --qsa-fused`)

Each run's `config.json` recorded effective `qsa_fused=true`, `qsa_score_fp32=false`. `ttiom.perf.qsa_constant_fill` attributes all 80 QSA stage ops (8 ops/layer in `U_rest`, with `o_proj` as 1 `DenseStreamDeviceOperation`) and reconciles to `stage_table` QSA total within `≤ 0.001 ms`.

| Group (ops) | REBASELINE P1 / P2 / P3 (ms) | Post-QSA P1 (8K) | Post-QSA P2 (256K) | Post-QSA P3 (500K) |
|:--|--:|--:|--:|--:|
| **GR** (242) | 14.066 / 14.069 / 14.068 | 3.964 | 3.965 | 3.966 |
| **MoE** (600) | 12.475 / 12.454 / 12.466 | 7.144 | 7.142 | 7.144 |
| **GDN** (90) | 8.018 / 8.017 / 8.018 | 6.221 | 6.223 | 6.224 |
| **QSA** (80) | **7.125 / 10.561 / 14.135** | **3.952** | **4.700** | **5.434** |
| **head** (1) | 2.524 / 2.520 / 2.521 | 2.147 | 2.155 | 2.155 |
| **other** (52) | 1.824 / 1.821 / 1.822 | 0.537 | 0.537 | 0.538 |
| **Σ device + Σ gap** (1,065) | 46.033 / 49.442 / 53.029 | **23.965** | **24.722** | **25.460** |

- **QSA cut vs REBASELINE:** P1 `3.952 ms` vs `7.125 ms` (**−3.173 ms, −44.5%**, ≤ `4.625`; real 8K prefill `4.076 ms` also ≤ `4.625`); P2 `4.700 ms` vs `10.561 ms` (**−5.861 ms, −55.5%**, ≤ `8.061`); P3 `5.434 ms` vs `14.135 ms` (**−8.701 ms, −61.6%**, ≤ `10.635`). Radix top-512 at 500K (with `rank_bf16` from `LONGGATE-NEEDLES-500K-S1`): `QsaTopkDeviceOperation` `2.139 ms` across 10 layers = **`0.214 ms/layer`** (≤ `0.4 ms/layer`).
- Non-QSA stage deltas vs REBASELINE come from the other `015-QW4-PERF` work now on `main` (GR, GDN, HEAD, MoE, `STREAM-MIXERS` landings); the QSA comparison is the 10-layer QSA stage total.

| QSA op (×10 layers, ms) | 8K P1 | 256K P2 | 500K P3 |
|:--|--:|--:|--:|
| `qsa_proj` (1/layer) | 0.848 | 0.849 | 0.848 |
| `qsa_prep` (1) | 0.167 | 0.166 | 0.166 |
| `qsa_index_prep` (1) | 0.093 | 0.093 | 0.093 |
| `qsa_scan` (1) | 0.066 | 0.354 | 0.645 |
| `qsa_topk` (1) | 1.234 | 1.696 | 2.139 |
| `qsa_attention_groups` (1) | 0.647 | 0.646 | 0.648 |
| `qsa_out_gate` (1) | 0.047 | 0.047 | 0.047 |
| `o_proj` (`DenseStream`, 1) | 0.382 | 0.382 | 0.382 |
| inter-op gaps | 0.468 | 0.466 | 0.467 |
| **QSA total** | **3.952** | **4.700** | **5.434** |

#### Constant-fill scaling (8K real prefill, `--position 8192`, ABBAAB campaign)

| Arm (median of 3) | `context_length` | QSA total (ms) | QSA device (ms) | QSA gap (ms) | Δ vs 16K |
|:--|--:|--:|--:|--:|--:|
| `A` (`A1/A2/A3`) | 16,384 | 4.076 | 3.608 | 0.468 | — |
| `B` (`B1/B2/B3`) | 524,288 | 4.081 | 3.613 | 0.468 | **+0.005 ms (+0.131%) — PASS** |

Verified via `uv run --project python python -m ttiom.perf.qsa_constant_fill` (exit `0`, bound ≤ 3%, 80/80 QSA ops attributed and reconciled to `stage_table` within `≤ 0.001 ms`).

#### 512K residency and trace region

- `context_length=524288`, prompt `fill-522240.prompt.json` (522,240 tokens), `max_tokens=1000`, `spec=0`, `qwen4.kv_format=bfp8_b`: `completion_tokens=1000`, `decode_tok_s=38.44`, `prefill_tok_s=1574.4`; `cache_slots=10240`, `resident_experts=10240`, `resident_layers=40.0` (`min 40`) in both prefill and decode; `hot_picks=routed_picks` (prefill `167,116,800`, decode `319,680`), `host_picks=0`, `offline_picks=0`, `evictions=0`, `promotion_failures=0`, `replays=80,919` (`81/step`). The `promotions=10240` are the startup initial placement loads (`promotion_bytes=17,112,760,320 B`, `cache_loaded` at `t=15.95 s`, `4,066 ms` upload; completed before the request was sent); no placement changes during the request.
- Device memory: `weights 4530.0 MiB`, `kv 5680.9 MiB`, `hook moe 16739.2 MiB`, `activations 1608.8 MiB`, `free_dram 3787.7 MiB`, `trace_region 256.0 MiB`. Dense traces: 82 segments, total `8,134,656 B (7.8 MiB)`, largest `A_1 499,712 B`; vs REBASELINE `trace_used 175.6 MiB` (of `256.0 MiB`) and EXP-QSA-DEPTH allocated `165.47 MiB` (different definitions: per-segment captured bytes here vs backend `device_memory.trace_used`/allocated).

#### Quality and fallback

- Unfused fallback (`qwen4.qsa.fused=false`) vs pre-SWEEP tip `10135ad5`: `ttiom-eval drift` 8K/256 tokens `bitwise equal True`, `mean KL 0.000000`, `agreement 1.0000`, `first difference none`, `rows equal True`.
- Fused default: `qwen4_qsa_fused` (`qwen4_qsa_fused_long`) PASS; 8K 256-step long suite: `L3_non_tie_min=0.998047` (≥ 99.8%), all-layer `mean=0.958359` (≥ 95%), `min=0.820312` (≥ 80%), `worst_max_abs=1.26264` (≤ 1.50), `worst_cos=0.992226` (≥ 0.99), 100% `verify_topk_exact_set`, within-mode Restore Points bitwise (`30,734` assertions passed).
- Reduced Reordered Long Gate (`ttiom-eval longgate --level reduced --class reordered --jobs 1`, actual default `qwen4.qsa.fused=true`, `qwen4.qsa.score_fp32=false`): **PASS** (`13/13` budget rules, `256k_s1` 8/8 facts + 2/2 chains, `500k_s1` 8/8 facts `reordered.c.smoke_500k_needles=0`, check (e) `qsa_self_check_pass=true` at 128k and 256k).
- `qwen4_qsa_state` synthetic top-k (rank-512 ties, masked/sentinels, Exit 3,521, threshold) and `qwen4_qsa_long` Basalt dispatch-threshold tests (2,051/2,052, mixed-session, last partial page, `qsa_select_dispatch_stats`) PASS.

#### Speed, A/B crossover and non-regression

Measured on `776a9e67` (hosts allocated per the user's `beha`/`ttb1` distribution; `--spec 0`, 1 Session, greedy, `qwen4.kv_format=bfp8_b`, `--cores 16 --cap-gib default`). `S2` is cold (three retried single-run windows; the non-cold three-run set agreed: `39.61 / 1862.0 / 139.70 s`). `S3` was run without `--cold` because concurrent-agent jobs and a fullcheck watcher held the quiet-host gate for over 30 min; its three runs were tight (`prefill` 1,575.1 all three, `decode` 38.51–38.52) and machine load/io were low; a cold `S3` cross-check run gave `prefill 1,574.7`, `decode 38.51` median (`rate 38.48`), matching the non-cold set. All other rows are `--cold`, median of 3 runs.

| Workload | Host | REBASELINE decode / prefill / TTFT | Post-QSA decode (range) / prefill / TTFT | Δ decode / prefill / TTFT |
|:--|:--|:--|:--|:--|
| **S1** 8K `--spec 0` | `beha` cold | 22.64 tok/s / 1,853.1 / 4.42 s | **40.79** (40.79–40.85) / **1,984.5** / **4.14 s** | **+80.2%** / +7.1% / −6.3% |
| **S2** 256K `--spec 0` | `ttb1` cold | 21.00 tok/s / 1,712.4 / 151.89 s | **39.60** (39.46–39.63) / **1,861.3** / **139.75 s** | **+88.6%** / +8.7% / −8.0% |
| **S3** 500K `--spec 0` | `ttb1` non-cold | 19.47 tok/s / 1,463.5 / 356.84 s | **38.51** (38.51–38.52) / **1,575.1** / **331.57 s** | **+97.8%** / +7.6% / −7.1% |
| **N1** 8K `--spec 3` | `beha` cold | 37.20 tok/s / 1,852.2 / 4.42 s | **59.43** (59.42–59.44) / **1,976.6** / **4.17 s** | **+59.8%** / +6.7% / −5.7% |
| **N2 (2S)** `batch-speed` | `beha` cold | 39.07 tok/s / TTFT 1.17 s | **71.82** / TTFT **1.019 s** | **+83.8%** / −12.9% |
| **N2 (4S)** `batch-speed` | `beha` cold | 65.50 tok/s / TTFT 2.02 s | **107.02** / TTFT **1.751 s** | **+63.4%** / −13.3% |

**8K A/B crossover (`ttiom-eval abba --kind speed --rounds 1` × 3 rounds, `beha`, `--cold`, same `build/ttiom` at `776a9e67`):**

| Metric | Arm A (`qwen4.qsa.fused=false`) | Arm B (default `true`) | 3-round gain | Same-arm noise | Beyond noise |
|:--|--:|--:|--:|--:|:--|
| `decode_tok_s_median` | 35.416–35.471 (35.44 / 35.46 / 35.47) | 40.775–40.852 (40.81 / 40.82 / 40.85) | **+15.16%** | 0.165% | **true** |
| `decode_tok_s_rate` | 35.415–35.453 | 40.736–40.781 | **+15.04%** | 0.110% | **true** |
| `prefill_tok_s` | 1,955.31–1,959.72 | 1,966.54–1,981.55 | +1.07% | 0.504% | **true** |

**Quickcheck (`TTIOM_MODEL` unset, default settings):** `scripts/quickcheck` **PASS** on `ttb1` at Round 3 rebased head `c2fe9b58` (`234 tests`; build `0 s`, host tests `125 s`, device lock wait `0 s`, device tests `109 s`, total `240 s` ≤ 600 s budget; writes `450.6 MiB` ≤ `1024 MiB`, logs `61.2 MiB` ≤ `256 MiB`). `scripts/check-style`: **PASS** (`All checks passed! 282 files already formatted`).

**Commands:**
```sh
M=/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf
M_MTP=/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4-mtp.gguf
OUT=$TTIOM_TMP_DIR/qsa-sweep
# Segment profiles P1/P2/P3 (ttb1)
TTIOM_MODEL="$M" TTIOM_SEGMENT_PROFILE_ARGS="--mode step --qsa-fused --context 131072 --position 8192 --position-fill jump --out $OUT/P1" \
  scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^segment_profile_qwen4$' -V
# P2: --context 262144 --position 258048; P3: --context 524288 --position 520192
uv run --project python python -m ttiom.perf.segment_report "$OUT/P1" --top 25
uv run --project python python -m ttiom.perf.stage_table "$OUT/P1" --json > "$OUT/P1/stage_table.json"
# Constant-fill scaling (ttb1, real 8K prefill ABBAAB: A=16384, B=524288) and per-op attribution
# Run A1, B1, B2, A2, A3, B3 with --mode step --qsa-fused --position 8192 --position-fill prefill (--context 16384 for A, 524288 for B)
uv run --project python python -m ttiom.perf.qsa_constant_fill \
  "$OUT/const/A1" "$OUT/const/B1" "$OUT/const/B2" "$OUT/const/A2" "$OUT/const/A3" "$OUT/const/B3"
# Speed / batch speed
uv run --project python ttiom-eval speed --model "$M" --spec 0 --cold --runs 3 --cores 16 --cap-gib default --timeout 1350 --out "$OUT/S1"
uv run --project python ttiom-eval speed --model "$M_MTP" --spec 3 --cold --runs 3 --cores 16 --cap-gib default --timeout 1350 --out "$OUT/N1"
uv run --project python ttiom-eval batch-speed --model "$M" --spec 0 --sessions 2,4 --cold --cores 16 --cap-gib default --timeout 1350 --out "$OUT/N2"
uv run --project python ttiom-eval speed --model "$M" --spec 0 --cold --runs 3 --cores 16 --cap-gib default --timeout 1350 \
  --set context_length=262144 --ids "$TTIOM_DATA_DIR/eval/fills/fill-260096.prompt.json" --out "$OUT/S2"
uv run --project python ttiom-eval speed --model "$M" --spec 0 --runs 3 --cores 16 --cap-gib default --timeout 1350 \
  --set context_length=524288 --ids "$TTIOM_DATA_DIR/eval/fills/fill-522240.prompt.json" --out "$OUT/S3"
# 8K A/B crossover was run as three single rounds of --rounds 1 (host windows under concurrent-agent load)
uv run --project python ttiom-eval abba --kind speed --rounds 1 --cold --model "$M" --spec 0 --cores 16 --cap-gib default --timeout 1350 \
  --a qwen4.qsa.fused=false --b qwen4.qsa.fused=true --out "$OUT/abba-8k-final-r1"
```

### Fast-path & Fused MoE (`015-QW4-PERF/MOE`)

Closing verification (`docs/perf/exp/261223-MOE-GATE.md`) measured `2026-12-23` on `ttb1` (`P1`, `S1`, `N1` at `ttiom.qw4@bf68c7fd`) and `beha` (paired `ABBA`, `S2`, `S3`, `N2`, paired `U1`/`U2`, 512K 1,000-token residency, and reduced Reordered Long Gate at `ttiom.qw4@b4a36b8f`; `bf68c7fd..b4a36b8f` adds opt-in `COMPACT-DENSE` and test-only fixes with zero default decode change). Settings: `qwen4-35b-a3b-mxfp4.gguf` (and `qwen4-35b-a3b-mxfp4-mtp.gguf` for `N1`, Unsloth `UD-Q4_K_XL` for `U1`/`U2`), `--spec 0`, 1 Session, greedy, `qwen4.kv_format=bfp8_b`, all defaults on (`moe.fast_path=true`, `moe.fused_experts=true`, `qwen4.router.fused=true`, `qwen4.shared_expert.layout=concurrent`), `--cores 16 --cap-gib default` (`--cap-gib 46` for `U1`/`U2`). Baselines: `261217-REBASELINE.md` (`85a1d0bb`) and Long Gate `9fc39965225d-e64ad2bb`.

#### Post-MoE 8K `P1` stage table (`ttb1`, `segment_profile_qwen4 --mode step --context 131072 --position 8192 --position-fill jump`)

| Stage / Group | `REBASELINE` Ops | `REBASELINE` Total ms | Post-MoE Ops | Post-MoE Device ms | Post-MoE Gap ms | Post-MoE Total ms (Share) | Δ Total ms |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **MoE** (`router` + `moe_hot`, incl. concurrent `shared_expert`) | 1,320 | 12.475 (27.1%) | **160** | **4.757** | **0.540** | **5.297** (20.6%) | **−7.178 ms (−57.5%)** |
| &nbsp;&nbsp;`router` (`RouterProj` + `RouteTopk`) | 240 | 2.198 | 80 | 1.000 | 0.189 | 1.190 (4.6%) | −1.008 ms |
| &nbsp;&nbsp;`moe_hot` (`ExpertGateUp` + `ExpertDownWithShared`) | 640 | 6.547 | 80 | 3.756 | 0.350 | 4.107 (16.0%) | −2.440 ms |
| &nbsp;&nbsp;`shared_expert` (folded into `ExpertDownWithShared`) | 440 | 3.730 | **0** | 0.000 | 0.000 | **0.000** (0.0%) | −3.730 ms |
| **GR** | 1,520 | 14.066 (30.6%) | 242 | 3.460 | 0.506 | 3.966 (15.5%) | −10.100 ms |
| **GDN** (`gdn`) | 420 | 8.018 (17.4%) | 90 | 5.744 | 0.654 | 6.398 (24.9%) | −1.620 ms |
| **QSA** (`qsa`) | 1,210 | 7.125 (15.5%) | 1,190 | 6.007 | 1.299 | 7.306 (28.5%) | +0.181 ms |
| **head** (`head`) | 17 | 2.524 (5.5%) | 1 | 2.130 | 0.016 | 2.146 (8.4%) | −0.378 ms |
| **other** (`engram`, `final_mix`, `embed`, `demb`, `dpos`; `moe_combine` eliminated) | 215 | 1.824 (4.0%) | 52 | 0.512 | 0.033 | 0.544 (2.1%) | −1.280 ms |
| **Σ device + Σ gap** | **4,702** | **46.033** | **1,735** | **22.610** | **3.047** | **25.657** | **−20.376 ms (−44.3%)** |
| **Profiler-off step wall** | — | 44.124 ms | — | — | — | **24.399 ms** | **−19.725 ms (−44.7%)** |

- Meets MoE stage thresholds (device `4.757 ms ≤ 4.9 ms`, total incl. gaps `5.297 ms ≤ 5.4 ms`; `−8.139 ms` combined with eliminated `moe_combine` `0.961 → 0.000 ms`).

#### Per-depth decode tok/s, paired `ABBA`, `UD-Q4_K_XL`, and non-regression (median of 3 cold runs)

| Workload | Host | `REBASELINE` (`85a1d0bb`) | Post-MoE Decode (range) | Δ Decode | Post-MoE Prefill / TTFT | `fast_layers` / `replays` / `readbacks` |
|:--|:--|--:|:--|--:|:--|:--|
| **S1** (8K, `--spec 0`) | `ttb1` | 22.64 tok/s | **47.57 tok/s** (p50 20.99 ms) | **+110.1%** | 2,052.1 / 3.99 s | `40.0` / `2.0` / `1.00` (520 B) |
| **S2** (256K, `--spec 0`) | `beha` | 21.00 tok/s | **45.02 tok/s** (45.02–45.04) | **+114.4%** | 1,813.4 / 143.43 s | `40.0` / `2.0` / `1.00` (520 B) |
| **S3** (500K, `--spec 0`) | `beha` | 19.47 tok/s | **44.55 tok/s** (44.50–44.65) | **+128.8%** | 1,565.6 / 333.57 s | `40.0` / `2.0` / `1.00` (520 B) |
| **ABBA 8K** (`85a1d0bb` vs `b4a36b8f`, 2 rounds) | `beha` | 22.60 tok/s | **47.52 tok/s** | **+110.3%** (noise 0.06%, `beyond_noise: true`) | 1,973.3 (+10.1%) | `40.0` / `2.0` / `1.00` |
| **U1** (`UD-Q4_K_XL` 8K, `--cap-gib 46`) | `beha` | 19.28 tok/s *(paired)* / 19.34 *(ttb1)* | **27.70 tok/s** (27.69–27.70) | **+43.7%** *(paired)* | 812.3 / 10.09 s | `0.0` / `81.0` / `41.00` |
| **U2** (`UD-Q4_K_XL` 256K, `--cap-gib 46`) | `beha` | 17.92 tok/s *(paired)* / 17.95 *(ttb1)* | **26.97 tok/s** (26.95–26.99) | **+50.5%** *(paired)* | 825.7 / 315.02 s | `0.0` / `81.0` / `41.00` |
| **N1** (8K, `--spec 3`, `M_MTP`) | `ttb1` | 37.20 tok/s | **61.78 tok/s** (accept 2.60) | **+66.1%** | 2,042.1 / 4.01 s | `40.0` / `49.53` / `1.01` |
| **N2 (2S)** (`batch-speed`, `--spec 0`) | `beha` | 39.07 tok/s | **81.43 tok/s** (81.41–81.51) | **+108.4%** | — / 1.0 s (−14.5%) | — |
| **N2 (4S)** (`batch-speed`, `--spec 0`) | `beha` | 65.50 tok/s | **117.48 tok/s** (117.42–117.50) | **+79.4%** | — / 1.8 s (−10.9%) | — |

- **512K residency & trace headroom (`beha`, `context_length=524288`, `fill-522240.prompt.json`, 1,000 decode tokens, default `tiered` policy, `bfp8_b` KV):** `completion_tokens = 1,000`, `44.48 tok/s`, `cache_slots = 10,240`, `resident_experts = 10,240`, `resident_layers = 40.0` (`min = 40`), `fast_layers = 40.0`, `167,436,480 / 167,436,480` Hot (`100.0%`), `0` evictions, `0` promotion failures, `0` post-load placement changes, `trace_used = 27.8 MiB` (of `256.0 MiB`), and **`2,811.6 MiB`** contiguous `free_dram` headroom (`39.3 MiB` trace at `--spec 3` on `ttb1`; `33.7 MiB` at `512K + --spec 3` in `qwen4_fast_path_512k_spec3`).
- **Quality & fallback:** Exact-only 256-token greedy drift (`moe.fast_path=true` vs `false`, Reordered toggles off) is bitwise identical (`mean KL 0.000000`, `agreement 1.0000`) at 8K and 256K (`beha`). With all defaults on, `ttiom-eval longgate --level reduced --class reordered` passes **13 / 13** budget rules on `beha`. Post-request `UsageProfile` (`82,048 B`) and per-Session counters over 1,000 tokens are byte-identical between `moe.fast_path=true` and `false`. `ttiom-eval spec-identity` (`9/9 IDENTICAL`), `ttiom-eval repro` (`identical`), and `moe.reproducible_tier=host` (`fast_layers = 0.0`) all pass.

### Fused Engram (`015-QW4-PERF/OVERLAP/ENGRAM-WIRE`)

Measured `2026-12-24` on `ttb1` (`ttiom.qw4` rebased onto `main@d645d1e1e1bd` with `live_fast` restored, `RelWithDebInfo`, `qwen4-35b-a3b-mxfp4.gguf`, `--spec 0`, 1 Session, greedy, `qwen4.kv_format=bfp8_b`, default `qwen4.engram_fused=true`, `--cores 16 --cap-gib default`). Paired `[2048, 10240]` projection `ple.kv_proj.weight` loads in place (`+0 B` weight growth, protected `"engram"` family stays `BFLOAT16`) and feeds `ttiom::ops::engram_add` with `live_rows_table = tables.tensor("live_rows")` at `R == 32` (`live_fast` band-0 decode path, bitwise Prompt Cache parity via `015-QW4-PERF/OVERLAP/ENGRAM-ADD-PARITY`).

#### 8K `P1` stage table (`segment_profile_qwen4 --mode step --segments all --context 131072 --position 8192 --position-fill jump`)

| Stage / Group | Before (`Post-MoE` `bf68c7fd`) | After (`ENGRAM-WIRE` + `live_fast`) | Δ |
|:--|:--|:--|:--|
| **`engram`** (inside `other`) | ~40 ops, ~0.453 ms | **3 ops, 0.166 ms device / 0.006 ms gap / 0.172 ms total** (0.7% share) | **−0.281 ms (−62%)**, −37 ops |
| **`other`** total | 52 ops, 0.512 ms dev / 0.033 ms gap / 0.544 ms | **15 ops, 0.234 ms dev / 0.021 ms gap / 0.255 ms** (1.0% share) | **−0.289 ms (−53%)**, −37 ops |
| **`U_L0`** (`U gdn (1)`) | — | **23 ops, 0.433 ms device / 0.038 ms gap / 0.471 ms total** | overlap window (`523.7 µs` in `model_qwen4_engram_overlap`) |
| **Whole step** | 1,735 ops, Σ 25.657 ms | **1,698 ops, Σ device 21.648 ms, Σ gap 2.801 ms, Σ total 24.450 ms** (profiled step wall 24.721 ms) | **−1.207 ms**, −37 ops |

#### Per-step `engram_wait` (warm & cold, 8K and 256K filled, `ttb1`, `--spec 0`, 3 runs)

Cold runs dropped the model's page cache with file-scoped `POSIX_FADV_DONTNEED` before each single-run `ttiom-eval speed` (same drop as `--cold`; prefill `engram_wait_ms` jumped from `0.004 ms` warm to `47.2–55.8 ms` cold at 8K and `203.3–217.5 ms` cold at 256K).

| Workload | Cache state | Decode tok/s (median) | Prefill `engram_wait_ms` (range) | Decode `engram_wait_p50_ms` (median; runs) | Decode `engram_wait_p99_ms` (median; runs) |
|:--|:--|--:|--:|:--|:--|
| **8K** (131,072 / 8,192) | Warm (3 runs; run 3 fully warm) | 47.89 | 48.94 (54.61 / 48.94 / 0.004) | **0.0543 ms** (`0.0543` / `0.0660` / `0.00098`) | **0.6142 ms** (`0.1264` / `0.6142` / `4.605`) |
| **8K** (131,072 / 8,192) | Cold (`POSIX_FADV_DONTNEED` × 3) | 48.01 | 51.44 (55.77 / 51.44 / 47.17) | **0.0913 ms** (`0.0674` / `0.0933` / `0.0913`) | **0.1470 ms** (`0.1378` / `0.2473` / `0.1470`) |
| **256K** (262,144 / 260,096) | Warm (3 runs; runs 2–3 warm) | 46.16 | 117.33 (253.65 / 117.33 / 18.62) | **0.00098 ms** (`0.0467` / `0.00098` / `0.00098`) | **0.0038 ms** (`1.255` / `0.00098` / `0.0038`) |
| **256K** (262,144 / 260,096) | Cold (`POSIX_FADV_DONTNEED` × 3) | 45.83 | 215.22 (215.22 / 203.34 / 217.54) | **0.0592 ms** (`0.0543` / `0.0592` / `0.0618`) | **0.1264 ms** (`0.1264` / `0.1291` / `0.1159`) |

- **Overlap & cold-pinning check:** Cold decode `engram_wait_p99_ms` median is **0.147 ms (147.0 µs)** at 8K (max across runs `247.3 µs`) and **0.126 ms (126.4 µs)** at 256K (max `129.1 µs`) — well below layer 0's device time (`433 µs` device / `471 µs` total in `segment_profile_qwen4`; `523.7 µs` in `model_qwen4_engram_overlap`). The cold-pinning follow-up threshold (cold p99 exceeding layer 0's device time on > 1% of steady-state steps) is **not triggered**.
- **Overlap model test (`model_qwen4_engram_overlap`):** wrapping `RowSource` with a `300 µs` delay (below layer 0's measured `523.7 µs` device time) kept 64-step median decode wall at `19.352 ms` vs `19.384 ms` undelayed (**−0.17%**, within 2%).
- **Quality & Prompt Cache:** `ttiom-eval longgate --level reduced --class reordered` **PASS** (**13 / 13** budget rules, `reordered.d.tool_arg_match_delta_pp = 0.0`, 100.0% Hot, `beha`); `qwen4_engine_cache_exact` **PASS** (`ttb1`); `qwen4.engram_fused=false` is bitwise identical to pre-change unfused path.

### In-op weight prefetch & combined `OVERLAP` closing (`015-QW4-PERF/OVERLAP/INOP-PREFETCH`)

Measured `2026-12-24` on `ttb1` (boundary table, kernel-zone `launch → first weight read`, `opbench`, 8K and 256K `abba` vs pre-`OVERLAP` `c54fc9b1`) and `beha` (Exact `quality`/`repro`/`spec-identity`, reduced Reordered Long Gate, 512K 1,000-token residency soak, `batch-speed`, `--spec 3`, and paired `UD-Q4_K_XL` 8K/256K). Settings: `RelWithDebInfo`, `tt-metal` `e2c005851b`, `qwen4-35b-a3b-mxfp4.gguf` (and `qwen4-35b-a3b-mxfp4-mtp.gguf` for `--spec 3`, Unsloth `UD-Q4_K_XL` for `U1`/`U2`), `--spec 0` unless noted, 1 Session, greedy, `qwen4.kv_format=bfp8_b`, `--cores 16 --cap-gib default` (`--cap-gib 48` on `ttb1` `abba`, `--cap-gib 46` on `UD-Q4_K_XL`). Pre-`OVERLAP` baseline: `c54fc9b1` (`015-QW4-PERF/MOE/MOE-GATE`, before `STEPTABLES`, `ENGRAM-WIRE`, and `INOP-PREFETCH`).

#### Post-GR/MOE/Engram/StepTables decode-step boundary table (8K and 256K, `ttb1`, `segment_profile_qwen4 --mode step --segments all --qsa-fused`)

Full decode step has **588 ops/step** (`U_L0` 23 ops + `U_rest` 565 ops) across **40 unique producer → consumer boundaries** (pre-prefetch `b8528b4d`: 8K Σ dev `19.803 ms`, Σ gap `1.913 ms`, Σ tot `21.716 ms`, profiler-off wall **`20.630 ms`**; 256K Σ dev `20.564 ms`, Σ gap `1.913 ms`, Σ tot `22.476 ms`, profiler-off wall **`21.515 ms`**). Weight-bearing boundaries and top activation-only boundaries are listed below; `launch → first weight read` is measured per op from `TT_METAL_DEVICE_PROFILER=1` kernel zones (`CHIP_FREQ = 1350 MHz`) on `ttb1`:

| Producer → Consumer (stage) | Calls / step | Launch → 1st weight tile (µs) | Exposed / step (µs) | Weight / DRAM bytes per call | 8K per-step total (µs) | 256K per-step total (µs) |
|:--|--:|--:|--:|--:|--:|--:|
| `GrUpMix` → `GdnProj` (`gdn`) | 30 | 0.03 | 0.9 | 50.6 MB | 3,583.7 | 3,582.8 |
| **`RouteTopk` → `ExpertGateUp` (`moe_hot`)** | **40** | **0.78 (NCRISC) / 1.28 (BRISC)** | **31.2–51.2** | **8.91 MB** | **2,219.0** | **2,217.3** |
| `GrUpMix` → `HeadTopk` (`head`) | 1 | 0.05 | <0.1 | 1,017.1 MB | 2,147.1 | 2,154.5 |
| **`ExpertGateUp` → `ExpertDownWithShared` (`moe_hot`)** | **40** | **0.04 (shared) / 0.77 (`ed_read_w`)** | **30.8** | **10.75 MB** | **1,878.9** | **1,879.6** |
| `GdnStep` → `DenseStream` (`gdn`) | 30 | 0.04 | 1.2 | 16.8 MB | 1,430.9 | 1,433.5 |
| **`GdnProj` → `GdnStep` (`gdn`)** | **30** | **9.03 (max 13.26)** | **270.9** | **4.19 MB state + 64 KB `conv_w`** | **1,262.4** | **1,260.8** |
| `QsaScan` → `QsaTopk` (`qsa`) | 10 | — *(no weights)* | — | 0 | 1,236.1 | 1,698.4 |
| `GrUpMix` → `QsaProj` (`qsa`) | 10 | 0.07 | 0.7 | 40.4 MB | 873.3 | 874.5 |
| `GrDown` → `GrUpMix` (`gr_read_attn` + `gr_read_ffn` + `final_mix`) | 81 | 0.04 | 3.2 | 4.19 MB | 1,389.5 | 1,389.3 |
| `QsaOutGate` → `DenseStream` (`qsa`) | 10 | 0.04 | 0.4 | 16.8 MB | 695.6 | 696.0 |
| `QsaTopk` → `QsaAttentionGroups` (`qsa`) | 10 | — *(KV cache)* | — | KV tiles | 676.1 | 675.9 |
| `GrUpMix` → `RouterProj` (`router`) | 40 | 0.03 | 1.2 | 1.18 MB | 667.0 | 667.7 |
| `GrWriteNorm` → `GrDown` (`gr_read_attn` + `gr_read_ffn` + `final_mix`) | 81 | 0.04 | 3.2 | 4.72 MB | 1,312.3 | 1,310.4 |
| **`ExpertDownWithShared` / `DenseStream` / `EngramAdd` / `Copy` → `GrWriteNorm` (`gr_write_*`, `gr_read_attn`)** | **82** | **1.77–1.95** | **152.3** | **16 KB `norm_w`** | **1,129.4** | **1,132.5** |
| `RouterProj` → `RouteTopk` (`router`) | 40 | — *(no weights)* | — | 0 | 532.2 | 531.3 |
| `QsaProj` → `QsaPrep` → `QsaIndexPrep` → `QsaScan` / `QsaOutGate` (`qsa`) | 40 | — *(no weights)* | — | 0 | 465.5 | 753.6 |
| `Tilize` → `Matmul` (`engram`) | 1 | — *(ttnn matmul)* | — | 41.9 MB | 111.2 | 111.7 |
| `Matmul` → `EngramAdd` (`engram`) | 1 | ~4.0 | ~4.0 | 0.8 MB | 46.3 | 46.4 |
| Remaining `embed` / `demb` / `dpos` / `engram` tilize (11 boundaries) | 13 | — | — | — | 65.9 | 66.0 |

#### Per-boundary in-op prefetch changes & measured savings (`ttb1`)

All four boundaries with `≥ 20 µs/step` exposed were audited; both implemented changes are **Exact** (NoC issue timing only, zero arithmetic or reduction-order change, no new toggle):

| Boundary | Root cause & change | `opbench` saving (`ttb1`) | Full-step `segment_profile_qwen4` saving (`ttb1`) | `TT_METAL_WATCHER=1` (`beha`) |
|:--|:--|:--|:--|:--|
| **`GdnProj` → `GdnStep`** (×30, 270.9 µs/step exposed) | Eliminated t=0 bank-0 read storm (1,210 → 110 reads) by reading only `parts` before pushing `cb_units`, deferring `neg_a`/`norm_w` to active cores (`count > 0`) in `reader.cpp`; overlapped unit-0 DRAM `state` reads with `qk_weights` RV32 `row_tile` widening in `writer.cpp` (`count <= 2`, `FOLD_NORM`) | `fold-d1-split`: `109.1 → 105.3 µs` (**−3.8 µs/call = −114 µs/step**); `fold-v4-split`: `167.6 → 164.6 µs`; `fold-p32-split`: `577.0 → 573.4 µs`; `fold-s32-split`: `545.8 → 539.9 µs` | `GdnStepDeviceOperation`: `39.03 → 35.55 µs/call`, `1,170.9 → 1,066.4 µs/step` (**−104.5 µs/step**) | Clean (`op_gdn_step_device` 18/18, 2,554 assertions, 0 `Watcher detected`) |
| **`RouteTopk` → `ExpertGateUp`** (×40, 31.2–51.2 µs/step exposed) | Kept `cid == 0` `x`/`wgt` multicast off the `w_up` block-0 DRAM read wait (issued right after mcast, hidden behind 11.2 µs `build_cb_a`), and added cross-item block-0 prefetch across `i → i+1` in `reader.cpp` and `writer.cpp` using continuous `blk_slot` parity | `g8-m1-l1`: `56.0 → 54.2 µs` (**−1.8 µs/call = −72 µs/step**); `g32-m1-l1`: `117.3 → 111.5 µs` (**−5.8 µs/call**); `g8-m4-l1`: `104.1 → 104.2 µs` (flat) | `ExpertGateUpDeviceOperation`: `55.18 → 52.96 µs/call`, `2,207.1 → 2,118.3 µs/step` (**−88.8 µs/step**) | Clean (`test_ops_expert_gate_up --test-suite=device` 7/7, 4,562,774 assertions, 0 `Watcher detected`) |
| **`*` → `GrWriteNorm`** (×82, 152.3 µs/step exposed) | Audited & **reverted**: `gwn_r_prefetch_w` (1.47 µs, 16 KB) is already hidden behind the 6.9–9.7 µs cross-core reduction barrier; moving `norm_w` reads before `res`/`y` caused NOC_0 contention (`+0.2 µs/call` regression on `write_norm` and `write_norm_ffn_combine`) | Reverted (`+0.2 µs/call` regression) | Kept baseline (`12.84 µs/call`) | n/a (unmodified) |
| **`ExpertGateUp` → `ExpertDownWithShared`** (×40, 30.8 µs/step exposed) | Audited & **no change needed**: `expert_shared_rd` already starts DRAM weight reads at `0.04 µs`; `ed_read_w`'s `0.77 µs` is the mandatory `idx` routing-table read before issuing DRAM reads, already double-buffered across all chunks, finishing at `31.8 µs` ahead of BRISC (`34.0 µs`) | n/a | n/a | n/a (unmodified) |

- **Post-prefetch 8K `segment_profile_qwen4 --mode step --segments all --qsa-fused` (`ttb1`):** Σ dev `19.803 → 19.633 ms` (**−0.170 ms**), Σ tot `21.716 → 21.653 ms`, profiler-off step wall `20.630 → 20.307 ms` (**−0.323 ms/step**).

#### Combined `015-QW4-PERF/OVERLAP` closing verification vs pre-`OVERLAP` (`c54fc9b1`)

##### Paired `abba --kind speed` (`ttb1`, 2 rounds, `--spec 0`, 1 Session, `--cap-gib 48`)

| Context / Prompt | Arm A (`c54fc9b1`) decode med / rate | Arm B (`INOP-PREFETCH`) decode med / rate | `decode_tok_s_median` gain (noise, `beyond_noise`) | `decode_tok_s_rate` gain (noise, `beyond_noise`) | Prefill A / B (gain, noise) |
|:--|:--|:--|:--|:--|:--|
| **8K** (131,072 / 8,192) | 47.63 / 47.56 tok/s | **48.87 / 48.80 tok/s** | **+2.59%** (`0.02%`, **`true`**) | **+2.60%** (`0.02%`, **`true`**) | 2,050.2 / 2,041.7 tok/s (**−0.42%**, `0.11%`) |
| **256K filled** (`fill-260096`) | 45.20 / 45.14 tok/s | **47.25 / 47.19 tok/s** | **+4.56%** (`0.30%`, **`true`**) | **+4.41%** (`1.66%`, **`true`**) | 1,856.3 / 1,842.0 tok/s (**−0.52%**, `0.61%`) |

##### Non-regression, 512K residency soak, and quality (`beha` & `ttb1`)

| Workload / Check | Host | Before (`c54fc9b1`) | After (`INOP-PREFETCH`) | Δ / Verdict |
|:--|:--|:--|:--|:--|
| **`--spec 3` (`M_MTP`, 8K)** | `beha` | `61.78 tok/s` (`42.074 ms/step`, accept `2.60`, prefill `2,016.2`) | **`41.733 ms/step`** (`p90 42.13` vs `42.52 ms`, prefill `2,024.5` +0.41%; with `engram_fused=false` same tokens: **`61.96 tok/s`**, `41.947 ms/step`, accept `2.60`, prefill `2,032.5`) | **−0.81% step time / +0.29% same-token tok/s** (PASS) |
| **`batch-speed` 2 Sessions** | `beha` | `81.87 tok/s`, TTFT p50 `1.0 s`, `writes 15.75` | **`82.76 tok/s`**, TTFT p50 `1.0 s`, `writes 2.01` | **+1.09%**, TTFT `0%` (PASS) |
| **`batch-speed` 4 Sessions** | `beha` | `119.37 tok/s`, TTFT p50 `1.7 s`, `writes 18.05` | **`119.60 tok/s`**, TTFT p50 `1.7 s`, `writes 2.02` | **+0.19%**, TTFT `0%` (PASS) |
| **`UD-Q4_K_XL` 8K (`U1`, `--cap-gib 46`)** | `beha` | `27.70 tok/s` (med `27.73`), prefill `863.6` | **`28.34 tok/s`** (med `28.37`), prefill **`886.6`** | **+2.31%** decode, **+2.66%** prefill (PASS) |
| **`UD-Q4_K_XL` 256K (`U2`, `--cap-gib 46`)** | `beha` | `26.94 tok/s` (med `26.99`), prefill `833.4` | **`27.64 tok/s`** (med `27.64`), prefill **`859.5`** | **+2.60%** decode, **+3.13%** prefill (PASS) |
| **512K 1,000-tok residency soak** (`bfp8_b` KV, `fill-522240`) | `beha` | `10,240` experts, `trace_used 27.8 MiB`, `free_dram 2,811.6 MiB` | `1,000` toks, **`10,240`** experts, `40/40` resident & fast layers, `319,680/319,680` Hot (`100.0%`), `0` placement changes / failures, **`trace_used 26.5 MiB`** (`/ 256 MiB`), **`free_dram 2,935.5 MiB`** contiguous | **PASS** |
| **Exact gates** (Reordered toggles off) | `beha` | `c54fc9b1` `quality --configs default` `run.tsv` | `quality` `run.tsv` **byte-identical (`cmp`)** (`KL 0.09798`, top-1 `90.03%`, PPL `6.296`); `repro` **`identical`**; `spec-identity --spec 3` **`9/9 IDENTICAL`** (`0` diffs) | **PASS** |
| **Reordered Long Gate** (all toggles on) | `beha` | `9fc39965225d-e64ad2bb` | `ttiom-eval longgate --level reduced --class reordered`: **PASS (13/13 budget rules)**, 100.0% Hot, `cap_honoured: true` (`reduced-long` `491.0 s`, `reduced-needles-agent` `713.1 s`, `smoke-needles-500k` `354.7 s`) | **PASS** |

## Speculative decoding (`014-QW4-MTP/QUALITY-BENCH`)

Epic integration gate measured `2026-12-16` on clean RelWithDebInfo build `37a0a007` (`tt-metal` `e2c005851b`, `qwen4.drafter.head_vocab=98304`, `--cap-gib default` ≈ 46.8 GiB on `ttb1`; `agent_task.py` runs on `beha` with `memory.cap_mib=57344` per Round 1 Q1 a; all other runs on `ttb1`).

Models:
- **Variant C (production):** `/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4-mtp.gguf` (sha256 `9aa00d46a8b17541773e73200be715fc713130f17ef3dcc7f4e227a7c8256ff5`, `device_form=mxfp4`, identical sha256 on `ttb1` and `beha`).
- **Variant D (separate `--drafter`):** `/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf` (sha256 `e64ad2bbc909b162769d85741e0a9dd1fec56d2eea714b893dbbdfa21e7f9545`) + `--drafter /nfs/s01/qwen4-35b-a3b/unsloth/Qwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (sha256 `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`).
- **Variant U (Unsloth `qwen4exp` with `blk.40.*`, over NFS):** `/nfs/s01/qwen4-35b-a3b/unsloth/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` (2 shards: 40,530,169,952 + 21,760,487,616 bytes; sha256 not hashed over NFS; `device_form=bfp8_b`).

### Acceptance criteria summary (`014-QW4-MTP/acceptance.md` 1–12)

| # | Criterion | Report / Evidence | Result | Verdict |
|--:|:--|:--|:--|:--|
| 1 | Variants U, C, D (`spec-identity --spec 3 --modes greedy --contexts 8192,32768`) + D without `--drafter` | `ttb1:/v/data1/ttiom/eval/qb-variant-{C,D}`, `20261216-163126-spec-identity` (Variant U, `014-QW4-MTP/BFP8-VERIFY-DIVERGENCE`) | C: **2/2 IDENTICAL**, 629/1,171 (53.7 %), mean len 2.60, `[86.5 %, 53.3 %, 21.1 %]`. D: **2/2 IDENTICAL**, 623/1,189 (52.4 %), mean len 2.57, `[85.4 %, 53.0 %, 18.5 %]`. D w/o `--drafter`: 1 `no_drafter` warning, `ready.spec == 0`. U (`bfp8_b`, 6,951 Hot / 3,289 Cold): **2/2 IDENTICAL**, 612/1,226 (49.9 %), mean len 2.50, `[81.4 %, 51.6 %, 16.7 %]`. | **PASS** |
| 2 | Session cap (`--spec 3 --set sessions=9`) | `build/ttiom --spec 3 --set sessions=9 --print-config` | Exit 2, `bad_config`: `sessions: 9 with spec 3: sessions must be at most 32 / (spec + 1) = 8` | **PASS** |
| 3 | Greedy identity (8k/32k/128k cuts + 6 `opencode` + 6 `omp-chat` lines, normal & `reproducible=true`) | `ttb1:/v/data1/ttiom/eval/qb-id-{cuts,cuts-repro,opencode,opencode-repro,omp,omp-repro}` (logs: `beha:/v/data1/ttiom/cache-e2e/20261214T162347Z-opencode/server.log`, `20261212T131933Z-omp-chat/server.log`) | **30/30 IDENTICAL**, 0 divergences (cuts 3/3 normal & 3/3 repro, mean len 2.50 `[84.3 %, 47.6 %, 18.8 %]`; `opencode` 6/6 normal & 6/6 repro, mean len 2.69 `[87.7 %, 57.8 %, 23.3 %]`; `omp-chat` 6/6 normal & 6/6 repro, mean len 2.78 `[91.0 %, 60.9 %, 25.8 %]`). | **PASS** |
| 4 | Seeded sampling identity (seeds 1, 2; `temperature=1.0, top_p=0.95, presence_penalty=1.5`) | `ttb1:/v/data1/ttiom/eval/qb-id-{cuts,opencode,omp}` | **30/30 IDENTICAL**, 0 divergences (cuts 6/6, `opencode` 12/12, `omp-chat` 12/12; pooled cuts+seeded 2.14 `[68.2 %, 34.1 %, 12.2 %]`, `opencode` 2.60 `[84.6 %, 54.4 %, 20.6 %]`, `omp-chat` 2.62 `[84.4 %, 55.7 %, 22.2 %]`). | **PASS** |
| 5 | Quality (`set`, `long --last 2048 --prefix-prefill`) & `drift` (`--start 8192 --depths 3`) | `ttb1:/v/data1/ttiom/eval/qb-qual-{set,long}-spec{0,3}`, `qb-drift-spec{0,3}` | `set`: `spec=3` bit-equal to `spec=0` (KL `0.10095`, top-1 `89.97 %`, conf. top-1 `97.98 %`, PPL `6.203`). `long`: `spec=3` bit-equal to `spec=0` (KL `0.02334`, top-1 `93.95 %`, conf. top-1 `99.71 %`, PPL `2.650`). `drift`: `bitwise_equal = True`, mean KL `0.000000`, agreement `1.0000` over 1,536 positions (36.90 / 37.44 / 33.98 vs 22.70 / 22.29 / 21.87 tok/s). | **PASS** |
| 6 | Agentic tasks (`agent_task.py` `opencode` & `omp`, 3 runs × `spec=3` & `spec=0`, `beha`, `memory.cap_mib=57344`) | `beha:/v/data1/ttiom/server-acceptance/20261216T{083204Z,084635Z,085428Z,103338Z,111008Z,112526Z}-opencode`, `20261216T{114226Z,121113Z,122428Z,123530Z,130523Z,135038Z}-omp` | `task`: 3/3 PASS (`spec=3`) vs 3/3 PASS (`spec=0`) on both `opencode` and `omp`; 0 grammar-invalid tool calls. `long-write`: 3/3 functional PASS (`write-call`, `copy-length` 27,773–27,774/27,774, `sse-gap`, `no-retry`, `access-200`, `harness-exit`) on both harnesses and settings (`spec=3` `decode_ms` 131–135 s on 5/6 runs triggers the legacy `> 300 s` `write-response` duration check from the 8 tok/s era because decode is 2.8× faster than `spec=0`'s 376–706 s). `long-prefill`: 3/3 correct answer (`Prompt Cache files`), `no-retry`, `harness-exit` on both harnesses and settings (both hit the identical legacy `> 45,000` token / `> 15 s` keep-alive thresholds on `docs/formats.md`, now 32,364–34,758 tokens / 14.2 s prefill). | **PASS** |
| 7 | 1-Session decode speed (`abba --rounds 3 --cold --a spec=0 --b spec=3`) | `ttb1:/v/data1/ttiom/eval/qb-abba-speed-{8k,128k}` | 8k: `decode_tok_s_rate` gain **`+0.6336`** (**1.634×** ≥ 1.45×, noise 1.15 %, 37.15 vs 22.65 tok/s; prefill −0.27 %). 128k (`fill-130048.ids.json`): gain **`+0.5703`** (**1.570×** ≥ 1.40×, noise 0.19 %, 34.30 vs 21.82 tok/s; prefill −0.79 %). | **PASS** |
| 8 | 2- and 4-Session total decode speed (`abba --kind batch-speed --rounds 3 --cold`) | `ttb1:/v/data1/ttiom/eval/qb-abba-batch-{2,4}` | 2 Sessions: `aggregate_tok_s` gain **`+0.7595`** (**1.760×** ≥ 1.30×, noise 1.40 %, 68.50 vs 39.30 tok/s). 4 Sessions: gain **`+0.5144`** (**1.514×** ≥ 1.15×, noise 1.38 %, 99.30 vs 65.58 tok/s). | **PASS** |
| 9 | No regression at `--spec 0` vs pre-Epic `ef463b16` (`012-QW4-PORTABLE-GGUF/E2E-BENCH`) | `ttb1:/v/data1/ttiom/eval/qb-abba-preepic-{8k,batch32}`, `scripts/quickcheck` | 8k: `decode_tok_s_median` `+0.07 %` (noise 0.10 %), `prefill_tok_s` `+0.18 %` (noise 0.02 %), both \|gain\| ≤ 2 %. 32 Sessions: `aggregate_tok_s` **`+27.78 %`** (247.6 vs 193.9 tok/s, from wide compact MoE). Quickcheck passes within budgets. | **PASS** |
| 10 | Prompt Cache restore mean Accepted Length ≥ 0.95 × uncached | `ttb1:/v/data1/ttiom/eval/qb-drift-spec3`, `qb-pc-nocache` | Depth 7,795: `2.517 / 2.50 = 1.007`. Depth 66,932: `2.634 / 2.55 = 1.033`. Depth 128,270: `2.410 / 2.28 = 1.057`. All 3 ≥ 0.95. | **PASS** |
| 11 | Request `final.stats.spec`, `ttiom-eval` `spec` records, server `usage` | Eval `summary.json`s + `beha:/v/data1/ttiom/server-acceptance/20261216T083204Z-opencode/task.server.log` | All eval `summary.json` `spec` records non-null. Server SSE usage verified (`chatcmpl-4rmbht2TgwjsKeCafUBqExAa`): `completion_tokens_details.{accepted_prediction_tokens: 152, rejected_prediction_tokens: 139}` and `"ttiom:spec": {"draft_length": 3, "windows": 97, "drafted": 291, "accepted": 152, "drafted_at": [97, 97, 97], "accepted_at": [77, 51, 24], "mean_accepted_length": 2.567}` matching `docs/SERVER.md`. | **PASS** |
| 12 | Drafter vs Teacher MTP goldens & Teacher vs llama.cpp `draft-mtp` | Cited (not rerun): `TEACHER-MTP/MTP-GOLDENS` (`4b28cfb4`), `TEACHER-MTP/MTP-XCHECK` (`7b803236`, `docs/REFDATA.md` § MTP cross-check), `DRAFTER` (`fc243180`, `docs/PERF.md` § MTP Drafter, `docs/REFDATA.md` § Device bounds) | All per-layer and free bounds pass (`mtp-s1` q8_0 & `mtp-l1` mxfp4); llama.cpp cross-check passes (`mtp-s1` 100.0 % / 93.1 % / 100.0 %; `mtp-l1` 96.7 % / 83.3 % / 85.7 % on confident anchors). | **PASS** |

### Divergences

- **Variant C (60 cases), Variant D (2 cases), and Variant U (2 cases):** 0 divergences (`64/64 IDENTICAL`). The earlier Variant U `first diff = 2` failure (`qb-variant-U`) was resolved in `014-QW4-MTP/BFP8-VERIFY-DIVERGENCE` by keeping identical Drafter KV (`cache_slots=6,951`) and `placement.policy=static` across `spec0` and `specK` in `ttiom-eval spec-identity`.

### Settings A/Bs and defaults

- **`hnorm` A/B (flat 8,192-wide RMS vs grouped 4 × 2,048-wide RMS):**
  - Greedy transcript set (`qb-id-{cuts,opencode,omp}-repro` vs `qb-hnorm-ps-{cuts,opencode,omp}`):
    - Cuts (8k/32k/128k): flat `2.503` (920/1,829, 50.3 %, `[84.3 %, 47.6 %, 18.8 %]`) vs grouped `2.413` (897/1,898, 47.3 %, `[86.8 %, 44.1 %, 10.6 %]`).
    - `opencode` (6 lines): flat `2.688` (753/1,338, 56.3 %, `[87.7 %, 57.8 %, 23.3 %]`) vs grouped `2.540` (727/1,416, 51.3 %, `[87.7 %, 50.8 %, 15.5 %]`).
    - `omp-chat` (6 lines): flat `2.777` (814/1,374, 59.2 %, `[91.0 %, 60.9 %, 25.8 %]`) vs grouped `2.607` (784/1,464, 53.6 %, `[90.2 %, 50.8 %, 19.7 %]`).
    - Pooled across all 15 greedy prompts: flat **`2.641`** (2,487/4,541 = 54.77 %, 1,516 windows) vs grouped **`2.510`** (2,408/4,778 = 50.40 %, 1,595 windows, **−4.95 %**).
  - 8k `abba` speed (`qb-hnorm-abba-8k`, 3 rounds): `decode_tok_s_rate` gain `+0.0081`, noise `0.0126`, `beyond_noise: false`.
  - **Decision:** grouped-stream lost (−4.95 % mean Accepted Length, far below the ≥ +2 % threshold); the grouped-stream path, its tests, and the `qwen4.drafter.hnorm` key were removed.
- **Grammar span fallback (`spec_grammar_spans`):**
  - `qb-grammar-draft` (`draft`, fallback off): `tool` C **`38.194 tok/s`** (U `37.727`, ratio `1.0124`, PASS), `json` C **`50.922 tok/s`** (U `51.407`, ratio `0.9906`, PASS), 8-Session `json` `142.07` C vs `137.61` U.
  - `qb-grammar-plain` (`plain`, fallback on): `tool` C **`25.191 tok/s`** (U `37.742`, ratio `0.6675`, FAIL), `json` C **`20.638 tok/s`** (U `51.411`, ratio `0.4014`, FAIL), 8-Session `json` `71.19` C vs `137.72` U.
  - **Decision:** `draft` is `1.516×` faster than `plain` on `tool` C (≥ `1.02×`); `spec_grammar_spans` stays `"draft"`.
- **Default `--spec`:** **set to `3`** (`src/engine/config.cpp`). All 12 Epic criteria (including Variants C, D, and U `spec-identity`, 64/64 identity cases, quality, drift, Prompt Cache, agentic tasks, and all 4 speed targets) pass.

## Benchmark harness (`ttiom-eval matrix`, `abba`)

### Telemetry

`python/src/ttiom/eval/telemetry.py` turns a `final` event's streaming counters (`docs/ENGINE-JSONL.md` § stdout: `stats` and `timings.breakdown`, with HOST-TIER/PHASE-COUNTERS' per-phase picks and bytes) into 21 flat fields; `matrix` and `abba` print them with its `table` and `fmt`. In `summary.json`: `speed` `results.per_run[i].telemetry` and `results.telemetry` (their median); `batch-speed` `results.telemetry` per configuration (its finals pooled). `summary.md` shows them as one row per field, one column per run (and the median) or per configuration.

P is `prefill` or `decode`, `bd[P]` is `timings.breakdown[P]`; the order is that of the table.

| Field | Value | Unit (`fmt`) |
|:--|:--|:--|
| `hot_rate`, `host_rate`, `offline_rate` | `stats.hot_picks`, `host_picks`, `offline_picks` ÷ `stats.routed_picks` (the request, all phases) | % |
| `decode_hot_rate`, `decode_host_rate`, `decode_offline_rate` | `bd.decode.hot_picks`, `host_picks`, `offline_picks` ÷ `bd.decode.routed_picks` | % |
| `decode_ssd_demand_bytes_per_token`, `decode_ssd_promotion_bytes_per_token`, `decode_ssd_prefetch_bytes_per_token` | `bd.decode.ssd_<class>_bytes` ÷ `bd.decode.steps` | MB (10⁶ B) |
| `decode_demand_read_ms_mean`, `decode_demand_queue_ms_mean` | `bd.decode.demand_read_ms`, `demand_queue_ms` ÷ `bd.decode.demand_reads`: mean service and queue time per demand read | ms |
| `prefill_hot_rate`, `prefill_host_rate`, `prefill_offline_rate` | as decode's, from `bd.prefill` | % |
| `prefill_ssd_demand_bytes_per_token`, `prefill_ssd_promotion_bytes_per_token`, `prefill_ssd_prefetch_bytes_per_token` | `bd.prefill.ssd_<class>_bytes` ÷ `prompt_tokens` | MB |
| `prefill_demand_read_ms_mean`, `prefill_demand_queue_ms_mean` | as decode's, from `bd.prefill` | ms |
| `decode_stall_ms_per_step` | `bd.decode.stall_ms` ÷ `bd.decode.steps` | ms |
| `prefill_stall_ms` | `bd.prefill.stall_ms` (the whole prompt's) | ms |

- **`n/a`** (`null` in `summary.json`): an input field is absent from the `final` (an older build; the per-phase picks and bytes before PHASE-COUNTERS), or the divisor is 0 (a phase that did not run, no routed pick, no demand read). A median over runs is `n/a` when any run's is.
- **Read efficiency** is `decode_demand_read_ms_mean`, the service time per read; the queue time is reported, not bounded (a layer's reads queue on one lane).
- **Pooled** (`batch-speed`): the 9 rate fields from the configuration's summed picks (Σ numerator ÷ Σ divisor over its requests), every other field the median of the per-request values.
- **Shared steps:** bytes, stall and read times count a step whole in each request it carries, so at N Sessions a `*_bytes_per_token` figure is per step of N tokens; it is not divided by N. At 1 Session it is per token.
- The existing `hot_share` keys stay; `hot_rate` equals them.
- **Speculation stats (`spec`) and `decode_tok_s_rate`.** Every `ttiom-eval` command takes `--spec K` (adds `--set spec=K` after every `--set`) and `--drafter FILE` (passes `--drafter FILE`), both recorded in `summary.json` `options` (absent: nothing sent). `python/src/ttiom/eval/spec.py` pools `final.stats.spec` (`docs/ENGINE-JSONL.md` § stdout) into `{k, drafted, accepted, acceptance, acceptance_per_position [k], mean_accepted_length, verify_windows}` (`null` fields when finals carry no `stats.spec`), recorded in `speed` (`per_run[i].spec` and pooled `results.spec`), `batch-speed` (`results.spec`), `quality` (`results.spec`, `drafted` 0), `drift` (per depth), `constrained-speed` (per run), and `spec-identity` (per request and pooled). `speed` also records `decode_tok_s_rate` = 256 ÷ (Σ `ms` of the 256 decode tokens ÷ 1000) per run, as the median in `results`, `summary.md` and `headline`; `decode_tok_s_median` (1000 ÷ median per-token gap; `null` when median gap is 0 under bursty Verify Windows) stays for comparison with older records.

### Cold cache and the quiet gate

`--cold` (every `ttiom-eval` command; `matrix` and `abba` always) prepares each engine start (`python/src/ttiom/eval/hygiene.py`):

- **Gate first.** It waits for a quiet machine: `load1` < 16, `/proc/pressure/io` `full avg60` < 5 (an unreadable value is not quiet) and no busy process, polled every 30 s with a `ttiom-eval: gate: waiting (…)` line on stderr at the first busy check and every 5 min. After 30 min without a quiet check it gives up: `ttiom-eval: error: gate_timeout: …` (the last load, I/O pressure and first busy process), exit 1, no engine started, no report.
- **Candidates**, by `/proc/<pid>/cmdline`: argv[0] under a directory named `build*`, `cmake --build`, or a program named `ttiom-eval`, `device-run`, `quickcheck`, `fullcheck`, `ctest`, `pytest`, `ninja`, `cc1plus`, `clang++`, `g++`, `c++`, `ttiom-convert`, `apt-get` or `dpkg` (argv[1]'s name when argv[0] is `sh`, `bash`, `env` or `python*`). The tool's own ancestors and descendants never count. A candidate is **busy** unless every process of its tree is neither running (`R`) nor in disk sleep (`D`) and is a wrapper (`sh`, `bash`, `uv`, `python`, `python3`, `ttiom-eval`, `device-run`, `quickcheck`, `fullcheck`, `ctest`, `flock`, `sleep`, `timeout`): a `device-run` waiting in `flock` is idle, a `build/ttiom` or `ninja` is busy even when sleeping.
- **Then the drop.** `POSIX_FADV_DONTNEED` on every regular file under the Model Directory (each inode once, directory symlinks not followed), so pages another job read during the wait go too. Unprivileged: no `drop_caches`, and pages of files elsewhere (the build, the checkout) stay. Under `--fake` nothing is dropped.
- The gate and the drop come before the run's deadline, so a wait never eats `--timeout`.
- **`machine`**, per config in `summary.json`: `start` (the first run's), `end` (the last run's) and `per_run` [{`start`, `end`}]. Each state has `time`, `load1`, `io_full_avg10`, `io_full_avg60`, `cached` (bytes, `/proc/meminfo` `Cached`) and `nvme_temp_c` ({`nvme0`: °C, …}), null when unread; `start` adds `cold`, `gate_wait_s`, `fadvised_files` and `fadvised_bytes` (null without `--cold`). `end` is read after the engine's exit. `summary.md` has one `- machine <config>:` line with the start→end values. Only these two states are recorded: a run that becomes noisy midway is not detected.

### Cap, cores and the scope runner

`--cap-gib N|default` and `--cores 8|16` (every `ttiom-eval` command; `python/src/ttiom/eval/scope.py`):

- **The scope.** Under `--cap-gib` each engine runs alone in a systemd user scope: `scripts/device-run --device --ram --timeout S -- systemd-run --user --scope --quiet --unit=ttiom-eval-<client pid>-<n> -p MemoryMax=<bytes> -- [taskset -c <cpus>] build/ttiom … --set memory.cap_mib=<N×1024>` (`n` counts the invocation's engine runs from 1; under `--fake` the same without device-run). `systemd-run` and `taskset` exec in place, so device-run's signals reach the engine; the client is not charged. `MemoryMax` is N GiB; `default` is the engine's own rule, min(soft `RLIMIT_MEMLOCK`, MemAvailable − 8 GiB), and passes no cap key. It is read inside device-run's job, after both locks are held, right before `systemd-run`: the client puts `<python> -P -m ttiom.eval.default_cap --unit=<unit> --` in systemd-run's place, and that helper reads the rule, writes `ttiom-eval: --cap-gib default: MemoryMax=<bytes> at the start (RLIMIT_MEMLOCK <m>, MemAvailable <a>)` to stderr (plain text; the run's `cap_bytes` comes from it) and execs `systemd-run … -p MemoryMax=<bytes> --` with the rest. Under 1 GiB (or with MemAvailable unreadable) the helper exits 3 and the engine never starts; the run fails with the helper's reason, `ttiom-eval: error: --cap-gib default: …`, exit 1 (also a matrix cell's `failed.json` message). A value read before the lock wait could be far off: another session's engine may hold most of the RAM until the locks are granted. The cap key comes after the configuration's keys, so it wins over a `--set` of it. Without `--cap-gib`: no scope, no sampler, `memory` null.
- **Cores.** `--cores 8` adds `taskset -c` with the first 8 cores (by first CPU) of CPU 0's L3 (`cache/index*` of `level` 3, `shared_cpu_list`) and their SMT siblings: `0-7,16-23` here; fewer than 8 cores is an error before any engine. The engine limits its topology to its affinity mask, so the CPU keys follow their rule over those CPUs (`docs/architecture.md` § 2). `--cores 16` pins nothing. It needs no `--cap-gib`.
- **`memory.tsv`** (`<out>/<config>/memory.tsv`, one header): a row per second from the engine's start to its exit, its scope found by `systemctl --user show <unit>.scope -p ControlGroup` (only a path ending in `/<unit>.scope` is read, so rows before the scope exists, e.g. during a lock wait, have the machine columns alone). Columns: `run` (the engine's number within the config), `t` (s from the first row), `procs` (PIDs in `cgroup.procs`; the engine is the lowest), `VmRSS`, `VmLck`, `HugetlbPages` (its `/proc/<pid>/status`), `memory.current`, `memory.peak`, `anon`, `file`, `shmem`, `unevictable` (the scope's `memory.stat`), `MemAvailable`, `Cached`, `load1`, `io_full_avg10`, `prompt_cache_host_used` (the Prompt Cache host Tier's `used_bytes`, the latest answer of the `cache.stats` command the client polls each second under id `ttiom-eval-pool` when `ready` has `prompt_cache`; empty when the Prompt Cache is off or before its first answer; polling ends at the engine's exit or the first failed answer, rows then keep the last value), `<nvmeN>_temp` (°C). Bytes but where noted; an empty field was not read.
- **Working set vs `memory.peak`.** Buffered page cache (Engram) is charged to `MemoryMax` and reclaimed under it, so `memory.current`/`memory.peak` sit near the cap under buffered reads: they are not the working set. The working set is `anon` + `shmem` (the mlocked Host Cache included); `VmRSS` is the RSS of the Epic's verdict. The scope's files vanish at exit, so `memory.peak` is the last value sampled. **Hugepages** (tt-metal's 1 GiB pages) are neither in `VmRSS` nor charged to the cgroup; `HugetlbPages` is reported apart and never added.
- **OOM kill.** After every exit (also on an error after the start) the client reads `systemctl --user show <unit>.scope -p Result -p ActiveState` (up to 5 s while still active): `Result=oom-kill` is an OOM kill; when `show` fails, `journalctl --user -u <unit>.scope --since @<the run's start>` with "killed by the OOM killer". Then always `systemctl --user reset-failed <unit>.scope`. Exit 137 alone is no proof (a device-run timeout gives it too) and the parent's `memory.events` is shared, so neither is used. An OOM kill is `ttiom-eval: error: engine run <config>: OOM-killed in <unit>.scope (cap N GiB)`, exit 1, no report.
- **`memory`**, per engine run (`summary.json` per config: `per_run`): `cap_bytes`, `memory_max` (the scope's `memory.max`, read once), `peak_rss` (max `VmRSS`), `peak_anon` (max `anon` + `shmem`), `ledger_total` (the `memory_ledger` event's `anonymous`; null without it, e.g. `--fake`), `ledger_ratio` (only the filled part of the Prompt Cache host Tier's pool counts: under `"auto"` the pool takes the Host Cache's slack and is only touched as Cache Blocks and Restore Points are stored, so a speed, quality or batch run leaves it out of the RSS, a drift run fills it. From `host_cache_loaded` on, each row with `prompt_cache_host_used` gives (`ledger_total` − the ledger's `prompt_cache_host` entry + that row's `prompt_cache_host_used`) ÷ its `VmRSS`, and the ratio is their median; with no such row (the Prompt Cache off, a run before the column), (`ledger_total` − the `prompt_cache_host` entry) ÷ the median `VmRSS`), `pool_filled` (the largest `prompt_cache_host_used`, null without one), `oom_killed`, `cap_honoured` (false on an OOM kill or `peak_rss` > `cap_bytes`, else null without a ratio, else true when |ratio − 1| ≤ 0.03; else, with `pool_filled` null and a pool in the ledger, null when 1 − pool ÷ median `VmRSS` − 0.03 ≤ ratio, a miss an unmeasured pool fill can explain; else false). Per config: the max peaks, the first run's `ledger_total`, the ratio farthest from 1, the max `pool_filled`, `oom_killed` any, `cap_honoured` false if any run's is, else null if any is, else true. `summary.md` has one `- memory <config>:` line per capped config. A `cap_honoured` false does not change the exit code.
### Quality fields (`quality`)

`ttiom-eval quality [--configs default,cpu-repro] [--teacher-set NAME]` (`python/src/ttiom/eval/quality.py`) scores the Teacher's segments per config (`--configs` picks a subset, in that order; an unknown or repeated name is a usage error, exit 2) and compares them with the Teacher rows. Per config, `summary.json` `results` holds, for `all` and under `segments` for each segment, `positions`, `kl`, `top1`, `ppl`, `ppl_teacher`, and `nll` and `nll_teacher`: the mean teacher-forced NLL per position in nats (ln of the PPLs), the measure skip calibration reads besides KL; `all` adds `kl_p99`, and `skipped_share` and `substituted_share`, Σ `stats.skipped_picks` or `substituted_picks` over Σ `routed_picks` of the config's score finals (0 with skipping off). `--set moe.skip.…` applies to every config run. The table shows NLL and the skipped share beside KL and PPL.

- **Defaults from the Model.** The ids and Teacher rows come from Qwen4's `ModelData` (`python/src/ttiom/models.py`), taken right after the first engine is ready: `--teacher-set NAME` (default `set`) picks one of `set` or `long` (`teacher-qwen4/set/` and `teacher-qwen4/long/`), rows `<dir>/teacher.tsv`, ids `data/teacher/qwen4.ids.json` for `set`, else `<dir>/<NAME>.ids.json`; a missing set is an error listing its sets. `--ids` and `--teacher` override them and are read before any engine starts. The run rows' end id is Qwen4's (`eos`: `248046`). `batch-quality` takes the same three options.
- **`--last N`, `--first M`, `--prefix-prefill`** (long samples; § Long-horizon checks). `--first M` cuts each segment to its first M ids before scoring (len′ = min(len, M)); the Teacher keeps its numbering, and its rows P … len′ − 2 stay valid (row p depends on ids ≤ p + 1). `--last N` keeps the last N positions of each segment, P = len′ − 1 − N … len′ − 2: every position is still scored from 0, the client drops the rows below P as they arrive (`Engine.score(keep_from=P)`, counted in `Score.dropped`, which must equal P), and the Teacher and `--baseline` rows are read line by line keeping only those positions (`read_rows(keep=)`); the run must give Σ min(N, len′ − 1) rows. `--prefix-prefill` (with `--last`) instead runs per segment a generate of its first P ids (`max_tokens` 1, temperature 0, `cache.history_end` P), then the score with `start` P (protocol 6, `docs/engine.md` § Score requests), which must report `cached_tokens` P: one prefill plus N/16 windows instead of len′/16, and the history built by the prefill path, as in an agent session. It needs protocol 6 and the Prompt Cache on (`ready.prompt_cache`), else an error before the first request. `compare.txt` then comes from the filtered rows; `summary.json` `options` records the three.

- **Confident top-1.** `results` (`all` and each segment) also holds `confident`, the count of confident positions (the Teacher row's top-1/top-2 logp margin over `CONFIDENT_NATS` = 1.0 nat, so the set is the same for every run), and `top1_confident`, the top-1 agreement over them (NaN at 0). The table and the console line show conf. top-1 beside top-1; `ttiom-quality compare` has a `conf top1` column after `top1`, and its `--json` the same two keys.
- **`--baseline DIR`** (rows: `DIR/teacher.tsv` and its `.seg.json`, e.g. `$TTIOM_DATA_DIR/teacher-qwen4/ceiling/set`; checked before the first engine starts, so a missing file fails at once, and read once the segments are known) adds `paired` {`baseline`, `top1`, `top1_confident`, `kl`} to each config's `results`, each {`delta`, `lo`, `hi`} of run − baseline over the run's positions (`ttiom.quality.paired.pair`; the baseline must hold each of them, more is fine), and the Δconf. top-1, Δtop-1 (pp) and ΔKL columns with their intervals. The interval: 64-position blocks within each segment, 4,000 resamples of the blocks with replacement (`default_rng(0)`), Σ block sums / Σ block counts, 2.5th–97.5th percentiles; confident top-1 as a ratio estimator over each block's confident positions.

### Retrieval (`retrieval`)

`ttiom-eval retrieval --sample DIR` plus the common options (`python/src/ttiom/eval/retrieval.py`, default `--timeout 5400`) evaluates planted-fact retrieval on a sample directory built by `ttiom-quality retrieval-sample` (`sample.json` and `prompt.ids.json`, `docs/REFDATA.md` § Qwen Teacher data). It loads and validates the sample before starting the engine, runs one engine at `context_length` = the sample's L with `reproducible=true`, sends one greedy `generate` (`temperature=0`, `max_tokens=min(8192, L - prompt_tokens)`), and parses the reply tokens with `model_data(ready.model).encoder().parse(tokens, thinking=True)`. Each fact is checked in the parsed content (`retrieved`) and in the parsed reasoning (`in_reasoning`); an unparsed reply (e.g. truncated before `</think>` or `<|im_end|>`) records `parsed: false` and all facts not retrieved. The report writes `summary.json`, `summary.md`, `retrieval/reply.json` (answer, reasoning, raw text, token ids, `final`), and one `history.jsonl` line with L, prompt tokens, fill share, retrieved count, completion tokens, `finish_reason`, and TTFT (information only). Exit 0 whenever the run completes.

### Matrix driver (`matrix`)

`ttiom-eval matrix [--cores 8,16] [--caps 64,128,default] [--host-forms mxfp4] [--kinds speed,batch-speed,quality] [--cells C:CAP:FORM,…] [--speed-runs N] [--dry-run]` plus the common options but `--cap-gib` and `--cores` (`python/src/ttiom/eval/matrix.py`) runs each kind over cells of cores × cap × Host Form:

- **Cells.** `--host-forms` defaults to `mxfp4` (`FORMS` in `matrix.py`). The defaults give 6 cells × 3 kinds, ordered by cores, then cap, then form (in the lists' order), each cell's kinds in `--kinds` order. A cell is named `<cores>c-<cap>-<form>` (e.g. `16c-default-mxfp4`). `--cells 8:64:mxfp4,16:default:mxfp4` lists them in its order and excludes `--cores`, `--caps` and `--host-forms`. A malformed or repeated cell, a core count other than 8 or 16, a cap other than a positive integer or `default`, an unknown form or kind, or `--cap-gib` is a usage error (exit 2).
- **Runs.** Each cell × kind is the kind's own code in process (`cli.run_kind`, shared with `abba`): `<kind> --out <out>/<cell>/<kind> --cold` with `speed --runs <speed-runs>` (default 3), `quality --configs default` or `batch-speed` as it is, then `--cap-gib <cap> --cores <c>`, the common options, every `--set`, and `--set host.form=<form>` last (the cell's form, so neither a `--set` nor the hardware table's row, `docs/engine.md` § Hardware defaults, picks it). Engines per cell: `speed` N, `batch-speed` 3, `quality` 1. `--timeout` given applies to every engine job; omitted, each kind's own.
- **Failures and resume.** A failed cell × kind (`oom_killed`, `gate_timeout`, `error`) leaves its `failed.json` and the next one runs; the exit is 1 after all have run, 0 when all are `ok`. With an existing `--out`, a cell × kind that has `summary.json` is skipped and its numbers read; any other existing `<kind>/` directory is renamed `<kind>.failed-<n>` (first free n) before it runs again. Nothing is deleted.
- **`--dry-run`** prints each cell × kind with its directory, the engine count and, per kind, an estimate: the median `wall_s` ÷ `engines` of that kind's non-`fake` lines in `$TTIOM_DATA_DIR/eval/history.jsonl` times the plan's engines of the kind ("no estimate" without such lines). It starts no engine and writes nothing. Every history line has `wall_s` (the report's finished − started, s), `engines` (the invocation's engine runs) and `fake`.
- **Report.** `<out>/summary.json` and `summary.md` are rebuilt from the cell directories after every cell × kind, so a stopped matrix keeps its partial report and a resumed one reads the same. `summary.json`: the common header (from the first `ok` kind's report), `plan` {`cells`, `kinds`, `speed_runs`, `engines`} and `cells` [{`name`, `cores`, `cap`, `host_form`, `kinds` {kind: {`status` (`ok`, a failure, or `not_run`), `reason`, `out`, `wall_s`}}, `row`, `telemetry` (`speed`'s median, the 21 fields)}]. One `history.jsonl` line at the end, also on exit 1: `kind` `matrix`, headline per cell `decode_tok_s` and `status`. `summary.md` has one row per cell, then one line per kind that is not `ok`; a value whose kind did not run, failed, or lacks the field is `n/a`:

| Column (`row` name) | Source |
|:--|:--|
| cores, cap, Host Form | the cell |
| decode tok/s (`decode_tok_s`), prefill tok/s (`prefill_tok_s`) | `speed` `decode_tok_s_median`, `prefill_tok_s` |
| TTFT p50 s at 1 and 32 (`ttft_ms_p50_1`, `ttft_ms_p50_32`), aggregate tok/s at 32 (`aggregate_tok_s_32`) | `batch-speed` `sessions-1`, `sessions-32` |
| KL, top-1, NLL (`kl`, `top1`, `nll`) | `quality` `default` |
| Hot, Host Cache, Offline | telemetry `decode_<tier>_rate` (`prefill_<tier>_rate`) |
| SSD MB/tok demand, Promotion, prefetch | telemetry `decode_ssd_<class>_bytes_per_token` |
| stall ms/step (prefill s) | `decode_stall_ms_per_step` (`prefill_stall_ms` ÷ 1000) |
| demand read ms (queue ms) | `decode_demand_read_ms_mean` (`decode_demand_queue_ms_mean`): the read efficiency; queue time is reported, not bounded |
| peak RSS ÷ cap (`peak_rss_ratio`) | max over the cell's per-config `memory` objects of `peak_rss` ÷ `cap_bytes` |
| ledger ratio (`ledger_ratio`) | the value farthest from 1 |
| cap honoured (`cap_honoured`) | yes if every `memory` says true, no if any says false, else `n/a` |
| OOM kills (`oom_kills`) | `oom_killed` runs, the `failed.json` of the current and the `.failed-<n>` directories included |
| max drive °C (`max_drive_temp_c`) | max over the current directories' `memory.tsv` `<nvmeN>_temp` and the `machine` states |
| max end load1 (`load1_end_max`) | max `load1` at the end of the cell's engine runs (`machine.per_run`): a cell is valid when it is < 16 |
| wall min (`wall_s`) | Σ the cell's kinds' `wall_s` |
| status (`status`) | `ok`, or each kind that is not, with its status |

### A-B-B-A runner (`abba`)

`ttiom-eval abba --kind speed|batch-speed|quality [--rounds N] [--sessions N] [--a K=V]… [--b K=V]… [--a-arg ARG]… [--b-arg ARG]… [--a-engine F] [--b-engine F] [--a-model FILE] [--b-model FILE]` plus the common options (`python/src/ttiom/eval/abba.py`) measures arm B against arm A on one kind:

- **Runs.** Round k runs slots 1–4 as A, B, B, A (default 2 rounds), each the kind's own code in process (`cli.run_kind`, shared with `matrix`) on one fresh engine: `<kind> --out <out>/r<k>-<slot>-<arm> --cold` with `speed --runs 1`, `batch-speed --sessions N` (default 32) or `quality --configs default`, the cell and common options (`--spec`, `--drafter` included) passed through, the arm's `--engine` and `--model` (default: the common ones), every common `--set`, the arm's keys as `--set` (so they win), then the arm's `--a-arg`/`--b-arg` arguments at the end (a kind option of one arm: `--b-arg=--cache-mark=4000`). With neither `--a` nor `--b` the arms are equal: an A-A check. `--timeout` given applies to every engine job; omitted, each kind's own. Each run directory is an ordinary kind report, and the kinds' own `history.jsonl` lines stay.
- **Metrics** (direction d: +1 higher is better, −1 lower): `speed` `decode_tok_s_median`, `decode_tok_s_rate` and `prefill_tok_s` (+1); `batch-speed` `sessions-N` `aggregate_tok_s` (+1); `quality` `default` `kl` (−1) and `top1` (+1).
- **Statistic.** Per round r = ((B₁ + B₂) ÷ (A₁ + A₂))^d (A₁ slot 1, B₁ slot 2, B₂ slot 3, A₂ slot 4); `gain` = median of the rounds' r − 1, positive when B is better; `noise` = the largest |X₁ − X₂| ÷ ((X₁ + X₂) ÷ 2) over both arms of every round; `beyond_noise` = |`gain`| > `noise`. Example: A 10.0, 10.2 and B 10.6, 10.5 give r = 21.1 ÷ 20.2 = 1.04455, `gain` +0.0446, `noise` 0.2 ÷ 10.1 = 0.0198, `beyond_noise` true. A metric missing or `null` in any run of a complete round has null statistics.
- **A failed run** (`oom_killed`, `gate_timeout`, `error`, with its `failed.json`) ends the invocation: no later run starts, the report has the runs so far and statistics over complete rounds only, no `abba` history line, exit 1.
- **Older builds.** A build whose `config` event lacks `moe.host_fill` (before the Host Cache fill) is served after `cache_loaded`, without waiting for `host_cache_loaded`. It has no cap key and no affinity-mask topology, so it runs only at `--cap-gib default --cores 16`; its telemetry fields are `n/a`. `speed`, `quality` and `batch-speed` (so `abba` over them) serve protocols 1 to 6, since they send only protocol 1's requests. Every other kind requires protocol 6. A build without the SSD counters gets batch-speed's four SSD figures `n/a`, and one without the skip counters quality's skip shares 0.
- **Report.** `summary.json`: the common header (from the first run's), `abba` {`kind`, `rounds`, `arms` {`A`, `B`: {`engine`, `model_dir`, `keys`, `args`}}, `cell`}, `runs` [{`round`, `slot`, `arm`, `out`, `status`, `reason`, `started`, `finished`, `metrics`, `telemetry` (the 21 fields; not for `quality`), `memory`, `machine`}] and `statistics` {metric: {`direction`, `ratios`, `gain`, `noise`, `beyond_noise`}}. `summary.md`: the runs in order with start time, load1 start→end, status, the metrics and (not for `quality`) the decode Hot / Host Cache / Offline rates, stall ms per step, prefill stall, demand read and queue means and SSD bytes per decode token by class; then one row per metric. One `history.jsonl` line, `kind` `abba`, headline per metric `gain`, `noise`, `beyond_noise`.
- Read an `abba` together with its runs' end load, and re-run when any end load1 is ≥ 16 (unless no other job loaded the machine).

## Long Gate (`ttiom-eval longgate`)

Long-context accuracy gate (`015-QW4-PERF/LONG-GATE`) superseding the historical `LONG-CHECK` workflow below. Checks a candidate build or `--set` toggle against the recorded pre-Epic baseline across 8K–500K on hash-locked fixtures (`data/longgate/qwen4.json`) and emits `<out>/summary.json` and `<out>/report.md` with a pass/fail verdict.

### CLI and exit codes

```sh
# Reduced level (256K): Exact (default) or Reordered (+ 500K needle smoke)
uv run --project python ttiom-eval longgate --level reduced --class exact \
    --baseline "$TTIOM_DATA_DIR/longgate/baseline/9fc39965225d-e64ad2bb" \
    --engine build/ttiom --model /v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf --cap-gib default
uv run --project python ttiom-eval longgate --level reduced --class reordered \
    --baseline "$TTIOM_DATA_DIR/longgate/baseline/9fc39965225d-e64ad2bb" \
    --engine build/ttiom --model /v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf --cap-gib default

# Full level (500K): Numeric Budget (default)
uv run --project python ttiom-eval longgate --level full --class numeric --jobs 1 \
    --baseline "$TTIOM_DATA_DIR/longgate/baseline/9fc39965225d-e64ad2bb" \
    --engine build/ttiom --model /v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf \
    --cap-gib default --out "$TTIOM_TMP_DIR/longgate-full"

# Record a new baseline + R / R_k calibration (bf16 KV)
uv run --project python ttiom-eval longgate --level full --record-baseline --jobs 1 \
    --engine build/ttiom --model /v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf \
    --cap-gib default --out "$TTIOM_DATA_DIR/longgate/baseline/<short12>-<model_sha256[:8]>"
```

- **Fixed workload:** `ttb1`, primary MXFP4 GGUF (`--model`), `--spec 0`, 1 Session, greedy, `qwen4.kv_format=bfp8_b` (default), `--cap-gib default`. Each engine job runs internally through `scripts/device-run --device` (do not pass `--lock device` to `cswremote`).
- **Options:** `--level reduced|full`, `--class exact|reordered|numeric` (default: `exact` for `reduced`, `numeric` for `full`), `--baseline DIR`, `--record-baseline` (requires `--level full`), `--checks a,b,c,d,e`, `--jobs N`, `--manifest FILE` (default `data/longgate/qwen4.json`), `--baseline-record FILE`, plus common `--engine`, `--model`, `--set`, `--out`, `--cap-gib`, `--timeout` (default and max 1,350 s).
- **Hash lock:** verifies sha256 of every required fixture and Teacher rows file against `data/longgate/qwen4.json` before starting the first engine; any mismatch exits 1 naming the file.
- **Exit codes:** `0` pass (or `--record-baseline` completed), `3` fail (completed), `1` tool/engine/hash error, `2` usage error, `4` incomplete (`--jobs N` stopped with pending jobs remaining).

### Levels, checks, and Change Classes

| Check | What it measures | Reduced (`256K`) | Full (`500K`) |
|---|---|---|---|
| `a` | Masked KL, top-1, confident top-1, PPL vs Teacher on Teacher `set` + six 2,048-position depth spans (`8k`, `32k`, `64k`, `128k`, `192k`, `263k`) | all | all |
| `b` | Self-drift: depth-only greedy `T=512` decode + forced KL vs baseline (`R` / `R_k` from baseline vs `qwen4.kv_format=bf16`) | `256k` | `128k`, `256k`, `384k`, `500k` |
| `c` | 8 planted needles + 2 two-hop chains at 95% fill (`max_tokens` 8,192 greedy; forced `</think>` + 1,024 answer tokens on `finish_reason == "length"` without `</think>`) | `256k` seed 1 (+ `500k` seed 1 under `reordered`) | `256k`, `384k`, `500k` × seeds 1–3 |
| `d` | Agentic replay (`opencode`, `omp`): schema validity, tool/arg match, call-token KL vs Teacher (256K) and baseline | `256k`, 8 cuts/harness | `256k` and `500k`, all cuts (35/36 `opencode`, 27/27 `omp`) |
| `e` | Probe: QSA top-512 selection agreement + exact tie-set self-check, router top-8 flips, GDN state relative Frobenius drift | `128k`, `256k` | `128k`, `256k`, `500k` |

- **`exact`:** every engine output bitwise equal to the baseline (score rows, decoded tokens, needle and agentic replies, probe files).
- **`reordered`** (`--level reduced --class reordered`): paired 95% CIs (64-position blocks, 4,000 resamples; `run - baseline`) at `8k` and `263k` depth spans show no degradation vs baseline (`kl` CI `lo <= 0`, `top1` and `conf_top1` CIs `hi >= 0`, allowing strict improvement); `256k` self-drift forced `mean_kl <= 2 * R` (with `first_difference` and `first_diverge_margin` reported); `256k` and `500k` seed 1 needles gate on retrieving every direct planted fact (`fact:*`, `== 0` missed baseline direct facts) while reporting two-hop chains (`chains_retrieved`, `chains_total`, `missed_chains`) diagnostically (`--level full --class numeric` continues to gate both direct facts and two-hop chains across all 3 seeds); agentic `256k` schema validity `100%` and tool/argument match `>= -2 pp` vs baseline (with per-cut diffs/margins reported); Check (e) enforces exact QSA top-512 self-check while reporting GDN state drift and router/QSA flip counts.
- **`numeric`** (`--level full --class numeric`) — **Numeric Budget** (point estimates against baseline):

| Check | Scope | Numeric Budget bound |
|---|---|---|
| `a` | Teacher `set`, pooled `spans_all`, and each individual depth span | masked KL ≤ `1.25×` baseline |
| `a` | Teacher `set` and pooled `spans_all` | top-1 ≥ `−0.5 pp`, confident top-1 ≥ `−0.2 pp`, PPL ≤ `+1%` |
| `b` | Self-drift at `256k`, `384k`, `500k` | forced `mean_kl` ≤ `2 × R` at that depth (`R_k` recorded for diagnostics) |
| `c` | `256k`, `384k`, `500k` × seeds 1–3 | retrieves every needle and two-hop chain the baseline retrieves |
| `d` | `256k` and `500k` pooled | schema validity `100%`, tool/argument match ≥ `−2 pp` vs baseline |
| `e`, `d` KL | Probe metrics and call-token KL | reported (not budgeted) |

### Fixed job plan and resume

Each job runs one engine process (≤ 1,350 s wall excluding `scripts/device-run` lock wait) and writes `<out>/<job>/done.json` with a SHA-256 input hash (job spec, engine binary hash, model hash, `--set` overrides, manifest digests). Rerunning with the same `--out` skips completed jobs whose input hash matches; pass `--jobs 1` in a loop until exit `0` or `3` (exit `4` means more jobs remain) so long runs stay resumable and Claims stay touched.

- **`--level reduced --class exact` (2 jobs):** `reduced-long` (`a,e,b`, `L=266,240`), `reduced-needles-agent` (`c,d`, `L=262,144`).
- **`--level reduced --class reordered` (3 jobs):** the 2 reduced jobs plus `smoke-needles-500k` (`c`, `L=524,288`).
- **`--level full` (14 jobs at `L=524,288`, plus `full-drift-cal-bf16` under `--record-baseline`):** `full-long` (`a,e,b`), 9 single-depth needle jobs `full-needles-{256k,384k,500k}-s{1,2,3}` (`c`), 4 agentic jobs `full-agent-{opencode,omp}-{256k,500k}` (`d`), and `full-drift-cal-bf16` (`b` with `qwen4.kv_format=bf16`, `--record-baseline` only).

### Recorded pre-Epic baseline and refresh procedure

- **Recorded baseline (`data/longgate/qwen4-baseline.json`):**
  - `commit`: `9fc39965225dbf107a6ce72eddafeafe33569c1a` (pre-Epic numerics + `PROBE`, `ttiom_dirty: false`)
  - `tt_metal_packages`: `tt-metalium=0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo tt-nn=0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`
  - `model_sha256`: `e64ad2bbc909b162769d85741e0a9dd1fec56d2eea714b893dbbdfa21e7f9545` (`/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf`)
  - `baseline_dir`: `longgate/baseline/9fc39965225d-e64ad2bb` (on `ttb1` under `$TTIOM_DATA_DIR`)
  - `summary_sha256`: `c03bea54cfb7c7200c713a1cc260f33943429d26dbfa43973b5e651022049fbf` (`manifest_sha256`: `5aada68740eb89e4146ab65eb71ea0d2a4b96e2d8eb06157f9876a4adac37979`)
  - **Telemetry:** all 15 jobs `done`, total wall 7,462.2 s (14 `bfp8_b` jobs: 6,906.2 s, max 811.74 s `full-long`, peak RSS 17.82–29.85 GiB, `cap_honoured: true`, `100.0%` Hot share; `full-drift-cal-bf16`: 556.00 s, peak RSS 28.78 GiB, `cap_honoured: true`, `95.8%` Hot share due to doubled BF16 KV).
  - **Determinism rerun:** `--level reduced --class exact` against `9fc39965225d-e64ad2bb` exited `0` (`verdict: pass`, 19/19 budget rules passed; `reduced-long` 367.37 s / 21.28 GiB, `reduced-needles-agent` 858.99 s / 37.80 GiB, 100.0% Hot share).

| Depth | Boundary token | `R_k` (bf16 KV forced KL) | `R` (pooled floor) | Numeric Budget drift bound (`2 × R`) |
|---|---:|---:|---:|---:|
| `128k` | 130,188 | 0.010159 | 0.010159 | — (diagnostic) |
| `256k` | 261,334 | 0.003188 | 0.007169 | 0.014338 |
| `384k` | 392,879 | 0.009228 | 0.009228 | 0.018456 |
| `500k` | 511,866 | 0.006101 | 0.007169 | 0.014338 |

- **Recorded `C3-GPTQ-v1` baseline (`data/longgate/qwen4-c3-gptq-v1-baseline.json`, `015-QW4-PERF/C3-LONGGATE-256K-NEEDLES`):**
  - `commit`: `6f1eb7b0044732855ca617147d43dfa35c306697` (`ttiom_dirty: false`, default `qwen4.qsa.topk_desc=true`)
  - `tt_metal_packages`: `tt-metalium=0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo tt-nn=0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`
  - `model_sha256`: `725e55435190848c56451b51d606e108be42e56c7fd2c42290ad343499c77600` (`/v/data1/models/qwen4-35b-a3b-card/qwen4-35b-a3b-c3-gptq-v1.card.gguf`)
  - `baseline_dir`: `longgate/baseline/6f1eb7b00447-725e5543` (assembled on `ttb1` under `$TTIOM_DATA_DIR` and mirrored to `beha:$TTIOM_DATA_DIR/longgate/baseline/6f1eb7b00447-725e5543`)
  - `summary_sha256`: `94f2ab431b965eaa02f76cb5145cba237eb66f1c87cf18b0058d83f60aac7b6b` (`manifest_sha256`: `5aada68740eb89e4146ab65eb71ea0d2a4b96e2d8eb06157f9876a4adac37979`)
  - **QSA top-k order finding (`012b77b9` `QSA-TOPK-FAST` vs `qwen4.qsa.topk_desc`):** Bisect across `43542ef9..d44a4a09` isolated a `C3-GPTQ-v1` `needles_256k_s1` regression (`8/8` facts, `2/2` chains → `7/8` facts, `1/2` chains) to `012b77b9`'s switch from `QsaTopkOrder::FusedBf16` to `QsaTopkOrder::AscendingId` (Reordered; identical top-512 block set, different `qsa_attention_groups` softmax reduction order). Across all 9 needle prompts, `AscendingId` (`qwen4.qsa.topk_desc=false`) collapsed two-hop chain recovery from **`15/18` (`83.3%`)** to **`5/18` (`27.8%`)** (while keeping `66/72` facts). Defaulting `qwen4.qsa.topk_desc=true` (`FusedBf16` / `DescendingScore`) restores `66/72` facts and `15/18` chains bit-for-bit (`256k_s1` `8/8` facts, `2/2` chains, `tokens_sha256 = 5fd254a3…`); `qwen4.qsa.topk_desc=false` remains opt-in for Tier-2 speed (`0.53–0.65 ms/step`).
  - **Telemetry:** all 15 jobs `done`, total wall 8,983.7 s (14 `bfp8_b` jobs: 5,134.0 s, max 700.70 s `full-long`, peak RSS 19.32–30.59 GiB, `cap_honoured: true`, `100.0%` Hot share; `full-drift-cal-bf16` run on `beha` with `CALIBRATION_TIMEOUT_S = 5400`: 3,849.66 s, peak RSS 29.95 GiB, `cap_honoured: true`, `95.6%` Hot share due to doubled BF16 KV).

| Depth | Boundary token | `R_k` (bf16 KV forced KL) | `R` (pooled floor) | Numeric Budget drift bound (`2 × R`) |
|---|---:|---:|---:|---:|
| `128k` | 130,188 | 0.001481 | 0.007343 | — (diagnostic) |
| `256k` | 261,334 | 0.003018 | 0.007343 | 0.014686 |
| `384k` | 392,879 | 0.016323 | 0.016323 | 0.032646 |
| `500k` | 511,866 | 0.008550 | 0.008550 | 0.017099 |

- **Baseline refresh procedure:** (1) Build a clean engine (`ttiom_dirty: false`) on `ttb1` and record its 40-hex commit SHA and installed `tt-metal` deb versions; (2) run `ttiom-eval longgate --level full --record-baseline --jobs 1 --out "$TTIOM_DATA_DIR/longgate/baseline/<short12>-<model_sha256[:8]>"` until exit `0` (non-calibration jobs remain capped at `MAX_TIMEOUT_S = 1350`; `job.calibration` [`full-drift-cal-bf16`] allows `CALIBRATION_TIMEOUT_S = 5400`); (3) verify determinism with `--level reduced --class exact --baseline <dir>` (must exit `0`, `verdict: pass`); (4) copy `<dir>/qwen4-baseline.json` (with 40-hex `commit` and full `tt_metal_packages`) to `data/longgate/qwen4-baseline.json` (portable MXFP4) or `data/longgate/qwen4-c3-gptq-v1-baseline.json` (`C3-GPTQ-v1`) keeping both copies identical, and update this section and `docs/BENCHMARKS.md`.

### Integration validation (`015-QW4-PERF/LONG-GATE/VALIDATE`)

Validated end-to-end on `ttb1` at commit `6bd4f4ada61ce63e946e7a2bb889166794fa5b1a` (`tt-metal` `e2c005851b`, `qwen4.gr.fused=true` + `OP-GR-CHUNK-MULTIROW` + `HEAD` + `FIX-PROBE-FUSED-GR`, Numeric toggles off) against baseline `9fc39965225d-e64ad2bb` with `$TTIOM_MODEL`, `--spec 0`, 1 Session, greedy, BFP8_b KV (unless noted), `--cap-gib default`. All run directories live under `$TTIOM_DATA_DIR/longgate/validate/6bd4f4ada61c-261219/` on `ttb1`. No job-plan adjustments were required (`runner.py` unchanged; every job finished in ≤ 780.50 s vs the 1,350 s limit and every BFP8_b KV job held `100.0%` Hot share and `cap_honoured: true`).

| Suite / directory | Level / class | Exit / verdict | Jobs | Total wall | Max job wall | Peak RSS (GiB) | Hot share | `cap_honoured` |
|---|---|---|---:|---:|---:|---:|---:|---|
| `reduced-exact` | `reduced` / `exact` | `3` / `fail` (`3/19`, Reordered GR) | 2 | 1,123.6 s (18.7 m ≤ 30 m) | 778.15 s | 21.28–37.89 | 100.0% | `true` |
| `reduced-reordered` | `reduced` / `reordered` | `0` / `pass` (`13/13`) | 3 | 1,498.9 s (25.0 m ≤ 52.5 m) | 780.50 s | 20.67–37.89 | 100.0% | `true` |
| `full-numeric` | `full` / `numeric` | `3` / `fail` (`28/33`) | 14 | 5,539.5 s (92.3 m ≤ 180 m) | 767.26 s | 17.85–29.86 | 100.0% | `true` |
| `full-resume` | `full` / `numeric` (`--jobs 1` → resume) | `4` → `3` / `fail` (`28/33`) | 1 + 13 | 5,540.5 s (92.3 m) | 765.00 s | 17.84–29.86 | 100.0% | `true` |
| `sens-bf16-kv` | `full` (`b`) / `exact` (`kv_format=bf16`) | `3` / `fail` (`1/12`) | 1 | 516.7 s | 516.74 s | 28.82 | 96.5% | `true` |
| `sens-bf16-kv-unfused` | `full` (`b`) / `exact` (`gr.fused=false`, `kv_format=bf16`) | `3` / `fail` (`1/12`) | 1 | 556.3 s | 556.34 s | 28.78 | 95.8% | `true` |
| `sens-numeric-fail` | `full` (`a,b`) / `numeric` (`qwen4.fp32=`) | `3` / `fail` (`12/17`) | 1 | 630.9 s | 630.87 s | 24.35 | 100.0% | `true` |
| `probe-exactness` | 256K `probe` off vs on (`L=266,240`) | bitwise equal | 2 | 165.4 s / 165.7 s | 165.69 s | 20.74 / 20.66 | 100.0% | `true` |

- **Completeness, 524,288 residency, and full-numeric observation:** `full-numeric/summary.json` contains all checks `(a)–(e)` at every specified depth, seed, and cut count (`a`: set + 6 depth spans; `b`: `128k`/`256k`/`384k`/`500k`; `c`: 3 depths × 3 seeds; `d`: 62 cuts at `256k` and 63 cuts at `500k`; `e`: `128k`/`256k`/`500k` with `qsa_self_check_pass: true` at all 3 depths) and all 33 Numeric Budget rows. All 14 `context_length=524,288` jobs ended with zero OOM kills, `cap_honoured: true`, `100.0%` Hot share, and peak RSS 17.85–29.86 GiB. On `6bd4f4ada61c` (`qwen4.gr.fused=true` + `OP-GR-CHUNK-MULTIROW` + `HEAD`), `reduced-reordered` passed `13/13` (including `smoke-needles-500k` `8/8` facts + `2/2` chains, `20.67 GiB`, `100.0%` Hot), while `full-numeric` flagged 5 rules (`numeric.a.conf_top1_delta_pp` `spans_all` `-0.3085 pp`, `numeric.a.ppl_delta_pct` `spans_all` `+1.613%`, `numeric.c.needles_s3` `256k` 2 missed, `numeric.c.needles_s1` `384k` 7 missed, `numeric.c.needles_s2` `500k` 3 missed), demonstrating full Numeric Budget detection (engine regression triage is outside `VALIDATE` scope).
- **Resume & `--jobs 1` (`full-resume`):** `--level full --class numeric --jobs 1` ran only `full-long` (`765.00 s`) and exited `4` (`verdict: incomplete`, 1 `done` + 13 `pending`). Rerunning without `--jobs` skipped `full-long` (`done.json` mtime and `wall_s` unchanged) and finished with `42/42` exact-mode rules passing against `full-numeric` (`918/918` probe/score/drift/agentic files bitwise identical; all 9 needle replies identical in tokens/text/finish reason, differing only in timing/cache metadata).
- **Hash lock:** tested against temporary symlinked data roots under `$TTIOM_TMP_DIR/longgate-validate-tmp/tamper/` (deleted after test; live `$TTIOM_DATA_DIR` untouched, `35/35` manifest entries verified). Flipping 1 byte in a copy of `longgate/needles/262144-s1/prompt.ids.json` exited `1` in `0.855 s` naming `needles_262144_s1_ids` before any engine started; flipping 1 byte in a copy of `teacher-qwen4/set/teacher.tsv` exited `1` in `0.736 s` naming `teacher_set_rows` before any engine started.
- **Sensitivity (`bf16` KV and Numeric Budget failure):**
  - `qwen4.kv_format=bf16` failed `--class exact` (exit `3`) under both default fused GR (`sens-bf16-kv`: `128k` `0.004245` / `-58.2%`, `256k` `0.002920` / `-8.4%`, `384k` `0.010994` / `+19.1%`, `500k` `0.007378` / `+20.9%` vs `rk_by_depth`; pooled 4-depth mean `0.006384`, `-10.9%` vs baseline `R_overall = 0.007169`; `9,116/10,240` experts loaded, `96.5%` Hot) and unfused control (`sens-bf16-kv-unfused`: `128k` `0.013502` / `+32.9%`, `256k` `0.003079` / `-3.4%`, `384k` `0.006684` / `-27.6%`, `500k` `0.007865` / `+28.9%` vs `rk_by_depth`; pooled 4-depth mean `0.007783`, `+8.6%` vs baseline `R_overall = 0.007169`, within ±10%; `8,895/10,240` experts loaded, `95.8%` Hot). At `256k` (no single-position outliers) both runs are within 10% of `rk_by_depth`; at `128k`/`384k`/`500k`, doubled BF16 KV at `L=524,288` leaves ~1,124–1,349 experts Cold (`hot_share < 100%`), introducing async Cold-Expert promotion variance on high-leverage positions (`130667`, `393055`, `512243`).
  - `qwen4.fp32=` (`sens-numeric-fail`, `--level full --checks a,b --class numeric`) exited `3` (`verdict: fail`, `12/17` passed), naming all 5 failing rules in `summary.json` and `report.md`: `numeric.a.top1_delta_pp` (`spans_all`: `-0.5127 pp`), `numeric.a.conf_top1_delta_pp` (`set`: `-0.3407 pp`; `spans_all`: `-0.4999 pp`), and `numeric.a.ppl_delta_pct` (`set`: `+1.6063%`; `spans_all`: `+3.2655%`).
- **256K Probe Exactness (`probe-exactness`):** `long500.ids.json` at `L=266,240`, `depth=262,144`, `start=262,128`, `positions=[262128,262133,262138,262143]` (prefix prefill + 16-pos `score` + 32-tok greedy `complete`) with `probe` OFF (`165.41 s`, `20.74 GiB`) vs ON (`165.69 s`, `20.66 GiB`, 301 files): `16/16` score rows bitwise equal, `32/32` decoded tokens bitwise equal, `final` events (minus `final.probe`, timing/rate fields, cache `expires_at`, and unseeded `seed`) bitwise equal, and `compare_probe_dirs()["qsa_self_check_pass"] == True` across all 10 QSA layers × 4 positions.

## Long-horizon checks (`007-QWEN4-35B/QWEN-PERF/FIXES/LONG-CHECK`, superseded by Long Gate)

> **Superseded:** `ttiom-eval longgate` (`## Long Gate` above) supersedes `LONG-CHECK` for all `015-QW4-PERF` and subsequent work. The `032fb623` baselines and `R = 0.00923` / `0.00693` values below are **historical only** (not current). The underlying `ttiom-eval quality --last` and turn-by-turn `ttiom-eval drift` commands remain available for targeted Prompt Cache debugging.

Two checks every QWEN-PERF fix and REMEASURE run against main, beside the Teacher set, so that a change that keeps short-context quality but drifts in long agent sessions is caught. Both use the Qwen long agent sample (`$TTIOM_DATA_DIR/teacher-qwen4/long/`, one segment `long` of 263,604 ids, Teacher rows at every position) cut to the first 129,024 ids, what fits `context_length` 131,072 with room to decode.

### Check 3: long-sample KL at depth (`quality --last`)

```sh
ttiom-eval quality --model "$TTIOM_MODEL" --teacher-set long --first 129024 --last 2048 --prefix-prefill \
    --configs default --cap-gib 48 --baseline $TTIOM_DATA_DIR/eval/LONG-CHECK-baseline-032fb623-long
```

Positions 126,975 … 129,022 (2,048 rows), the 126,975-id history prefilled by one generate, the rows scored from its Restore Point. Pass (`QWEN-PERF/plan.md` decision 3): KL ≤ main's (0.12631) + 0.002 and no confident top-1 drop whose 95 % paired interval excludes 0; a bit-exact change: `default/run.tsv` byte-identical to the baseline's `teacher.tsv` (`cmp`).

### Check 4: multi-turn drift (`ttiom-eval drift`)

`ttiom-eval drift [--teacher-set NAME | --ids FILE] [--first M] [--start S] [--depths K] [--tokens T] [--baseline DIR]` plus the common options (`python/src/ttiom/eval/drift.py`; one config, `default` plus `--set`; not Reproducible Mode; `--timeout` 1800). It replays the transcript as the agent session it was and decodes greedily at K depths:

- **Transcript:** the set's one segment (default `long`), its first M ids (default `context_length` − 2,048 = 129,024). **Turn boundaries:** the position right after each occurrence of Qwen4's `generation_prompt` (`python/src/ttiom/models.py`: `<|im_start|>assistant\n<think>`, 280 in the sample), found on the original ids.
- **Depths:** targets tₖ = S + k(E − S)/(K − 1), E = M − T, each depth bₖ the last boundary ≤ tₖ; K distinct, else an error. Defaults S 8,192, K 8, T 512 give 7,795; 24,469; 42,533; 56,668; 76,930; 92,201; 111,235; 128,270 (115 turns up to the last).
- **Replay** (one engine; every request `tokens` with `cache.history_end` its prompt length, so the Prompt Cache carries each turn from the previous one): per boundary b in order a generate of ids[0:b] (`max_tokens` 1, temperature 0), request `r<turn>`. At a depth instead: `d<k>-pre`, a generate of ids[0:b − 1] (a Restore Point at b − 1); `d<k>-gen`, ids[0:b] with `max_tokens` T, temperature 0, `ignore_eos` → tokens D; `d<k>-score`, `score(ids[0:b] + D, start=b − 1)` → T rows, positions b − 1 … b + T − 2 (its `cached_tokens` must be b − 1). The next turn continues the transcript (D dropped).
- **Report:** `summary.json` `drift` {`sha256` of the cut ids, `M`, `S`, `K`, `T`, `boundaries`, `depths`, `targets`}; `results` `depths` [{`depth`, `target`, `turn`, `tokens` (D), `finish_reason`, `decode_tok_s`, `rows`}], `requests` [{`id`, `type`, `prompt`, `cached_tokens`, `prefill_ms`, `wall_s`}], `walls` {`replay_s`, `decode_s`, `score_s`}; `default/rows.tsv` (segments `d1` … `dK`, absolute positions) and `default/events.jsonl` (the score events as received).
- **`--baseline DIR`** (another drift report; the same `sha256`, M, S, K, T, boundaries and depths, else an error before the first request): where D ≠ D_base, `d<k>-forced` scores ids[0:b] + D_base too (`default/forced.tsv`); where equal, the own rows serve. Per depth: `first_difference` (token index, or null), `tokens_equal`, `rows_equal` (every score event field but `id`), and `forced` {`positions`, `mean_kl` KL(baseline ‖ this) over the baseline's top 64, `agreement` top-1}; `compare` {`bitwise_equal` (tokens, rows and the `cached_tokens` sequence of the non-forced requests), `mean_kl` over all K·T positions, `max_depth_mean_kl`, `agreement`}.
- **Pass rules** (user-approved): a bit-exact change: every token and row bitwise equal at every depth (`compare.bitwise_equal`). A numerics-changing change: `compare.mean_kl` ≤ max(0.005, R) = 0.00923 overall, and at each depth k `forced.mean_kl` ≤ 2 · max(max(0.005, R), R_k), where R_k is R's run at that depth (user decision 2026-12-12; table below). A miss goes to the user with the numbers before merge. `drift` reports the numbers; it gives no verdict.

### Baselines and R (historical)

The historical `LONG-CHECK` baselines below were built from main `032fb623` on `tt-metalium` `0.81.0~dev20261013+1144.e2c005851b` (`LONG-CHECK-REBASELINE`, 2026-12-14, on `ttb1` with `--cap-gib 48`). They are **historical only** and superseded by the Long Gate baseline (`data/longgate/qwen4-baseline.json`, `## Long Gate` above).

| baseline | path | from |
|---|---|---|
| check 3 | `$TTIOM_DATA_DIR/eval/LONG-CHECK-baseline-032fb623-long/teacher.tsv` (+ `.seg.json`, 2,048 rows, sha256 `4d10abe2…`) | run 1: KL 0.12631, KL p99 3.4555, top-1 93.31 %, conf. top-1 97.61 % against the Teacher |
| check 4 | `$TTIOM_DATA_DIR/eval/LONG-CHECK-baseline-032fb623-drift/` (`default/rows.tsv`, sha256 `5d4eb323…`) | run 2: decode 23.27 → 22.60 tok/s; replay 141.5 s, decode 178.9 s, score 41.3 s |

`LONG-CHECK-REBASELINE` runs on 2026-12-14 (main `032fb623`, `tt-metalium` `e2c005851b`, `ttb1`, `--cap-gib 48`):

| run | what | wall | written | result |
|---|---|---|---|---|
| 1 | check 3 on main | 113 s | 2.2 MB | 2,048 rows, `cached_tokens` 126,975; KL 0.12631, top-1 93.31 %, conf. top-1 97.61 % |
| 2 | drift on main | 377 s | 13.0 MB | 8 depths × 512 tokens; decode 23.27 → 22.60 tok/s; replay 141.5 s, decode 178.9 s, score 41.3 s |
| 3 | drift on main with `qwen4.kv_format=bf16`, baseline run 2 | 429 s | 17.4 MB | R = 0.00923, top-1 agreement 97.71 % |

R is the mean KL(main ‖ main with bf16 KV) over the 4,096 decoded positions: **R = 0.00923** (`0.009227`), top-1 agreement 97.71 %. The overall threshold is therefore max(0.005, R) = 0.00923. The per-depth values R_k, and the per-depth bounds of the pass rule that follow from them:

| depth | 7,795 | 24,469 | 42,533 | 56,668 | 76,930 | 92,201 | 111,235 | 128,270 |
|---|---|---|---|---|---|---|---|---|
| R_k mean KL | 0.021584 | 0.004115 | 0.011985 | 0.002847 | 0.016283 | 0.001772 | 0.007027 | 0.008205 |
| agreement | 97.07 % | 98.05 % | 97.46 % | 97.85 % | 96.88 % | 98.44 % | 97.46 % | 98.44 % |
| first difference | 124 | 85 | 55 | 2 | 9 | 71 | 5 | 111 |
| per-depth bound 2 · max(0.00923, R_k) | 0.04317 | 0.01845 | 0.02397 | 0.01845 | 0.03257 | 0.01845 | 0.01845 | 0.01845 |

Self-checks (runs 4 and 5 against the new baselines) passed: run 4 `default/run.tsv` is byte-identical (`cmp`) with paired deltas 0; run 5 `compare.bitwise_equal` is true at all 8 depths. Peak RSS was 19.1 GiB (quality) and 27.5–29.1 GiB (drift) under `--cap-gib 48`, with `cap_honoured` true on every run.

History: the previous baselines (`$TTIOM_DATA_DIR/eval/LONG-CHECK-baseline-long`, sha256 `2b9a040d…`, KL 0.13353, top-1 93.70 %, conf. top-1 98.04 %; and `LONG-CHECK-baseline-drift`, R = 0.00693, bounds 0.03317 / 0.04330 / 0.01386×6) were built on 2026-12-12 from main `636b8e4f` + LONG-CHECK (build `47748993`) on `tt-metalium` `670c211f1e` before `DENSE-DS-CONFIGS`.

## Speculation identity check (`ttiom-eval spec-identity`)

`ttiom-eval spec-identity [--teacher-set NAME | --ids FILE] [--contexts L,...] [--lines FILE] [--max-lines N] [--tokens T] [--modes greedy,seeded] [--seeds S,...] [--tie M]` plus the common options (`python/src/ttiom/eval/spec_identity.py`; `--spec K` defaults to 3, ≥ 1; `--timeout` 7200). Checks token-for-token identity of `--spec K` against `--spec 0` across transcript cuts and/or captured server traces:

- **Engines:** `spec0` then `specK`, one engine at a time serving the same requests in order. Both engines (and `spec0-score`) launch with `--set spec=K` and `--set placement.policy=static` (unless `placement.policy` is explicitly overridden via `--set`) so the Drafter's KV, `cache_slots`, and Hot/Cold expert placement match identically on partial-Hot `bfp8_b` models; `spec0` turns speculation off per request (`"spec": 0`). Common `--set` applies to both (e.g. `--set reproducible=true`).
- **Transcript cuts:** the one segment of `--ids` or of the Model's `--teacher-set` (default `long`); for each L in `--contexts` (default `8192,32768,131072`), prompt `ids[0:b]` where b is the last turn boundary ≤ L − T (`drift.boundaries` on `generation_prompt`; none is an error). Generates with `max_tokens` T (default 512) and `ignore_eos` true.
- **Captured lines (`--lines FILE`):** a plain JSONL of `generate` lines or a server log (`engine_traffic` `dir` `in` lines of type `generate`), picking `--max-lines N` (default 6) evenly spaced in file order. Sent as `tokens` (`parts` and `text` encoded via `ttiom.tokenizer` as `docs/ENGINE-JSONL.md` § Prompts specifies; under `--fake` only `tokens` lines are accepted, else exit 2), keeping `grammar`, `stop` and `max_tokens` (capped at T) and dropping `id`, `cache` and sampling fields. When `--lines` is given with no explicit `--ids`, `--teacher-set` or `--contexts`, only `--lines` runs.
- **Modes:** `greedy` (`temperature=0`); `seeded` (`temperature=1.0`, `top_p=0.95`, `presence_penalty=1.5`, each seed in `--seeds`, default `1,2`).
- **Margin and verdicts:** tokens and `finish_reason` equal → `IDENTICAL`. Otherwise, for the first differing token index i, a `spec0-score` engine (started only when at least one request diverges) scores prompt + `spec0` tokens up to i (via a Prompt Cache Restore Point at P − 1 when `ready.prompt_cache` is on, else `keep_from`) to read the top-2 logp margin `top[0].logp − top[1].logp` at position P − 1 + i. Margin < `--tie` (default `1e-3`) → `DIFFERENT-after-near-tie`, else `DIFFERENT`. Overall and per-mode verdicts take the worst (`DIFFERENT` > `DIFFERENT-after-near-tie` > `IDENTICAL`). Exit 0 whatever the verdict; 1 on a tool or engine failure; 2 on a usage error.
- **Report:** `summary.json` `results` {`verdict`, `verdicts`, `requests` [{`source`, `prompt_tokens`, `mode`, `seed`, `verdict`, `first_difference`, `margin`, `finish_reasons`, `spec`}], `spec` (pooled over `specK`)}; `summary.md` one row per request plus pooled stats; `<out>/tokens.json` with both sides' token lists; one printed line with verdict and counts.

## Prefill Sweep (`prefill.sweep_tokens`)

A Prefill Sweep (`prefill.sweep_tokens`, `docs/architecture.md` § 3.2) runs one backend call's W chunks of the `prefill.chunk_tokens` shape layer by layer, so each Offline Expert is read once per sweep instead of once per chunk (`prefill.sweep_tokens` defaults to `"auto"`, selecting 32,768 rows when Host Form records are Offline and matching `prefill.chunk_tokens` when all records fit in RAM).

## Prompt Cache (`ttiom-eval cache-restore`)

What the Prompt Cache (`docs/engine.md` § Prompt Cache) costs and saves on the device:

`ttiom-eval cache-restore [--prompt-tokens N] [--repeats K] [--cache-dir D] [--keep-cache]` (`python/src/ttiom/eval/cache_restore.py`) prefills P0 (N = 100,000 token ids: the 32K speed pair's ids, repeated) cold in engine 1, then K times a 1,024-token side prompt Q (which takes P0's chain out of the one Session) and P0 + a distinct 64-id suffix: a host restore. The engine's clean exit flushes the store to D (`prompt_cache.ssd.dirs` [D, 16 GiB], `persist` true); before each of K fresh engines D's files are fsynced and dropped (`POSIX_FADV_DONTNEED`), and each restores P0 + a new suffix from the SSD Tier. `max_tokens` 1, temperature 0. Restore cost: `restore_ms` from the host Tier; from the SSD Tier the client's wall time from writing the request to its admission `progress` − `tokenize_ms` (the arrival lookup and prefetch come before `queue_ms`). `summary.json` `results` {`cold`, `host`, `ssd`, the medians, `host_ok` (≤ 500 ms), `ssd_ok` (≤ 1.5 s)}, `cache_dir` {`path`, `drive`, `mount`, `bytes`}.

- `ttiom-eval abba --kind speed --cold --a prompt_cache.host.mib=0` measures the Prompt Cache host Tier's steady-state overhead against cache off.

## 32 Sessions (`ttiom-eval batch-speed`)

`python/src/ttiom/eval/batch.py`: 1, 2, 4, 8 and 32 Sessions on one engine each (`context_length` 131,072, 65,536, 32,768, 16,384 and 4,096; `docs/architecture.md` § 8.1), the committed prompts cut to 512 ids, all written at once, greedy with `ignore_eos`. Options beside the common ones (`--cap-gib`, `--cores`, `--set`, `--spec`, `--drafter`, `--cold`, `--timeout`, `--fake`):

- `--sessions N[,N…]`: a subset of 1, 2, 4, 8, 32 (default all, or every count ≤ ⌊32/(K+1)⌋ under `--spec K`; giving a count above the cap is a usage error, exit 2), run in that order.
- `--tokens T`: each request's `max_tokens` (default 1,024); every request must end `length` with T tokens, and each Session needs max(1, 128 · T ÷ 1,024) tokens in W.

W runs from the last Session's first token to the first `final`. Columns per configuration: aggregate tok/s (W's tokens ÷ its length), the per-Session median tok/s (each Session's window tokens ÷ window seconds), decode ms p10/p50/p90/p99 (the tokens' `ms` in W, pooled), `chunk_stall_ms_p99`, TTFT p50 and max, `kv_mib`, `cache_slots`, the Hot share and the SSD columns below, plus pooled `spec` in `results.spec`. `chunk_stall_ms_p99` is the decode stall across streamed chunks: the p99 of every Session's token intervals after its first that end at or before W's start, while later Sessions still prefill (each holds another Session's prefill call, `docs/architecture.md` § 8.1.3 rule 1); null at one Session. The telemetry table (§ Telemetry, pooled) gives the per-tier pick shares. Its `*_ssd_*_bytes_per_token` fields divide each request's engine-wide bytes since its previous call by its own tokens, so above one Session they also carry the other Sessions' reads (about N times too high at N Sessions) and are not comparable across Session counts.

The SSD columns, from the finals (`stream_figures`) and the `reader` diag:

- `ssd_bytes_per_token` (SSD MB/token): the reader's bytes of every class over the longest-lived request's lifetime (`stats.ssd_*_bytes`; every request is admitted at once, so it spans the run) ÷ all requests' prompt and generated tokens. This is the SSD bytes per token to compare across Session counts.
- `decode_demand_bytes_per_step`: Σ decode (`demand_bytes` − `stream_bytes`) ÷ Σ decode `steps`, the 32-row steps' demand reads per step (per call, so a shared step counts whole for each of its Sessions).
- `demand_ratio`, the 32-row steps' read efficiency: Σ decode (`demand_bytes` − `stream_bytes`) ÷ Σ decode `demand_offline_bytes`, 1.00 when each distinct Offline Expert is read once a step; null without Offline bytes. Both counts are per call, unlike the `ssd_*` bytes, which are engine-wide since the request's previous call and so also carry other Sessions' chunk reads.
- `step_time_ratio`: the mean 32-row step time against the time its demand bytes take at the drives' calibrated aggregate rate (Σ `rate_bps` of the `reader` diag): the mean over the finals of decode (`total_ms` − `other_ms`) ÷ `steps`, divided by the mean of their decode (`demand_bytes` − `stream_bytes`) ÷ `steps` ÷ the rate; null without a calibrated rate (`--fake`). The step time leaves out `other_ms`: a decoding Session's `decode_ms` spans the other Sessions' prefill calls run between its steps, and they land there, so `decode_ms ÷ steps` is no 32-row step time while Sessions still prefill.

Example capped run (via `cswremote`, which sources `~/.cswtmp/remote-run/env.sh`; locally, `set -a; . .cswd/machine.env; set +a` first):

```sh
/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/ttiom.qw4 run ttb1 \
  'scripts/device-run --device --ram --timeout 7800 -- uv run --project python ttiom-eval batch-speed --sessions 1,32 \
    --tokens 256 --cap-gib 64 --cores 16 --cold --set host.form=mxfp4 --set placement.policy=tiered \
    --timeout 7200'
```

## Server overhead (`ttiom-eval server-speed`)

`python/src/ttiom/eval/server_speed.py` measures what `build/ttiom-server` adds over the engine driven directly over JSONL (`docs/SERVER.md`, `docs/ENGINE-JSONL.md`):

```sh
uv run --project python ttiom-eval server-speed --fake --runs 5        # host: the wiring only
scripts/device-run --device --ram --timeout 3000 -- uv run --project python ttiom-eval server-speed --runs 5 --out DIR
```

- **One Request**, committed as `python/src/ttiom/eval/data/server-speed-request.json` (no `model`: the served name is set when it is sent): a user prompt (a passage of the speed prompt and a request to continue it), chat mode, `temperature` 0, `seed` 1, `max_tokens` 257, streaming with `include_usage`. A run counts only if both sides finish `length` with 257 completion tokens.
- **The same prompt:** first a fake host server with `log.traffic` `all` gets the Request; its engine `generate` line, without the id, is `DIR/capture/generate-line.json`, and the direct side sends it.
- **Phases S1 D1 D2 S2**, each a fresh engine with the same keys (`Session.command()`, so `placement.profile.shipped_only` last), 1 warm-up and `--runs` measured Requests one at a time. S: the server (`DIR/<phase>/ttiom-server.json`: `docs/SERVER.md` § Running the server with port 0, one random API key, `log.engine` `all` so the phase waits for `host_cache_loaded` as a direct run does, `log.traffic` `off`), a new connection per Request. D: `ttiom.client.Engine`, then `--runs` `count` requests of the same prompt. The outer device-run holds the device lock over all four, so no other job runs between them; each phase's engine has its own 600 s limit (`--timeout`).
- **Timestamps** are `time.monotonic()` at sending and at each SSE line or engine line as it arrives. TTFT: to the first non-empty content delta (S) or the first `token` with non-empty, non-special text (D). Decode tok/s: (completion_tokens − 1) / (t_end − t_first), t_first the TTFT instant, t_end the chunk with `finish_reason` (S) or the `final` (D). S's TTFT includes the TCP connect and the server's `count` before dispatch (`docs/SERVER.md` § Scheduling and timing).
- **`summary.md`:** the start and end load and I/O pressure; the two criterion lines, over the medians of the 2 × N pooled runs per side (decode: server ≥ 0.98 × direct; TTFT: server − direct ≤ median `count` ms + 100 ms), each PASS only when every run counted; the `prompt_tokens` line (`agree` or `DIFFER` over both sides and the counts); each S phase's server exit and stop time; one row per run with the engine's own queue, prefill and decode ms (S: the `access` line's, D: `final.timings`), so engine variance shows apart from the server's overhead; the `count` times. `summary.json` adds `criterion`, `prompt_tokens_agree` and per phase `results` {`warmup`, `runs`, `counts` or `server_exit`, `stop_s`}. Raw data: `DIR/<phase>/runs.jsonl` (per run the timed SSE events or tokens), `server.jsonl`, `engine.stderr.jsonl`.
- Under `--fake` the decode line is meaningless (the fake decodes in µs, so the server's per-token cost dominates).

## Constrained decoding (`ttiom-eval constrained-speed`)

`python/src/ttiom/eval/constrained_speed.py` measures what an Output Constraint's grammar (`docs/ENGINE-JSONL.md` § Grammars) costs in decode, on the engine driven directly, so the constrained (C) and unconstrained (U) sides have exactly the same prompt:

```sh
uv run --project python ttiom-eval constrained-speed --fake --runs 1 --out DIR      # host: the wiring only
scripts/device-run --device --ram --timeout 3600 -- uv run --project python ttiom-eval constrained-speed --runs 3 --out DIR
```

- **Two Requests**, committed as `python/src/ttiom/eval/data/constrained-speed-{tool,json}.json`. `tool`: thinking mode (`reasoning_effort` low; the server's sampling defaults), three agent-like tools and a task that leads to a call. `json`: chat mode, temperature 0 (so constrained rows take the greedy readback path, `docs/architecture.md` § 3.4), a `json_schema` asking for an array of 10 objects. Both `seed` 1 and `max_tokens` 512 (a raise is a change to the committed file).
- **Capture:** once sessions-1's engine is ready and has named the Model (so the capture runs inside that engine's window and `--timeout`), a fake host server gets each Request once, with the Model's served name as `model`; its `generate` line, without the id, is `DIR/capture/<name>-line.json`. C sends it as it is, U without `grammar`. A line without a grammar fails the run.
- **1 Session** (`sessions-1`, one engine): per Request one uncounted U warm-up of 32 tokens, then the phases U C C U, `--runs` Requests each. A run counts with ≥ 64 completion tokens. **Criterion per Request:** median C `final.timings.decode_tok_s` ≥ 0.95 × median U, over ≥ 2 counted runs per side.
- **Mask ms per row:** one engine per K = 1, 8, 32 (`sessions` K, `context_length` as `batch-speed`'s), K concurrent copies of `json` at temperature 1 with seeds 1..K, first without the grammar (U), then with it (C). For each C Request `mask_ms` / completion tokens; the table gives their median and p90, and K × median, the mask's host ms per step (masks run one row after another on the Step Thread). The aggregate decode tok/s of each batch (decode tokens over first token to last final) is context, with no criterion.
- **`summary.md`:** the start and end load and I/O pressure; the two criterion lines; how many `tool` C runs reached `</think>` and a tool-call marker (below that, the mask was timed on the reasoning's any-text fast path only, and `max_tokens` must be raised); one row per run with `decode_tok_s`, completion tokens, finish, `mask_ms`, `grammar_ms`, the decode breakdown's `sampling_ms`, `sync_ms` and `device_h_ms`, and the special tokens seen; the mask table beside GRAMMAR's reference host figure. `summary.json` adds `criterion`, `mask`, `aggregate_tok_s` and per engine `results`. Raw data: `DIR/sessions-1/runs.jsonl` (each run's sent fields, tokens and final), `DIR/sessions-K/batch-finals.jsonl`, the engines' `engine.stderr.jsonl`.
- **Reading it:** C − U per token, against `mask_ms` / completion tokens, says how much of the gap the mask itself is; the rest shows in `sampling_ms` (the masked sampling) and, on the greedy path, `sync_ms` and `device_h_ms` (a constrained greedy row reads its logits back instead of the device's argmax). Under `--fake` the numbers mean nothing (the fake decodes in µs).

## Overlap gap (`scripts/overlap-gap`)

How much a decode layer costs beyond its device work and its Cold Experts: per decode layer step L < 39,
**gap = `layer_ms`(L) − (A_{L+1} + max(B_L, `cpu_ms`(L)))**, `layer_ms` and `cpu_ms` from the routing trace (`docs/architecture.md` § 1.5), A and B from `perf_layers` (§ Breakdown). A gap near 0 means the Step Thread adds nothing between the segments; the step is then bound by A + max(B, Cold).

- **Two runs**, both `--set reproducible=true` so that their picks match step for step (run via `/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/ttiom.qw4 run ttb1 '<cmd>'`, which sources `~/.cswtmp/remote-run/env.sh`; locally, `set -a; . .cswd/machine.env; set +a` first):
  - the reference: `uv run --project python ttiom-eval speed --timeout 1350 --set reproducible=true --set perf.sync_segments=true`; OVERLAP's device times do not depend on the host order, so one reference serves later normal runs of the same device work;
  - the normal run: `… --set reproducible=true --set perf.layer_events=true --set placement.trace=$TTIOM_TMP_DIR/overlap/<name>.trace` (≈ 20 MB a trace).
- **Run it:** `scripts/overlap-gap --reference <reference report dir> --trace <trace> --events <normal report dir> [--json]` (`python/src/ttiom/eval/gap.py`).
- **Reading it.** The first lines: the median gap over all decode layer steps, the largest per-layer median, and the inputs' medians. Then per layer the median gap, `layer_ms`, `cpu_ms`, A_{L+1} and B_L (A and B are the reference's per-layer medians: BREAKDOWN keeps no per-step device times). Last, from `perf_events` (`docs/ENGINE-JSONL.md` § stderr), the Step Thread's events in time order: the median ms after the layer's L1 readback returned and the step from the event before. `pool_start → pool_first_task` is the pool's wake-up, `pool_first_task → pool_done` its work, `pool_done → wait_returned` the Step Thread's delay in noticing the end, `wait_returned → a_next_enqueued` the L3 write and the next replay's dispatch. `perf.layer_events` costs ≈ 12 clock reads a layer: compare event runs with event runs.
- **Spinning:** `host.decode_spin_us` (default 10,000 µs) keeps the pool workers spinning between decode layers instead of sleeping on a futex (waking a worker from its futex adds ≈ 0.3 ms to the next Cold job), so the engine keeps the 1-minute load near the worker count during decode; read a run's load lines with that in mind.

## Host kernels (`hostexp_bench`)

`hostexp_bench` (`test/host/hostexp_bench.cpp`) times the MXFP4 and BFP8_b Host Forms' `HostKernel` on Coded Pack records (`--form mxfp4`, the default) or on synthetic records in RAM (`--synthetic`).

- **Build and run.** Run via `cswremote` (sources `~/.cswtmp/remote-run/env.sh`; locally, `set -a; . .cswd/machine.env; set +a` first):
  `/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/ttiom.qw4 run ttb1 'cmake --build build --target hostexp_bench && scripts/device-run --device --ram --timeout 900 -- build/test/host/hostexp_bench --cpus 2-15 --stream'`.
  It opens no device, but takes both locks so no other locked job shares the machine (unlocked processes still can: check the load lines).
- **Options.** `--cpus LIST` (repeatable; default `0-15` and `2-15`, a worker on the first CPU of each core but the step and I/O cores): one pinned pool per core set. `--unpinned N` (repeatable, in order with `--cpus`): a pool of N workers that the OS places over the process's affinity at start, no pinning. Each row's `placement` names the L3 groups its CPUs are on (`L3 1`, `L3 0+1 (4+4)`), from `/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list`, printed at start (on the 9950X: L3 0 = CCD0, CPUs 0–7 and 16–23; L3 1 = CCD1, 8–15 and 24–31). `--seconds S`: time per case. `--cases decode,G,chunk,R`: subset of cases to run. `--stream`: after the cases, the DRAM read ceiling of each core set.
- **MXFP4 form.** `--form mxfp4 [--cases decode,G,chunk,R]` (default when `--synthetic` is omitted): runs `HostKernel` on O_DIRECT-loaded records from `$TTIOM_MODEL_DIR/coded-pack.gguf` across layers 0, 17, 23 and 25 in turn.
- **Synthetic records.** `--form bfp8_b|mxfp4 --synthetic --dim D --inter I --k K --experts E [--cases decode,G,chunk,R]` (with `--cpus`, `--unpinned`, `--seconds`, `--stream`; no model): the BFP8_b kernel (`make_bfp8_kernel`) or the MXFP4 one (`make_mxfp4_kernel`, `round_fp8` false, no clamp) on one layer of E synthetic records in RAM at the given dims: one page set per matrix (`make_bfp8_pages`, `make_coded_pages`), expert e's rotated by e tile rows, at a 4 KiB stride (Qwen's dims: 855 MB BFP8_b, 428 MB MXFP4). Cases at K picks a row: `decode` (1 row; E/K pick sets of K experts spread over E, rotated per run so the runs read every record, not one L3's worth), `G=8 spread` and `G=32 spread` (rows of K distinct uniform experts, 4 seeds rotated), `chunk` (2,048 such rows) and `R=r` (64 experts, every E/64-th, × r rows; not rotated, so R ≤ 8 partly hits L3). Per case: ms per run, rows/s, GB/s of distinct expert weights read, `% stream` of the core set's own ceiling with `--stream`, and the y hash.
- **Reading it.** `ms per run` is one layer's Cold FFN; `rows/s` the rows it serves; `GB/s` the expert weights it reads (the gate, up and down slices of each distinct picked expert, once per run). Compare GB/s with the `stream ceiling` line: a case near it is bound by DRAM, and a faster kernel no longer helps it; a case well below it is bound by compute or by the pool's phases. The `start`/`end` lines give the 1-minute load and the io pressure: a run with load ≥ 16 or io ≥ 5 is not a valid record.

### BFP8_b form (`007-QWEN4-35B/BFP8-HOST-FORM`)

The BFP8_b kernel (`src/host/bfp8_kernels.cpp`) against the MXFP4 kernel at Qwen's dims, `--synthetic --dim 2048 --inter 512 --k 8 --experts 256 --cases decode,G,chunk,R --cpus 2-15 --cpus 2-15,18-31 --stream`, 2 s per case, `--form bfp8_b` then `--form mxfp4`, 2 repetitions back to back under both locks. Commit `96f057d`, 2026-12-06. Load / io full avg60: 5.80 / 0.02 at start, 19.90 / 0.00 after bfp8_b rep 1, 23.87 / 0.00 after mxfp4 rep 1, 25.98 / 0.00 after bfp8_b rep 2, 27.56 / 0.00 at end (the bench's own 14–28 spinning workers; no other job was locked, unlocked ones could run). Means of the 2 repetitions; raw log: `.cswd/issues/007-QWEN4-35B/BFP8-HOST-FORM/bench-record-run.log`.

| core set | workers | case | rows | experts | ms bfp8_b | ms mxfp4 | rows/s bfp8_b | rows/s mxfp4 | GB/s bfp8_b | GB/s mxfp4 | % stream bfp8_b | % stream mxfp4 | y hash bfp8_b | y hash mxfp4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2-15 | 14 | decode | 1 | 8 | 0.757 | 0.308 | 1330 | 3242 | 35.5 | 43.3 | 88 % | 98 % | fd6ef78fb6cd4815 | cdc90feb59c40a87 |
| 2-15 | 14 | G=8 spread | 8 | 58 | 5.038 | 1.977 | 1590 | 4050 | 38.9 | 49.5 | 97 % | 111 % | 9e9233ae28522b9b | 9cd73d56bf3a416b |
| 2-15 | 14 | G=32 spread | 32 | 166 | 14.636 | 6.941 | 2186 | 4664 | 37.9 | 40.4 | 94 % | 90 % | c254fb859acf7e8f | cda2c4aa0f3ab362 |
| 2-15 | 14 | chunk | 2048 | 256 | 49.055 | 45.227 | 41800 | 48135 | 17.5 | 10.1 | 44 % | 22 % | 31216d9677dc770d | 9b01347cfcaa0ae7 |
| 2-15 | 14 | R=1 | 8 | 64 | 5.321 | 1.870 | 1532 | 4279 | 41.0 | 57.2 | 102 % | 128 % | 24e9805a31e765dc | 432e4a04a8189b14 |
| 2-15 | 14 | R=2 | 16 | 64 | 4.810 | 1.915 | 3342 | 8372 | 44.7 | 56.0 | 111 % | 126 % | ec5aac00e456921d | 91d2eb434cd26965 |
| 2-15 | 14 | R=4 | 32 | 64 | 5.235 | 2.084 | 6126 | 15425 | 41.0 | 51.5 | 102 % | 116 % | e1c0191ea423ddd9 | 38cc8444ba0c58ce |
| 2-15 | 14 | R=8 | 64 | 64 | 5.027 | 2.462 | 12733 | 26472 | 42.5 | 44.2 | 106 % | 99 % | 596cb69e6956a3e1 | 4d2ea9299f670d68 |
| 2-15 | 14 | R=16 | 128 | 64 | 5.691 | 2.742 | 22574 | 47040 | 37.8 | 39.3 | 94 % | 88 % | 8e6ee3466446bbbe | 819d5bd8ed2f82bf |
| 2-15 | 14 | R=32 | 256 | 64 | 8.820 | 4.312 | 29034 | 59482 | 24.2 | 24.9 | 60 % | 56 % | 9021dc9d2b89ed1b | 3b3081d7c83ba93f |
| 2-15 | 14 | R=64 | 512 | 64 | 13.502 | 7.731 | 38039 | 66306 | 15.9 | 13.9 | 40 % | 31 % | 0306c79c5bbbc807 | bdf4b0b716c3235c |
| 2-15 | 14 | R=128 | 1024 | 64 | 25.379 | 14.841 | 40973 | 69060 | 8.6 | 7.2 | 22 % | 16 % | 38af720e4003c064 | 1593cc0729391eb6 |
| 2-15 | 14 | R=256 | 2048 | 64 | 48.502 | 29.514 | 42829 | 69435 | 4.5 | 3.6 | 11 % | 8 % | 20b65c7350b52e3b | 6954b588373ce5a5 |
| 2-15,18-31 | 28 | decode | 1 | 8 | 1.481 | 0.338 | 790 | 2966 | 21.1 | 39.7 | 52 % | 93 % | fd6ef78fb6cd4815 | cdc90feb59c40a87 |
| 2-15,18-31 | 28 | G=8 spread | 8 | 58 | 5.421 | 2.330 | 1478 | 3487 | 36.1 | 42.6 | 90 % | 100 % | 9e9233ae28522b9b | 9cd73d56bf3a416b |
| 2-15,18-31 | 28 | G=32 spread | 32 | 166 | 14.822 | 7.766 | 2160 | 4262 | 37.4 | 36.9 | 94 % | 86 % | c254fb859acf7e8f | cda2c4aa0f3ab362 |
| 2-15,18-31 | 28 | chunk | 2048 | 256 | 48.282 | 37.075 | 42449 | 55627 | 17.8 | 11.6 | 45 % | 28 % | 31216d9677dc770d | 9b01347cfcaa0ae7 |
| 2-15,18-31 | 28 | R=1 | 8 | 64 | 4.958 | 2.840 | 1632 | 2960 | 43.6 | 39.5 | 110 % | 92 % | 24e9805a31e765dc | 432e4a04a8189b14 |
| 2-15,18-31 | 28 | R=2 | 16 | 64 | 4.944 | 2.803 | 3255 | 6196 | 43.5 | 41.4 | 110 % | 97 % | ec5aac00e456921d | 91d2eb434cd26965 |
| 2-15,18-31 | 28 | R=4 | 32 | 64 | 5.281 | 2.897 | 6114 | 12249 | 40.9 | 41.0 | 102 % | 96 % | e1c0191ea423ddd9 | 38cc8444ba0c58ce |
| 2-15,18-31 | 28 | R=8 | 64 | 64 | 5.623 | 2.898 | 11474 | 23827 | 38.3 | 39.9 | 96 % | 93 % | 596cb69e6956a3e1 | 4d2ea9299f670d68 |
| 2-15,18-31 | 28 | R=16 | 128 | 64 | 5.449 | 3.196 | 23590 | 41979 | 39.4 | 35.1 | 99 % | 82 % | 8e6ee3466446bbbe | 819d5bd8ed2f82bf |
| 2-15,18-31 | 28 | R=32 | 256 | 64 | 7.505 | 4.985 | 35079 | 53290 | 29.3 | 22.2 | 73 % | 52 % | 9021dc9d2b89ed1b | 3b3081d7c83ba93f |
| 2-15,18-31 | 28 | R=64 | 512 | 64 | 11.495 | 8.989 | 45110 | 57068 | 18.9 | 11.9 | 48 % | 28 % | 0306c79c5bbbc807 | bdf4b0b716c3235c |
| 2-15,18-31 | 28 | R=128 | 1024 | 64 | 21.663 | 26.163 | 47690 | 43317 | 9.9 | 4.5 | 25 % | 10 % | 38af720e4003c064 | 1593cc0729391eb6 |
| 2-15,18-31 | 28 | R=256 | 2048 | 64 | 41.282 | 47.049 | 49850 | 46626 | 5.2 | 2.5 | 13 % | 6 % | 20b65c7350b52e3b | 6954b588373ce5a5 |

Stream ceilings: 2-15 42.4 and 37.9 GB/s (bfp8_b reps), 44.5 and 44.6 (mxfp4 reps); 2-15,18-31 39.2, 40.5, 41.6, 43.6.

- **Expectation met** (`BFP8-HOST-FORM/spec.md` § Speed, on 2-15): decode reads at 91 % and 86 % of its rep's ceiling (0.693 and 0.822 ms; the 80 % bound is 0.787 and 0.880 ms at those ceilings, 0.75 ms at 44.5 GB/s); G=8 and G=32 at 88–101 %; chunk at 0.87 × MXFP4's rows/s (41,800 against 48,135; per rep 1.19 and 0.67, MXFP4's rep 1 chunk hit by noise).
- **DRAM-bound up to R=16**, like MXFP4: the BFP8_b records are twice as large (3,342,336 B against 1,671,168 B), so decode, G and R ≤ 16 take about twice MXFP4's time. From R=32 on both are compute-bound: BFP8_b ≈ 41,000–43,000 rows/s at R ≥ 128 on 2-15, MXFP4 ≈ 69,000 (both kernels run the same `vdpbf16ps` per weight; BFP8_b's decode takes more ops per weight). The 2-15,18-31 rows of MXFP4 at R ≥ 128 had one slow rep (34.3 and 59.2 ms against 18.0 and 34.9).
- **Noise:** 2-15,18-31's decode had one slow rep (2.044 ms, 0.917 the other); an earlier run at load 21–29 (start 21.25, io 5.66; `bench-run-loaded.log`) gave the same verdict (decode 0.713 / 0.648 ms at 98 / 93 %, G 92–104 %, chunk 0.54 and 0.81 × MXFP4's). Every case has one y hash across core sets and repetitions in both runs.

### Engram readers on the service CPU (`005-SSD-STREAMING/HOST-TIER/READER`)

`engram.cpus` defaults to the service CPUs (`"1"` here, `docs/architecture.md` § 2 decision 17), where the reader's pools also run, instead of the pool's SMT siblings (`"18-31"`). 2026-11-20, ttiom `5633b51` (the engine as committed; uncommitted test edits only), `ttiom-eval speed` (8,192-token prompt, 1 Session, through `scripts/device-run --device --ram`), a file-scoped `POSIX_FADV_DONTNEED` on `engram.gguf` before each run (prefill `engram_ms` 590–784 ms: the rows came from the SSD), order A B B A; A `--set engram.cpus=18-31`, B the default. Reports `$TTIOM_DATA_DIR/eval/reader-abba-20261120-{A,B}{1..4}`.

| round | run | prefill tok/s | decode tok/s | decode `cold_ms` / step | decode p90 ms |
|---|---|---|---|---|---|
| 1 | A1, A2 | 127.7, 127.1 | 9.98, 9.84 | 37.5, 39.6 | 109.4, 114.1 |
| 1 | B1, B2 | 124.7, 120.6 | 9.87, 9.09 | 49.6, 56.9 | 111.9, 179.1 |
| 2 | A3, A4 | 127.3, 127.8 | 10.02, 9.98 | 37.5, 37.5 | 108.7, 108.8 |
| 2 | B3, B4 | 127.6, 127.6 | 9.90, 9.92 | 38.9, 38.2 | 109.1, 109.3 |

- **Round 1 was noisy**: other Workers' jobs ran beside B1 and B2 (1-min load 13.7–17.8 at their starts and ends, the engine's own 16 spinning workers included; io full avg60 3.2–6.4), and B's decode `cold_ms` rose by 12–19 ms per step, which Engram's reads cannot explain (`engram_ms` 0.13–0.15 ms per step); B/A 0.963 prefill, 0.957 decode.
- **Round 2** (load 11.1–14.0, io full avg60 3.2–5.9, the gate's re-run): B/A 1.000 prefill (127.60 / 127.55), 0.991 decode (9.91 / 10.00), each ≥ 0.98, so the default stays the service CPUs. B's decode `cold_ms` is 1.0 ms per step higher (38.5 vs 37.5): CPU 17, a pool worker, is CPU 1's sibling, where Engram's 4 decode readers now wake.

### Promotions through the reader (`005-SSD-STREAMING/HOST-TIER/PROMOTION-READS`)

CACHE's Promotions read through the reader in 4,177,920 B parts (`reader.part_kib` 4096), 4 in flight on one thread, instead of 1 MiB reads on a reader-and-writer lane (`cache.staging_mib` 1). 2026-11-20, A = main at `90ed184` (built in a scratch worktree), B = the branch's engine at `93f8e68`; `ttiom-eval speed --timeout 1350 --set placement.trace=…` (8,192-token prompt, 1 Session, through `scripts/device-run --device --ram`), a file-scoped `POSIX_FADV_DONTNEED` on `engram.gguf` before each run, order A B B A twice. Promotion rates from the traces' Result records of decode ticks (status 0, `004-IQUANTS/FINAL-BENCH`'s method): medians of bytes ÷ `read_ms` and bytes ÷ `upload_ms`; Promotions completed per s of decode.

| round | run | load / io full avg60 at start | prefill tok/s | decode tok/s | decode `engram_ms` / step | read GB/s | upload GB/s | done / s | initial load s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A1, A2 | 5.8 / 2.2, 18.6 / 2.9 | 63.0, 128.7 | 9.56, 9.92 | 0.12, 0.12 | 1.00, 1.01 | 0.97, 0.98 | 31.8, 34.8 | 20.6, 12.7 |
| 1 | B1, B2 | 17.8 / 14.6, 15.9 / 2.5 | 127.3, 120.7 | 9.89, 7.42 | 1.24, 0.69 | 1.21, 1.16 | 1.08, 1.09 | 34.4, 25.3 | 12.5, 11.8 |
| 2 | A3, A4 | 9.4 / 6.9, 16.0 / 3.6 | 128.7, 118.2 | 9.88, 9.89 | 0.12, 0.15 | 1.00, 1.00 | 0.99, 0.97 | 35.6, 34.9 | 12.6, 12.7 |
| 2 | B3, B4 | 12.0 / 6.0, 13.7 / 5.7 | 128.5, 122.3 | 9.87, 9.87 | 1.31, 1.03 | 1.19, 1.19 | 1.07, 1.05 | 35.5, 35.8 | 11.7, 11.6 |

- **Round 1 was noisy**: other Workers' builds and tests ran beside it (load 15–19). A1's prefill Cold Experts took 107 s instead of ≈ 43 s, and B2's decode `cold_ms` 65.6 ms per step instead of ≈ 38–42: CPU contention, not reads. B's `engram_ms` was higher than A's here too, the fallback's literal condition, but the fallback was not run: B2's loss is in `cold_ms`, not in `engram_ms`, so round 1 was re-run instead.
- **Round 2** (the gate's re-run; load 9–16, io full avg60 3.6–6.9, so not quiet by this document's definition: above the io threshold at 3 of 4 starts, and A4 at load 15.96; its pairs are tight, A 9.88 / 9.89 and B 9.87 / 9.87 decode tok/s): B/A 1.016 prefill (125.4 / 123.5), 0.998 decode (9.87 / 9.885), 1.19 Promotion read rate (1.19 / 1.00 GB/s), 1.08 upload rate (1.06 / 0.98 GB/s), 1.01 Promotions per s of decode (35.6 / 35.3): each ≥ 0.98, so `reader.part_kib` keeps its 4096 default.
- **Engram waits**: B's decode `engram_ms` is ≈ 1 ms per step (0.69–1.31) against A's 0.12–0.15: a cold Engram row now queues behind up to 32 requests of 128 KiB instead of 8. Decode tok/s did not move, so the fallback (`reader.part_kib` 1020, today's 1,044,480 B part) was not needed.
- Every run: `cache_loaded` with 0 failed, `promotion_failures` 0; B's initial load is ≈ 8% shorter (11.6–12.5 s vs 12.6–12.7 s, A1's 20.6 s under load aside).

### Reader calibration (`005-SSD-STREAMING/HOST-TIER/READER-CALIBRATION`)

`ttiom --calibrate-reader` (historically run with the retired Model Directory option; current form: `--model "$TTIOM_MODEL"`, `docs/engine.md` § Reader calibration) on `/v/data1`'s 660p (nvme0n1, INTEL SSDPEKNW020T8), the Model Directory's only drive, over `coded-pack.gguf`; 2026-11-20, ttiom `d3d2ca6`, under `scripts/device-run --device --ram`, 5 s per point, 76 s in all. Before: load 5.06, io full avg60 0.14, nvme0n1 read nothing in the 5 s before; after: load 7.59, io full avg60 39.5, the sweep's own reads (nvme0n1 read 95.1 GB during the run, the sweep's points account for 93.8 GB of kept reads plus the dropped last ones, so nothing else read it). GB/s, p50/p99 ms:

| size | QD 1 | QD 2 | QD 4 | QD 8 | QD 16 |
|---|---|---|---|---|---|
| 18,800,640 B | **1.28** (14.6/21.5) | 1.37 (27.4/37.0) | 1.36 (54.7/76.1) | 1.34 (106.8/191.8) | 1.27 (210.9/468.1) |
| 9,125,888 B | 1.11 (8.3/10.9) | 1.21 (15.0/22.8) | 1.25 (29.1/43.6) | 1.23 (58.9/83.4) | 1.19 (118.1/216.7) |
| 11,337,728 B | 1.18 (9.5/14.2) | 1.24 (18.3/25.5) | 1.30 (34.8/47.4) | 1.23 (72.7/106.1) | 1.20 (141.3/331.0) |

- **Choice:** depth 1 (1.28 GB/s ≥ 90 % of the 1.37 GB/s peak at QD 2), rate 1,278,443,520 B/s; latencies 8.28, 9.48 and 14.60 ms at 9,125,888, 11,337,728 and 18,800,640 B. The Engram drive's cap keeps depth 1.
- **Against research** (`ssd-throughput.md`, 8 s points, nvme0n1): 1.28 vs 1.31 GB/s at QD 1 (−2.4 %), 1.37 vs 1.34 at QD 2; inside the 1.31–1.34 GB/s band's 15 %. QD 1 p50 14.6 vs 14.3 ms.
- The file stays in `$TTIOM_MODEL_DIR`: every later engine run on this machine starts with these values. The next `build/ttiom` start on it (device job, EOF after `ready`, exit 0) gave no `reader_uncalibrated` and the `reader` diag's depth 1.

## Segment profiles (`segment_profile`)

`segment_profile` (`test/perf/segment_profile.cpp`) runs the decode Traced Segments (A_L, B_L, H; `docs/architecture.md` § 6) of the portable GGUF's 40-layer stack at `Config{}` (or the `--sessions`/`--context` below), real weights and the real Engram hook, and, in mode `prefill`, eager prefill chunks, under tt-metal's device profiler, and writes a run directory. `python -m ttiom.perf.segment_report` turns it into one row per op and per segment. The runner records what the profiler measures; all the arithmetic is the summarizer's. Shared profiling environment setup, tool availability, and method map: `src/iom.kb/hardware/tenstorrent/prof/README.md`.

- **The Model** is the portable `qwen4exp` GGUF given by `--model FILE` (default `$TTIOM_MODEL`). `ProfileTarget` (`test/model/support/profile_target.hpp`, implemented for Qwen4 in `test/model/support/profile_target.cpp`) wraps `FullStack` at the model defaults (`qwen4.fp32`, `qwen4.kv_format`), the real Engram, and the MoE kit's MXFP4 `MoeStep` with **every Routed Expert Hot** (uniform Usage Profile, written into the run directory, Expert Cache budget `auto`, as `qwen4_moe_all_hot`): the runner fails when a `(layer, expert)` has no slot after the initial load, or when the run made a Cold pick; `config.json` `moe` records the routed, Hot, Host and Offline picks of the run, the largest S_l and the initial load. Prompt ids: `data/teacher/qwen4.ids.json`'s five segments, cyclically. Kinds `gdn` and `qsa` (`layer_types`), `+engram` on layer 1, `head` for H; default selection `layers=0,1,3` (GDN, GDN + Engram, QSA) with H.

### Preparing a run

- A build configured from the `default` preset (`grep CMAKE_BUILD_TYPE build/CMakeCache.txt` shows `RelWithDebInfo`; any other build type makes the runner exit 2 before it opens the device), against the installed RelWithDebInfo tt-metal packages (Tracy and the device profiler are compiled in; `dpkg-query -W tt-metalium`).
- The Tracy tools are in `$TRACY_BIN_DIR` (set by `~/.cswtmp/remote-run/env.sh` on `ttb1` and `beha` to `$TT_METAL_SRC/build_RelWithDebInfo/tools/profiler/bin`, checked via `../iom.kb/hardware/tenstorrent/prof/scripts/env-check`); the summarizer needs it for runs with `--tracy`.
- A quiet machine, no other device job (both locks: the ctest entry takes them).
- Run via `cswremote` (which sources `~/.cswtmp/remote-run/env.sh`; locally, `set -a; . .cswd/machine.env; set +a` first, `docs/DEVEL.md`). `segment_profile_qwen4` passes `--tracy --model "$TTIOM_MODEL" --mode all` (add `--qsa-fused` in `TTIOM_SEGMENT_PROFILE_ARGS` to profile the default fused QSA decode path):

```sh
# build and run profiled, the default selection (the ctest entry passes --tracy)
/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/ttiom.qw4 run ttb1 \
  "cmake --build build --target test_segment_profile && scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^segment_profile_qwen4$' -V"
# the same with the profiler off: wall times only, the baseline of the profiler's overhead
/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/ttiom.qw4 run ttb1 \
  "TTIOM_SEGMENT_PROFILE_ARGS='--profiler off' scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^segment_profile_qwen4$' -V"
# the summarizer, on the profiled run directory with the profiler-off one as baseline
/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/ttiom.qw4 run --no-sync ttb1 \
  'uv run --project python python -m ttiom.perf.segment_report <profiled dir> --baseline <off dir> [--top 30]'
```

Other options go in `TTIOM_SEGMENT_PROFILE_ARGS` (split on spaces, after the entry's own), so every run passes through the ctest entry and its failure on tt-metal's dropped-marker warning. Each run ends with `segment_profile: <dir> (<n> profiled programs)`. The run directories stay until removed by hand (`rm -r $TTIOM_TMP_DIR/segment-profile/<stamp>`); `scripts/clean-tmp` does not know them.

### Options

- `--mode replay|step|both|prefill|all` (default `both`: the steps first, then the replays; `all`: `both`, then `prefill`).
  - `step`: `--steps N` (8) whole Decode steps through `LayerStack::run`, a read of the profiler after each.
  - `replay`: after one more Decode step, each selected segment replayed alone `--replays N` (5) times, each replay timed on the host clock around `execute_trace` + `Finish` (as `device_dense_runtime_pages`'s bandwidth case), then one read.
- `--warmup N` (3): Decode steps before the measured ones, each followed by a read. Decode runs at R = 32 on the target's prompt ids (cyclically) from `--position`, so positions P .. P + warmup + steps.
  - `prefill`: after `--position`, `--chunks N` (1) eager chunks of `chunk_tokens` (2,048) rows through `LayerStack::run` (`Logits::None`; no Prefill Sweep), each followed by its `Finish` and one read of the profiler, none inside the chunk. When no full chunk has run since open (P < 2,048 by prefill, or a jump), one unmeasured `warmup` chunk runs at P first and the Session starts over at P, so a measured chunk compiles nothing. In mode `all` the Session also starts over at P after the decode.
- `--position P` (0): the Session's first P tokens are prefilled first (`--position-fill prefill`, the default), in chunks of `chunk_tokens` (a tail of ≤ 32 rows is one short-prompt part, `docs/architecture.md` § 8.1.3 rule 5), `Logits::None`; at P = 0 the context is short. The fill is never recorded, and in a profiled run with `P > 0` it is handed over to a child process: the runner first runs itself with `--profiler off --out <dir>/fill` (the fill process; an internal variable marks it, no option), which opens the stack, fills to P, saves the Session at P into `<dir>/fill/state.bin` (`ProfileTarget::save`: `read_rows` [0, P) and `read_point` at P in Qwen4's KvPolicy layout, P in whole 32-row groups) and exits; then the profiled process opens the stack and loads that Session (`ProfileTarget::load` in the engine's restore order: reset, `write_rows`, `restore` with the point, the Engram `seed` with the ids before P). The two processes run one after the other under the same device lock. No fill program reaches the profiler, so there are no fill phases and no fill rows or Tracy zones; the fill runs at profiler-off speed. The state file (1,490,844,672 B at 126,976; 250,002,432 B at 16,384) is removed after the run; `config.json`'s `fill` records it. A measured chunk after a load runs the same programs as after an in-process fill (8,878 at 16,384, 2026-12-12). With `--profiler off` (and in the fill process itself), any fill chunks run in the same process as `warmup` phases. Their cost is in § Recorded runs.
- `--position-fill jump` computes nothing below P: the Session is reset, restored at P with a zero point (GDN states, conv rows, the Engram conv history and the QSA index-key tails all zeros), its Engram hash history seeded with the ids before P, and the QSA rows below P zeroed. So the values are not real, and data-dependent ops (`topk`, `qsa_index_list`, the attention's index lists) may time differently from a real prompt of that length. `config.json` records `position_fill`. A deep position with real values: `--mode prefill --position 126976` (62 fill chunks, handed over; the default `--context` is 131,072); a jump: `--mode prefill --position 126976 --position-fill jump`.
- `--sessions N` (1), `--context C` (`Config{}`'s 131,072), `--slot s` (0, below N): the stack's `Config::sessions` and `context_length`, and the Session slot that decodes alone, through the per-row step fields when N > 1 (v1's `start_pos` at N = 1). `--engram real` (default; `--engram zero` is refused). Bad values (s ≥ N, P + the Decode positions over C) exit 2.
- `--segments`: `A_3,B_3,H`, `A_*`, `B_*`, `layers=0,1,3` (A_L and B_L of those layers, then H), or `all` (the 81). Default: `layers=0,1,3` (GDN, GDN + Engram, QSA) and `H`. The step mode always runs and reports every segment; the selection picks the replayed ones.
- `--profiler on|off` (on). Off unsets every profiler variable below and ignores `--tracy`.
- `--tracy`: runs `$TRACY_BIN_DIR/tracy-capture -o <dir>/run.tracy -f -p $TRACY_PORT` beside the runner; it ends after the runner exits. `TRACY_PORT` and `TRACY_SYMBOL_OFFLINE_RESOLVE=1` must be in the environment at start: the ctest entry sets them (port 8786).
- `--out DIR` (default `$TTIOM_TMP_DIR/segment-profile/<YYYYmmdd-HHMMSS>`), `--program-support N` (20000: `TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT`, the programs a core can record between two reads; a Qwen4 step is 14,128 and a prefill chunk ≈ 8.9k since PREFILL-MOE-COMBINE (8,878–8,944, 2026-12-12), so the default holds one chunk; a new value recompiles the kernels once).
- `--list` prints the selection with each layer's kind and exits without opening the device (it reads only the portable GGUF header via `--model "$TTIOM_MODEL"`).

The profiled run sets `TT_METAL_DEVICE_PROFILER`, `TT_METAL_PROFILER_TRACE_TRACKING`, `TT_METAL_PROFILER_CPP_POST_PROCESS`, `TT_METAL_PROFILER_MID_RUN_DUMP` (without it a read only collects and nothing is reported until the device closes), `TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT`, `TT_METAL_PROFILER_DIR=<dir>/profiler`, `TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY`, `TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES` (`profile_log_device.csv`, every marker of every core, would be 22.7 GB), `TTNN_OP_PROFILER` (op names, and op attributes under Tracy) and `TT_METAL_PROFILER_NO_CACHE_OP_INFO` (one full op message per call, so each call's attributes are its own; a cached message names only the op's hash, which leaves the shapes out, and some ops share a hash between the chunk's 2,048 rows and the decode's 32). tt-metal reads `TT_METAL_PROFILER_DIR` in static initializers, so the runner sets them and runs itself again. Open's eager warm-ups would overflow the buffers too: the runner's MoE hook (a forwarding decorator over the target's hook) reads the profiler after every second eager B_L during open and the prefill warm-up chunk (never inside a capture; a replay calls no hook).

A measured prefill chunk's programs are attributed by their runtime ids. The runner notes ttnn's next device operation id right before its `LayerStack::run` call and its MoE hook at each `route(L)`, `cold(L)` and `end` call, which bracket the segments: A_0 = [run, route(0)) (the step's head with it: a Session restarted at position 0 is reset inside `run`, 61 `row_write` programs on Qwen4), B_L = [route(L), cold(L)), A_{L+1} = [cold(L), route(L+1)), H = [cold(39), end); readbacks and table writes are no programs, so each program falls in one range; the chunk shape's scores copy before the L1 readback (`docs/architecture.md` § 3.2 step 2) is enqueued before `route(L)`, so it is A_L's last program (stage empty). It also opens the Tracy zones `ttiom.hook.<run|begin|route|cold|end>` (text `chunk:<c> layer:<L>`) around those calls (`run`: an empty zone just before `run`), and the Runtime's `perf::Breakdown` (with `layer_events`) is set on the stack around each measured chunk (`dense::testing::set_breakdown`); Qwen4's `MoeStep` times into the same Breakdown throughout, as the engine's. All of this is in `test/`: no hook or zone outside `test/`, `python/` and `docs/` was added for it.

### The run directory

- `config.json`: `ttiom_commit` (`-dirty` with uncommitted changes), `tt_metal_version` (the package), `build_type`, `model` and `model_dir`, the options and `args` (`sessions`, `context_length`, `slot`, `position`, `position_fill`, `chunks`, `engram` among them), `env` (the variables set), `load_start` and `load_end` (1-minute load, io full avg60), `decode_positions` ([first, last]; decoding modes), `fill` (null when no prefill fill ran: P = 0 or a jump; `recorded` false otherwise). Handed over: `process` `child`, `chunks`, `wall_ms` and `chunk_wall_ms` (the fill process's chunk walls, profiler off), `open_ms` (its open), `save_ms`, `state_bytes`, `load_ms` (Σ of the loads), `loads` (one per fill call: two in mode `prefill`, since a load runs no chunk, so the warm-up chunk runs at P and the Session is loaded again; three in mode `all`). In this process: `process` `same`, `chunks`, `wall_ms`, `drain_ms`, summed over the run's fills (two in mode `all`). Top-level fields of their own: `moe`, `tracy_capture_pid`.
- `segments.json`: `segments`, all 81 in step order: `name`, `class` (A, B, H), `layer` (H: 40), `layer_kind`, `trace_id` (its `MeshTraceId`), `selected`. `variants`, B_L's variant captures (Qwen4's compact Hot Experts): `name` (`B_3v1`), `segment` (its B_L), `variant`, `trace_id`; the summarizer reports each as a segment of its own after its B_L, and counts one capture of B_L, the one replayed, in the whole step. `phases`, one per profiler read in order: `name`, `mode` (`warmup` for open, the prefill chunks, the warm-up steps and the step before the replays; `step`; `replay`; `prefill`, a measured chunk), `rows` ([first, end) data rows of the report this read appended), `sessions` (the read's `[trace id, replay session]` pairs, from `GetLatestProgramsPerfData()`), `untraced` (its programs outside any trace), `wall_ms` (a step's or chunk's wall around `run` + `Finish`; a replay phase's list of replay walls), `step`, `position`, `segment`, `variant` (a replay phase's: the B_L variant the base step's `route` chose, whose capture it replays; `docs/architecture.md` § 6.1). An in-process fill's chunk is a `warmup` phase (`prefill chunk <k>`) with empty `rows` ([r, r]; null with the profiler off), `sessions` [] and `untraced` 0, its `position`, `wall_ms` (run + `Finish` + drain) and `drain_ms`; a handed-over fill has no phases. A `prefill` phase adds `chunk`, `tokens`, `ops` (per segment the [first, end) report ids, the runtime ids encoded with the device id as `GLOBAL CALL COUNT` is: id × 1024 on device 0), `programs`, `breakdown` (the Breakdown's component totals over the chunk, `dispatch_ms`, `device_a_ms`, `sync_ms`, `routing_ms` among them, with `writes` and `readbacks`) and `layer_events` (per Event, its ms after each layer's L1 readback returned).
- `profiler/.logs/cpp_device_perf_report.csv`: tt-metal's per-program report, appended at every read: `GLOBAL CALL COUNT` (the program's runtime id, given at capture), `METAL TRACE ID`, `METAL TRACE REPLAY SESSION ID`, `OP NAME`, `CORE COUNT`, `DEVICE KERNEL DURATION [ns]` and its start and end cycles, `OP TO OP LATENCY [ns]` (tt-metal's columns: `tt_metal/impl/profiler/profiler_analysis.cpp`).
- With `--tracy`: `run.tracy` (~160 MB for the default selection), and, written by the summarizer's first run, `tracy_ops_data.csv` (`tracy-csvexport -m -s ";"`: the `TT_DNN_DEVICE_OP` messages, as tt-metal's `process_ops_logs.py` reads them; ~69 MB, one full message per call) and `host_zones.csv` (`tracy-csvexport -u`: every host zone with `name`, `zone_text`, `ns_since_start`, `exec_time_ns`, `thread`, except the device profiler's own, which are 99 % of them and run only inside the runner's reads).
- `fill/` (handed over): the fill process's `fill.json` (its walls, `save_ms`, `state_bytes`, `load_start`, `load_end`), its `config.json` and the target's own files; `state.bin` only while the run lasts.
- Written by the summarizer: `ops.csv`, `segments.csv`.

### The tables

Every program of a measured phase is attributed exactly: its trace id names the segment, its (trace, session) pair must be one of the phase's, and `idx` is its order by `GLOBAL CALL COUNT` within its session; a prefill chunk's eager program goes to the segment whose `ops` range holds its `GLOBAL CALL COUNT`, `idx` its order there. A program that matches nothing makes the summarizer exit 1, naming it. The warm-up phases are not reported.

`ops.csv`, one row per (mode, segment, idx), the median over the steps or the replays (prefill: per chunk):

| column | meaning |
|---|---|
| `mode` | `step`, `replay` or `prefill` |
| `segment`, `layer`, `layer_kind` | e.g. `A_3`, 3, `qsa`: `gdn` / `qsa` from `layer_types`, `+engram` on layer 1; `head` for H |
| `idx`, `op`, `stage` | position in the segment; tt-metal's op type; the ttiom stage (below) |
| `cores`, `attrs` | core count; the inputs' and outputs' shapes (padded W×Z×Y×X), dtypes, layouts and memory, and the attributes naming a fidelity, a compute-kernel config, a memory config or a dtype (`--tracy` only), each from the call's own op message. A run directory written without `TT_METAL_PROFILER_NO_CACHE_OP_INFO` shows `cached: shapes of call <n>` for a call whose program cache hit: its message names only the op hash, and call `n` is the first with that hash's full message (its shapes may differ) |
| `device_us` | device kernel duration |
| `gap_us` | device idle time before the op (below); empty for a replay's first op and for the first program of a read |
| `share` | (`device_us` + `gap_us`) over the step's total (step mode), the segment's (replay mode) or the chunk's (prefill) |
| `chunk` | prefill: the measured chunk (0 ..); empty otherwise |
| `host_us` | prefill (`--tracy`): the host dispatch time, from the end of the previous op's `TT_DNN_DEVICE_OP` zone in the segment (for `idx` 0 the end of the segment's opening `ttiom.hook.*` zone: run, route(L) or cold(L − 1)) to the start of this op's. tt-metal opens that zone after `EnqueueMeshWorkload` returns and only serializes the profiler's op message in it, so `host_us` is the op's whole host path (the ttnn wrapper, allocation, program-cache lookup, runtime args, the enqueue, back-pressure from a full queue) without the profiler's own cost (Σ of the zones: `profiler_us`). For `idx` 0 it also holds the host work before the segment (A_1: the Engram upload) |

`segments.csv`, one row per (mode, segment, chunk): `ops`, `device_us` (Σ), `gap_us` (Σ of the gaps inside the segment), `gap_before_us` (step and prefill: the gap before its first op), `wall_us` and `wall_best_us` (replay mode: median and best of the replay walls), `host_us` (replay mode: `wall_us` − `device_us` − `gap_us`, the host overhead below; prefill: Σ of its ops' `host_us`), `base_wall_us` and `base_wall_best_us` (the same from `--baseline`), `share` (of the step, of the replayed segments' total, or of the chunk), `chunk`.

Per measured prefill chunk the printout adds its wall (and the baseline's), Σ device, Σ gap (the gaps before segments included) and Σ `host_us` per layer kind (`<class> <kind>`) and per stage, the host phases per layer kind (means over its layers: the staging readback from A_L's last op zone to `ttiom.hook.route`, less `pick_rows` from `layer_events`' `picks`; the `route` hook, i.e. the Hot/Cold split, `prefill_passes` and the pass-table writes; the `cold` hook), the chunk's Breakdown, and the **Breakdown check**: `dispatch_ms` against Σ `host_us` + Σ `profiler_us` (the Runtime's dispatch scope holds the profiler's serialization), and the wall − `sync_ms` against the device span Σ device + Σ gap, each `within` or `NOT within` 10 %.

For the decode modes the printout adds the replay host overhead (median, range) and the wall check (below), the totals per class (A, B, H) and mode, the whole step from the replays (Σ over the 81 segments: measured with `--segments all`, else each missing segment scaled from the measured ones of its class and layer kind, then of its class, marked so), the step mode's whole step and the step walls, the baseline's step walls. Printed tables are sorted by share and cut at `--top`.

### Stage table (`stage_table`)

`uv run --project python python -m ttiom.perf.stage_table <run dir> [--baseline <off dir>] [--compare <run dir>] [--json]` reads a profiled `segment_profile` run directory after `segment_report` (`ops.csv`, `segments.json`, `config.json`) and summarizes step-mode rows into Markdown (default) or one JSON object (`--json`). Exits 2 naming the missing step when `ops.csv` is absent or its `stage` column is empty (a run without `--tracy`).

- **Groups** (6 canonical rows, each followed by its stage rows): `GR` (`gr_read_attn`, `gr_read_ffn`, `gr_write_attn`, `gr_write_ffn`), `MoE` (`router`, `shared_expert`, `moe_hot`), `GDN` (`gdn`), `QSA` (`qsa`), `head` (`head`), `other` (`moe_combine`, `engram`, `ffn_combine`, `final_mix`, `embed`, plus any unknown stage names listed in a stderr warning). Columns: ops, device ms, gap ms, total ms, share %.
- **Class × layer kind table:** `A gdn`, `A qsa`, `A gdn+engram`, `B …`, `H head` with the same columns.
- **Footer:** ops per step, Σ device, Σ gap, Σ total, profiled step wall (median of step phases), profiler-off step wall (`--baseline`), and ops under 10 µs (count and ms). `--compare B` adds Δ ms and Δ % per row (`run − B`).

### Hot Expert passes (`moe_passes`)

`uv run --project python python -m ttiom.perf.moe_passes <profiled dir> [--chunk N] [--k K] [--rows R]` reads a profiled prefill run's `ops.csv` (after `segment_report`) and `config.json` and prints, per measured chunk, the `moe_hot` stage's grouped passes (`devexp::prefill_passes`, `docs/architecture.md` § 5.2): the `mxfp4_matmul` calls and Σ device ms per `[n, Mg]` (the first input's shape; three calls a pass), passes per layer, padded rows (Σ n · Mg a pass) against valid rows (k × chunk rows × layers, k by `config.json`'s `model`, Qwen 8: the Qwen target is all-Hot), and the other `moe_hot` ops by family with calls and Σ device ms (BinaryNg split into the FFN multiplies and the k-plane adds `[1, 1, R, ·]`; a Unary over `[1, 1, k · R, ·]` is the combine buffer's zero fill); then the distinct `[n, Mg]` over all chunks, the programs a prompt compiles. A call without shapes (a cached op message) is counted apart.

### Reading the numbers

- **A gap** is tt-metal's op-to-op latency: from the end of the previous program's kernels to the start of this one's, on the device's clock. Inside a segment it is dispatch between two traced programs (≈ 0.5 µs). Before a segment's first op in step mode it is the host gap: whatever the host did between the two replays, i.e. the L1 (staging) readback after A_L and the router's pick before B_L, the P-table, E0 and Engram writes at the step's start, the replay calls. `host_zones.csv` shows those host calls (`execute_trace`, `FDMeshCommandQueue::finish`, `EnqueueProgram`, ...) on the main thread. The gap before A_0 of a step is not available (tt-metal computes the latency per read, and A_0 starts each step's read).
- **Σ device + Σ gap vs. the wall** (replay mode): the wall also holds a fixed host overhead, `host_us`: `execute_trace`'s enqueue of the trace, the dispatch's start of its first program (the first op's gap, which the segment's Σ gap leaves out) and the `Finish` round trip after its last, ≈ 33 µs whatever the segment. It is under 1 % of A_L and H but visible in B_L, so the summarizer checks Σ device + Σ gap against the wall within 10 % or 50 µs, whichever is larger, prints the segments outside it, and reports the overhead on its own line.
- **The profiler's overhead**: compare `wall_us` with `base_wall_us`. Device durations themselves come from the profiled run only.
- **`stage`** comes from Tracy zones `ttiom.stage.<name>` around each stage call in `Runtime::segment` (`src/dense/layer_stack.cpp`: `embed`, `engram`, `moe_combine`, `ffn_add`, `ffn_hc_post`, `hc_attn`, `attention`, `hc_ffn`, `router`, `shared_expert`, `moe_hot`, `head`). Those calls run only eagerly and at capture, never on a replay, so no traced op sequence and no replay changes. A replayed program's `GLOBAL CALL COUNT` is the runtime id it got at capture, the id in the `TT_DNN_DEVICE_OP` zone tt-metal opens around that capture-time op (`zone_text` `id:<n>`); the stage is the innermost `ttiom.stage` zone enclosing that zone on the same thread. Without `--tracy` `stage` and `attrs` are empty.
- The step mode runs every segment; its shares are of the whole step. The replay mode's shares are within the segment, so they rank the ops of one segment.
- **A prefill chunk's gaps** are the device's idle time between eager programs: where the host enqueues slower than the device runs, the gap before an op is roughly its `host_us` less the device time still queued ahead of it. Σ device + Σ gap is the chunk's device span; with the wall − `sync_ms` it should agree within 10 % (the Breakdown check), the rest being the T readback and the chunk's final `Finish`. A gap before A_L or B_L is the host phase between segments (the staging readback and `pick_rows`; the `route` hook).
- Qwen's B_L holds the Shared Expert and the Hot Experts (`mxfp4_matmul` and the slot sum).

### Recorded runs (`007-QWEN4-35B/QWEN-PERF/TOOLS`)

2026-12-11, the runner of ttiom `d80092e6` (taken at its pre-rebase twin `d54b0d4`, on no branch: the same `test/perf`, `python/*/perf` and `profile_target` files on the base `19a5977f`, without REPRO's and EVAL's changes), tt-metal packages `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, `segment_profile_qwen4` (default selection, `--mode all`, every Routed Expert Hot: 10,240 experts, largest S_l 256, 1,314,560 routed picks over the run, all Hot, 0 Host and Offline). Profiled (`20261211-142647`): 230 s test, load 1.7–3.1, io full avg60 10.5 at start (another job's writes) – 0.9; 221,119 programs, every one attributed; runner max RSS 22.8 GB; 458 MB written (`run.tracy` 391 MB), the summarizer (54 s, 8.7 GB RSS) adds 306 MB (`tracy_ops_data.csv` 265 MB). Profiler off (`20261211-142550`): 37 s test (the kernel and page caches warm), load 3.0–2.1, io 2.9–15.1, max RSS 10.2 GB, 110 KB written. µs:

| segment | kind | ops | Σ device | Σ gap | wall (profiled, median) | Σ / wall | `host_us` | wall off, best of 5 |
|---|---|---|---|---|---|---|---|---|
| A_0 | gdn | 54 | 815.2 | 36.0 | 882.3 | 96.5 % | 31.0 | 851.5 |
| A_1 | gdn+engram | 95 | 1242.6 | 56.8 | 1331.5 | 97.6 % | 32.1 | 1286.8 |
| A_3 | qsa | 157 | 1159.1 | 113.4 | 1305.5 | 97.5 % | 33.0 | 1248.5 |
| B_0 | gdn | 271 | 1762.8 | 131.5 | 1931.1 | 98.1 % | 36.7 | 1917.6 |
| B_1 | gdn+engram | 271 | 1760.3 | 132.1 | 1936.3 | 97.7 % | 44.0 | 1911.3 |
| B_3 | qsa | 271 | 1758.8 | 133.4 | 1933.4 | 97.9 % | 41.1 | 1912.9 |
| H | head | 29 | 2688.6 | 15.7 | 2742.4 | 98.6 % | 38.1 | 2725.4 |

- Decode, step mode: step wall 129.2 ms median profiled, **126.5 ms off** (ASSEMBLY's engine run 1′: 126.8 ms per step); device + gaps 128.4 ms per step: A 37.2 + 2.6 ms, B 70.5 + 15.4 ms (≈ 0.39 ms before each B_L: the staging readback, routing and the Hot pick tables), H 2.7 ms. Each B_L is the Shared Expert (7 ops) and the Hot Experts in scan mode over all 256 slots: 3 `mxfp4_matmul`, typecasts and multiplies, and 257 `ttnn::add` of the slot sum (258 `BinaryNg` ops in all).
- Prefill, one chunk at P = 0 (after an unmeasured warm-up chunk): **6.39 s profiled, 6.33 s off** (run 1′'s 24.8 s for 4 chunks: 6.2 s each; +2 %), 13,120 programs. Device 2.05 s, gaps 4.34 s: the device idles two thirds of the chunk. Per layer kind (µs, the 40 layers): B gdn device 1,033,845, gap 3,136,006, `host_us` 2,629,046; B qsa 358,668 / 1,084,504 / 919,642; A gdn 318,267 / 5,840 / 63,741; A qsa 272,811 / 1,380 / 48,221. By stage, `moe_hot` (the grouped Hot passes) holds 1.41 s of device, 3.92 s of gaps and 3.63 s of host dispatch: the host enqueues B_L's ≈ 270 eager programs slower than the device runs them. Host phases per layer: the staging readback 41–52 ms (the wait for A_L), `pick_rows` 2.1–2.4 ms, the `route` hook 5.7–6.0 ms (split, `prefill_passes`, the pass-table writes), `cold` 0.02 ms. Breakdown check: `dispatch_ms` 4,250.8 ms against Σ `host_us` + Σ `profiler_us` 4,255.4 ms (within 0.1 %); wall − `sync_ms` 6,158.6 ms against device + gaps 6,388.7 ms (3.6 %, within 10 %).
- **The host phases between A_L and B_L after `QWEN-PERF/FIXES/ROUTE-OVERLAP`** (2026-12-13, chunk 0 at P = 0, 4 chunks profiled, A = main a46c7453 `20261213-051529`, B = the leaf `20261213-055012`; that Issue's `runs-log.md`): per GDN layer `pick_rows` 2,512 → 1,542 µs, the `route` hook 3,107 → 547 µs, the L1 transfer 1.51 → 0.31 ms (`perf.sync_segments`); Σ gap before `shared_expert` 306.5 → 112.0 ms a chunk; profiler-off chunk wall 1,739 → 1,578 ms. What is left before B_L (≈ 2.8 ms a layer) is mostly `pick_rows`.
- **Vectorized/MT `route_rows`, direct-pack `PrefillPlanner::pack`, and overlapped `shared_expert` (`QWEN-PERF/FIXES/PREFILL-ROUTE-REST`)** (2026-12-14 on `ttb1`, chunk 0 at P = 0, A = main `f357bcda`, B = the leaf; that Issue's `runs-log.md`): `segment_profile` registers `dense::testing::set_segment_b_hook` (`ttiom.hook.b_begin`) right before `segment_b_shared` so B_L keeps `[shared_expert .. moe_hot]` and `segment_report` splits `host_us` at `ttiom.hook.route`. Per GDN layer `pick_rows` 1,224 → 207 µs, `route` 482 → 461 µs; Σ B gaps 96.14 → 37.86 ms (−58.28 ms on chunk 0; −74.6 / −61.4 ms on chunks 1–2; `shared_expert` gap 94.37 → 12.60 ms, `moe_hot` gap 1.77 → 25.25 ms); profiler-off chunk 0 wall 1,199.1 → 1,132.4 ms (−66.7 ms A/B mean; quiet B2 1,129.8 ms, −69.3 ms); `ttiom-eval speed` prefill 1,676.9 → 1,779.4 tok/s (+6.1 %) at 8k and 1,680.9 → 1,782.2 tok/s (+6.0 %) at 32k, decode unchanged (23.44 → 23.45 / 23.26 → 23.26 tok/s), Teacher/long `run.tsv` byte-identical, drift `bitwise_equal = True`.
- Deep position (`--mode prefill --position 126976 --position-fill jump`, `20261211-143545`, load 4.7–10.4, io 1.7–4.9): 93 s test, 145 MB (the summarizer, 20 s, adds 246 MB), max RSS 18.3 GB. The measured chunk at 126,976: **3.20 s profiled**, 7,508 programs, every one attributed; the QSA layers' A_L hold 674 ms of device time (`qsa` stage 602 ms, 3× P = 0's 201 ms), but B_L only 0.61 s (P = 0: 1.43 s) and 4,445 fewer programs: the zero state routes the chunk's rows to fewer experts, so fewer grouped passes. A jump measures the attention's growth with position; the MoE side of a deep chunk needs a real prefill to P (below).
- **The real fill** (`007-QWEN4-35B/QWEN-PERF/FIXES/SEGMENT-PROFILE-DEEP`, 2026-12-12, its runner as merged (ae450cd8) against main's at its base `636b8e4f` (with PREFILL-MOE-COMBINE and DECODE-MOE-COMPACT; main's per-read split from main's code with host clocks only, a diagnostic commit on the Issue branch, not merged), tt-metal packages `1143.670c211f1e`; runs and commands in that Issue's `runs-log.md`):
  - *Why a profiled fill could not reach 126,976 in one process.* Main's runner at `--mode prefill --position 16384`: fill chunks **22.6 s** each profiled (19.6–26.8 s; load 20 at start, io full avg60 1.1–9.3) against **2.09 s** with the profiler off (load 2.8, io 1.4–12), so 20.5 s of overhead per chunk. The same code with host clocks (17.3 s of overhead per chunk; load 8.7–2.8) splits it: the hook's 20 in-chunk reads 17.39 s (the read calls 17.14 s, including the `finish` each waits on; the op-name map copies 0.25 s, growing 132 → 368 ms over 8 chunks as the map grows); after the chunk, the read 130 ms, its map copy 12.5 ms and the report recount 6.4 ms; the op messages and the profiler's device cost (the rest) ≈ 0. With one drain per chunk instead, no op names, no recount and the op messages off, a fill to 126,976 still took **15.0 s per chunk** (43 chunks, ≈ 8.8k programs per drain) and `tracy-capture` reached 47 GB (≈ 1.1 GB per chunk) and was OOM-killed at 64G: every drained marker is processed and opens a Tracy zone (`DeviceProfiler::readDeviceMarkerData`), whether its row is kept or not.
  - *Handed over* (`--position 16384`, load 2.1–2.4, io 12): the fill process's chunks 2.09 s (2,093.7 ms mean against 2,091.9 ms off in this process), save 163 ms, two loads 275 ms: **57 ms of overhead per fill chunk**. Test 124 s; 137 MB written (411 MB after the summarizer). The measured chunk's 8,878 programs and 1.99 s wall equal the in-process fill's (2.0 s).
  - *Deep run*, `TTIOM_SEGMENT_PROFILE_ARGS='--mode prefill --position 126976'` through `segment_profile_qwen4` (load 1.1–2.2, io 0.0–9.4): **243 s test**, max RSS 19.6 GB, no dropped markers. Fill process: open 21.5 s, 62 chunks in 132.9 s (1.98 → 2.34 s per chunk with depth), save 0.95 s, a state file of 1,490,844,672 B (removed by the run); profiled process: two loads 1.46 s. **136.9 MB** written (`run.tracy` 126.8 MB), **411.2 MB** after the summarizer (21 s, 3.2 GB RSS). The measured chunk at 126,976 on the real state: **2.26 s profiled, 8,944 programs**, every one attributed (the jump's zero state: 3.20 s and 7,508 programs before PREFILL-MOE-COMBINE). Interpreting its terms is REMEASURE's.
  - `--mode all` (P = 0) after the change: 137 s test, 96,767 programs, 538 MB after the summarizer; phases, keys and `rows` equal main's, `config.json` differs only by `fill` (null).


## Op microbenchmarks (`opbench`)

`opbench` (`test/perf/opbench.cpp`) times alternative configurations of one TTNN or ttiom op at the decode segments' shapes (R = 32), without the device profiler and without a model: a before/after of one op in under a minute, where `segment_profile` needs a whole profiled run.

- **How it times.** Each bench builds its tensors (random inputs; weights and outputs zeros: a matmul's time does not depend on the values; `mxfp4_matmul/*` use real Coded Form pages, so their checks mean something), runs the call eagerly twice (compile, validate), captures `reps` calls in one trace and replays it 6 times, timing each replay on the host clock around `execute_trace` + `Finish`. The first replay is dropped; the median and the best of the other 5, ÷ reps, are the time per call. So a call's time includes the in-trace dispatch gap before it, as an op's share of a segment does; the one fixed overhead per replay (≈ 33 µs, § Segment profiles' `host_us`) is spread over the reps. The device is opened as the engine opens it (`dense::open_device(DeviceConfig{})`: its L1 layout, 256 MiB trace region, 2 CQs).
- **Build and run.** On a quiet machine via `cswremote` (which sources `~/.cswtmp/remote-run/env.sh`; locally, `set -a; . .cswd/machine.env; set +a` first):

```sh
/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/ttiom.qw4 run ttb1 \
  "cmake --build build --target opbench && build/test/perf/opbench --list 'qwen_*'"   # list; never opens the device
/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/ttiom.qw4 run ttb1 \
  "scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^opbench$' -V"                 # all
/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/ttiom.qw4 run ttb1 \
  "TTIOM_OPBENCH_ARGS='w1/* wo_a/*' scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^opbench$' -V"
```

  The ctest entry (`model` label, both locks, opt-in) passes `TTIOM_OPBENCH_ARGS` (split on spaces). Arguments: `fnmatch` globs on the names (none: all; one that matches nothing exits 2), `--list`, `--reps N` (every selected bench's reps), `--help`.
- **Names** are `<family>/<variant>`. `today` is the engine's call as it is (with the source line in a comment). Qwen dense weight matmuls (`qwen_*`): `<family>/today` matches the GGUF path (`src/model/dense/gguf_weights.cpp` BF16 weights for every 2-D dense matrix, `ds::Linear` matching `src/model/dense/dram_sharded_table.hpp`, cycling through one distinct weight copy per decode-step occurrence capped at 60 % of free DRAM so no rep reads the previous rep's weight; `qwen_head/today` uses 7 BF16 chunks, 2 readers, 1 copy ≈ 1 GB); `<family>/bfp8-today` keeps the old Pack dtypes (`BFP8_B` where the Pack used it; `qwen_head/bfp8-today` 5 chunks, 2 readers). `ds-w1-reshard`, `ds-w2-reshard` are the single-copy DRAM-sharded calls (`ds::plan` and `ds::Linear`, `src/dense/dram_sharded.hpp`: the weight width-sharded over the DRAM banks, N padded to a multiple of banks × readers tiles, 1 or 2 readers per bank, x resharded to L1 per call, the L1 output copied back to an interleaved DRAM tensor); `qwen_head/ds-<c>chunks-w<r>` cuts N into c such weights, x resharded once, writing into page views of one padded logits tensor; `prefill-today` and `prefill-unshard-w<r>` run a weight at a prefill chunk's 2,048 rows. `block_norm/g<G>-w<W>-<bf16|fp32>-r<R>` run `ttiom::ops::block_norm` with groups of G and a zero-centred weight at the default chunk count (`-c<C>`: C chunks per group, each divisor of G / 32 up to 64), checked by `dense_op_block_norm_long`. `qsa_index_list/r32-full`, `r32-half`, `r2048-full`, `r2048-half` run `ttiom::ops::qsa_index_list` at K = 512 and the default chunk count (`r32-full-c<C>` at C column chunks): full rows hold 512 distinct random block ids, half rows 256 and then `skip_row` lanes, every row tc = 3; checked by differing values against the host reference (`test/ops/qsa_index_list_reference`). `tile_row_read/row1`, `rows<n>` (n 2, 3, 4, 8, 32) run `ttiom::ops::read_tile_rows` on Qwen's fp32 TILE logits [32, 248,320] (H's head row into [1, vocab]; rows [0, n) into [n, vocab]: row by row below 3 rows, else the dense path), checked by differing values against `untilize` + `write_rows`, beside `untilize-copy` and `untilize-write_rows`. `mxfp4_matmul/<gate|up|down>-scan-n<n>`, `qwen-<m>-*`, and `<m>-grouped-mg<Mg>-g<n>` run `ttiom::ops::mxfp4_matmul` in scan and grouped modes on `make_coded_pages`' pages, checked by rel L2 against an fp64 host matmul on `decode_coded`'s weights (bounds 4e-3 bf16 out, 1e-3 fp32 out); `mxfp4_matmul/bl-slotlist-n<n>` times one layer's gate, up and down scan calls in one trace. `bfp8_slot_matmul/<gate|down>-scan-n<n>` and `<m>-grouped-mg<Mg>-g<n>` run `ttiom::ops::bfp8_slot_matmul` at Qwen's expert dims (gate `[512, 2048]`, down `[2048, 512]`) on `make_bfp8_pages`' pages beside their `mx-<case>` twins on `mxfp4_matmul`. `qsa_attention/<case>-<bfp8|bf16>` run `ttiom::ops::qsa_attention` on K/V `[1, 2, 131,072, 256]` (BFP8_b or bf16), bf16 q (`-fp32q`: fp32 q and out), lists at L = 2,052 (`decode-1`, `decode-32`, `pad-32`, `prefill-2048`, plus `-p<P>`, `-f<F>`, `-stage<s>` bounding variants), checked against `qsa_reference` (bound 4e-3 bf16 q, 1e-3 fp32 q). `gdn_step/d1`, `w4`, `v4`, `w16`, `p32`, `s32`, `mix`, `m4x8`, `v4x8` run `ttiom::ops::gdn_step` at Qwen's dims (H_k 16, H_v 32, N 32 sets), checked against `gdn_reference` (bound 4e-3). `qwen_gdn_ab/*`, `qwen_router/*`, `qwen_rope32/*`, `qwen_head_tail/*` time Qwen's narrow decode ops.
- **Reading the lines.** `<name>  <median> us/call (best <best>)  <GB/s>`; GB/s is the model weight's bytes (unpadded) over the median, so a padded DRAM-sharded weight (the router's N 384 → 512) shows less than it reads, and `-reshard` lines count only the weight; `gdn_step/s32`'s GB/s is its state's read + write (32 sets × 2 MiB × 2; 1 GB/s = 1,000 bytes per µs). `FAILED eager: <reason>`: the op rejected the config (usually its L1 circular buffers do not fit, `dataflow_buffer.cpp`, or `ds::plan` refused it); `FAILED trace: <reason>`: the capture or a replay threw, the trace is ended and released where tt-metal still can; the run goes on either way. A check line names its reference (`vs today`, or e.g. `vs fp64 host`, `vs eager`) and, where the bench sets a pass bound, ends `(bound <b>: ok)` or `(bound <b>: FAIL)`. `check rel L2 vs today: <x>`: a variant computing the same thing as today's, on the same inputs: ≈ 1e-7 is fp32 summation-order noise, ≈ 1 a wrong view or layout. `check max abs vs today: <x>`: the largest absolute difference on the host; 0 is bitwise equal (the layout-only variants). `check differing values vs today: <n>`: the count of values whose bits differ (`max_abs` hides the sign of a zero); 0 is bitwise equal. The `start`/`end` lines give the load and io pressure: a run with load ≥ 16 or io ≥ 5 is not a valid record.
- **Relation to `segment_profile`.** opbench's time of an op ≈ its `device_us` + `gap_us` in the profile: today's `wo_a` 449.8 µs against 447.6 + 0.5, `round_fp8` [64,32,512] 205.9 against 202.5 + 0.6, argmax 1492.7 against 1486 + 0.5 (within ≈ 2 %). Compare a family's `today` with the profile's row first: if they differ, the bench does not reproduce the stage (shape, dtype, memory), and its variants mean nothing for it.
- **Adding a bench.** One entry `{name, reps, weight bytes, make}`, where `make(MeshDevice&)` builds the tensors and returns a `Case{run, check, max_abs, differing, before_replay, against, bound}` (`check`, `max_abs` and `differing` optional: the variant's relative L2, largest absolute difference and count of differing values against today's, or against what `against` names; `bound`: the pass bound printed with each check; `before_replay(r)`: run before replay r, untimed, e.g. to rewrite an input the trace reads; no `run`: nothing to time, only the checks). A family is one `add_<family>(Table&)` function and one line in `benches()`. Let `today` call the engine's own code where it is reachable. `page_view` gives a DRAM- or L1-interleaved buffer another logical shape over the same pages (e.g. [1,1,32,20480] as [1,20,32,1024]), in TILE or ROW_MAJOR (`dense::page_view`).

### Qwen dense (`007-QWEN4-35B/QWEN-PERF/FIXES/DENSE-DS-CONFIGS`)

The `qwen_*` families: Qwen's dense weight matmuls at the site's x, out and fidelity under the default `qwen4.fp32` (hc, qsa, indexer, router), with rotating weight copies (`capped_copies`, 60 % of free DRAM). `<family>/today` is the GGUF path at BF16 site fidelity through the site's standalone call (`ds::Linear` matching `src/model/dense/dram_sharded_table.hpp`, or interleaved `ttnn::linear` for direct sites such as QSA q, GR up, PLE and the Drafter fc tops). `<family>/bfp8-today` keeps the old Pack format where the Pack used BFP8_b (else BF16); `<family>/bfp8-site` adds the BFP8_b baseline at site fidelity for old BF16-Pack families; `bfp8-hifi4`/`bfp8-hifi2`/`bfp8-lofi` add the other swept BFP8_b fidelities (`Shared Expert` is BF16 HiFi4 / BFP8_b HiFi2). `ds-w<r>-reshard` is the single-copy `ds::Linear` call; `prefill-today` (BF16) and `prefill-bfp8-today` (BFP8_b) are the interleaved 2,048-row calls, beside `prefill-unshard-w<r>` (`ds::Linear` R > 32). `qwen_se_gate_up` is gate_proj and up_proj in one call (x resharded once). `qwen_head/ds-<c>chunks-w<r>` is `lm_head` [2,048, 248,320] BFP8_b, fp32 out (`today` = 5 chunks, 2 readers); `-bw<n>` overrides `ds::plan`'s `in0_block_w` (measure-only). The families include `qwen_gdn_qkv`, `qwen_qsa_q`, `qwen_gr_up`, `qwen_ple_key`, `qwen_ple_value` and `qwen_drafter_fc_embedding`/`qwen_drafter_fc_hidden`.

2026-12-12, ttiom `d9435e8d`, 74 benches in 50 s, load 13.3 → 12.1, io full avg60 17.5 → 17.8 (io above the quiet threshold: another job's reads; every `today` within 1 % of PROFILE's job 2). µs per call (median); calls per Decode step and per prefill chunk; **bold**: the table's readers.

| family (K × N, weight; x → out; fidelity) | calls | today | ds-w1-reshard | ds-w2-reshard | prefill-today | prefill-unshard (table's) |
|---|---|---|---|---|---|---|
| `qwen_gr_down` 8192 × 384 (→ 512) BF16; fp32 → fp32; HiFi4 | 80 | 122.4 | **43.6** | 66.6 | 671.8 | 718.5 |
| `qwen_gr_final` 8192 × 256 BF16; fp32 → fp32; HiFi4 | 1 | 109.4 | **44.0** | 66.6 (pads 8 → 16 tiles) | 622.4 | 650.4 |
| `qwen_gdn_out` 4096 × 2048 BF16; bf16 → fp32; HiFi4 | 30 | 74.9 | 68.7 | **44.1** | 398.9 | 485.0 |
| `qwen_gdn_z` 2048 × 4096 BFP8_b; bf16 → bf16; HiFi4 | 30 | 40.5 | 69.2 | **34.5** | 377.0 | 417.9 |
| `qwen_qsa_o` 4096 × 2048 BF16; fp32 → fp32; HiFi4 | 10 | 80.8 | 69.3 | **52.7** | 460.7 | 545.9 |
| `qwen_qsa_k` 2048 × 512 BFP8_b; fp32 → fp32; HiFi4 | 10 | 33.2 | 30.4 | **16.7** | 176.6 | 180.9 |
| `qwen_qsa_v` 2048 × 512 BFP8_b; fp32 → bf16; HiFi4 | 10 | 33.4 | 30.0 | **16.6** | 164.3 | 171.5 |
| `qwen_qsa_index_qk` 2048 × 640 (→ 1024) BFP8_b; fp32 → fp32; HiFi4 | 10 | 33.4 | 30.7 (→ 768) | **18.6** | 177.5 | 215.6 |
| `qwen_se_gate_up` 2 × 2048 × 512 BFP8_b; bf16 → bf16; HiFi2 | 40 | 58.9 | 53.2 | **24.8** | 208.7 | 224.0 |
| `qwen_se_down` 512 × 2048 BFP8_b; bf16 → bf16; HiFi2 | 40 | 12.6 | 17.4 | **10.4** | 84.9 | 90.8 |

- fp32 x runs in tt-metal's DRAM-sharded program (GR, k, v, the indexer, `o`); its in0 buffer is counted at 4,096-B tiles.
- `lm_head`: 5, 6 and 7 chunks at 2 readers all take 1,945–1,963 µs (≈ 277 GB/s, the copy-back included); 4 chunks at 2 readers is refused by tt-metal's circular buffers (`ds::plan` let it through), every 1-reader config by `ds::plan`. `in0_block_w` 1 is 1,946.0 µs, 4 and 8 refused. Nothing to gain from chunks, readers or `in0_block_w`: the head keeps 5 chunks at 2 readers.
- GR down at `in0_block_w` 16 (the plan's 8): 38.4 µs against 43.6, ≈ 0.4 ms per step; 4: 63.2. It needs a per-Entry `in0_block_w` in the shared helper; not taken here.
- Prefill: the kept weights' unshard copies cost Σ (prefill-unshard − prefill-today) × calls ≈ 9.8 ms per 2,048-row chunk (GR down 3.7, `out_proj` 2.6, `in_proj_z` 1.2, `o` 0.9, SE gate/up 0.6, the indexer 0.4, SE down 0.2, the rest < 0.1). Measured (`segment_profile_qwen4 --mode prefill`, profiler off, the P = 0 chunk): 2,078.7 ms on main f47d01b4, 2,097.5 ms with the table, +18.8 ms (0.9 %), under the 1 % rule; `ttiom-eval speed` prefill 982.0 → 977.1 tok/s.
- In place (`segment_profile_qwen4 --segments all`, step mode, device + gap per call, reshard and copy-back included; main f47d01b4 → the leaf): GR down 121.2 → 43.9 µs (80 calls), final mix 107.1 → 42.9, `out_proj` 73.9 → 43.7, `in_proj_z` 39.4 → 34.4, `o` 81.5 → 52.7, `k` 32.0 → 17.2, `v` 32.2 → 17.1, `index_qk_proj` 32.9 → 19.2, SE gate + up 58.0 → 29.0 per layer, SE down 11.6 → 11.1; 17.77 → 8.56 ms per step. Step wall (profiler off) 60.95 → 51.12 ms; `ttiom-eval speed` decode 16.22 → 19.30 tok/s.
- Accuracy (user decision, 2026-12-12): the fp32 summation order is the only numeric change. Teacher-set `default` KL is 0.10760 against main's 0.10142, above the +0.002 bound. Multi-turn drift's mean KL is 0.006984 against the 0.00693 bound, with every depth within its own bound. Both misses were accepted. The Teacher-set KL reference for later leaves **stays 0.10142** (main at f47d01b4), not 0.10760, so that small rises cannot add up unnoticed. `o` at 52.7 µs (bound 50) was accepted as kept.

#### Portable GGUF `qwen_*/today` parity (`015-QW4-PERF/REBASELINE`)

2026-12-17 on `ttb1` (`ttiom.qw4` `85a1d0bb`, `tt-metal` `e2c005851b`, `RelWithDebInfo`, load `3.18 → 3.03`, io `0.26 → 0.16`, `TTIOM_OPBENCH_ARGS='qwen_*'`, 122 benches in `29.35 s`), compared against `P1` (`segment_profile_qwen4 --mode step --position 8192`, summing `InterleavedToSharded + Matmul + ShardedToInterleaved` for `ds::Linear` calls). Full record: `docs/perf/exp/261217-REBASELINE.md` § 4.4.

| Family | `today` (µs) | `bfp8-today` (µs) | `P1` `device + gap` (µs) | Delta | Notes |
|:--|--:|--:|--:|--:|:--|
| `qwen_gr_down` | 44.1 | 43.4 | 44.11 | −0.02 % | within 5 % |
| `qwen_gr_final` | 42.5 | 42.6 | 43.32 | −1.89 % | within 5 % |
| `qwen_gdn_out` | 43.9 | 44.0 | 43.34 | +1.29 % | within 5 % |
| `qwen_gdn_z` | 42.3 | 34.2 | 42.07 | +0.55 % | within 5 % |
| `qwen_qsa_o` | 52.7 | 52.5 | 52.59 | +0.21 % | within 5 % |
| `qwen_qsa_k` | 17.4 | 16.5 | 18.25 | −4.66 % | within 5 % |
| `qwen_qsa_v` | 17.7 | 16.4 | 18.25 | −3.01 % | within 5 % |
| `qwen_qsa_index_qk` | 20.8 | 18.4 | 21.50 | −3.26 % | within 5 % |
| `qwen_head` | 2,399.9 | 1,939.2 | 2,397.33 | +0.11 % | within 5 % (7 BF16 chunks vs 5 BFP8_b) |
| `qwen_router` | 26.8 | — | 26.43 | +1.40 % | within 5 % |
| `qwen_router_softmax` | 13.0 | — | 12.71 | +2.28 % | within 5 % |
| `qwen_se_gate_up` | 24.9 | 24.7 | 27.39 | −9.09 % | ~0.5 µs/op profiler overhead × 5 short ops (excl. `B_L` host gap) |
| `qwen_se_down` | 10.8 | 10.4 | 11.79 | −8.40 % | ~0.3–0.5 µs/op profiler overhead × 3 short ops |
| `qwen_se_scalar_gate` | 17.8 | — | n/a | — | merged into `qwen_router` (`[2048, 288]`) |
| `qwen_head_tail` | 540.7 | — | 126.70 | — | historical pre-`HEAD-ROW-READ` bench (`P1`: `TileRowRead` + `ArgMax`) |

#### Exact BF16 mixer schedules (`015-QW4-PERF/WEIGHTS/OP-DENSE-STREAM-EXACT`)

On 2026-12-22, `ttb1` Blackhole p150a, 11×10, eight DRAM banks, tt-metalium
`0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`, kernel changes through
`d62ab69c`. From the Qwen4 Mirror via `cswremote`, without watcher or profiler, run

```sh
cmake --build build --target opbench
scripts/device-run --device --wait 600 --timeout 450 -- build/test/perf/opbench \
  'mixer_exact/*-today' 'mixer_exact/*-prefill-stream4-b32' \
  'mixer_exact/gdn_qkv-decode-stream8-b16-trid' 'mixer_exact/gdn_z-decode-stream4-b32' \
  'mixer_exact/*_out-decode-stream8-b8*' 'mixer_exact/qsa_o-decode-stream8-b8*'
```

Medians in µs/call with rotating W (up to 30 GDN or 10 QSA copies), 20 calls/trace for
one live decode row and two for R=2048. Useful and padded W bytes coincide. HiFi4, Direct16c,
ring depth 4, reader/writer NoCs 0/1, BF16 weights, DRAM output. Only qkv uses TRIDs.
The settings column lists workers per bank and burst tiles. Both sides start with the same X
placement and dtype and include any required conversions.

| Site | X → Y | Useful / padded bytes | Settings | Decode original | Exact | Useful GB/s | R=2048 original | Packed | Increase |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| GDN qkv | BF16 → BF16 | 33554432 / 33554432 | 8 / 16 | 89.1 | 79.6 | 421.6 | 727.2 | 1005.9 | 38.3% |
| GDN z | BF16 → BF16 | 16777216 / 16777216 | 4 / 32 | 41.7 | 40.8 | 411.3 | 467.2 | 515.0 | 10.2% |
| GDN out | BF16 → FP32 | 16777216 / 16777216 | 8 / 8 | 42.1 | 40.6 | 413.5 | 483.0 | 524.8 | 8.7% |
| QSA o | FP32 → FP32 | 16777216 / 16777216 | 8 / 8 | 52.4 | 40.6 | 413.4 | 544.4 | 584.5 | 7.4% |

Standalone qkv matches interleaved TTNN linear with ascending two-tile blocks. The other
three match `ds::Linear` with two readers per bank, cyclic starts (two-tile blocks for z,
four for out/o) and whole-K FP32 DEST. For out/o, each group of four workers shares one
activation reader. It reads live faces in cyclic order from GDN norm's eight width shards
or QSA's interleaved input and signals peers after each burst. The other X inputs are
interleaved. The fused GDN test checks packing against the fused interleaved path, which
also starts at K=0. Fused DsKMajor uses a different K start.

All four decode pairs exceed 380 GB/s and improve on the original. **Packed prefill is slower
on all four.** Chunk uses four workers per bank to unpack one temporary interleaved W (32 MiB
for qkv and 16 MiB otherwise) before linear. The original prefill uses interleaved qkv and
`ds::Linear` for z/out/o. STREAM-MIXERS must check the model-level prefill and TTFT limits
before enabling these settings. The table requires an explicit schedule and leaves defaults unchanged.

#### Dense-stream tuning table (`015-QW4-PERF/WEIGHTS/STREAM-TUNE`)

The `dense_stream/*` families extend `opbench` with candidate configurations for the standalone Qwen4 dense sites,
matched rotating-weight baselines and checks: each candidate builds nontrivial random x and logical W packed like its
baseline, reports reshard/output-copy/reduction counts and `scratch_bytes` on a boundary line, and checks rel L2,
max abs (Exact candidates only) and raw bit differing values (`bound_differing = false` prints Reordered differing
counts without a pass bound). Same-block candidates on readers-2 `ds::Linear` sites are matched-block controls
(tolerance bound, differing unbound) because the old multicore pipeline's cyclic K start makes them order-different.
The L1-x boundary includes the explicit `ttnn::repeat(x, ..., input_l1_memory_config(plan),
x_l1)` conversion, and L1-output candidates copy their result back to DRAM, because no existing producer writes
`dense_stream`'s replicated HEIGHT_SHARDED L1 layout. Decode candidates use the same 20 trace repetitions and copy
schedule as the `qwen_*` baselines (`capped_copies(dev, occurrences, weight_bytes)`), and prefill candidates use one
weight copy and `reps = 2` matching `prefill-today`. Recorded 2026-12-22 (Round 2 rework) on `beha` (Blackhole p150a,
8 DRAM banks, 11×10 grid; load 6.23 → 3.17, io full avg60 0.17 → 0.01) at `ttiom.qw4` `e0dc553e`/`fb116152` on
`tt-metal` `0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`; paired baselines, controls and repeats
stayed on `beha`. The sweep/tables were balanced across hosts with the `ttb1` wide check below; the full raw logs,
`summary.tsv`, commands, knob sweeps and omission reasons are in workspace `docs/perf/exp/261222-STREAM-TUNE.md` and
`docs/perf/exp/261222-STREAM-TUNE/`.

```sh
/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/015-QW4-PERF/WEIGHTS/STREAM-TUNE/ttiom.qw4 run --no-sync beha \
  "scripts/device-run --device --ram --wait 1800 --timeout 1800 -- bash -c \"build/test/perf/opbench 'qwen_*' 'dense_stream/*' > build/opbench-sweep-beha.log 2>&1\""
```

Recommended entries in `src/model/dense/dense_stream_table.hpp` (all BankLocalNMajor, Direct16c, 2 readers/bank, plain
barriers, pinned `blk_k` 32 except `gr_up`'s K=256 `blk_k = 8`, pinned `ring_depth = 4`, `use_trid_ring = false`, NoCs (0,1),
decode `m_live = rows` 1–4, paired prefill Chunk 2048 / split 1 / accum 0 / DRAM I/O; copies are rotating sets; padded
bytes are the packed `nt_per_bank·banks·kt·tile_bytes` allocation — all listed shapes pack without padding waste).
Baselines are the matched original-site `today`/`bfp8-today`/`bfp8-site`/`bfp8-hifi2` calls at the same format and
fidelity; "control" is the same-I/O format K-block candidate (`accum_k_block = legacy_k_block`). Median µs are
sweep / repeat1 / repeat2 on `beha`.

| Site | Shape (K×N) | Device | Format / fidelity | I/O | K order | Reader settings | Copies | Useful / padded B | Median µs | Useful GB/s | Matched baseline µs (GB/s) | Δ | Check |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| `gr_up` | 256×8192 | beha p150a | BF16 / HiFi4 | DRAM x | Reordered | d16 w2 blk8 ring4 trid0 noc(0,1) | 80 | 4,194,304 / 4,194,304 | 16.6 / 16.7 / 16.6 | 252.0 | `today` 18.9 (221.5) | +12.2 % | rel L2 1.14e-07, differing 5211; control 24.1 µs |
| `gr_up` | 256×8192 | beha p150a | BFP8_b / HiFi4 | DRAM x | Reordered | d16 w2 blk8 ring4 trid0 noc(0,1) | 80 | 2,228,224 / 2,228,224 | 14.4 / 14.6 / 14.4 | 155.2 | `bfp8-today` 15.0 (148.5) | +4.0 % | rel L2 6.4e-08, differing 2602; control 24.4 µs |
| `qsa_q` | 2048×8192 | beha p150a | BF16 / HiFi4 | L1 x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 10 | 33,554,432 / 33,554,432 | 85.6 / 85.6 / 85.5 | 391.9 | `today` 90.2 (372.0) | +5.1 % | rel L2 9.91e-07, differing 8058; control 159.0 µs |
| `gdn_qkv` | 2048×8192 | beha p150a | BFP8_b / HiFi4 | L1 x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 30 | 17,825,792 / 17,825,792 | 62.4 / 62.4 / 62.4 | 285.6 | `bfp8-today` 62.7 (284.2) | +0.5 % | rel L2 0, differing 0; control 147.1/147.2 µs (Reordered-only; old cyclic start) |
| `ple_key` | 2048×8192 | beha p150a | BF16 / HiFi4 | DRAM x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 1 | 33,554,432 / 33,554,432 | 80.6 / 80.6 / 80.7 | 416.2 | `today` 90.0 (372.8) | +10.4 % | rel L2 1.04e-06, differing 8000; control 151.6 µs |
| `ple_value` | 2048×2048 | beha p150a | BF16 / HiFi4 | DRAM x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 1 | 8,388,608 / 8,388,608 | 30.1 / 30.1 / 30.1 | 278.5 | `today` 39.5 (212.1) | +23.8 % | rel L2 1.07e-06, differing 2002; control 50.9 µs |
| `ple_value` | 2048×2048 | beha p150a | BF16 / HiFi4 | L1 x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 1 | 8,388,608 / 8,388,608 | 29.0 / 29.0 / 29.0 | 288.9 | `today` 39.5 (212.1) | +26.6 % | rel L2 1.07e-06, differing 2002; control 46.3 µs |
| `ple_value` | 2048×2048 | beha p150a | BFP8_b / HiFi4 | DRAM x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 1 | 4,456,448 / 4,456,448 | 30.0 / 30.1 / 30.1 | 148.3 | `bfp8-today` 39.6 (112.5) | +24.2 % | rel L2 2.3e-07, differing 1372; control 51.2 µs |
| `ple_value` | 2048×2048 | beha p150a | BFP8_b / HiFi4 | L1 x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 1 | 4,456,448 / 4,456,448 | 24.5 / 24.5 / 24.6 | 181.8 | `bfp8-today` 39.6 (112.5) | +38.1 % | rel L2 2.3e-07, differing 1372; control 45.8 µs |
| `drafter_fc_embedding` / `drafter_fc_hidden` | 2048×2048 | beha p150a | BF16 / HiFi4 | DRAM x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 1 | 8,388,608 / 8,388,608 | 39.8 / 39.8 / 39.8 | 210.9 | `today` 42.6 (197.0) | +6.6 % | rel L2 1e-06, differing 2019; control 61.9 µs |
| `drafter_fc_embedding` / `drafter_fc_hidden` | 2048×2048 | beha p150a | BF16 / HiFi4 | L1 x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 1 | 8,388,608 / 8,388,608 | 34.2 / 34.3 / 34.2 | 245.0 | `today` 42.6 (197.0) | +19.7 % | rel L2 1e-06, differing 2019; control 52.8 µs |
| `drafter_fc_embedding` / `drafter_fc_hidden` | 2048×2048 | beha p150a | BFP8_b / HiFi4 | DRAM x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 1 | 4,456,448 / 4,456,448 | 39.7 / 39.8 / 39.8 | 112.1 | `bfp8-today` 42.7 (104.4) | +7.0 % | rel L2 1.06e-06, differing 1941; control 63.2 µs |
| `drafter_fc_embedding` / `drafter_fc_hidden` | 2048×2048 | beha p150a | BFP8_b / HiFi4 | L1 x | Reordered | d16 w2 blk32 ring4 trid0 noc(0,1) | 1 | 4,456,448 / 4,456,448 | 29.7 / 29.7 / 29.7 | 150.3 | `bfp8-today` 42.7 (104.4) | +30.4 % | rel L2 1.06e-06, differing 1941; control 53.1 µs |

Exact available-only entries in the table (order-preserving, matching the original output bitwise: `differing = 0`,
`rel L2 = 0`, `max abs = 0` at `accum_k_block = 2`; slower than the original call, exposed for Exact-only callers and
not performance recommendations):

| Site | Shape | Format / fidelity | I/O | Exact accum | Reader settings | Median µs (sweep) | Useful GB/s |
|---|---|---|---|---:|---|---:|---:|
| `gr_up` | 256×8192 | BF16 / BFP8_b HiFi4 | DRAM x | 2 | d16 w2 blk8 ring4 trid0 noc(0,1) | 24.1 / 24.4 | 174.0 / 91.4 |
| `qsa_q` | 2048×8192 | BF16 / HiFi4 | DRAM x / L1 x | 2 | d16 w2 blk32 ring4 trid0 noc(0,1) | 167.2 / 159.0 | 200.7 / 211.0 |
| `ple_key` | 2048×8192 | BF16 / HiFi4 | DRAM x | 2 | d16 w2 blk32 ring4 trid0 noc(0,1) | 151.6 | 221.3 |
| `ple_value` | 2048×2048 | BF16 / BFP8_b HiFi4 | DRAM x / L1 x | 2 | d16 w2 blk32 ring4 trid0 noc(0,1) | 50.9 / 46.3 (BF16), 51.2 / 45.8 (BFP8_b) | 165.0 / 181.3, 87.0 / 97.2 |
| `drafter_fc_embedding` / `hidden` | 2048×2048 | BF16 / BFP8_b HiFi4 | DRAM x / L1 x | 2 | d16 w2 blk32 ring4 trid0 noc(0,1) | 61.9 / 52.8 (BF16), 63.2 / 53.1 (BFP8_b) | 135.6 / 158.9, 70.6 / 83.9 |

AC 3's ≥ 380 GB/s target is scoped to the recommended table entries (the routes this Issue changes). The recommended
wide BF16-x row on `beha` is `ple_key` DRAM at 416.2 GB/s, and the FP32-x `qsa_q` L1 row reaches 391.9 GB/s (≥380).
Retained originals of omitted sites are outside the recommendation set: `gdn_qkv` 434.2, `gdn_z` 401.9 and `gdn_out`
382.0 GB/s on `beha`; `gdn_out` is 377.1 GB/s on `ttb1` (below 380), and no `dense_stream` candidate wins there at the
corrected boundary, so its original route is retained and the site is omitted from the table. `qsa_q`/`qsa_o` are
FP32-x shapes: `qsa_o`'s best at the full boundary is its original call 52.6 µs (319 GB/s; its L1 candidate with
conversion is 59.9 µs / 280 GB/s), so `qsa_o` is omitted. Every recommended
row above is faster than its matched original-site call in all three same-host medians. `qsa_q` DRAM whole-K is
90.3 µs vs 90.2 µs original (omitted; its DRAM entry keeps Exact-only). `gdn_qkv` BFP8_b L1 is Reordered-only because
the old readers-2 `ds::Linear` cyclic K start changes the summation order (matched-block L1 control 147.1/147.2 µs).
Omitted sites (`gdn_qkv` BF16, `gdn_z`, `gdn_out`, `qsa_o`, `qsa_k`, `qsa_v`, `qsa_index`, `se_gate_up`, `se_down`,
`gr_down`, `gr_final`, and BFP8_b non-winners including `ple_key` BFP8_b) were all slower than their original calls
with the full boundary; their measurements and reasons are in the workspace record and `summary.tsv`. The BFP8_b L1
whole-K sweep (`gdn_qkv` 62.4 vs 62.7 wins; `gdn_z` 36.9 vs 34.2, `gdn_out` 41.7 vs 35.0, `qsa_k` 19.8 vs 16.6,
`qsa_v` 19.6 vs 16.4, `qsa_index` 22.8 vs 18.4, `se_gate_up` 27.1 vs 24.8, `se_down` 16.7 vs 10.4, `ple_key` 62.9 vs
53.6 all lose), ring depth 2..8 and TRID on/off (within noise, no win), and reader/placement/blk_k/NoC/rotating/m4
sweeps are recorded in `docs/perf/exp/261222-STREAM-TUNE.md`; the legacy `dense_stream/*` OP-DENSE-STREAM family
(LM head chunks, GR down 8192×288, BFP4, HiFi2/LoFi/rotating) is restored alongside these benches.

`ttb1` verification (`opbench-ttb1-wide.log`, `ttiom.qw4` `fb116152`, `tt-metal` `e2c005851b`, 2026-12-22, 28 benches,
exit 0, load 5.42 → 7.22, io full avg60 0.29 → 0.25, device lock wait 62 s): recommended rows matched `beha` within
1 % and beat their same-host baselines — `gr_up` BF16 16.6 µs / 252.4 GB/s vs `today` 19.1 (219.9), BFP8_b 14.4 / 155.1
vs 15.2 (146.2); `qsa_q` L1 85.6 / **392.1** vs 90.7 (370.1); `gdn_qkv` BFP8_b L1 62.4 vs 62.7; `ple_key` DRAM
80.5 / **416.6** vs 90.5 (370.8); `ple_value` BF16 DRAM/L1 30.0/29.0 vs 39.5, BFP8_b 30.0/24.5 vs 39.6; `drafter`
BF16 DRAM/L1 39.7/34.2 vs 42.7 (and BFP8_b 39.7/29.7; hidden L1 34.2/29.7). Original wide baselines on that run:
`gdn_qkv` 77.3 (434.4), `gdn_z` 42.3 (396.4), `gdn_out` 44.5 (377.1 — retained original, outside the recommendation
set and below the 380 GB/s target), `qsa_o` 52.9 (316.9).

Prefill R = 2,048 paired route (same packed allocation; Chunk route allocates `scratch_bytes = kt·nt·w_tile` and
unpacks then runs `ttnn::linear`; values µs per call, candidate / `prefill-today` / `prefill-bfp8-today` /
`prefill-unshard-w2`, BF16 / BFP8_b):

| Site | scratch B (BF16 / BFP8_b) | Candidate | `prefill-today` / `prefill-bfp8-today` | `prefill-unshard-w2` |
|---|---:|---:|---:|---:|
| `gr_up` | 4,194,304 / 2,228,224 | 455.6 / 442.1 | 421.4 / 420.8 | 430.2 / 430.2 |
| `qsa_q` | 33,554,432 / 17,825,792 | 1207.9 / 1081.5 | 938.2 / 939.5 | 1025.8 / 1025.8 |
| `ple_key` | 33,554,432 / 17,825,792 | 1134.6 / 1005.0 | 863.7 / 863.1 | 949.2 / 949.2 |
| `gdn_qkv` | 33,554,432 / 17,825,792 | 998.5 / 871.8 | 728.5 / 728.4 | 812.6 / 812.6 |
| `ple_value` | 8,388,608 / 4,456,448 | 324.0 / 287.7 | 241.5 / 242.1 | 261.8 / 261.8 |
| `drafter_fc_embedding` | 8,388,608 / 4,456,448 | 352.4 / 311.2 | 269.9 / 265.2 | 286.0 / 286.0 |
| `drafter_fc_hidden` | 8,388,608 / 4,456,448 | 352.8 / 311.1 | 269.7 / 265.2 | 287.4 / 287.4 |

The paired prefill route is slower than unsharded `prefill-today` because the packed allocation must be unpacked into
an interleaved transient (`scratch_bytes`) before `ttnn::linear`; wiring Issues must weigh this against decode
savings. Host tests cover Decode live rows 1–4 and the paired R = 2,048 route from the same packed layout.

### TILE row read (`007-QWEN4-35B/QWEN-PERF/FIXES/OP-TILE-ROW-READ`)

`tile_row_read/*`: `ttiom::ops::read_tile_rows` on Qwen's fp32 TILE logits [32, 248,320] (`row1`: H's head row into [1, vocab]; `rows<n>`: rows [0, n) into [n, vocab]), each checked by differing values against `untilize` + `write_rows` (bound 0), beside today's chain at the same vocabulary (`untilize-copy`: `ttnn::copy(ttnn::untilize(..), rm)`; `untilize-write_rows`: one row by `write_rows` from the untilize's transient, which allocates 31.8 MB). The op reads a src tile row with fewer than `tile_row_read_dense_rows` (3) written rows row by row (each row's two 64-B face-row pieces per tile from DRAM), and one with 3 or more in whole tiles, rearranged in L1 (the dense path); the choice is made on the device from the table.

2026-12-12, ttiom `1134fe02`, tt-metal e2c005851b (after the 17:19 reinstall; every row of this table from one run), `tile_row_read/*` (8 benches), load 4.3 → 4.3, io full avg60 26.3 → 24.6 (io above the quiet threshold: other jobs' disk reads; the earlier runs below at io 0.2–24 agree within 3 %). µs per call (median).

| bench | path | µs | differing |
|---|---|---|---|
| **`tile_row_read/row1`** | row by row | **45.9** | 0 |
| `tile_row_read/rows2` | row by row | 83.7 | 0 |
| `tile_row_read/rows3` / `rows4` / `rows8` | dense | 104.4 / 112.5 / 117.2 | 0 |
| **`tile_row_read/rows32`** | dense | **274.2** | 0 |
| `tile_row_read/untilize-copy` | — | 419.8 | — |
| `tile_row_read/untilize-write_rows` | — | 223.6 | — |

- **Verdicts.** One row: 45.9 µs ≤ 50 (the bound the user set after the 20-µs one proved out of reach, below); against today's chain to the head row (untilize + copy + `write_rows`, ≈ 450 µs at this vocabulary) it saves ≈ 0.4 ms a step. 32 rows: 274.2 µs ≤ `untilize-copy`'s 419.8.
- **The threshold.** Row by row costs ≈ 38 µs a row (2: 83.7, 3: 122.2, 4: 160.2, 8: 274.4 with the dense path off); dense ≈ 97 µs for 2 rows and then ≈ 5.5 µs a row. They cross between 2 and 3 rows, so K = 3.
- **The one-row floor** (measure-only kernel switches, not kept, same build): the reads alone (no write) 31.7 µs; the write alone (no read) 23.0 µs. A ROW_MAJOR row is one interleaved page, so the 993,280-B dst row sits in one DRAM bank, and 110 cores writing their 9 KB slices into it are bound by that bank. The reads are 15,520 64-B requests over the 8 banks, bound by the banks' request rate, not by the issuing cores: the time is the same on 33, 66 or 110 cores. Chunked read/write overlap gave 45.4–45.7 µs, a stateful per-bank read issue no gain, and a write on the second NoC from the reader RISC hung the device.
- **The dense path's assembly.** Local L1 → L1 NoC reads of the 64-B pieces: 274 µs for 32 rows (a stateful issue of them 268.5, not kept); RISC word copies instead: 774 µs. Before the dense path, 32 rows read row by row cost 1,048–1,072 µs.
- **In place** (`HEAD-ROW-READ`, `segment_profile_qwen4 --mode step --segments all`, profiled, decode, d9d525ca → the leaf, 2026-12-13, load 0.8–2.8): the head chain after `lm_head` 532.1 µs (untilize 188.1, copy 228.7, `write_rows` 33.4, argmax 81.9) → 127.1 µs (`read_tile_rows` of the head row 43.2, argmax 83.8); segment H 2,623.5 → 2,219.0 µs; step wall (profiler off) 43.881 → 43.487 ms. `ttiom-eval speed` decode p50 44.585 → 44.165 ms (22.43 → 22.64 tok/s).
- Earlier record, tt-metal 670c211f1e (before the 17:19 reinstall), ttiom `05505029`, row by row only: `row1` 48.7, `rows32` 1,072.2, `untilize-copy` 432.7, `untilize-write_rows` 231.8 µs (load 11.1, io 0.16).

### Untilize row scatter (`007-QWEN4-35B/QWEN-PERF/FIXES/OP-UNTILIZE-ROW-SCATTER`)

`untilize_row_scatter/*`: `ttiom::ops::untilize_row_scatter` fuses `ttnn::untilize` + `ops::write_rows` for Qwen's prefill MoE output `y` `[1, 1, R, 2048]` (fp32 TILE) scattered into `yall` `[1, 1, 16384, 2048]` (fp32 ROW_MAJOR, ~79% valid rows), eliminating the transient ROW_MAJOR copy and ~432 dispatches/chunk. It uses a row-parallel 3-kernel `pack_untilize` pipeline (`UnpackToDestFp32`, `fp32_dest_acc_en = true`, adaptive power-of-2 column strips when `Ht < num_cores`, double-buffered `cb_out` capped at `max_full_ct = 8` → 1,024 B writes and 96 KiB L1/core), bit-exact (`differing = 0`, bound 0) including `-0`, NaN payloads, infinities, and denormals.

2026-12-14 on `ttb1` (grid 11×10, DRAM 8×1, tt-metal `e2c005851b`, load 1.02, io 0.23), `opbench 'untilize_row_scatter/*'` (median µs/call, effective DRAM GB/s):

| bench | µs | GB/s | differing |
|---|---|---|---|
| **`untilize_row_scatter/r4096`** | **144.4** | **417.3** | 0 |
| `untilize_row_scatter/r2048` | 75.0 | 399.6 | 0 |
| **`untilize_row_scatter/r1024`** | **42.4** | **352.0** | 0 |
| `untilize_row_scatter/r512` | 24.8 | 309.6 | 0 |
| `untilize_row_scatter/r128` | 9.5 | 194.6 | 0 |
| `untilize_row_scatter/r32` | 6.8 | 66.6 | 0 |
| `untilize_row_scatter/untilize-write_rows-r4096` | 377.4 | 159.6 | — |
| `untilize_row_scatter/untilize-write_rows-r1024` | 113.1 | 132.0 | — |

- **`full_ct` tuning (`r4096` / `r2048` / `r1024` µs):** single-buffered 64 (8,192 B writes) 162.1 / 91.0 / 47.1; double-buffered 32 (4,096 B) 151.4 / 85.9 / 47.0; 16 (2,048 B) 145.1 / 80.6 / 44.7; **8 (1,024 B) 144.4 / 75.0 / 42.4** (kept); 4 (512 B) 149.4 / 75.7 / 42.9.
- **In place at 8k (`segment_profile_qwen4 --mode prefill --chunks 4`, `00bad45171be` path → `a4ea21475027`, 2026-12-14 on `ttb1`):** mean over 4 chunks (432.5 calls/chunk): `y` `Untilize` (40.24 ms) + `RowWrite` (40.98 ms) = **81.22 ms/chunk** → `UntilizeRowScatterDeviceOperation` **30.36 ms/chunk** (**−50.86 ms/chunk**, −62.6%, 2.68× faster; `moe_hot` 432.83 → 381.84 ms/chunk). Profiler-off chunk wall: **1,139.8 → 1,094.8 ms/chunk** (**−45.0 ms/chunk**, −3.95%).
- **End-to-end 8k (`ttiom-eval speed` 8k, `--cap-gib 48` on `ttb1`):** prefill **1,747.9 → 1,853.1 tok/s** (+6.0%, total 4,686.8 → 4,420.8 ms, −66.5 ms/chunk; `device_a` 3,943.4 → 3,784.1 ms, `dispatch` 587.2 → 480.5 ms); decode **23.43 → 23.44 tok/s** (p50 42.67 → 42.65 ms, unchanged); 257/257 tokens identical; Teacher `ttiom-eval quality --configs default` `run.tsv` byte-identical (`cmp`).
- **Gate:** saved 50.86 ms/chunk device time ≥ 20 ms/chunk gate; wired into `HotExpertFfn::enqueue_prefill`.

### mxfp4_matmul (`004-IQUANTS/OP-MXFP4-MATMUL/BENCH`)

2026-11-17, ttiom `e83dd97369`, tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo; the family (33 benches) in 11.9 s wall, then the prototype's `mm bench … 20 decode` (MXFP4-MATMUL's `experiments/`, rebuilt from `fa02706` in `/v/data2/tmp/iquants-op-mxfp4-matmul/`, pages from `pack_slots.py bench`), then the slot-list benches again, in one `device-run` session; load 1.94 → 1.62, io full avg60 3.37 → 2.20. µs per call (median), GB/s of Coded Form pages; every check within its bound (rel L2 ≈ 5.0e-4 bf16 out, ≈ 7.2e-5 fp32 out).

| scan, n of 20 | gate | up | down |
|---|---|---|---|
| 1 | 50.4 (124 GB/s) | 50.4 | 58.4 (107) |
| 2 | 77.3 (162) | 77.1 | 88.5 (142) |
| 8 | 196.7 (255) | 196.5 | 261.4 (192) |
| 20 | 433.6 (289) | 432.8 | 610.5 (205) |

| grouped, Mg × groups | gate | up | down |
|---|---|---|---|
| 32 × 1 / 32 × 8 | 50.2 / 300.1 | 50.3 / 299.6 | 49.9 / 248.8 |
| 64 × 1 / 64 × 8 | 57.8 / 402.6 | 57.8 / 401.6 | 50.5 / 309.6 |
| 128 × 1 / 128 × 8 | 84.7 / 608.3 | 84.8 / 607.9 | 61.9 / 405.4 |

Slot list: one layer's three scan calls with the device mask, rewritten before every replay (0 values differing from eager), against the prototype's A pick (gate + up + down, the active list fixed in the program) in the same session:

| n of 20 | `bl-slotlist-n<n>` (first / second run) | prototype A pick (L0 experts) | difference (bound +30) |
|---|---|---|---|
| 1 | 147.0 / 146.5 | 150.7 | −4.2 |
| 2 | 236.1 / 236.5 | 219.2 | +17.3 |
| 8 | 648.4 / 648.3 | 650.6 | −2.3 |

- Every n is within the 30 µs bound. The separate calls sum to 159.2, 242.9, 654.6 µs (n 1, 2, 8; one trace of the three is faster at n = 1). Against the prototype's per-matrix times (gate / up / down 50.3 / 50.3 / 50.0, 74.9 / 74.9 / 69.4, 197.9 / 200.3 / 252.3, 443.7 / 443.8 / 618.5), gate and up are level and down is slower at n 1 and 2 (58.4, 88.5), level at 8 and 20 (261.4, 610.5); the cause is not isolated (no tuning here).
- The whole table (281 benches, the family included) in 25.2 s right after, in the same session.

#### One core range for the program (`007-QWEN4-35B/OP-LAUNCH-CORE-RANGES`)

The program's CBs, semaphores and kernels had a `CoreRangeSet` of 110 one-core ranges, so tt-metal sent every core's config as its own unicast on every launch and trace replay; now they have the whole grid as one `CoreRange` (as `gdn_step` since `007-QWEN4-35B/OP-GDN-STEP-SPEED`), the per-core runtime args unchanged. 2026-12-07, before: ttiom `d2dfe253e8` (the base), after: this change on that base (opbench reported `a9a391ef8b`, a branch commit before rebase), one `device-run` session each, ≈ 8 min apart, tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, `mxfp4_matmul/* bfp8_slot_matmul/*` (69 benches, warm kernel cache); before load 10.45 → 12.81, io full avg60 0.00 → 0.00; after load 2.09 → 4.30, io full avg60 3.94 → 3.23 (a first after run that ended at load 36.5 gave the same numbers within 0.6 µs but is not the record). µs per call (median); every check within its bound, the same as before.

| scan, n of 20 | gate | up | down |
|---|---|---|---|
| 1 | 50.5 → 45.1 | 50.4 → 45.2 | 58.4 → 56.1 |
| 2 | 77.2 → 74.8 | 77.1 → 74.8 | 88.5 → 86.3 |
| 8 | 196.5 → 194.5 | 196.5 → 194.3 | 261.3 → 259.1 |
| 20 | 434.0 → 431.7 | 432.7 → 431.6 | 610.4 → 606.9 |

| grouped, Mg × groups | gate | up | down |
|---|---|---|---|
| 32 × 1 | 50.3 → 41.9 | 50.2 → 41.9 | 49.9 → 37.0 |
| 32 × 8 | 300.1 → 297.4 | 299.7 → 297.4 | 247.9 → 246.7 |
| 64 × 1 | 57.9 → 55.4 | 57.8 → 55.5 | 50.4 → 46.3 |
| 64 × 8 | 402.8 → 399.5 | 401.7 → 399.5 | 311.0 → 307.5 |
| 128 × 1 | 84.8 → 82.7 | 85.0 → 82.7 | 61.9 → 59.7 |
| 128 × 8 | 607.5 → 606.5 | 606.9 → 606.0 | 404.4 → 403.3 |

| slot list, n of 20 | `bl-slotlist-n<n>` |
|---|---|
| 1 | 146.5 → 143.8 |
| 2 | 236.2 → 233.6 |
| 8 | 647.5 → 646.1 |

- Every case is faster: ≈ 1–3.5 µs a call where the kernels run long, and 4–13 µs at the short calls (n = 1: 45.1, 45.2, 56.1; grouped Mg 32 × 1: 41.9, 41.9, 37.0). In a trace a launch's dispatch overlaps the call before it, so the ≈ 40 µs saved shows only where it bounded the call; at these shapes the kernels' own time (≈ 37–45 µs) mostly did.

#### Grouped mode with a shared x and the padding index (`007-QWEN4-35B/QWEN-PERF/FIXES/OP-MXFP4-MATMUL-COMPACT`)

2026-12-12, tt-metal packages 670c211f1e, one quiet device job each (load 6.3 → 2.9 and 2.9 → 1.4, io full avg60 3.2 → 0.04): `TTIOM_OPBENCH_ARGS='mxfp4_matmul/*'`, main e6c630b1 then the leaf; the padding rows from a second leaf job (load 1.3 → 4.7). µs per call, median of 5 replays of 20 calls; GB/s the pages of the distinct slots read. Every grouped bench below equals the scan output of the same x rows and slots bitwise (its check is +inf otherwise) and is within the op tests' rel L2 bound against the fp64 host matmul.

Qwen's decode shapes, S = 64 (`qwen-<m>-…`), groups on slots i · 64 / G:

| G | gate grouped, x copied (main's compact path) | gate grouped, shared x (the leaf's) | gate scan, n = G | down grouped (per-group h) | down scan, per-slot h |
|---|---|---|---|---|---|
| 8 | 114.0 (39 GB/s) | **43.3** (103 GB/s) | 45.1 | 54.2 | 70.6 |
| 16 | 222.7 | 56.3 | 58.0 | 104.4 | 119.3 |
| 32 | 441.0 | 81.3 | 82.9 | 205.6 | 216.1 |
| 64 | 875.8 | 141.4 (252 GB/s) | 142.3 | 408.6 | 407.6 |

- Copied x costs ≈ 13.7 µs a group, one multicast handshake per group; shared x is the scan's cost, slightly below it (no mask compaction of 64 entries).
- Down keeps per-group h (52 µs in the compact path's profile, ≈ 85 GB/s); its speed is OP-MXFP4-MATMUL-SPEED's.
- Padding index (`kMxfp4Pad`, `docs/architecture.md` § 5.4): Qwen gate with shared x drops from 43.4 µs (6 distinct + 2 repeats) to 32.1 µs (6 + 2 padding groups, matching 6 groups at 32.0 µs); Qwen's one Session always fills its 8 groups.

#### Kernel throughput: reader pipelining, early shared-x multicast, and group-parallel per-unit x (`007-QWEN4-35B/QWEN-PERF/FIXES/OP-MXFP4-MATMUL-SPEED`)

2026-12-14 on `ttb1` (Blackhole p150a, 11×10 grid, tt-metal `0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`), `build/test/perf/opbench 'mxfp4_matmul/qwen-*'` (35 benches, 5 replays × 20 calls; every bench passes rel L2 `0.00474–0.00478` vs `0.006` bf16 and `0.00404–0.00407` vs `0.005` fp32, and bitwise scan equality). Class: **bit-exact** (ascending K-tile fp32 Dest reduction preserved in every mode).

- **Step 1 roofline study & profiler attribution** (J1, load 8.67 → 5.74, io full avg60 0.02 → 0.14):
  - Decode `gate` shared-x (`G = 8`, 44.0 µs, 101.3 GB/s, 12.20 TFLOP/s): 128 items on 110 cores (18 cores take 2 items, 92 take 1); cores 0..15 read W before signaling `x_mcast` (13.3 µs barrier) and `w_read` (0.66 µs) was serialized with `exp_write` (0.54 µs).
  - Decode `down` copied-x (`G = 8`, 54.0 µs, 82.5 GB/s, 9.94 TFLOP/s): 8 serial `x_mcast` barriers (33.6 µs) with 46/110 cores idle per wave.
  - Prefill grouped copied-x (`[32, 128]` gate 878.6 µs / 20.3 GB/s / 9.78 TFLOP/s; `[64, 64]` 1,137.1 µs / 31.4 GB/s / 7.55 TFLOP/s; `[128, 32]` 1,762.5 µs / 40.5 GB/s / 4.87 TFLOP/s; `[32, 128]` down 338.8 µs / 52.6 GB/s / 25.35 TFLOP/s): 32–128 serial `x_mcast` barriers (76–97 % of call time) with 94/110 (gate, 85.5 %) or 46/110 (down, 41.8 %) cores idle per wave.
- **Step 2 (kept, bit-exact; J3, load 3.19 → 3.71, io 6.34 → 4.39):** double-buffered `read_w` (next `group_pages` DRAM reads overlapped with `exponent_sections`) + immediate shared-x multicast on sender core `cores - 1` (a 1-item core at `G = 8`, hiding `x_mcast` behind the 2-item cores).
- **Step 3 (kept, bit-exact; J4, load 0.72 → 1.94, io 0.45 → 0.25):** group-parallel contiguous-item schedule (`mxfp4_item_range`, `mxfp4_part_cols`) for per-unit x (`!x_shared`: copied-x grouped and per-slot scan), eliminating all serial `x_mcast` barriers and lifting core utilization to 100 % while reusing one direct DRAM read of `x_u` across contiguous columns of unit `u`.
- **Step 4 (dropped per stop rule):** K-split for decode `gate`/`up` `G = 8` (128 items on 110 cores) has max theoretical gain ~0.3–0.4 ms/step (< 1 ms/step) and 0 ms/chunk on prefill (< 50 ms/chunk), and is numerics-changing; dropped.

Qwen decode shapes (`S = 64`, `Mg = 32`), base → Step 2 → Step 3 (µs/call, Coded W GB/s):

| Shape | Base (J1) | After Step 2 (J3) | After Step 3 (J4) | Final TFLOP/s |
|---|---|---|---|---|
| `qwen-gate-grouped-shared-g8` | 44.0 (101.3) | 35.6 (125.2) | **35.6** (125.2) | 15.08 |
| `qwen-gate-grouped-shared-g6` | 32.0 (104.4) | 21.9 (152.5) | **22.5** (148.4) | 17.90 |
| `qwen-gate-grouped-shared-g16` | 56.3 (158.2) | 48.0 (185.7) | **48.0** (185.7) | 22.37 |
| `qwen-gate-grouped-shared-g32` | 82.1 (217.1) | 72.1 (247.3) | **72.1** (247.3) | 29.78 |
| `qwen-gate-grouped-shared-g64` | 142.7 (249.9) | 133.6 (266.8) | **133.6** (266.8) | 32.15 |
| `qwen-down-grouped-copied-g8` | 54.0 (82.5) | 49.6 (89.9) | **36.2** (122.9) | 14.83 |
| `qwen-down-grouped-copied-g16` | 104.5 (85.3) | 93.4 (95.4) | **54.7** (163.0) | 19.63 |
| `qwen-down-grouped-copied-g32` | 206.2 (86.4) | 183.3 (97.3) | **85.9** (207.6) | 25.00 |
| `qwen-down-grouped-copied-g64` | 408.6 (87.2) | 363.0 (98.2) | **148.7** (239.8) | 28.88 |

Qwen prefill grouped shapes (copied x, PASSES `[n, Mg]`), base → Step 2 → Step 3 (µs/call, Coded W GB/s):

| Shape | Rows | Base (J1) | After Step 2 (J3) | After Step 3 (J4) | Speedup | Final TFLOP/s |
|---|---|---|---|---|---|---|
| `qwen-gate-prefill-mg128-g32` | 4,096 | 878.6 (20.3) | 799.2 (22.3) | **275.7** (64.7) | 3.19× | 31.16 |
| `qwen-gate-prefill-mg64-g64` | 4,096 | 1,137.1 (31.4) | 1,045.5 (34.1) | **288.6** (123.5) | 3.94× | 29.76 |
| `qwen-gate-prefill-mg32-g128` | 4,096 | 1,762.5 (40.5) | 1,580.4 (45.1) | **305.1** (233.7) | 5.78× | 28.15 |
| `qwen-gate-prefill-mg128-g16` | 2,048 | 443.3 (20.1) | 404.1 (22.1) | **214.8** (41.5) | 2.06× | 20.00 |
| `qwen-gate-prefill-mg64-g32` | 2,048 | 586.1 (30.4) | 526.8 (33.8) | **184.0** (96.9) | 3.19× | 23.34 |
| `qwen-gate-prefill-mg32-g32` | 1,024 | 441.4 (40.4) | 399.8 (44.6) | **128.8** (138.4) | 3.43× | 16.67 |
| `qwen-down-prefill-mg128-g32` | 4,096 | 338.8 (52.6) | 300.1 (59.4) | **212.8** (83.8) | 1.59× | 40.37 |
| `qwen-down-prefill-mg64-g64` | 4,096 | 494.4 (72.1) | 460.8 (77.4) | **218.1** (163.5) | 2.27× | 39.39 |
| `qwen-down-prefill-mg32-g128` | 4,096 | 813.6 (87.6) | 722.2 (98.7) | **284.9** (250.3) | 2.86× | 30.15 |
| `qwen-down-prefill-mg128-g16` | 2,048 | 173.3 (51.4) | 153.6 (58.0) | **118.7** (75.1) | 1.46× | 36.18 |
| `qwen-down-prefill-mg64-g32` | 2,048 | 248.7 (71.7) | 232.3 (76.7) | **122.5** (145.5) | 2.03× | 35.06 |
| `qwen-down-prefill-mg32-g32` | 1,024 | 205.7 (86.7) | 183.8 (97.0) | **85.9** (207.6) | 2.39× | 25.00 |

- **Per-Mg cost (PREFILL-MOE-PASSES R1-2):** Per 4,096-row pass (gate + up + down), `mxfp4_matmul` now takes 764 µs (`[32, 128]`), 795 µs (`[64, 64]`), and 895 µs (`[128, 32]`) — 0.186 / 0.194 / 0.219 µs/row (was 0.51 / 0.68 / 1.06 µs/row), nearly eliminating the small-Mg penalty.
- **End-to-end Qwen (`ttiom-eval speed` 8k, `--cap-gib 48`, warm):** prefill 1,291.7 → **1,681.7 tok/s** (+30.2 %, −367.7 ms/chunk), decode 22.70 → **23.43 tok/s** (p50 44.05 → **42.68 ms**, −1.37 ms/step; 3.18 ms above PROFILE's 39.5 ms projection). `segment_profile_qwen4`: decode `B_Lv1` 244.4 → **212.1 µs** (`gate` 42.1 → 33.8, `up` 41.9 → 33.4, `down` 52.5 → 35.6 µs); prefill `Mxfp4Matmul` 571.62 → **200.13 ms/chunk** (−371.49 ms/chunk). Teacher quality byte-identical to main (`cmp`).

### bfp8_slot_matmul (`007-QWEN4-35B/OP-BFP8-SLOT-MATMUL`)

2026-12-05, ttiom `ca436908` (the Issue branch's opbench commit), tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo; `bfp8_slot_matmul/*` (36 benches) in 4.1 s, warm kernel cache; load 5.97 → 5.97, io full avg60 4.36 → 4.08. µs per call (median), GB/s of the active slots' pages (BFP8_b: N·K / 1024 pages, MXFP4: N·K / 2048, 1,088 B each), and the ratio of the two page rates. Every check within its bound: rel L2 ≈ 9.5e-4 bf16 out, ≈ 2.5e-4 fp32 out (bfp8; random bf16 x), ≈ 5.0e-4 and 7.1e-5 (mx twins; FP8 x).

| case | bfp8 µs | bfp8 GB/s | mx µs | mx GB/s | GB/s ratio |
|---|---|---|---|---|---|
| `gate-scan-n1` | 50.0 | 22.3 | 49.0 | 11.4 | 1.96 |
| `gate-scan-n8` | 50.9 | 175.2 | 50.4 | 88.5 | 1.98 |
| `gate-scan-n64` | 210.4 | 338.9 | 144.5 | 246.7 | 1.37 |
| `gate-grouped-mg32-g1` | 51.1 | 21.8 | 48.9 | 11.4 | 1.91 |
| `gate-grouped-mg32-g8` | 96.8 | 92.1 | 116.4 | 38.3 | 2.40 |
| `gate-grouped-mg64-g1` | 51.2 | 21.7 | 49.2 | 11.3 | 1.92 |
| `gate-grouped-mg64-g8` | 132.1 | 67.5 | 151.0 | 29.5 | 2.29 |
| `gate-grouped-mg128-g1` | 50.4 | 22.1 | 49.8 | 11.2 | 1.97 |
| `gate-grouped-mg128-g8` | 208.7 | 42.7 | 227.8 | 19.6 | 2.18 |
| `down-scan-n1` | 65.5 | 17.0 | 65.2 | 8.5 | 2.00 |
| `down-scan-n8` | 76.8 | 116.1 | 73.0 | 61.0 | 1.90 |
| `down-scan-n64` | 407.6 | 174.9 | 410.6 | 86.8 | 2.01 |
| `down-grouped-mg32-g1` | 48.5 | 23.0 | 48.4 | 11.5 | 2.00 |
| `down-grouped-mg32-g8` | 56.6 | 157.5 | 56.4 | 79.0 | 1.99 |
| `down-grouped-mg64-g1` | 48.6 | 22.9 | 48.6 | 11.5 | 1.99 |
| `down-grouped-mg64-g8` | 72.2 | 123.5 | 67.8 | 65.7 | 1.88 |
| `down-grouped-mg128-g1` | 48.9 | 22.8 | 48.8 | 11.4 | 2.00 |
| `down-grouped-mg128-g8` | 88.9 | 100.3 | 91.9 | 48.5 | 2.07 |

- Every decode (scan) case reads its pages at ≥ 1.37 × `mxfp4_matmul`'s rate (the 0.8 × floor of the Spec): at n 1 and 8 both ops take about the same time per call, a fixed ≈ 50 µs (gate) or 65–77 µs (down) for twice the bytes (the gate's ≈ 50 µs was the launch: 19–45 µs since § One core range below); only gate at n = 64 takes longer than its twin (210 vs 145 µs; gate has 16 output tile columns, down 64, over 110 cores). No tuning here.

#### One core range for the program (`007-QWEN4-35B/OP-LAUNCH-CORE-RANGES`)

The same change as § mxfp4_matmul's record of this Issue, in `bfp8_slot_matmul`'s factory. 2026-12-07, before: ttiom `d2dfe253e8` (the base), after: this change on that base (opbench reported `a9a391ef8b`, a branch commit before rebase), one `device-run` session each, ≈ 8 min apart, tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, `mxfp4_matmul/* bfp8_slot_matmul/*` (69 benches, warm kernel cache); before load 10.45 → 12.81, io full avg60 0.00 → 0.00; after load 2.09 → 4.30, io full avg60 3.94 → 3.23 (a first after run that ended at load 36.5 gave the same numbers within 0.6 µs but is not the record). µs per call (median); every check within its bound, the same as before.

| case | bfp8 µs | mx µs |
|---|---|---|
| `gate-scan-n1` | 49.8 → 19.0 | 49.0 → 20.6 |
| `gate-scan-n8` | 50.9 → 39.5 | 50.4 → 45.1 |
| `gate-scan-n64` | 210.7 → 208.2 | 144.9 → 143.0 |
| `gate-grouped-mg32-g1` | 50.9 → 17.5 | 48.8 → 18.7 |
| `gate-grouped-mg32-g8` | 96.9 → 94.7 | 116.4 → 113.9 |
| `gate-grouped-mg64-g1` | 51.1 → 24.7 | 49.1 → 24.4 |
| `gate-grouped-mg64-g8` | 132.1 → 129.7 | 150.8 → 148.4 |
| `gate-grouped-mg128-g1` | 50.2 → 35.1 | 49.8 → 34.8 |
| `gate-grouped-mg128-g8` | 208.7 → 206.3 | 227.8 → 225.2 |
| `down-scan-n1` | 65.8 → 63.3 | 65.3 → 62.9 |
| `down-scan-n8` | 76.9 → 74.5 | 73.0 → 70.7 |
| `down-scan-n64` | 407.0 → 404.7 | 411.1 → 408.9 |
| `down-grouped-mg32-g1` | 48.5 → 10.7 | 48.4 → 9.8 |
| `down-grouped-mg32-g8` | 56.6 → 54.2 | 56.4 → 54.1 |
| `down-grouped-mg64-g1` | 48.6 → 13.6 | 48.5 → 12.4 |
| `down-grouped-mg64-g8` | 72.2 → 69.8 | 67.9 → 65.5 |
| `down-grouped-mg128-g1` | 48.9 → 19.5 | 48.7 → 17.3 |
| `down-grouped-mg128-g8` | 88.6 → 86.7 | 92.0 → 89.5 |

- The fixed ≈ 50 µs a call was the launch: the short calls now take 10–35 µs (down grouped Mg 32 × 1: 48.5 → 10.7; gate scan n = 1: 49.8 → 19.0) and gate scan n = 8 39.5 (bfp8) / 45.1 (mx). Calls whose kernels run longer than the launch gain ≈ 2–2.5 µs (the dispatch overlaps the call before it in a trace). Down at scan n 1 and 8 (63.3, 74.5) is kernel-bound, not launch-bound.

### bfp4_hot (`007-QWEN4-35B/QWEN-PERF/FIXES/EXPERTS-BFP4/STUDY`)

2026-12-14 on `ttb1` (Blackhole p150a, 11×10 grid, tt-metal `0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`), base `main` `c39cc4fd` (`OP-MXFP4-MATMUL-SPEED` merged): `build/test/perf/opbench 'bfp4_hot/*' 'mxfp4_matmul/qwen-*' 'bfp8_slot_matmul/*'` (110 benches, quiet: load 3.50 → 4.29, io full avg60 1.13 → 0.68), plus a 4-bench tuned config job (`*-bw16`, `*-tuned`; load 3.07 → 2.91, io 0.28). `bfp4_hot/*` aliases `[1, S, 1024, 144]` UINT32 ROW_MAJOR slots (576 B/tile) zero-copy as `[1, S, N, K]` `BFLOAT4_B` TILE and runs `ttnn::sparse_matmul` (`transpose_b=true`, `LoFi`, `fp32_dest_acc_en=true`, `math_approx_mode=false`, `MatmulMultiCoreReuseMultiCast1DProgramConfig` `mcast_in0=true`, `per_core_N=1`, 16 cores for `gate` `Nt=16`, 64 cores for `down` `Nt=64`), plus reference batched `ttnn::linear`.

| mode / shape | `mxfp4_matmul` µs (GB/s) | `bfp4_hot` `sparse_matmul` µs (GB/s) | trace B/call (`gate` / `down`) | 40-layer estimate vs `mxfp4` |
|---|---:|---:|---:|---|
| decode compact `G=8` (`gate` / `down`, `S=256`, `bw=16`) | **34.9** (127.6) / **36.2** (123.1) | 56.4 (83.6) / 42.2 (111.9) | 7,372 / 10,649 (mx: 8,601) | **6.20 vs 4.24 ms/step** (+1.96 ms, 1.46× slower) |
| decode compact `G=8` (`gate` / `down`, `S=256`, `bw=8`, `l1acc=0`) | 34.9 / 36.2 | 80.5 (58.6) / 44.9 (105.2) | 7,372 / 10,649 | 8.24 vs 4.24 ms/step (+4.00 ms, 1.94× slower) |
| decode `ref-linear` `G=8` (`gate` / `down`, pre-gathered) | — | 220.4 (21.4) / 76.3 (61.9) | 2,867 / 6,144 | 20.68 ms/step |
| scan `S=64, n=8` (`gate` / `down`) | 37.4 (119.1) / 75.1 (59.3) | 126.3 (37.4) / 174.4 (27.1) | 7,372 / 10,649 | 3.38× / 2.32× slower |
| scan `S=64, n=64` (`gate` / `down`) | 133.5 (267.1) / 148.5 (240.1) | 639.7 (59.0) / 329.4 (114.6) | 7,372 / 10,649 | 4.79× / 2.22× slower |
| scan `S=256, n=8 / 64 / 200` (`gate`) | — | 281.8 / 791.2 / 2,034.8 | 7,372 | — |
| scan `S=256, n=8 / 64 / 200` (`down`) | — | 623.6 / 771.2 / 1,139.3 | 10,649 | — |
| prefill `g32 × mg128` (`gate` / `down`, tuned `bw=16, sub_h=4`) | **275.8** (64.6) / **212.3** (84.0) | 627.0 (30.1) / 463.9 (40.7) | 7,372 / 10,649 | **274.9 vs 122.2 ms/chunk** (+152.7 ms, 2.25× slower) |
| prefill `g32 × mg128` (`gate` / `down`, `bw=8`) | 275.8 / 212.3 | 1,288.5 (14.6) / 671.7 (28.1) | 7,372 / 10,649 | 519.8 vs 122.2 ms/chunk (4.25× slower) |
| prefill `g64 × mg64` (`gate` / `down`, `bw=8`) | 288.3 / 217.9 | 1,288.7 / 673.7 | 7,372 / 10,649 | 4.09× slower |
| prefill `g128 × mg32` (`gate` / `down`, `bw=8`) | 305.4 / 283.6 | 1,248.6 / 665.2 | 7,372 / 10,649 | 3.54× slower |
| prefill `g16 × mg128` / `g32 × mg64` / `g32 × mg32` (`gate` / `down`) | 214.8/118.6, 184.0/122.4, 129.4/86.0 | 655.1/332.0, 654.7/336.5, 311.0/169.9 | 7,372 / 10,649 | 3.00× / 3.36× / 2.30× slower |

- **Why `sparse_matmul` loses:** 1D `mcast_in0` only parallelizes across `Nt`, capping `gate/up` (`Nt = 16`) at 16 of 110 cores and `down` (`Nt = 64`) at 64 of 110 cores, whereas `mxfp4_matmul` parallelizes across both `Nt` and groups on all 110 cores. `ttnn.experimental.deepseek_prefill` (`moe_fused_swiglu`, `unified_routed_expert_moe`) do not package `device/*_types.hpp` in the installed `.deb` and pack activations/outputs to `BFLOAT8_B`/`BFLOAT16` rather than `FLOAT32`.
- **Contract probes (`bfp4_hot/probe-sparse-l1acc{0,1}`, at `in0_block_w=8`, `out_subblock_h=1`, `out_block_h=1`):** all 6 invariants pass (0 differing bits) on both `gate` and `down` for `packer_l1_acc = false` and `true` (cross-mode `scan`/`idx_copied`/`idx_shared`/`mg32`/`mg64`/`mg128`, run-to-run, eager == replay with updated indices, row independence, inactive `+0` from `-1.25f` sentinel, zero DRAM allocation inside trace capture). `packer_l1_acc = true` changes latency by ≤ 0.7 µs decode / ≤ 3 µs prefill pass.
- **HF-emulation quantizer comparison (`beha`, RTX 5090, ceiling precision, 64-pos block bootstrap 4,000 resamples):** `bfp4` M2 (damp 1.0, fixed per-16-block shared exponents) beats `bfp4` RTN (`rtn.FORMATS["bfp4"]`) on both Teacher set (`KL 0.0903 vs 0.1125`, `ΔKL = −0.0223 [−0.0359, −0.0105]`) and long sample last 2,048 (`KL 0.0163 vs 0.0195`, `ΔKL = −0.0032 [−0.0046, −0.0018]`). Against `mxfp4` M2 (`0.0916` / `0.0166`), `bfp4` M2 is statistically tied (`ΔKL = −0.0014 [−0.0122, +0.0115]` Teacher, `−0.0003 [−0.0016, +0.0010]` long; `Δconf. top-1 = +0.00 pp` on both).
- **Stop-rule verdict:** **STOP** — fails both speed bars (+1.96 ms/step decode vs ≥ 1 ms savings; +152.7 ms/chunk prefill vs ≥ 50 ms savings) and offers no accuracy gain over `mxfp4` M2 at +5.9% DRAM per expert; recommendation to cancel `FORM`, `HOT`, and `MEASURE` raised to the Orchestrator.

### block_norm groups (`007-QWEN4-35B/OP-BLOCK-NORM-GROUPS`)

2026-12-05, ttiom `464cff0` plus this Issue's change (branch commit `d2c71f8`, squashed at its merge), tt-metal 0.81.0~dev20261013+1143.670c211f1e, `block_norm/g*` and `block_norm/op-r32`, one device job with the base `464cff0` built in a scratch worktree, load 2.6 → 2.6, io full avg60 3.8 → 3.6. µs per call (median), zero-centred weight, R = 32 unless named. The sweep chose `kBlockNormChunksByWidth`'s new entries G / 32 = 64 → C = 16 and 8 → C = 4 (without them: the fallback's 8 and 1).

| (W, G) | C per group (sweep, bf16) | default C | bf16 out | fp32 out | bound |
|---|---|---|---|---|---|
| (8192, 2048) | 1 / 2 / 4 / 8 / 16 / 32 / 64: 97.7 / 54.0 / 33.0 / 25.1 / **23.7** / 27.6 / 40.9 | 16 (64 cores) | **23.7** | 24.7 | ≤ 25 |
| (4096, 256) | 1 / 2 / 4 / 8: 19.8 / 15.4 / **12.4** / 14.3 | 4 (64 cores) | **12.4** | 12.4 | ≤ 20 |
| (512, 128) | 1 / 2 / 4: 12.7 / 9.9 / **8.9** | 4 (16 cores) | **8.8** | 8.6 | ≤ 15 |
| (8192, 2048), R = 2,048 | | 16 (256 pairs in launches of 110, 110, 36) | 524.2 | | |

- The cost model holds per group: (8192, 2048) at C = 16 is 4 pairs × 16 units of 4 tiles on 64 cores. An fp32 out costs about as much as bf16 (no typecast, twice the out bytes).

### qsa_index_list (`007-QWEN4-35B/OP-QSA-INDEX-LIST`)

2026-12-05, ttiom `c41e272`, `qsa_index_list/*` (8 benches, warm kernel cache), load 2.5 → 2.5, io full avg60 2.5 → 2.5. µs per call (median); `differing` counts the list entries whose bits differ from the host reference.

| bench | µs | differing |
|---|---|---|
| **`r32-full`** (C = 3, 96 cores) / `r32-half` | **10.1** / 8.0 | 0 / 0 |
| `r32-full-c1` / `-c2` / `-c3` / `-c4` | 15.5 / 11.3 / 10.0 / 14.7 | 0 |
| `r2048-full` / `r2048-half` (C = 1, 2,048 rows on 110 cores) | 238.7 / 172.5 | 0 / 0 |

- Bound by the entries a core forms on its RISC-V: ≈ 4 µs fixed + ≈ 5.6 ns per entry (C = 1: 2,052 entries and the scan of 512 picks in 11.5 µs; C = 3: 684 entries and a scan of up to 512 in ≈ 6 µs). R = 2,048 forms 19 rows of 2,052 entries per core: ≈ 6 ns an entry, half rows ≈ 4.4. C = 4 has 128 units on 110 cores, so some cores run two. The default's cap (`kQsaIndexListMaxChunks`) is 3, the best C measured; no C = 4 with one unit per core (R ≤ 27) was measured.

### qsa_attention (`007-QWEN4-35B/OP-QSA-ATTENTION`)

2026-12-05, ttiom `bda90957d7`, tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo; `qsa_attention/*` (19 benches) in 38 s, load 3.1 → 2.2, io full avg60 0.17 → 0.13. µs per call (median), GB/s of the K/V rows named, worst sampled row's rel L2 (every check within its bound). Split: P = 128 entries a piece (`kQsaPieceEntries`), a row's ⌈n / P⌉ pieces per KV head on consecutive cores of C = 110, the (row, KV head)'s merge on core (2r + g) mod C folding the pieces in order (`partition.hpp`).

| case | BFP8_b K/V | GB/s | rel L2 | bf16 K/V | GB/s | rel L2 |
|---|---|---|---|---|---|---|
| **`decode-1`** (bound ≤ 60 µs, stop 100) | **448.7** | 5.0 | 2.4e-3 | 410.2 | 10.2 | 2.4e-3 |
| `decode-1-bfp8-fp32q` | 484.1 | 4.6 | 3.5e-4 | | | |
| `decode-32` | 3,800 | 18.8 | 2.5e-3 | 2,998 | 44.8 | 2.5e-3 |
| `pad-32` | 88.0 | | 0 | 88.1 | | 0 |
| **`prefill-2048`** (bound ≤ 15 ms, stop 25) | **183,557** | 24.9 | 2.5e-3 | 148,731 | 57.8 | 2.4e-3 |

| P | 64 | 128 | 256 | 512 | 2,080 |
|---|---|---|---|---|---|
| `decode-1-bfp8-p<P>` µs | 597.4 | 448.3 | 453.7 | 632.5 | 1,836.9 |
| `prefill-2048-bfp8-p<P>` ms | 341.0 | 184.2 | 170.1 | 174.8 | |

`decode-1-bfp8-n128`: 241.0 µs.

- **Both bounds are missed past their stop lines** (decode-1 4.5 × the 100 µs stop line, prefill-2048 7.3 × 25 ms): captured as `007-QWEN4-35B/OP-QSA-ATTENTION-SPEED`, with these numbers; no bound was changed.
- **P stays 128:** 128 is the fastest on decode-1, 256 on prefill-2048 (−7.7 %), so no one value is faster on both.
- **What bounds decode-1 (448.7 µs).** From the variants and one device-profiler run of `decode-1-bfp8`, `pad-32-bfp8`, `decode-1-bf16` and `decode-1-bfp8-n128` (`--reps 1`, tt-metal's per-RISC kernel zones, eager calls; device times): **merge ≈ 200 µs**, piece ≈ 160 µs, fixed ≈ 80 µs, dispatch ≈ 4 µs. Every core's kernel runs ≈ 79 µs even in `pad-32` (no unit: its ≈ 10 slots' list reads and setup), so the host's 88 µs for `pad-32` is that fixed cost plus launch. The 32 piece cores end at 217–244 µs, so one 128-entry piece (q, K and V gather and the flash compute) takes ≈ 140–165 µs after the fixed part; the two merge cores end at 442–445 µs, ≈ 200 µs after the last piece, folding 17 partials one after another (≈ 12 µs a partial); with one piece (`n128`) the merge cores end at 237 µs. Gather against compute inside a piece is not separable with the default zones (every RISC runs to the same end), but bf16 K/V's pieces end ≈ 40 µs earlier (182–199 µs) for twice the bytes: the gather is bound by its read count (BFP8_b: two mantissa reads and one exponent read per tile and run of 4, plus RISC exponent copies; bf16 two reads), not by DRAM bandwidth (5 GB/s). `p2080` (all 2,051 entries on one core per head): (1,837 − 88) / 2,051 ≈ 0.85 µs an entry serially.
- **What bounds prefill-2048 (183.6 ms): the gather under all 110 cores.** 68,608 units (2,048 rows × 2 heads × 16 or 17 pieces) on 110 cores, ≈ 624 a core: ≈ 280 µs a unit after the merges, ≈ 1.8 × decode-1's lone piece, while the merges (37 a core, ≈ 200 µs each) are ≈ 7.5 ms. Compute is core-local, so the slowdown per unit with every core busy is the gather's shared NoC and DRAM request rate (24.9 GB/s in 64-B reads); bf16 K/V, with fewer reads per entry and twice the bytes, is 19 % faster.

### qsa_attention decode speed (`007-QWEN4-35B/OP-QSA-ATTENTION-SPEED/DECODE`)

2026-12-06, ttiom (the branch squashed into `df5ab8b`), tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo; `qsa_attention/*` (29 benches) in 41 s, load 5.8 → 6.0, io full avg60 0.00. µs per call (median, traced, 20 reps), worst sampled row's rel L2 (every check `ok`). Split (`partition.hpp`): P = 128 (`kQsaPieceEntries`), combine tree of fan-in F = 3 (`kQsaCombineFanIn`) whose shape is a function of n alone; units (row, KV head, level-u node) dealt by slot s = r·2U + 2i + g to core s mod 110 (u = 0 at decode: decode-1's 17 pieces per head on 34 consecutive cores; u = the root's level at prefill-2048: no cross-core combine); a combine node runs on its first unit's core and pulls the other children's published records. Pieces compute the max of all their scores first (no running rescale). One core folding consecutive pieces is the same fold sequence as the cross-core tree (host partition case, long bits case R = 32 vs 2,048).

| case | BFP8_b K/V | rel L2 | bf16 K/V | rel L2 | before (`OP-QSA-ATTENTION`) |
|---|---|---|---|---|---|
| **`decode-1`** (bound ≤ 60 µs, stop 100) | **94.3** | 2.4e-3 | 86.9 | 2.4e-3 | 448.7 / 410.2 |
| `decode-1-bfp8-fp32q` | 91.3 | 3.4e-4 | | | 484.1 |
| `decode-32` | 1,267 | 2.5e-3 | 1,044 | 2.5e-3 | 3,800 / 2,998 |
| `pad-32` | 50.0 | 0 | 50.0 | 0 | 88.0 / 88.1 |
| **`prefill-2048`** (≤ 183.6 ms here) | **70,842** | 2.4e-3 | 57,699 | 2.4e-3 | 183,557 / 148,731 |

| P | 32 | 64 | 96 | 128 | 160 | 192 | 256 |
|---|---|---|---|---|---|---|---|
| `decode-1-bfp8-p<P>` µs | 145.0 | 120.7 | 113.5 | **94.3** | 97.7 | 127.1 | 124.0 |
| `prefill-2048-bfp8-p<P>` ms | | 71.8 | | 70.9 | | | 70.9 |

| F | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| `decode-1-bfp8-f<F>` µs | 99.2 | **94.0** | 101.2 | 107.5 | 134.1 |

`decode-1-bfp8-n128` (one piece): 61.6 µs.

- **decode-1 passes in the 60–100 µs band (94.3 µs); its bounding term is the combine after the gather-bound pieces.** Profiled split (`TT_METAL_DEVICE_PROFILER`, `--reps 1`, eager, on the batched-poll build of the next item, device span 90.2 µs; zones inflate it): list window 1.0–3.7 µs; q gather 3.9–15.7 µs (BRISC, 8 µs mean); pieces 3.7 → 56 µs (K gather on NCRISC 9.1 µs mean per chunk, V gather on BRISC 9.5 µs, S phase 27–36 µs, p · V and partial 10–16 µs), i.e. **≈ 52 µs of gather-bound piece**; the combine 48 → 82 µs: 17 partials per head in 3 levels (F = 3), a node ≈ 9.5 µs on the TRISCs, of which the folds (≈ 3.35 µs each on TRISC0, 1 or 2 a node) are most, the poll 1.3 µs mean (most of it waiting for a child still computing; 7.6 µs max) and the 16 KiB pull 0.50 µs; **≈ 26 µs**; out write 76–86 µs, **≈ 10 µs** (2 tiles per head through stage copies). n128 (one piece, no combine) is 61.6 µs: the floor of one gather-bound piece plus the fixed cost.
- **The combine's hand-off levers (measured on decode-1 and pad-32, the same quiet session, two alternating rounds of three builds):** the kernels before them (`ff32e3fc`) 95.0 / 94.6 µs (pad-32 50.1 / 50.1); the unit-start probes of a row in one batched read instead of a serial 4-B list read and barrier per probe (root, finish and each child of every node) 94.1 / 94.0 µs, kept; that plus polling all of a node's pending children in one batch of reads (one barrier a round, not one per child) 94.6 / 94.6 µs, slower, dropped; pad-32 unchanged (49.9–50.1) in all. **A push hand-off was not built:** the profile bounds its gain at the poll's detection after the child's publication (one L1 round trip, < 1 µs) plus the 0.5 µs pull per level, ≈ 4 µs over 3 levels at most, while the fold (≈ 3.35 µs per child) and the children's own pieces dominate the combine; and push needs per-child landing flags in the parent's L1 that are fresh at every launch, which tt-metal resets only for its 16 semaphores (other ops' bytes stay in CB space between launches), so it needs a ready hand-shake per parent that costs the round trip it saves.
- **pad-32 (50.0 µs) is launch-bound:** the device span of a traced call's kernels is 12.0 µs: firmware to kernel start 0.6–0.9 µs, the list window 0.9–3.5 µs (2.0 µs mean, NCRISC), then until 11.5 µs role 1's setup and the +0 out rows of the 64 (row, KV head)s (BRISC kernels 8.9 µs mean, no unit, no node); the rest of the 50 µs is the dispatch of a 110-core program with its runtime arguments and CB configuration (the earlier record's ≈ 79 µs fixed cost per core is now ≈ 11 µs); since § Merged core ranges for the program (`007-QWEN4-35B/QSA-ATTENTION-CORE-RANGES`) pad-32 is 13.0 µs.
- **decode-32 and prefill-2048** are bound by the gather under all 110 cores (the shared DRAM read count); prefill-2048 is 2.6 × faster than before from the one-read gather and no cross-core combine.
- **P stays 128, F becomes 3:** both the fastest on decode-1; prefill-2048 is within 1.3 % across P.
- Changes that did not help (kept out): state-based q/out NoC calls (same speed as the generic ones), separate 64 + 320 B reads of BFP8_b faces 2–3 (+3 µs against one whole-tile read), a fold without copy reinit (within noise).

### qsa_attention prefill speed (`007-QWEN4-35B/OP-QSA-ATTENTION-SPEED/PREFILL`)

2026-12-06, ttiom `5dac0f37` (Round 2: the scan in parts, the L1-tensor budget, role 1's single gate; its kernels are those benched), tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo; `qsa_attention/*` (27 benches) in 44 s, load 8.3 → 81 (other jobs from mid-run), io full avg60 0.21 → 0.10; the three `prefill-2048-bfp8` staging cases again at load 7.2 → 6.7 (stage1's median was 67.2 ms, best 48.6, in the loaded run). µs per call (median, traced; 20 reps, prefill 1), worst sampled row's rel L2 (every check `ok`). Split unchanged from the DECODE record (P = 128, F = 3, slot s = r·2U + 2i + g on core s mod 110, u = the root's level at prefill). New: (1) a piece's SFPU work (scale, max subtract, exp, bf16 cast) on q rows 0..7 only (`VectorMode::R`, 4 iterations), the record ops on full columns; (2) **K/V staging** at u > 0 (`QsaStage`, `partition.hpp`): every call first finds the window of K/V rows its lists name on the device (a sampled scan of every 4th entry plus the tail, split over both RISCs of every core, reduced on core 0), loads it into the 110 cores' L1 as native pages (BFP8_b: 1,088 B pages plus a 64-B exponent block per 4 rows; up to 768 KiB a core of the L1 below the lowest L1 buffer at the call (since Round 3; Round 2 subtracted q, list and out's L1 from the shapes); prefill-2048 at S = 131,072 with no other L1 buffer: 21 slots (the 768-KiB cap), 73,920 rows a plane, the whole 8,192-row window [0, 8,192)), and the gather reads a staged entry L1 to L1 with fixed-state NoC reads, any other (a window over the capacity: its first rows; an entry the samples missed) from DRAM, bitwise the same bytes; (3) role 1 decoupled from the reader: V jobs (cb_vjob) run a chunk at a time whenever the front task's input is not there yet, a local node's inputs reach compute through role 1 (kInput), and cb_task / cb_ctrl are 32 pages deep, so the reader's K gather runs ahead.

| case | BFP8_b K/V | rel L2 | bf16 K/V | rel L2 | DECODE record | before the Epic |
|---|---|---|---|---|---|---|
| **`prefill-2048`** (bound ≤ 15 ms) | **13,752** | 2.4e-3 | 10,739 | 2.4e-3 | 70,842 / 57,699 | 183,557 / 148,731 |
| `decode-1` (≤ DECODE's 94.3) | 88.5 | 2.4e-3 | 80.0 | 2.4e-3 | 94.3 / 86.9 | 448.7 / 410.2 |
| `decode-1-bfp8-fp32q` | 88.1 | 3.4e-4 | | | 91.3 | 484.1 |
| `decode-32` | 1,254 | 2.5e-3 | 1,050 | 2.5e-3 | 1,267 / 1,044 | 3,800 / 2,998 |
| `pad-32` | 50.1 | 0 | 50.2 | 0 | 50.0 / 50.0 | 88.0 / 88.1 |

| P | 32 | 64 | 96 | 128 | 160 | 192 | 256 |
|---|---|---|---|---|---|---|---|
| `decode-1-bfp8-p<P>` µs | 132.8 | 116.8 | 111.4 | **88.4** | 92.6 | 123.4 | 116.6 |
| `prefill-2048-bfp8-p<P>` ms | | 16.36 | | 13.75 | | | 13.61 |

| F | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| `decode-1-bfp8-f<F>` µs | 91.4 | **88.3** | 94.9 | 101.1 | 127.3 |

`decode-1-bfp8-n128` (one piece): 57.4 µs. Staging: `prefill-2048-bfp8-stage0` (every entry from DRAM) **68.53 ms**; `-stage1` (one slot: the last 3,520 of the window's 8,192 rows staged, the first 4,672 from the DRAM fallback) **48.42 ms**; full stage 13.76 ms.

- **prefill-2048-bfp8 passes (13.8 ms ≤ 15 ms).** The steps: 70.8 ms (DECODE) → compute on rows 0..7 (alone not visible: gather-bound) → staging 24 ms with role 1 still waiting on the reader → V jobs by readiness 19.7 ms → cb_task / cb_ctrl 32 deep 14.4 ms → the window scan on both RISCs of every core (prefix 240 → 119 µs) 14.1 ms → Round 2's kernels (the changes above) 13.8 ms (the profiled split below is Round 1's).
- **The split** (profiler, `--reps 1`, 14.2 ms under it; per core, 110 cores, 16 units, 208 pieces): P / deal as in the DECODE record; **staging prefix 119 µs** (scan, window to every core, load, barrier; both RISCs); **gather** K on NCRISC 968 chunks × 5.0 µs = 4.9 ms, V on BRISC 968 × 5.0 µs = 4.8 ms, q 16 × 15.7 µs; **compute** pieces 208 × 15.4 µs = 3.2 ms (much of it waiting for K / V), nodes 192 × 8.8 µs and folds 184 × 9.0 µs on TRISC1 = 3.4 ms; out write 16 × 4.5 µs; **fallback** 0 at prefill-2048 (its window fits), 48.4 ms when it serves 57 % of the window (stage1), 68.5 ms when it serves all (stage0).
- **The bound per case.** prefill-2048: the per-core piece pipeline: each of the three RISC groups is busy 5–7 ms, but a piece's K gather → S → V gather → p · V hand-off serializes them, about 2 × the busiest; the gather itself is bound by the NoC read count (17 reads a staged item: 16 face rows and the exponent block), not by bytes. bf16 prefill (10.8 ms) has no exponent work. decode-1 and decode-32: the DRAM gather and the combine as in the DECODE record (staging is off at u = 0); decode-1 gained 6 µs from the rows-0..7 compute. pad-32: launch-bound as before.
- Not done (compute is not the bound): S's second pack, hoisting the fold's L-op inits, the chain accumulators in compute CBs. Not tried: multicasting the window and the go signal (the prefix is 0.8 % of the call), the lists in L1.
- The watcher (`scripts/fullcheck watcher`): the qsa_attention device suite and the staged long cases pass with no `Watcher detected`; the staged gather's `#pragma GCC unroll 8` is off under `WATCHER_ENABLED` (with it the program is 1,168 B over the 70,656-B kernel config buffer; without the unroll prefill is 15.2 ms). `op_gdn_step_device` (80 B over, not this Issue's kernels) and `host_engine_cache_ssd` (the disk's free bytes) fail in the same run, independent of this change.

#### Merged core ranges for the program (`007-QWEN4-35B/QSA-ATTENTION-CORE-RANGES`)

The program's CBs, semaphores and kernels had a `CoreRangeSet` of one-core ranges (one a core of its `min(grid, slots)` cores); now `num_cores_to_corerangeset(cores, grid, column-major)`: the full columns plus one partial column, one `CoreRange` on the whole grid, as in § mxfp4_matmul's record of `007-QWEN4-35B/OP-LAUNCH-CORE-RANGES`; runtime args, core numbering and the `xy` table unchanged. 2026-12-07, before: ttiom `a1b327a122` (the base), after: this change on that base (opbench reported `474210ae23`, a branch commit before rebase), one `device-run` session each, ≈ 6 min apart, tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, `qsa_attention/*` (27 benches, warm kernel cache) in 35.9 / 37.0 s; before load 4.74 → 3.30, io full avg60 3.51 → 1.99; after load 11.08 → 6.73, io full avg60 0.48 → 0.26. µs per call (median, traced); every check `ok`, the same rel L2 as before.

| case | BFP8_b K/V | bf16 K/V |
|---|---|---|
| **`pad-32`** | **50.1 → 13.0** | **50.2 → 12.9** |
| **`decode-1`** | **88.6 → 86.1** | **80.1 → 77.6** |
| `decode-1-bfp8-fp32q` | 88.6 → 85.7 | |
| `decode-1-bfp8-n128` | 56.8 → 54.5 | |
| `decode-32` | 1,256.5 → 1,254.8 | 1,049.9 → 1,047.4 |
| `prefill-2048` | 13,754 → 13,688 | 10,742 → 10,694 |
| `prefill-2048-bfp8-stage0` / `-stage1` | 68,504 → 68,463 / 48,453 → 48,394 | |

| P | 32 | 64 | 96 | 128 | 160 | 192 | 256 |
|---|---|---|---|---|---|---|---|
| `decode-1-bfp8-p<P>` µs | 133.0 → 130.8 | 117.3 → 114.6 | 111.7 → 109.0 | 88.3 → 86.4 | 92.9 → 90.3 | 123.2 → 121.0 | 116.3 → 113.2 |
| `prefill-2048-bfp8-p<P>` ms | | 16.32 → 16.29 | | 13.73 → 13.70 | | | 13.55 → 13.51 |

| F | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| `decode-1-bfp8-f<F>` µs | 91.3 → 88.8 | 89.9 → 86.3 | 95.2 → 92.5 | 101.8 → 99.1 | 127.5 → 124.9 |

- **pad-32 is now kernel-bound (13.0 µs):** the 110-core dispatch was ≈ 37 µs of its 50 µs; what is left is about the traced kernels' device span of the DECODE record (12.0 µs: list window, role 1's setup and the +0 out rows).
- **decode-1 gains only ≈ 2.5 µs (88.6 → 86.1 bfp8):** its kernels run longer than the launch, so in a trace the dispatch already overlapped the call before it; its bound stays the gather-bound pieces and the combine of the DECODE record. Every other case is faster: 1.7–3.6 µs a call at decode, 0.06–0.5 % at prefill; none slower.

### gdn_step (`007-QWEN4-35B/OP-GDN-STEP/BENCH`)

2026-12-05, ttiom `9a2f3db1e3` (the kernels of `007-QWEN4-35B/OP-GDN-STEP-SPEED`), tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, `gdn_step/*` (5 benches, warm kernel cache) in 2.7 s, load 1.24 → 1.22, io full avg60 0.03 → 0.03. µs per call (median of 100 timed calls, `reps` 20); check: rel L2 of the bf16 `out` against `gdn_reference` (bound 4e-3).

| bench | median | best | check | bound (`007-QWEN4-35B/OP-GDN-STEP` § Speed) |
|---|---|---|---|---|
| `d1` (1 row of set 0) | **36.7** | 36.6 | 1.67e-3 | ≤ 40: met |
| `w16` (16 rows) | 281.7 | 281.6 | 1.66e-3 | |
| `p32` (32 rows) | 552.5 | 552.3 | 1.66e-3 | |
| `s32` (32 sets × 1 row) | **464.2** | 463.8 | 1.67e-3 | ≤ 600: met |
| `mix` (10 parts) | 342.9 | 342.8 | 1.67e-3 | |

- `s32` moves its state (134,217,728 bytes read + written) at 289.1 GB/s, 289,100 bytes per µs: ≈ 72 % of DRAM's ≈ 400 GB/s (≈ 330 µs), so the state traffic is now most of its time.
- Before the SPEED kernels (`DEVICE`'s, same run, load 3.5): `d1` 262.3, `w16` 1,331.4, `p32` 2,532.1, `s32` 1,308.5 (102.6 GB/s), `mix` 1,722.1 µs.

#### State Slots (`014-QW4-MTP/OP-GDN-STEP-SLOTS`)

2026-12-15 on `beha`, tt-metal `0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo` RelWithDebInfo, `opbench-main` (`d1b58819`) and `opbench` (`OP-GDN-STEP-SLOTS`) run back-to-back in one `device-run --device --ram` session (warm kernel cache), load 2.28 → 2.26, io full avg60 0.15 → 0.14. µs per call (median, `reps` 20); check: rel L2 of bf16 `out` against `gdn_reference` (bound 4e-3).

| bench | `main` | `OP-GDN-STEP-SLOTS` (best) | delta | check | bound / `VERIFY-COST` estimate |
|---|---|---|---|---|---|
| `d1` | 37.0 | **37.2** (36.6) | +0.5 % | 1.67e-3 | ≤ 2 %: met |
| `w16` | 282.5 | **281.7** (281.5) | −0.3 % | 1.66e-3 | ≤ 2 %: met |
| `p32` | 553.3 | **552.4** (552.2) | −0.2 % | 1.66e-3 | ≤ 2 %: met |
| `s32` | 464.9 | **463.8** (463.0; 289.4 GB/s) | −0.2 % | 1.67e-3 | ≤ 2 %: met |
| `mix` | 344.8 | **342.4** (342.1) | −0.7 % | 1.67e-3 | ≤ 2 %: met |
| `w4` (1 part × 4 rows, commit 4) | — | 92.9 (92.7) | — | 1.68e-3 | `VERIFY-COST` 92.7 µs |
| `v4` (1 part × 4 rows, in-place slots) | — | **99.6** (99.5) | **+6.7 µs** | 1.68e-3 | ≤ `w4` + 31.5 µs (124.4): met; `VERIFY-COST` +4.5 µs |
| `m4x8` (8 parts × 4 rows, commit 4) | — | 227.9 (227.4) | — | 1.67e-3 | `VERIFY-COST` 229.7 µs |
| `v4x8` (8 parts × 4 rows, in-place slots) | — | **400.3** (396.7) | **+172.4 µs** | 1.67e-3 | ≤ `m4x8` + 252 µs (479.9): met; `VERIFY-COST` +169.7 µs |

- `l1_bytes` at H_v 32 on 110 cores grows by +128 B (for the 160-word part table, `off_gb = 640`), to 602,944 B (~588.8 KiB; `slots_l1` unchanged).
- Under `TT_METAL_WATCHER=1`, `test_ops_gdn_step` (`device: one row*`) compiles and passes with 0 B over the 70,656-B kernel config buffer (vs main's 80 B over; `write_history` is `noinline` and shared by direct and post-barrier paths).

#### Folded gates, gated RMS norm and L1 handoff (`015-QW4-PERF/OP-GDN-STEP-FOLD`)

2026-12-17 on `ttb1` (Blackhole p150a; tt-metal `0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`), `opbench 'gdn_step/*'` (warm kernel cache, load 6.80 → 6.14, io full avg60 3.00 → 2.86). µs per call (median, `reps` 20). Existing no-fold cases (`d1` 36.6, `w4` 93.1, `v4` 99.5, `w16` 283.6, `p32` 556.0, `s32` 465.1, `mix` 343.8, `m4x8` 228.3, `v4x8` 398.4) are unchanged (within +0.7% of `main`).

`chain-*` runs today's 4 gate ops (`add`, `softplus`, `mul`, `sigmoid` ACCURATE) + `gdn_step` (fp32 out) + `sigmoid_gated_rms_norm` (bf16 out) + `ds::Linear::run` (`out_proj` 4096×2048 BF16, 1 reader/bank, HiFi4; `run_sharded` alone measures 66.4 µs). `fold-*` runs one folded `gdn_step` (gates + Q/K dedup + recurrence + FP32 SFPU gated RMS norm into L1 `WIDTH_SHARDED` `out`) + `ds::Linear::run_sharded`.

| bench | `chain` | `fold-owner` | `fold-single` | `fold-split` (**default**) | `fold` vs `chain` | trace B/call (`chain` → `fold`) |
|---|---|---|---|---|---|---|
| `d1` (1 row) | 129.4 | 126.0 | 114.9 | **109.0** | **−20.4 µs** (−15.8%) | 66,764 → 25,395 |
| `v4` (4 rows, slots) | 197.3 | 233.0 | 169.6 | **167.8** | **−29.5 µs** (−15.0%) | 66,764 → 25,395 |
| `p32` (32 rows) | 650.6 | 1,093.2 | 610.0 | **577.0** | **−73.6 µs** (−11.3%) | 66,764 → 25,395 |
| `s32` (32 × 1 row) | 555.8 | 545.7 | 548.3 | **545.2** | **−10.6 µs** (−1.9%) | 66,764 → 25,395 |

- **Default layout:** `SplitCol` (`gdnq5`-style, `S = 2` when `S > 1`, 16-B peer partial `sum(o²)` exchange overlapped with DRAM state writes). It is fastest on all four cases (`d1`, `v4`, `p32`, `s32`), beats `chain-*` on every case, eliminates 5 programs/layer (150 programs/step across 30 GDN layers), and cuts trace size by 62%.
- **Hardware ceiling note on `d1`:** `gdn_step/d1` (no-fold FP32 state, 4.19 MB read+write) is 36.6 µs and `ds::Linear::run_sharded` (`out_proj`, out of scope per `exclusions.md`) is 66.4 µs (`36.6 + 66.4 = 103.0 µs`). The entire removed overhead of the 4 gate ops + `sigmoid_gated_rms_norm` + reshard in traced `chain-d1` (129.4 µs) is 26.4 µs; `fold-d1` (`SplitCol`, 109.0 µs; folded `gdn_step` alone ≈ 42.6 µs, only +6.0 µs over no-fold) recovers 20.4 µs/layer (77% of the theoretical ceiling, 0.61 ms/step across 30 layers). Reaching ≥ 40 µs/layer below `chain-d1` (≤ 89.4 µs) is below the `gdn_step/d1 + out_proj` floor (103.0 µs) and would require either BF16 state (`FORMAT-SEARCH`) or a faster `out_proj` kernel (`WEIGHTS`), both excluded from this Issue.
- **Change class:** `GdnGates` is **Exact** (bitwise equal to ttnn gate ops → `gdn_step`). `GdnNorm` is **Reordered** (higher-precision FP32 SFPU fusion + split-column FP32 reduction, rel L2 `1.65e-3` vs fp64 `gdn_reference`, at the BF16 quantization floor and well under `4e-3`).
- **Watcher:** `TT_METAL_WATCHER=1` on `test_ops_gdn_step --test-suite=device` passes all 14 cases with 0 `Watcher detected` and fits inside the 70,656-B kernel config buffer (`WATCHER_ENABLED` disables `#pragma GCC unroll` and marks dataflow helpers `noinline`).

### GR down with Q8Code (`015-QW4-PERF/GR/OP-GR-DOWN-Q8`)

2026-12-22 on `ttb1` (Blackhole p150a, tt-metal `e2c005851b`), `opbench 'gr_down/*'`, HiFi4, 32 FP32 rows with one live, 64-core L1 input and L1 outputs. Each trace captures 60 calls rotating through a pool of 80 distinct code and scale pairs. Load was 2.56 and I/O full avg60 was 39.32 throughout the warm run. The first run under similar I/O pressure measured 105.7 and 94.5 µs respectively.

| Bench | Median µs (best) | Code bytes | Scale bytes | Padding bytes included | Physical GB/s |
|---|---:|---:|---:|---:|---:|
| `gr_down/q8-hifi4` | 105.6 (105.6) | 2,506,752 | 147,456 | 258,048 | 25.1 |
| `gr_down/final-256-q8-hifi4` | 94.4 (94.2) | 2,228,224 | 131,072 | 0 | 25.0 |

Each K shard stores 32 tiles per N tile. The 28 unused injection columns account for 243,712 code bytes and 14,336 scale bytes within the nine N tiles. Final down uses eight N tiles. The corresponding BF16 medians were 15.6 and 13.7 µs.

### GR up projection and stream mix with Q8 codes

On 2026-12-22, `ttb1` (Blackhole p150a), `5e516296`, run
`scripts/device-run --device --ram --timeout 450 -- build/test/perf/opbench 'gr_up_mix/*'`.
R = 32 with one live row, sharded L1 inputs and Direct16c L1 output. Each trace rotates
60 calls over separate weights. Times below are medians of five measured replays
after one warm-up. The 256 × 8192 Q8 pair reads 2,228,224 code bytes plus 131,072 scale
bytes per call, with zero bank padding. Both count towards bandwidth and the rotation limit.

| HiFi4 Q8 output | Median µs | Best µs | GB/s |
|---|---:|---:|---:|
| BF16 | 93.2 | 93.1 | 25.3 |
| FP32 | 93.0 | 92.8 | 25.4 |

This run was under load (1-minute load 62.37 → 58.34, I/O full avg60 7.78 → 8.64).
An earlier run at load 1.06 with the device lock alone measured 93.2 and 92.8 µs
respectively, versus 15.5 µs for BF16 weights in both output modes. Q8 executes
a separate HiFi4 dot, FP32 multiply and accumulation per 32-K block before sigmoid.

### Fused Engram gated residual add (`015-QW4-PERF/OP-ENGRAM-ADD`)

2026-12-23 on quiet `ttb1` (Blackhole p150a, 11×10 grid, 8×1 DRAM, warm kernel cache, `1-min load 0.87 → 1.12`, `io full avg60 0.21 → 0.19`), tt-metal `0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`, `scripts/device-run --device --timeout 450 -- build/test/perf/opbench 'engram_add/*'` (5 benches, 100 reps, traced). Replaces the ~35-op post-projection Engram chain (`src/model/dense/engram_add.cpp:124-177`) with a single 64-core FP32 program (Change Class: **Reordered**, `rel_l2 ≤ 1e-5` vs FP64 reference and unfused chain).

| Case | Median (µs/call) | Best (µs/call) | Effective GB/s | Trace B/call | Speedup vs unfused |
|:--|--:|--:|--:|--:|--:|
| `engram_add/unfused-m1` | 306.7 | 306.7 | 2.8 | 348,078 | 1.00× |
| `engram_add/fused-m1` | **40.1** | 40.1 | 21.0 | 8,519 | **7.65×** |
| `engram_add/fused-m4` | **63.9** | 63.8 | 19.2 | 8,519 | — |
| `engram_add/unfused-r32` | 333.3 | 333.2 | 17.2 | 348,078 | 1.00× |
| `engram_add/fused-r32` | **172.0** | 171.9 | 33.3 | 8,519 | **1.94×** |

### Q8 code matmul (`015-QW4-PERF/WEIGHTS/OP-Q8-CODE-MATMUL`)

2026-12-21 on `ttb1` (Blackhole p150a, 11×10 grid, 8×1 DRAM, warm kernel cache), commit `084f0c66` on `csw/015-QW4-PERF.WEIGHTS.OP-Q8-CODE-MATMUL`, tt-metal `0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`, `opbench 'q8_code_matmul/*'` (5 benches, 7 s), load 1.52 → 1.56, io full avg60 0.00 → 0.03. R 32, BF16 x, `m_live` 1, Direct16c, HiFi4; rotating code+scale copies capped at 60 % free DRAM. `bytes = 1.125·K·N` (1,088 B code + 64 B scale per 1,024 weights = 9.0 bpw useful, padding excluded); GB/s over those bytes. µs per call (median, best in parentheses).

| bench | K × N | out | median µs | best µs | GB/s |
|---|---:|---|---:|---:|---:|
| `gdn_qkv` | 2,048 × 8,192 | bf16 | 529.0 | 528.9 | 35.7 |
| `gdn_z` | 2,048 × 4,096 | bf16 | 274.3 | 274.2 | 34.4 |
| `gdn_qkvz` | 2,048 × 12,288 | bf16 | 783.3 | 783.2 | 36.1 |
| `lm_head` | 2,048 × 35,584 | fp32 | 2,243.9 | 2,243.8 | 36.5 |
| `gr_up` | 256 × 8,192 | bf16 | 74.5 | 74.3 | 31.7 |

The op is compute-bound (HiFi4 tensor-core code dot plus per-K-tile Dest scale multiply/accumulate at 35–36 GB/s on the useful 9.0 bpw traffic), as expected from the per-K-tile SFPU scaling; the reader widens each binary16 strip exactly into an FP32 row tile (4,096 B CB) before the compute multiplies the partial.

### Qwen's narrow decode ops (`007-QWEN4-35B/QWEN-PERF/FIXES/NARROW-OPS`)

2026-12-12, ttiom on the NARROW-OPS branch (`opbench 'qwen_*'`), tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, R 32, the Pack's bf16 weights, fp32 out at HiFi4 as Qwen's stages call `ttnn::matmul`; load 1.3, io full avg60 0.05 (J1b; the `-bw64` rows J1c, load 6.3, io 3.2). µs per call (median; best within 0.2 of it unless given); "bits" the values differing from today's separate calls on the same inputs (0: bit-exact).

| family | bench | µs | bits | taken |
|---|---|---|---|---|
| `qwen_gdn_ab` (in_proj_a, in_proj_b [2,048, 32]) | `today-2calls` (1 core each) | 34.5 | | |
| | `merged` [2,048, 64] | 26.3 | 0 | |
| | `merged-bank-aligned` (b in tile column 8) | **26.8** | 0 | **yes** (bit-exact) |
| | `merged-bank-aligned-bw2` | 26.8 | 0 | |
| | `-bw4` / `-bw8` / `-bw16` | 16.8 / 11.9 / 10.0 | 1,696 / 1,897 / 1,997 | |
| | `-bw32` | 9.6 | 2,011 | no: the multi-turn drift missed its overall bound (below); the user chose the bit-exact merge |
| | `-bw64` | 10.2 | 2,011 | |
| | `ds-w1-2calls` / `ds-w2-2calls` | 54.2 / 27.2 | | |
| `qwen_se_scalar_gate` ([2,048, 1]) | `today` | 17.8 | | merged into the router |
| | `ds-w1`, `ds-w2` | refused (N 1 not whole tiles) | | |
| `qwen_router` ([2,048, 256]) | `today` | 26.8 | | |
| | `merged-se-gate` ([2,048, 257] → 288) | **26.7** | 0 | **yes** (bit-exact) |
| | `merged-se-gate-bw4` / `-bw8` / `-bw16` / `-bw32` / `-bw64` | 16.7 / 11.9 / 9.9 / 9.5 / 10.2 | 6,689 … 8,057 | no: picks change |
| | `ds-w1` / `ds-w2` | 27.8 / 14.2 | | no: the merge saves more |
| `qwen_router_softmax` ([32, 256] fp32) | `today` | 13.1 | | unchanged: no multi-core config |
| `qwen_rope32` (rope32's two matmuls) | `today-H16` / `view-flat-H16` | 39.8 / **10.8** | 0 | **yes** |
| | `view-flat-hilo-H16` (one matmul on [fp32(x_hi) ; x_lo]) | 8.3 | 0 | no |
| | `today-H4` / `view-flat-H4` / `view-flat-hilo-H4` | 12.5 / **9.9** / 5.9 | 0 | flat: **yes** |
| | `today-H2` / `view-flat-H2` | **8.0** / 8.5 | 0 | no: k stays batched |
| `qwen_head_tail` (vocab 248,320) | `today` (untilize, copy, `write_rows`, argmax) | 540.6 | | `HEAD-ROW-READ` |
| | `no-copy` (`write_rows` from the untilize's transient) | 312.8 | | |
| | `tile-argmax-32rows` (ttnn's argmax on the TILE logits) | 150,262 | | |
| | `argmax-one-row` | 78.4 | | |

- In place (`segment_profile_qwen4`, step mode, profiled, decode, 4f64a77f → the merge): gdn a + b 32.4 → 25.8 µs a layer, the SE gate 16.2 µs × 40 → 0, RoPE's x·T 600.7 → 243.8 µs a step; −1.2 ms of device time a step, step wall (profiler off) 44.874 → 43.892 ms.
- `-bw<N>` is a 1-D multicast config with one output tile per core and x's K in blocks of N tiles. ttnn's own choice for these shapes is the `-bw2` one (bitwise equal): its per-core DRAM reads are latency-bound. A larger block changes K's association, since `packer_l1_acc` adds the blocks' fp32 partial sums.
- On the router, `-bw32` changed the top 8 of 15 of 7,040 rows: s1 [0, 104) and l1 [2496, 2568) golden `ffn.x` at all 40 layers, against ttnn's config, with every logit differing in some bit. So the router keeps ttnn's config, and the SE gate's merge saves its 17.8 µs × 40.
- gdn a ‖ b at `-bw32` moved the multi-turn drift's overall mean KL(main ‖ leaf) to 0.008221, above `max(0.005, R)` = 0.00693, every depth within its bound (§ Long-horizon checks). The user chose the bit-exact merge (2026-12-12), so every NARROW-OPS change is bit-exact.
- Softmax: ttnn's default factory splits by tile rows, and the sharded one needs a shard as wide as the tensor (`softmax_device_operation.cpp`), so one tile row runs on one core.
- Not taken:
  - hi ‖ lo for RoPE (−2.5 µs × 10 for q, −4 µs × 10 for the indexer): it needs a stacked scratch, and its gain is under 0.07 ms a step.
  - DRAM-sharded a/b and router rows: `ds-w2` is slower than the merges, or the merges exclude it.

### gdn_proj (`015-QW4-PERF/OP-GDN-PROJ`)

2026-12-17, `ttb1` (Blackhole p150a, 11×10 grid, 8 DRAM banks), commit `fb16c2ab`, `tt-metal` `0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`, single `device-run` session (`opbench 'gdn_proj/*'`), rotating weights over 30 layers, R 32, K 2,048, qkv 8,192, z 4,096, a 32, b 32 (merged `ab_w` `[2,048, 288]`), HiFi4, `1-min load 1.11 → 1.09`, `io full avg60 0.22 → 0.29`. GB/s is over the unpadded useful weight bytes per layer (50.59 MB for bf16; 27.00 MB for `fused-exact-bfp8` with bfp8_b qkv/z and bf16 a/b). "diff vs `today-ds-qkv`" is the total count of differing bits across qkv, z, a, and b on the same inputs (0: bit-exact).

| bench | median µs | best µs | useful GB/s | diff vs `today-ds-qkv` | notes |
|---|---:|---:|---:|---:|---|
| `gdn_proj/today-3calls` | 152.7 | 152.6 | 331.3 | — | interleaved qkv + `ds::Linear` z + merged `ab_w` |
| `gdn_proj/today-ds-qkv` | 143.0 | 142.9 | 353.8 | 0 | `ds::Linear` qkv + `ds::Linear` z + merged `ab_w` |
| `gdn_proj/fused-exact` | **113.2** | 113.2 | **447.1** | **0** | default Exact (`in0_block_w = 0`, `m_live = 32`); **0.74×** `today-3calls` |
| `gdn_proj/fused-exact-m1` | 114.7 | 114.7 | 441.2 | — | `m_live = 1` compact live-face activation fanout |
| `gdn_proj/fused-exact-bfp8` | **92.3** | 92.1 | 292.4 | — | bfp8_b qkv/z + bf16 a/b (27.0 MB/layer) |
| `gdn_proj/fused-bw4` | 113.2 | 113.0 | 447.1 | 0 | same cyclic `k_start` as `bw2` (bit-exact) |
| `gdn_proj/fused-bw8` | 113.2 | 113.1 | 446.9 | 60 | Reordered (`qkv`/`z` `in0_block_w = 8`, `a`/`b` Exact) |
| `gdn_proj/fused-bw16` | 113.2 | 113.1 | 447.0 | 118 | Reordered (`qkv`/`z` `in0_block_w = 16`, `a`/`b` Exact) |
| `gdn_proj/fused-bw32` | 113.2 | 113.2 | 447.0 | 142 | Reordered (`qkv`/`z` `in0_block_w = 32`, `a`/`b` Exact) |
| `gdn_proj/fused-bw64` | 113.2 | 113.1 | 447.1 | 157 | Reordered (`qkv`/`z` `in0_block_w = 64`, `a`/`b` Exact) |
| `gdn_proj/fused-l1out` | 113.1 | 113.1 | 447.2 | — | L1-interleaved output handoff (`m_live = 1`) |
| `gdn_proj/fused-nmajor` | 113.3 | 113.3 | 446.5 | — | `BankLocalNMajor` qkv/z + merged `ab_w` (`m_live = 1`) |

- `gdn_proj/fused-exact` meets the ≥ 380 GB/s target with +67.1 GB/s margin (`447.1 GB/s`, `113.2 µs/call`, −39.5 µs/layer vs `today-3calls` = −1.19 ms/step across 30 GDN layers) while staying 100 % bit-exact (0 differing values across qkv, z, a, and b). Larger `in0_block_w` (`bw8`–`bw64`) adds no speed over Exact because the cyclic `k_start` schedule already issues 64 KiB DRAM bursts per core (`DS_PASS_W = 8`, `DS_BLK_K = 4`).

### GDN projection with Q8Code (`015-QW4-PERF/OP-GDN-PROJ-Q8`)

On 2026-12-22, `ttb1` (Blackhole p150a, 8 banks, tt-metal `e2c005851b`) ran
`opbench 'gdn_proj/*q8*'` with 30 rotating sets of qkv and z code/scale pairs
and BF16 controls. Load fell from 2.08 to 1.99 and I/O full avg60 rose from
0.01 to 0.07. All four outputs passed the live-row zero-weight check in each mode.

| Bench | Live rows | x and qkv/z outputs | Median µs | Best µs | GB/s |
|---|---:|---|---:|---:|---:|
| `gdn_proj/q8-m1` | 1 | DRAM | 816.9 | 816.1 | 35.0 |
| `gdn_proj/q8-full` | 32 | DRAM | 819.3 | 819.3 | 34.9 |
| `gdn_proj/q8-l1` | 1 | L1 | 820.3 | 819.4 | 34.8 |

For K = 2,048 and N = 8,192 + 4,096, each call reads 26,738,688 code bytes,
1,572,864 binary16 scale bytes and 262,144 BF16 a/b bytes. Both projection
widths divide evenly across banks, so Q8 padding is zero. Bandwidth counts
28,573,696 weight bytes per call and excludes the 917,504 unused bytes
between a and b in the merged control tensor. HiFi4 computes one dot per
32-K block before FP32 scaling and accumulation. Each trace uses 11,468 bytes per call.

### head_topk (`015-QW4-PERF/OP-HEAD-TOPK`)

2026-12-17, `ttb1` (Blackhole p150a, 11×10 grid, 8 DRAM banks), `tt-metal` `0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`, single `device-run --device --ram` session (`TTIOM_OPBENCH_ARGS='head_topk/* qwen_head/today qwen_head/bfp8-today head_tail/qwen-row1-argmax'`), single weight copy, R 32, K 2,048, vocab 248,320, k 64, `1-min load 1.73 → 3.18`, `io full avg60 0.36 → 0.31`. GB/s is over the unpadded useful weight bytes (`1,017.1 MB` bf16; `540.3 MB` bfp8_b; `286.1 MB` bfp4_b). Exactness vs `ds::Linear` (`HiFi4`, fp32 dest): **Exact** (0 differing bits across all 32 × 250,880 bf16 and 32 × 248,320 bfp8_b logits).

| bench | median µs | best µs | useful GB/s | notes |
|---|---:|---:|---:|---|
| `qwen_head/today` | 2,397.1 | 2,395.5 | 424.3 | baseline 7-chunk bf16 `ds::Linear` (without tail) |
| `head_tail/qwen-row1-argmax` | 121.3 | 120.6 | — | `read_tile_rows` (1 row) + `ttnn::argmax`; today+tail = **2,518.4 µs** |
| `qwen_head/bfp8-today` | 1,939.9 | 1,936.5 | 278.5 | baseline 5-chunk bfp8_b `ds::Linear` (without tail) |
| `head_topk/bf16-k64-1row` | **2,068.0** | 2,067.9 | **491.8** | 7-chunk `DsKMajor` HiFi4 Exact, 1 active row; **−450.4 µs** vs today+tail |
| `head_topk/bf16-k64-32rows` | **2,132.5** | 2,130.1 | **477.0** | 32 active rows (3-way helper scan); **+64.5 µs** (+0.065 ms) over `-1row` |
| `head_topk/bf16-k64-logits` | **2,168.6** | 2,168.2 | **469.0** | 1 active row + full fp32 `logits` write; **−349.8 µs** vs today+tail |
| `head_topk/bf16-nmajor-k64-1row` | 2,064.9 | 2,064.4 | 492.6 | 7-chunk `BankLocalNMajor` HiFi4, `m_live = 1` |
| `head_topk/bfp8-k64-1row` | 1,620.9 | 1,620.1 | 333.4 | 5-chunk `DsKMajor` HiFi4 Exact; **−319.0 µs** vs `bfp8-today` alone |
| `head_topk/bfp8-hifi2-k64-1row` | 1,135.7 | 1,134.1 | 475.8 | 5-chunk `DsKMajor` HiFi2 |
| `head_topk/bfp4-lofi-k64-1row` | 670.2 | 666.2 | 426.9 | 5-chunk `DsKMajor` LoFi |

#### Q8Code rotating heads

On 2026-12-22, `ttb1` ran `TTIOM_OPBENCH_ARGS='head_topk/q8*'` with HiFi4, K = 2,048,
vocabulary 248,320 and k = 64. Each trace rotates four complete heads (subject to the DRAM cap),
each with seven 35,584-column chunks. Useful bandwidth counts 540,344,320 code bytes and
31,784,960 scale bytes per call. The extra 768 physical columns occupy 1,671,168 code bytes
and 98,304 scale bytes, excluded from bandwidth.

| bench | median µs | best µs | useful GB/s |
|---|---:|---:|---:|
| `head_topk/q8-k64-1row` | 17,192.9 | 17,163.0 | 33.3 |
| `head_topk/q8-k64-32rows` | 17,194.8 | 17,181.9 | 33.3 |
| `head_topk/q8-k64-logits` (one row) | 17,189.2 | 17,162.7 | 33.3 |

## Placement sweep (`placement_sweep`)

`placement_sweep` (`test/placement/placement_sweep.cpp`, its replay in `sweep.{hpp,cpp}`, the Host side in `host_emu.{hpp,cpp}`, the reader in `reader_emu.{hpp,cpp}`) replays routing traces (`docs/formats.md` § Routing trace) through `make_policy()`, the engine's own Policies, over a grid of Placement keys, `cache.reserve_mib`, `prefill.chunk_tokens`, Host Cache budgets and reader keys, with an emulated Expert Cache and, with `host.bytes`, an emulated Host Cache, MOE route and reader with a felt-wait cost (§ Three tiers and § Time model below). Host only, no device: ≈ 2 ms per configuration on 8 threads without `host.bytes`, ≈ 3-4 ms with it on a COVERAGE-STUDY speed trace (Speed, below). Routing does not depend on residency, so the picks replay exactly; the replay recomputes every pick's `on_device` (and tier) and the Promotions that follow from it.

- **Record a trace.** A speed run with `--set placement.trace=<file>`, e.g. `uv run --project python ttiom-eval speed --timeout 1350 --set placement.trace=$TTIOM_DATA_DIR/eval/policy-tune/base-1.trace` (≈ 15 MB; the trace's cost is within the run-to-run spread). Note the run's `ready.cache_slots` (`grep cache_slots <report>/default/engine.stderr.jsonl`) and its `--set` overrides.
- **Run it.** Run via `/home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/ttiom.qw4 run ttb1 'cmake --build build --target placement_sweep && …'` (sources `~/.cswtmp/remote-run/env.sh`; locally, `set -a; . .cswd/machine.env; set +a` first) with the commands below. Pass the traced run's own overrides of `placement.strata.*`, `prefill.chunk_tokens` and `cache.reserve_mib` as `--set K=V`, as `ttiom-eval` took them (e.g. `--set placement.strata.max_inflight=8` for a trace recorded at Strata's 8): they are the base row, the trace's chunk and reserve, and what every grid row overrides. Without them the base row is the engine's defaults, and a trace recorded with other values is validated against the wrong configuration.
  - `build/test/placement/placement_sweep --trace T --slots N --summarize`: the trace's own numbers: whole and decode Hot share, swaps decided per decode token and per second, their Result delays, the fit of decode `cpu_ms` per layer on its Cold picks, per-layer decode hit rates. Use it on every traced run: the report's `hot_share` is over the whole request (≈ 97 % prefill picks), the decode share only the trace has.
  - `build/test/placement/placement_sweep --trace T --slots N --grid G.json --out F.tsv`: one row per configuration, the base row (`--set`) first. `G.json` holds a list per key, e.g. `{"decay": [0.5, 0.9], "max_inflight": [8, 16], "cache.reserve_mib": [600, 500], "placement.policy": ["static", "strata"]}`; the grid is their Cartesian product. Keys (grid and `--set`): every key `parse_config` takes, by its dotted name (`placement.policy`, `placement.strata.*` also without the prefix, `placement.profile.*` and `placement.trace`, which change nothing in a replay: the profile is `--profile`), and `prefill.chunk_tokens`, `cache.reserve_mib`, `host.bytes`, `host.form`, `host.reserve_floor`, `io.drives`, `io.link_gbps`, `io.free_swaps`, `io.fill` (§ Time model; they change nothing without `host.bytes`). Values are JSON scalars: a number, `true`/`false` or a string (`--set placement.policy=static`). An unknown key or a value its key refuses (parse_config's checks for the placement keys) is refused, naming the key.
  - Options: `--profile P` (default `$TTIOM_MODEL_DIR/usage-profile.shipped`: speed runs, and every Reproducible Mode run, read the shipped profile only), `--model M` (default `$TTIOM_MODEL`), `--mode recorded` (residency and Results from the trace itself: exact while the replay decides the trace's Promotions, so only at the trace's own configuration; the `diverged_tick` column says where it stops), `--io START,LATENCY,MS_PER_MIB` (the emulated queue; default fitted from each trace), `--cold A,B` (the felt wait's Cold fit instead of each trace's own `fit_cold`), `--threads N` (8). `--trace [CATEGORY:]T` may be repeated (same layers, experts and picks, else refused; the category is the text before the first `:` when it has no `/`, else the file's stem): one output row per configuration and category, `all` (every trace pooled: counts and sums added, so a per-token value is a ratio of pooled sums, not a mean of the traces') first, then, with two traces or more, each category in first-given order; `pred_*` use the Cold fit of the category's first trace. `--summarize` also prints each trace's summed `layer_ms` per token of decode, score and prompt steps of ≤ 32 rows (the measured side of the felt-wait validation).
- **The model.** Slot counts follow from `--slots` by Strata's rule on `docs/architecture.md` § 5.1's slot bytes (`cache_bytes_for_total`); a reserve or chunk candidate moves the budget by the reserve's MiB, the prefill activations' R-proportional bytes and the KV rings' rows, then repeats MOE's sizing loop (`settle`); its prefill chunks stay the trace's. The emulated cache is one FIFO queue on the trace clock: a Promotion enters at its tick's time and finishes at max(enter + latency, previous finish + its MiB × ms per MiB), is resident from the first step that begins after that, and its Result goes to that step's tick; the fit takes the throughput from the median `queue_ms` spacing per MiB between successive Results and the latency from the median `read_ms + upload_ms` of a swap. It knows nothing of the write gate (uploads only while a layer's Cold job runs), nor of what Promotion traffic costs the Cold Experts and the device. The `pred_*` columns assume decode `cpu_ms` is linear in the Cold picks (the trace's least-squares fit).
- **Three tiers** (`host.*`). With `host.bytes` (a run's `memory_ledger.host_cache.bytes`) the row's Host classes are `placement::host_classes` over the records' slot bytes (MXFP4 or BFP8_b Coded Pack records, single uniform class for Qwen4); `host.reserve_floor` (default 18) per class. Without `host.bytes` nothing of this runs: every pick off the device is `host` and every column keeps its value.
  - **Emulated Host Cache and route** (`host_emu.{hpp,cpp}`, transcribed from `src/hostcache/host_cache.cpp` and `src/moe/moe_step.cpp` with `strata_oracle.py`'s `HostCacheEmu`/`MoeRoute` as the map; `docs/architecture.md` § 10.3, § 10.6, § 10.7): slots per class (free, loading, transient, resident), the reuse order (never used, the freed FIFO, the lingering FIFO oldest release first, then within a step the computed transients coldest first by the last tick's `heat()`), `Tick.transients`, the Decisions applied as `HostCache::apply` does; per layer the split (device, a Host slot with lingering hits touched back and loading slots joined, else Offline), leases in ascending id, later waves over the leased slots coldest first, the lingering-hit chain heads, `end_waves`; a chunk step (> 32 rows) streams through `host.reserve_floor` slots per class without displacing residents. A step without decode or score rows releases its transients without the Policy, as MOE does. Tail flags per expert from `tail_set` and `tail_clear`, applied first; `check` refuses a Host eviction of a tail, as the Host Cache does.
  - **Emulated mode** (the default): the Host Cache starts filled with the Policy's `host_loads` (in MOE's fill order), all landed at the first step's begin (`io.fill` 0, as a Reproducible Mode run waits for its fill), their Results at tick 1; the first heat copy is MOE's, `profile_heat` at `heat_scale`. Tiers, `transients` and Host Results are the emulation's, and `Tick.io` is the emulated reader's (§ Time model); it never skips (the skip rule is not modelled). A Prefetch needs `free ≥ floor + 1` free slots of its class, else it gets a `cancelled` Result; a lingering expert's Prefetch takes its own slot back (no read, `done` with 0 B); a cancelled load or take-back ends `cancelled`, its slot freed.
  - **Recorded mode** on a 2.1 trace (on an older one there are no Host Results: `host.bytes` changes nothing, as without it): the Policy gets the trace's tiers, `transients` and Results (both caches, trace order), and the emulation runs alongside from the trace's Host Results (tick R's committed before the first step after tick R − 1) and the replay's Decisions. Its tiers per pick and `transients` per tick are counted against the trace's (`tier_mismatches`, `transients_mismatches`; on a `transients` mismatch the emulation releases its own); `diverged_tick` compares all nine Decisions lists on a tick with a Host tick record. `test_sweep.cpp` runs it on ORACLE-HOST's six `host-*` scenarios: 0 mismatches, every tick's Decisions the oracle's. In emulated mode the tier mismatches are counted too wherever the trace has tiers.
- **Time model** (`io.*`, every row with `host.bytes`, emulated mode only; recorded mode has none and prints `-`). A Host load lands when its read ends and commits at the first step that begins after that (without the time model: at the next step's begin). Every time is on the **replay clock**, the trace clock plus the felt wait so far.

  | Key | Meaning | Default |
  |:--|:--|:--|
  | `io.drives` | `RATE_GBPS:LATENCY_MS` per drive, `+`-joined | `1.47:1.73`, one 660p (Drive fit) |
  | `io.link_gbps` | the Promotions' upload rate | 6.5 |
  | `io.free_swaps` | 1: Promotions read and upload nothing, done at their decision | 0 |
  | `io.fill` | 1: the startup fill through the reader from t = 0; 0: the Host Cache starts filled | 0 |

  - **Reader** (`reader_emu.{hpp,cpp}`, what `src/reader/` does, `docs/architecture.md` § 10.4): each drive one server, a read or part taking latency + bytes ÷ rate; priorities demand > Promotion > prefetch (the fill's too). Demand reads go whole; Promotion reads go in parts of 4,177,920 B, prefetch and fill reads in 4 MiB parts, each part paying the latency and placed on the drive with the lowest expected completion (its part in service, the queued parts at its priority or higher, its own service; ties to the lower drive), started only while no demand read is queued there. So a demand read waits for at most the part in service on its drive: the Promotion and prefetch contention. A demand pick of a loading slot joins its read (its unstarted parts raised to demand priority; tier `host`, as the engine records it); a cancel drops the unstarted parts below demand priority, the read ending with its part in service (at the cancel when none started). `Tick.io`: the unstarted bytes per priority at the tick, and the drives' rates; `Budgets.drives` follows `io.drives` (depth 1).
  - **Demand reads**: a layer's leases, wave reads and joins, submitted at the layer's start, t_start = the step's begin + the earlier layers' `layer_ms` + the felt wait so far.
  - **Felt wait** per (step, layer) = max(0, t_land − t_start + b · n_off − h): t_land its last demand read's landing, n_off its distinct Offline experts plus the joined ones, h = max(its record's `device_ms`, a + b · its non-joined `host` picks), a and b the trace's `fit_cold` (or `--cold`). It counts under its step's class (row 0's phase): decode, score, or prompt steps of ≤ 32 rows, per token of that class.
  - **Chunk steps** (> 32 rows): the step's distinct Offline reads all at its begin, in file order; its wait = max(0, the last landing − its begin − its records' summed `cpu_ms`), reported per chunk apart from decode, and added to the replay clock.
  - **Startup fill** (`io.fill` 1): as many fill reads in flight as drives (`fill_run`'s lanes), in MOE's fill order from t = 0, the next when one ends; a demand pick of a fill load not yet submitted reads it whole at demand priority (the Host Cache's claim; its bytes count as demand). Fill Results go to the tick after their commit.
  - **Promotions**: the SSD part (the Coded Pack record, the card's slot bytes) through the reader at Promotion priority, skipped when an MXFP4/BFP8_b Host copy holds the expert's bytes (resident, read transient or lingering; the Policy's choice, G1). Then one link FIFO at `io.link_gbps`: finish = max(read end, link free) + slot bytes ÷ link. Commit and Result as the FIFO rule above (the first step that begins at or after the finish, the Result at that step's tick), the Result with the read's queue and read ms and the upload ms. The Expert Cache's initial loads stay on `--io`'s queue.
  - **Bytes**: SSD bytes per class (demand, Promotion, prefetch, fill) over the reads' completed parts, up to the replay's end; wasted prefetch bytes: a Prefetch's bytes Host-evicted, or read by a cancelled load, before any pick or join of it (fill loads not counted).
  - **Limits** (not modelled): pins (a Host copy feeding a Promotion does not hold its slot); the skip rule; failed reads; reader queue depths above one per drive and demand reads split over Replicas; the compute between waves and stream-slot reuse (a layer's and a chunk's reads all start at once); uploads pipelined with the read's parts, the write gate and what Promotion traffic costs the device and the Cold Experts; Engram's reads on the same drive; the device window and prefill chunk growth; the Expert Cache's initial loads contending with the fill; the fitted costs beyond the drive fit and `fit_cold`.
  - **Drive fit**: `io.drives`'s default is the least-squares fit of time = latency + bytes ÷ rate to `.cswd/issues/005-SSD-STREAMING/research/ssd-throughput.md`'s queue-depth-1 rows of the /v/data1 660p (nvme0n1): `1.47:1.73`.
- **Reading the table.** `hot_share` and `decode_hot_share`, `*promotions_per_token` (swaps decided) and `*evictions_per_token` (done swaps that replaced a Hot Expert), whole request and decode, `decode_promotions_per_s` at the trace's step time, `decode_cold_picks_per_step`, `pred_decode_cpu_ms` and `pred_delta_ms` (against the base row, the first), `hit_l0` … `hit_l39` (decode hit rate per layer; as many as the trace header's layers). Then, `-` without `host.bytes`: `device_share`, `host_share`, `offline_share` (picks per tier, whole request) and their `decode_*` (decode and score rows), `decode_offline_distinct_per_layer_step` (distinct Offline experts per layer step of a ticking step), `admissions_per_token`, `host_evictions_per_token`, `gate_mass_share` (lossless gate-mass share over decode and score rows: 1 − the skipped picks' share, so 1 in emulated mode), `tier_mismatches`, `transients_mismatches`. Then, `-` without the time model: `decode_felt_ms_per_token`, `score_felt_ms_per_token`, `prompt_felt_ms_per_token` (felt wait per token of that step class), `prefill_wait_ms_per_chunk` (the chunk steps' wait per chunk), `ssd_demand_bytes_per_token`, `ssd_promotion_bytes_per_token`, `ssd_prefetch_bytes_per_token`, `ssd_fill_bytes_per_token` (per token of the whole trace), `wasted_prefetch_bytes_per_token`; last, `category` (`all` with one trace). stderr has each trace's fitted `--io`, `replay: N rows x M traces in X s on T threads (Y ms per configuration)` (the replays' wall time over rows × traces, setup not counted) and the base row against each trace (`base vs trace`): whole and decode Hot share, swaps, Result ticks within one of the trace's for the same Promotions, the share of picks whose `on_device` differs; with `host.bytes` also the base row's classes and its tier and `transients` mismatches. A prediction is only a ranking: a configuration's speed is a speed run's.

## Decode Hot Experts compact (`007-QWEN4-35B/QWEN-PERF/FIXES/DECODE-MOE-COMPACT`)

2026-12-11/12. Main was a5611990, built in a scratch worktree. The leaf was built at 6acbc550 on its branch, merged as 03c7d860 (`docs/architecture.md` § 5.4 compact variant, § 6.1 B_L variants). Same tt-metal packages 670c211f1e for both. Each run went through `scripts/device-run --device --ram` after the quiet gate. Every run, with its command, load and io, is in the Issue's `runs-log.md`.

Qwen all-Hot at 1 Session, ASSEMBLY run 1′'s command (historically run with the retired Model Directory option; current form: `--model "$TTIOM_MODEL"`):
- `ttiom-eval speed --model "$TTIOM_MODEL" --cap-gib 128 --ids …/speed-prompt-qwen4.ids.json`, or `--prompt-tokens 32768`;
- `ttiom-eval quality --configs default`, against ASSEMBLY run 4's rows;
- `segment_profile_qwen4` in decode step mode (`--profiler off --mode step`, then profiled `--segments layers=0,3`).

| | main | leaf |
|---|---|---|
| decode tok/s, 8,192 ids (p50 ms) | 7.88 (126.87) | **16.22** (61.64) |
| decode tok/s, 32,768 ids (p50 ms) | 7.85 (127.33) | **16.09** (62.16) |
| prefill tok/s, 8,192 / 32,768 ids | 312.6 / 319.2 | 312.8 / 314.7 |
| greedy tokens vs main, 8,192 / 32,768 ids | | 257 / 257, 257 / 257 equal |
| quality `default`: KL, top-1, conf. top-1 | 0.10142, 90.21 %, 97.98 % | the same; `run.tsv` byte-identical |
| segment_profile step wall, profiler off | 126.54 ms | **60.97 ms** (−65.57; PROFILE projected −65.5, to 61.0) |
| B_L: ops, device (median of 40) | 271, 1,763.9 µs | 31, 445.6 µs |
| host gap before B_L (median; Σ a step) | 288.4 µs (12.2 ms) | 50.8 µs (2.1 ms) |
| L2 pick-table bytes a step (40 layers) | 41,963,520 (mask + 1 MiB weights a layer) | 1,311,360 (idx + 32 KiB weights a layer) |
| Breakdown `writes` a decode step | 93.48 | 93.48 |
| trace captures (`qwen4_layers_full`) | 81, 90,611,712 B | 121, 98,803,712 B (each `B_Lv1` 204,800 B) |

Notes:
- One Session's step takes the compact variant in every layer: all 40 B_L replays in the profile are `B_Lv1`.
- 32 Sessions pick more than 8 distinct slots a layer and keep the scan.
- The engine does not count which variant ran.
- PROFILE's projection with every FIXES leaf is 39.5 ms a step (~25 tok/s). This leaf brings the step to 61.0 ms, as projected for it alone.
- `OP-MXFP4-MATMUL-COMPACT` (2026-12-12, main e6c630b1 against the leaf, same tt-metal e2c005851b, `--runs 3`): gate and up read the shared x, 112.6 → 41.9 µs a call; B_L 445.4 → 291.5 µs (median of 40); decode 16.22 → 18.04 tok/s, p50 61.64 → 55.42 ms (−6.2 ms a step against the expected −5), prefill 935.1 → 982.0 tok/s; quality rows byte-identical. § mxfp4_matmul has the op's numbers, the Issue's `runs-log.md` every run.

A-B-B-A against main, A = a5611990, 2 rounds:
- Qwen, `ttiom-eval abba --kind batch-speed --cap-gib 128` (32 Sessions × 4K):
  - First run: aggregate gain −0.0028, noise 0.0017; decode p50 193.7 → 194.2 ms.
    - 32 Sessions take the scan, so the cost was on the host: a `std::set` count of the distinct picked slots in `route`, ~12 µs a layer.
  - After the allocation-free count (merged with the leaf, 03c7d860): gain −0.0014, noise 0.0014; A 166.36–166.74 tok/s, B 166.03–166.53.
    - A boundary pass: gain −0.0014031 against noise 0.0014287. The remaining −0.14 % has no identified cause; the candidates in that Issue's `runs-log.md` are `route`'s extra host work and DRAM placement shifted by the 1 MiB `group_x_buf`.

## Qwen speed (`007-QWEN4-35B/QWEN-PERF/REMEASURE`)

Closing measurement of `007-QWEN4-35B/QWEN-PERF` on `main` `7c58c1c0` (clean RelWithDebInfo build, `ttiom_dirty` false) on `ttb1` (Ryzen 9 9950X, 60 GiB RAM, Blackhole p150a, `tt-metalium` `0.81.0~dev20261013+1144.e2c005851b`), 2026-12-14, against `QWEN-STACK/ASSEMBLY` run 1′ (`31963f1c`, `beha`). Full per-run logs, quality, LONG-CHECK, 128k fill, and `bfp8_b` comparisons are in `.cswd/issues/007-QWEN4-35B/QWEN-PERF/REMEASURE/runs-log.md`.

### Speed and `perf::Breakdown` (before vs after FIXES)

Command (`mxfp4` default, `--cap-gib 48` for `ttb1`'s 60 GiB RAM vs `beha`'s `--cap-gib 128`; historically run with the retired Model Directory option, shown with current `--model "$TTIOM_MODEL"`):
```sh
uv run --project python ttiom-eval speed --model "$TTIOM_MODEL" \
  --ids python/src/ttiom/eval/data/qwen4/speed-prompt.ids.json \
  --cap-gib 48 --cores 16 --runs 3 --timeout 1800 \
  --out "$TTIOM_DATA_DIR/eval/QWEN-PERF-REMEASURE-run1-speed"
```

| Metric (8,192 ids, 1 Session, `mxfp4`) | Before (ASSEMBLY run 1′) | After (REMEASURE run 1) | Target | Verdict |
|---|---:|---:|---:|---|
| Prefill tok/s | 329.3 | **1,868.4** (range 1,867.5–1,868.7) | 1,500 | **Pass** (+24.6 %, 5.67×) |
| Decode tok/s (median) | 7.89 | **23.43** (range 23.43–23.45) | ~25 | **−1.57 tok/s** (+2.67 ms/step, 2.97×) |
| Decode ms p10 / p50 / p90 | 126.53 / 126.67 / 126.89 | **42.65 / 42.67 / 42.70** | 40.00 | +2.67 ms/step |
| Hot share / Cold picks | 100.0 % / 0 | **100.0 % / 0** (`cache_slots` 10,240) | 100 % / 0 | Pass |
| Peak RSS / `cap_honoured` | 17.9 GiB / true | **17.6 GiB / true** (`ledger_ratio` 1.007) | ≤ 48 GiB | Pass |

`perf::Breakdown` (median over runs; prefill over 8,192 ids, decode per step):

| component | prefill ms (before) | % | prefill ms (after) | % | decode ms/step (before) | % | decode ms/step (after) | % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cold_ms` | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| `device_a_ms` | 8,010.1 | 32.2 | **3,805.6** | 86.8 | 118.706 | 93.6 | **39.908** | 93.4 |
| `device_b_ms` | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| `device_h_ms` | 0.0 | 0.0 | 0.0 | 0.0 | 4.881 | 3.8 | **2.521** | 5.9 |
| `dispatch_ms` | 15,764.9 | 63.4 | **464.0** | 10.6 | 0.106 | 0.1 | **0.064** | 0.1 |
| `engram_ms` | 4.8 | 0.0 | 4.3 | 0.1 | 0.003 | 0.0 | 0.001 | 0.0 |
| `other_ms` | 1.5 | 0.0 | 2.2 | 0.1 | 0.048 | 0.0 | 0.020 | 0.0 |
| `promotion_ms` | 8.1 | 0.0 | 6.5 | 0.1 | 0.003 | 0.0 | 0.000 | 0.0 |
| `routing_ms` | 405.3 | 1.6 | **40.0** | 0.9 | 0.114 | 0.1 | **0.051** | 0.1 |
| `sync_ms` | 682.8 | 2.7 | **61.8** | 1.4 | 2.977 | 2.3 | **0.170** | 0.4 |
| `total_ms` | 24,877.4 | 100 | **4,384.5** | 100 | 126.839 | 100 | **42.738** | 100 |
| `writes` | 707 | | 707 | | 93.58 | | 93.52 | |
| `readbacks` | 160 | | 160 | | 41.00 | | 41.00 | |
| `replays` | 0 | | 0 | | 81.00 | | 81.00 | |

### Engine-level prefill extras (after FIXES)

Measured with the 4 commands in § Breakdown › Engine-level prefill extras (`main` `7c58c1c0`, `ttb1`, 2026-12-14, warm median of Run 1 unless marked; compared with `PREFILL-HOST-EXTRAS`'s `f13c8ee5` baseline):

| term | ms per 8k (`f13c8ee5`) | what | after (`7c58c1c0`) |
|---|---:|---|---:|
| **Totals: engine prefill `total_ms`** | **6,347.8** | `ttiom-eval speed` warm median (`1,868.4 tok/s`; decode `23.43 tok/s`) | **4,384.5** |
| **Totals: 4 × runner chunk wall** | **6,369.9** | `test_segment_profile --mode prefill --chunks 4 --profiler off` (`1,073.3 + 1,087.2 + 1,100.0 + 1,092.0`) | **4,352.5** |
| **Totals: gap (engine − 4 × runner)** | **−22.1** | `4,384.5 − 4,352.5` | **+32.0** |
| `engram`: hash | 0.20 | `Lookup::begin` — host-overlappable | 0.20 |
| `engram`: issue | 4.24 | `EngramStage::begin` / `RowReader::issue` — host-overlappable | 4.14 |
| `engram`: read wait, warm | 28.08 | `EngramStage::upload_rows` (all 3 runs `0.004`) — host-overlappable | 0.00 |
| `engram`: read wait, `--cold` *(outside warm sum)* | 16.84 | `EngramStage::upload_rows` under `--cold` (total cold `engram_ms` `53.61`, `1,857.0 tok/s`) | 49.31 |
| `sync`: P tables compute | 0.20 | `Runtime::run` `tables()` — host-overlappable | 0.17 |
| `sync`: P tables write | 0.26 | `Runtime::run` `write_tables()` — host-overlappable | 0.24 |
| `sync`: E0 gather + write | 3.54 | `Runtime::write_e0` — host-overlappable | 3.33 |
| `sync`: E upload write | 1.72 | `EngramStage::upload_rows` — host-overlappable | 1.55 |
| `sync`: L2 and pass tables (base) | 61.43 | `MoeStep::route_body` `write_picks` (runner `sync` `59.62`; `sync_segments` `78.63`) — device work | 56.50 |
| `sync`: L2 CQ back-pressure | 20.81 | Excess `sync_l2_ms` over base — back-pressure | 0.00 |
| `sync`: L3 Cold staging | 0.01 | `MoeStep::write_cold_rows` (0 writes, 100 % Hot) — host-removable | 0.01 |
| `sync`: readbacks after head | 0.00 | `HeadReadback` (first sample in decode) — device work | 0.00 |
| `sync`: L1 transfer *(under `sync_segments`)* | 57.34 | `Runtime::read_staging` (160 readbacks) — device work | 54.53 |
| `routing`: router `pick` | 226.86 | `Runtime::route_rows` (shared with runner, cut by `PREFILL-ROUTE-REST`) | 24.03 |
| `routing`: Hot/Cold split | 14.51 | `MoeStep::route` (shared with runner) | 13.22 |
| `routing`: Policy `observe` | 3.23 | `MoeStep::observe` → `Policy::observe` — host-overlappable | 2.76 |
| `routing`: `UsageProfile::count` | 0.02 | `MoeStep::observe` → `profile.count` — host-overlappable | 0.01 |
| `routing`: Policy `tick` / release | 0.29 | `MoeStep::tick` / `end` — host-removable | 0.25 |
| `routing`: routing trace | 0.00 | `TraceRecorder` (off) — host-removable | 0.00 |
| `dispatch` over runner: first-sight compiles | 72.10 | `r1 − r2` `dispatch_ms` (`462.98 − 400.27`; net wall `38.63 ms`) — host-removable | 62.71 |
| `dispatch` over runner: CQ back-pressure | 180.30 | Excess `dispatch_ms` (`464.0 − 397.93 − 62.71`) — back-pressure | 3.36 |
| `promotion_ms` | 6.50 | `MoeStep::begin` initial-load `commit()` (`0.02 ms` on `r2`) — host-removable | 6.50 |
| `device_a` difference | −141.50 | `3,805.6 − 3,778.9` | +26.70 |
| `other` difference | −185.70 | `2.2 − 67.1` (runner untimed Engram + harness) | −64.90 |

### Remaining gap and measured causes

- **Prefill:** **target met with margin** (`1,868.4` vs `1,500 tok/s`; `4,384.5` vs `5,461.3 ms` per 8,192 ids, `−1,076.8 ms` ahead). At 130,048 ids (Run 5): `1,804.2 tok/s`, TTFT `72.09 s`, decode `22.54 tok/s`.
- **Decode:** **−1.57 tok/s short of 25 tok/s** (`23.43 tok/s`, engine p50 `42.67 ms/step` = **+2.67 ms/step** over `40.00 ms`; engine `total_ms` `42.74 ms/step`; `segment_profile_qwen4` profiler-off step wall `41.96 ms`, profiled `44.12 ms`, step-mode device + gaps `43.94 ms`).

Split of the decode step from Run 2 (`segment_profile_qwen4`, `--mode all`, profiled step mode `43.943 ms` device + gaps across `4,698` ops):

| Layer type / class (count) | Ops | Device ms | Gap ms | Sum ms | Share |
|---|---:|---:|---:|---:|---:|
| `A gdn` (29) | 1,797 | 18.955 | 1.019 | 19.975 | 45.5 % |
| `A qsa` (10) | 1,690 | 9.084 | 1.263 | 10.347 | 23.5 % |
| `B gdn` (29) | 783 | 6.176 | 1.278 | 7.454 | 17.0 % |
| `B qsa` (10) | 270 | 2.127 | 0.429 | 2.556 | 5.8 % |
| `H head` (1) | 29 | 2.223 | 0.018 | 2.241 | 5.1 % |
| `A gdn+engram` (1) | 102 | 1.062 | 0.054 | 1.116 | 2.5 % |
| `B gdn+engram` (1) | 27 | 0.213 | 0.042 | 0.255 | 0.6 % |

By stage (step mode device + gaps = `43.943 ms`):

| Stage | Ops | Device ms | Gap ms | Sum ms | Share |
|---|---:|---:|---:|---:|---:|
| `gr_read_attn` + `gr_read_ffn` | 1,440 | 10.865 | 0.572 | 11.437 | 26.0 % |
| `gdn` | 420 | 7.491 | 0.281 | 7.772 | 17.7 % |
| `moe_hot` | 640 | 6.351 | 0.193 | 6.544 | 14.9 % |
| `qsa` | 1,210 | 5.037 | 1.002 | 6.039 | 13.7 % |
| `shared_expert` | 440 | 2.165 | 1.555 | 3.721 | 8.5 % |
| `gr_write_attn` + `gr_write_ffn` | 80 | 2.360 | 0.031 | 2.392 | 5.4 % |
| `router` | 240 | 2.054 | 0.143 | 2.197 | 5.0 % |
| `head` | 13 | 2.055 | 0.007 | 2.061 | 4.7 % |
| `moe_combine` + `engram` + `ffn_combine` + `final_mix` + `embed` | 215 | 1.463 | 0.320 | 1.782 | 4.1 % |

- **Primary cause of the remaining +2.67 ms/step gap:** small-op dispatch/latency floor. `3,666` of the `4,698` ops per step (`78 %`) take `< 10 µs` on the device and together cost **`15.44 ms`** (`12.18 ms` device + `3.26 ms` gaps), concentrated in `gr_read_*` (`1,440` ops, `11.44 ms`), `qsa` (`1,210` ops, `6.04 ms`), and `gdn` (`420` ops, `7.77 ms`). `moe_hot` is already cut 10.1× (`66.3 → 6.54 ms`), and `shared_expert` includes `1.56 ms` of host gaps before `B_L`.
- **Reachability (`PROFILE/findings.md` § Q6):** `PROFILE` projected `39.5 ms` (~25 tok/s) with F1–F6 (actual `41.96 ms` off / `42.67 ms` engine p50), `~30 ms` (~33 tok/s) with an F7 fusion programme (`gr_read`, `qsa`, `gdn` small-op chains), and `~24 ms` (~42 tok/s) with precision levers P1–P4. `≥ 50 tok/s` remains unreachable without a fused-decode redesign (byte floor ~4.1 GB/step ≈ 9.1 ms at 450 GB/s).
- **Precision levers left to the user (none applied):**
  - **P1** (BF16 dense weights → BFP8_b: `gdn qkv`, `gdn out`, `qsa o`, `GR down`, `router`, `a/b`): est. `−3 ms/step` (sufficient on its own to cross 25 tok/s); requires full dense golden, Teacher, long-sample, and drift recheck.
  - **P2** (GR read with bf16 `x` and HiFi2 instead of fp32 `x` and HiFi4): est. `−0.8 ms/step`; high long-horizon risk across 40 layers.
  - **P3** (MoE decode intermediates in bf16): est. `−0.8 ms/step`; small KL risk.
  - **P4** (fp32 residual / hyper-connection stream `[32,8192]` → bf16): est. `−2 ms/step`; highest long-horizon risk.

## Portable GGUF conversion, startup, Promotion, and quant kernels (`012-QW4-PORTABLE-GGUF`)

Measured on `2026-12-15` at `ttiom.qw4` `7a25b4cc` (`tt-metal` `e2c005851b`, RelWithDebInfo `default` preset) on `ttb1` (Ryzen 9 9950X, 60.4 GiB RAM, Blackhole p150a, `/v/d01` WD_BLACK SN850X 8 TB NVMe); `mxfp4` conversion ran on `beha` (same 9950X CPU, local M2 Hessians `/v/data2/tmp/expert-stats-qwen4`, 240,409 tokens across 40 layers).

### Conversion (`ttiom-convert`) and bitwise MXFP4 Promotion

Single-file (`--split-max-size 0 --jobs 8`) conversion from the Qwen4-35B-A3B BF16 HF checkpoint, verified with `ttiom-convert verify` (standard `llama.cpp` names, `qwen4exp.*`/`qwen4exp.ple.*`/`tokenizer.ggml.*` including 247,587 BPE merges, folded `per_layer_token_embd.weight`):

| Mode | Output file | Shards | Tensors | Size | Wall time |
|:--|:--|--:|--:|--:|--:|
| `--quant mxfp4 --hessians …` (M2 GPTQ) | `qwen4-35b-a3b-mxfp4.gguf` | 1 | 882 | 44,539,027,456 B (41.48 GiB) | 2,475 s (41 m 15 s) |
| `--quant q8_0` | `qwen4-35b-a3b-q8_0.gguf` | 1 | 882 | 61,651,787,776 B (57.42 GiB) | 301 s (5 m 01 s) |

- **Bitwise MXFP4 fidelity:** `build/test/cache/test_cache --test-case='*mxfp4_coded*'` passed (5/5 test cases, 129,323 assertions). Full-model check on `qwen4-35b-a3b-mxfp4.gguf` (layers 0, 19, 39 × experts 0, 64, 128, 192, 255 × `gate`/`up`/`down` = 45 expert matrices, 47,185,920 weights): `mxfp4_strips_to_coded` → `decode_coded` matched decoded GGUF `block_mxfp4` values bitwise (`-0` canonicalized to `+0`, 0 mismatches).

### Cold startup and `reader.replica_dirs`

Cold-start timings on `ttb1` (`ttiom-eval speed --cold --runs 3`, local NVMe): `ready.startup_ms` covers GGUF header/metadata load, dense BF16/quant dequant + tilization + CQ0 upload, and trace capture; `cache_loaded` covers initial Expert Cache Promotion; `host_cache_loaded` covers mlocked Host Cache fill.

| GGUF | `device_form` | `ready.startup_ms` (median of 3) | `cache_loaded` (experts / ms) | `host_cache_loaded` (bytes / ms) |
|:--|:--|--:|--:|--:|
| `qwen4-35b-a3b-mxfp4.gguf` | `mxfp4` | 8,468 ms | 10,240 / 5,781 ms | 17.11 GB / 13,131 ms |
| `qwen4-35b-a3b-q8_0.gguf` | `bfp8_b` | 8,538 ms | 7,392 / 6,218 ms | 34.23 GB / 17,747 ms |
| Unsloth `UD-Q4_K_XL` | `bfp8_b` | 11,032 ms | 7,392 / 9,957 ms | 21.39 GB / 20,434 ms |
| Unsloth `UD-Q6_K_XL` | `bfp8_b` | 11,358 ms | 7,392 / 20,531 ms | 26.42 GB / 26,569 ms |
| Unsloth `UD-Q8_K_XL` | `bfp8_b` | 9,754 ms | 7,392 / 6,813 ms | 34.23 GB / 20,028 ms |

- **`reader.replica_dirs`:** Verified with a replicated copy of `qwen4-35b-a3b-mxfp4.gguf` in `$TTIOM_TMP_DIR/replica-test` (`ttiom-eval speed --runs 1 --set 'reader.replica_dirs=["$TTIOM_TMP_DIR/replica-test"]'`): accepted cleanly (`prefill 1,849.4 tok/s`, `decode 22.64 tok/s`, single physical drive `nvme2n1` deduplicated in `reader` diag).

### Promotion AVX-512 SIMD throughput (`cache_promote_bench`)

`scripts/device-run --device --ram --timeout 600 -- build/test/cache/cache_promote_bench` on `ttb1` (`7a25b4cc`, `2026-12-15`):

| Conversion | Scalar ms/expert | Scalar GB/s | AVX-512 ms/expert | AVX-512 GB/s | Speedup |
|:--|--:|--:|--:|--:|--:|
| `MXFP4 -> bfp4_b` (1,671,168 B) | 0.559 | 2.99 | **0.052** | **32.23** | **10.79×** |
| `Q8_0 -> bfp8_b` (3,342,336 B out) | 4.809 | 0.69 | **0.547** | **6.11** | **8.80×** |
| `Q4_K -> bfp8_b` (1.77 → 3.34 MB) | 4.830 | 0.69 | **0.702** | **4.76** | **6.88×** |
| `BF16 -> bfp8_b` (6.29 → 3.34 MB) | 12.959 | 0.26 | **0.473** | **7.07** | **27.40×** |

### Cold-expert CPU kernels across quant families (`hostexp_bench`)

`scripts/device-run --device --ram --timeout 900 -- build/test/host/hostexp_bench --cpus 2-15 --stream` on `ttb1` (`7a25b4cc`, `2026-12-15`, quiet machine: `load1 0.32 → 9.51`, `io full avg60 0.08 → 0.01`, 14 workers on `L3 0+1 (6+8)`, stream ceiling `57.8–57.9 GB/s`). Real `mxfp4` read O_DIRECT from `qwen4-35b-a3b-mxfp4.gguf` (6.66–6.80 GB/s); synthetic rows use `--synthetic --dim 2048 --inter 512 --k 8 --experts 256 --seconds 1`.

| Form | decode ms (GB/s, % stream) | G=8 spread ms (GB/s) | G=32 spread ms (GB/s) | chunk 2048 ms (rows/s) |
|:--|--:|--:|--:|--:|
| `mxfp4` (real GGUF) | 0.126 (105.8, 183 % L3) | 1.742 (55.6) | 5.268 (52.7) | 42.980 (47,650) |
| `mxfp4` (synthetic) | 0.246 (54.4, 94 %) | 1.631 (59.9) | 4.972 (55.7) | 42.588 (48,089) |
| `q8_0` | 0.475 (56.3, 97 %) | 3.175 (61.6) | 9.395 (59.0) | 102.879 (19,907) |
| `q4_0` | 0.243 (58.4, 101 %) | 1.567 (66.0) | 4.938 (59.4) | 127.069 (16,117) |
| `q5_0` | 0.309 (56.0, 97 %) | 2.033 (62.2) | 6.251 (57.3) | 147.746 (13,862) |
| `q6_k` | 0.364 (56.7, 98 %) | 2.432 (62.1) | 7.271 (58.8) | 85.854 (23,854) |
| `q5_k` | 0.317 (54.6, 94 %) | 1.991 (63.5) | 6.114 (58.6) | 132.866 (15,414) |
| `q4_k` | 0.248 (57.0, 98 %) | 1.554 (66.6) | 4.759 (61.6) | 85.600 (23,925) |
| `q3_k` | 0.183 (59.1, 102 %) | 1.158 (68.3) | 3.810 (58.8) | 122.583 (16,707) |
| `q2_k` | 0.138 (60.1, 104 %) | 0.823 (73.4) | 2.691 (63.6) | 76.242 (26,862) |
| `iq4_xs` | 0.240 (55.8, 96 %) | 1.457 (67.1) | 4.686 (59.1) | 123.650 (16,563) |
| `iq4_nl` | 0.250 (56.5, 98 %) | 1.575 (65.7) | 4.995 (58.7) | 146.105 (14,017) |
| `iq3_s` | 0.194 (55.9, 97 %) | 1.299 (60.9) | 5.067 (44.2) | 297.911 (6,875) |
| `iq2_s` | 0.143 (56.3, 97 %) | 0.932 (63.2) | 2.949 (56.6) | 61.348 (33,383) |
| `iq1_m` | 0.151 (36.4, 63 %) | 1.130 (35.6) | 4.436 (25.7) | 278.193 (7,362) |
| `bf16` | 0.941 (53.5, 92 %) | 6.861 (53.6) | 19.496 (53.5) | 45.566 (44,946) |
| `f16` | 0.939 (53.6, 93 %) | 6.866 (53.6) | 19.526 (53.4) | 95.241 (21,503) |

## Decode Hot Experts buckets (`014-QW4-MTP/MOE-WIDE-COMPACT`)

Measured 2026-12-15 on `ttb1` (Ryzen 9 9950X, 60 GiB RAM, Blackhole p150a, `tt-metalium` `e2c005851b`, portable MXFP4 GGUF `/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf`, all 10,240 experts Hot, `device.trace_region_mib = 256`), against `main` `d1b58819`.

Buckets: `kCompactBuckets = {8, 16, 32, 64, 128}` (variants `B_Lv1` … `B_Lv5`). All five buckets met the `≤ 1.15 ×` bound from `.cswd/issues/014-QW4-MTP/VERIFY-COST/findings.md` § Buckets; none were dropped and no `OP-<NAME>` issue was needed.

### Per-bucket `B_Lv` device time (`segment_profile` at 8k, 5 profiled steps × 40 layers)

Quiet machine: `load1 1.07 → 2.26`, `io full avg60 3.44 → 0.58`.

| Bucket `G` (variant) | Shape | `n` | Measured `B_Lv` median (µs) | `VERIFY-COST` ref (µs) | Ratio (bound ≤ 1.15×) |
|---|---|---:|---:|---:|---:|
| 8 (`B_Lv1`) | 1×1 | 200 | **222.6** | 222 | 1.003× |
| 16 (`B_Lv2`) | 1×2 / 1×4 | 200 / 18 | **290.1 / 316.7** | 290 / 317 | 1.000× / 0.999× |
| 32 (`B_Lv3`) | 1×4 | 182 | **450.1** | 450 | 1.000× |
| 64 (`B_Lv4`) | 2×4 / 4×4 | 200 / 24 | **755.4 / 848.8** | 753 / 846 | 1.003× / 1.003× |
| 128 (`B_Lv5`) | 4×4 | 176 | **1,325.0** | 1,322 | 1.002× |

### Multi-row step walls at 8k (`segment_profile --mode step --profiler off`, median of 8 steps)

Quiet machine: `load1 0.58 → 1.08`, `io full avg60 0.38 → 3.56`.

| Shape (Sessions × rows) | `main` (`VERIFY-COST`, ms) | `MOE-WIDE-COMPACT` (ms) | Saving (ms) | `VERIFY-COST` projected saving |
|---|---:|---:|---:|---:|
| 1×1 | 44.33 | **44.18** | +0.15 | 0.00 |
| 1×2 | 118.97 | **48.90** | **70.07** | 69.20 |
| 1×4 | 123.50 | **58.61** | **64.89** (97.2 % of ref; bound ≥ 80 %) | 66.77 |
| 2×4 | 132.20 | **74.67** | **57.53** | 56.93 |
| 4×4 | 144.57 | **103.71** | **40.86** | 41.04 |

### Regression, trace region, and open time

| Check | `main` (`d1b58819`) | `MOE-WIDE-COMPACT` | Verdict |
|---|---:|---:|---|
| `ttiom-eval speed` (8k, 1 Session, `--cap-gib 48`) decode tok/s | 22.64 | **22.65** (+0.04 %) | Pass (within 2 %) |
| `ttiom-eval speed` prefill tok/s | 1,862.1 | **1,863.9** (+0.10 %) | Pass (within 2 %) |
| `ttiom-eval speed` greedy tokens | 257 | **257 / 257 identical** | Pass |
| `ttiom-eval abba --kind batch-speed` (32 Sessions, 2 rounds, `--cap-gib 48`, `load1 0.83 → 2.11`) | 192.86–194.31 tok/s | **247.23–248.88 tok/s** (**+28.07 %**, noise 0.37 %) | Pass (bound ≥ −0.5 %; layers with ≤ 128 distinct slots hit `G = 128`) |
| Trace captures (`qwen4_layers_full`, 1 Session / `qwen4_moe_wide_compact`, 4 Sessions) | 121 (`97.9 MB` / `93.4 MiB`, region `160 MiB`) | **281 (`175,243,264 B` / `167.1 MiB`; 4 Sessions `175,251,456 B`)**, region **`256 MiB`** (`1.5 × = 250.7 MiB`, room left `88.9 MiB`) | Pass |
| Open time (`ttiom-eval speed`, engine start to `dense traces` done) | 8.65 s (capture 1.14 s) | **9.01 s** (capture 1.43 s; **+0.36 s** for 160 extra captures) | Recorded |

## Pre-Epic decode baseline (`015-QW4-PERF/REBASELINE`)

Measured 2026-12-17 on quiet `ttb1` (`ttiom.qw4` `85a1d0bb`, clean RelWithDebInfo, `tt-metalium` `0.81.0~dev20261013+1144.e2c005851b`, portable MXFP4 GGUF `/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf`). Full record, commands, speed tables (`S1–S4`, `U1–U2`, `N1–N2`), `tt-smi` snapshots, and `PROF-KB-DEVICE` excerpts: `docs/perf/exp/261217-REBASELINE.md` and `docs/BENCHMARKS.md` § Decode baseline.

### Stage breakdown across depth (`P0–P3`, `segment_profile_qwen4` + `stage_table`)

Every run completed under 1,350 s (`P0` 126 s, `P1` 104 s, `P2` 276 s, `P3` 487 s profiled) with 0 dropped markers, 0 unknown/unattributed ops, and exact group-to-total sum (`0.0000 %` delta).

| Group | Ops | Dec-14 pack (P=0) | P0 (GGUF, P=0) | P1 (8K) | P2 (256K) | P3 (512K) | Δ (8K → 512K) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **GR** | 1,520 | 13.829 (31.5 %) | 14.068 (31.0 %) | **14.066** (30.6 %) | **14.069** (28.5 %) | **14.068** (26.5 %) | +0.002 ms |
| **MoE** | 1,320 | 12.462 (28.4 %) | 12.454 (27.5 %) | **12.475** (27.1 %) | **12.454** (25.2 %) | **12.466** (23.5 %) | −0.009 ms |
| **GDN** | 420 | 7.772 (17.7 %) | 8.017 (17.7 %) | **8.018** (17.4 %) | **8.017** (16.2 %) | **8.018** (15.1 %) | 0.000 ms |
| **QSA** | 1,210 | 6.039 (13.7 %) | 6.448 (14.2 %) | **7.125** (15.5 %) | **10.561** (21.4 %) | **14.135** (26.7 %) | **+7.010 ms** |
| **head** | 17 (13*) | 2.061 (4.7 %) | 2.523 (5.6 %) | **2.524** (5.5 %) | **2.520** (5.1 %) | **2.521** (4.8 %) | −0.003 ms |
| **other** | 215 | 1.782 (4.1 %) | 1.825 (4.0 %) | **1.824** (4.0 %) | **1.821** (3.7 %) | **1.822** (3.4 %) | −0.002 ms |
| **Σ device + Σ gap** | **4,702** (4,698*) | **43.943 ms** | **45.334 ms** | **46.033 ms** | **49.442 ms** | **53.029 ms** | **+6.996 ms** |
| **Profiled step wall** | — | 44.12 ms | 45.517 ms | 46.232 ms | 49.637 ms | 53.222 ms | +6.990 ms |
| **Profiler-off step wall** | — | 41.96 ms | 43.378 ms | **44.124 ms** | **48.145 ms** | **51.752 ms** | **+7.628 ms** |
| **Ops < 10 µs** | — | 3,666 (15.44 ms) | 3,663 (15.40 ms) | 3,657 (15.43 ms) | 3,651 (15.35 ms) | 3,657 (15.43 ms) | — |

- **P0 vs Dec-14 (`+1.391 ms`, `+4 ops`):** `head` adds `+4` ops (`13 → 17`) and `+0.462 ms` because the portable GGUF keeps `lm_head` in BF16 (7 chunks vs legacy pack's 5 BFP8_b chunks); BF16 dense weights in `QSA` (`+0.409 ms`), `GDN` (`+0.245 ms`), and `GR` (`+0.239 ms`) account for the rest, while `MoE` (`12.454` vs `12.462 ms`) is unchanged.
- **Depth scaling (8K → 512K):** All non-QSA groups stay flat within `0.01 ms`; QSA grows linearly by `+7.010 ms` (`15.5 %` at 8K → `21.4 %` at 256K → `26.7 %` #1 at 512K, overtaking GR).
- **Per-step counters & 512K headroom (`S1–S4`):** `replays` 81.00, `readbacks` 41.00 (`200.0 KiB`), `writes` 93.57–93.75 (`1,290.0 KiB`), `resident_layers` 40.00, `resident_experts` 10,240, 0 Cold picks; `device_memory.free_dram` is `7,745.0 MiB` at 128K (`S1`), `6,278.4 MiB` at 256K (`S2`), and **`3,345.0 MiB` (`3.51 GB`)** contiguous at 512K (`S3`/`S4`).

## Batched `StepTables` H2D writes (`015-QW4-PERF/OVERLAP/STEP-TABLES-BATCH`)

`StepTables` (`src/model/dense/step_tables.{hpp,cpp}`) backs batched `UINT32` `ROW_MAJOR` tables with one pre-allocated DRAM-interleaved slab (`MeshBuffer`) and exposes each table as a fixed-address non-owning view, collapsing all active host-written tables into 1 contiguous `ttnn::copy_to_device` per `write()` call (0 when unchanged; `dpos.counter` stays unbatched so `run_dpos` is never clobbered).

Measured 2026-12-24 on `ttb1` (MXFP4 GGUF `/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf` and `qwen4-35b-a3b-mxfp4-mtp.gguf`):

| Path | Before (H2D writes / call or step) | After (H2D writes / call or step) | Source |
|:--|--:|--:|:--|
| `Program::write_tables` decode (`R = 32`, `M_live = 1` & `4`) | 15–16 | **1** | `qwen4_gr` (`test_gr.cpp`) |
| `Program::write_tables` prefill chunk (`R = 512`) | 15–17 | **1** | `qwen4_gr` (`test_gr.cpp`) |
| Engine decode `perf_writes.p` (`--spec 0`, 255 / 511 steps) | ~11.9 | **1.008 / 1.004** (1 steady-state + 2 one-time DPOS seeds) | `ttiom-eval repro`, `spec-identity` (`spec0`) |
| Engine decode `perf_writes.p` (`--spec 3`, 180–263 verify cycles) | ~14–17 (~12–15 backbone `StepTables::write` + 2 `eligibility[40]` writes) | **3.00** (1 batched backbone `StepTables::write` + 2 `eligibility[40]` writes in `MoeStep::drafter_step_begin`) | `ttiom-eval spec-identity --spec 3` (`specK`) |
| Engine prefill `perf_writes.p` (steady-state chunk) | 15–17 | **1.00** | `ttiom-eval repro` (`r2`) |

## Portable GGUF dense streaming and stage sweep (`015-QW4-PERF/WEIGHTS/WEIGHTS-SWEEP`)

Measured `2026-12-24` on `ttb1` (`tt-metal` `e2c005851b`, primary MXFP4 GGUF `/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf`, `qwen4.kv_format=bfp8_b`, `--spec 0`, default toggles: `dense_stream=true`, `dense_reordered=false`, `dense_auto_bfp8=true`, `dense_q8_codes=false`, `dense_lossy=""`, `gr.fused=true`, `qsa.fused=true`, `gdn_fuse=proj,gates,norm`, `router.fused=true`, `shared_expert.layout=concurrent`, `moe.fast_path=true`, `engram_fused=true` on `main@b8528b4d` / `HEAD`; the `weights-sweep-r1` campaign ran on the pre-`ENGRAM-WIRE` branch baseline with separate `ple.key_proj`/`ple.value_proj`). Repeatable verifier: `uv run --project python python -m ttiom.perf.weights_sweep`.

### Standalone dense site inventory and sibling fusions

| Family / Site | Shape (`K×N`) | Default dispatch | Sibling fusion / Unfused fallback | Rotating `opbench` (legacy `today` → `dense_stream`) |
|:--|:--|:--|:--|:--|
| GDN `in_proj_qkv` | `2048×8192` | Fused (`ops::gdn_proj`, `gdn_fuse ∋ proj`) | Unfused (`gdn_fuse=""`): `dense_stream` Exact `BankOrder` | `77.2 µs` (`434.5 GB/s`) → `72.0 µs` (`466.0 GB/s` L1x) / `78.7 µs` (`426.3 GB/s`) |
| GDN `in_proj_z` | `2048×4096` | Fused (`ops::gdn_proj`, `gdn_fuse ∋ proj`) | Unfused (`gdn_fuse=""`): `dense_stream` Exact `BankOrder` | `41.6 µs` (`402.9 GB/s`) → `37.2 µs` (`451.2 GB/s` L1x) / `44.4 µs` (`377.6 GB/s`) |
| GDN `out_proj` | `4096×2048` | Standalone `dense_stream` Exact `BankOrder` (L1 `norm`) | `dense_stream=false`: legacy `ds::Linear` | `44.1 µs` (`380.5 GB/s`) → `43.9 µs` (`382.6 GB/s` `ds-w2`) |
| QSA `q_proj` | `2048×8192` | Fused (`ops::qsa_proj`, `qsa.fused=true`) | Unfused (`qsa.fused=false`): `dense_stream` (`dense_reordered=true`), else legacy | `90.0 µs` (`372.8 GB/s`) → `85.6 µs` (`392.2 GB/s` Reordered) |
| QSA `o_proj` | `4096×2048` | Standalone `dense_stream` Exact `BankOrder` | `dense_stream=false`: legacy `ds::Linear` | `53.1 µs` (`315.8 GB/s`) → `52.6 µs` (`318.8 GB/s` `ds-w2`) |
| GR `input_mix_weight_up` | `256×8192` | Fused (`ops::gr_up_mix`, `gr.fused=true`) | Unfused (`gr.fused=false`): `dense_stream` (`dense_reordered=true`), else legacy | `19.0 µs` (`220.8 GB/s`) → `17.2 µs` (`243.2 GB/s` Reordered) |
| Engram `ple.kv_proj` | `2048×10240` | Fused weight (`engram_fused=true`), legacy `Interleaved` (`dense_reordered=false` gate) | Opt-in `dense_reordered=true`: `dense_stream` Reordered `BankOrder`; replaces `ple.key_proj` + `ple.value_proj` | Covered by `ple.key_proj` + `ple.value_proj` (`engram_fused=true` joins K+V into one matmul + `ops::engram_add`) |
| Engram `ple.key_proj` | `2048×8192` | Unfused (`engram_fused=false`) legacy `Interleaved` (`dense_reordered=false` gate) | Opt-in `dense_reordered=true`: `dense_stream` Reordered `BankOrder` | `89.9 µs` (`373.4 GB/s`) → `80.4 µs` (`417.4 GB/s` Reordered) |
| Engram `ple.value_proj` | `2048×2048` | Unfused (`engram_fused=false`) legacy `Interleaved` (`dense_reordered=false` gate) | Opt-in `dense_reordered=true`: `dense_stream` Reordered `BankOrder` | `39.6 µs` (`212.1 GB/s`) → `30.1 µs` (`279.0 GB/s` Reordered) |
| Drafter `mtp.fc_embedding`, `mtp.fc_hidden` | `2048×2048` | Legacy `Interleaved` (`dense_reordered=false` gate, when `hc` in `qwen4.fp32`) | Opt-in `dense_reordered=true`: `dense_stream` Reordered `BankOrder` | Covered by `qwen4_drafter_stage` (`reordered_only = true` in `dense_stream_table.hpp`) |
| Shared Expert (`gate`/`up`/`down`) | `2048×512` / `512×2048` | Fused (`ops::expert_down_with_shared` / `expert_shared`) | `shared_expert.layout=off`: legacy `WidthSharded` | — (fused with Hot Experts in `device_b`) |
| LM Head (`lm_head.weight`) | `2048×248320` | Fused (`ops::head_topk`, 1 op) | — | `2,400.9 µs` (`423.6 GB/s`) |

Every rotating `opbench` site matches or beats legacy `today` (zero regressions), and all wide sites (`gdn_qkv`, `gdn_z`, `gdn_out`, `qsa_q`, `ple_key`, `lm_head`) exceed **`380 GB/s`** useful DRAM bandwidth (`382.6–466.0 GB/s`).

### 8K `segment_profile_qwen4` vs `REBASELINE` (`P1`)

Measured on `ttb1` (`build/test/perf/test_segment_profile --tracy --model "$TTIOM_MODEL" --mode step --segments all --context 131072 --position 8192 --position-fill jump --qsa-fused`, raw run `ttb1:/v/data1/ttiom/eval/weights-sweep-r1/stage-8k-def`):

| Group | `REBASELINE` Ops | `REBASELINE` 8K ms | `WEIGHTS-SWEEP` Ops | `WEIGHTS-SWEEP` Device + Gap ms | Total ms (Share) | Δ vs `REBASELINE` |
|:--|--:|--:|--:|--:|--:|--:|
| **GR** | 1,520 | 14.066 | 242 | 3.461 + 0.324 | **3.785** (17.2 %) | **−73.1 %** |
| **MoE** | 1,320 | 12.475 | 160 | 4.754 + 0.568 | **5.322** (24.2 %) | **−57.3 %** |
| **GDN** | 420 | 8.018 | 90 | 5.744 + 0.535 | **6.279** (28.5 %) | **−21.7 %** |
| **QSA** | 1,210 | 7.125 | 80 | 3.484 + 0.465 | **3.949** (17.9 %) | **−44.6 %** |
| **head** | 17 | 2.524 | 1 | 2.129 + 0.016 | **2.146** (9.7 %) | **−15.0 %** |
| **other** | 215 | 1.824 | 52 | 0.512 + 0.032 | **0.545** (2.5 %) | **−70.1 %** |
| **Total (`Σ device + Σ gap`)** | **4,702** | **46.033** | **625** | **20.084 + 1.941** | **22.025** | **−52.2 %** |

- **Summed wide stages (`GR + GDN + QSA + head`):** `31.733 ms → 16.159 ms` (**−49.1 %**, well beyond the −20 % target; `GDN + QSA` alone `15.143 ms → 10.228 ms`, **−32.5 %**). Profiled step wall median: **`22.269 ms`** (best `22.247 ms`, 0 dropped markers).

## Default-on Numeric changes

Every Exact and Reordered optimization verified by `015-QW4-PERF/INTEGRATION/FINAL-BENCH-GATE` (`docs/perf/exp/261226-INTEGRATION.md`) is default-on (`qwen4.dense_reordered` stays `false` after causing `7/33` full Long Gate failures; `qwen4.qsa.topk_desc` stays `true`). Only two Numeric changes are enabled by default, both with explicit user sign-off:

| Toggle / Change | Default | Measured Gain | Accuracy Cost / Long Gate Verdict | User Sign-Off |
|:--|:--|:--|:--|:--|
| **`qwen4.dense_auto_bfp8`** (pre-quantized `Q6_K`/`Q5_K`/`Q4_K`/`MXFP4` GGUF dense → `bfp8_b`) | `true` | `−476.8 MB/tok` on `UD-Q4_K_XL`, `−1,341.9 MB/tok` on `UD-IQ4_XS` (no effect on BF16 dense) | Paired ΔKL and Δconf. top-1 within 95% CIs of same-file BF16 upload (`UD-Q4_K_XL` `+0.00030` KL / `−0.06 pp`, `UD-IQ4_XS` `+0.00284` KL / `+0.11 pp`) | Signed off 2026-12-16 (`docs/adr/015-qw4-perf.md`) |
| **`C3-GPTQ-v1` Card Profile** (primary Card File: `bfp4_b` GPTQ experts, `BF16` `shared_expert`, `bfp8_b` bulk dense `HiFi2` & `lm_head` `LoFi`) | Primary Card File | **`+44.4%`** at 8K vs portable MXFP4 (`75.00` vs `51.95 tok/s`); `2.02×` faster cold load (`7.70 s` vs `15.52 s`) | Approved cross-format bar (`set` KL `0.9468×`, `spans_all` KL `0.9727×`, `set` PPL `−1.851%`, needles `66/72` facts / `15/18` chains vs MXFP4 `53/72` & `9/18`). Verified **`33/33` PASS (`0.0` Δ)** on Full 500K Long Gate vs `6f1eb7b00447-725e5543` (`29080c2b`) | Signed off 2026-12-25 (`CARD-PRIMARY-SWITCH` Q1a+Q2a, `docs/adr/015-qw4-perf.md`) |

All other Numeric toggles remain runtime settings in `docs/engine.md` and stay **default-off**:
- `qwen4.gr.deferred_norm=false` — rejected (`−2.88%` decode slowdown, `9/33` full Long Gate failures, `docs/perf/exp/261218-GR-DEFERRED-NORM.md`).
- `qwen4.qsa.score_fp32=false` — opt-in (slower than BF16 scores, `28/33` full Long Gate, `docs/perf/exp/261221-QSA-SCORE-FP32.md`).
- `qwen4.head.shortlist_rescore="off"` — opt-in (`+2.78%` `bfp8` / `+3.75%` `bfp4` on portable MXFP4; N/A on `C3-GPTQ-v1`; `20/20` reduced Long Gate, no full 500K Long Gate).
- `qwen4.dense_lossy=""` / `qwen4.dense_lossy_fidelity=""` — rejected (`25/33` full Long Gate, `docs/perf/exp/261223-LOSSY-DENSE.md`).

## Round log and stop-rule status

### Round log (8K plain decode `--spec 0`, `ttb1`)

| Round / Milestone | Model | 8K Decode (tok/s) | 8K Profiler-Off Step Wall | Ops / Step | Gain vs Prior Round | Cumulative vs `REBASELINE` |
|:--|:--|--:|--:|--:|--:|--:|
| `REBASELINE` (`85a1d0bb`) | Portable MXFP4 | `22.64` | `44.124 ms` | `4,702` | — | — |
| Round 1: `CARD-PRIMARY-SWITCH` / `TIER2-PROFILE` (`fb4133f7`) | `C3-GPTQ-v1` | `56.87` | `17.369 ms` | `648` | **`+151.2%`** | `+151.2%` |
| Round 2: `FINAL-BENCH-GATE` (`29080c2b` / `d8df13e5`) | `C3-GPTQ-v1` (Tier 2) | `75.00` | `12.889 ms` | `457` | **`+31.9%`** | `+231.3%` |
| Round 2: `FINAL-BENCH-GATE` (`29080c2b` / `d8df13e5`) | Portable MXFP4 (Tier 1) | `51.95` | — | — | — | `+129.5%` |
| Round 3: `R3-INTEGRATION` (`475b8ea5`) | **`C3-GPTQ-v1`** (Tier 2) | **`77.81`** | **`12.430 ms`** | **`457`** | **`+3.75%`** | **`+243.7%`** |
| Round 3: `R3-INTEGRATION` (`475b8ea5`) | **Portable MXFP4** (Tier 1) | **`52.16`** | — | — | `+0.40%` | **`+130.4%`** |

### Final 8K & 256K stage table (`C3-GPTQ-v1`, `ttb1`, `475b8ea5`, 1 unified trace `U`, `--qsa-fused`)

| Stage / Group | Ops | 8K Device + Gap ms | 8K Total ms (Share) | 256K Total ms (Share) | Largest Remaining Op(s) |
|:--|--:|--:|--:|--:|:--|
| **GDN** (`gdn`) | 90 | `3.439 + 0.239` | **3.678** (29.1%) | **3.676** (27.6%) | `GdnProj` (`1.837 ms`), `GdnStep` (`1.175 ms` incl. `0.104 ms` gap), `gdn_out` (`0.666 ms`) |
| **MoE** (`moe_hot` + `router`) | 120 | `2.607 + 0.175` | **2.782** (22.0%) | **2.778** (20.9%) | `RouterProjTopkWithShared` (`1.151 ms` incl. `0.128 ms` gap), `Bfp4ExpertGateUp` (`0.999 ms`), `Bfp4ExpertDown` (`0.632 ms`) |
| **GR** (all 4 sites) | 162 | `2.561 + 0.156` | **2.717** (21.5%) | **2.724** (20.4%) | `GrRead` (`1.765 ms` incl. `0.104 ms` gap), `GrWriteNorm` (`0.931 ms`) |
| **QSA** (`qsa`) | 70 | `1.945 + 0.078` | **2.023** (16.0%) | **2.675** (20.1%) | `QsaAttentionGroups` (`0.611 ms`), `QsaProj` (`0.517 ms`), `QsaTopk` (`0.338 → 0.722 ms`), `QsaScan` (`→ 0.330 ms`) |
| **head** (`head`) | 1 | `1.267 + 0.000` | **1.267** (10.0%) | **1.275** (9.6%) | `HeadTopk` (`bfp8 LoFi`, near DRAM roofline `~426 GB/s`) |
| **other** (`engram, final_mix, embed, demb, dpos`) | 14 | `0.181 + 0.010` | **0.190** (1.5%) | **0.191** (1.4%) | `engram` (`0.123 ms`), `embed` (`0.029 ms`), `final_mix` (`0.021 ms`), `dpos` (`0.013 ms`), `demb` (`0.004 ms`) |
| **Total (`U` backbone, 1 trace)** | **457** | **`11.999 + 0.658`** | **`12.657`** | **`13.320`** | Profiler-off step wall: **`12.430 ms`** (8K) / **`13.093 ms`** (256K) |

### Stop-rule status

- **Hard targets:** Both mandatory hard target tiers hold — **Tier 1** portable MXFP4 `52.16 / 50.72 / 49.28 tok/s` (≥ `45 / 42 / 38 tok/s`) and **Tier 2** `C3-GPTQ-v1` `77.81 / 74.80 / 71.72 tok/s` (≥ `75 / 68 / 60 tok/s`) — so the stop rule applies.
- **Status: NOT YET MET.** The stop rule triggers only when the last two rounds each gained `< 1%` at 8K or the user explicitly stops the Epic. Round 3 gained **`+3.75%`** at 8K on `C3-GPTQ-v1` (`75.00 → 77.81 tok/s`, `≥ 1%`), so Round-4 follow-up candidates (`GdnProj`/`GdnStep`, `m_live > 4` MTP fast-path trace bound, `Router`/`MoE` gap & fusion, `GrRead`/`GrWriteNorm` adjacent fusion) are recorded in `docs/perf/exp/261228-R3-INTEGRATION.md` unless the user explicitly stops `015-QW4-PERF`.

