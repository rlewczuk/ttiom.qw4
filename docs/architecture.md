# ttiom architecture

The design of `ttiom` for Qwen4-35B-A3B on one p150a Blackhole card and a Ryzen 9 9950X, 128K default context (up to 1M native). It turns the engine architecture (`002-ENGINE`, extended by `005-SSD-STREAMING`, `006-CACHE`, `007-QWEN4-35B`) into the decisions the components build on: components and their boundaries (§ 1), threads and cores (§ 2), modes and per-layer data flow (§ 3), device memory (§ 4), the Expert Cache slots and Promotions (§ 5), Metal trace (§ 6), TTNN and custom ops (§ 7), multi-session batching and KV I/O (§ 8), the Placement Policy's inputs (§ 9), the three-tier expert hierarchy (§ 10), and Qwen4's per-layer stages, memory budget, and precision (§ 11). Terms are those of `GLOSSARY.md`. Decisions are recorded in `docs/adr/002-engine.md` and `docs/adr/007-qwen4-35b.md`.

Every decision below gives its reason and, where one existed, the alternative rejected. Numbers marked *(E<n>)* come from the device experiments listed under "Experiments"; the baseline tt-metal facts are from `ttiom/main`.

## 1. Components and boundaries

### 1.1 Components

One component per Sub-issue. "Calls" lists the components whose code it calls; every callee belongs to a Sub-issue it depends on, directly or transitively, in the Epic's Sub-issue table (`002-ENGINE/plan.md`). The only inversions are DENSE's two hooks, which MOE and ENGRAM implement and DENSE calls. DENSE's row uses the needs of DENSE's parts (`002-ENGINE/DENSE/spec.md` § Split), since DENSE itself lists only ARCH.

| Component (Sub-issue) | Namespace | Main classes and functions | Directories | Config keys | Owns | Calls |
|---|---|---|---|---|---|---|
| LOADER (`002-ENGINE/LOADER`) | `ttiom`, `ttiom::gguf`, `ttiom::io` | `ttiom::gguf::Reader`, `ttiom::ModelDir`, `DevicePack`, `CodedPack`, `EngramFile`, `ttiom::io::DirectReader`, `io::AlignedBuffer`, `TensixFormat`, `PackTensor` | `include/ttiom/loader/`, `src/loader/` | `model_dir` (ENGINE's key, read here) | the Model Directory's files and their checks, the packs' expert ranges, direct-I/O reads; no Host Variant is mapped or locked (§ 10.5) | — |
| TOKENIZER (`002-ENGINE/TOKENIZER`, `007-QWEN4-35B/TOKENIZER`) | `ttiom` | `ttiom::Tokenizer` (`qwen4` pre-tokenizer, tiktoken rule; `join_start`, the safe join bound, reached through `engine::Codec::join_start`), `Tokenizer::Decoder` | `include/ttiom/tokenizer.hpp`, `src/tokenizer/` | — | vocabulary, merges, special tokens | LOADER |
| HOSTEXP (`002-ENGINE/HOSTEXP`) | `ttiom::host` | `ttiom::host::ThreadPool`, `ColdPick`, `parse_cpu_list`; `HostForm`, `HostKernel`, `make_host_form` (§ 10.5) | `include/ttiom/host/`, `src/host/` | `host.*` | the Cold Expert pool and its CPUs; the Host-form seam and the MXFP4/BFP8_b CPU kernels over Host Cache slots | LOADER |
| DENSE (`002-ENGINE/DENSE`) | `ttiom::dense` | `ttiom::dense::LayerStack` (the Runtime) over Qwen4's `LayerRecipe` and `LayerProgram` (`src/model/dense/`, namespace `ttiom::model`), with `MoeHook` and `EngramHook`, `Hook`, `Context`, `Step`, `MoeInput`, `MoeDeviceInput`, `Sampling`, `Config`, `DeviceConfig`, `open_device`, `move_other_threads` | `include/ttiom/dense/`, `src/dense/`, `src/model/dense/` | `context_length`, `prefill.chunk_tokens`, `device.*` (ENGINE's keys, read here) | device open (§ 1.3), the dense weights, the KV/recurrent state, the step's device work and its traces, the MoE hook and Engram hook interfaces, sampling | LOADER; MOE and ENGRAM through the hooks |
| POLICY (`002-ENGINE/POLICY`) | `ttiom::placement` | `ttiom::placement::Policy`, `StrataPolicy`, `StaticPolicy`, `TieredPolicy`, `UsageProfile`, `TraceRecorder`, `TraceReader`, `Config`, `make_policy` | `include/ttiom/placement/`, `src/placement/` | `placement.*` | Promotion and Eviction decisions, slot counts, the Usage Profile files, the routing trace | — |
| CACHE (`002-ENGINE/CACHE`) | `ttiom` | `ttiom::ExpertCache`, `ExpertCacheConfig`, `SlotTensors` | `include/ttiom/cache/`, `src/cache/` | `cache.*` | the Expert Cache allocation (the last device allocation), residency, the Promotion pipeline and its one thread, whose source is the reader's parts or a pinned Host Cache copy (§ 5.3), CQ1 | LOADER, POLICY (types only); READER (§ 10.4) |
| DEVEXP (`002-ENGINE/DEVEXP`) | `ttiom` | `ttiom::HotExpertFfn`, `HotPick` (§ 5.4) | `include/ttiom/devexp/`, `src/devexp/` | — | the Hot Expert FFN op and its buffers | CACHE (`SlotTensors`), MXFP4-MATMUL, BFP8-SLOT-MATMUL |
| MXFP4-MATMUL (`004-IQUANTS/OP-MXFP4-MATMUL`) | `ttiom::ops` | `ttiom::ops::mxfp4_matmul`, `Mxfp4Mode` (= `SlotMode`) | `include/ttiom/ops/mxfp4_matmul.hpp`, `src/ops/mxfp4_matmul/` | — | the Coded Form decode-and-matmul op and its kernels | — |
| BFP8-SLOT-MATMUL (`007-QWEN4-35B/OP-BFP8-SLOT-MATMUL`) | `ttiom::ops` | `ttiom::ops::bfp8_slot_matmul`, `SlotMode` | `include/ttiom/ops/bfp8_slot_matmul.hpp`, `include/ttiom/ops/slot_mode.hpp`, `src/ops/bfp8_slot_matmul/` | — | the BFP8_b slot matmul op (the 8-bit run's Hot kernel) and its kernels | — |
| GDN-STEP (`007-QWEN4-35B/OP-GDN-STEP`) | `ttiom::ops` | `ttiom::ops::gdn_step` | `include/ttiom/ops/gdn_step.hpp`, `src/ops/gdn_step/` | — | fused recurrent GDN conv + L2 norm + delta-rule step for 32-row parts | — |
| QSA-ATTENTION (`007-QWEN4-35B/OP-QSA-ATTENTION`) | `ttiom::ops` | `ttiom::ops::qsa_attention` | `include/ttiom/ops/qsa_attention.hpp`, `src/ops/qsa_attention/` | — | QSA sparse GQA attention (BFP8_b/bf16 KV, deterministic tree combine) | — |
| QSA-INDEX-LIST (`007-QWEN4-35B/OP-QSA-INDEX-LIST`) | `ttiom::ops` | `ttiom::ops::qsa_index_list` | `include/ttiom/ops/qsa_index_list.hpp`, `src/ops/qsa_index_list/` | — | QSA's KV row list from the chosen blocks and its kernel | — |
| TILE-ROW-READ (`007-QWEN4-35B/QWEN-PERF/FIXES/OP-TILE-ROW-READ`) | `ttiom::ops` | `ttiom::ops::read_tile_rows` | `include/ttiom/ops/tile_row_read.hpp`, `src/ops/tile_row_read/` | — | TILE rows into ROW_MAJOR rows by a row table, its kernel | — |
| UNTILIZE-ROW-SCATTER (`007-QWEN4-35B/QWEN-PERF/FIXES/OP-UNTILIZE-ROW-SCATTER`) | `ttiom::ops` | `ttiom::ops::untilize_row_scatter` | `include/ttiom/ops/untilize_row_scatter.hpp`, `src/ops/untilize_row_scatter/` | — | row-parallel fused `pack_untilize` + row-scatter for prefill MoE `y` into `yall`, its kernels | — |
| MOE (`002-ENGINE/MOE`) | `ttiom` | `ttiom::MoeStep` (implements `MoeHook`), `MoeOptions` | `include/ttiom/moe/`, `src/moe/` | `reproducible`, `prefill.stream_slots` (ENGINE's keys, read here); `moe.*` | the Hot/Host/Offline split and the miss path (§ 10.6), the combine order, swap ticks, the `ExpertCache`, `HostCache` and `Policy` instances (the `HostForm` and the `Reader` are ENGINE's, passed in) | DENSE (hook types), POLICY, CACHE, DEVEXP, HOSTEXP; HOST-CACHE, READER (§ 10) |
| ENGRAM (`002-ENGINE/ENGRAM`) | `ttiom::engram` | `ttiom::engram::EngramStage` (implements `EngramHook`), `Hasher`, `SessionHashers`, `RowReader`, `Config`, `Timings`, Qwen4 `HashPolicy` and `RowFormat` (`src/engram/hash_policy.cpp`) | `include/ttiom/engram/`, `src/engram/` | `engram.*` | n-gram hashing, Engram row reads and their threads, the rows' device staging (device add is `src/model/dense/engram_add.cpp`) | LOADER, DENSE (hook types) |
| ENGINE (`002-ENGINE/ENGINE`) | `ttiom::engine` | `ttiom::engine::Backend`, `DeviceBackend`, `FakeBackend`, `Engine`, `Config`, `Codec`, `MemoryLedger` (§ 10.8), the hardware-defaults table (§ 10.9); `src/model/model.cpp`, `src/chat/format.cpp`; `app/main.cpp` | `include/ttiom/engine/`, `src/engine/`, `src/model/`, `src/chat/`, `app/` | ENGINE's own keys (`model_dir`, `context_length`, `reproducible`, `step_timeout_ms`, `device.*`, `prefill.*`, `memory.*`, `threads.*`, `log.*`, `qwen4.*`) and the key table | the MeshDevice handle, the step thread (main thread) and its loop, startup order, config keys, Usage Profile saves, the step timeout and failure path; the `HostForm` and `Reader` instances, made at startup before the device opens and passed to MOE (§ 10) | TOKENIZER, MOE, ENGRAM, DENSE (`open_device`, `move_other_threads`); through them POLICY, CACHE, HOSTEXP, LOADER; HOSTEXP (`make_host_form`), READER and POLICY (`host_classes`) at startup (§ 10) |

**Three-tier rows** (`005-SSD-STREAMING`, § 10). One row per Sub-issue of `.cswd/issues/005-SSD-STREAMING/plan.md` § Sub-issues and per part of HOST-TIER's § Split. A Sub-issue that extends a component of the table above names it and keeps its namespace and directories, so only READER and HOST-CACHE add header directories. Every callee belongs to a Sub-issue the caller depends on, directly or transitively, HOST-TIER's parts counting as HOST-TIER and ordered by HOST-TIER's § Split; the components of `002-ENGINE` and `004-IQUANTS` are done. Canceled Sub-issues have no row (§ 10.1, Not built).

| Sub-issue (component) | Namespace | Main classes and functions | Directories | Config keys | Owns | Calls |
|---|---|---|---|---|---|---|
| HOST-TIER/READER (READER; extends ENGINE) | `ttiom::reader` | `Reader`, `ReaderFiles`, `ReaderStats`, `ReadRequest`, `ReadResult`, `ReaderConfig`, `Priority`, `ByteClass`, `Pack`, `parse_depth` | `include/ttiom/reader/`, `src/reader/`; `src/engine/` | `reader.cpus`, `reader.depth`, `reader.part_kib`, `reader.engram_drive_depth`; `engram.cpus`' default (the service CPUs) | the drive pools, their priorities, parts, join, cancel, counters and measured rates (§ 10.4); ENGINE's startup step `reader`, which makes the `Reader` | LOADER |
| HOST-TIER/READER-CALIBRATION (extends READER, ENGINE) | `ttiom::reader::calibration` (internal) | the command `ttiom --calibrate-reader`; `sweep`, `choose`, `interpolate`, `drive_key`, `read_file`, `write_entry`, `run`; `Reader::record_latency_ms` | `src/reader/calibration.{hpp,cpp}`, `src/reader/reader.cpp`, `app/main.cpp` | — | the sweep, the choice rule, `.ttiom-reader-calibration.json` and its use by the `Reader` (§ 10.4, `docs/engine.md` § Reader calibration) | READER (whole disks), LOADER |
| HOST-TIER/PROMOTION-READS (extends CACHE, LOADER, MOE, ENGINE) | `ttiom::cache`, `ttiom` | the asynchronous `cache::ExpertReader` (`submit`, `wait`, `cancel`), `make_reader_expert_reader`; `ChecksumStream` | `include/ttiom/cache/slot_writer.hpp`, `src/cache/`, `include/ttiom/loader/checksum.hpp`, `src/moe/adapters.cpp`, `src/engine/` | `reader.part_kib`, `reader.cpus` (read here); retires five `cache.*` keys (§ 10.9) | CACHE's Promotion reads through the `Reader` at Promotion priority, its one thread and 4 staging buffers (decision 8, § 5.3) | READER, LOADER |
| HOST-TIER/REPLICAS (READER; extends ENGINE, CONVERT) | `ttiom::reader` | `Replicas`, `Copy`; ENGINE's `path_list` key kind; `ttiom-convert verify --replica` | `include/ttiom/reader/replicas.hpp`, `src/reader/`; `src/engine/config.cpp`; `python/src/ttiom/convert/verify.py` | `reader.replica_dirs`, `reader.replica_choice` | the Replica check, the copy choice, the per-drive reports, the shared-link flags and CACHE's upload signal (`ExpertCacheConfig::upload` → `Reader::uploading`) | READER, LOADER, CACHE |
| HOST-TIER/MEM-LEDGER (extends ENGINE) | `ttiom::engine`; `ttiom::placement` | `engine::MemoryLedger`, `split_memory`, `resolve_cap`, `ledger_inputs`; `placement::HostClass`, `HostBudget`, `host_classes`, `host_rank`, `profile_heat` | `src/engine/memory_ledger.{hpp,cpp}`, `src/engine/device_backend.cpp`; `include/ttiom/placement/policy.hpp`, `src/placement/host_classes.cpp` | `memory.cap_mib` | the cap, the ledger and its print, the startup step `memory` (§ 10.8) | POLICY |
| HOST-TIER/HOST-CACHE (HOST-CACHE) | `ttiom` | `HostCache`, `HostCacheConfig`, `HostSlot`, `HostReads` | `include/ttiom/hostcache/`, `src/hostcache/` | `memory.lock_host_variants` (ENGINE's key, read here) | the region, map, states, flags and reserve, demand reads, and the Policy's Host Cache decisions at the tick (§ 10.3) | READER, POLICY (types) |
| HOST-TIER/HOST-FILL (extends HOST-CACHE) | `ttiom` | `HostCache::start_fill`, `wait_fill`, `HostCacheLoadReport`, `HostCacheConfig::fill_cpus` | `include/ttiom/hostcache/`, `src/hostcache/` | — | the fill, its thread and the claim (§ 10.3 § Fill) | READER |
| HOST-TIER/HOST-FORM (extends HOSTEXP, MOE's adapter) | `ttiom::host` | `HostForm`, `HostKernel`, `WaveReads`, `make_host_form`; the ordered sweep; `moe::make_cold_seam` | `include/ttiom/host/host_form.hpp`, `src/host/`, `src/moe/adapters.cpp` | — | the seam, the Host Forms on Coded Pack records, the ordered sweep and its landed gating (§ 10.5) | LOADER, READER |
| HOST-TIER/HOST-CUTOVER (extends ENGINE, MOE, LOADER, HOSTEXP, EVAL) | `ttiom`, `ttiom::moe`, `ttiom::engine` | `moe::HostSeam` (`find`, `state`, `failed`, `landed`, `demand`, `set_hot`, `commit`, `set_heat`, `start_fill`, `offset`), `Backend::make_host`, `moe::default_fill`; `engine::open_host_form`; `Notices::host_cache_loaded`; `ModelShape` (`ModelFiles::shape`, checked by `ModelDir::open`) | `src/moe/`, `src/engine/`, `src/loader/`, `python/src/ttiom/{client,eval}/` | `memory.lock_host_variants` (wired to `HostCacheConfig::lock`) | the engine on Host Cache slots: startup steps `host_form` and `memory`'s real inputs, the Host Cache in `MoeStep::prepare`, the default fill and heat copy, joins of loading picks, the duplicate flag, the event `host_cache_loaded` and `ttiom-eval`'s wait for it | HOST-FORM, HOST-CACHE, HOST-FILL, MEM-LEDGER, READER |
| HOST-TIER/OFFLINE-MISS (extends MOE, ENGINE; three parts: LEASES, WAVES, ENGINE-CAPS) | `ttiom`, `ttiom::moe`, `ttiom::engine` | the three-way split, the skip hook, leases, demand reads, waves (`src/moe/waves.{hpp,cpp}`); the rest of `moe::HostSeam` (`touch`, `lease`, `wave_read`, `end_waves`, `transients`, `check`, `apply`; HOST-CUTOVER started it) and `moe::ReaderSeam` (`Backend::make_reader`); `placement::Tier`, `LayerStep::tiers`; `MoeOptions::host_fill`; `MoeCounters::host_picks`/`offline_picks`, `perf::Totals`' stall and demand counts, `engine::Counters`' and `Picks`' fields | `src/moe/`, `include/ttiom/placement/policy.hpp`, `include/ttiom/perf/breakdown.hpp`, `src/engine/` | `moe.host_fill` (the first `moe.*` key) | the miss path and its counters (§ 10.6), in `final.stats` and `timings.breakdown` (`docs/engine.md` § Request statistics); lifted HOST-CUTOVER's interim cap | HOST-CACHE, READER, HOSTEXP |
| HOST-TIER/MXFP4-FFN (extends HOSTEXP) | `ttiom::host` | the MXFP4 form and its K-BF16 kernel: `detail::make_mxfp4_form`, `make_mxfp4_kernel`, `mxfp4::rows_dot`; the shared `detail::PickTable` | `src/host/mxfp4_form.{hpp,cpp}`, `src/host/mxfp4_kernels.{hpp,cpp}`, `src/host/host_form.cpp` | — | the MXFP4 Host Form over Coded Pack regions and its CPU check (§ 10.5) | LOADER |
| HOST-TIER/MXFP4-KERNEL (extends HOSTEXP, ENGINE) | `ttiom::host`, `ttiom::engine` | the engine in MXFP4 mode: `DeviceParams::host_form`, `open_host_form(dir, kind)`, `LedgerInputs::copies_feed_promotions`; leased demand reads mark step progress (`MoeStep::wait_cold`) | `src/engine/`, `src/moe/moe_step.cpp` | `host.form` | the form choice at startup (one MXFP4 kernel, MXFP4-FFN's K-BF16, no activation key) and the MXFP4 ledger inputs (§ 10.5, § 10.8) | HOST-TIER/MXFP4-FFN |
| HOST-TIER/PROMOTE-FROM-RAM (extends CACHE, MOE) | `ttiom` | `cache::HostCopy`, `ExpertCache::apply(decisions, copies)` with pinned Host copies, `MoeOptions::promotion_result` | `src/cache/`, `src/moe/` | — | Promotions uploaded from a Host Cache copy (§ 5.3) | READER, HOST-CACHE |
| POLICY-IFACE (extends POLICY, MOE) | `ttiom::placement`, `ttiom` | the types of § 10.2; `static` and `strata` in three tiers; trace 2.1 | `include/ttiom/placement/`, `src/placement/`, `src/moe/`, `test/placement/sweep.{hpp,cpp}` | — | the Host Cache's decisions at the tick, the fill order, Reproducible Mode's fill wait | HOST-CACHE, READER, CACHE, POLICY |
| TRACE-REPLAY (extends POLICY's tests) | `ttiom::placement::sweep` | `sweep::replay`, `placement_sweep`, the oracle's Host Cache emulation | `test/placement/`, `test/data/placement/` | the replay's grid keys `host.bytes`, `host.form`, `host.reserve_floor` (not engine keys) | three-tier replay, felt wait, gate-mass share | POLICY |
| POLICY-TIERED (extends POLICY) | `ttiom::placement` | `TieredPolicy`, `TieredConfig`; `TieredOracle` | `include/ttiom/placement/`, `src/placement/tiered_policy.cpp`, `test/placement/` | `placement.policy` `tiered`, `placement.tiered.*` | the `tiered` decisions | POLICY |
| PREFILL-STREAM (extends MOE) | `ttiom` | the chunk-step stream path | `src/moe/`, `src/host/`, `src/cache/` | `prefill.stream_slots` (ENGINE's key, read by MOE) | stream slots and their counters (§ 10.7) | HOST-CACHE, READER, HOSTEXP |
| PREFILL-WINDOW (extends ENGINE) | `ttiom::engine` | the chunk size per chunk turn | `src/engine/scheduler.{hpp,cpp}`, `src/engine/config.cpp` | `prefill.shared_chunk_tokens`; `prefill.stream_slots`' "auto" rule | chunk growth | MOE |
| LAYER-MAJOR-SWEEP (extends DENSE, MOE, ENGINE) | `ttiom::dense`, `ttiom`, `ttiom::engine` | the Prefill Sweep: `dense::Config::sweep_tokens`, the layer-major chunk loop, MoE `cold_sum`; the scheduler's sweep turn; the ledger's `prefill_sweep` entry | `src/dense/`, `src/moe/moe_step.cpp`, `src/engine/` | `prefill.sweep_tokens` | the sweep's per-chunk tensor sets and host buffers (§§ 3.2, 4.4, 10.7, 10.8) | MOE, HOST-CACHE, READER |
| BATCH-STREAM (extends MOE, ENGINE) | `ttiom`, `ttiom::engine` | union reads and waves at 32 rows, per-row tiers, the alternation under streaming | `src/moe/moe_step.cpp`, `src/engine/scheduler.hpp`, `src/engine/engine.cpp`, `python/src/ttiom/eval/batch.py` | — | per-Session tier and stall counters | HOST-CACHE, POLICY |
| OFFLINE-SKIP (extends MOE, DENSE; EVAL) | `ttiom`; Python `ttiom.eval` | the skip rule and substitution | `src/moe/skip.{hpp,cpp}`, `src/dense/routing.{hpp,cpp}`, `python/src/ttiom/eval/` | `moe.skip.*` | skip sets, teacher-forced NLL | DENSE |
| BENCH-HARNESS (EVAL) | Python `ttiom.eval` | the cgroup runner, matrix driver, A-B-B-A runner, report tables | `python/src/ttiom/eval/`, `python/src/ttiom/client/` | — (sets the engine's keys) | the benchmark tools | ENGINE (through `ttiom.client`) |

**Codebase layout.** DENSE holds the shared runtime (`dense::LayerStack`, traces, loops, and hook phases) in `src/dense/`, and Qwen4's layer recipe, stages, KV layout, and step tables in `src/model/dense/`; Qwen4's model descriptor, KV policy, and reach rule live in `src/model/`, and its chat format in `src/chat/`.

**Decision 20: three-tier code goes into the components it extends, with two new ones.** *Why:* the reader and the Host Cache are new objects with their own headers; everything else (the forms, the miss path, the ledger, the policies) extends a component whose seam it changes, so its tests stay where that component's are. *Rejected:* one new component per Sub-issue (a header directory per Sub-issue, and the seams of MOE and HOSTEXP split across them).

- **Names.** LOADER's headers go in `include/ttiom/loader/` (`gguf.hpp`, `io.hpp`, `model_dir.hpp`, `device_pack.hpp`, `coded_pack.hpp`, `engram_file.hpp`, `checksum.hpp`, `error.hpp`), so no two components share a header directory. `TOKENIZER` keeps `include/ttiom/tokenizer.hpp`.
- **Config key prefixes** are the owners' (`002-ENGINE/plan.md` decision 19): `placement.*` POLICY, `cache.*` CACHE, `host.*` HOSTEXP, `engram.*` ENGRAM, `reader.*` READER, `moe.*` MOE (§ 10.9), and everything else ENGINE (`qwen4.*` included). New keys are listed in `docs/engine.md`.
- **Hooks.** DENSE defines `MoeHook` and `EngramHook`; MOE and ENGRAM implement them. Each hook's per-layer work is split into host phases and device phases, so that DENSE can capture the device phases in its traced segments (§ 1.5). The data crossing them:
  - MoE host phases `route` and `cold` take `MoeInput`: `picks` (rows × k int32), `weights` (rows × k fp32) and `x_host()` (rows × dim), all host data. MoE device phases `hot` and `combine` take `MoeDeviceInput`: `x` `[1,1,R,dim]` bf16 TILE, and for `combine` the output `out` `[1,1,R,dim]` fp32 TILE. R is 32 or the chunk rows; for Qwen4 `MoeShape` is `k = 8`, `dim = 2,048`, `inter = 512`.
  - Engram host phase `upload(step, layer)` writes the layer's rows into a staging tensor before layer `1`. The device term that reads them is a stage of the layer recipe (`src/model/dense/engram_add.cpp`), since it has per-Session state (`EngramHistory`).

### 1.2 Shared things and their owners

| Thing | Owner | Rule |
|---|---|---|
| MeshDevice | ENGINE holds it; DENSE opens it (`dense::open_device`) | Opened first and closed last by `DeviceBackend`, so every tensor (dense, KV, Engram, slots) is freed before the device closes. Everyone else gets a `ttnn::MeshDevice&` through `Context` or `LayerStack::device()`. |
| CQ0 (compute queue) | the step thread | Only the step thread enqueues on CQ0: DENSE's work, the hooks' device phases and the host phases' writes (§ 1.5). |
| CQ1 (Promotion queue) | CACHE's thread | Only Promotion writes and the device-side event waits that order them. Nothing on CQ1 is recorded to the host, so CQ1's completion-queue reader never polls (§§ 2, 5.3). |
| The MeshDevice's API mutex | tt-metal: one per MeshDevice, taken by every call on either queue | Shared by the step thread and CACHE's thread on the host, so CACHE's thread calls tt-metal only while the write gate is open (§ 2). |
| Host Cache map, free slots and slot states | HOST-CACHE; changed on the Step Thread only: at startup (`start_fill`), at `MoeStep::begin` (`commit`), in `route` (`touch`, leases, stream slots), in `cold` after the wait (`end_waves`) and at the tick (`apply`) | The fill thread only submits reads into the slots `start_fill` assigned; reader threads only set landed marks; CPU jobs read them (§ 10.3). |
| Drive pools and their queues | READER | Every O_DIRECT expert read goes through them, in priority order (§ 10.4). |
| Write gate (`ExpertCache::pause_writes`, `resume_writes`) | CACHE; MOE closes and opens it on the step thread | Open only where the step thread makes no device call that the device waits for: around each layer's Cold Experts and from a step's `end` to the next `begin` (§ 2). |
| Device allocation | DENSE, then ENGRAM, then MOE (CACHE last) | All in `LayerStack::open` and the hooks' `prepare()`, in that order; nothing inside a step (§ 4.3). |
| The step loop | ENGINE | One request at a time (up to `sessions` with BATCH, § 8.1.3); `Backend::prefill`, `window`, `sample` on the step thread. |
| Config keys | ENGINE | One registry; the owners parse their own sections (`placement::parse_config`, `ExpertCacheConfig`, `engram::Config`, `host::ThreadPoolOptions`). |
| Usage Profile files | POLICY | `UsageProfile::save()` called by ENGINE after each step boundary at which a request that reached the backend ended, and at exit (`docs/engine.md` § Startup). |
| Step timeout and failure path | ENGINE | The watchdog times each step; a tt-metal error or timeout ends the request with `error`, writes `fatal` and exits non-zero (`002-ENGINE/spec.md` § Engine interface). A failed Promotion stays Cold with a warning (CACHE). |

**Startup order** (ENGINE § Startup): the `config` event, after `Config::finish`; the Model Directory (`ModelDir::open`; no Host Variant is mapped); the layer recipe (`Recipe::open`: the Device Pack's hyperparameters against Qwen4's `RecipeShape`; no device work), the Codec and Engram File; the Host Form (`host::make_host_form`, § 10.5); the reader (its pools, calibration and Replica check, § 10.4); the memory ledger and its print `memory_ledger` (§ 10.8), before the device opens; then `dense::open_device` and `LayerStack::open`, which loads the recipe (the dense weights, the KV/recurrent/conv state), allocates the program's buffers per shape, calls `EngramStage::prepare`, then `MoeStep::prepare` (`HotExpertFfn`'s fixed buffers and the Host Form's kernel buffers, the Host Cache region, mapped and locked with its reserve slots faulted in now that the dense upload's transient is freed (§ 10.3), then `ExpertCache::budgets()`, `Policy::initial()` with the scan-output sizing of § 4.3, the scan outputs, and the `ExpertCache` constructor: the last allocation), and finally captures the traces (§ 6.3); `ready`; then, in the background, the initial Hot Experts load on CQ1 (`MoeStep::load_initial_experts`) and the Host Cache fill through the reader (§ 10.3), each with its event (`cache_loaded`, `host_cache_loaded`). Of the files, startup waits only for the dense weights; the allocations and the capture after them read nothing from disk, and no Hot Expert or Host Variant is waited for (`002-ENGINE/spec.md` § Memory and placement): an expert not yet loaded is Offline. Reproducible Mode waits for both loads before `ready`.

### 1.3 Device open

`ttiom::dense::open_device(const DeviceConfig&) -> std::shared_ptr<ttnn::MeshDevice>` (DENSE, part DEVICE), with `DeviceConfig { int device_id = 0; std::size_t trace_region_bytes = 160 MiB; int command_queues = 2; std::size_t l1_small_bytes = 0; std::vector<int> metal_thread_cpus; }`. An empty `metal_thread_cpus` leaves the caller's mask for the open. ENGINE maps `device.id`, `device.trace_region_mib` and `threads.aux_cpus` onto it, passing `threads.aux_cpus` as `metal_thread_cpus` (§ 2), and passes the device to `LayerStack::open(ttnn::MeshDevice&, const ModelDir&, const Config&, std::unique_ptr<LayerRecipe>, MoeHook&, EngramHook*)` with the recipe of `Model::open_recipe`; the stack owns the recipe (traces go first at close, the recipe last).

- **Why DENSE opens and ENGINE holds.** The open parameters (trace region, two command queues) follow from DENSE's traces and CACHE's queue, so one function in DENSE owns them; ENGINE holds the handle because it outlives every component that allocates on the device. Rejected: `LayerStack` owning the device (DENSE's Spec today), because MOE's slot tensors would outlive it at shutdown; ENGINE calling `ttnn::open_mesh_device` itself, because ENGINE would then encode DENSE's trace needs. This changes DENSE's `LayerStack::open` signature (Open issues).
- **Two command queues.** CQ0 computes, CQ1 carries Promotion writes (§ 5.3). The second queue costs no DRAM and no worker cores.
- **tt-metal's threads start on `metal_thread_cpus`.** `open_device` sets the calling thread's CPU mask to `metal_thread_cpus` for the open and restores it afterwards. Every thread tt-metal creates in the open inherits that mask and keeps it: 36 threads with the installed build. § 2 explains why that mask is all the placement they need. The threads the packages start when the program loads (Tracy's client, 4 threads) exist before any mask is set; `dense::move_other_threads` moves them at ENGINE's startup (§ 2).
- **Trace region 160 MiB**, fixed at open, taken from DRAM; § 6.3 explains the size.
- **Core grid** read at runtime: this card has an 11×10 compute grid (110 cores) with worker dispatch, not the 13×10 of tt-metal's docs. Ethernet dispatch aborts at open on this card.
- **Program cache** is on by default. The 32-row shape's programs are compiled at open, by the warm-up before trace capture (§ 6.3). DENSE's prefill chunk has one shape (R = `chunk_tokens`), warmed at open before that warm-up, and no chunk program depends on the step's valid rows, which reach the device only through the step tables; so DENSE's step allocates nothing after open. DEVEXP's prefill compiles on the first chunk that uses each grouped-row shape: an op whose shape differs gets a new program (E2: a new `num_active` adds one), so DEVEXP buckets those shapes (§ 5.2) and the set of prefill programs is bounded and compiled once per open (closing a `LayerStack` clears the program cache, § 4.3). Rejected: compiling every prefill bucket at open, which would delay `ready` for shapes a short prompt never uses.

### 1.4 ttiom's own device ops

New device ops are out-of-tree TTNN device operations in ttiom, built by ttiom's CMake against the installed packages; a `ttiom/<slug>` tt-metal branch is only for tt-metal defects (`002-ENGINE/spec.md` § tt-metal). E7 built and ran such an op.

- **Form.** A device operation struct in the descriptor style of tt-metal's `ttnn/cpp/ttnn/operations/examples/example`: `operation_attributes_t` (at least one member), `tensor_args_t`, a program factory returning a `ProgramDescriptor`, launched with `ttnn::device_operation::launch<Op>`. Buffer addresses are runtime args bound with `KernelDescriptor::emplace_runtime_args`, so a program-cache hit patches new addresses and a trace replays it. Preallocated outputs travel in `tensor_args_t` as `std::optional<Tensor>` (a `Tensor&` member breaks tt-metal's reflection-based hashing, E7).
- **Kernel sources** are embedded in the library at build time as `KernelDescriptor::SourceType::SOURCE_CODE` (CMake reads `src/ops/<op>/kernels/*.cpp` into string literals). The engine then needs no source path, CWD or `TT_METAL_KERNEL_PATH`, and the kernels always match the binary. Rejected: absolute `FILE_PATH`s into the source tree (break when the build moves; allowed in tests), installing kernels next to tt-metal's (a second install step), `TT_METAL_KERNEL_PATH` (an environment dependency). The JIT build cache keys on the source text.
- **Layouts.** Activations are DRAM- or L1-interleaved TILE tensors unless a stage explicitly uses a ROW_MAJOR page view or staging tensor.
- **Bit-exact data paths.** A tile copy through srcA and the FPU (`copy_tile` → `pack_tile`, as in `ttnn.clone`) turns −0 into +0, as the hardware documents: with a 16-bit DST the packer's early conversion to bf16 is a rounding one, and rounding turns −0 into +0 (tt-isa-documentation `WormholeB0/TensixTile/TensixCoprocessor/Packers/FormatConversion.md` § Early format conversion; tt-metal reads DST raw only for Int8 and UInt8); with `fp32_dest_acc_en` the copy is an `ELWADD` of srcA and a srcB that tt-metal zeroes (`UNP_ZEROSRC`); `ELWADD.md` there models it as a float add of the two, and −0 + +0 is +0 under round-to-nearest, as measured on the p150a. Blackhole has no such pages; the p150a behaves the same. With `fp32_dest_acc_en` the copy also added 2^-127 to every value, changing bf16 values below 2^-115: a tt-metal defect fixed on `ttiom/copy-tiny-neg-zero` (`002-ENGINE/TTMETAL-COPY-TINY-NEG-ZERO`), so the copy is exact on bf16-exact values other than −0. fp32 sources still pass through srcA as TF32 and lose 13 mantissa bits (tt-metal `tech_reports/op_kernel_dev/accuracy_tips/accuracy_tips.md`). The FPU row max (`reduce_tile<MAX, REDUCE_ROW>`) is exact on bf16-exact values other than −0, as measured on the p150a: its math-side `ZEROSRC` gives a real zero to the `ELWADD` even with the Src zero flag kept. A kernel that must keep every bit, −0 and fp32 precision included, therefore moves its values where no float conversion touches them: fp32 CBs unpacked straight to DST (`UnpackToDestFp32`, which the JIT applies to Float32 CBs only, `data_format.cpp`; a bf16 CB with it still goes through srcA) and packed by an identity conversion, or bf16 bits in UInt16 CBs: the tile copy moves them as integers into the low 16 bits of each DST word, the SFPU widens them (`<< 16`, exact) and computes on the fp32 bits, and stores its bf16 result raw (`SFPSTORE`'s HI16 mode) for the packer's UInt16 identity.
- Custom ops in `src/ops/` include `ttiom::ops::mxfp4_matmul` (`004-IQUANTS/OP-MXFP4-MATMUL`, § 5.4), `ttiom::ops::bfp8_slot_matmul` (`OP-BFP8-SLOT-MATMUL`), `ttiom::ops::block_norm` (`OP-BLOCK-NORM-GROUPS`), `ttiom::ops::hc_pre` / `ttiom::ops::hc_post`, `ttiom::ops::gdn_step` (`OP-GDN-STEP`), `ttiom::ops::qsa_attention` (`OP-QSA-ATTENTION`), `ttiom::ops::qsa_index_list` (`OP-QSA-INDEX-LIST`), `ttiom::ops::write_rows` / `write_tile_rows`, `ttiom::ops::read_tile_rows` (`OP-TILE-ROW-READ`), and `ttiom::ops::untilize_row_scatter` (`OP-UNTILIZE-ROW-SCATTER`). `read_tile_rows` is the reverse of `write_tile_rows`: it scatters fp32 TILE rows into ROW_MAJOR rows by a row table, as `write_rows` does. A tile row with few written rows is read row by row, only each row's two 64-byte face-row pieces per tile, so one row of the head's `[32, 248,320]` logits moves ≈ 1 MB instead of the 31.8 MB an untilize reads; one with 3 or more is read in whole tiles and rearranged in L1. The path is chosen on the device from the table, so one program and one trace serve both. `untilize_row_scatter` fuses `pack_untilize` (`UnpackToDestFp32`, `fp32_dest_acc_en = true`) with row-parallel DRAM scatter for tall prefill MoE outputs (`[R, 2048]`) into `yall`, avoiding the intermediate ROW_MAJOR buffer and reaching ~417 GB/s bit-exactly.

### 1.5 Hook phases and the call order

A Metal trace holds device commands only: no host write, read or wait, and no host branch that changes the op sequence (§ 6). A layer's MoE and Engram work mixes both. MOE splits the picks on the host, writes the Hot pick tables, runs the Cold Experts on the CPU and writes their sum, around the Hot Experts on the device; ENGRAM writes its rows, then adds on the device. So each hook's per-layer work is split into **hook phases**: host phases, which DENSE calls between trace replays, and device phases, which DENSE calls inside its captures. The order below is the Runtime's; what each segment enqueues is `LayerProgram` (`src/model/dense/program.cpp`, § 11.1).

```cpp
namespace ttiom::dense {
struct MoeInput {                   // host phases: one layer of one step
  const Step& step;
  int layer;                        // 0 .. layers − 1
  int rows;                         // valid rows
  std::span<const int32_t> picks;   // rows×k expert ids, descending score, ties to the lower id
  std::span<const float> weights;   // rows×k gate weights (normalized)
  std::function<std::span<const bfloat16>()> x_host;  // rows×dim, from the staging readback
};
struct MoeDeviceInput {             // device phases: device tensors only
  int layer;
  const ttnn::Tensor& x;            // [1,1,R,dim] bf16 TILE
  int variant = 0;                  // B_L's variant (§ 6.1), route's
};
class MoeHook : public Hook {
 public:
  // H: Hot/Cold split, start the Cold Experts, write L2; returns the B_L variant to replay (§ 6.1)
  [[nodiscard]] virtual int route(const MoeInput&) = 0;
  virtual int variants(int layer) const { return 1; }  // B_L's captures (§ 6.1)
  virtual void hot(const MoeDeviceInput&) = 0;   // D: the Hot Experts into the hook's Hot sum
  virtual void cold(const MoeInput&) = 0;        // H: observe, wait for the Cold Experts, write their sum (L3)
  virtual void combine(const MoeDeviceInput&, ttnn::Tensor& out) = 0;  // D: out = Hot + Cold, fp32
};
class EngramHook : public Hook {
 public:
  virtual void upload(const Step&, int layer) = 0;         // H: wait for the layer's rows, write them (E)
  // D: the layer's staging for the R-row shape, read by the Engram stage (`engram_add`);
  // the same tensor at every call for a (layer, R)
  virtual const ttnn::Tensor& rows(int layer, int R) = 0;
};
}  // namespace ttiom::dense
```

- **Device phases** enqueue device work only, on CQ0: no host write, read, wait or allocation. At the 32-row shape a device phase enqueues the same ops on the same buffers at every call, whatever the step's picks and rows. DENSE calls it once in the warm-up (after the chunk shape's warm-up) and once inside the capture, then replays the capture (§ 6.3); its per-step inputs are tensors that host phases wrote (§ 6.2). In prefill chunks DENSE calls it at every chunk, and there it may depend on what the host phases kept (DEVEXP's grouped rows), since prefill runs eagerly.
- **Host phases** enqueue no compute. They wait on the host and write preallocated device tensors on CQ0 (L2, L3, E).
- **Call order** in `LayerStack::run`, per block L (§ 3.2 and § 11.1 list the device work):
  1. At Engram layer `L = 1`: Engram `upload(step, 1)`.
  2. Segment A_L: for L > 0, MoE `combine` of layer L−1, Shared + routed and FFN GR write (DENSE); at `L = 1`, Engram `rows(1, R)` then `engram_add`; then attention GR read, mixer (GDN or QSA), attention GR write, FFN GR read, and router up to the staging copy (DENSE).
  3. Readback L1; top-8 and gate weights on the host (DENSE).
  4. MoE `route`: the Hot/Cold split, then the Cold Experts' start on the pool (`HostKernel::start`, the write gate still closed), then L2.
  5. Segment B_L: the Shared Expert (DENSE), then MoE `hot`.
  6. MoE `cold`: opens the write gate, runs the Policy's `observe` and the Usage Profile's count, waits for the pool (`HostKernel::wait`), closes the gate, then writes L3. The pool computes from step 4 on, alongside the L2 write, B_L's enqueue and B_L itself.

  `begin` (Engram, then MoE) comes before the embedding upload. After layer 39, segment H runs its MoE `combine`, Shared + routed, FFN GR write, final GR read and the head; then `end`.
- **A Prefill Sweep** (§ 3.2, decision 22) calls the same phases chunk by chunk, layer-major: per layer, steps 1–4 for each chunk (with MoE `cold_sum` of layer L−1 before each chunk's segment A, and the Hot and Cold job of § 10.7), then step 5 for each chunk, then step 6 once; `begin` and `end` once per call. The phases carry the chunk (`MoeInput::chunk`, `first_row`, `chunks`; `MoeDeviceInput::chunk`), and Engram's `upload` takes the chunk's row range.
- **The Shared Expert moves after `route`.** DENSE's Spec enqueues it before `routed()`, so before the pick tables are written. In B_L it overlaps the Cold Experts and stays off the critical path. Enqueued in A_L, it would hold back the L1 readback since CQ0 runs in order. B_L cannot start before the pick-table write, because `hot` reads the tables. Rejected: a third segment per layer for the Shared Expert alone, one more replay per layer for no gain.
- **MOE's shortcuts go at the 32-row shape.** MOE's Spec writes the Hot result straight into `out` when no pick is Cold, and the Cold sum straight into `out` when no pick is Hot: that changes the op sequence with the step's data. Instead, `hot` always writes the Hot sum buffer, `cold` always writes the Cold sum staging (zeros for a valid row without Cold picks), and `combine` always adds. Prefill chunks may skip an empty side, since they run eagerly.
- **Timings.** MOE's `layer_ms` runs from one `route` to the next `route` or `end`. With `overlap = false`, `route` starts nothing and `cold` waits for the device before it starts the pool and measures `device_ms`. `cpu_ms` is the pool job's time from its start call to its last task's end (`ThreadPool::last_job`). A job left running by an exception is waited for in `route`, at the next `begin` and in the destructor, before `x` and the Cold sum may change. A layer's step record (`TraceRecorder::step`) holds all three timings, so MOE writes layer L's record when its `layer_ms` ends: at layer L+1's `route`, or at `end` for layer 39. Rejected: ending `layer_ms` at `cold`, which would leave out the combine and the next layer's segment A, the device work that waits for the layer's Cold sum.
- **DEVEXP** splits `HotExpertFfn::run` the same way: a host part that writes the pick tables, called by `route`, and a device part that enqueues the FFN, called by `hot` (Open issues).

## 2. Threads and cores

The Ryzen 9 9950X has one NUMA node and two CCDs of 8 cores with 32 MiB of L3 each. Logical CPUs 0–7 are CCD0's cores and 8–15 CCD1's; the SMT sibling of CPU n is n + 16. The engine reads the topology at startup (`/sys/devices/system/cpu/cpu*/topology/{core_id,thread_siblings_list}`), limits it to the CPUs of its affinity mask (`sched_getaffinity`), and derives the defaults below by rule; on this machine, unpinned, the rule gives the CPU IDs shown. Under `taskset -c 0-7,16-23` (`ttiom-eval --cores 8`) it gives step CPU 0, `host.cpus` "2-7", `threads.aux_cpus` "16,18-23" and `reader.cpus`/`engram.cpus` "1,17".

| Thread or pool | Count | CPUs (this machine; rule) | Spin or block | Waits on | Config key |
|---|---|---|---|---|---|
| Step thread (ENGINE's main thread) | 1 | 0 (first CPU of the first core) | spins only while it waits inside a step for the Cold Expert pool, and when it closes the write gate, for CACHE's current write call (≤ 25 µs, E11); waits for readbacks on a condition variable; takes finished Promotions from CACHE's ready list at each commit, with no event query; blocks on the request queue between requests | readbacks (CQ0), the Cold job's end (`ThreadPool::wait`), the write call in progress at a gate close | `threads.step_cpu` (0) |
| tt-metal completion-queue readers (one per CQ) | 2 | 18–31, inherited from the open (below) | block on a condition variable; **spin** (a `std::this_thread::yield()` loop) while a read or a host-notified event of their queue is outstanding. CQ0's spins during each readback (L1, T). CQ1's never spins: nothing on CQ1 is recorded to the host (§ 5.3, E10) | outstanding reads and host-notified events (`fd_mesh_command_queue.cpp` 1037–1098, `system_memory_manager.cpp` 57–106) | `threads.aux_cpus`, inherited |
| tt-metal's other threads from the open: the JIT build pool (Taskflow, `hardware_concurrency()` = 32 workers, `tt_metal/common/executor.hpp`), the Inspector's RPC server (on by default, `rtoptions.hpp` 114–121), one thread in `epoll_wait` | 34 | 18–31, inherited from the open | the JIT workers run only while the step thread waits for a compile (at open, at the warm-up, on the first chunk of each prefill shape), then sleep on a futex; the RPC server sleeps 1 ms between polls (`rpc_server_controller.cpp` 110–122); the third blocks | build tasks, RPC clients | `threads.aux_cpus`, inherited |
| Tracy's profiler client (`libtracy.so.0.14.1`, linked by the installed packages), started when the program loads, named `Tracy` | 4 | 18–31, moved there at startup (below) | block (`hrtimer_nanosleep`, `poll`, futex) | a timer, a profiler connection | `threads.aux_cpus` |
| ENGINE's stdin reader, stdout writer, watchdog, signal thread (`sigwait`), the Prompt Cache Store's sweeper (`pc_sweeper`, while the Prompt Cache is on), the SSD Tier's writer (`pc_ssd_writer`, while `prompt_cache.ssd.dirs` is set) | 5–6 | 18–31 (the SMT siblings but those of the first two cores) | block | stdin, the output queue, a timer, signals, the next expiry or drop deadline | `threads.aux_cpus` ("18-31") |
| Cold Expert pool (`ttiom::host::ThreadPool`) | 16 | 2–17 (first CPU of every core except the first two, and the second CPU of those two) | spin after each job, then block: `host.decode_spin_us` (10,000 µs) after a decode or score layer's job, longer than the A_L between two jobs (5–8 ms), so in decode the workers never sleep; `host.spin_us` (2,000 µs) after a prefill chunk's | a job's tasks: up to 4 phases, each phase's tasks claimable once the phase before has ended; `wait` returns at the last task's end, not when every worker has checked in | `host.cpus` ("2-17"), `host.spin_us`, `host.decode_spin_us` |
| Promotion I/O (CACHE: Promotion parts through the reader into staging buffers, or a pinned Host Cache slot, § 5.3; CQ1 writes of at most `cache.write_kib` each) | 1 | the service CPUs: 1 here (§ 10.4's `reader.cpus`) | block (the reader's completions, condition variable, the write gate while it is closed); a write call spins (`yield()`) only while CQ1's queues are full | the Promotion queue, its parts' reads, the write gate, space in CQ1's queues | `reader.cpus`, `cache.write_kib` (256) |
| Reader pools (READER: one pread pool per drive, § 10.4) | Σ queue depth: 2 per 660p, 8 for the SN3000 | the service CPUs: 1 here | block (`pread`) | the drive's priority queues | `reader.cpus`, `reader.depth`, `reader.engram_drive_depth` |
| Host Cache fill (HOST-FILL, from `start_fill` to the fill's end, § 10.3) | 1 | the service CPUs: 1 here | block | a free lane (its reads' completions), page faults | `HostCacheConfig::fill_cpus` (the caller passes `reader.cpus`) |
| Engram decode readers | `engram.decode_readers` (4) | the service CPUs: 1 here | block | a per-step wake-up, `pread` | `engram.decode_readers`, `engram.cpus` (the service CPUs) |
| Engram batch readers (prefill chunks, score windows) | `engram.batch_readers` (16) | the service CPUs: 1 here | block | `pread` | `engram.batch_readers`, `engram.cpus` |
| Usage Profile saves, trace recorder | 0 (on the step thread, after each step boundary at which a request that reached the backend ended, and at exit) | — | — | — | `placement.profile.*`, `placement.trace` |

- **Device dispatch.** The step thread is the only thread that enqueues on CQ0 (DENSE's work and the hooks' phases, § 1.5). CACHE's thread is the only one on CQ1, including the Promotion writes and the event waits that order them. On the device the two queues barely touch: CQ1's writes slowed trace replays queued back to back on CQ0 by 2%. With one card tt-metal's dispatch and reader thread pools are pass-through (`mesh_device.cpp` 103–110): the enqueuing thread does the dispatch work itself.
- **On the host the two queues share one mutex.**
  - Every command-queue call on a MeshDevice takes the device's single API mutex: trace replays, writes, reads, event records and waits, `Finish`. The mutex is `MeshDeviceImpl::api_mutex_` (`mesh_device_impl.hpp` 134, 243), and both queues lock it through `lock_api` (`mesh_device.cpp` 1874–1881).
  - A non-pinned write holds it while it copies its payload into the issue ring (`mesh_command_queue_base.cpp` 304–310 → `buffer_dispatch::write_to_device_buffer`).
  - A blocking read holds it until the read lands (`enqueue_read_shards` → `finish_nolock`, `mesh_command_queue_base.cpp` 378–383, `fd_mesh_command_queue.cpp` 735–760).
  - So a step-thread call made while CACHE's thread is inside a write waits for the rest of that write. In decode-like loops with Promotions back to back at the SSD's pace, uncapped whole-matrix writes slowed steps substantially and delayed small CQ0 writes.
- **The write gate.** CACHE's thread makes a tt-metal call (a write, an E_free wait, an E_ready record, § 5.3) only while the write gate is open. Each write call carries at most `cache.write_kib` (256 KiB, whole pages), ≈ 20 µs of copying into the issue ring.
  - MOE closes the gate at `MoeStep::begin` and after each layer's Cold Experts, before the L3 write. `ExpertCache::pause_writes()` stops new calls and returns once CACHE's current call has returned.
  - MOE opens it (`resume_writes()`) in MoE `cold`, after B_L's enqueue, around its host-only `observe` and the wait for the Cold job, where the step thread makes no device call. The job itself starts in `route` with the gate still closed: the L2 write and B_L's enqueue follow it. It also opens it at `MoeStep::end`. After `end` the step thread only enqueues behind the head's device work and waits for the token, so a call there that waits for a write costs no device time. Between requests the gate stays open.
  - So from `begin` to `end`, no device call of the step thread waits for a write. Only a close does, for at most the one capped call in progress.
  - With the gate and 256 KiB writes, no CQ0 call took longer than without Promotions and the I/O thread kept the SSD's 1.8 GB/s.
  - A layer without Cold picks opens no gate, so at hit rates near 1 Promotions advance mostly between steps. If CACHE or PERF find them lagging, a readback that waits on a host event outside the mutex (`EventSynchronize` takes no lock, `distributed.cpp` 141–161) would open its ≈ 1 ms wait to the I/O thread.

  Rejected:
  - capping the write calls without a gate: `std::mutex` does not hand the mutex to the thread it wakes, so the I/O thread's next call usually takes it first;
  - 1 MiB or whole-matrix calls with the gate: each close then waits for a longer call;
  - tt-metal's pinned transfer, which holds the mutex only while it writes commands but records a host event that CQ1's reader polls (§ 5.3);
  - issuing the Promotion writes from the step thread while it waits for the pool, which needs no gate but ties every write to a step, so the initial load would stall between requests.
- **tt-metal's threads stay on the SMT siblings.** A thread starts with the CPU mask of the thread that creates it, and on one card tt-metal sets no mask of its own. The open creates 36 threads with the installed build, all unnamed: the two completion-queue readers (`FDMeshCommandQueue`'s constructor, `fd_mesh_command_queue.cpp` 236), the Inspector's RPC server (`rpc_server_controller.cpp` 37), the JIT build pool of 32 workers, which the open's first build step creates, and one thread in `epoll_wait`. `open_device` runs the open with the calling thread's mask set to `threads.aux_cpus` (18–31, § 1.3). So all of them start and stay on the siblings, however many there are, and the JIT build gets 14 CPUs when it compiles. No thread has to be told apart from the others. Rejected:
  - pinning each reader to a CPU of its own by listing `/proc/self/task` around the open, because the open creates 36 threads, not two, the readers have no name to find them by, and a mask narrow enough for two readers would also hold the 32 JIT workers;
  - disabling the Inspector's RPC server (`TT_METAL_INSPECTOR_RPC=0`) to make the count predictable, which still leaves 35 threads.
- **Threads from before `main` are moved at startup.**
  - The installed packages link Tracy's client, which starts 4 threads named `Tracy` when the program loads, with every CPU in their mask. No mask set later reaches them.
  - So ENGINE calls `dense::move_other_threads(threads.aux_cpus)` once the config is read and before it starts its stdin reader, watchdog and signal threads (ENGINE § Startup, step 1). The function sets the mask of every thread of the process except the caller (`sched_setaffinity` on each `/proc/self/task` id).
  - At that point the only other threads are the ones the libraries started at load, whatever their number or name. `move_other_threads` moves the Tracy threads onto `threads.aux_cpus`. They block but wake on timers, so on CPU 0 or 2–17 they would preempt the step thread or a pool worker.
  - The function lives in DENSE, beside `open_device`, so that DENSE's test below runs the same code as ENGINE.
  - Rejected: finding them by name, which breaks when a library adds or renames a thread; and requiring packages built without Tracy, which ttiom does not build.
- **A test guards it.** DENSE's device test `dense_device_threads` first calls `move_other_threads` as ENGINE does. It then lists the process's threads after the open and after the warm-up, and fails if any thread that ttiom did not start may run on `threads.step_cpu` or on a CPU of `host.cpus`.
- **Spinning.** Three kinds of threads spin, each on logical CPUs where no other thread spins:
  - the step thread on CPU 0, while it waits for the Cold Expert pool and, at a gate close, for CACHE's current write call (it waits for readbacks on a condition variable, `wait_for_outstanding_reads`);
  - the Cold Expert pool on CPUs 2–17, one worker per CPU, through a whole decode step (`host.decode_spin_us`);
  - CQ0's completion reader on one CPU of 18–31, during each readback (L1, T). The other threads on 18–31 do not spin:
    - CQ1's reader, Tracy's threads and ENGINE's auxiliary threads block;
    - the Inspector's RPC server sleeps 1 ms between polls (it polls without sleeping only for 10 ms after a client request, i.e. while tt-triage queries it);
    - the JIT workers run only during a compile, while the step thread waits for it and no readback is outstanding.

  CQ1's reader never spins, because nothing on CQ1 is recorded to the host (§ 5.3). E_free and E_ready are device-only events, and the slot writes are plain non-blocking writes, which record nothing.

  On the service CPUs the reader pools, the fill thread and the Engram readers block; CACHE's Promotion thread spins only while CQ1's queues are full.

  So no logical CPU has two spinning threads. A core can have two: the step thread on 0 and the pool worker on its sibling 16 while the step thread waits for the pool, and CQ0's reader may run on the sibling of a pool worker's core, which slows the reader a little during each ≈ 30 µs readback. A logical CPU never has two.
- **Pinned threads fit:** the step thread, the service CPU (CACHE's Promotion thread, the reader pools, the fill and the Engram readers, all blocking) and 14 pool workers take the 16 first CPUs, and 2 more pool workers the siblings of the first two (16, 17). Every other thread, tt-metal's and Tracy's included, floats on the siblings 18–31, where only CQ0's reader spins.
- **Decode and prefill use the same Cold Expert pool** of 16 workers: one per core from the third, plus the siblings of the step thread's and the service core's CPUs, which spin little (the step thread only while it waits for the pool, the service CPU's threads only while CQ1's queues are full). In decode the kernels are AVX-512/BF16 and weight-bandwidth bound, so a second worker on a pool core adds little, and those siblings stay free for the auxiliary threads. Prefill's Cold FFN is compute-bound: the two extra workers give it ≈ 5 % at no measurable decode cost, the step thread's own host time rising by ≈ 0.8 ms per decode step with a worker spinning on its sibling (`docs/PERF.md` § Host kernels, Pool size and placement). Strata uses the physical cores minus the host core and two more (`research/strata-engine-facts.md` § 4); ttiom keeps one core for the step thread and one for the service CPUs.
- **The service core** (decision 17 below) holds every blocking I/O thread: the reader pools, CACHE's Promotion thread, the fill thread and the Engram readers. They mostly sleep in `pread` (≈ 0.017 CPU-s per GB read, `.cswd/issues/005-SSD-STREAMING/research/ssd-throughput.md`), and CACHE's Promotion thread copies a Promotion's bytes through the issue ring while the gate is open, so one core takes them all off the pool's cores.
- The rule over the topology: the step thread takes the first CPU of core 0; core 1 is the **service core**, and its CPUs that the pool does not take are the service CPUs (`reader.cpus`, `engram.cpus`); the pool takes the first CPU of every other core and, with SMT and more than 8 cores, also the second CPU of cores 0 and 1. tt-metal's threads, the threads from before `main` and ENGINE's auxiliary threads take every other CPU (`threads.aux_cpus`). Without SMT, the service CPU is core 1's only CPU, and tt-metal's threads and the auxiliary threads float on every CPU but the step thread's. CQ0's reader may then poll on a pool worker's CPU, which only machines without SMT accept.
- **On an 8-core/16-thread Zen 5** (one CCD, siblings n + 8) the rule gives the step thread 0, the service CPUs 1 and 9, a pool of 6 workers on 2–7, and `threads.aux_cpus` 8 and 10–15, all on one L3; no spinning threads share a logical CPU, as here. With 8 cores the pool takes no siblings, so the service core keeps both its CPUs. No cap is needed. On this machine a pool of 8 is DRAM-bound like 14 in decode (`cold_ms` +3 %), but prefill's compute-bound Cold FFN loses a third, and the CCD placement of a small pool changes nothing measurable, so the rule stays one worker per core from the third (`docs/PERF.md` § Host kernels, Pool size and placement).

**Decision 17: one service core for every blocking I/O thread, the pool's CPUs a parameter.** The core budget on this machine's 16 cores: Step Thread 0; service CPU 1; pool workers 2–17 (2–15 and the siblings 16, 17 of cores 0 and 1); auxiliary 18–31. On 8 cores: Step Thread 0; service CPUs 1 and 9; pool workers 2–7; auxiliary 8 and 10–15. The worker counts are a parameter (`host.cpus`), which keeps its rule across Host Forms; hardware defaults live in `src/model/model.cpp`. `reader.cpus` and `engram.cpus` default to the service CPUs. *Why:* the reader's threads sleep (≈ 0.12 of a core at 7.2 GB/s from three drives, `.cswd/issues/005-SSD-STREAMING/research/ssd-throughput.md` § CPU cost), so one core is enough for them, Engram's readers and the fill (`.cswd/issues/005-SSD-STREAMING/plan.md` decision 7), and the pool keeps every other core. **Risk:** on 16 cores Engram's 20 readers share CPU 1 with the reader pools (≈ 0.1 s of CPU per warm 2,048-row chunk, an estimate); `engram.cpus` stays a key to move them back to the siblings if PERF measures a loss. *Rejected:* a core per drive pool (the pool would lose a core for 2 % of one); the Engram readers on the pool's siblings (they would then share cores with the workers that the decode kernels spin on, and the budget puts them on the service core).

## 3. Modes, shapes, and data flow

Qwen4's layer stages, attention state, and precision are detailed in § 11; the segment skeleton and hook-phase order of § 1.5 are the Runtime's (`src/dense/layer_stack.cpp`).

### 3.1 Modes and shapes

| Mode | Device shape R | Valid rows | Logits | Picks count toward heat | Swap tick |
|---|---|---|---|---|---|
| Decode | 32 (ADR "Decode uses full 32-row tiles") | 1 | last row: greedy on the device, otherwise read back and sampled on the host (§ 3.4) | yes | after each step |
| Score window | 32 | T ≤ 16, teacher-forced (`002-ENGINE/plan.md` decision 5) | every valid row, read back | yes (phase `score`, treated as decode) | after each window |
| Prefill chunk | `prefill.chunk_tokens`, **default 2,048** | up to R, chosen per chunk (§ 8.1.3 rule 1); a shorter chunk padded | none, or the last row for the prompt's last chunk | yes | none between chunks; once after the prompt |
| Prefill Sweep | R, the chunk shape | up to `prefill.sweep_tokens` in one call, run as W = ⌈rows / R⌉ chunks of up to R rows, layer by layer (§ 3.2, decision 22); only where a grown chunk may run (§ 8.1.3 rule 1) | as a prefill chunk: none, or the last row when the call ends the prompt | yes, per chunk | none |

- **Default chunk 2,048 rows.** When experts run on the CPU or stream from SSD (BFP8_b or tight memory caps), prefill is bound by the Cold Experts: in a 2,048-row chunk most of a layer's 256 experts are picked (2,048 × 8 / 256 = 64 rows each on average), so each Host Variant is read once per chunk and computed in `vdpbf16ps` passes (`docs/PERF.md` § Host kernels). A 2,048-row chunk reads the Host Variants half as often per token as a 1,024-row one; a chunk over 256 rows must be a multiple of 256 (open refuses others). Under streaming, where the SSD is the bound, a grown chunk (e.g. 8,192) reads each Offline Expert once per more rows (`docs/PERF.md` § Prefill Sweep).
- **Grown and shared-size chunks share the R shape.** R is `prefill.chunk_tokens`; while another Session has a part ready a chunk takes at most `prefill.shared_chunk_tokens` rows (§ 8.1.3 rule 1) and runs at the R shape with padding rows, like the last chunk. Rejected: a third shape for shared-size chunks, whose buffers would cost additional Expert Cache slots.
- **Prefill Sweep (LAYER-MAJOR-SWEEP).** Where a grown chunk may run, the call can take up to `prefill.sweep_tokens` rows and run them as W chunks of the R shape layer by layer: per layer each chunk's attention, then one MoE job over all W chunks' rows, so each Offline Expert is read once per sweep instead of once per chunk (§ 10.7). It is for prompts longer than the chunk when Offline Experts exist (`prefill.sweep_tokens` = `"auto"`, § 10.9 decision 25). The shape stays R: a sweep's per-chunk device store is § 4.4. Rejected: growing the chunk past 8,192 for long prompts, and a third shape.
- **Short prompts and the last chunk.** A prefill step of at most 32 rows runs at the 32-row shape (the decode shape and its traces, with phase `prefill`); a longer one runs at the chunk shape with padding rows. Padding rows get zero input and never write KV or recurrent state (DENSE). Rejected: always padding to 2,048 rows (≈ 0.3 s of device time for a 10-token prompt) and feeding prompts under 96 tokens as 16-row windows (a third shape to size and trace).

### 3.2 One layer, in order

The Runtime (`src/dense/layer_stack.cpp`) runs the loop, the readback and the hook phases; segments A, B and H are Qwen4's recipe program (`src/model/dense/program.cpp`, § 11.1). The same sequence runs in every mode; D is device work on CQ0 (the step thread enqueues it), H host work, S a sync point where the host waits for the device. Transfers are numbered for § 3.5; the hook phases are those of § 1.5.

0. **D (head of segment A): the previous layer's combine** (step 6 of layer L−1) and FFN GR write, and before block 1 the Engram block (§ 11.1). Block 0's segment starts instead by tilizing the embedding rows (E0) into the 4 residual streams `[R, 4 × 2,048]` fp32.
1. **D (segment A, § 6): GR attention read, mixer (GDN or QSA), GR attention write, GR FFN read, router.** Router scores in fp32/bf16 (`src/model/dense/router.cpp`): `ffn_x` (bf16 `[R, 2,048]`) and router scores (`[R, 256]` fp32) are copied into the row-major **staging tensor** `[R, 1,280]` fp32 (`ffn_x` fills each row's first 4,096 B through a bf16 view, the scores its last 256 fp32 columns).
2. **S, transfer L1 (readback):** the step thread reads the step's valid rows of the staging tensor. This is the layer's one blocking round trip. At the chunk shape (R > 32) from 128 valid rows on, it reads the scores alone: one device copy (`ttnn::slice`) of staging's score columns into the Shape's `[R, 256]` fp32 row-major tensor, enqueued after segment A, then the valid rows of that (2,048 × 1,024 B = 2 MiB, instead of × 5,120 B); the whole staged rows are read only when a hook first asks for `x` (`MoeInput::x_host`, the Cold job's input), still before the next segment A writes staging. So an all-Hot layer reads the scores only, and a layer with a Cold pick reads both. On non-replayed, non-`sync_segments` chunk steps (R > 32, ≥ 128 rows), the scores read is issued non-blocking with a host event (`enqueue_record_event_to_host`), and the Shared Expert (first half of segment B: reads only `ffn_x` and writes `shared_y`) is enqueued on CQ0 before waiting on that event (`EventSynchronize`), so `shared_expert` starts on the device right after the DMA read and runs while the host performs step 3.
3. **H: routing (DENSE) and MoE `route`** (§ 3.4). The device idles from segment A's last program through steps 2 and 3 to segment B's first (and on chunk steps between `shared_expert` and `moe_hot`), so this host work is kept short and allocation-free: `dense::route_rows` keeps each row's best k = 8 (+ alternates) in one vectorized pass (SSE2 / runtime AVX2) over the scores, parallelized across disjoint row chunks on `host::ThreadPool` (`dense::Config::pool`) from 128 rows on (≈ 0.2 ms at 2,048 rows), and DEVEXP packs the prefill pass tables directly into the flat host buffers and column 0 of the weight tiles (`devexp::PrefillPlanner::pack`), building each pass shape's buffer views once and writing only the used bytes of its tables. Top-8 by score and normalized gate weights; then MOE's Hot/Host/Offline split by `ExpertCache::slot` (plus optional skip/substitution, leases and demand reads, § 10.6), `x` to fp32 and the start of the Cold Experts on the pool (step 5's work, from here on), then **transfer L2 (write): the Hot pick tables** for this layer (slot mask/indices and weight table at the 32-row shape; DEVEXP's grouped-row tables in prefill).
4. **D (segment B): Shared Expert and MoE `hot`.** Shared Expert on `ffn_x` (already enqueued in step 2 on overlapped chunk steps), then `HotExpertFfn`'s device part over the slots into the Hot sum (fp32) (§ 5.4).
5. **H, from step 3 on, while the device runs step 4: the Cold Experts; MoE `cold` waits for them.** The Cold Experts on the Cold Expert pool (started in `route`; `cold` opens CACHE's write gate after B_L's enqueue and waits, § 2) from the staged `x` rows, summed per row in ascending expert id; the same job computes the Offline Experts as their reads land, in waves when the reserve runs out (§ 10.6), so `cold` still waits once; then **transfer L3 (write): the Cold sum**, the valid rows only, into a row-major fp32 staging tensor `[R, 2,048]` (§ 3.5).
6. **D (segment C, the head of the next layer's segment A): MoE `combine` and FFN GR write.** Tilize the Cold sum staging; routed = Hot + Cold (MOE); `ffn_y = bf16(routed + shared_y)` (MOE/DENSE); FFN GR write into `streams`.

After block 39: segment H runs layer 39's step 6, the final GR read, the head (`[248,320 ← 2,048]`), and sampling or logits (§ 3.4).

How the modes differ along that sequence:

| Step of § 3.2 | Decode | Score window | Prefill chunk |
|---|---|---|---|
| 1 (device, segment A) | replay of the traced segment; 1 valid row | same traces; T ≤ 16 valid rows, each attending to its own Session state | eager ops at R = 2,048; KV, pooled keys, GDN state, and Engram history updated for every valid row |
| 2 (readback L1) | row 0 | T rows | all valid rows' scores (from 128 rows), their x too with a Cold pick (≈ 10 MiB at 2,048) |
| 3 (routing) | 8 picks | 8 × T picks | 8 × rows picks; heat counts per expert (`LayerStep`, phase `prefill`) |
| 3 (L2 write) | compact variant (8 indices + weights, 32 KiB) for 1–8 distinct slots, else scan mask/weights (§ 5.4) | same | DEVEXP's grouped-row tables |
| 4 (Shared + Hot) | traced segment B (`B_L` scan or `B_Lv1` compact) | same | eager, rows grouped per slot (DEVEXP) |
| 5 (Cold, L3 write) | `HostKernel` (MXFP4/BFP8_b `vdpbf16ps` rows), spread over the pool; 1 row written | rows batched per expert; T rows written | rows batched per expert, the same kernels; skipped without a Cold pick |
| 6 (combine) | traced, at the head of the next segment A | same | eager |
| after block 39 | head and greedy `argmax`, 1 token read back; non-greedy: the row's logits read back and sampled on the host | head for every row, logits read back | nothing, or the last row's head and sampling for the prompt's last chunk |

**Prefill Sweep.** One call of n rows of one Session (R < n ≤ `prefill.sweep_tokens`), cut into W = ⌈n / R⌉ chunks c = 0 … W − 1 of R rows (the last one possibly shorter, padded), runs the sequence above layer by layer:

1. **Once, at the start:** Engram `begin` and MoE `begin` over the sweep's Step (all n rows); DENSE computes every chunk's step tables on the host.
2. **Per layer L, for c = 0 … W − 1:** DENSE binds chunk c's tensor set (§ 4.4), writes P from chunk c's tables (`StepTables::write` writes only the tables that changed), at L = 0 E0 (chunk c's embedding rows), at L > 0 MoE `cold_sum` (chunk c's rows of layer L−1's Cold sum, L3), at L = 1 Engram `upload` of chunk c's rows; then segment A(L, c), whose head is chunk c's step 6 of layer L−1; readback L1; routing; MoE `route` for chunk c.
3. **Per layer L, for c = 0 … W − 1:** chunk c's set; segment B(L, c): the Shared Expert, then MoE `hot` for chunk c.
4. **Per layer L, once:** MoE `cold`, the one wait for the layer's Cold job over all n rows (§ 10.7, decision 24).
5. **After layer 39:** the last chunk only: `cold_sum` and segment H. The other chunks' layer-39 FFN output reaches nothing: they have no logits, and their KV/recurrent state was written by attention. Then Engram and MoE `end`.

- **Why the order gives each chunk the inputs of its chunk step.** A(L, c) reads only layer L's state (GDN state / QSA KV / Engram history) and chunk c's own tensors, updating state in chunk order just like sequential chunk steps. `last_step` is the sweep's Step and the last chunk's tables give `head_row`, so `logits()` and `sample` see the sweep's last row. Every host write of step 2 is followed in CQ0's order by that chunk's blocking L1 readback, so DENSE reuses its per-shape host buffers (staging, E0 rows) chunk by chunk; what spans the chunks is MOE's job input and Cold sum and ENGRAM's rows (§ 10.8).
- **ENGRAM over a sweep:** `begin` hashes the sweep's n tokens once and issues layer 1's reads for all of them; the Session's hasher carries its 2-token history across the chunk boundaries as it does across chunk steps, so the rows are the chunk steps' bits. `upload` writes chunk c's rows of the n into the `[R, 2,048]` staging.
- **Interface.** `LayerStack::run` takes the sweep's Step: a prefill Step of one Session of up to `dense::Config::sweep_tokens` rows (`check_step` rule 4, § 8.1.2); up to R rows it is a chunk step as before. The hook phases carry `MoeInput::chunk`, `chunks` (W) and `first_row` (c · R); `MoeDeviceInput::chunk`; `MoeHook::cold_sum(const MoeInput&)`; `EngramHook::upload(step, layer, first_row, rows)`; `Context::sweep_tokens`. A chunk step is W = 1.

**Decision 22: a Prefill Sweep is one call of W chunks at the R shape, layer by layer, with every chunk's segment B after the layer's segments A.** *Why:* one call keeps the Scheduler's non-yielding step semantics (§ 8.1.3) and lets the step watchdog time it as one backend call; the R shape keeps each chunk's ops, tables and buffers (§ 10.7) with no third shape; B after all the A's lets the device run every chunk's Shared and Hot Experts while the CPU runs the layer's one Cold job, which starts once every chunk's picks are known. *Rejected:* yielding between a sweep's layers; B right after each chunk's A (idling the CPU while the device runs W − 1 chunks' B); segment H for every chunk.

### 3.3 Router, Hot/Cold overlap and combine

- **Top-k on the host.** The device computes fp32 softmax probabilities over 256 experts (`src/model/dense/router.cpp`); the host takes the top 8 (ties to the lower id) and normalizes them by their sum (`+ 1e-20`, bias 0, scale 1). With skip substitution on (`moe.skip.substitute`, OFFLINE-SKIP), `route_rows` sorts to `moe.skip.substitute_top` instead of 8 by the same total order, so the picks and weights are bitwise unchanged, and hands MOE ranks 9 … M with their weights over the picks' sum (`MoeInput::alternates`, `dense::Config::alternates`); otherwise it computes none.
- **Picks map to slots on the host** (`ExpertCache::slot`, DEVEXP's `HotPick.slot`, MOE step 1), in MoE `route`. It writes the layer's Hot pick tables into preallocated device tensors (L2): for the 32-row shape either the scan mask `[1,1,1,S_l]` bf16 and weight table `[1,S_l,32,1]` fp32 TILE or the compact variant's `[1,1,1,8]` u16 slot indices and `[1,8,32,1]` fp32 TILE weights (§ 5.4); for prefill chunks DEVEXP's grouped-row tables (slot ids, row maps, weights).
- **Offline picks** take the same overlap: their leases and demand reads are issued in `route` before the job starts, the job computes them as they land, and `cold`'s one wait covers them (§ 10.6).
- **Overlap:** the device runs the Shared Expert and the Hot Experts (segment B) while the CPU computes the Cold Experts (MoE `cold`); the host then writes the Cold sum (L3) and the combine follows in segment C.
- **Combine order** (Reproducible Mode, `002-ENGINE/plan.md` decision 11: Hot and Cold outputs combined in a fixed order):
  - the Cold side sums a row's experts in ascending expert id (HOSTEXP), whichever tier supplied their bytes and whatever their arrival order (§ 10.5, decision 12);
  - the Hot side sums in **slot order** (DEVEXP reduces over the slot/group dimension in ascending slot order from `+0`, and prefill's grouped rows add in the same slot order);
  - then `routed = Hot + Cold`; then `bf16(routed + shared_y)`.

  Slot order is fixed whenever residency is. In Reproducible Mode `StaticPolicy` never promotes, the initial load completes before the first request, and CACHE gives the i-th load of a layer (in `Placement::loads` order) slot i (§ 5.3), so the order repeats from run to run. The all-CPU run has 0 slots: segment B runs only the Shared Expert and the Hot sum stays 0.
- **The Cold sum is written in every decode and score step**, the valid rows only, zeros for a row without a Cold pick, so the traced segment C always adds the current step's values (§ 3.5). Prefill skips the write and the add when a chunk has no Cold pick.

### 3.4 Head, sampling and the swap tick

- **Head:** final GR read without inject (`hyper_connection_mixer.*`, `[R, 2,048]`), head matmul (`lm_head` `[248,320 ← 2,048]`, fp32 logits into page views of one padded persistent TILE tensor per program, `31.8 MB`; at prefill `write_tile_rows` moves `head_row` into row 0 first).
- **Generate** (decode steps and the prompt's last chunk): unconstrained greedy reads the head row out of the TILE logits (`ops::read_tile_rows` by `head_row`) into a one-row buffer and `ttnn::argmax`es it in segment H (ties to the lower id), read back as one int32 (transfer T, 4 B). Otherwise, or when the row is constrained (a mask from the engine's grammar, `RowSample::allowed`), the last row's fp32 logits are read back (`993,280 B`) and sampled on the host in double over the full vocabulary (`src/dense/sampling.hpp`): temperature, top_k, top_p, presence/frequency penalties, and a splitmix64 draw keyed by (`seed`, the sampled token's position), so the same request repeats on any machine. A constrained row's masked ids count as −∞ before sampling; a constrained greedy row is a host masked argmax over the `248,320` read logits (ties to the lower id).
- **Rows of a batched step** (`LayerStack::sample(std::span<const RowSample>)`, 002-ENGINE/BATCH/SAMPLING): each entry names a row of the last step with its own `Sampling`, seed and position, and gets the id that row would get sampled alone. `plan_sample_reads` (`src/dense/sampling.hpp`) validates the list before any device call and plans at most two readbacks: one span of ids (`[min, max]` of unconstrained greedy rows) and one span of fp32 logits rows (`[min, max]` of the other rows). Unconstrained greedy entries only on the head row read segment H's one-row `argmax_out`; any other unconstrained greedy row makes `sample` fill `logits_rm` `[32, 248,320]` fp32 ROW_MAJOR via `read_tile_rows` and enqueue an eager `ttnn::argmax` over all 32 rows into `argmax_rows` `[32, 1]` u32. A mask of other than `3,880` words (`⌈248,320 / 64⌉`) is refused before any readback. The host samples row after row on the Step Thread. After a prefill chunk only its last row has logits.
- **Score windows:** readback T of the logits for every valid row, fp32 (`993,280 B` per row); ENGINE computes the log-softmax in double and the top 64 (`002-ENGINE/ENGINE/spec.md` § Score requests). A device log-softmax in fp32 would not match the Teacher's double precision.
- **Swap tick and commit** (`002-ENGINE/plan.md` decision 20; MOE § Swap tick):

| Mode | Commit (finished Promotions become Hot; then `HostCache::commit`: landed Host Cache loads become resident) | Swap tick (`Policy::tick` → `HostCache::check` → MOE's pins → `ExpertCache::apply` → `HostCache::apply`, § 10.2) |
|---|---|---|
| Decode | `MoeStep::begin`, before the embedding | `MoeStep::end`, after the head is enqueued and before the token readback, so Promotions start while the device finishes the step |
| Score window | `MoeStep::begin` of the window | `MoeStep::end` of the window |
| Prefill | `MoeStep::begin` of each chunk (only Promotions from before the prompt, e.g. the initial load) | none between chunks; `MoeStep::end_prompt(session)` after the last chunk (ENGINE), phase `prefill`, over that Session's prompt rows (§ 8.1.4); its Promotions commit at a later step's `begin` |

### 3.5 Transfers per layer and per step

Bytes for one row and for a 2,048-row chunk. H→D are writes on CQ0, D→H readbacks; Promotion writes on CQ1 are not counted here (§ 5.3).

| # | Direction | Content | When | 1 row | 2,048-row chunk |
|---|---|---|---|---|---|
| E0 | H→D | embedding rows, bf16, the valid rows into a row-major staging tensor `[R, 2,048]` (CPU gather from the table in RAM) | step start | 4,096 B | 8,388,608 B |
| P | H→D | step tables, Qwen4 u32 tensors (`positions`, `head_row`, `engram.*`, `gdn.*`, `qsa.*`, § 11.1), each written whole when its contents differ from its last write (`StepTables::write`) | step start | per-step tables | chunk tables |
| E | H→D | Engram rows, bf16, the valid rows into a row-major staging tensor `[R, 2,048]`, layer `1` | Engram `upload`, before block `1` | 4,096 B | 8,388,608 B |
| L1 | D→H | staging: `ffn_x` bf16 ‖ router probs fp32, the valid rows of `[R, 1,280]` fp32 (`ffn_x` as a `[R, 2,560]` bf16 view); at the chunk shape from 128 rows, the scores' device copy `[R, 256]` fp32, and the whole rows only for a layer with a Cold pick (step 2) | every layer | 5,120 B | 2,097,152 B, plus 10,485,760 B with a Cold pick |
| L2 | H→D | Hot pick tables of the variant `write_picks` chose (§ 5.4), each written whole from preallocated host bytes when they differ from its last write (`devexp::ScanStage`, `devexp::CompactStage`) | every layer with slots, MoE `route` | 32-row shape, 0–2 writes: scan mask `2·S_l` B + weights `4,096·S_l` B (1 MiB at all-Hot `S_l = 256`), or compact variant's 8 slot indices 16 B + weights 32,768 B; a layer without a Hot pick writes none | ≤ 8 B per Hot row-pick |
| L3 | H→D | Cold sum, fp32, the valid rows into a row-major staging tensor `[R, 2,048]`; skipped when a step has no Cold pick | every layer with Cold picks, MoE `cold` | 8,192 B | 16,777,216 B |
| T | D→H | unconstrained greedy token id; or the last row's fp32 logits (non-greedy or constrained sampling); or (score windows) fp32 logits `[rows, 248,320]`; a list of rows (§ 3.4): one span of ids and one span of logits rows | step end | 4 B, or 993,280 B | 4 B or 993,280 B (last chunk only) |

- **Valid rows only.** E0, E and L3 go into row-major staging tensors (one page per row), and the host writes the step's valid rows with one `BufferRegion`. The device phase that reads them tilizes them first (`ttnn::tilize_with_zero_padding`). Each staging tensor is zero-filled once, when it is allocated (DENSE's E0 tensor in `LayerStack::open`, ENGRAM's E and MOE's L3 tensors in `prepare`), and rows that turned into padding are zeroed in the same step.
- P and L2 are written whole and only when changed: the writer (`StepTables`, `HotExpertFfn`) keeps the host bytes it last wrote, starting from the zero-filled allocation. L1 and T read back only the valid rows.
- **Counts.** Per decode step: **41 readbacks** (40 × L1 + T) and at most **138 writes** (E0 + E + P + L2/L3 per layer; `docs/PERF.md` § Breakdown, `qwen4_engine`). Precision choices per tensor class are listed in § 11.3, and measured decode/prefill timings are in `docs/PERF.md`.

## 4. Device memory budget

### 4.1 Total

The p150a has 8 DRAM banks of 4,278,190,080 B (34,225,520,640 B raw). After open, the allocator offers 4,272,341,376 B per bank, 34,178,731,008 B in all; tt-metal keeps 5,848,704 B per bank. The trace region is taken from that DRAM, evenly over the banks, so the 160 MiB trace region leaves **34,010,958,848 B (31.68 GiB) usable** for buffers. Everything is allocated up front (`002-ENGINE/spec.md` § Compute).

### 4.2 Budget

Qwen4's measured device memory budget is given in § 11.2; § 4.1's total and § 4.3's allocation rules are the baseline.

### 4.3 Allocation order, owners, and "no allocation inside a step"

1. `dense::open_device` (ENGINE): device, 2 CQs, trace region.
2. `LayerStack::open` (DENSE), the recipe's `load` first: dense weights (Device Pack pages uploaded in their logical order; the weights of Qwen4's DRAM-sharded table `dram_sharded_table()`, `src/model/dense/dram_sharded_table.hpp` — GR reads' down projections, final mix, `out_proj`, `in_proj_z`, `o`, `k`, `v`, `index_qk_proj`, Shared Expert projections, and `lm_head` via `src/dense/dram_sharded.hpp` — are resharded at load into DRAM-sharded buffers, GR `down_inject` N 12 → 16 tiles, `index_qk_proj` 20 → 32, and `lm_head` in chunk tensors of 5 at bfp8_b / 7 at bf16 with zero tiles padding N; at R > 32 each call copies its weight, or one chunk of it, to an interleaved transient out of the reserve, `TTMETAL-MATMUL-SHARDED-IN1-AUTO`), then `SessionState`, which allocates and owns the KV, GDN, and Engram state; then the program's activation and scratch buffers for both shapes. Startup waits for this step only.
3. `EngramHook::prepare` (ENGRAM): the row staging of Engram layer `1` for both shapes.
4. `MoeHook::prepare` (MOE): `HotExpertFfn`'s fixed buffers, MOE's own scratch; then `ExpertCache::budgets()` (free DRAM from `allocator()->get_statistics(BufferType::DRAM)` minus `cache.reserve_mib`, or `cache.budget_mib`) and `Policy::initial()`; then `HotExpertFfn`'s scan outputs for the largest layer's slot count (below); then the `ExpertCache` constructor, which allocates every slot tensor: the last allocation (`002-ENGINE/plan.md` decision 22).
   - **Sizing the scan outputs.** The 32-row shape's scan outputs hold every slot's place (§ 5.2), one set reused by every layer, so their size follows the largest S_l, which `Policy::initial()` gives only after the budget is known. MOE therefore calls `initial()` on the budget, subtracts `HotExpertFfn::scan_bytes` per slot of the largest layer (32 rows of gate, up, h in bf16 and y in fp32), plus, under the BFP8_b DeviceForm, the compact variant's x copy where that layer has it (§ 5.4), calls `initial()` again, and repeats until the largest layer no longer grows; then it allocates the scan outputs for the final largest layer. `allocate_scan` also allocates the pick tables, which come out of the reserve: per layer the mask and an fp32 tile per slot for the 32-row shape and, where a layer has the compact variant (§ 5.4), its 8 slot indices and 8 fp32 tiles (32 KiB a layer, 1.3 MB for Qwen4's 40 layers), and the flat prefill tables sized for the largest layer. `initial()` is pure, so calling it twice is free. Rejected: scan outputs for a fixed slot cap, which would cap POLICY's slot counts; and DEVEXP running the scan in passes over sub-tensors of the slot tensor, which TTNN does not offer without copies.
5. Trace capture (DENSE, § 6), at the end of `LayerStack::open`, after every allocation: a buffer allocated after a capture may sit where the capture's transient intermediates were, and a replay would overwrite it. So every segment runs once eagerly before the first capture (§ 6.3), at the chunk shape first: a program first compiled in a later segment's warm-up, or in the first chunk, would otherwise be allocated after the earlier captures (`002-ENGINE/DENSE/POST-CAPTURE-ALLOC`, `002-ENGINE/DENSE/PREFILL-WARM-OPEN`).
   - **After `open`.** Kernel binaries of programs first compiled after the captures (a new shape, such as a DEVEXP prefill bucket, or an eager probe's slice) are accepted: they are allocated top-down and could reach a capture's transients only when they exceed the reserve minus the largest capture's transient high-water mark. An op whose first run at a shape allocates a bottom-up program-cache buffer must not first run at that shape after the captures: known in tt-metal are reshape's tiled path (its page-mapping tensor, DRAM), row-major pad (L1) and sort. Their allocations carry the context `ttnn.to_device`, not `program_cache: …`, so `TT_METAL_TRACE_ALLOC_SKIP_PROGRAM_CACHE` does not hide them.
   - **Close.** `~LayerStack` releases its traces and buffers, then clears the device's program cache, so a close leaves the device's DRAM as before the open. Otherwise the kernel binaries of the programs compiled after MOE measured its budget (warm-up, captures, later shapes), which the reserve covered, would stay allocated and lower the next open's `"auto"` budget a second time (`002-ENGINE/MOE/REOPEN-DRAM`). The next open recompiles from tt-metal's JIT caches. Precondition: no other `LayerStack` or trace is alive on the device when one closes.
   - **Test:** `expect_no_buffer_in_transients` (`test/dense/support/transients.hpp`) checks that no buffer alive and allocated after a capture overlaps that capture's transient range; `dense_trace` runs it after an eager chunk.
   - **tt-metal's warning.** Once any trace exists, tt-metal warns at the next allocation ("Allocating device buffers is potentially unsafe due to the existence of an active trace", once a process, unless `TT_METAL_TRACE_ALLOC_TRACKING` is on). The 32-row captures allocate transients from A_1 on: the ops that take no output ("No allocation inside a step" below), among them MOE's `combine`, which tilizes the Cold rows (`tilize_with_zero_padding`, a `[32, dim]` fp32 transient) in A_{L+1} and H. They are freed within their capture, which is safe; `qwen4_layers_full` checks it on Qwen4's 40 layers with the real MoeStep (none alive after open, none in a capture's transients, and tt-metal's tracker lists as unsafe only kernel binaries of programs first compiled after the captures).

"No allocation inside a step" for TTNN means:

- Every persistent buffer (weights, KV, slots, hook outputs, the per-step tables written by the host) is allocated in steps 2–4.
- Every op is called with a preallocated output where it takes one (`optional_output_tensor`, `output_tensor`, `memory_config` with an output). Ops that take none allocate transient outputs and intermediates that are freed within the step; in traced segments their addresses are fixed at capture and replays allocate nothing. These transients come out of the reserve, which is why the reserve exists under `"auto"`.
- **Test** (DENSE/STACK, MOE): after a warm-up, record `allocator()->get_statistics(DRAM)` and `(L1)` `total_allocated_bytes` before and after a decode step, a score window and a prefill chunk; they must be equal. Wrap one step of each mode in `ttnn::graph::begin_graph_capture`/`end_graph_capture` (`ttnn/graph/graph_processor.hpp`): decode and score windows (traced) must show no buffer allocation; a prefill chunk's transient allocations must peak below `cache.reserve_mib`.

### 4.4 Activations, scratch, and Prefill Sweep store

One set of buffers per shape (32-row and prefill chunk R = `prefill.chunk_tokens`) is reused by every layer (§ 11.2 measures Qwen4's `activations` at ~1.50–1.62 GB across both shapes, including RoPE tables and step tables). At the 32-row shape, Hot Experts run in scan or compact mode (`HotExpertFfn::scan_bytes`); DEVEXP processes > 2R Hot rows of a chunk in several passes.

**R at open.** Every R-proportional item is sized at open for R = `prefill.chunk_tokens`, and so are the host buffers that scale with R (staging, the Cold job's x and y), which the memory ledger counts at the resolved R (`LedgerModel::prefill_per_row`, § 10.8). `cache.reserve_mib`'s default follows R: `max(600, R / 8 + 88)` MiB, 600 up to 4,096 and 1,112 at 8,192, keeping 88 MiB of headroom for post-capture kernel binaries (§ 4.3). With `prefill.sweep_tokens` above R, open also allocates the Prefill Sweep's store (below), and the host buffers that span a sweep's chunks are sized for `sweep_tokens` rows (§ 10.8).

**The Prefill Sweep's store.** Between its segment A and its step 6 (§ 3.2), a chunk's rows live in per-chunk device tensors (`streams_mid` `[R, 4·2048]` fp32, `ffn_x`, `shared_out`, MOE `hot_sum` `[R, 2048]` fp32, plus QSA/GR chunk-scoped intermediates and DEVEXP's flat prefill tables). The chunk shape's buffers are chunk 0's set; open allocates `W_max − 1` more sets (`W_max = prefill.sweep_tokens / R`), bound by assignment before chunk c's segments. Every segment still runs at R, so a step's transient peak and `cache.reserve_mib`'s rule stay unchanged.

- **Carry layers.** At an identity/carry layer (such as test stacks using `identity_stages` or a `testing::set_point_sink` that skips layers), `streams` leaves A(L) unchanged; in a sweep with `W > 1`, DENSE copies `streams` into chunk c's `streams_mid` at the end of A(L, c) and back at step 6 of L (`ttnn::copy` moves the pages unchanged, `src/dense/buffers.cpp`), costing nothing on production stacks where all layers run.

**Decision 23: a sweep's rows wait on the device, in per-chunk tensor sets bound by assignment.** *Why:* once SSD reads finish, a sweep is compute-bound (§ 10.7), so PCIe transfers for every layer would sit on the critical path; binding the role entries reuses every stage unchanged and copies nothing at real layers. *Rejected:* parking rows on the host; device-to-device copies between one working set and a store; step tables kept per chunk on the device.

## 5. Expert Cache slot layout

The slots hold the run's Coded Pack's Coded Form pages (`docs/formats.md` § Coded Pack), and the Hot path is `HotExpertFfn` on that pack's Hot kernel (§ 5.4): both come from the `moe::DeviceForm` that step `host_form` makes from `host.form` (`include/ttiom/moe/device_form.hpp`): `coded-pack.gguf` on `ttiom::ops::mxfp4_matmul` (`mxfp4`) or `coded-pack-bfp8.gguf` on `ttiom::ops::bfp8_slot_matmul` (`bfp8_b`). `MoeStep`, `moe::make_backend` and `HotExpertFfn` take the form (or its kernel) with Qwen4's `MoeShape` (`dim = 2,048`, `inter = 512`, `k = 8`, no clamp, no FP8 rounding); the reader's `Pack::coded` is its pack (§ 10.4), so the Expert Cache, Promotion and the Host Cache read it with no form logic. Dense weights, the embedding and the hyperparameters come from the Device Pack; the Cold path computes from the Host Variants in the Host Cache (§ 10).

`ModelDir::open` (`src/loader/model_dir.cpp`) requires the Coded Pack: a Model Directory whose manifest lists none, or whose Coded Pack fails the quick check, fails at startup step `model_dir`, before the device opens.

### 5.1 Slots per layer

Slot counts are POLICY's (`StrataPolicy::initial()`, `002-ENGINE/POLICY/spec.md` § StrataPolicy): `frac = min(1, cache_bytes / Σ_l slot_bytes[l] · 256)`, `slots[l] = floor(frac · 256)`; the whole slots left over go to the lowest layer first, as many as fit; a layer with `2 ≤ slots < 256` keeps one spare.

- Under **MXFP4**, one slot is **1,671,168 B** (`1,536` pages of `1,088 B`: 512 pages each for gate, up, and down). All 10,240 experts fit in **17.11 GB**, so at `context_length` up to 512k every expert is Hot (`S_l = 256`, no spare needed; § 11.2).
- Under **BFP8_b**, one slot is **3,342,336 B** (`3,072` pages of `1,088 B`: 1,024 pages per matrix). At 128k context, `Policy::initial` places ~7,894 experts (~77%) and keeps 1 spare per layer below 256 slots.
- `StaticPolicy` (Reproducible Mode) keeps no spare.

### 5.2 Slot tensors

- **One device tensor per (layer, matrix)**, gate, up and down: `UINT32`, ROW_MAJOR, DRAM interleaved, `[1, S_l, P, 272]`. CACHE's `SlotTensors` holds the three and the layer's slot count `count`.
  - `P = N·K / 2048` pages per slot for MXFP4 (`512` pages per matrix for Qwen4's `[512, 2048]` and `[2048, 512]`); `N·K / 1024` for BFP8_b (`1,024` pages per matrix).
  - A ROW_MAJOR page is one row of the last dimension: `272 u32 = 1,088 B`, holding two tiles (`docs/formats.md` § Coded Pack, Page layout).
  - Dim 1 is the slot count `S_l` (spare included).
- **Pages match the Coded Pack unchanged.** Slot `s` of a matrix holds pages `s·P … s·P + P − 1`, i.e. `BufferRegion(s · P · 1,088, P · 1,088)`, in the Coded Pack's page order, so a Promotion copies the matrix's bytes with no conversion (`002-ENGINE/plan.md` decision 10). `512` and `1,024` are multiples of the 8 banks, so every slot starts in bank 0, and `1,088 = 17 × 64 B` is DRAM-aligned with no padding. Rejected: DRAM-sharded slot tensors, which would scatter a slot across bank blocks.
- **Decision: opaque UINT32 pages.** No TTNN op can misinterpret the pages as float values, and `mxfp4_matmul` / `bfp8_slot_matmul` check `N·K / 2048 = P` (or `N·K / 1024 = P`).
- **Separate gate and up tensors** (fusing is left to PERF).
- **Residency** is a host map from `(layer, expert)` to slot (`ExpertCache::slot`, `residency`), stable between commits. There is no device slot map: picks are on the host (§ 3.3), so the host writes each layer's pick tables into preallocated device tensors.
- **Addressing & inactive slots.** Decode and score windows run `mxfp4_matmul` / `bfp8_slot_matmul` in scan or compact mode; prefill chunks run in grouped mode. `mxfp4_matmul` / `bfp8_slot_matmul` write `+0` into inactive slot places, and DENSE warms up and captures `B_L` while MOE's scan pick tables are all zero (§ 6.3).
- **Slot sum.** The 32-row scan sums its slots with `S_l + 1` `ttnn::add` calls on an `8 × 4` sub-core grid (`sub_core_grids`), keeping trace size to `6.1 KB` per add (`90.6 MiB` total at all-Hot `S_l = 256`, instead of `211.4 MiB` on the full grid; § 6.3). Prefill adds are eager and keep the full grid.
- **Prefill shapes are bucketed.** `devexp::prefill_passes` (`src/devexp/tables.hpp`) cuts each picked slot's rows into groups of 128 plus remainder size class (`≤ 32`, `≤ 64`, `65–96 → 64 + 32`, else `128`), bucketed by `Mg` and packed into passes up to `cap = min(S_l, 2R / Mg)` groups using `devexp::PrefillPlanner`. Per pass: `ttnn::embedding` gathers `x`, gate/up/down run grouped matmul, `ttiom::ops::write_rows` scatters fp32 outputs into the combine buffer `yall` `[k · R, K]` fp32 ROW_MAJOR (`8 × 2,048 × 2,048 × 4 = 134,217,728 B` at `R = 2,048`; zeroed once a call by ttnn's device fill), then the `k = 8` planes are tilized and added in rank order (`out = ((Y_0 + 0) + Y_1) + … + Y_7`) so bits match the 32-row path regardless of pass grouping.

### 5.3 Promotion protocol

A Promotion streams one expert's Coded Form pages into a slot, from the Coded Pack on the SSD through the reader (§ 10.4) or from a pinned Host Cache copy (decision 15 below), on CACHE's thread and CQ1 (§ 2), while steps run on CQ0. An expert is one contiguous region of `3 · matrix_bytes` (`1,671,168 B` MXFP4 or `3,342,336 B` BFP8_b) at `off(L, E)` (`docs/formats.md` § Coded Pack). `ExpertCache` takes the `const CodedPack&`, and `ExpertReader` submits parts to the reader at Promotion priority.

1. **Decide** (step thread, swap tick): `Policy::tick` returns Promotions; `ExpertCache::apply` queues them. When `Budgets.host.copies_feed_promotions` holds and a promoted expert has a resident, transient or lingering Host Cache copy whose read landed without failure, MOE pins that slot first (after `HostCache::check`, § 10.2's tick order) and passes it to `apply` beside the Decisions (decision 15). A Promotion with `replaces ≥ 0` targets its layer's spare slot. An initial load takes the next slot of its layer in `Placement::loads` order (the i-th load of a layer gets slot i), so the slot of every initially loaded expert depends on the placement alone, which keeps the Hot sum's slot order repeatable (§ 3.3). A refill after a failed load takes any free slot.
2. **Fence on the freed slot** (CACHE's thread): before its first write, CACHE's thread enqueues `wait_for_mesh_event(CQ1, E_free(s))`, where E_free(s) is the CQ0 event recorded at the commit that made slot s free. E_free is a device-only event (`MeshCommandQueue::enqueue_record_event`, no host notification), so no completion-queue reader polls for it (§ 2). CQ1 then writes only after the device has finished every step enqueued before that commit, the last ones that could read s. A slot never read since startup has no fence.
3. **Read and write** (CACHE's thread): with a pinned Host Cache copy, the slot's bytes are the source and nothing is read. Otherwise the reader reads the expert's range in parts of at most `reader.part_kib` into 4 page-aligned staging buffers in host RAM, one part each: CACHE's thread keeps up to 4 parts submitted, so part i + 1 is read while part i is written, and the next Promotion's first parts while the current one's last are (decision 8). The staging unit is `lcm(1,088, 4096) = 69,632 B`, and a part is whole staging units (`60 = 4,177,920 B` at the default), so every part is whole pages and aligned for direct I/O. Each part, or the Host copy's bytes, goes to the slot in write calls cut at whole pages, `max(page, write_bytes / page · page)` (`240 pages = 261,120 B` at default `cache.write_kib = 256` KiB). Pages go up unchanged into `BufferRegion(s · matrix_bytes, matrix_bytes)` of each matrix's slot tensor (§ 5.2).
   - Each call is `ttnn::copy_to_device(CQ1, bytes, slot_tensor, BufferRegion(...))`: a non-blocking write through CQ1's issue ring, which records nothing to the host, made only while the write gate is open (§ 2).
   - `cache.verify_checksums` checks the Coded Pack's per-matrix checksums, hashing each matrix across its parts with streaming XXH3 (`XXH3_128bits_update`).
   - Rejected: tt-metal's pinned transfer (`experimental::PinnedMemory`), which records a host-notified event that CQ1's reader polls.
4. **Ready** (CACHE's thread): when the last part's write call has returned, it records E_ready on CQ1 as a device-only event and puts the Promotion on the ready list.
5. **Commit** (step thread, `MoeStep::begin` → `ExpertCache::commit`, between steps only): for each Promotion on the ready list, map the expert to the slot, evict `replaces` (its slot becomes the layer's new spare and gets E_free recorded on CQ0 now), enqueue `wait_for_mesh_event(CQ0, E_ready)`, and return the Result. CQ0 waits for the writes on the device before any work enqueued after the commit.

**Invariant: no slot an in-flight step can read is ever written.** Residency never changes inside a step, so all layers of a step see one map.

- **Limits:** a layer has one spare, so at most one swap per layer is in flight; POLICY's `max_inflight` caps the total at 32 (`placement.strata.max_inflight`). CACHE rejects a Promotion with no free slot.
- **Cancellation & Failures:** a queued Promotion is dropped; one in flight stops at its next part boundary (`cancelled` Result). A read error, short read, checksum mismatch, or tt-metal exception keeps the expert Cold, frees the slot (`failed` Result), and warns `promotion_failed`.
- **Initial load and Reproducible Mode:** `Placement::loads` are Promotions with `replaces = -1` into the empty slots, committed as their last writes are enqueued, while requests run. Reproducible Mode calls `wait_initial_load()` before the first request, then `freeze()`; `StaticPolicy` has no spare.

**Decision 15: Promotion from RAM** (PROMOTE-FROM-RAM, `tiered`'s gate G1; § 10). When `copies_feed_promotions` holds (true for both `mxfp4` and `bfp8_b` Host Forms, since both read Coded Pack regions) and the expert has a resident, transient or lingering copy, landed and not already pinned, MOE pins that slot after `HostCache::check` and before `ExpertCache::apply`, which takes `cache::HostCopy` beside the Decisions; CACHE's thread writes the slot's pages straight to CQ1 (no read, no staging), under the same write gate, fences, checksums and commit. MOE unpins the slot at the Promotion's Result.

### 5.4 Hot path

- **`ttiom::HotExpertFfn`**, in `include/ttiom/devexp/hot_expert_ffn.hpp` and `src/devexp/hot_expert_ffn.cpp` (DEVEXP): constructor `(MeshDevice&, const moe::MoeShape&, int max_rows)`, static `scan_bytes(shape, slots, hot)` (`32 × (6 · inter + 4 · dim)` B per slot = `360,448 B` for Qwen4's `dim = 2,048`, `inter = 512`; plus, under `bfp8_slot_matmul` only, `8 × 32 × dim × 2 B = 1 MiB` of x copies where the layer has the compact variant), `allocate_scan`, `write_picks`, `enqueue` and `run`. Qwen4's `MoeShape` has `dim = 2,048`, `inter = 512`, `k = 8`, `swiglu_limit = 0`, `round_fp8 = false`. MOE reaches it through `moe::HotSeam`, whose device implementation is `RealHot` in `src/moe/adapters.cpp`.
- **Pick tables** (§ 3.3): the L2 mask `[1,1,1,S_l]` bf16 and weights `[1,S_l,32,1]` fp32 TILE for the 32-row scan, the compact variant's slot indices `[1,1,1,8]` u16 and weights `[1,8,32,1]` fp32 TILE (32 KiB a layer), and `src/devexp/tables.hpp`'s grouped-row tables.
- **Scan mode** (R = 32: decode, Score Windows, prefill steps of ≤ 32 rows, and up to 32 sessions' rows, § 8.2):
  1. `mxfp4_matmul` (or `bfp8_slot_matmul`) scan for gate and for up, with the shared x and bf16 outputs `[1, S_l, 32, inter]`;
  2. the elementwise chain: `silu(gate) · up · weight` in bf16/fp32 (`swiglu_limit = 0`, `round_fp8 = false`, so `h` stays bf16);
  3. `mxfp4_matmul` (or `bfp8_slot_matmul`) scan for down, with per-slot `h` `[1, S_l, 32, inter]` and an fp32 output `[1, S_l, 32, dim]`;
  4. the fp32 sum over slots in ascending slot order from `+0` (slot 0 plus `+0`, then slots 1, 2, …).

  The routing weight is applied to `h` before `w2`, so a row that did not pick an active slot gets exactly 0 there.
- **Compact variant** (R = 32, `QWEN-PERF/FIXES/DECODE-MOE-COMPACT`). A layer with more than `G = 8` slots whose `dim / 32` pages are whole DRAM bank rows (every all-Hot Qwen4 layer) has a second variant over the distinct picked slots only, its own `B_Lv1` capture (§ 6.1):
  1. **Groups.** Group `g < |used|` is the g-th distinct picked slot in ascending order; padding groups have weight 0 and take `mxfp4_matmul`'s padding index `0xFFFF` (which reads no W and gives `+0`), or, under `bfp8_slot_matmul`, repeat the last picked slot.
  2. **FFN.** Gate and up read the layer's `x` `[1,1,32,dim]` as `mxfp4_matmul`'s shared x, multicast once per call (`OP-MXFP4-MATMUL-COMPACT`); down reads the per-group `h`. Under `bfp8_slot_matmul`, `x` is first copied into each of the 8 groups (`[1,8,32,dim]` bf16).
  3. **Slot sum.** Group 0 plus `+0`, then groups 1 … 7, on the scan's small grid: bitwise identical to the scan (`devexp_device` "compact:" cases).

  `write_picks` at R = 32 takes the compact variant for `1` to `8` distinct picked slots (one Session's `k = 8`) and the scan for `0` or more than `8` (e.g. 32 Sessions). `HotExpertFfn::variant(layer)` reports the choice, MOE's `route` returns it, and DENSE replays that capture.
- **Grouped mode** (R = `max_rows`, prefill chunks): the passes of § 5.2, grouped `mxfp4_matmul` / `bfp8_slot_matmul` for gate, up and down, then `write_rows` back-scatter and rank-ordered add.
- **`ttiom::ops::mxfp4_matmul`**, `include/ttiom/ops/mxfp4_matmul.hpp`, `src/ops/mxfp4_matmul/` (`004-IQUANTS/OP-MXFP4-MATMUL`): decodes each active slot's/group's MXFP4 tiles once into L1 as bfp8_b and multiplies with `x` multicast from one core (LoFi, `fp32_dest_acc_en`, `math_approx_mode = false`, ascending K-tile reduction). Allocates nothing; `bfp8_slot_matmul` shares its `SlotMode` and slot/pick-table dataflow for BFP8_b pages.

  ```cpp
  enum class SlotMode : std::uint8_t { scan, grouped };  // Mxfp4Mode = SlotMode
  void mxfp4_matmul(Mxfp4Mode mode, const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& select,
                    const ttnn::Tensor& out);
  ```

## 6. Trace strategy

Constraints (`research/tt-metal-op-coverage-facts.md` § 4; `tech_reports/AdvancedPerformanceOptimizationsForModels/TraceCorrectness.md`): no host reads, writes or event syncs inside a capture; programs compiled before capture; fixed buffer addresses; nothing allocated after capture may be needed across replays; ops with compile-time-constant arguments recompile, so per-step values go in tensor arguments.

### 6.1 Per mode

| Mode | Traced | Eager |
|---|---|---|
| Decode, score windows, prefill steps of ≤ 32 rows (the 32-row shape) | per layer L: **segment A_L** = MoE `combine` of layer L−1 (with the L3 tilize), Shared + routed and FFN GR write; at L = 1 the Engram block (with the E tilize); then GR attention read, mixer (GDN or QSA), GR attention write, GR FFN read and router up to the staging copy (§ 11.1); A_0 starts with the E0 tilize instead. **Segment B_L** = the Shared Expert and MoE `hot` (`HotExpertFfn`'s device part). **Segment H** = MoE `combine` of the last layer, Shared + routed, FFN GR write, final GR read, head and greedy `argmax`. 81 traces, plus B_L's compact variant where its layer has one (§ 5.4); only device phases inside them (§ 1.5) | the host phases (`route`, `cold`, Engram `upload`, the host top-8) with their writes and readbacks between replays (E0, P, E, L1, L2, L3, T); host sampling after the step for non-greedy sampling; after the step, `logits_rm` fill + 32-row argmax when a greedy entry of `sample`'s list is not the head row (§ 3.4) |
| Prefill chunks (> 32 rows) | none | every op, at the chunk shape |

- **Why per-layer segments.** Each layer has one blocking readback (L1) and two host phases with writes (`route` with L2, `cold` with L3) that the next device work depends on (§ 3.2), and a trace can hold none of them, so a layer splits into the two segments around them, and the hooks into phases that fall on either side (§ 1.5). Rejected: one trace per step; eager decode.
- **Why prefill is eager.** A chunk's device time and CPU time dwarf host dispatch; DEVEXP's grouped-row shapes vary with the chunk's picks; and a 2,048-row capture would need its own trace memory.
- One set of traces serves decode, score windows and short prefill steps: they share the 32-row shape, and the valid rows, positions and phases are data (padding rows are zeros and write no state).
- **B_L variants.** Where a layer has the compact variant (§ 5.4), B_L has two captures: variant 0, the scan, in the step order (`segment_order`, `B_L`), and variant 1 beside it (`B_Lv1`), from `MoeHook::variants(layer)`. `MoeHook::route` returns the variant its tables are for, and DENSE replays that capture, or runs it eagerly with `MoeDeviceInput::variant`; a sweep's chunks are variant 0. A wrapper hook forwards both; one that forwards `route` but not `variants` has no capture for variant 1, and the replay throws `std::out_of_range`.

### 6.2 Values written between replays

Every value that changes between replays is a preallocated device tensor written by the host on CQ0 between replays (`P`, `E0`, `E`, `L2`, `L3`, § 3.5 and § 11.1 Step tables); no op in a traced segment takes a per-step scalar. A P, L2 or L3 tensor is written only when its bytes change (§ 3.5): the replay reads the same fixed address either way, and the tensor still holds the bytes of its last write.

- **Ops whose behaviour depends on position or length take tensor arguments**: QSA RoPE cos/sin by `ttnn::embedding` from `qsa.positions`, `topk_large_indices` with `qsa.windows` (`row_range_tensor`), `qsa_attention` with `qsa_index_list`, `gdn_step` with `gdn.parts`, `write_rows` / `write_tile_rows` with step-table targets, and `read_tile_rows` with `head_row`.
- **Command queues.** CQ0: every trace replay, every eager op, the writes and readbacks above, and `wait_for_mesh_event` on CACHE's E_ready events. CQ1: Promotion writes and their waits on E_free (§ 5.3). On the device, CQ1's writes slowed trace replays by 2%; on the host, the write gate keeps decode overhead to ≈ 1%.

### 6.3 Capture and trace region

- Capture runs at the end of `LayerStack::open`, after every allocation including the Expert Cache (§ 4.3), with the hooks prepared; every segment runs once eagerly, in step order, at the chunk shape and then at 32 rows, so its programs are compiled, then every segment is captured on CQ0 (§ 4.3 item 5). DENSE calls the hooks' device phases inside both runs and no host phase in between, so MOE's scan pick tables are still all zero, as `prepare` left them: the scan reads no slot before it is loaded (§ 5.2). The warm-up runs on zero inputs with every row padding; DENSE calls `reset()` after the capture. The all-zero masks make `mxfp4_matmul` read no slot page and write zeros. Grouped mode runs before the captures too, and reads slot 0, which may not be loaded yet: the chunk-shape warm-up writes one pick of weight 0 on slot 0 (`hot_phase` in `src/moe/moe_step.cpp`), so the prefill ops run once, and the compact variant runs on zero weights; their results are discarded. Grouped `mxfp4_matmul` allocates no program-cache buffer, so § 4.3 item 5's rule holds. The compact variant's warm-up and capture (§ 5.4) run on its tables as allocated: weights 0 and, under `mxfp4_matmul`, every index the padding index `0xFFFF`; under `bfp8_slot_matmul` the indices are 0 (reading slot 0 with weight 0, overwritten by any later `B_L`).
- **Trace region: 160 MiB** (`device.trace_region_mib`). Qwen4's 81 captures with the real MoeStep at all-Hot `S_l = 256` with the slot sum on its 8×4 sub-grid are `90,611,712 B` (`86.4 MiB`, largest `B_0` `1,654,784 B`; `qwen4_layers_full`). With B_L's compact variant (§ 5.4) and DRAM-sharded dense weights they are `121` captures totaling `98,566,144 B` (`94.0 MiB`; at 32 Sessions × 4K `98,902,016 B`, `94.3 MiB`, `1.5 ×` = `141.5 MiB ≤ 160 MiB`), so the `160 MiB` default stays. Both scan and compact are captured regardless of `sessions`.

## 7. TTNN and custom device ops

Qwen4's per-layer op sequence, reuse verdicts, and custom ops (`OP-GDN-STEP`, `OP-QSA-ATTENTION`, `OP-QSA-INDEX-LIST`, `OP-BLOCK-NORM-GROUPS`, `OP-BFP8-SLOT-MATMUL`, `OP-MXFP4-MATMUL`, `OP-TILE-ROW-READ`) are documented in § 11.1. The experimental TTNN ops reused on one Blackhole card (`962a1f71e69` baseline, `research/tt-metal-op-coverage-facts.md`) are:

- `experimental::topk_large_indices`: Blackhole-only, `k = 512` (multiple of 16), used with per-row `[start, length)` `row_range_tensor` (`TTMETAL-TOPK-ROW-RANGE`, § 11.1 row 22).
- `experimental::indexer_score_dsa`: Blackhole-only (`fp32_dest_acc_en = false`, `H = 4` padded to 32 for QSA, `HiFi2`, `row_kv_len` and `kv_start`/`kv_len` tensors; § 11.1 row 21).
- `ttnn::transformer::chunk_gated_delta_rule`, `experimental::kda::qkv_causal_conv1d_silu`, and `experimental::kda::sigmoid_gated_rms_norm`: GDN prefill and output (§ 11.1 rows 10, 12, 14).
- `experimental::rotary_embedding_llama`: interleaved prefill mode for QSA/indexer partial RoPE (`src/dense/rope.hpp`, § 11.1 row 17).

## 8. Multi-session batching, KV I/O, and multi-card readiness

### 8.1 Multi-session batching (up to 32 sessions)

`002-ENGINE/BATCH` fills the free rows of the 32-row decode tile with other sessions (ADR "Decode uses full 32-row tiles"). A **Session** is one of the KV/state sets (index `0 .. N − 1`, `N = sessions + prompt_cache.device.sessions`), each with its own positions, QSA KV and pooled index keys (`QsaState`), GDN Recurrent State and conv history (`GdnState`), Engram conv history (`EngramHistory`) and hash history, and MoE counters; a request runs in one Session from admission to its `final`.

#### 8.1.1 Per-Session state and op decisions

- **Per-Session device state** (§ 11.1–§ 11.2): each Session owns `11,220 B × C` (`qwen4.kv_format = bfp8_b`, or `21,120 B × C` `bf16`) of QSA K, V and pooled index keys plus a fixed `66,173,952 B` point state (`30 × 32 × 128 × 128` fp32 GDN Recurrent State, `30 × 3 × 8,192` fp32 GDN conv history, `9 × 8,192` fp32 Engram conv history, `10 × 3 × 128` fp32 QSA index-key tails). All `N` Sessions fit in shared `[N, ...]` / `[U, 2, S, 256]` tensors so one 32-row capture serves any active mix of Sessions:
  - `OP-GDN-STEP` takes the step's `gdn.parts` table `(set, first_row, rows, commit)` and updates each part's own Session state.
  - `indexer_score_dsa` scores the span `[floor32(qsa.kv_start), ceil32(qsa.kv_len))` across `QsaState`'s pooled keys using per-row `qsa.row_kv_len`; `topk_large_indices` takes `qsa.windows` (`row_range_tensor`) so ties and results depend only on the row's own Session range; `qsa_index_list` emits `u · S + p` absolute rows for `qsa_attention`.
  - `OP-TILE-ROW-READ` + `HeadReadback`: segment H runs the 1-row argmax for `head_row`, while `sample(rows)` triggers eager `logits_rm` fill + 32-row argmax when other unconstrained greedy rows are requested (§ 3.4).
  - Prefill chunks (> 32 rows) always belong to one Session (decision 3).

#### 8.1.2 `Step`'s per-row fields

```cpp
struct Step {
    Mode mode;                               // v1; with per-row fields: row 0's mode
    std::span<const int32_t> tokens;
    int64_t start_pos;                       // v1; with per-row fields: row 0's position
    Logits logits;
    std::span<const int32_t> sessions;       // per row: the row's Session, 0 .. sessions-1
    std::span<const int64_t> positions;      // per row: the row's position in its Session
    std::span<const Mode> modes;             // per row: Decode, Score or Prefill
    std::span<const std::uint8_t> logit_rows;  // per row, with Logits::All: 1 = logits() returns the row
};
```

- **Empty fields** mean every row is Session 0, at `start_pos + i`, with the step's `mode` (`../plan.md` § Interfaces): v1's step. `sessions`, `positions` and `modes` are set together or not at all; an empty `logit_rows` with `Logits::All` means every row.
- **A mixed step** (rows of several Sessions, or of several modes) has `mode` = `modes[0]` and `start_pos` = `positions[0]`, kept for v1's readers; the runtime and the hooks read the per-row fields. `LayerStep.phase` per row follows `modes` (Decode → decode, Score → score, Prefill → prefill). `Logits::All` with `logit_rows` reads back the marked rows (the score windows' rows, contiguous by § 8.1.3's order) and `logits()` returns them in row order; decode rows are sampled by `sample(rows)` (SAMPLING); `Logits::Last` needs one Session.
- **`check_step`'s rules** (per-row fields set), each a `std::invalid_argument` before any device call:
  1. the four spans have `tokens.size()` entries (`logit_rows` may be empty);
  2. every session is in `[0, Config::sessions)`;
  3. each Session's rows are contiguous, at consecutive positions, the first at that Session's `position(s)` or at 0 (a restart); a restore sets `position(s)` (§ 8.1.7);
  4. one mode per Session: Decode 1 row, Score ≤ 16, Prefill ≤ 32 in a step of several Sessions and ≤ `sweep_tokens` in a step of one (`chunk_tokens` without sweeps; over `chunk_tokens` it runs as a Prefill Sweep, § 3.2);
  5. more than 32 rows only with one Session (a prefill chunk, decision 3);
  6. every position + 1 ≤ `context_length`;
  7. `logit_rows` only with `Logits::All`; `start_pos` and `mode` equal row 0's.

  At most 32 Sessions follows from rules 2 and 4 (32 rows). ENGRAM-SESSIONS' need (each Session's rows consecutive, from its next position or 0) is rule 3.

#### 8.1.3 Scheduling rules

Decision 3: a prefill chunk over 32 rows holds one Session's rows; decode rows, score windows and short prompts of several Sessions share the 32-row steps. SCHEDULER's one host function chooses the next call (`window(parts)`, `prefill(session, ids)`, `end_prompt(session)`, `sample(rows)`, `reset(session)`):

1. **Chunks and 32-row steps alternate; the chunk size is chosen at its turn.** While any running request has a part ready (a decode row, a score window, a short prompt), at most one prefill chunk runs between two 32-row steps. Prefilling Sessions take chunk turns round-robin in admission order, one chunk a turn, so a short prompt behind a long one waits one chunk per prefilling Session. A chunk takes min(rows left, S) rows: S = `prefill.chunk_tokens` if no other running request has a part ready at that choice, else `prefill.shared_chunk_tokens` (clamped to the chunk); in Reproducible Mode at `sessions` > 1, always the shared size. A part that becomes ready during a chunk waits for its end and shrinks only the next chunk; a chunk never yields between its layers. Where S is `prefill.chunk_tokens` and more than `prefill.chunk_tokens` rows are left, the call is a Prefill Sweep of min(rows left, `prefill.sweep_tokens`) rows (§ 3.2). It is chosen, waited for and never yields as a grown chunk does. With `prefill.sweep_tokens` equal to `prefill.chunk_tokens` there is no sweep. Rejected: the runner asking the loop for readiness (two places holding the rule), re-splitting the prompt at every turn (state to keep in step with the runner). Worst-case wait of a decoding Session: one shared-size chunk, ≈ 25.3 s at the default 2,048 (81 tok/s measured), ≈ 8.3 s at 512.
2. **Packing a 32-row step.** Parts are decode (1 row), score window (≤ 16 rows: a score request's score windows of 16 consecutive positions, its last one shorter, as v1), short prompt (a prompt's whole tail of ≤ 32 rows, or with the Prompt Cache on a cut part of ≤ 32 rows, rule 7). At most one part per Session per step. Parts are taken oldest-ready first (the step at which the part became ready, ties in admission order) while their rows fit in 32; a part never splits, and one that does not fit waits for the next step, where it is older than the new decode rows. Rows are placed score windows first, then short prompts, then decode rows, each in admission order.
3. **Admission** as v1's queue: FIFO; at a step boundary, while fewer than `sessions` requests run, the head request passes v1's start checks, then takes a free Session and `reset(session)`. With the Prompt Cache off it is the lowest free one. With it on (006-CACHE/ENGINE-RESTORE, `src/engine/cache_lookup.hpp`) the cache picks only which free one, never which request: a generate takes the idle Session with the deepest in-place match of its prompt, else the least recently used (never used first; a score without `start` always this one, a score with `start` chooses as a generate of `tokens[0..start]`), and instead of the reset restores the deepest usable R there (in place, or rows and a point from the host Tier, § 8.1.7), so its prompt calls start at R. A 33rd request queues.
4. **Cancel point:** the next step boundary. The request's rows leave later steps; a prompt in chunks gets `end_prompt(session, false)` (it ticks, as v1); its `final` follows.
5. **The tail rule at each turn:** with L rows of a prompt left, its next call is a chunk at the chunk shape if L > 32 (of min(L, S) rows, rule 1), else a short-prompt part of L rows at the 32-row shape; at `sessions` = 1 the tail is always a chunk (v1). A prompt of ≤ 32 tokens is one short-prompt part.
6. **Path rule:** outside Reproducible Mode, at `sessions` > 1, a chunk's size depends on whether another Session had a part ready at its turn (rule 1), so a request's chunk sizes and its tail's shape can differ from those alone, unless `prefill.shared_chunk_tokens` equals `prefill.chunk_tokens` and `prefill.sweep_tokens` resolves to the chunk. Its other calls (mode, logits or sample) depend only on that request and the configuration. With the Prompt Cache on, a generate's marks and end of prompt are part of the request (its calls are cut at them, rule 7), and a restore's start position is part of the cache state. Reproducible Mode keeps the full guarantee: every chunk has the shared size, so the calls a request's rows take depend only on that request and the configuration, never on load. Growing only while no other Session has a part ready is what keeps a grown chunk safe at `sessions` > 1: a decoding Session waits at most one shared-size chunk. At `sessions` > 1, a shared size of 512 is the recommended setting when decode latency matters (worst wait 25.3 → 8.3 s, prefill 81 → ≈ 62 tok/s while sharing, an estimate: the per-chunk dispatch stays and the device time shrinks with R).
7. **Restore Points and the cuts** (006-CACHE/POINTS; `src/engine/scheduler.hpp`, Session positions, a point at R holding the KV/state of tokens [0, R)). With the Prompt Cache on, a generate's prompt call is cut, inside the offer of rule 5 (`cache_feed`), at the first mark, end of prompt H or Q (below) that `KvPolicy::readable(R, R + 1)` is false for, or kept segment end (`CacheTargets::keep`) for which neither R nor R − 1 is so readable (`src/model/kv_policy.cpp`, Qwen4: `readable` at every point); the cut call is a chunk, or at `sessions` > 1 a short-prompt part when of ≤ 32 rows, though not the prompt's tail. A point after a call [first, end) (`call_points`) is a mark, H or segment end R with first < R ≤ end, R within `point_reach`, and `readable(R, end)`; a segment end needs `segment_gap` (1,024) from the previous point and before the next H, mark or P, and none follows H, except Anchor and the start of the last message before H (`CacheTargets::keep`, `kept_points`), and `Q` (`CacheTargets::pre_token`, `pre_token_point`). One point per position, a mark before H before a segment. The end of generation is a point (`final_point`). With the cache off every call and `full_from` are as without it, with no point.

**Prefill Sweeps under these rules.** A sweep is a chunk turn whose size rule 1 grows past the chunk, so rules 1–6 and the Epic's Exclusions stay as they are:
- **The wait bound holds.** A sweep starts only when no other running request has a part ready. A running decode or score request always has one between steps, so no sweep starts while another Session decodes or scores, and such a Session still waits at most one shared-size chunk. Prefilling Sessions take their turns round-robin as before, each turn possibly a sweep.
- **What a sweep delays:** a request that arrives during it is admitted at the next step boundary (rule 3), the sweep's end, and its first part waits that long, as behind a grown chunk. A 32,768-row sweep is ≈ 330 s at ≈ 100 tok/s (an estimate, § 10.7), against 142 s for run (d)'s 8,192-row chunk. A deployment that needs a shorter first-token wait under load lowers `prefill.sweep_tokens`, as it lowers `prefill.chunk_tokens` today.
- **Reproducible Mode:** at `sessions` > 1 every chunk has the shared size, so no sweep runs (and `"auto"` turns sweeps off, § 10.9); at `sessions` = 1 a sweep's rows and chunks depend only on the request and the configuration, so rule 6's guarantee holds, and a sweep gives the bits of the chunk steps it replaces (§ 10.7, Accuracy).
- *Rejected:* a sweep while another request has a part ready (that part would wait W chunks, breaking rule 1's bound); yielding to 32-row steps between a sweep's layers (the per-layer yielding the Epic excludes).

**Under streaming** (005-SSD-STREAMING/BATCH-STREAM): rule 1 stays as it is. A streamed chunk's reads all land within its call, since each layer's `cold->wait()` waits for them, and its stream slots go back to the reserve at each layer's end (`HostCache::end_stream`, § 10.7). So no prefill stream read is queued while a 32-row step runs, and decode demand reads never wait behind one. What a decoding Session sees across another Session's chunk is one long token interval: `batch-speed`'s `chunk_stall_ms_p99` (`docs/PERF.md` § 32 Sessions). Tests: `host_engine_sessions` "step choice, streaming rule at 32 lanes"; `moe_step_host` "MOE stream: after a chunk step or a sweep no read is open".

**Why a Session's tokens in Reproducible Mode equal those alone** (decision 1: the same configuration, one request). With the same configuration the layout, the slot counts and the static Placement are the same. The scheduler gives the request the same calls (rules 5 and 6), possibly in another Session slot, so its rows have the same tokens, positions, modes and part sizes. Each per-row state then goes through a rule of § 8.1.5:
- GDN, QSA, and Engram state: per-Session regions/slices and per-row tables (§ 8.1.5 row 4);
- Engram look-back (row 7);
- MoE: the Cold path the same for every row (row 1), the Hot scan mode (row 2), single-Session chunks (row 3), the combine order (row 5), and the frozen Placement (row 8);
- sampling (row 6).

The slot index only shifts absolute rows and addresses, which no op's arithmetic depends on (row 4's slot-independence test). Row 9 checks the whole.

The Prompt Cache is off in Reproducible Mode unless `prompt_cache.reproducible`. With it on, a request's calls depend on the configuration and the cache state: a hit starts its prompt calls at R (their chunk boundaries move) and gives it KV computed by earlier requests' calls, so a hit and a miss may give different tokens; for a given cache state the guarantee above holds. `engine_cache_exact` checks that a restore from the host Tier gives the bits of the same Session continued in place.

#### 8.1.4 Tick and heat rules

Decision 5: one swap tick after every 32-row step with at least one decode or score row, whatever its row count; a Session's prompt ticks once at `end_prompt(session)`; decay stays per token, the Strata constants unchanged.

- **Prefill chunks** have no tick (v1). Their rows, and a short prompt's rows in a shared step, add to their Session's prompt count. `end_prompt(session)` makes one `prefill` tick of that count (cancelled prompts too, as v1), and its trace session is that Session's request number.
- **A mixed step's tick:** `Tick.tokens` = its decode and score rows; `Tick.phase` = decode if any row is a decode row, else score. A step of prompt rows only has no tick of its own.
- **Heat per row by its phase:** a decode or score row adds +1 per pick in rank order; a maximal run of consecutive prefill rows of one request number is one chunk (+count per expert, ascending id), as v1 per chunk. A uniform step is one run, so v1's golden scenarios are unchanged.
- **Decay** per token: `counter_ += tick.tokens`, ×0.9 at 256, as v1.
- **`MoeStep::begin`'s session count from `start_pos == 0`** is replaced by request numbers taken at `reset(session)`, the implicit reset of a Session row at position 0 included, so a direct `LayerStack` user counts as v1's `start_pos == 0`: each row of a Session reset since its last step takes the next number (MOE-SESSIONS' Spec).
- **`LayerStep`** carries per-row `sessions`, `positions` and `phases` (row order), empty for a uniform step; its scalars are row 0's.
- **Host tier per step kind** (§ 10.2 `tiered` rule 4, § 10.7). The step kind is `LayerStep.tokens` ≤ 32 (MOE's `decode_rows`); there is no separate marker. A 32-row step follows the decode rules whatever its rows' phases: its transients, a short-prompt row's included, are admission candidates at its tick. A chunk step never admits or evicts. A step of short-prompt rows only has no tick: its transients are released at its end and linger in the reserve until a later pick takes them back (`touch`). There is no per-Session residency state.
- **Per-Session counters:** tier picks per row's Session (`MoeCounters` `counters(session)`), and each layer's stall split among the Sessions of its rows in proportion to their waiting Cold picks (Offline or joined; by rows when there are none), so the shares sum to the step's stall. They appear in each `final.stats` (`docs/engine.md` § Request statistics).
- **Usage Profile:** +1 per pick of every row; `learned_tokens` += the step's valid rows at layer 0, whatever the Sessions.
- **Effect of unchanged constants** (an estimate):

  | decoding Sessions | ticks per generated token | swap decisions per token | decay per token | decay per step |
  |---|---|---|---|---|
  | 1 | 1 | ≤ 40 (one per layer) | ×0.9 per 256 tokens | every 256th step |
  | 32 | 1/32 | ≤ 1.25 (40 a step) | ×0.9 per 256 tokens | every 8th step |

  So heat decays as fast per token, but the Expert Cache can follow each Session's experts 32× less often per token.

#### 8.1.5 Row independence

| # | Rule | Components | Owner | Test |
|---|---|---|---|---|
| 1 | every Cold row takes the ordered `HostKernel` sweep (`rows_dot` / `bfp8`), independent of other rows or Sessions | `HostKernel` | HOSTEXP / MOE | `host_hostexp_mxfp4`, `host_hostexp_bfp8` |
| 2 | Hot scan mode: other rows add exact zeros, sums in slot order | `HotExpertFfn` decode | MOE-ROWS | `test_devexp_device.cpp`: "decode scan: a row's output is the same bits alone and among 31 other rows" |
| 3 | Hot grouped prefill: a chunk holds one Session | `check_step` rule 5, the scheduler | ROWS (rule), SCHEDULER (calls) | ROWS' `check_step` host test (a chunk of two Sessions throws); SCHEDULER's step-choice unit tests |
| 4 | Qwen4 per-row device independence (GDN parts, QSA lists/pools/attention tree combine, matmuls, norms; § 11.4) | `LayerStack`, Qwen4 stages & ops | QWEN4 | `qwen4_qsa`, `qwen4_sessions` (§ 11.4) |
| 5 | combine order per row: Cold in ascending expert id, Hot in slot order, then Hot + Cold, then `bf16(routed + shared_y)` | MOE | MOE-ROWS | § 3.3 |
| 6 | sampling: each row with its own settings, seed and position, from one readback | `LayerStack::sample(rows)` | SAMPLING | `test_dense_head_sampling_host.cpp`: an entry's id is independent of the list's other entries |
| 7 | Engram look-back per Session | `Lookup`, `Hasher` | ENGRAM-SESSIONS | `test_lookup_host.cpp` |
| 8 | Reproducible placement: the static Placement follows the configuration's budget, loads before the first request and never changes | `MoeStep`, `StaticPolicy` | MOE-SESSIONS | host tests; `qwen4_engine_repro` |
| 9 | end to end: each Session's tokens in Reproducible Mode equal those alone | the engine | TESTS | `qwen4_engine_repro`, `batch_repro` |
| 10 | union reads: a 32-row step's split and reads cover the union of its rows, one demand read per distinct Offline Expert per layer, a loading one joined, each expert computed once over all its rows | MOE `route` | BATCH-STREAM | `moe_step_host`: "MOE miss: 32 Sessions' decode rows read each distinct Offline Expert once and join a loading one once" |
| 11 | waves: when a layer's distinct Offline Experts outnumber the free reserve, a slot is reused only after its expert's last down block, in § 10.3's reuse order; every row still sums in ascending expert id | MOE, `HostKernel` | OFFLINE-MISS/WAVES, BATCH-STREAM | `moe_step_host`: "MOE miss: 32 Sessions over 20 Offline Experts in a 4-slot reserve"; `moe_waves_kernel` |
| 12 | tier-independent sums: in Reproducible Mode a Session's ids do not depend on the cap (transients always released, no prefetch) | the engine | BATCH-STREAM | `moe.reproducible_tier` `host` (§ 11.4) |

#### 8.1.6 Accuracy outside Reproducible Mode

Decision 6: when experts sit Cold or Offline (e.g. under `bfp8_b` or at 1M context), other Sessions' picks change heat and the Hot set. With `mxfp4` up to 512k context, all 10,240 Qwen4 experts fit in the Expert Cache (§ 11.2).

#### 8.1.7 KV I/O and restore

The `Backend` copies a Session's KV and recurrent/history state to and from plain host bytes, so the Prompt Cache can save it and later resume the Session at position R (`include/ttiom/engine/backend.hpp`: `read_rows`, `write_rows`, `read_point`, `restore`); `DeviceBackend` calls `LayerStack`'s, which forward to `SessionState` (`src/model/dense/session_state.hpp`). The byte layout, readable R and restore token count are Qwen4's `KvPolicy` (`src/model/kv_policy.cpp`, `src/model/kv_layout.hpp`):

| Object | Layout | Device size |
|---|---|---|
| `KvPolicy` (`Qwen4KvPolicy`) | `format` 2 (`qwen4.kv_format` `bfp8_b`) or 3 (`bf16`), `row_align` 32, restore ids 2 (Engram `HashPolicy::history()`) | — |
| rows `[first, end)` | whole 32-position groups: per QSA layer K head 0, K head 1, V head 0, V head 1 (raw tile pages), then its pooled-key rows as 4 tile-row slices each | 5,744,640 B per 512 positions (`bf16` 10,813,440) |
| point at R | per GDN layer its Recurrent State block; per GDN layer its 3 conv rows; the Engram history's 9 rows; per QSA layer its 3 index-key tail rows; raw fp32 | 66,173,952 B at every R |

**Reach (`QwenReach`, `src/model/kv_reach.cpp`, `src/model/model.hpp`).** Qwen4 has no window ring: its point state exists only at the Session's current position, so `QwenReach` keeps the position, `point_reach` is it, and an in-place restore is accepted only at `R = position` (nothing changes); any other R writes the rows `[0, R)` and a point (`src/model/dense/kv_io.cpp`). `FakeBackend` drives the same rule.

**Restore** (`restore(s, R, tail, point)`). Checks Session, `0 ≤ R < context_length`, `tail` of `min(restore_ids, R)` ids, `point` empty or `point_bytes(R)`, and in-place reach. `R = 0` is `reset(s)`. Otherwise:
1. `EngramStage::seed(s, R, tail)`: seeds the Engram Hasher's 2-id history at R.
2. Reset host state: flush trace rule, `MoeStep::reset(s)`, clear `sample` state.
3. `LayerStack::restore(s, R, point, source)`: updates `SessionState` position to R and uploads rows/point into the Session's slots.
4. `KvReachRule::restored(s, R, with_point)`.

After `write_rows` on `s`, only `write_rows`, `restore` and `reset` may follow on `s` until a restore or reset.

### 8.2 Two to four cards

- **Multi-card readiness:**
  - DENSE opens a `MeshDevice` (`open_device`); ops take mesh tensors (1×1 mesh today).
  - Device Pack tiles are stored in logical order, allowing tensor-parallel splits by rows or columns.
  - One `ExpertCache` per card (per-card slot tensors, CQ1, write gate), one `HostCache` and one `Reader` per host (`Budgets.cards`, `Placement.cards`, `Promotion.card`, `Eviction.card`, `Drive::card_links`). `static`, `strata` and `tiered` refuse `cards.size() != 1` today.

## 9. Placement Policy inputs

The Placement Policy (`ttiom::placement::Policy`) is pure and runs on the step thread (`002-ENGINE/POLICY/spec.md`). Each input and output of `002-ENGINE/spec.md` § Memory and placement:

| Input or output | Produced by | Available at | Reaches `Policy` through |
|---|---|---|---|
| phase (prefill, decode; score kept apart) | ENGINE (request kind), DENSE (`Step.mode`) | step begin | `LayerStep.phase`, `Tick.phase` (MOE maps `Mode` to `Phase`) |
| chunk length (tokens in the step or window) | DENSE (`Step.tokens.size()`) | step begin | `LayerStep.tokens`, `Tick.tokens` |
| layer | DENSE (`MoeInput.layer`) | each layer's MoE `route` and `cold` | `LayerStep.layer` |
| picked experts and gate weights | DENSE: router scores on the device, top-8 and weights on the host (§ 3.3) | each layer, after the router readback | `MoeInput.picks`/`weights` → MOE → `Policy::observe(LayerStep{experts, weights})` |
| residency | CACHE (`ExpertCache::slot`); HOST-CACHE (`HostCache::find`, § 10.3) | each layer, fixed within a step (commits only between steps) | `LayerStep.on_device` and, with the Host Cache, `LayerStep.tiers` (MOE's split, § 10.6), and the `Result`s of finished Promotions and Host Cache loads |
| budgets | CACHE (`ExpertCache::budgets()`: slot bytes per layer, cache bytes from allocator statistics), per card; the ledger and `placement::host_classes` (`Budgets.host`, § 10.8); READER (`Budgets.drives`) | startup, after every other allocation | `Policy::initial(Budgets, UsageProfile)` |
| measured transfer costs | CACHE's thread (`Result.bytes`, `queue_ms`, `read_ms`, `upload_ms`; `upload_ms` ends when the last write call returns and includes the time the write gate was closed, § 5.3); the Host Cache's loads (`upload_ms` 0) | when a Promotion's last write is enqueued, or a Host load lands; delivered at the next commit | `Tick.results` |
| Host Cache transients | HOST-CACHE (`HostCache::transients()`) | at the tick | `Tick.transients` |
| I/O state: unstarted bytes per priority, drive rates | READER (`Reader::snapshot()`, through MOE's `Backend::io()` on the Step Thread) | at the tick | `Tick.io` |
| prediction hints | none (`Tick.hints` is always empty) | — | `Tick.hints` |
| Usage Profile counts | POLICY (`UsageProfile`, shipped + learned) | startup | `Policy::initial` |
| **Promotions** (`Decisions.promote`) | `Policy::tick` | at the swap tick (§ 3.4) | MOE → `ExpertCache::apply` → CQ1 writes → committed at a later step begin (§ 5.3) |
| **Evictions** (`Decisions.evict`; also `Promotion.replaces`) | `Policy::tick` | at the swap tick | applied at the commit of the replacing Promotion, or the next commit for a standalone Eviction |
| **Host Cache loads** (`Decisions.prefetch`, with ids; the fill: `Placement.host_loads`) | `Policy::tick`, `Policy::initial` | at the swap tick; the fill after `ready` | `HostCache::apply` → the reader at prefetch priority; answered with a Result (`ExpertCache::apply` ignores them, as in v1) |
| **cancellation** (`Decisions.cancel`, Promotion or Prefetch ids) | `Policy::tick` | at the swap tick | `ExpertCache::apply` (Promotions), `HostCache::apply` (prefetches); answered with a `cancelled` or `done` Result |
| **Host Cache admissions, evictions, releases, tail duplicates** (`Decisions.admit`, `host_evict`, `release`, `tail_set`, `tail_clear`) | `Policy::tick` | at the swap tick | `HostCache::apply`, state and flag flips (§ 10.3) |
| **heat order** (`Policy::heat()`) | the Policy, after `tick` | at the swap tick | `HostCache::set_heat`, the wave reuse order (§ 10.2, decision 3) |

The trace recorder (`TraceRecorder`, POLICY, written in FORMAT's routing trace format) records per step and layer: session, phase, position of the first token (row 0's; with the per-row request numbers, positions and phases when the rows are not uniform, § 8.1.4), token count, layer, picks and gate weights, `on_device` per pick, and the layer timings `cpu_ms` (Cold Experts), `device_ms` (device wait, with `overlap = false`) and `layer_ms`; per tick: phase, tokens, the request number it belongs to, the Results with their transfer costs, and the decisions; from routing trace 2.1 also each pick's tier and, per tick, the Host Cache's transients, the I/O snapshot and the Host Cache decisions (§ 10.2, decision 5). MOE calls `step()` for layer L when its `layer_ms` ends, at layer L+1's `route` or at `end` (§ 1.5), and `tick()` at each swap tick; ENGINE calls `flush()` with each profile save: after each step boundary at which a request that reached the backend ended, and at exit.

## 10. Expert tiers

The three-tier expert hierarchy of `005-SSD-STREAMING`: the Expert Cache on the device, the Host Cache in host RAM and the Coded Packs on the SSD (`docs/formats.md` § Coded Pack), with one Placement Policy over both caches. Issue paths below are under `.cswd/issues/005-SSD-STREAMING/` unless they start with another Epic; `spec.md` is the Epic's.

### 10.1 Tiers and rules

| Tier (`placement::Tier`) | Where the expert's bytes are | Computed by | Enters the tier by |
|---|---|---|---|
| `device`: a Hot Expert | an Expert Cache slot, Coded Form (§ 5) | the device, `mxfp4_matmul` / `bfp8_slot_matmul` (§ 5.4) | a Promotion (§ 5.3) |
| `host`: a Cold Expert in host RAM | a Host Cache slot, in the run's Host Form (§ 10.3) | the CPU, the Host Form's kernel (§ 10.5) | the fill, a prefetch, an admission, or a lingering transient (§ 10.3) |
| `offline`: an Offline Expert | the Coded Pack on a drive: the Model Directory or a Replica (§ 10.4) | the CPU, once a demand read has landed it in a reserve slot (§ 10.6) | — |
| `skipped` | — | nobody: OFFLINE-SKIP's opt-in rule (or a test's hook) dropped the pick (§ 10.6); MOE's execution tier only: `LayerStep::tiers`, `observe` and the trace keep the split's tier | — |

Key design invariants:

- Hot Experts stay in Coded Form on `mxfp4_matmul` / `bfp8_slot_matmul`, and a miss never goes to the device (§§ 5, 10.6).
- Every configuration uses the Host Cache (`HostCache`, §§ 10.3, 10.5): one pinned, mlocked region of fixed slots with one size class matching the active `host.form` (`mxfp4` or `bfp8_b`); the map changes only on the Step Thread; states free, loading, transient, resident; flags duplicate, tail, pinned; reads land in the slot and admission is a state flip.
- The reserve is a probation FIFO sized by a miss EMA, between `reader lanes + CPU workers` and 2 % of the class; waves reuse slots by the heat order published at the last tick (§§ 10.3, 10.6).
- The fill runs in the background in Usage Profile rank, unloaded experts are Offline meanwhile, and Reproducible Mode waits for it (§ 10.3).
- One cap key bounds all host RAM, Engram's included, by default `min(RLIMIT_MEMLOCK, MemAvailable − 8 GiB)`; a static ledger is printed at startup and the Host Cache gets the rest (§ 10.8).
- Duplicates are reclaimed first except each layer's tail duplicate, and in both `mxfp4` and `bfp8_b` modes a Host Cache copy feeds both the CPU and Promotions (`copies_feed_promotions = true`, §§ 10.3, 5.3).
- The Host-form seam gives a record's location and size per (layer, expert) and a kernel entry over slot memory (§ 10.5).
- Results are bit-identical whichever tier supplied the bytes: each row sums in ascending expert id (§ 10.5).
- One O_DIRECT reader serves every expert read: a pread pool per drive with its depth from calibration, no `io_uring`; demand > Promotion > prefetch; Promotion and prefetch in parts ≤ 4 MiB only while no demand read is queued; join; cancel of unstarted parts; a depth cap on Engram's drives (§ 10.4).
- Replicas are configured directories, fingerprint-checked, subsets allowed; reads go to the lowest expected completion time, round robin selectable; drives sharing the card's link are flagged (§ 10.4).
- The Policy decides both caches at the tick, the demand path is mechanism only, the policies are `static`, `strata` and `tiered`, and `tiered` follows its rules (§ 10.2).
- The miss path's steps 1–5; phase tags per row; chunk steps stream through fixed slots and never displace residents; 32-row steps follow the decode rules; prefill reads each Offline Expert once per chunk in file order; the chunk grows past 2,048 only while no other Session decodes; 32 Sessions use union reads and waves; Reproducible Mode's rules (§§ 10.6, 10.7).
- The core budget: one core for the Step Thread, one service core for the reader, Engram and the fill, the rest expert workers (§ 2). Stream slots default to `reader lanes + CPU workers` (§ 10.7).
- Dimensions come from the files, no code assumes that every expert fits in RAM, and multi-card is not blocked (§§ 10.2, 8.2).
- Features measured against gates and not built: Lookahead (`Tick.hints` remains empty), Device streaming window, Victim writeback, Split demand reads, Shared-link avoidance. Built conditional feature: Prefill Sweep (`LAYER-MAJOR-SWEEP`, § 10.7).

### 10.2 Placement Policy types

`include/ttiom/placement/policy.hpp` after POLICY-IFACE. Members not shown keep their v1 meaning (§ 9); `kLayers`, `kExperts` and `kPicks` are gone.

```cpp
namespace ttiom::placement {
enum class Tier : std::uint8_t { device, host, offline, skipped };

struct ExpertRef {
    std::uint16_t layer;
    Expert expert;
    bool operator==(const ExpertRef&) const = default;
};

struct LayerStep {                    // MOE -> observe(): one per step and layer, after routing
    std::uint32_t session;
    Phase phase;
    std::uint64_t pos;
    std::uint32_t tokens;
    std::uint16_t layer;
    std::span<const Expert> experts;            // T x k picks, in router order
    std::span<const float> weights;             // T x k gate weights as applied
    std::span<const std::uint8_t> on_device;    // T x k: 1 exactly where the tier is device
    std::span<const std::uint32_t> sessions{};  // per row, as in v1
    std::span<const std::uint64_t> positions{};
    std::span<const Phase> phases{};
    std::span<const Tier> tiers{};              // T x k; empty: device where on_device is 1, else host
};

struct CardBudget {                   // one Expert Cache; its card index is its position in Budgets::cards
    std::uint64_t cache_bytes;
    std::vector<std::uint64_t> slot_bytes;  // per layer
};
struct HostClass {                    // one Host Cache size class (§ 10.3)
    std::uint64_t slot_bytes;         // its records' bytes rounded up to 4 KiB
    std::uint32_t slots;              // the reserve included
    std::uint32_t reserve_floor;      // reader lanes + CPU workers (§ 10.4)
};
struct HostBudget {
    bool copies_feed_promotions = false;     // HostForm::slots_hold_coded_form(): a Host copy uploads as it is
    std::uint64_t bytes = 0;                 // the ledger's Host Cache entry (§ 10.8)
    std::vector<HostClass> classes;          // ascending slot_bytes; empty: every Host Variant resident (v1)
    std::vector<std::uint8_t> record_class;  // per (layer, expert), layer-major: an index into classes
};
struct Drive {                        // one drive pool of the reader (§ 10.4)
    double rate_bps;                  // the calibrated rate at startup
    std::uint16_t depth;              // the pool's queue depth
    std::uint32_t card_links;         // bit c: shares card c's PCIe link
};
struct Budgets {
    std::uint16_t layers, experts, picks;    // the Coded Pack's expert.layers and .count, the Device Pack's config
    std::vector<CardBudget> cards;           // one in v1
    HostBudget host;
    std::vector<Drive> drives;
};

struct Promotion {                    // replaces: evicted when applied; -1: none
    std::uint32_t id;
    std::uint16_t layer;
    Expert expert;
    Expert replaces;
    std::uint8_t card = 0;            // index into Budgets::cards
    bool operator==(const Promotion&) const = default;
};
struct Eviction {
    std::uint16_t layer;
    Expert expert;
    std::uint8_t card = 0;
    bool operator==(const Eviction&) const = default;
};
struct Prefetch {                     // a Host Cache load into a free slot of the record's class
    std::uint32_t id;                 // from the Promotions' id space; answered by a Result with upload_ms 0
    std::uint16_t layer;
    Expert expert;
    bool operator==(const Prefetch&) const = default;
};

struct IoSnapshot {                   // the reader at the tick (reader::Reader::snapshot)
    std::array<std::uint64_t, 3> queued{};     // unstarted bytes: demand, Promotion, prefetch (the fill's included)
    std::span<const double> drive_rate_bps{};  // measured, per Budgets::drives entry
};
struct Tick {
    Phase phase;
    std::uint32_t tokens;
    std::span<const Result> results;           // finished Promotions and Host Cache loads
    std::span<const Hint> hints;
    std::span<const ExpertRef> transients{};   // the Host Cache's transient slots, in reuse order
    IoSnapshot io{};
};
struct Decisions {
    std::vector<Promotion> promote;
    std::vector<Eviction> evict;
    std::vector<Prefetch> prefetch;            // executed by the Host Cache (v1 ignored them)
    std::vector<std::uint32_t> cancel;         // Promotion or Prefetch ids
    std::vector<ExpertRef> admit;              // transient -> resident
    std::vector<ExpertRef> host_evict;         // resident -> free
    std::vector<ExpertRef> release;            // transient -> free, lingering until its slot is reused
    std::vector<ExpertRef> tail_set;           // experts that become tail duplicates (§ 10.3, Flags)
    std::vector<ExpertRef> tail_clear;         // experts that stop being tail duplicates
};

struct CardPlacement {                // v1's Placement, per card
    std::vector<std::uint16_t> slots;
    std::vector<std::uint8_t> spare;
    std::vector<Promotion> loads;
};
struct Placement {
    std::vector<CardPlacement> cards;          // in Budgets::cards' order
    std::vector<Prefetch> host_loads;          // the fill: the Policy's rank in bands of 256, file order inside a band
};

class Policy {                        // v1's name, initial, observe, tick, plus:
public:
    // Per (layer, expert), layer-major, valid until the next tick() or initial(). Empty: the Policy has no heat of its
    // own, and the Host Cache keeps the scaled Usage Profile.
    virtual std::span<const float> heat() const { return {}; }
};

// The scaled Usage Profile: per (layer, expert), layer-major, StrataPolicy's prior at heat_scale (bit for bit).
// Also the Host Cache's heat copy until a Policy supplies heat() (decision 3).
std::vector<float> profile_heat(const UsageProfile&, double heat_scale = 512.0);
// Indices layer · experts + expert, hottest first, ties to the lower index: HOST-CUTOVER's default fill order.
std::vector<std::uint32_t> host_rank(std::span<const float> heat);
// Prefetch ids (the fill's and the prefetches') count up from here; Promotion ids (from 1) stay below it.
inline constexpr std::uint32_t kFirstPrefetchId = 0x8000'0001;
// static's and strata's fill (and a forced placement's): per class the first slots − reserve_floor of
// host_rank(heat) that skip does not mark, in rank order, ids from first_id; empty without classes.
std::vector<Prefetch> host_loads(const HostBudget&, std::span<const float> heat, std::span<const std::uint8_t> skip,
                                 std::uint16_t experts, std::uint32_t first_id = kFirstPrefetchId);
// The Host Cache's class capacities (decision 2): ranks every (layer, expert) by host_rank(profile_heat(profile));
// gives each class the count of the longest rank prefix whose slots fit in host_bytes − Σ reserve_floor · slot_bytes,
// plus reserve_floor. slot_bytes: per (layer, expert), layer-major. Throws std::invalid_argument when host_bytes is
// below the floors, slot_bytes has not layers · experts entries, or a slot size is 0 or not a multiple of 4096.
HostBudget host_classes(std::uint64_t host_bytes, std::span<const std::uint64_t> slot_bytes,
                        std::uint32_t reserve_floor, const UsageProfile&);
}  // namespace ttiom::placement
```

- **Contract additions** (thrown before any state changes, as in v1): a `Decisions` whose `admit` and `release` do not name each of the Tick's `transients` exactly once, that admits, Host-evicts or releases an expert that is not in the state it names, that Host-evicts a loading expert or one in the tail set after this `Decisions`' `tail_set` and `tail_clear`, or that names an expert in both `tail_set` and `tail_clear`, is `std::invalid_argument` from `HostCache::check`, the tick's first call after `Policy::tick`, so a violation leaves both caches as they were; `static`, `strata` and `tiered` refuse `Budgets::cards.size() != 1` with `std::invalid_argument`. Every condition is in the Policy's own terms: the transients, loads and tail set are its recorded inputs and decisions, and pins are not among the conditions (§ 10.3, Flags).
- **Tick order** (Step Thread, `MoeStep::end`, after the head is enqueued, § 3.4): `Policy::tick` → `HostCache::check(decisions)` → MOE pins the Host copies of the promoted experts, when `copies_feed_promotions` holds (§ 5.3, decision 15) → `ExpertCache::apply` (per card) → the duplicate flags of standalone Evictions (`set_hot`) → `HostCache::apply` (tail_set, tail_clear, admit, host_evict, release: flag and state flips only) → the Host Cache's prefetches to the reader, then the cancels → `HostCache::set_heat(Policy::heat())`, skipped when it is empty. A forced placement does not call the Policy: MOE releases the tick's transients itself, as at a step that does not tick. **Begin** (`MoeStep::begin`): `ExpertCache::commit`, MOE unpins the copies of the Promotions whose Results it returned, then `HostCache::commit`; both caches' Results join the next `Tick.results`. Each cache acts on the ids it owns: `ExpertCache` on Promotion ids, the Host Cache on Prefetch ids.
- **Ids.** Promotion ids count from 1 and Prefetch ids from `kFirstPrefetchId` (0x80000001), each per Policy run: one u32 space in two halves, so an id names its cache, and the Promotion ids of a run do not depend on its Host budget (a capped `strata` replays the uncapped goldens' Promotions).
- **Built** (POLICY-IFACE): the types above. MOE takes `Budgets.layers`, `.experts` and `.picks` from `Backend::dims()` (the Coded Pack's `expert.layers`, `expert.count` and its inference config's `n_activated_experts`), `.drives` from `Reader::drives()`, and `.host` from the ledger. The Usage Profile takes its dimensions from `ProfileOptions::layers` and `experts` (the engine passes the Coded Pack's), or from its header when they are 0. The trace takes them from `open_trace`'s `TraceDims`, and the sweep refuses a trace whose header or k differs from its budgets. `static` and `strata` fill with `host_loads` (`static` over the experts that are not Hot, `strata` over all of them) and release each tick's transients. MOE fills `tiers` for every pick and sets `on_device` exactly where the tier is `device`. `strata` ignores `tiers` but checks their count. `host_loads` is in rank order, and MOE's `fill_order` (`src/moe/host_fill.hpp`) sorts each band of 256 by record offset, ids kept, before `start_fill`.

**Decision 1: the types extend v1's in place.** *Why:* every field of the Interfaces' ARCH row (`plan.md` § Interfaces) gets one member, and v1's callers and goldens keep their meaning: an empty `tiers` derives the tier from `on_device`, so 2.0 traces and today's goldens replay unchanged, and an empty `host.classes` is today's configuration. `HostBudget` says `copies_feed_promotions`, not the Host Form's name: Promotion from RAM needs a slot that holds Coded Form pages, which holds for both MXFP4 and BFP8_b because both Host Forms share the Coded Pack pages as their source form (`HostForm::slots_hold_coded_form()`), so the type assumes no kernel and no source form. `Decisions.tail_set` and `tail_clear` carry the changes of the Policy's tail duplicates to the Host Cache, whose tail flag (fixed by the Epic) would otherwise have no source; they name experts, not slots, because a tail member may have no Host copy yet (it is prefetched), and they carry changes rather than the set, which would cost 160 B per decoded token in the trace (`docs/formats.md` § Size per decoded token). *Rejected:* replacing `on_device` with the tier (breaks 2.0 replay for nothing); a separate Host Cache Policy (ADR "The Placement Policy decides the RAM tier too"); a Host Form enum in `Budgets` (names the kernel's choice).

**Decision 2: the class capacities are a pure function in `ttiom_placement`,** `host_classes`, called by the engine before it allocates the Host Cache region (from the ledger's bytes) and by the replay with the same inputs; its result is `Budgets.host`. The Policy's residency mirror learns the step's transients from `Tick.transients` (the Host Cache's list at the tick), the Host loads from their `Result`s, and the picks' tiers from `LayerStep.tiers`. All three are recorded in the trace (decision 5), so decisions stay a function of recorded inputs. *Rejected:* `Policy::initial()` computing them, as it computes slot counts: capacities would then differ by policy, so A-B runs would compare unequal RAM, and the region must be sized from the ledger before any Policy runs; the Host Cache computing them (the replay could not share the rule); the mirror emulating leases and waves (it would duplicate the mechanism and break on any change to it).

**Decision 3: the heat order is a copy taken at the tick.** After the applies, the Host Cache copies `Policy::heat()` (`layers × experts` floats: 10,240 floats = 40,960 B for Qwen4) into its own array, and the demand path reads only that copy, so it never calls the Policy. Reuse order: never-used slots first, then the oldest lingering transient, then, inside one step under waves, the step's computed transients coldest first by the copy. Until a Policy supplies `heat()`, the copy is the scaled Usage Profile. *Rejected:* the demand path calling the Policy (it must stay mechanism only); a rank vector in `Decisions` at every tick (the same bytes, and a second contract).

**Decision 4: dimensions come from the files.** `Budgets.layers` and `.experts` are the Coded Pack's `expert.layers` and `expert.count`, `.picks` the Device Pack's config; the Usage Profile and the trace headers carry their own, and a mismatch throws `std::invalid_argument` as in v1. The card index is the position in `Budgets.cards`, which is also `Placement.cards`' and the `card` of `Promotion` and `Eviction`; v1 has one card. *Rejected:* keeping the constants beside the files' values (two sources of one number).

**Decision 5: the trace records the tiers and the Host Cache's inputs and decisions,** as routing trace 2.1, a minor version (`docs/formats.md` § Routing trace): a tier array per step record (flag bit 3), a Host tick record (type 3) after each tick record with `transients`, `io`, `admit`, `host_evict`, `release`, `tail_set`, `tail_clear` and the prefetch ids, and the Promotion's `card` in byte 10. `heat()` is not recorded: it is an output. *Why:* TRACE-REPLAY's recorded mode and the property test "decisions are a function of the recorded inputs" need them; POLICY-IFACE implements them. *Rejected:* a major version (2.0 readers would refuse files they can read); the fields in the tick record's 8 reserved bytes (too few).

**`tiered`, as built** (POLICY-TIERED; `src/placement/tiered_policy.cpp`; the design is `research/policy-combination.md` § 2). One heat, the Hot tier's, ranks every expert: `strata`'s heat, observe, Results, decay and swap rule live in `detail::HotTier` (`src/placement/hot_tier.hpp`), which both policies use, so the Hot tier is shared, not copied. `placement.strata.*` drive it, `placement.tiered.*` the rest (§ 10.9). Heats, margins, bonuses and gains are float with no fused multiply-add (`-ffp-contract=off`, as `strata`); the EMA, `reserve_gain` and `reserve_max` are double; the credit and the byte counts are u64, saturating. The rules, which an independent transcription (GOLDENS' `TieredOracle`) follows:

1. **Gates.** On iff `Budgets.host.classes` is not empty and some class's `slots − reserve_floor` (0 if negative) is below its count of `record_class` entries; fixed at `initial()`, so the fill's temporary Offline Experts do not switch them on. With the gates off there are no tails, no tail prefetch and no credit, and the swaps are `strata`'s (ascending layers under `max_inflight`); rules 2-6, 8-10 and 14 still apply. A run where everything fits thus decides as `strata`, with empty tail lists (the golden replay checks it on the 17 uncapped `strata` scenarios, also under all-holding classes with a fill landing over 10 ticks).
2. **Mirror.** Per (layer, expert): none, loading (a fill or prefetch id without its Result) or resident, with each class's resident and loading counts. A done Prefetch Result makes its record resident, a failed or cancelled one none; an unknown or repeated id is `std::logic_error`. Transients are not in the mirror: they are the tick's `Tick.transients`; one out of range or repeated is `std::invalid_argument`.
3. **Fill** (`Placement.host_loads`, ids from `kFirstPrefetchId`, consecutive, all loading in the mirror): first `host_loads` (rank order, per class up to `slots − reserve_floor`) over the records that are not initial loads plus each layer's `tail_keep` coldest initial loads (by initial heat, the lower expert on ties); then the other initial loads, coldest first (ties: the lower (layer, expert)), each while its class has fewer than `slots − reserve_floor` loads. MOE's `fill_order` makes the bands.
4. **Pick marks.** `observe` marks every pick of a step whose `tokens` (rows) is at most 32, MOE's `decode_rows`; a step with more is a chunk step. The marks clear at each tick. A tick whose interval held no step of ≤ 32 rows is **chunk-only**. A step of several Sessions is one step (the union of their rows, one tick per step); `Tick.hints` are ignored.
5. **Free count** per class: `slots − resident − loading − pinned`. Resident counts this tick's admissions and not its Host evictions; the tick's unadmitted transients count as free (they linger). Pinned, with `copies_feed_promotions` only: the swaps in flight from earlier ticks whose candidate is not resident in the mirror (MOE pins that copy, § 10.3); admitting such a candidate moves it from pinned to resident. **Room** in a class means free − 1 ≥ target.
6. **Reserve target**, per class at every tick: ema ← 0.5 · ema + 0.5 · (the class's entries in `Tick.transients`), target = clamp(⌈`reserve_gain` · ema⌉, `reserve_floor`, max(`reserve_floor`, ⌊`reserve_max` · slots⌋)).
7. **Tails** (gates on): each layer's `tail_keep` coldest Hot Experts (Hot: their Promotion's Result was done), by current heat, the lowest id on ties: `strata`'s victim rule, so the first tail is the layer's next victim. Recomputed at the tick against the Policy's previous set; the changes go out as `tail_set` and `tail_clear`, each in ascending (layer, expert), so the Host Cache's tail set always equals the Policy's tails. A tail may have no Host copy (its bit waits for one, § 10.3, Flags).
8. **Eviction order** per class: the non-tail duplicates (resident and Hot), hottest first, then the uniques (resident, not Hot), coldest first; ties to the lower (layer, expert) in both. Never evicted: a tail (after this tick's `tail_set` and `tail_clear`), a loading record (not resident), an expert admitted at this tick (`check` judges `host_evict` by the states before the apply), and, with `copies_feed_promotions`, the candidate of a swap in flight.
9. **Admission.** The candidates are the tick's transients that rule 4 marked, hottest first (ties: the lower (layer, expert)). Each in turn: (1) room: admitted; (2) else the class's first non-tail duplicate is Host-evicted and it is admitted; (3) else, with u the class's first unique, admitted, u Host-evicted, iff heat_t > `host_margin` · heat_u + `host_bonus`; else released. No cap per layer or per tick. So a unique is never evicted for a colder expert.
10. **Reserve evictions**, after the admissions: per class in class order, evict by rule 8 while free < target, until nothing is evictable. None at a chunk-only tick.
11. **Credit** (gates on): 0 at `initial()`; at each tick credit = min(4R, credit + `swap_io_budget` · `Tick.tokens`), R = the largest `Budgets.cards[0].slot_bytes`.
12. **Tail prefetch** (gates on), at most one per tick: over the tails without a copy (mirror none), in ascending layer and coldest first within a layer, the first that finds a place in its class is chosen: room; else, not at a chunk-only tick, the class's first non-tail duplicate; else its first unique u if heat_tail > `strata.margin` · heat_u + `strata.bonus` (the tail is valued as a unique, and the read is not free). The chosen tail is issued only if the credit holds its class's `slot_bytes`, which it deducts, its victim (if any) Host-evicted in the same Decisions; otherwise there is no prefetch at this tick. Ids continue after the fill's. A lingering tail is charged in full: the Policy cannot know its slot still holds it.
13. **Swaps** (gates on). Each layer's swap by `strata`'s rule, with G1 (`copies_feed_promotions` only) restricting the candidates: the hottest Cold CPU hit that is resident in the mirror after the tick's Host evictions (rules 9, 10 and 12) or among this tick's transients, not only the layer's hottest hit. **G3:** the victim must be resident in the mirror after the tick's Host evictions (rules 9, 10 and 12); an empty slot passes. **G2 backlog:** no swap at all while `Tick.io.queued[1]` > `swap_backlog_records` · R. The rest are served in descending gain heat_c − (heat_v · margin + bonus) (ties: the lower layer), stopping at `max_inflight` or at the first swap whose cost exceeds the credit: that tick's later swaps wait (strict gain order). **Cost:** the layer's Coded record (`cards[0].slot_bytes[l]`) without `copies_feed_promotions`, 0 with it, plus the Host record (its class's `slot_bytes`) of each member of the layer's tails after the swap (Hot − victim + candidate) that is not a tail now and has no copy (resident or loading). Only the first term is deducted: the tail prefetch pays the record when it is issued.
14. **Release:** the transients not admitted, in `Tick.transients` order. Nothing is freed early; a released transient lingers (§ 10.3, Reserve).

**`tiered`'s tick order:**
1. Results: Promotion ids to the Hot tier, Prefetch ids to the mirror;
2. decay;
3. credit;
4. per class, the EMA, then the target;
5. tails, with `tail_set` and `tail_clear`;
6. admissions;
7. reserve evictions;
8. tail prefetch;
9. swaps;
10. release.

`admit` is in candidate order, `host_evict` in decision order (the admissions' victims, the reserve's, the tail prefetch's). *Why this order:* the swaps see the mirror after the tick's Host decisions, so G1 and G3 judge the copies that remain, and the prefetch's place is counted as the Host Cache counts it (apply order: admit, host_evict, release, prefetches). The tail prefetch goes before the swaps because G3 blocks a layer until its tail has a copy. *Settled by the user (POLICY-TIERED/CORE `plan.md` decisions 1-3):* a swap the credit cannot pay stops the tick's swaps; the tail prefetch pays for the new tail's Host record when it is issued; tail prefetches go before the swaps. *A known interaction:* with `copies_feed_promotions`, a swap from a transient released at the same tick pins its slot after the tail prefetch counted it free; the Host Cache may then refuse that prefetch, and its cancelled Result frees the tail for a retry at a later tick.

### 10.3 Host Cache

`ttiom::HostCache` (HOST-CACHE), `include/ttiom/hostcache/host_cache.hpp` and `src/hostcache/`: one per host, whatever the number of cards (§ 8.2).

```cpp
namespace ttiom {
struct HostCacheConfig {
    std::uint16_t layers = 0, experts = 0;  // Budgets: records, record_class and the heat copy are layers × experts
    bool lock = true;                 // memory.lock_host_variants: mlock2 the region
    std::vector<int> fill_cpus{};     // the fill thread's CPUs: reader.cpus, the service CPUs (§ 2); empty: unpinned
    // On the Step Thread, inside commit(), apply() or start_fill(); codes: host_load_failed ("layer L expert E:
    // failed|cancelled", or "…: failed (<the Reader's refusal>)" from apply, or from commit for a fill load),
    // fill_cpus_ignored.
    std::function<void(std::string_view code, std::string_view message)> warn{};
};

struct HostSlot {                     // data = the class's base + index · slot_bytes
    std::uint8_t cls;
    std::uint32_t index;
    std::byte* data;
    bool operator==(const HostSlot&) const = default;
};

class HostReads {                     // the reads it submits: reader::Reader's (an owned adapter), or a test's fake
public:
    virtual ~HostReads() = default;
    virtual reader::Ticket submit(reader::ReadRequest) = 0;
    virtual void raise(reader::Ticket, reader::Priority) = 0;
    virtual bool cancel(reader::Ticket) = 0;
    virtual int lanes(reader::Pack) const = 0;
};

struct HostCacheLoadReport {          // HOST-FILL: the fill's end, event host_cache_loaded
    double ms;
    std::uint32_t experts, failed;
    std::uint64_t bytes;
};

class HostCache {
public:
    enum class State : std::uint8_t { free, loading, transient, resident };
    enum Flag : std::uint8_t { duplicate = 1, tail = 2, pinned = 4 };

    // records: each (layer, expert)'s range in the Host Form's pack, layer-major (HostForm::locate). Maps the region,
    // locks it with cfg.lock, and faults in the reserve slots. Throws std::runtime_error ("host_cache: …") when it cannot.
    HostCache(const placement::HostBudget&, std::span<const FileRange> records, reader::Reader&,
              const HostCacheConfig&);
    HostCache(const placement::HostBudget&, std::span<const FileRange> records, HostReads&,  // tests, fakes
              const HostCacheConfig&);
    ~HostCache();  // cancels its demand and prefetch reads, waits until each one's done has run, unmaps

    // Step Thread only.
    std::optional<HostSlot> find(int layer, int expert) const;  // resident, transient, lingering or loading
    State state(const HostSlot&) const;
    std::uint8_t flags(const HostSlot&) const;
    bool failed(const HostSlot&) const;                         // its last read ended failed or cancelled
    void touch(const HostSlot&);                                // a lingering transient the split found: a transient
                                                                // of this step again, out of the lingering FIFO
    std::optional<HostSlot> lease(int layer, int expert);       // a reserve slot in reuse order; mapped, transient,
                                                                // its mark cleared, its read not yet submitted;
                                                                // nullopt: none left
    void demand(const HostSlot&);                               // submits its read at demand priority, or raises the
                                                                // read in flight into it (a join)
    reader::ReadRequest wave_read(const HostSlot&, int layer, int expert) const;  // a later wave's read (§ 10.6);
                                                                // clears the mark
    void end_waves(std::span<const std::pair<HostSlot, placement::ExpertRef>> last);  // after every layer's wait:
                                                                // remap to the last wave's expert; marks the step's
                                                                // transients computed
    std::optional<HostSlot> stream_slot(std::uint8_t cls);      // a chunk step's (§ 10.7): lease's slot, unmapped,
                                                                // in no list; nullopt: none left
    void stream_head(const HostSlot&);                          // a chunk step's chain head when stream_slot gives
                                                                // none: a touched lingering transient becomes a
                                                                // stream slot, bytes and mark kept (§ 10.7)
    void end_stream(std::span<const HostSlot> slots);           // after the layer's wait: free, unmapped, to the
                                                                // back of the freed FIFO
    void set_hot(int layer, int expert, bool hot);              // after ExpertCache::commit: the duplicate flag
    struct Digest { std::uint32_t count; std::uint64_t hash; };
    Digest resident_digest() const;                             // the resident map entries (debug diag host_residents)
    std::vector<placement::Result> commit();                    // landed fill and prefetch loads become resident;
                                                                // failed or cancelled ones free
    std::span<const placement::ExpertRef> transients() const;  // in reuse order
    void check(const placement::Decisions&) const;              // § 10.2's contract; throws std::invalid_argument
    void apply(const placement::Decisions&);                    // tail_set, tail_clear, admit, host_evict, release,
                                                                // then the prefetches to the reader, then the cancels
    void set_heat(std::span<const float> heat);                 // copied; empty: the copy stays as it is
    void start_fill(std::span<const placement::Prefetch> host_loads,  // once, before any lease: maps every load to
                    std::function<void(const HostCacheLoadReport&)> done);  // a slot, loading; the fill thread
                                                                // submits their reads; done runs on it, once
    void wait_fill();                                           // until done returned, then commits; Reproducible
                                                                // Mode, ttiom-eval's runners
    void pin(const HostSlot&);                                  // an upload reads it outside the step; not a
                                                                // never-used slot
    void unpin(const HostSlot&);

    // Any thread.
    const std::atomic<bool>& landed(const HostSlot&) const;    // set with release order by every completion,
                                                                // done, failed or cancelled

    // The map, states, heat copy, FIFOs and reuse lists at their bounds (40 × 256 for Qwen4).
    static std::uint64_t metadata_bytes(std::uint32_t layers, std::uint32_t experts, std::uint32_t slots);
};
}  // namespace ttiom
```

**States and flags.** The map (layer, expert) → slot, the free slots and every state change are the Step Thread's, and change only where no CPU job reads the slots concerned: at startup (`start_fill`), at `begin` (`commit`), in `route` before the layer's job starts (`touch`, leases, stream slots), in `cold` after the layer's wait (`end_waves`, `end_stream`), and at the tick (`apply`, its prefetches and cancels). The fill thread only submits reads into slots `start_fill` gave it, reader threads only set a slot's landed mark, and CPU jobs read the marks, so a job always sees a stable map, as the Expert Cache's residency within a step (§ 5.3). **Landed marks:** every read into a slot clears the slot's mark before it is submitted (`lease`, a stream slot's take, a prefetch, `start_fill` on the Step Thread; the job for a wave read, § 10.6), and its completion sets it.

| State | Holds | Enters it | Leaves it |
|---|---|---|---|
| free | nothing; or, while still mapped, a **lingering transient**, which `find` returns until the slot is reused | startup; `release` (unmapped if its read was never submitted); `host_evict`; at `commit`, a failed or cancelled read | `touch` → transient, mapped as it was; `lease`, a stream slot, a prefetch or `start_fill`, each dropping a lingering map entry (a lingering expert's own prefetch keeps it) |
| loading | a fill or prefetch read into it; mapped; a demand for it joins the read | a prefetch (of a lingering expert: its own slot, no read); `start_fill`, which takes never-used slots from max(floor, the never-used cursor) up, so the reserve and the never-used slots below them stay first in reuse order | `commit` once it has landed → resident; at `commit` after a failed or cancelled read → free, with its `Result` |
| transient | a demand read's record (landed once its mark is set), or a lingering transient taken back by `touch`; mapped. Or, unmapped and in no list, a chunk step's stream slot (§ 10.7) | `lease`; `touch`; `stream_slot`, or `stream_head` of a touched one | `admit` → resident; `release` → free (lingering); reuse by a later wave or stream slot of its step, once its expert's last down block is done; a stream slot: `end_stream` → free, unmapped, at the back of the freed FIFO |
| resident | a Host Variant the Policy keeps | `commit`, `admit` | `host_evict` → free |

| Flag | Set and cleared by | Meaning |
|---|---|---|
| duplicate | `set_hot`, which MOE calls for each expert that entered or left the Expert Cache at a commit | the expert is also Hot; reclaimed first, except a tail (POLICY-TIERED) |
| tail | `apply`, from `Decisions.tail_set` and `tail_clear`, per expert | a layer's tail duplicate (the copy of its next victim); never Host-evicted. `tiered` sets them only while its gates are on: each layer's `placement.tiered.tail_keep` coldest Hot Experts (§ 10.2, `tiered`, rule 7); `static` and `strata` set none. The Host Cache keeps one tail bit per (layer, expert), and a slot's flag is its expert's bit, so an entry for an expert without a Host copy is allowed and takes effect when a prefetch, the fill or an admission gives it one; setting a set bit or clearing a clear one changes nothing |
| pinned | `pin` and `unpin` | an upload reads it (§ 5.3): its bytes stay until `unpin`, so it is never leased, taken as a stream slot, reused by a wave or read into. A Host eviction or release of it flips its state and map entry as for any slot; the slot counts as a free reserve slot only from `unpin` |

`check` refuses (§ 10.2, Contract additions) a Host eviction of a loading or tail expert. Pins are not a condition of the contract, and the Policy can derive them: MOE pins exactly the resident, transient or lingering Host copy, landed and not already pinned, of each expert promoted while `copies_feed_promotions` holds, from that tick to the commit that returns the Promotion's Result (§ 5.3, decision 15), so a `tiered` decision that Host-evicts such a copy, even in the tick that promotes it, is legal and only takes the slot out of the reserve until `unpin`.

**Reserve.** Per class, the free slots (lingering ones included) that demand reads and stream slots take. Its floor is reader lanes (`Reader::lanes` of the Host Form's pack, the pools' depth after the Engram-drive cap, § 10.4) + CPU workers (`HostClass::reserve_floor`); its target lies between the floor and max(floor, ⌊`placement.tiered.reserve_max` · the class's slots⌋), set by `tiered`'s miss EMA of the class's transients (`reserve_gain`; § 10.2, `tiered`, rule 6), and `tiered` keeps it at the tick: it admits only into room above the target or in exchange for an eviction, then evicts duplicates, then uniques, until free reaches the target (rules 9-10), never at a tick after chunk steps only. A class never has fewer free slots than its floor after a tick (a property test of POLICY-TIERED). **Reuse order** (`lease`, stream slots): never-used free slots in index order; then lingering transients, oldest release first; then, inside one step under waves, the step's computed transients (their expert's last down block done), coldest first by the heat copy (decision 3). `lease` skips pinned and loading slots and the step's transients not yet computed, among them the lingering transients the split took back by `touch` (§ 10.6), so no read lands in a slot a job is computing from; a class that leases nothing reuses those touched slots through waves, after their expert's last down block (§ 10.6 step 5.3). A lingering transient that a pick finds is thus a RAM hit that enters `Tick.transients` again, and the Policy can admit it then (the "free second chance", `research/policy-combination.md` § 2). Under `tiered`, the fill, admissions, evictions and tail prefetches of § 10.2, `tiered`; its published heat is the Hot tier's. Under `static` and `strata`, the Policy decides: the fill in profile rank (over every expert for `strata`, over the experts that are not Hot for `static`), no admission, every transient released at the tick, and the reserve at its floor. The reuse order follows their published heat: `static`'s is the scaled profile, `strata`'s its own.

**At the tick** `HostCache::check` runs first, before MOE's pins and `ExpertCache::apply`, and `HostCache::apply` right after `ExpertCache::apply`, its prefetches and cancels going to the reader after it; at `MoeStep::begin` `HostCache::commit` follows `ExpertCache::commit` (§ 10.2, Tick order).

**Decided by HOST-CACHE.** *Reuse order, tier 1:* the never-used slots in index order, then the free slots without a map entry (Host-evicted, failed, cancelled) in the order they were freed. *Prefetch:* only while its class keeps at least `reserve_floor` unpinned free slots after it; a lingering expert whose last read ended `done` takes its own slot back as loading, no read, and commits resident with 0 bytes; any other unmapped expert takes the first slot of tiers 1–2, mapped and loading, read at prefetch priority; otherwise (resident, transient, loading, or no slot above the floor) a cancelled `Result` at the next `commit`, nothing changed. *Cancel* of a pending load's Prefetch id: `cancel` of its read, the map entry dropped at once (Offline), the slot loading until the read completes, then free with a cancelled `Result` at the next `commit`; ids it does not own are ignored. *Failed reads:* every completion sets the landed mark, whatever its status, so no job waits forever; at `commit` a failed load is freed with a failed `Result` and `host_load_failed`, and a failed demand or wave read gives `host_load_failed` and, if its slot still maps that expert, frees and unmaps it, with no `Result`; what a step does with a failed demand read is OFFLINE-MISS's. *`end_waves`* runs after every layer's wait, also with no waves: it is what makes the step's transients computed (tier 3); it validates every entry before it remaps any. *Never-read transients:* a `release` of a transient whose read was never submitted (no demand, no wave) frees it unmapped, so `touch` never takes back a slot without bytes. *Refused submits:* the constructor refuses every record the Reader would (no pack, offset off 4 KiB, empty, larger than its slot); a prefetch whose submit the Reader still refuses (a range past the pack's end) fails at once inside `apply`: slot free, `host_load_failed`, a failed `Result` at the next `commit`, and `apply` goes on. *`pin`* refuses a never-used slot, which holds no bytes, so tier 1's never-used cursor needs no pinned check. *`check`* also refuses a layer or expert out of range and a Prefetch id that repeats or equals a pending load's.

**Fill.** `start_fill` takes `Placement.host_loads`, the Policy's rank in bands of 256 read in file order inside a band (`research/policy-combination.md` § 2, Fill). The Policy gives the loads in rank order, since it has no record offsets, and MOE's `fill_order` sorts each band by the Host Form's record offsets, keeping each load's id. It runs on the Step Thread at startup, once and before any `lease`, and assigns every load, in the loads' order, the first never-used slot of its class at or above the reserve floor, mapped, loading, its mark cleared; a load whose class has no such slot left, whose expert is already mapped or that repeats an expert is not assigned and gets a cancelled `Result` at the first `commit`. Then it starts the fill thread (§ 2), pinned to `HostCacheConfig::fill_cpus` before its first submit (a failed pin warns `fill_cpus_ignored` from `start_fill`, and it runs unpinned), and returns. So the fill and `lease` never take slots from one free list at the same time, and a demand for an expert the fill has not read yet finds it loading and joins. The fill thread submits the assigned reads in order at prefetch priority (byte class `fill`), with at most the reader's lanes of its own in flight; it waits for a free lane before it claims the next slot, so a claimed slot never waits unsubmitted. **The claim:** one atomic byte per slot beside its landed mark, whose owner bits (unclaimed, fill, demand, cancelled) are set once, by the first compare-exchange from unclaimed, which owns the slot's read: the fill thread before it submits; `demand`, which submits an unsubmitted fill read itself at demand priority (byte class `demand`) and raises a fill-owned one to demand priority; and a `cancel` of the load's Prefetch id, which settles an unsubmitted load at once (nothing submitted, a cancelled `Result` at the next `commit`) or cancels the read, whoever submitted it, the map entry going at once either way. So every read is submitted once. **The submit window:** `demand` and `cancel` never wait for the fill thread. One that finds the read fill-owned but its submit not yet returned leaves a request bit (raise, cancel) on the claim, which the fill thread carries out right after `submit` returns, when it publishes that bit; each request is carried out once, and a repeated `demand` raises nothing more. A fill read can complete before its submit returns, so `commit` acts on its completion only once that bit is published. A slot stays loading until a `commit` after it landed makes it resident and returns its `Result`; a failed or cancelled one becomes free at that `commit` (a failed one with `host_load_failed`). An expert not loaded yet is Offline. **The end:** when every assigned load has completed or was settled, the fill thread faults in the slots no load filled with `madvise(MADV_POPULATE_WRITE)`: those `start_fill` assigned nothing and those whose load did not end done, a set it reads from the claims (a done completion marks its slot's), not from Step Thread state; a present page stays as it is, so it is safe beside a read into the same slot, and an error is ignored (those pages fault in on first use). Then it calls `done` once with {`ms` from `start_fill`, `experts` done, `failed` failed or cancelled, `bytes` of the done ones, demand-submitted included}, and the engine writes `host_cache_loaded` once, as `cache_loaded`. `wait_fill()` blocks until `done` has returned, then commits like `commit()`, whose `Results` come with the next `commit()`; Reproducible Mode calls it before `ready`, as it waits for the Expert Cache's initial load (§ 5.3). **Destructor** during the fill: it claims every unclaimed fill slot as cancelled, cancels the fill's reads, waits for them, skips the populate and lets the fill thread run `done` if it has not run (the unfinished loads counted failed); a read the fill thread is submitting at that moment is submitted, then cancelled.

**Size classes.** A class per distinct record size of the run's Host Form; a slot is the record rounded up to 4 KiB (`docs/formats.md` § Coded Pack). Both of Qwen4's Host Forms have a single size class across all 40 layers (256 experts per layer, 10,240 records total; floor 17 = 1 drive lane + 16 workers):

| Host Form | Class | Slot bytes | 4 KiB pages | Record bytes | Layers | Records (total bytes) |
|---|---|---|---|---|---|---|
| `mxfp4` | 0 | 1,671,168 | 408 | 1,671,168 (Coded Pack expert region) | all 40 | 10,240 (17,112,760,320 B) |
| `bfp8_b` | 0 | 3,342,336 | 816 | 3,342,336 (BFP8_b Coded Pack expert region) | all 40 | 10,240 (34,225,520,640 B) |

On a host whose `HostCache` holds all 10,240 records + the reserve floor, every record stays resident in RAM (`mxfp4` needs ≈ 16 GiB; `bfp8_b` needs ≈ 32 GiB), and the reserve floor is faulted in for demand/stream slots; at tighter memory caps `tiered` manages residents, transients, and Offline demand reads.

**Decision 6: `ttiom::HostCache`, one object per host, beside `ExpertCache` in the tick.** Its interface is above: lease from the reserve, `touch` for a lingering hit, landed marks, `check` and `apply` at the tick as state flips only, pin and unpin, the fill with its slots assigned by `start_fill`, and the tick and begin order of § 10.2. *Why:* it carries out the Policy's Host Cache decisions as `ExpertCache` does the Expert Cache's, and its map changes only on the Step Thread, at the five places listed under States and flags, none while a CPU job reads the slots concerned. *Rejected:* the Host Cache inside `ExpertCache` (that one is per card, the Host Cache per host); a thread-safe map (only the Step Thread changes it); `apply` taking prefetch slots in the reader's thread (the map would change off the Step Thread); the fill thread taking free slots as it goes (it would race `lease` for the free slots and the floors); a lingering hit left free (a lease in the same `route` could read into the slot its job computes from, and the Policy could never admit it).

**Decision 7: one region, 4 KiB pages, locked on fault, faulted in before the demand path needs it.** Slot bytes are the record rounded up to 4 KiB (table above). One anonymous private `mmap` holds every class, classes contiguous in class order, slot i of a class at its base + i · slot_bytes. With `memory.lock_host_variants` true (the default) it is locked by `mlock2(MLOCK_ONFAULT)`. `MoeStep::prepare` faults in the reserve slots before `ready`; the fill's O_DIRECT reads fault in the slots they fill, and the fill thread the slots the fill never reaches, after the fill. So no page fault falls on the demand path and nothing delays `ready`. The region is mapped in `MoeStep::prepare`, after `LayerStack::open`'s dense upload has freed its transient (`RSS-BASELINE/findings.md` § Startup peak), so the ledger needs no transient term (§ 10.8). **Failure:** with the lock on, a failed `mmap` or `mlock2` is `startup_failed` at step `host_cache` (inside the device backend's `layer_stack` step, so the message reads `layer_stack: host_cache: …`), naming the region's bytes and `RLIMIT_MEMLOCK`; the default cap is never above that limit (§ 10.8), so this means an explicit cap above it. With the lock off, nothing is locked. *Why 4 KiB pages:* the CPU kernels' rates were measured on them, and hugepages are built only on a measured gain of at least 5 % (`research/architecture-consult.md` § B.8). *Rejected:* `MAP_POPULATE` and `mlock` at startup; one mapping per class; logging a lock-failure warning and continuing unlocked (since running unlocked past an explicit cap would page the Host Cache out under the cap the run asked for).

### 10.4 Reader and Replicas

`ttiom::reader::Reader` (READER), `include/ttiom/reader/reader.hpp` and `src/reader/`: every O_DIRECT expert read of the engine, the Promotions', the fill's, the prefetches' and the demand reads', goes through one object per host.

```cpp
namespace ttiom::reader {
enum class Priority : std::uint8_t { demand, cache, promotion, prefetch };      // served in this order
enum class ByteClass : std::uint8_t { demand, promotion, prefetch, fill, cache };  // fill at prefetch, cache at cache
enum class Pack : std::uint32_t { coded, host };  // FileRange::file: resolved to the pack's copies
using Ticket = std::uint64_t;

struct ReadResult {
    Ticket ticket;
    enum class Status : std::uint8_t { done, failed, cancelled } status;
    std::uint64_t bytes;
    double queue_ms, read_ms;         // submit to the first part's start; that start to the last part's end
    bool during_upload = false;       // some card's upload count was > 0 at its submit (SHARED-LINK)
};
struct ReadRequest {
    FileRange range;                  // offset and size 4 KiB-aligned (the size rounded up)
    std::span<std::byte> dst;         // 4 KiB-aligned, range.size bytes: a Host Cache slot or CACHE's staging
    Priority priority;
    ByteClass cls;
    std::function<void(const ReadResult&)> done;  // on a pool thread, once, with no part in flight; must not block
};
struct ReaderConfig {                 // the reader.* keys, parsed by READER (§ 10.9)
    std::vector<int> cpus;                               // reader.cpus
    std::vector<std::pair<std::string, int>> depth;      // reader.depth: per whole disk name; empty: calibrated
    std::uint64_t part_bytes = 4 << 20;                  // reader.part_kib × 1024
    int engram_drive_depth = 0;                          // reader.engram_drive_depth; 0: "auto"
    std::vector<std::filesystem::path> replica_dirs;     // reader.replica_dirs (REPLICAS)
    bool round_robin = false;                            // reader.replica_choice
    std::vector<int> cards;                              // card index c's device.id, ≤ 32 (ENGINE: {device.id})
    std::function<void(std::string_view code, std::string_view message)> warn{};  // reader_cpus_ignored, reader_uncalibrated
};
struct PartRead { Ticket ticket; Pack pack; int drive; const io::DirectReader& file /* the copy on this drive */; std::uint64_t offset; std::span<std::byte> dst; };
struct ReaderFiles {                  // Replicas::files() gives it; host tests and CACHE's device tests too
    std::vector<std::filesystem::path> coded, host;  // each pack's copies, [0] the Model Directory's; host empty: Coded Pack Host Forms only
    std::filesystem::path engram;                    // engram.gguf; empty: no Engram cap
    std::filesystem::path sysfs = "/sys";            // a fake tree in tests
    std::function<void(const PartRead&)> part_io{};  // test seam: a part's I/O on its pool thread; empty: file.read
    std::function<double()> now{};                   // test seam: monotonic seconds; empty: steady_clock
    std::function<std::string(const std::filesystem::path&)> disk_of{};  // test seam: a file's whole disk, its sysfs
                                                     // directory <sysfs>/block/<name>; empty: by st_dev
};
struct ReaderStats {                  // for OFFLINE-MISS's and REPLICAS's reports
    std::array<std::uint64_t, 5> bytes{};                   // completed parts' bytes per ByteClass
    std::vector<std::array<std::uint64_t, 4>> drive_bytes;  // the same per drive
    std::vector<double> drive_rate_bps;                     // each drive's rate (calibrated seed, then measured)
    std::uint64_t demand_reads = 0;                         // demand reads ended done
    double demand_ms_sum = 0, demand_ms_max = 0;            // their latencies, submit to done
};

class Reader {
public:
    // Opens each drive's first copy of each pack, groups them in one pool per whole disk, reads the calibration and
    // starts the pools. Throws std::runtime_error.
    Reader(const ModelDir&, const ReaderConfig&);    // Replicas::open(dir, dir.coded_pack(), cfg.replica_dirs).files(),
                                                     // then delegates (tests; the engine passes its DeviceForm's pack)
    Reader(const ReaderFiles&, const ReaderConfig&);
    ~Reader();                        // cancels the unstarted parts, waits for the started ones

    // Any thread.
    Ticket submit(ReadRequest);
    Ticket submit(CacheRead);  // a Prompt Cache object file in cache_dirs[dir]: parts on that dir's drive
    void raise(Ticket, Priority);     // a join: the read's unstarted parts move up to the priority
    bool cancel(Ticket);              // drops its unstarted parts; true if a part had started (done still runs)
    void uploading(int card, bool on);  // non-blocking: card's upload count ±1 (CACHE's I/O thread, via ENGINE)
    placement::IoSnapshot snapshot() const;               // for Tick.io
    std::span<const placement::Drive> drives() const;     // for Budgets.drives: the drives holding a pack
    int lanes(Pack) const;            // "reader lanes": Σ pool depth (after the Engram-drive cap) over the
                                      // drives holding a copy of the pack
    const std::string& disk(int drive) const;  // the whole-disk name (nvme0n1)
    const std::string& model(int drive) const;    // sysfs device/model; "" without
    double calibrated_rate_bps(int drive) const;  // 0 without calibration
    bool holds(int drive, Pack) const;
    int engram_drive() const;         // -1: none
    ReaderStats stats() const;
    double record_latency_ms(int drive, std::uint64_t bytes) const;  // the calibrated single-record latency
};

struct Copy { Pack pack; std::filesystem::path path /* as listed */; std::string disk; };
class Replicas {                      // REPLICAS (include/ttiom/reader/replicas.hpp): the Replica check and the copies
public:
    // Decision 10's check over each directory in order; throws std::runtime_error("replica <file or dir>: <why>").
    // Pack::coded is `coded`, the run's Coded Pack (the DeviceForm's), looked up in a Replica by its file name.
    static Replicas open(const ModelDir&, const CodedPack& coded, std::span<const std::filesystem::path> dirs,
                         const std::filesystem::path& sysfs = "/sys",
                         std::function<std::string(const std::filesystem::path&)> disk_of = {});
    std::span<const Copy> copies(Pack) const;  // the used ones, one per whole disk: the Model Directory's first
    ReaderFiles files() const;
};
namespace detail {                    // src/reader/choice.hpp: the choice of copy, pure
struct Candidate { bool holds, avoid; std::array<std::uint64_t, 3> queued; double rate_bps; };  // one per drive
int choose(std::span<const Candidate>, bool round_robin, Priority, std::uint64_t bytes, std::uint64_t& rr);
}
}  // namespace ttiom::reader
```

- **Pools.** One pread pool per drive, with as many threads as its queue depth: the calibrated depth (1 for `/v/data1`'s 660p, `docs/PERF.md` § Reader calibration; 8 for the SN3000 by `research/ssd-throughput.md`), a `reader.depth` override, or 2 without a calibration. Every pool thread runs on `reader.cpus`, the service CPUs (§ 2).
- **Priorities.** Each drive keeps one FIFO per priority; a free thread takes the head of the highest non-empty one. Demand reads go whole (one read per record, or split, below). Promotion, prefetch and fill reads go in parts of at most `reader.part_kib` (4,096 KiB, whole 4 KiB pages; a Promotion's parts are cut at whole 69,632 B staging units, 60 of them = 4,177,920 B, § 5.3), and a part starts on a drive only while no demand read is queued for that drive. A demand read thus waits at most for the parts already started there. Priority `cache` (SSD-READS), between demand and Promotion, reads the Prompt Cache's SSD Tier files (`CacheRead`: a file the caller opened in `ReaderConfig::cache_dirs[dir]`, a 4 KiB-aligned offset and destination of any size, parts of `reader.part_kib` on that dir's drive with no choice of copy, the last part possibly short). A cache dir on a disk with no pack copy gets a pool of its own after the pack drives (its calibration entry's depth, else `reader.depth`'s, else 2, no `reader_uncalibrated`); `drives()`, `snapshot().drive_rate_bps` and `snapshot().queued` leave cache-only drives and cache bytes out, since the Policy plans expert reads only (`all_drives()` lists every drive). Queued cache bytes count ahead of Promotion and prefetch parts in the choice of copy.
- **Join.** `raise` moves a read in flight to a higher priority: a demand read for an expert whose prefetch or fill is in flight raises that read instead of reading again (`HostCache::demand`), so no expert is read twice for one miss.
- **Cancel.** `cancel` drops a read's unstarted parts; its started parts finish into their destination, and `done` reports `cancelled`.
- **Engram's drive.** On the drive that holds `engram.gguf` the pool's depth is `reader.engram_drive_depth`, by default the calibrated depth − 1 (at least 1), so Engram's buffered reads keep a lane (`spec.md` § Reader and Replicas).
- **Replicas** (REPLICAS): `reader.replica_dirs` lists directories holding copies of `coded-pack.gguf` or `coded-pack-bfp8.gguf`. `Replicas::open` checks them (decision 10) and keeps one copy per whole disk, the Model Directory's first: a copy on a disk that already has one is checked, then left out. At `submit` each read, or each part, is placed one by one on the drive holding a copy whose expected completion time is lowest, (its unstarted bytes at the read's priority or higher + the read's bytes) ÷ the drive's rate (the calibrated seed, then the measured mean; an unrated drive takes the mean of the rated ones, or 1 when none is), ties to the lower drive index; each placed part counts in its drive's queued bytes before the next is placed. `reader.replica_choice` `round_robin` cycles the holding drives instead, one counter per pack, for comparison. `detail::choose` skips avoided drives while a holder that is not avoided remains, but the reader marks none: avoiding shared-link drives during uploads was measured, not adopted (decision 10), so the flag is reported only. A part stays on its drive: a ticket keeps the set of drives holding its parts, which `raise` (in place, never choosing again), `cancel`, a failed part and the destructor walk. Split demand reads (a demand read cut into parts on distinct copies, sized by rate) were measured and not adopted.
- **Shared link** (SHARED-LINK, decision 10): `Drive::card_links` is computed once at construction. CACHE calls `ExpertCacheConfig::upload(true)` on its I/O thread before a job's first write call (Promotions from the SSD or a Host copy, and initial loads) and `upload(false)` once the job ends (after `ready` for a done job; the destructor ends the jobs in flight); ENGINE connects it to `uploading(0, on)`. The reader keeps a count per card, not a flag, since the one I/O thread interleaves jobs' parts. `ReadResult::during_upload` records, at `submit`, whether any card's count was > 0, and MOE's demand reads with it feed the breakdown's `demand_ms_p50_uploading` (`docs/engine.md`).
- **Calibration** (decision 9) gives each drive its depth, rate and single-record latencies: the constructor reads `.ttiom-reader-calibration.json` beside each pack copy and matches its entries by the drive's sysfs model and serial (`docs/engine.md` § Reader calibration); `reader_uncalibrated` names the drives without one.
- **Promotions** (decision 8) and the **fill** (§ 10.3) read through it like the demand path.
- **Byte counters** per class (`ByteClass`) and per drive, and the demand-read latencies, feed OFFLINE-MISS's counters (`plan.md` decision 10). `stats()` counts the bytes of every completed part, also of a cancelled or failed read; the demand count and latencies only of demand reads that ended `done`.
- **Measured rate** (`snapshot().drive_rate_bps`, per drive): at each completed part, sample = its bytes ÷ (its end − max(its start, the drive's previous part end)), mixed into the mean with weight 1 − e^(−Δt / 1 s), Δt that interval; the mean starts at the calibrated rate, or, on an uncalibrated drive, at the first sample (0 before it). At depth 1 it is bytes ÷ service time, at depth d about the drive's aggregate rate. The span points at a buffer the next `snapshot()` refreshes, so one thread (the tick) calls it.
- **`done`** runs once per ticket, on a pool thread, only when none of its parts is in flight, also for `failed` (after the failing part, once its started siblings end) and `cancelled` (a read cancelled before any start is settled by a free thread of its drive), so `dst` is free when the caller learns the outcome. `bytes` counts the completed parts; `queue_ms` and `read_ms` are 0 when no part started. `raise` and `cancel` on an unknown or finished ticket do nothing (`cancel` returns false).
- **Pinning.** Every pool thread is pinned to `reader.cpus` by the constructor; a list that cannot be set gives one `reader_cpus_ignored` per Reader, and the threads run unpinned.

**Decision 8: one reader for every expert read, which `cache::ExpertReader` uses.** `cache::ExpertReader` (`include/ttiom/cache/slot_writer.hpp`) stays CACHE's test seam; its default implementation (`make_reader_expert_reader`) submits a Promotion's parts at Promotion priority into CACHE's staging buffers, and CACHE waits for each. CACHE has one thread, which submits part i + 1 while it writes part i through CQ1 under the write gate (§§ 2, 5.3); the reader thread per I/O lane and `cache.io_threads` are gone (§ 10.9). When `copies_feed_promotions` is true and a Host Cache copy is present, the copy uploads directly without an SSD read (§ 5.3). *Why:* the priorities, the join, the Engram cap and the Replica choice hold only if one queue per drive sees every read. *Rejected:* io_uring (excluded by the Epic: the pread pool reaches the drives' rates at 0.017 CPU-s per GB); a second reader for the Promotions (two queues on one drive cannot honour demand > Promotion).

**Decision 9: drives are whole disks, calibrated by a command.** Two files share a pool iff they are on one whole disk: `st_dev` → `/sys/dev/block/MAJ:MIN` → its parent disk for a partition. **Calibration** is a command, never part of startup (HOST-TIER § Reader and Replicas): `ttiom --calibrate-reader` (READER-CALIBRATION), over the drives that hold the Model Directory's packs and those of `reader.replica_dirs`. Per drive it sweeps queue depths 1, 2, 4, 8 and 16 with random 4 KiB-aligned reads over the calibration size table (`src/reader/calibration.hpp`: 9,125,888, 11,337,728, and 18,800,640 B), and stores the depth (the shallowest within 90 % of the peak at `kChoiceBytes`), the rate at that depth, and the queue-depth-1 p50 latency per size in `.ttiom-reader-calibration.json` in each directory that holds a pack, keyed by the drive's model and serial (sysfs). Without an entry for a drive the engine uses depth 2 and writes one warning `reader_uncalibrated`. **Measured rate:** an exponentially weighted mean of bytes ÷ service time over the completed parts, seeded with the calibrated rate, so it follows the SN3000's thermal throttling. **The calibrated single-record latency** (`acceptance.md` § Decode read efficiency) is the queue-depth-1 p50 latency of one record of the run's Host Form on that drive, linear between the calibrated sizes. *Why a command:* a sweep takes minutes and heats the SN3000, and the drives change rarely. *Rejected:* calibrating at every start (it would delay `ready` and disturb the fill); constant rates (the Epic measures each drive).

**Decision 10: a Replica is checked like the quick check, and a shared link is found in sysfs.** Each file of a Replica directory that the reader uses must equal the Model Directory's manifest entry in size and header checksum (bytes [0, D)): the quick check's steps 2 and 3 for that file, generic over `covers: header` entries. A Replica may hold `coded-pack.gguf` (or `coded-pack-bfp8.gguf`); other files there are ignored. A mismatch is `startup_failed` at step `reader` (ENGINE's startup step for the reader, before the device opens), naming the file. **Shared link:** bit c of `Drive::card_links` is set iff the drive's PCI device, `canonical(<sysfs>/block/<disk>/device)`, and card c's, `canonical(<sysfs>/class/tenstorrent/tenstorrent!<cards[c]>/device)`, have the same root complex (the first `pci<dddd>:<bb>` path component) and the same first PCI function below it. Here that function is the chipset's `00:02.1`, which only nvme2n1 (`/v/data2`'s 660p) shares with card 0 (`research/ssd-throughput.md` § Topology); a path that does not resolve sets no bit, and no key overrides it. The flag is reported only; avoiding flagged drives during uploads was measured and not adopted. *Rejected:* ignoring a mismatched Replica with a warning (it would silently change the drive rates a run measures); a full check of every Replica at startup (a full-pack read, an option of `ttiom-convert verify` instead).

### 10.5 Host-form seam and the row sum

`ttiom::host::HostForm` (HOSTEXP), `include/ttiom/host/host_form.hpp`: where a run's Host Variants live and the CPU kernel over them. Qwen4's Host Forms are `mxfp4` (`coded-pack.gguf`) and `bfp8_b` (`coded-pack-bfp8.gguf`), each with its kernel sized by `MoeShape`.

```cpp
namespace ttiom::host {
enum class FormKind : std::uint8_t { mxfp4, bfp8_b };  // host.form

struct ColdPick {                         // row, expert, weight, group, plus:
    std::int32_t row;
    std::int32_t expert;
    float weight;
    std::int32_t group = 0;
    const std::byte* record = nullptr;    // the expert's record in its Host Cache slot
    const std::atomic<bool>* landed = nullptr;  // its read's mark; null: the record is there already
};

struct WaveRead {                 // a read into a slot this job frees: a later wave's (§ 10.6 step 5.3) or a stream slot's (§ 10.7)
    std::int32_t after;           // the picked expert computing from the slot; its last down block frees it
    std::int32_t expert;          // the expert read into it next; after < expert; its picks' record is after's and their landed is mark
    std::atomic<bool>* mark;      // the slot's landed mark
    std::uint64_t token;          // the caller's (e.g. its HostSlot), handed back to submit
};
struct WaveReads {
    std::span<const WaveRead> reads;                             // empty: no slot is reused in this job
    void (*submit)(void* ctx, const WaveRead&) = nullptr;        // on a pool worker, once per read; must not block
    void* ctx = nullptr;
    bool downs_first = false;     // a chunk step's stream: down units claimed before gate + up (below)
};

class HostKernel {                        // the form's CPU job over slot memory
public:
    virtual ~HostKernel() = default;
    virtual void start(int layer, std::span<const float> x, int n_rows, std::span<const ColdPick> picks,
                       std::span<float> y, int spin_us, const WaveReads& waves) = 0;
    virtual JobTimes wait() = 0;          // JobTimes::resident_done: the end of the last unit that needs no arriving record
};

class HostForm {
public:
    virtual ~HostForm() = default;
    virtual FormKind kind() const = 0;
    virtual FileRange locate(int layer, int expert) const = 0;           // file: the form's reader::Pack
    virtual std::uint64_t slot_bytes(int layer, int expert) const = 0;    // locate().size rounded up to 4 KiB
    bool slots_hold_coded_form() const {              // a slot holds the expert's Coded Pack region as it is:
        return locate(0, 0).file == static_cast<std::uint32_t>(reader::Pack::coded);  // follows from locate
    }
    virtual std::uint64_t scratch_bytes(int max_rows) const = 0;  // host RAM beyond the ledger's prefill-window entry
    virtual std::unique_ptr<HostKernel> make_kernel(ThreadPool&, int max_rows) const = 0;
};

// The one choice point: host.form, once at startup, by ENGINE right after ModelDir::open, at the Model's MoeShape
// (step host_form makes it first). ENGINE hands the form to the ledger (slot_bytes, scratch_bytes), to the Host Cache
// (locate, in MoeStep::prepare) and to MOE's RealBackend, whose make_cold calls make_kernel. mxfp4 needs the MXFP4
// Coded Pack (coded-pack.gguf), bfp8_b the BFP8_b Coded Pack (coded-pack-bfp8.gguf).
std::unique_ptr<HostForm> make_host_form(FormKind, const ModelDir&, const moe::MoeShape&);
}  // namespace ttiom::host
```

- **Claim order and the all-idle time:** in a chunk step's job with waves (`WaveReads::downs_first`, set by MOE for chunk steps only), a claim loop tries a down unit first, then gate + up (a slot frees as soon as its expert is done, PREFILL-STREAM); every other job, a 32-row step's with waves included, keeps gate + up first. `JobTimes::starved` is the time every claim loop of the job found nothing claimable while units were left: an atomic count of idle loops, changed only on their idle transitions; the loop that makes it full stamps the start, the first that leaves (before it tries a claim, once a unit looks claimable) adds the interval. The stamp carries its interval's entry number, and the leaver counts it only when it is its own interval's, so a stamp written after its interval closed is never counted (SWEEP-STALE-IDLE-SINCE). It is the chunk steps' stream stall (§ 10.7); 0 in `ThreadPool::last_job`.
- **The job:** `start` refuses (`std::invalid_argument`, before y is written) a pick without `record`, two picks of one expert with different `record` or `landed`, and `WaveReads` whose `after` or `expert` is unpicked or repeated, with `after ≥ expert`, or whose expert's picks do not carry `after`'s record and `landed == mark`. When `after`'s last down block is done, the worker that ended it clears `*mark`, calls `submit`, and only then may `expert`'s gate + up start, once `*mark` is set again. `resident_done` equals `done` in a job without marks (and in `ThreadPool::last_job`); OFFLINE-MISS's stall ms is measured from it.
- **The sweep** (decision 12) is `src/host/sweep.{hpp,cpp}`, form-independent: a prologue phase (quantizing/converting `x`) and `pool.size()` claim loops on `ThreadPool`, over the form's unit counts and unit functions.
- **Dims from `MoeShape`:** both `mxfp4` and `bfp8_b` forms take `dim`, `inter`, `k`, and `swiglu_limit` from `MoeShape`; for Qwen4 these are `dim = 2,048`, `inter = 512`, `k = 8`, `swiglu_limit = 0` (no clamp, no FP8 rounding).
- **MXFP4 form** (`src/host/mxfp4_form.cpp`): `locate` is the Coded Pack's expert region (`off(L, E)` and `1,671,168 B` for Qwen4, `docs/formats.md` § Coded Pack), slots its size, `slots_hold_coded_form()` true (`copies_feed_promotions` true). Its kernel is `src/host/mxfp4_kernels.cpp` (with `bfp8_kernels.cpp` the only TUs compiled with `-mavx512bf16`): the pages' E2M1 codes widened to bf16 words with the block scale folded into the exponent, `vdpbf16ps` against bf16 activations, tile prefetch 8 tiles ahead; per pick x → bf16 (`mxfp4::round_row`), gate and up to bf16, `h = bf16(weight · silu(g) · u)` (clamped only when `swiglu_limit > 0`, no FP8 rounding when `round_fp8` is false), down in fp32, on the sweep's units: prologue per 4 rows, gate + up per (expert, 64 columns), down per (expert, 32 outputs). Each row takes the same instruction sequence in every call, so its bits depend neither on the pool nor on the other rows. **CPU check:** `make_host_form(mxfp4)` and `make_kernel` throw `std::runtime_error` naming the first missing feature of AVX-512 F, BW, DQ, VL and AVX512_BF16. `scratch_bytes(R)` is `x` and `h` in the kernel's form, the `detail::PickTable` (`src/host/sweep.hpp`) and 64 KiB, with no per-worker term (`mxfp4_scratch_bytes`, the same sizing formula as `bfp8_scratch_bytes` below: `25,459,072 B` at `R = 2,048` for Qwen4's 256 experts and `k = 8`). `host.form` `mxfp4` chooses it (§ 10.9), and step `host_form` fails with the CPU check's message before the device opens.
- **BFP8_b kernel** (`src/host/bfp8_form.cpp`, `make_bfp8_kernel(MoeShape, pool, max_rows)`): the Cold FFN over records of an expert's BFP8_b Coded Form pages (gate, up, down; `docs/formats.md` § Coded Pack, BFP8_b page layout; 3,342,336 B for Qwen4), sized by the `MoeShape` alone. The MXFP4 form's arithmetic at `round_fp8` false, with the weights exact in bf16: x → bf16 once per row, gate and up fp32 dots → bf16, h by `mxfp4::h_block`, down in fp32, each row's experts added in ascending id on the ordered sweep; units: x per 4 rows, gate + up per (expert, tile row of 32), down per (expert, 32 outputs). `src/host/bfp8_kernels.cpp` widens a W-group's face-row bytes to words, turns q into bf16 by a 128-entry table (two `vpermt2w`), ORs in the sign and adds (e − 133) << 7 to the exponent of nonzero words, then `vdpbf16ps` as the MXFP4 kernel; a row's bits depend neither on the pool nor on the other rows. `round_fp8` true is refused, not emulated. **CPU check:** the MXFP4 set (`require_mxfp4_cpu_features`, named `HostKernel (bfp8_b)`). `bfp8_scratch_bytes(R)`: x and h in bf16, the pick table and 64 KiB, no per-worker term: 25,459,072 B at R 2,048 for Qwen4's 256 experts and 8 picks per row (`host_hostexp_bfp8` prints it). A record's gate and up start `bfp8_matrix_stride` apart (the pack's 4 KiB tensor alignment; no padding at Qwen4's dims).
- **BFP8_b form** (`detail::make_bfp8_form`, `src/host/bfp8_form.cpp`): `make_host_form(bfp8_b)` over `ModelDir::coded_pack_bfp8()` (missing: ModelDir's `LoadError` naming `ttiom-convert coded-pack-bfp8`). `locate` is the BFP8_b Coded Pack's expert region (`Pack::coded`, the reader's pack under `bfp8_b`), slots its size rounded to 4 KiB (one class), `slots_hold_coded_form()` true, so its copies feed Promotions; `scratch_bytes` is `bfp8_scratch_bytes`; `make_kernel` checks the pack's form and every expert's shapes and stride against the `MoeShape`, then makes the kernel above.
- **MOE** reaches a form through `moe::ColdSeam`, which keeps `start` and `wait`; its adapter `moe::make_cold_seam` in `src/moe/adapters.cpp` wraps `HostKernel` (passing the step's `WaveReads` to its `start`), so HOSTEXP never includes MOE and MOE's fakes need no form.

**Decision 11: a small interface with two implementations, chosen once.** *Why:* the record location and size, and the kernel over slot memory, are all that differ between the forms (`spec.md` § Host Forms and CPU kernels); the pool, the job's phases, the slots and the miss path are shared. *Rejected:* a plugin registry (excluded by the Epic); the form inside `moe::ColdSeam` (MOE's test fakes would carry it); a transform on read (identity for both forms, so nothing to build).

**Decision 12: ascending-id sums by an ordered sweep, with no per-pick buffers.** The job runs work units over `Sweep` (`src/host/sweep.{hpp,cpp}`): prologue per 4 rows of x; gate + up per (expert, column group); down per (expert, 32-column output block `c`), iterating active experts in ascending id and accumulating directly into `y`:
- gate + up of expert e become claimable once the prologue is done and e's slot has landed (its `ColdPick::landed`);
- down (e, c) becomes claimable once gate + up of e and down (e′, c) of the previous active expert e′ are done; down of the first active expert zeroes block c first;
- each down unit adds expert e's output block directly into `y`.

So every row adds its experts into y in ascending id, bit for bit, whatever the arrival order. One mechanism serves decode, 32-row steps, waves and chunk steps: a slot can be reused once its expert's last down block is done (§§ 10.6, 10.7). It needs no extra per-pick output buffers (the ledger stays small, § 10.8). Its cost: a resident expert above a missing id waits for it in its down blocks. *Rejected:* per-pick fp32 output buffers and an ordered sum at the end (`2,097,152 B` at 32 rows × 8 picks × 2,048, and bit identity would depend on accumulation order); waiting for every arrival before any down (deadlocks waves and stream slots, whose slots free only after their down).

### 10.6 Miss path

The decode, score and 32-row miss path (OFFLINE-MISS), against the per-layer order (§§ 1.5, 3.2). Chunk steps take the same path with § 10.7's changes.

0. **`begin`:** `cold->wait()` for a leftover job, `pause_writes`, `ExpertCache::commit`, then `HostCache::commit` (landed fill and prefetch loads become resident), then `HostCache::set_hot` for the experts the Expert Cache commit made Hot or evicted.
1. Engram `upload` before layer 1.
2. Segment A, whose head is the previous layer's combine.
3. The L1 readback.
4. Top-8 on the host.
5. **`route`:**
   1. **The split**, per distinct pick of the step (the union over its rows): Hot (`ExpertCache::slot`), Host (`HostCache::find`: resident, transient, lingering, or loading, which joins its read), Offline. A lingering pick is taken back at once by `HostCache::touch`: a transient of this step, out of the lingering FIFO, so no lease, wave or stream slot of the step can take its slot before its job is done, and it is in the tick's `Tick.transients`. The tiers go into `LayerStep::tiers`.
   2. **The skip rule** (OFFLINE-SKIP, opt-in: `moe.skip.*`, `docs/engine.md`; `src/moe/skip.{hpp,cpp}`), before any lease, read or Hot table entry, on decode and score rows only (per-row phase; never a prefill row, also not in a 32-row step). Per row, the candidates are its Offline picks (a join counts as Offline) or, with `cold`, every pick not Hot; their mass is the weight over the row's weight sum. The threshold rule (global, per-layer overrides), then the mass budget in ascending mass (ties: the later rank first), then a trim to `min_keep` picks, highest mass first. With substitution (router ranks 1-2 never candidates), each skipped pick in router order takes the highest-ranked unused alternate of the router's ranks 9 … `substitute_top` (`MoeInput::alternates`, § 3.3) that is Hot, or Host-resident in state `resident` under `offline` (looked up without side effects: no `touch`, no join), at its own weight over the picks' sum. Optional renormalisation scales the computed weights back to the row's sum. A skipped pick gets no slot, no read and no CPU pass; a stand-in joins the Hot table or the Cold job like any pick. MOE keeps the result in its own per-pick execution tiers and weights: `LayerStep` (and so `observe`, the Usage Profile and the trace) keeps the split's tiers and the router's weights, so heat counts demand. A test's hook (`moe::detail::Access::set_skip_hook`) runs after the rule and may set more execution tiers to `skipped` only. `MoeCounters::skipped_picks` and `substituted_picks` count them; the tier counters count the router picks that ran.
   3. **Leases** for the Offline Experts in ascending id (`HostCache::lease`). When a class's reserve runs out, the class's rest go in **waves**, planned per class here on the Step Thread (`moe::plan_waves`, `src/moe/waves.hpp`): wave k's slots are ordered by the heat copy of the expert each holds, coldest first, ties to the lower id (§ 10.3's reuse order), and the j-th expert of wave k + 1 takes the j-th slot, so a partial last wave goes on the coldest slots; its picks carry that slot's record and landed mark. Its read (`HostCache::wave_read`, a `host::WaveRead` of the job's `host::WaveReads`, § 10.5) is submitted by the job as soon as that slot's expert has done its last down block, without a map change: the job clears the slot's landed mark, then submits the read, and the new expert's gate + up become claimable only after that submit, once the mark is set again, so they never see the previous expert's bytes as landed. **A class that leases nothing** (its slots all hold this layer's own host picks: the lingering hits the split touched, as many as the class's non-resident slots) waves on those picks instead (LINGERING-HITS-RESERVE): its chain heads are the touched host picks of the class with a pick not skipped and no pin. A: the heads below the class's first Offline Expert are the first wave, each with its own expert, and the rest as above. B (none below): the lowest-id head h takes the first Offline Expert e₀ at once, a wave read into h's slot taken in `start_cold` before the job starts (`wave_read` clears the mark) and submitted right after its start returns (a start that throws leaves no read in flight: the mark is set again), then h follows e₀ in that chain, read again; h keeps its tier `host`, its picks wait on the slot's mark, and its re-read counts as a demand read like a wave's. At most one extra read per class and layer, and the outputs are the same bits (decision 12).
   4. **Demand reads** (`HostCache::demand`) for the leased slots, then the joins of step 1's loading picks (`Reader::raise`).
   5. **The Cold job** over the resident and the arriving picks (decision 12) starts on the pool, before the L2 write, as today's `start_cold`.
   6. The L2 write (unchanged).
6. Segment B: Shared Expert and Hot (unchanged).
7. **`cold`:** `resume_writes`, `observe`, then **the one wait, `cold->wait()`**, for the resident and arriving work alike; `pause_writes`; the failed-read check; `HostCache::end_waves`, which remaps each wave slot to its last expert, a transient, and marks the step's transients computed: on every layer, with an empty span when it has no waves, also on a layer without a Cold job (right after `observe`); the L3 write.
8. **Admit or release at `end`:** at the tick (§ 10.2, Tick order), `Policy::tick`'s `admit` and `release` name each entry of `transients()` once (`static` and `strata` release them all, `tiered` admits by its rule 9); a forced placement skips the Policy and releases them all; then `HostCache::check`, `ExpertCache::apply`, `HostCache::apply`. A step that does not tick (a chunk step, a 32-row step of prompt rows only) releases its transients the same way without the Policy and the Expert Cache, so no step leases against another step's transients.

- **The Step Thread waits** only in `cold->wait()`, in `begin`'s `cold->wait()` for a leftover job, and at the write gate's closes (§ 2). It never waits for the Policy, a Promotion, the fill or a prefetch; a demand read's latency shows up in `cold->wait()` as the stall that OFFLINE-MISS counts (beyond the resident Cold job).
- **A miss never goes to the device.**
- **Failures:** a failed demand read ends the step after the layer's wait and before its L3 write, with a `std::runtime_error` naming (layer, expert) and the cause (`failed` or `cancelled`), as a failed join does; no retry, and no release (the step's error is fatal to the engine). A failed wave read is reported the same way, as a failed demand read naming its expert; MOE records each wave read's result itself (its slot's `HostCache::failed` reflects only the slot's last read, so a leased read is judged by its own result). A class's first Offline Expert with no lease and no chain head (step 5.3) is `std::logic_error`: the reserve floor's slots are never resident or loading, so this needs every touched slot of the class pinned or skipped.
- **32 Sessions:** the split and the reads cover the union of the step's rows, so each distinct Offline Expert is read once and computed once over all its rows; waves keep the ascending-id order per row (BATCH-STREAM).
- **Reproducible Mode:** `static` in all three tiers, the fill waited for, every transient released at each tick, no prefetch; waves are planned from the reuse order alone, so the bits depend only on the Hot set and the Host Form.

**Decision 13: the miss path lives in `route` and `cold`, around today's single wait.** *Why:* the split needs the host top-6 (step 4) and must precede the L2 write; the job must start before L2 and segment B to overlap them, as today; and folding the arrivals into the same job keeps one wait per layer, so the device's idle time after B_L grows only by the stall itself. *Rejected:* a second job for the arriving experts (two waits, and the ascending-id order across two jobs needs per-pick buffers); waiting for the demand reads in `route` before starting the job (the resident work and segment B would then wait for the drive).

### 10.7 Prefill streaming

A **chunk step** is a step of more than 32 rows (DENSE's chunk shape, § 3.1); a step of up to 32 rows follows § 10.6's decode rules, whatever its phase. In a chunk step (PREFILL-STREAM):
- **Stream slots:** `prefill.stream_slots` per class (`MoeOptions::stream_slots`), by default "auto" = reader lanes (`Reader::lanes` of the Host Form's pack, § 10.4) + CPU workers, 17 here. In each layer's `route` after the split, a chunk step leases nothing: per class, `HostCache::stream_slot` hands out up to min(`stream_slots`, the class's needed Offline Experts) slots, each the slot `lease` would take (tiers 1–3 of the reuse order, § 10.3) but without a map entry (taking a lingering slot drops its entry), in state transient yet in no list, so nothing else leases, reuses or lists it and a lingering pick that the split took back by `touch` is never one. After the layer's wait, before the failed-read check (a stream slot holds no map entry, so partial bytes are safe to free), `HostCache::end_stream` returns them free and unmapped to the back of the freed FIFO, in hand-out order, so once the never-used slots ahead of them are taken, the layers and chunks cycle the same slots (tier 1's freed FIFO) and never reach a lingering one again. A class's reserve floor is at least `stream_slots` (ENGINE raises the ledger's floor to it), and `MoeStep::prepare` refuses a class with fewer slots. When fewer slots are left, the stream runs with those. A class that gets none (its whole reserve lingers with this layer's picks, all taken back by `touch`; e.g. a layer that is a size class of its own, after a decode at a cap) falls back to LINGERING-HITS-RESERVE's head chains as waves do (§ 10.6 step 5.3), with at most min(`stream_slots`, its Offline Experts) heads, the lowest below its first Offline Expert (case A) or the one case B takes; each becomes a stream slot (`HostCache::stream_head`: unmapped and out of the transient list, its bytes and mark kept, so its own expert is still computed from it), and `end_stream` frees it with the others. Those heads are the class's oldest lingering hits counted as its stream slots, so no streamed expert keeps a map entry and every other lingering slot is unchanged; with no head either it is `std::logic_error`. `end_waves` then maps the non-stream wave slots only.
- **Reads:** the chunk's Offline Experts of a class (the union over its rows) go in ascending id, which is file order in both packs: the first `stream_slots` into the stream slots, read as the job starts (taken by `wave_read` before `start`, sent after it, as § 10.6's case B early reads), the rest chained onto them by `moe::plan_waves` over a zero heat, so wave k + 1's j-th expert takes the slot of wave k's j-th lowest and the chains are ascending. Whole records, at demand priority (byte class `demand`), each read once per chunk, with at most `stream_slots` in flight: the read-ahead depth. A slot is freed when its expert's last down block is done (decision 12): the next read into it is a `host::WaveRead` of the job's `host::WaveReads` (§ 10.5), submitted by the job. **Ordered issue:** every read of a chunk-step layer, first wave and chained, is sent in ascending expert id: a read made ready (its `wave_read` taken, or refused and settled) is sent by whoever then holds a send flag and finds it next in order; one that finds the flag held leaves, and the holder checks again after it lets go, so nobody waits and no ready read is left behind. It cannot deadlock: a read only waits for reads of lower ids, and a slot frees only on its own, lower, expert. Replicas: each read goes where the reader's choice rule sends it. The first stream reads are polled by the Cold wait like leased reads (the step watchdog's progress marks); the chained ones are the layer's tail.
- **Compute:** in a chunk step's job with waves (so every chunk step with more Offline Experts than stream slots), a claim loop takes a down unit before a gate + up unit (§ 10.5; 32-row steps keep gate + up first), so slots turn over at the drives' pace; the sums keep ascending id by decision 12, whatever the landing order.
- **No displacement:** a chunk step displaces no resident, admits nothing and evicts nothing: the indirection map's resident entries and every slot outside its stream slots are unchanged, and a streamed expert leaves no map entry. Its picks keep tier Offline in `LayerStep` (never a transient, so no Policy can admit one); the Policy still sees its tiers and counts its heat (`research/policy-combination.md` § 2, Prefill), and a chunk step does not tick. Reproducible Mode takes the same path.
- **Counts:** per chunk-step layer MOE adds to the breakdown the stream reads and bytes (also counted as demand reads), the distinct Offline Experts' bytes in whole pages, the joins, the stream stall (`JobTimes::starved`) and the span from its first stream read's submit to its last one's landing (`docs/engine.md` § Request statistics).
- **Where the other prefill features act:** PREFILL-WINDOW's chunk size is chosen per chunk turn in ENGINE's scheduler (`prefill.shared_chunk_tokens`, growth past 2,048 only while no other Session has a part ready); LAYER-MAJOR-SWEEP acts at the same turn as a grown chunk and in the last chunk's `route` (below). The device streaming window was not built (§ 10.1, Not built).

**Decision 14: stream slots from the reserve, in file order.** *Why:* the reserve already holds free slots per class outside the residents, so a chunk cycles a fixed set of them and the residents and the rest of the reserve survive; ascending id is both the sweep's order (decision 12) and the packs' file order, so the reads run near sequentially. *Rejected:* a separate stream pool (bytes taken from the Host Cache for prefill alone); admitting the chunk's reads (a 2,048-row chunk would flush the decode working set).

**Prefill Sweep (LAYER-MAJOR-SWEEP).** A sweep's layer (§ 3.2) is one chunk-step layer over the n rows of its W chunks; everything above applies to it, with the union over all n rows where it says "the chunk's":
- **`route(c)`, per chunk in chunk order:** the Hot side of chunk c (`ExpertCache::slot`, fixed for the call, since only `begin` commits) and its Hot picks; chunk c's `x`, converted to fp32, into rows `first_row` … of the job's input; its picks, weights and tiers into chunk c's `LayerStep`. **At the last chunk's `route`:** the split of § 10.6 step 5.1 over the union of the n rows (Host, Offline, joins, `touch`), the stream slots and the ordered issue over the union's Offline Experts, so each is read once per sweep, in ascending id, which is file order; the job's start over all n rows (`ColdSeam::start` with n rows); then the W chunks' L2 tables, each into its own table set (§ 4.4).
- **`hot(c)`, per chunk:** the Hot Experts at the R shape from chunk c's tables into chunk c's Hot sum, summed in slot order: the chunk step's work and bits.
- **`cold`, once per layer:** the write gate, the one wait, `end_stream`, the failed-read check, `end_waves`, the counters, the layer's progress mark; no L3 write.
- **`cold_sum(c)`, per chunk, before chunk c's step 6:** chunk c's valid rows of the job's Cold sum into the one L3 staging `[R, 2,048]` (§ 3.5), with the staging's rule for rows that turn into padding. When no row of the sweep has a Cold pick in the layer, no write and no add, as in a chunk step.
- **Heat, profile and trace as W chunk steps.** No tick, no admission, no displacement, as a chunk step. `observe` and the Usage Profile's count run per chunk at `end`, in the order W chunk steps would call them (chunk by chunk, each over its 40 layers), from per-(layer, chunk) copies of the `LayerStep` spans (§ 10.8). The Policy's heat, the Usage Profile and the routing trace's step records are then those of the W chunk steps (`docs/formats.md`: "the step records of a step's 40 layers, then the tick"). The sweep layer's `layer_ms`, `cpu_ms` and `device_ms` go on its last chunk's record, 0 on the others, so the trace's sums stay the call's.
- **What the job's late start costs.** The job starts after A(L, W − 1)'s readback, so the CPU idles while the device runs the layer's W segments A. A chunk step idles there too, since A_{L+1} waits for layer L's Cold sum. The W segments B then overlap the job (decision 22).

**Decision 24: one Cold job per sweep layer over all its rows, started at the last chunk's `route`; the Hot side per chunk at R; the Cold sum written chunk by chunk through the one staging.** *Why:* an Offline Expert must be computed over all its rows while its record is in a stream slot, so the job needs every chunk's picks. One job keeps decision 13's single wait and decision 12's per-row ascending-id sum, whatever the tier. The Hot side per chunk keeps DEVEXP's tables, passes and bits. The per-chunk writes move the same bytes as W stagings would, in one. *Rejected:* starting the job at chunk 0 and adding later chunks' rows to it (an expert computed before all its rows are known must be read again or held past its stream slot); per-chunk jobs for the Host-resident experts plus one job for the Offline ones (two jobs, so the ascending-id order across them needs per-pick buffers, as decision 13 rejected); W L3 stagings; one `observe` over all n rows per layer (another heat sequence and record order than W chunk steps, so the Placement after a sweep would differ from the chunk path's).

- **Liveness.** The marks of a chunk step (each stream slot's first read, the joins, the demand reads, each layer's end), plus each chunk's `route` in a sweep: its readback proves the device ran A(L, c). All paths remain well under the default `step_timeout_ms` of 120 s (a layer of 256 Qwen4 experts is ≈ 0.43 GB at `mxfp4` and ≈ 0.86 GB at `bfp8_b`). ENGINE writes one `progress` per call (`prefilled` up by n) and `busy` from the marks, as for a grown chunk (`docs/ENGINE-JSONL.md` § Lifecycle). *Rejected:* a mark per enqueued segment (an enqueue proves nothing about the device), and a longer `step_timeout_ms` for sweeps (a second timeout to set).
- **Counters.** The breakdown's `step()` once per call; the sweep's per-layer event marks once per layer, the per-chunk ones (picks, `l2_written`, `b_enqueued`) from its last chunk; `readbacks` W per layer; the stream counts above once per sweep layer, over the union (reads, bytes, distinct Offline bytes, joins, stall, span); under `perf.sync_segments`, `perf_layers`' `a_ms[L]` and `b_ms[L]` summed over the chunks. `docs/engine.md` § Request statistics sums these per request, so their meaning is unchanged.
- **Accuracy.** Claim: in Reproducible Mode a sweep gives bit for bit the logits, KV and state of the W chunk steps of the same R it replaces, and outside it whenever no Promotion or fill load commits during the prompt. Every (layer, chunk) runs the chunk step's ops on the same inputs (§ 3.2). There are three differences, none of which reaches a value:
  1. **KV rows of later chunks** sit where a chunk step has stale rows: QSA K/V rows and pooled index keys past chunk c's visible counts. `qsa_attention` reads only `qsa_index_list` entries (which hold visible positions only), `indexer_score_dsa` masks each row by `qsa.row_kv_len` (scores past the row's valid blocks are replaced with −inf), and `topk_large_indices` selects inside `qsa.windows` (`[u · S/4, ⌊(p + 1)/4⌋)`). The unfinished 4-position block's raw keys stay in the Session's tail and are not written to the pooled-key rows until the block completes.
  2. **The Cold job's row count** is n instead of R. A row's bits do not depend on it: both the `mxfp4` and `bfp8_b` Host Kernels compute each row's dot independently (`mxfp4::rows_dot` / `bfp8_kernels.cpp`) and add each row's experts in ascending id (§ 8.1.5 rows 1 and 5). The tier that supplied a record (Host or Offline, wave or stream slot) never changes the bits (decision 12).
  3. **Commits:** a chunk step's `begin` commits Promotions and fill loads that land during the prompt, a sweep's only at its start. Outside Reproducible Mode some picks may therefore run on the other tier (Device Variant against Host Variant), within the REF bounds (`docs/REFDATA.md` § Device bounds (Qwen)), as a different chunk size already allows. In Reproducible Mode nothing promotes and the fill completes before `ready` (§ 10.6).

  Heat and the trace follow W chunk steps (above), so the Placement after a sweep is the chunk path's. Refer to `docs/PERF.md` for measured sweep throughput cells.

### 10.8 Host memory ledger

MEM-LEDGER (`engine::MemoryLedger`, `src/engine/memory_ledger.{hpp,cpp}`; Qwen4's measured constants come from `LedgerModel` in `src/model/model.cpp` via `LedgerInputs::model`) splits the cap once at startup, before the device opens. Its inputs are the cap, the config (`R = prefill.chunk_tokens`, `S = sessions`, `C = context_length`, `prefill.sweep_tokens`), the slot bytes per `(layer, expert)`, the Host Form's scratch bytes and the reserve floor, all plain numbers: ENGINE takes them from the `HostForm` it made right after `ModelDir::open` (`slot_bytes`, `scratch_bytes`, § 10.5) and from the `Reader` (`lanes`), so MEM-LEDGER includes no HOSTEXP or READER header. It calls `placement::host_classes` (§ 10.2) for the classes.

| Entry | Kind | Formula (Qwen4 `LedgerModel` in `src/model/model.cpp`) | Qwen4 `S=1, C=262,144` (160 GiB, MXFP4) | Qwen4 `S=4, C=262,144` (160 GiB, MXFP4) |
|---|---|---|---|---|
| Engram allowance | page cache (printed apart) | `LedgerModel::engram_allowance`: `1,000,000,000` B | `1,000,000,000` | `1,000,000,000` |
| Dense and scratch buffers, fixed | anonymous | `LedgerModel::fixed_buffers`: `1,208,929,552` B | `1,208,929,552` | `1,208,929,552` |
| Prefill window buffers | anonymous | `LedgerModel::prefill_per_row` (`62,025` B) × R | `127,027,200` | `127,027,200` |
| Prefill sweep buffers | anonymous | (`prefill.sweep_tokens` − R) × (`LedgerModel::sweep_per_row` `24,700` B + per-row kernel scratch); 0 without sweeps | `0` | `0` |
| Promotion staging | anonymous | 4 parts in flight × one Promotion part | `16,711,680` | `16,711,680` |
| Startup transient (dense upload, before `ready`) | anonymous | 0: freed before the Host Cache region is mapped (decision 7) | `0` | `0` |
| Per-Session host state | anonymous | `470,000` B × S + `LedgerModel::session_token_bytes` (`5` B) × S × C | `1,780,720` | `7,122,880` |
| Prompt Cache host Tier (`prompt_cache_host`) | anonymous | `prompt_cache.host.mib`: N MiB; `"auto"` below; omitted when the Prompt Cache is off | — | — |
| tt-metal: host sysmem | hugetlb (printed apart) | one 1 GiB page (`1,073,741,824` B) | `1,073,741,824` | `1,073,741,824` |
| tt-metal: binary and libraries | page cache, file-mapped | `81,000,000` B | `81,000,000` | `81,000,000` |
| Kernel: page tables | kernel | Host Cache / 512 (8 B per 4 KiB page) | `326,617,024` | `326,607,856` |
| Kernel: slab for page cache | kernel | `160,000,000` B | `160,000,000` | `160,000,000` |
| glibc malloc arena slack | anonymous | `550,000,000` B | `550,000,000` | `550,000,000` |
| Host Cache metadata (map, slot states, heat copy) | anonymous | `layers × experts × 64` B (`655,360` B for Qwen4's 40 × 256) | `655,360` | `655,360` |
| Host Form scratch | anonymous | `HostForm::scratch_bytes(max(R, prefill.sweep_tokens))` | `25,459,072` | `25,459,072` |
| **Host Cache** | anonymous, locked | `⌊(cap − the entries above except page tables) · 512 / 513⌋`, rounded down to 4 KiB | `167,226,769,408` | `167,221,436,416` |
| Host Cache region (MXFP4, 10,257 × 1,671,168 B) | anonymous, locked | 10,240 experts + 17 reserve floor | `17,141,170,176` | `17,141,170,176` |
| Total anonymous (`anonymous()`) | anonymous | Σ anonymous entries + region | `19,071,733,760` | `19,077,075,920` |

- **Qwen4 constants and measurement (`src/model/model.cpp`, final: `QWEN-RUNS/PLACEMENT`, 2026-12-14):** `engram_allowance` (`1,000,000,000` B) stays a 1 GB allowance (no run in PLACEMENT runs 1–10 passed its cap). `fixed_buffers` (`1,208,929,552` B) and `prefill_per_row` (`62,025` B) are kept from ASSEMBLY's least-squares fit over three `ttiom-eval speed --cap-gib 128` runs at chunk 2,048, 512 and 1,024 (residuals within 0.03 % of RSS), because all ten PLACEMENT runs (128k–1M context, 1 and 4 Sessions, MXFP4 and BFP8_b, BFP8_b and bf16 KV, sweep 8,192, filled 256k) stayed within `|ledger_ratio − 1| ≤ 0.013` (bound 0.03). `session_token_bytes` (`5` B/token) is the least-squares slope of `median VmRSS − other anonymous − 470,000 × S` against `S × C` over PLACEMENT runs 1–5 (`5.09` B/token → `5` B/token; shared `kSessionBytes` `470,000` B verified by run 5 at `S = 4`). `sweep_per_row` (`24,700` B/row) is measured from PLACEMENT run 6 (`prefill.sweep_tokens = 8,192`, `R = 2,048`) against run 1 (`sweep = 2,048`): `(Δ median VmRSS 227,893,248 B − Δ host_form_scratch 76,136,448 B) / 6,144 = 24,700` B/row, larger than ASSEMBLY's code-derived `23,923` B/row (+777 B/row from allocator growth and page rounding). With these final constants, every run of the 10-run matrix (2′, 5′, 7′, 10′ measured; 1, 3, 4, 6, 8, 9 recomputed) has no OOM kill, `peak_rss ≤ cap`, and `ledger_ratio` in `1.003–1.012` (`|ratio − 1| ≤ 0.0122`). The two Qwen4 columns above (160 GiB cap = `171,798,691,840` B, `R = 2,048`, MXFP4, no Prompt Cache entry) are checked to the byte by `host_engine_memory` (`test/engine/test_memory_ledger.cpp`).
- The page-table entry is solved with the Host Cache: the Host Cache gets 512/513 of what the other entries leave, and the page tables the remainder (8 B per 4 KiB page).
- The region is Σ slots × slot bytes of `host_classes` (§ 10.2), at most the Host Cache entry.
- **Prompt Cache host Tier** (`resolve_prompt_cache`, after `resolve_sweep`, only while the Prompt Cache is on): a set N is N MiB (`set`); `"auto"` takes the slack, the Host Cache entry less the region of the split without it, less 1 GiB (`slack`), when that leaves at least the fallback, else the fallback (1 GiB, `host_cache`), with or without SSD directories (`docs/adr/006-cache.md`). Then the cap is split again with it; under `"auto"` a split that fails (the Host Cache below its floors) keeps the split without the entry and the Prompt Cache is off for the run (a set N's failed split fails startup). The sweep's `"auto"` decision is made without this entry. `ready.prompt_cache.host` reports the bytes and the source.
- **Cap:** `memory.cap_mib`, by default "auto" = min(RLIMIT_MEMLOCK soft limit, MemAvailable − 8 GiB) at startup (`spec.md` § Host Cache and memory).
- **Inputs:** `ledger_inputs` (`src/engine/device_backend.cpp`, pure) fills `LedgerInputs` from the device params, the Coded Pack's dimensions, the `HostForm` (`slot_bytes` per (layer, expert), `scratch_bytes(prefill.chunk_tokens)`, the per-row sweep scratch of its kind) and the `Reader`: reserve floor = `lanes` of the form's pack (`locate(0, 0).file`) + the size of `host.cpus` (16 + 1 = 17 here: one drive of depth 1, 16 pool CPUs); `copies_feed_promotions` = `slots_hold_coded_form()`, which `split_memory` copies into `MemoryLedger::host` (true for both `mxfp4` and `bfp8_b`). Startup order: `model_dir`, `host_form`, `reader`, `usage profile`, `memory`.
- **Print:** event `memory_ledger` {`cap`, `cap_source` (`rlimit_memlock`, `mem_available` or `set`), `entries` [{`name`, `bytes`, `kind` (`anonymous`, `page_cache`, `hugetlb`, `kernel`)}], `host_cache` {`bytes`, `region`, `classes` [{`slot_bytes`, `slots`, `reserve_floor`}]}, `anonymous`, `sweep_tokens`}, once, before the device opens. `entries` holds every row of the table but the Host Cache, which is `host_cache.bytes`; `anonymous` is Σ the anonymous entries + `region`, the figure to compare with `VmHWM`.
- **Failure:** a Host Cache below Σ reserve_floor × slot_bytes over the classes is `startup_failed` at step `memory`, naming the cap, its source and the bytes the floors need. Above the floors every cap starts: records that do not fit are Offline, read on demand (§ 10.6).

**Decision 16: one static table, the Host Cache last.** *Why:* every entry but the Host Cache is fixed at startup by the config, so one split suffices (no dynamic arbiter, `spec.md` § Do not overengineer), and printing it lets benchmarks check it against RSS. Mapping the region after the dense upload removes the transient term. Counting the hugetlb page keeps the cap honest: it is host RAM the engine holds, though neither `memory.current` nor MemAvailable shows it. *Rejected:* a transient entry; a separate cap per component (several keys for one RAM); leaving the hugetlb page out (`MemoryMax` would sit 1 GiB below the cap).

### 10.9 Config keys

Under § 1.1's owner-prefix rule; each key is documented in `docs/engine.md`. "Owner" is the component whose code parses it. The hardware table in `src/model/model.cpp` selects defaults by `(cores, cap)`.

| Key | Type, default | Owner (prefix) | Owner Issue |
|---|---|---|---|
| `memory.cap_mib` | "auto" or int MiB; "auto" = min(RLIMIT_MEMLOCK soft limit, MemAvailable − 8 GiB) | ENGINE | HOST-TIER/MEM-LEDGER |
| `memory.lock_host_variants` | bool, true; locks the Host Cache region (§ 10.3) | ENGINE (`HostCacheConfig::lock`, which HOST-CACHE takes) | HOST-TIER/HOST-CUTOVER |
| `moe.host_fill` | bool, true; false: the fill starts with no loads, `host_cache_loaded` at once with `experts` 0, every non-Hot expert Offline until read (§ 10.3 Fill) | MOE (`MoeOptions::host_fill`) | HOST-TIER/OFFLINE-MISS |
| `moe.skip.*` (eight keys: `candidates`, `threshold`, `layer_thresholds`, `mass_budget`, `min_keep`, `renormalize`, `substitute`, `substitute_top`) | the opt-in skip rule, off by default (`docs/engine.md` has each default and range) | MOE (`MoeOptions::skip`); DENSE (`dense::Config::alternates`, from `substitute_top`) | OFFLINE-SKIP |
| `host.form` | Qwen4 Host Form: `"mxfp4"` or `"bfp8_b"`, rule: hardware table (default `"mxfp4"`) | HOSTEXP | HOST-TIER/MXFP4-KERNEL; 007-QWEN4-35B |
| `qwen4.kv_format` | `"bfp8_b"` or `"bf16"`, default `"bfp8_b"` (§ 11.3) | ENGINE (`Model`) | 007-QWEN4-35B |
| `qwen4.fp32` | subset of `hc,qsa,indexer,router`, default `"hc,qsa,indexer,router"` (§ 11.3) | ENGINE (`Model`) | 007-QWEN4-35B/CEILING |
| `reader.cpus` | cpulist, by rule the service CPUs (§ 2) | READER | HOST-TIER/READER |
| `reader.depth` | "auto" or "<disk>=<n>,…" (whole disk names, n ≥ 1): the calibrated depths, or 2 | READER | HOST-TIER/READER |
| `reader.part_kib` | int, 4,096 (≥ 68, at most 4,096) | READER | HOST-TIER/READER |
| `reader.engram_drive_depth` | "auto" or int ≥ 1; "auto" = calibrated depth − 1, at least 1 | READER | HOST-TIER/READER |
| `reader.replica_dirs` | JSON array of non-empty path strings (ENGINE's `path_list` kind), [] | READER | HOST-TIER/REPLICAS |
| `reader.replica_choice` | "expected" or "round_robin", "expected" | READER | HOST-TIER/REPLICAS |
| `prefill.stream_slots` | "auto" or int ≥ 2; "auto" = reader lanes + CPU workers | ENGINE (read by MOE) | PREFILL-STREAM; "auto"'s rule PREFILL-WINDOW |
| `prefill.sweep_tokens` | rule: hardware table (built-in "auto"); "auto" or int: a multiple of `prefill.chunk_tokens`, from it up to `context_length`; equal to it = no sweep. "auto" = 32,768 (rounded down to a multiple of R, at most `context_length`) when the memory ledger without sweeps leaves a record of the Host Form outside the Host Cache, else `prefill.chunk_tokens`; also `prefill.chunk_tokens` in Reproducible Mode at `sessions` > 1 (decision 25) | ENGINE (read by DENSE, MOE, ENGRAM and the scheduler) | LAYER-MAJOR-SWEEP |
| `placement.policy` | `"static"`, `"strata"`, `"tiered"`; default `"tiered"` (the placement library's own default stays `"strata"`, whose goldens replay it) | POLICY | POLICY-TIERED |
| `placement.tiered.host_margin` | number ≥ 1, 1.0 | POLICY | POLICY-TIERED |
| `placement.tiered.host_bonus` | number ≥ 0, 1.0 | POLICY | POLICY-TIERED |
| `placement.tiered.tail_keep` | int 0–2, 1 | POLICY | POLICY-TIERED |
| `placement.tiered.reserve_gain` | number > 0, 1.5 | POLICY | POLICY-TIERED |
| `placement.tiered.reserve_max` | number 0–1, 0.02 | POLICY | POLICY-TIERED |
| `placement.tiered.swap_io_budget` | int B per token ≥ 0, 4,194,304 (the replay's starting value) | POLICY | POLICY-TIERED |
| `placement.tiered.swap_backlog_records` | int ≥ 0, 2 | POLICY | POLICY-TIERED |
| `prefill.shared_chunk_tokens` | int, 2,048 (effective: at most `prefill.chunk_tokens`) | ENGINE (the scheduler) | PREFILL-WINDOW |

- **Prefixes:** `moe.*` (MOE, `moe.host_fill`, `moe.skip.*`) and `qwen4.*`. Keys named for LOOKAHEAD (`placement.lookahead.*`) and DEVICE-WINDOW (`prefill.device_window*`) were never added (§ 10.1, Not built).
- **Retired or changed** (by READER unless named):
  - `cache.io_threads` retires (by PROMOTION-READS, as the four below): the reads run on the drive pools, and CACHE keeps one thread (decision 8).
  - `cache.io_cpus` becomes `reader.cpus`, which also pins CACHE's thread.
  - `cache.direct_io` retires: every expert read is O_DIRECT; `DirectReader`'s fallback to buffered reads stays automatic.
  - `cache.staging_mib` becomes `reader.part_kib`: a Promotion part is cut at whole 69,632 B staging units (60 = 4,177,920 B at the default), and `cache.verify_checksums` hashes a matrix across its parts with the streaming XXH3 (§ 5.3).
  - `cache.staging_buffers` becomes the parts in flight (4, fixed).
  - The `io_cpus_ignored` warning becomes `reader_cpus_ignored`, which CACHE gives once for its thread.
  - `memory.lock_host_variants` fails startup (`startup_failed`) if `mlock2` fails (HOST-CUTOVER).
  - `engram.cpus` defaults to the service CPUs (READER, with § 2's rule).
- **Defaults:** Qwen4's hardware table (`src/model/model.cpp`) gives `host.form` (`"mxfp4"`), `prefill.chunk_tokens` (`2048`), and `prefill.sweep_tokens` (`"auto"`) per `(cores, cap)` row; `placement.policy` `tiered` and `placement.tiered.swap_io_budget` 4 MiB are built-in defaults.

**Decision 18: the keys under their owners' prefixes, with `reader.*` and `moe.*` new.** *Why:* § 1.1's rule gives each key to the component that parses it, and the reader's keys cover reads that CACHE no longer makes alone. *Rejected:* keeping the `cache.*` I/O keys (they would configure the reader from the Expert Cache's prefix); a `replicas.*` prefix (REPLICAS is part of READER's namespace and pools).

**Decision 19: hardware-dependent defaults come from one compiled-in table.** ENGINE's config (`include/ttiom/engine/hardware_defaults.hpp`, `src/engine/hardware_defaults.cpp`) picks among the Model's rows (`src/model/model.cpp`'s `hardware_rows()`), keyed by (physical cores in the startup affinity mask, resolved cap); the row is the one with the largest measured core count ≤ the cores and, among its rows, the largest measured cap ≤ the cap (the smallest where none is: 8 cores, 128 GiB). A table value replaces only a built-in default: the file, `--set` and Reproducible Mode win over it, and the `config` event gives its source as `hardware`. Values are per Host Form. The CPU lists of § 2 stay a rule over the topology. *Why:* one lookup at config resolution keeps every key's precedence as today, and the table is reviewable in one place. *Rejected:* per-key "auto" rules (each Issue would invent its own); a defaults file in the Model Directory (the defaults belong to the build, not to the model).

**Decision 25: `prefill.sweep_tokens`, by default "auto": a 32,768-row sweep where some expert is Offline at open.** ENGINE resolves it at step `memory`: the ledger is split without the sweep's entries; if the Host Cache it leaves cannot hold every record of the Host Form, "auto" is 32,768 and the ledger is split again with them (it only shrinks the Host Cache, so experts stay Offline), else the key is `prefill.chunk_tokens`. In Reproducible Mode at `sessions` > 1 no sweep can run (§ 8.1.3), so "auto" is the chunk there too. A set int skips both splits, and its failure is the usual `startup_failed`; when the second split of "auto" fails, "auto" is the chunk with the first split, so a cap that starts without sweeps still starts. `resolve_sweep` (`src/engine/memory_ledger.cpp`) is the rule. The resolved value goes into the `memory_ledger` event, as `sweep_tokens`: that event is written at the step that resolves it, while the `config` event is written before the backend is built (`app/main.cpp`). For Qwen4 `mxfp4` at standard caps (60–186 GiB), all 10,240 experts fit in the Host Cache (`17.11 GB`), so `"auto"` resolves to `prefill.chunk_tokens`; under `bfp8_b` or tight memory caps where experts sit Offline, `"auto"` activates the sweep. *Why:* the sweep pays only where prefill reads the SSD; with every Host Variant resident it saves at most RAM reads of the same records and would cost sweep scratch slots. *Rejected:* 32,768 for every configuration; off by default; an int of rows that need not divide by R (the last chunk of every sweep would be short).

## 11. Qwen4-35B-A3B

Qwen4-35B-A3B ("Qwen") on one Blackhole card and host: its per-layer data flow with a verdict per op (§ 11.1), its device memory budget (§ 11.2), its precision per tensor class (§ 11.3) and Reproducible Mode (§ 11.4). The design originates from `007-QWEN4-35B/DESIGN`.

The Backbone: embedding [248,320, 2,048] (untied from the head); 40 layers, each an attention half and an FFN half around a residual of 4 streams × 2,048 (Gated Residual, GR); layers 3, 7, …, 39 (10) use QSA (sparse attention), the other 30 Gated DeltaNet (GDN, linear attention with a Recurrent State); every FFN half is MoE (256 Routed Experts, top-8, inter 512, plus a Shared Expert); one Engram block (Qwen's n-gram embedding, 16 heads × 128 over a 160,003,584-row table) before layer 1's attention read; native context 1,048,576 (partial RoPE on 64 of 256 dims, θ 10,000,000).

### 11.1 Per-layer data flow

The segment skeleton is § 1.5's: segment A_L holds layer L − 1's MoE combine and FFN GR write, at L = 1 the Engram block, then layer L's attention GR read, mixer (GDN or QSA), attention GR write, FFN GR read and router, up to the staging copy; readback L1 and `route_rows` on the host; segment B_L the Shared Expert and the Hot Experts; H the last combine, GR write, the final GR read and the head. A decode step makes 81 replays and 41 readbacks, and at most 138 writes a step (one E; the first decode step after a short prompt tail adds its E0 and E zero regions: `docs/PERF.md` § Breakdown; `qwen4_engine`).

**Verdict:** *reuse* (the op as is), *parameters* (an existing op or stage with other dims, constants or a new parameter), *new*. New work is a **composite** (TTNN and ttiom ops in a stage, no kernel of its own) or a **custom op** (`OP-<NAME>`, a device operation of § 1.4). R is the shape's rows (32 or the chunk).

| # | Step | Op | Verdict | New work |
|---|---|---|---|---|
| 1 | Embedding | CPU gather from the bf16 table in RAM (E0), tilized at the head of A_0, copied into the 4 streams `[R, 4·2,048]` fp32 (`expand_embedding`); the stage tests write E0 themselves with `EmbeddingTable::gather` (`Runtime::write_e0` is the Runtime's) | parameters (width) | — |
| 2 | Engram rows (L = 1) | host: Qwen's `HashPolicy` (raw ids, bigram heads 0–7, trigram 8–15, EOS cut at 248044), `Lookup`, `RowReader` (16 rows of 128 values per token), dequantized to bf16; `EngramHook::upload` | parameters (`include/ttiom/engram/policy.hpp`) | — |
| 3 | Engram key and value | `key_proj` [8,192 ← 2,048] (one key per stream), `value_proj` [2,048 ← 2,048] on the tilized bf16 rows: `ttnn::matmul`, fp32 out, HiFi4 for either Device Pack dtype (bfp8_b, bf16 under `--dense-bf16`) | reuse | — |
| 4 | Engram gate | per stream zero-centred RMSNorm of key and residual (`block_norm`, group 2,048, fp32 out), dot / √2,048 (the per-stream sums as the column sum of a transpose on a `[R/32, 4, 32, 2,048]` page view, row-independent), signed square root, sigmoid, × value (broadcast over the streams and columns at once) | new | composite on `OP-BLOCK-NORM-GROUPS`, `ttnn` eltwise and reductions (`src/model/dense/engram_add.cpp`) |
| 5 | Engram conv term | zero-centred RMSNorm of the gated value (n), depthwise conv over 8,192 channels, kernel 4, dilation 3, SiLU, `res += gated + conv`, all fp32; each tap from the step's row 3j back when it is the same Session's, else from the Session's 9-row history (`EngramHistory`, slot p mod 9), read before the step's last ≤ 9 rows per Session are written into it | new | composite: per tap, `ttiom::ops::write_rows` scatters the untilized n rows and the history rows into a tap buffer by step tables, tilized for the multiply-add; `write_rows` writes the history. Rows 3–5's scratch, allocated with the program: ≈ 136 KiB a row; on top, `run`'s transients (the gate's transpose, the untilized n and a tilized tap) peak at ≈ 64 KiB a row (≈ 128 MiB at chunk 2,048) |
| 6 | GR read: norm | per-stream zero-centred RMSNorm, one statistic per 2,048 of the 8,192, weight 1 + w in fp32; out fp32 under `Precision::hc`, else bf16 | parameters | `OP-BLOCK-NORM-GROUPS`: `block_norm` with a group width and a zero-centred weight |
| 7 | GR read: gate | one `down_inject` [384 ← 8,192] matmul (down in columns 0–255, the inject at 256 + 32s), column slices for down and the inject; SiLU(· / 4), `up` [8,192 ← 256] (bfp8_b, or bf16 under `--dense-bf16`), sigmoid, ⊙ xn: `ttnn::matmul` and eltwise, matmul outs fp32; under `hc` SiLU's output fp32 and HiFi4, else bf16 and HiFi2 (`src/model/dense/gr.cpp`; the scratch shared by both reads of a program) | new | composite |
| 8 | GR read: mix | Σ_s 0.25 · g_s ⊙ xn_s → `[R, 2,048]`: `ttiom::ops::hc_pre` with a constant pre-mix of 0.25 into `x32` (fp32), typecast into `x` (bf16) | reuse | — |
| 9 | GDN in-projections | `in_proj_qkv` [8,192 ← 2,048], `in_proj_z` [4,096 ← 2,048], `in_proj_a`, `in_proj_b` [32 ← 2,048]: `ttnn::matmul`, fp32 accumulation, HiFi4 for either Device Pack dtype of z, a, b (bfp8_b, bf16 under `--dense-bf16`); z bf16, a and b fp32, all from the bf16 `attn_x`; at R 32 a and b in one matmul on a load-time `[2,048, 288]` bf16 constant (`in_proj_a` in tile column 0, `in_proj_b` in tile column 8, the DRAM bank count, zeros between; a and b page views of its output; ttnn's own config, bit-exact: 26.8 µs against the two calls' 34.5), the chunk shape two calls; qkv by the conv variant (`GdnVariant`, a `make_gdn` parameter): A bf16 from `attn_x`, B fp32 from `attn_x32` (`src/model/dense/gdn.cpp`) | reuse | — |
| 10 | GDN conv | causal depthwise conv, kernel 4, over the 8,192 q ‖ k ‖ v channels, SiLU; 3-position history per Session | prefill: parameters; 32-row shape: new | prefill (`GdnChunk`, both variants built; **A the default**, chosen by `QWEN-STACK/GDN/BREADTH`'s rule: every GDN point and state of the breadth (`qwen4_gdn_full`: s1 at layers 0, 1, 2, 38 in F1–F3 and at R 1,024, l1 at the 30 GDN layers at R 2,048) within bound; A's worst rel L2 (c): `gdn.q` 2.71e-3 (3.18e-3), `gdn.k` 2.80e-3 (3.17e-3), `gdn.v` 2.83e-3 (3.29e-3), all at L38, `gdn.core` 3.88e-3 (3.28e-3) at L2; B, kept selectable and in the breadth, 4.5e-4–4.7e-4 on q, k, v and 4.49e-3 (3.06e-3) on `gdn.core`): the set's 3 history rows from `GdnState::conv(L)` and the chunk's qkv rows in one fp32 ROW_MAJOR `[R + 3, 8,192]` (`write_rows` with `gdn.history_in`, then qkv's rows at `row_offset` 3); A: `ttnn::experimental::kda::qkv_causal_conv1d_silu` on one rank (bf16 input, the history cast to bf16, `predecessor_carry` = the history, never read on one rank, `actual_start` 0, channel chunk 512, its q, k, v outputs bf16); B: an fp32 composite (four shifted row slices × the tap rows, summed in tap order, SiLU, q, k, v as column slices); the next history handed back by `write_rows` (rows n … n + 2 with `gdn.history_out`, `row_offset` 3s), the fp32 conv inputs unchanged. The chunk shape's per-call transients come from the reserve (chunks are eager, never traced): A's fp32 typecast and untilize of qkv (freed before the conv), the kda conv's q, k, v; B's row slices, `to_layout`s and column slices; then row 12's; 32-row shape: inside `OP-GDN-STEP` |
| 11 | GDN gates | g = −exp(A_log) · softplus(a + dt_bias), β = sigmoid(b), fp32 | new | composite: −exp(A_log) and dt_bias fp32 `[1, 32]` constants made at program construction; `ttnn::add` (row broadcast), `softplus` (β 1, threshold 20), SFPU `multiply`, `sigmoid` (accurate), each into preallocated fp32 scratch |
| 12 | GDN recurrence, prefill | L2-normalized q, k (16 heads × 128), v (32 heads × 128, value head h reading q/k head h/2, HF's `repeat_interleave`); `ttnn::transformer::chunk_gated_delta_rule`, chunk 32, fp32 state, initial and final state; rows past the valid ones with β = 0, g = 0 | parameters | `GdnChunk`: the flat rank-3 call (raw q, k; L2 norm and scale in the kernel), `num_key_heads` 16, chunk 32, g and β times the valid mask `gdn.mask`, `initial_state` the `page_view` of the set's 512 pages of `GdnState::recurrent(L)` and the final state copied back into it, `output_head_major` (o `[32, R, 128]` straight into the gated norm), the eye, tril, ones and masks tiles made at construction; the program config and `wy_inverse` pinned through `GdnChunkOptions` (never `std::nullopt` or `AUTO`; mono refused): `ChunkGdnFusedProgramConfig{}` and `FORWARD_SUBSTITUTION`, chosen by BREADTH: the fused config's o and final state equal the phased config's (the bit-exact reference) bit for bit on all 78 breadth chunk calls (both variants, R 512, 1,024 and 2,048), and forward substitution met every bound. One layer at R 2,048 (variant A, eager with `Finish`, median of 5): 3.82 ms fused, 4.69 ms phased. Per-call transients besides row 10's: `final_state`, the op's intermediates, o and the gated norm's output; their peak with the conv's, measured over one layer's chunk call at R 2,048 (`graph_peak`, the default stage): 128 MiB (134,217,728 B, 8 buffer allocations), below the 600 MiB reserve (§ 4.3). Compatibility declaration in `src/ttnn_compat/chunk_gated_delta_rule.hpp` |
| 13 | GDN recurrence, 32-row shape | per part (the rows of one Session: a decode row or a Score Window of ≤ 16 rows) its Session's conv history and Recurrent State, conv, L2 norm, the delta rule row by row, the outputs | new | `OP-GDN-STEP`, on TTNN's `fused_recurrent_gated_delta_rule` kernels (one core per value head, fp32) with a part table (set, first row, rows, commit) read on the device; the TTNN op as is runs one sequence per call, while a 32-row step holds parts of up to 32 Sessions (§ 8.1). The stage passes the step's `gdn.parts` table (`gdn_parts` packed by `gdn_step_table`, one per step for the 30 layers), the layer's `GdnState::recurrent(L)` and `conv(L)` in place, `conv_w` `[1, 1, 4, 8,192]` ROW_MAJOR in qkv's dtype, and an fp32 `[32, 4,096]` out. One layer by trace replay (median of 5): 0.84 ms for a 32-row step of one Session, 0.32 ms for a 1-row decode |
| 14 | GDN output | RMSNorm · w ⊙ sigmoid(z) per 128-wide head: `ttnn::experimental::kda::sigmoid_gated_rms_norm` with eps `rms_norm_eps` (1e-6) passed explicitly (the op's default is 1e-5), HiFi4 with fp32 Dest and no `packer_l1_acc` (the op refuses it), z as `[1, R, 4,096]`, bf16 out; at R 32 its input is a head-major `[32, 32, 128]` view of the 32-row out (one tile row: the same pages in the same order, no permute); its output is the stage's one transient (≈ 256 KiB at R 32); `out_proj` [2,048 ← 4,096] bf16, HiFi4, fp32 out into `attn_y` | reuse | — |
| 15 | QSA projections | `q_proj` [8,192 ← 2,048] (per head q 256 ‖ gate 256, 16 heads), `k_proj`, `v_proj` [512 ← 2,048] (2 KV heads × 256): `ttnn::matmul`, fp32 accumulation, HiFi4 for either Device Pack dtype (bfp8_b, bf16 under `--dense-bf16`), from `attn_x32` under `Precision::qsa`, else `attn_x`; q ‖ gate and k fp32 (the norm's input), v bf16. q and the gate are one 8-row slice each of q_proj's ROW_MAJOR page view `[R/32 · 16, 16, 1,024]` into token-major `[R, 4,096]` fp32 (`src/model/dense/qsa.cpp`) | reuse | — |
| 16 | QSA q/k norm | zero-centred RMSNorm per 256-wide head on the token-major q and k (`block_norm`, group 256, the per-head weight replicated to `[1, 4,096]` and `[1, 512]` at construction), out fp32 under `Precision::qsa`, else bf16; then head-major `[1, 16, R, 256]` and `[1, 2, R, 256]` (at R 32 a page view, else `nlp_create_qkv_heads`) and RoPE (row 17) at `qsa.positions`: under `qsa` in fp32, x·cos + (x·T)·sin on the last 64 dims (sliced as `dense::rope` does) with x·T = x_hi·T + x_lo·T (x_hi = bf16(x), two HiFi4 matmuls by the `[64, 64]` pair swap: an fp32 matmul reads x as TF32; at R 32 over 2 heads on the flat `[1, 1, H·R, 64]` page view, so they spread over H·R/32 cores) and cos/sin = hi + lo, gathered from ROPE's bf16 tables and a second pair of bf16 remainder tables (`ttnn::embedding` gathers bf16 only); else `dense::rope` in bf16. One copy of the tables per device, S and θ, shared by both Programs (16 MiB a table at S 131,072; the remainders only when a part is fp32) | parameters | `OP-BLOCK-NORM-GROUPS` (group 256) |
| 17 | QSA RoPE | the first 64 of 256 dims, θ 10⁷, no YaRN: `dense::rope` (`src/dense/rope.hpp`: `rotary_embedding_llama`) with Qwen's 32 frequencies and `[context_length, 64]` cos/sin tables (`src/model/dense/rope.hpp`), on the last 64 dims in adjacent pairs after the converter's per-head permutation; no inverse RoPE | parameters | — |
| 18 | K/V writes | K and V rows into the sets' `QsaState` K and V, `[N, 2, S, 256]` TILE in `qwen4.kv_format`'s dtype (BFP8_b or bf16): the head-major rows in bf16 (K typecast from fp32 first), untilized, viewed as `[1, 1, 2R, 256]`, and `ttiom::ops::write_tile_rows` into the page view `[1, 1, 2NS, 256]` at `qsa.kv_rows` ((2u + g) · S + p, `skip_row` for padded rows), before scoring and attention; not `paged_update_cache` (one position per user a call) or `paged_fill_cache` (whole 32-row tiles from a block start) | parameters | — |
| 19 | Indexer q and raw key | `index_qk_proj` [640 ← 2,048] (4 q heads × 128 + one key × 128), HiFi4, fp32 out from `attn_x32` under `Precision::indexer`, else bf16 from `attn_x`; q (columns 0–511, fp32): zero-centred RMSNorm per head (`block_norm`, group 128), head-major `[1, 4, R, 128]`, RoPE at the row's position (row 16's fp32 or bf16 form); the raw key (columns 512–639) fp32, untilized `[R, 128]` | parameters | `OP-BLOCK-NORM-GROUPS` (group 128), `dense::rope` |
| 20 | Indexer key pooling | per completed 4-position block: mean of the 4 raw keys, zero-centred RMSNorm, RoPE at the block's first position; the unfinished block's raw keys (≤ 3) in the Session's tail | new | composite: a scatter into the stage's fp32 ROW_MAJOR `[4R, 128]` pool (slab j, row c for the row c closing the block), first from the set's tail slots (`write_rows` with `qsa.pool_from_tails` [3N]), then the step's raw keys (`qsa.pool_from_keys` [R]), both `qsa_tables`' `pool_sources` inverted; the 4 slabs (page views) tilized and added in fp32 (SFPU), × 0.25 (rounded to bf16 unless `Precision::indexer`), `block_norm` (`k_layernorm`, group 128), RoPE at `qsa.pool_positions` (4b), bf16, `write_tile_rows` into `QsaState`'s pooled keys at `qsa.pooled_rows` (u · S/4 + b); then the tail update (`write_rows` of the raw keys at `qsa.tail_rows`, 3u + p mod 4), after the pooling read the slots |
| 21 | Indexer scores | Σ_{h<4} relu(q_h · k_b) / √128 over the pooled keys, block b visible iff b < (p + 1) / 4: `indexer_score_dsa` with H 4 (bf16 q, the pooled keys in the KV dtype), constant weights 1/√128 `[B, 4]` bf16, HiFi2 with a bf16 Dest; its own causal mask made inert (ratio 1, `chunk_start_idx` T − 32 over the 32 pad rows), each row masked by `qsa.row_kv_len` (u · S/4 + ⌊(p + 1)/4⌋), only the columns [floor32(`qsa.kv_start`), ceil32(`qsa.kv_len`)) scored; in blocks of B rows (the largest multiple of 32 dividing R whose `[B, T]` bf16 transient fits 64 MiB: B = R at N 1, S 131,072); other sets' columns (any bits) fall outside every top-k window | parameters | — |
| 22 | Block choice | top min(512, blocks) by score: `topk_large_indices` with a per-row window (u · S/4, ⌊(p + 1)/4⌋) as `row_range_tensor`. Measured (QSA/STATE's tie-order case, 2026-12-09): picks score-descending, inside the window, the same on two calls and, minus the start, for every start; sentinels past the window. Ties are not ordered by lower block id (a fixed interleave, e.g. 6, 4, 2, 0, 5, 3, 1), and a tie group straddling pick 512 does not keep its lowest ids; HF's order among exact ties is not reproduced (user 2026-12-09: accepted) | reuse | — |
| 23 | Index list | block ids → token ids 4b … 4b + 3 in the picks' order, then the row's unfinished block (0–3 positions) right after the 4n block rows, then sentinels: a list of L = 4K + 4 (2,052 at K = 512), every row ending in a sentinel. HF puts the unfinished block at the fixed index 4K, after −1 gaps; the compacted list holds the same set. The stage's picks are absolute block ids u · S/4 + b, so the entries are u · S + p (`qsa.list_tails` (u · S/4 + ⌊(p + 1)/4⌋, (p + 1) mod 4)); the picks are the point `indexer.own_picks` before the list (a test overrides them with golden's) | new | `ttiom::ops::qsa_index_list` (`OP-QSA-INDEX-LIST`, `include/ttiom/ops/qsa_index_list.hpp`; n, tb and tc read on the device) |
| 24 | QSA attention | GQA, 16 q heads over 2 KV heads, d 256, separate K and V gathered by the list from the KV (in `qwen4.kv_format`'s dtype: BFP8_b or bf16), scale 1/16, no sink | new | `ttiom::ops::qsa_attention` (`OP-QSA-ATTENTION`, `include/ttiom/ops/qsa_attention.hpp`): q `[1, 16, R, 256]` TILE bf16 or fp32 (DRAM or L1); k, v `[U, 2, S, 256]` TILE BFP8_b or bf16, DRAM; list `[1, 1, R, L]` UINT32 ROW_MAJOR; out `[1, 1, R, 4,096]` TILE in q's dtype. Its own kernels after `sparse_sdpa`'s flash loop: each row's list cut into pieces of `kQsaPieceEntries` = 128 entries (the max of the piece's scores first, then exp and p · V), and the fp32 partials (scaled max, sum, out) combined by a tree of fan-in `kQsaCombineFanIn` = 3 in ascending order whose shape is a function of n alone; units (row, KV head, node of level u: the F^u pieces under it, u = 0 at decode sizes, the root's level once the (row, KV head) pairs fill the grid, so prefill needs no cross-core combine) dealt statically over the 110 cores, a combine node on the core of its first unit, a record published in a static per-core order and pulled by its parent's core (`src/ops/qsa_attention/partition.hpp`), so a row's bits depend on its inputs alone (§ 11.4). The gather reads each K/V item's source tile window in one DRAM read (bound by the read count, not bytes) and moves face rows by local NoC copies. At u > 0 a call first stages the window of K/V rows its lists name (found on the device from the lists, so a trace replays it) in every core's L1 as native pages, and reads a staged item from there L1 to L1, any other (a window over the stage's capacity, an entry the sampled scan missed) from DRAM: scheduling only, both sources put the same bytes in the same chunk positions (`QsaStage`, `partition.hpp`). Rejected: `sparse_sdpa` through a layout adapter (rows [V ‖ K], q′ = [0 ‖ q], 8 → 32 padded heads), which reads bf16 KV only (twice the KV bytes), pads heads 4× and doubles the dot's K width; `sparse_sdpa_msa` (blocks a multiple of 32, Qwen's are 4) |
| 25 | Output gate and projection | out ⊙ sigmoid(gate) per element (accurate sigmoid on the fp32 gate, SFPU multiply), fp32 under `Precision::qsa`, else bf16; `o_proj` [2,048 ← 4,096], HiFi4, fp32 out into `attn_y` | reuse | — |
| 26 | GR write | post = 2 · sigmoid(inject / 4) at pitch 32 (from step 7's matmul, in the read), `out_s = res_s + post_s · y`: `ttiom::ops::hc_post` with comb the constant identity, fp32 at both precisions (attn: `streams` → `mid`; ffn: `mid` → `streams`) | reuse | — |
| 27 | Router | `gate` [256 ← 2,048] on the bf16 `ffn_x`: `ttnn::matmul`, bf16 logits at HiFi2, fp32 at HiFi4 under `Precision::router`, where at R 32 the Shared Expert's `shared_expert_gate` rides in the same matmul (a load-time `[2,048, 288]` bf16 constant; the logits pages 0–7 of its output, g page 8, `Buffers::shared_gate`; bit-exact); fp32 softmax (maximum subtracted) in place; staging `x ‖ 256` (`untilize`, `slice_write`); readback L1; host `pick_rows`: `route_rows` with bias 0, scale 1, k 8 (top-8 by probability, ties to the lower id, p / (Σ p + 1e-20)) | parameters | Qwen's `RouterStage` (composite, `src/model/dense/router.cpp`) |
| 28 | Shared Expert | `gate_proj` and `up_proj` [512 ← 2,048], separate in the pack (two matmuls), SiLU(gate) · up in bf16, `down_proj` [2,048 ← 512] bf16; `shared_expert_gate` [1 ← 2,048] fp32 out at HiFi4 (at R 32 under `Precision::router` the router's, row 27), sigmoid, × out into the fp32 `shared_y`, a scalar per row; the three matmuls HiFi2 on bfp8_b, HiFi4 on bf16 (`--dense-bf16`) | parameters | Qwen's Shared Expert stage (composite, `src/model/dense/shared_expert.cpp`) |
| 29 | Hot Experts (MXFP4) | `HotExpertFfn` on `ttiom::ops::mxfp4_matmul` (any K % 64, N % 32) at the recipe's `RecipeShape::moe` (dim 2,048, inter 512, k 8, no clamp, no FP8 rounding) on `moe_x()` = the bf16 `ffn_x`, in segment B_L after the Shared Expert; a Device Variant (slot) is 1,671,168 B; with a budget that holds all 10,240, `Policy::initial` places every one Hot (S_l 256). One Session's decode step takes the compact variant (§ 5.4): B_L over the 8 picked slots, L2 ≈ 1.3 MB a step (the scan's 1 MiB mask and weights a layer, ≈ 42 MB a step, at 32 Sessions) | parameters | — |
| 30 | Hot Experts (BFP8_b, the 8-bit run) | gate, up, down over BFP8_b slot pages chosen by the device pick tables | new | `OP-BFP8-SLOT-MATMUL` (`include/ttiom/ops/bfp8_slot_matmul.hpp`), `mxfp4_matmul`'s slot and pick-table dataflow with a BFP8_b unpack (no MXFP4 decode) |
| 31 | Cold Experts | the MXFP4 Host Form's kernel with `MoeShape`'s dims on `coded-pack.gguf`'s records (the Host Variant is the Device Variant's bytes); the BFP8_b Host Form's CPU kernel (`src/host/bfp8_form.cpp`) | parameters | — |
| 32 | Combine | `MoeHook::combine` (Cold ascending id, Hot slot order) into `routed`, then `ffn_y` = bf16(`routed` + `shared_y`): one SFPU fp32 add (`fast_and_approximate_mode` false) rounded once, widened into the fp32 `ffn_y` | reuse | Qwen's `ffn_combine` stage (`src/model/dense/ffn_combine.cpp`) |
| 33 | Final mix | a GR read without inject (steps 6–8) on the top weights `hyper_connection_mixer.*` (`input_mix_weight_down`, 256 columns), over the R rows of `streams` into `attn_x32` and `attn_x` (idle in H), on the attention read's scratch; no final norm; its `x32` is the top point `final.x` | parameters | — |
| 34 | Head | `lm_head` [248,320 ← 2,048], DRAM-sharded in chunk tensors (5 at bfp8_b, 7 at bf16), HiFi4, fp32 logits into page views of one padded persistent TILE tensor per program (31.8 MB); at R 32 the matmul reads `attn_x`, at a chunk `write_tile_rows` first moves the chunk's last valid row (GR's `head_row`) into row 0 of a 32-row path. H then reads only the head row out of the TILE logits (`ops::read_tile_rows` by `head_row`, a chunk: row 0) into a one-row buffer and argmaxes it (127 µs against the 532 µs of untilize, copy, `write_rows` and argmax, `docs/PERF.md` § TILE row read). At R 32 `logits()` and `sample()` fill `logits_rm` [32, 248,320] fp32 ROW_MAJOR outside H, eagerly, only when the step reads logit rows or the rows argmax, by `read_tile_rows` of the step's valid rows (one of 32 constant prefix tables: one program, nothing written per step), at most once per step; at a chunk there is no `logits_rm` and the host part reads the head row from the one-row buffer. The host part (`logits`, `sample`, `warm`) is `dense::HeadReadback` | parameters (vocab, chunks) | `OP-TILE-ROW-READ` |
| 35 | Sampling | the host sampler, with presence and frequency penalties (`src/dense/sampling.hpp`) | parameters | — |

The custom ops, each an Issue of its own: `OP-GDN-STEP` (on `fused_recurrent_gated_delta_rule`'s kernels), `OP-QSA-ATTENTION` (on `sparse_sdpa`'s), `OP-QSA-INDEX-LIST` (`include/ttiom/ops/qsa_index_list.hpp`), `OP-BLOCK-NORM-GROUPS` (extends `ttiom::ops::block_norm`), `OP-BFP8-SLOT-MATMUL` (on `mxfp4_matmul`'s).

- **Per-Session state** (`src/model/model.hpp`, `src/model/kv_layout.hpp`): QSA K/V and pooled index keys per position; per Session the Recurrent State (30 × 32 × 128 × 128 fp32), the GDN conv history (30 × 3 × 8,192), the index-key tails (10 × 3 × 128), the Engram conv history (9 × 8,192 fp32 ROW_MAJOR, position p at slot p mod 9, its Restore Point part as stored) and, on the host, the 2-id hash history.
- **Step tables** (P): GR's `positions` [R] and `head_row` [R] (0 at the chunk's last valid row), the program's own; the rest added by their stages at construction and filled through `Stage::tables`: step 5's seven Engram tables, added by the Engram stage (per tap j = 1..3 the step-row table `engram.tap<j>` [R] and the history-row table `engram.tap<j>.history` [sets · 9], and the history write `engram.history` [R]); the head's row tables [32] (rows 0 … n − 1 to themselves: n = 1 a chunk's head row, n = 1 … 32 the fill of `logits_rm` at R 32) are constants of its own. The GDN stage's 32-row part table `gdn.parts` [1, 1, 1, 128] u32 (row 13: set, first row, rows, commit per part; `gdn_step_table`), added by the first GDN stage of the R 32 program; in the chunk programs its valid mask `gdn.mask` [1, 1, R/32, 1,024] u32 (`chunk_mask`: fp32 1.0 on the valid rows in the page order of an fp32 TILE `[R, 32]`, seen as one), and its history rows tables `gdn.history_in` [3N] (`history_read_rows`: the set's rows) and `gdn.history_out` [R + 3] (`history_handover_rows`: rows n … n + 2), per chunk (rows 10, 12; n = 0, the warm-up's empty chunk, hands nothing over). The QSA stage's twelve `qsa.*` tables, added by the first QSA stage of each program and written from `qsa_tables` (one set per step for the 10 layers): `qsa.positions`, `qsa.pool_positions` [1, R], `qsa.kv_rows` [2R], `qsa.pool_from_keys` [R], `qsa.pool_from_tails` [3N], `qsa.pooled_rows`, `qsa.tail_rows`, `qsa.row_kv_len` [R], `qsa.kv_len`, `qsa.kv_start` [1, 1], `qsa.windows` [R, 2], `qsa.list_tails` [1, 1, R, 2] (rows 16–23).
- **Engram position:** before layer index 1's attention read, as HF's `layer_idx + 1 in ple_layer_ids` with `ple_layer_ids` [2] 1-based.

### 11.2 Device memory budget

*Measured* by `QWEN-RUNS/LONG-CONTEXT` (2026-12-14 on `ttb1`: one Session, chunk 2,048, MXFP4, BFP8_b KV in F1–F4 / P1–P4 and bf16 KV in M1–M4; the `diag` lines of `LayerStack::memory()`, which sum to § 4.2's allocatable DRAM). Baseline at `context_length` 131,072 (BFP8_b KV):

| Item | Bytes | Notes |
|---|---|---|
| **Allocatable DRAM after open** | **34,178,731,008** | § 4.2 |
| Dense weights (`weights`) | 3,837,493,248 | 2-D weights BFP8_b, the rest bf16 or fp32 as § 11.3, tile, page and DRAM-sharded table padding included (`down_inject` 384 → 512, `index_qk_proj` 640 → 1,024); the embedding stays on the CPU |
| KV (`kv`) | 1,545,009,152 | the Session's 1,536,801,792 (11,220 B × C of QSA K, V and pooled keys + the 66,173,952 B point state, § 11.1) and 8,207,360 shared |
| Activations and scratch, both shapes (`activations`) | 1,621,528,064 | RoPE hi/lo cos/sin tables (512 B × C), step tables, persistent fp32 logits, and chunk L1 readback scores copy included |
| Engram hook (`hook engram`) | 8,519,680 | |
| MoE hook (`hook moe`) | 17,512,747,008 | the Expert Cache, `cache_slots` 10,240 × 1,671,168 B = 17,112,760,320 (every Routed Expert Hot), and the hook's other buffers (including `yall` combine buffer), 399,986,688 |
| Trace region (`trace_region`) | 167,772,160 | 160 MiB (§ 6.3) |
| Free (`free_dram`) | 9,485,661,696 | the reserve's 629,145,600 (`cache.reserve_mib` 600; a chunk's transients peak at 128 MiB, `qwen4_trace_long`) and 8,856,516,096 spare: the Expert Cache is capped at the 10,240 experts |

One Routed Expert's Device Variant: MXFP4 1,671,168 B (1,536 pages of 1,088 B), 17.11 GB for all 10,240; BFP8_b 3,342,336 B, 34.23 GB for all. Every row below is *measured* (`QWEN-RUNS/LONG-CONTEXT`: BFP8_b from F1–F4 / P1–P4, bf16 from M1–M4; MXFP4 `cache_slots` from `ready`, KV = `dense memory: kv`, Expert Cache bytes = `cache_slots` × 1,671,168 B, spare = `free_dram` − 629,145,600 B reserve; BFP8_b expert counts are `⌊Expert Cache room / 3,342,336⌋`):

| `context_length` C | KV form | KV (measured) | Expert Cache (measured) | MXFP4 experts held (measured) | BFP8_b experts held |
|---|---|---|---|---|---|
| 131,072 (128k) | BFP8_b | 1.55 GB (1,545,009,152 B) | 17.11 GB (+8.86 GB spare) | all 10,240 (100%) | 7,770 (76%) |
| | bf16 | 2.84 GB (2,842,698,752 B) | 17.11 GB (+7.56 GB spare) | all 10,240 (100%) | 7,381 (72%) |
| 262,144 (256k) | BFP8_b | 3.02 GB (3,015,636,992 B) | 17.11 GB (+7.32 GB spare) | all 10,240 (100%) | 7,310 (71%) |
| | bf16 | 5.61 GB (5,610,939,392 B) | 17.11 GB (+4.72 GB spare) | all 10,240 (100%) | 6,533 (64%) |
| 524,288 (512k) | BFP8_b | 5.96 GB (5,956,892,672 B) | 17.11 GB (+4.24 GB spare) | all 10,240 (100%) | 6,389 (62%) |
| | bf16 | 11.15 GB (11,147,420,672 B) | 16.24 GB (0 spare) | 9,718 (95%, 522 Cold) | 4,859 (47%) |
| 1,048,576 (1M) | BFP8_b | 11.84 GB (11,839,404,032 B) | 15.28 GB (0 spare) | 9,144 (89%, 1,096 Cold) | 4,572 (45%) |
| | bf16 | 22.22 GB (22,220,383,232 B) | 4.96 GB (0 spare) | 2,965 (29%, 7,275 Cold) | 1,482 (14%) |

- At MXFP4 with BFP8_b KV every Routed Expert is Hot up to 512k (and up to 256k with bf16 KV); the Placement Policy places all 10,240 on the device and the Cold Expert pool idles.
- **1M margin (measured at F4 / P4, MXFP4, BFP8_b KV, 1 Session):** `9,144 × 1,671,168 − 10,240 × 1,671,168 = −1,831,600,128 B` (**−1.83 GB / −1,746.7 MiB**; **1,096 Routed Experts / 10.7 % Cold**). All 1,096 Cold experts stay in the Host Cache (0 Offline picks in F4; 96.11 % Hot picks, 3.89 % Host picks across the 1M fill run).
- In the 8-bit run, at 1M, and at 512k with bf16 KV, experts are Cold or Offline, through the three expert tiers (§ 10.1).
- Each further Session costs 66.2 MB + 11,220 B × C (BFP8_b KV) or 21,120 B × C (bf16 KV); `sessions` 4 at 256k take 12.0 GB.

### 11.3 Precision

Each tensor class's precision is a parameter, so CEILING's fp32 parts (`007-QWEN4-35B/CEILING`) switch without a seam change: the Device Pack names each tensor's dtype (`src/model/dense/recipe.hpp`), and the computed precision is a construction parameter of Qwen's stages, from `qwen4.fp32` (`src/model/fp32.hpp`), fixed before the traces are captured.

| Tensor class | Start | Parameter |
|---|---|---|
| Routed Experts | MXFP4 Coded Form, quantized from bf16 by M2 (GPTQ on the MXFP4 grid, M1 scales, damping 1.0; `ttiom.convert.quant.m2`) | `host.form` `mxfp4` or `bfp8_b` (device and host) |
| 2-D dense weights (QSA q/k/v/o, indexer qk, GDN projections, Shared Expert, GR down/up/inject, Engram key/value, head) | BFP8_b | the Device Pack's dtype per class (QUANT-FORMATS) |
| Embedding | bf16, in host RAM | — |
| Router gate, `shared_expert_gate`, norms (1 + w computed in fp32), `A_log`, `dt_bias`, conv weights | bf16 | the Device Pack's dtype |
| Engram table rows | the 8-bit row format of QUANT-FORMATS, dequantized to bf16 on the host | the Engram File's row format |
| Residual streams | fp32 | — |
| GR read/write math, QSA attention, router logits | bf16 activations, fp32 accumulation | `qwen4.fp32` ∋ `hc`, `qsa`, `router`: fp32 activations and HiFi4 (under `qsa`: the path from the q/k norms to `o_proj`'s input, q into `qsa_attention` FLOAT32) |
| Indexer projection output, norms, pooling, RoPE | bf16 activations, fp32 accumulation | `qwen4.fp32` ∋ `indexer`: fp32 |
| Indexer scores and top-k | bf16 (`indexer_score_dsa`'s and `topk_large_indices`' only form; q rounded to bf16) | — |
| GDN gates, recurrence, Recurrent State | fp32, HiFi4 | — |
| GDN conv history, Engram conv history, index-key tails | fp32 | — |
| QSA K/V, pooled index keys | BFP8_b | `qwen4.kv_format` `bfp8_b` or `bf16` |

### 11.4 Reproducible Mode and row independence

A Reproducible run repeats exactly across engines (`002-ENGINE/plan.md` decision 11: static placement, greedy sampling, the fixed combine order of § 3.3, Cold sums in ascending id):

- **Placement:** with `moe.reproducible_tier` `frozen` (as built) two runs of one configuration repeat, ids and score logits bitwise, across requests and engines (`qwen4_engine_repro`); with `host` every pick runs on the Cold Expert pool, so runs with different Expert Cache sizes give identical output too: `qwen4_engine_repro_tier` (Qwen engines at `cache.budget_mib` `"auto"` and `4,096`: ids and score logits bitwise, 0 Hot picks) and `moe_step_host`'s "MOE: all_cold" (every pick Cold with Hot experts placed). No bit-exactness between the device's and the CPU's expert kernels is assumed.

- **GDN:** `OP-GDN-STEP` runs each part's rows in order with fixed reductions; the prefill's `chunk_gated_delta_rule` runs a program config whose reductions have a fixed order: `ChunkGdnFusedProgramConfig{}` with `wy_inverse` `FORWARD_SUBSTITUTION`, both pinned (`GdnChunkOptions`; never `AUTO`), the `phased` config being the bit-exact reference: the fused config's o and final state equal the phased config's bit for bit on every breadth chunk run of `qwen4_gdn_full` (`QWEN-STACK/GDN/BREADTH`).
- **Calls:** with the Prompt Cache off (Reproducible Mode's default) a request's chunk boundaries depend only on the request and the configuration; with `prompt_cache.reproducible`, the cache state keeps the same guarantee (`§ 8.1.3`).
- **Ties:** top-512 blocks in `topk_large_indices`' fixed order, the same on every call and for every window start (§ 11.1 row 22; HF's lower-id order among exact ties is not reproduced); top-8 experts to the lower id.
- **Row independence** (§ 8.1.5 row 4): every row of a 32-row step depends only on its own Session's state and rows. `OP-GDN-STEP`'s parts read and write only their Session's state; QSA's lists hold only the row's Session's positions; matmuls and norms are row-wise. Padded rows leave every state unchanged. QSA's are tested by `qwen4_qsa`'s "qsa: padded rows" (31 padded rows of non-zero inputs change no byte of any set's K, V, pooled keys or tails but the valid row's own targets) and "qsa: set independence" (rows of set 0 alone and of set 2 beside set 1's decode rows: attn.y, picks and state bitwise equal). The 40-layer test of it is `qwen4_sessions` (`QWEN-STACK/RUNTIME/SESSIONS`; dense stages and the production EngramStage real, Routed Experts zeroed, 4 Sessions): each Session run alone in another slot gives the same logits, rows and point bitwise as in a plan of mixed steps, resets and a chunk, and a Session holding state is unchanged by a 32-row step and a chunk of other Sessions.
