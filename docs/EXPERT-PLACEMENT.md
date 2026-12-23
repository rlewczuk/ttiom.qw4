# Expert placement

Where ttiom keeps Qwen4-35B-A3B's Routed Experts, how they move between the card, host RAM and the SSD, and how the defaults for a machine are chosen. It is written for a reader who knows Mixture-of-Experts models but not this engine. Terms are those of `GLOSSARY.md`; the detail is in `docs/architecture.md` § 10, the keys in `docs/engine.md`, the numbers in `docs/PERF.md`.

Qwen4-35B-A3B has 40 MoE layers of 256 Routed Experts each, and the router picks 8 per token and layer: 10,240 experts and 320 picks per token (dims 2,048 and 512). At `host.form=mxfp4`, each Device Variant is 1,671,168 B (17.11 GB total), so all 10,240 fit on the 32 GB card up to 512k context with BFP8_b KV (`docs/architecture.md` § 11.2) and the Cold Expert pool idles. When experts exceed device memory—under `host.form=bfp8_b` (3,342,336 B per expert, 34.23 GB total), at 1M context, with many concurrent Sessions, or under a reduced `cache.budget_mib`—the rest are Cold Experts computed on the CPU from Host Variants in host RAM, and any that don't fit in RAM are Offline Experts read from the SSD when a step needs them.

## 1. Three tiers

```
            Promotion (upload over PCIe)
  ┌──────────────────┐  ───────────────▶  ┌──────────────────┐
  │   Host Cache     │                    │   Expert Cache   │
  │ (host RAM, CPU)  │  ◀───────────────  │ (card, Hot, Coded│
  │ Host Variants in │      Eviction      │  Form)           │
  │ the Host Form    │                    └──────────────────┘
  └──────────────────┘                             ▲
     ▲     │  admission (Transient → resident)     │ Promotion read
     │     │  Host eviction (resident → free)      │
     │     ▼                                       │
  Demand Read, prefetch, Fill                      │
  ┌─────────────────────────────────────────────────┴─┐
  │ SSD: Coded Pack (coded-pack.gguf or               │
  │ coded-pack-bfp8.gguf); Model Directory + Replicas │
  └───────────────────────────────────────────────────┘
```

- **Expert Cache** (device): Hot Experts in Coded Form, computed on the card by `mxfp4_matmul` (`mxfp4`) or `bfp8_slot_matmul` (`bfp8_b`). Slots are fixed per layer at startup; residency changes only at a Commit between steps.
- **Host Cache** (host RAM): Host Variants in the run's Host Form, computed on the CPU by the Host Form's kernel. One pinned region of fixed slots, sized by the Memory Ledger (§ 4).
- **Offline Experts** (disk): their Host Variant is in no Host Cache slot. Its record is read from the run's Coded Pack into a free slot, then computed on the CPU like any Cold Expert.
- **The Drafter's experts** (`DrafterExperts`, when a Drafter is loaded: `docs/engine.md` § Command line `--drafter`) are device-resident outside the three tiers: 256 slots, one per expert, in the Drafter's own form (`bfp4_b` when its three expert tensors are `MXFP4`, else `bfp8_b`), written once at startup before the Expert Cache's budget is measured, so under `"auto"` the Expert Cache gets what they leave. They are never in a Placement, a Promotion, an Eviction, the Host Cache, the heat, the skip rule or the routing trace (ADR 3).
- **Promotion:** a Cold Expert becomes Hot. Its Coded Form pages are uploaded into a free slot of its layer: copied from its Host Cache slot (which holds the same bytes), or read from the Coded Pack on the SSD when not in RAM.
- **Eviction:** a Hot Expert becomes Cold, usually as the victim a Promotion replaces. Its RAM copy, if the Host Cache holds one, is a Duplicate and keeps it out of the Offline tier.
- **Demand Read:** a step's read of an Offline Expert it picked. It runs at the reader's highest priority, lands in a Reserve slot as a Transient, and the step's CPU job computes it as soon as it lands.
- **Admission:** at the Swap Tick the Placement Policy either admits a Transient (it becomes a resident Host Variant) or releases it. A released one lingers as a Lingering Transient until its slot is reused, so a second pick of it is still a RAM hit.
- **Commit:** finished Promotions become Hot, and their victims Cold, only at a step's begin, and the Host Cache's landed loads become resident there too, so every tier is fixed for the length of a step.
- **Why a miss never goes to the device.** Within a step the Expert Cache's residency is fixed (a slot cannot be reused before the next Commit), and a Promotion needs a victim, a slot write over PCIe and a Commit. The CPU can compute the expert as soon as its bytes are in RAM, in the same job as the step's other Cold Experts, so the device never waits for a read.
- Results are bit-identical whichever tier supplied a Cold Expert's bytes: each row sums its experts in ascending id, whatever order the reads land in.

**One layer of a decode step,** in order (the Step Thread, MOE's `route` and `cold`):

1. The router's scores come back from the card; the host takes the top 8 per row.
2. **The split:** each distinct pick is Hot (an Expert Cache slot), Host (a Host Cache slot: resident, a Transient, a Lingering Transient taken back, or still loading, whose read it joins) or Offline.
3. The opt-in skip rule may drop low-mass picks (§ 8); by default it does nothing.
4. Each Offline Expert leases a Reserve slot and gets a Demand Read; when the Reserve runs out, the rest go in Waves (§ 7).
5. One CPU job starts at once over the Host picks and the arriving ones, while the card runs the Shared Expert and the Hot Experts.
6. The step waits once, for that job; a Demand Read's latency shows as the job's **stall** beyond its resident work.
7. After the last layer, at the Swap Tick, the Policy decides; the Expert Cache and the Host Cache apply its decisions (§ 5), and finished Promotions commit at the next step's begin.

When the Expert Cache's budget holds all 256 Routed Experts of a layer (`docs/architecture.md` § 11.2), that layer runs as a **Fast-path Layer** (`moe.fast_path=true`, default) on decode, Score Window, and Verify Window steps with `1 <= rows <= 16` (whenever `moe.reproducible_tier` is not `host` and `moe.skip.candidates` is `off`): `ops::router_proj` and `ops::route_topk` perform top-8 selection and slot translation directly on the device using the `[41, 256]` device slot map, with zero L1 staging readbacks and zero host L2 writes. With all 40 layers eligible on 1-row decode, the step runs as a 2-piece unified trace (`U_L0` + `U_rest`) and 1 blocking readback (the token record).

**Fast-path accounting (`1-step-late` tick and request-end drain).** Because Fast-path Layers do not read back routing picks synchronously mid-step, `ops::route_topk` writes each layer's top-8 expert IDs and FP32 weights into a device picks buffer read back once asynchronously after the step finishes:
- **1-step-late Swap Tick:** Fast-path Layer picks from step `t` are observed by the Placement Policy and counted into the `UsageProfile` and per-Session counters at the start of step `t + 1` (1-step tick lag; verified by `test/placement/test_golden.cpp`).
- **Request-end drain:** Before a Request emits `final` (and before `UsageProfile::save()`), the engine drains any pending fast-path picks from the final step so that post-request `UsageProfile` counts and per-Session `stats` (`routed_picks`, `hot_picks`, `host_picks`, `offline_picks`) match `moe.fast_path=false` exactly.
- **Verify Window attribution (`commit_verify`):** For Verify Windows (`--spec k`), `commit_verify` attributes only the **kept** (accepted + bonus) rows' fast-path picks to the Policy, `UsageProfile`, and Session counters, matching host routing.
- **`moe.reproducible_tier=host`:** In Reproducible Mode with `moe.reproducible_tier=host`, Fast-path Layer eligibility is forced off (`fast_layers == 0`) so every Routed Expert computes on the Cold Expert pool in ascending expert ID order regardless of Expert Cache residency.

A request's `final.stats` counts its picks per tier (`hot_picks`, `host_picks`, `offline_picks`, `skipped_picks`), its stall (`stall_ms`) and the SSD bytes by class (`ssd_demand_bytes`, `ssd_promotion_bytes`, `ssd_prefetch_bytes`, `ssd_fill_bytes`); `timings.breakdown` splits them by phase.

More: `docs/architecture.md` § 10.1 (tiers), § 5.3 (Promotion), § 10.6 (miss path); `docs/engine.md` § Request statistics; `GLOSSARY.md` § Experts, § Host Cache and reads.

## 2. Host Forms

- A run has one Host Form, `host.form`: `mxfp4` (default) or `bfp8_b`. Every Device Variant and Host Variant of the run is in it.
- The form is chosen once at startup (step `host_form`, `host::make_host_form`), before the device opens: `bfp8_b` without `coded-pack-bfp8.gguf`, or either form on a CPU without AVX-512 BF16, fails startup there. The form tells the ledger its slot sizes and scratch, the Host Cache where each record is, and MOE the CPU kernel. The same step makes the device form (`moe::make_device_form`): the run's Coded Pack (`coded-pack-bfp8.gguf` under `bfp8_b`, else `coded-pack.gguf`) and its Hot kernel, which the Expert Cache, the reader and the Replicas use.
- **MXFP4** (`mxfp4`, default): the Host Variant is the expert's region of `coded-pack.gguf`, the same pages the card's `mxfp4_matmul` computes from, 1,671,168 B each, one Size Class (17.11 GB total). Its CPU kernel is K-BF16: the E2M1 codes widened to bf16 with the block scale in the exponent and `vdpbf16ps` dot products (AVX-512 BF16 required).
- **BFP8_b** (`bfp8_b`): the Host Variant is the expert's region of `coded-pack-bfp8.gguf`, the same pages the card's `bfp8_slot_matmul` computes from (gate and up at their 4 KiB stride, then down), 3,342,336 B each, one Size Class (34.23 GB total). Its CPU kernel reads the BFP8_b tiles with `vdpbf16ps` dot products (AVX-512 BF16 required).
- **The kernels share one sweep:** both forms run the same CPU job (quantize, gate + up, down per block), which starts an expert's gate and up once its record has landed and adds each expert's down blocks into the row in ascending id.
- **Copies feed Promotions.** Since both `mxfp4` and `bfp8_b` Host Cache slots hold Coded Form pages, a Promotion can upload a RAM copy and read nothing from the SSD (`HostBudget::copies_feed_promotions`).
- **Quality vs residency:** `mxfp4` fits all 10,240 experts on the card up to 512k context; `bfp8_b` reduces quantization error (`docs/BENCHMARKS.md` § Qwen quality: KL +0.0098 vs ceiling against `mxfp4`'s +0.0631) while leaving ≈ 23 % of experts Cold on CPU at 128k context.

More: `docs/architecture.md` § 10.5 (the Host-form seam); `docs/formats.md` § Coded Pack; `docs/engine.md` `host.form`; `docs/PERF.md`.

## 3. Reader and Replicas

- **One reader** (`reader::Reader`) makes every expert read: Promotions, the Fill, prefetches and Demand Reads. It reads with O_DIRECT into the destination slot (a Host Cache slot, or the Expert Cache's staging buffers), never through the page cache.
- **A pread pool per drive** (whole disk). Its thread count is the drive's queue depth: from `ttiom --calibrate-reader`, which sweeps depths 1-16 and keeps the shallowest within 90 % of the peak rate, or `reader.depth`; 2 without a calibration (warning `reader_uncalibrated`). The drive that holds `engram.gguf` runs one thread fewer (at least 1), so Engram's buffered reads keep a lane.
- **Priorities:** demand > cache > Promotion > prefetch (the Fill reads at prefetch priority; cache reads are the Prompt Cache's SSD Tier files, `docs/engine.md` § Prompt Cache, in parts on their dir's drive). Demand Reads go whole; Promotion, prefetch and Fill reads go in parts of at most 4 MiB (`reader.part_kib`), and a part starts only while no Demand Read is queued for that drive, so a Demand Read waits at most for the parts already in service.
- **Promotion reads** go through the same pools: CACHE's one Promotion thread reads each part (whole staging units) into one of 4 staging buffers and reads part i + 1 while it writes part i to the card, through the card's second command queue, only while the step makes no device call (the write gate).
- **Joins and cancels:** a Demand Read for an expert whose Fill or prefetch is in flight raises that read's priority instead of reading again. A cancel drops a read's unstarted parts; the Policy cancels prefetches it no longer wants.
- **Calibration** writes `.ttiom-reader-calibration.json` beside each pack copy, keyed by the drive's model and serial: its depth, its rate and the single-record latency per size. Run it once per machine on a quiet system (about 80 s per drive) and again after moving a pack to another drive. At run time the reader keeps a measured rate per drive, an exponentially weighted mean seeded with the calibrated one, so a drive that throttles gets fewer reads.
- **The Prompt Cache's SSD dirs** (`prompt_cache.ssd.dirs`) belong on a drive that serves no expert reads (`packs` [] in the `reader` diag), not the Model Directory's drive nor the card's uplink drive when another is free (`docs/engine.md`, the key).
- **Replicas** (`reader.replica_dirs`): directories on other drives holding copies of the run's Coded Pack (`coded-pack.gguf` or `coded-pack-bfp8.gguf`), each checked against the manifest's size and header checksum at startup. Each read, or part, goes to the drive with the lowest expected completion time (its queued bytes at that priority or above, plus the read's, ÷ the drive's measured rate); `reader.replica_choice=round_robin` is there for comparison.
- **Replicas may hold subsets:** a drive with room for only one pack holds that one. With Replicas on additional NVMe drives, an SSD-bound workload spreads reads across all drives.
- **Split Demand Reads** (one record cut over several drives) were measured and not adopted: the median demand latency rose 1.83× instead of falling by 15 %.
- **The drive shared with the card:** a drive behind the same PCIe uplink as the card is flagged in `Drive::card_links`. The flag is reported only; avoiding such drives during uploads was measured and not adopted (upload rate 0.91× against the ≥ 1.05× needed).

More: `docs/architecture.md` § 10.4; `docs/engine.md` § Reader calibration and the `reader.*` keys; `docs/PERF.md` § Reader calibration.

## 4. Cap and ledger

- **One cap** bounds all host RAM the engine uses, Engram's page cache included: `memory.cap_mib`, by default "auto" = min(RLIMIT_MEMLOCK, MemAvailable − 8 GiB) at startup. A set value is used as given, also above RLIMIT_MEMLOCK.
- **The cap and the lock:** "auto" is bounded by RLIMIT_MEMLOCK as well as by RAM, so it can fall short of what a machine's RAM would hold. Locking the Host Cache at a cap needs RLIMIT_MEMLOCK ≥ the cap; where the limit is lower, run with an explicit `memory.cap_mib` and `memory.lock_host_variants=false` (without swap the unlocked region stays in RAM, so the run is equivalent to a locked one).
- **The Memory Ledger** splits the cap once, before the device opens, and prints it as the `memory_ledger` event: fixed dense and scratch buffers, the prefill window and Prefill Sweep buffers (per row), Promotion staging, per-Session state, tt-metal's hugetlb page and libraries, the kernel's page tables and slab, a malloc margin, the Host Cache's metadata, the Host Form's scratch, and Engram's 1 GB page-cache allowance. The Host Cache gets what remains.
- **Startup order:** the Model Directory, the Host Form, the reader (its pools and the Replica check), the Usage Profile, the ledger (the `memory_ledger` event; a cap too small fails here, before the device opens), then the device, the dense weights and the KV cache; then the Host Cache region is mapped, locked and its Reserve faulted in, and the Fill starts in the background; the Expert Cache is the last allocation and takes the card's remaining memory. After `ready` the initial Hot Experts load in the background too (`cache_loaded`).
- **Size Classes:** one for the run's Host Form (`mxfp4` or `bfp8_b`). `placement::host_classes` gives the class the experts of the longest prefix of the Usage Profile's rank that fits, plus its Reserve floor.
- **The Reserve:** free slots per class for Demand Reads and Stream Slots. Its floor is reader lanes + CPU workers; `tiered` keeps a target between the floor and 2 % of the class (`placement.tiered.reserve_max`), set from a moving average of the class's misses.
- **Start failures:** a cap below the other entries, or one whose Host Cache cannot hold the Reserve floors, is `startup_failed` at step `memory`, naming the bytes, `memory.cap_mib` and RLIMIT_MEMLOCK; a failed lock of the region is `startup_failed` `layer_stack: host_cache: …`. Any cap above the floors starts: what does not fit is Offline.
- **The cap is honoured:** the matrix ran every cell in a cgroup with `MemoryMax` equal to the cap; peak RSS stayed at or below 0.982 × the cap, the printed anonymous entries matched RSS within 1 %, and nothing was OOM-killed.
- **Duplicates:** a Host Cache copy of a Hot Expert is reclaimed first, except each layer's Tail Duplicate, the copy of its next Eviction victim (`placement.tiered.tail_keep`, 1 per layer, so 40 in all). The tail keeps that Eviction from making the expert Offline.
- **The startup Fill:** after the region is mapped, a background thread reads the Policy's rank into the Host Cache, in bands of 256 in file order. Requests are served meanwhile; an expert not loaded yet is Offline, and a pick of one still loading joins its read. `host_cache_loaded` marks the end. Reproducible Mode waits for it before `ready`.

More: `docs/architecture.md` § 10.3 (Host Cache, Size Classes, Fill), § 10.8 (the ledger table); `docs/engine.md` `memory.cap_mib`, `memory.lock_host_variants`, § Startup; `docs/SETUP.md` § Locked-memory limit.

## 5. Placement Policy and `tiered`

- **One pure Policy decides both caches** (`placement::Policy`, `placement.policy`). MOE feeds it every layer's picks (`observe`) and, at each Swap Tick, the finished Promotions and Host loads, the tick's Transients and the reader's queue (`Tick`). Its `Decisions` hold Promotions, Evictions, Host Cache admissions, Host evictions, releases, Tail Duplicate changes, prefetches and cancels. The Host Cache and the Expert Cache only carry them out, so the whole placement replays from a routing trace and is golden-tested (ADR "The Placement Policy decides the RAM tier too").
- **What the Policy sees:** per layer and step, each row's picks, gate weights and tiers, with its Session, position and phase; per tick, the phase and token count, the Results with their measured read and upload times, the Host Cache's Transients in reuse order, and the reader's unstarted bytes per priority with each drive's measured rate. It sees no clock and no Host Cache internals, so its decisions are a function of what the trace records.
- **The Swap Tick** comes after every step with a decode or score row (one per step, whatever its Session count) and once after a Session's prompt. Chunk steps do not tick.
- **`static`:** decides nothing after the initial load and the Fill; every Transient is released. Reproducible Mode's policy.
- **`strata`:** StrataPolicy's Hot-tier swaps over a Host Cache filled in profile rank and never changed; every Transient is released. The control arm, and the policy whose goldens the others are checked against.
- **Heat:** Strata's per-expert counters, started from the Usage Profile scaled to 512 per layer (`placement.strata.heat_scale`), +1 per pick of a decode or score row (a prompt chunk adds its counts), and multiplied by 0.9 every 256 tokens (`decay`, `decay_tokens`). A swap needs the candidate's heat above the victim's × 1.25 + 1 (`margin`, `bonus`).
- **`tiered`** (the default): `strata`'s Hot tier unchanged, one heat over every expert, plus a rule per boundary. While the Host Cache holds every record, its gates are off and it decides exactly as `strata`.
- **Gates** (on while some class cannot hold all its records):
  - **G1:** a Promotion's candidate must have a RAM copy, so a Promotion never reads the SSD after the initial load.
  - **G2:** a swap byte budget, `placement.tiered.swap_io_budget` (4 MiB per token) added to a credit capped at four records; each swap pays the SSD bytes it causes, swaps are served in descending gain, and none starts while the reader's unstarted Promotion bytes exceed two records.
  - **G3:** a Hot victim is demoted only once it holds a Host copy, which a low-priority tail prefetch supplies.
- **Host-tier admission:** a picked Transient is admitted into free room above the Reserve target, else in place of a non-tail Duplicate, else in place of the class's coldest unique resident u only if heat_t > heat_u + 1 (`host_margin` 1, `host_bonus` 1). A unique copy is never evicted for a Duplicate's sake or for a colder expert.
- **Host eviction order:** free slots first, then non-tail Duplicates (hottest first), then the coldest uniques. Tails, loading records and this tick's admissions are never evicted.
- **The tick's order:** `Policy::tick`; `HostCache::check`, which refuses an illegal decision before anything changes; pins on the RAM copies the tick's Promotions will upload; `ExpertCache::apply` (Promotions and Evictions to CACHE's thread); the Duplicate flags; `HostCache::apply` (Tail Duplicate flags, admissions, Host evictions, releases: state flips only); the prefetches and cancels to the reader; the Policy's heat copied for the next step's Waves. Nothing in it waits for the SSD or the card.
- **`tiered`'s own order within a tick:** Results, decay, swap credit, Reserve targets, tails, admissions, Reserve evictions, one tail prefetch, swaps, releases. The swaps come last so that G1 and G3 judge the RAM copies that remain after the tick's Host decisions.
- **Reproducible Mode** (`reproducible=true`): `static` in all three tiers, the Fill waited for, every Transient released, no prefetch, so tokens and logits repeat bit for bit and do not depend on the cap or the drives.
- **Tried and not adopted:** tuned `tiered` options (POLICY-ADOPT: best live gain +1.8 %, gate 3 %); router lookahead into the Host Cache (LOOKAHEAD: +4.9 % predicted, gate 5 %); victim writeback (in replay, free swaps raised felt wait by 0.04-0.98 % and never lowered it, against a trigger of 5 % less).

More: `docs/architecture.md` § 10.2 (types and `tiered`'s 14 rules), § 10.1 (Not built), § 9; `docs/engine.md` `placement.*`; `docs/adr/005-ssd-streaming.md`.

## 6. Prefill streaming

- A **Chunk Step** is a step of more than 32 rows: a prompt chunk. It reads each needed Offline Expert once per chunk, in ascending expert id, which is file order in both packs, at demand priority.
- **Stream Slots:** the reads go through `prefill.stream_slots` slots per class ("auto" = reader lanes + CPU workers), taken from the Reserve. A slot is reused as soon as its expert's last block is computed, so at most that many reads are in flight. The chunk displaces no resident, admits nothing and evicts nothing, so the decode working set survives the prompt; the Policy still counts the chunk's picks in its heat.
- **Why not admit a prompt's reads:** a 2,048-row chunk touches most experts of every layer, so admitting them would flush the decode working set.
- **No tick inside a prompt:** its chunks only count heat; the Session's prompt ticks once at its end, so Promotions it earns start after the prompt.
- **Chunk growth:** while no other Session has a part ready, a prompt call may take up to `prefill.sweep_tokens` rows; otherwise at most `prefill.shared_chunk_tokens` (2,048), so a decoding Session waits at most one shared-size chunk.
- **The Prefill Sweep** (LAYER-MAJOR-SWEEP): one call runs several chunks layer by layer, so each layer's Cold Experts run in one CPU job over all its rows and each Offline Expert is read once per sweep.
- **Reading a prefill:** each phase of `timings.breakdown` gives `stream_reads`, `stream_bytes` and `stream_offline_bytes` (equal when each expert is read once per chunk or sweep), `stream_stall_ms` (CPU workers idle, waiting for stream reads) and `stream_span_ms` (the stream's time, so `stream_bytes ÷ stream_span_ms` is its rate).
- **The device streaming window** (DEVICE-WINDOW) was not built: streaming a prompt's experts through borrowed Expert Cache slots was predicted at −0.0 % and −1.0 % against a 15 % gate (PREFILL-MEASURE).

More: `docs/architecture.md` § 10.7, § 3.2 (sweep); `docs/engine.md` § Generation and `prefill.*`; `docs/PERF.md` § Prefill Sweep.

## 7. 32 Sessions

- Up to `sessions` requests run at once; decode rows, Score Windows and short prompt tails share 32-row steps.
- **Union reads:** a step's split into Hot, Host and Offline covers the union of its rows' picks, so each distinct Offline Expert is read once and computed once over all its rows.
- **Waves:** when a class has more Offline Experts in a layer than free Reserve slots, the rest go in Waves. Each later read reuses the slot of an expert of the Wave before as soon as that expert is computed, coldest slot first by the Policy's published heat. Each row still sums its experts in ascending id.
- **Per-row phase tags:** every row carries its Session, position and phase into the Policy, so a step mixing prompt and decode rows is counted correctly. A step of at most 32 rows follows the decode rules whatever its rows (its Transients are admission candidates), and a chunk step follows § 6.
- **Score Windows** (up to 16 teacher-forced rows of one request) share 32-row steps with decode rows and follow the same decode rules.
- **One tick per step,** over the step's decode and score rows.
- **Reproducible Mode at `sessions` > 1** runs every chunk at the shared size and no Prefill Sweep, so its chunk boundaries do not depend on the other Sessions.
- **The alternation rule:** chunks and 32-row steps alternate, prompt chunks take turns among the prefilling Sessions, and a chunk shrinks to `prefill.shared_chunk_tokens` while another Session has a part ready.

More: `docs/architecture.md` § 8.1 (batching), § 10.6 (union reads, Waves); `docs/engine.md` `sessions`, § Generation; `docs/PERF.md` § 32 Sessions.

## 8. Expert skipping

- **Opt-in and lossy, never a default** (`moe.skip.*`, off by default). No setting with skipping was a candidate for the defaults.
- **Why skip at all:** an Offline pick costs a Demand Read the step waits for, while a low-weight pick adds little to the row's output; skipping trades a measured KL loss for that wait.
- **Candidates** (`moe.skip.candidates`): `offline` (only picks that would need a Demand Read or join one) or `cold` (every pick that is not Hot).
- **Rules, per decode or score row:** a router-mass threshold, global (`moe.skip.threshold`) with per-layer overrides (`moe.skip.layer_thresholds`); then a cumulative mass budget in ascending mass (`moe.skip.mass_budget`); then a trim so the row keeps at least `moe.skip.min_keep` (2) picks. No renormalisation unless `moe.skip.renormalize`.
- **Substitution** (`moe.skip.substitute`): each skipped pick may take a stand-in from the router's ranks 9 … `moe.skip.substitute_top` that is Hot (or Host-resident under `offline`); ranks 1-2 are never skipped.
- **Never on prefill rows,** also not on prompt rows inside a 32-row step.
- A `moe.skip.*` key set while `moe.skip.candidates` is `off` gives the warning `skip_inactive` at startup and changes nothing. Reproducible Mode allows skipping, since its tiers are static.

More: `docs/architecture.md` § 10.6 step 5.2; `docs/engine.md` `moe.skip.*` and `stats.skipped_picks`.

## 9. Qualifying a new policy

POLICY-STUDY is the worked example: it screened candidates C1-C4, a grid of `tiered` parameters and two controls, and none passed the live gate, so `tiered` kept its defaults.

- **Prototype:** a new Policy is a class in `src/placement/` behind `make_policy` and a `placement.policy` name, with its keys under `placement.<name>.*` (`src/placement/config.cpp`). Prototype it on a branch.
- **Replay screen:** `placement_sweep` (`test/placement/placement_sweep.cpp`) replays recorded routing traces (`placement.trace`) through the engine's own Policies, with an emulated Expert Cache, Host Cache (`host.bytes`, `host.form`) and reader (calibrated drive latencies, Promotion uploads). It reports the **felt wait**: the time each layer waits for its Demand Reads beyond the work it could do without them, per decode token and per prompt chunk, and the **gate-mass share**, the share of router weight computed losslessly.
- **Commands:** record a trace with `--set placement.trace=<file>` on a `ttiom-eval` run; replay it with `build/test/placement/placement_sweep --trace T --slots N --set host.bytes=<the run's memory_ledger host_cache.bytes> --grid G.json --out F.tsv`, one row per configuration of the grid (`placement.*` keys and `host.form` among them), the base row first.
- **Replay gate,** on held-out traces: at least 5 % less predicted felt wait, no category (decode, score, 32 Sessions, a language) more than 3 % worse, and a gate-mass share at most 0.01 lower (unless a live EVAL shows the KL inside the rule).
- **Know the model's limits:** the replay over-predicts the felt wait by about 30 % at 64 GB (the engine hides part of its reads behind a layer's work), and it does not model pins, the skip rule, failed reads, queue depths above one or split reads. Compare candidates against a baseline replayed the same way, never against live numbers.
- **Live gate:** a paired A-B-B-A run (`ttiom-eval abba`) of the 2-3 best candidates against the baseline; a candidate lands only with a live gain of at least 3 % beyond noise. POLICY-STUDY's best arm gained +1.8 %.
- **Landing:** an `impl` Issue moves it into `src/placement/`, extends the independent transcription in `test/placement/strata_oracle.py` (its `TieredOracle` is the model), writes its golden scenarios into `test/data/placement/` and adds property tests: unique copies protected, chunk steps never admit or evict, free slots ≥ the Reserve floor after each tick, decisions a function of the recorded inputs only. With nothing Offline at its default parameters, a policy that keeps `strata`'s Hot tier must make `strata`'s decisions, so the existing goldens hold.

More: `docs/PERF.md` § Placement sweep (commands, keys, the felt-wait model and its validation); `docs/architecture.md` § 10.2 (`tiered`); `docs/formats.md` § Routing trace; `AGENTS.md` § Layout (`ttiom_placement`).

## 10. How defaults are chosen

- **The key:** the physical cores in the engine's affinity mask (so `taskset` gives a pinned run the defaults of a machine of that size) and `memory.cap_mib` as resolved.
- **The row:** the largest core count ≤ the cores (below 8: the 8-core rows), then the largest cap ≤ the cap (below 128 GiB: the 128 GiB row). Rows exist at 8 and 16 cores × 128 GiB and 160 GiB (`8c-128`, `8c-top`, `16c-128`, `16c-top`).
- **A row's values:** `host.form` (`mxfp4`), and for each Host Form (`mxfp4`, `bfp8_b`) `prefill.chunk_tokens` (2,048) and `prefill.sweep_tokens` (`"auto"`). `placement.policy` `tiered` and the 4 MiB swap budget are built-in defaults (`docs/engine.md` § Hardware defaults).
- **Qwen4 tiers per configuration** (`QWEN-RUNS/PLACEMENT`, measured on `ttb1`, 60 GiB RAM, `--cap-gib default`, 8,192-token speed prompt + 256 decode steps):
  - `mxfp4`, BFP8_b KV, 1 Session, `context_length` 128k / 256k / 512k: **100 % Hot** (all `10,240` experts on card; verified at 256k on both the 8k speed prompt and a 261,887-token filled context with `host_picks = offline_picks = 0` and `cold_ms = 0` in every phase, through the general `tiered` policy and Qwen4's shipped Usage Profile). At 1M context (`cache_slots = 9,144`), 96.23 % Hot / 3.77 % Host / 0 % Offline; at 256k with 4 Sessions (`cache_slots = 9,267`), 96.82 % Hot / 3.18 % Host / 0 % Offline.
  - Cold configurations screened (`runs 7–9`):
    - `bfp8_b`, 128k, 1 Session (`cache_slots = 7,795`): **88.97 % Hot / 11.03 % Host / 0 % Offline** (decode 96.1 % Hot).
    - `bfp8_b`, 1M, 1 Session (`cache_slots = 4,582`): **60.08 % Hot / 39.92 % Host / 0 % Offline** (decode 83.8 % Hot).
    - `mxfp4`, 1M, `bf16` KV, 1 Session (`cache_slots = 2,965`): **41.92 % Hot / 58.08 % Host / 0 % Offline** (decode 71.4 % Hot).
- **Qwen4 placement defaults screen (`QWEN-RUNS/PLACEMENT`):** a 24-row `placement_sweep` grid (`tiered` base, `strata`, `heat_scale ∈ {256, 512}`, `decay ∈ {0.8, 0.9, 0.95}`, `margin ∈ {1.1, 1.25, 1.5}`, `swap_io_budget ∈ {1–16 MiB}`) over runs 7–9 and two held-out 8,192-token fill-ids traces per config — evaluated at both each run's live `host.bytes` and an Offline-pressured `host.bytes` (~58 % of experts in RAM) — produced a best reduction of −2.60 % felt wait / −1.94 % predicted CPU ms (`heat_scale=256, decay=0.8, margin=1.1`), short of § 9's ≥ 5 % replay gate. No `ttiom-eval abba` run was triggered, and Qwen4 keeps all built-in placement defaults (`placement.policy = tiered`).
- **Overrides:** `--config` and `--set` beat the table, and Reproducible Mode beats both. The `config` event (also `--print-config`) shows a table value's source as `hardware` and the row it used (`hardware` {`cores`, `cap`, `row`}).
- **Changing the table:** a new selection edits `src/model/model.cpp` (`hardware_table()`) and the table in `docs/engine.md` § Hardware defaults together; a value every row shares belongs in the built-in defaults instead.
- **Checking the row:** `build/ttiom --print-config` opens no device and prints the resolved keys with their sources; `taskset -c 0-7,16-23 build/ttiom --print-config --set memory.cap_mib=131072` shows the `8c-128` row on a 16-core machine.

More: `docs/engine.md` § Hardware defaults, § Command line (precedence); `docs/BENCHMARKS.md`; `docs/adr/005-ssd-streaming.md`.
