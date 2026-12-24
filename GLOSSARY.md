# ttiom

ttiom runs large Mixture-of-Experts language models on a Tenstorrent Blackhole card together with the host CPU.

## Language

### Models

**Model**:
The language model the engine runs (`Qwen4-35B-A3B`), loaded from a portable `qwen4exp` GGUF file (or `split.*` shard set).
_Avoid_: architecture, family (alone), Model Directory

### Experts

**Routed Expert**:
One of the per-layer experts that the router chooses from for each token.
_Avoid_: dynamic expert

**Shared Expert**:
The expert in each layer that every token passes through.

**Hot Expert**:
A Routed Expert currently held in device memory.
_Avoid_: cached expert, VRAM expert

**Cold Expert**:
A Routed Expert not in device memory.
_Avoid_: CPU expert

**Offline Expert**:
A Cold Expert whose Host Variant is not in host RAM, so its bytes must be read from disk before use.
_Avoid_: SSD expert, streamed expert

**Expert Cache**:
The device memory reserved for Hot Experts.

**Host Cache**:
The host RAM that holds Host Variants under the host memory cap; a Cold Expert outside it is Offline.

**Promotion**:
A Cold Expert becoming a Hot Expert.

**Eviction**:
A Hot Expert becoming a Cold Expert.

**Placement Policy**:
The component that decides Promotions and Evictions.

**Usage Profile**:
The saved per-expert usage counts that the engine starts from.
_Avoid_: heat profile

**Calibration Set**:
The texts whose routing builds the shipped Usage Profile; it never overlaps the Teacher's texts.

**Fast-path Layer**:
A layer whose 256 experts are all device-resident in a step with one decode row (or up to the multi-row limit once `MOE` supports it) and no host-reproducible tier; its routing, slot translation and expert dispatch run on the device with no host round trip.
_Avoid_: resident layer, hot layer

### Host Cache and reads

**Host Memory Cap**:
The one configured limit on all host RAM the engine uses, Engram's page cache included.

**Memory Ledger**:
The static split of the Host Memory Cap printed at startup, whose remainder is the Host Cache.

**Size Class**:
The Host Cache slots of one slot size, one per distinct expert record size across the model's layers and quant types (one class for uniform GGUFs, multiple classes for mixed-quant GGUFs).

**Reserve**:
The free Host Cache slots of a Size Class that Demand Reads and Stream Slots take, kept between its floor (reader lanes + CPU workers) and 2 % of the class.

**Demand Read**:
A read of an Offline Expert that a step waits for, at the reader's highest priority.

**Transient**:
A Host Cache slot holding an Offline Expert that a Demand Read brought in and that the Placement Policy has not yet admitted or released.

**Lingering Transient**:
A released Transient whose bytes and map entry stay valid until its slot is reused, so a second pick of the expert is a RAM hit that makes it a Transient again.

**Wave**:
One round of a layer step's Offline Experts when they outnumber the free Reserve, reusing the slots of the round before as each finishes.

**Stream Slot**:
One of the Reserve slots through which a Chunk Step reads its Offline Experts, each once per chunk, without making them residents.

**Duplicate**:
The Host Cache copy of a Hot Expert, reclaimed first when room is needed.

**Tail Duplicate**:
The Duplicate of a layer's next Eviction victim, kept so that the Eviction leaves the expert in host RAM.

**Fill**:
The background load of the Host Cache in the Placement Policy's rank order from startup on.

### Weights and files

**Backbone**:
All model weights except Engram, the Drafter and any vision tower.

**Engram**:
The model's hashed n-gram lookup tables.
_Avoid_: PLE, n-gram embedding, Engram File

**Drafter**:
The Model's speculative-decoding module (Qwen's MTP layer, `blk.40.*` in a `qwen4exp` GGUF).

**Host Variant**:
A Routed Expert's exact raw GGUF bytes that the CPU computes and that also feed Promotions; held in the Host Cache unless the expert is Offline.
_Avoid_: CPU expert

**Host Form**:
The per-layer, per-matrix raw GGUF tensor types of a run's Host Variants (any of the 20 GGML quant types plus `BF16` or `F16`), read directly from the model's GGUF.

**Device Variant**:
A weight in the form the device stores in DRAM, converted on the fly from the portable GGUF during startup upload or Promotion staging (never stored on disk, except in a Card File).
_Avoid_: tensix expert, Device Pack

**Native Form**:
A Device Variant in a number format the Tensix hardware reads directly: `bf16`, `fp32`, or `BFP8_b` (block floating point, 16 values sharing an exponent). Dense weights upload in place (including `BankLocalNMajor` bank order) as `bf16` (or `fp32` where required), as automatic `bfp8_b` for eligible `Q6_K`/`Q5_K`/`Q4_K`/`MXFP4` sources (`qwen4.dense_auto_bfp8`), or as opt-in `bfp8_b` / `Q8Code` (`BFLOAT8_B` int8 code tiles plus binary16 scales via `qwen4.dense_q8_codes` or `qwen4.dense_lossy`); Routed Experts in non-`MXFP4` or mixed-quant models convert in Promotion staging into uniform `bfp8_b` tiles for `bfp8_slot_matmul`.

**Coded Form**:
A Routed Expert's Device Variant converted on the fly in Promotion staging from raw `block_mxfp4` into `bfp4_b` pages decoded in `mxfp4_matmul` (used when all routed experts are `MXFP4`); never stored on disk or in the Host Cache.
_Avoid_: quantized weights, instant dequantization, i-quants, Coded Pack

**Replica**:
A size- and header-checksum-verified copy of the model's GGUF file or shards on another drive, used to spread reads.

**Card File**:
A GGUF that `ttiom-convert` writes for one Blackhole card, holding ttiom-private Tenstorrent-native tensor types pre-tiled in DRAM bank order, plus a layout version and its Card Profile; only ttiom reads it.
_Avoid_: device pack, TT GGUF, cache file

**Card Profile**:
The precision plan of a Card File: weight type per layer and per projection (all experts of one layer and projection share it), matmul fidelity, intermediate precision, KV and index-cache formats.
_Avoid_: quant recipe, quant mix

### Running a step

**Step Thread**:
The engine thread that runs requests and is the only one to enqueue work on the compute command queue.

**Traced Segment**:
A part of a step's device work captured once as a Metal trace and replayed every step, between host round trips.

**Hook Phase**:
One part of a hook's per-layer work: a host phase runs between Traced Segments, a device phase only enqueues device work and is captured inside one.

**Recurrent State**:
The fixed-size state that a Model's linear-attention layers carry from token to token; it cannot be cut back to an earlier position, only replaced by a saved copy.
_Avoid_: KV, linear KV, SSM cache

**Swap Tick**:
The point after a step with a decode or score row, or after a Session's whole prompt, where the Placement Policy decides for both caches.

**Commit**:
The point between steps where finished Promotions become Hot Experts and their Evictions take effect.

**Chunk Step**:
A step of more than 32 rows, which streams its Offline Experts through Stream Slots and never admits or evicts.

**Score Window**:
Up to 16 teacher-forced rows run in the decode shape, with logits for every row.
_Avoid_: window (alone; the attention window is another thing)

**Prefill Sweep**:
One prefill call that runs several chunks of a prompt layer by layer, so each layer's Cold Experts run in one job over all its rows, and each Offline Expert is read once per sweep. The Hot Experts still run chunk by chunk.
_Avoid_: window (alone), prefill window (the host memory entry), layer-major chunk

**Draft**:
A token the Drafter proposes for the next position of a Session, before the Backbone has checked it.
_Avoid_: speculative token, guess

**Draft Length**:
How many Drafts the Drafter proposes per Verify Window (`k`); fixed per run (`--spec k`).

**Verify Window**:
One Session's last accepted token plus its `k` Drafts, run as `k + 1` rows of one decode-shaped step with logits for every row, after which only the accepted rows stay in the Session.
_Avoid_: verify batch, spec step, Score Window (teacher-forced rows that all stay)

**State Slot**:
One of the `k + 1` per-row copies of a Session's Recurrent State (and conv history) that a Verify Window writes; the next step reads the slot of the last accepted row.
_Avoid_: snapshot, checkpoint

**Accepted Length**:
How many tokens one Verify Window adds to a Session: the accepted Drafts plus the Backbone's own token at the first rejected row (or after the last Draft).
_Avoid_: commit length (Commit is the Promotion point)

### Serving

**Session**:
One of the engine's KV sets, with its own positions, KV and look-back: `sessions`, plus `prompt_cache.device.sessions` while the Prompt Cache is on; at most `sessions` run at once, and an idle one keeps its chain. A Request runs in one Session from its admission to its end.
_Avoid_: slot, agent session

**Request**:
One API call to the server, served as one engine request.
_Avoid_: job, session

**Conversation**:
A harness's multi-turn thread, spread over many Requests; the server tracks it only through the Cache Entries bound to it.
_Avoid_: session, chat

**Output Constraint**:
The grammar a Request's output must follow after its reasoning: a tool-call block, a JSON value, or both as alternatives.
_Avoid_: guided decoding, structured output

### Prompt Cache

**Prompt Cache**:
The saved KV of earlier Requests' token prefixes, kept so a later Request with the same prefix skips their prefill.
_Avoid_: KV cache (the live KV of a Session), prefix cache, RAM cache, VRAM cache

**Cache Entry**:
One saved KV of a token prefix in the Prompt Cache.
_Avoid_: slot, snapshot, session cache

**Tier**:
Where a Cache Entry's bytes are held: `device` (device DRAM), `host` (host RAM) or `ssd` (files in configured directories).
_Avoid_: VRAM, RAM layer, level

**Cache Block**:
The immutable saved KV rows of 512 consecutive token positions, named by the token prefix that ends it.
_Avoid_: page, chunk (a prefill chunk is another thing), block (alone; the model's blocks are another thing)

**Restore Point**:
A position at which a Session can resume from the Prompt Cache: the Session state that Cache Blocks do not hold, saved at that position.
_Avoid_: checkpoint, snapshot

**Cache Group**:
The Cache Entries that share one client cache key and are kept and placed together.
_Avoid_: cache key (the client field), affinity group

### Quality

**Teacher**:
The original checkpoint's reference outputs that quality is measured against.

**Reproducible Mode**:
A run with fixed placement and sampling whose output repeats exactly.

**Change Class**:
How far a change may move the numbers; one of **Exact** (logits bitwise identical), **Reordered** (FP32 summation order differs, or a fusion keeps higher precision than today, closer to Teacher), or **Numeric** (precision, format, fidelity or rounding points differ).
_Avoid_: lossless/lossy change

**Numeric Budget**:
The combined accuracy loss that all default-on Numeric changes may cost against the Teacher and at depth (values in `docs/PERF.md`).

**Long Gate**:
The long-context accuracy check `ttiom-eval longgate`, run at reduced or full level (depths and checks defined in `ttiom-eval longgate`).
_Avoid_: long eval, needle test
