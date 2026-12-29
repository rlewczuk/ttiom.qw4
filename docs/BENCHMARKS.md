# Benchmarks

Measured results of the Qwen4-35B-A3B engine and how to reproduce them. How to read the tools' output in detail, and the studies behind the defaults: `docs/PERF.md`. Why the numbers are what they are: `docs/EXPERT-PLACEMENT.md`.

> **Recording new experiments:** Write new Tenstorrent benchmark and performance experiments to `src.kb/tenstorrent.kb/experiments/{good,bad}/YYYYMMDD-<slug>/` (or `src.kb/{cpu,inference}.kb/experiments/{good,bad}/YYYYMMDD-<slug>/` for host CPU / hardware-agnostic work) via skill `csw-kb-import` and `.csk/bin/cskctl reindex` + `.csk/bin/cskctl validate` (full OKF and mixed-arm rules in workspace root `AGENTS.md` § Experiments (Knowledge Base)). Existing `docs/perf/exp` links below are historical archives only — never write new experiments there or in `ttic/perf/experiments`.

## Setup

- Host: AMD Ryzen 9 9950X (16 cores), no swap, one Blackhole p150a on PCIe 4.0 x4, model files on NVMe SSD (`ttb1`: 60.4 GiB RAM, `ulimit -l` 56 GiB; `beha`: 186 GiB RAM, used in parallel for Long Gate, 512K soak, and non-regression runs).
- Current benchmark build & packages (`015-QW4-PERF/R3-INTEGRATION`, 2026-12-28; full report `docs/perf/exp/261228-R3-INTEGRATION.md`):
  - `src/ttiom.qw4`: clean `475b8ea5c55e4fd78c4896df498eb553a869b694` (`475b8ea5`, `ttiom_dirty` false).
  - `tt-metal` packages: `tt-metalium 0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo` and matching `tt-nn` (`RelWithDebInfo`, CMake `default` preset).
- Primary Card File (`C3-GPTQ-v1`, Tier 2, signed off 2026-12-25): `/v/data1/models/qwen4-35b-a3b-card/qwen4-35b-a3b-c3-gptq-v1.card.gguf` (`41.06 GiB`, SHA-256 `725e55435190848c56451b51d606e108be42e56c7fd2c42290ad343499c77600`, `layout_version = 2`, 240K 2×-agentic Tensix-layout `bfp4_b` GPTQ routed experts, `BF16` `shared_expert`, fused `bfp8_b` bulk dense & `lm_head`, embedded `bfp4_native` MTP drafter).
- Tier-1 reference portable GGUF (`$TTIOM_MODEL`, Numeric off): `/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf` (`41.48 GiB`, SHA-256 `e64ad2bbc909b162769d85741e0a9dd1fec56d2eea714b893dbbdfa21e7f9545`, `ttiom-convert` `qwen4exp`, M2 GPTQ MXFP4 routed experts, BF16 dense weights); Variant C MTP: `/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4-mtp.gguf` (`41.98 GiB`, SHA-256 `9aa00d46a8b17541773e73200be715fc713130f17ef3dcc7f4e227a7c8256ff5`).
- Historical baselines (labelled below): pre-Epic portable-GGUF `REBASELINE` (`85a1d0bb`, `2026-12-17`, `docs/perf/exp/261217-REBASELINE.md`), `CARD-PRIMARY-SWITCH` (`43542ef9a7e9`, `2026-12-25`, `docs/perf/exp/261225-CARD-PRIMARY-SWITCH.md`), and legacy-pack `BENCH` (`adabe770`, `2026-12-14`).
- Gated configuration: `qwen4.kv_format=bfp8_b`, `qwen4.fp32=hc,qsa,indexer,router` (defaults), 1 Session, Qwen's committed 8,192-token speed prompt (or 260,096 / 522,240 filled prompts), 256 decode steps, 16 cores, `--cap-gib default` (≤ 56 GiB on `ttb1`, ≈ 46.8 GiB), `--cold`, `--runs 3`, `--spec 0` for plain decode (or `--spec 3` for speculative decoding).
- Memory caps (`memory.cap_mib`) are the engine's whole host-memory budget, enforced by a cgroup, **not RAM sizes**: a machine with that much RAM runs at a smaller cap (`README.md` § Sizing). `"8 cores"` pins the engine to one CCD.
- Quality is EVAL `default`: KL and top-1 agreement against Qwen4's fp32 Teacher (HF transformers) over 4,995 teacher-forced positions of `data/teacher/qwen4.ids.json`, paired against CEILING's four-part ceiling at ceiling precision (§ Qwen quality), and Long Gate (`ttiom-eval longgate --level full --class numeric`).
- Prompts unless noted: `qwen4` speed prompts (`python/src/ttiom/eval/data/qwen4/`), `placement.profile.shipped_only=true`, an already loaded Host Cache, the defaults of `docs/engine.md` § Hardware defaults.

## Current decode speed and quality (`015-QW4-PERF` Round 3)

Measured on `ttb1` (headline Tier 1 & Tier 2 speeds, MTP 8K side-by-side, 1S 256K/500K MTP & coding, Reduced Long Gate MXFP4, `UD-Q4_K_XL`, 8K/256K stage profiles, Quickcheck) and `beha` (Full 500K Long Gate `C3-GPTQ-v1`, `spec-identity --spec 3`, 512K soak, MXFP4 `batch-speed`, C5/C7 spot-check, 2S/4S multi-session `C3-GPTQ-v1`) on clean `ttiom.qw4` `475b8ea5` (`tt-metalium 0.81.0~dev20261013+1144.e2c005851b~ubuntu24.04~relwithdebinfo`, `RelWithDebInfo`, `--cold --runs 3` for headline 1S rows, 256 decode steps; full report `docs/perf/exp/261228-R3-INTEGRATION.md`). Every Tier 1 and Tier 2 plain-decode run executes **1 unified decode trace `U`** (`replays = 1.00`, `readbacks = 1.00`, `writes = 2.01`, `40/40` Fast-path Layers, `10,240/10,240` Hot Experts, `100.0%` Hot picks, `cap_honoured = true`, `0` OOM kills).

### Tier 1 (Portable MXFP4 GGUF, Numeric off) & Tier 2 (`C3-GPTQ-v1` Card File primary, `--spec 0`)

| Tier / Model | Context / Prompt | Decode median tok/s (p50 / p90 ms) | Hard Target (Soft) | Prefill tok/s | `replays` / `readbacks` / `writes` | `free_dram` | Peak RSS |
|:--|:--|--:|:--|--:|--:|--:|--:|
| **Tier 1** MXFP4 (`e64ad2bb…`) | 128K / 8K (`8,192`) | **52.16** (`19.17 / 19.26`) | ≥ 45 (`~55`) | 2,056.8 | `1.00 / 1.00 / 2.01` | 7,341.7 MiB | 17.6 GiB |
| **Tier 1** MXFP4 (`e64ad2bb…`) | 256K / 260,096 | **50.72** (`19.71 / 19.79`) | ≥ 42 (`~50`) | 1,852.3 | `1.00 / 1.00 / 2.01` | 5,873.0 MiB | 18.7 GiB |
| **Tier 1** MXFP4 (`e64ad2bb…`) | 512K / 522,240 | **49.28** (`20.29 / 20.36`) | ≥ 38 (`~45`) | 1,571.3 | `1.00 / 1.00 / 2.01` | **2,935.6 MiB** | 22.0 GiB |
| **Tier 2** `C3-GPTQ-v1` (`725e5543…`) | 128K / 8K (`8,192`) | **77.81** (`12.85 / 12.95`) | ≥ 75 (`100`) | 1,855.6 | `1.00 / 1.00 / 2.01` | 7,566.1 MiB | 18.5 GiB |
| **Tier 2** `C3-GPTQ-v1` (`725e5543…`) | 256K / 260,096 | **74.80** (`13.36 / 13.46`) | ≥ 68 (`90`) | 1,665.8 | `1.00 / 1.00 / 2.01` | 5,957.2 MiB | 19.7 GiB |
| **Tier 2** `C3-GPTQ-v1` (`725e5543…`) | 512K / 522,240 | **71.72** (`13.94 / 14.01`) | ≥ 60 (`80`) | 1,430.5 | `1.00 / 1.00 / 2.01` | **2,739.3 MiB** | 23.2 GiB |

- **Trace region usage (`sessions = 1, spec = 0`):** `16.4 MiB` (`C3-GPTQ-v1`) / `19.8 MiB` (portable MXFP4) of `256.0 MiB`.
- **Cold load (`ttb1`, 8K `--cold --runs 3`):** `C3-GPTQ-v1` `startup_ms = 4,458.4 ms` + `cache_loaded_ms = 3,237.4 ms` = `7.70 s` (`2.02×` faster than portable MXFP4 `15.52 s`; `docs/perf/exp/261225-CARD-PRIMARY-SWITCH.md`).

### Side-by-side MTP (`--spec 3`) vs. plain (`--spec 0`): coding session & prose (8K, `ttb1`, `--cold --runs 3`)

`ttiom-eval spec-identity --contexts 8192,32768,131072 --spec 3` passes **`9/9 IDENTICAL`** (`0` differences) on both `C3-GPTQ-v1` and `mxfp4-mtp`.

| Model | Workload (8K Prompt) | Plain `--spec 0` Decode (Prefill) | **MTP `--spec 3` Decode (Prefill)** | Speedup | Mean Accepted Len | Per-Position Acceptance `[p1, p2, p3]` | Peak RSS |
|:--|:--|--:|--:|--:|--:|:--|--:|
| **`C3-GPTQ-v1`** | **Prose** (`speed-prompt.ids.json`) | `77.81 tok/s` (`1,855.6`) | **`111.99 tok/s`** (`1,840.6`) | **`+43.9%`** | **`3.00`** | `[96.5%, 68.2%, 35.7%]` | `18.6 GiB` |
| **`C3-GPTQ-v1`** | **Coding session** (`coding-8k.ids.json`) | `78.15 tok/s` (`1,859.7`) | **`117.20 tok/s`** (`1,846.3`) | **`+50.0%`** | **`3.15`** | `[80.2%, 71.3%, 65.8%]` | `18.7 GiB` |
| **`mxfp4-mtp`** | **Prose** (`speed-prompt.ids.json`) | `52.15 tok/s` (`2,061.5`) | **`64.27 tok/s`** (`2,041.9`) | **`+23.2%`** | `2.48` | `[83.5%, 48.0%, 16.7%]` | `17.6 GiB` |
| **`mxfp4-mtp`** | **Coding session** (`coding-8k.ids.json`) | `52.32 tok/s` (`2,081.8`) | **`64.37 tok/s`** (`2,064.0`) | **`+23.0%`** | `2.50` | `[71.6%, 46.1%, 32.7%]` | `17.6 GiB` |

- **C3 vs C5 / C7 MTP (`beha`, `C3-GPTQ-v1`, 8K `--cold --runs 1`):** `--spec 3` (C3) stays decisively fastest on both prose (`111.99` vs `k=5` `72.32` / `k=7` `60.61 tok/s`) and coding (`117.20` vs `k=5` `87.34` [`mal 3.75`] / `k=7` `80.33 tok/s` [`mal 4.11`]). Even when coding positions 4–7 retain acceptance (`37.3% / 31.3%` at `k=5`, `23.0% / 11.7%` at `k=7`), `6` and `8` verify rows exceed the `m_live ≤ 4` fast-path trace bound.

### Multi-session `C3-GPTQ-v1` (1, 2, 4 sessions up to 500K total tokens)

1S cells measured on `ttb1` (`ttiom-eval speed`); 2S/4S cells measured on `beha` (`256` tokens/session, `100.0%` Hot share and `10,240/10,240` Hot Experts across all 24 cells).

| Sessions × Prompt (Ctx / Sess) | Total Prompt | Workload | `--spec 0` Agg. tok/s (Per-Sess) | `--spec 3` Agg. tok/s (Per-Sess) | `--spec 3` Mean Acc. Len | `free_dram` (`--spec 0` / `3`) |
|:--|--:|:--|--:|--:|--:|--:|
| **1 × 8K** (128K) | 8,192 | Prose / Coding | `77.81 / 78.15` | **`111.99 / 117.20`** | `3.00 / 3.15` | `7,566 / 7,327 MiB` |
| **1 × 256K** (256K) | 260,096 | Prose / Coding | `74.80 / 74.80` | **`79.75 / 79.71`** | `2.37 / 2.37` | `5,957 / 5,718 MiB` |
| **1 × 500K** (512K) | 522,240 / 512,154 | Prose / Coding | `71.72 / 71.84` | **`90.30 / 78.35`** | `2.88 / 2.49` | `2,739 / 2,500 MiB` |
| **2 × 8K** (64K) | 16,384 | Prose / Coding | **`123.00 / 123.57`** (`61.5 / 61.8`) | `108.67 / 108.89` (`54.3 / 54.5`) | `2.65` | `7,538 / 7,111 MiB` |
| **2 × 128K** (128K) | 258,048 | Prose / Coding | **`118.18 / 119.31`** (`59.1 / 59.7`) | `94.12 / 94.29` (`47.1 / 47.2`) | `2.41` | `5,961 / 5,534 MiB` |
| **2 × 250K** (256K) | 512,000 | Prose / Coding | **`115.70 / 115.82`** (`57.9 / 57.9`) | `92.12 / 92.32` (`46.1 / 46.2`) | `2.46` | `2,807 / 2,380 MiB` |
| **4 × 8K** (32K) | 32,768 | Prose / Coding | **`179.92 / 180.66`** (`44.9 / 45.1`) | `154.15 / 154.19` (`34.9 / 34.9`) | `2.52` | `7,425 / 6,623 MiB` |
| **4 × 64K** (64K) | 253,952 | Prose / Coding | `178.84 / 179.00` (`44.7 / 44.7`) | **`181.63 / 181.87`** (`45.8 / 45.9`) | `2.95` | `5,864 / 5,063 MiB` |
| **4 × 125K** (128K) | 512,000 | Prose / Coding | **`172.41 / 172.52`** (`43.1 / 43.1`) | `167.43 / 167.66` (`44.0 / 44.1`) | `2.81` | **`2,743 / 1,941 MiB`** |

### Non-regression (MXFP4 `batch-speed` 2S/4S, prefill, TTFT, `UD-Q4_K_XL`)

| Workload | Host | `REBASELINE` (`85a1d0bb`) | Round 3 (`475b8ea5`) | Delta vs `REBASELINE` | Notes |
|:--|:--|--:|--:|--:|:--|
| **`batch-speed` 2S** (MXFP4 `--spec 0`, 2×4K) | `beha` | `39.07 tok/s` (TTFT `1.17 s`) | **`90.45 tok/s`** (TTFT `1.0 s`) | **`+131.5%`** (`−14.5%` TTFT) | per-session `45.23 tok/s`, 100% Hot |
| **`batch-speed` 4S** (MXFP4 `--spec 0`, 4×4K) | `beha` | `65.50 tok/s` (TTFT `2.02 s`) | **`125.35 tok/s`** (TTFT `1.7 s`) | **`+91.4%`** (`−15.8%` TTFT) | per-session `31.33 tok/s`, 100% Hot |
| **Prefill** (MXFP4 8K / 256K / 500K) | `ttb1` | `1,853.1 / 1,712.4 / 1,463.5` | **`2,056.8 / 1,852.3 / 1,571.3`** | **`+11.0% / +8.2% / +7.4%`** | TTFT `3.98 s / 140.4 s / 332.4 s` |
| **`UD-Q4_K_XL` 8K** (`--spec 0`, NVMe) | `ttb1` | `19.34 tok/s` | **`30.64 tok/s`** | **`+58.4%`** | prefill `930.6` (`+8.6%`), `81` replays, `41` readbacks, `0` fast layers, `7,358` slots, `21.6 GiB` RSS |

### Full 500K Long Gate, Teacher KL / Top-1, and 512K Soak + Headroom

- **Full 500K Long Gate (`--level full --class numeric`, `475b8ea5`):**
  - **`C3-GPTQ-v1` (`beha`, baseline `6f1eb7b00447-725e5543`):** **`33/33` PASS** (`set` KL **`0.09304`**, top-1 **`89.55%`**, conf. top-1 **`98.01%`**, PPL `6.234`; `spans_all` KL **`0.27057`**, top-1 **`88.57%`**, conf. top-1 **`95.02%`**, PPL `77.673`; Check C **`66/72` facts & `15/18` chains**; Check D `100%` schema valid, 256K `opencode`/`omp` call-token KL `0.00699`/`0.00554`; Check E `0` flips, `0.0` GDN rel frob; max job `734.1 s ≤ 1,350 s`).
  - **Portable MXFP4 (`ttb1`, baseline `71424c0d5836-e64ad2bb`):** **`20/20` PASS** on reduced Long Gate (`set` KL **`0.09886`**, top-1 **`90.11%`**, conf. top-1 **`97.98%`**, PPL `6.317`; `spans_all` KL `0.27980`, top-1 `88.54%`, conf. top-1 `95.11%`).
- **512K 1,000-token soak & headroom (`beha` `C3-GPTQ-v1` + `ttb1` MXFP4, `context_length=524,288`, `fill-522240.prompt.json`, `max_tokens=1,000`):** **PASS** — **`71.01 tok/s`** decode (`1,000` tokens), `10,240/10,240` Hot Experts (`40/40` Fast-path Layers), `0` placement/eviction/promotion/allocation-failure events; contiguous `device_memory.free_dram` headroom = **`2,739.3 MiB`** (`2.68 GiB`) on `C3-GPTQ-v1` and **`2,935.6 MiB`** (`2.87 GiB`) on portable MXFP4.

## Historical: Card File primary switch (`015-QW4-PERF/CARD-FORMAT/CARD-PRIMARY-SWITCH`)

Pre-integration `C3-GPTQ-v1` switch measurement (`qwen4-35b-a3b-c3-gptq-v1.card.gguf`, `44,082,839,552 B` / `41.06 GiB`, SHA-256 `725e55435190…`, 240K 2×-agentic Hessians `33c92a668a35…`) on `ttiom.qw4` `43542ef9a7e9` (`tt-metal` `e2c005851b`, 2026-12-25; full report `docs/perf/exp/261225-CARD-PRIMARY-SWITCH.md`, ADR `docs/adr/015-qw4-perf.md`). Superseded in speed by § Current decode speed and quality above; retained for the cross-format Long Gate switch comparison and `UD-Q4_K_XL` Card File residency check.

### Same-host decode speed and cold load (`ttb1`, `--cold --runs 3`, `context_length=524,288`, `--spec 0`)

| Model | Prompt | Decode median rate (gap) | p50 / p90 ms | Prefill tok/s | Peak RSS | Notes |
|:--|:--|--:|--:|--:|--:|:--|
| **`C3-GPTQ-v1` Card File** | 8K (`8,192`) | **56.87** (`56.97`) tok/s | `17.55 / 17.69` | `1,841.4` | `18.56 GiB` | **`+16.5%` vs portable MXFP4** (100% Hot) |
| **`C3-GPTQ-v1` Card File** | 256K (`260,096`) | **54.71** (`54.79`) tok/s | `18.25 / 18.38` | `1,665.9` | `18.72 GiB` | 100% Hot, 0 Cold picks |
| **`C3-GPTQ-v1` Card File** | 500K (`522,240`) | **52.73** (`52.80`) tok/s | `18.94 / 19.07` | `1,438.6` | `23.66 GiB` | 100% Hot, 0 Cold picks |
| Portable `MXFP4` GGUF | 8K (`8,192`) | **48.80** (`48.86`) tok/s | `20.46 / 20.59` | `2,037.4` | `17.61 GiB` | Tier-1 reference |

Same-host cold load (`ttb1`, 8K `--cold --runs 3`, median): `C3-GPTQ-v1` Card File **`startup_ms = 4,458.4 ms`** (`−53.9%` vs portable MXFP4 `9,667.3 ms`), **`cache_loaded_ms = 3,237.4 ms`** (`−44.6%` vs `5,848.7 ms`), **`host_cache_loaded_ms = 11,414.5 ms`** (`−14.6%` vs `13,359.5 ms`); combined `startup_ms + cache_loaded_ms = 7,695.8 ms` vs `15,516.0 ms` (**`2.02×` faster**). Final Epic Tier-2 hard decode targets (`≥ 75 / 68 / 60 tok/s`) are decoupled to `015-QW4-PERF/INTEGRATION`.

### 512K soak, `UD-Q4_K_XL` Card File residency, and Full 500K Long Gate

- **512K 1,000-token decode soak (`beha`, `C3-GPTQ-v1` Card File, `fill-522240`, `--spec 0`):** **PASS** — `10,240/10,240` Hot Experts (`40/40` Fast-path Layers), `0` evictions/promotions/alloc failures, `free_dram = 2.68 GiB` (`2,745.7 MiB`), `52.628 tok/s`.
- **`UD-Q4_K_XL` Card File (`beha`, `--experts bfp4-gptq`, `31.54 GiB`, SHA-256 `c4dce450761a…`):** `ttiom-convert verify` **PASS**; 512K residency **PASS** (`10,240/10,240` Hot Experts, `40/40` Fast-path Layers, `0` evictions, `free_dram = 2.69 GiB`).
- **Full 500K Long Gate (`ttb1`, `--level full --class numeric`, post-fusion MXFP4 baseline `card-primary-switch-baseline-5cb5a168`, strict `2·R` untouched in code):** **PASS** on the user-approved cross-format switch bar (2026-12-25; `23/33` strict): Check A `set` KL `0.9468×`, `spans_all` KL `0.9727×`, `set` PPL `−1.851%`, `spans_all` PPL `−6.348%`, `set`/`spans_all` conf. top-1 `+0.142 / +0.074 pp`, `set` top-1 `−0.601 pp`, `spans_all` top-1 `+0.122 pp`; Check C **`66/72` facts, `15/18` chains** (vs MXFP4 `53/72` facts, `9/18` chains); Check D schema `1.0` (`256k` `+4.839 pp`, `500k` `−4.762 pp`); Check E `3/3` QSA self-check PASS; all 14 jobs ≤ `724.4 s` (budget `1,350 s`).

## Decode baseline (`015-QW4-PERF/REBASELINE`)

Pre-Epic portable-GGUF decode baseline on quiet `ttb1` (`ttiom.qw4` `85a1d0bb`, `ttiom_dirty` false, `tt-metal` `e2c005851b`, `2026-12-17`, 16 cores, `--cap-gib default` ≈ 46.8 GiB, `--cold`, median of 3 runs; Unsloth `UD-Q4_K_XL` 2 shards staged on local NVMe). Full record, counters, stage tables, and opbench parity: `docs/perf/exp/261217-REBASELINE.md` and `docs/PERF.md` § Pre-Epic decode baseline.

| Id | Model / Workload | Context | Prompt | decode tok/s (range) | p50 / p90 ms | prefill tok/s | TTFT | Hot / Host / Offline picks |
|:--|:--|--:|--:|:--|:--|--:|--:|:--|
| **S1** | MXFP4 (`--spec 0`) | 131,072 | 8,192 | **22.64** (22.64–22.64) | 44.16 / 44.20 | 1,853.1 | 4.42 s | 2,703,360 / 0 / 0 (100.0 %) |
| **S2** | MXFP4 (`--spec 0`) | 262,144 | 260,096 | **21.00** (21.00–21.01) | 47.61 / 47.64 | 1,712.4 | 151.89 s | 83,312,640 / 0 / 0 (100.0 %) |
| **S3** | MXFP4 (`--spec 0`) | 524,288 | 522,240 | **19.47** (19.38–19.51) | 51.27 / 51.79 | 1,463.5 | 356.84 s | 167,198,720 / 0 / 0 (100.0 %) |
| **S4** | MXFP4 (`--spec 0`) | 524,288 | 8,192 | **22.66** (22.65–22.66) | 44.13 / 44.17 | 1,850.7 | 4.44 s | 2,703,360 / 0 / 0 (100.0 %) |
| **U1** | Unsloth `UD-Q4_K_XL` (`--spec 0`) | 131,072 | 8,192 | **19.34** (19.07–19.35) | 51.58 / 52.55 | 857.1 | 9.56 s | 1,855,927 / 847,433 / 0 (68.7 / 31.3 / 0 %; dec 91.8 %) |
| **U2** | Unsloth `UD-Q4_K_XL` (`--spec 0`) | 262,144 | 260,096 | **17.95** (17.91–17.99) | 55.57 / 56.55 | 826.7 | 314.59 s | 51,632,931 / 31,679,709 / 0 (62.0 / 38.0 / 0 %; dec 86.0 %) |
| **N1** | Variant C MTP (`--spec 3`) | 131,072 | 8,192 | **37.20** (37.15–37.20) | 0.00 / 68.25 | 1,852.2 | 4.42 s | 2,703,360 / 0 / 0 (100.0 %) |
| **N2 (2S)** | MXFP4 `batch-speed` 2 Sess (`--spec 0`) | 65,536 | 2×4K | **39.07** (38.90–39.30) | 51.01 / 51.98 | — | 1.17 s | 100.0 / 0 / 0 % |
| **N2 (4S)** | MXFP4 `batch-speed` 4 Sess (`--spec 0`) | 32,768 | 4×4K | **65.50** (65.26–66.28) | 61.30 / 61.62 | — | 2.02 s | 100.0 / 0 / 0 % |

- **Per-step counters (`S1–S4`):** `replays` 81.00, `readbacks` 41.00 (`200.0 KiB`), `writes` 93.57–93.75 (`1,290.0 KiB`), `resident_layers` 40.00, `resident_experts` 10,240.
- **512K headroom (`S3`, `S4`):** 0 Cold picks, `resident_experts` 10,240, `device_memory.free_dram` **`3,345.0 MiB` (`3.51 GB`)** contiguous (`7,745.0 MiB` at 128K `S1`, `6,278.4 MiB` at 256K `S2`). Peak RSS `17.8 GiB` (S1/S4), `20.2 GiB` (S2), `23.3 GiB` (S3); `cap_honoured` true and 0 OOM kills on every run.

## Speed by configuration

Clean build `adabe770` (`tt-metal` `e2c005851b`), `2026-12-14`, `context_length=131,072`, `qwen4.kv_format=bfp8_b`, 1 Session, 8,192-token prompt, 256 decode steps, `--cold --runs 3` (median and range of 3 fresh engines, every run ending at `load1 < 16`). KL and top-1 are quoted from § Qwen quality (`EVAL` and `8BIT`) only on the `16 cores, 128 GiB` cells they measured. The gated row is first and bold.

| cores | cap | Host Form | decode tok/s (range) | prefill tok/s | TTFT | KL | top-1 (conf.) | Hot / Host / Offline picks | stall ms/step |
|--:|--:|:--|:--|--:|--:|--:|:--|:--|--:|
| **16** | **160 GiB** | **mxfp4** | **23.44 (23.43–23.45)** | **1,856.0** | **4.43 s** | — | — | **2,703,360 / 0 / 0 (100 %)** | **0.000** |
| 16 | 128 GiB | mxfp4 | 23.44 (23.43–23.44) | 1,856.8 | 4.43 s | 0.1012 | 90.37 % (97.96 %) | 2,703,360 / 0 / 0 (100 %) | 0.000 |
| 8 | 160 GiB | mxfp4 | 23.45 (23.43–23.45) | 1,863.9 | 4.41 s | — | — | 2,703,360 / 0 / 0 (100 %) | 0.000 |
| 8 | 128 GiB | mxfp4 | 23.45 (23.43–23.45) | 1,864.7 | 4.41 s | — | — | 2,703,360 / 0 / 0 (100 %) | 0.000 |
| 16 | 160 GiB | bfp8_b | 20.33 (20.29–20.33) | 1,274.3 | 6.45 s | — | — | 2,405,327 / 298,033 / 0 (89.0 / 11.0 / 0 %) | 0.003 |
| 16 | 128 GiB | bfp8_b | 20.32 (20.30–20.33) | 1,275.3 | 6.44 s | 0.0479 | 93.55 % (98.95 %) | 2,405,295 / 298,065 / 0 (89.0 / 11.0 / 0 %) | 0.003 |
| 8 | 160 GiB | bfp8_b | 20.33 (20.33–20.33) | 1,282.3 | 6.41 s | — | — | 2,405,733 / 297,627 / 0 (89.0 / 11.0 / 0 %) | 0.001 |
| 8 | 128 GiB | bfp8_b | 20.33 (20.33–20.33) | 1,282.3 | 6.41 s | — | — | 2,405,662 / 297,698 / 0 (89.0 / 11.0 / 0 %) | 0.001 |

- **Speed gate:** the gated row meets prefill (`1,856.0 ≥ 1,500 tok/s`) and misses the Epic's `50 tok/s` decode target (`23.44 tok/s`, device-bound: `device_a_ms` 39.91 ms + `device_h_ms` 2.52 ms of 42.72 ms/step, 0 ms Cold); the `50 tok/s` gate was waived for BENCH by user decision (`2026-12-14`).
- **Cap & memory:** peak RSS ≤ 0.262 × cap in every run across all 16 BENCH invocations (no OOM kill, `cap_honoured` true in every run; largest `peak RSS ÷ cap` is `33.58 GiB / 128 GiB = 0.262` in `bfp8_b` 16 cores / 128 GiB; MXFP4 8k cells peak at `17.63–17.71 GiB`).

## Context length

Portable MXFP4 GGUF (`85a1d0bb`, `2026-12-17`, `015-QW4-PERF/REBASELINE`, `ttb1`, `--cap-gib default`, `--spec 0`, `--cold --runs 3`) alongside historical legacy-pack rows (`adabe770`, `2026-12-14`, `--cap-gib 160`, `--runs 3` except filled 512k/1M `single run`). Filled prompts use `context_length − 2,048` tokens (leaving one chunk for decode). Zero Cold picks in every MXFP4 row up to 512k.

| Build / Model | `context_length` | prompt | KV format | decode tok/s (range) | prefill tok/s | TTFT | Hot / Host / Offline picks |
|:--|--:|--:|:--|:--|--:|--:|:--|
| **GGUF `85a1d0bb` (S1)** | 131,072 | 8,192 | bfp8_b | **22.64** (22.64–22.64) | 1,853.1 | 4.42 s | 2,703,360 / 0 / 0 (100.0 %) |
| **GGUF `85a1d0bb` (S4)** | 524,288 | 8,192 | bfp8_b | **22.66** (22.65–22.66) | 1,850.7 | 4.44 s | 2,703,360 / 0 / 0 (100.0 %) |
| **GGUF `85a1d0bb` (S2)** | 262,144 | 260,096 | bfp8_b | **21.00** (21.00–21.01) | 1,712.4 | 151.89 s | 83,312,640 / 0 / 0 (100.0 %) |
| **GGUF `85a1d0bb` (S3)** | 524,288 | 522,240 | bfp8_b | **19.47** (19.38–19.51) | 1,463.5 | 356.84 s | 167,198,720 / 0 / 0 (100.0 %) |
| legacy pack `adabe770` | 131,072 | 8,192 | bfp8_b | 23.44 (23.43–23.45) | 1,856.0 | 4.43 s | 2,703,360 / 0 / 0 (100 %) |
| legacy pack `adabe770` | 262,144 | 8,192 | bfp8_b | 23.44 (23.44–23.45) | 1,859.6 | 4.42 s | 2,703,360 / 0 / 0 (100 %) |
| legacy pack `adabe770` | 524,288 | 8,192 | bfp8_b | 23.44 (23.43–23.45) | 1,854.7 | 4.43 s | 2,703,360 / 0 / 0 (100 %) |
| legacy pack `adabe770` | 1,048,576 | 8,192 | bfp8_b | 23.39 (23.36–23.39) | 1,476.5 | 5.56 s | 2,601,311 / 102,049 / 0 (96.2 / 3.8 / 0 %) |
| legacy pack `adabe770` | 131,072 | 130,048 | bfp8_b | 22.55 (22.54–22.55) | 1,803.2 | 72.13 s | 41,697,280 / 0 / 0 (100 %) |
| legacy pack `adabe770` | 262,144 | 260,096 | bfp8_b | 21.68 (21.67–21.68) | 1,716.1 | 151.57 s | 83,312,640 / 0 / 0 (100 %) |
| legacy pack `adabe770` | 524,288 | 522,240 | bfp8_b | 20.10 (single run) | 1,473.9 | 354.33 s | 167,198,720 / 0 / 0 (100 %) |
| legacy pack `adabe770` | 1,048,576 | 1,046,528 | bfp8_b | 17.54 (single run) | 1,073.5 | 974.85 s | 321,939,308 / 13,031,572 / 0 (96.1 / 3.9 / 0 %) |
| legacy pack `adabe770` | 1,048,576 | 8,192 | bf16 | 23.58 (23.57–23.64) | 1,276.0 | 6.43 s | 1,132,514 / 1,570,846 / 0 (41.9 / 58.1 / 0 %) |

## Other engines on this p150a

| engine | context | prompt | decode tok/s | prefill tok/s | TTFT | formats & notes |
|:--|:--|--:|--:|--:|--:|:--|
| tt-llama.cpp `5c3423ac0` | 8,192 | 8,192 | 20.23 | 515.0 | 15.9 s | MXFP4 native GGUF experts, F16/BF16 KV (2026-12-06, `LLAMACPP-REF`, median of 3) |
| tt-llama.cpp `5c3423ac0` | 131,072 | 131,072 | 2.65 | 282.4 | 464 s | largest measured; 262,144 did not finish in budget (> 54 min for one prefill pass, < 81 tok/s: indexer/top-k fall back to CPU past ~131k) |
| p150-regen (published, not rerun) | 131,072 | 8,192 | 97.7 | 5,586 | — | BFP4 routed & shared experts, BFP8 dense & KV, BFP4 host PLE; bare-metal firmware, MTP off |
| p150-regen (published, not rerun) | 131,072 | 130,816 | 84.6 | 4,076 | 32.1 s | same formats & profile |
| p150-regen (published, not rerun) | 262,144 | 188,485 | 76.6 | 3,903 | — | 262K profile (published, not rerun); BFP4 experts, BFP8 KV |
| p150-regen (published, not rerun) | 262,144 | 244,739 | 74.4 | 3,737 | — | 262K profile (published, not rerun); BFP4 experts, BFP8 KV |

- **tt-llama.cpp build:** `5c3423ac0` (`build_number 12181`) against tt-metal `f0404f1e30` (`gcc-14`, Release, `-DGGML_METALIUM=ON`).
- **tt-llama.cpp GGUF:** `Qwen4-35B-A3B-MXFP4_MOE.gguf` (42.9 GB, converted `bf16 → Q8_0 → MXFP4_MOE`, `token_embd` BF16 on host, `per_layer_token_embd` Q8_0 on host, dense Q8_0 → BFLOAT8_B on device, routed experts native MXFP4 GGUF on device).
- **tt-llama.cpp flags:** `GGML_METALIUM_MXFP4_STORAGE_DTYPE=GGUF`, `llama-bench -ngl 99 -r 3` (`n_batch 2048`, `n_ubatch 512`, 16 threads, mmap; F16/BF16 KV because `-ctk q8_0` fails `SET_ROWS` on the indexer key cache; 131k prefill used `--no-warmup`).
- **Differences from ttiom:** tt-llama.cpp uses F16/BF16 KV with an explicit top-k selection mask over the full cache (CPU indexer fallback past ~131k cells), 512-row micro-batches, host BF16 token embedding, and repeats in one process on random ids (real-text 8k check within 3.4 %); `p150-regen` is bare-metal Blackhole firmware (no TTNN) with BFP4 experts, BFP8 KV, and a 262,144 hard context cap (quoted from `007-QWEN4-35B/research/ref-llamacpp-regen.md` § 4, published, not rerun).

## Qwen quality

Qwen4-35B-A3B's default configuration against the fp32 Teacher (HF transformers) over the 4,995 positions of `data/teacher/qwen4.ids.json` (3,522 confident: Teacher top-1/top-2 margin > 1 nat), each run paired against CEILING's four-part ceiling (the same Teacher at ceiling precision, `$TTIOM_DATA_DIR/teacher-qwen4/ceiling/set`): 64-position blocks, 4,000 resamples, 95 % intervals. Build `cdd1115` (2026-12-11, legacy pack), clean; 16 cores, 128 GiB cap, 1 Session, `context_length` 131,072, `host.form` mxfp4, `qwen4.kv_format` bfp8_b, `qwen4.fp32` hc,qsa,indexer,router (the defaults); current command form: `ttiom-eval quality --model "$TTIOM_MODEL" --cap-gib default --baseline "$TTIOM_DATA_DIR/teacher-qwen4/ceiling/set"`.

| configuration | conf. top-1 | top-1 | KL | KL p99 | Δconf. top-1 vs ceiling | ΔKL vs ceiling |
|:--|:--|--:|--:|--:|:--|:--|
| ceiling (CEILING) | 99.49 % | 94.23 % | 0.0381 | 0.5653 | | |
| `default` | 97.96 % | 90.37 % | 0.1012 | 1.3511 | −1.53 pp [−2.03, −1.06] | +0.0631 [+0.0496, +0.0779] |
| `cpu-repro` (Reproducible Mode, every Routed Expert on the CPU) | 97.76 % | 89.87 % | 0.1008 | 1.3077 | −1.73 pp [−2.28, −1.19] | +0.0627 [+0.0486, +0.0790] |
| `default`, `qwen4.kv_format` bf16 | 97.76 % | 89.71 % | 0.1015 | 1.4287 | −1.73 pp [−2.27, −1.19] | +0.0634 [+0.0483, +0.0802] |
| `default`, `host.form` bfp8_b (the 8-bit expert run; build `87cfcb1`) | 98.95 % | 93.55 % | 0.0479 | 0.8317 | −0.54 pp [−0.99, −0.15] | +0.0098 [+0.0036, +0.0168] |

Per segment (`default`; conf. top-1 / top-1 / KL, ceiling in brackets): code 99.18 / 96.10 % / 0.0322 (100 / 97.80 % / 0.0061), docs 99.04 / 88.69 % / 0.0588 (100 / 92.79 % / 0.0165), english 98.05 / 84.68 % / 0.0951 (100 / 91.79 % / 0.0268), multilingual 98.99 / 94.69 % / 0.0513 (99.87 / 96.90 % / 0.0154), agent 94.81 / 87.69 % / 0.2686 (97.85 / 91.89 % / 0.1258). `cpu-repro`: code 99.18 / 95.80 % / 0.0315, docs 98.85 / 87.79 % / 0.0585, english 98.05 / 84.48 % / 0.0960, multilingual 98.74 / 93.99 % / 0.0507, agent 94.30 / 87.29 % / 0.2671. KL p99 is over the whole set only: `ttiom-quality compare` gives none per segment. Δtop-1 vs the ceiling: `default` −3.86 pp [−4.79, −2.95], `cpu-repro` −4.36 pp [−5.26, −3.50], bf16 KV −4.52 pp [−5.49, −3.60].

- **The quantized target is missed by the mxfp4 default**, narrowly: it asks confident top-1 ≥ ceiling − 1.5 pp and KL ≤ ceiling + 0.06 on the point estimates; `default` misses by 0.03 pp and 0.003 (bf16 KV does not help). The target is not relaxed (user decisions 2026-12-06, 2026-12-11).
- **`host.form` bfp8_b meets the quantized target** (conf. top-1 −0.54 pp, KL +0.0098 against the ceiling's −1.5 pp and +0.06), with every Routed Expert in the BFP8_b pack (`coded-pack-bfp8.gguf`): 7,926 of the 10,240 experts Hot on `bfp8_slot_matmul`, the rest Cold on the BFP8_b CPU kernel; Hot / Host / Offline picks 96.2 / 3.8 / 0 % (1,598,400 routed). Its `cpu-repro` (all Cold): 99.01 % / 93.31 % / 0.0457, −0.48 pp [−0.96, −0.08], +0.0076 [+0.0010, +0.0146]. Paired against the same BFP8_b pack in HF at ceiling precision (`b8-set-ceil`: 98.95 % / 93.13 % / 0.0454), `default` is +0.00 pp [−0.35, +0.34] and +0.0025 [−0.0032, +0.0104]: the device adds nothing measurable. Against the mxfp4 `default`: +0.99 pp [+0.57, +1.43] confident top-1, −0.0533 [−0.0647, −0.0425] KL. Per segment (conf. top-1 / top-1 / KL): code 100 / 97.40 % / 0.0071, docs 100 / 93.39 % / 0.0195, english 99.65 / 89.79 % / 0.0347, multilingual 100 / 97.30 % / 0.0159, agent 95.57 / 89.89 % / 0.1621. `mxfp4` stays the default (no default form chosen yet); peak RSS 33.8 GiB at the 128 GiB cap, ledger ratio 0.998.
- **The miss is the expert quantization's, not the device's.** Paired against the same MXFP4 pack run in HF at ceiling precision (`expert-packs-qwen4/rows/mx-set-ceil`: 97.87 % / 89.69 % / 0.0923), `default` is +0.09 pp [−0.15, +0.33] confident top-1 and +0.0089 [+0.0019, +0.0176] KL.
- Reproducible Mode repeats exactly on Qwen (`ttiom-eval repro`: 3 × 256 tokens, two engines, identical). Speed on this build, not final: prefill 330 tok/s, decode 7.9 tok/s on the 8,192-id prompt (`ttiom-eval speed`; subsequent speed fixes such as `DECODE-MOE-COMPACT` are recorded in `docs/PERF.md` § Decode Hot Experts compact).

## Qwen long-context quality and retrieval

### Long-sample quality

Last 2,048 positions (1,398 confident, Teacher margin > 1 nat) of `long.ids.json` (263,604 tokens; `data/teacher/qwen4-long.json` tail composition: reasoning 95.07 %, tool calls 3.56 %, content 1.27 %, frame 0.10 %) against the fp32 Teacher, paired against CEILING's four-part long-sample ceiling (`$TTIOM_DATA_DIR/teacher-qwen4/ceiling/long`, 64-position blocks, 4,000 resamples, 95 % CI). Run on `ttb1` (2026-12-14, 16 cores, `--cap-gib default` = 46.8 GiB, peak RSS 20.5 GiB, 1 Session, `context_length` 524,288, `host.form` mxfp4, `qwen4.kv_format` bfp8_b, `qwen4.fp32` hc,qsa,indexer,router, `--prefix-prefill`):

```sh
uv run --project python ttiom-eval quality --model "$TTIOM_MODEL" --teacher-set long --last 2048 \
    --configs default --set context_length=524288 --cap-gib default \
    --baseline "$TTIOM_DATA_DIR/teacher-qwen4/ceiling/long" --prefix-prefill --timeout 7200
```

| configuration | L | positions | conf. top-1 | top-1 | KL | KL p99 | Δconf. top-1 vs ceiling | ΔKL vs ceiling |
|:--|--:|--:|--:|--:|--:|--:|:--|:--|
| ceiling (CEILING, `bf16+fp32:hc,qsa,indexer,router`) | — | 2,048 | 100.00 % | 97.51 % | 0.0041 | 0.040 | | |
| `default` (MXFP4, BFP8_b KV, `--prefix-prefill`) | 524,288 | 2,048 | 99.79 % | 93.65 % | 0.02398 | 0.1669 | −0.21 pp [−0.49, +0.00] | +0.0199 [+0.0178, +0.0219] |

- Δtop-1 vs ceiling: −3.86 pp [−5.03, −2.69]; PPL 2.637 (Teacher 2.653). The KL gate (`≤ ceiling + 0.015 = 0.0191`) is missed by +0.0049 on the point estimate; accepted by user decision (2026-12-14) as consistent with MXFP4 expert quantization.

### Planted-fact retrieval

Three unique facts (`build_id`, `metrics_port`, `archive_bucket`) planted in tool results at 2 %, 10 %, and 25 % of the fill target inside chained Open-SWE-Traces coding sessions (`data/teacher/qwen4-retrieval.json`, `ttiom-quality retrieval-sample`), evaluated in Reproducible Mode (`reproducible=true`, greedy, `max_tokens` 8,192) on `ttb1` (`--cap-gib default`, peak RSS 17.7 GiB):

```sh
uv run --project python ttiom-eval retrieval --model "$TTIOM_MODEL" \
    --sample "$TTIOM_DATA_DIR/teacher-qwen4/retrieval/<L>" --cap-gib default --timeout 9000
```

| L | prompt tokens | fill share | facts retrieved (depths) | completion tokens | TTFT (info) |
|--:|--:|--:|:--|--:|--:|
| 524,288 | 498,226 | 95.03 % | 3/3 (2.03 %, 10.02 %, 25.01 %) | 358 | 351.6 s |
| 1,048,576 | 998,410 | 95.22 % | 3/3 (2.39 %, 10.20 %, 25.26 %) | 273 | 915.3 s |

### Long Gate pre-Epic baseline (`015-QW4-PERF/LONG-GATE`)

Recorded on `ttb1` (`ttiom.qw4` `9fc39965225d`, `ttiom_dirty: false`, `tt-metal` `e2c005851b`, primary MXFP4 GGUF `e64ad2bb`, `--spec 0`, 1 Session, greedy, `qwen4.kv_format=bfp8_b`, `--cap-gib default`; manifest `data/longgate/qwen4-baseline.json`, baseline dir `longgate/baseline/9fc39965225d-e64ad2bb`, determinism verified via `--level reduced --class exact`).

#### Depth-span quality (check `a`, vs fp32 Teacher)

| span | positions | confident | conf. top-1 | top-1 | KL | PPL | Teacher PPL |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Teacher `set` | 4,995 | 3,522 | 97.98 % | 89.97 % | 0.10095 | 6.203 | 6.322 |
| `8k` (ending 8,192) | 2,048 | 1,341 | 89.78 % | 75.24 % | 0.38122 | 204.12 | 208.34 |
| `32k` (ending 32,768) | 2,048 | 1,621 | 94.32 % | 89.01 % | 0.29038 | 137.37 | 134.40 |
| `64k` (ending 65,536) | 2,048 | 1,900 | 94.11 % | 91.70 % | 0.54554 | 2,784.27 | 2,546.13 |
| `128k` (ending 131,072) | 2,048 | 1,443 | 99.72 % | 94.09 % | 0.03625 | 3.432 | 3.379 |
| `192k` (ending 196,608) | 2,048 | 1,698 | 94.23 % | 88.48 % | 0.37827 | 429.26 | 380.32 |
| `263k` (ending 263,603) | 2,048 | 1,398 | 99.71 % | 93.95 % | 0.02334 | 2.650 | 2.653 |
| `spans_all` (pooled) | 12,288 | 9,401 | 95.25 % | 88.75 % | 0.27583 | 82.04 | 79.00 |

#### Multi-needle and two-hop retrieval (check `c`, 8 facts + 2 chains, `max_tokens` 8,192)

| depth | seed 1 (facts / chains / toks) | seed 2 (facts / chains / toks) | seed 3 (facts / chains / toks) |
|:--|--:|--:|--:|
| 256K (`262,144`) | 8/8, 2/2 (875) | 8/8, 0/2 (6,023) | 8/8, 2/2 (1,603) |
| 384K (`393,216`) | 5/8, 2/2 (6,156) | 7/8, 0/2 (4,533) | 0/8, 0/2 (8,192, unparsed) |
| 500K (`524,288`) | 8/8, 2/2 (1,273) | 7/8, 2/2 (2,031) | 0/8, 0/2 (8,192, unparsed) |

Total across 9 prompts: 51/72 facts, 10/18 two-hop chains.

#### Agentic replay (check `d`, `opencode` and `omp`)

| depth | harness | cuts | schema valid | tool/arg match | call-token KL vs Teacher |
|:--|:--|--:|--:|--:|--:|
| 256K (`262,144`) | `opencode` | 35 | 100.0 % | 45.71 % | 0.00751 |
| 256K (`262,144`) | `omp` | 27 | 100.0 % | 77.78 % | 0.00405 |
| 256K (`262,144`) | pooled | 62 | 100.0 % | 59.68 % | 0.00646 |
| 500K (`524,288`) | `opencode` | 36 | 100.0 % | 38.89 % | — |
| 500K (`524,288`) | `omp` | 27 | 100.0 % | 70.37 % | — |
| 500K (`524,288`) | pooled | 63 | 100.0 % | 52.38 % | — |

#### Drift calibration `R` / `R_k` (check `b`, `qwen4.kv_format=bf16` vs `bfp8_b` default)

| depth | boundary token | decode tok/s (`bfp8_b`) | `R_k` | `R` | Numeric Budget bound (`2 × R`) |
|:--|--:|--:|--:|--:|--:|
| `128k` | 130,188 | 21.86 | 0.010159 | 0.010159 | — (diagnostic) |
| `256k` | 261,334 | 21.04 | 0.003188 | 0.007169 | 0.014338 |
| `384k` | 392,879 | 20.29 | 0.009228 | 0.009228 | 0.018456 |
| `500k` | 511,866 | 19.50 | 0.006101 | 0.007169 | 0.014338 |

### Long Gate `C3-GPTQ-v1` baseline (`015-QW4-PERF/C3-LONGGATE-256K-NEEDLES`)

Recorded across `ttb1` and `beha` and assembled on `ttb1` (`ttiom.qw4` `6f1eb7b00447`, `ttiom_dirty: false`, `tt-metal` `e2c005851b`, `C3-GPTQ-v1` Card File `725e5543`, `--spec 0`, 1 Session, greedy, `qwen4.kv_format=bfp8_b`, `qwen4.qsa.topk_desc=true`, `--cap-gib default`; manifest `data/longgate/qwen4-c3-gptq-v1-baseline.json`, baseline dir `longgate/baseline/6f1eb7b00447-725e5543` mirrored on `ttb1` and `beha`; portable MXFP4 `data/longgate/qwen4-baseline.json` remains untouched as Tier-1 reference).

#### Depth-span quality (check `a`, vs fp32 Teacher)

| span | positions | confident | conf. top-1 | top-1 | KL | PPL | Teacher PPL |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Teacher `set` | 4,995 | 3,522 | 98.01 % | 89.55 % | 0.09304 | 6.234 | 6.322 |
| `8k` (ending 8,192) | 2,048 | 1,341 | 90.01 % | 76.12 % | 0.37652 | 188.07 | 208.34 |
| `32k` (ending 32,768) | 2,048 | 1,621 | 93.89 % | 88.23 % | 0.28555 | 132.26 | 134.40 |
| `64k` (ending 65,536) | 2,048 | 1,900 | 93.68 % | 91.50 % | 0.53242 | 2,398.43 | 2,546.13 |
| `128k` (ending 131,072) | 2,048 | 1,443 | 99.03 % | 93.31 % | 0.04513 | 3.460 | 3.379 |
| `192k` (ending 196,608) | 2,048 | 1,698 | 93.93 % | 88.09 % | 0.35613 | 404.42 | 380.32 |
| `263k` (ending 263,603) | 2,048 | 1,398 | 99.86 % | 94.04 % | 0.02540 | 2.624 | 2.653 |
| `spans_all` (pooled) | 12,288 | 9,401 | 94.98 % | 88.55 % | 0.27019 | 77.64 | 79.00 |

#### Multi-needle and two-hop retrieval (check `c`, 8 facts + 2 chains, `max_tokens` 8,192)

| depth | seed 1 (facts / chains / toks) | seed 2 (facts / chains / toks) | seed 3 (facts / chains / toks) |
|:--|--:|--:|--:|
| 256K (`262,144`) | 8/8, 2/2 (1,132) | 7/8, 2/2 (1,464) | 8/8, 2/2 (972) |
| 384K (`393,216`) | 8/8, 2/2 (1,019) | 7/8, 2/2 (1,967) | 7/8, 2/2 (1,307) |
| 500K (`524,288`) | 8/8, 0/2 (8,332) | 6/8, 1/2 (4,164) | 7/8, 2/2 (1,778) |

Total across 9 prompts (`qwen4.qsa.topk_desc=true`, `FusedBf16`): **66/72 facts (91.7 %), 15/18 two-hop chains (83.3 %)** (vs opt-in `qwen4.qsa.topk_desc=false` / `QsaTopkOrder::AscendingId` from `012b77b9`: 66/72 facts, **5/18 chains [27.8 %]**).

#### Agentic replay (check `d`, `opencode` and `omp`)

| depth | harness | cuts | schema valid | tool/arg match | call-token KL vs Teacher |
|:--|:--|--:|--:|--:|--:|
| 256K (`262,144`) | `opencode` | 35 | 100.0 % | 48.57 % | 0.00699 |
| 256K (`262,144`) | `omp` | 27 | 100.0 % | 74.07 % | 0.00554 |
| 256K (`262,144`) | pooled | 62 | 100.0 % | 59.68 % | 0.00655 |
| 500K (`524,288`) | `opencode` | 36 | 100.0 % | 38.89 % | — |
| 500K (`524,288`) | `omp` | 27 | 100.0 % | 66.67 % | — |
| 500K (`524,288`) | pooled | 63 | 100.0 % | 50.79 % | — |

#### Drift calibration `R` / `R_k` (check `b`, `qwen4.kv_format=bf16` vs `bfp8_b` default)

| depth | boundary token | decode tok/s (`bfp8_b`) | `R_k` | `R` | Numeric Budget bound (`2 × R`) |
|:--|--:|--:|--:|--:|--:|
| `128k` | 130,188 | 71.11 | 0.001481 | 0.007343 | — (diagnostic) |
| `256k` | 261,334 | 70.23 | 0.003018 | 0.007343 | 0.014686 |
| `384k` | 392,879 | 68.93 | 0.016323 | 0.016323 | 0.032646 |
| `500k` | 511,866 | 67.68 | 0.008550 | 0.008550 | 0.017099 |

## Prompt Cache

Agent harness hit ratios: `docs/PROMPT-CACHE.md` § Tested.

## Server and constrained decoding

Qwen4-35B-A3B (2026-12-11, at SERVING's branch commit `6d1b5d8`, squashed into its merge (Issue 007-QWEN4-35B/QWEN-RUNS/SERVING); with its shipped Usage Profile; `ttiom-eval server-speed --runs 5` and `constrained-speed --runs 3`, Qwen's default sampling, presence 1.5 in chat mode):

- **Server overhead:** decode through `ttiom-server` 7.856 tok/s against 7.843 direct (1.002×); TTFT + 9 ms on a 1,021-token prompt (≈ 5.0 s).
- **Grammar-constrained decoding:** 0.986× for JSON Schema output, 0.959× for tool calls (reasoning, then the calls block, 6 of 6); mask 2.9 ms per row with one Session, 3.9–4.1 ms at 8 and 32. Aggregate decode, unconstrained → constrained: 44.0 → 33.6 tok/s at 8 Sessions, 94.7 → 64.3 at 32.

## Portable GGUF (`012-QW4-PORTABLE-GGUF`)

Single-file `ttiom-convert` `qwen4exp` GGUFs (`mxfp4` M2 GPTQ with Hessians, `q8_0`) and unmodified 2-shard Unsloth `Qwen4-35B-A3B-GGUF` recipes (`UD-Q4_K_XL`, `UD-Q6_K_XL`, `UD-Q8_K_XL`) measured on `ttb1` (`ttiom.qw4` `7a25b4cc`, `tt-metal` `e2c005851b`, `2026-12-15`). Conversion times, startup timings, AVX-512 Promotion throughput, `hostexp_bench` across 16 quant families, and `reader.replica_dirs`: `docs/PERF.md` § Portable GGUF conversion, startup, Promotion, and quant kernels.

### Speed, batch-speed, and quality on `ttb1`

`speed`: 16 cores, 1 Session, `context_length=131,072`, 8,192-token prompt, 256 decode steps, `--cold --runs 3` (`--cap-gib 160` for `mxfp4`, `--cap-gib default` ≈ 46.8 GiB for `q8_0` and Unsloth; Unsloth `--cold` speed/batch-speed staged unmodified on local NVMe to avoid NFS refill overhead). `batch-speed`: `--cold --cap-gib default`, 1 / 8 / 32 Sessions. `quality`: against fp32 Teacher over 4,995 positions (`data/teacher/qwen4.ids.json`), `--cap-gib default` (Unsloth loaded directly from `/nfs/s01`). `repro`: 100 % token-for-token identical on all 5 GGUFs.

| GGUF | `device_form` | decode tok/s (range) | prefill tok/s | batch 1 / 8 / 32 agg. tok/s | `default` KL | `default` conf. top-1 | `cpu-repro` KL | `cpu-repro` conf. top-1 | peak RSS |
|:--|:--|:--|--:|:--|--:|--:|--:|--:|--:|
| `qwen4-35b-a3b-mxfp4.gguf` | `mxfp4` | 22.65 (22.64–22.65) | 1,854.0 | 22.80 / 59.99 / 193.66 | 0.10095 | 97.98 % | 0.09804 | 97.93 % | 17.6 GiB |
| `qwen4-35b-a3b-q8_0.gguf` | `bfp8_b` | 19.64 (19.63–19.64) | 1,048.0 | 19.83 / 66.14 / 192.55 | 0.04230 | 99.40 % | 0.04210 | 99.29 % | 33.5 GiB |
| Unsloth `UD-Q4_K_XL` | `bfp8_b` | 19.43 (19.37–19.44) | 894.7 | 19.75 / 65.76 / 189.23 | 0.06320 | 98.61 % | 0.07132 | 98.72 % | 21.8 GiB |
| Unsloth `UD-Q6_K_XL` | `bfp8_b` | 19.43 (19.42–19.47) | 1,039.6 | 19.76 / 65.84 / 188.31 | 0.04974 | 99.12 % | 0.04862 | 99.06 % | 26.2 GiB |
| Unsloth `UD-Q8_K_XL` | `bfp8_b` | 19.66 (19.61–19.66) | 1,036.8 | 19.81 / 66.30 / 193.75 | 0.04305 | 99.06 % | 0.04321 | 99.03 % | 33.5 GiB |

- **Regression gates (`mxfp4` vs baseline above):** `default` KL `0.10095 ≤ 0.103` and conf. top-1 `97.98 % ≥ 97.7 %` (baseline `0.1012` / `97.96 %`); `repro` 100 % identical; `speed` prefill `1,854.0` (`0.999×`) and decode `22.65` (`0.966× ≥ 0.95×`); `batch-speed` 32 Sessions `193.66` (`1.16×` vs `166.5`). `cap_honoured` true and 0 OOM kills on every run; `mxfp4` Hot share 100.0 % (10,240 slots), `bfp8_b` auto-dispatch Hot share 72.5 % over 8k prefill + decode (91.0–93.8 % decode Hot, 7,432 slots, 0 Offline picks).
- **`q8_0` vs fp32 Teacher:** `0.04230` KL / `99.40 %` conf. top-1 (`ΔKL +0.0042`, `Δconf. top-1 −0.09 pp` vs CEILING), outperforming the legacy `host.form=bfp8_b` baseline (`0.0479` / `98.95 %`).

### `llama.cpp` parity (`beha`, `src.ref/llama.cpp` `1c67757a4`)

Reference logits scored on the exact same GGUF files over `data/teacher/qwen4.ids.json` (`eos=248046`) using an out-of-tree `libllama` driver built from `src.ref/llama.cpp` `1c67757a4` on `beha` (RTX 5090 CUDA `sm_120a`, `-ngl 99 --cpu-moe` for `q8_0` and Unsloth; pure CPU `CUDA_VISIBLE_DEVICES=""` for `mxfp4`, see note below). `ΔKL` is `ttiom KL − llama.cpp KL` (both against fp32 Teacher); `direct conf. top-1` is `ttiom-quality compare` directly against `llama.cpp`'s rows. All 10 configurations pass `|ΔKL| ≤ 0.015` and `direct conf. top-1 ≥ 98.5 %`.

| GGUF | `llama.cpp` KL (vs Teacher) | `llama.cpp` conf. top-1 | `default` ΔKL | `default` direct conf. top-1 | `cpu-repro` ΔKL | `cpu-repro` direct conf. top-1 |
|:--|--:|--:|--:|--:|--:|--:|
| `qwen4-35b-a3b-mxfp4.gguf` (CPU ref) | 0.09531 | 97.87 % | +0.0056 | 98.98 % | +0.0027 | 99.24 % |
| `qwen4-35b-a3b-q8_0.gguf` (CUDA ref) | 0.04158 | 99.35 % | +0.0007 | 99.38 % | +0.0005 | 99.12 % |
| Unsloth `UD-Q4_K_XL` (CUDA ref) | 0.06774 | 98.67 % | −0.0045 | 98.98 % | +0.0036 | 98.92 % |
| Unsloth `UD-Q6_K_XL` (CUDA ref) | 0.05343 | 98.78 % | −0.0037 | 98.71 % | −0.0048 | 98.99 % |
| Unsloth `UD-Q8_K_XL` (CUDA ref) | 0.04584 | 98.98 % | −0.0028 | 98.92 % | −0.0026 | 98.89 % |

- **Note on `llama.cpp` CUDA `MXFP4` (`sm_120a`):** On `qwen4-35b-a3b-mxfp4.gguf`, `src.ref/llama.cpp` `1c67757a4` on RTX 5090 CUDA (`-ngl 99` and `-ngl 99 --cpu-moe`, which places experts in `CUDA_Host` executed by CUDA0) scored KL `0.16305` / conf. top-1 `96.28 %` vs Teacher, whereas pure CPU (`CUDA_VISIBLE_DEVICES=""`, `-ngl 0`, 44 s) on the exact same file scored KL `0.09531` / conf. top-1 `97.87 %`, matching `ttiom.qw4` (`default` `0.10095`, `cpu-repro` `0.09804`).

### Q8_0 code gate and combined portable GGUF traffic (`015-QW4-PERF/WEIGHTS/Q8-GATE`)

Measured `2026-12-24` (`RelWithDebInfo`, `tt-metal` `e2c005851b`, `ttiom.qw4` `1542b7d502b8` / `d72b39b455fd`; `--spec 0`, 1 Session, greedy, `qwen4.kv_format=bfp8_b`, `--cap-gib default`, `--cores 16`, manifest `data/longgate/qwen4.json` SHA-256 `5aada68740eb89e4146ab65eb71ea0d2a4b96e2d8eb06157f9876a4adac37979`). Isolated Q8 comparisons disable `qwen4.dense_auto_bfp8`, `qwen4.dense_lossy`, `qwen4.dense_lossy_fidelity`, and `qwen4.head.shortlist_rescore`; shards staged verbatim on NVMe (`ttb1` for `UD-Q4_K_XL` and `UD-Q8_K_XL`, `beha` for both arms of `ggml-org Q8_0`; primary `/v/data1/ttiom/longgate/baseline/` untouched).

**Default decision: `qwen4.dense_q8_codes` stays `false` (opt-in).** All three real-GGUF FP32 oracle shapes pass `|Δ| ≤ γ_K Σ|d·q·x|` (`failures == 0`, worst `max_ratio = 7.35e-6`), and Teacher KL against each file's BF16 upload has `0` inside its paired 95% CI on all three files (`set`, `spans_all`, `8k`, `263k`). However, current Q8 kernel throughput (`23–40 GB/s`) caused `reduced-needles-agent` to exceed the 22.5-min (`1,350 s`) Long Gate job limit (`exit 124`) on both `UD-Q4_K_XL` and `ggml-org Q8_0`, and `UD-Q8_K_XL` missed 2 baseline needles at 256K (`reordered.c.needles_256k_s1 = 2`). Explicit `=true`/`=false` overrides remain supported.

#### FP32 oracle bound ratios (`ttb1`, real GGUF weights, BF16 activations)

| Op shape | File | `(K×N)` | `failures` | Worst `max_ratio` (`|Δ| / γ_K Σ|d·q·x|`) | `max_abs` |
|:--|:--|:--|--:|--:|--:|
| GDN `qkv` (`layers.0.linear_attn.in_proj_qkv.weight`) | `UD-Q4_K_XL` | `2048×8192` | `0` | `5.58908e-06` | `4.17233e-07` |
| GDN `z` (`layers.0.linear_attn.in_proj_z.weight`) | `UD-Q4_K_XL` | `2048×4096` | `0` | `5.83064e-06` | `5.96046e-07` |
| LM head (`output.weight`) | `Q8_0` | `2048×248320` | `0` | `5.07005e-06` | `2.98023e-07` |
| GR (`blk.0.hc_attn_up.weight`) | `UD-Q4_K_XL` / `ggml-org Q8_0` | `256×8192` | `0` | `7.35351e-06` | `2.38419e-07` |

#### Same-file BF16 vs Q8_0 comparisons & reduced Reordered Long Gate

- **Shard SHA-256s:** `UD-Q4_K_XL` (`c70ce391…`, `419b9385…`), `UD-Q8_K_XL` (`fd55f4db…`, `537fac73…`), `ggml-org Q8_0` (`b03df4ac…`, `3c440901…`, `1711040e…`).
- **Paired `dense_plan` digests (`off` → `on`) & bitwise `off` vs legacy `score` parity (7/7 score events):**
  - `UD-Q4_K_XL` (`412` Q8 matrices): `b8191c5affe0ee0ba8ae08a51963b822` → `afc3a009c56876efd9dc10e93b1a6097` (bitwise `True`)
  - `UD-Q8_K_XL` (`83` Q8 matrices): `b8191c5affe0ee0ba8ae08a51963b822` → `0fc921239708ef521570732ff301d859` (bitwise `True`)
  - `ggml-org Q8_0` (`331` Q8 matrices): `3ae2d6e65b3fa7d1f67f2db9a2e960c4` → `3960e4050b69b670e8f4221db5329775` (bitwise `True`)
- **Evidence paths:** `ttb1:/v/data1/ttiom/eval/q8-gate-r1/{ud-q4-k-xl-off,ud-q4-k-xl-on,ud-q4-k-xl-on-abe,ud-q8-k-xl-off,ud-q8-k-xl-on,sync8k-ud-q4-*,opbench.txt,primary-512k.log}`, `beha:/v/data1/ttiom/eval/q8-gate-r1/{ggml-org-q8-0-off,ggml-org-q8-0-on,ggml-org-q8-0-on-abe}`.

| File (host) | `8k` ΔKL [95% CI] | `263k` ΔKL [95% CI] | `set` ΔKL [95% CI] | `256k` drift KL (`2×R`) | Reduced Reordered status |
|:--|:--|:--|:--|:--:|:--|
| `UD-Q4_K_XL` (`ttb1`) | `+0.00354 [−0.01955, +0.02958]` | `−0.00021 [−0.00130, +0.00079]` | `−0.00225 [−0.00703, +0.00317]` | `0.00233` (`≤ 0.04104`) | `a,b,e` **9/9 PASS** (`128k`/`256k` QSA pass; `256k` first diff tok 48 margin `0.1649`); `reduced-needles-agent` **exit 124** (1,350 s) |
| `UD-Q8_K_XL` (`ttb1`) | `−0.00791 [−0.02702, +0.01084]` | `+0.00034 [−0.00030, +0.00100]` | `−0.00674 [−0.01767, +0.00255]` | `0.00228` (`R` uncal.) | **11/13 PASS** (`500k` smoke `0` missed, `256k` agent `100%` / `0.0 pp`, QSA pass); `256k` needles missed 2; `full-drift-cal-bf16` exceeded 46.8 GiB cap |
| `ggml-org Q8_0` (`beha`) | `+0.00565 [−0.01522, +0.02594]` | `+0.00013 [−0.00047, +0.00077]` | `+0.00320 [−0.00035, +0.00767]` | `0.00208` (`≤ 0.01610`) | `a,b,e` **9/9 PASS** (`128k`/`256k` QSA pass; `256k` first diff tok 91 margin `0.0232`); `reduced-needles-agent` **exit 124** (1,350 s) |

#### Combined `UD-Q4_K_XL` traffic (`dense_q8_codes=true` + `dense_auto_bfp8=true`), `opbench` & 8K stage timings

- **Backbone useful dense traffic (`device_memory.dense_plan`, digest `5c2d0dc8e6ffdea44fea43dfd8dc5394`):** **`2,627.79 MB/token`** (target `2,621 MB/token ± 3%` = `[2,542.4, 2,699.6] MB/token`, down `−2,005.80 MB/token` / `−43.3%` from `4,633.59 MB/token` BF16; `weights` DRAM `4,636.3 → 2,664.6 MiB`). Padding: `+83.44 MB` tile, `+0.21 MB` chunk, `+10.60 MB` bank (`2,722.05 MB` total padded; `0` extra reads; protected `router`/`engram`/`qsa_indexer`/`gdn_ab`/`conv`/`norm` stay `bf16` = `121.58 MB` useful / `190.02 MB` padded).
- **Per-family useful MB (combined):** `gdn_qkv` `566.23` (`q8`), `lm_head` `540.34` (`bfp8_b`), `gr_hc` `385.16` (`q8`, `405.80` padded), `gdn_out` `283.12` (`q8`), `gdn_z` `283.12` (`q8`), `qsa_q` `188.74` (`q8`), `shared` `141.56` (`q8`), `qsa_o` `94.37` (`q8`), `qsa_k` `11.80` (`q8`), `qsa_v` `11.80` (`q8`), protected `121.58` (`bf16`).
- **Rotating `opbench` (`ttb1`, BF16 → Q8_0 HiFi4):** `gdn_proj` `115.7 → 818.7 µs` (`34.9 GB/s`), `head_topk` `2,065.0 → 17,182.5 µs` (`33.3 GB/s`), `qsa_proj` `86.2 → 612.4 µs` (`39.8 GB/s`), `gr_down` `15.4 → 105.6 µs` (`25.1 GB/s`), `gr_up_mix` `15.5 → 93.0 µs` (`25.4 GB/s`); standalone `q8_code_matmul` `23.3–36.5 GB/s`.
- **8K `perf.sync_segments=true` (`UD-Q4_K_XL`):** BF16 `26.79 tok/s` (`device_a 19.537 ms, device_b 13.914 ms, device_h 2.326 ms, total 37.324 ms`) → Q8 only `9.84 tok/s` (`77.465 / 20.202 / 2.478 / 101.593 ms`) → Combined `9.74 tok/s` (`78.241 / 20.544 / 2.124 / 102.664 ms`).
- **Primary 512K residency (`ttb1`, `qwen4-35b-a3b-mxfp4.gguf`, `context_length=524288`, `bfp8_b` KV, default config):** **`10,240` experts resident** (`failed=0`), `weights = 4,530.0 MiB` (`≤ 4,820 MiB`), `free_dram = largest_free_dram_block = 2,811.0 MiB`.

### Portable GGUF dense sweep, six-file matrix, and 512K soak (`015-QW4-PERF/WEIGHTS/WEIGHTS-SWEEP`)

Measured `2026-12-24` (`RelWithDebInfo`, `tt-metal` `e2c005851b`, `main@b8528b4d` / `WEIGHTS-SWEEP` vs pre-WEIGHTS `before` `f2f2a055` = `b8c94633^`, parent of `DENSE-PLAN`; `--spec 0`, 1 Session, greedy, `qwen4.kv_format=bfp8_b`, `--cap-gib default`, `--cores 16`). The `weights-sweep-r1` measurement campaign ran on the pre-`ENGRAM-WIRE` branch baseline (`810` backbone matrices, separate `ple.key_proj`/`ple.value_proj`); rebasing onto `main@b8528b4d` (`ENGRAM-WIRE`, `qwen4.engram_fused=true` default) fuses `ple.key_proj` + `ple.value_proj` into `ple.kv_proj` (`809` backbone matrices, primary default digest `4427788f1e7e9022cce21fdbabe671ef`, identical `4,633.59 MB` useful / `4,748.81 MB` padded / `4,530.0 MiB` `weights`).
- **Host conditions & artifact locations:**
  - `ttb1` (`AMD Ryzen 9 9950X` 16c, `60.4 GiB`, PCIe Gen4 x4, Host Cache locked; `abba-8k` `load1 0.25–1.61`; `speed-8k-primary` `load1 0.36→8.38`, `io full avg60 4.27→8.33`, NVMe `49–50 °C`, cold cache): paired `before`/`after` comparisons, primary speed/crossover, bitwise parity, `dense_reordered` gate, startup, and 512K soak in `ttb1:/v/data1/ttiom/eval/weights-sweep-r1/`.
  - `beha` (`AMD Ryzen 9 9950X` 16c, `186 GiB`, GGUF shards staged verbatim on NVMe): independent six-file 8K decode + paired Teacher KL (`all-off` vs `default`, both arms on the same host) in `beha:/v/data1/ttiom/eval/weights-sweep-r1/`.

#### Default toggles, bitwise parity, and `qwen4.dense_reordered` gate

- **Active defaults:** `qwen4.dense_stream=true`, `qwen4.dense_reordered=false`, `qwen4.dense_auto_bfp8=true`, `qwen4.dense_q8_codes=false`, `qwen4.dense_lossy=""`, `qwen4.dense_lossy_fidelity=""` (both BF16 opt-in full Long Gate reports linked in `docs/perf/exp/261223-LOSSY-DENSE.md`).
- **Bitwise parity (`ttb1`, `reproducible=true`):**
  - `weights-sweep-r1/parity/` (`before` `f2f2a055` vs matched legacy non-WEIGHTS config `qsa.fused=false, router.fused=false, shared_expert.layout=off, moe.fast_path=false`, 64-token `score` `s1` + `placement.trace`): matched **`63/63` raw score logits** and **`160/160` non-tick trace expert-pick records** bitwise for both `dense_stream=false` and Exact streaming (`dense_stream=true, dense_reordered=false`).
  - Live `HEAD` parity (`ttb1`, `reproducible=true, moe.reproducible_tier=host, moe.host_fill=false`, 64-token `score` + 16-token greedy `generate` + `placement.trace`): `dense_stream=false` vs Exact streaming (`dense_stream=true, dense_reordered=false`) matched **`63/63` raw score logits**, **`16/16` generated tokens**, and **`800/800` non-tick trace expert-pick records** bitwise.
- **Reduced Reordered Long Gate for `qwen4.dense_reordered=true` (`ttb1`, baseline `9fc39965225d-e64ad2bb`, manifest `5aada687…`, `lg-reordered/`):** **12/13 passed, 1 failed (`verdict: fail`)** — `reduced-long` (8K/263K/set CIs, 256K drift KL, 128K/256K QSA) and `reduced-needles-agent` (256K needles & agentic) passed, while `smoke-needles-500k` failed (`reordered.c.smoke_500k_needles = 1` vs `== 0`). Per `WEIGHTS/plan.md` Q2, `qwen4.dense_reordered` stays `false` by default (keeping `ple.kv_proj`/`ple.k`/`ple.v` `Interleaved` by default) and remains opt-in.

#### Primary speed, 3-round 8K A/B crossover, non-regression, and startup (`ttb1`)

| Workload / Check | `before` (`f2f2a055`) | `after` (`weights-sweep-r1`) | Delta / Ratio | Gate |
|:--|:--|--:|--:|:--|
| Primary 8K `--spec 0` (`speed-8k-primary`, 3 cold runs) | 35.13 tok/s (`abba` A) | **47.56 tok/s** (p50 `20.99 ms`, p90 `21.13 ms`, 100 % Hot) | **+35.46 %** (`noise 0.06 %`) | **PASS** (beyond noise; 2.10× REBASELINE `22.64`) |
| Primary 8K prefill (`abba-8k`, 3 rounds × 4 runs) | 2,025.6 tok/s | **2,051.5 tok/s** (`TTFT 4.00 s`) | **+1.29 %** (`noise 0.46 %`) | **PASS** (≥ −2 %) |
| Primary 256K `--spec 0` (`speed-256k-primary`, 3 cold runs) | — (REBASELINE `21.00`) | **45.16 tok/s** (p50 `22.12 ms`, prefill `1,855.5 tok/s`, 100 % Hot) | 2.15× REBASELINE | Recorded |
| Primary 500K `--spec 0` (`speed-500k-primary`, cold) | — (REBASELINE `19.47`) | **44.63 tok/s** (p50 `22.38 ms`, prefill `1,572.8 tok/s`, 100 % Hot) | 2.29× REBASELINE | Recorded |
| Non-regression: `--spec 3` (Variant C MTP, 8K) | 52.61 tok/s (prefill `2,011.2`) | **61.81 tok/s** (prefill `2,048.6`) | **+17.49 %** (prefill `+1.86 %`) | **PASS** (≥ −2 %) |
| Non-regression: `batch-speed` 2 Sessions (`--spec 0`) | 62.72 tok/s (`TTFT 1.0 s`) | **81.47 tok/s** (`TTFT 1.0 s`) | **+29.89 %** | **PASS** (≥ −2 %) |
| Non-regression: `batch-speed` 4 Sessions (`--spec 0`) | 95.78 tok/s (`TTFT 1.8 s`) | **117.56 tok/s** (`TTFT 1.7 s`) | **+22.74 %** (`TTFT −5.6 %`) | **PASS** (≥ −2 %) |
| Startup load time: Primary MXFP4 (`abba-8k`, 6 runs/arm) | 8,614.4 ms | **8,860.2 ms** | **1.029×** | **PASS** (≤ 1.10×) |
| Startup load time: `UD-Q4_K_XL` (NVMe staged) | 11,442.7 ms | **10,917.8 ms** | **0.954×** | **PASS** (≤ 1.10×) |

#### 512K primary 1,000-token residency soak (`ttb1`, `soak-512k/`)

`context_length=524,288`, `fill-522240.prompt.json`, `max_tokens=1,000`, `qwen4.kv_format=bfp8_b`, `spec=0`:
- **Residency & memory:** `cache_slots = resident_experts = 10,240`, `weights = 4,530.0 MiB` (`4,750,082,048 B ≤ 4,820 MiB`), `free_dram = largest_free_dram_block = 2,809.5 MiB` (`2,945,941,504 B`), `kv = 5,680.9 MiB`, host `memory_ledger.cap = 50,251,243,520 B` (`47,923.3 MiB` / `46.80 GiB`, `cap_source=mem_available`).
- **Stability:** `1,000` decode tokens completed (`finish_reason=length`, `44.66 tok/s`), **`0` placement changes** (after the one-time `10,240`-expert fill during prefill; `decode.ssd_promotion_bytes=0`, `decode.host_picks=0`, `decode.offline_picks=0`), **`0` evictions**, **`0` allocation/promotion failures** (`weights_sweep.check_soak`: 5/5 PASS).

#### Six-file 8K decode, dense plans, byte targets, and paired Teacher KL (`beha`)

All six files loaded and decoded 256 tokens at 8K (`beha`, shards staged verbatim on NVMe; `UD-Q4_K_XL` also ran 256K: `prefill 852.9 tok/s`, `decode 27.32 tok/s` vs REBASELINE `17.95 tok/s`). Paired Teacher KL compares `default` (`dense_stream=true, dense_auto_bfp8=true`) against `all-off` (`dense_stream=false, dense_auto_bfp8=false`) over 4,995 positions (64-token blocks, 4,000 bootstrap resamples, 95 % CI). Per-family useful vs padded byte breakdowns for every plan are tabulated in `docs/formats.md` § Dense weight upload policy (digests below are `engram_fused=false` `810`-matrix campaign digests; `HEAD` default `engram_fused=true` yields `809` backbone matrices with primary digest `4427788f1e7e9022cce21fdbabe671ef` and identical byte totals):

| File (shard 1 SHA-256 prefix) | 8K decode `def` (tok/s) | Campaign digest (`useful` / `padded` MB/tok) | `all-off` KL | `default` KL | Paired ΔKL [95 % CI] | Paired Δconf. top-1 [95 % CI] |
|:--|:--|--:|--:|--:|:--|:--|
| Primary MXFP4 (`e64ad2bb`) | 47.56 (`ttb1`) | `3ae2d6e6…` (`4,633.59` / `4,748.81`) | 0.09718 | 0.09718 | `+0.00000 [+0.00000, +0.00000]` | `+0.00 pp [+0.00, +0.00]` |
| `UD-Q4_K_XL` (`c70ce391`) | 28.02 | `9eac8d27…` (**`4,156.81`** / `4,267.12`) | 0.06889 | 0.06919 | `+0.00030 [−0.00577, +0.00631]` | `−0.06 pp [−0.44, +0.34]` |
| `UD-IQ4_XS` (`513d029c`) | 28.62 | `0f852739…` (**`3,291.74`** / `3,402.05`) | 0.08204 | 0.08489 | `+0.00284 [−0.00282, +0.00930]` | `+0.11 pp [−0.27, +0.52]` |
| `UD-Q6_K_XL` (`078773c0`) | 27.69 | `b8191c5a…` (`4,633.59` / `4,748.81`) | 0.05094 | 0.04677 | `−0.00416 [−0.00829, −0.00036]` | `+0.00 pp [−0.40, +0.37]` |
| `UD-Q8_K_XL` (`fd55f4db`) | 27.92 | `b8191c5a…` (`4,633.59` / `4,748.81`) | 0.04236 | 0.04457 | `+0.00221 [−0.00025, +0.00509]` | `−0.09 pp [−0.36, +0.17]` |
| `ggml-org Q8_0` (`b03df4ac`) | 27.95 | `3ae2d6e6…` (`4,633.59` / `4,748.81`) | 0.05104 | 0.05092 | `−0.00011 [−0.00409, +0.00355]` | `−0.09 pp [−0.29, +0.11]` |

- **Byte targets (`weights_sweep.check_byte_targets`, 3/3 PASS):** `AUTO-BFP8` saves **`476.77 MB/tok`** on `UD-Q4_K_XL` (`−0.05 %` vs `477 ± 2 %`) and **`1,341.85 MB/tok`** on `UD-IQ4_XS` (`−0.01 %` vs `1,342 ± 2 %`); combined `dense_q8_codes=true + dense_auto_bfp8=true` on `UD-Q4_K_XL` uses **`2,627.79 MB/tok`** (`+0.26 %` vs `2,621 ± 3 %`, digest `5c2d0dc8e6ffdea44fea43dfd8dc5394`).
- **Quality gate:** zero deterioration beyond 95 % CI on all six files (`UD-Q6_K_XL` improves KL by `−0.00416`).

#### Exact commands (`weights-sweep-r1`)

```sh
# 1. Repeatable combined runner, dense_plan dumper, and bundle verifier:
uv run --project python python -m ttiom.perf.weights_sweep \
  --model "$TTIOM_MODEL" --before-bin /v/data1/tmp/ws-before-f2f2a055/build/ttiom \
  --fill-256k /v/data1/ttiom/eval/fills/fill-260096.prompt.json \
  --fill-512k /v/data1/ttiom/eval/fills/fill-522240.prompt.json \
  --out /v/data1/ttiom/eval/weights-sweep-r1
uv run --project python python -m ttiom.perf.weights_sweep --dump-plan <engine.stderr.jsonl>
uv run --project python python -m ttiom.perf.weights_sweep --check <bundle-dir>

# 2. 3-round 8K A/B crossover, 8K/256K/500K speed, --spec 3, and 2S/4S batch-speed (ttb1):
uv run --project python ttiom-eval abba --kind speed --model "$TTIOM_MODEL" --spec 0 --cold \
  --rounds 3 --cores 16 --cap-gib default --a-engine "$BEFORE_BIN" --b-engine build/ttiom \
  --timeout 1350 --out "$OUT/abba-8k"
uv run --project python ttiom-eval speed --model "$TTIOM_MODEL" --spec 0 --cold --runs 3 \
  --cores 16 --cap-gib default --timeout 1350 --out "$OUT/speed-8k-primary"
uv run --project python ttiom-eval speed --model "$TTIOM_MODEL" --spec 0 --cold --runs 3 \
  --cores 16 --cap-gib default --set context_length=262144 --ids "$FILL_256K" --timeout 1350 --out "$OUT/speed-256k-primary"
uv run --project python ttiom-eval speed --model "$TTIOM_MODEL" --spec 0 --cold --runs 3 \
  --cores 16 --cap-gib default --set context_length=524288 --ids "$FILL_512K" --timeout 1350 --out "$OUT/speed-500k-primary"
uv run --project python ttiom-eval speed --model "$TTIOM_MTP_MODEL" --spec 3 --cold --runs 3 \
  --cores 16 --cap-gib default --timeout 1350 --out "$OUT/nonreg-spec3-after"
uv run --project python ttiom-eval batch-speed --model "$TTIOM_MODEL" --spec 0 --sessions 2,4 \
  --cores 16 --cap-gib default --timeout 1350 --out "$OUT/nonreg-batch-after"

# 3. Reduced Reordered Long Gate (ttb1):
uv run --project python ttiom-eval longgate --level reduced --class reordered \
  --model "$TTIOM_MODEL" --set qwen4.dense_reordered=true --out "$OUT/lg-reordered"

# 4. 512K 1,000-token residency soak (ttb1):
scripts/device-run --device --ram --timeout 1350 -- build/ttiom --model "$TTIOM_MODEL" \
  --set context_length=524288 --set qwen4.kv_format=bfp8_b --set spec=0 \
  --set placement.profile.shipped_only=true --set prompt_cache.host.mib=0 \
  < "$SOAK_512K_REQ" > "$OUT/soak-512k/engine.stdout.jsonl" 2> "$OUT/soak-512k/engine.stderr.jsonl"

# 5. Six-file paired Teacher KL (beha; default vs all-off against teacher-qwen4/set):
uv run --project python ttiom-eval quality --model "$MODEL" --configs default --teacher-set set \
  --out "$OUT/qual-<tag>-def"
uv run --project python ttiom-eval quality --model "$MODEL" --configs default --teacher-set set \
  --set qwen4.dense_stream=false --set qwen4.dense_auto_bfp8=false --out "$OUT/qual-<tag>-off"
uv run --project python python -c 'import sys; from ttiom.quality.paired import pair; from ttiom.quality.rows import read_rows; print(pair(read_rows(sys.argv[1]), read_rows(sys.argv[2]), read_rows(sys.argv[3])))' \
  /v/data1/ttiom/teacher-qwen4/set/teacher.tsv "$OUT/qual-<tag>-def/default/run.tsv" "$OUT/qual-<tag>-off/default/run.tsv"

# 6. Bitwise parity (ttb1, reproducible=true, 64-token score + 16-token greedy + placement.trace):
scripts/device-run --device --ram --timeout 600 -- build/ttiom --model "$TTIOM_MODEL" \
  --set reproducible=true --set moe.reproducible_tier=host --set moe.host_fill=false \
  --set placement.trace="$OUT/parity/trace.jsonl" --set qwen4.dense_stream=false < "$PARITY_REQ"
```

## Speculative decoding (`014-QW4-MTP`, `--spec 3`)

Measured on quiet `ttb1` (2026-12-16, clean RelWithDebInfo build `37a0a007`, `tt-metal` `e2c005851b`, `--cap-gib default` ≈ 46.8 GiB, `qwen4.drafter.head_vocab=98304`, flat `hnorm`, `spec_grammar_spans=draft`; full method, quality/identity gates, A/Bs, and default decision in `docs/PERF.md` § Speculative decoding).

### Speed (`--spec 3` vs `--spec 0`, Variant C `qwen4-35b-a3b-mxfp4-mtp.gguf`)

Paired 3-round `ttiom-eval abba --cold --a spec=0 --b spec=3` (12 fresh engines per row, 100 % Hot, 0 ms stall):

| Scenario | Metric | `--spec 0` (median) | `--spec 3` (median) | Ratio (`1 + gain`) | Noise | Target |
|:--|:--|--:|--:|--:|--:|--:|
| 1 Session, 8,192 prompt | `decode_tok_s_rate` | 22.65 tok/s | **37.15 tok/s** | **1.634×** (`+63.36 %`) | 1.15 % | ≥ 1.45× |
| 1 Session, 130,048 prompt | `decode_tok_s_rate` | 21.82 tok/s | **34.30 tok/s** | **1.570×** (`+57.03 %`) | 0.19 % | ≥ 1.40× |
| 2 Sessions, `batch-speed` | `aggregate_tok_s` | 39.30 tok/s | **68.50 tok/s** | **1.760×** (`+75.95 %`) | 1.40 % | ≥ 1.30× |
| 4 Sessions, `batch-speed` | `aggregate_tok_s` | 65.58 tok/s | **99.30 tok/s** | **1.514×** (`+51.44 %`) | 1.38 % | ≥ 1.15× |

Pre-Epic (`ef463b16`, `012-QW4-PORTABLE-GGUF/E2E-BENCH`) vs `--spec 0` on `37a0a007`: 1-Session 8k decode `+0.07 %` (22.65 vs 22.61 tok/s), prefill `+0.18 %` (1,856.4 vs 1,852.9 tok/s), 32-Session `batch-speed` `+27.78 %` (247.6 vs 193.9 tok/s, from wide compact MoE).

### Acceptance by model variant (`spec-identity --spec 3 --modes greedy --contexts 8192,32768`)

| Variant | Model / Drafter | Verdict (8k, 32k) | Accepted / Drafted | Acceptance per position | Mean Accepted Length |
|:--|:--|:--|--:|:--|--:|
| **C** | `qwen4-35b-a3b-mxfp4-mtp.gguf` (`mxfp4`) | **2/2 IDENTICAL** | 629 / 1,171 (53.7 %) | 86.5 %, 53.3 %, 21.1 % | **2.60** |
| **D** | `qwen4-35b-a3b-mxfp4.gguf` + `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`mxfp4`) | **2/2 IDENTICAL** | 623 / 1,189 (52.4 %) | 85.4 %, 53.0 %, 18.5 % | **2.57** |
| **U** | Unsloth `UD-Q8_K_XL` (`bfp8_b`, over NFS) | **2/2 IDENTICAL** | 612 / 1,226 (49.9 %) | 81.4 %, 51.6 %, 16.7 % | **2.50** |

## Running benchmarks

`ttiom-eval` runs the engine on a portable `qwen4exp` GGUF (`--model <path.gguf>`) and writes a report, selecting the speed prompts, Teacher sets, and chat prompts from Qwen4's model data (`python/src/ttiom/models.py`). Build the engine from a clean tree first, so the report's `ttiom_dirty` is false; pass `--model "$TTIOM_MODEL"` when `TTIOM_MODEL` points elsewhere, and run on a quiet machine:

```sh
# Run on ttb1 via cswremote (sources ~/.cswtmp/remote-run/env.sh automatically):
export TTIOM_MODEL=/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf
cmake --build build --target ttiom
uv run --project python ttiom-eval speed --model "$TTIOM_MODEL" --spec 0 --cold --runs 3 --cores 16 --cap-gib default --timeout 1350
uv run --project python ttiom-eval speed --model "$TTIOM_MODEL" --spec 0 --cold --runs 3 --cores 16 --cap-gib default --set context_length=262144 --ids "$TTIOM_DATA_DIR/eval/fills/fill-260096.prompt.json" --timeout 1350
uv run --project python ttiom-eval quality --model "$TTIOM_MODEL" --timeout 3600            # KL, top-1 and perplexity against the Teacher
uv run --project python ttiom-eval repro --model "$TTIOM_MODEL" --timeout 1350              # Reproducible Mode gives the same tokens
uv run --project python ttiom-eval batch-speed --model "$TTIOM_MODEL" --spec 0 --timeout 3600  # 1, 2, 4, 8 and 32 concurrent requests
uv run --project python ttiom-eval batch-quality --model "$TTIOM_MODEL" --timeout 3600      # quality at sessions=1 and at 32, idle and loaded
uv run --project python ttiom-eval spec-identity --model "$TTIOM_MODEL" --spec 3 --timeout 7200  # token-for-token check of --spec K vs 0
```

Each engine run is its own `scripts/device-run --device --ram` job, which the tool starts. `quality` and `repro` run two engines each. The ctest entries `batch_bench` and `batch_quality` (label `model`) run the batch commands under `scripts/device-run`.

| Option | Effect |
|:--|:--|
| `--out DIR` | the report directory |
| `--set K=V` | an engine key for every run, repeatable |
| `--spec K` | Draft Length (`--set spec=K`, after every `--set`; default 3 on `spec-identity`) |
| `--drafter FILE` | the Drafter layer's GGUF passed as `--drafter FILE` to every engine |
| `--runs N` | `speed`: N fresh engines, the results their median |
| `--timeout S` | per engine job; lock waits come on top |
| `--cold` | wait for a quiet machine and drop the model file from the page cache before each engine |
| `--cap-gib N\|default` | run each engine under that memory cap, in a cgroup (`default` resolves to `min(RLIMIT_MEMLOCK, MemAvailable - 8 GiB)`, ≤ 56 GiB on `ttb1`) |
| `--cores 8\|16` | 8 pins the engine to the first 8 cores of CPU 0's L3 |
| `--configs`, `--sessions` | `quality`: the configurations (`default`, `cpu-repro`); `batch-speed`: a subset of 1, 2, 4, 8, 32 (capped at ⌊32/(K+1)⌋ under `--spec K`) |
| `--teacher-set NAME` | `quality`, `batch-quality`, `spec-identity`: the Teacher set (default `set`, or `long` for `spec-identity`) |

The speed prompts are committed in `python/src/ttiom/eval/data/qwen4/`; `uv run --project python ttiom-quality speed-ids --model qwen4 [--prompt-tokens 32768]` rewrites an ids file from its text.

More commands: `matrix` (cores × cap × Host Form, resumable, `--dry-run`), `abba` (paired comparison of two settings or builds), `retrieval` (planted-fact retrieval at 512k/1M in Reproducible Mode), `cache-restore`, `server-speed`, `constrained-speed`, `drift`, `spec-identity` (token-for-token speculation check with top-2 margins on divergences); `ttiom-eval <command> --help`, and `docs/PERF.md` for the method. Exit 0: the tool completed, whatever the numbers; 1: a tool or engine failure; 2: a usage error.

Every report goes to `$TTIOM_DATA_DIR/eval/<YYYYMMDD-HHMMSS>-<kind>/` (or `--out`): `summary.json` and `summary.md`, each configuration's engine events, and a line in `$TTIOM_DATA_DIR/eval/history.jsonl`. `host.memlock_ok` is false when a run had `memory.lock_host_variants` off; where the machine has swap that can change its speed. For a long run turn off systemd-oomd (`docs/SETUP.md`).
