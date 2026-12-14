# Benchmarks

Measured results of the Qwen4-35B-A3B engine and how to reproduce them. How to read the tools' output in detail, and the studies behind the defaults: `docs/PERF.md`. Why the numbers are what they are: `docs/EXPERT-PLACEMENT.md`.

## Setup

- Host: AMD Ryzen 9 9950X (16 cores), no swap, one Blackhole p150a on PCIe 4.0 x4, the Model Directory on NVMe SSD.
- Memory caps (`memory.cap_mib`) are the engine's whole host-memory budget, enforced by a cgroup, **not RAM sizes**: a machine with that much RAM runs at a smaller cap (`README.md` § Sizing). `"8 cores"` pins the engine to one CCD.
- Quality is EVAL `default`: KL and top-1 agreement against Qwen4's fp32 Teacher (HF transformers) over 4,995 teacher-forced positions of `data/teacher/qwen4.ids.json`, paired against CEILING's four-part ceiling at ceiling precision (§ Qwen quality).
- Prompts unless noted: `qwen4` speed prompts (`python/src/ttiom/eval/data/qwen4/`), `placement.profile.read_only=true`, an already loaded Host Cache, the defaults of `docs/engine.md` § Hardware defaults.

## Qwen quality

Qwen4-35B-A3B's default configuration against the fp32 Teacher (HF transformers) over the 4,995 positions of `data/teacher/qwen4.ids.json` (3,522 confident: Teacher top-1/top-2 margin > 1 nat), each run paired against CEILING's four-part ceiling (the same Teacher at ceiling precision, `$TTIOM_DATA_DIR/teacher-qwen4/ceiling/set`): 64-position blocks, 4,000 resamples, 95 % intervals. Build `cdd1115` (2026-12-11), clean; 16 cores, 128 GiB cap, 1 Session, `context_length` 131,072, `host.form` mxfp4, `qwen4.kv_format` bfp8_b, `qwen4.fp32` hc,qsa,indexer,router (the defaults); `ttiom-eval quality --model-dir $TTIOM_QWEN4_MODEL_DIR --cap-gib 128 --baseline $TTIOM_DATA_DIR/teacher-qwen4/ceiling/set`.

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
uv run --project python ttiom-eval quality --model-dir "$TTIOM_QWEN4_MODEL_DIR" --teacher-set long --last 2048 \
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
uv run --project python ttiom-eval retrieval --model-dir "$TTIOM_QWEN4_MODEL_DIR" \
    --sample "$TTIOM_DATA_DIR/teacher-qwen4/retrieval/<L>" --cap-gib default --timeout 9000
```

| L | prompt tokens | fill share | facts retrieved (depths) | completion tokens | TTFT (info) |
|--:|--:|--:|:--|--:|--:|
| 524,288 | 498,226 | 95.03 % | 3/3 (2.03 %, 10.02 %, 25.01 %) | 358 | 351.6 s |
| 1,048,576 | 998,410 | 95.22 % | 3/3 (2.39 %, 10.20 %, 25.26 %) | 273 | 915.3 s |

## Prompt Cache

Agent harness hit ratios: `docs/PROMPT-CACHE.md` § Tested.

## Server and constrained decoding

Qwen4-35B-A3B (2026-12-11, at SERVING's branch commit `6d1b5d8`, squashed into its merge (Issue 007-QWEN4-35B/QWEN-RUNS/SERVING); with its shipped Usage Profile; `ttiom-eval server-speed --runs 5` and `constrained-speed --runs 3`, Qwen's default sampling, presence 1.5 in chat mode):

- **Server overhead:** decode through `ttiom-server` 7.856 tok/s against 7.843 direct (1.002×); TTFT + 9 ms on a 1,021-token prompt (≈ 5.0 s).
- **Grammar-constrained decoding:** 0.986× for JSON Schema output, 0.959× for tool calls (reasoning, then the calls block, 6 of 6); mask 2.9 ms per row with one Session, 3.9–4.1 ms at 8 and 32. Aggregate decode, unconstrained → constrained: 44.0 → 33.6 tok/s at 8 Sessions, 94.7 → 64.3 at 32.

## Running benchmarks

`ttiom-eval` runs the engine on the Model Directory and writes a report, selecting the speed prompts, Teacher sets, and chat prompts from Qwen4's model data (`python/src/ttiom/models.py`). Build the engine from a clean tree first, so the report's `ttiom_dirty` is false; pass `--model-dir $TTIOM_QWEN4_MODEL_DIR` when `TTIOM_MODEL_DIR` points elsewhere, and run on a quiet machine:

```sh
set -a; . .cswd/machine.env; set +a
cmake --build build --target ttiom
uv run --project python ttiom-eval speed --timeout 1350 --runs 3     # prefill and decode
uv run --project python ttiom-eval quality --timeout 3600            # KL, top-1 and perplexity against the Teacher
uv run --project python ttiom-eval repro --timeout 1350              # Reproducible Mode gives the same tokens
uv run --project python ttiom-eval batch-speed --timeout 3600        # 1, 8 and 32 concurrent requests
uv run --project python ttiom-eval batch-quality --timeout 3600      # quality at sessions=1 and at 32, idle and loaded
```

Each engine run is its own `scripts/device-run --device --ram` job, which the tool starts. `quality` and `repro` run two engines each. The ctest entries `batch_bench` and `batch_quality` (label `model`) run the batch commands under `scripts/device-run`.

| Option | Effect |
|:--|:--|
| `--out DIR` | the report directory |
| `--set K=V` | an engine key for every run, repeatable |
| `--runs N` | `speed`: N fresh engines, the results their median |
| `--timeout S` | per engine job; lock waits come on top |
| `--cold` | wait for a quiet machine and drop the Model Directory from the page cache before each engine |
| `--cap-gib N\|default` | run each engine under that memory cap, in a cgroup |
| `--cores 8\|16` | 8 pins the engine to the first 8 cores of CPU 0's L3 |
| `--configs`, `--sessions` | `quality`: the configurations (`default`, `cpu-repro`); `batch-speed`: a subset of 1, 8, 32 |
| `--teacher-set NAME` | `quality`, `batch-quality`: the Teacher set (default `set`; also `long`) |

The speed prompts are committed in `python/src/ttiom/eval/data/qwen4/`; `uv run --project python ttiom-quality speed-ids --model qwen4 [--prompt-tokens 32768]` rewrites an ids file from its text.

More commands: `matrix` (cores × cap × Host Form, resumable, `--dry-run`), `abba` (paired comparison of two settings or builds), `retrieval` (planted-fact retrieval at 512k/1M in Reproducible Mode), `cache-restore`, `server-speed`, `constrained-speed`, `drift`; `ttiom-eval <command> --help`, and `docs/PERF.md` for the method. Exit 0: the tool completed, whatever the numbers; 1: a tool or engine failure; 2: a usage error.

Every report goes to `$TTIOM_DATA_DIR/eval/<YYYYMMDD-HHMMSS>-<kind>/` (or `--out`): `summary.json` and `summary.md`, each configuration's engine events, and a line in `$TTIOM_DATA_DIR/eval/history.jsonl`. `host.memlock_ok` is false when a run had `memory.lock_host_variants` off; where the machine has swap that can change its speed. For a long run turn off systemd-oomd (`docs/SETUP.md`).
