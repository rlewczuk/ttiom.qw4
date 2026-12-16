# Single-card decode performance for Qwen4-35B-A3B in ttiom.qw4

## Experts route on the device only in Fast-path Layers

_Issue: 015-QW4-PERF_

Per layer and per step, a Fast-path Layer (all 256 experts device-resident, within the supported decode row limit, and with no host-reproducible tier) runs device top-8 with tie-breaks and FP32 normalization identical to `route_rows`, a device slot map with a generation counter, and device-written B tables, fusing the A and B segments; other layers keep the host path. Picks are read back without blocking and the placement tick runs one step late, eliminating the mid-step host round trip without breaking residency accounting. Deferred: device routing for every layer with cold sums sent back later (speculative dispatch, deferred until `EXP-PARTIAL-RESIDENCY` measures it, after which that experiment's result may amend this ADR). Rejected: speculative A/B fusion with a late fallback (stateful A updates would be applied twice).

## Changes are classed Exact, Reordered or Numeric

_Issue: 015-QW4-PERF_

Every performance change declares a Change Class so accuracy checks match its numerical risk: Exact changes (bitwise-identical logits) become default-on automatically after bitwise compare and Quickcheck without waiting on `LONG-GATE`; Reordered changes (different FP32 summation order, or fusions that keep higher precision than today, closer to Teacher) become default-on after reduced Long Gate and 500K smoke; Numeric changes (different precision, format, fidelity, or rounding points) each get their own toggle and require the full Long Gate and user sign-off (named exception: automatic `bfp8_b` for pre-quantized K-quant/MXFP4 GGUF dense, signed off 2026-12-16). All default-on Numeric changes share the Numeric Budget; `LoFi` and `HiFi2` are allowed Numeric candidates for BFP8/BFP4 matmuls, whereas BF16 residual streams, BF16 GDN state, and BF16 router logits / Q30 softmax are last-resort measured candidates only (never default-on unless passing full 500K Long Gate, the Numeric Budget, and user sign-off). Rejected: a single "lossless" bar (blocks summation-order fusions) and a per-change budget (lets losses add up unseen).

## All experts stay resident at 512K on the primary model

_Issue: 015-QW4-PERF_

Optimizations must keep all 10,240 MXFP4 experts of the primary model device-resident at 512K context with BFP8_b KV, and any weight repacks happen in place without a second copy, so every layer remains a Fast-path Layer across the full context window. Rejected: trading residency for speed (brings back the host path for every cold layer).

## Dense weights stored as K-quants or MXFP4 upload as bfp8_b, Q8_0 dense runs on its int8 codes

_Issue: 015-QW4-PERF_

Amends `docs/adr/012-portable-gguf.md`, "Dense weights upload losslessly in flight and Promotions auto-dispatch bfp4_b or bfp8_b": a BF16 upload is lossless only from F16, BF16 or F32 sources, whereas from Q8_0 or K-quant sources it adds about 0.2× the file's own quantization error. Dense weights stored as Q6_K, Q5_K, Q4_K or MXFP4 therefore upload as `bfp8_b` by default once the reduced Long Gate shows KL and top-1 within the CI of the same file's BF16 upload, Q8_0 dense runs through `OP-Q8-CODE-MATMUL` (int8 codes in `bfp8_b` tiles with a scale per output and K-tile, which rounds no weight), and lossy compact dense from BF16 sources stays opt-in. Rejected: BF16 upload for every source (reads 1.8× the bytes for no accuracy gain) and `bfp8_b` from Q8_0 (adds 1.1–1.35× Q8_0's own error).

## Card Files are the one Tenstorrent-native model format

_Issue: 015-QW4-PERF_

Amends `docs/adr/012-portable-gguf.md`, "Models are portable standard qwen4exp GGUF v3 files" (and its rejected on-disk device layouts, for Card Files only): `ttiom-convert` writes Card Files from HF BF16 or from any GGUF the engine loads, using a GGUF container with ttiom-private Tenstorrent-native tensor types pre-tiled in DRAM bank order plus a layout version and its Card Profile, where precision may differ per layer and per projection. On a version mismatch the engine refuses to load the file and names the rebuild command; standard GGUFs keep loading as before, and there is no on-disk cache of converted weights. Rejected: converting at every load (slow, and cannot spend precision per tensor), a cache next to the model (mutable copies), and a separate non-GGUF container (a second loader and metadata path).
