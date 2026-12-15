# MTP speculative decoding (Drafter) for Qwen4-35B-A3B in ttiom.qw4

## Recurrent State rolls back through per-row State Slots

_Issue: 014-QW4-MTP_

A Verify Window's `gdn_step` writes the Recurrent State (and conv history) after each row into a State Slot chosen through its step tables, and the next step reads the slot of the last accepted row: no copy and no replay, at the cost of `(k+1)` Recurrent States per Session. Rejected: verify-then-replay (moves op work onto every next step, 3–7% slower at one request in vLLM; SGLang's default; kept as the fallback if slot memory is too large at high Session counts), copying a snapshot back (traced programs cannot swap pointers), and re-running the accepted rows.

## Sampling draws are keyed by generated-token index; a Draft is accepted iff the Backbone's own sample equals it

_Issue: 014-QW4-MTP_

Supersedes `docs/engine.md` § Generation, "`seed` plus the step index fixes the draw": the draw for a position is keyed by the Request's generated-token index and a Draft is accepted iff the Backbone's own sample at that position equals it. This is lossless at any temperature with penalties and grammar, needs no resampling, and keeps seeded output identical with speculation on and off. Rejected: accepting a Draft `d` with probability p(d) and resampling from p without `d` (also lossless, but seeded output differs).

## The Drafter's experts are always device-resident, outside the Placement Policy

_Issue: 014-QW4-MTP_

The Drafter's experts take about 0.43 GB (bfp4_b), cheap against the spare device memory, and keeping them resident means drafting never waits on Cold or Offline experts. Usage Profile row 40 records statistics only, and rejected rows never count toward heat. Rejected: the Drafter as a 41st Placement layer.

## Speculation caps Sessions so every Verify Window fits one 32-row step

_Issue: 014-QW4-MTP_

With `sessions ≤ ⌊32 / (k+1)⌋` and a fixed Draft Length per run, every Verify Window fits one 32-row step, so one trace set per shape covers all steps; the rows otherwise left free by `docs/adr/002-engine.md`, "Decode uses full 32-row tiles", carry the Drafts. Rejected: adaptive Draft Length (more traces, little gain at k = 3) and shrinking k as Sessions grow.

## The Drafter's KV covers every position

_Issue: 014-QW4-MTP_

The Drafter's KV is filled during prefill (attention and indexer only, shifted by one) and rewritten from the Backbone's true layer-39 streams after each Verify Window, and Cache Blocks carry the Drafter layer; after a restore, the entry at the boundary is refilled once the next token is known. Rejected: zero-fill (lower acceptance, ds4), keeping the draft-written KV (p150), and recomputing the KV on Prompt Cache restore.

## Speculation is lossless by construction and checked against plain decode

_Issue: 014-QW4-MTP_

Greedy output with and without the Drafter must match on long agentic transcripts, diverging only after a near-tie (Backbone top-2 logit margin < 1e-3), and seeded sampling is held to the same check; the check catches deterministic rollback bugs that statistical tests miss. Rejected: requiring bitwise-identical output (k+1-row kernels differ from 1-row decode at rounding level, and router near-ties flip greedy continuations) and statistical checks alone (a TVD test of the acceptance rule or eval confidence intervals), which miss deterministic rollback bugs.
