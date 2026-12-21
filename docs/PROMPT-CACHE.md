# Setting up the Prompt Cache

How to set up the Prompt Cache for an agent harness on `build/ttiom-server`, and how to read what it logs. The key tables are elsewhere and are not repeated here:
- `docs/engine.md` § Prompt Cache and § Configuration keys: the engine's `prompt_cache.*` keys;
- `docs/SERVER.md` § Configuration, § Prompt cache identities, § Prompt cache API and § Logs: the server's keys, identities, endpoints and log lines.

## Setup

The cache is on by default. Its engine keys go in the server's `engine.set`, for example an SSD Tier:

```json
"engine": {
  "command": ["scripts/device-run", "--device", "--ram", "--timeout", "604800", "--", "build/ttiom"],
  "set": ["prompt_cache.ssd.dirs=[{\"path\": \"/srv/ttiom-cache\", \"max_gib\": 32}]"]
}
```

- **Host Tier** (`prompt_cache.host.mib`, `"auto"`): RAM that holds the KV of recent Requests. Under `"auto"` when the Host Cache has no slack it is 1 GiB taken from the Host Cache (and when the ledger has ≥ 2 GiB slack, it takes slack − 1 GiB). That holds ≈ 0.9 of a 100K-token Qwen4 Entry (`qwen4.kv_format` `bfp8_b`; § Sizes). A larger N holds more Entries (`docs/engine.md`, the key's row).
- **SSD Tier** (`prompt_cache.ssd.dirs`): directories with a size limit each. KV that leaves the host Tier stays restorable from there. With `prompt_cache.ssd.persist` (default true) it also survives an engine restart. Give it a dir: only the SSD Tier keeps a Conversation over a long pause or a restart (§ Tested). Choose its drive as § Recommended SSD drive says. It leaves `prompt_cache.ssd.min_free_pct` (5) percent of each dir's disk free: when the disk fills up, new KV replaces the oldest on SSD, and with nothing to replace it stays in RAM only.
- **TTLs:**
  - `prompt_cache.ttl` (259,200 s, 3 days) is an Entry's sliding lifetime;
  - `prompt_cache.orphan_ttl` (600 s) is how long KV that no Entry names stays;
  - a client sets one Entry's lifetime with `prompt_cache_retention` `"24h"` or `"ttiom:cache".ttl`;
  - `prompt_cache.min_tokens` (1,024): a shorter prompt stores nothing.
- **Server keys:**
  - `log.cache`: `breaks` (the default) logs `cache_break` and `render_mismatch` lines; `all` adds one `cache` line per Request (§ Reading break logs).
  - `prompt_cache.api` (true): the `/v1/ttiom/cache` endpoints, which show the store and each Entry.
  - The engine key `prompt_cache.log.dir=<dir>` adds dump files for each break and mismatch (prompt text in clear, mode 0600).
- **Reproducible Mode** turns the cache off unless `prompt_cache.reproducible=true` (warning `prompt_cache_reproducible`). `prompt_cache.host.mib=0` turns it off completely.

A Request needs no cache field. It reuses any stored KV whose tokens are a prefix of its own prompt. The harness's identity (§ Harness settings) names the Cache Entry that a Conversation continues. Breaks are logged against that Entry, and forks share its KV. The cache namespace also includes `dense_plan=<hex>` (`docs/engine.md` § Prompt Cache): an Entry restores only under the same effective dense matrix formats, layouts, K orders and fidelities.

## Sizes

What the Tiers hold per KV form (`src/model/kv_layout.hpp`). An Entry of 100K tokens is its rows plus one point; forks share Blocks, so a fork costs its own Blocks and point only.

| KV form | Cache Block (512 positions) | Point | Entry of 100K tokens | Entries per GiB |
|---|---|---|---|---|
| `qwen4.kv_format` `bfp8_b` (format 2, `--spec 0`) | 5,744,640 B | 66,173,952 B | 1,188,173,952 B | 0.90 |
| `qwen4.kv_format` `bf16` (format 3, `--spec 0`) | 10,813,440 B | 66,173,952 B | 2,178,173,952 B | 0.49 |
| `qwen4.kv_format` `bfp8_b` (format 4, `--spec` > 0) | 6,319,104 B | 66,208,256 B | 1,300,408,256 B | 0.83 |
| `qwen4.kv_format` `bf16` (format 5, `--spec` > 0) | 11,894,784 B | 66,208,256 B | 2,389,408,256 B | 0.45 |

Qwen's Restore Point is fixed (Recurrent State, conv states, the Engram history, the Backbone's indexer tails, and with speculation on the Drafter's 3 index-key tail rows and pending layer-39 row); its rows are whole 32-position groups (10 Backbone QSA layers, plus the Drafter's layer when speculation is on).

`GET /v1/ttiom/cache`'s `tiers.host.used_bytes` reports live 4 KiB-page-aligned allocations in the host pool, including uncommitted Restore Point buffers held by an in-flight Request during prefill before the Request ends and commits them. While a Request is in flight, `tiers.host.used_bytes` can therefore exceed the sum of committed host Blocks and points by its pending prefill points; once idle, it matches the page-rounded sum of committed host objects.

## Harness settings

Set the identity headers and keys of `docs/SERVER.md` § Clients:
- opencode: `"setCacheKey": true` in the provider's `options`;
- omp: `compat: { supportsPromptCacheKey: true, promptCacheSessionHeader: x-session-id }` in the model entry.

With them, each Conversation binds its own Entry `sid:<session id>`. The settings below are what § Tested showed.

- **Qwen4-35B-A3B** (`qwen4-35b-a3b`) needs two more, both in its model entry (`docs/SERVER.md` § opencode, § omp): omp's `compat: { thinkingFormat: openai }` (merged with the cache keys above into one `compat`), without which omp sends `enable_thinking` instead of `reasoning_effort` and every Request gets the server's default mode and effort, whatever the client's thinking level; and opencode's `interleaved: {field: "reasoning_content"}`, which sends every assistant turn's reasoning back, an empty one included, since Qwen's history keeps all of it.

- **omp, cache warming:** set `providers.cacheWarming: "off"` in `~/.omp/agent/config.yml` (or RPC `set_cache_warming` `off`). Its default `idle` replays the last request shortly before a hosted provider's 5-minute cache would expire. ttiom's Entries live 3 days and need no replay, and each replay would take the single Session for a whole generate.
- **omp, tool-result pruning** (`compaction.supersedeReads` and `compaction.dropUseless` in `config.yml`, both on by default): a trade-off seen in one break, with no run that measured the other side. Every omp run kept the defaults. Pruning rewrites older tool results. With `supersedeReads`, reading a file again prunes the earlier read's result, so the history changes there. In the omp-chat run, prompt 11 re-read a file that prompt 1 had read. The next Request broke at position 8,907 (`cache_break` `tool_result_edited`, `detail` `pruned`): it dropped 8,842 stored tokens and prefilled 8,281 (85 s of prefill), once. That break made most of the run's lost tokens, and the run's hit ratio still passed. Pruning off would avoid such breaks, but the history then keeps every superseded read, so later prompts are longer and automatic compaction comes sooner. No run tested `supersedeReads: false`, and no run's records show a break from `dropUseless`.
- **omp, Responses mode:** needs no setting since Issue 006-CACHE/RESPONSES-EMPTY-REASONING: a turn whose reasoning is empty gets an empty `reasoning` item (`docs/SERVER.md` § Responses), and omp sends it back, so the next prompt renders the turn as generated. The runs of § Tested predate that fix. There the server streamed no reasoning item for such a turn, and omp sent the turn back with its placeholder reasoning text `reasoning unavailable`. The server rendered that text, so the next Request's prompt left the stored tokens at that turn's `<think>` (`reasoning_changed`, the example in § Reading break logs), and the turn's generated tokens (≈ 200) were prefilled again. The model then often wrote `reasoning unavailable` as its reasoning in later turns.
- **Compaction** replaces the history with a summary, so the first Request after it reuses little: in the omp-responses run, the forced `compact` made 2 side Requests (1,055 and 11,878 prompt tokens, ≈ 0 cached), and the next Request had 6,274 of 20,838 tokens cached (0.30). omp compacts automatically only near its context limit, and opencode past 98,304 tokens (`docs/SERVER.md` § opencode). Neither happened in these runs.
- **Speculative summaries:** set omp's `compaction.asyncEnabled: false` and opencode's `compaction.background: false` (`docs/SERVER.md` § omp, § opencode). By default both write summaries ahead of automatic compaction, on the Conversation's own Entry, and write them again as the session grows. Each is a full decode at the local rate, and each moves the Entry's head, so the next turn branches back from it (`side_request` `branch`, below) and restores the previous head's KV from host. With the settings each harness summarizes only at the compaction.
- **Side Requests** (titles, summaries) have another system prompt, so they reuse little of the Conversation's KV. opencode `run --title` and omp `--no-title` avoid the title Request. opencode's `small_model` and omp's `modelRoles` decide which model gets them; the runs sent them to the local server too.
- **Forks** share the parent's KV. opencode `run --session <id> --fork` and omp RPC `fork` {`entryId`} start a new session (a new Entry), and the fork's first Request restores the parent's tokens up to the fork point. The new Entry holds only its own new KV (§ Tested: the fork checks).
- **Dates:** omp's context has a `Today: <date>` reminder. A Conversation that crosses local midnight gets a new date and a break there.
- **Isolating test runs** (not user settings; for tests that must not reach the network):
  - omp 19.0.1 refreshes the model catalogs of its built-in hosted providers at startup, even with `--offline`. Listing each built-in provider in `disabledProviders` stops that, and a fresh `~/.omp/agent/codex-client-version.json` stops its npm version check.
  - opencode 2.3.2 `--standalone` fetches `models.opencode.ai`'s catalog unless `OPENCODE_DISABLE_MODELS_FETCH=1` is set.

**Other settings of these runs.** They also turned off what would update, report or ask a person:
- omp: `update.auto: false`, `startup.checkUpdate: false`, `marketplace.autoUpdate: "off"`, `telemetry.otlpExportEnabled: false`, `models.offline` (with `--offline`), `models.noJudge` and `models.noSpotlight` (with `--no-judge --no-spotlight`), `modelRoles.default` (the local model), `--no-title`, and `--approval-mode yolo` (tools run without prompts);
- opencode: `"autoupdate": false`, `"share": "disabled"`, `"small_model"` (the local model, which then gets the title and summary side Requests), and a `permission` set that runs read, edit and bash without prompts.

The files are `tools/server-acceptance/agent_task.py`'s `OMP_CONFIG` and `opencode_config`, plus `cache_e2e.py`'s cache keys. They also set the two compaction settings above, which the runs of § Tested predate: those kept the defaults, and no automatic compaction happened in them. Whether omp's judge and spotlight would add side Requests to the local model was not measured. Every other setting was the harness's default.

## Reading break logs

With `log.cache` `breaks` or `all` the server writes:
- **`cache_break`**: one per Request whose prompt left more than `prompt_cache.log.break_tokens` (100) of its Entry's stored tokens. Its fields:
  - `kind`: `break` (the prompt diverged inside the Entry's tokens), `branch` (it continues another Entry, as a fork does) or `miss` (no reuse);
  - `cause`: what differs, from `chat::classify_break`;
  - `matched_tokens`: the first differing position;
  - `dropped_tokens`: the stored tokens after it, now lost to this Entry;
  - `cached_tokens` and `point`: what was restored, and from which Restore Point;
  - `old`, `new`: the segment holding the break on each side (`message` index, `kind`, `tool`);
  - `generated_span`: the stored tokens that were the last turn's own output;
  - with `log.traffic`: `context`, `old_text` and `new_text`;
  - with `prompt_cache.log.dir`: `files`, the dumps.
- **`render_mismatch`**: after each bound turn, the server renders the next Request the way the harness will send it and compares it with what the Entry holds. `position` D is the first difference, and `offset` is D − the turn's `prompt_tokens` (negative: inside the prompt's trailer). `cause` is `eos`, `reasoning_dropped`, `args_reserialized`, `whitespace`, `retokenized` or `other`. `point` says whether a Restore Point at D exists or was saved, so the next Request can restore up to D.
- **`cache`** (`log.cache` `all`): one per Request with `matched_tokens`, `cached_tokens` and `recomputed_tokens` (matched − cached: tokens that matched but were prefilled again because no Restore Point sat at the match).

What to change for each cause:

| Cause | Meaning | What to do |
|:--|:--|:--|
| `tools_added`, `tools_removed`, `tools_reordered`, `tools_edited` | the tool list changed | keep the tool set fixed for a Conversation |
| `system_edited` (`detail` `timestamp`, `effort`) | the system prompt changed (a date, the effort level, another agent's prompt) | keep dates and effort out of the system prompt; a side Request bound to the Entry shows this too |
| `reasoning_dropped`, `reasoning_changed` | earlier reasoning was dropped or rewritten | send prior reasoning back unchanged (`reasoning_content`, or Responses reasoning items with `encrypted_content`) |
| `tool_args_reserialized` | a tool call's arguments came back with other JSON formatting | send the arguments as received |
| `tool_result_edited` (`detail` `pruned`, `truncated`) | an older tool result was cut or pruned | turn off per-turn pruning if it costs more than it saves |
| `history_compacted` | the history was replaced by a summary | expected after a compaction |
| `side_request` | a summary side Request on the Conversation's own Entry (opencode's background checkpoint, omp's handoff): it drops the newest turn and appends one user message. With `detail` `branch`: the turn after it, which branches back from the side Request (an edited last user message looks the same) | expected near a compaction; nothing to change. The turn after it restores the previous head's KV while `prompt_cache.orphan_ttl` keeps it (`docs/engine.md` § Prompt Cache) |
| `token_merge` | two user messages in a row (a fork at a user message, queued messages) render as one block, and the tokenizer merged the earlier message's last characters with the join, so the prompt leaves the stored tokens one token early | nothing: the tokenizer's (the render keeps its canonical tokens). Since Issue 006-CACHE/PRE-TOKEN-POINT, a `parts` Request whose history ended with the earlier message saved a Restore Point at Q, the start of the merged pre-token (`docs/engine.md` § Prompt Cache "What is saved"). The break lies at Q, so the Request restores there and recomputes none of the tokens it shares. The runs of § Tested predate this: there the Request restored from the point below and recomputed 79 tokens at the omp-chat fork. The paragraph below the table lists when there is no Q point |
| `message_inserted`, `message_removed`, `instruction_moved` | messages were inserted, removed or moved | keep the history append-only |
| `unknown` | none of the above | read the dump's diff; report it |

**When a `token_merge` break has no Q point.** The Request restores from the nearest Restore Point below the break, and the tokens after it are recomputed, when:
- no earlier Request's history ended with the merged message (two user messages sent in one Request, then a fork between them);
- that Request's prompt was `tokens` or `text`, not `parts` (the server sends `parts`);
- the last item of its history (before `history_end`, else the prompt's end) was a special token, not text (no pre-token merges across it then);
- the point was evicted: an Entry keeps the points of its earlier turns, but segment points of turns older than its last 4 are evicted first.

**Re-tokenization of generated text (`render_mismatch` `retokenized`).** When the generated and re-rendered texts at D are identical, the model sampled a non-canonical BPE split that the tokenizer re-tokenizes canonically when the turn is rendered into the next prompt. Under non-greedy sampling (Qwen4 thinking default: `temperature` 1.0, `top_p` 0.95), the model occasionally emits a multi-token split even when the canonical token is allowed by the output grammar (the grammar matcher steps byte-by-byte across rule boundaries). Neither the chat format nor the grammar forces it; it is an inherent BPE cost of re-tokenizing generated text (`cache_report.py` tags `render_mismatch:retokenized` as `inherent`). When D lies past the turn's last Restore Point (`point` `out_of_reach`), the next Request recomputes from the nearest Restore Point below D through the rest of the turn. In the opencode run of § Tested (`20261212T122015Z-opencode`), all 5 non-`eos` mismatches were `read` tool calls where the model generated `[28 "=", 2267 "path"]` at `<parameter=path>` while the re-render tokenized `[79114 "=path"]`, recomputing 39–257 tokens (45, 100, 39, 257, 61) each; in the same run under the same grammar, the other 9 `read` calls emitted canonical `79114 "=path"` and matched through `<|im_end|>`.

**Recomputed tokens.** A Request has recomputed > 0 when the prompt matched further than the nearest Restore Point. One token at an odd match that is not a Restore Point is expected: a cut at an odd position restores from the even point below it. That is not so at the previous turn's end of generation, a point at any parity (such as Q, the start of a merged pre-token), or at a point the Entry lists: one token lost there is a missing or unused point. A `token_merge` break at a message that ended an earlier Request's history expects recomputed 0, so recomputed > 0 there means its Q point was missing (a case of the paragraph above) or evicted. More than one token has a cause: the break's, or the previous turn's `render_mismatch`, or a Restore Point that was never saved or was evicted (`GET /v1/ttiom/cache/{entry}` lists an Entry's points).

**Worked example**, the omp-responses run (Responses mode) of § Tested:

```json
{"type":"cache_break","id":"1a2294c2512-160","entry":"sid:01a2294c-6cfd-716f-9e52-9a8b0864f530","kind":"break","cause":"reasoning_changed",
 "prompt_tokens":17187,"reference_tokens":17162,"matched_tokens":16977,"dropped_tokens":185,"cached_tokens":16976,
 "point":{"position":16976,"kind":"resident"},"old":{"kind":"generated","token_offset":0},"new":{"message":46,"kind":"reasoning","token_offset":2},
 "generated_span":{"start":16977,"end":17162},"files":{"old":"…/20261129T221315.774Z-sid_01a2294c-….old.txt","new":"….new.txt","diff":"….diff.txt"}}
```

How to read it:
- The Entry held 17,162 tokens. The last 185 of them, [16977, 17162), were the previous turn's own output (`generated_span`).
- The new prompt left them at its first generated token (`matched_tokens` 16977, `old.kind` `generated`). There it holds message 46's reasoning (`new.kind` `reasoning`).
- 16,976 tokens were restored in place (`point.kind` `resident`: the Session still held them). One token was recomputed (an odd cut), and the 185 dropped tokens plus the rest of the prompt were prefilled.
- The diff file shows the cause:

  ```
  -⟦generation_prompt @16975⟧
  +⟦reasoning m=46 @16975⟧
   <|im_start|>assistant\n<think>
  -⟦generated @16977⟧
   ⟦break @16977⟧
  -</think>
  +reasoning unavailable</think>
  ```

  The model had written no reasoning (`</think>` at once). omp sent the turn back with its placeholder reasoning text `reasoning unavailable` (§ Harness settings). That cost ≈ 200 prefilled tokens per such turn in the tested build. The server has since fixed it (Issue 006-CACHE/RESPONSES-EMPTY-REASONING: an empty reasoning turn gets its own reasoning item, so omp inserts no placeholder). The example stays as a record of the tested build and of how to read a break.

## Recommended SSD drive

Put the SSD Tier on a drive that serves no expert reads (`packs` [] in the engine's `reader` diag), and never on the Model Directory's drive: large writes there starve the O_DIRECT expert stream. When another drive is free, also avoid the one behind the card's uplink (`card_links` ≠ 0). On this machine that leaves `/` (nvme1n1, WD SN3000), unless `reader.replica_dirs` puts a pack Replica there.

The tested runs used `$TTIOM_TMP_DIR` (`/v/data2`, nvme2n1, an Intel 660p). It serves no expert stream, but it is the drive behind the card's uplink, the one `docs/engine.md` advises against. It was the test temp drive the runs were bound to, and the measured cost was small: the post-restart restore of 17,185 tokens read from it in 87 ms. Each run wrote ≤ 0.68 GB in all: the engine's `write_bytes` up to its stop (≤ 0.65 GB), plus the SSD Tier's flush on the clean exit (≤ 31 MB, its `prompt_cache_flush` diag).

## Tested

**Qwen4-35B-A3B** (`qwen4-35b-a3b`): 2026-12-12, device runs of `tools/server-acceptance/cache_e2e.py` (Issue `007-QWEN4-35B/QWEN-RUNS/SERVING`). 20 scripted coding prompts per run, omp at its default tool-result pruning (§ Harness settings), `sessions` 1, host Tier `"auto"`, a 32 GiB SSD Tier; these 2026-12-12 runs used a 128 GiB scope (`memory.cap_mib` 131072) on the earlier host, whereas `cache_e2e.py` defaults to a 46 GiB scope (`memory.cap_mib` 47104) with a 50 GiB `MemAvailable` gate (≤ 56 GiB on `ttb1`). Hit ratio = Σ `cached_tokens` / Σ `prompt_tokens` over the Conversation's main Requests after its first.

The opencode and omp-chat runs add two parts:
- `side`: one Request on another key between prompts 10 and 11, which takes the Session;
- `restart`: a clean server restart between prompts 14 and 15.

So the next main Request after each restores from the host Tier and from the SSD Tier in turn. Restore times are medians.

| Run | Harness | Hit ratio | Tiers of the counted Requests (Requests, restore ms) | Also measured |
|:--|:--|:--|:--|:--|
| opencode | opencode 2.3.2, Chat Completions | 0.982 (44 Requests) | device 37 (0.29 ms), host 6 (11 ms), ssd 1 (435 ms) | after `side`, 19,560 tokens from the host Tier; after the restart, 23,234 from the SSD Tier; a `run --fork` at the end (the fork's first Request cached all 32,230 of its parent's tokens, from the device: the parent's KV was still in the Session) |
| omp-chat | omp 19.0.1, Chat Completions | 0.983 (46 Requests) | device 44 (0.27 ms), host 1 (38 ms), ssd 1 (482 ms) | after `side`, 23,884 from the host Tier; after the restart, 29,707 from the SSD Tier; a fork at prompt 16 (the fork's first Request cached 30,064 ≥ its parent's 29,980, from the host Tier) |
| omp-responses | omp 19.0.1, Responses | 0.980 (48 Requests) | device 47 (0.22 ms), ssd 1 (432 ms) | a clean server restart: the next Request restored 22,397 tokens from the SSD Tier in 432 ms; a forced `compact` (post-compaction 0.00) |

- **Breaks.** Every `cache_break` was on the harness side: omp's forced compaction (`system_edited`) and the omp-chat fork, which branches before its parent's later turns (`reasoning_dropped`). The `render_mismatch` lines were `eos`, with a Restore Point there, except 5 in the opencode run: `read` tool calls where the model sampled the non-canonical BPE split `[28 "=", 2267 "path"]` instead of the canonical `[79114 "=path"]` (while 9 other `read` calls in the same run under the same grammar emitted `79114`), recomputing 39–257 tokens each (`out_of_reach`). The tested build logged these as `other` (`ttiom`); `classify_render` now classifies them as `retokenized` and `cache_report.py` tags them `inherent` (§ Reading break logs).
- **Restore Points are large.** A Qwen Restore Point carries the recurrent state, ≈ 66 MB plus the KV past the last whole Block. So each fork's own new data was mostly its points, not KV Blocks.
- **Fork growth.** In both forks, `GET /v1/ttiom/cache` after the fork's first Request showed one Restore Point (71.2 MB in opencode, 70.1 MB in omp-chat) more in `tiers.host.used_bytes` than the fork Entry's exclusive bytes. That is expected: `cache_e2e.py`'s watcher polls `server.log` every 0.5 s, so the harness had already sent the fork's next Request and its prefill had allocated its first Restore Point in the host pool before the GET ran (once idle, `tiers.host.used_bytes` matched the page-rounded committed objects with 0 B residual). `cache_report.py`'s `growth_max` allows one in-flight Restore Point (the Entry's largest listed point plus one Block) beyond its one-Block slack.
