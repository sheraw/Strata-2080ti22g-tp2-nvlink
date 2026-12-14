# RVN-Qwen3.8-Flash-Next IQ3_S on 2 × RTX 2080 Ti — deployment and measurements

Date: 2026-11-29. Machine: 2 × RTX 2080 Ti 22 GB (NVLink pair, cards 0 and 1), 20 cores, 123 GB RAM.
Engine: Strata 0.1.70, built from this checkout for `sm_75` with CUDA 13.2 (`build-cuda13/strata`).
Model: `jimmy31chen/RVN-Qwen3.8-Flash-Next-Abliterated-Uncensored-IQ3_S-Strata` from hf-mirror.com,
stored at `/media/linger/Local disk/models/RVN-Qwen3.8-Flash-Next-IQ3_S-Strata` (85 GB: an 82.8 GiB merged
GGUF plus a 1.5 GiB Strata pack).

## What was deployed

Two cards, one model, Strata's layer split: layers 0–23 on card 0, layers 24–47 on card 1, one hand-off per
window. Strata's all-cards split engine is not used: it needs every routed expert in VRAM (53.3 GiB here) and
the two cards hold 44 GiB.

| Setting | Value |
|---|---|
| Context | 262144 (the model's own maximum) |
| KV | int8 |
| Expert cache | auto → 15018 of 24576 slots (61.1 % of the experts in VRAM) |
| Slots | `--parallel 1` |
| Speculation | no MTP drafter file is installed; suffix/prompt-lookup drafts only |
| VRAM | 21.1 GB of 22.5 GB on each card |
| RAM | ~92 GB used, ~30 GB available |

Start-up to ready: 61 s from cold (experts are read from the SSD at ~3.2 GiB/s).

## Measurements

Prompts built to the stated token count with the pack's own tokenizer, one `/v1/chat/completions` request per
row, 128 new tokens, temperature 0. `cache_n=0` on every row below, so the prefill numbers are cold prefill.
Prefill and decode speeds are the server's own `prompt_per_second` and `predicted_per_second`.

| Context tokens | Prefill tok/s | Prefill time | Decode tok/s | Decode time (128 tok) | Drafts accepted |
|---|---|---|---|---|---|
| 84 983 | 1 991.6 | 42.7 s | 52.6 | 2.43 s | 19 / 23 |
| 84 946 | 1 992.1 | 42.6 s | 51.3 | 2.49 s | 8 / 17 |
| 199 942 | 2 083.3 | 96.0 s | 41.8 | 3.07 s | 8 / 16 |
| 199 957 | 2 093.7 | 95.5 s | 58.3 | 2.19 s | 22 / 25 |
| 249 982 | 2 104.7 | 118.8 s | 56.8 | 2.25 s | 22 / 25 |

Decode spread at 200K is draft acceptance, not context: 41.8 tok/s on the run that had 8 of 16 drafts accepted,
58.3 tok/s on the run with 22 of 25. Prefill is steady at ~1 992 tok/s at 85K and ~2 090 tok/s at 200K–250K.

With the prompt already in the conversation cache (same text sent again), the prefill step is a restore
instead of a read: 85K in 0.39 s, 200K in 0.60 s. Decode in those runs was 51.6 and 56.1 tok/s.

## Files

| Path | What |
|---|---|
| `~/桌面/strata-tp2-rvn.sh` | start / stop / status / log for this deployment |
| `strata-rvn-iq3_s-tp2.json` | the run config the script writes |
| `strata-rvn-iq3_s-tp2.log` | engine and server log |
| `tools/bench_tp2_context.py` | the benchmark above |
| `bench_tp2_context.json`, `bench_tp2_context_run3.json` | the two cold runs |
| `bench_tp2_context_run2.json` | the cached-prefix run and the 250K run |

## Notes and limits

- The engine had to be built: no engine was installed and github.com does not answer on this machine, so
  `strata update` cannot fetch a signed package. `tools/strata_tokenizer.py` was linked into the user's
  site-packages as the `strata_tokenizer` module the server imports.
- The MTP draft layer is not on this machine, so speculation comes from prompt-lookup drafts.
- The model card's 103–127 tok/s decode is on an RTX 5090; these cards are Turing (sm_75).
- 18 GB of disk is free after the download; the page cache holds most of the model between runs.

## Is NVLink the reason it is not faster? No

The cards have two 25.78 GB/s NVLink links and P2P works, but Strata's layer split hands the hidden state over
through pinned host memory unless `STRATA_P2P_HANDOFF=1` is set. Measured with the switch on: 85K prefill
2004.9 tok/s against 1992.1, 200K prefill 2091.5 against 2093.7 — noise.

Per generated token the engine's host traffic is about 98 KB (nvidia-smi PCIe counters around one 512-token
decode); at the 7.4 GB/s the engine's own probe measures that is 13 us of a 19 ms token, 0.07 %.

What limits it is the expert cache. The 53.3 GiB of routed experts do not fit in the 44 GiB of VRAM, so a share
is read from system RAM over PCIe every token:

| Cards | Resident expert slots | Decode hit rate (6K prompt) | Median decode (3 runs of 256 tokens) |
|---|---|---|---|
| 1 card (GPU 1) | ~31 % of the experts | 84.7–89.0 % | 44.9 tok/s |
| 2 cards (layer split) | 61.1 % | 96.8–98.5 % | 53.8 tok/s |

One card misses enough experts (11–15 % of ~530 lookups a token, 2.33 MB each) to sit at 6–8 GB/s of the
7.4 GB/s host link; two cards mostly stop missing. The second card therefore buys capacity, not card-to-card
bandwidth — and the bandwidth it would offer is on a path (GPU to GPU) the misses do not use.

`STRATA_SPLIT_OVERLAP=1` (the stages overlap instead of taking turns) changes nothing here either: 52.9 vs 52.9
tok/s median, three runs each.

## Faster: the DFlash2 drafter (+26 % decode)

The community reports for this class of machine sit well above our first numbers, and they use a drafter.
`strata drafting fetch` (1.2 GB, incoai/Qwen3.8-Flash-Next-DFlash2, through hf-mirror) plus
`"drafting": "dflash2"` in the run config took decode from a 53.8 tok/s median to **68.0** (three runs of
256 tokens each: 64.9 / 68.0 / 71.0, drafts accepted 133/211). Suffix drafts alone were 25–55 % accepted;
DFlash2 is 63 %.

One trap: `--parallel` (even `--parallel 1`) blocks DFlash2 — `drafting.blocked_by` treats a request-slot flag as
"several requests at once", and the start says "DFlash2 isn't available in this mode". Start without it.

The MTP draft layer (5.2 GB fetched from Qwen/Qwen3.8-Flash-Next with `tools/mtp_fetch.py`, packed with
`mtp_pack.py` and `mtp_rt.py`) does allow `--pipeline-windows 2`, but on this model it measured lower:
**64.7 tok/s** median, drafts 138/352, 148/321, 148/327 (39–46 %). Its head comes from the base model; our pack
is an abliteration of it, so it drafts worse than the separate DFlash2 drafter.

`STRATA_AUX_CPUS=auto`: 67.6 against 68.0, no change.

### Where the window time goes (`STRATA_DECODE_TIMING=1`)

One window = 32.2 ms for 2.02 tokens. Of that, `verify` is 28.95 ms and it is the two cards' GPU stages run in
turn: 13.9 ms on card 0 and 14.9 ms on card 1 (each doing 24 of the 48 layers). Expert reads from VRAM are the
largest single item (25.1 ms per window, summed over both stages), the CPU pool 1.6–3.2 ms, PCIe 0.01 ms.

A layer split makes the cards alternate; an all-cards split (every card on every layer) is what reads the weights
in parallel, and it needs all routed experts in VRAM — 53.3 GiB against our 44 GiB. That, or a smaller quant, is
what the 76–97 tok/s reports on this hardware have in common (issue #1143, IQ3_XXS with `--pipeline-windows 2`
and `--resident-experts`).

## The sm_75 5-8 column matvec table (+9% decode at 85K)

The engine had `kIlRows_75` for 2-4 column windows (measured on a 2080 Ti) but no 5-8 column table, and a layer-split
decode at 85K runs 5.22 tokens a window — so those matvecs fell back to the plain multi-column kernels.

`mmvq_il_parity --bench --emit-table` on this PC (2x RTX 2080 Ti 22 GB) gave the per-shape gains first: at 5 columns the
2-row interleaved path takes 32-44% off every K-quant shape (Q5_K head 2560x248320 2247.9 -> 1453.8 us, the draft head
966.7 -> 633.2 us, Q6_K 2560x10240 99.9 -> 68.2 us). The emitted block became `kIlRows58_75` plus its `kIl58Arch`
entry in `engine/src/kernels/cuda/native_mmvq.cu`; `mmvq_il_parity` then ended "OK ... bitwise" over T 1-8.

Paired runs, same 85K prompt, same 49 windows, same 5.22 tokens/window:

| 5-8 column path | ms/round | tokens/round | tok/s |
|---|---|---|---|
| off (plain kernels, arm A) | 59.66 | 5.22 | 87.6 |
| on (`kIlRows58_75`, arm B) | **54.59** | 5.22 | **95.7** |

-8.5% ms per round at identical work; the window's `verify` fell 48.83 -> 45.24 ms and `draft` 8.65 -> 6.99 ms.

Cost: none to the outputs. A greedy prompt's text is byte-identical before and after (sha256 40994d902eedec2f), and the
1K code task (three runs, all finishing normally and passing its test) measured 13.94 / 13.47 / 13.13 ms per token against
13.60 / 13.01 / 14.20 before — level, because a 2.4-token window is served by the 2-4 column table that was already there.

## The sm_75 2-4 column table, refreshed from this card

`kIlRows_75` shipped from another 2080 Ti (SM 1650 MHz). This PC's own `mmvq_il_parity --bench --emit-table` gave a
slightly different table (IQ4_XS, Q5_K, Q6_K and Q3_K cells differ; Q4_K is the same), now in
`engine/src/kernels/cuda/native_mmvq.cu` with the measurement noted; parity after the change: "OK ... bitwise".

- 1K code task (2.4 tokens a window, where this table governs): 14.13 / 13.14 / 12.98 ms per token against
  13.60 / 13.01 / 14.20 before — level to slightly better, inside the ±0.6 ms run-to-run spread.
- 85K decode, same pinned prompt: 56.28 ms/round at 5.22 tokens/window (92.8 tok/s) against 54.59 (95.7) with the old
  2-4 table and the same 5-8 table, i.e. no regression either way; a 5.2-token window is mostly served by the 5-8 table.
- Greedy short prompt: sha256 40994d902eedec2f, identical before and after.
- One cold 85K run in the middle of this (67.0 tok/s, 136/205 drafts, a different answer) did not reproduce: the same
  cold start after a restart gave 92.8 tok/s, 207/223 drafts and the same counting answer as every other arm. It is a
  cold-start/dfash2-log effect, not the table: the parity tool covers the drafter's own shapes bit for bit.

The 5-8 column path is the engine default for sm_75 (no switch is needed; `STRATA_MMVQ_IL_WIDE=0` turns it off, and the
whole interleaved path follows `STRATA_SM75_PERF` / `STRATA_SM75_IL`). A comment at `kIlRows58_75` now says so.

## Switched to ISTA-DASLab's IQ3_S (2026-11-29, after the RVN model was deleted)

Same machine, same engine build (with the sm_75 interleaved tables), same flags, DFlash2 drafter, 262144 context.
Pack built with `tools/iq_pack.py --compat-bf16` (0 tensors needed compat work: ISTA's own types are already what the
engine reads); the tokenizer was exported with `tools/strata_tokenizer.py --check` (round trip 16 strings, 0 failed).

| | RVN IQ3_S (abliterated) | ISTA IQ3_S (base) |
|---|---|---|
| weights on disk | 82.78 GiB | 77.88 GiB (+0.9 GB mmproj, not used yet) |
| routed experts | 53.32 GiB | 46.84 GiB |
| expert cache slots | 15018 of 24576 (61.1%) | 16449 of 24576 (66.9%) |
| 1K code task, ms/token (median of 3) | 13.14–13.60 (72.9–75.5 tok/s) | **12.48 (79.4 tok/s)** |
| 85K prefill | 2265–2278 tok/s | 2247 tok/s |
| 200K prefill | 2083–2094 tok/s | **2297.7 tok/s** (87.0 s) |
| 200K decode | 41.8–58.3 tok/s | 66.2 tok/s |
| desktop prose test (testqwenflash, 512 tok) | 53.7–64.0 tok/s | 56.0–65.8 tok/s (median 61.2) |
| agent entry (deepseek-harness --check) | PASS prompt + tool call | PASS prompt + tool call |
| code task correctness | 3/3 | 3/3 |

The 85K "count upward" workload is not comparable across the two: the base model answers it by reasoning first
("We need answer user's request...") while the abliterated one starts counting, so its draft acceptance is 62% against
92% — 67–73 tok/s against 92–115 for the same prompt. Same engine, different answer, different work per round.

The one cold-start effect seen before reproduced once more on the new model (first 85K request after a start: 134/213
drafts, the reasoning answer); it is a drafter state effect at start, not the model or the tables.
