# Offline verify-window record and replay

`STRATA_VERIFY_WINDOW_RECORD=PATH` and `STRATA_VERIFY_WINDOW_REPLAY=PATH`
are off by default. They use the engine's serial `--serve` stdin protocol,
including its existing multi-GPU layer-split verifier chain. No HTTP server is
needed. Use a fresh engine process for each arm and send exactly one cold `GEN`.

Record runs the real greedy decode window policy and drafter. It saves only
windows whose `commit` and `wait_commit` succeeded: position, T, input token IDs,
raw output IDs before any replacement, n_keep, and a final_R byte hash using the
same FNV seed as `--window-hashes`. The file starts with version 1, the full prompt
IDs, max_new, context and window capacity. A final `END` count marks completion.
Existing record files are refused. Truncated files and prompt/settings/trajectory
mismatches are refused during replay.

Replay reads the same prompt through the ordinary prefill path. After prefill it
runs a separate loop over the recorded windows. It does not choose windows,
execute a decode drafter, or calculate acceptance. It compares every raw output
and final_R hash before committing the recorded n_keep. DFlash2 and model
allocations remain live, and prompt processing still fills the drafter context.
This preserves those allocations for a comparison; it does not guarantee equal
free VRAM or identical allocation order across builds.

This first version requires serial greedy requests, `--batch 0`,
`--pipeline-windows 0`, `--adapt-swaps 0`, `--adapt-async 0`,
`--prompt-cache 0`, and an explicit fixed `--pcie-frac`. It rejects probabilistic
speculation, overlap, foresight swap slots (`STRATA_FS_SLOTS`), forced outputs, request penalties/bias/hold, warm prompt
reuse and merged admission. Static residency differs from production runs with
adaptive swaps enabled. It does not change any production default.

Capture is performed on every stage before decode timing and reported separately.
The stderr diagnostic reports `capture_ms`, `verify_ms`, `commit_ms`, and
`trace_io_ms`. Commit timing includes `wait_commit`; trace I/O includes residual
readback, hashing and record writing. Ordinary `DONE` wall time still includes
other request work. Record's verify/commit fields exclude drafting; replay has no
decode drafting. Capturing all widths can use more VRAM than lazy capture and can
fail rather than fall back to another trajectory.

Matching raw outputs and final_R bytes is evidence about those observations.
This is not a snapshot of recurrent, KV, indexer, PLE, residency or drafter state,
and it does not prove complete state equivalence. Hashes are diagnostic checksums,
not cryptographic identities. The header does not identify model weight bytes;
keep the model files, engine options, environment and prompt identical between
arms and archive the commands with the trace.

For the existing 85K supply code prompt, use its already rendered/tokenized
prompt IDs, with the same chat template, in a comma/whitespace token file. Do not
substitute a new filler prompt or retokenize with a different template. Set paths
and the existing two-card split/model arguments first:

```sh
ENGINE=/absolute/path/to/diagnostic/strata
TOKENS=/absolute/path/to/supply-code85k.tokens.txt
TRACE=/absolute/path/to/supply-code85k.windows.txt
PACK='/media/linger/Local disk/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S/pack'
MODEL='/media/linger/Local disk/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf'
PLE='/media/linger/Local disk/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf'
# Use the actual established split and DFlash2 model arguments here.
# Keep --spec 6 and the same DFlash2 pack in both arms.
COMMON=(--pack "$PACK" --native "$MODEL" --ple-gguf "$PLE"
  --expert-profile data/expert-profile-ista-iq3_s.bin --expert-cache auto
  --max-context 262144 --kv int8 --prefill auto --spec 6
  --pipeline-windows 0 --batch 0 --adapt-swaps 0 --adapt-async 0
  --prompt-cache 0 --pcie-frac 0.25)
# Append the existing --layer-split / --split-device / --draft dflash2 /
# --draft-model arguments to COMMON, exactly as used by the two-card engine.
python3 tools/verify_window_run.py --engine "$ENGINE" --tokens-file "$TOKENS" \
  --mode record --trace "$TRACE" --max-new 2500 -- "${COMMON[@]}"
python3 tools/verify_window_run.py --engine "$ENGINE" --tokens-file "$TOKENS" \
  --mode replay --trace "$TRACE" --max-new 2500 -- "${COMMON[@]}"
```

The runner sends one `GEN` after `READY`, waits for `DONE`, then sends `QUIT`.
It creates no HTTP listener and does not stop or reconfigure a running service.
Run these commands only when the GPU resources are available. The CUDA sm75 diagnostic was built and exercised on this workstation with the 84,957-token code prompt. A 301-window, 852-output-token trace replayed through the two-card serial chain with matching raw outputs and final_R hashes in both reference and IQ3 GU-only candidate. The generated code passed the task verifier. This is a fixed-residency diagnostic, not a production end-to-end speed claim; timing and command evidence is under `diagnostics/compute/replay-corrected/window-full/`. Other backends were not built.
