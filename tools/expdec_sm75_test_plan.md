# sm75 selected-format GU EXPDEC test plan

Prepared by static inspection. No GPU command or build was run by this delegated agent. Lead's completed production sampling selected GU type 22 (IQ2_S): 2299 ms total, versus 1619 ms for type 18. The implemented candidate therefore accepts only STRATA_SM75_EXPDEC_GU_TYPE=22; all other values leave the selected-format experiment disabled. Earlier type-18 diagnostic examples below document the considered alternative and must not be used to claim the selected candidate ran. Lead will build and execute the type-22 tests.

## Existing build and benchmark

The existing `build-cuda13-tests` cache is Release, Ninja, CUDA 13.2, `CMAKE_CUDA_ARCHITECTURES=75-real`. From the workspace root, after any concurrent integration build completes:

```bash
cmake --build build-cuda13-tests --target expdec_bench native_expert_bench -j 2
```

`expdec_bench` is EXCLUDE_FROM_ALL (engine/CMakeLists.txt:815). Its arguments are `reps device groups pairs choices shape`. With `groups=10 shape=real`, every token selects all ten experts: the four cells have exactly G=10, T=1..4 entries per expert, and 10*T total expert-token entries. With `groups=20 shape=both`, it additionally tests deterministic mixed group occupancy and all-singleton experts, but G varies across T. Do not call its T "accepted tokens": it is the supplied input window width.

## Existing implementation: diagnostic mode-0 comparison only

These commands work with the existing implementation and test EXPDEC against mode 0. They do not establish a benefit against the production sm75 mode-4 GU path. Choose one family below, based on production sampling, rather than running both by default.

```bash
env STRATA_EXP_MODE=0 STRATA_GU_SWIGLU=0 STRATA_EXPERT_V2=0 STRATA_EXPERT_V2K=0 STRATA_NO_SUB16_GU=0 STRATA_DOWN_WS=0 STRATA_SM86_DOWN_WS=0 STRATA_EXPDEC_DOWN=0 STRATA_IQ_STAGE_GRID=1 STRATA_IQ_STAGE_TABLES=0 STRATA_DISPATCH_STATS=0 build-cuda13-tests/expdec_bench 100 0 10 '18/20,18/42' 'def,dec:r1:b4:w0:x0:g0:m800' real

env STRATA_EXP_MODE=0 STRATA_GU_SWIGLU=0 STRATA_EXPERT_V2=0 STRATA_EXPERT_V2K=0 STRATA_NO_SUB16_GU=0 STRATA_DOWN_WS=0 STRATA_SM86_DOWN_WS=0 STRATA_EXPDEC_DOWN=0 STRATA_IQ_STAGE_GRID=1 STRATA_IQ_STAGE_TABLES=0 STRATA_DISPATCH_STATS=0 build-cuda13-tests/expdec_bench 100 0 10 '22/20,22/42' 'def,dec:r1:b4:w0:x0:g0:m800' real
```

Set codebook staging flags to the production values if different. Hold those flags constant in both variants. For a broader occupancy check, replace the groups argument 10 with 20 and `real` with `both`. The benchmark always iterates T=1..4.

The benchmark's `gu_us` is phase 1: GU plus SwiGLU plus q8_1, not pure GU. `down_us` is phase 2. Full-call time is the primary metric. The benchmark compares the entire final output with `memcmp`; exit status must be zero and every candidate must say `identical`. It compares only pointer-pool offset zero for parity, while timing rotates through a cold pool of at least 96 MiB. It uses random valid quantized blocks, not real model weights. Five full-call timing rounds and three phase rounds run sequentially per choice; repeat fresh processes in alternating order before claiming a performance effect.

## Required production comparison: selected GU family, original mode and down

A minimal opt-in implementation can add a selected GU type (one of 18 or 22) and dispatch that format to `expdec_gu` before the mode-4 GU branch. Keep the selection scoped to the GU phase; do not change `em0`, `sm75_down_em`, `d_rows`, or the down dispatch. In particular, production's automatic mode 4 can revert down to mode 0 for cap_groups > 30. Preserve that rule by leaving `STRATA_EXP_MODE` unset in the production comparison and using the exact same production sm75 PERF/EXP settings in both variants.

Implemented guard contract: `STRATA_SM75_EXPDEC_GU_TYPE=18` or `22`, unset/0 disables. Match the current device to sm75, the exact selected L.gu_type, !nib_layout(L), EXPDEC enabled, !g_old_kernels, and expdec_gu_ok(L). Keep GU_SWIGLU excluded when the selected EXPDEC path will run. Retain existing g_exp_phase conditions. Call expdec_gu once and use its boolean to skip the existing GU dispatch; leave activation quantization and down exactly where they are. For em0 == 0, retain the existing fallback EXPDEC path and avoid calling it twice. A dispatch note must distinguish selected-format EXPDEC from mode-4 GU, since gu_form=3 alone only identifies separate GU/activation.

Under that proposed guard, the existing `expdec_bench` can compare mode-4 baseline with selected GU EXPDEC in one process: `def` calls native_expert_set_expdec(0), while `dec` enables it. Thus the new guard must require EXPDEC enabled. After rebuilding the implemented opt-in guard, run:

```bash
env -u STRATA_EXP_MODE STRATA_SM75_PERF=1 STRATA_SM75_EXP=1 STRATA_SM75_EXPDEC_GU_TYPE=18 STRATA_GU_SWIGLU=0 STRATA_EXPERT_V2=0 STRATA_EXPERT_V2K=0 STRATA_NO_SUB16_GU=0 STRATA_EXPDEC_DOWN=0 STRATA_DOWN_WS=0 STRATA_SM86_DOWN_WS=0 STRATA_DISPATCH_STATS=0 build-cuda13-tests/expdec_bench 300 0 10 '18/20,18/42' 'def,dec:r1:b4:w0:x0:g0:m800,def' real
```

For type 22, change the selected-type setting to 22 and pairs to `22/20,22/42`. Before executing, unset inherited `STRATA_EXP_MODE`; this is necessary to preserve automatic production down selection. Use production values for the remaining environment variables, with the same values across def/dec. Test selected-type exclusion by running a nonselected pair: both choices must retain the mode-4 GU kernel. Test cap_groups > 30 with `groups=20 shape=both`; the singleton T=4 cell has cap_groups=40 and should retain automatic mode-0 down, identically in both variants.

The repeated `def` choice brackets the candidate within one process. Its result map overwrites the prior def entry, but the printed rows retain both; compare the candidate against both baselines, not the optional decomposition summary. Do not change multiple EXPDEC tuning fields until the initial r1/b4/w0 candidate passes and shows a repeatable full-call effect. Only then consider r2 or rb tuning one at a time.

## Real-weight parity and fixed-work check

`native_expert_bench <GGUF shard> <layer list> <G> <entries per group> <ref mode> <mode> [iters]` loads deterministic real experts and compares final FP32 output bytes in one process (engine/src/kernels/native_expert_bench.cpp:139-156). It fixes all groups to the supplied entries per group (1..8), and `BENCH_CAP` optionally fixes launch capacity independently. It calls native_expert_set_mode explicitly, so use mode 4 for both sides when checking the proposed selective guard; it will not exercise automatic down fallback.

`BENCH_EXPDEC_AB=1` now toggles EXPDEC off for the reference and on for the candidate, independently of the mode arguments, and forces down EXPDEC off for both arms. This applies to parity and interleaved timing. Leave modes at `-1 -1` and unset STRATA_EXP_MODE to preserve the production automatic down rule (the paragraph above about explicit mode 4 describes an optional fixed-mode diagnostic). Example, after setting SHARD and LAYERS to the actual model shard and selected-format layer list:

```bash
env -u STRATA_EXP_MODE BENCH_EXPDEC_AB=1 BENCH_CAP=40 STRATA_SM75_PERF=1 STRATA_SM75_EXP=1 STRATA_SM75_EXPDEC_GU_TYPE=18 STRATA_GU_SWIGLU=0 STRATA_EXPDEC_DOWN=0 build-cuda13-tests/native_expert_bench "${SHARD:?}" "${LAYERS:?}" 10 4 -1 -1 300
```

For type 22, set STRATA_SM75_EXPDEC_GU_TYPE=22 and choose only matching layers. Repeat with T=1,2,3,4,5,8 and production-like BENCH_CAP values 10,20,30,40 as applicable. Hold G/T/cap constant across the two arms. A one-time `strata expdec` note plus the dispatch note `sm75 selected EXPDEC GU type ...` provide selection evidence; the baseline arm must have EXPDEC off. A nonselected family under mode4 must retain its original GU kernel. No benchmark runs have been performed.

## Acceptance and interpretation

Require no CUDA errors, zero differing final output bytes in every tested cell, unchanged down dispatch, and evidence the selected GU kernel actually changed. Include empty groups, PCIe-offset entry ranges, group lengths 1..4, and lengths 5..8 in a later scoped parity harness before broader production use. Existing expdec_bench covers only 1..4 entries and start[0]=0.

Report actual G, per-group occupancy, total expert-token entries, format pair, selected GU implementation, automatic down mode, build revision, and full-call time. A group is an expert; an entry is one token routed to an expert. Expert activation rows = entries, GU scalar outputs = entries*2*640, down scalar outputs = entries*2560. Cap values and graph host dispatch counts are not actual expert-row counts.

A production selective run should keep all other formats, fusion decisions, down dispatch, inputs, token count, and routing fixed. Use the sample-free same-build full inference run for final throughput confirmation. Kernel timestamps and phase-only timing locate work but do not by themselves establish an end-to-end benefit.
