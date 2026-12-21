# Split engine on Turing (sm_75): the 64 KiB GDN prompt layout

**Status:** maintained local change. Patch: `diagnostics/patches/0001-split-gdn-64kb-sm75.patch`
(file `engine/src/split/src/gdn_prompt.cuh`, four lines).

## What it changes

`k_gdn_ch_rec` keeps the GDN recurrent state's columns in shared memory. The layout constants were chosen per
backend: 32 columns / 256 threads on CUDA (sized for sm_86's 99 KiB), and 16 columns / 128 threads on HIP
(sized for gfx12's 64 KiB). The change makes builds below sm_80 take the 64 KiB layout as well:

```c
#if FNX_HIP || FNX_ARCH < 80
constexpr int GCH = 32, GCB = 16, GCH_THREADS = 256, GCR_THREADS = 128, GCH_REC_BLOCKS_PER_HEAD = HS / GCB;
#else
constexpr int GCH = 32, GCB = 32, GCH_THREADS = 256, GCR_THREADS = 256, GCH_REC_BLOCKS_PER_HEAD = HS / GCB;
#endif
```

At this model's head size (`HS = 128`, `engine/src/split/src/model.hpp`) the budget is
`4·(2·GCH·(HS+1) + HS·GCB + 4·GCH·GCB + GCH_PREP_FLOATS)`:

| layout | shared memory | fits 64 KiB |
| --- | ---: | --- |
| 32 columns (sm_86 default) | 72.6 KiB | no |
| 16 columns (this change) | **56.6 KiB** | yes |

The 16-column layout is the one the upstream code already ships for gfx12, and its comment states every output's
sum runs in the same order as with 32 columns ("the results are bit-identical to the CUDA build's layout"). The
change therefore selects an upstream-maintained layout; it does not introduce new arithmetic.

## Why it is required

Without it, a 4-card split build for sm_75 loads the model onto all four cards and then fails at the first
prompt:

```
ERR gdn_prompt: shared memory: invalid argument
```

`cudaFuncSetAttribute(k_gdn_ch_rec, cudaFuncAttributeMaxDynamicSharedMemorySize, GCH_REC_SMEM)` returns that
error on Turing because 72.6 KiB exceeds the card's 64 KiB. Verified on the unmodified 0.2.23 tree
(`/media/linger/plextor/Strata_ori`, `build-ori`): the pristine `strata-split-4` fails exactly there.

## How it is verified

1. Numeric check against the engine's own reference kernel, `FNX_PF_GDN_CHECK=1` (row-by-row GDN on the same
   inputs, largest difference over the largest value):

   ```
   gdn check: C 1100, outputs 1.57e-06, end state 1.71e-06
   ... (17 checks)
   gdn check: C 1100, outputs 5.85e-06, end state 9.11e-06
   ```

   Outputs 0.6e-6 … 5.9e-6, end state up to 1.8e-5: fp32 reassociation magnitude, not a logic error.

2. The engine then reports `READY 262144` with `sums between them fp16`, 4 cards, K/V pool 449856 positions,
   and answers a sanity prompt correctly (asked for one sentence on the photoelectric effect: answered
   accurately, `finish=stop`).

## Limits

- Upstream marks the 4-card split as "builds and passes the CPU checks but has not been validated on hardware";
  these are the first runs of it on this machine.
- Cross-card sums are fp16 by default (`FNX_RING_F32=1` switches decode to fp32: 77 tok/s instead of 105 on the
  prose task). The prompt path's sums are fp16 on every setting.
- Build: `-DSTRATA_BUILD_SPLIT=ON -DSTRATA_SPLIT_CARDS=4 -DSTRATA_SPLIT_ARCH=75` with `CMAKE_CUDA_ARCHITECTURES=75-real`.
  On this tree the CUDA split target also needed `strata_kernels_cpu` in its link libraries
  (`engine/src/split/CMakeLists.txt`, one guarded line); the pristine tree linked without it.

## Measured (this machine, 2x RTX 2080 Ti... 4x RTX 2080 Ti 22 GB, ISTA IQ3_S, DFlash2/MTP, context 262144)

Engine stdin protocol, no HTTP, one cold start per context, counting task, 256 new tokens:

| context | prefill | decode |
| --- | ---: | ---: |
| 85K (84,997 tokens) | 1,888 tok/s | 167.7 tok/s |
| 200K (199,974 tokens) | 1,777 tok/s | 146.0 tok/s |

Two-card layer split on the same task and model, for comparison: 2,269 / 2,283 tok/s prefill and 98.6 / 102.0
tok/s decode.
