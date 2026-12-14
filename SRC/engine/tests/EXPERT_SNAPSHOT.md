# Real expert call snapshot and replay

This diagnostic is opt-in and CUDA-only. It is intended for raw IQ3_XXS (type 18) and IQ3_S (type 21) native experts. Hadamard and nibble-converted slots are refused. It supports the ordinary `Verifier::run` path, including serial layer splits. Batch and pipelined launch APIs do not arm or flush snapshots.

Capture with the same engine build and model configuration used for the intended test:

```sh
STRATA_EXPERT_SNAPSHOT=/absolute/path/layer18.expsnap \
STRATA_EXPERT_SNAPSHOT_LAYER=18 \
STRATA_EXPERT_SNAPSHOT_MIN_POS=80000 \
  <existing engine invocation>
```

The path variable enables capture. Layer defaults to 18, and minimum window position defaults to 80000. A warmup below this position cannot claim the snapshot. A device latch retains only the first nonempty VRAM grouped call after arming. The first token group wins if a window has two groups. The entire chosen call is captured, not the complete layer/window.

Before that call, a CUDA kernel copies input q8_1, group starts/count, entry destination/token routing and all live expert blobs into private device storage. After the call, a second kernel copies the output and down-input q8_1 (`hq`) from scratch. Captured graphs contain these kernels and no host copy or file operation. Subsequent graph executions preserve the first snapshot. The existing end-of-window stream synchronization precedes all D2H and file writes. Capturing adds substantial device memory and copying: it is a correctness diagnostic, not a timing configuration.

The snapshot has a fixed-width versioned header and raw payload. Payload order is count, starts, destination rows, token rows, input q8_1, blobs, output floats, hq. Blob slots beyond the live group count are zero. Output/hq outside active routing entries are unspecified and ignored by replay. Original device pointers are deliberately not serialized; replay recreates them for its own allocation. No GGUF is needed to replay.

Build the `expert_snapshot_replay` target in the existing CUDA build tree. Run:

```sh
<build-dir>/expert_snapshot_replay /absolute/path/layer18.expsnap 100
```

The tool selects automatic expert mode (`-1`) in both arms. It forces the existing IQ3 GU-only override off, then toggles `native_expert_set_sm75_moe_fused` between reference and candidate; down EXPDEC is disabled identically in both arms. The candidate fuses gate/up, SwiGLU and q8_1 quantization for IQ3_XXS/IQ3_S 2560x640 layouts on sm75, then exercises the unchanged production down dispatcher as part of the same full call. This is a full-path candidate for measuring the combined call, not a new down kernel; any down-phase benefit is unclaimed. It compares every active output float bitwise with the captured output and with reference, plus active hq bytes. Nonfinite output fails. Each arm reports full-call timing, not isolated GU timing. It also separately captures both arms as CUDA graphs, verifies their active outputs and hq against the snapshot, and reports four alternating trials' mean graph timing. Graphs contain fixed inputs/routing; this is not an end-to-end latency benchmark. Exit 0 means all comparisons passed; 1 means differences; 2 means input/runtime errors. Historical IQ3 GU-only results are not evidence for this distinct candidate; run both real type-18/20 and type-21/42 snapshots to establish parity/performance. No GPU build or run has been performed for this change.

Parity requires matching GPU arithmetic and build options. The header records CUDART version and native types/shape, but it does not contain a git revision, original mode selection, all environment overrides or GPU model. Preserve the engine git revision, CMake cache, GPU identity and complete environment alongside the snapshot. Replay with the same settings, including EXPDEC GU selection and all expert layout overrides. A snapshot from fused-GU-enabled production may disagree with the reference arm if the candidate changes arithmetic; the tool reports each comparison separately. This binary diagnostic format is local little-endian data and has no stable cross-version or cross-ABI compatibility promise. Snapshots include model weight bytes and real activation data.
