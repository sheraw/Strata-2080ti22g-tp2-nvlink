#pragma once
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::kernels {
// Local diagnostic format, versioned and little-endian; not a portable model format.
struct ExpertSnapshotHeader {
    uint64_t magic = 0x3150414e53505845ull; // EXPSNAP1
    uint64_t version = 1, layer = 18, tokens = 0, cap = 0, grid = 0;
    uint64_t n_embd = 0, n_ff = 0, blob_bytes = 0;
    int32_t gu_type = -1, d_type = -1;
    uint64_t cuda_runtime = CUDART_VERSION;
};
inline size_t expert_snapshot_hq_offset(size_t cap, size_t ff) { return 3 * ((cap * ff * 4 + 255) & ~size_t(255)); }
inline size_t expert_snapshot_payload_bytes(const ExpertSnapshotHeader& h) {
    return 4 + (h.cap + 1) * 4 + h.cap * 8 + h.tokens * (h.n_embd / 32) * 36 +
           h.cap * h.blob_bytes + h.cap * h.n_embd * 4 + h.cap * (h.n_ff / 32) * 36;
}
struct ExpertSnapshot {
    void* device = nullptr;
    size_t capacity = 0;
    std::string path;
    bool written = false, armed = false;
    int layer = 18;
    int64_t min_pos = 80000;
};
// Allocation and flushing are HOST operations, only outside stream capture.
bool expert_snapshot_init(ExpertSnapshot&, size_t max_payload, const char* path, std::string& err);
void expert_snapshot_destroy(ExpertSnapshot&);
bool expert_snapshot_arm(ExpertSnapshot&, int64_t pos0, cudaStream_t, std::string& err);
void expert_snapshot_before(ExpertSnapshot&, const ExpertSnapshotHeader&, const unsigned long long*, const int32_t*,
                            const int32_t*, const int32_t*, const int32_t*, const void*, cudaStream_t);
void expert_snapshot_after(ExpertSnapshot&, const ExpertSnapshotHeader&, const void* scratch, const float* out, cudaStream_t);
bool expert_snapshot_flush(ExpertSnapshot&, std::string& err); // caller already synchronized the owning stream
}
