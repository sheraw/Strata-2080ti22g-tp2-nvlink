#include "strata/kernels/expert_snapshot.hpp"
#include <cstring>

namespace strata::kernels {
struct SnapshotControl { int state, active; ExpertSnapshotHeader header; };
__device__ void copy_bytes(unsigned char* dst, const void* src, size_t n) {
    const auto* p = static_cast<const unsigned char*>(src);
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = p[i];
    __syncthreads();
}
__global__ void snapshot_before_kernel(void* buffer, ExpertSnapshotHeader h, const unsigned long long* ptr,
                                      const int32_t* start, const int32_t* count, const int32_t* dst,
                                      const int32_t* tok, const void* x) {
    auto* c = static_cast<SnapshotControl*>(buffer);
    if (threadIdx.x == 0) {
        c->active = c->state == 0 && *count > 0 && *count <= h.cap;
        if (c->active) { c->state = 1; c->header = h; }
    }
    __syncthreads();
    if (!c->active) return;
    auto* p = reinterpret_cast<unsigned char*>(c + 1);
    copy_bytes(p, count, 4); p += 4;
    copy_bytes(p, start, (h.cap + 1) * 4); p += (h.cap + 1) * 4;
    copy_bytes(p, dst, h.cap * 4); p += h.cap * 4;
    copy_bytes(p, tok, h.cap * 4); p += h.cap * 4;
    copy_bytes(p, x, h.tokens * (h.n_embd / 32) * 36); p += h.tokens * (h.n_embd / 32) * 36;
    // Read only live pointers: unused plan slots are allowed to contain arbitrary values.
    for (int g = 0; g < *count; ++g) copy_bytes(p + g * h.blob_bytes, reinterpret_cast<const void*>(ptr[g]), h.blob_bytes);
}
__global__ void snapshot_after_kernel(void* buffer, ExpertSnapshotHeader h, const void* scratch, const float* out) {
    auto* c = static_cast<SnapshotControl*>(buffer);
    if (!c->active) return;
    auto* p = reinterpret_cast<unsigned char*>(c + 1);
    p += 4 + (h.cap + 1) * 4 + h.cap * 8 + h.tokens * (h.n_embd / 32) * 36 + h.cap * h.blob_bytes;
    copy_bytes(p, out, h.cap * h.n_embd * 4); p += h.cap * h.n_embd * 4;
    const size_t off = 3 * ((h.cap * h.n_ff * 4 + 255) & ~size_t(255));
    copy_bytes(p, static_cast<const unsigned char*>(scratch) + off, h.cap * (h.n_ff / 32) * 36);
    if (threadIdx.x == 0) c->state = 2;
}
bool expert_snapshot_init(ExpertSnapshot& s, size_t max_payload, const char* path, std::string& err) {
    s.path = path; s.capacity = max_payload;
    auto e = cudaMalloc(&s.device, sizeof(SnapshotControl) + max_payload);
    if (e == cudaSuccess) e = cudaMemset(s.device, 0, sizeof(SnapshotControl) + max_payload);
    const int disarmed = -1;
    if (e == cudaSuccess) e = cudaMemcpy(s.device, &disarmed, 4, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = std::string("expert snapshot allocation: ") + cudaGetErrorString(e); return false; }
    return true;
}
bool expert_snapshot_arm(ExpertSnapshot& s, int64_t pos0, cudaStream_t cs, std::string& err) {
    if (!s.device || s.armed || pos0 < s.min_pos) return true;
    const auto e = cudaMemsetAsync(s.device, 0, 4, cs);
    if (e != cudaSuccess) { err = std::string("expert snapshot arm: ") + cudaGetErrorString(e); return false; }
    s.armed = true;
    return true;
}
void expert_snapshot_destroy(ExpertSnapshot& s) { if (s.device) cudaFree(s.device); s.device = nullptr; }
void expert_snapshot_before(ExpertSnapshot& s, const ExpertSnapshotHeader& h, const unsigned long long* p,
                            const int32_t* st, const int32_t* n, const int32_t* d, const int32_t* t, const void* x, cudaStream_t cs) {
    snapshot_before_kernel<<<1, 256, 0, cs>>>(s.device, h, p, st, n, d, t, x);
}
void expert_snapshot_after(ExpertSnapshot& s, const ExpertSnapshotHeader& h, const void* scratch, const float* out, cudaStream_t cs) {
    snapshot_after_kernel<<<1, 256, 0, cs>>>(s.device, h, scratch, out);
}
bool expert_snapshot_flush(ExpertSnapshot& s, std::string& err) {
    if (!s.device || s.written) return true;
    SnapshotControl c{};
    auto e = cudaMemcpy(&c, s.device, sizeof(c), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) { err = std::string("expert snapshot control: ") + cudaGetErrorString(e); return false; }
    if (c.state != 2) return true;
    size_t bytes = expert_snapshot_payload_bytes(c.header);
    if (bytes > s.capacity) { err = "expert snapshot exceeds allocation"; return false; }
    std::vector<unsigned char> host(bytes);
    e = cudaMemcpy(host.data(), static_cast<SnapshotControl*>(s.device) + 1, bytes, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) { err = std::string("expert snapshot payload: ") + cudaGetErrorString(e); return false; }
    FILE* f = std::fopen(s.path.c_str(), "wb");
    if (!f) { err = "cannot open expert snapshot: " + s.path; return false; }
    bool ok = std::fwrite(&c.header, sizeof(c.header), 1, f) == 1 && std::fwrite(host.data(), 1, bytes, f) == bytes;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) { err = "cannot write expert snapshot: " + s.path; return false; }
    s.written = true;
    std::fprintf(stderr, "strata: layer18 VRAM expert snapshot written: %s (%zu bytes)\n", s.path.c_str(), bytes);
    return true;
}
}
