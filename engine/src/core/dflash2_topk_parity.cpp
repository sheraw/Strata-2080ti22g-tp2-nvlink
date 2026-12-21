// Exact GPU check of DFlash2's hierarchical top-16 against stable CPU ordering.
// No model, pack, or external fixture is needed.
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <numeric>
#include <vector>

namespace {
constexpr int K = strata::kernels::kDf2TopK;

bool cuda_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "dflash2_topk_parity: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

bool run_case(int n, int rows, bool with_map) {
    const size_t count = (size_t)n * rows;
    std::vector<float> h_logits(count);
    std::vector<int32_t> h_map(n);
    // Small integer-valued scores create many exact ties. Inject infinities and
    // deliberately repeated maxima at different chunk boundaries as well.
    for (int i = 0; i < n; ++i) {
        h_map[i] = (int32_t)((i * 7919LL + 23) % 100003);
    }
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < n; ++i) {
            const uint32_t h = (uint32_t)(i * 2654435761u + r * 2246822519u);
            h_logits[(size_t)r * n + i] = (float)((h >> 27) % 19) - 9.0f;
        }
        if (n > 0) h_logits[(size_t)r * n] = std::numeric_limits<float>::infinity();
        if (n > 1) h_logits[(size_t)r * n + 1] = std::numeric_limits<float>::infinity();
        for (int b = 1; b < 64; ++b) {
            const int i = (int)(((int64_t)n * b) / 64);
            if (i < n) h_logits[(size_t)r * n + i] = 100.0f;
        }
        if (n > 16) h_logits[(size_t)r * n + n - 1] = -std::numeric_limits<float>::infinity();
    }

    float *d_logits = nullptr, *d_val = nullptr;
    int32_t *d_map = nullptr, *d_tok = nullptr;
    uint32_t* d_scratch = nullptr;
    cudaStream_t stream = nullptr;
    const size_t scratch_words = (size_t)rows * strata::kernels::kDf2TopBlocks * K * 2;
    bool ok = cuda_ok(cudaMalloc((void**)&d_logits, count * sizeof(float)), "alloc logits") &&
              cuda_ok(cudaMalloc((void**)&d_val, (size_t)rows * K * sizeof(float)), "alloc values") &&
              cuda_ok(cudaMalloc((void**)&d_tok, (size_t)rows * K * sizeof(int32_t)), "alloc tokens") &&
              cuda_ok(cudaMalloc((void**)&d_scratch, scratch_words * sizeof(uint32_t)), "alloc scratch") &&
              cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    if (ok && with_map) ok = cuda_ok(cudaMalloc((void**)&d_map, (size_t)n * sizeof(int32_t)), "alloc map");
    if (ok) ok = cuda_ok(cudaMemcpyAsync(d_logits, h_logits.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream), "upload logits");
    if (ok && with_map) ok = cuda_ok(cudaMemcpyAsync(d_map, h_map.data(), (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "upload map");
    if (ok) {
        try {
            strata::kernels::df2_topk(d_logits, n, with_map ? d_map : nullptr, rows, d_scratch, d_val, d_tok, stream);
            ok = cuda_ok(cudaGetLastError(), "launch topk") && cuda_ok(cudaDeviceSynchronize(), "sync topk");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "dflash2_topk_parity: launch threw: %s\n", e.what());
            ok = false;
        }
    }
    std::vector<float> got_val((size_t)rows * K);
    std::vector<int32_t> got_tok((size_t)rows * K);
    if (ok) ok = cuda_ok(cudaMemcpy(got_val.data(), d_val, got_val.size() * sizeof(float), cudaMemcpyDeviceToHost), "download values") &&
                 cuda_ok(cudaMemcpy(got_tok.data(), d_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "download tokens");
    if (stream) cudaStreamDestroy(stream);
    if (d_scratch) cudaFree(d_scratch);
    if (d_tok) cudaFree(d_tok);
    if (d_map) cudaFree(d_map);
    if (d_val) cudaFree(d_val);
    if (d_logits) cudaFree(d_logits);
    if (!ok) return false;

    for (int r = 0; r < rows; ++r) {
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const float va = h_logits[(size_t)r * n + a], vb = h_logits[(size_t)r * n + b];
            return va > vb || (va == vb && a < b);
        });
        for (int k = 0; k < K; ++k) {
            const size_t p = (size_t)r * K + k;
            const float want_v = k < n ? h_logits[(size_t)r * n + order[k]] : -std::numeric_limits<float>::infinity();
            const int32_t want_tok = k < n ? (with_map ? h_map[order[k]] : order[k]) : 0;
            if (got_val[p] != want_v || got_tok[p] != want_tok) {
                std::fprintf(stderr,
                             "dflash2_topk_parity: mismatch n=%d rows=%d map=%d row=%d rank=%d got=(%.9g,%d) want=(%.9g,%d)\n",
                             n, rows, (int)with_map, r, k, got_val[p], got_tok[p], want_v, want_tok);
                return false;
            }
        }
    }
    std::printf("ok n=%d rows=%d map=%d\n", n, rows, (int)with_map);
    return true;
}
}  // namespace

int main() {
    int devices = 0;
    const cudaError_t de = cudaGetDeviceCount(&devices);
    if (de != cudaSuccess || devices == 0) {
        std::fprintf(stderr, "dflash2_topk_parity: no CUDA device available (skip)\n");
        (void)cudaGetLastError();
        return 77;
    }
    // Small and odd sizes exercise partial chunks; large sizes exercise the
    // full 64-way hierarchy and its maximum supported vocabulary.
    constexpr int sizes[] = {1, 15, 16, 17, 63, 64, 65, 255, 256, 257, 4095, 4096, 4097,
                             65535, 65536, 262144};
    for (int n : sizes) {
        const int rows = n >= 65535 ? 2 : (n >= 4095 ? 3 : 8);
        if (!run_case(n, rows, false) || !run_case(n, rows, true)) return 1;
    }
    std::puts("dflash2_topk_parity: PASS");
    return 0;
}
