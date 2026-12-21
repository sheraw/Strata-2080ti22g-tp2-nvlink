// Expert gate|up for Q6_K weights (included by kernels.cu after moe.cuh and moe_q4k.cuh). One lane takes one iqs of
// every 256-value block of a row: all eight 210-byte blocks (ql[128], qh[64], scales[16], d f16) are loaded into
// registers before the token loop, which is unrolled like the generic path. The dot and the reduction are the generic
// vec_dot_q6_K_q8_1 / job_store arithmetic in the same order, so the answers are the same bits as
// moe_launch<T_Q6_K>:
//   * the generic path calls vec_dot_q6_K_q8_1 for every block inside every token's loop (job_rows), re-reading the
//     row from L2 for each token: 2048 columns x 8 blocks + 210 bytes/block > 1 row of L2 slices, and the per-token
//     scalar loop keeps the row's blocks in the load queue.  The probe (strata-build/probe-q6/bench3, 2x RTX 2080 Ti,
//     2026-12-17, 512x2048 rows, 256 experts, T=1..16) measured the generic path against this kernel:
//     T=1 20.1 -> 18.6 us, T=4 67.0 -> 62.1, T=6 133.7 -> 88.9, T=8 253.5 -> 112.4, T=16 790.7 -> 187.2 us
//     (same bits, ndiff=0 at every T); 32 lanes a row / 128-thread blocks beat 256-thread blocks and 8/16-lane rows.
//   * a 210-byte block is 4-byte aligned only on even blocks (210 % 4 = 2): odd blocks read 32 bits as two 16-bit
//     loads, as get_int_b2 does.
namespace {

constexpr int Q6K_THREADS = 128, Q6K_LPR = 32, Q6K_ROWS = Q6K_THREADS / Q6K_LPR;
constexpr int Q6K_NB = N / 256;   // 256-value blocks a row

// 4 bytes at p; a4: p is 4-byte aligned (even blocks)
__device__ __forceinline__ int q6k_ld32(const char* p, bool a4) {
    if (a4) return *reinterpret_cast<const int*>(p);
    const unsigned short* q = reinterpret_cast<const unsigned short*>(p);
    return (int) ((unsigned) q[0] | ((unsigned) q[1] << 16));
}

// one lane's iqs (0..31) contribution to row [0, N): all Q6K_NB blocks' weights held, then each token's dots in
// block order. tmp[j] sums the blocks as the generic job_rows<T_Q6_K, 32, TT> does: tmp[j] += d * sumf with
// sumf = 0; sumf += d8[0] * (dp4a(vi0, u0) * sc0); sumf += d8[1] * (dp4a(vi1, u1) * sc1).
template <int TT>
__device__ __forceinline__ void q6k_row(const char* wrow, int iqs, int n, const block_q8_1* y, const int* ys, int y_stride,
                                        float* tmp) {
    const int bo = 4 * (iqs / 16) + (iqs % 16) / 8;                  // bq8_offset
    const int vsh = 2 * ((iqs % 16) / 8);                            // vh_shift
    const int qlo = 4 * iqs;                                         // get_int_b2(ql, iqs)
    const int qho = 32 * (iqs / 16) + 4 * (iqs % 8);                 // get_int_b2(qh, ...)
    const int soff = 8 * (iqs / 16) + (iqs % 16) / 4;                // scale_offset
    const int qw = iqs % 8;                                          // get_int_b4(..., iqs % QI8_1)
    int ql[Q6K_NB], qh[Q6K_NB], sc0[Q6K_NB], sc1[Q6K_NB];
    float dd[Q6K_NB];
#pragma unroll
    for (int b = 0; b < Q6K_NB; ++b) {
        const char* p = wrow + (size_t) b * 210;
        const bool a4 = (b & 1) == 0;
        const signed char* sc = reinterpret_cast<const signed char*>(p + 192);
        ql[b] = q6k_ld32(p + qlo, a4);
        qh[b] = q6k_ld32(p + 128 + qho, a4);
        sc0[b] = sc[soff];
        sc1[b] = sc[soff + 4];
        dd[b] = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(p + 208)));
    }
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        const block_q8_1* yb = y + (size_t) ys[j] * y_stride;
#pragma unroll
        for (int b = 0; b < Q6K_NB; ++b) {
            const block_q8_1* ybb = yb + b * 8;
            const int u0 = reinterpret_cast<const int*>(ybb[bo].qs)[qw];
            const int u1 = reinterpret_cast<const int*>(ybb[bo + 2].qs)[qw];
            const float d80 = __low2float(ybb[bo].ds), d81 = __low2float(ybb[bo + 2].ds);
            const int vl = ql[b], vh = qh[b] >> vsh;
            const int vi0 = qd_vsubss4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
            const int vi1 = qd_vsubss4(((vl >> 4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
            float sf = 0.0f;
            sf += d80 * (float) (qd_dp4a(vi0, u0, 0) * sc0[b]);
            sf += d81 * (float) (qd_dp4a(vi1, u1, 0) * sc1[b]);
            tmp[j] += dd[b] * sf;
        }
    }
}

// sd.rows: the launch's first sd_rows rows of blocks make the shared expert's swiglu and down (shexp_down_blocks,
// 128-thread blocks: its q8s_block runs THREADS/32 rows a block), first so they start first
template <int TT>
__global__ void __launch_bounds__(Q6K_THREADS) k_moe_gu_q6k(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                           const block_q8_1* __restrict__ y, float* __restrict__ out, const ShexpDown sd,
                                                           int sd_rows) {
    if ((int) blockIdx.y < sd_rows) {
        shexp_down_blocks<TT, Q6K_THREADS>(sd, blockIdx.y * gridDim.x + blockIdx.x, sd_rows * gridDim.x);
        return;
    }
    const int ji = blockIdx.y - sd_rows;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * Q6K_ROWS + threadIdx.x / Q6K_LPR, iqs = threadIdx.x % Q6K_LPR;
    const bool live = row < w.nrows;
    float tmp[TT] = {};
    if (live) q6k_row<TT>(moe_expert(w, jb.w) + (size_t) row * w.row_a, iqs, jb.n, y, jb.y, N / 32, tmp);
    job_store<Q6K_LPR, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

// k_moe_gu_q6k for BigJobs: the job's pairs MAXT at a time through the row
__global__ void __launch_bounds__(Q6K_THREADS) k_moe_gu_q6k_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                              const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int row = blockIdx.x * Q6K_ROWS + threadIdx.x / Q6K_LPR, iqs = threadIdx.x % Q6K_LPR;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int nb = min(MAXT, jb.n - b0);
        float tmp[MAXT] = {};
        if (live) q6k_row<MAXT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, iqs, nb, y, jb.y + b0, N / 32, tmp);
        job_store<Q6K_LPR>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
    }
}

void gu_q6k_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out,
                   cudaStream_t s, const ShexpDown& sd = ShexpDown{}) {
    if (w.ncols != N || w.row_a != (size_t) N / 256 * 210) throw std::runtime_error("moe gate|up q6_K: row layout");
    const int gx = (w.nrows + Q6K_ROWS - 1) / Q6K_ROWS, sd_blocks = (sd.rows + Q6K_THREADS / 32 - 1) / (Q6K_THREADS / 32);
    const int sd_rows = sd.rows ? (sd_blocks + gx - 1) / gx : 0;
    const dim3 grid(gx, njobs_max + sd_rows);
    switch (T) {
        case 1: k_moe_gu_q6k<1><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 2: k_moe_gu_q6k<2><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 3: k_moe_gu_q6k<3><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 4: k_moe_gu_q6k<4><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 5: k_moe_gu_q6k<5><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 6: k_moe_gu_q6k<6><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 7: k_moe_gu_q6k<7><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 8: k_moe_gu_q6k<8><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 9: k_moe_gu_q6k<9><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 10: k_moe_gu_q6k<10><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 11: k_moe_gu_q6k<11><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 12: k_moe_gu_q6k<12><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 13: k_moe_gu_q6k<13><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 14: k_moe_gu_q6k<14><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 15: k_moe_gu_q6k<15><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 16: k_moe_gu_q6k<16><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        default: throw std::runtime_error("moe gate|up q6_K: T out of range");
    }
}

}  // namespace
