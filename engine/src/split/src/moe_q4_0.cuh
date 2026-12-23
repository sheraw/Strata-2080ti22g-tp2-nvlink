// Q4_0 down expert kernel (included by kernels.cu after moe.cuh).  2026-12-21.
//
// The q6natd pack's MoE down projections are Q4_0: 32-value blocks {d f16, qs[16]} (210-deep n_in=2048 -> 64 blocks/row).
// The generic path (moe_launch<T_Q4_0>, k_moe_down_shfl) calls unit_dot<T_Q4_0, DN_U=32> once per token inside the
// loop, reloading each 18-byte block from L2 until the row is done.  Here each thread owns one 32-value unit of one
// row, the block is loaded ONCE and held in registers, then the token loop calls the same vec_dot_q4_0_q8_1 (vdot)
// with the same iqs order as unit_dot<T_Q4_0, 32>, and the units are summed in the same fixed order as k_moe_down
// (part[j][thread], s += part[k]): => bitwise equal to moe_launch<T_Q4_0> down.
namespace {

constexpr int Q40_DN_THREADS = 256;

// one unit's arithmetic == unit_dot<T_Q4_0, 32>: qi/vdr = 8/2 = 4 vdots at iqs = 0,2,4,6, block base kbx = u
template <int TT>
__device__ __forceinline__ void q40_unit_dots(const char* wrow, int u, int n, const block_q8_1* hq, const int* ys, int y_stride,
                                              float* tmp) {
    const block_q4_0* wb = reinterpret_cast<const block_q4_0*>(wrow) + u;
    block_q4_0 wl;                      // hoist the block (d + 16 nibble bytes) out of the token loop
    wl.d = wb->d;
#pragma unroll
    for (int k = 0; k < 16; ++k) wl.qs[k] = wb->qs[k];
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        const int yrow = ys ? ys[j] : j;        // !PRE: hq rows are the job's own tokens 0..n-1
        const block_q8_1* yrowp = hq + (size_t) yrow * y_stride;
        float s = 0.f;
        // unit_dot<T_Q4_0,32>: qi/vdr = QI4_0/VDR_Q4_0 = 4/2 = 2 vdots, iqs = 2*i = 0 and 2, kbx = u
#pragma unroll
        for (int i = 0; i < 2; ++i) s += vec_dot_q4_0_q8_1(&wl, yrowp + u, 0, 2 * i);
        tmp[j] += s;
    }
}

// down: one block = 4 rows of a job's expert matrix; the job's q8_1 h rows (from the swiglu gu) live in g_moe_hq
// (made by k_moe_h, the PRE path) for n >= 2, or are made here in shared memory for n == 1 (as k_moe_down does).
template <int TT, bool PRE>
__global__ void __launch_bounds__(Q40_DN_THREADS) k_moe_down_q40(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                                 const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    // C2 2026-12-22: hq is only used by the !PRE (n==1) path; the PRE path (production verify,
    // n>=2) reads g_moe_hq instead. Sizing hq to 1 row for PRE drops static smem from ~9 KB to
    // ~0.6 KB, so blocks/SM go from 4 (smem-capped, 50% occupancy) to the thread/register cap
    // (up to 8 = 100%) — more loads in flight for this memory-latency-bound kernel. Arithmetic
    // untouched (PRE never touches hq): bit-identical by construction.
    __shared__ block_q8_1 hq[PRE ? 1 : MAXT][DN_MAXB];
    extern __shared__ float dn_part[];   // [TT][Q40_DN_THREADS]
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int ffs = w.ncols, nb = ffs / DN_U, n = jb.n;
    const int rpb = Q40_DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    if constexpr (!PRE) {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nb; q += Q40_DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
        __syncthreads();
    } else {
        // the PRE path reads g_moe_hq directly (as k_moe_down_shfl PRE does); copy into hq not needed
    }
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    float tmp[TT] = {};
    if (live) {
        const char* wr = moe_expert(w, jb.w) + (size_t) row * w.row_a;
        if constexpr (PRE)
            q40_unit_dots<TT>(wr, u, n, &g_moe_hq[0][0], jb.y, DN_MAXB, tmp);
        else
            q40_unit_dots<TT>(wr, u, n, n ? &hq[0][0] : nullptr, nullptr, DN_MAXB, tmp);
    }
    for (int j = 0; j < TT && j < n; ++j) dn_part[j * Q40_DN_THREADS + threadIdx.x] = tmp[j];
    __syncthreads();
    for (int e = threadIdx.x; e < n * rpb; e += Q40_DN_THREADS) {
        const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
        if (orow >= w.nrows) continue;
        float s = 0.f;
        for (int k = 0; k < nb; ++k) s += dn_part[j * Q40_DN_THREADS + rr * nb + k];
        out[(size_t) jb.out[j] * w.nrows + orow] = s;
    }
}

void down_q40_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                     cudaStream_t s) {
    const int nb = w.ncols / DN_U;
    if (nb <= 0 || Q40_DN_THREADS % nb != 0 || nb > DN_MAXB) throw std::runtime_error("moe down q4_0: units per row");
    const int rpb = Q40_DN_THREADS / nb;
    const dim3 grid((w.nrows + rpb - 1) / rpb, njobs_max);
    const size_t smem = (size_t) T * Q40_DN_THREADS * sizeof(float);
    const float* gu = (const float*) in;
    const bool pre = T >= 2;
    if (pre) {
        if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe down q4_0: more pairs than g_moe_hq holds");
        const int nh = njobs_max * nb;
        k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>(gu, w.ncols, njobs_max);
    }
#define Q40_CASE(t) case t: if (pre) k_moe_down_q40<t, true><<<grid, Q40_DN_THREADS, smem, s>>>(w, jobs, njobs, gu, out); \
                           else k_moe_down_q40<t, false><<<grid, Q40_DN_THREADS, smem, s>>>(w, jobs, njobs, gu, out); break;
    switch (T) {
        Q40_CASE(1) Q40_CASE(2) Q40_CASE(3) Q40_CASE(4) Q40_CASE(5) Q40_CASE(6) Q40_CASE(7) Q40_CASE(8)
        Q40_CASE(9) Q40_CASE(10) Q40_CASE(11) Q40_CASE(12) Q40_CASE(13) Q40_CASE(14) Q40_CASE(15) Q40_CASE(16)
        default: throw std::runtime_error("moe down q4_0: T out of range");
    }
#undef Q40_CASE
}

}  // namespace
