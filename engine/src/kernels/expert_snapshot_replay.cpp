// Offline replay of a real grouped call. No GGUF or server required.
#include "strata/kernels/expert_snapshot.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
using namespace strata::kernels;
namespace strata::kernels {
void native_expert_set_sm75_moe_fused(int on);
void native_expert_set_sm75_iq3_lookahead(int on);
void native_expert_set_sm75_iq3_padded(int on);
uint64_t native_expert_sm75_iq3_lookahead_launches();
}
static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Device {
    void* p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n)); }
    ~Device() { cudaFree(p); }
    void upload(const void* src, size_t n) { check(cudaMemcpy(p, src, n, cudaMemcpyHostToDevice)); }
};
int main(int argc, char** argv) try {
    const bool combined_ab = argc == 4 && std::strcmp(argv[3], "--combined") == 0;
    const bool lookahead_ab = combined_ab || (argc == 4 && std::strcmp(argv[3], "--lookahead") == 0);
    const bool padded_ab = combined_ab || (argc == 4 && std::strcmp(argv[3], "--padded") == 0);
    if (argc < 2 || argc > 4 || (argc == 4 && !lookahead_ab && !padded_ab)) {
        std::fprintf(stderr, "usage: expert_snapshot_replay snapshot [iters=100] [--lookahead|--padded|--combined]\n"); return 2;
    }
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) throw std::runtime_error("cannot open snapshot");
    ExpertSnapshotHeader h;
    if (std::fread(&h, sizeof(h), 1, f) != 1 || h.magic != 0x3150414e53505845ull || h.version != 1 ||
        !h.cap || h.cap > 160 || !h.tokens || h.tokens > 16 || !h.n_embd || h.n_embd > 16384 ||
        !h.n_ff || h.n_ff > 16384 || h.n_ff % 32 || h.n_embd % 32 || h.blob_bytes > (1ull << 28))
        throw std::runtime_error("invalid snapshot header");
    const auto L = native_expert_layout(h.gu_type, h.d_type, h.n_embd, h.n_ff);
    if (L.bytes != h.blob_bytes || (h.gu_type != 18 && h.gu_type != 21) ||
        (h.d_type != 20 && h.d_type != 42) || h.n_embd != 2560 || h.n_ff != 640)
        throw std::runtime_error("layout/build mismatch (expected IQ3_XXS/IQ3_S with IQ4_NL/Q2_0 at 2560x640)");
    std::vector<uint8_t> data(expert_snapshot_payload_bytes(h));
    if (std::fread(data.data(), 1, data.size(), f) != data.size() || std::fgetc(f) != EOF) throw std::runtime_error("snapshot size mismatch");
    std::fclose(f);
    size_t off = 0;
    auto take = [&](size_t n) { auto* p = data.data() + off; off += n; return p; };
    auto i32 = [](const uint8_t* p, size_t i) { int32_t v; std::memcpy(&v, p + i * 4, 4); return v; };
    auto* count = take(4); auto* start = take((h.cap + 1) * 4);
    auto* dst = take(h.cap * 4); auto* tok = take(h.cap * 4);
    const size_t xb = h.tokens * (h.n_embd / 32) * 36, ob = h.cap * h.n_embd * 4, qb = h.cap * (h.n_ff / 32) * 36;
    auto* x = take(xb); auto* blobs = take(h.cap * h.blob_bytes); auto* golden = take(ob); auto* golden_q = take(qb);
    const int groups = i32(count, 0);
    if (groups < 1 || groups > (int)h.cap) throw std::runtime_error("invalid group count");
    std::vector<int> entries;
    for (int g = 0; g < groups; ++g) {
        int a = i32(start,g), b = i32(start,g+1);
        if (a < 0 || b < a || b > (int)h.cap) throw std::runtime_error("invalid starts");
        for (int e = a; e < b; ++e) {
            if (i32(dst,e) < 0 || i32(dst,e) >= (int)h.cap || i32(tok,e) < 0 || i32(tok,e) >= (int)h.tokens)
                throw std::runtime_error("invalid routing");
            entries.push_back(e);
        }
    }
    Device db(h.cap*h.blob_bytes), dx(xb), ds((h.cap+1)*4), dd(h.cap*4), dt(h.cap*4), dn(4), dp(h.cap*8);
    Device scratch(native_expert_scratch_bytes(h.cap,h.n_ff)), out(ob);
    db.upload(blobs,h.cap*h.blob_bytes); dx.upload(x,xb); ds.upload(start,(h.cap+1)*4); dd.upload(dst,h.cap*4); dt.upload(tok,h.cap*4); dn.upload(count,4);
    std::vector<unsigned long long> ptr(h.cap,0);
    for (int g=0;g<groups;++g) ptr[g]=(unsigned long long)static_cast<uint8_t*>(db.p)+g*h.blob_bytes;
    dp.upload(ptr.data(),h.cap*8);
    cudaStream_t cs; check(cudaStreamCreate(&cs));
    int iters = argc > 2 ? std::atoi(argv[2]) : 100;
    if (iters < 1 || iters > 100000) throw std::runtime_error("iters must be 1..100000");
    native_expert_set_mode(-1,0); // retain automatic down-mode selection in both arms
    const auto original_params = native_expert_expdec_params();
    auto params = original_params; params.down = 0; native_expert_set_expdec_params(params);
    if (entries.empty()) throw std::runtime_error("snapshot contains no active entries");
    auto select_arm = [&](int arm) {
        native_expert_set_iq3_fused_gu(0);
        native_expert_set_sm75_moe_fused((lookahead_ab || padded_ab) ? 1 : arm);
        native_expert_set_sm75_iq3_lookahead(lookahead_ab ? arm : 0);
        native_expert_set_sm75_iq3_padded(padded_ab ? arm : 0);
    };
    auto check_dispatch = [&](uint64_t before, int arm) {
        if (lookahead_ab && native_expert_sm75_iq3_lookahead_launches() - before != (uint64_t)arm)
            throw std::runtime_error("unexpected IQ3 lookahead dispatch (requires sm75, expert mode 4 and unstrided routing)");
        if (padded_ab && !combined_ab && native_expert_sm75_iq3_lookahead_launches() != before)
            throw std::runtime_error("lookahead unexpectedly active during padded-layout replay");
    };
    if (lookahead_ab) std::puts("IQ3 lookahead A/B: fused baseline vs fused + packed-weight lookahead");
    if (padded_ab) std::puts("IQ3 activation pitch A/B: fused baseline vs fused + padded shared Q8_1 token stride");
    bool failed = false;
    std::vector<uint8_t> reference(ob), reference_q(qb), got(ob), got_q(qb);
    auto run = [&] { native_expert_grouped(L,(unsigned long long*)dp.p,(int32_t*)ds.p,(int32_t*)dn.p,(int32_t*)dd.p,(int32_t*)dt.p,h.cap,h.cap,dx.p,scratch.p,(float*)out.p,cs,h.grid); };
    for (int arm=0;arm<2;++arm) {
        select_arm(arm);
        const uint64_t before = native_expert_sm75_iq3_lookahead_launches();
        check(cudaMemsetAsync(out.p,0xff,ob,cs)); check(cudaMemsetAsync(scratch.p,0xff,native_expert_scratch_bytes(h.cap,h.n_ff),cs));
        run(); check(cudaStreamSynchronize(cs));
        check_dispatch(before, arm);
        check(cudaMemcpy(got.data(),out.p,ob,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_q.data(),(uint8_t*)scratch.p+expert_snapshot_hq_offset(h.cap,h.n_ff),qb,cudaMemcpyDeviceToHost));
        size_t output_diff=0,hq_diff=0,arm_diff=0,arm_hq_diff=0;
        for (int e: entries) {
            size_t row=(size_t)i32(dst,e)*h.n_embd*4;
            for(size_t j=0;j<h.n_embd;++j) {
                float v; std::memcpy(&v,got.data()+row+j*4,4);
                output_diff += !std::isfinite(v) || std::memcmp(got.data()+row+j*4,golden+row+j*4,4)!=0;
                if(arm) arm_diff += std::memcmp(got.data()+row+j*4,reference.data()+row+j*4,4)!=0;
            }
            const size_t qrow=(size_t)e*(h.n_ff/32)*36;
            for(size_t j=0;j<(h.n_ff/32)*36;++j) {
                hq_diff += got_q[qrow+j]!=golden_q[qrow+j];
                if(arm) arm_hq_diff += got_q[qrow+j]!=reference_q[qrow+j];
            }
        }
        if(!arm) { reference=got; reference_q=got_q; }
        for(int i=0;i<10;++i) run();
        cudaEvent_t a,b; check(cudaEventCreate(&a)); check(cudaEventCreate(&b)); check(cudaEventRecord(a,cs));
        for(int i=0;i<iters;++i) run();
        check(cudaEventRecord(b,cs)); check(cudaEventSynchronize(b)); float ms=0; check(cudaEventElapsedTime(&ms,a,b));
        cudaEventDestroy(a); cudaEventDestroy(b);
        std::printf("arm=%d layer=%llu groups=%d entries=%zu cap=%llu output_vs_golden=%zu hq_bytes_vs_golden=%zu output_vs_ref=%zu hq_bytes_vs_ref=%zu full_call_us=%.3f\n",arm,(unsigned long long)h.layer,groups,entries.size(),(unsigned long long)h.cap,output_diff,hq_diff,arm_diff,arm_hq_diff,1000.0*ms/iters);
        failed |= output_diff || hq_diff || arm_diff || arm_hq_diff;
    }
    std::printf("capture_CUDART=%llu replay_CUDART=%d; bitwise parity is only expected with matching build/arithmetic/GPU configuration\n",(unsigned long long)h.cuda_runtime,CUDART_VERSION);
    // Production uses CUDA graphs. Capture each arm separately: a host-side setter
    // after capture cannot change the kernel nodes already recorded in a graph.
    cudaGraph_t graphs[2]{}; cudaGraphExec_t execs[2]{};
    for (int arm=0; arm<2; ++arm) {
        select_arm(arm);
        run(); check(cudaStreamSynchronize(cs));
        const uint64_t before = native_expert_sm75_iq3_lookahead_launches();
        check(cudaStreamBeginCapture(cs,cudaStreamCaptureModeThreadLocal));
        run(); check(cudaStreamEndCapture(cs,&graphs[arm]));
        check_dispatch(before, arm);
        check(cudaGraphInstantiate(&execs[arm],graphs[arm],nullptr,nullptr,0));
    }
    for (int arm=0; arm<2; ++arm) {
        check(cudaMemsetAsync(out.p,0xff,ob,cs));
        check(cudaMemsetAsync(scratch.p,0xff,native_expert_scratch_bytes(h.cap,h.n_ff),cs));
        check(cudaGraphLaunch(execs[arm],cs)); check(cudaStreamSynchronize(cs));
        check(cudaMemcpy(got.data(),out.p,ob,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_q.data(),(uint8_t*)scratch.p+expert_snapshot_hq_offset(h.cap,h.n_ff),qb,cudaMemcpyDeviceToHost));
        size_t diff=0,qdiff=0;
        for (int e:entries) {
            const size_t row=(size_t)i32(dst,e)*h.n_embd*4;
            for(size_t j=0;j<h.n_embd;++j) {
                float v; std::memcpy(&v,got.data()+row+j*4,4);
                diff += !std::isfinite(v) || std::memcmp(got.data()+row+j*4,golden+row+j*4,4)!=0;
            }
            const size_t qrow=(size_t)e*(h.n_ff/32)*36;
            for(size_t j=0;j<(h.n_ff/32)*36;++j) qdiff += got_q[qrow+j]!=golden_q[qrow+j];
        }
        failed |= diff || qdiff;
        std::printf("graph arm=%d output_vs_golden=%zu hq_bytes_vs_golden=%zu\n",arm,diff,qdiff);
    }
    double times[2]{};
    for(int trial=0;trial<4;++trial) for(int slot=0;slot<2;++slot) {
        const int arm=(trial+slot)%2;
        for(int i=0;i<10;++i) check(cudaGraphLaunch(execs[arm],cs));
        cudaEvent_t a,b; check(cudaEventCreate(&a)); check(cudaEventCreate(&b)); check(cudaEventRecord(a,cs));
        for(int i=0;i<iters;++i) check(cudaGraphLaunch(execs[arm],cs));
        check(cudaEventRecord(b,cs)); check(cudaEventSynchronize(b)); float ms=0; check(cudaEventElapsedTime(&ms,a,b));
        times[arm]+=1000.0*ms/iters;
        cudaEventDestroy(a);cudaEventDestroy(b);
    }
    std::printf("graph full_call_us reference=%.3f candidate=%.3f paired_mean_trials=4\n",times[0]/4,times[1]/4);
    for(int arm=0;arm<2;++arm){cudaGraphExecDestroy(execs[arm]);cudaGraphDestroy(graphs[arm]);}
    native_expert_set_iq3_fused_gu(-1);
    native_expert_set_sm75_moe_fused(-1);
    native_expert_set_sm75_iq3_lookahead(-1);
    native_expert_set_sm75_iq3_padded(-1);
    native_expert_set_expdec_params(original_params);
    check(cudaStreamDestroy(cs)); return failed ? 1 : 0;
} catch(const std::exception& e) { std::fprintf(stderr,"expert snapshot replay: %s\n",e.what()); return 2; }
