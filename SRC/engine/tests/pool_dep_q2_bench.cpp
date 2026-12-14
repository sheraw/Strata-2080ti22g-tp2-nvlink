// Fixed-work CPU supply benchmark. Build with the same includes/libraries as pool_dep_q2_parity.cpp.
// Run: /tmp/strata_pool_dep_q2_bench > diagnostics/pool_dep_q2_fixed_work.csv
// Each case runs dep=0 then dep=1 once; synthetic resident weights, warm cache, no GPU or I/O.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
namespace cpu = strata::kernels::cpu;
int main() {
    unsetenv("STRATA_VNNI_TIER");
    unsetenv("STRATA_NUMA_SPLIT");
    unsetenv("STRATA_NUMA_POOL");
    setenv("STRATA_POOL_DEP_Q2", "1", 1);
    ggml_cpu_init();
    setvbuf(stdout, nullptr, _IOLBF, 0);
    constexpr int reps=200, warmup=20;
    std::printf("gu,down,nt,jobs,workers,host,tasks,reps,off_us_call,on_us_call,on_over_off,bitwise_equal\n");
    for(int gt : {22,18,21}) {
        cpu::NativeFmt f;
        std::string err;
        if(!cpu::native_fmt(gt,42,cpu::H,cpu::FF,f,err)) return 1;
        ggml_quantize_init((ggml_type)gt);
        std::vector<float> w((size_t)cpu::H*cpu::FF), im(cpu::H,1.f);
        for(size_t i=0;i<w.size();++i) w[i]=0.02f*std::sin(float(i)*0.017f);
        // Distinct expert allocations avoid all jobs aliasing the same weight cache lines.
        std::vector<std::vector<uint8_t>> blobs(3,std::vector<uint8_t>(f.bytes));
        for(int e=0;e<3;++e) {
            ggml_quantize_chunk((ggml_type)gt,w.data(),blobs[e].data(),0,cpu::FF,cpu::H,im.data());
            ggml_quantize_chunk((ggml_type)gt,w.data(),blobs[e].data()+f.up_off,0,cpu::FF,cpu::H,im.data());
            ggml_quantize_chunk((ggml_type)42,w.data(),blobs[e].data()+f.down_off,0,cpu::H,cpu::FF,nullptr);
        }
        std::vector<std::vector<uint8_t>> act(4,std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<float> x(cpu::H);
        for(int t=0;t<4;++t) {
            for(int i=0;i<cpu::H;++i) x[i]=std::sin(float(i+13*t)*0.031f);
            cpu::native_quant_act(f,x.data(),act[t].data());
        }
        for(int nt : {1,2,3,4}) for(int nj : {1,3}) {
            std::vector<cpu::ExpertJobMulti> jobs(nj);
            std::vector<float> out((size_t)nj*nt*cpu::H), ref;
            for(int e=0;e<nj;++e) {
                jobs[e].blob=blobs[e].data(); jobs[e].nt=nt;
                for(int t=0;t<nt;++t) { jobs[e].nact[t]=act[t].data(); jobs[e].out[t]=out.data()+((size_t)e*nt+t)*cpu::H; }
            }
            double us[2];
            for(int dep : {0,1}) {
                setenv("STRATA_POOL_DEP",dep?"1":"0",1);
                cpu::ExpertPool p(9,false,false,cpu::PoolAffinity::All,0);
                for(int r=0;r<warmup;++r) p.run_split_multi_native(f,jobs.data(),nj);
                const auto t0=std::chrono::steady_clock::now();
                for(int r=0;r<reps;++r) p.run_split_multi_native(f,jobs.data(),nj);
                us[dep]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/reps;
                if(!dep) {
                    ref=out;
                    for(float v:ref) if(!std::isfinite(v)) return 2;
                } else if(std::memcmp(ref.data(),out.data(),out.size()*sizeof(float))) return 3;
            }
            std::printf("%d,42,%d,%d,9,0,0,%d,%.3f,%.3f,%.6f,1\n",gt,nt,nj,reps,us[0],us[1],us[1]/us[0]);
        }
    }
}
