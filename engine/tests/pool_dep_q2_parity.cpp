// CPU-only run_split_multi_native parity: old two-phase vs opt-in Q2 down dependencies.
// Build after: cmake --build build-cuda13-tests --target strata_kernels_cpu
// c++ -O3 -std=c++20 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_OWN_CPU_QUANT=1 \
//   -Iengine/include -Iengine/third_party/strata-ggml/ggml/include \
//   engine/tests/pool_dep_q2_parity.cpp -o /tmp/strata_pool_dep_q2_parity \
//   build-cuda13-tests/libstrata_kernels_cpu.a build-cuda13-tests/ggml/src/libggml-cpu.a \
//   build-cuda13-tests/ggml/src/libggml-base.a build-cuda13-tests/libstrata_quant.a -lm -pthread
// Run: /tmp/strata_pool_dep_q2_parity
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
namespace cpu = strata::kernels::cpu;
int main() {
    unsetenv("STRATA_VNNI_TIER");
    unsetenv("STRATA_NUMA_SPLIT");
    unsetenv("STRATA_NUMA_POOL");
    setenv("STRATA_POOL_DEP_Q2", "1", 1);
    ggml_cpu_init();
    int checks = 0;
    for (int gt : {22, 18, 21}) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(gt, 42, cpu::H, cpu::FF, f, err)) { std::fprintf(stderr,"fmt: %s\n",err.c_str()); return 1; }
        ggml_quantize_init((ggml_type)gt);
        std::vector<float> w((size_t)cpu::H*cpu::FF), im(cpu::H,1.f);
        for (size_t i=0;i<w.size();++i) w[i]=0.02f*std::sin(float(i)*0.017f);
        std::vector<uint8_t> blob(f.bytes);
        ggml_quantize_chunk((ggml_type)gt,w.data(),blob.data(),0,cpu::FF,cpu::H,im.data());
        ggml_quantize_chunk((ggml_type)gt,w.data(),blob.data()+f.up_off,0,cpu::FF,cpu::H,im.data());
        ggml_quantize_chunk((ggml_type)42,w.data(),blob.data()+f.down_off,0,cpu::H,cpu::FF,nullptr);
        // Same rows at distinct offsets, as the zero-copy cold-source override supplies.
        cpu::NativeFmt shifted=f;
        shifted.up_off+=64; shifted.down_off+=128; shifted.bytes+=128;
        std::vector<uint8_t> other(shifted.bytes);
        std::memcpy(other.data(),blob.data(),f.up_off);
        std::memcpy(other.data()+shifted.up_off,blob.data()+f.up_off,f.down_off-f.up_off);
        std::memcpy(other.data()+shifted.down_off,blob.data()+f.down_off,f.bytes-f.down_off);
        std::vector<std::vector<uint8_t>> act(6,std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<float> x(cpu::H);
        for(int t=0;t<6;++t) {
            for(int i=0;i<cpu::H;++i) x[i]=std::sin(float(i+13*t)*0.031f);
            cpu::native_quant_act(f,x.data(),act[t].data());
        }
        for (auto ar : {cpu::NativeArithmetic::Default,cpu::NativeArithmetic::WindowInvariant})
        for(int nt : {1,2,4,6}) for(int nj : {1,7}) {
            std::vector<cpu::ExpertJobMulti> jobs(nj);
            std::vector<float> out((size_t)nj*nt*cpu::H);
            for(int e=0;e<nj;++e) {
                jobs[e].blob=e%2?other.data():blob.data();
                jobs[e].fmt=e%2?&shifted:nullptr;
                jobs[e].nt=nt;
                for(int t=0;t<nt;++t) { jobs[e].nact[t]=act[t].data(); jobs[e].out[t]=out.data()+((size_t)e*nt+t)*cpu::H; }
            }
            setenv("STRATA_POOL_DEP","0",1);
            { cpu::ExpertPool p(3,false,false); p.run_split_multi_native(f,jobs.data(),nj,ar); }
            const auto ref=out;
            for(float v:ref) if(!std::isfinite(v)) { std::fprintf(stderr,"nonfinite\n"); return 1; }
            for(int workers : {1,3,6}) for(bool host : {false,true}) for(int tasks : {0,41}) {
                setenv("STRATA_POOL_DEP","1",1);
                cpu::ExpertPool p(workers,false,host,cpu::PoolAffinity::All,tasks);
                for(int repeat=0;repeat<3;++repeat) {
                    std::fill(out.begin(),out.end(),NAN);
                    p.run_split_multi_native(f,jobs.data(),nj,ar);
                    if(std::memcmp(ref.data(),out.data(),out.size()*sizeof(float))) {
                        std::fprintf(stderr,"FAIL gt=%d nt=%d nj=%d ar=%d workers=%d host=%d tasks=%d repeat=%d\n",gt,nt,nj,(int)ar,workers,host,tasks,repeat); return 1;
                    }
                    ++checks;
                }
            }
        }
        std::printf("PASS gu=%d down=42 nt=1,2,4,6 Default+WindowInvariant workers=1,3,6 mixed offsets\n",gt);
    }
    std::printf("PASS %d bitwise pool comparisons; VNNI tier unset\n",checks);
}
