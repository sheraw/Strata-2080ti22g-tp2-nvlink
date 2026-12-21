// FNX_OP_TIME=1: per-operator GPU timing of decode windows (card 0, CUDA events). Only active while an eager window
// runs (FNX_EAGER=1, or a dump callback): events recorded during a graph capture replay without a time. Every
// FNX_OP_TIME_W (default 100) windows it prints one mean-ms-per-window line per operator plus the window's total, and
// resets. A per-op segment is wall time on the card's stream between two events: in eager mode it also holds any host
// launch gap between the previous kernel's end and this one's start, so the small operators read high; the large ones
// (heads, attention, routing, GDN, MoE) dominate and their relative shares stand.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace fnx {
namespace optime {

struct Pair {
    cudaEvent_t a = nullptr, b = nullptr;
    int dev = 0;
};
struct Seg {
    std::string name;
    int pair = 0, dev = 0;
};
struct Tot {
    std::string name;
    int dev = 0;
    double ms = 0;
    long n = 0;
};
struct State {
    bool init = false, on = false, inwin = false;
    int card = -1, nwin_pr = 100;
    std::vector<Pair> pool;
    std::vector<int> free_l[64];
    std::vector<Seg> segs;
    std::vector<Tot> tot;
    int nw = 0;
    double wall = 0;
};
State& state();   // one instance for all translation units (engine_common.cu)
inline bool on() {
    State& s = state();
    if (!s.init) {
        s.init = true;
        const char* e = std::getenv("FNX_OP_TIME");
        s.on = e != nullptr && e[0] != '\0' && e[0] != '0';
        const char* w = std::getenv("FNX_OP_TIME_W");
        if (w && std::atoi(w) > 0) s.nwin_pr = std::atoi(w);
    }
    return s.on;
}
// the current call is inside an eager window (both cards are profiled)
inline bool prof() {
    State& s = state();
    return s.on && s.inwin;
}
inline void frame_end(double gpu_ms);
inline void begin_frame(int dev) {
    if (!on()) return;
    State& s = state();
    s.card = dev;
    s.inwin = true;
}
inline void end_frame(double gpu_ms) {
    State& s = state();
    if (!s.on || !s.inwin) return;
    s.inwin = false;
    frame_end(gpu_ms);
}
inline int take_pair(int dev) {
    State& s = state();
    if (dev < 0 || dev >= 64) return -1;
    if (!s.free_l[dev].empty()) {
        const int i = s.free_l[dev].back();
        s.free_l[dev].pop_back();
        return i;
    }
    Pair p;
    p.dev = dev;
    if (cudaEventCreate(&p.a) != cudaSuccess || cudaEventCreate(&p.b) != cudaSuccess) return -1;
    s.pool.push_back(p);
    return (int) s.pool.size() - 1;
}
inline void begin(const char* name, cudaStream_t st) {
    State& s = state();
    int dev = 0;
    cudaGetDevice(&dev);
    const int i = take_pair(dev);
    if (i < 0) return;
    cudaEventRecord(s.pool[(size_t) i].a, st);
    s.segs.push_back(Seg{name, i, dev});
}
inline void end(cudaStream_t st) {
    State& s = state();
    if (s.segs.empty()) return;
    cudaEventRecord(s.pool[(size_t) s.segs.back().pair].b, st);
}
// called after the window's streams are done
inline void frame_end(double gpu_ms) {
    State& s = state();
    if (!s.on) return;
    int cur = -1;
    cudaGetDevice(&cur);
    for (const Seg& g : s.segs) {
        if (g.dev != cur) cudaSetDevice(g.dev);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, s.pool[(size_t) g.pair].a, s.pool[(size_t) g.pair].b);
        cur = g.dev;
        Tot* t = nullptr;
        for (Tot& x : s.tot)
            if (x.name == g.name && x.dev == g.dev) {
                t = &x;
                break;
            }
        if (!t) {
            s.tot.push_back(Tot{g.name, g.dev, 0.0, 0});
            t = &s.tot.back();
        }
        t->ms += ms;
        ++t->n;
        s.free_l[(size_t) g.dev].push_back(g.pair);
    }
    s.segs.clear();
    ++s.nw;
    s.wall += gpu_ms;
    if (s.nw < s.nwin_pr) return;
    std::vector<Tot> v = s.tot;
    std::sort(v.begin(), v.end(), [](const Tot& a, const Tot& b) { return a.ms > b.ms; });
    std::fprintf(stderr, "optime: %d windows, window gpu mean %.2f ms; per window (op: ms, calls):", s.nw, s.wall / s.nw);
    double sum = 0;
    for (const Tot& t : v) sum += t.ms / s.nw;
    for (const Tot& t : v)
        std::fprintf(stderr, " %s@%d: %.2f x%ld", t.name.c_str(), t.dev, t.ms / s.nw, t.n / s.nw);
    std::fprintf(stderr, " | sum %.2f ms\n", sum);
    s.tot.clear();
    s.nw = 0;
    s.wall = 0;
}

}  // namespace optime
}  // namespace fnx
