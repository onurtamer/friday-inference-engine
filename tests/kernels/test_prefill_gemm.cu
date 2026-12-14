// Batched prefill GEMM (friday_prefill::gemmQ8) vs. the decode GEMV (gemvQ8) run
// token by token on the same int8 activations, for every supported weight type.
// Both form the same integer dot products; only the order of the fp32 additions
// differs, so the outputs should agree to about one fp16 rounding step.
// Usage: test_prefill_gemm
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "check.h"
#include "hpc_k_quants.h"
#include "prefill_kernels.h"

#define CUDA_OK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); return 2; } } while (0)

using friday_hpc::Q8Kind;

struct Layout { Q8Kind kind; const char* name; int values, bytes; std::vector<int> scale_offsets; };

static std::vector<uint8_t> randomWeights(const Layout& L, int N, int K, std::mt19937& rng) {
    const int blocks = K / L.values;
    std::vector<uint8_t> w((size_t)N * blocks * L.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(1e-3f, 1e-2f);
    for (auto& b : w) b = (uint8_t)byte(rng);
    for (size_t blk = 0; blk < (size_t)N * blocks; ++blk)
        for (int off : L.scale_offsets) {
            const half h = __float2half(sc(rng));
            std::memcpy(&w[blk * L.bytes + off], &h, 2);
        }
    return w;
}

// --bench [T]: time model-sized GEMMs (T tokens, default 512) and report the effective rate.
struct BenchCase { int li, K, N; const char* what; };
static int bench(const std::vector<Layout>& layouts, int T) {
    const std::vector<BenchCase> cases = {{2, 4096, 14336, "8B ffn_gate"}, {4, 14336, 4096, "8B ffn_down"},
                                          {0, 5120, 27648, "32B ffn_gate"}, {1, 27648, 5120, "32B ffn_down"}};
    std::mt19937 rng(1);
    for (const auto& c : cases) {
        const Layout& L = layouts[c.li];
        auto w = randomWeights(L, c.N, c.K, rng);
        uint8_t* d_w; half* d_y; int8_t* d_xq; float* d_xd;
        CUDA_OK(cudaMalloc(&d_w, w.size()));
        CUDA_OK(cudaMalloc(&d_y, (size_t)T * c.N * 2));
        CUDA_OK(cudaMalloc(&d_xq, (size_t)T * c.K));
        CUDA_OK(cudaMalloc(&d_xd, (size_t)T * c.K / 32 * 4));
        CUDA_OK(cudaMemcpy(d_w, w.data(), w.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d_xq, 1, (size_t)T * c.K));
        CUDA_OK(cudaMemset(d_xd, 0, (size_t)T * c.K / 32 * 4));
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        friday_prefill::gemmQ8(L.kind, d_w, d_xq, d_xd, T, c.K, c.N, d_y, c.N, nullptr);
        // One decode GEMV (one token) of the same matrix, for comparison.
        half* d_xh;
        CUDA_OK(cudaMalloc(&d_xh, (size_t)c.K * 2));
        CUDA_OK(cudaMemset(d_xh, 0, (size_t)c.K * 2));
        friday_hpc::ensureQ8Scratch(c.K, nullptr);
        friday_hpc::quantizeQ8(d_xh, c.K, nullptr);
        friday_hpc::gemvQ8(L.kind, d_w, d_y, c.K, c.N, nullptr, nullptr, nullptr, nullptr, nullptr);
        cudaEvent_t ga, gb;
        cudaEventCreate(&ga); cudaEventCreate(&gb);
        cudaEventRecord(ga);
        for (int i = 0; i < 10; ++i) friday_hpc::gemvQ8(L.kind, d_w, d_y, c.K, c.N, nullptr, nullptr, nullptr, nullptr, nullptr);
        cudaEventRecord(gb);
        CUDA_OK(cudaEventSynchronize(gb));
        float gms = 0;
        cudaEventElapsedTime(&gms, ga, gb);
        cudaFree(d_xh);
        const int iters = 10;
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) friday_prefill::gemmQ8(L.kind, d_w, d_xq, d_xd, T, c.K, c.N, d_y, c.N, nullptr);
        cudaEventRecord(b);
        CUDA_OK(cudaEventSynchronize(b));
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        ms /= iters;
        std::printf("%-14s %s T=%d K=%d N=%d: %.3f ms  %.1f TOPS  (one-token GEMV %.3f ms)\n", c.what, L.name, T,
                    c.K, c.N, ms, 2.0 * T * c.K * c.N / (ms * 1e-3) / 1e12, gms / 10);
        cudaFree(d_w); cudaFree(d_y); cudaFree(d_xq); cudaFree(d_xd);
    }
    return 0;
}

// Several host threads, each with its own non-blocking stream, run the same GEMMs
// at the same time (small-T with split-K and two-pass shapes, in a different
// order per thread so the per-stream scratch grows at different moments). The
// kernels are deterministic, so every output must equal the single-stream one
// bit for bit. Also: T = 0 / N = 0 calls are no-ops.
static bool multiStream(const std::vector<Layout>& layouts) {
    struct MS { int li, T, K, N; };
    const std::vector<MS> cases = {{2, 16, 14336, 256}, {4, 5, 4096, 512}, {2, 300, 512, 130},
                                   {4, 521, 768, 258}, {2, 29, 5120, 384}};
    constexpr int kThreads = 4, kRounds = 3;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    struct Buf { uint8_t* w; int8_t* xq; float* xd; std::vector<half> ref; };
    std::vector<Buf> bufs(cases.size());
    for (size_t c = 0; c < cases.size(); ++c) {
        const MS& m = cases[c];
        auto w = randomWeights(layouts[m.li], m.N, m.K, rng);
        std::vector<half> x((size_t)m.T * m.K);
        for (auto& v : x) v = __float2half(nd(rng));
        half *d_x, *d_y;
        if (cudaMalloc(&bufs[c].w, w.size()) || cudaMalloc(&d_x, x.size() * 2) || cudaMalloc(&bufs[c].xq, x.size()) ||
            cudaMalloc(&bufs[c].xd, x.size() / 32 * 4) || cudaMalloc(&d_y, (size_t)m.T * m.N * 2))
            return false;
        cudaMemcpy(bufs[c].w, w.data(), w.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
        friday_hpc::quantizeQ8Rows(d_x, m.T, m.K, bufs[c].xq, bufs[c].xd, nullptr);
        friday_prefill::gemmQ8(layouts[m.li].kind, bufs[c].w, bufs[c].xq, bufs[c].xd, m.T, m.K, m.N, d_y, m.N, nullptr);
        bufs[c].ref.resize((size_t)m.T * m.N);
        cudaMemcpy(bufs[c].ref.data(), d_y, bufs[c].ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaFree(d_x);
        cudaFree(d_y);
    }
    friday_prefill::gemmQ8(Q8Kind::Q4_K, bufs[0].w, bufs[0].xq, bufs[0].xd, 0, 512, 64, nullptr, 64, nullptr);
    friday_prefill::gemmQ8(Q8Kind::Q4_K, bufs[0].w, bufs[0].xq, bufs[0].xd, 4, 512, 0, nullptr, 0, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return false;

    std::atomic<int> mismatches{0}, errors{0};
    std::vector<std::thread> threads;
    for (int th = 0; th < kThreads; ++th) {
        threads.emplace_back([&, th] {
            cudaStream_t s;
            if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) { ++errors; return; }
            std::vector<half*> out(cases.size(), nullptr);
            for (size_t c = 0; c < cases.size(); ++c)
                if (cudaMalloc(&out[c], (size_t)cases[c].T * cases[c].N * 2) != cudaSuccess) { ++errors; return; }
            for (int r = 0; r < kRounds; ++r) {
                for (size_t i = 0; i < cases.size(); ++i) {
                    const size_t c = (i + th) % cases.size();
                    const MS& m = cases[c];
                    friday_prefill::gemmQ8(layouts[m.li].kind, bufs[c].w, bufs[c].xq, bufs[c].xd, m.T, m.K, m.N, out[c],
                                           m.N, s);
                }
                if (cudaStreamSynchronize(s) != cudaSuccess) { ++errors; return; }
                for (size_t c = 0; c < cases.size(); ++c) {
                    std::vector<half> got(bufs[c].ref.size());
                    cudaMemcpy(got.data(), out[c], got.size() * 2, cudaMemcpyDeviceToHost);
                    if (std::memcmp(got.data(), bufs[c].ref.data(), got.size() * 2) != 0) ++mismatches;
                }
                if (r == 0) friday_prefill::releaseScratch(s);   // later rounds grow it again
            }
            friday_prefill::releaseScratch(s);
            for (half* p : out) cudaFree(p);
            cudaStreamDestroy(s);
        });
    }
    for (auto& t : threads) t.join();
    friday_prefill::releaseAllScratch();
    for (auto& b : bufs) { cudaFree(b.w); cudaFree(b.xq); cudaFree(b.xd); }
    const bool ok = mismatches == 0 && errors == 0 && cudaGetLastError() == cudaSuccess;
    std::printf("multi-stream: %d threads x %d rounds x %zu GEMMs, mismatches %d, errors %d %s\n", kThreads, kRounds,
                cases.size(), mismatches.load(), errors.load(), ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    if (!friday_prefill::gemmQ8Supported(Q8Kind::Q4_K, 256)) {
        std::printf("SKIP: needs compute capability 8.0+\n");
        return 0;
    }
    const std::vector<Layout> layouts = {
        {Q8Kind::Q2_K, "q2_k", 256, 84, {80, 82}},  {Q8Kind::Q3_K, "q3_k", 256, 110, {108}},
        {Q8Kind::Q4_K, "q4_k", 256, 144, {0, 2}},   {Q8Kind::Q5_K, "q5_k", 256, 176, {0, 2}},
        {Q8Kind::Q6_K, "q6_k", 256, 210, {208}},    {Q8Kind::Q8_0, "q8_0", 32, 34, {0}},
    };
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench(layouts, argc > 2 ? std::atoi(argv[2]) : 512);
    struct Shape { int T, K, N; bool epi; };
    const std::vector<Shape> shapes = {{1, 512, 64, false}, {37, 1024, 200, false}, {130, 768, 96, true},
                                       // small-T GEMM sizes (T <= 32)
                                       {3, 512, 64, true}, {8, 1024, 200, false}, {13, 768, 96, true},
                                       {16, 512, 130, false}, {29, 768, 258, true},
                                       // model-sized K, few rows: split-K of the small-T GEMM
                                       {5, 4096, 512, true}, {16, 14336, 256, false}, {29, 5120, 384, true},
                                       // two-pass GEMM sizes (T >= 288); N, T not multiples of 4
                                       {300, 512, 130, false}, {521, 768, 258, true}};
    std::mt19937 rng(20261110);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (const auto& L : layouts) {
        for (const auto& S : shapes) {
            const int T = S.T, K = S.K, N = S.N;
            auto w = randomWeights(L, N, K, rng);
            std::vector<half> x((size_t)T * K), res((size_t)T * N);
            std::vector<float> bias(N);
            for (auto& v : x) v = __float2half(nd(rng));
            for (auto& v : res) v = __float2half(nd(rng));
            for (auto& v : bias) v = 0.1f * nd(rng);

            uint8_t* d_w; half *d_x, *d_ref, *d_y, *d_res; float *d_bias, *d_xd; int8_t* d_xq;
            CUDA_OK(cudaMalloc(&d_w, w.size()));
            CUDA_OK(cudaMalloc(&d_x, x.size() * 2));
            CUDA_OK(cudaMalloc(&d_ref, (size_t)T * N * 2));
            CUDA_OK(cudaMalloc(&d_y, (size_t)T * N * 2));
            CUDA_OK(cudaMalloc(&d_res, (size_t)T * N * 2));
            CUDA_OK(cudaMalloc(&d_bias, N * 4));
            CUDA_OK(cudaMalloc(&d_xq, (size_t)T * K));
            CUDA_OK(cudaMalloc(&d_xd, (size_t)T * K / 32 * 4));
            CUDA_OK(cudaMemcpy(d_w, w.data(), w.size(), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_res, res.data(), res.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_ref, res.data(), res.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_y, res.data(), res.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_bias, bias.data(), N * 4, cudaMemcpyHostToDevice));
            const float* b = S.epi ? d_bias : nullptr;

            // Reference: decode GEMV per token (residual in place, as the engine uses it).
            friday_hpc::ensureQ8Scratch(K, nullptr);
            for (int t = 0; t < T; ++t) {
                friday_hpc::quantizeQ8(d_x + (size_t)t * K, K, nullptr);
                half* yt = d_ref + (size_t)t * N;
                friday_hpc::gemvQ8(L.kind, d_w, yt, K, N, nullptr, nullptr, nullptr, b, S.epi ? yt : nullptr);
            }
            // Batched.
            friday_hpc::quantizeQ8Rows(d_x, T, K, d_xq, d_xd, nullptr);
            friday_prefill::gemmQ8(L.kind, d_w, d_xq, d_xd, T, K, N, d_y, N, nullptr, b, S.epi ? d_y : nullptr);
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaDeviceSynchronize());

            std::vector<half> ref((size_t)T * N), got((size_t)T * N);
            CUDA_OK(cudaMemcpy(ref.data(), d_ref, ref.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(got.data(), d_y, got.size() * 2, cudaMemcpyDeviceToHost));
            // max_rel: largest |difference| relative to the RMS of the reference. A
            // different summation order can move one fp16 rounding step of an
            // intermediate (before bias/residual), which a per-element relative
            // error would flag when the residual cancels it; a layout bug gives
            // differences of the order of the RMS.
            double num = 0, den = 0, max_abs = 0;
            int nonfinite = 0, exact = 0;
            double worst_r = 0, worst_g = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double r = __half2float(ref[i]), g = __half2float(got[i]);
                if (!std::isfinite(g)) { ++nonfinite; continue; }
                num += (g - r) * (g - r);
                den += r * r;
                if (g == r) ++exact;
                if (std::fabs(g - r) > max_abs) { max_abs = std::fabs(g - r); worst_r = r; worst_g = g; }
            }
            const double rel = std::sqrt(num / (den > 0 ? den : 1e-300));
            const double max_rel = max_abs / std::sqrt(den / ref.size() + 1e-30);
            // Small T runs the multi-token GEMV (up to 3..6 tokens by type): the decode
            // GEMV's operations per token, so the result must be exact.
            const char* mt_env = std::getenv("FRIDAY_GEMM_MT_T");
            const bool mt = T <= (mt_env ? std::atoi(mt_env) : 3);
            const bool ok = nonfinite == 0 && rel < 1e-3 && max_rel < 1e-2 && (!mt || exact == (int)ref.size());
            std::printf("%-5s T=%-4d K=%-5d N=%-4d %s rel_l2=%.2e max_rel=%.2e exact=%.1f%% %s\n", L.name, T, K, N,
                        S.epi ? "bias+res" : "plain   ", rel, max_rel, 100.0 * exact / ref.size(),
                        ok ? "PASS" : "FAIL");
            if (!ok) std::printf("      worst element: ref %.6g got %.6g\n", worst_r, worst_g);
            CHECK(ok);
            cudaFree(d_w); cudaFree(d_x); cudaFree(d_ref); cudaFree(d_y); cudaFree(d_res);
            cudaFree(d_bias); cudaFree(d_xq); cudaFree(d_xd);
        }
    }
    CHECK(multiStream(layouts));
    return CHECK_RESULT();
}
