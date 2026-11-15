// Batched (prefill) kernels; see prefill_kernels.h.

#include "prefill_kernels.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

using friday_hpc::Q8Kind;

// Block tile: 64 weight rows x 128 tokens, 128 values of K per step (4 blocks of
// 32, the activation scale granularity). 8 warps in a 2 x 4 grid, each 32 rows x
// 32 tokens = 2 x 4 mma tiles (16 x 8). ~39 KB of shared memory: 2 blocks per SM.
constexpr int BM = 64, BT = 128, BK = 128, LDS = BK + 16, THREADS = 256;

// Per 32-value block b of a weight row the tile holds integers q and
//   value = ws * (q, or sc0 * q | sc1 * q per 16 for the "split" types) - min term
// The 16-byte row padding puts the 8 rows read by one fragment load in different banks.
struct Smem {
    int8_t w[BM][LDS];
    int8_t x[BT][LDS];   // int8 activations
    float ws[BM][4];     // main scale per 32 values
    float wm[BM][8];     // min per 16 (Q2_K) or per 32 in [0..3] (Q4_K, Q5_K)
    int wsc[BM][8];      // integer sub-scale per 16 (Q3_K, Q6_K)
    float xd[BT][4];     // activation scale per 32 values
    float xm[BT][8];     // activation scale * sum per 16 values (min term)
};
static_assert(sizeof(Smem) <= 48 * 1024, "prefill GEMM tile exceeds static shared memory");

__host__ __device__ constexpr int sbBytes(Q8Kind k) {
    return k == Q8Kind::Q2_K ? 84 : k == Q8Kind::Q3_K ? 110 : k == Q8Kind::Q4_K ? 144
         : k == Q8Kind::Q5_K ? 176 : k == Q8Kind::Q6_K ? 210 : 272;   // Q8_0: 8 blocks of 34
}
// Sub-scales per 16 values that do not fold into int8 (q * sc can exceed 127).
__host__ __device__ constexpr bool splitType(Q8Kind k) { return k == Q8Kind::Q3_K || k == Q8Kind::Q6_K; }

__device__ __forceinline__ float ldh(const uint8_t* p) { return __half2float(*reinterpret_cast<const half*>(p)); }
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t ld2x2(const uint8_t* p) {   // 4 bytes from a 2-byte aligned address
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)q[0] | ((uint32_t)q[1] << 16);
}

// get_scale_min_k4 (Q4_K / Q5_K)
__device__ __forceinline__ void scaleMinK4(int is, const uint8_t* sc, int& s, int& m) {
    if (is < 4) { s = sc[is] & 63; m = sc[is + 4] & 63; }
    else { s = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
}

struct Deq {
    uint32_t q[8];     // 32 int8 values
    float ws = 0.0f, wm0 = 0.0f, wm1 = 0.0f;
    int sc0 = 0, sc1 = 0;
};

// Values 32 * blk .. 32 * blk + 31 of superblock b (GGML layouts).
template <Q8Kind KIND>
__device__ __forceinline__ void dequant32(const uint8_t* b, int blk, Deq& o) {
    if constexpr (KIND == Q8Kind::Q2_K) {      // scales[16] qs[64] d dmin; 4-byte aligned
        const int n = blk >> 2, j = blk & 3;
        const uint8_t* qs = b + 16 + 32 * n;
        const int s0 = b[2 * blk], s1 = b[2 * blk + 1];
        #pragma unroll
        for (int w = 0; w < 8; ++w)   // q * sc <= 3 * 15: no carry between bytes
            o.q[w] = ((ld4(qs + 4 * w) >> (2 * j)) & 0x03030303u) * (uint32_t)((w < 4 ? s0 : s1) & 0xF);
        o.ws = ldh(b + 80);
        const float dmin = ldh(b + 82);
        o.wm0 = dmin * (float)(s0 >> 4);
        o.wm1 = dmin * (float)(s1 >> 4);
    } else if constexpr (KIND == Q8Kind::Q3_K) {   // hmask[32] qs[64] scales[12] d; 2-byte aligned
        const int n = blk >> 2, j = blk & 3, bit = 4 * n + j;
        const uint8_t* qs = b + 32 + 32 * n;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t lo = (ld2x2(qs + 4 * w) >> (2 * j)) & 0x03030303u;
            const uint32_t hi = (ld2x2(b + 4 * w) >> bit) & 0x01010101u;
            o.q[w] = __vsub4(lo | (hi << 2), 0x04040404u);   // -4 .. 3
        }
        const uint8_t* sc = b + 96;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int s = 2 * blk + h;
            const int lo = s < 8 ? (sc[s] & 0xF) : (sc[s - 8] >> 4);
            const int hi = (sc[8 + (s & 3)] >> (2 * (s >> 2))) & 3;
            (h ? o.sc1 : o.sc0) = (lo | (hi << 4)) - 32;
        }
        o.ws = ldh(b + 108);
    } else if constexpr (KIND == Q8Kind::Q4_K) {   // d dmin scales[12] qs[128]; 16-byte aligned
        const int j = blk >> 1, hi = blk & 1;
        const uint8_t* qs = b + 16 + 32 * j;
        #pragma unroll
        for (int w = 0; w < 8; ++w) o.q[w] = (ld4(qs + 4 * w) >> (4 * hi)) & 0x0F0F0F0Fu;
        int sc, m;
        scaleMinK4(blk, b + 4, sc, m);
        o.ws = ldh(b) * (float)sc;
        o.wm0 = ldh(b + 2) * (float)m;
    } else if constexpr (KIND == Q8Kind::Q5_K) {   // d dmin scales[12] qh[32] qs[128]; 16-byte aligned
        const int j = blk >> 1, hi = blk & 1;
        const uint8_t* qs = b + 48 + 32 * j;
        #pragma unroll
        for (int w = 0; w < 8; ++w)
            o.q[w] = ((ld4(qs + 4 * w) >> (4 * hi)) & 0x0F0F0F0Fu) | (((ld4(b + 16 + 4 * w) >> blk) & 0x01010101u) << 4);
        int sc, m;
        scaleMinK4(blk, b + 4, sc, m);
        o.ws = ldh(b) * (float)sc;
        o.wm0 = ldh(b + 2) * (float)m;
    } else if constexpr (KIND == Q8Kind::Q6_K) {   // ql[128] qh[64] scales[16] d; 2-byte aligned
        const int n = blk >> 2, p = blk & 3;
        const uint8_t* ql = b + 64 * n + 32 * (p & 1);
        const uint8_t* qh = b + 128 + 32 * n;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t lo = (ld2x2(ql + 4 * w) >> (p < 2 ? 0 : 4)) & 0x0F0F0F0Fu;
            const uint32_t hi = (ld2x2(qh + 4 * w) >> (2 * p)) & 0x03030303u;
            o.q[w] = __vsub4(lo | (hi << 4), 0x20202020u);   // -32 .. 31
        }
        o.sc0 = (int8_t)b[192 + 2 * blk];
        o.sc1 = (int8_t)b[193 + 2 * blk];
        o.ws = ldh(b + 208);
    } else {                                     // Q8_0: 8 x (d qs[32]); 2-byte aligned
        const uint8_t* bl = b + 34 * blk;
        #pragma unroll
        for (int w = 0; w < 8; ++w) o.q[w] = ld2x2(bl + 2 + 4 * w);
        o.ws = ldh(bl);
    }
}

// int32 -> float for the mma sums without I2F (a quarter of the FP32 rate on
// Ampere): the mma accumulates from M = 0x4B400000, the bit pattern of 2^23 + 2^22,
// so for |c| < 2^22 the result reinterpreted as a float is exactly 12582912 + c.
// Bounds of |c| per 32 values: Q8_0 32*127*127, Q5_K 32*31*127, Q2_K (scale
// folded) 32*45*127, Q3_K 2*32*16*4*127 - all below 2^22. Q6_K
// (2 * 128 * 16 * 32 * 127 = 16.6M) starts from 0 and keeps the conversion.
template <Q8Kind KIND>
__device__ __forceinline__ float i2fMagic(int cm) {
    if constexpr (KIND == Q8Kind::Q6_K) return (float)cm;
    else return __int_as_float(cm) - 12582912.0f;
}

__device__ __forceinline__ void mmaK16(int (&c)[4], int a0, int a1, int b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
#else
    __trap();
#endif
}

__device__ __forceinline__ void mmaK32(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

__device__ __forceinline__ float clampHalfRange(float r) {
    if (isnan(r)) return 0.0f;
    return fminf(fmaxf(r, -65504.0f), 65504.0f);
}

// Same epilogue as the GEMV kernels (storeQ8 in hpc_k_quants.cu).
__device__ __forceinline__ void storeY(half* y, const half* res, const float* bias, int n, float acc) {
    half h = __float2half(acc);
    if (bias) {
        float t = __half2float(h), b = bias[n];
        if (isnan(t)) t = 0.0f;
        if (isnan(b)) b = 0.0f;
        h = __float2half(clampHalfRange(t + b));
    }
    if (res) {
        float t = __half2float(res[n]), a = __half2float(h);
        if (isnan(t)) t = 0.0f;
        if (isnan(a)) a = 0.0f;
        h = __float2half(clampHalfRange(t + a));
    }
    y[n] = h;
}

template <Q8Kind KIND>
__global__ __launch_bounds__(THREADS, 2) void gemm_q8_kernel(const uint8_t* __restrict__ W,
                                                             const int8_t* __restrict__ xq,
                                                             const float* __restrict__ xd, half* Y, int T, int K,
                                                             int N, int ldy, const float* __restrict__ bias,
                                                             const half* res) {
    __shared__ __align__(16) Smem sm;
    constexpr int SB = sbBytes(KIND);
    constexpr bool kSplit = splitType(KIND);
    constexpr bool kMin16 = KIND == Q8Kind::Q2_K;
    constexpr bool kMin32 = KIND == Q8Kind::Q4_K || KIND == Q8Kind::Q5_K;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wr = (warp >> 2) * 32, wt = (warp & 3) * 32;
    const int row0 = blockIdx.x * BM, tok0 = blockIdx.y * BT;
    const size_t row_bytes = (size_t)(K / 256) * SB;
    const int K32 = K / 32;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[mi][ni][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Weights: one 32-value block per thread.
        {
            const int r = tid >> 2, bb = tid & 3;
            Deq d;
            if (row0 + r < N) {
                const uint8_t* sbp = W + (size_t)(row0 + r) * row_bytes + (size_t)(k0 >> 8) * SB;
                dequant32<KIND>(sbp, ((k0 >> 7) & 1) * 4 + bb, d);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) d.q[w] = 0;
            }
            uint4* dst = reinterpret_cast<uint4*>(&sm.w[r][32 * bb]);
            dst[0] = make_uint4(d.q[0], d.q[1], d.q[2], d.q[3]);
            dst[1] = make_uint4(d.q[4], d.q[5], d.q[6], d.q[7]);
            sm.ws[r][bb] = d.ws;
            if constexpr (kMin16) { sm.wm[r][2 * bb] = d.wm0; sm.wm[r][2 * bb + 1] = d.wm1; }
            if constexpr (kMin32) sm.wm[r][bb] = d.wm0;
            if constexpr (kSplit) { sm.wsc[r][2 * bb] = d.sc0; sm.wsc[r][2 * bb + 1] = d.sc1; }
        }
        // Activations: 16 bytes (one 16-value group) per item, 4 items per thread.
        #pragma unroll
        for (int i = 0; i < (BT * BK / 16) / THREADS; ++i) {
            const int it = tid + i * THREADS, t = it >> 3, c = it & 7;
            int4 v = make_int4(0, 0, 0, 0);
            float dx = 0.0f;
            if (tok0 + t < T) {
                v = *reinterpret_cast<const int4*>(xq + (size_t)(tok0 + t) * K + k0 + 16 * c);
                dx = xd[(size_t)(tok0 + t) * K32 + (k0 >> 5) + (c >> 1)];
            }
            *reinterpret_cast<int4*>(&sm.x[t][16 * c]) = v;
            if ((c & 1) == 0) sm.xd[t][c >> 1] = dx;
            if constexpr (kMin16 || kMin32) {
                const int xs = __dp4a(v.w, 0x01010101, __dp4a(v.z, 0x01010101,
                               __dp4a(v.y, 0x01010101, __dp4a(v.x, 0x01010101, 0))));
                sm.xm[t][c] = dx * (float)xs;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            const int kk = 32 * bb + 4 * tig;
            int a[2][4], bq[4][2];
            float wsA[2], wsB[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r = wr + 16 * mi + g;
                a[mi][0] = *reinterpret_cast<const int*>(&sm.w[r][kk]);
                a[mi][1] = *reinterpret_cast<const int*>(&sm.w[r + 8][kk]);
                a[mi][2] = *reinterpret_cast<const int*>(&sm.w[r][kk + 16]);
                a[mi][3] = *reinterpret_cast<const int*>(&sm.w[r + 8][kk + 16]);
                wsA[mi] = sm.ws[r][bb];
                wsB[mi] = sm.ws[r + 8][bb];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int t = wt + 8 * ni + g;
                bq[ni][0] = *reinterpret_cast<const int*>(&sm.x[t][kk]);
                bq[ni][1] = *reinterpret_cast<const int*>(&sm.x[t][kk + 16]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int t = wt + 8 * ni + 2 * tig;
                const float d0 = sm.xd[t][bb], d1 = sm.xd[t + 1][bb];
                float m0a = 0.0f, m1a = 0.0f, m0b = 0.0f, m1b = 0.0f;
                if constexpr (kMin16) {
                    m0a = sm.xm[t][2 * bb]; m0b = sm.xm[t][2 * bb + 1];
                    m1a = sm.xm[t + 1][2 * bb]; m1b = sm.xm[t + 1][2 * bb + 1];
                }
                if constexpr (kMin32) {
                    m0a = sm.xm[t][2 * bb] + sm.xm[t][2 * bb + 1];
                    m1a = sm.xm[t + 1][2 * bb] + sm.xm[t + 1][2 * bb + 1];
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int c[4] = {0, 0, 0, 0};
                    if constexpr (kSplit) {
                        int lo[4] = {0, 0, 0, 0}, hi[4] = {0, 0, 0, 0};
                        mmaK16(lo, a[mi][0], a[mi][1], bq[ni][0]);
                        mmaK16(hi, a[mi][2], a[mi][3], bq[ni][1]);
                        const int r = wr + 16 * mi + g;
                        const int sA0 = sm.wsc[r][2 * bb], sA1 = sm.wsc[r][2 * bb + 1];
                        const int sB0 = sm.wsc[r + 8][2 * bb], sB1 = sm.wsc[r + 8][2 * bb + 1];
                        c[0] = sA0 * lo[0] + sA1 * hi[0];
                        c[1] = sA0 * lo[1] + sA1 * hi[1];
                        c[2] = sB0 * lo[2] + sB1 * hi[2];
                        c[3] = sB0 * lo[3] + sB1 * hi[3];
                    } else {
                        mmaK32(c, a[mi][0], a[mi][1], a[mi][2], a[mi][3], bq[ni][0], bq[ni][1]);
                    }
                    float* ac = acc[mi][ni];
                    ac[0] += (d0 * wsA[mi]) * (float)c[0];
                    ac[1] += (d1 * wsA[mi]) * (float)c[1];
                    ac[2] += (d0 * wsB[mi]) * (float)c[2];
                    ac[3] += (d1 * wsB[mi]) * (float)c[3];
                    if constexpr (kMin16 || kMin32) {
                        const int r = wr + 16 * mi + g;
                        const float wa0 = kMin16 ? sm.wm[r][2 * bb] : sm.wm[r][bb];
                        const float wb0 = kMin16 ? sm.wm[r + 8][2 * bb] : sm.wm[r + 8][bb];
                        ac[0] -= wa0 * m0a;
                        ac[1] -= wa0 * m1a;
                        ac[2] -= wb0 * m0a;
                        ac[3] -= wb0 * m1a;
                        if constexpr (kMin16) {
                            const float wa1 = sm.wm[r][2 * bb + 1], wb1 = sm.wm[r + 8][2 * bb + 1];
                            ac[0] -= wa1 * m0b;
                            ac[1] -= wa1 * m1b;
                            ac[2] -= wb1 * m0b;
                            ac[3] -= wb1 * m1b;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = row0 + wr + 16 * mi + g + ((j & 2) ? 8 : 0);
                const int t = tok0 + wt + 8 * ni + 2 * tig + (j & 1);
                if (r < N && t < T)
                    storeY(Y + (size_t)t * ldy, res ? res + (size_t)t * ldy : nullptr, bias, r, acc[mi][ni][j]);
            }
}

// ---------------------------------------------------------------------------
// Two-pass GEMM: (1) dequantize a chunk of weight rows into int8 values + per-32
// scales (the same integers dequant32 produces for the fused kernel), (2) int8
// tensor-core GEMM with a 2-stage cp.async pipeline (the copy of step k + 1 runs
// while step k is computed, one barrier per step), ldmatrix fragment loads and
// k-major scales (conflict-free shared reads, contiguous copies). Same integers
// and the same fp32 operations in the same order as gemm_q8_kernel, so the
// results are identical; it is faster for T >= 288 (see kTwoPassMinTokens).
// ---------------------------------------------------------------------------
constexpr int P_BM = 128, P_BT = 128, P_BK = 128, P_LDS = P_BK + 16, P_THREADS = 512;

struct Stage {
    int8_t w[P_BM][P_LDS];
    int8_t x[P_BT][P_LDS];
    // Scales are stored k-major ([block][row]) so the fragment reads are
    // conflict-free and pairs of tokens load as one float2.
    float ws[4][P_BM];     // per 32
    float wm[8][P_BM];     // per 16 (Q2_K) or per 32 in [0..3] (Q4_K, Q5_K)
    float xd[4][P_BT];     // per 32
    float xm[8][P_BT];     // xd * sum per 16 (Q2_K) or per 32 in [0..3] (Q4_K, Q5_K)
    int8_t wsc[P_BM][8];   // integer sub-scale per 16 (Q3_K, Q6_K)
};
constexpr size_t kStageBytes = (sizeof(Stage) + 127) / 128 * 128;

// Dequantized weight chunk layout (rows [0, nr) of the chunk; ld = row capacity,
// a multiple of 128). Scales are k-major so a GEMM step copies them contiguously.
//   q   [nr][K] int8        ws [K/32][ld] float
//   wm  [K/16][ld] float    (Q2_K: per 16; Q4_K/Q5_K: per 32, first K/32 entries)
//   wsc [nr][K/16] int8     (Q3_K, Q6_K)
// Scale entries of rows nr .. round4(nr) are zero.
struct DeqChunk { int8_t* q; float* ws; float* wm; int8_t* wsc; int ld; };

template <Q8Kind KIND>
__global__ void dequant_rows_kernel(const uint8_t* __restrict__ W, int row0, int nr, int K, DeqChunk o) {
    constexpr int SB = sbBytes(KIND);
    const int K32 = K / 32;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int nr4 = (nr + 3) & ~3;
    if (i >= (size_t)nr4 * K32) return;
    const int r = (int)(i / K32), gb = (int)(i % K32);
    const size_t ld = (size_t)o.ld;
    if (r >= nr) {   // padding rows: zero scales
        o.ws[gb * ld + r] = 0.0f;
        if constexpr (KIND == Q8Kind::Q2_K) { o.wm[2 * gb * ld + r] = 0.0f; o.wm[(2 * gb + 1) * ld + r] = 0.0f; }
        if constexpr (KIND == Q8Kind::Q4_K || KIND == Q8Kind::Q5_K) o.wm[gb * ld + r] = 0.0f;
        return;
    }
    const uint8_t* sbp = W + (size_t)(row0 + r) * (K / 256) * SB + (size_t)(gb >> 3) * SB;
    Deq d;
    dequant32<KIND>(sbp, gb & 7, d);
    uint4* dst = reinterpret_cast<uint4*>(o.q + (size_t)r * K + 32 * gb);
    dst[0] = make_uint4(d.q[0], d.q[1], d.q[2], d.q[3]);
    dst[1] = make_uint4(d.q[4], d.q[5], d.q[6], d.q[7]);
    o.ws[gb * ld + r] = d.ws;
    if constexpr (KIND == Q8Kind::Q2_K) {
        o.wm[2 * gb * ld + r] = d.wm0;
        o.wm[(2 * gb + 1) * ld + r] = d.wm1;
    }
    if constexpr (KIND == Q8Kind::Q4_K || KIND == Q8Kind::Q5_K) o.wm[gb * ld + r] = d.wm0;
    if constexpr (splitType(KIND)) {
        o.wsc[(size_t)r * (K / 16) + 2 * gb] = (int8_t)d.sc0;
        o.wsc[(size_t)r * (K / 16) + 2 * gb + 1] = (int8_t)d.sc1;
    }
}

__device__ __forceinline__ float actSum16(const int8_t* p, float d) {
    const int4 v = *reinterpret_cast<const int4*>(p);
    const int s = __dp4a(v.w, 0x01010101, __dp4a(v.z, 0x01010101, __dp4a(v.y, 0x01010101, __dp4a(v.x, 0x01010101, 0))));
    return __fmul_rn(d, (float)s);   // no FMA contraction: same rounding as gemm_q8_kernel
}
// Activation scales transposed to [block][Tp] (Tp = T rounded up to 4; padding is zero):
//   xdT[b][t] = xd[t][b]
//   MIN = 1 (Q2_K):        xmT[g][t] = xd[t][g / 2] * (sum of the 16 int8 activations of group g)
//   MIN = 2 (Q4_K, Q5_K):  xmT[b][t] = (that value for group 2b) + (for group 2b + 1)
template <int MIN>
__global__ void act_scales_kernel(const int8_t* __restrict__ xq, const float* __restrict__ xd, int T, int Tp, int K,
                                  float* __restrict__ xdT, float* __restrict__ xmT) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int K32 = K / 32;
    if (i >= (size_t)Tp * K32) return;
    const int t = (int)(i % Tp), b = (int)(i / Tp);
    if (t >= T) {
        xdT[i] = 0.0f;
        if constexpr (MIN == 1) { xmT[(size_t)(2 * b) * Tp + t] = 0.0f; xmT[(size_t)(2 * b + 1) * Tp + t] = 0.0f; }
        if constexpr (MIN == 2) xmT[i] = 0.0f;
        return;
    }
    const float d = xd[(size_t)t * K32 + b];
    xdT[i] = d;
    if constexpr (MIN == 1) {
        const int8_t* row = xq + (size_t)t * K + 32 * b;
        xmT[(size_t)(2 * b) * Tp + t] = actSum16(row, d);
        xmT[(size_t)(2 * b + 1) * Tp + t] = actSum16(row + 16, d);
    }
    if constexpr (MIN == 2) {
        const int8_t* row = xq + (size_t)t * K + 32 * b;
        xmT[i] = actSum16(row, d) + actSum16(row + 16, d);
    }
}

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cpAsync8(void* dst, const void* src, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 8 : 0));
}
__device__ __forceinline__ void ldsm4(int (&r)[4], const void* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void cpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cpAsyncWait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

template <Q8Kind KIND>
__global__ __launch_bounds__(P_THREADS, 1) void gemm_i8_kernel(DeqChunk wq, const int8_t* __restrict__ xq,
                                                              const float* __restrict__ xdT,
                                                              const float* __restrict__ xmT, int Tp, half* Y,
                                                              int T, int K, int N, int ldy,
                                                              const float* __restrict__ bias, const half* res) {
    extern __shared__ __align__(128) unsigned char g2_smem[];
    constexpr bool kSplit = splitType(KIND);
    constexpr bool kMin16 = KIND == Q8Kind::Q2_K;
    constexpr bool kMin32 = KIND == Q8Kind::Q4_K || KIND == Q8Kind::Q5_K;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wr = (warp >> 2) * 32, wt = (warp & 3) * 32;
    const int row0 = blockIdx.x * P_BM, tok0 = blockIdx.y * P_BT;
    const int K16 = K / 16;
    auto stage = [&](int i) { return reinterpret_cast<Stage*>(g2_smem + (size_t)i * kStageBytes); };

    // Issue the async copies of step k into stage buffer st.
    auto issue = [&](int k, Stage* st) {
        // weights: P_BM rows x 8 chunks of 16 B
        #pragma unroll
        for (int i = 0; i < (P_BM * 8) / P_THREADS; ++i) {
            const int it = tid + i * P_THREADS, r = it >> 3, c = it & 7;
            const bool ok = row0 + r < N;
            cpAsync16(&st->w[r][16 * c], wq.q + (size_t)(ok ? row0 + r : 0) * K + k + 16 * c, ok);
        }
        // activations: P_BT tokens x 8 chunks of 16 B
        #pragma unroll
        for (int i = 0; i < (P_BT * 8) / P_THREADS; ++i) {
            const int it = tid + i * P_THREADS, t = it >> 3, c = it & 7;
            const bool ok = tok0 + t < T;
            cpAsync16(&st->x[t][16 * c], xq + (size_t)(ok ? tok0 + t : 0) * K + k + 16 * c, ok);
        }
        // Scales ([block][row] in global and shared memory): 16-byte copies of 4 rows.
        const int kWm = kMin16 ? 8 : kMin32 ? 4 : 0;   // weight mins (and activation sums) per step
        const size_t kw = (size_t)k / (kMin16 ? 16 : 32);
        for (int it = tid; it < (4 + kWm) * (P_BM / 4); it += P_THREADS) {
            const int j = it / (P_BM / 4), r = 4 * (it % (P_BM / 4));
            const bool ok = row0 + r < N;
            const size_t rr = ok ? (size_t)(row0 + r) : 0;
            if (j < 4) cpAsync16(&st->ws[j][r], wq.ws + ((size_t)k / 32 + j) * wq.ld + rr, ok);
            else       cpAsync16(&st->wm[j - 4][r], wq.wm + (kw + j - 4) * wq.ld + rr, ok);
        }
        if (kSplit && tid < P_BM) {
            const bool ok = row0 + tid < N;
            cpAsync8(&st->wsc[tid][0], wq.wsc + (size_t)(ok ? row0 + tid : 0) * K16 + k / 16, ok);
        }
        for (int it = tid; it < (4 + kWm) * (P_BT / 4); it += P_THREADS) {
            const int j = it / (P_BT / 4), t = 4 * (it % (P_BT / 4));
            const bool ok = tok0 + t < T;
            const size_t tt = ok ? (size_t)(tok0 + t) : 0;
            if (j < 4) cpAsync16(&st->xd[j][t], xdT + ((size_t)k / 32 + j) * Tp + tt, ok);
            else       cpAsync16(&st->xm[j - 4][t], xmT + (kw + j - 4) * Tp + tt, ok);
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[mi][ni][j] = 0.0f;

    const int nsteps = K / P_BK;
    issue(0, stage(0));
    cpAsyncCommit();
    for (int step = 0; step < nsteps; ++step) {
        // One barrier per step: it publishes this step's copies and also tells that
        // every warp is done with the other buffer (step - 1), which is refilled next.
        cpAsyncWait<0>();
        __syncthreads();
        if (step + 1 < nsteps) {
            issue((step + 1) * P_BK, stage((step + 1) & 1));
            cpAsyncCommit();
        }
        const Stage& sm = *stage(step & 1);

        #pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            // ldmatrix: lanes 0-7 / 8-15 / 16-23 / 24-31 address the rows of matrices 0..3.
            int a[2][4], bq[4][2];
            float wsA[2], wsB[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ldsm4(a[mi], &sm.w[wr + 16 * mi + (lane & 15)][32 * bb + 16 * (lane >> 4)]);
                const int r = wr + 16 * mi + g;
                wsA[mi] = sm.ws[bb][r];
                wsB[mi] = sm.ws[bb][r + 8];
            }
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                int b4[4];
                ldsm4(b4, &sm.x[wt + 16 * np + 8 * (lane >> 4) + (lane & 7)][32 * bb + 16 * ((lane >> 3) & 1)]);
                bq[2 * np][0] = b4[0]; bq[2 * np][1] = b4[1];
                bq[2 * np + 1][0] = b4[2]; bq[2 * np + 1][1] = b4[3];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int t = wt + 8 * ni + 2 * tig;
                const float2 dd = *reinterpret_cast<const float2*>(&sm.xd[bb][t]);
                const float d0 = dd.x, d1 = dd.y;
                float m0a = 0.0f, m1a = 0.0f, m0b = 0.0f, m1b = 0.0f;
                if constexpr (kMin16) {
                    const float2 ma = *reinterpret_cast<const float2*>(&sm.xm[2 * bb][t]);
                    const float2 mb = *reinterpret_cast<const float2*>(&sm.xm[2 * bb + 1][t]);
                    m0a = ma.x; m1a = ma.y; m0b = mb.x; m1b = mb.y;
                }
                if constexpr (kMin32) {
                    const float2 ma = *reinterpret_cast<const float2*>(&sm.xm[bb][t]);
                    m0a = ma.x; m1a = ma.y;
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    // The integer part of i2f's magic-number conversion is folded into the
                    // accumulator start (the mma adds it), the float part stays below.
                    constexpr int M = KIND == Q8Kind::Q6_K ? 0 : 0x4B400000;
                    int c[4] = {M, M, M, M};
                    if constexpr (kSplit) {
                        int lo[4] = {0, 0, 0, 0}, hi[4] = {0, 0, 0, 0};
                        mmaK16(lo, a[mi][0], a[mi][1], bq[ni][0]);
                        mmaK16(hi, a[mi][2], a[mi][3], bq[ni][1]);
                        const int r = wr + 16 * mi + g;
                        const int sA0 = sm.wsc[r][2 * bb], sA1 = sm.wsc[r][2 * bb + 1];
                        const int sB0 = sm.wsc[r + 8][2 * bb], sB1 = sm.wsc[r + 8][2 * bb + 1];
                        c[0] = sA0 * lo[0] + (sA1 * hi[0] + M);
                        c[1] = sA0 * lo[1] + (sA1 * hi[1] + M);
                        c[2] = sB0 * lo[2] + (sB1 * hi[2] + M);
                        c[3] = sB0 * lo[3] + (sB1 * hi[3] + M);
                    } else {
                        mmaK32(c, a[mi][0], a[mi][1], a[mi][2], a[mi][3], bq[ni][0], bq[ni][1]);
                    }
                    float* ac = acc[mi][ni];
                    ac[0] += (d0 * wsA[mi]) * i2fMagic<KIND>(c[0]);
                    ac[1] += (d1 * wsA[mi]) * i2fMagic<KIND>(c[1]);
                    ac[2] += (d0 * wsB[mi]) * i2fMagic<KIND>(c[2]);
                    ac[3] += (d1 * wsB[mi]) * i2fMagic<KIND>(c[3]);
                    if constexpr (kMin16 || kMin32) {
                        const int r = wr + 16 * mi + g;
                        const float wa0 = kMin16 ? sm.wm[2 * bb][r] : sm.wm[bb][r];
                        const float wb0 = kMin16 ? sm.wm[2 * bb][r + 8] : sm.wm[bb][r + 8];
                        ac[0] -= wa0 * m0a;
                        ac[1] -= wa0 * m1a;
                        ac[2] -= wb0 * m0a;
                        ac[3] -= wb0 * m1a;
                        if constexpr (kMin16) {
                            const float wa1 = sm.wm[2 * bb + 1][r], wb1 = sm.wm[2 * bb + 1][r + 8];
                            ac[0] -= wa1 * m0b;
                            ac[1] -= wa1 * m1b;
                            ac[2] -= wb1 * m0b;
                            ac[3] -= wb1 * m1b;
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = row0 + wr + 16 * mi + g + ((j & 2) ? 8 : 0);
                const int t = tok0 + wt + 8 * ni + 2 * tig + (j & 1);
                if (r < N && t < T)
                    storeY(Y + (size_t)t * ldy, res ? res + (size_t)t * ldy : nullptr, bias, r, acc[mi][ni][j]);
            }
}

// Scratch for the two-pass GEMM (grows on demand; released by releaseScratch()).
struct Scratch {
    unsigned char* p = nullptr;
    size_t cap = 0;
    float* act = nullptr;   // transposed activation scales
    size_t act_cap = 0;
};
Scratch g_scr;
constexpr size_t kChunkBudget = 64ull << 20;   // dequantized weight rows per pass
// Measured on an RTX 3060 (8B / 32B FFN shapes): the one-pass kernel is faster up
// to T = 256 (the dequantization pass is a fixed cost, and fewer token tiles fill
// fewer SMs), the two-pass one from T = 320.
constexpr int kTwoPassMinTokens = 288;

int smCount() {
    static const int n = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 1;
    }();
    return n;
}

bool ensureBytes(unsigned char*& p, size_t& cap, size_t need, cudaStream_t s) {
    if (need <= cap) return true;
    cudaStreamSynchronize(s);
    if (p) cudaFree(p);
    p = nullptr;
    cap = 0;
    if (cudaMalloc((void**)&p, need) != cudaSuccess) { cudaGetLastError(); return false; }
    cap = need;
    return true;
}

// False if the scratch cannot be allocated (nothing was launched).
template <Q8Kind KIND>
bool gemmTwoPass(const uint8_t* W, const int8_t* xq, const float* xd, int T, int K, int N, half* Y, int ldy,
                 cudaStream_t s, const float* bias, const half* res) {
    constexpr bool kMin = KIND == Q8Kind::Q2_K || KIND == Q8Kind::Q4_K || KIND == Q8Kind::Q5_K;
    const size_t row_bytes = (size_t)K + (size_t)K / 32 * 4 + (size_t)K / 16 * 4 + (size_t)K / 16;
    // Chunk size: the multiple of P_BM (within the budget) with the fewest waves of
    // GEMM blocks over all chunks (one block per SM), then the fewest chunks.
    const int max_rows = std::max(P_BM, (int)std::min<size_t>((size_t)N, kChunkBudget / row_bytes) / P_BM * P_BM);
    const int nsm = smCount();
    const int tilesT = (T + P_BT - 1) / P_BT;
    int rows = max_rows;
    {
        long best = -1;
        for (int r = P_BM; r <= max_rows; r += P_BM) {
            long waves = 0;
            for (int n0 = 0; n0 < N; n0 += r) {
                const int tiles = (std::min(r, N - n0) + P_BM - 1) / P_BM * tilesT;
                waves += (tiles + nsm - 1) / nsm;
            }
            const long cost = waves * 1024 + (N + r - 1) / r;
            if (best < 0 || cost <= best) { best = cost; rows = r; }
        }
    }
    // transposed activation scales: xdT [K/32][Tp], xmT [K/16 or K/32][Tp]
    const int Tp = (T + 3) & ~3;
    const size_t xd_n = (size_t)Tp * (K / 32);
    const size_t xm_n = KIND == Q8Kind::Q2_K ? (size_t)Tp * (K / 16) : kMin ? xd_n : 0;
    const size_t w_need = (size_t)rows * row_bytes + 4 * 256, a_need = (xd_n + xm_n) * sizeof(float);
    if (w_need > g_scr.cap || a_need > g_scr.act_cap) {
        // Grow the scratch only into free VRAM (a split model runs its prefill with
        // little left); if it does not fit, the one-pass kernel runs instead.
        const size_t grow = std::max(w_need, g_scr.cap) + std::max(a_need, g_scr.act_cap) - g_scr.cap - g_scr.act_cap;
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < grow) return false;
    }
    if (!ensureBytes(g_scr.p, g_scr.cap, w_need, s)) return false;
    {
        unsigned char* xp = reinterpret_cast<unsigned char*>(g_scr.act);
        const bool ok = ensureBytes(xp, g_scr.act_cap, a_need, s);
        g_scr.act = reinterpret_cast<float*>(xp);
        if (!ok) return false;
    }
    float* xdT = g_scr.act;
    float* xmT = g_scr.act + xd_n;
    constexpr int kMinMode = KIND == Q8Kind::Q2_K ? 1 : kMin ? 2 : 0;
    act_scales_kernel<kMinMode><<<(unsigned)((xd_n + 255) / 256), 256, 0, s>>>(xq, xd, T, Tp, K, xdT, xmT);
    auto align256 = [](size_t v) { return (v + 255) / 256 * 256; };
    DeqChunk c;
    c.ld = rows;
    c.q = reinterpret_cast<int8_t*>(g_scr.p);
    c.ws = reinterpret_cast<float*>(g_scr.p + align256((size_t)rows * K));
    c.wm = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(c.ws) + align256((size_t)rows * (K / 32) * 4));
    c.wsc = reinterpret_cast<int8_t*>(reinterpret_cast<unsigned char*>(c.wm) + align256((size_t)rows * (K / 16) * 4));
    static const bool attr = [] {
        cudaFuncSetAttribute(gemm_i8_kernel<KIND>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(2 * kStageBytes));
        return true;
    }();
    (void)attr;
    for (int n0 = 0; n0 < N; n0 += rows) {
        const int nr = std::min(rows, N - n0);
        const size_t items = (size_t)((nr + 3) & ~3) * (K / 32);
        dequant_rows_kernel<KIND><<<(unsigned)((items + 255) / 256), 256, 0, s>>>(W, n0, nr, K, c);
        const dim3 grid((nr + P_BM - 1) / P_BM, (T + P_BT - 1) / P_BT);
        gemm_i8_kernel<KIND><<<grid, P_THREADS, 2 * kStageBytes, s>>>(c, xq, xdT, xmT, Tp, Y + n0, T, K, nr, ldy,
                                                                      bias ? bias + n0 : nullptr,
                                                                      res ? res + n0 : nullptr);
    }
    return true;
}

// Smallest T that uses the two-pass GEMM for this type. FRIDAY_GEMM=fused: never;
// FRIDAY_GEMM_TWOPASS_T=n: n for every type (tests use 1 to cover the path).
int twoPassMinTokens(Q8Kind kind) {
    static const int env = [] {
        const char* e = std::getenv("FRIDAY_GEMM");
        if (e && std::strcmp(e, "fused") == 0) return 1 << 30;
        const char* t = std::getenv("FRIDAY_GEMM_TWOPASS_T");
        return t ? std::max(1, std::atoi(t)) : 0;
    }();
    if (env > 0) return env;
    // Q2_K stays on the one-pass kernel: no faster with two passes at T = 512 (its
    // weights are the smallest to read in the tile), and it needs no scratch.
    return kind == Q8Kind::Q2_K ? 1 << 30 : kTwoPassMinTokens;
}

int deviceCC() {
    static const int cc = [] {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return major * 10 + minor;
    }();
    return cc;
}

}  // namespace

namespace friday_prefill {

bool gemmQ8Supported(Q8Kind kind, int K) { return kind != Q8Kind::None && K % 256 == 0 && deviceCC() >= 80; }

void gemmQ8(Q8Kind kind, const void* W, const int8_t* xq, const float* xd, int T, int K, int N, half* Y, int ldy,
            cudaStream_t s, const float* bias, const half* res) {
    if (!gemmQ8Supported(kind, K)) {
        std::fprintf(stderr, "gemmQ8: unsupported type, K=%d or device\n", K);
        std::abort();
    }
    const uint8_t* w = static_cast<const uint8_t*>(W);
    if (T >= twoPassMinTokens(kind)) {
        bool done = false;
        switch (kind) {
            case Q8Kind::Q2_K: done = gemmTwoPass<Q8Kind::Q2_K>(w, xq, xd, T, K, N, Y, ldy, s, bias, res); break;
            case Q8Kind::Q3_K: done = gemmTwoPass<Q8Kind::Q3_K>(w, xq, xd, T, K, N, Y, ldy, s, bias, res); break;
            case Q8Kind::Q4_K: done = gemmTwoPass<Q8Kind::Q4_K>(w, xq, xd, T, K, N, Y, ldy, s, bias, res); break;
            case Q8Kind::Q5_K: done = gemmTwoPass<Q8Kind::Q5_K>(w, xq, xd, T, K, N, Y, ldy, s, bias, res); break;
            case Q8Kind::Q6_K: done = gemmTwoPass<Q8Kind::Q6_K>(w, xq, xd, T, K, N, Y, ldy, s, bias, res); break;
            default:           done = gemmTwoPass<Q8Kind::Q8_0>(w, xq, xd, T, K, N, Y, ldy, s, bias, res); break;
        }
        if (done) return;
    }
    // One-pass kernel (dequantizes in the GEMM tile): few tokens, no scratch, or FRIDAY_GEMM=fused.
    const dim3 grid((N + BM - 1) / BM, (T + BT - 1) / BT);
    switch (kind) {
        case Q8Kind::Q2_K: gemm_q8_kernel<Q8Kind::Q2_K><<<grid, THREADS, 0, s>>>(w, xq, xd, Y, T, K, N, ldy, bias, res); break;
        case Q8Kind::Q3_K: gemm_q8_kernel<Q8Kind::Q3_K><<<grid, THREADS, 0, s>>>(w, xq, xd, Y, T, K, N, ldy, bias, res); break;
        case Q8Kind::Q4_K: gemm_q8_kernel<Q8Kind::Q4_K><<<grid, THREADS, 0, s>>>(w, xq, xd, Y, T, K, N, ldy, bias, res); break;
        case Q8Kind::Q5_K: gemm_q8_kernel<Q8Kind::Q5_K><<<grid, THREADS, 0, s>>>(w, xq, xd, Y, T, K, N, ldy, bias, res); break;
        case Q8Kind::Q6_K: gemm_q8_kernel<Q8Kind::Q6_K><<<grid, THREADS, 0, s>>>(w, xq, xd, Y, T, K, N, ldy, bias, res); break;
        default:           gemm_q8_kernel<Q8Kind::Q8_0><<<grid, THREADS, 0, s>>>(w, xq, xd, Y, T, K, N, ldy, bias, res); break;
    }
}

void releaseScratch() {
    if (g_scr.p) cudaFree(g_scr.p);
    if (g_scr.act) cudaFree(g_scr.act);
    g_scr = Scratch();
}

}  // namespace friday_prefill
