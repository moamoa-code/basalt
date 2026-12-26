// src/prefill/q8_gemm.cu - see include/basalt/prefill/q8_gemm.hpp.
// Blackwell TMA + int8 tensor-core GEMM for block-32 Q8_0 matrices in planes:
// - Large shapes (from 1024 tokens and K 512, 128x128 tiles that fill the SMs' rounds): a persistent CTA an SM over
//   128x128 tiles, a producer warp and 8 consumer warps through a 5-stage TMA + mbarrier ring of 64 K values a stage
//   (persist_stage).
// - Smaller / narrower shapes: 2-CTA/SM warp-specialized 64x64 TMA kernel (35 KiB SMEM, ldmatrix.x4 A & B, 0 spills).
// - Quantizer: vectorized 128-element warp quantizer (4 blocks of 32 floats per warp via float4/char4).
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

#include "basalt/log.hpp"

namespace basalt::prefill::q8 {
namespace {

constexpr int BK = 128, ST = 2;
constexpr int MAX_SEG = 3;

template <int BT, int BR>
constexpr int smem_bytes() {
    return ST * BT * BK + ST * BR * BK + ST * 4 * BT * (int) sizeof(float) + ST * 4 * BR * (int) sizeof(__half) + 3 * ST * 8;
}

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill q8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor size");
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");

struct Seg {
    const __half* w_scale;
    float* dst;
    int64_t ld;
    int rows;
    int w_sc_ld;
    int tile0;
};

struct Args {
    TmaDesc tm[1 + MAX_SEG];
    Seg seg[MAX_SEG];
    const float* a_scale;
    int nseg, ntok, tok_tiles, total_tiles, k_tiles, k_blocks, a_sc_ld, epi;
    int zero;   // 0, unknown to the compiler: the persistent kernel's issue order (persist_stage)
};

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1, unsigned a2,
                                       unsigned a3, unsigned b0, unsigned b1) {
    int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}
#if !(defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 90)
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_mb_arrive(unsigned long long* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* m, int k, int r, unsigned long long* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(su(dst)), "l"(m), "r"(k), "r"(r), "r"(su(b)) : "memory");
}
#endif
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

// a warp's accumulators into the segment's output (Store, Add or StoreBF16): the lane's tokens are tok0 + t_off + 16 mt
// + (0, 8), its row pairs row0 + r_off + 8 mr, as the m16n8 mma lays them out
template <int MT, int MR>
__device__ __forceinline__ void store_tile(const Args& p, const Seg& seg, const float (&acc)[MT][MR][4], int tok0,
                                           int row0, int t_off, int r_off) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + t_off + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
            float* orow = seg.dst + (int64_t) tk * seg.ld;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + r_off + mr * 8;
                if (r < seg.rows) {
                    if (p.epi == (int) Epilogue::StoreBF16) {
                        // the FP32 sums rounded once to BF16, two neighbours as one word (ld in BF16 elements)
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<uint16_t*>(seg.dst) + (int64_t) tk * seg.ld +
                                                           r) = b2;
                        continue;
                    }
                    float2* dst = reinterpret_cast<float2*>(orow + r);
                    if (p.epi == (int) Epilogue::Add) {
                        float2 v = *dst;
                        v.x += acc[mt][mr][2 * h];
                        v.y += acc[mt][mr][2 * h + 1];
                        *dst = v;
                    } else {
                        *dst = make_float2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                    }
                }
            }
        }
    }
}

#if !(defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 90)
__global__ __launch_bounds__(160, 2)
void gemm_64x64_ws_kernel(const __grid_constant__ Args p) {
    constexpr int BT = 64, BR = 64, WT = 2, WR = 2;
    constexpr int WTOK = 32, WROW = 32, MT = 2, MR = 4;
    constexpr int ACT_B = ST * BT * BK, W_B = ST * BR * BK;

    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT_B;
    float* asc = reinterpret_cast<float*>(wt + W_B);
    __half* wsc = reinterpret_cast<__half*>(asc + ST * 4 * BT);
    unsigned long long* full = reinterpret_cast<unsigned long long*>(wsc + ST * 4 * BR);
    unsigned long long* full_sc = full + ST;
    unsigned long long* empty = full_sc + ST;

    if (threadIdx.x == 0) {
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(full_sc + s, 32);
            mb_init(empty + s, WT * WR);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
    const Seg& seg = p.seg[si];
    const int row0 = (rt - seg.tile0) * BR;
    const int tok0 = tt * BT;
    const int full_kt = p.k_blocks >> 2;

    if (threadIdx.x < 32) {
        const int lane = (int) threadIdx.x;
        const int ks_a0 = lane >> 4, off_a0 = (lane & 15) * 4;
        const int ks_w = lane >> 3, off_w = (lane & 7) * 8;
        for (int kt = 0; kt < p.k_tiles; ++kt) {
            const int st = kt & 1;
            mb_wait(empty + st, 1u ^ ((kt >> 1) & 1u));
            if (lane == 0) {
                mb_expect(full + st, (BT + BR) * BK);
                tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
                tma2d(wt + st * BR * BK, &p.tm[1 + si], kt * BK, row0, full + st);
            }
            const int kb = kt * 4;
            float* ad = asc + st * 4 * BT;
            __half* wd = wsc + st * 4 * BR;
            if (kt < full_kt) {
                cp16(ad + ks_a0 * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0) * p.a_sc_ld + tok0 + off_a0);
                cp16(ad + (ks_a0 + 2) * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a0);
                cp16(wd + ks_w * BR + off_w, seg.w_scale + (int64_t) (kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            } else {
                if (kb + ks_a0 < p.k_blocks)
                    cp16(ad + ks_a0 * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0) * p.a_sc_ld + tok0 + off_a0);
                if (kb + ks_a0 + 2 < p.k_blocks)
                    cp16(ad + (ks_a0 + 2) * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a0);
                if (kb + ks_w < p.k_blocks)
                    cp16(wd + ks_w * BR + off_w, seg.w_scale + (int64_t) (kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            }
            cp_mb_arrive(full_sc + st);
        }
        return;
    }

    const int tid = (int) threadIdx.x - 32;
    const int lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g, r_off = wrw * WROW + c2;

    float acc[MT][MR][4] = {};

    const auto stage = [&]<int NKS>(int st, unsigned ph) {
        mb_wait(full + st, ph);
        mb_wait(full_sc + st, ph);
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = wt + st * BR * BK;
        const float* a_sc = asc + st * 4 * BT;
        const __half* w_sc = wsc + st * 4 * BR;
        unsigned af[2][MT][4], bf[2][MR][2];
        auto ld = [&](int ks, unsigned (&a)[MT][4], unsigned (&b)[MR][2]) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < MR; ++mr)
                ldsm2(b[mr][0], b[mr][1], su(ws + sw(wrw * WROW + mr * 8 + b_row, ks * 32 + b_col)));
        };
        ld(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < NKS; ++ks) {
            const int sl = ks & 1;
            if constexpr (NKS > 1) { if (ks + 1 < NKS) ld(ks + 1, af[sl ^ 1], bf[sl ^ 1]); }
            float2 db[MR];
            const __half* wr = w_sc + ks * BR + r_off;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            const float* ar = a_sc + ks * BT + t_off;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = ar[mt * 16], da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2i, c3;
                    mma_s8(c0, c1, c2i, c3, af[sl][mt][0], af[sl][mt][1], af[sl][mt][2], af[sl][mt][3],
                           bf[sl][mr][0], bf[sl][mr][1]);
                    acc[mt][mr][0] = fmaf((float) c0, da0 * db[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf((float) c1, da0 * db[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf((float) c2i, da1 * db[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf((float) c3, da1 * db[mr].y, acc[mt][mr][3]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mb_arrive(empty + st);
    };

    for (int kt = 0; kt < full_kt; kt += 2) {
        const unsigned ph = (unsigned) ((kt / 2) & 1);
        stage.template operator()<4>(0, ph);
        if (kt + 1 < full_kt) stage.template operator()<4>(1, ph);
    }
    if (full_kt < p.k_tiles) {
        stage.template operator()<2>(full_kt & 1, (unsigned) ((full_kt / 2) & 1));
    }
    store_tile(p, seg, acc, tok0, row0, t_off, r_off);
}

// The large shapes: a persistent CTA an SM, looping over 128 x 128 output tiles (the token tiles of eight row tiles at
// a time). One producer warp streams 64-byte-swizzled TMA tiles of 64 K values (two Q8_0 blocks) of the activations and
// the weights through a PST-deep mbarrier ring and copies each stage's block scales beside them as fp32, laid out so a
// consumer lane reads its tokens' and its rows' scales of a block in four 16-byte loads. Eight consumer warps (2 token
// x 4 row warps, a 64 x 32 tile each) meet only the ring, never each other. A block's mma starts its int32 sums from
// kMmaBias (1.5 * 2^23), so a sum c lands in a float's mantissa and one FADD takes (float) c out exactly (|c| < 2^22: a
// block is at most 32 x 128 x 128). Every output still takes acc = fmaf((float) c, da * db, acc) block by block in K
// order from 0, as the 64 x 64 kernel does: the same bits wherever the tile lies. The scaling is several FP32
// instructions an mma, so a row of mmas waits for the scaling three rows back (Args::zero): the tensor pipe runs while
// the warp scales the rows before.
constexpr int PBK = 64, PST = 5, PBT = 128, PBR = 128;
constexpr int PWT = 2, PWR = 4, P_THREADS = PWT * PWR * 32 + 32;   // 2 x 4 consumer warps and the producer warp
constexpr int P_ACT = PBT * PBK, P_WGT = PBR * PBK;
constexpr int P_STAGE = P_ACT + P_WGT + 2 * (PBT + PBR) * (int) sizeof(float);   // codes, then two blocks' scales
constexpr int P_SMEM = PST * P_STAGE + 2 * PST * 8;
static_assert(P_STAGE % 1024 == 0, "every stage's TMA tiles start on the swizzle's period");
static_assert(P_SMEM <= 99 * 1024, "the ring fits one SM's shared memory");

constexpr int kMmaBias = 0x4B400000;   // 1.5 * 2^23 as a float's bits

__device__ __forceinline__ unsigned sreg_tid() {
    unsigned v;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v));
    return v;
}

// the TMA 64-byte swizzle of a [rows][64] tile
__device__ __forceinline__ int sw64(int row, int byte) { return row * PBK + (byte ^ (((row >> 1) & 3) << 4)); }

// an mma of one block whose int32 sums start from kMmaBias: __int_as_float(c) - 1.5 * 2^23 is the sum, exactly
__device__ __forceinline__ void mma_s8_m(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMmaBias));
}
__device__ __forceinline__ float block_sum(int c) { return __int_as_float(c) - __int_as_float(kMmaBias); }

// CTA `cta` of `ncta` over the tiles cta, cta + ncta, ...; P_THREADS threads, `raw` the CTA's P_SMEM bytes of shared
// memory
__device__ __forceinline__ void persist_stage(const Args& p, int cta, int ncta, unsigned char* raw) {
    const int tid = (int) threadIdx.x;
    constexpr int WTOK = PBT / PWT, WROW = PBR / PWR, MT = WTOK / 16, MR = WROW / 8;
    constexpr int NJ = WTOK / 32, NJJ = WROW / 16;   // a lane's float4s of token scales, of row scales, a block
    static_assert(MT % 2 == 0 && MR % 2 == 0);

    unsigned long long* full = reinterpret_cast<unsigned long long*>(raw + PST * P_STAGE);
    unsigned long long* empty = full + PST;

    if (tid == 0) {
        for (int s = 0; s < PST; ++s) {
            mb_init(full + s, 1 + 32);   // the producer's expect_tx, then every producer lane once its scales are in
            mb_init(empty + s, PWT * PWR);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int tiles = p.tok_tiles * p.total_tiles, ks = p.k_blocks >> 1;
    struct Tile {
        int si, row0, tok0;
    };
    // tile b: groups of eight row tiles, row tiles fastest inside a group, then its token tiles
    const auto tile_of = [&](int b) {
        constexpr int G = 8;
        const int gsz = G * p.tok_tiles, grp = b / gsz, rem = b - grp * gsz;
        const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
        const int rt = grp * G + rem % rg, tt = rem / rg;
        int si = 0;
        for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
        return Tile{si, (rt - p.seg[si].tile0) * PBR, tt * PBT};
    };

    if (tid < 32) {
        // the producer: stage n of the CTA's tiles in ring slot n % PST; a lane's scales of the next stage are loaded
        // while it waits for that slot
        const int lane = tid;
        float4 ra[2];
        uint2 rw[2];
        const auto fetch = [&](const Tile& t, int s) {
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int64_t k = 2 * s + kb;
                ra[kb] = *reinterpret_cast<const float4*>(p.a_scale + k * p.a_sc_ld + t.tok0 + 4 * lane);
                rw[kb] = *reinterpret_cast<const uint2*>(p.seg[t.si].w_scale + k * p.seg[t.si].w_sc_ld + t.row0 +
                                                         4 * lane);
            }
        };
        int b = cta, s = 0;
        Tile t{};
        if (b < tiles) {
            t = tile_of(b);
            fetch(t, 0);
        }
        for (int n = 0; b < tiles; ++n) {
            const int st = n % PST;
            unsigned char* stage = raw + st * P_STAGE;
            mb_wait(empty + st, 1u ^ ((unsigned) (n / PST) & 1u));
            if (lane == 0) {
                mb_expect(full + st, P_ACT + P_WGT);
                tma2d(stage, &p.tm[0], s * PBK, t.tok0, full + st);
                tma2d(stage + P_ACT, &p.tm[1 + t.si], s * PBK, t.row0, full + st);
            }
            // token tk of block kb at float ((((kb * PWT + tk / WTOK) * NJ + tk % WTOK / 32) * 8 + tk % 8) * 4 +
            // tk / 8 % 4): a consumer lane's tokens (g + 16 mt + 8 h) of a block are NJ float4s. Row r at float
            // ((((kb * PWR + r / WROW) * NJJ + r % WROW / 16) * 4 + r / 2 % 4) * 4 + r % 2 + 2 * (r / 8 % 2)): its rows
            // NJJ float4s.
            float* sa = reinterpret_cast<float*>(stage + P_ACT + P_WGT);
            float* swr = sa + 2 * PBT;
            const int t4 = 4 * lane;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int ab =
                    ((((kb * PWT + t4 / WTOK) * NJ + (t4 % WTOK) / 32) * 8 + (t4 & 7)) << 2) + ((t4 >> 3) & 3);
                sa[ab] = ra[kb].x;
                sa[ab + 4] = ra[kb].y;
                sa[ab + 8] = ra[kb].z;
                sa[ab + 12] = ra[kb].w;
                const int wb = ((((kb * PWR + t4 / WROW) * NJJ + (t4 % WROW) / 16) * 4 + ((t4 >> 1) & 3)) << 2) +
                               ((t4 >> 3) & 1) * 2;
                *reinterpret_cast<float2*>(swr + wb) = __half22float2(*reinterpret_cast<const __half2*>(&rw[kb].x));
                *reinterpret_cast<float2*>(swr + wb + 4) = __half22float2(*reinterpret_cast<const __half2*>(&rw[kb].y));
            }
            mb_arrive(full + st);
            if (++s == ks) {
                s = 0;
                b += ncta;
                if (b < tiles) t = tile_of(b);
            }
            if (b < tiles) fetch(t, s);
        }
        return;
    }

    const int ctid = tid - 32;
    const int lane = ctid & 31, warp = ctid >> 5;
    const int wtk = warp / PWR, wrw = warp % PWR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    // ldsm4's four matrices of a pair of 8-row weight blocks: (block, k 0-15), (block, k 16-31), (block + 1, k 0-15),
    // (block + 1, k 16-31), so each block's B fragment is two adjacent registers
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int g = lane >> 2, q = lane & 3;

    int n = 0;
    for (int b = cta; b < tiles; b += ncta) {
        float acc[MT][MR][4] = {};
        for (int s = 0; s < ks; ++s, ++n) {
            const int st = n % PST;
            mb_wait(full + st, (unsigned) (n / PST) & 1u);
            const unsigned char* as = raw + st * P_STAGE;
            const unsigned char* ws = as + P_ACT;
            const float4* sa4 = reinterpret_cast<const float4*>(ws + P_WGT);
            const float4* sw4 = sa4 + PBT / 2;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                unsigned af[MT][4], bf[MR][2];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          su(as + sw64(wtk * WTOK + mt * 16 + a_row, kb * 32 + a_col)));
#pragma unroll
                for (int m2 = 0; m2 < MR; m2 += 2)
                    ldsm4(bf[m2][0], bf[m2][1], bf[m2 + 1][0], bf[m2 + 1][1],
                          su(ws + sw64(wrw * WROW + m2 * 8 + b_row, kb * 32 + b_col)));
                // da[j]: tokens g + 32 j + (0, 8, 16, 24); db[j]: rows 2 q + 16 j + (0, 1, 8, 9)
                float4 da[NJ], db[NJJ];
#pragma unroll
                for (int j = 0; j < NJ; ++j) da[j] = sa4[((kb * PWT + wtk) * NJ + j) * 8 + g];
#pragma unroll
                for (int j = 0; j < NJJ; ++j) db[j] = sw4[((kb * PWR + wrw) * NJJ + j) * 4 + q];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const float da0 = (mt & 1) ? da[mt >> 1].z : da[mt >> 1].x;
                    const float da1 = (mt & 1) ? da[mt >> 1].w : da[mt >> 1].y;
                    // the issue order: row mt's mmas wait for row mt - 3's last FMA (one IMAD by a zero the compiler
                    // cannot see), so a warp scales the last rows' sums while the next row's mmas run, rather than
                    // issuing every mma of the step first and then idling the tensor pipe through the scaling
                    unsigned a[4] = {af[mt][0], af[mt][1], af[mt][2], af[mt][3]};
                    a[0] += __float_as_uint(acc[(mt + MT - 3) % MT][MR - 1][3]) * (unsigned) p.zero;
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr) {
                        const float dbx = (mr & 1) ? db[mr >> 1].z : db[mr >> 1].x;
                        const float dby = (mr & 1) ? db[mr >> 1].w : db[mr >> 1].y;
                        int c[4];
                        mma_s8_m(c, a, bf[mr][0], bf[mr][1]);
                        acc[mt][mr][0] = fmaf(block_sum(c[0]), da0 * dbx, acc[mt][mr][0]);
                        acc[mt][mr][1] = fmaf(block_sum(c[1]), da0 * dby, acc[mt][mr][1]);
                        acc[mt][mr][2] = fmaf(block_sum(c[2]), da1 * dbx, acc[mt][mr][2]);
                        acc[mt][mr][3] = fmaf(block_sum(c[3]), da1 * dby, acc[mt][mr][3]);
                    }
                }
            }
            // the stage's reads (generic proxy) are ordered before the producer's async-proxy refill
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mb_arrive(empty + st);
        }
        // the lane's place in the tile from the thread index read afresh, so no register holds it across the stages
        const int el = (int) sreg_tid() - 32, ew = el >> 5;
        const Tile t = tile_of(b);
        store_tile(p, p.seg[t.si], acc, t.tok0, t.row0, (ew / PWR) * WTOK + ((el & 31) >> 2),
                   (ew % PWR) * WROW + 2 * (el & 3));
    }
}

__global__ __launch_bounds__(P_THREADS, 1)
void gemm_persist_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    persist_stage(p, (int) blockIdx.x, (int) gridDim.x, raw);
}
#else
// Ampere sm_80 native INT8 tensor-core kernel (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 + 2-stage cp.async)
struct Sm80Seg {
    const int8_t* w;
    const __half* w_scale;
    float* dst;
    int64_t ld;
    int rows;
    int w_sc_ld;
    int tile0;
};
struct Sm80Args {
    Sm80Seg seg[MAX_SEG];
    const int8_t* act;
    const float* a_scale;
    int nseg, ntok, cols, tok_tiles, total_tiles, k_tiles, a_sc_ld, epi;
};

__device__ __forceinline__ void cp_async16_sm80(void* dst, const void* src, bool valid) {
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(su(dst)), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ int sw64(int row, int byte) { return row * 64 + (byte ^ ((row & 3) << 4)); }

__global__ __launch_bounds__(128, 3)
void gemm_sm80_64x64_kernel(const Sm80Args p) {
    constexpr int BM = 64, BN = 64, BKS = 64;   // 2 k_blocks (32 each) per stage
    constexpr int WT = 2, WR = 2;               // 4 warps: each 32 tokens x 32 rows (MT=2, MR=4)
    constexpr int MT = 2, MR = 4;
    __shared__ __align__(16) uint8_t sA[2][BM * BKS];
    __shared__ __align__(16) uint8_t sB[2][BN * BKS];
    __shared__ __align__(16) float sAS[2][2][BM];
    __shared__ __align__(16) float sBS[2][2][BN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WR, wn = warp % WR;
    const int group = lane >> 2, tig = lane & 3;

    const int tile_idx = (int) blockIdx.x;
    const int t_tile = tile_idx % p.tok_tiles;
    const int r_tile = tile_idx / p.tok_tiles;
    int si = 0;
    while (si + 1 < p.nseg && r_tile >= p.seg[si + 1].tile0) ++si;
    const Sm80Seg seg = p.seg[si];
    const int tok0 = t_tile * BM;
    const int row0 = (r_tile - seg.tile0) * BN;

    float acc[MT][MR][4] = {};

    auto issue_stage = [&](int kt, int st) {
        const int k0 = kt * BKS;
        // 128 threads x 2 x 16B = 4096B = 64 x 64
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;          // 0..255
            const int rr = idx >> 2;                // 0..63
            const int cb = (idx & 3) << 4;          // 0, 16, 32, 48
            const bool va = (tok0 + rr < p.ntok) && (k0 + cb < p.cols);
            const bool vb = (row0 + rr < seg.rows) && (k0 + cb < p.cols);
            cp_async16_sm80(&sA[st][sw64(rr, cb)], p.act + (size_t) (tok0 + rr) * p.cols + k0 + cb, va);
            cp_async16_sm80(&sB[st][sw64(rr, cb)], seg.w + (size_t) (row0 + rr) * p.cols + k0 + cb, vb);
        }
        // Load scales for the 2 k_blocks (kb0 = kt*2, kb1 = kt*2+1)
        const int kb = kt * 2 + (tid >> 6);
        const int idx = tid & 63;
        sAS[st][tid >> 6][idx] = (tok0 + idx < p.ntok && kb * 32 < p.cols) ? p.a_scale[(size_t) kb * p.a_sc_ld + tok0 + idx] : 0.0f;
        sBS[st][tid >> 6][idx] = (row0 + idx < seg.rows && kb * 32 < p.cols) ? __half2float(seg.w_scale[(size_t) kb * seg.w_sc_ld + row0 + idx]) : 0.0f;
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int nkt = p.k_tiles;
    if (nkt <= 0) return;
    issue_stage(0, 0);
    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt & 1;
        if (kt + 1 < nkt) issue_stage(kt + 1, (kt + 1) & 1);
        if (kt + 1 < nkt) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kb_byte = ks * 32;
            unsigned bf[MR][2];
            float db[MR][2];
            #pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int br = wn * 32 + mr * 8;
                bf[mr][0] = *reinterpret_cast<const unsigned*>(&sB[st][sw64(br + group, kb_byte + tig * 4)]);
                bf[mr][1] = *reinterpret_cast<const unsigned*>(&sB[st][sw64(br + group, kb_byte + 16 + tig * 4)]);
                db[mr][0] = sBS[st][ks][br + tig * 2];
                db[mr][1] = sBS[st][ks][br + tig * 2 + 1];
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ar = wm * 32 + mt * 16;
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&sA[st][sw64(ar + group, kb_byte + tig * 4)]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&sA[st][sw64(ar + group + 8, kb_byte + tig * 4)]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&sA[st][sw64(ar + group, kb_byte + 16 + tig * 4)]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&sA[st][sw64(ar + group + 8, kb_byte + 16 + tig * 4)]);
                const float da0 = sAS[st][ks][ar + group];
                const float da1 = sAS[st][ks][ar + group + 8];
                #pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2, c3;
                    mma_s8(c0, c1, c2, c3, a0, a1, a2, a3, bf[mr][0], bf[mr][1]);
                    acc[mt][mr][0] = fmaf((float) c0, da0 * db[mr][0], acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf((float) c1, da0 * db[mr][1], acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf((float) c2, da1 * db[mr][0], acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf((float) c3, da1 * db[mr][1], acc[mt][mr][3]);
                }
            }
        }
        __syncthreads();
    }

    Args pa{};
    pa.ntok = p.ntok;
    pa.epi = p.epi;
    Seg ps{};
    ps.dst = seg.dst;
    ps.ld = seg.ld;
    ps.rows = seg.rows;
    store_tile(pa, ps, acc, tok0, row0, wm * 32 + group, wn * 32 + 2 * tig);
}
__global__ __launch_bounds__(256, 2)
void gemm_sm80_128x128_kernel(const Sm80Args p) {
    constexpr int BM = 128, BN = 128, BKS = 64, NS = 3;   // 2 k_blocks (32 each) per stage, 3-stage cp.async ring
    constexpr int WR = 4;                                  // 8 warps (2x4): each 64 tokens x 32 rows (MT=4, MR=4)
    constexpr int MT = 4, MR = 4;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint8_t* sA = smem_raw;                                          // [NS][BM * BKS]
    uint8_t* sB = sA + NS * BM * BKS;                                // [NS][BN * BKS]
    float* sAS = reinterpret_cast<float*>(sB + NS * BN * BKS);       // [NS][2][BM]
    float* sBS = sAS + NS * 2 * BM;                                  // [NS][2][BN]

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WR, wn = warp % WR;
    const int group = lane >> 2, tig = lane & 3;

    const int tile_idx = (int) blockIdx.x;
    // Swizzle tile order slightly for better L2 weight reuse across CTAs
    const int t_tile = tile_idx % p.tok_tiles;
    const int r_tile = tile_idx / p.tok_tiles;
    int si = 0;
    while (si + 1 < p.nseg && r_tile >= p.seg[si + 1].tile0) ++si;
    const Sm80Seg seg = p.seg[si];
    const int tok0 = t_tile * BM;
    const int row0 = (r_tile - seg.tile0) * BN;

    float acc[MT][MR][4] = {};
    const int nkt = p.k_tiles;
    if (nkt <= 0) return;

    auto issue_stage = [&](int kt, int st) {
        const int k0 = kt * BKS;
        uint8_t* a_st = sA + st * (BM * BKS);
        uint8_t* b_st = sB + st * (BN * BKS);
        // 256 threads x 2 x 16B = 8192B = 128 x 64
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;          // 0..511
            const int rr = idx >> 2;                // 0..127
            const int cb = (idx & 3) << 4;          // 0, 16, 32, 48
            const bool va = (tok0 + rr < p.ntok) && (k0 + cb < p.cols);
            const bool vb = (row0 + rr < seg.rows) && (k0 + cb < p.cols);
            cp_async16_sm80(a_st + sw64(rr, cb), p.act + (size_t) (tok0 + rr) * p.cols + k0 + cb, va);
            cp_async16_sm80(b_st + sw64(rr, cb), seg.w + (size_t) (row0 + rr) * p.cols + k0 + cb, vb);
        }
        // 256 threads load 2 x 128 floats for sAS and sBS
        const int ks_ld = tid >> 7;   // 0 or 1
        const int idx = tid & 127;
        const int kb = kt * 2 + ks_ld;
        sAS[(st * 2 + ks_ld) * BM + idx] = (tok0 + idx < p.ntok && kb * 32 < p.cols)
            ? p.a_scale[(size_t) kb * p.a_sc_ld + tok0 + idx] : 0.0f;
        sBS[(st * 2 + ks_ld) * BN + idx] = (row0 + idx < seg.rows && kb * 32 < p.cols)
            ? __half2float(seg.w_scale[(size_t) kb * seg.w_sc_ld + row0 + idx]) : 0.0f;
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int preload = nkt < NS ? nkt : NS;
    for (int i = 0; i < preload - 1; ++i) issue_stage(i, i);
    for (int kt = 0; kt < nkt; ++kt) {
        const int next = kt + (NS - 1);
        if (next < nkt) issue_stage(next, next % NS);
        if (next < nkt) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        else if (kt + 2 < nkt) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        const int st = kt % NS;
        const uint8_t* a_st = sA + st * (BM * BKS);
        const uint8_t* b_st = sB + st * (BN * BKS);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kb_byte = ks * 32;
            const float* as_k = sAS + (st * 2 + ks) * BM;
            const float* bs_k = sBS + (st * 2 + ks) * BN;
            unsigned af[MT][4];
            float da[MT][2];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ar = wm * 64 + mt * 16;
                af[mt][0] = *reinterpret_cast<const unsigned*>(a_st + sw64(ar + group, kb_byte + tig * 4));
                af[mt][1] = *reinterpret_cast<const unsigned*>(a_st + sw64(ar + group + 8, kb_byte + tig * 4));
                af[mt][2] = *reinterpret_cast<const unsigned*>(a_st + sw64(ar + group, kb_byte + 16 + tig * 4));
                af[mt][3] = *reinterpret_cast<const unsigned*>(a_st + sw64(ar + group + 8, kb_byte + 16 + tig * 4));
                da[mt][0] = as_k[ar + group];
                da[mt][1] = as_k[ar + group + 8];
            }
            #pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int br = wn * 32 + mr * 8;
                const unsigned b0 = *reinterpret_cast<const unsigned*>(b_st + sw64(br + group, kb_byte + tig * 4));
                const unsigned b1 = *reinterpret_cast<const unsigned*>(b_st + sw64(br + group, kb_byte + 16 + tig * 4));
                const float db0 = bs_k[br + tig * 2];
                const float db1 = bs_k[br + tig * 2 + 1];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int c0, c1, c2, c3;
                    mma_s8(c0, c1, c2, c3, af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1);
                    acc[mt][mr][0] = fmaf((float) c0, da[mt][0] * db0, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf((float) c1, da[mt][0] * db1, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf((float) c2, da[mt][1] * db0, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf((float) c3, da[mt][1] * db1, acc[mt][mr][3]);
                }
            }
        }
        __syncthreads();
    }

    Args pa{};
    pa.ntok = p.ntok;
    pa.epi = p.epi;
    Seg ps{};
    ps.dst = seg.dst;
    ps.ld = seg.ld;
    ps.rows = seg.rows;
    store_tile(pa, ps, acc, tok0, row0, wm * 64 + group, wn * 32 + 2 * tig);
}

// Fast Ampere sm_80 BF16 Tensor Core path for large Q8_0 prompt GEMMs (~241 TFLOPS vs ~102 TOPS custom INT8).
// Coalesced: 8 threads per 32-element Q8 block (each thread loads 1 char4 and stores 1 uint2 = 4 BF16s).
__global__ void deq_q8_a_bf16_kernel(const int8_t* __restrict__ x, const float* __restrict__ sc,
                                     __nv_bfloat16* __restrict__ out, int M, int K, int sc_ld) {
    const int kb = K >> 5;
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk = t >> 3;
    if (blk >= (int64_t) M * kb) return;
    const int r = (int) (blk / kb), k = (int) (blk - (int64_t) r * kb);
    const float d = sc[(size_t) k * sc_ld + r];
    const char4 c = reinterpret_cast<const char4*>(x)[t];
    const __nv_bfloat162 p0 = __floats2bfloat162_rn((float) c.x * d, (float) c.y * d);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn((float) c.z * d, (float) c.w * d);
    uint2 pk;
    pk.x = *reinterpret_cast<const uint32_t*>(&p0);
    pk.y = *reinterpret_cast<const uint32_t*>(&p1);
    reinterpret_cast<uint2*>(out)[t] = pk;
}

__global__ void deq_q8_b_bf16_kernel(const int8_t* __restrict__ w, const __half* __restrict__ sc,
                                     __nv_bfloat16* __restrict__ out, int N, int K, int sc_ld) {
    const int kb = K >> 5;
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk = t >> 3;
    if (blk >= (int64_t) N * kb) return;
    const int r = (int) (blk / kb), k = (int) (blk - (int64_t) r * kb);
    const float d = __half2float(sc[(size_t) k * sc_ld + r]);
    const char4 c = reinterpret_cast<const char4*>(w)[t];
    const __nv_bfloat162 p0 = __floats2bfloat162_rn((float) c.x * d, (float) c.y * d);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn((float) c.z * d, (float) c.w * d);
    uint2 pk;
    pk.x = *reinterpret_cast<const uint32_t*>(&p0);
    pk.y = *reinterpret_cast<const uint32_t*>(&p1);
    reinterpret_cast<uint2*>(out)[t] = pk;
}

bool try_cublas_bf16_sm80(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows,
                          Epilogue epi, void* stream) {
    static const bool enabled = [] {
        const char* e = std::getenv("BASALT_Q8_BF16");
        return !(e && e[0] == '0');
    }();
    if (!enabled || epi == Epilogue::StoreBF16 || rows < 512 || w_cols < 256 || (w_cols & 31) != 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    struct DevState {
        cublasHandle_t h = nullptr;
        __nv_bfloat16* a_buf = nullptr;
        size_t a_cap = 0;
        __nv_bfloat16* b_buf = nullptr;
        size_t b_cap = 0;
        bool bad = false;
    };
    static DevState st[64];
    DevState& ds = st[dev];
    if (ds.bad) return false;
    if (!ds.h) {
        if (cublasCreate(&ds.h) != CUBLAS_STATUS_SUCCESS) { ds.bad = true; return false; }
    }
    cublasSetStream(ds.h, (cudaStream_t) stream);
    const size_t kSlabM = 4096;
    const size_t need_a = std::min<size_t>((size_t) rows, kSlabM) * (size_t) w_cols * sizeof(__nv_bfloat16);
    size_t max_n = 0, sum_n = 0;
    for (int i = 0; i < nseg; ++i) {
        max_n = std::max<size_t>(max_n, (size_t) seg[i].rows);
        sum_n += (size_t) seg[i].rows;
    }
    const size_t sum_b_bytes = sum_n * (size_t) w_cols * sizeof(__nv_bfloat16);
    const bool hoist_a = (nseg > 1) && (nseg <= 16) && (sum_b_bytes <= (128u << 20));
    const size_t need_b = hoist_a ? sum_b_bytes : (max_n * (size_t) w_cols * sizeof(__nv_bfloat16));
    if (need_a > ds.a_cap) {
        if (ds.a_buf) cudaFree(ds.a_buf);
        ds.a_buf = nullptr; ds.a_cap = 0;
        if (cudaMalloc(&ds.a_buf, need_a) != cudaSuccess) { cudaGetLastError(); return false; }
        ds.a_cap = need_a;
    }
    if (need_b > ds.b_cap) {
        if (ds.b_buf) cudaFree(ds.b_buf);
        ds.b_buf = nullptr; ds.b_cap = 0;
        if (cudaMalloc(&ds.b_buf, need_b) != cudaSuccess) { cudaGetLastError(); return false; }
        ds.b_cap = need_b;
    }
    const int8_t* a_codes = static_cast<const int8_t*>(act);
    const size_t a_sc_off = ((size_t) rows * (size_t) w_cols + 15) & ~size_t(15);
    const float* a_sc = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + a_sc_off);
    const int a_sc_ld = (int) act_scale_ld(rows);
    const float alpha = 1.0f;
    const float beta = (epi == Epilogue::Add) ? 1.0f : 0.0f;
    const cudaStream_t cs = (cudaStream_t) stream;
    if (hoist_a) {
        size_t off_b[16];
        size_t cur = 0;
        for (int i = 0; i < nseg; ++i) {
            off_b[i] = cur;
            const Segment& s = seg[i];
            const int64_t tot_b = s.rows * (w_cols >> 5);
            deq_q8_b_bf16_kernel<<<(unsigned) ((tot_b * 8 + 255) / 256), 256, 0, cs>>>(
                s.w, reinterpret_cast<const __half*>(s.w_scales_t), ds.b_buf + cur, (int) s.rows, (int) w_cols,
                (int) scale_plane_ld(s.rows));
            cur += (size_t) s.rows * (size_t) w_cols;
        }
        for (int64_t m0 = 0; m0 < rows; m0 += (int64_t) kSlabM) {
            const int m = (int) std::min<int64_t>((int64_t) kSlabM, rows - m0);
            const int64_t tot_a = (int64_t) m * (w_cols >> 5);
            deq_q8_a_bf16_kernel<<<(unsigned) ((tot_a * 8 + 255) / 256), 256, 0, cs>>>(
                a_codes + m0 * w_cols, a_sc + m0, ds.a_buf, m, (int) w_cols, a_sc_ld);
            for (int i = 0; i < nseg; ++i) {
                const Segment& s = seg[i];
                const cublasStatus_t rc = cublasGemmEx(
                    ds.h, CUBLAS_OP_T, CUBLAS_OP_N, (int) s.rows, m, (int) w_cols, &alpha,
                    ds.b_buf + off_b[i], CUDA_R_16BF, (int) w_cols,
                    ds.a_buf, CUDA_R_16BF, (int) w_cols,
                    &beta, s.dst + m0 * s.ld_dst, CUDA_R_32F, (int) s.ld_dst,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (rc != CUBLAS_STATUS_SUCCESS) return false;
            }
        }
    } else {
        for (int i = 0; i < nseg; ++i) {
            const Segment& s = seg[i];
            const int64_t tot_b = s.rows * (w_cols >> 5);
            deq_q8_b_bf16_kernel<<<(unsigned) ((tot_b * 8 + 255) / 256), 256, 0, cs>>>(
                s.w, reinterpret_cast<const __half*>(s.w_scales_t), ds.b_buf, (int) s.rows, (int) w_cols,
                (int) scale_plane_ld(s.rows));
            for (int64_t m0 = 0; m0 < rows; m0 += (int64_t) kSlabM) {
                const int m = (int) std::min<int64_t>((int64_t) kSlabM, rows - m0);
                const int64_t tot_a = (int64_t) m * (w_cols >> 5);
                deq_q8_a_bf16_kernel<<<(unsigned) ((tot_a * 8 + 255) / 256), 256, 0, cs>>>(
                    a_codes + m0 * w_cols, a_sc + m0, ds.a_buf, m, (int) w_cols, a_sc_ld);
                const cublasStatus_t rc = cublasGemmEx(
                    ds.h, CUBLAS_OP_T, CUBLAS_OP_N, (int) s.rows, m, (int) w_cols, &alpha,
                    ds.b_buf, CUDA_R_16BF, (int) w_cols,
                    ds.a_buf, CUDA_R_16BF, (int) w_cols,
                    &beta, s.dst + m0 * s.ld_dst, CUDA_R_32F, (int) s.ld_dst,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (rc != CUBLAS_STATUS_SUCCESS) return false;
            }
        }
    }
    return true;
}
#endif

template <bool Pad>
__global__ void quantize_q8_planes_vec4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                               int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const float4 v = *reinterpret_cast<const float4*>(x + r * ld + (k << 5) + idx);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v.x * id), (signed char) __float2int_rn(v.y * id),
            (signed char) __float2int_rn(v.z * id), (signed char) __float2int_rn(v.w * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if constexpr (Pad) store_act_scale<8>(scales + k * sc_ld, r, rows, sc_ld, d);
    else if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

__global__ void quantize_q8_planes_scalar_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                                 int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const float v = x[r * ld + (k << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    store_act_scale<32>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// quantize_q8_planes_vec4_kernel over 16-bit rows: a warp takes four blocks of 32, a lane four values (8 bytes)
__global__ void quantize_q8_planes_h4_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                             int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                             float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const uint2 u = *reinterpret_cast<const uint2*>(x + r * ld + (k << 5) + idx);
    const auto wide = [bf16](uint32_t h) {
        return bf16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half((unsigned short) h));
    };
    const float v0 = wide(u.x & 0xffffu), v1 = wide(u.x >> 16), v2 = wide(u.y & 0xffffu), v3 = wide(u.y >> 16);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v0 * id), (signed char) __float2int_rn(v1 * id),
            (signed char) __float2int_rn(v2 * id), (signed char) __float2int_rn(v3 * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    store_act_scale<8>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// quantize_q8_planes_scalar_kernel over 16-bit rows (one warp a block of 32)
__global__ void quantize_q8_planes_h_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                            int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                            float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint16_t u = x[r * ld + (k << 5) + lane];
    const float v = bf16 ? __uint_as_float((uint32_t) u << 16) : __half2float(__ushort_as_half(u));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    store_act_scale<32>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// one Q8_0 block a warp: lane l moves code l; lane 0 the scale, into the transposed plane (row r's block k at
// k * sc_ld + r)
__global__ void from_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row0, int64_t rows, int64_t nb,
                                 int64_t sc_ld, int8_t* __restrict__ codes, uint16_t* __restrict__ scales_t) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint8_t* bp = blocks + ((row0 + r) * nb + k) * 34;
    codes[(r * nb + k) * 32 + lane] = (int8_t) bp[2 + lane];
    if (lane == 0) scales_t[k * sc_ld + r] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
}

__global__ void zero_scale_tail_kernel(int64_t rows, int64_t nb, int64_t sc_ld, uint16_t* __restrict__ scales_t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t pad = sc_ld - rows;
    if (i >= nb * pad) return;
    scales_t[(i / pad) * sc_ld + rows + i % pad] = 0;
}

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t nb, int64_t dst_ld,
                                        uint16_t* __restrict__ dst) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kb = (int64_t) blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= dst_ld || kb >= nb) return;
    dst[kb * dst_ld + col] = col < rows ? src[col * nb + kb] : (uint16_t) 0;
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~size_t(15); }

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = []() -> EncodeFn {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) !=
                cudaSuccess ||
            !fp)
            return nullptr;
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows, int box_k) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) cols, (cuuint64_t) rows}, str[1] = {(cuuint64_t) cols};
    const cuuint32_t box[2] = {(cuuint32_t) box_k, (cuuint32_t) box_rows}, es[2] = {1, 1};
    // the swizzle spans the box's K bytes: 64 (the persistent kernel's stages) or 128
    const CUtensorMapSwizzle swz = box_k == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    const CUresult rc =
        f ? f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
          : CUDA_ERROR_NOT_FOUND;
    if (rc != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill q8: tensor map for [%lld x %lld] failed (rc=%d)", (long long) rows,
                           (long long) cols, (int) rc);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

// the SMs of the card the kernel runs on, which a persistent grid is sized by (core::plan_sms gives the planning
// card's, for work whose bits depend on the split; the route and the grid here leave the bits as they are)
int sm_count(int dev) {
    static std::atomic<int> cached[64];
    int v = dev >= 0 && dev < 64 ? cached[dev].load(std::memory_order_relaxed) : 0;
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) {
            cudaGetLastError();
            v = 1;
        }
        if (dev >= 0 && dev < 64) cached[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (size_t) (cols >> 5) * (size_t) act_scale_ld(rows) * sizeof(float);
}

float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + scale_off(rows, cols));
}

size_t scale_plane_bytes(int64_t rows, int64_t cols) {
    return (size_t) (cols >> 5) * (size_t) scale_plane_ld(rows) * sizeof(uint16_t);
}

void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: transpose_scales cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5;
    const int64_t dst_ld = scale_plane_ld(rows);
    const dim3 blk(32, 8);
    const dim3 grd((unsigned) ((dst_ld + 31) / 32), (unsigned) ((nb + 7) / 8));
    transpose_scales_kernel<<<grd, blk, 0, (cudaStream_t) stream>>>(row_major, rows, nb, dst_ld, col_major);
    ck("transpose_scales");
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 15) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        const unsigned grid = (unsigned) (((nblocks + 3) / 4 + 7) / 8);
        const auto kernel = rows == act_scale_ld(rows) ? quantize_q8_planes_vec4_kernel<false>
                                                       : quantize_q8_planes_vec4_kernel<true>;
        kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        const unsigned grid = (unsigned) ((nblocks + 7) / 8);
        quantize_q8_planes_scalar_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize");
}

void quantize_h(const uint16_t* x, bool bf16, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 7) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        quantize_q8_planes_h4_kernel<<<(unsigned) (((nblocks + 3) / 4 + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        quantize_q8_planes_h_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize_h");
}

void from_q8_0(const void* blocks, int64_t row0, int64_t rows, int64_t cols, int8_t* codes, uint16_t* scales_t,
               void* stream) {
    if (rows <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: from_q8_0 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5, sc_ld = scale_plane_ld(rows);
    const int64_t nblocks = rows * nb;
    from_q8_0_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), row0, rows, nb, sc_ld, codes, scales_t);
    if (sc_ld > rows) {
        const int64_t n = nb * (sc_ld - rows);
        zero_scale_tail_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(rows, nb, sc_ld, scales_t);
    }
    ck("from_q8_0");
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi,
                    void* stream) {
    if (rows <= 0 || nseg < 1) return;
    if (nseg > MAX_SEG || w_cols <= 0 || w_cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 90
    if (try_cublas_bf16_sm80(seg, nseg, w_cols, act, rows, epi, stream)) {
        ck("gemm_sm80_bf16");
        return;
    }
    // Choose 128x128 3-stage cp.async kernel for large matrices (fills 126 SMs on CMP 170HX), 64x64 otherwise.
    int total_tiles_128 = 0;
    for (int i = 0; i < nseg; ++i) total_tiles_128 += (int) ((seg[i].rows + 127) / 128);
    const int tok_tiles_128 = (int) ((rows + 127) / 128);
    const bool use_128 = (rows >= 256) && (tok_tiles_128 * total_tiles_128 >= 64);
    const int bt = use_128 ? 128 : 64;
    const int br = use_128 ? 128 : 64;
    Sm80Args p{};
    p.act = static_cast<const int8_t*>(act);
    p.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.cols = (int) w_cols;
    p.tok_tiles = (int) ((rows + bt - 1) / bt);
    p.k_tiles = (int) ((w_cols + 63) / 64);
    p.a_sc_ld = (int) act_scale_ld(rows);
    p.epi = (int) epi;
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 2 != 0 || !s.w_scales_t || ((uintptr_t) s.w & 15) != 0 ||
            ((uintptr_t) s.w_scales_t & 15) != 0 || ((uintptr_t) s.dst & (epi == Epilogue::StoreBF16 ? 3 : 7)) != 0 || s.ld_dst % 2 != 0 ||
            s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill q8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        p.seg[i] = {s.w, reinterpret_cast<const __half*>(s.w_scales_t), s.dst, s.ld_dst, (int) s.rows,
                    (int) scale_plane_ld(s.rows), tiles};
        tiles += (int) ((s.rows + br - 1) / br);
    }
    p.total_tiles = tiles;
    const unsigned grid = (unsigned) (p.tok_tiles * p.total_tiles);
    if (use_128) {
        constexpr int kSmem128 = 3 * (128 * 64 + 128 * 64 + 2 * 128 * 4 + 2 * 128 * 4);
        static std::atomic<bool> cfg128[64];
        int dev = 0; cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !cfg128[dev].load(std::memory_order_acquire)) {
            cudaFuncSetAttribute(gemm_sm80_128x128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem128);
            cfg128[dev].store(true, std::memory_order_release);
        }
        gemm_sm80_128x128_kernel<<<grid, 256, kSmem128, (cudaStream_t) stream>>>(p);
    } else {
        gemm_sm80_64x64_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(p);
    }
    ck("gemm_sm80");
#else
    static std::atomic<bool> configured[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !configured[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(gemm_64x64_ws_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<64, 64>());
        cudaFuncSetAttribute(gemm_persist_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P_SMEM);
        configured[dev].store(true, std::memory_order_release);
    }
    int tiles_128 = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 2 != 0 || !s.w_scales_t || ((uintptr_t) s.w & 15) != 0 ||
            ((uintptr_t) s.w_scales_t & 15) != 0 || ((uintptr_t) s.dst & (epi == Epilogue::StoreBF16 ? 3 : 7)) != 0 || s.ld_dst % 2 != 0 ||
            s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill q8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        tiles_128 += (int) ((s.rows + 127) / 128);
    }
    const int tok_128 = (int) ((rows + 127) / 128);
    const int sms = sm_count(dev);
    // the persistent kernel from 1024 tokens and 512 columns, where its 128 x 128 tiles give every SM one and fill the
    // SMs' rounds to at least three quarters (an SM idle in the last round waits for that round's tiles); the 64 x 64
    // kernel, two CTAs an SM over four times the tiles, otherwise
    const int tiles_p = tok_128 * tiles_128, rounds = (tiles_p + sms - 1) / sms;
    const bool use_128 = rows >= 1024 && w_cols >= 512 && tiles_p >= sms && 4 * tiles_p >= 3 * rounds * sms;
    const int bt = use_128 ? 128 : 64;
    const int br = use_128 ? 128 : 64;

    const int box_k = use_128 ? PBK : BK;
    Args p{};
    tmap(&p.tm[0], act, rows, w_cols, bt, box_k);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        tmap(&p.tm[1 + i], s.w, s.rows, w_cols, br, box_k);
        p.seg[i] = {reinterpret_cast<const __half*>(s.w_scales_t), s.dst, s.ld_dst, (int) s.rows,
                    (int) scale_plane_ld(s.rows), tiles};
        tiles += (int) ((s.rows + br - 1) / br);
    }
    p.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.tok_tiles = (int) ((rows + bt - 1) / bt);
    p.total_tiles = tiles;
    p.k_tiles = (int) ((w_cols + BK - 1) / BK);
    p.k_blocks = (int) (w_cols >> 5);
    p.a_sc_ld = (int) act_scale_ld(rows);
    p.epi = (int) epi;
    p.zero = 0;
    const unsigned grid = (unsigned) (p.tok_tiles * p.total_tiles);
    if (use_128) {
        gemm_persist_kernel<<<std::min<unsigned>(grid, (unsigned) sms), P_THREADS, P_SMEM, (cudaStream_t) stream>>>(p);
    } else {
        gemm_64x64_ws_kernel<<<grid, 160, smem_bytes<64, 64>(), (cudaStream_t) stream>>>(p);
    }
    ck("gemm");
#endif
}

void gemm(const int8_t* w, const uint16_t* w_scales_t, int64_t w_rows, int64_t w_cols, const void* act, int64_t rows,
          float* dst, int64_t ld_dst, Epilogue epi, void* stream) {
    const Segment s{w, w_rows, w_scales_t, dst, ld_dst};
    gemm_segmented(&s, 1, w_cols, act, rows, epi, stream);
}

}  // namespace basalt::prefill::q8
