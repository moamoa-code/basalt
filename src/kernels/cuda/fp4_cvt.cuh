#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu) and the decode verify attention (qsa_dec_attn.cu). cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2 exist only on the arch- and
// family-specific targets, so only translation units built for BASALT_CUDA_ARCH_A include this header.

namespace basalt::kernels {

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j] (the
// conversions read the bytes in place, no shifts)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
__device__ __forceinline__ uint32_t e4m3_byte_f16_sw(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t mag = b & 0x7fu;
    if (mag == 0x7fu) return 0x7fffu;
    if (mag < 8u) return sign | (__byte_perm(0x1e1c1800u, 0x23222120u, mag) << 8);
    return sign | ((mag + 0x40u) << 7);
}
#endif

__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (w >> (8 * i)) & 0xffu;
        const uint32_t hi = __byte_perm(0x3e3c3800u, 0x46444240u, ((b & 7u) << 4) | ((b & 0x70u) << 8));
        d[i] = hi | ((b & 8u) << 12) | ((b & 0x80u) << 24);
    }
#else
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#endif
}
// the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    lo = e4m3_byte_f16_sw(w & 0xffu) | (e4m3_byte_f16_sw((w >> 8) & 0xffu) << 16);
    hi = e4m3_byte_f16_sw((w >> 16) & 0xffu) | (e4m3_byte_f16_sw((w >> 24) & 0xffu) << 16);
#else
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(w));
#endif
}

// The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair
// {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included.
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) db, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);   // the codes convert to their true E2M1 values: the scale stays raw
}

}  // namespace basalt::kernels
