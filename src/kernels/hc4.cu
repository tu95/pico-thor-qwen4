#include "hc4.cuh"
#include "dense.cuh"
#include <cuda.h>
#include <mutex>
#include <unordered_map>

namespace pico {
namespace {

// Vectorized uint4 Group=2048 RMSNorm (1 + weight) across [T, 4, 2048] (+ optional L2-hot FP16 mirror!).
// Grid = (T * 4), Block = 256 (each thread owns 1 uint4 = 8 BF16 -> 256 * 8 = 2048!).
__global__ void k_hc4_rmsnorm_plus1(const __nv_bfloat16* x,
                                    const __nv_bfloat16* __restrict__ w,
                                    __nv_bfloat16* out,
                                    __half* out_f16 = nullptr) {
    const int row = blockIdx.x; // t * 4 + s
    const int s   = row & 3;
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + (size_t)s * kHidden) + threadIdx.x);
    pdl_wait();

    const uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)row * kHidden)[threadIdx.x];

    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 xf0 = __bfloat1622float2(xp[0]), xf1 = __bfloat1622float2(xp[1]);
    float2 xf2 = __bfloat1622float2(xp[2]), xf3 = __bfloat1622float2(xp[3]);

    float ss = fmaf(xf0.x, xf0.x, fmaf(xf0.y, xf0.y,
               fmaf(xf1.x, xf1.x, fmaf(xf1.y, xf1.y,
               fmaf(xf2.x, xf2.x, fmaf(xf2.y, xf2.y,
               fmaf(xf3.x, xf3.x, xf3.y * xf3.y)))))));

    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)kHidden + kRmsEps);
    }
    __syncthreads();
    const float inv = smem[0];

    float2 wf0 = __bfloat1622float2(wp[0]), wf1 = __bfloat1622float2(wp[1]);
    float2 wf2 = __bfloat1622float2(wp[2]), wf3 = __bfloat1622float2(wp[3]);

    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(xf0.x * inv * (1.0f + wf0.x), xf0.y * inv * (1.0f + wf0.y));
    op[1] = __floats2bfloat162_rn(xf1.x * inv * (1.0f + wf1.x), xf1.y * inv * (1.0f + wf1.y));
    op[2] = __floats2bfloat162_rn(xf2.x * inv * (1.0f + wf2.x), xf2.y * inv * (1.0f + wf2.y));
    op[3] = __floats2bfloat162_rn(xf3.x * inv * (1.0f + wf3.x), xf3.y * inv * (1.0f + wf3.y));
    reinterpret_cast<uint4*>(out + (size_t)row * kHidden)[threadIdx.x] = ov;
    if (out_f16) {
        reinterpret_cast<uint4*>(out_f16 + (size_t)row * kHidden)[threadIdx.x] = bf16x8_to_f16x8_clamped(ov);
    }
}

// Vectorized uint4 SiLU(x / 4) in-place (8x faster than scalar!)
__global__ void k_silu_div4_inplace(__nv_bfloat16* __restrict__ x, int N) {
    const int n_u4 = N >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_u4) {
        uint4* p = reinterpret_cast<uint4*>(x) + idx;
        uint4 v = *p;
        __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            b[j] = __floats2bfloat162_rn(silu_f32(f.x * 0.25f), silu_f32(f.y * 0.25f));
        }
        *p = v;
    }
}

// Vectorized uint4 mix reduce + OPTIONAL fused 1-pass inject_w computation!
// Reads xn_sub (4 MiB) & up_sub (4 MiB) ONCE from Thor's 24 MiB L2 cache (saves 32 MiB DRAM read per HC4!).
// Grid = (T), Block = 256 (1 uint4 = 8 BF16/thread -> 256 * 8 = 2048!)
__global__ void k_hc4_mix_reduce_and_inject(const __nv_bfloat16* __restrict__ xn,
                                            const __nv_bfloat16* __restrict__ up,
                                            const float* __restrict__ up_row_scale, // nullptr if already scaled
                                            const __nv_bfloat16* __restrict__ W_inj,// [4, 8192] or nullptr
                                            __nv_bfloat16* __restrict__ mixed,      // [T, 2048]
                                            float* __restrict__ inject_w_out,       // [T, 4] or nullptr
                                            int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* r_xn = xn + (size_t)t * kHCDim;
    const __nv_bfloat16* r_up = up + (size_t)t * kHCDim;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool do_inj = (W_inj != nullptr && inject_w_out != nullptr);

#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(r_xn + s * kHidden) + threadIdx.x);
        uint4 uv = __ldg(reinterpret_cast<const uint4*>(r_up + s * kHidden) + threadIdx.x);
        const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* up2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        float2 x0 = __bfloat1622float2(xp[0]), u0 = __bfloat1622float2(up2[0]);
        float2 x1 = __bfloat1622float2(xp[1]), u1 = __bfloat1622float2(up2[1]);
        float2 x2 = __bfloat1622float2(xp[2]), u2 = __bfloat1622float2(up2[2]);
        float2 x3 = __bfloat1622float2(xp[3]), u3 = __bfloat1622float2(up2[3]);
        if (up_row_scale) {
            const float4* sp = reinterpret_cast<const float4*>(up_row_scale + s * kHidden) + threadIdx.x * 2;
            float4 s0 = __ldg(sp + 0), s1 = __ldg(sp + 1);
            u0.x *= s0.x; u0.y *= s0.y; u1.x *= s0.z; u1.y *= s0.w;
            u2.x *= s1.x; u2.y *= s1.y; u3.x *= s1.z; u3.y *= s1.w;
        }
        a0 = fmaf(x0.x, sigmoid_f32(u0.x), a0); a1 = fmaf(x0.y, sigmoid_f32(u0.y), a1);
        a2 = fmaf(x1.x, sigmoid_f32(u1.x), a2); a3 = fmaf(x1.y, sigmoid_f32(u1.y), a3);
        a4 = fmaf(x2.x, sigmoid_f32(u2.x), a4); a5 = fmaf(x2.y, sigmoid_f32(u2.y), a5);
        a6 = fmaf(x3.x, sigmoid_f32(u3.x), a6); a7 = fmaf(x3.y, sigmoid_f32(u3.y), a7);

        if (do_inj) {
            const int vec_idx = (s * kHidden >> 3) + threadIdx.x;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint4 wv = __ldg(reinterpret_cast<const uint4*>(W_inj + (size_t)k * kHCDim) + vec_idx);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
                float2 w2 = __bfloat1622float2(wp[2]), w3 = __bfloat1622float2(wp[3]);
                inj[k] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y,
                         fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
                         fmaf(x2.x, w2.x, fmaf(x2.y, w2.y,
                         fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, inj[k]))))))));
            }
        }
    }

    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(a0 * 0.25f, a1 * 0.25f);
    op[1] = __floats2bfloat162_rn(a2 * 0.25f, a3 * 0.25f);
    op[2] = __floats2bfloat162_rn(a4 * 0.25f, a5 * 0.25f);
    op[3] = __floats2bfloat162_rn(a6 * 0.25f, a7 * 0.25f);
    reinterpret_cast<uint4*>(mixed + (size_t)t * kHidden)[threadIdx.x] = ov;

    if (do_inj) {
        __shared__ float smem[4][8];
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v = warp_reduce_sum(inj[k]);
            if (lane == 0) smem[k][wid] = v;
        }
        __syncthreads();
        if (wid == 0 && lane < 32) {
            int k = lane >> 3;
            int w = lane & 7;
            float v = smem[k][w];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (w == 0) {
                inject_w_out[(size_t)t * kHC + k] = 2.0f * sigmoid_f32(v * 0.25f);
            }
        }
    }
}

// ============================================================================
// Fused HC4 Up [8192, 256] + Sigmoid Mix Reduce -> mixed [T, 2048]
// M == 1: 256-bit ld.global.nc.v8.u32 (8 lanes x 32B = 256B exact!), 4 cols/warp, 3 shuffles!
// ============================================================================
template <bool X_IS_F16, int WARPS = 2>
__global__ void k_hc4_up_mix_fp8_m1(const uint8_t* __restrict__ W_fp8,    // [8192, 256]
                                    const float* __restrict__ row_scale,  // [8192]
                                    const void* X_ptr,                    // [1, 256] __half or BF16
                                    const __nv_bfloat16* xn,              // [1, 8192]
                                    __nv_bfloat16* mixed)                 // [1, 2048]
{
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int sub_d = lane >> 3;        // 0..3 -> 4 cols/warp
    const int kc    = lane & 7;         // 0..7 -> 32 elements = 32 FP8 bytes/lane = 256B exact!
    const int d     = (blockIdx.x * WARPS + wid) * 4 + sub_d;

    // PDL: prefetch read-only W_up into L2 while predecessor (hc4_down) drains!
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        if ((kc & 3) == 0) pdl_prefetch_l2(W_fp8 + (size_t)(s * kHidden + d) * kHCRank + kc * 32);
    }
    pdl_wait();


    const uint4* xp = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(X_ptr) + kc * 32);
    // Keep compact 16-reg uint4 X across all 4 streams (64 regs total, 0 spills, pure BF16->FP32 when !X_IS_F16!)
    const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

    auto dot8_f32 = [](uint32_t w0, uint32_t w1, const uint4& xv) -> float {
        uint32_t h0, h1, h2, h3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short)(w0 & 0xFFFFu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short)(w0 >> 16)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short)(w1 & 0xFFFFu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"((unsigned short)(w1 >> 16)));
#else
        __half2 p0 = __floats2half2_rn(fp8_e4m3_to_f32(w0 & 255), fp8_e4m3_to_f32((w0 >> 8) & 255));
        __half2 p1 = __floats2half2_rn(fp8_e4m3_to_f32((w0 >> 16) & 255), fp8_e4m3_to_f32(w0 >> 24));
        __half2 p2 = __floats2half2_rn(fp8_e4m3_to_f32(w1 & 255), fp8_e4m3_to_f32((w1 >> 8) & 255));
        __half2 p3 = __floats2half2_rn(fp8_e4m3_to_f32((w1 >> 16) & 255), fp8_e4m3_to_f32(w1 >> 24));
        h0 = *reinterpret_cast<uint32_t*>(&p0); h1 = *reinterpret_cast<uint32_t*>(&p1);
        h2 = *reinterpret_cast<uint32_t*>(&p2); h3 = *reinterpret_cast<uint32_t*>(&p3);
#endif
        const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        const float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        float2 xf0, xf1, xf2, xf3;
        if constexpr (X_IS_F16) {
            const __half2* px = reinterpret_cast<const __half2*>(&xv);
            xf0 = __half22float2(px[0]); xf1 = __half22float2(px[1]);
            xf2 = __half22float2(px[2]); xf3 = __half22float2(px[3]);
        } else {
            const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
            xf0 = __bfloat1622float2(px[0]); xf1 = __bfloat1622float2(px[1]);
            xf2 = __bfloat1622float2(px[2]); xf3 = __bfloat1622float2(px[3]);
        }
        return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
               fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
    };

    float mix_acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const int row = s * kHidden + d;
        uint32_t w[8];
        ld_v8_u32(W_fp8 + (size_t)row * kHCRank + kc * 32, w);
        float acc = (dot8_f32(w[0], w[1], x0) + dot8_f32(w[2], w[3], x1))
                  + (dot8_f32(w[4], w[5], x2) + dot8_f32(w[6], w[7], x3));
        acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);
        if (kc == 0) {
            float up_v = acc * __ldg(row_scale + row);
            mix_acc = fmaf(bf16_to_f32(xn[row]), sigmoid_f32(up_v), mix_acc);
        }
    }
    if (kc == 0) {
        mixed[d] = f32_to_bf16(mix_acc * 0.25f);
    }
}

// T = 2..32 FP8 Tensor Core mma_f16_m16n8k16 fused up + mix with 4-warp Split-S (128 CTAs = 9.14 waves)!
// Template X_IS_F16=true reads pre-converted __half down directly; M_TILES = 1, 2, 4 covers M = 2..32!
template <bool X_IS_F16, int M_TILES>
__global__ void k_hc4_up_mix_fp8_mma_splits(const uint8_t* __restrict__ W_fp8,    // [8192, 256]
                                            const float* __restrict__ row_scale,  // [8192]
                                            const void* __restrict__ X_ptr,       // [M, 256] __half or BF16
                                            const __nv_bfloat16* __restrict__ xn, // [M, 8192]
                                            __nv_bfloat16* __restrict__ mixed,    // [M, 2048]
                                            int M) {
    const int s    = threadIdx.x >> 5; // 0..3 -> stream
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int d0   = blockIdx.x * 16 + gid;
    const int d1   = d0 + 8;
    const int r0   = s * kHidden + d0;
    const int r1   = s * kHidden + d1;

    const uint4* W0_u4 = reinterpret_cast<const uint4*>(W_fp8 + (size_t)r0 * kHCRank);
    const uint4* W1_u4 = reinterpret_cast<const uint4*>(W_fp8 + (size_t)r1 * kHCRank);
    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(X_ptr) + (size_t)mr * kHCRank) : nullptr;
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto fp8_4_to_f16_2 = [](uint32_t w, uint32_t& h0, uint32_t& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short)(w & 0xFFFFu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short)(w >> 16)));
#else
        __half2 p0 = __floats2half2_rn(fp8_e4m3_to_f32((uint8_t)(w & 0xFFu)), fp8_e4m3_to_f32((uint8_t)((w >> 8) & 0xFFu)));
        __half2 p1 = __floats2half2_rn(fp8_e4m3_to_f32((uint8_t)((w >> 16) & 0xFFu)), fp8_e4m3_to_f32((uint8_t)((w >> 24) & 0xFFu)));
        h0 = *reinterpret_cast<uint32_t*>(&p0); h1 = *reinterpret_cast<uint32_t*>(&p1);
#endif
    };

#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int kw   = iter * 4 + tid;
        const int xoff = kw * 2;
        uint4 w0 = __ldg(W0_u4 + kw);
        uint4 w1 = __ldg(W1_u4 + kw);
        if constexpr (M_TILES == 1) {
            uint4 xa, xb;
            if constexpr (X_IS_F16) {
                xa = xm[0] ? __ldg(xm[0] + xoff + 0) : z4;
                xb = xm[0] ? __ldg(xm[0] + xoff + 1) : z4;
            } else {
                xa = xm[0] ? bf16x8_to_f16x8_clamped(__ldg(xm[0] + xoff + 0)) : z4;
                xb = xm[0] ? bf16x8_to_f16x8_clamped(__ldg(xm[0] + xoff + 1)) : z4;
            }
            uint32_t a[4];
            fp8_4_to_f16_2(w0.x, a[0], a[2]); fp8_4_to_f16_2(w1.x, a[1], a[3]);
            mma_f16_m16n8k16(d[0], a, xa.x, xa.y);
            fp8_4_to_f16_2(w0.y, a[0], a[2]); fp8_4_to_f16_2(w1.y, a[1], a[3]);
            mma_f16_m16n8k16(d[0], a, xa.z, xa.w);
            fp8_4_to_f16_2(w0.z, a[0], a[2]); fp8_4_to_f16_2(w1.z, a[1], a[3]);
            mma_f16_m16n8k16(d[0], a, xb.x, xb.y);
            fp8_4_to_f16_2(w0.w, a[0], a[2]); fp8_4_to_f16_2(w1.w, a[1], a[3]);
            mma_f16_m16n8k16(d[0], a, xb.z, xb.w);
        } else {
            uint32_t a0[4], a1[4];
            fp8_4_to_f16_2(w0.x, a0[0], a0[2]); fp8_4_to_f16_2(w1.x, a0[1], a0[3]);
            fp8_4_to_f16_2(w0.y, a1[0], a1[2]); fp8_4_to_f16_2(w1.y, a1[1], a1[3]);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xa;
                if constexpr (X_IS_F16) xa = xm[mt] ? __ldg(xm[mt] + xoff + 0) : z4;
                else                    xa = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 0)) : z4;
                mma_f16_m16n8k16(d[mt], a0, xa.x, xa.y);
                mma_f16_m16n8k16(d[mt], a1, xa.z, xa.w);
            }
            fp8_4_to_f16_2(w0.z, a0[0], a0[2]); fp8_4_to_f16_2(w1.z, a0[1], a0[3]);
            fp8_4_to_f16_2(w0.w, a1[0], a1[2]); fp8_4_to_f16_2(w1.w, a1[1], a1[3]);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xb;
                if constexpr (X_IS_F16) xb = xm[mt] ? __ldg(xm[mt] + xoff + 1) : z4;
                else                    xb = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 1)) : z4;
                mma_f16_m16n8k16(d[mt], a0, xb.x, xb.y);
                mma_f16_m16n8k16(d[mt], a1, xb.z, xb.w);
            }
        }
    }

    const float sc0 = __ldg(row_scale + r0);
    const float sc1 = __ldg(row_scale + r1);
    const int m0 = tid * 2, m1 = m0 + 1;
    __shared__ float sm[4][32][M_TILES * 4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
        sm[s][lane][mt * 4 + 0] = (gm0 < M) ? bf16_to_f32(__ldg(xn + (size_t)gm0 * kHCDim + r0)) * sigmoid_f32(d[mt][0] * sc0) : 0.0f;
        sm[s][lane][mt * 4 + 1] = (gm1 < M) ? bf16_to_f32(__ldg(xn + (size_t)gm1 * kHCDim + r0)) * sigmoid_f32(d[mt][1] * sc0) : 0.0f;
        sm[s][lane][mt * 4 + 2] = (gm0 < M) ? bf16_to_f32(__ldg(xn + (size_t)gm0 * kHCDim + r1)) * sigmoid_f32(d[mt][2] * sc1) : 0.0f;
        sm[s][lane][mt * 4 + 3] = (gm1 < M) ? bf16_to_f32(__ldg(xn + (size_t)gm1 * kHCDim + r1)) * sigmoid_f32(d[mt][3] * sc1) : 0.0f;
    }
    __syncthreads();

    if (s == 0) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const float c0 = (sm[0][lane][mt * 4 + 0] + sm[1][lane][mt * 4 + 0] + sm[2][lane][mt * 4 + 0] + sm[3][lane][mt * 4 + 0]) * 0.25f;
            const float c1 = (sm[0][lane][mt * 4 + 1] + sm[1][lane][mt * 4 + 1] + sm[2][lane][mt * 4 + 1] + sm[3][lane][mt * 4 + 1]) * 0.25f;
            const float c2 = (sm[0][lane][mt * 4 + 2] + sm[1][lane][mt * 4 + 2] + sm[2][lane][mt * 4 + 2] + sm[3][lane][mt * 4 + 2]) * 0.25f;
            const float c3 = (sm[0][lane][mt * 4 + 3] + sm[1][lane][mt * 4 + 3] + sm[2][lane][mt * 4 + 3] + sm[3][lane][mt * 4 + 3]) * 0.25f;
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (gm0 < M) {
                mixed[(size_t)gm0 * kHidden + d0] = f32_to_bf16(c0);
                mixed[(size_t)gm0 * kHidden + d1] = f32_to_bf16(c2);
            }
            if (gm1 < M) {
                mixed[(size_t)gm1 * kHidden + d0] = f32_to_bf16(c1);
                mixed[(size_t)gm1 * kHidden + d1] = f32_to_bf16(c3);
            }
        }
    }
}

// ============================================================================
// Piggybacked HC4 Down [256, 8192] FP8 + SiLU(x/4) + Parallel next_W_inj [4, 8192] BF16!
// Appends 4 extra CTAs for the 4 streams of W_inj so W_inj runs 100% overlapped with hc.down
// at ZERO extra launch cost and ZERO serial wait!
// ============================================================================
__device__ __forceinline__ void hc4_fp8x4_to_f16x2_pair(uint32_t w, uint32_t& h0, uint32_t& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short)(w & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short)(w >> 16)));
#else
    __half2 p0 = __floats2half2_rn(fp8_e4m3_to_f32((uint8_t)(w & 0xFFu)), fp8_e4m3_to_f32((uint8_t)((w >> 8) & 0xFFu)));
    __half2 p1 = __floats2half2_rn(fp8_e4m3_to_f32((uint8_t)((w >> 16) & 0xFFu)), fp8_e4m3_to_f32((uint8_t)((w >> 24) & 0xFFu)));
    h0 = *reinterpret_cast<uint32_t*>(&p0); h1 = *reinterpret_cast<uint32_t*>(&p1);
#endif
}

// M == 1: Grid = 64 (+ 4 Wave-0 W_inj CTAs if W_inj != nullptr), Block = 256!
// 256-bit ld.global.nc.v8.u32 on W_down + native __hfma2 on xn_f16!
template <bool OUT_F16>
__global__ void k_hc4_down_silu_and_injw_m1(const uint8_t* __restrict__ W_down,     // [256, 8192]
                                            const float* __restrict__ row_scale,    // [256]
                                            const __nv_bfloat16* __restrict__ xn,   // [1, 8192]
                                            const __half* __restrict__ xn_f16,      // [1, 8192] or nullptr
                                            void* __restrict__ down_out_void,       // [1, 256] __half or BF16
                                            const __nv_bfloat16* __restrict__ W_inj,// [4, 8192] or nullptr
                                            float* __restrict__ inject_w_out) {     // [1, 4] or nullptr
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    if (W_inj && blockIdx.x < 4) {
        const int k = blockIdx.x; // 0..3 -> runs in Wave 0 (zero tail-wave stall!)
        const uint4* xv = reinterpret_cast<const uint4*>(xn);
        const uint4* wv = reinterpret_cast<const uint4*>(W_inj + (size_t)k * kHCDim);
        float acc = 0.0f;
#pragma unroll
        for (int i = tx; i < (kHCDim >> 3); i += 256) {
            uint4 xu = __ldg(xv + i);
            uint4 wu = __ldg(wv + i);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 wf = __bfloat1622float2(wp[j]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        }
        acc = warp_reduce_sum(acc);
        __shared__ float sm_i[8];
        if (lane == 0) sm_i[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm_i[lane] : 0.0f);
            if (lane == 0) inject_w_out[k] = 2.0f * sigmoid_f32(v * 0.25f);
        }
        return;
    }

    const int down_bid = blockIdx.x - (W_inj ? 4 : 0);
    const int r_loc = wid >> 1; // 0..3
    const int k_wid = wid & 1;  // 0..1
    const int row   = down_bid * 4 + r_loc;
    const uint8_t* w_row = W_down + (size_t)row * kHCDim;
    float acc = 0.0f;
    if (xn_f16) {
        auto dot8_f32 = [](uint32_t w0, uint32_t w1, const __half2* px) -> float {
            uint32_t h0, h1, h2, h3;
            hc4_fp8x4_to_f16x2_pair(w0, h0, h1);
            hc4_fp8x4_to_f16x2_pair(w1, h2, h3);
            const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            const float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            const float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
            const float2 xf0 = __half22float2(px[0]);
            const float2 xf1 = __half22float2(px[1]);
            const float2 xf2 = __half22float2(px[2]);
            const float2 xf3 = __half22float2(px[3]);
            return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                   fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
        };
        const uint4* x_vec = reinterpret_cast<const uint4*>(xn_f16);
        for (int kc = k_wid * 32 + lane; kc < (kHCDim >> 5); kc += 64) {
            uint32_t w[8];
            ld_v8_u32(w_row + (size_t)kc * 32, w);
            uint4 x0 = x_vec[kc * 4 + 0];
            uint4 x1 = x_vec[kc * 4 + 1];
            uint4 x2 = x_vec[kc * 4 + 2];
            uint4 x3 = x_vec[kc * 4 + 3];
            acc += (dot8_f32(w[0], w[1], reinterpret_cast<const __half2*>(&x0))
                  + dot8_f32(w[2], w[3], reinterpret_cast<const __half2*>(&x1)))
                 + (dot8_f32(w[4], w[5], reinterpret_cast<const __half2*>(&x2))
                  + dot8_f32(w[6], w[7], reinterpret_cast<const __half2*>(&x3)));
        }
    } else {
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        const uint4* x_vec = reinterpret_cast<const uint4*>(xn);
        for (int kc = k_wid * 32 + lane; kc < (kHCDim >> 4); kc += 64) {
            uint4 wv = __ldg(w_vec + kc);
            uint4 xa = __ldg(x_vec + kc * 2 + 0);
            uint4 xb = __ldg(x_vec + kc * 2 + 1);
            uint32_t h[8];
            hc4_fp8x4_to_f16x2_pair(wv.x, h[0], h[1]);
            hc4_fp8x4_to_f16x2_pair(wv.y, h[2], h[3]);
            hc4_fp8x4_to_f16x2_pair(wv.z, h[4], h[5]);
            hc4_fp8x4_to_f16x2_pair(wv.w, h[6], h[7]);
            const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&h[j]));
                float2 xf = __bfloat1622float2(pa[j]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&h[4 + j]));
                float2 xf = __bfloat1622float2(pb[j]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[4][2];
    if (lane == 0) sm[r_loc][k_wid] = acc;
    __syncthreads();
    if (k_wid == 0 && lane == 0) {
        float s = (sm[r_loc][0] + sm[r_loc][1]) * __ldg(row_scale + row);
        __nv_bfloat16 bf = f32_to_bf16(silu_f32(s * 0.25f));
        if constexpr (OUT_F16) {
            float v = bf16_to_f32(bf);
            static_cast<__half*>(down_out_void)[row] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
        } else {
            static_cast<__nv_bfloat16*>(down_out_void)[row] = bf;
        }
    }
}

// M == 1 V2: 128-thread (4-warp, 1 warp/row -> ZERO __syncthreads()!) + 256-bit ld_v8_u32 on BOTH W_down AND W_inj!
// All 68 CTAs fit in 1.0 SINGLE WAVE on Thor's 14 SMs (<= 40 regs -> 8 CTAs/SM = 112 CTAs/wave)!
template <bool OUT_F16>
__global__ void k_hc4_down_silu_and_injw_m1_v2(const uint8_t* __restrict__ W_down,     // [256, 8192]
                                               const float* __restrict__ row_scale,    // [256]
                                               const __nv_bfloat16* xn,                // [1, 8192]
                                               const __half* xn_f16,                   // [1, 8192]
                                               void* down_out_void,                    // [1, 256]
                                               const __nv_bfloat16* __restrict__ W_inj,// [4, 8192] or nullptr
                                               float* inject_w_out) {     // [1, 4] or nullptr
    const int tx   = threadIdx.x; // 0..127
    const int wid  = tx >> 5;     // 0..3
    const int lane = tx & 31;

    if (W_inj && blockIdx.x < 4) {
        const int k = blockIdx.x;
        const __nv_bfloat16* w_row = W_inj + (size_t)k * kHCDim;
        uint32_t wv[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ld_v8_u32(w_row + (size_t)(j * 128 + tx) * 16, wv[j]);
        }
        pdl_wait();

        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t xv[8];
            ld_v8_u32_coherent(xn + (size_t)(j * 128 + tx) * 16, xv);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv[j]);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                float2 xf = __bfloat1622float2(xp[u]);
                float2 wf = __bfloat1622float2(wp[u]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        }
        acc = warp_reduce_sum(acc);
        __shared__ float sm_i[4];
        if (lane == 0) sm_i[wid] = acc;
        __syncthreads();
        if (wid == 0 && lane < 4) {
            float v = sm_i[lane];
            v += __shfl_xor_sync(0xFu, v, 2);
            v += __shfl_xor_sync(0xFu, v, 1);
            if (lane == 0) inject_w_out[k] = 2.0f * sigmoid_f32(v * 0.25f);
        }
        return;
    }

    const int down_bid = blockIdx.x - (W_inj ? 4 : 0);
    const int row      = down_bid * 4 + wid;
    const uint8_t* w_row = W_down + (size_t)row * kHCDim;
    // PDL: prefetch first 2 KiB/row (= 512 KiB total) of read-only W_down while inj_norm_4x runs!
    if ((lane & 3) == 0) {
        pdl_prefetch_l2(w_row + (size_t)lane * 32);
        pdl_prefetch_l2(w_row + (size_t)(lane + 32) * 32);
    }
    pdl_wait();

    const uint4* x_vec = reinterpret_cast<const uint4*>(xn_f16 ? static_cast<const void*>(xn_f16) : static_cast<const void*>(xn));
    float acc = 0.0f;

    auto dot8_f32_f16 = [](uint32_t w0, uint32_t w1, const __half2* px) -> float {
        uint32_t h0, h1, h2, h3;
        hc4_fp8x4_to_f16x2_pair(w0, h0, h1);
        hc4_fp8x4_to_f16x2_pair(w1, h2, h3);
        const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        const float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        const float2 xf0 = __half22float2(px[0]);
        const float2 xf1 = __half22float2(px[1]);
        const float2 xf2 = __half22float2(px[2]);
        const float2 xf3 = __half22float2(px[3]);
        return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
               fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
    };
    auto dot8_f32_bf16 = [](uint32_t w0, uint32_t w1, const __nv_bfloat162* px) -> float {
        uint32_t h0, h1, h2, h3;
        hc4_fp8x4_to_f16x2_pair(w0, h0, h1);
        hc4_fp8x4_to_f16x2_pair(w1, h2, h3);
        const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        const float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        const float2 xf0 = __bfloat1622float2(px[0]);
        const float2 xf1 = __bfloat1622float2(px[1]);
        const float2 xf2 = __bfloat1622float2(px[2]);
        const float2 xf3 = __bfloat1622float2(px[3]);
        return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
               fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
    };

    if (xn_f16) {
#pragma unroll
        for (int kc = lane; kc < (kHCDim >> 5); kc += 32) {
            uint32_t w[8];
            ld_v8_u32(w_row + (size_t)kc * 32, w);
            uint4 x0 = x_vec[kc * 4 + 0];
            uint4 x1 = x_vec[kc * 4 + 1];
            uint4 x2 = x_vec[kc * 4 + 2];
            uint4 x3 = x_vec[kc * 4 + 3];
            acc += (dot8_f32_f16(w[0], w[1], reinterpret_cast<const __half2*>(&x0))
                  + dot8_f32_f16(w[2], w[3], reinterpret_cast<const __half2*>(&x1)))
                 + (dot8_f32_f16(w[4], w[5], reinterpret_cast<const __half2*>(&x2))
                  + dot8_f32_f16(w[6], w[7], reinterpret_cast<const __half2*>(&x3)));
        }
    } else {
#pragma unroll
        for (int kc = lane; kc < (kHCDim >> 5); kc += 32) {
            uint32_t w[8];
            ld_v8_u32(w_row + (size_t)kc * 32, w);
            uint4 x0 = x_vec[kc * 4 + 0];
            uint4 x1 = x_vec[kc * 4 + 1];
            uint4 x2 = x_vec[kc * 4 + 2];
            uint4 x3 = x_vec[kc * 4 + 3];
            acc += (dot8_f32_bf16(w[0], w[1], reinterpret_cast<const __nv_bfloat162*>(&x0))
                  + dot8_f32_bf16(w[2], w[3], reinterpret_cast<const __nv_bfloat162*>(&x1)))
                 + (dot8_f32_bf16(w[4], w[5], reinterpret_cast<const __nv_bfloat162*>(&x2))
                  + dot8_f32_bf16(w[6], w[7], reinterpret_cast<const __nv_bfloat162*>(&x3)));
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float s = acc * __ldg(row_scale + row);
        __nv_bfloat16 bf = f32_to_bf16(silu_f32(s * 0.25f));
        if constexpr (OUT_F16) {
            float v = bf16_to_f32(bf);
            static_cast<__half*>(down_out_void)[row] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
        } else {
            static_cast<__nv_bfloat16*>(down_out_void)[row] = bf;
        }
    }
}

// Exact 2.0-GPU-wave (16*6 = 96 down + 16 parallel W_inj = 112 CTAs!) HC4 Down + W_inj for T = 2..32!
// Eliminates the separate k_hc4_down_reduce_and_injw launch (-80 launches/step) AND kills the serial W_inj loop!
template <int K_SPLITS, int M_TILES, int INJ_CTAS = 16>
__global__ void k_hc4_down_f16_splits_injw(const uint8_t* __restrict__ W_down,     // [256, 8192]
                                           const __half* xn_f16,                   // [M, 8192]
                                           float* part,                            // [K_SPLITS, M, 256]
                                           const __nv_bfloat16* xn,                // [M, 8192]
                                           const __nv_bfloat16* __restrict__ W_inj,// [4, 8192] or nullptr
                                           float* inject_w_out,                    // [M, 4] or nullptr
                                           int M) {
    const int tx   = threadIdx.x; // 0..127
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    if (W_inj && blockIdx.x < INJ_CTAS) {
        const int k  = blockIdx.x & 3;  // 0..3
        const int tg = blockIdx.x >> 2; // 0..(INJ_CTAS/4 - 1)
        if (tg >= M) { pdl_wait(); return; }
        const __nv_bfloat16* w_row = W_inj + (size_t)k * kHCDim;
        if ((tx & 3) == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) pdl_prefetch_l2(w_row + (size_t)(j * 128 + tx) * 16);
        }
        pdl_wait();

        __shared__ float sm_i[4];
        constexpr int TG_STRIDE = INJ_CTAS >> 2;
        for (int t = tg; t < M; t += TG_STRIDE) {
            const __nv_bfloat16* x_row = xn + (size_t)t * kHCDim;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t wv[8], xv[8];
                ld_v8_u32(w_row + (size_t)(j * 128 + tx) * 16, wv);
                ld_v8_u32_coherent(x_row + (size_t)(j * 128 + tx) * 16, xv);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(xv);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    float2 xf = __bfloat1622float2(xp[u]);
                    float2 wf = __bfloat1622float2(wp[u]);
                    acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
                }
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) sm_i[wid] = acc;
            __syncthreads();
            if (wid == 0 && lane < 4) {
                float v = sm_i[lane];
                v += __shfl_xor_sync(0xFu, v, 2);
                v += __shfl_xor_sync(0xFu, v, 1);
                if (lane == 0) inject_w_out[(size_t)t * kHC + k] = 2.0f * sigmoid_f32(v * 0.25f);
            }
            __syncthreads();
        }
        return;
    }

    const int bid = blockIdx.x - (W_inj ? INJ_CTAS : 0);
    const int rb  = bid & 15; // 0..15
    const int ks  = bid >> 4; // 0..K_SPLITS-1
    const int gid = lane >> 2;
    const int tid = lane & 3;

    constexpr int n_k128_tot = kHCDim >> 7; // 64
    const int k128_beg = (ks * n_k128_tot) / K_SPLITS;
    const int k128_end = ((ks + 1) * n_k128_tot) / K_SPLITS;

    const int r0 = rb * 16 + gid;
    const int r1 = r0 + 8;
    const uint8_t* W0 = W_down + (size_t)r0 * kHCDim;
    const uint8_t* W1 = W_down + (size_t)r1 * kHCDim;
    // PDL: prefetch first ~1 MiB of read-only W_down into L2 while inj_norm_4x executes!
    if (tid == 0) {
        const int k128_p0 = k128_beg + wid;
        if (k128_p0 < k128_end) {
            pdl_prefetch_l2(W0 + (size_t)k128_p0 * 128);
            pdl_prefetch_l2(W1 + (size_t)k128_p0 * 128);
        }
        const int k128_p1 = k128_p0 + 4;
        if (k128_p1 < k128_end) {
            pdl_prefetch_l2(W0 + (size_t)k128_p1 * 128);
            pdl_prefetch_l2(W1 + (size_t)k128_p1 * 128);
        }
    }
    pdl_wait();

    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(xn_f16 + (size_t)mr * kHCDim) : nullptr;
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    for (int k128 = k128_beg + wid; k128 < k128_end; k128 += 4) {
        const int kv   = k128 * 4 + tid;
        const int xoff = kv * 4;
        uint32_t w0[8], w1[8];
        ld_v8_u32(W0 + (size_t)kv * 32, w0);
        ld_v8_u32(W1 + (size_t)kv * 32, w1);
        if constexpr (M_TILES == 1) {
            uint32_t a[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 xv = xm[0] ? xm[0][xoff + sub] : z4;
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xv.x, xv.y);
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xv.z, xv.w);
            }
        } else {
            uint32_t a0[4], a1[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a0[0], a0[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a0[1], a0[3]);
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a1[0], a1[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a1[1], a1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xv = xm[mt] ? xm[mt][xoff + sub] : z4;
                    mma_f16_m16n8k16(d[mt], a0, xv.x, xv.y);
                    mma_f16_m16n8k16(d[mt], a1, xv.z, xv.w);
                }
            }
        }
    }

    __shared__ float sm[4][32][M_TILES * 4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) sm[wid][lane][mt * 4 + j] = d[mt][j];
    }
    __syncthreads();
    if (wid == 0) {
        const int m0 = tid * 2, m1 = m0 + 1;
        float* dst = part + (size_t)ks * (M * kHCRank);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int j = 0; j < 4; ++j) s[j] += sm[w][lane][mt * 4 + j];
            }
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (gm0 < M) { dst[(size_t)gm0 * kHCRank + r0] = s[0]; dst[(size_t)gm0 * kHCRank + r1] = s[2]; }
            if (gm1 < M) { dst[(size_t)gm1 * kHCRank + r0] = s[1]; dst[(size_t)gm1 * kHCRank + r1] = s[3]; }
        }
    }
}

// Fused HC4 [Ablate] + Inject-Add + RMSNorm + Down (4-stream split) + W_inj (M <= 4: B=1 & B=4!)
// Eliminates 80 k_hc4_inject_add_norm_4x launches + 100% eliminates next_xn_f16 global write/read!
// Grid = 64 + (W_inj ? 4 : 0) = 68 CTAs (1.0 wave on 14 SMs!), Block = 128 (4 warps)!
// 100% race-free: writes hyper_new -> hyper_tmp (scratch_up), copied to hyper in k_hc4_up_mix!
__global__ void k_hc4_inj_norm_down_4s(const __nv_bfloat16* hyper,             // [M, 4, 2048]
                                       const __nv_bfloat16* block_out,         // [M, 2048]
                                       const float* inject_w_in,               // [M, 4]
                                       const __nv_bfloat16* __restrict__ next_norm, // [4, 2048]
                                       const uint8_t* __restrict__ W_down,     // [256, 8192]
                                       const __nv_bfloat16* __restrict__ W_inj,// [4, 8192] or nullptr
                                       const float* __restrict__ abl_u0,       // [2048] or nullptr
                                       const float* __restrict__ abl_u1,       // [2048] or nullptr
                                       float abl_a0, float abl_a1,
                                       __nv_bfloat16* hyper_tmp,               // [M, 4, 2048] (scratch_up)
                                       __nv_bfloat16* next_xn,                 // [M, 4, 2048] (scratch_xn)
                                       float* part,                            // [4, M, 256] + [4, M, 4] part_inj
                                       int M) {
    const int tx   = threadIdx.x; // 0..127
    const int wid  = tx >> 5;     // 0..3
    const int lane = tx & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const bool is_injw = (blockIdx.x >= 64);
    const int s  = is_injw ? (blockIdx.x - 64) : (blockIdx.x >> 4); // 0..3
    const int rb = is_injw ? -1 : (int)(blockIdx.x & 15u);          // 0..15

    // 1) Preload read-only next_norm[s], 1st k128 tile of W_down directly into registers
    //    (guaranteed in-flight, never dropped by MSHR!) + L2 prefetch next 2 tiles BEFORE pdl_wait()!
    const uint4* wnp = reinterpret_cast<const uint4*>(next_norm + (size_t)s * kHidden);
    const uint4 wn0 = __ldg(wnp + tx * 2 + 0);
    const uint4 wn1 = __ldg(wnp + tx * 2 + 1);
    const int r0 = rb * 16 + gid;
    const int r1 = r0 + 8;
    const uint8_t* W0 = is_injw ? nullptr : (W_down + (size_t)r0 * kHCDim + (size_t)s * kHidden);
    const uint8_t* W1 = is_injw ? nullptr : (W_down + (size_t)r1 * kHCDim + (size_t)s * kHidden);
    uint32_t w0_pre[8], w1_pre[8];
    if (!is_injw) {
        const int kv0 = wid * 4 + tid;
        ld_v8_u32(W0 + (size_t)kv0 * 32, w0_pre);
        ld_v8_u32(W1 + (size_t)kv0 * 32, w1_pre);
        if (tid == 0) {
            pdl_prefetch_l2(W0 + (size_t)(wid + 4) * 128);
            pdl_prefetch_l2(W1 + (size_t)(wid + 4) * 128);
            pdl_prefetch_l2(W0 + (size_t)(wid + 8) * 128);
            pdl_prefetch_l2(W1 + (size_t)(wid + 8) * 128);
        }
    } else if (W_inj) {
#pragma unroll
        for (int k = 0; k < kHC; ++k) {
            if ((tx & 3) == 0) pdl_prefetch_l2(W_inj + (size_t)k * kHCDim + (size_t)s * kHidden + (size_t)tx * 16);
        }
    }
    pdl_wait();

    __shared__ __half sm_xn[4][kHidden]; // 16 KiB (M <= 4 exact!)
    __shared__ float  sm_red[2][4];

    const __nv_bfloat162* wn0p = reinterpret_cast<const __nv_bfloat162*>(&wn0);
    const __nv_bfloat162* wn1p = reinterpret_cast<const __nv_bfloat162*>(&wn1);

    // 2) Inline exact [ablate] + inject_add + RMSNorm for stream s across M <= 4 tokens!
    for (int t = 0; t < M; ++t) {
        const float ws = inject_w_in[t * kHC + s];
        const uint4* bp = reinterpret_cast<const uint4*>(block_out + (size_t)t * kHidden);
        uint4 bv0 = bp[tx * 2 + 0];
        uint4 bv1 = bp[tx * 2 + 1];

        if (abl_u0 && abl_u1) {
            const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 4;
            const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 4;
            float4 a[4] = {__ldg(u0p+0), __ldg(u0p+1), __ldg(u0p+2), __ldg(u0p+3)};
            float4 g[4] = {__ldg(u1p+0), __ldg(u1p+1), __ldg(u1p+2), __ldg(u1p+3)};
            const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&bv0);
            const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&bv1);
            float2 b[8] = {
                __bfloat1622float2(bp0[0]), __bfloat1622float2(bp0[1]), __bfloat1622float2(bp0[2]), __bfloat1622float2(bp0[3]),
                __bfloat1622float2(bp1[0]), __bfloat1622float2(bp1[1]), __bfloat1622float2(bp1[2]), __bfloat1622float2(bp1[3])
            };
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                d0 = fmaf(b[q*2].x, a[q].x, fmaf(b[q*2].y, a[q].y, fmaf(b[q*2+1].x, a[q].z, fmaf(b[q*2+1].y, a[q].w, d0))));
                d1 = fmaf(b[q*2].x, g[q].x, fmaf(b[q*2].y, g[q].y, fmaf(b[q*2+1].x, g[q].z, fmaf(b[q*2+1].y, g[q].w, d1))));
            }
            d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1);
            if (lane == 0) { sm_red[0][wid] = d0; sm_red[1][wid] = d1; }
            __syncthreads();
            if (wid == 0) {
                float v0 = warp_reduce_sum((lane < 4) ? sm_red[0][lane] : 0.0f);
                float v1 = warp_reduce_sum((lane < 4) ? sm_red[1][lane] : 0.0f);
                if (lane == 0) { sm_red[0][0] = -abl_a0 * v0; sm_red[1][0] = -abl_a1 * v1; }
            }
            __syncthreads();
            const float c0 = sm_red[0][0], c1 = sm_red[1][0];
            __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&bv0);
            __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&bv1);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                o0[q*2+0] = __floats2bfloat162_rn(fmaf(c1, g[q].x, fmaf(c0, a[q].x, b[q*2].x)), fmaf(c1, g[q].y, fmaf(c0, a[q].y, b[q*2].y)));
                o0[q*2+1] = __floats2bfloat162_rn(fmaf(c1, g[q].z, fmaf(c0, a[q].z, b[q*2+1].x)), fmaf(c1, g[q].w, fmaf(c0, a[q].w, b[q*2+1].y)));
                o1[q*2+0] = __floats2bfloat162_rn(fmaf(c1, g[q+2].x, fmaf(c0, a[q+2].x, b[(q+2)*2].x)), fmaf(c1, g[q+2].y, fmaf(c0, a[q+2].y, b[(q+2)*2].y)));
                o1[q*2+1] = __floats2bfloat162_rn(fmaf(c1, g[q+2].z, fmaf(c0, a[q+2].z, b[(q+2)*2+1].x)), fmaf(c1, g[q+2].w, fmaf(c0, a[q+2].w, b[(q+2)*2+1].y)));
            }
        }

        const size_t row_off = ((size_t)t * kHC + s) * kHidden;
        const uint4* hp = reinterpret_cast<const uint4*>(hyper + row_off);
        const uint4 hv0 = hp[tx * 2 + 0];
        const uint4 hv1 = hp[tx * 2 + 1];
        const __nv_bfloat162* hp0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
        const __nv_bfloat162* hp1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
        const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&bv0);
        const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&bv1);

        float2 h[8];
        uint4 hout0, hout1;
        __nv_bfloat162* ho0 = reinterpret_cast<__nv_bfloat162*>(&hout0);
        __nv_bfloat162* ho1 = reinterpret_cast<__nv_bfloat162*>(&hout1);
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 hf0 = __bfloat1622float2(hp0[q]), bf0 = __bfloat1622float2(bp0[q]);
            ho0[q] = __floats2bfloat162_rn(fmaf(ws, bf0.x, hf0.x), fmaf(ws, bf0.y, hf0.y));
            h[q]   = __bfloat1622float2(ho0[q]);
            ss     = fmaf(h[q].x, h[q].x, fmaf(h[q].y, h[q].y, ss));

            float2 hf1 = __bfloat1622float2(hp1[q]), bf1 = __bfloat1622float2(bp1[q]);
            ho1[q] = __floats2bfloat162_rn(fmaf(ws, bf1.x, hf1.x), fmaf(ws, bf1.y, hf1.y));
            h[q+4] = __bfloat1622float2(ho1[q]);
            ss     = fmaf(h[q+4].x, h[q+4].x, fmaf(h[q+4].y, h[q+4].y, ss));
        }
        if (rb == 0) {
            uint4* hdst = reinterpret_cast<uint4*>(hyper_tmp + row_off);
            hdst[tx * 2 + 0] = hout0;
            hdst[tx * 2 + 1] = hout1;
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm_red[0][wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = warp_reduce_sum((lane < 4) ? sm_red[0][lane] : 0.0f);
            if (lane == 0) sm_red[0][0] = rsqrtf(tot / (float)kHidden + kRmsEps);
        }
        __syncthreads();
        const float inv = sm_red[0][0];

        uint4 xout0, xout1, xf0, xf1;
        __nv_bfloat162* xo0 = reinterpret_cast<__nv_bfloat162*>(&xout0);
        __nv_bfloat162* xo1 = reinterpret_cast<__nv_bfloat162*>(&xout1);
        __half2* xh0 = reinterpret_cast<__half2*>(&xf0);
        __half2* xh1 = reinterpret_cast<__half2*>(&xf1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 w0 = __bfloat1622float2(wn0p[q]);
            float v0x = h[q].x * inv * (1.0f + w0.x), v0y = h[q].y * inv * (1.0f + w0.y);
            xo0[q] = __floats2bfloat162_rn(v0x, v0y);
            float2 c0 = __bfloat1622float2(xo0[q]);
            xh0[q] = __floats2half2_rn(fminf(fmaxf(c0.x, -65000.0f), 65000.0f), fminf(fmaxf(c0.y, -65000.0f), 65000.0f));

            float2 w1 = __bfloat1622float2(wn1p[q]);
            float v1x = h[q+4].x * inv * (1.0f + w1.x), v1y = h[q+4].y * inv * (1.0f + w1.y);
            xo1[q] = __floats2bfloat162_rn(v1x, v1y);
            float2 c1 = __bfloat1622float2(xo1[q]);
            xh1[q] = __floats2half2_rn(fminf(fmaxf(c1.x, -65000.0f), 65000.0f), fminf(fmaxf(c1.y, -65000.0f), 65000.0f));
        }
        if (rb == 0) {
            uint4* xdst = reinterpret_cast<uint4*>(next_xn + row_off);
            xdst[tx * 2 + 0] = xout0;
            xdst[tx * 2 + 1] = xout1;
        }
        if (is_injw) {
            // Directly dot-product BF16 xout0/xout1 with W_inj[0..3, s, :] into part_inj!
            float* part_inj = part + (size_t)4 * M * kHCRank;
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xout0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xout1);
#pragma unroll
            for (int k = 0; k < kHC; ++k) {
                uint32_t wv[8];
                ld_v8_u32(W_inj + (size_t)k * kHCDim + (size_t)s * kHidden + (size_t)tx * 16, wv);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv);
                float acc = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 xf = __bfloat1622float2(xp0[u]), wf = __bfloat1622float2(wp[u]);
                    acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 xf = __bfloat1622float2(xp1[u]), wf = __bfloat1622float2(wp[u + 4]);
                    acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
                }
                acc = warp_reduce_sum(acc);
                if (lane == 0) sm_red[0][wid] = acc;
                __syncthreads();
                if (wid == 0 && lane < 4) {
                    float v = sm_red[0][lane];
                    v += __shfl_xor_sync(0xFu, v, 2);
                    v += __shfl_xor_sync(0xFu, v, 1);
                    if (lane == 0) part_inj[((size_t)s * M + t) * kHC + k] = v;
                }
                __syncthreads();
            }
        } else {
            uint4* sm_dst = reinterpret_cast<uint4*>(sm_xn[t]);
            sm_dst[tx * 2 + 0] = xf0;
            sm_dst[tx * 2 + 1] = xf1;
        }
    }
    if (is_injw) return;
    __syncthreads(); // sm_xn[0..M-1][0..2047] ready in 1-cycle SMEM!

    // 3) Exact FP32-accumulated Tensor Core MMA W_down[:, s*2048..(s+1)*2048] x sm_xn!
    const uint4* xm = (gid < M) ? reinterpret_cast<const uint4*>(sm_xn[gid]) : nullptr;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    auto mma_k128 = [&](int k128, const uint32_t (&w0)[8], const uint32_t (&w1)[8]) {
        const int xoff = (k128 * 4 + tid) * 4;
        uint32_t a[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint4 xv = xm ? xm[xoff + sub] : z4;
            hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a[1], a[3]);
            mma_f16_m16n8k16(d, a, xv.x, xv.y);
            hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a[1], a[3]);
            mma_f16_m16n8k16(d, a, xv.z, xv.w);
        }
    };
    mma_k128(wid, w0_pre, w1_pre);
#pragma unroll
    for (int k128 = wid + 4; k128 < 16; k128 += 4) {
        const int kv = k128 * 4 + tid;
        uint32_t w0[8], w1[8];
        ld_v8_u32(W0 + (size_t)kv * 32, w0);
        ld_v8_u32(W1 + (size_t)kv * 32, w1);
        mma_k128(k128, w0, w1);
    }
    __syncthreads();
    float* sm_f = reinterpret_cast<float*>(sm_xn); // reuse SMEM for 4-warp reduction (2 KiB)
#pragma unroll
    for (int j = 0; j < 4; ++j) sm_f[(wid * 32 + lane) * 4 + j] = d[j];
    __syncthreads();
    if (wid == 0) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += sm_f[(w * 32 + lane) * 4 + j];
        }
        const int m0 = tid * 2, m1 = m0 + 1;
        float* dst = part + (size_t)s * (M * kHCRank);
        if (m0 < M) { dst[(size_t)m0 * kHCRank + r0] = acc[0]; dst[(size_t)m0 * kHCRank + r1] = acc[2]; }
        if (m1 < M) { dst[(size_t)m1 * kHCRank + r0] = acc[1]; dst[(size_t)m1 * kHCRank + r1] = acc[3]; }
    }
}

// Ultra-lean T == 1 Fused [Ablate] + Inject-Add + RMSNorm + 4-Stream Split Down + W_inj!
// 4 KiB SMEM, <= 64 regs (0 spills, 8 CTAs/SM = 112 slots/wave -> ALL 68 CTAs in 1.0 SINGLE WAVE!).
// Kills ALL 80 k_hc4_inject_add_norm_4x launches + 100% of xn_f16 global writes/reads!
template <bool HAS_ABLATE>
__global__ __launch_bounds__(128, 8)
void k_hc4_inj_norm_down_m1(const __nv_bfloat16* hyper,                   // [1, 4, 2048]
                            const __nv_bfloat16* block_out,               // [1, 2048]
                            const float* inject_w_in,                     // [1, 4]
                            const __nv_bfloat16* __restrict__ next_norm,  // [4, 2048]
                            const uint8_t* __restrict__ W_down,           // [256, 8192]
                            const __nv_bfloat16* __restrict__ W_inj,      // [4, 8192] or nullptr
                            const float* __restrict__ abl_u0,             // [2048] or nullptr
                            const float* __restrict__ abl_u1,             // [2048] or nullptr
                            float abl_a0, float abl_a1,
                            __nv_bfloat16* hyper_tmp,                     // [1, 4, 2048] (scratch_up)
                            __nv_bfloat16* next_xn,                       // [1, 4, 2048] (scratch_xn)
                            float* part) {                                // [4, 1, 256] + [4, 1, 4] part_inj
    const int tx   = threadIdx.x; // 0..127
    const int wid  = tx >> 5;     // 0..3
    const int lane = tx & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const bool is_injw = (blockIdx.x >= 64);
    const int s  = is_injw ? (blockIdx.x - 64) : (blockIdx.x >> 4); // 0..3
    const int rb = is_injw ? -1 : (int)(blockIdx.x & 15u);          // 0..15
    const int r0 = rb * 16 + gid;
    const int r1 = r0 + 8;
    const uint8_t* W0 = is_injw ? nullptr : (W_down + (size_t)r0 * kHCDim + (size_t)s * kHidden);
    const uint8_t* W1 = is_injw ? nullptr : (W_down + (size_t)r1 * kHCDim + (size_t)s * kHidden);

    if (!is_injw) {
        if (tid == 0) {
            pdl_prefetch_l2(W0 + (size_t)wid * 128);
            pdl_prefetch_l2(W1 + (size_t)wid * 128);
            pdl_prefetch_l2(W0 + (size_t)(wid + 4) * 128);
            pdl_prefetch_l2(W1 + (size_t)(wid + 4) * 128);
        }
    } else if (W_inj) {
#pragma unroll
        for (int k = 0; k < kHC; ++k) {
            if ((tx & 3) == 0) pdl_prefetch_l2(W_inj + (size_t)k * kHCDim + (size_t)s * kHidden + (size_t)tx * 16);
        }
    }
    pdl_wait();

    __shared__ __half sm_xn[kHidden]; // ONLY 4 KiB!
    __shared__ float  sm_red[2][4];

    const uint4* bp = reinterpret_cast<const uint4*>(block_out);
    uint4 bv0 = bp[tx * 2 + 0];
    uint4 bv1 = bp[tx * 2 + 1];

    if constexpr (HAS_ABLATE) {
        const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 4;
        const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 4;
        const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&bv0);
        const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&bv1);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            float4 a = __ldg(u0p + q), g = __ldg(u1p + q);
            float2 f0 = __bfloat1622float2(bp0[q * 2 + 0]), f1 = __bfloat1622float2(bp0[q * 2 + 1]);
            d0 = fmaf(f0.x, a.x, fmaf(f0.y, a.y, fmaf(f1.x, a.z, fmaf(f1.y, a.w, d0))));
            d1 = fmaf(f0.x, g.x, fmaf(f0.y, g.y, fmaf(f1.x, g.z, fmaf(f1.y, g.w, d1))));
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            float4 a = __ldg(u0p + 2 + q), g = __ldg(u1p + 2 + q);
            float2 f0 = __bfloat1622float2(bp1[q * 2 + 0]), f1 = __bfloat1622float2(bp1[q * 2 + 1]);
            d0 = fmaf(f0.x, a.x, fmaf(f0.y, a.y, fmaf(f1.x, a.z, fmaf(f1.y, a.w, d0))));
            d1 = fmaf(f0.x, g.x, fmaf(f0.y, g.y, fmaf(f1.x, g.z, fmaf(f1.y, g.w, d1))));
        }
        d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1);
        if (lane == 0) { sm_red[0][wid] = d0; sm_red[1][wid] = d1; }
        __syncthreads();
        if (wid == 0) {
            float v0 = warp_reduce_sum((lane < 4) ? sm_red[0][lane] : 0.0f);
            float v1 = warp_reduce_sum((lane < 4) ? sm_red[1][lane] : 0.0f);
            if (lane == 0) { sm_red[0][0] = -abl_a0 * v0; sm_red[1][0] = -abl_a1 * v1; }
        }
        __syncthreads();
        const float c0 = sm_red[0][0], c1 = sm_red[1][0];
        __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&bv0);
        __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&bv1);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            float4 a = __ldg(u0p + q), g = __ldg(u1p + q);
            float2 f0 = __bfloat1622float2(o0[q * 2 + 0]), f1 = __bfloat1622float2(o0[q * 2 + 1]);
            o0[q * 2 + 0] = __floats2bfloat162_rn(fmaf(c1, g.x, fmaf(c0, a.x, f0.x)), fmaf(c1, g.y, fmaf(c0, a.y, f0.y)));
            o0[q * 2 + 1] = __floats2bfloat162_rn(fmaf(c1, g.z, fmaf(c0, a.z, f1.x)), fmaf(c1, g.w, fmaf(c0, a.w, f1.y)));
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            float4 a = __ldg(u0p + 2 + q), g = __ldg(u1p + 2 + q);
            float2 f0 = __bfloat1622float2(o1[q * 2 + 0]), f1 = __bfloat1622float2(o1[q * 2 + 1]);
            o1[q * 2 + 0] = __floats2bfloat162_rn(fmaf(c1, g.x, fmaf(c0, a.x, f0.x)), fmaf(c1, g.y, fmaf(c0, a.y, f0.y)));
            o1[q * 2 + 1] = __floats2bfloat162_rn(fmaf(c1, g.z, fmaf(c0, a.z, f1.x)), fmaf(c1, g.w, fmaf(c0, a.w, f1.y)));
        }
    }

    const float ws = inject_w_in[s];
    const size_t row_off = (size_t)s * kHidden;
    const uint4* hp = reinterpret_cast<const uint4*>(hyper + row_off);
    const uint4 hv0 = hp[tx * 2 + 0];
    const uint4 hv1 = hp[tx * 2 + 1];
    const __nv_bfloat162* hp0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
    const __nv_bfloat162* hp1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
    const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&bv0);
    const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&bv1);

    uint4 hout0, hout1;
    __nv_bfloat162* ho0 = reinterpret_cast<__nv_bfloat162*>(&hout0);
    __nv_bfloat162* ho1 = reinterpret_cast<__nv_bfloat162*>(&hout1);
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float2 hf0 = __bfloat1622float2(hp0[q]), bf0 = __bfloat1622float2(bp0[q]);
        ho0[q] = __floats2bfloat162_rn(fmaf(ws, bf0.x, hf0.x), fmaf(ws, bf0.y, hf0.y));
        float2 r0f = __bfloat1622float2(ho0[q]);
        ss = fmaf(r0f.x, r0f.x, fmaf(r0f.y, r0f.y, ss));

        float2 hf1 = __bfloat1622float2(hp1[q]), bf1 = __bfloat1622float2(bp1[q]);
        ho1[q] = __floats2bfloat162_rn(fmaf(ws, bf1.x, hf1.x), fmaf(ws, bf1.y, hf1.y));
        float2 r1f = __bfloat1622float2(ho1[q]);
        ss = fmaf(r1f.x, r1f.x, fmaf(r1f.y, r1f.y, ss));
    }
    if (rb == 0) {
        uint4* hdst = reinterpret_cast<uint4*>(hyper_tmp + row_off);
        hdst[tx * 2 + 0] = hout0;
        hdst[tx * 2 + 1] = hout1;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) sm_red[0][wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = warp_reduce_sum((lane < 4) ? sm_red[0][lane] : 0.0f);
        if (lane == 0) sm_red[0][0] = rsqrtf(tot / (float)kHidden + kRmsEps);
    }
    __syncthreads();
    const float inv = sm_red[0][0];

    const uint4* wnp = reinterpret_cast<const uint4*>(next_norm + row_off);
    const uint4 wn0 = __ldg(wnp + tx * 2 + 0);
    const uint4 wn1 = __ldg(wnp + tx * 2 + 1);
    const __nv_bfloat162* wn0p = reinterpret_cast<const __nv_bfloat162*>(&wn0);
    const __nv_bfloat162* wn1p = reinterpret_cast<const __nv_bfloat162*>(&wn1);

    uint4 xout0, xout1, xf0, xf1;
    __nv_bfloat162* xo0 = reinterpret_cast<__nv_bfloat162*>(&xout0);
    __nv_bfloat162* xo1 = reinterpret_cast<__nv_bfloat162*>(&xout1);
    __half2* xh0 = reinterpret_cast<__half2*>(&xf0);
    __half2* xh1 = reinterpret_cast<__half2*>(&xf1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float2 h0 = __bfloat1622float2(ho0[q]), w0 = __bfloat1622float2(wn0p[q]);
        xo0[q] = __floats2bfloat162_rn(h0.x * inv * (1.0f + w0.x), h0.y * inv * (1.0f + w0.y));
        float2 c0 = __bfloat1622float2(xo0[q]);
        xh0[q] = __floats2half2_rn(fminf(fmaxf(c0.x, -65000.0f), 65000.0f), fminf(fmaxf(c0.y, -65000.0f), 65000.0f));

        float2 h1 = __bfloat1622float2(ho1[q]), w1 = __bfloat1622float2(wn1p[q]);
        xo1[q] = __floats2bfloat162_rn(h1.x * inv * (1.0f + w1.x), h1.y * inv * (1.0f + w1.y));
        float2 c1 = __bfloat1622float2(xo1[q]);
        xh1[q] = __floats2half2_rn(fminf(fmaxf(c1.x, -65000.0f), 65000.0f), fminf(fmaxf(c1.y, -65000.0f), 65000.0f));
    }
    if (rb == 0) {
        uint4* xdst = reinterpret_cast<uint4*>(next_xn + row_off);
        xdst[tx * 2 + 0] = xout0;
        xdst[tx * 2 + 1] = xout1;
    }
    if (is_injw) {
        float* part_inj = part + (size_t)4 * kHCRank;
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xout0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xout1);
#pragma unroll
        for (int k = 0; k < kHC; ++k) {
            uint32_t wv[8];
            ld_v8_u32(W_inj + (size_t)k * kHCDim + row_off + (size_t)tx * 16, wv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv);
            float acc = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 xf = __bfloat1622float2(xp0[u]), wf = __bfloat1622float2(wp[u]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 xf = __bfloat1622float2(xp1[u]), wf = __bfloat1622float2(wp[u + 4]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) sm_red[0][wid] = acc;
            __syncthreads();
            if (wid == 0 && lane < 4) {
                float v = sm_red[0][lane];
                v += __shfl_xor_sync(0xFu, v, 2);
                v += __shfl_xor_sync(0xFu, v, 1);
                if (lane == 0) part_inj[(size_t)s * kHC + k] = v;
            }
            __syncthreads();
        }
        return;
    }
    uint4* sm_dst = reinterpret_cast<uint4*>(sm_xn);
    sm_dst[tx * 2 + 0] = xf0;
    sm_dst[tx * 2 + 1] = xf1;
    __syncthreads();

    const uint4* xm = (gid == 0) ? reinterpret_cast<const uint4*>(sm_xn) : nullptr;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int k128 = wid; k128 < 16; k128 += 4) {
        const int kv = k128 * 4 + tid;
        uint32_t w0[8], w1[8];
        ld_v8_u32(W0 + (size_t)kv * 32, w0);
        ld_v8_u32(W1 + (size_t)kv * 32, w1);
        const int xoff = kv * 4;
        uint32_t a[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint4 xv = xm ? xm[xoff + sub] : z4;
            hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a[1], a[3]);
            mma_f16_m16n8k16(d, a, xv.x, xv.y);
            hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a[1], a[3]);
            mma_f16_m16n8k16(d, a, xv.z, xv.w);
        }
    }
    __shared__ float sm_out[4][8][2]; // 256 bytes!
    if (tid == 0) {
        sm_out[wid][gid][0] = d[0];
        sm_out[wid][gid][1] = d[2];
    }
    __syncthreads();
    if (wid == 0 && tid == 0) {
        float* dst = part + (size_t)s * kHCRank;
        dst[r0] = (sm_out[0][gid][0] + sm_out[1][gid][0]) + (sm_out[2][gid][0] + sm_out[3][gid][0]);
        dst[r1] = (sm_out[0][gid][1] + sm_out[1][gid][1]) + (sm_out[2][gid][1] + sm_out[3][gid][1]);
    }
}

// Fused L2-hot down_reduce+SiLU -> SMEM + 256-bit ld_v8_u32 W_up + Sigmoid Mix Reduce (T = 2..32)!
// Grid = 64 CTAs (32 cols/CTA, 256 threads = 2 stream-groups of 4 warps -> 2x less part L2 traffic + 256-bit v8 BW!).
template <int K_SPLITS, int M_TILES>
__global__ __launch_bounds__(256, M_TILES == 1 ? 5 : (M_TILES <= 4 ? 4 : 2))
void k_hc4_up_mix_fp8_mma_v8_fused(const float* part,                         // [K_SPLITS, M, 256]
                                              const float* __restrict__ down_row_scale,  // [256]
                                              const uint8_t* __restrict__ W_fp8,         // [8192, 256]
                                              const float* __restrict__ up_row_scale,    // [8192]
                                              const __nv_bfloat16* xn,                   // [M, 8192]
                                              __nv_bfloat16* mixed,                      // [M, 2048]
                                              int M,
                                              const __nv_bfloat16* hyper_src = nullptr,
                                              __nv_bfloat16* hyper_dst = nullptr,
                                              const float* part_inj = nullptr,
                                              float* inject_w_out = nullptr) {
    __shared__ union {
        __half x[M_TILES * 8][kHCRank + 8]; // +8 halfs (16B) padding cuts uint4 SMEM bank conflicts 2x!
        float  red[2][4][32][M_TILES * 4];
    } sm;

    const int grp  = threadIdx.x >> 7;        // 0..1 (2x16 = 32 output cols/CTA)
    const int s    = (threadIdx.x >> 5) & 3;  // 0..3 -> HC4 stream
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int d0   = (blockIdx.x * 2 + grp) * 16 + gid;
    const int d1   = d0 + 8;
    const int r0   = s * kHidden + d0;
    const int r1   = s * kHidden + d1;
    const uint8_t* W0 = W_fp8 + (size_t)r0 * kHCRank;
    const uint8_t* W1 = W_fp8 + (size_t)r1 * kHCRank;

    // PDL: prefetch read-only W_up into L2 while hc4_down finishes tail wave + epilogue!
    if (tid == 0) {
        pdl_prefetch_l2(W0 + 0);
        pdl_prefetch_l2(W1 + 0);
        pdl_prefetch_l2(W0 + 128);
        pdl_prefetch_l2(W1 + 128);
    }
    pdl_wait();

    // Optional race-free hyper commit (scratch_up -> hyper) + part_inj finalize (0 extra launches!)
    if (hyper_src && hyper_dst) {
        // 64 CTAs x 256 threads -> each CTA owns 32 cols x 4 streams = 128 BF16 = 16 uint4s per token!
        if (threadIdx.x < 16) {
            const int cs  = threadIdx.x >> 2;        // 0..3 stream
            const int cu4 = blockIdx.x * 4 + (threadIdx.x & 3); // 0..255 uint4 col
            for (int t = 0; t < M; ++t) {
                const size_t off = ((size_t)t * kHC + cs) * (kHidden / 8) + cu4;
                reinterpret_cast<uint4*>(hyper_dst)[off] = reinterpret_cast<const uint4*>(hyper_src)[off];
            }
        }
    }
    if (blockIdx.x == 0 && part_inj && inject_w_out && threadIdx.x < M * kHC) {
        const int t = threadIdx.x >> 2;
        const int k = threadIdx.x & 3;
        const float v = part_inj[((size_t)0 * M + t) * kHC + k] + part_inj[((size_t)1 * M + t) * kHC + k]
                      + part_inj[((size_t)2 * M + t) * kHC + k] + part_inj[((size_t)3 * M + t) * kHC + k];
        inject_w_out[threadIdx.x] = 2.0f * sigmoid_f32(v * 0.25f);
    }


    // 1) Cooperatively reduce L2-hot part[K_SPLITS, M, 256] + SiLU(x/4) -> sm.x[M, 256]!
    const int tot_x = M * kHCRank;
    for (int idx = threadIdx.x; idx < tot_x; idx += 256) {
        const int t = idx >> 8;
        const int c = idx & 255;
        float acc = 0.0f;
#pragma unroll
        for (int ks = 0; ks < K_SPLITS; ++ks) {
            acc += part[((size_t)ks * M + t) * kHCRank + c];
        }
        float v = bf16_to_f32(f32_to_bf16(silu_f32(acc * __ldg(down_row_scale + c) * 0.25f)));
        sm.x[t][c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    }
    __syncthreads();

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    // 2) ONLY 2 iterations of 256-bit ld_v8_u32 (4 lanes x 32B = 128B/iter -> 256B exact!) + SMEM X!
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int kv   = iter * 4 + tid;
        const int xoff = kv * 4; // uint4 index into sm.x[mr] (32 halfs = 4 uint4!)
        uint32_t w0[8], w1[8];
        ld_v8_u32(W0 + (size_t)kv * 32, w0);
        ld_v8_u32(W1 + (size_t)kv * 32, w1);
        if constexpr (M_TILES == 1) {
            const int mr = gid;
            const uint4* xp = (mr < M) ? reinterpret_cast<const uint4*>(sm.x[mr]) : nullptr;
            uint32_t a[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 xv = xp ? xp[xoff + sub] : z4;
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xv.x, xv.y);
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xv.z, xv.w);
            }
        } else {
            uint32_t a0[4], a1[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a0[0], a0[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a0[1], a0[3]);
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a1[0], a1[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a1[1], a1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int mr = mt * 8 + gid;
                    uint4 xv = (mr < M) ? reinterpret_cast<const uint4*>(sm.x[mr])[xoff + sub] : z4;
                    mma_f16_m16n8k16(d[mt], a0, xv.x, xv.y);
                    mma_f16_m16n8k16(d[mt], a1, xv.z, xv.w);
                }
            }
        }
    }

    // Wait for ALL warps to finish reading sm.x before reusing union as sm.red!
    __syncthreads();

    const float sc0 = __ldg(up_row_scale + r0);
    const float sc1 = __ldg(up_row_scale + r1);
    const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
        sm.red[grp][s][lane][mt * 4 + 0] = (gm0 < M) ? bf16_to_f32(xn[(size_t)gm0 * kHCDim + r0]) * sigmoid_f32(d[mt][0] * sc0) : 0.0f;
        sm.red[grp][s][lane][mt * 4 + 1] = (gm1 < M) ? bf16_to_f32(xn[(size_t)gm1 * kHCDim + r0]) * sigmoid_f32(d[mt][1] * sc0) : 0.0f;
        sm.red[grp][s][lane][mt * 4 + 2] = (gm0 < M) ? bf16_to_f32(xn[(size_t)gm0 * kHCDim + r1]) * sigmoid_f32(d[mt][2] * sc1) : 0.0f;
        sm.red[grp][s][lane][mt * 4 + 3] = (gm1 < M) ? bf16_to_f32(xn[(size_t)gm1 * kHCDim + r1]) * sigmoid_f32(d[mt][3] * sc1) : 0.0f;
    }
    __syncthreads();

    if (s == 0) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const float c0 = (sm.red[grp][0][lane][mt * 4 + 0] + sm.red[grp][1][lane][mt * 4 + 0] + sm.red[grp][2][lane][mt * 4 + 0] + sm.red[grp][3][lane][mt * 4 + 0]) * 0.25f;
            const float c1 = (sm.red[grp][0][lane][mt * 4 + 1] + sm.red[grp][1][lane][mt * 4 + 1] + sm.red[grp][2][lane][mt * 4 + 1] + sm.red[grp][3][lane][mt * 4 + 1]) * 0.25f;
            const float c2 = (sm.red[grp][0][lane][mt * 4 + 2] + sm.red[grp][1][lane][mt * 4 + 2] + sm.red[grp][2][lane][mt * 4 + 2] + sm.red[grp][3][lane][mt * 4 + 2]) * 0.25f;
            const float c3 = (sm.red[grp][0][lane][mt * 4 + 3] + sm.red[grp][1][lane][mt * 4 + 3] + sm.red[grp][2][lane][mt * 4 + 3] + sm.red[grp][3][lane][mt * 4 + 3]) * 0.25f;
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (gm0 < M) {
                mixed[(size_t)gm0 * kHidden + d0] = f32_to_bf16(c0);
                mixed[(size_t)gm0 * kHidden + d1] = f32_to_bf16(c2);
            }
            if (gm1 < M) {
                mixed[(size_t)gm1 * kHidden + d0] = f32_to_bf16(c1);
                mixed[(size_t)gm1 * kHidden + d1] = f32_to_bf16(c3);
            }
        }
    }
}

// Exact-1.0-Wave 128-CTA x 128-Thread (4 warps/CTA = 10 CTAs/SM = 140 slots >= 128 CTAs!) Fused HC4 Up+Mix!
// Eliminates the 64 > 56 wave-2 tail across all 80 HC4 calls with 100% bit-exact FP32 MMA!
template <int K_SPLITS, int M_TILES>
__global__ void __launch_bounds__(128, 8)
k_hc4_up_mix_fp8_mma_v8_128(const float* part,                        // [K_SPLITS, M, 256]
                            const float* __restrict__ down_row_scale, // [256]
                            const uint8_t* __restrict__ W_fp8,        // [8192, 256]
                            const float* __restrict__ up_row_scale,   // [8192]
                            const __nv_bfloat16* xn,                  // [M, 8192]
                            __nv_bfloat16* mixed,                     // [M, 2048]
                            int M) {
    __shared__ union {
        __half x[M_TILES * 8][kHCRank + 8];
        float  red[4][32][M_TILES * 4];
    } sm;

    const int s    = threadIdx.x >> 5;  // 0..3 -> HC4 stream
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int d0   = blockIdx.x * 16 + gid;
    const int d1   = d0 + 8;
    const int r0   = s * kHidden + d0;
    const int r1   = s * kHidden + d1;
    const uint8_t* W0 = W_fp8 + (size_t)r0 * kHCRank;
    const uint8_t* W1 = W_fp8 + (size_t)r1 * kHCRank;

    if (tid == 0) {
        pdl_prefetch_l2(W0 + 0);
        pdl_prefetch_l2(W1 + 0);
        pdl_prefetch_l2(W0 + 128);
        pdl_prefetch_l2(W1 + 128);
    }
    pdl_wait();

    const int tot_x = M * kHCRank;
    for (int idx = threadIdx.x; idx < tot_x; idx += 128) {
        const int t = idx >> 8;
        const int c = idx & 255;
        float acc = 0.0f;
#pragma unroll
        for (int ks = 0; ks < K_SPLITS; ++ks) acc += part[((size_t)ks * M + t) * kHCRank + c];
        float v = bf16_to_f32(f32_to_bf16(silu_f32(acc * __ldg(down_row_scale + c) * 0.25f)));
        sm.x[t][c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    }
    __syncthreads();

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int kv   = iter * 4 + tid;
        const int xoff = kv * 4;
        uint32_t w0[8], w1[8];
        ld_v8_u32(W0 + (size_t)kv * 32, w0);
        ld_v8_u32(W1 + (size_t)kv * 32, w1);
        if constexpr (M_TILES == 1) {
            const int mr = gid;
            const uint4* xp = (mr < M) ? reinterpret_cast<const uint4*>(sm.x[mr]) : nullptr;
            uint32_t a[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 xv = xp ? xp[xoff + sub] : z4;
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xv.x, xv.y);
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xv.z, xv.w);
            }
        } else {
            uint32_t a0[4], a1[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a0[0], a0[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a0[1], a0[3]);
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a1[0], a1[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a1[1], a1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int mr = mt * 8 + gid;
                    uint4 xv = (mr < M) ? reinterpret_cast<const uint4*>(sm.x[mr])[xoff + sub] : z4;
                    mma_f16_m16n8k16(d[mt], a0, xv.x, xv.y);
                    mma_f16_m16n8k16(d[mt], a1, xv.z, xv.w);
                }
            }
        }
    }

    __syncthreads();
    const float sc0 = __ldg(up_row_scale + r0);
    const float sc1 = __ldg(up_row_scale + r1);
    const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
        sm.red[s][lane][mt * 4 + 0] = (gm0 < M) ? bf16_to_f32(xn[(size_t)gm0 * kHCDim + r0]) * sigmoid_f32(d[mt][0] * sc0) : 0.0f;
        sm.red[s][lane][mt * 4 + 1] = (gm1 < M) ? bf16_to_f32(xn[(size_t)gm1 * kHCDim + r0]) * sigmoid_f32(d[mt][1] * sc0) : 0.0f;
        sm.red[s][lane][mt * 4 + 2] = (gm0 < M) ? bf16_to_f32(xn[(size_t)gm0 * kHCDim + r1]) * sigmoid_f32(d[mt][2] * sc1) : 0.0f;
        sm.red[s][lane][mt * 4 + 3] = (gm1 < M) ? bf16_to_f32(xn[(size_t)gm1 * kHCDim + r1]) * sigmoid_f32(d[mt][3] * sc1) : 0.0f;
    }
    __syncthreads();

    if (s == 0) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const float c0 = (sm.red[0][lane][mt * 4 + 0] + sm.red[1][lane][mt * 4 + 0] + sm.red[2][lane][mt * 4 + 0] + sm.red[3][lane][mt * 4 + 0]) * 0.25f;
            const float c1 = (sm.red[0][lane][mt * 4 + 1] + sm.red[1][lane][mt * 4 + 1] + sm.red[2][lane][mt * 4 + 1] + sm.red[3][lane][mt * 4 + 1]) * 0.25f;
            const float c2 = (sm.red[0][lane][mt * 4 + 2] + sm.red[1][lane][mt * 4 + 2] + sm.red[2][lane][mt * 4 + 2] + sm.red[3][lane][mt * 4 + 2]) * 0.25f;
            const float c3 = (sm.red[0][lane][mt * 4 + 3] + sm.red[1][lane][mt * 4 + 3] + sm.red[2][lane][mt * 4 + 3] + sm.red[3][lane][mt * 4 + 3]) * 0.25f;
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (gm0 < M) {
                mixed[(size_t)gm0 * kHidden + d0] = f32_to_bf16(c0);
                mixed[(size_t)gm0 * kHidden + d1] = f32_to_bf16(c2);
            }
            if (gm1 < M) {
                mixed[(size_t)gm1 * kHidden + d0] = f32_to_bf16(c1);
                mixed[(size_t)gm1 * kHidden + d1] = f32_to_bf16(c3);
            }
        }
    }
}

// Exact-14-SM-Wave (16x7 = 112 CTAs = 8.0 waves!) Pre-converted FP16 HC4 Down [256, 8192] for 2 <= M <= 32!
// Drops hc.down x80 from 20-CTA fallback -> exact 8.0-wave 112 CTAs across M = 2..32!
template <int K_SPLITS, int M_TILES>
__global__ void k_hc4_down_f16_1r_splits(const uint8_t* __restrict__ W_down,  // [256, 8192]
                                         const __half* __restrict__ xn_f16,   // [M, 8192]
                                         float* __restrict__ part,            // [K_SPLITS, M, 256]
                                         int M) {
    const int rb   = blockIdx.x; // 0..15 (16 rows/CTA)
    const int ks   = blockIdx.y; // 0..K_SPLITS-1
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    constexpr int n_k128_tot = kHCDim >> 7; // 64
    const int k128_beg = (ks * n_k128_tot) / K_SPLITS;
    const int k128_end = ((ks + 1) * n_k128_tot) / K_SPLITS;

    const int r0 = rb * 16 + gid;
    const int r1 = r0 + 8;
    const uint8_t* W0 = W_down + (size_t)r0 * kHCDim;
    const uint8_t* W1 = W_down + (size_t)r1 * kHCDim;
    // PDL: prefetch first ~1 MiB of read-only W_down into L2 while inj_norm_4x executes!
    if (tid == 0) {
        const int k128_p0 = k128_beg + wid;
        if (k128_p0 < k128_end) {
            pdl_prefetch_l2(W0 + (size_t)k128_p0 * 128);
            pdl_prefetch_l2(W1 + (size_t)k128_p0 * 128);
        }
        const int k128_p1 = k128_p0 + 4;
        if (k128_p1 < k128_end) {
            pdl_prefetch_l2(W0 + (size_t)k128_p1 * 128);
            pdl_prefetch_l2(W1 + (size_t)k128_p1 * 128);
        }
    }
    pdl_wait();

    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(xn_f16 + (size_t)mr * kHCDim) : nullptr;
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    for (int k128 = k128_beg + wid; k128 < k128_end; k128 += 4) {
        const int kv   = k128 * 4 + tid;
        const int xoff = kv * 4;
        uint32_t w0[8], w1[8];
        ld_v8_u32(W0 + (size_t)kv * 32, w0);
        ld_v8_u32(W1 + (size_t)kv * 32, w1);
        if constexpr (M_TILES == 1) {
            uint32_t a[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 xv = xm[0] ? xm[0][xoff + sub] : z4;
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xv.x, xv.y);
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a[0], a[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xv.z, xv.w);
            }
        } else {
            uint32_t a0[4], a1[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a0[0], a0[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a0[1], a0[3]);
                hc4_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a1[0], a1[2]); hc4_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a1[1], a1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xv = xm[mt] ? xm[mt][xoff + sub] : z4;
                    mma_f16_m16n8k16(d[mt], a0, xv.x, xv.y);
                    mma_f16_m16n8k16(d[mt], a1, xv.z, xv.w);
                }
            }
        }
    }

    __shared__ float sm[4][32][M_TILES * 4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) sm[wid][lane][mt * 4 + j] = d[mt][j];
    }
    __syncthreads();
    if (wid == 0) {
        const int m0 = tid * 2, m1 = m0 + 1;
        float* dst = part + (size_t)ks * (M * kHCRank);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int j = 0; j < 4; ++j) s[j] += sm[w][lane][mt * 4 + j];
            }
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (gm0 < M) { dst[(size_t)gm0 * kHCRank + r0] = s[0]; dst[(size_t)gm0 * kHCRank + r1] = s[2]; }
            if (gm1 < M) { dst[(size_t)gm1 * kHCRank + r0] = s[1]; dst[(size_t)gm1 * kHCRank + r1] = s[3]; }
        }
    }
}

// Fused Split-K Reduce + SiLU(x/4) -> __half AND Parallel 4-CTA W_inj (supports M <= 32)!
template <int K_SPLITS>
__global__ void k_hc4_down_reduce_and_injw(const float* __restrict__ part,            // [K_SPLITS, M, 256]
                                           const float* __restrict__ row_scale,       // [256]
                                           __half* __restrict__ down_f16_out,         // [M, 256]
                                           const __nv_bfloat16* __restrict__ xn,      // [M, 8192]
                                           const __nv_bfloat16* __restrict__ W_inj,   // [4, 8192] or nullptr
                                           float* __restrict__ inject_w_out,          // [M, 4] or nullptr
                                           int M) {
    const int tx   = threadIdx.x; // 0..255
    if (blockIdx.x < M) {
        const int t = blockIdx.x;
        float acc = 0.0f;
#pragma unroll
        for (int ks = 0; ks < K_SPLITS; ++ks) {
            acc += __ldg(part + ((size_t)ks * M + t) * kHCRank + tx);
        }
        float v = bf16_to_f32(f32_to_bf16(silu_f32(acc * __ldg(row_scale + tx) * 0.25f)));
        down_f16_out[(size_t)t * kHCRank + tx] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
        return;
    }
    const int k    = blockIdx.x - M; // 0..3
    const int wid  = tx >> 5;
    const int lane = tx & 31;
    __shared__ float sm_inj[64][8];
    const uint4* wv = reinterpret_cast<const uint4*>(W_inj + (size_t)k * kHCDim);
    uint4 w_reg[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w_reg[j] = __ldg(wv + j * 256 + tx);
    for (int t = 0; t < M; ++t) {
        const uint4* xv = reinterpret_cast<const uint4*>(xn + (size_t)t * kHCDim);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 xu = __ldg(xv + j * 256 + tx);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_reg[j]);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 xf = __bfloat1622float2(xp[u]);
                float2 wf = __bfloat1622float2(wp[u]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) sm_inj[t][wid] = acc;
    }
    __syncthreads();
    if (tx < M) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += sm_inj[tx][w];
        inject_w_out[(size_t)tx * kHC + k] = 2.0f * sigmoid_f32(s * 0.25f);
    }
}

// M = 2..32: Grid = 16 (+ 4 if W_inj != nullptr), Block = 256 (8-warp split-K MMA + parallel W_inj!)
template <int M_TILES>
__global__ void k_hc4_down_silu_and_injw_mma(const uint8_t* __restrict__ W_down,     // [256, 8192]
                                             const float* __restrict__ row_scale,    // [256]
                                             const __nv_bfloat16* __restrict__ xn,   // [M, 8192]
                                             const __half* __restrict__ xn_f16,      // [M, 8192] or nullptr
                                             __nv_bfloat16* __restrict__ down_out,   // [M, 256]
                                             const __nv_bfloat16* __restrict__ W_inj,// [4, 8192] or nullptr
                                             float* __restrict__ inject_w_out,       // [M, 4] or nullptr
                                             int M) {
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    __shared__ union {
        float red[8][32][M_TILES * 4];
        float inj[M_TILES * 8][8];
    } sm;

    if (blockIdx.x >= (kHCRank / 16)) {
        const int k = blockIdx.x - (kHCRank / 16); // 0..3
        const uint4* wv = reinterpret_cast<const uint4*>(W_inj + (size_t)k * kHCDim);
        uint4 w_reg[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w_reg[j] = __ldg(wv + j * 256 + tx);

        for (int t = 0; t < M; ++t) {
            const uint4* xv = reinterpret_cast<const uint4*>(xn + (size_t)t * kHCDim);
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 xu = __ldg(xv + j * 256 + tx);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_reg[j]);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 xf = __bfloat1622float2(xp[u]);
                    float2 wf = __bfloat1622float2(wp[u]);
                    acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
                }
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) sm.inj[t][wid] = acc;
        }
        __syncthreads();
        if (tx < M) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += sm.inj[tx][w];
            inject_w_out[(size_t)tx * kHC + k] = 2.0f * sigmoid_f32(s * 0.25f);
        }
        return;
    }

    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int row0 = blockIdx.x * 16 + gid;
    const int row1 = row0 + 8;

    const uint4* W0_u4 = reinterpret_cast<const uint4*>(W_down + (size_t)row0 * kHCDim);
    const uint4* W1_u4 = reinterpret_cast<const uint4*>(W_down + (size_t)row1 * kHCDim);

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    for (int k64 = wid; k64 < (kHCDim >> 6); k64 += 8) {
        const int kw = k64 * 4 + tid;
        uint4 w0 = __ldg(W0_u4 + kw);
        uint4 w1 = __ldg(W1_u4 + kw);
        const int xoff = kw * 2;

        uint32_t a0[4], a1[4], a2[4], a3[4];
        hc4_fp8x4_to_f16x2_pair(w0.x, a0[0], a0[2]); hc4_fp8x4_to_f16x2_pair(w1.x, a0[1], a0[3]);
        hc4_fp8x4_to_f16x2_pair(w0.y, a1[0], a1[2]); hc4_fp8x4_to_f16x2_pair(w1.y, a1[1], a1[3]);
        hc4_fp8x4_to_f16x2_pair(w0.z, a2[0], a2[2]); hc4_fp8x4_to_f16x2_pair(w1.z, a2[1], a2[3]);
        hc4_fp8x4_to_f16x2_pair(w0.w, a3[0], a3[2]); hc4_fp8x4_to_f16x2_pair(w1.w, a3[1], a3[3]);

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr = mt * 8 + gid;
            uint4 xa, xb;
            if (xn_f16) {
                const uint4* xm = (mr < M) ? reinterpret_cast<const uint4*>(xn_f16 + (size_t)mr * kHCDim) : nullptr;
                xa = xm ? __ldg(xm + xoff + 0) : z4;
                xb = xm ? __ldg(xm + xoff + 1) : z4;
            } else {
                const uint4* xm = (mr < M) ? reinterpret_cast<const uint4*>(xn + (size_t)mr * kHCDim) : nullptr;
                xa = xm ? bf16x8_to_f16x8_clamped(__ldg(xm + xoff + 0)) : z4;
                xb = xm ? bf16x8_to_f16x8_clamped(__ldg(xm + xoff + 1)) : z4;
            }
            mma_f16_m16n8k16(d[mt], a0, xa.x, xa.y);
            mma_f16_m16n8k16(d[mt], a1, xa.z, xa.w);
            mma_f16_m16n8k16(d[mt], a2, xb.x, xb.y);
            mma_f16_m16n8k16(d[mt], a3, xb.z, xb.w);
        }
    }

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sm.red[wid][lane][mt * 4 + r] = d[mt][r];
    }
    __syncthreads();

    if (wid == 0) {
        const float sc0 = __ldg(row_scale + row0);
        const float sc1 = __ldg(row_scale + row1);
        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
#pragma unroll
                for (int r = 0; r < 4; ++r) s[r] += sm.red[w][lane][mt * 4 + r];
            }
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (gm0 < M) {
                down_out[(size_t)gm0 * kHCRank + row0] = f32_to_bf16(silu_f32(s[0] * sc0 * 0.25f));
                down_out[(size_t)gm0 * kHCRank + row1] = f32_to_bf16(silu_f32(s[2] * sc1 * 0.25f));
            }
            if (gm1 < M) {
                down_out[(size_t)gm1 * kHCRank + row0] = f32_to_bf16(silu_f32(s[1] * sc0 * 0.25f));
                down_out[(size_t)gm1 * kHCRank + row1] = f32_to_bf16(silu_f32(s[3] * sc1 * 0.25f));
            }
        }
    }
}

// Prefill T > 8 Fused FP8 Tensor Core HC4 up + mix_reduce (M_TILES = 4 -> 32 tokens/block!)
// Grid = (kHidden/64 = 32, (T+31)/32), Block = 128 (4 warps).
// W_fp8 is only 2 MiB -> 100% L2 resident across all M-tiles! Zero ws_hc_up DRAM traffic!
__global__ void k_hc4_up_mix_fp8_mma_prefill(const uint8_t* __restrict__ W_fp8,    // [8192, 256]
                                             const float* __restrict__ row_scale,  // [8192]
                                             const __nv_bfloat16* __restrict__ X,  // [T, 256]
                                             const __nv_bfloat16* __restrict__ xn, // [T, 8192]
                                             __nv_bfloat16* __restrict__ mixed,    // [T, 2048]
                                             int T) {
    constexpr int kMT = 4;
    constexpr int kMB = kMT * 8; // 32 tokens/block
    const int t0   = blockIdx.y * kMB;
    const int m_cur = min(kMB, T - t0);
    if (m_cur <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int d0   = blockIdx.x * 64 + wid * 16 + gid;
    const int d1   = d0 + 8;

    // Cooperatively load X[t0..t0+31, 0..255] as clamped FP16 into 16 KiB SMEM (matches T<=8 mma_f16!)
    __shared__ uint4 sm_x[kMB][32];
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    for (int idx = threadIdx.x; idx < kMB * 32; idx += 128) {
        int m = idx >> 5;
        int v = idx & 31;
        sm_x[m][v] = (m < m_cur)
            ? bf16x8_to_f16x8_clamped(__ldg(reinterpret_cast<const uint4*>(X + (size_t)(t0 + m) * kHCRank) + v))
            : z4;
    }
    __syncthreads();

    float mix[kMT][4];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) mix[mt][r] = 0.0f;
    }

    const int m0 = tid * 2;
    const int m1 = m0 + 1;

#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const int row0 = s * kHidden + d0;
        const int row1 = s * kHidden + d1;
        const uint4* W0_u4 = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row0 * kHCRank);
        const uint4* W1_u4 = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row1 * kHCRank);

        float d[kMT][4];
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
            for (int r = 0; r < 4; ++r) d[mt][r] = 0.0f;
        }

#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int kw = iter * 4 + tid;
            uint4 w0 = __ldg(W0_u4 + kw);
            uint4 w1 = __ldg(W1_u4 + kw);
            const int xoff = kw * 2;
            uint32_t a0[4], a1[4], a2[4], a3[4];

            hc4_fp8x4_to_f16x2_pair(w0.x, a0[0], a0[2]); hc4_fp8x4_to_f16x2_pair(w1.x, a0[1], a0[3]);
            hc4_fp8x4_to_f16x2_pair(w0.y, a1[0], a1[2]); hc4_fp8x4_to_f16x2_pair(w1.y, a1[1], a1[3]);
            hc4_fp8x4_to_f16x2_pair(w0.z, a2[0], a2[2]); hc4_fp8x4_to_f16x2_pair(w1.z, a2[1], a2[3]);
            hc4_fp8x4_to_f16x2_pair(w0.w, a3[0], a3[2]); hc4_fp8x4_to_f16x2_pair(w1.w, a3[1], a3[3]);

#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                uint4 xa = sm_x[mt * 8 + gid][xoff + 0];
                uint4 xb = sm_x[mt * 8 + gid][xoff + 1];
                mma_f16_m16n8k16(d[mt], a0, xa.x, xa.y);
                mma_f16_m16n8k16(d[mt], a1, xa.z, xa.w);
                mma_f16_m16n8k16(d[mt], a2, xb.x, xb.y);
                mma_f16_m16n8k16(d[mt], a3, xb.z, xb.w);
            }
        }

        const float sc0 = __ldg(row_scale + row0);
        const float sc1 = __ldg(row_scale + row1);
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            int gm0 = mt * 8 + m0;
            int gm1 = mt * 8 + m1;
            if (gm0 < m_cur) {
                mix[mt][0] = fmaf(bf16_to_f32(__ldg(xn + (size_t)(t0 + gm0) * kHCDim + row0)), sigmoid_f32(d[mt][0] * sc0), mix[mt][0]);
                mix[mt][2] = fmaf(bf16_to_f32(__ldg(xn + (size_t)(t0 + gm0) * kHCDim + row1)), sigmoid_f32(d[mt][2] * sc1), mix[mt][2]);
            }
            if (gm1 < m_cur) {
                mix[mt][1] = fmaf(bf16_to_f32(__ldg(xn + (size_t)(t0 + gm1) * kHCDim + row0)), sigmoid_f32(d[mt][1] * sc0), mix[mt][1]);
                mix[mt][3] = fmaf(bf16_to_f32(__ldg(xn + (size_t)(t0 + gm1) * kHCDim + row1)), sigmoid_f32(d[mt][3] * sc1), mix[mt][3]);
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        int gm0 = mt * 8 + m0;
        int gm1 = mt * 8 + m1;
        if (gm0 < m_cur) {
            mixed[(size_t)(t0 + gm0) * kHidden + d0] = f32_to_bf16(mix[mt][0] * 0.25f);
            mixed[(size_t)(t0 + gm0) * kHidden + d1] = f32_to_bf16(mix[mt][2] * 0.25f);
        }
        if (gm1 < m_cur) {
            mixed[(size_t)(t0 + gm1) * kHidden + d0] = f32_to_bf16(mix[mt][1] * 0.25f);
            mixed[(size_t)(t0 + gm1) * kHidden + d1] = f32_to_bf16(mix[mt][3] * 0.25f);
        }
    }
}

// 1-Pass inject_w[t, 0..3] = 2 * sigmoid((xn[t] . W_inject[0..3]) / 4)
// Reads xn[t, 0..8191] ONCE instead of 4x! W_inj (64 KiB) stays 100% L1/L2 resident!
// Grid = (T), Block = 256
__global__ void k_hc4_inject_weights_1pass(const __nv_bfloat16* __restrict__ xn,
                                           const __nv_bfloat16* __restrict__ W_inj,
                                           float* __restrict__ inject_w) {
    const int t = blockIdx.x;
    const uint4* x_vec = reinterpret_cast<const uint4*>(xn + (size_t)t * kHCDim);
    constexpr int kVecs = kHCDim >> 3; // 1024 uint4

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = threadIdx.x; i < kVecs; i += blockDim.x) {
        uint4 xv = __ldg(x_vec + i);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float2 x0 = __bfloat1622float2(xp[0]), x1 = __bfloat1622float2(xp[1]);
        float2 x2 = __bfloat1622float2(xp[2]), x3 = __bfloat1622float2(xp[3]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(W_inj + (size_t)s * kHCDim) + i);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
            float2 w2 = __bfloat1622float2(wp[2]), w3 = __bfloat1622float2(wp[3]);
            acc[s] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y,
                     fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
                     fmaf(x2.x, w2.x, fmaf(x2.y, w2.y,
                     fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[s]))))))));
        }
    }

    __shared__ float smem[4][8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float v = warp_reduce_sum(acc[s]);
        if (lane == 0) smem[s][wid] = v;
    }
    __syncthreads();
    if (wid == 0 && lane < 32) {
        int s = lane >> 3; // 0..3
        int w = lane & 7;  // 0..7
        float v = smem[s][w];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (w == 0) {
            inject_w[(size_t)t * kHC + s] = 2.0f * sigmoid_f32(v * 0.25f);
        }
    }
}

// Vectorized uint4 HC4 residual injection: 256 threads * 1 uint4 = 2048 elems!
__global__ void k_hc4_inject_add(__nv_bfloat16* __restrict__ hyper,
                                 const __nv_bfloat16* __restrict__ block_out,
                                 const float* __restrict__ inject_w,
                                 int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float w[4] = {
        inject_w[(size_t)t * kHC + 0],
        inject_w[(size_t)t * kHC + 1],
        inject_w[(size_t)t * kHC + 2],
        inject_w[(size_t)t * kHC + 3],
    };

    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(block_out + (size_t)t * kHidden) + threadIdx.x);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    float2 bf0 = __bfloat1622float2(bp[0]), bf1 = __bfloat1622float2(bp[1]);
    float2 bf2 = __bfloat1622float2(bp[2]), bf3 = __bfloat1622float2(bp[3]);

    __nv_bfloat16* hy = hyper + (size_t)t * kHCDim;
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        uint4* hp = reinterpret_cast<uint4*>(hy + s * kHidden) + threadIdx.x;
        uint4 hv = *hp;
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&hv);
        float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        float ws = w[s];
        p[0] = __floats2bfloat162_rn(fmaf(bf0.x, ws, f0.x), fmaf(bf0.y, ws, f0.y));
        p[1] = __floats2bfloat162_rn(fmaf(bf1.x, ws, f1.x), fmaf(bf1.y, ws, f1.y));
        p[2] = __floats2bfloat162_rn(fmaf(bf2.x, ws, f2.x), fmaf(bf2.y, ws, f2.y));
        p[3] = __floats2bfloat162_rn(fmaf(bf3.x, ws, f3.x), fmaf(bf3.y, ws, f3.y));
        *hp = hv;
    }
}

// Fused HC4 residual injection + NEXT hc_norm(1+w) -> writes updated hyper AND next_scratch_xn!
// Grid = (T * 4), Block = 256 (1 uint4 = 8 BF16/thread).
__global__ void k_hc4_inject_add_and_norm(__nv_bfloat16* __restrict__ hyper,
                                          const __nv_bfloat16* __restrict__ block_out,
                                          const float* __restrict__ inject_w,
                                          const __nv_bfloat16* __restrict__ next_norm,
                                          __nv_bfloat16* __restrict__ next_xn) {
    const int row = blockIdx.x; // t * 4 + s
    const int t   = row >> 2;
    const int s   = row & 3;
    const float ws = __ldg(inject_w + row);

    uint4* hp = reinterpret_cast<uint4*>(hyper + (size_t)row * kHidden) + threadIdx.x;
    const uint4 hv = *hp;
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(block_out + (size_t)t * kHidden) + threadIdx.x);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm + (size_t)s * kHidden) + threadIdx.x);

    const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float2 f0 = __bfloat1622float2(hp2[0]), b0 = __bfloat1622float2(bp2[0]);
    float2 f1 = __bfloat1622float2(hp2[1]), b1 = __bfloat1622float2(bp2[1]);
    float2 f2 = __bfloat1622float2(hp2[2]), b2 = __bfloat1622float2(bp2[2]);
    float2 f3 = __bfloat1622float2(hp2[3]), b3 = __bfloat1622float2(bp2[3]);

    uint4 new_hv;
    __nv_bfloat162* nhp = reinterpret_cast<__nv_bfloat162*>(&new_hv);
    nhp[0] = __floats2bfloat162_rn(fmaf(b0.x, ws, f0.x), fmaf(b0.y, ws, f0.y));
    nhp[1] = __floats2bfloat162_rn(fmaf(b1.x, ws, f1.x), fmaf(b1.y, ws, f1.y));
    nhp[2] = __floats2bfloat162_rn(fmaf(b2.x, ws, f2.x), fmaf(b2.y, ws, f2.y));
    nhp[3] = __floats2bfloat162_rn(fmaf(b3.x, ws, f3.x), fmaf(b3.y, ws, f3.y));
    *hp = new_hv;

    // Exact BF16-rounded values feed the RMSNorm (bit-exact with unfused inject_add -> rmsnorm!)
    float2 xf0 = __bfloat1622float2(nhp[0]), xf1 = __bfloat1622float2(nhp[1]);
    float2 xf2 = __bfloat1622float2(nhp[2]), xf3 = __bfloat1622float2(nhp[3]);

    float ss = fmaf(xf0.x, xf0.x, fmaf(xf0.y, xf0.y,
               fmaf(xf1.x, xf1.x, fmaf(xf1.y, xf1.y,
               fmaf(xf2.x, xf2.x, fmaf(xf2.y, xf2.y,
               fmaf(xf3.x, xf3.x, xf3.y * xf3.y)))))));

    __shared__ float smem[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)kHidden + kRmsEps);
    }
    __syncthreads();
    const float inv = smem[0];

    float2 wf0 = __bfloat1622float2(wp2[0]), wf1 = __bfloat1622float2(wp2[1]);
    float2 wf2 = __bfloat1622float2(wp2[2]), wf3 = __bfloat1622float2(wp2[3]);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(xf0.x * inv * (1.0f + wf0.x), xf0.y * inv * (1.0f + wf0.y));
    op[1] = __floats2bfloat162_rn(xf1.x * inv * (1.0f + wf1.x), xf1.y * inv * (1.0f + wf1.y));
    op[2] = __floats2bfloat162_rn(xf2.x * inv * (1.0f + wf2.x), xf2.y * inv * (1.0f + wf2.y));
    op[3] = __floats2bfloat162_rn(xf3.x * inv * (1.0f + wf3.x), xf3.y * inv * (1.0f + wf3.y));
    reinterpret_cast<uint4*>(next_xn + (size_t)row * kHidden)[threadIdx.x] = ov;
}

__global__ void k_hc4_ablate_subspace(__nv_bfloat16* __restrict__ block_out,
                                      const float* __restrict__ u0,
                                      const float* __restrict__ u1,
                                      float alpha0,
                                      float alpha1) {
    const int t  = blockIdx.x;
    const int tx = threadIdx.x; // 0..255 -> 256 * 8 = 2048
    uint4* bp = reinterpret_cast<uint4*>(block_out + (size_t)t * kHidden) + tx;
    const uint4 bv = *bp;
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&bv);
    const float2 y0 = __bfloat1622float2(p[0]);
    const float2 y1 = __bfloat1622float2(p[1]);
    const float2 y2 = __bfloat1622float2(p[2]);
    const float2 y3 = __bfloat1622float2(p[3]);

    const float4* u0p = reinterpret_cast<const float4*>(u0) + tx * 2;
    const float4* u1p = reinterpret_cast<const float4*>(u1) + tx * 2;
    const float4 a0 = __ldg(u0p + 0), a1 = __ldg(u0p + 1);
    const float4 b0 = __ldg(u1p + 0), b1 = __ldg(u1p + 1);

    float d0 = fmaf(y0.x, a0.x, fmaf(y0.y, a0.y,
               fmaf(y1.x, a0.z, fmaf(y1.y, a0.w,
               fmaf(y2.x, a1.x, fmaf(y2.y, a1.y,
               fmaf(y3.x, a1.z, y3.y * a1.w)))))));
    float d1 = fmaf(y0.x, b0.x, fmaf(y0.y, b0.y,
               fmaf(y1.x, b0.z, fmaf(y1.y, b0.w,
               fmaf(y2.x, b1.x, fmaf(y2.y, b1.y,
               fmaf(y3.x, b1.z, y3.y * b1.w)))))));

    __shared__ float smem[2][8];
    const int lane = tx & 31, wid = tx >> 5;
    d0 = warp_reduce_sum(d0);
    d1 = warp_reduce_sum(d1);
    if (lane == 0) {
        smem[0][wid] = d0;
        smem[1][wid] = d1;
    }
    __syncthreads();
    if (wid == 0) {
        float v0 = (lane < 8) ? smem[0][lane] : 0.0f;
        float v1 = (lane < 8) ? smem[1][lane] : 0.0f;
        v0 = warp_reduce_sum(v0);
        v1 = warp_reduce_sum(v1);
        if (lane == 0) {
            smem[0][0] = v0;
            smem[1][0] = v1;
        }
    }
    __syncthreads();

    const float c0 = -alpha0 * smem[0][0];
    const float c1 = -alpha1 * smem[1][0];

    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(fmaf(c1, b0.x, fmaf(c0, a0.x, y0.x)),
                                  fmaf(c1, b0.y, fmaf(c0, a0.y, y0.y)));
    op[1] = __floats2bfloat162_rn(fmaf(c1, b0.z, fmaf(c0, a0.z, y1.x)),
                                  fmaf(c1, b0.w, fmaf(c0, a0.w, y1.y)));
    op[2] = __floats2bfloat162_rn(fmaf(c1, b1.x, fmaf(c0, a1.x, y2.x)),
                                  fmaf(c1, b1.y, fmaf(c0, a1.y, y2.y)));
    op[3] = __floats2bfloat162_rn(fmaf(c1, b1.z, fmaf(c0, a1.z, y3.x)),
                                  fmaf(c1, b1.w, fmaf(c0, a1.w, y3.y)));
    *bp = ov;
}

__global__ void k_hc4_copy_aux_tap(const __nv_bfloat16* __restrict__ mixed,
                                   __nv_bfloat16* __restrict__ aux_base,
                                   int T, int aux_stride, int slot_offset) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(mixed + (size_t)t * kHidden) + threadIdx.x);
    reinterpret_cast<uint4*>(aux_base + (size_t)t * aux_stride + slot_offset)[threadIdx.x] = v;
}

__global__ void k_hc4_contract(const __nv_bfloat16* __restrict__ hyper,
                               __nv_bfloat16* __restrict__ aux_base,
                               int T, int aux_stride, int slot_offset) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* hy = hyper + (size_t)t * kHCDim;
    __nv_bfloat16* dst = aux_base + (size_t)t * aux_stride + slot_offset;
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(hy + 0 * kHidden) + threadIdx.x);
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(hy + 1 * kHidden) + threadIdx.x);
    const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(hy + 2 * kHidden) + threadIdx.x);
    const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(hy + 3 * kHidden) + threadIdx.x);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
    const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]), f1 = __bfloat1622float2(p1[j]);
        float2 f2 = __bfloat1622float2(p2[j]), f3 = __bfloat1622float2(p3[j]);
        op[j] = __floats2bfloat162_rn((f0.x + f1.x + f2.x + f3.x) * 0.25f,
                                      (f0.y + f1.y + f2.y + f3.y) * 0.25f);
    }
    reinterpret_cast<uint4*>(dst)[threadIdx.x] = ov;
}

} // namespace

static void hc4_mix_impl(cublasHandle_t cublas,
                         const HC4Weights& hc,
                         const __nv_bfloat16* hyper,
                         __nv_bfloat16* mixed_out,
                         float* inject_w_out,
                         __nv_bfloat16* scratch_xn,
                         __nv_bfloat16* scratch_down,
                         __nv_bfloat16* scratch_up,
                         __nv_bfloat16* fp8_scratch,
                         int T,
                         cudaStream_t stream,
                         bool skip_norm,
                         bool has_xn_f16) {
    static int sp_hc = 0, sp_hc1 = 0, sp_hc4 = 0;
    cudaStreamCaptureStatus cs_hc = cudaStreamCaptureStatusNone;
    const bool unc_hc = (cudaStreamIsCapturing(stream, &cs_hc) == cudaSuccess && cs_hc == cudaStreamCaptureStatusNone);
    const bool do_sp = subprof_enabled() && unc_hc && skip_norm &&
                       ((T == 2048 && ++sp_hc == 20) || (T == 1 && ++sp_hc1 == 100) || (T == 4 && ++sp_hc4 == 40));
    cudaEvent_t ev0, ev1; float dt = 0;
    double t_dn = 0, t_si = 0, t_up = 0, t_mix = 0;
    auto m0 = [&]() { if (do_sp) cudaEventRecord(ev0, stream); };
    auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1); cudaEventElapsedTime(&dt, ev0, ev1); a += dt; } };
    if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

    static const bool hc4_pdl_reg = []() {
        pdl_register(k_hc4_rmsnorm_plus1);
        pdl_register(k_hc4_down_silu_and_injw_m1_v2<false>);
        pdl_register(k_hc4_up_mix_fp8_m1<false, 2>);
        pdl_register(k_hc4_down_f16_splits_injw<6, 1, 16>);
        pdl_register(k_hc4_down_f16_splits_injw<6, 1, 4>);
        pdl_register(k_hc4_down_f16_splits_injw<5, 1, 4>);
        pdl_register(k_hc4_down_f16_splits_injw<6, 2, 16>);
        pdl_register(k_hc4_down_f16_splits_injw<6, 4, 16>);
        pdl_register(k_hc4_down_f16_splits_injw<6, 8, 16>);
        pdl_register(k_hc4_down_f16_splits_injw<4, 1, 16>);
        pdl_register(k_hc4_up_mix_fp8_mma_v8_fused<6, 1>);
        pdl_register(k_hc4_up_mix_fp8_mma_v8_fused<5, 1>);
        pdl_register(k_hc4_up_mix_fp8_mma_v8_fused<6, 2>);
        pdl_register(k_hc4_up_mix_fp8_mma_v8_fused<6, 4>);
        pdl_register(k_hc4_up_mix_fp8_mma_v8_fused<6, 8>);
        pdl_register(k_hc4_up_mix_fp8_mma_v8_fused<4, 1>);
        pdl_register(k_hc4_up_mix_fp8_mma_v8_128<6, 1>);
        pdl_register(k_hc4_up_mix_fp8_mma_v8_128<4, 1>);
        return true;
    }();
    (void)hc4_pdl_reg;
    static const bool m1_mma = []() {
        const char* e = std::getenv("PICO_HC4_M1_MMA");
        return e ? (std::atoi(e) != 0) : true; // 1=FP32-accumulated Tensor Core path for T=1 too (1.03ms vs 1.34ms L2-hot!)
    }();
    const bool want_f16_mirror = (((T >= 2) || (T == 1 && m1_mma)) && T <= 64 && hc.down.dtype == DenseDType::FP8 && scratch_up != nullptr);
    __half* xn_f16 = (want_f16_mirror && (has_xn_f16 || !skip_norm)) ? reinterpret_cast<__half*>(scratch_up) : nullptr;
    if (!skip_norm) {
        k_hc4_rmsnorm_plus1<<<T * kHC, 256, 0, stream>>>(hyper, hc.hc_norm, scratch_xn, xn_f16);
    }

    m0();
    static const int hc4_dec_mode = []() {
        const char* e = std::getenv("PICO_HC4_DECODE_MODE");
        return e ? std::atoi(e) : 1; // 0=baseline, 1=fused down_reduce+up_mix_v8 + parallel W_inj + pure BF16/FP32 M=1!
    }();
    bool fused_silu   = false;
    bool fused_inj    = false;
    bool down_is_f16  = false;
    bool up_done      = false;
    if (hc.down.dtype == DenseDType::FP8 && ((T <= 64 && hc4_dec_mode >= 1) || T <= 32) && hc.down.N == kHCRank && hc.down.K == kHCDim) {
        const bool do_inj = (inject_w_out != nullptr && hc.block_inject != nullptr);
        if (T == 1 && !(m1_mma && hc4_dec_mode >= 1 && xn_f16 != nullptr && fp8_scratch != nullptr && hc.up.dtype == DenseDType::FP8)) {
            if (hc4_dec_mode >= 1) {
                // Pure BF16->FP32 path (no redundant xn_f16 or down_f16 conversions, zero clamping loss!)
                k_hc4_down_silu_and_injw_m1_v2<false><<<(kHCRank / 4) + (do_inj ? 4 : 0), 128, 0, stream>>>(
                    hc.down.fp8, hc.down.row_scale, scratch_xn, nullptr, scratch_down,
                    do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr);
            } else if (hc.up.dtype == DenseDType::FP8) {
                k_hc4_down_silu_and_injw_m1<true><<<(kHCRank / 4) + (do_inj ? 4 : 0), 256, 0, stream>>>(
                    hc.down.fp8, hc.down.row_scale, scratch_xn, xn_f16, scratch_down,
                    do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr);
                down_is_f16 = true;
            } else {
                k_hc4_down_silu_and_injw_m1<false><<<(kHCRank / 4) + (do_inj ? 4 : 0), 256, 0, stream>>>(
                    hc.down.fp8, hc.down.row_scale, scratch_xn, xn_f16, scratch_down,
                    do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr);
            }
        } else if (hc4_dec_mode >= 1 && T <= 64 && xn_f16 != nullptr && fp8_scratch != nullptr && hc.up.dtype == DenseDType::FP8) {
            // Exact 1.0-GPU-wave down (66 regs -> 98 slots/wave!) + 64x256 fused up_mix!
            float* part = reinterpret_cast<float*>(fp8_scratch);
            static const int hc4_wave1 = []() {
                const char* e = std::getenv("PICO_HC4_WAVE1");
                return e ? std::atoi(e) : 4; // 4=84-CTA 1.0-wave exact (5s+4inj) for T=1 (-0.04ms!), 6s for T>=2!
            }();
            if (T <= 8) {
                if (hc4_wave1 == 3) {
                    const int n_down_ctas = (kHCRank / 16) * 4 + (do_inj ? 16 : 0);
                    k_hc4_down_f16_splits_injw<4, 1><<<n_down_ctas, 128, 0, stream>>>(
                        hc.down.fp8, xn_f16, part, scratch_xn,
                        do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
                    m1(t_dn); m0();
                    k_hc4_up_mix_fp8_mma_v8_fused<4, 1><<<kHidden / 32, 256, 0, stream>>>(
                        part, hc.down.row_scale, hc.up.fp8, hc.up.row_scale, scratch_xn, mixed_out, T);
                } else if (hc4_wave1 == 2) {
                    const int n_down_ctas = (kHCRank / 16) * 4 + (do_inj ? 16 : 0);
                    k_hc4_down_f16_splits_injw<4, 1><<<n_down_ctas, 128, 0, stream>>>(
                        hc.down.fp8, xn_f16, part, scratch_xn,
                        do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
                    m1(t_dn); m0();
                    k_hc4_up_mix_fp8_mma_v8_128<4, 1><<<kHidden / 16, 128, 0, stream>>>(
                        part, hc.down.row_scale, hc.up.fp8, hc.up.row_scale, scratch_xn, mixed_out, T);
                } else if (hc4_wave1 == 1) {
                    const int n_down_ctas = (kHCRank / 16) * 6 + (do_inj ? 16 : 0);
                    k_hc4_down_f16_splits_injw<6, 1><<<n_down_ctas, 128, 0, stream>>>(
                        hc.down.fp8, xn_f16, part, scratch_xn,
                        do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
                    m1(t_dn); m0();
                    k_hc4_up_mix_fp8_mma_v8_128<6, 1><<<kHidden / 16, 128, 0, stream>>>(
                        part, hc.down.row_scale, hc.up.fp8, hc.up.row_scale, scratch_xn, mixed_out, T);
                } else if (hc4_wave1 == 4 && T == 1) {
                    const int n_down_ctas = (kHCRank / 16) * 5 + (do_inj ? 4 : 0); // 84 CTAs = 14x6 EXACT 1.0 wave!
                    k_hc4_down_f16_splits_injw<5, 1, 4><<<n_down_ctas, 128, 0, stream>>>(
                        hc.down.fp8, xn_f16, part, scratch_xn,
                        do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, 1);
                    m1(t_dn); m0();
                    k_hc4_up_mix_fp8_mma_v8_fused<5, 1><<<kHidden / 32, 256, 0, stream>>>(
                        part, hc.down.row_scale, hc.up.fp8, hc.up.row_scale, scratch_xn, mixed_out, 1);
                } else if (hc4_wave1 == 5 && T == 1) {
                    const int n_down_ctas = (kHCRank / 16) * 6 + (do_inj ? 4 : 0); // 100 CTAs (0 dead W_inj!)
                    k_hc4_down_f16_splits_injw<6, 1, 4><<<n_down_ctas, 128, 0, stream>>>(
                        hc.down.fp8, xn_f16, part, scratch_xn,
                        do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, 1);
                    m1(t_dn); m0();
                    k_hc4_up_mix_fp8_mma_v8_fused<6, 1><<<kHidden / 32, 256, 0, stream>>>(
                        part, hc.down.row_scale, hc.up.fp8, hc.up.row_scale, scratch_xn, mixed_out, 1);
                } else {
                    const int n_down_ctas = (kHCRank / 16) * 6 + (do_inj ? 16 : 0);
                    k_hc4_down_f16_splits_injw<6, 1><<<n_down_ctas, 128, 0, stream>>>(
                        hc.down.fp8, xn_f16, part, scratch_xn,
                        do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
                    m1(t_dn); m0();
                    k_hc4_up_mix_fp8_mma_v8_fused<6, 1><<<kHidden / 32, 256, 0, stream>>>(
                        part, hc.down.row_scale, hc.up.fp8, hc.up.row_scale, scratch_xn, mixed_out, T);
                }
            } else if (T <= 16) {
                const int n_down_ctas = (kHCRank / 16) * 6 + (do_inj ? 16 : 0);
                k_hc4_down_f16_splits_injw<6, 2><<<n_down_ctas, 128, 0, stream>>>(
                    hc.down.fp8, xn_f16, part, scratch_xn,
                    do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
                m1(t_dn); m0();
                k_hc4_up_mix_fp8_mma_v8_fused<6, 2><<<kHidden / 32, 256, 0, stream>>>(
                    part, hc.down.row_scale, hc.up.fp8, hc.up.row_scale, scratch_xn, mixed_out, T);
            } else if (T <= 32) {
                const int n_down_ctas = (kHCRank / 16) * 6 + (do_inj ? 16 : 0);
                k_hc4_down_f16_splits_injw<6, 4><<<n_down_ctas, 128, 0, stream>>>(
                    hc.down.fp8, xn_f16, part, scratch_xn,
                    do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
                m1(t_dn); m0();
                k_hc4_up_mix_fp8_mma_v8_fused<6, 4><<<kHidden / 32, 256, 0, stream>>>(
                    part, hc.down.row_scale, hc.up.fp8, hc.up.row_scale, scratch_xn, mixed_out, T);
            } else {
                const int n_down_ctas = (kHCRank / 16) * 6 + (do_inj ? 16 : 0);
                k_hc4_down_f16_splits_injw<6, 8><<<n_down_ctas, 128, 0, stream>>>(
                    hc.down.fp8, xn_f16, part, scratch_xn,
                    do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
                m1(t_dn); m0();
                k_hc4_up_mix_fp8_mma_v8_fused<6, 8><<<kHidden / 32, 256, 0, stream>>>(
                    part, hc.down.row_scale, hc.up.fp8, hc.up.row_scale, scratch_xn, mixed_out, T);
            }
            m1(t_up);
            fused_silu = true;
            fused_inj  = do_inj;
            up_done    = true;
        } else if (T <= 32 && xn_f16 != nullptr && fp8_scratch != nullptr && hc.up.dtype == DenseDType::FP8) {
            // Exact 8.0-wave (16x7=112 CTAs) FP16-input hc.down + reduce & piggybacked W_inj for ALL T = 2..32!
            float* part = reinterpret_cast<float*>(fp8_scratch);
            __half* down_f16 = reinterpret_cast<__half*>(scratch_down);
            if (T <= 8) {
                k_hc4_down_f16_1r_splits<7, 1><<<dim3(kHCRank / 16, 7), 128, 0, stream>>>(
                    hc.down.fp8, xn_f16, part, T);
            } else if (T <= 16) {
                k_hc4_down_f16_1r_splits<7, 2><<<dim3(kHCRank / 16, 7), 128, 0, stream>>>(
                    hc.down.fp8, xn_f16, part, T);
            } else {
                k_hc4_down_f16_1r_splits<7, 4><<<dim3(kHCRank / 16, 7), 128, 0, stream>>>(
                    hc.down.fp8, xn_f16, part, T);
            }
            k_hc4_down_reduce_and_injw<7><<<T + (do_inj ? 4 : 0), 256, 0, stream>>>(
                part, hc.down.row_scale, down_f16, scratch_xn,
                do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
            down_is_f16 = true;
        } else if (T <= 8) {
            k_hc4_down_silu_and_injw_mma<1><<<(kHCRank / 16) + (do_inj ? 4 : 0), 256, 0, stream>>>(
                hc.down.fp8, hc.down.row_scale, scratch_xn, xn_f16, scratch_down,
                do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
        } else if (T <= 16) {
            k_hc4_down_silu_and_injw_mma<2><<<(kHCRank / 16) + (do_inj ? 4 : 0), 256, 0, stream>>>(
                hc.down.fp8, hc.down.row_scale, scratch_xn, xn_f16, scratch_down,
                do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
        } else {
            k_hc4_down_silu_and_injw_mma<4><<<(kHCRank / 16) + (do_inj ? 4 : 0), 256, 0, stream>>>(
                hc.down.fp8, hc.down.row_scale, scratch_xn, xn_f16, scratch_down,
                do_inj ? hc.block_inject : nullptr, do_inj ? inject_w_out : nullptr, T);
        }
        fused_silu = true;
        fused_inj  = do_inj;
    } else {
        fused_silu = dense_linear_silu_div4_smallm(hc.down, scratch_xn, scratch_down, T, fp8_scratch, stream);
        if (!fused_silu) {
            dense_linear(cublas, hc.down, scratch_xn, scratch_down, T, fp8_scratch, stream, false);
        }
    }
    if (!up_done) m1(t_dn);
    m0();
    if (!fused_silu) {
        int n_down = T * kHCRank;
        k_silu_div4_inplace<<<((n_down >> 3) + 255) / 256, 256, 0, stream>>>(scratch_down, n_down);
    }
    m1(t_si);

    if (up_done) {
        // Already computed by fused down_reduce + up_mix v8!
    } else if (hc.up.dtype == DenseDType::FP8 && T == 1) {
        m0();
        if (down_is_f16) {
            k_hc4_up_mix_fp8_m1<true, 2><<<kHidden / 8, 64, 0, stream>>>(
                hc.up.fp8, hc.up.row_scale, scratch_down, scratch_xn, mixed_out);
        } else {
            k_hc4_up_mix_fp8_m1<false, 2><<<kHidden / 8, 64, 0, stream>>>(
                hc.up.fp8, hc.up.row_scale, scratch_down, scratch_xn, mixed_out);
        }
        m1(t_up);
        if (!fused_inj && inject_w_out && hc.block_inject) {
            k_hc4_inject_weights_1pass<<<T, 256, 0, stream>>>(scratch_xn, hc.block_inject, inject_w_out);
        }
    } else if (hc.up.dtype == DenseDType::FP8 && T >= 2 && T <= 32) {
        m0();
        if (down_is_f16) {
            if (T <= 8)       k_hc4_up_mix_fp8_mma_splits<true, 1><<<kHidden / 16, 128, 0, stream>>>(hc.up.fp8, hc.up.row_scale, scratch_down, scratch_xn, mixed_out, T);
            else if (T <= 16) k_hc4_up_mix_fp8_mma_splits<true, 2><<<kHidden / 16, 128, 0, stream>>>(hc.up.fp8, hc.up.row_scale, scratch_down, scratch_xn, mixed_out, T);
            else              k_hc4_up_mix_fp8_mma_splits<true, 4><<<kHidden / 16, 128, 0, stream>>>(hc.up.fp8, hc.up.row_scale, scratch_down, scratch_xn, mixed_out, T);
        } else {
            if (T <= 8)       k_hc4_up_mix_fp8_mma_splits<false, 1><<<kHidden / 16, 128, 0, stream>>>(hc.up.fp8, hc.up.row_scale, scratch_down, scratch_xn, mixed_out, T);
            else if (T <= 16) k_hc4_up_mix_fp8_mma_splits<false, 2><<<kHidden / 16, 128, 0, stream>>>(hc.up.fp8, hc.up.row_scale, scratch_down, scratch_xn, mixed_out, T);
            else              k_hc4_up_mix_fp8_mma_splits<false, 4><<<kHidden / 16, 128, 0, stream>>>(hc.up.fp8, hc.up.row_scale, scratch_down, scratch_xn, mixed_out, T);
        }
        m1(t_up);
        if (!fused_inj && inject_w_out && hc.block_inject) {
            k_hc4_inject_weights_1pass<<<T, 256, 0, stream>>>(scratch_xn, hc.block_inject, inject_w_out);
        }
    } else if (hc.up.dtype == DenseDType::FP8 && T < 64) {
        dim3 g(kHidden / 64, (T + 31) / 32);
        k_hc4_up_mix_fp8_mma_prefill<<<g, 128, 0, stream>>>(
            hc.up.fp8, hc.up.row_scale, scratch_down, scratch_xn, mixed_out, T);
        if (!fused_inj && inject_w_out && hc.block_inject) {
            k_hc4_inject_weights_1pass<<<T, 256, 0, stream>>>(scratch_xn, hc.block_inject, inject_w_out);
        }
    } else {
        // L2-resident kTile=512 tiling for hc.up + mix_reduce_and_inject!
        // scratch_up_sub = 8 MiB stays 100% in Thor's 24 MiB L2 -> eliminates 5.12 GB DRAM traffic across 80 HC4s!
        constexpr int kUpTile = 512;
        for (int t0 = 0; t0 < T; t0 += kUpTile) {
            const int ts = std::min(kUpTile, T - t0);
            m0();
            bool need_sc = dense_linear(
                cublas, hc.up,
                scratch_down + (size_t)t0 * kHCRank,
                scratch_up, ts, fp8_scratch, stream, false, true);
            m1(t_up);
            m0();
            k_hc4_mix_reduce_and_inject<<<ts, 256, 0, stream>>>(
                scratch_xn + (size_t)t0 * kHCDim,
                scratch_up,
                need_sc ? hc.up.row_scale : nullptr,
                inject_w_out ? hc.block_inject : nullptr,
                mixed_out + (size_t)t0 * kHidden,
                inject_w_out ? (inject_w_out + (size_t)t0 * kHC) : nullptr,
                ts);
            m1(t_mix);
        }
    }
    if (do_sp) {
        fprintf(stderr, "[subprof HC4_mix_T%d x80] total=%.2fms | down=%.2f silu=%.2f up=%.2f mix_inj=%.2f\n",
                T, 80*(t_dn+t_si+t_up+t_mix), 80*t_dn, 80*t_si, 80*t_up, 80*t_mix);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
}

void hc4_mix(cublasHandle_t cublas,
             const HC4Weights& hc,
             const __nv_bfloat16* hyper,
             __nv_bfloat16* mixed_out,
             float* inject_w_out,
             __nv_bfloat16* scratch_xn,
             __nv_bfloat16* scratch_down,
             __nv_bfloat16* scratch_up,
             __nv_bfloat16* fp8_scratch,
             int T,
             cudaStream_t stream,
             bool skip_norm) {
    hc4_mix_impl(cublas, hc, hyper, mixed_out, inject_w_out, scratch_xn, scratch_down, scratch_up,
                 fp8_scratch, T, stream, skip_norm, false);
}

// 4x-Parallel Fused [Optional Ablate Subspace] + HC4 inject_add + NEXT hc_norm(1+w) (+ optional L2-hot FP16 mirror!)
// Grid = (T * 4), Block = 256 -> 3x faster than 1-CTA/token (0.22ms vs 0.66ms across 80 layers)!
__global__ void k_hc4_inject_add_norm_4x(__nv_bfloat16* hyper,                      // [T, 4, 2048]
                                         const __nv_bfloat16* block_out,            // [T, 2048]
                                         const float* inject_w,                     // [T, 4]
                                         const __nv_bfloat16* __restrict__ next_norm, // [4, 2048]
                                         __nv_bfloat16* next_xn,                    // [T, 4, 2048]
                                         __half* next_xn_f16,                       // [T, 4, 2048] or nullptr
                                         const float* __restrict__ abl_u0,          // [2048] or nullptr
                                         const float* __restrict__ abl_u1,          // [2048] or nullptr
                                         float abl_a0,
                                         float abl_a1,
                                         const float* moe_part4 = nullptr,          // [4, 2048] if T==1 fused MoE split4!
                                         const __nv_bfloat16* moe_sh_out = nullptr, // [1, 2048]
                                         const float* moe_sh_gate = nullptr) {      // [1]
    const int row  = blockIdx.x; // t * 4 + s
    const int t    = row >> 2;
    const int s    = row & 3;
    const int tx   = threadIdx.x;
    const int lane = tx & 31, wid = tx >> 5;
    // PDL: prefetch read-only next_norm & ablation vectors BEFORE waiting on predecessor!
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm + (size_t)s * kHidden) + tx);
    float4 a0 = {}, a1 = {}, g0 = {}, g1 = {};
    if (abl_u0 && abl_u1) {
        const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 2;
        const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 2;
        a0 = __ldg(u0p + 0); a1 = __ldg(u0p + 1);
        g0 = __ldg(u1p + 0); g1 = __ldg(u1p + 1);
    }
    pdl_wait();

    const float ws = inject_w[row];

    uint4 bv;
    if (moe_part4) {
        const float4* p0 = reinterpret_cast<const float4*>(moe_part4 + 0 * kHidden);
        const float4* p1 = reinterpret_cast<const float4*>(moe_part4 + 1 * kHidden);
        const float4* p2 = reinterpret_cast<const float4*>(moe_part4 + 2 * kHidden);
        const float4* p3 = reinterpret_cast<const float4*>(moe_part4 + 3 * kHidden);
        float4 c0a = p0[tx*2+0], c0b = p0[tx*2+1];
        float4 c1a = p1[tx*2+0], c1b = p1[tx*2+1];
        float4 c2a = p2[tx*2+0], c2b = p2[tx*2+1];
        float4 c3a = p3[tx*2+0], c3b = p3[tx*2+1];
        float4 r0 = make_float4((c0a.x+c1a.x)+(c2a.x+c3a.x), (c0a.y+c1a.y)+(c2a.y+c3a.y), (c0a.z+c1a.z)+(c2a.z+c3a.z), (c0a.w+c1a.w)+(c2a.w+c3a.w));
        float4 r1 = make_float4((c0b.x+c1b.x)+(c2b.x+c3b.x), (c0b.y+c1b.y)+(c2b.y+c3b.y), (c0b.z+c1b.z)+(c2b.z+c3b.z), (c0b.w+c1b.w)+(c2b.w+c3b.w));
        if (moe_sh_out && moe_sh_gate) {
            const float sg = sigmoid_f32(*moe_sh_gate);
            const uint4 sv = reinterpret_cast<const uint4*>(moe_sh_out)[tx];
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
            float2 s0 = __bfloat1622float2(sp[0]), s1 = __bfloat1622float2(sp[1]);
            float2 s2 = __bfloat1622float2(sp[2]), s3 = __bfloat1622float2(sp[3]);
            r0.x = fmaf(sg, s0.x, r0.x); r0.y = fmaf(sg, s0.y, r0.y);
            r0.z = fmaf(sg, s1.x, r0.z); r0.w = fmaf(sg, s1.y, r0.w);
            r1.x = fmaf(sg, s2.x, r1.x); r1.y = fmaf(sg, s2.y, r1.y);
            r1.z = fmaf(sg, s3.x, r1.z); r1.w = fmaf(sg, s3.y, r1.w);
        }
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&bv);
        op[0] = __floats2bfloat162_rn(r0.x, r0.y);
        op[1] = __floats2bfloat162_rn(r0.z, r0.w);
        op[2] = __floats2bfloat162_rn(r1.x, r1.y);
        op[3] = __floats2bfloat162_rn(r1.z, r1.w);
    } else {
        bv = reinterpret_cast<const uint4*>(block_out + (size_t)t * kHidden)[tx];
    }
    const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    float2 b0 = __bfloat1622float2(bp2[0]), b1 = __bfloat1622float2(bp2[1]);
    float2 b2 = __bfloat1622float2(bp2[2]), b3 = __bfloat1622float2(bp2[3]);

    __shared__ float sm[2][8];
    if (abl_u0 && abl_u1) {
        float d0 = fmaf(b0.x, a0.x, fmaf(b0.y, a0.y, fmaf(b1.x, a0.z, fmaf(b1.y, a0.w,
                   fmaf(b2.x, a1.x, fmaf(b2.y, a1.y, fmaf(b3.x, a1.z, b3.y * a1.w)))))));
        float d1 = fmaf(b0.x, g0.x, fmaf(b0.y, g0.y, fmaf(b1.x, g0.z, fmaf(b1.y, g0.w,
                   fmaf(b2.x, g1.x, fmaf(b2.y, g1.y, fmaf(b3.x, g1.z, b3.y * g1.w)))))));
        d0 = warp_reduce_sum(d0);
        d1 = warp_reduce_sum(d1);
        if (lane == 0) { sm[0][wid] = d0; sm[1][wid] = d1; }
        __syncthreads();
        if (wid == 0) {
            float v0 = warp_reduce_sum((lane < 8) ? sm[0][lane] : 0.0f);
            float v1 = warp_reduce_sum((lane < 8) ? sm[1][lane] : 0.0f);
            if (lane == 0) { sm[0][0] = -abl_a0 * v0; sm[1][0] = -abl_a1 * v1; }
        }
        __syncthreads();
        const float c0 = sm[0][0], c1 = sm[1][0];
        __nv_bfloat162 p0 = __floats2bfloat162_rn(fmaf(c1, g0.x, fmaf(c0, a0.x, b0.x)), fmaf(c1, g0.y, fmaf(c0, a0.y, b0.y)));
        __nv_bfloat162 p1 = __floats2bfloat162_rn(fmaf(c1, g0.z, fmaf(c0, a0.z, b1.x)), fmaf(c1, g0.w, fmaf(c0, a0.w, b1.y)));
        __nv_bfloat162 p2 = __floats2bfloat162_rn(fmaf(c1, g1.x, fmaf(c0, a1.x, b2.x)), fmaf(c1, g1.y, fmaf(c0, a1.y, b2.y)));
        __nv_bfloat162 p3 = __floats2bfloat162_rn(fmaf(c1, g1.z, fmaf(c0, a1.z, b3.x)), fmaf(c1, g1.w, fmaf(c0, a1.w, b3.y)));
        b0 = __bfloat1622float2(p0); b1 = __bfloat1622float2(p1);
        b2 = __bfloat1622float2(p2); b3 = __bfloat1622float2(p3);
    }

    uint4* hp = reinterpret_cast<uint4*>(hyper + (size_t)row * kHidden) + tx;
    const uint4 hv = *hp;
    const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 f0 = __bfloat1622float2(hp2[0]), f1 = __bfloat1622float2(hp2[1]);
    float2 f2 = __bfloat1622float2(hp2[2]), f3 = __bfloat1622float2(hp2[3]);

    uint4 new_hv;
    __nv_bfloat162* nhp = reinterpret_cast<__nv_bfloat162*>(&new_hv);
    nhp[0] = __floats2bfloat162_rn(fmaf(b0.x, ws, f0.x), fmaf(b0.y, ws, f0.y));
    nhp[1] = __floats2bfloat162_rn(fmaf(b1.x, ws, f1.x), fmaf(b1.y, ws, f1.y));
    nhp[2] = __floats2bfloat162_rn(fmaf(b2.x, ws, f2.x), fmaf(b2.y, ws, f2.y));
    nhp[3] = __floats2bfloat162_rn(fmaf(b3.x, ws, f3.x), fmaf(b3.y, ws, f3.y));
    *hp = new_hv;

    float2 xf0 = __bfloat1622float2(nhp[0]), xf1 = __bfloat1622float2(nhp[1]);
    float2 xf2 = __bfloat1622float2(nhp[2]), xf3 = __bfloat1622float2(nhp[3]);
    float ss = fmaf(xf0.x, xf0.x, fmaf(xf0.y, xf0.y,
               fmaf(xf1.x, xf1.x, fmaf(xf1.y, xf1.y,
               fmaf(xf2.x, xf2.x, fmaf(xf2.y, xf2.y,
               fmaf(xf3.x, xf3.x, xf3.y * xf3.y)))))));
    ss = warp_reduce_sum(ss);
    if (lane == 0) sm[0][wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < 8) ? sm[0][lane] : 0.0f);
        if (lane == 0) sm[0][0] = rsqrtf(v / (float)kHidden + kRmsEps);
    }
    __syncthreads();
    const float inv = sm[0][0];

    float2 wf0 = __bfloat1622float2(wp2[0]), wf1 = __bfloat1622float2(wp2[1]);
    float2 wf2 = __bfloat1622float2(wp2[2]), wf3 = __bfloat1622float2(wp2[3]);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(xf0.x * inv * (1.0f + wf0.x), xf0.y * inv * (1.0f + wf0.y));
    op[1] = __floats2bfloat162_rn(xf1.x * inv * (1.0f + wf1.x), xf1.y * inv * (1.0f + wf1.y));
    op[2] = __floats2bfloat162_rn(xf2.x * inv * (1.0f + wf2.x), xf2.y * inv * (1.0f + wf2.y));
    op[3] = __floats2bfloat162_rn(xf3.x * inv * (1.0f + wf3.x), xf3.y * inv * (1.0f + wf3.y));
    reinterpret_cast<uint4*>(next_xn + (size_t)row * kHidden)[tx] = ov;
    if (next_xn_f16) {
        reinterpret_cast<uint4*>(next_xn_f16 + (size_t)row * kHidden)[tx] = bf16x8_to_f16x8_clamped(ov);
    }
}

// Fused 1-Pass [Optional Ablate Subspace] + HC4 residual injection + NEXT hc_norm(1+w) + NEXT inject_w[0..3] IN REGISTERS!
// Reads block_out ONCE (instead of 5x!) and eliminates 52 ablate + 80 inject_w launches!
// Grid = (T), Block = 256 (1 uint4 = 8 BF16/thread -> 256 * 8 = 2048 dims!)
__device__ __forceinline__ uint4 hc4_ld_v4_cs_u32(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void hc4_st_v4_cs_u32(void* ptr, const uint4& v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <bool CS_HYPER = false, bool CS_BLOCK_OUT = false>
__global__ void k_hc4_inject_add_norm_and_injw(__nv_bfloat16* __restrict__ hyper,       // [T, 4, 2048]
                                               const __nv_bfloat16* __restrict__ block_out, // [T, 2048]
                                               float* __restrict__ inject_w_inout,      // [T, 4] in:cur, out:next
                                               const __nv_bfloat16* __restrict__ next_norm, // [4, 2048]
                                               const __nv_bfloat16* __restrict__ next_W_inj,// [4, 8192] or nullptr
                                               __nv_bfloat16* __restrict__ next_xn,     // [T, 4, 2048]
                                               const float* __restrict__ abl_u0,        // [2048] or nullptr
                                               const float* __restrict__ abl_u1,        // [2048] or nullptr
                                               float abl_a0,
                                               float abl_a1,
                                               const float* __restrict__ block_out_scale = nullptr) {
    const int t    = blockIdx.x;
    const int tx   = threadIdx.x; // 0..255
    const int lane = tx & 31, wid = tx >> 5;

    const float cur_w[4] = {
        __ldg(inject_w_inout + (size_t)t * kHC + 0),
        __ldg(inject_w_inout + (size_t)t * kHC + 1),
        __ldg(inject_w_inout + (size_t)t * kHC + 2),
        __ldg(inject_w_inout + (size_t)t * kHC + 3),
    };

    // Load block_out[t] ONCE for optional abliteration + all 4 streams!
    const uint4 bv = CS_BLOCK_OUT
        ? hc4_ld_v4_cs_u32(reinterpret_cast<const uint4*>(block_out + (size_t)t * kHidden) + tx)
        : __ldg(reinterpret_cast<const uint4*>(block_out + (size_t)t * kHidden) + tx);
    const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    float2 b0 = __bfloat1622float2(bp2[0]), b1 = __bfloat1622float2(bp2[1]);
    float2 b2 = __bfloat1622float2(bp2[2]), b3 = __bfloat1622float2(bp2[3]);
    if (block_out_scale != nullptr) {
        const float4* sp = reinterpret_cast<const float4*>(block_out_scale) + tx * 2;
        const float4 s0 = __ldg(sp + 0), s1 = __ldg(sp + 1);
        b0 = __bfloat1622float2(__floats2bfloat162_rn(b0.x * s0.x, b0.y * s0.y));
        b1 = __bfloat1622float2(__floats2bfloat162_rn(b1.x * s0.z, b1.y * s0.w));
        b2 = __bfloat1622float2(__floats2bfloat162_rn(b2.x * s1.x, b2.y * s1.y));
        b3 = __bfloat1622float2(__floats2bfloat162_rn(b3.x * s1.z, b3.y * s1.w));
    }

    __shared__ float smem[8];
    __shared__ float sm_inj[4][8];

    if (abl_u0 && abl_u1) {
        const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 2;
        const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 2;
        const float4 a0 = __ldg(u0p + 0), a1 = __ldg(u0p + 1);
        const float4 g0 = __ldg(u1p + 0), g1 = __ldg(u1p + 1);
        float d0 = fmaf(b0.x, a0.x, fmaf(b0.y, a0.y, fmaf(b1.x, a0.z, fmaf(b1.y, a0.w,
                   fmaf(b2.x, a1.x, fmaf(b2.y, a1.y, fmaf(b3.x, a1.z, b3.y * a1.w)))))));
        float d1 = fmaf(b0.x, g0.x, fmaf(b0.y, g0.y, fmaf(b1.x, g0.z, fmaf(b1.y, g0.w,
                   fmaf(b2.x, g1.x, fmaf(b2.y, g1.y, fmaf(b3.x, g1.z, b3.y * g1.w)))))));
        d0 = warp_reduce_sum(d0);
        d1 = warp_reduce_sum(d1);
        if (lane == 0) { sm_inj[0][wid] = d0; sm_inj[1][wid] = d1; }
        __syncthreads();
        if (wid == 0) {
            float v0 = warp_reduce_sum((lane < 8) ? sm_inj[0][lane] : 0.0f);
            float v1 = warp_reduce_sum((lane < 8) ? sm_inj[1][lane] : 0.0f);
            if (lane == 0) { sm_inj[0][0] = -abl_a0 * v0; sm_inj[1][0] = -abl_a1 * v1; }
        }
        __syncthreads();
        const float c0 = sm_inj[0][0], c1 = sm_inj[1][0];
        __nv_bfloat162 p0 = __floats2bfloat162_rn(fmaf(c1, g0.x, fmaf(c0, a0.x, b0.x)), fmaf(c1, g0.y, fmaf(c0, a0.y, b0.y)));
        __nv_bfloat162 p1 = __floats2bfloat162_rn(fmaf(c1, g0.z, fmaf(c0, a0.z, b1.x)), fmaf(c1, g0.w, fmaf(c0, a0.w, b1.y)));
        __nv_bfloat162 p2 = __floats2bfloat162_rn(fmaf(c1, g1.x, fmaf(c0, a1.x, b2.x)), fmaf(c1, g1.y, fmaf(c0, a1.y, b2.y)));
        __nv_bfloat162 p3 = __floats2bfloat162_rn(fmaf(c1, g1.z, fmaf(c0, a1.z, b3.x)), fmaf(c1, g1.w, fmaf(c0, a1.w, b3.y)));
        b0 = __bfloat1622float2(p0); b1 = __bfloat1622float2(p1);
        b2 = __bfloat1622float2(p2); b3 = __bfloat1622float2(p3);
    }

    float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool do_inj = (next_W_inj != nullptr);

    __nv_bfloat16* hy_t = hyper   + (size_t)t * kHCDim;
    __nv_bfloat16* xn_t = next_xn + (size_t)t * kHCDim;

#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const float ws = cur_w[s];
        uint4* hp = reinterpret_cast<uint4*>(hy_t + s * kHidden) + tx;
        const uint4 hv = CS_HYPER ? hc4_ld_v4_cs_u32(hp) : *hp;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm + (size_t)s * kHidden) + tx);
        const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 f0 = __bfloat1622float2(hp2[0]), f1 = __bfloat1622float2(hp2[1]);
        float2 f2 = __bfloat1622float2(hp2[2]), f3 = __bfloat1622float2(hp2[3]);

        uint4 new_hv;
        __nv_bfloat162* nhp = reinterpret_cast<__nv_bfloat162*>(&new_hv);
        nhp[0] = __floats2bfloat162_rn(fmaf(b0.x, ws, f0.x), fmaf(b0.y, ws, f0.y));
        nhp[1] = __floats2bfloat162_rn(fmaf(b1.x, ws, f1.x), fmaf(b1.y, ws, f1.y));
        nhp[2] = __floats2bfloat162_rn(fmaf(b2.x, ws, f2.x), fmaf(b2.y, ws, f2.y));
        nhp[3] = __floats2bfloat162_rn(fmaf(b3.x, ws, f3.x), fmaf(b3.y, ws, f3.y));
        if constexpr (CS_HYPER) hc4_st_v4_cs_u32(hp, new_hv);
        else                    *hp = new_hv;

        float2 xf0 = __bfloat1622float2(nhp[0]), xf1 = __bfloat1622float2(nhp[1]);
        float2 xf2 = __bfloat1622float2(nhp[2]), xf3 = __bfloat1622float2(nhp[3]);
        float ss = fmaf(xf0.x, xf0.x, fmaf(xf0.y, xf0.y,
                   fmaf(xf1.x, xf1.x, fmaf(xf1.y, xf1.y,
                   fmaf(xf2.x, xf2.x, fmaf(xf2.y, xf2.y,
                   fmaf(xf3.x, xf3.x, xf3.y * xf3.y)))))));
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) smem[0] = rsqrtf(v / (float)kHidden + kRmsEps);
        }
        __syncthreads();
        const float inv = smem[0];

        float2 wf0 = __bfloat1622float2(wp2[0]), wf1 = __bfloat1622float2(wp2[1]);
        float2 wf2 = __bfloat1622float2(wp2[2]), wf3 = __bfloat1622float2(wp2[3]);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        op[0] = __floats2bfloat162_rn(xf0.x * inv * (1.0f + wf0.x), xf0.y * inv * (1.0f + wf0.y));
        op[1] = __floats2bfloat162_rn(xf1.x * inv * (1.0f + wf1.x), xf1.y * inv * (1.0f + wf1.y));
        op[2] = __floats2bfloat162_rn(xf2.x * inv * (1.0f + wf2.x), xf2.y * inv * (1.0f + wf2.y));
        op[3] = __floats2bfloat162_rn(xf3.x * inv * (1.0f + wf3.x), xf3.y * inv * (1.0f + wf3.y));
        reinterpret_cast<uint4*>(xn_t + s * kHidden)[tx] = ov;

        if (do_inj) {
            float2 x0 = __bfloat1622float2(op[0]), x1 = __bfloat1622float2(op[1]);
            float2 x2 = __bfloat1622float2(op[2]), x3 = __bfloat1622float2(op[3]);
            const int vec_idx = (s * kHidden >> 3) + tx;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint4 iv = __ldg(reinterpret_cast<const uint4*>(next_W_inj + (size_t)k * kHCDim) + vec_idx);
                const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&iv);
                float2 w0 = __bfloat1622float2(ip[0]), w1 = __bfloat1622float2(ip[1]);
                float2 w2 = __bfloat1622float2(ip[2]), w3 = __bfloat1622float2(ip[3]);
                inj[k] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y,
                         fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
                         fmaf(x2.x, w2.x, fmaf(x2.y, w2.y,
                         fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, inj[k]))))))));
            }
        }
    }

    if (do_inj) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v = warp_reduce_sum(inj[k]);
            if (lane == 0) sm_inj[k][wid] = v;
        }
        __syncthreads();
        if (wid == 0 && lane < 32) {
            int k = lane >> 3;
            int w = lane & 7;
            float v = sm_inj[k][w];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (w == 0) {
                inject_w_inout[(size_t)t * kHC + k] = 2.0f * sigmoid_f32(v * 0.25f);
            }
        }
    }
}

// 4-Stream Batched MLP + 3-Barrier (down from 9!) + Streaming CS on dead block_out & hyper!
// Issues ALL 4 stream hyper loads & stores before ONE single 4-stream parallel RMSNorm reduction!
// Wave-10: Zero-spill FROM_MOE fuses k_moe_gather_combine_shared_v8 directly into 256t uint4 (-2.55 GB DRAM/8K, 0 spills!)
// 100% 0-ULP bit-exact with k_hc4_inject_add_norm_and_injw!
// Wave-13C: 100% 0-ULP Bit-Exact IEEE-754 RNE FP32 -> BF16 on INT32 ALU (all finite floats, signed & unsigned!)
__device__ __forceinline__ __nv_bfloat162 hc4_f32x2_to_bf162_alu(float a, float b) {
    const uint32_t ua = __float_as_uint(a);
    const uint32_t ub = __float_as_uint(b);
    const uint32_t ra = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
    const uint32_t rb = (ub + 0x7FFFu + ((ub >> 16) & 1u)) & 0xFFFF0000u;
    const uint32_t packed = ra | rb;
    return *reinterpret_cast<const __nv_bfloat162*>(&packed);
}

__device__ __forceinline__ uint16_t hc4_inj_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
    return out;
#else
    (void)a; (void)b; return 0;
#endif
}

template <bool CS_HYPER = true, bool CS_BLOCK_OUT = true, bool DO_INJ = true, bool FROM_MOE = false, bool USE_ALU_BF16 = false, int OUT_FP8 = 0>
__global__ void k_hc4_inject_add_norm_and_injw_batched(__nv_bfloat16* __restrict__ hyper,       // [T, 4, 2048]
                                                       const __nv_bfloat16* __restrict__ block_out, // [T, 2048]
                                                       float* __restrict__ inject_w_inout,      // [T, 4] in:cur, out:next
                                                       const __nv_bfloat16* __restrict__ next_norm, // [4, 2048]
                                                       const __nv_bfloat16* __restrict__ next_W_inj,// [4, 8192] or nullptr
                                                       __nv_bfloat16* __restrict__ next_xn,     // [T, 4, 2048]
                                                       const float* __restrict__ abl_u0,        // [2048] or nullptr
                                                       const float* __restrict__ abl_u1,        // [2048] or nullptr
                                                       float abl_a0,
                                                       float abl_a1,
                                                       const float* __restrict__ block_out_scale = nullptr,
                                                       MoePrefillCombineSrc moe_src = {},
                                                       int moe_t0 = 0,
                                                       uint8_t* __restrict__ next_xn_fp8 = nullptr,
                                                       float* __restrict__ next_xn_xsc = nullptr,
                                                       const float* __restrict__ block_tok_scale = nullptr) {
    const int t    = blockIdx.x;
    const int tx   = threadIdx.x; // 0..255
    const int lane = tx & 31, wid = tx >> 5;

    const float cur_w[4] = {
        __ldg(inject_w_inout + (size_t)t * kHC + 0),
        __ldg(inject_w_inout + (size_t)t * kHC + 1),
        __ldg(inject_w_inout + (size_t)t * kHC + 2),
        __ldg(inject_w_inout + (size_t)t * kHC + 3),
    };

    float2 b0, b1, b2, b3;
    if constexpr (FROM_MOE) {
        const int gt = moe_t0 + t;
        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int   act_rows[kTopK];
        float weights[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            const int idx = gt * kTopK + k;
            const int e   = __ldg(moe_src.topk_ids + idx);
            weights[k]    = __ldg(moe_src.topk_w + idx) * __ldg(moe_src.down_s2 + e);
            act_rows[k]   = __ldg(moe_src.pair_to_sorted + idx);
        }
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            uint4 dv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                dv[u] = hc4_ld_v4_cs_u32(reinterpret_cast<const uint4*>(moe_src.dn_out + (size_t)act_rows[grp * 4 + u] * kHidden) + tx);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float w = weights[grp * 4 + u];
                const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv[u]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 df = __bfloat1622float2(dp[j]);
                    a[j * 2 + 0] = fmaf(df.x, w, a[j * 2 + 0]);
                    a[j * 2 + 1] = fmaf(df.y, w, a[j * 2 + 1]);
                }
            }
        }
        if (moe_src.sh_out && moe_src.sh_gate_raw) {
            const float sg = sigmoid_f32(__ldg(moe_src.sh_gate_raw + gt));
            const uint4 sv = hc4_ld_v4_cs_u32(reinterpret_cast<const uint4*>(moe_src.sh_out + (size_t)gt * kHidden) + tx);
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 sf = __bfloat1622float2(sp[j]);
                a[j * 2 + 0] = fmaf(sg, sf.x, a[j * 2 + 0]);
                a[j * 2 + 1] = fmaf(sg, sf.y, a[j * 2 + 1]);
            }
        }
        b0 = __bfloat1622float2(__floats2bfloat162_rn(a[0], a[1]));
        b1 = __bfloat1622float2(__floats2bfloat162_rn(a[2], a[3]));
        if constexpr (USE_ALU_BF16) {
            b2 = __bfloat1622float2(hc4_f32x2_to_bf162_alu(a[4], a[5]));
            b3 = __bfloat1622float2(hc4_f32x2_to_bf162_alu(a[6], a[7]));
        } else {
            b2 = __bfloat1622float2(__floats2bfloat162_rn(a[4], a[5]));
            b3 = __bfloat1622float2(__floats2bfloat162_rn(a[6], a[7]));
        }
    } else {
        const uint4 bv = CS_BLOCK_OUT
            ? hc4_ld_v4_cs_u32(reinterpret_cast<const uint4*>(block_out + (size_t)t * kHidden) + tx)
            : __ldg(reinterpret_cast<const uint4*>(block_out + (size_t)t * kHidden) + tx);
        const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        b0 = __bfloat1622float2(bp2[0]); b1 = __bfloat1622float2(bp2[1]);
        b2 = __bfloat1622float2(bp2[2]); b3 = __bfloat1622float2(bp2[3]);
        if (block_out_scale != nullptr || block_tok_scale != nullptr) {
            const float tsc = block_tok_scale ? __ldg(block_tok_scale + t) : 1.0f;
            if (block_out_scale != nullptr) {
                const float4* sp = reinterpret_cast<const float4*>(block_out_scale) + tx * 2;
                const float4 s0 = __ldg(sp + 0), s1 = __ldg(sp + 1);
                b0 = __bfloat1622float2(__floats2bfloat162_rn(b0.x * (s0.x * tsc), b0.y * (s0.y * tsc)));
                b1 = __bfloat1622float2(__floats2bfloat162_rn(b1.x * (s0.z * tsc), b1.y * (s0.w * tsc)));
                if constexpr (USE_ALU_BF16) {
                    b2 = __bfloat1622float2(hc4_f32x2_to_bf162_alu(b2.x * (s1.x * tsc), b2.y * (s1.y * tsc)));
                    b3 = __bfloat1622float2(hc4_f32x2_to_bf162_alu(b3.x * (s1.z * tsc), b3.y * (s1.w * tsc)));
                } else {
                    b2 = __bfloat1622float2(__floats2bfloat162_rn(b2.x * (s1.x * tsc), b2.y * (s1.y * tsc)));
                    b3 = __bfloat1622float2(__floats2bfloat162_rn(b3.x * (s1.z * tsc), b3.y * (s1.w * tsc)));
                }
            } else {
                b0 = __bfloat1622float2(__floats2bfloat162_rn(b0.x * tsc, b0.y * tsc));
                b1 = __bfloat1622float2(__floats2bfloat162_rn(b1.x * tsc, b1.y * tsc));
                if constexpr (USE_ALU_BF16) {
                    b2 = __bfloat1622float2(hc4_f32x2_to_bf162_alu(b2.x * tsc, b2.y * tsc));
                    b3 = __bfloat1622float2(hc4_f32x2_to_bf162_alu(b3.x * tsc, b3.y * tsc));
                } else {
                    b2 = __bfloat1622float2(__floats2bfloat162_rn(b2.x * tsc, b2.y * tsc));
                    b3 = __bfloat1622float2(__floats2bfloat162_rn(b3.x * tsc, b3.y * tsc));
                }
            }
        }
    }

    __shared__ float sm_inv[4];
    __shared__ float sm_red[4][8];

    if (abl_u0 && abl_u1) {
        const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 2;
        const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 2;
        const float4 a0 = __ldg(u0p + 0), a1 = __ldg(u0p + 1);
        const float4 g0 = __ldg(u1p + 0), g1 = __ldg(u1p + 1);
        float d0 = fmaf(b0.x, a0.x, fmaf(b0.y, a0.y, fmaf(b1.x, a0.z, fmaf(b1.y, a0.w,
                   fmaf(b2.x, a1.x, fmaf(b2.y, a1.y, fmaf(b3.x, a1.z, b3.y * a1.w)))))));
        float d1 = fmaf(b0.x, g0.x, fmaf(b0.y, g0.y, fmaf(b1.x, g0.z, fmaf(b1.y, g0.w,
                   fmaf(b2.x, g1.x, fmaf(b2.y, g1.y, fmaf(b3.x, g1.z, b3.y * g1.w)))))));
        d0 = warp_reduce_sum(d0);
        d1 = warp_reduce_sum(d1);
        if (lane == 0) { sm_red[0][wid] = d0; sm_red[1][wid] = d1; }
        __syncthreads();
        if (wid == 0) {
            float v0 = warp_reduce_sum((lane < 8) ? sm_red[0][lane] : 0.0f);
            float v1 = warp_reduce_sum((lane < 8) ? sm_red[1][lane] : 0.0f);
            if (lane == 0) { sm_red[0][0] = -abl_a0 * v0; sm_red[1][0] = -abl_a1 * v1; }
        }
        __syncthreads();
        const float c0 = sm_red[0][0], c1 = sm_red[1][0];
        __nv_bfloat162 p0 = __floats2bfloat162_rn(fmaf(c1, g0.x, fmaf(c0, a0.x, b0.x)), fmaf(c1, g0.y, fmaf(c0, a0.y, b0.y)));
        __nv_bfloat162 p1 = __floats2bfloat162_rn(fmaf(c1, g0.z, fmaf(c0, a0.z, b1.x)), fmaf(c1, g0.w, fmaf(c0, a0.w, b1.y)));
        __nv_bfloat162 p2 = __floats2bfloat162_rn(fmaf(c1, g1.x, fmaf(c0, a1.x, b2.x)), fmaf(c1, g1.y, fmaf(c0, a1.y, b2.y)));
        __nv_bfloat162 p3 = __floats2bfloat162_rn(fmaf(c1, g1.z, fmaf(c0, a1.z, b3.x)), fmaf(c1, g1.w, fmaf(c0, a1.w, b3.y)));
        b0 = __bfloat1622float2(p0); b1 = __bfloat1622float2(p1);
        b2 = __bfloat1622float2(p2); b3 = __bfloat1622float2(p3);
    }

    __nv_bfloat16* hy_t = hyper   + (size_t)t * kHCDim;
    __nv_bfloat16* xn_t = next_xn + (size_t)t * kHCDim;

    // Pass 1: Issue ALL 4 hyper loads concurrently (4x DRAM MLP!) -> inject_add -> store hyper -> accumulate ss[0..3]!
    uint4 nhv[4];
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const uint4* hp = reinterpret_cast<const uint4*>(hy_t + s * kHidden) + tx;
        nhv[s] = CS_HYPER ? hc4_ld_v4_cs_u32(hp) : *hp;
    }
    float ss[4];
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const float ws = cur_w[s];
        uint4* hp = reinterpret_cast<uint4*>(hy_t + s * kHidden) + tx;
        const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&nhv[s]);
        float2 f0 = __bfloat1622float2(hp2[0]), f1 = __bfloat1622float2(hp2[1]);
        float2 f2 = __bfloat1622float2(hp2[2]), f3 = __bfloat1622float2(hp2[3]);

        __nv_bfloat162* nhp = reinterpret_cast<__nv_bfloat162*>(&nhv[s]);
        nhp[0] = __floats2bfloat162_rn(fmaf(b0.x, ws, f0.x), fmaf(b0.y, ws, f0.y));
        nhp[1] = __floats2bfloat162_rn(fmaf(b1.x, ws, f1.x), fmaf(b1.y, ws, f1.y));
        if constexpr (USE_ALU_BF16) {
            nhp[2] = hc4_f32x2_to_bf162_alu(fmaf(b2.x, ws, f2.x), fmaf(b2.y, ws, f2.y));
            nhp[3] = hc4_f32x2_to_bf162_alu(fmaf(b3.x, ws, f3.x), fmaf(b3.y, ws, f3.y));
        } else {
            nhp[2] = __floats2bfloat162_rn(fmaf(b2.x, ws, f2.x), fmaf(b2.y, ws, f2.y));
            nhp[3] = __floats2bfloat162_rn(fmaf(b3.x, ws, f3.x), fmaf(b3.y, ws, f3.y));
        }
        if constexpr (CS_HYPER) hc4_st_v4_cs_u32(hp, nhv[s]);
        else                    *hp = nhv[s];

        float2 xf0 = __bfloat1622float2(nhp[0]), xf1 = __bfloat1622float2(nhp[1]);
        float2 xf2 = __bfloat1622float2(nhp[2]), xf3 = __bfloat1622float2(nhp[3]);
        ss[s] = fmaf(xf0.x, xf0.x, fmaf(xf0.y, xf0.y,
                fmaf(xf1.x, xf1.x, fmaf(xf1.y, xf1.y,
                fmaf(xf2.x, xf2.x, fmaf(xf2.y, xf2.y,
                fmaf(xf3.x, xf3.x, xf3.y * xf3.y)))))));
    }
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        ss[s] = warp_reduce_sum(ss[s]);
    }
    if (lane == 0) {
        sm_red[0][wid] = ss[0];
        sm_red[1][wid] = ss[1];
        sm_red[2][wid] = ss[2];
        sm_red[3][wid] = ss[3];
    }
    __syncthreads();
    if (wid == 0 && lane < 32) {
        const int s = lane >> 3;
        const int w = lane & 7;
        float v = sm_red[s][w];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (w == 0) sm_inv[s] = rsqrtf(v / (float)kHidden + kRmsEps);
    }
    __syncthreads();

    // Pass 2: Normalize all 4 streams -> cached store next_xn (hot in L2!) + next W_inj dot products + optional FP8 quant!
    __shared__ float sm_amax[8];
    float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float my_amax = 0.0f;
    const bool do_inj = DO_INJ && (next_W_inj != nullptr);
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const float inv = sm_inv[s];
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm + (size_t)s * kHidden) + tx);
        const __nv_bfloat162* nhp = reinterpret_cast<const __nv_bfloat162*>(&nhv[s]);
        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 xf0 = __bfloat1622float2(nhp[0]), xf1 = __bfloat1622float2(nhp[1]);
        float2 xf2 = __bfloat1622float2(nhp[2]), xf3 = __bfloat1622float2(nhp[3]);
        float2 wf0 = __bfloat1622float2(wp2[0]), wf1 = __bfloat1622float2(wp2[1]);
        float2 wf2 = __bfloat1622float2(wp2[2]), wf3 = __bfloat1622float2(wp2[3]);

        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        op[0] = __floats2bfloat162_rn(xf0.x * inv * (1.0f + wf0.x), xf0.y * inv * (1.0f + wf0.y));
        op[1] = __floats2bfloat162_rn(xf1.x * inv * (1.0f + wf1.x), xf1.y * inv * (1.0f + wf1.y));
        if constexpr (USE_ALU_BF16) {
            op[2] = hc4_f32x2_to_bf162_alu(xf2.x * inv * (1.0f + wf2.x), xf2.y * inv * (1.0f + wf2.y));
            op[3] = hc4_f32x2_to_bf162_alu(xf3.x * inv * (1.0f + wf3.x), xf3.y * inv * (1.0f + wf3.y));
        } else {
            op[2] = __floats2bfloat162_rn(xf2.x * inv * (1.0f + wf2.x), xf2.y * inv * (1.0f + wf2.y));
            op[3] = __floats2bfloat162_rn(xf3.x * inv * (1.0f + wf3.x), xf3.y * inv * (1.0f + wf3.y));
        }
        reinterpret_cast<uint4*>(xn_t + s * kHidden)[tx] = ov;

        if constexpr (DO_INJ || (OUT_FP8 > 0)) {
            if (do_inj || (OUT_FP8 > 0)) {
                float2 x0 = __bfloat1622float2(op[0]), x1 = __bfloat1622float2(op[1]);
                float2 x2 = __bfloat1622float2(op[2]), x3 = __bfloat1622float2(op[3]);
                if constexpr (OUT_FP8 > 0) {
                    my_amax = fmaxf(my_amax,
                                    fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x1.x), fabsf(x1.y))),
                                          fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x3.x), fabsf(x3.y)))));
                }
                if constexpr (DO_INJ) {
                    if (do_inj) {
                        const int vec_idx = (s * kHidden >> 3) + tx;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            uint4 iv = __ldg(reinterpret_cast<const uint4*>(next_W_inj + (size_t)k * kHCDim) + vec_idx);
                            const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&iv);
                            float2 w0 = __bfloat1622float2(ip[0]), w1 = __bfloat1622float2(ip[1]);
                            float2 w2 = __bfloat1622float2(ip[2]), w3 = __bfloat1622float2(ip[3]);
                            inj[k] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y,
                                     fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
                                     fmaf(x2.x, w2.x, fmaf(x2.y, w2.y,
                                     fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, inj[k]))))))));
                        }
                    }
                }
            }
        }
    }

    if constexpr (DO_INJ || (OUT_FP8 > 0)) {
        if constexpr (DO_INJ) {
            if (do_inj) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float v = warp_reduce_sum(inj[k]);
                    if (lane == 0) sm_red[k][wid] = v;
                }
            }
        }
        if constexpr (OUT_FP8 > 0) {
            float am = warp_reduce_max(my_amax);
            if (lane == 0) sm_amax[wid] = am;
        }
        if (do_inj || (OUT_FP8 > 0)) {
            __syncthreads();
            if (wid == 0) {
                if constexpr (DO_INJ) {
                    if (do_inj && lane < 32) {
                        int k = lane >> 3;
                        int w = lane & 7;
                        float v = sm_red[k][w];
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 2);
                        v += __shfl_xor_sync(0xffffffffu, v, 1);
                        if (w == 0) {
                            inject_w_inout[(size_t)t * kHC + k] = 2.0f * sigmoid_f32(v * 0.25f);
                        }
                    }
                }
                if constexpr (OUT_FP8 > 0) {
                    float am = (lane < 8) ? sm_amax[lane] : 0.0f;
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    if (lane == 0) {
                        next_xn_xsc[t] = (am > 1e-12f) ? (am / 448.0f) : 0.0f;
                        if constexpr (OUT_FP8 == 1) sm_inv[0] = (am > 1e-12f) ? (448.0f / am) : 0.0f;
                    }
                }
            }
        }
    }
    if constexpr (OUT_FP8 == 1) {
        __syncthreads();
        const float inv_xsc = sm_inv[0];
        uint8_t* xfp_t = next_xn_fp8 + (size_t)t * kHCDim;
#pragma unroll
        for (int s = 0; s < kHC; ++s) {
            const uint4 ov_l1 = reinterpret_cast<const uint4*>(xn_t + s * kHidden)[tx];
            const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ov_l1);
            float2 x0 = __bfloat1622float2(op[0]), x1 = __bfloat1622float2(op[1]);
            float2 x2 = __bfloat1622float2(op[2]), x3 = __bfloat1622float2(op[3]);
            const uint16_t p0 = hc4_inj_f32x2_to_e4m3x2(x0.x * inv_xsc, x0.y * inv_xsc);
            const uint16_t p1 = hc4_inj_f32x2_to_e4m3x2(x1.x * inv_xsc, x1.y * inv_xsc);
            const uint16_t p2 = hc4_inj_f32x2_to_e4m3x2(x2.x * inv_xsc, x2.y * inv_xsc);
            const uint16_t p3 = hc4_inj_f32x2_to_e4m3x2(x3.x * inv_xsc, x3.y * inv_xsc);
            reinterpret_cast<uint2*>(xfp_t + s * kHidden)[tx] =
                make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
        }
    }
}

// Wave-27S: N-Token-per-CTA Single-Stream-Outer HC4 Inject-Add + RMSNorm + W_inj (0-Spill! BOTH GDN/QSA & Fused MoE!)
//   - Cuts next_norm (16 KiB), next_W_inj (64 KiB!), block_out_scale & abl L2 reads by NTx!
//   - Loads next_W_inj[k][s] ONE k at a time into 4 regs -> ZERO stack spills!
//   - 100% 0-ULP BIT-EXACT (identical FP32 FMA order, BF16 rounding, rsqrtf & sigmoid_f32)!
template <bool CS_HYPER = true, bool CS_BLOCK_OUT = true, bool DO_INJ = true, bool FROM_MOE = false, int NT = 4>
__global__ void __launch_bounds__(256, NT == 2 ? 4 : 3)
k_hc4_inject_add_norm_and_injw_t4(__nv_bfloat16* __restrict__ hyper,       // [T, 4, 2048]
                                  const __nv_bfloat16* __restrict__ block_out, // [T, 2048]
                                  float* __restrict__ inject_w_inout,      // [T, 4]
                                  const __nv_bfloat16* __restrict__ next_norm, // [4, 2048]
                                  const __nv_bfloat16* __restrict__ next_W_inj,// [4, 8192] or nullptr
                                  __nv_bfloat16* __restrict__ next_xn,     // [T, 4, 2048]
                                  const float* __restrict__ abl_u0,        // [2048] or nullptr
                                  const float* __restrict__ abl_u1,        // [2048] or nullptr
                                  float abl_a0,
                                  float abl_a1,
                                  const float* __restrict__ block_out_scale,
                                  int ts,
                                  MoePrefillCombineSrc moe_src = {},
                                  int moe_t0 = 0,
                                  const float* __restrict__ block_tok_scale = nullptr) {
    const int t0   = (int)blockIdx.x * NT;
    const int cnt  = min(NT, ts - t0);
    if (cnt <= 0) return;
    const int tx   = threadIdx.x; // 0..255
    const int lane = tx & 31, wid = tx >> 5;

    __shared__ float sm_cw[NT][4];
    __shared__ float sm_inv[NT];
    __shared__ float sm_red[NT * 4][8];
    if (tx < NT * 4) {
        const int tt = tx >> 2;
        const int s  = tx & 3;
        sm_cw[tt][s] = (tt < cnt) ? __ldg(inject_w_inout + (size_t)(t0 + tt) * kHC + s) : 0.0f;
    }

    uint4 b_bf16[NT];
    if constexpr (FROM_MOE) {
        const bool has_sh = (moe_src.sh_out != nullptr && moe_src.sh_gate_raw != nullptr);
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            if (tt < cnt) {
                const int gt = moe_t0 + t0 + tt;
                float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                int   act_rows[kTopK];
                float weights[kTopK];
#pragma unroll
                for (int k = 0; k < kTopK; ++k) {
                    const int idx = gt * kTopK + k;
                    const int e   = __ldg(moe_src.topk_ids + idx);
                    weights[k]    = __ldg(moe_src.topk_w + idx) * __ldg(moe_src.down_s2 + e);
                    act_rows[k]   = __ldg(moe_src.pair_to_sorted + idx);
                }
#pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    uint4 dv[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        dv[u] = hc4_ld_v4_cs_u32(reinterpret_cast<const uint4*>(moe_src.dn_out + (size_t)act_rows[grp * 4 + u] * kHidden) + tx);
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float w = weights[grp * 4 + u];
                        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv[u]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 df = __bfloat1622float2(dp[j]);
                            a[j * 2 + 0] = fmaf(df.x, w, a[j * 2 + 0]);
                            a[j * 2 + 1] = fmaf(df.y, w, a[j * 2 + 1]);
                        }
                    }
                }
                if (has_sh) {
                    const float sg = sigmoid_f32(__ldg(moe_src.sh_gate_raw + gt));
                    const uint4 sv = hc4_ld_v4_cs_u32(reinterpret_cast<const uint4*>(moe_src.sh_out + (size_t)gt * kHidden) + tx);
                    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 sf = __bfloat1622float2(sp[j]);
                        a[j * 2 + 0] = fmaf(sg, sf.x, a[j * 2 + 0]);
                        a[j * 2 + 1] = fmaf(sg, sf.y, a[j * 2 + 1]);
                    }
                }
                __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&b_bf16[tt]);
                bp[0] = __floats2bfloat162_rn(a[0], a[1]);
                bp[1] = __floats2bfloat162_rn(a[2], a[3]);
                bp[2] = __floats2bfloat162_rn(a[4], a[5]);
                bp[3] = __floats2bfloat162_rn(a[6], a[7]);
            } else {
                b_bf16[tt] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            if (tt < cnt) {
                const uint4* bp = reinterpret_cast<const uint4*>(block_out + (size_t)(t0 + tt) * kHidden) + tx;
                b_bf16[tt] = CS_BLOCK_OUT ? hc4_ld_v4_cs_u32(bp) : __ldg(bp);
            } else {
                b_bf16[tt] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (block_out_scale != nullptr || block_tok_scale != nullptr) {
            float4 s0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f), s1 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            if (block_out_scale != nullptr) {
                const float4* sp = reinterpret_cast<const float4*>(block_out_scale) + tx * 2;
                s0 = __ldg(sp + 0);
                s1 = __ldg(sp + 1);
            }
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                if (tt < cnt) {
                    const float tsc = block_tok_scale ? __ldg(block_tok_scale + t0 + tt) : 1.0f;
                    __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&b_bf16[tt]);
                    const float2 f0 = __bfloat1622float2(bp[0]), f1 = __bfloat1622float2(bp[1]);
                    const float2 f2 = __bfloat1622float2(bp[2]), f3 = __bfloat1622float2(bp[3]);
                    if (block_out_scale != nullptr) {
                        bp[0] = __floats2bfloat162_rn(f0.x * (s0.x * tsc), f0.y * (s0.y * tsc));
                        bp[1] = __floats2bfloat162_rn(f1.x * (s0.z * tsc), f1.y * (s0.w * tsc));
                        bp[2] = __floats2bfloat162_rn(f2.x * (s1.x * tsc), f2.y * (s1.y * tsc));
                        bp[3] = __floats2bfloat162_rn(f3.x * (s1.z * tsc), f3.y * (s1.w * tsc));
                    } else {
                        bp[0] = __floats2bfloat162_rn(f0.x * tsc, f0.y * tsc);
                        bp[1] = __floats2bfloat162_rn(f1.x * tsc, f1.y * tsc);
                        bp[2] = __floats2bfloat162_rn(f2.x * tsc, f2.y * tsc);
                        bp[3] = __floats2bfloat162_rn(f3.x * tsc, f3.y * tsc);
                    }
                }
            }
        }
    }

    if (abl_u0 && abl_u1) {
        const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 2;
        const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 2;
        const float4 a0 = __ldg(u0p + 0), a1 = __ldg(u0p + 1);
        const float4 g0 = __ldg(u1p + 0), g1 = __ldg(u1p + 1);
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            float d0 = 0.0f, d1 = 0.0f;
            if (tt < cnt) {
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b_bf16[tt]);
                const float2 b0 = __bfloat1622float2(bp[0]), b1 = __bfloat1622float2(bp[1]);
                const float2 b2 = __bfloat1622float2(bp[2]), b3 = __bfloat1622float2(bp[3]);
                d0 = fmaf(b0.x, a0.x, fmaf(b0.y, a0.y, fmaf(b1.x, a0.z, fmaf(b1.y, a0.w,
                     fmaf(b2.x, a1.x, fmaf(b2.y, a1.y, fmaf(b3.x, a1.z, b3.y * a1.w)))))));
                d1 = fmaf(b0.x, g0.x, fmaf(b0.y, g0.y, fmaf(b1.x, g0.z, fmaf(b1.y, g0.w,
                     fmaf(b2.x, g1.x, fmaf(b2.y, g1.y, fmaf(b3.x, g1.z, b3.y * g1.w)))))));
            }
            d0 = warp_reduce_sum(d0);
            d1 = warp_reduce_sum(d1);
            if (lane == 0) {
                sm_red[tt * 2 + 0][wid] = d0;
                sm_red[tt * 2 + 1][wid] = d1;
            }
        }
        __syncthreads();
        if (wid < (NT >> 1)) {
            const int idx = wid * 4 + (lane >> 3);
            const int w   = lane & 7;
            float v = sm_red[idx][w];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (w == 0) sm_red[idx][0] = ((idx & 1) == 0 ? -abl_a0 : -abl_a1) * v;
        }
        __syncthreads();
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            if (tt < cnt) {
                const float c0 = sm_red[tt * 2 + 0][0], c1 = sm_red[tt * 2 + 1][0];
                __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&b_bf16[tt]);
                const float2 b0 = __bfloat1622float2(bp[0]), b1 = __bfloat1622float2(bp[1]);
                const float2 b2 = __bfloat1622float2(bp[2]), b3 = __bfloat1622float2(bp[3]);
                bp[0] = __floats2bfloat162_rn(fmaf(c1, g0.x, fmaf(c0, a0.x, b0.x)), fmaf(c1, g0.y, fmaf(c0, a0.y, b0.y)));
                bp[1] = __floats2bfloat162_rn(fmaf(c1, g0.z, fmaf(c0, a0.z, b1.x)), fmaf(c1, g0.w, fmaf(c0, a0.w, b1.y)));
                bp[2] = __floats2bfloat162_rn(fmaf(c1, g1.x, fmaf(c0, a1.x, b2.x)), fmaf(c1, g1.y, fmaf(c0, a1.y, b2.y)));
                bp[3] = __floats2bfloat162_rn(fmaf(c1, g1.z, fmaf(c0, a1.z, b3.x)), fmaf(c1, g1.w, fmaf(c0, a1.w, b3.y)));
            }
        }
    } else {
        __syncthreads();
    }

    float inj[NT][4];
    const bool do_inj = DO_INJ && (next_W_inj != nullptr);
    if constexpr (DO_INJ) {
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
            for (int k = 0; k < 4; ++k) inj[tt][k] = 0.0f;
        }
    }

    // Outer loop over stream s = 0..3: loads next_norm[s] + next_W_inj[k][s] ONCE for ALL NT tokens (ZERO spills!)
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        uint4 nhv[NT];
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            if (tt < cnt) {
                const uint4* hp = reinterpret_cast<const uint4*>(hyper + (size_t)(t0 + tt) * kHCDim + s * kHidden) + tx;
                nhv[tt] = CS_HYPER ? hc4_ld_v4_cs_u32(hp) : *hp;
            }
        }
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm + (size_t)s * kHidden) + tx);
        float ss[NT];
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            if (tt < cnt) {
                const float ws = sm_cw[tt][s];
                uint4* hp = reinterpret_cast<uint4*>(hyper + (size_t)(t0 + tt) * kHCDim + s * kHidden) + tx;
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b_bf16[tt]);
                const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&nhv[tt]);
                const float2 b0 = __bfloat1622float2(bp[0]), b1 = __bfloat1622float2(bp[1]);
                const float2 b2 = __bfloat1622float2(bp[2]), b3 = __bfloat1622float2(bp[3]);
                const float2 f0 = __bfloat1622float2(hp2[0]), f1 = __bfloat1622float2(hp2[1]);
                const float2 f2 = __bfloat1622float2(hp2[2]), f3 = __bfloat1622float2(hp2[3]);
                __nv_bfloat162* nhp = reinterpret_cast<__nv_bfloat162*>(&nhv[tt]);
                nhp[0] = __floats2bfloat162_rn(fmaf(b0.x, ws, f0.x), fmaf(b0.y, ws, f0.y));
                nhp[1] = __floats2bfloat162_rn(fmaf(b1.x, ws, f1.x), fmaf(b1.y, ws, f1.y));
                nhp[2] = __floats2bfloat162_rn(fmaf(b2.x, ws, f2.x), fmaf(b2.y, ws, f2.y));
                nhp[3] = __floats2bfloat162_rn(fmaf(b3.x, ws, f3.x), fmaf(b3.y, ws, f3.y));
                if constexpr (CS_HYPER) hc4_st_v4_cs_u32(hp, nhv[tt]);
                else                    *hp = nhv[tt];
                const float2 xf0 = __bfloat1622float2(nhp[0]), xf1 = __bfloat1622float2(nhp[1]);
                const float2 xf2 = __bfloat1622float2(nhp[2]), xf3 = __bfloat1622float2(nhp[3]);
                ss[tt] = fmaf(xf0.x, xf0.x, fmaf(xf0.y, xf0.y,
                         fmaf(xf1.x, xf1.x, fmaf(xf1.y, xf1.y,
                         fmaf(xf2.x, xf2.x, fmaf(xf2.y, xf2.y,
                         fmaf(xf3.x, xf3.x, xf3.y * xf3.y)))))));
            } else {
                ss[tt] = 0.0f;
            }
        }
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) ss[tt] = warp_reduce_sum(ss[tt]);
        if (lane == 0) {
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) sm_red[tt][wid] = ss[tt];
        }
        __syncthreads();
        if (wid == 0) {
            const int tt_raw = lane >> 3;
            const int tt = tt_raw & (NT - 1);
            const int w  = lane & 7;
            float v = sm_red[tt][w];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (w == 0 && tt_raw < NT) sm_inv[tt] = rsqrtf(v / (float)kHidden + kRmsEps);
        }
        __syncthreads();

        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(wp2[0]), wf1 = __bfloat1622float2(wp2[1]);
        const float2 wf2 = __bfloat1622float2(wp2[2]), wf3 = __bfloat1622float2(wp2[3]);
        const float nw0x = 1.0f + wf0.x, nw0y = 1.0f + wf0.y;
        const float nw1x = 1.0f + wf1.x, nw1y = 1.0f + wf1.y;
        const float nw2x = 1.0f + wf2.x, nw2y = 1.0f + wf2.y;
        const float nw3x = 1.0f + wf3.x, nw3y = 1.0f + wf3.y;

#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            if (tt < cnt) {
                const float inv = sm_inv[tt];
                const __nv_bfloat162* nhp = reinterpret_cast<const __nv_bfloat162*>(&nhv[tt]);
                const float2 xf0 = __bfloat1622float2(nhp[0]), xf1 = __bfloat1622float2(nhp[1]);
                const float2 xf2 = __bfloat1622float2(nhp[2]), xf3 = __bfloat1622float2(nhp[3]);
                uint4 ov;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
                op[0] = __floats2bfloat162_rn(xf0.x * inv * nw0x, xf0.y * inv * nw0y);
                op[1] = __floats2bfloat162_rn(xf1.x * inv * nw1x, xf1.y * inv * nw1y);
                op[2] = __floats2bfloat162_rn(xf2.x * inv * nw2x, xf2.y * inv * nw2y);
                op[3] = __floats2bfloat162_rn(xf3.x * inv * nw3x, xf3.y * inv * nw3y);
                reinterpret_cast<uint4*>(next_xn + (size_t)(t0 + tt) * kHCDim + s * kHidden)[tx] = ov;
                nhv[tt] = ov; // reuse nhv[tt] in place (ZERO extra regs!)
            }
        }
        if constexpr (DO_INJ) {
            if (do_inj) {
                const int vec_idx = (s * kHidden >> 3) + tx;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 iv = __ldg(reinterpret_cast<const uint4*>(next_W_inj + (size_t)k * kHCDim) + vec_idx);
                    const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&iv);
                    const float2 w0 = __bfloat1622float2(ip[0]), w1 = __bfloat1622float2(ip[1]);
                    const float2 w2 = __bfloat1622float2(ip[2]), w3 = __bfloat1622float2(ip[3]);
#pragma unroll
                    for (int tt = 0; tt < NT; ++tt) {
                        if (tt < cnt) {
                            const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&nhv[tt]);
                            const float2 x0 = __bfloat1622float2(op[0]), x1 = __bfloat1622float2(op[1]);
                            const float2 x2 = __bfloat1622float2(op[2]), x3 = __bfloat1622float2(op[3]);
                            inj[tt][k] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y,
                                         fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
                                         fmaf(x2.x, w2.x, fmaf(x2.y, w2.y,
                                         fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, inj[tt][k]))))))));
                        }
                    }
                }
            }
        }
        if (s < kHC - 1) __syncthreads();
    }

    if constexpr (DO_INJ) {
        if (do_inj) {
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float v = warp_reduce_sum(inj[tt][k]);
                    if (lane == 0) sm_red[tt * 4 + k][wid] = v;
                }
            }
            __syncthreads();
            if (wid < NT && wid < cnt) {
                const int k = lane >> 3;
                const int w = lane & 7;
                float v = sm_red[wid * 4 + k][w];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (w == 0) {
                    inject_w_inout[(size_t)(t0 + wid) * kHC + k] = 2.0f * sigmoid_f32(v * 0.25f);
                }
            }
        }
    }
}

// Wave-6E: 16-Token-per-CTA BF16 MMA next_W_inj ([ts, 8192] @ [8192, 4]) on L2-hot scratch_xn!
//   - Cuts next_W_inj (64 KiB) L2 reads by 16x (41 GB -> 2.5 GB across 80 layers!)
//   - Grid = (ts + 15) / 16, Block = 256 (8 warps Split-K across K=8192 -> 32 steps/warp!)
__global__ void k_hc4_injw_from_xn_mma16(const __nv_bfloat16* __restrict__ scratch_xn, // [ts, 8192] BF16 (L2-hot!)
                                         const __nv_bfloat16* __restrict__ next_W_inj, // [4, 8192] BF16
                                         float* __restrict__ inject_w_out,             // [ts, 4] FP32
                                         int ts) {
    const int t0   = (int)blockIdx.x * 16;
    const int wid  = threadIdx.x >> 5; // 0..7 (Split-K8!)
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;        // 0..7
    const int tid  = lane & 3;         // 0..3

    const uint4* X0 = (t0 + gid     < ts) ? reinterpret_cast<const uint4*>(scratch_xn + (size_t)(t0 + gid)     * kHCDim) : nullptr;
    const uint4* X1 = (t0 + gid + 8 < ts) ? reinterpret_cast<const uint4*>(scratch_xn + (size_t)(t0 + gid + 8) * kHCDim) : nullptr;
    const uint4* W  = (gid < kHC)         ? reinterpret_cast<const uint4*>(next_W_inj + (size_t)gid * kHCDim) : nullptr;
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kU4 = kHCDim / 8; // 1024 uint4s
    for (int ku = wid * 4; ku < kU4; ku += 32) {
        const uint4 x0 = X0 ? __ldg(X0 + ku + tid) : z4;
        const uint4 x1 = X1 ? __ldg(X1 + ku + tid) : z4;
        const uint4 wv = W  ? __ldg(W  + ku + tid) : z4;
        const uint32_t a0[4] = { x0.x, x1.x, x0.y, x1.y };
        const uint32_t a1[4] = { x0.z, x1.z, x0.w, x1.w };
        mma_bf16_m16n8k16(d, a0, wv.x, wv.y);
        mma_bf16_m16n8k16(d, a1, wv.z, wv.w);
    }

    __shared__ float sm_red[8][16][4];
    if (tid < 2) {
        sm_red[wid][gid    ][tid * 2 + 0] = d[0];
        sm_red[wid][gid    ][tid * 2 + 1] = d[1];
        sm_red[wid][gid + 8][tid * 2 + 0] = d[2];
        sm_red[wid][gid + 8][tid * 2 + 1] = d[3];
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        const int r = threadIdx.x >> 2; // 0..15
        const int k = threadIdx.x & 3;  // 0..3
        if (t0 + r < ts) {
            float sum = sm_red[0][r][k] + sm_red[1][r][k] + sm_red[2][r][k] + sm_red[3][r][k]
                      + sm_red[4][r][k] + sm_red[5][r][k] + sm_red[6][r][k] + sm_red[7][r][k];
            inject_w_out[(size_t)(t0 + r) * kHC + k] = 2.0f * sigmoid_f32(sum * 0.25f);
        }
    }
}

// Wave-6E-3: 2-Token-per-CTA Batched HC4 Inject-Add + RMSNorm + W_inj (100% 0-ULP bit-exact!)
// Halves ALL next_norm & next_W_inj L2 reads (-5.1 GB/80 calls at 2K, -10.2 GB at 4K) + halves __syncthreads()!
template <bool CS_HYPER = true, bool CS_BLOCK_OUT = true>
__global__ void __launch_bounds__(256, 3)
k_hc4_inject_add_norm_and_injw_batched_t2(__nv_bfloat16* __restrict__ hyper,       // [T, 4, 2048]
                                          const __nv_bfloat16* __restrict__ block_out, // [T, 2048]
                                          float* __restrict__ inject_w_inout,      // [T, 4]
                                          const __nv_bfloat16* __restrict__ next_norm, // [4, 2048]
                                          const __nv_bfloat16* __restrict__ next_W_inj,// [4, 8192] or nullptr
                                          __nv_bfloat16* __restrict__ next_xn,     // [T, 4, 2048]
                                          const float* __restrict__ abl_u0,        // [2048] or nullptr
                                          const float* __restrict__ abl_u1,        // [2048] or nullptr
                                          float abl_a0,
                                          float abl_a1,
                                          const float* __restrict__ block_out_scale,
                                          int T,
                                          const float* __restrict__ block_tok_scale = nullptr) {
    const int t0   = blockIdx.x * 2;
    const int t1   = t0 + 1;
    const bool has1 = (t1 < T);
    const int tx   = threadIdx.x; // 0..255
    const int lane = tx & 31, wid = tx >> 5;

    float cw0[4], cw1[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        cw0[s] = __ldg(inject_w_inout + (size_t)t0 * kHC + s);
        cw1[s] = has1 ? __ldg(inject_w_inout + (size_t)t1 * kHC + s) : 0.0f;
    }

    auto load_bo = [&](int t, float2& b0, float2& b1, float2& b2, float2& b3) {
        const uint4 bv = CS_BLOCK_OUT
            ? hc4_ld_v4_cs_u32(reinterpret_cast<const uint4*>(block_out + (size_t)t * kHidden) + tx)
            : __ldg(reinterpret_cast<const uint4*>(block_out + (size_t)t * kHidden) + tx);
        const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        b0 = __bfloat1622float2(bp2[0]); b1 = __bfloat1622float2(bp2[1]);
        b2 = __bfloat1622float2(bp2[2]); b3 = __bfloat1622float2(bp2[3]);
        if (block_out_scale != nullptr || block_tok_scale != nullptr) {
            const float tsc = block_tok_scale ? __ldg(block_tok_scale + t) : 1.0f;
            if (block_out_scale != nullptr) {
                const float4* sp = reinterpret_cast<const float4*>(block_out_scale) + tx * 2;
                const float4 s0 = __ldg(sp + 0), s1 = __ldg(sp + 1);
                b0 = __bfloat1622float2(__floats2bfloat162_rn(b0.x * (s0.x * tsc), b0.y * (s0.y * tsc)));
                b1 = __bfloat1622float2(__floats2bfloat162_rn(b1.x * (s0.z * tsc), b1.y * (s0.w * tsc)));
                b2 = __bfloat1622float2(__floats2bfloat162_rn(b2.x * (s1.x * tsc), b2.y * (s1.y * tsc)));
                b3 = __bfloat1622float2(__floats2bfloat162_rn(b3.x * (s1.z * tsc), b3.y * (s1.w * tsc)));
            } else {
                b0 = __bfloat1622float2(__floats2bfloat162_rn(b0.x * tsc, b0.y * tsc));
                b1 = __bfloat1622float2(__floats2bfloat162_rn(b1.x * tsc, b1.y * tsc));
                b2 = __bfloat1622float2(__floats2bfloat162_rn(b2.x * tsc, b2.y * tsc));
                b3 = __bfloat1622float2(__floats2bfloat162_rn(b3.x * tsc, b3.y * tsc));
            }
        }
    };

    float2 b0_0, b0_1, b0_2, b0_3;
    float2 b1_0 = {}, b1_1 = {}, b1_2 = {}, b1_3 = {};
    load_bo(t0, b0_0, b0_1, b0_2, b0_3);
    if (has1) load_bo(t1, b1_0, b1_1, b1_2, b1_3);

    __shared__ float sm_inv[2][4];
    __shared__ float sm_red[8][8];

    if (abl_u0 && abl_u1) {
        const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 2;
        const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 2;
        const float4 a0 = __ldg(u0p + 0), a1 = __ldg(u0p + 1);
        const float4 g0 = __ldg(u1p + 0), g1 = __ldg(u1p + 1);
        auto do_ablate = [&](float2& b0, float2& b1, float2& b2, float2& b3) {
            float d0 = fmaf(b0.x, a0.x, fmaf(b0.y, a0.y, fmaf(b1.x, a0.z, fmaf(b1.y, a0.w,
                       fmaf(b2.x, a1.x, fmaf(b2.y, a1.y, fmaf(b3.x, a1.z, b3.y * a1.w)))))));
            float d1 = fmaf(b0.x, g0.x, fmaf(b0.y, g0.y, fmaf(b1.x, g0.z, fmaf(b1.y, g0.w,
                       fmaf(b2.x, g1.x, fmaf(b2.y, g1.y, fmaf(b3.x, g1.z, b3.y * g1.w)))))));
            d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1);
            if (lane == 0) { sm_red[0][wid] = d0; sm_red[1][wid] = d1; }
            __syncthreads();
            if (wid == 0) {
                float v0 = warp_reduce_sum((lane < 8) ? sm_red[0][lane] : 0.0f);
                float v1 = warp_reduce_sum((lane < 8) ? sm_red[1][lane] : 0.0f);
                if (lane == 0) { sm_red[0][0] = -abl_a0 * v0; sm_red[1][0] = -abl_a1 * v1; }
            }
            __syncthreads();
            const float c0 = sm_red[0][0], c1 = sm_red[1][0];
            b0 = __bfloat1622float2(__floats2bfloat162_rn(fmaf(c1, g0.x, fmaf(c0, a0.x, b0.x)), fmaf(c1, g0.y, fmaf(c0, a0.y, b0.y))));
            b1 = __bfloat1622float2(__floats2bfloat162_rn(fmaf(c1, g0.z, fmaf(c0, a0.z, b1.x)), fmaf(c1, g0.w, fmaf(c0, a0.w, b1.y))));
            b2 = __bfloat1622float2(__floats2bfloat162_rn(fmaf(c1, g1.x, fmaf(c0, a1.x, b2.x)), fmaf(c1, g1.y, fmaf(c0, a1.y, b2.y))));
            b3 = __bfloat1622float2(__floats2bfloat162_rn(fmaf(c1, g1.z, fmaf(c0, a1.z, b3.x)), fmaf(c1, g1.w, fmaf(c0, a1.w, b3.y))));
        };
        do_ablate(b0_0, b0_1, b0_2, b0_3);
        if (has1) do_ablate(b1_0, b1_1, b1_2, b1_3);
    }

    __nv_bfloat16* hy0 = hyper   + (size_t)t0 * kHCDim;
    __nv_bfloat16* hy1 = hyper   + (size_t)t1 * kHCDim;
    __nv_bfloat16* xn0 = next_xn + (size_t)t0 * kHCDim;
    __nv_bfloat16* xn1 = next_xn + (size_t)t1 * kHCDim;

    // Pass 1: Issue ALL hyper loads concurrently (up to 8x DRAM MLP!) -> inject_add -> store hyper(CS) -> ss!
    uint4 nh0[4], nh1[4];
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const uint4* hp0 = reinterpret_cast<const uint4*>(hy0 + s * kHidden) + tx;
        nh0[s] = CS_HYPER ? hc4_ld_v4_cs_u32(hp0) : *hp0;
        if (has1) {
            const uint4* hp1 = reinterpret_cast<const uint4*>(hy1 + s * kHidden) + tx;
            nh1[s] = CS_HYPER ? hc4_ld_v4_cs_u32(hp1) : *hp1;
        }
    }
    float ss0[4], ss1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        {
            const float ws = cw0[s];
            uint4* hp = reinterpret_cast<uint4*>(hy0 + s * kHidden) + tx;
            const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&nh0[s]);
            float2 f0 = __bfloat1622float2(hp2[0]), f1 = __bfloat1622float2(hp2[1]);
            float2 f2 = __bfloat1622float2(hp2[2]), f3 = __bfloat1622float2(hp2[3]);
            __nv_bfloat162* nhp = reinterpret_cast<__nv_bfloat162*>(&nh0[s]);
            nhp[0] = __floats2bfloat162_rn(fmaf(b0_0.x, ws, f0.x), fmaf(b0_0.y, ws, f0.y));
            nhp[1] = __floats2bfloat162_rn(fmaf(b0_1.x, ws, f1.x), fmaf(b0_1.y, ws, f1.y));
            nhp[2] = __floats2bfloat162_rn(fmaf(b0_2.x, ws, f2.x), fmaf(b0_2.y, ws, f2.y));
            nhp[3] = __floats2bfloat162_rn(fmaf(b0_3.x, ws, f3.x), fmaf(b0_3.y, ws, f3.y));
            if constexpr (CS_HYPER) hc4_st_v4_cs_u32(hp, nh0[s]);
            else                    *hp = nh0[s];
            float2 x0 = __bfloat1622float2(nhp[0]), x1 = __bfloat1622float2(nhp[1]);
            float2 x2 = __bfloat1622float2(nhp[2]), x3 = __bfloat1622float2(nhp[3]);
            ss0[s] = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, fmaf(x1.y, x1.y,
                     fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, x3.y * x3.y)))))));
        }
        if (has1) {
            const float ws = cw1[s];
            uint4* hp = reinterpret_cast<uint4*>(hy1 + s * kHidden) + tx;
            const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&nh1[s]);
            float2 f0 = __bfloat1622float2(hp2[0]), f1 = __bfloat1622float2(hp2[1]);
            float2 f2 = __bfloat1622float2(hp2[2]), f3 = __bfloat1622float2(hp2[3]);
            __nv_bfloat162* nhp = reinterpret_cast<__nv_bfloat162*>(&nh1[s]);
            nhp[0] = __floats2bfloat162_rn(fmaf(b1_0.x, ws, f0.x), fmaf(b1_0.y, ws, f0.y));
            nhp[1] = __floats2bfloat162_rn(fmaf(b1_1.x, ws, f1.x), fmaf(b1_1.y, ws, f1.y));
            nhp[2] = __floats2bfloat162_rn(fmaf(b1_2.x, ws, f2.x), fmaf(b1_2.y, ws, f2.y));
            nhp[3] = __floats2bfloat162_rn(fmaf(b1_3.x, ws, f3.x), fmaf(b1_3.y, ws, f3.y));
            if constexpr (CS_HYPER) hc4_st_v4_cs_u32(hp, nh1[s]);
            else                    *hp = nh1[s];
            float2 x0 = __bfloat1622float2(nhp[0]), x1 = __bfloat1622float2(nhp[1]);
            float2 x2 = __bfloat1622float2(nhp[2]), x3 = __bfloat1622float2(nhp[3]);
            ss1[s] = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, fmaf(x1.y, x1.y,
                     fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, x3.y * x3.y)))))));
        }
    }
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        ss0[s] = warp_reduce_sum(ss0[s]);
        if (has1) ss1[s] = warp_reduce_sum(ss1[s]);
    }
    if (lane == 0) {
        sm_red[0][wid] = ss0[0]; sm_red[1][wid] = ss0[1]; sm_red[2][wid] = ss0[2]; sm_red[3][wid] = ss0[3];
        sm_red[4][wid] = ss1[0]; sm_red[5][wid] = ss1[1]; sm_red[6][wid] = ss1[2]; sm_red[7][wid] = ss1[3];
    }
    __syncthreads();
    if (wid < 2) {
        const int s = lane >> 3;
        const int w = lane & 7;
        float v = sm_red[wid * 4 + s][w];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (w == 0) sm_inv[wid][s] = rsqrtf(v / (float)kHidden + kRmsEps);
    }
    __syncthreads();

    // Pass 2: Load next_norm[s] & next_W_inj[k][s] ONCE -> normalize & dot-product BOTH tokens!
    float inj0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float inj1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool do_inj = (next_W_inj != nullptr);
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm + (size_t)s * kHidden) + tx);
        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(wp2[0]), wf1 = __bfloat1622float2(wp2[1]);
        const float2 wf2 = __bfloat1622float2(wp2[2]), wf3 = __bfloat1622float2(wp2[3]);

        const float inv0 = sm_inv[0][s];
        const __nv_bfloat162* nhp0 = reinterpret_cast<const __nv_bfloat162*>(&nh0[s]);
        float2 a0 = __bfloat1622float2(nhp0[0]), a1 = __bfloat1622float2(nhp0[1]);
        float2 a2 = __bfloat1622float2(nhp0[2]), a3 = __bfloat1622float2(nhp0[3]);
        uint4 ov0;
        __nv_bfloat162* op0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
        op0[0] = __floats2bfloat162_rn(a0.x * inv0 * (1.0f + wf0.x), a0.y * inv0 * (1.0f + wf0.y));
        op0[1] = __floats2bfloat162_rn(a1.x * inv0 * (1.0f + wf1.x), a1.y * inv0 * (1.0f + wf1.y));
        op0[2] = __floats2bfloat162_rn(a2.x * inv0 * (1.0f + wf2.x), a2.y * inv0 * (1.0f + wf2.y));
        op0[3] = __floats2bfloat162_rn(a3.x * inv0 * (1.0f + wf3.x), a3.y * inv0 * (1.0f + wf3.y));
        reinterpret_cast<uint4*>(xn0 + s * kHidden)[tx] = ov0;

        uint4 ov1 = {};
        if (has1) {
            const float inv1 = sm_inv[1][s];
            const __nv_bfloat162* nhp1 = reinterpret_cast<const __nv_bfloat162*>(&nh1[s]);
            float2 c0 = __bfloat1622float2(nhp1[0]), c1 = __bfloat1622float2(nhp1[1]);
            float2 c2 = __bfloat1622float2(nhp1[2]), c3 = __bfloat1622float2(nhp1[3]);
            __nv_bfloat162* op1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
            op1[0] = __floats2bfloat162_rn(c0.x * inv1 * (1.0f + wf0.x), c0.y * inv1 * (1.0f + wf0.y));
            op1[1] = __floats2bfloat162_rn(c1.x * inv1 * (1.0f + wf1.x), c1.y * inv1 * (1.0f + wf1.y));
            op1[2] = __floats2bfloat162_rn(c2.x * inv1 * (1.0f + wf2.x), c2.y * inv1 * (1.0f + wf2.y));
            op1[3] = __floats2bfloat162_rn(c3.x * inv1 * (1.0f + wf3.x), c3.y * inv1 * (1.0f + wf3.y));
            reinterpret_cast<uint4*>(xn1 + s * kHidden)[tx] = ov1;
        }

        if (do_inj) {
            const float2 x0_0 = __bfloat1622float2(op0[0]), x0_1 = __bfloat1622float2(op0[1]);
            const float2 x0_2 = __bfloat1622float2(op0[2]), x0_3 = __bfloat1622float2(op0[3]);
            const __nv_bfloat162* op1 = reinterpret_cast<const __nv_bfloat162*>(&ov1);
            const float2 x1_0 = __bfloat1622float2(op1[0]), x1_1 = __bfloat1622float2(op1[1]);
            const float2 x1_2 = __bfloat1622float2(op1[2]), x1_3 = __bfloat1622float2(op1[3]);
            const int vec_idx = (s * kHidden >> 3) + tx;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint4 iv = __ldg(reinterpret_cast<const uint4*>(next_W_inj + (size_t)k * kHCDim) + vec_idx);
                const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&iv);
                const float2 w0 = __bfloat1622float2(ip[0]), w1 = __bfloat1622float2(ip[1]);
                const float2 w2 = __bfloat1622float2(ip[2]), w3 = __bfloat1622float2(ip[3]);
                inj0[k] = fmaf(x0_0.x, w0.x, fmaf(x0_0.y, w0.y, fmaf(x0_1.x, w1.x, fmaf(x0_1.y, w1.y,
                          fmaf(x0_2.x, w2.x, fmaf(x0_2.y, w2.y, fmaf(x0_3.x, w3.x, fmaf(x0_3.y, w3.y, inj0[k]))))))));
                if (has1) {
                    inj1[k] = fmaf(x1_0.x, w0.x, fmaf(x1_0.y, w0.y, fmaf(x1_1.x, w1.x, fmaf(x1_1.y, w1.y,
                              fmaf(x1_2.x, w2.x, fmaf(x1_2.y, w2.y, fmaf(x1_3.x, w3.x, fmaf(x1_3.y, w3.y, inj1[k]))))))));
                }
            }
        }
    }

    if (do_inj) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v0 = warp_reduce_sum(inj0[k]);
            float v1 = has1 ? warp_reduce_sum(inj1[k]) : 0.0f;
            if (lane == 0) { sm_red[k][wid] = v0; sm_red[4 + k][wid] = v1; }
        }
        __syncthreads();
        if (wid < 2) {
            const int k = lane >> 3;
            const int w = lane & 7;
            float v = sm_red[wid * 4 + k][w];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (w == 0) {
                const int td = (wid == 0) ? t0 : t1;
                if (wid == 0 || has1) inject_w_inout[(size_t)td * kHC + k] = 2.0f * sigmoid_f32(v * 0.25f);
            }
        }
    }
}

// Blackwell sm_110a 256-bit (v8.u32) 128-thread mix reduce (16 BF16 = 32B/thread -> 263.2 GB/s!)
// Grid = (T), Block = 128 (4 warps x 32 lanes x 16 BF16 = 2048 exact!)
template <bool CS_READ = false>
__global__ void k_hc4_mix_reduce_v8(const __nv_bfloat16* __restrict__ xn,
                                    const __nv_bfloat16* __restrict__ up,
                                    const float* __restrict__ up_row_scale,
                                    __nv_bfloat16* __restrict__ mixed,
                                    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tx = threadIdx.x; // 0..127 -> 16 BF16 (32 bytes)
    const __nv_bfloat16* r_xn = xn + (size_t)t * kHCDim;
    const __nv_bfloat16* r_up = up + (size_t)t * kHCDim;

    float a[16] = {};
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        uint32_t xv[8], uv[8];
        if constexpr (CS_READ) {
            ld_v8_cs_u32(r_xn + s * kHidden + tx * 16, xv);
            ld_v8_cs_u32(r_up + s * kHidden + tx * 16, uv);
        } else {
            ld_v8_u32(r_xn + s * kHidden + tx * 16, xv);
            ld_v8_u32(r_up + s * kHidden + tx * 16, uv);
        }
        const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(xv);
        const __nv_bfloat162* up2 = reinterpret_cast<const __nv_bfloat162*>(uv);
        if (up_row_scale) {
            const float4* sp = reinterpret_cast<const float4*>(up_row_scale + s * kHidden) + tx * 4;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 sc = __ldg(sp + q);
                float2 x0 = __bfloat1622float2(xp[q * 2 + 0]),  u0 = __bfloat1622float2(up2[q * 2 + 0]);
                float2 x1 = __bfloat1622float2(xp[q * 2 + 1]),  u1 = __bfloat1622float2(up2[q * 2 + 1]);
                a[q * 4 + 0] = fmaf(x0.x, sigmoid_f32(u0.x * sc.x), a[q * 4 + 0]);
                a[q * 4 + 1] = fmaf(x0.y, sigmoid_f32(u0.y * sc.y), a[q * 4 + 1]);
                a[q * 4 + 2] = fmaf(x1.x, sigmoid_f32(u1.x * sc.z), a[q * 4 + 2]);
                a[q * 4 + 3] = fmaf(x1.y, sigmoid_f32(u1.y * sc.w), a[q * 4 + 3]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 x0 = __bfloat1622float2(xp[j]), u0 = __bfloat1622float2(up2[j]);
                a[j * 2 + 0] = fmaf(x0.x, sigmoid_f32(u0.x), a[j * 2 + 0]);
                a[j * 2 + 1] = fmaf(x0.y, sigmoid_f32(u0.y), a[j * 2 + 1]);
            }
        }
    }
    uint32_t ov[8];
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        op[j] = __floats2bfloat162_rn(a[j * 2 + 0] * 0.25f, a[j * 2 + 1] * 0.25f);
    }
    st_v8_u32(mixed + (size_t)t * kHidden + tx * 16, ov);
}

// Blackwell sm_110a 256-bit (v8.u32) 128-thread fused inject_add + RMSNorm(+1) + next W_inj!
// Breaks past 128-bit ceiling (238 -> 263.2 GB/s) on 32 MiB hyper read/write + next_xn write!
// Grid = (T), Block = 128 (4 warps x 32 lanes x 16 BF16 = 2048 exact!)
__device__ __forceinline__ void hc4_st_v8_cs_u32(void* ptr, const uint32_t (&v)[8]) {
    asm volatile("st.global.cs.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]),
                    "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]) : "memory");
}

// Wave-6I (Pillar 1): Ultra-Low-Reg (~52 regs, 8 CTAs/SM!) 256-bit v8_cs Inject-Add + RMSNorm (NO next_W_inj!)
//   - Processes 2 streams at a time -> halves live nhv regs (32 -> 16) -> 8 CTAs/SM (1024 thr/SM, 260+ GB/s LPDDR5X!)
//   - Paired with k_hc4_injw_from_xn_mma16 on L2-hot scratch_xn (kTile=448/512 = 7-8 MiB << 24 MiB L2)!
template <bool CS_HYPER = true, bool CS_BLOCK_OUT = true>
__global__ void __launch_bounds__(128, 6)
k_hc4_inject_add_norm_v8_noinj(__nv_bfloat16* __restrict__ hyper,
                               const __nv_bfloat16* __restrict__ block_out,
                               const float* __restrict__ inject_w_in,
                               const __nv_bfloat16* __restrict__ next_norm,
                               __nv_bfloat16* __restrict__ next_xn,
                               const float* __restrict__ abl_u0,
                               const float* __restrict__ abl_u1,
                               float abl_a0,
                               float abl_a1,
                               const float* __restrict__ block_out_scale = nullptr) {
    const int t    = blockIdx.x;
    const int tx   = threadIdx.x; // 0..127 -> 16 BF16 (32B)
    const int lane = tx & 31, wid = tx >> 5;

    const float cur_w[4] = {
        __ldg(inject_w_in + (size_t)t * kHC + 0),
        __ldg(inject_w_in + (size_t)t * kHC + 1),
        __ldg(inject_w_in + (size_t)t * kHC + 2),
        __ldg(inject_w_in + (size_t)t * kHC + 3),
    };

    uint32_t bv[8];
    if constexpr (CS_BLOCK_OUT) ld_v8_cs_u32(block_out + (size_t)t * kHidden + tx * 16, bv);
    else                        ld_v8_u32(block_out + (size_t)t * kHidden + tx * 16, bv);
    __nv_bfloat162* bp2 = reinterpret_cast<__nv_bfloat162*>(bv);

    if (block_out_scale != nullptr) {
        const float4* sp = reinterpret_cast<const float4*>(block_out_scale) + tx * 4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 sc = __ldg(sp + q);
            const float2 p0 = __bfloat1622float2(bp2[q * 2 + 0]);
            const float2 p1 = __bfloat1622float2(bp2[q * 2 + 1]);
            bp2[q * 2 + 0] = __floats2bfloat162_rn(p0.x * sc.x, p0.y * sc.y);
            bp2[q * 2 + 1] = __floats2bfloat162_rn(p1.x * sc.z, p1.y * sc.w);
        }
    }

    __shared__ float sm_inv[2];
    __shared__ float sm_red[2][4];

    if (abl_u0 && abl_u1) {
        float d0 = 0.0f, d1 = 0.0f;
        const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 4;
        const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 a = __ldg(u0p + q), g = __ldg(u1p + q);
            const float2 p0 = __bfloat1622float2(bp2[q * 2 + 0]);
            const float2 p1 = __bfloat1622float2(bp2[q * 2 + 1]);
            d0 = fmaf(p0.x, a.x, fmaf(p0.y, a.y, fmaf(p1.x, a.z, fmaf(p1.y, a.w, d0))));
            d1 = fmaf(p0.x, g.x, fmaf(p0.y, g.y, fmaf(p1.x, g.z, fmaf(p1.y, g.w, d1))));
        }
        d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1);
        if (lane == 0) { sm_red[0][wid] = d0; sm_red[1][wid] = d1; }
        __syncthreads();
        if (wid == 0 && lane < 4) {
            float v0 = sm_red[0][lane], v1 = sm_red[1][lane];
            v0 += __shfl_xor_sync(0xFu, v0, 2); v0 += __shfl_xor_sync(0xFu, v0, 1);
            v1 += __shfl_xor_sync(0xFu, v1, 2); v1 += __shfl_xor_sync(0xFu, v1, 1);
            if (lane == 0) { sm_red[0][0] = -abl_a0 * v0; sm_red[1][0] = -abl_a1 * v1; }
        }
        __syncthreads();
        const float c0 = sm_red[0][0], c1 = sm_red[1][0];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 a = __ldg(u0p + q), g = __ldg(u1p + q);
            const float2 p0 = __bfloat1622float2(bp2[q * 2 + 0]);
            const float2 p1 = __bfloat1622float2(bp2[q * 2 + 1]);
            bp2[q * 2 + 0] = __floats2bfloat162_rn(fmaf(c1, g.x, fmaf(c0, a.x, p0.x)), fmaf(c1, g.y, fmaf(c0, a.y, p0.y)));
            bp2[q * 2 + 1] = __floats2bfloat162_rn(fmaf(c1, g.z, fmaf(c0, a.z, p1.x)), fmaf(c1, g.w, fmaf(c0, a.w, p1.y)));
        }
    }

    __nv_bfloat16* hy_t = hyper   + (size_t)t * kHCDim;
    __nv_bfloat16* xn_t = next_xn + (size_t)t * kHCDim;

#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int s0 = pair * 2;
        const int s1 = s0 + 1;
        uint32_t h0[8], h1[8];
        __nv_bfloat16* hp0 = hy_t + s0 * kHidden + tx * 16;
        __nv_bfloat16* hp1 = hy_t + s1 * kHidden + tx * 16;
        if constexpr (CS_HYPER) { ld_v8_cs_u32(hp0, h0); ld_v8_cs_u32(hp1, h1); }
        else                    { ld_v8_u32_coherent(hp0, h0); ld_v8_u32_coherent(hp1, h1); }

        const float w0 = cur_w[s0], w1 = cur_w[s1];
        __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(h0);
        __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(h1);
        float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 b  = __bfloat1622float2(bp2[j]);
            const float2 f0 = __bfloat1622float2(p0[j]);
            const float2 f1 = __bfloat1622float2(p1[j]);
            p0[j] = __floats2bfloat162_rn(fmaf(b.x, w0, f0.x), fmaf(b.y, w0, f0.y));
            p1[j] = __floats2bfloat162_rn(fmaf(b.x, w1, f1.x), fmaf(b.y, w1, f1.y));
            const float2 x0 = __bfloat1622float2(p0[j]);
            const float2 x1 = __bfloat1622float2(p1[j]);
            ss0 = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, ss0));
            ss1 = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, ss1));
        }
        if constexpr (CS_HYPER) { hc4_st_v8_cs_u32(hp0, h0); hc4_st_v8_cs_u32(hp1, h1); }
        else                    { st_v8_u32(hp0, h0); st_v8_u32(hp1, h1); }

        ss0 = warp_reduce_sum(ss0);
        ss1 = warp_reduce_sum(ss1);
        if (lane == 0) { sm_red[0][wid] = ss0; sm_red[1][wid] = ss1; }
        __syncthreads();
        if (wid == 0 && lane < 8) {
            const int p = lane >> 2;
            const int w = lane & 3;
            float v = sm_red[p][w];
            v += __shfl_xor_sync(0xFFu, v, 2, 4);
            v += __shfl_xor_sync(0xFFu, v, 1, 4);
            if (w == 0) sm_inv[p] = rsqrtf(v / (float)kHidden + kRmsEps);
        }
        __syncthreads();

        const float inv0 = sm_inv[0], inv1 = sm_inv[1];
        uint32_t nw0[8], nw1[8];
        ld_v8_u32(next_norm + (size_t)s0 * kHidden + tx * 16, nw0);
        ld_v8_u32(next_norm + (size_t)s1 * kHidden + tx * 16, nw1);
        const __nv_bfloat162* wn0 = reinterpret_cast<const __nv_bfloat162*>(nw0);
        const __nv_bfloat162* wn1 = reinterpret_cast<const __nv_bfloat162*>(nw1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 x0 = __bfloat1622float2(p0[j]);
            const float2 g0 = __bfloat1622float2(wn0[j]);
            p0[j] = __floats2bfloat162_rn(x0.x * inv0 * (1.0f + g0.x), x0.y * inv0 * (1.0f + g0.y));
            const float2 x1 = __bfloat1622float2(p1[j]);
            const float2 g1 = __bfloat1622float2(wn1[j]);
            p1[j] = __floats2bfloat162_rn(x1.x * inv1 * (1.0f + g1.x), x1.y * inv1 * (1.0f + g1.y));
        }
        st_v8_u32(xn_t + s0 * kHidden + tx * 16, h0);
        st_v8_u32(xn_t + s1 * kHidden + tx * 16, h1);
        if (pair == 0) __syncthreads();
    }
}

// Wave-6E-1: Zero-Spill 256-bit (v8.u32) 128-thread Batched 4x-MLP inject_add + RMSNorm(+1) + next W_inj!
//   - Breaks past 128-bit ceiling (226 -> 263 GB/s) on 64 MiB hyper R/W + 16 MiB block_out + 64 MiB L2-hot next_xn!
//   - Keeps bv[8] as packed BF16 (8 regs vs 16 floats) + 4x concurrent ld_v8_cs_u32 hyper MLP + single 4-warp barrier!
//   - 100% 0-ULP BIT-EXACT with k_hc4_inject_add_norm_and_injw_batched!
template <bool CS_HYPER = true, bool CS_BLOCK_OUT = true>
__global__ void __launch_bounds__(128, 4)
k_hc4_inject_add_norm_and_injw_batched_v8(__nv_bfloat16* __restrict__ hyper,
                                          const __nv_bfloat16* __restrict__ block_out,
                                          float* __restrict__ inject_w_inout,
                                          const __nv_bfloat16* __restrict__ next_norm,
                                          const __nv_bfloat16* __restrict__ next_W_inj,
                                          __nv_bfloat16* __restrict__ next_xn,
                                          const float* __restrict__ abl_u0,
                                          const float* __restrict__ abl_u1,
                                          float abl_a0,
                                          float abl_a1,
                                          const float* __restrict__ block_out_scale = nullptr) {
    const int t    = blockIdx.x;
    const int tx   = threadIdx.x; // 0..127 -> 16 BF16 (32B)
    const int lane = tx & 31, wid = tx >> 5;

    const float cur_w[4] = {
        __ldg(inject_w_inout + (size_t)t * kHC + 0),
        __ldg(inject_w_inout + (size_t)t * kHC + 1),
        __ldg(inject_w_inout + (size_t)t * kHC + 2),
        __ldg(inject_w_inout + (size_t)t * kHC + 3),
    };

    uint32_t bv[8];
    if constexpr (CS_BLOCK_OUT) ld_v8_cs_u32(block_out + (size_t)t * kHidden + tx * 16, bv);
    else                        ld_v8_u32(block_out + (size_t)t * kHidden + tx * 16, bv);
    __nv_bfloat162* bp2 = reinterpret_cast<__nv_bfloat162*>(bv);

    if (block_out_scale != nullptr) {
        const float4* sp = reinterpret_cast<const float4*>(block_out_scale) + tx * 4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 sc = __ldg(sp + q);
            const float2 p0 = __bfloat1622float2(bp2[q * 2 + 0]);
            const float2 p1 = __bfloat1622float2(bp2[q * 2 + 1]);
            bp2[q * 2 + 0] = __floats2bfloat162_rn(p0.x * sc.x, p0.y * sc.y);
            bp2[q * 2 + 1] = __floats2bfloat162_rn(p1.x * sc.z, p1.y * sc.w);
        }
    }

    __shared__ float sm_inv[4];
    __shared__ float sm_red[4][4];

    if (abl_u0 && abl_u1) {
        float d0 = 0.0f, d1 = 0.0f;
        const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 4;
        const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 a = __ldg(u0p + q), g = __ldg(u1p + q);
            const float2 p0 = __bfloat1622float2(bp2[q * 2 + 0]);
            const float2 p1 = __bfloat1622float2(bp2[q * 2 + 1]);
            d0 = fmaf(p0.x, a.x, fmaf(p0.y, a.y, fmaf(p1.x, a.z, fmaf(p1.y, a.w, d0))));
            d1 = fmaf(p0.x, g.x, fmaf(p0.y, g.y, fmaf(p1.x, g.z, fmaf(p1.y, g.w, d1))));
        }
        d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1);
        if (lane == 0) { sm_red[0][wid] = d0; sm_red[1][wid] = d1; }
        __syncthreads();
        if (wid == 0 && lane < 4) {
            float v0 = sm_red[0][lane], v1 = sm_red[1][lane];
            v0 += __shfl_xor_sync(0xFu, v0, 2); v0 += __shfl_xor_sync(0xFu, v0, 1);
            v1 += __shfl_xor_sync(0xFu, v1, 2); v1 += __shfl_xor_sync(0xFu, v1, 1);
            if (lane == 0) { sm_red[0][0] = -abl_a0 * v0; sm_red[1][0] = -abl_a1 * v1; }
        }
        __syncthreads();
        const float c0 = sm_red[0][0], c1 = sm_red[1][0];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 a = __ldg(u0p + q), g = __ldg(u1p + q);
            const float2 p0 = __bfloat1622float2(bp2[q * 2 + 0]);
            const float2 p1 = __bfloat1622float2(bp2[q * 2 + 1]);
            bp2[q * 2 + 0] = __floats2bfloat162_rn(fmaf(c1, g.x, fmaf(c0, a.x, p0.x)), fmaf(c1, g.y, fmaf(c0, a.y, p0.y)));
            bp2[q * 2 + 1] = __floats2bfloat162_rn(fmaf(c1, g.z, fmaf(c0, a.z, p1.x)), fmaf(c1, g.w, fmaf(c0, a.w, p1.y)));
        }
    }

    __nv_bfloat16* hy_t = hyper   + (size_t)t * kHCDim;
    __nv_bfloat16* xn_t = next_xn + (size_t)t * kHCDim;

    // Pass 1: Issue ALL 4 256-bit hyper loads concurrently (4x DRAM MLP!) -> update hyper -> store -> reduce ss[0..3]!
    uint32_t nhv[4][8];
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        __nv_bfloat16* hp = hy_t + s * kHidden + tx * 16;
        if constexpr (CS_HYPER) ld_v8_cs_u32(hp, nhv[s]);
        else                    ld_v8_u32_coherent(hp, nhv[s]);
    }
    float ss[4];
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const float ws = cur_w[s];
        __nv_bfloat162* nhp = reinterpret_cast<__nv_bfloat162*>(nhv[s]);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __bfloat1622float2(nhp[j]);
            const float2 b = __bfloat1622float2(bp2[j]);
            nhp[j] = __floats2bfloat162_rn(fmaf(b.x, ws, f.x), fmaf(b.y, ws, f.y));
            const float2 xf = __bfloat1622float2(nhp[j]);
            acc = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, acc));
        }
        __nv_bfloat16* hp = hy_t + s * kHidden + tx * 16;
        if constexpr (CS_HYPER) hc4_st_v8_cs_u32(hp, nhv[s]);
        else                    st_v8_u32(hp, nhv[s]);
        ss[s] = warp_reduce_sum(acc);
    }
    if (lane == 0) {
        sm_red[0][wid] = ss[0]; sm_red[1][wid] = ss[1];
        sm_red[2][wid] = ss[2]; sm_red[3][wid] = ss[3];
    }
    __syncthreads();
    if (wid == 0 && lane < 16) {
        const int s = lane >> 2;
        const int w = lane & 3;
        float v = sm_red[s][w];
        v += __shfl_xor_sync(0xFFFFu, v, 2, 4);
        v += __shfl_xor_sync(0xFFFFu, v, 1, 4);
        if (w == 0) sm_inv[s] = rsqrtf(v / (float)kHidden + kRmsEps);
    }
    __syncthreads();

    // Pass 2: Normalize all 4 streams -> cached 256-bit store next_xn (L2-hot!) + next W_inj dot products!
    float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool do_inj = (next_W_inj != nullptr);
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const float inv = sm_inv[s];
        uint32_t wv[8];
        ld_v8_u32(next_norm + (size_t)s * kHidden + tx * 16, wv);
        const __nv_bfloat162* nhp = reinterpret_cast<const __nv_bfloat162*>(nhv[s]);
        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(wv);
        uint32_t ov[8];
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 xf = __bfloat1622float2(nhp[j]);
            const float2 wf = __bfloat1622float2(wp2[j]);
            op[j] = __floats2bfloat162_rn(xf.x * inv * (1.0f + wf.x), xf.y * inv * (1.0f + wf.y));
        }
        st_v8_u32(xn_t + s * kHidden + tx * 16, ov);
        if (do_inj) {
            const int elem_off = s * kHidden + tx * 16;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t iv[8];
                ld_v8_u32(next_W_inj + (size_t)k * kHCDim + elem_off, iv);
                const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(iv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 x0 = __bfloat1622float2(op[j]);
                    const float2 w0 = __bfloat1622float2(ip[j]);
                    inj[k] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, inj[k]));
                }
            }
        }
    }

    if (do_inj) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = warp_reduce_sum(inj[k]);
            if (lane == 0) sm_red[k][wid] = v;
        }
        __syncthreads();
        if (wid == 0 && lane < 16) {
            const int k = lane >> 2;
            const int w = lane & 3;
            float v = sm_red[k][w];
            v += __shfl_xor_sync(0xFFFFu, v, 2, 4);
            v += __shfl_xor_sync(0xFFFFu, v, 1, 4);
            if (w == 0) {
                inject_w_inout[(size_t)t * kHC + k] = 2.0f * sigmoid_f32(v * 0.25f);
            }
        }
    }
}

// Wave-9B: Low-Reg (2-Stream Pair -> <=64 regs, 8 CTAs/SM!) 256-bit v8_cs Hyper + L2-Hot uint4 scratch_xn
//          + Optional Zero-Copy MoE Gather-Combine Fusion (FROM_MOE=true kills 38 x 67.1 MB = 2.55 GB DRAM!)
//          100% 0-ULP BIT-EXACT with k_moe_gather_combine_shared_v8 + k_hc4_inject_add_norm_and_injw_batched!
template <bool FROM_MOE>
__global__ void __launch_bounds__(128, 6)
k_hc4_inject_add_norm_v8_l2xn(__nv_bfloat16* __restrict__ hyper,          // [ts, 4, 2048]
                              const __nv_bfloat16* __restrict__ block_out, // [ts, 2048] (unused if FROM_MOE)
                              float* __restrict__ inject_w_inout,          // [ts, 4] in:cur, out:next
                              const __nv_bfloat16* __restrict__ next_norm, // [4, 2048]
                              const __nv_bfloat16* __restrict__ next_W_inj,// [4, 8192] or nullptr
                              __nv_bfloat16* __restrict__ next_xn,         // [ts, 4, 2048]
                              const float* __restrict__ abl_u0,
                              const float* __restrict__ abl_u1,
                              float abl_a0,
                              float abl_a1,
                              const float* __restrict__ block_out_scale,
                              MoePrefillCombineSrc moe_src,
                              int moe_t0) {
    const int t    = blockIdx.x;
    const int tx   = threadIdx.x; // 0..127 -> 16 BF16 (32B)
    const int lane = tx & 31, wid = tx >> 5;

    const float cur_w[4] = {
        __ldg(inject_w_inout + (size_t)t * kHC + 0),
        __ldg(inject_w_inout + (size_t)t * kHC + 1),
        __ldg(inject_w_inout + (size_t)t * kHC + 2),
        __ldg(inject_w_inout + (size_t)t * kHC + 3),
    };

    uint32_t bv[8];
    __nv_bfloat162* bp2 = reinterpret_cast<__nv_bfloat162*>(bv);
    if constexpr (FROM_MOE) {
        const int gt = moe_t0 + t;
        float a[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) a[j] = 0.0f;
        int   act_rows[kTopK];
        float weights[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            const int idx = gt * kTopK + k;
            const int e   = __ldg(moe_src.topk_ids + idx);
            weights[k]    = __ldg(moe_src.topk_w + idx) * __ldg(moe_src.down_s2 + e);
            act_rows[k]   = __ldg(moe_src.pair_to_sorted + idx);
        }
        const size_t col_off = (size_t)tx * 16;
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            uint32_t dv[4][8];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                ld_v8_cs_u32(moe_src.dn_out + (size_t)act_rows[grp * 4 + u] * kHidden + col_off, dv[u]);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float w = weights[grp * 4 + u];
                const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(dv[u]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 df = __bfloat1622float2(dp[j]);
                    a[j * 2 + 0] = fmaf(df.x, w, a[j * 2 + 0]);
                    a[j * 2 + 1] = fmaf(df.y, w, a[j * 2 + 1]);
                }
            }
        }
        if (moe_src.sh_out && moe_src.sh_gate_raw) {
            const float sg = sigmoid_f32(__ldg(moe_src.sh_gate_raw + gt));
            uint32_t sv[8];
            ld_v8_cs_u32(moe_src.sh_out + (size_t)gt * kHidden + col_off, sv);
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(sv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 sf = __bfloat1622float2(sp[j]);
                a[j * 2 + 0] = fmaf(sg, sf.x, a[j * 2 + 0]);
                a[j * 2 + 1] = fmaf(sg, sf.y, a[j * 2 + 1]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            bp2[j] = __floats2bfloat162_rn(a[j * 2 + 0], a[j * 2 + 1]);
        }
    } else {
        ld_v8_cs_u32(block_out + (size_t)t * kHidden + tx * 16, bv);
        if (block_out_scale != nullptr) {
            const float4* sp = reinterpret_cast<const float4*>(block_out_scale) + tx * 4;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 sc = __ldg(sp + q);
                const float2 p0 = __bfloat1622float2(bp2[q * 2 + 0]);
                const float2 p1 = __bfloat1622float2(bp2[q * 2 + 1]);
                bp2[q * 2 + 0] = __floats2bfloat162_rn(p0.x * sc.x, p0.y * sc.y);
                bp2[q * 2 + 1] = __floats2bfloat162_rn(p1.x * sc.z, p1.y * sc.w);
            }
        }
    }

    __shared__ float sm_red[4][4];
    __shared__ float sm_inv[2];

    if (abl_u0 && abl_u1) {
        float d0 = 0.0f, d1 = 0.0f;
        const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 4;
        const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 a = __ldg(u0p + q), g = __ldg(u1p + q);
            const float2 p0 = __bfloat1622float2(bp2[q * 2 + 0]);
            const float2 p1 = __bfloat1622float2(bp2[q * 2 + 1]);
            d0 = fmaf(p0.x, a.x, fmaf(p0.y, a.y, fmaf(p1.x, a.z, fmaf(p1.y, a.w, d0))));
            d1 = fmaf(p0.x, g.x, fmaf(p0.y, g.y, fmaf(p1.x, g.z, fmaf(p1.y, g.w, d1))));
        }
        d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1);
        if (lane == 0) { sm_red[0][wid] = d0; sm_red[1][wid] = d1; }
        __syncthreads();
        if (wid == 0 && lane < 4) {
            float v0 = sm_red[0][lane], v1 = sm_red[1][lane];
            v0 += __shfl_xor_sync(0xFu, v0, 2); v0 += __shfl_xor_sync(0xFu, v0, 1);
            v1 += __shfl_xor_sync(0xFu, v1, 2); v1 += __shfl_xor_sync(0xFu, v1, 1);
            if (lane == 0) { sm_red[0][0] = -abl_a0 * v0; sm_red[1][0] = -abl_a1 * v1; }
        }
        __syncthreads();
        const float c0 = sm_red[0][0], c1 = sm_red[1][0];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 a = __ldg(u0p + q), g = __ldg(u1p + q);
            const float2 p0 = __bfloat1622float2(bp2[q * 2 + 0]);
            const float2 p1 = __bfloat1622float2(bp2[q * 2 + 1]);
            bp2[q * 2 + 0] = __floats2bfloat162_rn(fmaf(c1, g.x, fmaf(c0, a.x, p0.x)), fmaf(c1, g.y, fmaf(c0, a.y, p0.y)));
            bp2[q * 2 + 1] = __floats2bfloat162_rn(fmaf(c1, g.z, fmaf(c0, a.z, p1.x)), fmaf(c1, g.w, fmaf(c0, a.w, p1.y)));
        }
    }

    __nv_bfloat16* hy_t = hyper   + (size_t)t * kHCDim;
    __nv_bfloat16* xn_t = next_xn + (size_t)t * kHCDim;
    float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool do_inj = (next_W_inj != nullptr);

    // Process 2 streams at a time -> half nhv regs (<=64 regs -> 6-8 CTAs/SM), 263 GB/s v8_cs on hyper,
    // and 128-bit cached uint4 stores on next_xn so scratch_xn stays 100% L2-hot for bf16_linear down!
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int s0 = pair * 2;
        const int s1 = s0 + 1;
        __nv_bfloat16* hp0 = hy_t + s0 * kHidden + tx * 16;
        __nv_bfloat16* hp1 = hy_t + s1 * kHidden + tx * 16;
        uint32_t nhv0[8], nhv1[8];
        ld_v8_cs_u32(hp0, nhv0);
        ld_v8_cs_u32(hp1, nhv1);

        const float w0 = cur_w[s0], w1 = cur_w[s1];
        __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(nhv0);
        __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(nhv1);
        float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 b  = __bfloat1622float2(bp2[j]);
            const float2 f0 = __bfloat1622float2(p0[j]);
            const float2 f1 = __bfloat1622float2(p1[j]);
            p0[j] = __floats2bfloat162_rn(fmaf(b.x, w0, f0.x), fmaf(b.y, w0, f0.y));
            p1[j] = __floats2bfloat162_rn(fmaf(b.x, w1, f1.x), fmaf(b.y, w1, f1.y));
            const float2 x0 = __bfloat1622float2(p0[j]);
            const float2 x1 = __bfloat1622float2(p1[j]);
            ss0 = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, ss0));
            ss1 = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, ss1));
        }
        hc4_st_v8_cs_u32(hp0, nhv0);
        hc4_st_v8_cs_u32(hp1, nhv1);

        ss0 = warp_reduce_sum(ss0);
        ss1 = warp_reduce_sum(ss1);
        if (lane == 0) { sm_red[0][wid] = ss0; sm_red[1][wid] = ss1; }
        __syncthreads();
        if (wid == 0 && lane < 8) {
            const int ps = lane >> 2;
            const int w  = lane & 3;
            float v = sm_red[ps][w];
            v += __shfl_xor_sync(0xFFu, v, 2, 4);
            v += __shfl_xor_sync(0xFFu, v, 1, 4);
            if (w == 0) sm_inv[ps] = rsqrtf(v / (float)kHidden + kRmsEps);
        }
        __syncthreads();

        auto finish_stream = [&](int s, float inv, const uint32_t (&nhv)[8]) {
            uint32_t wv[8];
            ld_v8_u32(next_norm + (size_t)s * kHidden + tx * 16, wv);
            const __nv_bfloat162* nhp = reinterpret_cast<const __nv_bfloat162*>(nhv);
            const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(wv);
            uint32_t ov[8];
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 xf = __bfloat1622float2(nhp[j]);
                const float2 wf = __bfloat1622float2(wp2[j]);
                op[j] = __floats2bfloat162_rn(xf.x * inv * (1.0f + wf.x), xf.y * inv * (1.0f + wf.y));
            }
            // Cached 128-bit uint4 stores keep scratch_xn 100% L2-hot for bf16_linear down!
            uint4* xnp = reinterpret_cast<uint4*>(xn_t + s * kHidden + tx * 16);
            xnp[0] = make_uint4(ov[0], ov[1], ov[2], ov[3]);
            xnp[1] = make_uint4(ov[4], ov[5], ov[6], ov[7]);
            if (do_inj) {
                const int elem_off = s * kHidden + tx * 16;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t iv[8];
                    ld_v8_u32(next_W_inj + (size_t)k * kHCDim + elem_off, iv);
                    const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(iv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float2 x0 = __bfloat1622float2(op[j]);
                        const float2 w0 = __bfloat1622float2(ip[j]);
                        inj[k] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, inj[k]));
                    }
                }
            }
        };
        finish_stream(s0, sm_inv[0], nhv0);
        finish_stream(s1, sm_inv[1], nhv1);
        if (pair == 0) __syncthreads();
    }

    if (do_inj) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = warp_reduce_sum(inj[k]);
            if (lane == 0) sm_red[k][wid] = v;
        }
        __syncthreads();
        if (wid == 0 && lane < 16) {
            const int k = lane >> 2;
            const int w = lane & 3;
            float v = sm_red[k][w];
            v += __shfl_xor_sync(0xFFFFu, v, 2, 4);
            v += __shfl_xor_sync(0xFFFFu, v, 1, 4);
            if (w == 0) {
                inject_w_inout[(size_t)t * kHC + k] = 2.0f * sigmoid_f32(v * 0.25f);
            }
        }
    }
}

template <bool CS_HYPER = false>
__global__ void k_hc4_inject_add_norm_and_injw_v8(__nv_bfloat16* __restrict__ hyper,
                                                  const __nv_bfloat16* __restrict__ block_out,
                                                  float* __restrict__ inject_w_inout,
                                                  const __nv_bfloat16* __restrict__ next_norm,
                                                  const __nv_bfloat16* __restrict__ next_W_inj,
                                                  __nv_bfloat16* __restrict__ next_xn,
                                                  const float* __restrict__ abl_u0,
                                                  const float* __restrict__ abl_u1,
                                                  float abl_a0,
                                                  float abl_a1,
                                                  const float* __restrict__ block_out_scale = nullptr) {
    const int t    = blockIdx.x;
    const int tx   = threadIdx.x; // 0..127 -> 16 BF16 (32 bytes)
    const int lane = tx & 31, wid = tx >> 5;

    const float cur_w[4] = {
        __ldg(inject_w_inout + (size_t)t * kHC + 0),
        __ldg(inject_w_inout + (size_t)t * kHC + 1),
        __ldg(inject_w_inout + (size_t)t * kHC + 2),
        __ldg(inject_w_inout + (size_t)t * kHC + 3),
    };

    uint32_t bv[8];
    ld_v8_u32(block_out + (size_t)t * kHidden + tx * 16, bv);
    const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(bv);
    float bf[16];
    if (block_out_scale != nullptr) {
        const float4* sp = reinterpret_cast<const float4*>(block_out_scale) + tx * 4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 sc = __ldg(sp + q);
            float2 p0 = __bfloat1622float2(bp2[q * 2 + 0]);
            float2 p1 = __bfloat1622float2(bp2[q * 2 + 1]);
            p0 = __bfloat1622float2(__floats2bfloat162_rn(p0.x * sc.x, p0.y * sc.y));
            p1 = __bfloat1622float2(__floats2bfloat162_rn(p1.x * sc.z, p1.y * sc.w));
            bf[q * 4 + 0] = p0.x; bf[q * 4 + 1] = p0.y;
            bf[q * 4 + 2] = p1.x; bf[q * 4 + 3] = p1.y;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 p = __bfloat1622float2(bp2[j]);
            bf[j * 2 + 0] = p.x;
            bf[j * 2 + 1] = p.y;
        }
    }

    __shared__ float smem[4];
    __shared__ float sm_inj[4][4];

    if (abl_u0 && abl_u1) {
        float d0 = 0.0f, d1 = 0.0f;
        const float4* u0p = reinterpret_cast<const float4*>(abl_u0) + tx * 4;
        const float4* u1p = reinterpret_cast<const float4*>(abl_u1) + tx * 4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 a = __ldg(u0p + q), g = __ldg(u1p + q);
            d0 = fmaf(bf[q*4+0], a.x, fmaf(bf[q*4+1], a.y, fmaf(bf[q*4+2], a.z, fmaf(bf[q*4+3], a.w, d0))));
            d1 = fmaf(bf[q*4+0], g.x, fmaf(bf[q*4+1], g.y, fmaf(bf[q*4+2], g.z, fmaf(bf[q*4+3], g.w, d1))));
        }
        d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1);
        if (lane == 0) { sm_inj[0][wid] = d0; sm_inj[1][wid] = d1; }
        __syncthreads();
        if (wid == 0 && lane < 4) {
            float v0 = sm_inj[0][lane], v1 = sm_inj[1][lane];
            v0 += __shfl_xor_sync(0xFu, v0, 2); v0 += __shfl_xor_sync(0xFu, v0, 1);
            v1 += __shfl_xor_sync(0xFu, v1, 2); v1 += __shfl_xor_sync(0xFu, v1, 1);
            if (lane == 0) { sm_inj[0][0] = -abl_a0 * v0; sm_inj[1][0] = -abl_a1 * v1; }
        }
        __syncthreads();
        const float c0 = sm_inj[0][0], c1 = sm_inj[1][0];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 a = __ldg(u0p + q), g = __ldg(u1p + q);
            __nv_bfloat162 p0 = __floats2bfloat162_rn(fmaf(c1, g.x, fmaf(c0, a.x, bf[q*4+0])), fmaf(c1, g.y, fmaf(c0, a.y, bf[q*4+1])));
            __nv_bfloat162 p1 = __floats2bfloat162_rn(fmaf(c1, g.z, fmaf(c0, a.z, bf[q*4+2])), fmaf(c1, g.w, fmaf(c0, a.w, bf[q*4+3])));
            float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
            bf[q*4+0] = f0.x; bf[q*4+1] = f0.y; bf[q*4+2] = f1.x; bf[q*4+3] = f1.y;
        }
    }

    float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool do_inj = (next_W_inj != nullptr);
    __nv_bfloat16* hy_t = hyper   + (size_t)t * kHCDim;
    __nv_bfloat16* xn_t = next_xn + (size_t)t * kHCDim;

#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const float ws = cur_w[s];
        __nv_bfloat16* hp = hy_t + s * kHidden + tx * 16;
        uint32_t hv[8], wv[8];
        if constexpr (CS_HYPER) ld_v8_cs_u32(hp, hv);
        else                    ld_v8_u32_coherent(hp, hv);
        ld_v8_u32(next_norm + (size_t)s * kHidden + tx * 16, wv);
        const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(hv);
        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(wv);

        uint32_t nhv[8];
        __nv_bfloat162* nhp = reinterpret_cast<__nv_bfloat162*>(nhv);
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 f = __bfloat1622float2(hp2[j]);
            nhp[j] = __floats2bfloat162_rn(fmaf(bf[j * 2 + 0], ws, f.x), fmaf(bf[j * 2 + 1], ws, f.y));
            float2 xf = __bfloat1622float2(nhp[j]);
            ss = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss));
        }
        if constexpr (CS_HYPER) hc4_st_v8_cs_u32(hp, nhv);
        else                    st_v8_u32(hp, nhv);

        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[wid] = ss;
        __syncthreads();
        if (wid == 0 && lane < 4) {
            float v = smem[lane];
            v += __shfl_xor_sync(0xFu, v, 2);
            v += __shfl_xor_sync(0xFu, v, 1);
            if (lane == 0) smem[0] = rsqrtf(v / (float)kHidden + kRmsEps);
        }
        __syncthreads();
        const float inv = smem[0];

        uint32_t ov[8];
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 xf = __bfloat1622float2(nhp[j]);
            float2 wf = __bfloat1622float2(wp2[j]);
            op[j] = __floats2bfloat162_rn(xf.x * inv * (1.0f + wf.x), xf.y * inv * (1.0f + wf.y));
        }
        st_v8_u32(xn_t + s * kHidden + tx * 16, ov);

        if (do_inj) {
            const int elem_off = s * kHidden + tx * 16;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t iv[8];
                ld_v8_u32(next_W_inj + (size_t)k * kHCDim + elem_off, iv);
                const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(iv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 x0 = __bfloat1622float2(op[j]);
                    float2 w0 = __bfloat1622float2(ip[j]);
                    inj[k] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, inj[k]));
                }
            }
        }
    }

    if (do_inj) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v = warp_reduce_sum(inj[k]);
            if (lane == 0) sm_inj[k][wid] = v;
        }
        __syncthreads();
        if (wid == 0 && lane < 16) {
            int k = lane >> 2;
            int w = lane & 3;
            float v = sm_inj[k][w];
            v += __shfl_xor_sync(0xFFFFu, v, 2, 4);
            v += __shfl_xor_sync(0xFFFFu, v, 1, 4);
            if (w == 0) {
                inject_w_inout[(size_t)t * kHC + k] = 2.0f * sigmoid_f32(v * 0.25f);
            }
        }
    }
}

// ============================================================================
// Blackwell sm_110a Native tcgen05 BF16 Fused HC4 Up + Mix Kernel (Zero scratch_up!)
//   Computes: mixed_out[t, d] = 0.25 * sum_{s=0..3} xn[t, s, d] * sigmoid(silu(down[t]*0.25) @ W_up[s, d]^T)
//   - Fuses k_silu_div4_inplace + hc4_up (BF16 tcgen05, FP32 TMEM!) + k_hc4_mix_reduce_v8
//   - Eliminates 100% of scratch_up global write/read (2.56 GB @ 2K / 5.12 GB @ 4K!)
//   - Keeps scratch_xn (7-8 MiB) + W_down (4 MiB) + W_up (4 MiB) 100% HOT inside Thor's 24 MiB L2!
//   - 69 KiB SMEM + 128 TMEM cols + 128 threads -> 3 CTAs/SM (42 concurrent CTAs on 14 SMs)!
//   - Higher precision than lt_fp8 (keeps scratch_down in exact BF16, zero FP8 activation quant!)
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ uint64_t hc4_tc05_smem_desc(const void* smem_ptr, uint32_t lbo, uint32_t sbo, uint32_t swiz) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    return (uint64_t)((addr >> 4) & 0x3FFFu)
         | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16)
         | ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32)
         | (1ULL << 46)
         | ((uint64_t)(swiz & 7u) << 61);
}

__device__ __forceinline__ uint32_t hc4_tc05_idesc_bf16(uint32_t M, uint32_t N) {
    return (1u << 4) | (1u << 7) | (1u << 10)
         | (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

__device__ __forceinline__ void hc4_mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count));
}

__device__ __forceinline__ void hc4_mbar_wait(uint64_t* mbar, uint32_t parity) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("{\n.reg .pred P1;\nL_HC4_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n@!P1 bra L_HC4_WAIT;\n}\n"
                 :: "r"(a), "r"(parity));
}

__device__ __forceinline__ void hc4_cp_async_ca16(void* smem_dst, const void* gmem_src) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src));
}

__device__ __forceinline__ void hc4_tc05_mma_bf16(uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc, uint32_t en_d) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }\n"
                 :: "r"(tmem_d), "l"(da), "l"(db), "r"(idesc), "r"(en_d));
}

__device__ __forceinline__ void hc4_tc05_commit(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void hc4_tmem_ld16(uint32_t addr, uint32_t (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
                 : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),
                   "=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
                   "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),
                   "=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15])
                 : "r"(addr));
}

__device__ __forceinline__ void hc4_tmem_ld32(uint32_t addr, uint32_t (&r)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                 : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
                   "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15]),
                   "=r"(r[16]),"=r"(r[17]),"=r"(r[18]),"=r"(r[19]),"=r"(r[20]),"=r"(r[21]),"=r"(r[22]),"=r"(r[23]),
                   "=r"(r[24]),"=r"(r[25]),"=r"(r[26]),"=r"(r[27]),"=r"(r[28]),"=r"(r[29]),"=r"(r[30]),"=r"(r[31])
                 : "r"(addr));
}

__device__ __forceinline__ uint32_t hc4_pack_bf162_rn(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ uint32_t hc4_tc05_idesc_fp8(uint32_t M, uint32_t N) {
    // E4M3 x E4M3 -> FP32 TMEM: a_fmt=0 (E4M3), b_fmt=0 (E4M3), d_fmt=1 (F32 -> bit4=1)
    return (1u << 4) | (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

__device__ __forceinline__ void hc4_tc05_mma_fp8(uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc, uint32_t en_d) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }\n"
                 :: "r"(tmem_d), "l"(da), "l"(db), "r"(idesc), "r"(en_d));
}

__device__ __forceinline__ uint16_t hc4_f32x2_to_e4m3x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
    return out;
}

__device__ __forceinline__ void hc4_mbar_wait_u(uint64_t* mbar, uint32_t parity) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("{\n.reg .pred P1;\n$L_HC4W%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n@!P1 bra $L_HC4W%=;\n}\n"
                 :: "r"(a), "r"(parity));
}

__device__ __forceinline__ void hc4_mbar_expect_tx(uint64_t* mbar, uint32_t bytes) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes));
}

__device__ __forceinline__ void hc4_mbar_arrive(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}

__device__ __forceinline__ void hc4_tma_load_2d(void* smem_dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* mbar) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(sa), "l"(tmap), "r"(c0), "r"(c1), "r"(ma) : "memory");
}
#endif

static inline CUtensorMap hc4_get_bf16_tmap(const __nv_bfloat16* ptr, int rows, int box_rows) {
    struct Key {
        const void* ptr;
        int rows;
        int box_rows;
        bool operator==(const Key& o) const { return ptr == o.ptr && rows == o.rows && box_rows == o.box_rows; }
    };
    struct Hash {
        size_t operator()(const Key& k) const {
            return std::hash<const void*>()(k.ptr) ^ (std::hash<int>()(k.rows) * 0x9e3779b97f4a7c15ULL) ^ ((size_t)k.box_rows << 17);
        }
    };
    static std::mutex mu;
    static std::unordered_map<Key, CUtensorMap, Hash> cache;
    const int r_exact = std::max(1, rows);
    Key key{ptr, r_exact, box_rows};
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    CUtensorMap tm{};
    uint64_t gdim[2] = { (uint64_t)kHCDim, (uint64_t)r_exact };
    uint64_t gstr[1] = { (uint64_t)kHCDim * 2ull };
    uint32_t bdim[2] = { 64u, (uint32_t)box_rows };
    uint32_t estr[2] = { 1u, 1u };
    CUresult r = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<__nv_bfloat16*>(ptr),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "[pico-qwen4] hc4_get_bf16_tmap failed: %d (rows=%d box=%d)\n", (int)r, r_exact, box_rows);
        std::exit(1);
    }
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(key, tm);
    return tm;
}

static inline CUtensorMap hc4_get_fp8_tmap(const uint8_t* ptr, int rows, int box_rows) {
    struct Key {
        const void* ptr;
        int rows;
        int box_rows;
        bool operator==(const Key& o) const { return ptr == o.ptr && rows == o.rows && box_rows == o.box_rows; }
    };
    struct Hash {
        size_t operator()(const Key& k) const {
            return std::hash<const void*>()(k.ptr) ^ (std::hash<int>()(k.rows) * 0x9e3779b97f4a7c15ULL) ^ ((size_t)k.box_rows << 17);
        }
    };
    static std::mutex mu;
    static std::unordered_map<Key, CUtensorMap, Hash> cache;
    const int r_exact = std::max(1, rows);
    Key key{ptr, r_exact, box_rows};
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    CUtensorMap tm{};
    uint64_t gdim[2] = { (uint64_t)kHCDim, (uint64_t)r_exact };
    uint64_t gstr[1] = { (uint64_t)kHCDim };
    uint32_t bdim[2] = { 128u, (uint32_t)box_rows };
    uint32_t estr[2] = { 1u, 1u };
    CUresult r = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(ptr),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "[pico-qwen4] hc4_get_fp8_tmap failed: %d (rows=%d box=%d)\n", (int)r, r_exact, box_rows);
        std::exit(1);
    }
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(key, tm);
    return tm;
}

// Wave-20B: 100%-Peak (217.2 TF!) M=128 x N=256 x K=32 4-Stage 2D-TMA FP8 tcgen05 HC4 Down Kernel!
//   - A = X_fp8 [ts, 8192] (M=128 tokens/tile), B = W_down_fp8 [256, 8192] (N=256 full rank!)
//   - Runs full-width N=256 FP8 tcgen05 (2x throughput of N=64, 4x BF16 N=64!), ZERO w_down_bf16 dequant!
//   - Direct fused SiLU/4 + FP8 quant when SPLIT_K1=true; coalesced L2 part_f32 store when SPLIT_K1=false!
constexpr int kHc4DownFp8Tc05Smem = 197120; // 192.5 KiB <= 227 KiB: sm_X(64K) + sm_W(128K) + mbars

template <bool FULL_M, bool SPLIT_K1>
__global__ void __launch_bounds__(320, 1)
k_hc4_down_fp8_tc05_splitk(const __grid_constant__ CUtensorMap tm_X, // [ts,  8192] FP8, box {128, 128}
                           const __grid_constant__ CUtensorMap tm_W, // [256, 8192] FP8, box {128, 128}
                           const float* __restrict__ w_row_scale,    // [256] (used when SPLIT_K1)
                           const float* __restrict__ xn_xsc,         // [ts]  (used when SPLIT_K1)
                           float* __restrict__ part_f32,             // [split_k, ts, 256] (used when !SPLIT_K1)
                           uint8_t* __restrict__ d_fp8,              // [ts, 256] (used when SPLIT_K1)
                           float* __restrict__ d_xsc,                // [ts]      (used when SPLIT_K1)
                           int ts,
                           int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int t_base = (int)blockIdx.x * 128;
    if (!FULL_M && t_base >= ts) return;
    const int sk      = SPLIT_K1 ? 0 : (int)blockIdx.y;
    const int s_begin = SPLIT_K1 ? 0 : ((sk * 64) / split_k);
    const int s_end   = SPLIT_K1 ? 64 : (((sk + 1) * 64) / split_k);
    const int n_steps = s_end - s_begin;

    const int tid  = threadIdx.x; // 0..319 (Warps 0..7 epilogue, Warp 8 TMA, Warp 9 MMA)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_X          = sm + 0;                                   //  64 KiB: 4 x 16 KiB
    uint8_t*  sm_W          = sm + 65536;                               // 128 KiB: 4 x 32 KiB
    uint64_t* mbar_ready    = reinterpret_cast<uint64_t*>(sm + 196608); // [4]
    uint64_t* mbar_free     = reinterpret_cast<uint64_t*>(sm + 196640); // [4]
    uint64_t* mbar_mma_done = reinterpret_cast<uint64_t*>(sm + 196672); // [1]
    uint32_t* sm_tmem       = reinterpret_cast<uint32_t*>(sm + 196680); // [1]

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            hc4_mbar_init(&mbar_ready[s], 1);
            hc4_mbar_init(&mbar_free[s],  1);
        }
        hc4_mbar_init(mbar_mma_done, 1);
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tbase = *sm_tmem;

    if (wid == 8) {
        if (lane == 0) {
            for (int it = 0; it < n_steps; ++it) {
                const int st = it & 3;
                if (it >= 4) {
                    hc4_mbar_wait_u(&mbar_free[st], (uint32_t)(((it - 4) >> 2) & 1));
                }
                const int k0 = (s_begin + it) << 7;
                uint8_t* sx = sm_X + st * 16384;
                uint8_t* sw = sm_W + st * 32768;
                hc4_mbar_expect_tx(&mbar_ready[st], 49152u);
                hc4_tma_load_2d(sx,         &tm_X, k0, t_base, &mbar_ready[st]);
                hc4_tma_load_2d(sw + 0,     &tm_W, k0, 0,      &mbar_ready[st]);
                hc4_tma_load_2d(sw + 16384, &tm_W, k0, 128,    &mbar_ready[st]);
            }
        }
    } else if (wid == 9) {
        if (lane == 0) {
            const uint32_t id_f8 = hc4_tc05_idesc_fp8(128, 256);
            for (int it = 0; it < n_steps; ++it) {
                const int st = it & 3;
                hc4_mbar_wait_u(&mbar_ready[st], (uint32_t)((it >> 2) & 1));
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint8_t* sx = sm_X + st * 16384;
                const uint8_t* sw = sm_W + st * 32768;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t da = hc4_tc05_smem_desc(sx + ks * 32, 0, 8 * 128, 2);
                    const uint64_t db = hc4_tc05_smem_desc(sw + ks * 32, 0, 8 * 128, 2);
                    hc4_tc05_mma_fp8(tbase, da, db, id_f8, (it > 0 || ks > 0) ? 1u : 0u);
                }
                hc4_tc05_commit(&mbar_free[st]);
            }
            hc4_tc05_commit(mbar_mma_done);
        }
    } else {
        hc4_mbar_wait_u(mbar_mma_done, 0u);
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        const int wg   = wid >> 2; // 0..1 (cols 0..127 vs 128..255)
        const int lwid = wid & 3;  // 0..3
        const int r    = lwid * 32 + lane; // 0..127 (token row within tile)
        const uint32_t trow = tbase + (uint32_t)(wg * 128) + ((uint32_t)(lwid * 32) << 16);

        // Reuse sm_W (128 KiB = [128 rows][64 float4s]) for 0-overhead coalesced store/quant!
        float4* sm_out4 = reinterpret_cast<float4*>(sm_W);
        const int r_sw  = r & 7;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t v[32];
            hc4_tmem_ld32(trow + (uint32_t)(p * 32), v);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            const int c4_base = wg * 32 + p * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sm_out4[r * 64 + ((c4_base + k) ^ r_sw)] = make_float4(
                    __uint_as_float(v[k * 4 + 0]), __uint_as_float(v[k * 4 + 1]),
                    __uint_as_float(v[k * 4 + 2]), __uint_as_float(v[k * 4 + 3]));
            }
        }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");

        if constexpr (SPLIT_K1) {
            // Direct fused per-token scale + SiLU(x*0.25) + FP8 quant! (8 warps x 16 iters = 128 tokens)
            float4 ws0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 ws1 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            if (w_row_scale != nullptr) {
                ws0 = *reinterpret_cast<const float4*>(w_row_scale + lane * 8 + 0);
                ws1 = *reinterpret_cast<const float4*>(w_row_scale + lane * 8 + 4);
            }
#pragma unroll 1
            for (int it = 0; it < 16; ++it) {
                const int rr = it * 8 + wid;
                const int g_tok = t_base + rr;
                if (FULL_M || g_tok < ts) {
                    const float xsc = __ldg(xn_xsc + g_tok) * 0.25f;
                    const int sw = rr & 7;
                    const float4 a0 = sm_out4[rr * 64 + ((lane * 2 + 0) ^ sw)];
                    const float4 a1 = sm_out4[rr * 64 + ((lane * 2 + 1) ^ sw)];
                    float vals[8] = {
                        silu_f32(a0.x * ws0.x * xsc), silu_f32(a0.y * ws0.y * xsc),
                        silu_f32(a0.z * ws0.z * xsc), silu_f32(a0.w * ws0.w * xsc),
                        silu_f32(a1.x * ws1.x * xsc), silu_f32(a1.y * ws1.y * xsc),
                        silu_f32(a1.z * ws1.z * xsc), silu_f32(a1.w * ws1.w * xsc)
                    };
                    float amax = fmaxf(fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
                                       fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
                    amax = warp_reduce_max(amax);
                    const float sc     = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
                    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
                    if (lane == 0) d_xsc[g_tok] = sc;
                    const uint16_t p0 = hc4_f32x2_to_e4m3x2(vals[0] * inv_sc, vals[1] * inv_sc);
                    const uint16_t p1 = hc4_f32x2_to_e4m3x2(vals[2] * inv_sc, vals[3] * inv_sc);
                    const uint16_t p2 = hc4_f32x2_to_e4m3x2(vals[4] * inv_sc, vals[5] * inv_sc);
                    const uint16_t p3 = hc4_f32x2_to_e4m3x2(vals[6] * inv_sc, vals[7] * inv_sc);
                    reinterpret_cast<uint2*>(d_fp8 + (size_t)g_tok * kHCRank)[lane] =
                        make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
                }
            }
        } else {
            // 100% coalesced float4 store to L2-hot part_f32[sk, t_base..t_base+127, 256] (4 tokens/iter x 32 iters)
            const int tok_in_it = tid >> 6; // 0..3
            const int c4        = tid & 63; // 0..63
            float4* dst_base    = reinterpret_cast<float4*>(part_f32 + ((size_t)sk * ts + t_base) * kHCRank);
#pragma unroll
            for (int it = 0; it < 32; ++it) {
                const int rr = it * 4 + tok_in_it;
                if (FULL_M || (t_base + rr < ts)) {
                    dst_base[(size_t)rr * 64 + c4] = sm_out4[rr * 64 + (c4 ^ (rr & 7))];
                }
            }
        }
    }

    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;\n" :: "r"(tbase));
    }
#else
    (void)tm_X; (void)tm_W; (void)w_row_scale; (void)xn_xsc; (void)part_f32;
    (void)d_fp8; (void)d_xsc; (void)ts; (void)split_k;
#endif
}

__global__ void k_hc4_down_fp8_reduce_silu_quant(const float* __restrict__ part_f32,    // [split_k, ts, 256]
                                                 const float* __restrict__ w_row_scale, // [256]
                                                 const float* __restrict__ xn_xsc,      // [ts]
                                                 uint8_t* __restrict__ d_fp8,           // [ts, 256]
                                                 float* __restrict__ d_xsc,             // [ts]
                                                 int ts,
                                                 int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * 8 + wid;
    if (r >= ts) return;
    const size_t stride = (size_t)ts * kHCRank;
    const float* base   = part_f32 + (size_t)r * kHCRank + lane * 8;
    float4 a0 = *reinterpret_cast<const float4*>(base + 0);
    float4 a1 = *reinterpret_cast<const float4*>(base + 4);
    for (int sk = 1; sk < split_k; ++sk) {
        const float* p = base + (size_t)sk * stride;
        const float4 b0 = *reinterpret_cast<const float4*>(p + 0);
        const float4 b1 = *reinterpret_cast<const float4*>(p + 4);
        a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
        a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
    }
    const float xsc = __ldg(xn_xsc + r) * 0.25f;
    float4 ws0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 ws1 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (w_row_scale != nullptr) {
        ws0 = *reinterpret_cast<const float4*>(w_row_scale + lane * 8 + 0);
        ws1 = *reinterpret_cast<const float4*>(w_row_scale + lane * 8 + 4);
    }
    float vals[8] = {
        silu_f32(a0.x * ws0.x * xsc), silu_f32(a0.y * ws0.y * xsc),
        silu_f32(a0.z * ws0.z * xsc), silu_f32(a0.w * ws0.w * xsc),
        silu_f32(a1.x * ws1.x * xsc), silu_f32(a1.y * ws1.y * xsc),
        silu_f32(a1.z * ws1.z * xsc), silu_f32(a1.w * ws1.w * xsc)
    };
    float amax = fmaxf(fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
                       fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
    amax = warp_reduce_max(amax);
    const float sc     = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) d_xsc[r] = sc;
    const uint16_t p0 = hc4_f32x2_to_e4m3x2(vals[0] * inv_sc, vals[1] * inv_sc);
    const uint16_t p1 = hc4_f32x2_to_e4m3x2(vals[2] * inv_sc, vals[3] * inv_sc);
    const uint16_t p2 = hc4_f32x2_to_e4m3x2(vals[4] * inv_sc, vals[5] * inv_sc);
    const uint16_t p3 = hc4_f32x2_to_e4m3x2(vals[6] * inv_sc, vals[7] * inv_sc);
    reinterpret_cast<uint2*>(d_fp8 + (size_t)r * kHCRank)[lane] =
        make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
#else
    (void)part_f32; (void)w_row_scale; (void)xn_xsc; (void)d_fp8; (void)d_xsc; (void)ts; (void)split_k;
#endif
}

__device__ __forceinline__ float4 hc4_ld_v4_cg_f32(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ float hc4_silu_tanh(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
    return x * fmaf(0.5f, t, 0.5f);
}

// Wave-26F: On-the-Fly BF16->FP8 SMEM Quant + 217.2 TF FP8 tcgen05 M128xN256 HC4 Down!
//   - ZERO global xn_fp8 buffer (0 DRAM/L2 overhead on inj_norm_w — stays at 220ms!)
//   - Warps 0..7 read L2-hot scratch_xn (BF16) via 256-bit ld_v8_u32 -> quantize directly into 128B-swizzled sm_X FP8!
//   - Warp 8 TMA-loads W_down (FP8, ZERO fp8_dequant_to_bf16!), Warp 9 fires 217.2 TF FP8 tcgen05 M128xN256!
//   - In-kernel last-CTA Split-K reduce + fused SiLU(x*0.25) + per-token FP8 quant -> ZERO second kernel launch!
constexpr int kHc4DownFp8OnflySmem = 197632; // 193.0 KiB <= 227 KiB

template <bool FULL_M>
__global__ void __launch_bounds__(320, 1)
k_hc4_down_fp8_onfly_tc05(const __nv_bfloat16* __restrict__ scratch_xn, // [ts, 8192] BF16 (L2-hot!)
                          const float* __restrict__ xn_xsc,             // [ts] per-token FP8 scale (amax/448)
                          const __grid_constant__ CUtensorMap tm_W,     // [256, 8192] FP8, box {128, 128}
                          const float* __restrict__ w_row_scale,        // [256]
                          float* __restrict__ part_f32,                 // [split_k, ts, 256]
                          int32_t* __restrict__ done_cnt,               // [32] persistent zeroed counters
                          uint8_t* __restrict__ d_fp8,                  // [ts, 256]
                          float* __restrict__ d_xsc,                    // [ts]
                          int ts,
                          int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int m_tile = (int)blockIdx.x;
    const int t_base = m_tile * 128;
    if (!FULL_M && t_base >= ts) return;
    const int sk      = (int)blockIdx.y;
    const int s_begin = (sk * 64) / split_k;
    const int s_end   = ((sk + 1) * 64) / split_k;
    const int n_steps = s_end - s_begin;

    const int tid  = threadIdx.x; // 0..319 (Warps 0..7 BF16->FP8 + epilogue, Warp 8 TMA W, Warp 9 MMA)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_X          = sm + 0;                                   //  64 KiB: 4 x 16 KiB FP8 (SWIZZLE_128B!)
    uint8_t*  sm_W          = sm + 65536;                               // 128 KiB: 4 x 32 KiB FP8 (TMA SWIZZLE_128B!)
    uint64_t* mbar_x_ready  = reinterpret_cast<uint64_t*>(sm + 196608); // [4] count = 8 (1/warp)
    uint64_t* mbar_w_ready  = reinterpret_cast<uint64_t*>(sm + 196640); // [4] count = 1 (TMA expect_tx 32768)
    uint64_t* mbar_free     = reinterpret_cast<uint64_t*>(sm + 196672); // [4] count = 1 (tcgen05.commit)
    uint64_t* mbar_mma_done = reinterpret_cast<uint64_t*>(sm + 196704); // [1] count = 1
    uint32_t* sm_tmem       = reinterpret_cast<uint32_t*>(sm + 196712); // [1]
    int32_t*  sm_is_last    = reinterpret_cast<int32_t*>(sm + 196716);  // [1]
    float*    sm_inv_xsc    = reinterpret_cast<float*>(sm + 196736);    // [128] = 512 B (ends 197,248 <= 197,632!)

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            hc4_mbar_init(&mbar_x_ready[s], 8);
            hc4_mbar_init(&mbar_w_ready[s], 1);
            hc4_mbar_init(&mbar_free[s],    1);
        }
        hc4_mbar_init(mbar_mma_done, 1);
        *sm_is_last = 0;
    }
    if (tid < 128) {
        const int g_tok = t_base + tid;
        const float sc  = (FULL_M || g_tok < ts) ? __ldg(xn_xsc + g_tok) : 0.0f;
        sm_inv_xsc[tid] = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tbase = *sm_tmem;

    if (wid == 8) {
        if (lane == 0) {
            for (int it = 0; it < n_steps; ++it) {
                const int st = it & 3;
                if (it >= 4) {
                    hc4_mbar_wait_u(&mbar_free[st], (uint32_t)(((it - 4) >> 2) & 1));
                }
                const int k0 = (s_begin + it) << 7;
                uint8_t* sw = sm_W + st * 32768;
                hc4_mbar_expect_tx(&mbar_w_ready[st], 32768u);
                hc4_tma_load_2d(sw + 0,     &tm_W, k0, 0,   &mbar_w_ready[st]);
                hc4_tma_load_2d(sw + 16384, &tm_W, k0, 128, &mbar_w_ready[st]);
            }
        }
    } else if (wid == 9) {
        if (lane == 0) {
            const uint32_t id_f8 = hc4_tc05_idesc_fp8(128, 256);
            for (int it = 0; it < n_steps; ++it) {
                const int st = it & 3;
                const uint32_t par = (uint32_t)((it >> 2) & 1);
                hc4_mbar_wait_u(&mbar_x_ready[st], par);
                hc4_mbar_wait_u(&mbar_w_ready[st], par);
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint8_t* sx = sm_X + st * 16384;
                const uint8_t* sw = sm_W + st * 32768;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t da = hc4_tc05_smem_desc(sx + ks * 32, 0, 8 * 128, 2);
                    const uint64_t db = hc4_tc05_smem_desc(sw + ks * 32, 0, 8 * 128, 2);
                    hc4_tc05_mma_fp8(tbase, da, db, id_f8, (it > 0 || ks > 0) ? 1u : 0u);
                }
                hc4_tc05_commit(&mbar_free[st]);
            }
            hc4_tc05_commit(mbar_mma_done);
        }
    } else {
        // Warps 0..7 (256 threads): On-the-fly L2-hot BF16 -> 128B-swizzled FP8 into sm_X!
        const int r_sub  = tid >> 3; // 0..31 (32 rows/pass x 4 passes = 128 rows)
        const int c16    = tid & 7;  // 0..7  (8 threads x 16 BF16 = 256B coalesced ld_v8!)
        const int sw_col = (c16 ^ (r_sub & 7)) * 16;
        const float inv_r[4] = {
            sm_inv_xsc[0 * 32 + r_sub], sm_inv_xsc[1 * 32 + r_sub],
            sm_inv_xsc[2 * 32 + r_sub], sm_inv_xsc[3 * 32 + r_sub]
        };
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

        for (int it = 0; it < n_steps; ++it) {
            const int st = it & 3;
            if (it >= 4) {
                hc4_mbar_wait_u(&mbar_free[st], (uint32_t)(((it - 4) >> 2) & 1));
            }
            const int k0 = (s_begin + it) << 7;
            uint8_t* sx = sm_X + st * 16384;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = p * 32 + r_sub;
                const int g_tok = t_base + r;
                uint4 qv = z4;
                if (FULL_M || g_tok < ts) {
                    uint32_t raw[8];
                    ld_v8_u32(scratch_xn + (size_t)g_tok * kHCDim + k0 + c16 * 16, raw);
                    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(raw);
                    const float iv = inv_r[p];
                    const float2 f0 = __bfloat1622float2(bp[0]), f1 = __bfloat1622float2(bp[1]);
                    const float2 f2 = __bfloat1622float2(bp[2]), f3 = __bfloat1622float2(bp[3]);
                    const float2 f4 = __bfloat1622float2(bp[4]), f5 = __bfloat1622float2(bp[5]);
                    const float2 f6 = __bfloat1622float2(bp[6]), f7 = __bfloat1622float2(bp[7]);
                    qv = make_uint4(
                        (uint32_t)hc4_f32x2_to_e4m3x2(f0.x * iv, f0.y * iv) | ((uint32_t)hc4_f32x2_to_e4m3x2(f1.x * iv, f1.y * iv) << 16),
                        (uint32_t)hc4_f32x2_to_e4m3x2(f2.x * iv, f2.y * iv) | ((uint32_t)hc4_f32x2_to_e4m3x2(f3.x * iv, f3.y * iv) << 16),
                        (uint32_t)hc4_f32x2_to_e4m3x2(f4.x * iv, f4.y * iv) | ((uint32_t)hc4_f32x2_to_e4m3x2(f5.x * iv, f5.y * iv) << 16),
                        (uint32_t)hc4_f32x2_to_e4m3x2(f6.x * iv, f6.y * iv) | ((uint32_t)hc4_f32x2_to_e4m3x2(f7.x * iv, f7.y * iv) << 16));
                }
                *reinterpret_cast<uint4*>(sx + r * 128 + sw_col) = qv;
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncwarp();
            if (lane == 0) hc4_mbar_arrive(&mbar_x_ready[st]);
        }

        // Epilogue: Drain TMEM -> sm_W -> in-kernel Split-K reduce -> scale + SiLU(x*0.25) + FP8 quant!
        hc4_mbar_wait_u(mbar_mma_done, 0u);
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        const int wg   = wid >> 2; // 0..1
        const int lwid = wid & 3;  // 0..3
        const int r    = lwid * 32 + lane; // 0..127
        const uint32_t trow = tbase + (uint32_t)(wg * 128) + ((uint32_t)(lwid * 32) << 16);

        float4* sm_out4 = reinterpret_cast<float4*>(sm_W);
        const int r_sw  = r & 7;
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            uint32_t v[32];
            hc4_tmem_ld32(trow + (uint32_t)(p * 32), v);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            const int c4_base = wg * 32 + p * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sm_out4[r * 64 + ((c4_base + k) ^ r_sw)] = make_float4(
                    __uint_as_float(v[k * 4 + 0]), __uint_as_float(v[k * 4 + 1]),
                    __uint_as_float(v[k * 4 + 2]), __uint_as_float(v[k * 4 + 3]));
            }
        }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");

        bool do_fuse = (split_k == 1);
        if (split_k > 1) {
            const int tok_in_it = tid >> 6; // 0..3
            const int c4        = tid & 63; // 0..63
            float4* dst_base    = reinterpret_cast<float4*>(part_f32 + ((size_t)sk * ts + t_base) * kHCRank);
#pragma unroll 1
            for (int it = 0; it < 32; ++it) {
                const int rr = it * 4 + tok_in_it;
                if (FULL_M || (t_base + rr < ts)) {
                    dst_base[(size_t)rr * 64 + c4] = sm_out4[rr * 64 + (c4 ^ (rr & 7))];
                }
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            if (tid == 0) {
                __threadfence();
                const int old = atomicAdd(done_cnt + m_tile, 1);
                if (old == split_k - 1) {
                    atomicExch(done_cnt + m_tile, 0);
                    *sm_is_last = 1;
                }
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            do_fuse = (*sm_is_last != 0);
        }

        if (do_fuse) {
            float4 ws0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 ws1 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            if (w_row_scale != nullptr) {
                ws0 = *reinterpret_cast<const float4*>(w_row_scale + lane * 8 + 0);
                ws1 = *reinterpret_cast<const float4*>(w_row_scale + lane * 8 + 4);
            }
            const size_t sk_stride = (size_t)ts * kHCRank;
#pragma unroll 1
            for (int it = 0; it < 16; ++it) {
                const int rr    = it * 8 + wid;
                const int g_tok = t_base + rr;
                if (FULL_M || g_tok < ts) {
                    const float xsc = __ldg(xn_xsc + g_tok) * 0.25f;
                    const int sw = rr & 7;
                    float4 a0 = sm_out4[rr * 64 + ((lane * 2 + 0) ^ sw)];
                    float4 a1 = sm_out4[rr * 64 + ((lane * 2 + 1) ^ sw)];
                    for (int s = 0; s < split_k; ++s) {
                        if (s == sk) continue;
                        const float* p = part_f32 + (size_t)s * sk_stride + (size_t)g_tok * kHCRank + lane * 8;
                        const float4 b0 = hc4_ld_v4_cg_f32(p + 0);
                        const float4 b1 = hc4_ld_v4_cg_f32(p + 4);
                        a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
                        a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
                    }
                    float vals[8] = {
                        hc4_silu_tanh(a0.x * ws0.x * xsc), hc4_silu_tanh(a0.y * ws0.y * xsc),
                        hc4_silu_tanh(a0.z * ws0.z * xsc), hc4_silu_tanh(a0.w * ws0.w * xsc),
                        hc4_silu_tanh(a1.x * ws1.x * xsc), hc4_silu_tanh(a1.y * ws1.y * xsc),
                        hc4_silu_tanh(a1.z * ws1.z * xsc), hc4_silu_tanh(a1.w * ws1.w * xsc)
                    };
                    float amax = fmaxf(fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
                                       fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
                    amax = warp_reduce_max(amax);
                    const float sc     = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
                    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
                    if (lane == 0) d_xsc[g_tok] = sc;
                    const uint16_t p0 = hc4_f32x2_to_e4m3x2(vals[0] * inv_sc, vals[1] * inv_sc);
                    const uint16_t p1 = hc4_f32x2_to_e4m3x2(vals[2] * inv_sc, vals[3] * inv_sc);
                    const uint16_t p2 = hc4_f32x2_to_e4m3x2(vals[4] * inv_sc, vals[5] * inv_sc);
                    const uint16_t p3 = hc4_f32x2_to_e4m3x2(vals[6] * inv_sc, vals[7] * inv_sc);
                    reinterpret_cast<uint2*>(d_fp8 + (size_t)g_tok * kHCRank)[lane] =
                        make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
                }
            }
        }
    }

    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;\n" :: "r"(tbase));
    }
#else
    (void)scratch_xn; (void)xn_xsc; (void)tm_W; (void)w_row_scale; (void)part_f32; (void)done_cnt; (void)d_fp8; (void)d_xsc; (void)ts; (void)split_k;
#endif
}

// Wave-20C: 100%-Peak (108.6 TF!) M=128 (X_bf16) x N=256 (W_down_bf16) 4-Stage 2D-TMA BF16 tcgen05 HC4 Down!
//   - ZERO xn_fp8 quantization (0 overhead on inj_norm_w, 100% ZERO PRECISION LOSS!)
//   - Full-width N=256 BF16 tcgen05 (2x throughput of N=64, 2x faster than cuBLAS bf16_linear!)
//   - In-kernel last-CTA Split-K reduction + fused SiLU(x*0.25) + per-token FP8 quant -> ZERO second kernel launch!
constexpr int kHc4DownBf16M128N256Smem = 197120; // 192.5 KiB <= 227 KiB

template <bool FULL_M>
__global__ void __launch_bounds__(320, 1)
k_hc4_down_bf16_m128n256_tc05(const __grid_constant__ CUtensorMap tm_X, // [ts,  8192] BF16, box {64, 128}
                              const __grid_constant__ CUtensorMap tm_W, // [256, 8192] BF16, box {64, 128}
                              float* __restrict__ part_f32,             // [split_k, ts, 256]
                              int32_t* __restrict__ done_cnt,           // [16] persistent zeroed counters
                              uint8_t* __restrict__ d_fp8,              // [ts, 256]
                              float* __restrict__ d_xsc,                // [ts]
                              int ts,
                              int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int m_tile = (int)blockIdx.x;
    const int t_base = m_tile * 128;
    if (!FULL_M && t_base >= ts) return;
    const int sk      = (int)blockIdx.y;
    const int s_begin = (sk * 128) / split_k;
    const int s_end   = ((sk + 1) * 128) / split_k;
    const int n_steps = s_end - s_begin;

    const int tid  = threadIdx.x; // 0..319 (Warps 0..7 epilogue, Warp 8 TMA, Warp 9 MMA)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_X          = sm + 0;                                   //  64 KiB: 4 x 16 KiB
    uint8_t*  sm_W          = sm + 65536;                               // 128 KiB: 4 x 32 KiB
    uint64_t* mbar_ready    = reinterpret_cast<uint64_t*>(sm + 196608); // [4]
    uint64_t* mbar_free     = reinterpret_cast<uint64_t*>(sm + 196640); // [4]
    uint64_t* mbar_mma_done = reinterpret_cast<uint64_t*>(sm + 196672); // [1]
    uint32_t* sm_tmem       = reinterpret_cast<uint32_t*>(sm + 196680); // [1]
    int32_t*  sm_is_last    = reinterpret_cast<int32_t*>(sm + 196684);  // [1]

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            hc4_mbar_init(&mbar_ready[s], 1);
            hc4_mbar_init(&mbar_free[s],  1);
        }
        hc4_mbar_init(mbar_mma_done, 1);
        *sm_is_last = 0;
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tbase = *sm_tmem;

    if (wid == 8) {
        if (lane == 0) {
            for (int it = 0; it < n_steps; ++it) {
                const int st = it & 3;
                if (it >= 4) {
                    hc4_mbar_wait_u(&mbar_free[st], (uint32_t)(((it - 4) >> 2) & 1));
                }
                const int k0 = (s_begin + it) << 6; // 64 BF16 = 128B per step!
                uint8_t* sx = sm_X + st * 16384;
                uint8_t* sw = sm_W + st * 32768;
                hc4_mbar_expect_tx(&mbar_ready[st], 49152u);
                hc4_tma_load_2d(sx,         &tm_X, k0, t_base, &mbar_ready[st]);
                hc4_tma_load_2d(sw + 0,     &tm_W, k0, 0,      &mbar_ready[st]);
                hc4_tma_load_2d(sw + 16384, &tm_W, k0, 128,    &mbar_ready[st]);
            }
        }
    } else if (wid == 9) {
        if (lane == 0) {
            const uint32_t id_bf = hc4_tc05_idesc_bf16(128, 256);
            for (int it = 0; it < n_steps; ++it) {
                const int st = it & 3;
                hc4_mbar_wait_u(&mbar_ready[st], (uint32_t)((it >> 2) & 1));
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint8_t* sx = sm_X + st * 16384;
                const uint8_t* sw = sm_W + st * 32768;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t da = hc4_tc05_smem_desc(sx + ks * 32, 0, 8 * 128, 2);
                    const uint64_t db = hc4_tc05_smem_desc(sw + ks * 32, 0, 8 * 128, 2);
                    hc4_tc05_mma_bf16(tbase, da, db, id_bf, (it > 0 || ks > 0) ? 1u : 0u);
                }
                hc4_tc05_commit(&mbar_free[st]);
            }
            hc4_tc05_commit(mbar_mma_done);
        }
    } else {
        hc4_mbar_wait_u(mbar_mma_done, 0u);
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        const int wg   = wid >> 2; // 0..1 (cols 0..127 vs 128..255)
        const int lwid = wid & 3;  // 0..3
        const int r    = lwid * 32 + lane; // 0..127
        const uint32_t trow = tbase + (uint32_t)(wg * 128) + ((uint32_t)(lwid * 32) << 16);

        float4* sm_out4 = reinterpret_cast<float4*>(sm_W);
        const int r_sw  = r & 7;
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            uint32_t v[32];
            hc4_tmem_ld32(trow + (uint32_t)(p * 32), v);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            const int c4_base = wg * 32 + p * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sm_out4[r * 64 + ((c4_base + k) ^ r_sw)] = make_float4(
                    __uint_as_float(v[k * 4 + 0]), __uint_as_float(v[k * 4 + 1]),
                    __uint_as_float(v[k * 4 + 2]), __uint_as_float(v[k * 4 + 3]));
            }
        }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");

        bool do_fuse = (split_k == 1);
        if (split_k > 1) {
            const int tok_in_it = tid >> 6; // 0..3
            const int c4        = tid & 63; // 0..63
            float4* dst_base    = reinterpret_cast<float4*>(part_f32 + ((size_t)sk * ts + t_base) * kHCRank);
#pragma unroll 1
            for (int it = 0; it < 32; ++it) {
                const int rr = it * 4 + tok_in_it;
                if (FULL_M || (t_base + rr < ts)) {
                    dst_base[(size_t)rr * 64 + c4] = sm_out4[rr * 64 + (c4 ^ (rr & 7))];
                }
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            if (tid == 0) {
                __threadfence();
                const int old = atomicAdd(done_cnt + m_tile, 1);
                if (old == split_k - 1) {
                    atomicExch(done_cnt + m_tile, 0);
                    *sm_is_last = 1;
                }
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            do_fuse = (*sm_is_last != 0);
        }

        if (do_fuse) {
            // Last arriving CTA reduces the other (split_k-1) L2-hot partials right on top of its own sm_out4!
            const size_t sk_stride = (size_t)ts * kHCRank;
#pragma unroll 1
            for (int it = 0; it < 16; ++it) {
                const int rr    = it * 8 + wid;
                const int g_tok = t_base + rr;
                if (FULL_M || g_tok < ts) {
                    const int sw = rr & 7;
                    float4 a0 = sm_out4[rr * 64 + ((lane * 2 + 0) ^ sw)];
                    float4 a1 = sm_out4[rr * 64 + ((lane * 2 + 1) ^ sw)];
                    for (int s = 0; s < split_k; ++s) {
                        if (s == sk) continue;
                        const float* p = part_f32 + (size_t)s * sk_stride + (size_t)g_tok * kHCRank + lane * 8;
                        const float4 b0 = hc4_ld_v4_cg_f32(p + 0);
                        const float4 b1 = hc4_ld_v4_cg_f32(p + 4);
                        a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
                        a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
                    }
                    float vals[8] = {
                        hc4_silu_tanh(a0.x * 0.25f), hc4_silu_tanh(a0.y * 0.25f),
                        hc4_silu_tanh(a0.z * 0.25f), hc4_silu_tanh(a0.w * 0.25f),
                        hc4_silu_tanh(a1.x * 0.25f), hc4_silu_tanh(a1.y * 0.25f),
                        hc4_silu_tanh(a1.z * 0.25f), hc4_silu_tanh(a1.w * 0.25f)
                    };
                    float amax = fmaxf(fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
                                       fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
                    amax = warp_reduce_max(amax);
                    const float sc     = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
                    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
                    if (lane == 0) d_xsc[g_tok] = sc;
                    const uint16_t p0 = hc4_f32x2_to_e4m3x2(vals[0] * inv_sc, vals[1] * inv_sc);
                    const uint16_t p1 = hc4_f32x2_to_e4m3x2(vals[2] * inv_sc, vals[3] * inv_sc);
                    const uint16_t p2 = hc4_f32x2_to_e4m3x2(vals[4] * inv_sc, vals[5] * inv_sc);
                    const uint16_t p3 = hc4_f32x2_to_e4m3x2(vals[6] * inv_sc, vals[7] * inv_sc);
                    reinterpret_cast<uint2*>(d_fp8 + (size_t)g_tok * kHCRank)[lane] =
                        make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
                }
            }
        }
    }

    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;\n" :: "r"(tbase));
    }
#else
    (void)tm_X; (void)tm_W; (void)part_f32; (void)done_cnt; (void)d_fp8; (void)d_xsc; (void)ts; (void)split_k;
#endif
}

// Wave-23C: 2x-L2-Reuse M=256 (2x128 X_bf16) x N=256 (shared W_down_bf16) 3-Stage 2D-TMA BF16 tcgen05 HC4 Down!
//   - Cuts W_down_bf16 L2 read traffic IN HALF vs M=128 (breaks the 520 GB/s Thor L2 ceiling!)
//   - Exact 512 TMEM cols (2x256) + 192.5 KiB <= 227 KiB SMEM + exact 14-SM wave Split-K!
//   - In-kernel last-CTA reduction + fused SiLU(x*0.25) + per-token FP8 quant -> ZERO second launch & ZERO precision loss!
constexpr int kHc4DownBf16M256N256Smem = 197120; // 192.5 KiB: 3x(32K sm_X + 32K sm_W) = 192K + mbars

template <bool FULL_M>
__global__ void __launch_bounds__(320, 1)
k_hc4_down_bf16_m256n256_tc05(const __grid_constant__ CUtensorMap tm_X, // [ts,  8192] BF16, box {64, 128}
                              const __grid_constant__ CUtensorMap tm_W, // [256, 8192] BF16, box {64, 128}
                              float* __restrict__ part_f32,             // [split_k, ts, 256]
                              int32_t* __restrict__ done_cnt,           // [16] persistent zeroed counters
                              uint8_t* __restrict__ d_fp8,              // [ts, 256]
                              float* __restrict__ d_xsc,                // [ts]
                              int ts,
                              int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int m_tile = (int)blockIdx.x;
    const int t_base = m_tile * 256;
    if (!FULL_M && t_base >= ts) return;
    const int sk      = (int)blockIdx.y;
    const int s_begin = (sk * 128) / split_k;
    const int s_end   = ((sk + 1) * 128) / split_k;
    const int n_steps = s_end - s_begin;

    const int tid  = threadIdx.x; // 0..319 (Warps 0..7 epilogue, Warp 8 TMA, Warp 9 MMA)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_X          = sm + 0;                                   //  96 KiB: 3 x 32 KiB
    uint8_t*  sm_W          = sm + 98304;                               //  96 KiB: 3 x 32 KiB
    uint64_t* mbar_ready    = reinterpret_cast<uint64_t*>(sm + 196608); // [3]
    uint64_t* mbar_free     = reinterpret_cast<uint64_t*>(sm + 196640); // [3]
    uint64_t* mbar_mma_done = reinterpret_cast<uint64_t*>(sm + 196672); // [1]
    uint32_t* sm_tmem       = reinterpret_cast<uint32_t*>(sm + 196680); // [1]
    int32_t*  sm_is_last    = reinterpret_cast<int32_t*>(sm + 196684);  // [1]

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            hc4_mbar_init(&mbar_ready[s], 1);
            hc4_mbar_init(&mbar_free[s],  1);
        }
        hc4_mbar_init(mbar_mma_done, 1);
        *sm_is_last = 0;
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tbase = *sm_tmem;

    if (wid == 8) {
        if (lane == 0) {
            int st = 0;
            uint32_t par_free = 0u;
            for (int it = 0; it < n_steps; ++it) {
                if (it >= 3) {
                    hc4_mbar_wait_u(&mbar_free[st], par_free);
                }
                const int k0 = (s_begin + it) << 6;
                uint8_t* sx = sm_X + st * 32768;
                uint8_t* sw = sm_W + st * 32768;
                hc4_mbar_expect_tx(&mbar_ready[st], 65536u);
                hc4_tma_load_2d(sx + 0,     &tm_X, k0, t_base,       &mbar_ready[st]);
                hc4_tma_load_2d(sx + 16384, &tm_X, k0, t_base + 128, &mbar_ready[st]);
                hc4_tma_load_2d(sw + 0,     &tm_W, k0, 0,            &mbar_ready[st]);
                hc4_tma_load_2d(sw + 16384, &tm_W, k0, 128,          &mbar_ready[st]);
                if (++st == 3) { st = 0; if (it >= 3) par_free ^= 1u; }
            }
        }
    } else if (wid == 9) {
        if (lane == 0) {
            const uint32_t id_bf = hc4_tc05_idesc_bf16(128, 256);
            int st = 0;
            uint32_t par_rdy = 0u;
            for (int it = 0; it < n_steps; ++it) {
                hc4_mbar_wait_u(&mbar_ready[st], par_rdy);
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint8_t* sx = sm_X + st * 32768;
                const uint8_t* sw = sm_W + st * 32768;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t db  = hc4_tc05_smem_desc(sw + ks * 32,         0, 8 * 128, 2);
                    const uint64_t da0 = hc4_tc05_smem_desc(sx + 0     + ks * 32, 0, 8 * 128, 2);
                    const uint64_t da1 = hc4_tc05_smem_desc(sx + 16384 + ks * 32, 0, 8 * 128, 2);
                    const uint32_t acc = (it > 0 || ks > 0) ? 1u : 0u;
                    hc4_tc05_mma_bf16(tbase + 0u,   da0, db, id_bf, acc);
                    hc4_tc05_mma_bf16(tbase + 256u, da1, db, id_bf, acc);
                }
                hc4_tc05_commit(&mbar_free[st]);
                if (++st == 3) { st = 0; par_rdy ^= 1u; }
            }
            hc4_tc05_commit(mbar_mma_done);
        }
    } else {
        hc4_mbar_wait_u(mbar_mma_done, 0u);
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        const int wg   = wid >> 2; // 0..1 (cols 0..127 vs 128..255)
        const int lwid = wid & 3;  // 0..3
        const int r    = lwid * 32 + lane; // 0..127
        const int r_sw = r & 7;
        float4* sm_out4 = reinterpret_cast<float4*>(sm); // 128 KiB scratch (safe after mma_done!)

        auto drain_half_to_smem = [&](int h) {
            const uint32_t trow = tbase + (uint32_t)(h * 256 + wg * 128) + ((uint32_t)(lwid * 32) << 16);
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                uint32_t v[32];
                hc4_tmem_ld32(trow + (uint32_t)(p * 32), v);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                const int c4_base = wg * 32 + p * 8;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sm_out4[r * 64 + ((c4_base + k) ^ r_sw)] = make_float4(
                        __uint_as_float(v[k * 4 + 0]), __uint_as_float(v[k * 4 + 1]),
                        __uint_as_float(v[k * 4 + 2]), __uint_as_float(v[k * 4 + 3]));
                }
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
        };

        auto quant_from_smem_half = [&](int h, bool add_part) {
            const int h_base = t_base + h * 128;
            const size_t sk_stride = (size_t)ts * kHCRank;
#pragma unroll 1
            for (int it = 0; it < 16; ++it) {
                const int rr    = it * 8 + wid;
                const int g_tok = h_base + rr;
                if (FULL_M || g_tok < ts) {
                    float4 a0, a1;
                    if (!add_part || h == 1) {
                        const int sw = rr & 7;
                        a0 = sm_out4[rr * 64 + ((lane * 2 + 0) ^ sw)];
                        a1 = sm_out4[rr * 64 + ((lane * 2 + 1) ^ sw)];
                    } else {
                        const float* p0 = part_f32 + (size_t)0 * sk_stride + (size_t)g_tok * kHCRank + lane * 8;
                        a0 = hc4_ld_v4_cg_f32(p0 + 0);
                        a1 = hc4_ld_v4_cg_f32(p0 + 4);
                    }
                    if (add_part) {
                        const int s_start = (h == 1) ? 0 : 1;
                        for (int s = s_start; s < split_k; ++s) {
                            if (h == 1 && s == sk) continue;
                            const float* p = part_f32 + (size_t)s * sk_stride + (size_t)g_tok * kHCRank + lane * 8;
                            const float4 b0 = hc4_ld_v4_cg_f32(p + 0);
                            const float4 b1 = hc4_ld_v4_cg_f32(p + 4);
                            a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
                            a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
                        }
                    }
                    float vals[8] = {
                        hc4_silu_tanh(a0.x * 0.25f), hc4_silu_tanh(a0.y * 0.25f),
                        hc4_silu_tanh(a0.z * 0.25f), hc4_silu_tanh(a0.w * 0.25f),
                        hc4_silu_tanh(a1.x * 0.25f), hc4_silu_tanh(a1.y * 0.25f),
                        hc4_silu_tanh(a1.z * 0.25f), hc4_silu_tanh(a1.w * 0.25f)
                    };
                    float amax = fmaxf(fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
                                       fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
                    amax = warp_reduce_max(amax);
                    const float sc     = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
                    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
                    if (lane == 0) d_xsc[g_tok] = sc;
                    const uint16_t p0 = hc4_f32x2_to_e4m3x2(vals[0] * inv_sc, vals[1] * inv_sc);
                    const uint16_t p1 = hc4_f32x2_to_e4m3x2(vals[2] * inv_sc, vals[3] * inv_sc);
                    const uint16_t p2 = hc4_f32x2_to_e4m3x2(vals[4] * inv_sc, vals[5] * inv_sc);
                    const uint16_t p3 = hc4_f32x2_to_e4m3x2(vals[6] * inv_sc, vals[7] * inv_sc);
                    reinterpret_cast<uint2*>(d_fp8 + (size_t)g_tok * kHCRank)[lane] =
                        make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
                }
            }
        };

        if (split_k == 1) {
            drain_half_to_smem(0);
            quant_from_smem_half(0, false);
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            if (FULL_M || (t_base + 128 < ts)) {
                drain_half_to_smem(1);
                quant_from_smem_half(1, false);
            }
        } else {
            const int tok_in_it = tid >> 6; // 0..3
            const int c4        = tid & 63; // 0..63
            for (int h = 0; h < 2; ++h) {
                const int h_base = t_base + h * 128;
                if (!FULL_M && h_base >= ts) break;
                drain_half_to_smem(h);
                float4* dst_base = reinterpret_cast<float4*>(part_f32 + ((size_t)sk * ts + h_base) * kHCRank);
#pragma unroll 1
                for (int it = 0; it < 32; ++it) {
                    const int rr = it * 4 + tok_in_it;
                    if (FULL_M || (h_base + rr < ts)) {
                        dst_base[(size_t)rr * 64 + c4] = sm_out4[rr * 64 + (c4 ^ (rr & 7))];
                    }
                }
                asm volatile("bar.sync 1, 256;\n" ::: "memory");
            }
            if (tid == 0) {
                __threadfence();
                const int old = atomicAdd(done_cnt + m_tile, 1);
                if (old == split_k - 1) {
                    atomicExch(done_cnt + m_tile, 0);
                    *sm_is_last = 1;
                }
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            if (*sm_is_last != 0) {
                if (FULL_M || (t_base + 128 < ts)) {
                    // sm_out4 currently holds half=1 of this sk! Reduce half=1 first, then half=0!
                    quant_from_smem_half(1, true);
                    quant_from_smem_half(0, true);
                } else {
                    // Only half=0 existed, and sm_out4 holds half=0 of this sk!
                    const size_t sk_stride = (size_t)ts * kHCRank;
#pragma unroll 1
                    for (int it = 0; it < 16; ++it) {
                        const int rr    = it * 8 + wid;
                        const int g_tok = t_base + rr;
                        if (g_tok < ts) {
                            const int sw = rr & 7;
                            float4 a0 = sm_out4[rr * 64 + ((lane * 2 + 0) ^ sw)];
                            float4 a1 = sm_out4[rr * 64 + ((lane * 2 + 1) ^ sw)];
                            for (int s = 0; s < split_k; ++s) {
                                if (s == sk) continue;
                                const float* p = part_f32 + (size_t)s * sk_stride + (size_t)g_tok * kHCRank + lane * 8;
                                const float4 b0 = hc4_ld_v4_cg_f32(p + 0);
                                const float4 b1 = hc4_ld_v4_cg_f32(p + 4);
                                a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
                                a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
                            }
                            float vals[8] = {
                                hc4_silu_tanh(a0.x * 0.25f), hc4_silu_tanh(a0.y * 0.25f),
                                hc4_silu_tanh(a0.z * 0.25f), hc4_silu_tanh(a0.w * 0.25f),
                                hc4_silu_tanh(a1.x * 0.25f), hc4_silu_tanh(a1.y * 0.25f),
                                hc4_silu_tanh(a1.z * 0.25f), hc4_silu_tanh(a1.w * 0.25f)
                            };
                            float amax = fmaxf(fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
                                               fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
                            amax = warp_reduce_max(amax);
                            const float sc     = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
                            const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
                            if (lane == 0) d_xsc[g_tok] = sc;
                            const uint16_t p0 = hc4_f32x2_to_e4m3x2(vals[0] * inv_sc, vals[1] * inv_sc);
                            const uint16_t p1 = hc4_f32x2_to_e4m3x2(vals[2] * inv_sc, vals[3] * inv_sc);
                            const uint16_t p2 = hc4_f32x2_to_e4m3x2(vals[4] * inv_sc, vals[5] * inv_sc);
                            const uint16_t p3 = hc4_f32x2_to_e4m3x2(vals[6] * inv_sc, vals[7] * inv_sc);
                            reinterpret_cast<uint2*>(d_fp8 + (size_t)g_tok * kHCRank)[lane] =
                                make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tbase));
    }
#else
    (void)tm_X; (void)tm_W; (void)part_f32; (void)done_cnt; (void)d_fp8; (void)d_xsc; (void)ts; (void)split_k;
#endif
}

// Wave-18B: 1-Wave Warp-Specialized 4-Stage 2D TMA Blackwell tcgen05 BF16 Split-K HC4 Down Kernel!
//   - M=256 (2x128), N=64, K_step=64, Split-K=2 @ kTile=448 -> dim3(7, 2) = 14 CTAs = EXACT 1.0 WAVE on 14 SMs!
//   - 4-stage SMEM ring (160.25 KiB) + Warp 8 TMA + Warp 9 tcgen05 MMA -> 100% hardware pipeline overlap!
//   - 100% coalesced FP32 partial store to L2-hot part_f32 (896 KiB @ ts=448, split_k=2), ZERO extra quantization!
constexpr int kHc4DownSplitKSmem = 164096; // 160.25 KiB <= 227 KiB!

template <bool FULL_N>
__global__ void __launch_bounds__(320, 1)
k_hc4_down_bf16_tcgen05_splitk(const __grid_constant__ CUtensorMap tm_W, // [256, 8192] BF16, box {64, 128}
                               const __grid_constant__ CUtensorMap tm_X, // [ts,  8192] BF16, box {64, 64}
                               float* __restrict__ part_f32,             // [split_k, ts, 256]
                               int ts,
                               int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int t_base = (int)blockIdx.x * 64;
    if (!FULL_N && t_base >= ts) return;
    const int sk       = (int)blockIdx.y;
    const int k_per_sk = kHCDim / split_k;
    const int k_start  = sk * k_per_sk;
    const int k_steps  = k_per_sk >> 6;

    const int tid  = threadIdx.x; // 0..319 (Warps 0..7 epilogue, Warp 8 TMA, Warp 9 MMA)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W          = sm + 0;                                   // 128 KiB: 4 x 32 KiB
    uint8_t*  sm_X          = sm + 131072;                              //  32 KiB: 4 x  8 KiB
    uint64_t* mbar_ready    = reinterpret_cast<uint64_t*>(sm + 163840); // [4]
    uint64_t* mbar_free     = reinterpret_cast<uint64_t*>(sm + 163872); // [4]
    uint64_t* mbar_mma_done = reinterpret_cast<uint64_t*>(sm + 163904); // [1]
    uint32_t* sm_tmem       = reinterpret_cast<uint32_t*>(sm + 163912); // [1]

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            hc4_mbar_init(&mbar_ready[s], 1);
            hc4_mbar_init(&mbar_free[s],  1);
        }
        hc4_mbar_init(mbar_mma_done, 1);
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tbase = *sm_tmem;

    if (wid == 8) {
        if (lane == 0) {
            for (int s = 0; s < k_steps; ++s) {
                const int st = s & 3;
                if (s >= 4) {
                    hc4_mbar_wait_u(&mbar_free[st], (uint32_t)(((s - 4) >> 2) & 1));
                }
                const int k0 = k_start + (s << 6);
                uint8_t* sw = sm_W + st * 32768;
                uint8_t* sx = sm_X + st * 8192;
                hc4_mbar_expect_tx(&mbar_ready[st], 40960u);
                hc4_tma_load_2d(sw + 0,     &tm_W, k0, 0,      &mbar_ready[st]);
                hc4_tma_load_2d(sw + 16384, &tm_W, k0, 128,    &mbar_ready[st]);
                hc4_tma_load_2d(sx,         &tm_X, k0, t_base, &mbar_ready[st]);
            }
        }
    } else if (wid == 9) {
        if (lane == 0) {
            const uint32_t id_bf = hc4_tc05_idesc_bf16(128, 64);
            for (int s = 0; s < k_steps; ++s) {
                const int st = s & 3;
                hc4_mbar_wait_u(&mbar_ready[st], (uint32_t)((s >> 2) & 1));
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint8_t* sw0 = sm_W + st * 32768;
                const uint8_t* sw1 = sw0 + 16384;
                const uint8_t* sx  = sm_X + st * 8192;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t da0 = hc4_tc05_smem_desc(sw0 + ks * 32, 0, 8 * 128, 2);
                    const uint64_t da1 = hc4_tc05_smem_desc(sw1 + ks * 32, 0, 8 * 128, 2);
                    const uint64_t db  = hc4_tc05_smem_desc(sx  + ks * 32, 0, 8 * 128, 2);
                    const uint32_t acc = (s > 0 || ks > 0) ? 1u : 0u;
                    hc4_tc05_mma_bf16(tbase + 0u,  da0, db, id_bf, acc);
                    hc4_tc05_mma_bf16(tbase + 64u, da1, db, id_bf, acc);
                }
                hc4_tc05_commit(&mbar_free[st]);
            }
            hc4_tc05_commit(mbar_mma_done);
        }
    } else {
        hc4_mbar_wait_u(mbar_mma_done, 0u);
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        const int wg   = wid >> 2; // 0..1
        const int lwid = wid & 3;  // 0..3
        const uint32_t trow = tbase + (uint32_t)(wg * 64) + ((uint32_t)(lwid * 32) << 16);
        uint32_t r0[32], r1[32];
        hc4_tmem_ld32(trow + 0u,  r0);
        hc4_tmem_ld32(trow + 32u, r1);
        asm volatile("tcgen05.wait::ld.sync.aligned;\n");

        float* dst = part_f32 + ((size_t)sk * ts + t_base) * kHCRank + tid;
        if constexpr (FULL_N) {
#pragma unroll
            for (int j = 0; j < 32; ++j) dst[(size_t)j * kHCRank]        = __uint_as_float(r0[j]);
#pragma unroll
            for (int j = 0; j < 32; ++j) dst[(size_t)(32 + j) * kHCRank] = __uint_as_float(r1[j]);
        } else {
            const int lim = min(64, ts - t_base);
            for (int j = 0; j < min(32, lim); ++j)      dst[(size_t)j * kHCRank]        = __uint_as_float(r0[j]);
            for (int j = 0; j < max(0, lim - 32); ++j)  dst[(size_t)(32 + j) * kHCRank] = __uint_as_float(r1[j]);
        }
    }

    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;\n" :: "r"(tbase));
    }
#else
    (void)tm_W; (void)tm_X; (void)part_f32; (void)ts; (void)split_k;
#endif
}

// Tiny 0-barrier 1-warp-per-token Split-K reduce + silu(x*0.25) + per-token FP8 E4M3 quant from L2-hot part_f32!
// Grid = (ts + 7) / 8 (56 CTAs = 4x14 waves @ ts=448!), Block = 256 (8 warps = 8 tokens/CTA)
__global__ void k_hc4_down_splitk_reduce_silu_quant(const float* __restrict__ part_f32, // [split_k, ts, 256]
                                                    uint8_t* __restrict__ d_fp8,        // [ts, 256]
                                                    float* __restrict__ d_xsc,          // [ts]
                                                    int ts,
                                                    int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * 8 + wid;
    if (r >= ts) return;
    const size_t stride = (size_t)ts * kHCRank;
    const float* base   = part_f32 + (size_t)r * kHCRank + lane * 8;
    float4 a0 = *reinterpret_cast<const float4*>(base + 0);
    float4 a1 = *reinterpret_cast<const float4*>(base + 4);
    for (int sk = 1; sk < split_k; ++sk) {
        const float* p = base + (size_t)sk * stride;
        const float4 b0 = *reinterpret_cast<const float4*>(p + 0);
        const float4 b1 = *reinterpret_cast<const float4*>(p + 4);
        a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
        a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
    }
    float vals[8] = {
        silu_f32(a0.x * 0.25f), silu_f32(a0.y * 0.25f), silu_f32(a0.z * 0.25f), silu_f32(a0.w * 0.25f),
        silu_f32(a1.x * 0.25f), silu_f32(a1.y * 0.25f), silu_f32(a1.z * 0.25f), silu_f32(a1.w * 0.25f)
    };
    float amax = fmaxf(fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
                       fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sc     = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) d_xsc[r] = sc;
    uint16_t p0 = hc4_f32x2_to_e4m3x2(vals[0] * inv_sc, vals[1] * inv_sc);
    uint16_t p1 = hc4_f32x2_to_e4m3x2(vals[2] * inv_sc, vals[3] * inv_sc);
    uint16_t p2 = hc4_f32x2_to_e4m3x2(vals[4] * inv_sc, vals[5] * inv_sc);
    uint16_t p3 = hc4_f32x2_to_e4m3x2(vals[6] * inv_sc, vals[7] * inv_sc);
    reinterpret_cast<uint2*>(d_fp8 + (size_t)r * kHCRank)[lane] =
        make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
#else
    (void)part_f32; (void)d_fp8; (void)d_xsc; (void)ts; (void)split_k;
#endif
}

// Tiny 1-pass per-token silu(x*0.25) + FP8 E4M3 quantization of scratch_down [ts, 256] (eliminates 16x redundant work!)
// Grid = (ts + 7) / 8, Block = 256 (8 warps = 8 tokens/CTA, 32 lanes x 8 BF16 = 256 exact!)
__global__ void k_hc4_silu_quant_down_fp8(const __nv_bfloat16* __restrict__ scratch_down, // [ts, 256]
                                          uint8_t* __restrict__ d_fp8,                    // [ts, 256]
                                          float* __restrict__ d_xsc,                      // [ts]
                                          int ts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * 8 + wid;
    if (r >= ts) return;
    uint4 v = __ldg(reinterpret_cast<const uint4*>(scratch_down + (size_t)r * kHCRank) + lane);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    float vals[8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b[j]);
        float v0 = hc4_silu_tanh(f.x * 0.25f);
        float v1 = hc4_silu_tanh(f.y * 0.25f);
        vals[j * 2 + 0] = v0;
        vals[j * 2 + 1] = v1;
        amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sc     = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) d_xsc[r] = sc;
    uint16_t p0 = hc4_f32x2_to_e4m3x2(vals[0] * inv_sc, vals[1] * inv_sc);
    uint16_t p1 = hc4_f32x2_to_e4m3x2(vals[2] * inv_sc, vals[3] * inv_sc);
    uint16_t p2 = hc4_f32x2_to_e4m3x2(vals[4] * inv_sc, vals[5] * inv_sc);
    uint16_t p3 = hc4_f32x2_to_e4m3x2(vals[6] * inv_sc, vals[7] * inv_sc);
    uint2 q8 = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
    reinterpret_cast<uint2*>(d_fp8 + (size_t)r * kHCRank)[lane] = q8;
#else
    (void)scratch_down; (void)d_fp8; (void)d_xsc; (void)ts;
#endif
}

// Wave-6E-2 v2: Native Blackwell sm_110a tcgen05 BF16 Fused HC4 Down + SiLU(x/4) + Per-Token FP8 Quant!
//   - Reads L2-hot pre-dequantized BF16 w_down_bf16 [256, 8192] (4 MiB, dequantized ONCE in 0.8ms!) via 100% cp.async.ca (0 software conversion!)
//   - Eliminates cuBLAS bf16_linear, scratch_down round-trip, and k_hc4_silu_quant_down_fp8!
//   - Scales cleanly down to L2-hot kTile=384/448/512/896 so scratch_xn NEVER spills to DRAM!
//   - Grid = ((ts + N_TOK - 1) / N_TOK), Block = 256, SMEM = 82 KiB -> 2 CTAs/SM!
constexpr int kHc4DownTc05Smem = 83968; // 82 KiB: sm_W[2] 64K (reused as sm_out 64K) + sm_X[2] 16K + meta
template <int N_TOK, bool FULL_N>
__global__ void __launch_bounds__(256, 2)
k_hc4_down_silu_quant_tcgen05(const __nv_bfloat16* __restrict__ w_down_bf16, // [256, 8192] BF16 (L2-hot!)
                              const __nv_bfloat16* __restrict__ scratch_xn,  // [ts, 8192] BF16 (L2-hot!)
                              uint8_t* __restrict__ d_fp8,                   // [ts, 256] FP8 E4M3
                              float* __restrict__ d_xsc,                     // [ts] FP32
                              int ts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    static_assert(N_TOK == 32 || N_TOK == 64, "N_TOK must be 32 or 64");
    const int t_base = (int)blockIdx.x * N_TOK;
    if (!FULL_N && t_base >= ts) return;
    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int wg   = wid >> 2;    // 0..1 (half of W_down: 0..127 vs 128..255)
    const int lwid = wid & 3;     // 0..3

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W    = sm + 0;                                  // 64 KiB: 2 x 32 KiB ([2 halves][128][64 BF16])
    uint8_t*  sm_X    = sm + 65536;                              // 16 KiB: 2 x 8 KiB  ([N_TOK][64 BF16])
    uint64_t* mbar    = reinterpret_cast<uint64_t*>(sm + 81920); // [2]
    uint32_t* sm_tmem = reinterpret_cast<uint32_t*>(sm + 81936); // [1]

    if (tid == 0) {
        hc4_mbar_init(&mbar[0], 1);
        hc4_mbar_init(&mbar[1], 1);
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(sa), "n"(N_TOK * 2));
    }
    __syncthreads();

    const uint32_t tbase = *sm_tmem;
    const uint32_t id_bf = hc4_tc05_idesc_bf16(128, (uint32_t)N_TOK);

    // 100% hardware cp.async.ca coords: 256 threads = 32 rows x 8 (16B = 8 BF16)
    const int xr0 = tid >> 3; // 0..31
    const int xc  = tid & 7;  // 0..7
    const int xsw = (xc ^ (xr0 & 7)) * 16;

    auto load_stage = [&](int buf, int k_step) {
        const int k0 = k_step * 64;
        uint8_t* sx = sm_X + buf * 8192 + xr0 * 128 + xsw;
#pragma unroll
        for (int p = 0; p < (N_TOK / 32); ++p) {
            const int r = p * 32 + xr0;
            uint8_t* dst = sx + p * 32 * 128;
            if (FULL_N || (t_base + r < ts)) {
                hc4_cp_async_ca16(dst, scratch_xn + (size_t)(t_base + r) * kHCDim + k0 + xc * 8);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        uint8_t* sw = sm_W + buf * 32768 + xr0 * 128 + xsw;
        const __nv_bfloat16* wsrc = w_down_bf16 + (size_t)xr0 * kHCDim + k0 + xc * 8;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            hc4_cp_async_ca16(sw + p * 32 * 128, wsrc + (size_t)(p * 32) * kHCDim);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_mma = [&](int buf, int k_step) {
        const uint8_t* sw0 = sm_W + buf * 32768;
        const uint8_t* sw1 = sw0 + 16384;
        const uint8_t* sx  = sm_X + buf * 8192;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint64_t da0 = hc4_tc05_smem_desc(sw0 + ks * 32, 0, 8 * 128, 2);
            const uint64_t da1 = hc4_tc05_smem_desc(sw1 + ks * 32, 0, 8 * 128, 2);
            const uint64_t db  = hc4_tc05_smem_desc(sx  + ks * 32, 0, 8 * 128, 2);
            const uint32_t acc = (k_step > 0 || ks > 0) ? 1u : 0u;
            hc4_tc05_mma_bf16(tbase + 0u,              da0, db, id_bf, acc);
            hc4_tc05_mma_bf16(tbase + (uint32_t)N_TOK, da1, db, id_bf, acc);
        }
        hc4_tc05_commit(&mbar[buf]);
    };

    // Prologue: stage k_step = 0 into buf 0
    load_stage(0, 0);
    asm volatile("cp.async.wait_group 0; fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    constexpr int kSteps = kHCDim / 64; // 128
#pragma unroll 1
    for (int k_step = 0; k_step < kSteps; ++k_step) {
        const int cur = k_step & 1;
        const int nxt = cur ^ 1;
        if (tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            issue_mma(cur, k_step);
        }
        if (k_step + 1 < kSteps) {
            if (k_step >= 1) {
                hc4_mbar_wait_u(&mbar[nxt], (uint32_t)(((k_step - 1) >> 1) & 1));
            }
            load_stage(nxt, k_step + 1);
            asm volatile("cp.async.wait_group 0; fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();
        }
    }

    hc4_mbar_wait_u(&mbar[1], (uint32_t)(((kSteps - 1) >> 1) & 1));
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    // Epilogue: BOTH warpgroups drain Half 0 (tid 0..127) and Half 1 (tid 128..255) simultaneously -> sm_out[N_TOK][256]!
    float* sm_out = reinterpret_cast<float*>(sm_W);
    const uint32_t trow = tbase + (uint32_t)(wg * N_TOK) + ((lwid * 32) << 16);
    {
        uint32_t r0[32];
        hc4_tmem_ld32(trow + 0u, r0);
        asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            sm_out[j * 256 + tid] = silu_f32(__uint_as_float(r0[j]) * 0.25f);
        }
        if constexpr (N_TOK == 64) {
            uint32_t r1[32];
            hc4_tmem_ld32(trow + 32u, r1);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                sm_out[(32 + j) * 256 + tid] = silu_f32(__uint_as_float(r1[j]) * 0.25f);
            }
        }
    }
    __syncthreads();

    // Per-token FP8 E4M3 quantization: 8 warps = 8 tokens/iter x (N_TOK/8) iters!
#pragma unroll
    for (int it = 0; it < (N_TOK / 8); ++it) {
        const int r = it * 8 + wid;
        const int g_tok = t_base + r;
        if (FULL_N || g_tok < ts) {
            const float* row = sm_out + r * 256 + lane * 8;
            const float4 v0 = *reinterpret_cast<const float4*>(row + 0);
            const float4 v1 = *reinterpret_cast<const float4*>(row + 4);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                               fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const float sc     = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
            const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
            if (lane == 0) d_xsc[g_tok] = sc;
            const uint16_t p0 = hc4_f32x2_to_e4m3x2(v0.x * inv_sc, v0.y * inv_sc);
            const uint16_t p1 = hc4_f32x2_to_e4m3x2(v0.z * inv_sc, v0.w * inv_sc);
            const uint16_t p2 = hc4_f32x2_to_e4m3x2(v1.x * inv_sc, v1.y * inv_sc);
            const uint16_t p3 = hc4_f32x2_to_e4m3x2(v1.z * inv_sc, v1.w * inv_sc);
            reinterpret_cast<uint2*>(d_fp8 + (size_t)g_tok * kHCRank)[lane] =
                make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
        }
    }

    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" :: "r"(tbase), "n"(N_TOK * 2));
    }
#else
    (void)w_down_bf16; (void)scratch_xn; (void)d_fp8; (void)d_xsc; (void)ts;
#endif
}

// Wave-4C: Single-Wave Persistent 14-SM Double-Buffered-TMEM + 256-bit v8 Row-Major Epilogue!
//   - Pins ALL 128 KiB of w_up_fp8[4, 128, 256] in sm_W across consecutive 64-token chunks (~9x SMEM reuse!)
//   - Splits 512 TMEM cols into TWO 256-col ping-pong buffers (4 streams x 64 tokens each):
//       Tensor Core FP8 MMAs for chunk i+1 overlap 100% with 256-bit v8 row-major epilogue of chunk i!
//   - Transposes TMEM u[4][32][128] FP32 (64 KiB, 0-bank-conflict float4 XOR swizzle!) via pipelined pair ld16!
//   - Eliminates ALL sm_ep & sm_out staging: 4x concurrent 256-bit ld_v8_cs_u32 + direct 256-bit st_v8(_cs)_u32!
//   - FULL64=true specializes ts%64==0 with zero bounds predicates (0 stack frame, 0 spills)!
//   - Exact same MMA + (u * (ws * xsc)) + FMA order -> 100% BIT-EXACT (0-ULP diff!)
constexpr int kHc4UpMixTc05V3Smem = 231680; // 226.25 KiB <= 227 KiB: sm_W(128K)+sm_D[2](32K)+sm_u(64K)+sm_wsc(2K)+meta
__device__ __forceinline__ float hc4_sig_tanh(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
    return fmaf(0.5f, t, 0.5f);
}

template <bool FULL64, bool CS_OUT = false, bool USE_TANH = false>
__global__ void __launch_bounds__(256, 1)
k_hc4_up_mix_tcgen05_v3(const uint8_t* __restrict__ w_up_fp8,         // [4, 2048, 256] FP8 E4M3
                        const float* __restrict__ w_up_row_scale,     // [4, 2048] FP32
                        const uint8_t* __restrict__ d_fp8,            // [ts, 256] per-token FP8 E4M3
                        const float* __restrict__ d_xsc,              // [ts] per-token FP8 scale
                        const __nv_bfloat16* __restrict__ scratch_xn, // [ts, 4, 2048] BF16 (L2-hot!)
                        __nv_bfloat16* __restrict__ mixed_out,        // [ts, 2048] BF16
                        int ts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int n_tc        = FULL64 ? (ts >> 6) : ((ts + 63) >> 6);
    const int total_units = (kHidden / 128) * n_tc;
    const int bid         = (int)blockIdx.x;
    const int n_ctas      = (int)gridDim.x;
    const int u_start     = (bid * total_units) / n_ctas;
    const int u_end       = ((bid + 1) * total_units) / n_ctas;
    if (u_start >= u_end) return;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int wid  = tid >> 5;    // 0..7
    const int wg   = wid >> 2;    // 0..1
    const int ltid = tid & 127;   // 0..127 (hidden dim within d0..d0+127)
    const int lwid = wid & 3;     // 0..3

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W    = sm + 0;                                   // 128 KiB: 8 x 16 KiB (all 4 streams x 2 K-strips)
    uint8_t*  sm_D    = sm + 131072;                              //  32 KiB: 2 x 16 KiB (ping-pong 64-tok x 256B)
    float*    sm_u    = reinterpret_cast<float*>(sm + 163840);    //  64 KiB: [4][32][128] FP32 (0-conflict float4 swizzle)
    float*    sm_wsc  = reinterpret_cast<float*>(sm + 229376);    //   2 KiB: [4][128] FP32 (same swizzle!)
    uint64_t* mbar    = reinterpret_cast<uint64_t*>(sm + 231424); // [2]
    uint32_t* sm_tmem = reinterpret_cast<uint32_t*>(sm + 231440); // [1]

    if (tid == 0) {
        hc4_mbar_init(&mbar[0], 1);
        hc4_mbar_init(&mbar[1], 1);
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tbase = *sm_tmem;
    const uint32_t trow0 = tbase + ((lwid * 32) << 16);
    const uint32_t id    = hc4_tc05_idesc_fp8(128, 64);

    const int cp_r0   = tid >> 3, cp_c = tid & 7, cp_sw = (cp_c ^ (cp_r0 & 7)) * 16;
    const int d_r0    = tid >> 4, d_c  = tid & 15, d_strip = d_c >> 3, d_sub = d_c & 7;
    const int d_sw    = (d_sub ^ (d_r0 & 7)) * 16;

    // 0-bank-conflict float4 swizzle mapping logical ltid in 0..127 -> swizzled float col in 0..127:
    const int wr_c16  = ltid >> 4;
    const int wr_q    = (ltid >> 2) & 3;
    const int wr_sub  = ltid & 3;
    const int wr_col  = (((wr_q << 3) | (wr_c16 ^ (wr_q << 1))) << 2) | wr_sub;

    // Row-major 256-bit v8 reader coordinates: 32 tokens x 8 threads/token (16 dims = 32B per thread!)
    const int ep_r    = tid >> 3; // 0..31
    const int ep_c16  = tid & 7;  // 0..7 -> dims ep_c16*16 .. ep_c16*16+15
    const int wg_off  = wg * 16;

    uint32_t p_m0 = 0u, p_m1 = 0u;

    auto ldW = [&](int d0) {
#pragma unroll
        for (int s = 0; s < kHC; ++s) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint8_t* src = w_up_fp8 + (size_t)(s * kHidden + d0 + cp_r0) * kHCRank + ks * 128 + cp_c * 16;
                uint8_t* dst = sm_W + (s * 2 + ks) * 16384 + cp_r0 * 128 + cp_sw;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    hc4_cp_async_ca16(dst + p * 32 * 128, src + (size_t)(p * 32) * kHCRank);
                }
            }
        }
    };

    auto ldD64 = [&](int buf, int t_base, int tn) {
        uint8_t* db = sm_D + buf * 16384 + d_strip * 8192 + d_r0 * 128 + d_sw;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = p * 16 + d_r0;
            uint8_t* dst = db + p * 16 * 128;
            if (FULL64 || r < tn) {
                hc4_cp_async_ca16(dst, d_fp8 + (size_t)(t_base + r) * kHCRank + d_c * 16);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto issue_mma_half = [&](int buf, int s0, bool do_commit) {
        const uint32_t tbuf = tbase + (uint32_t)buf * 256u;
#pragma unroll
        for (int s = s0; s < s0 + 2; ++s) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint8_t* sw = sm_W + (s * 2 + ks) * 16384;
                const uint8_t* sd = sm_D + buf * 16384 + ks * 8192;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    hc4_tc05_mma_fp8(tbuf + (uint32_t)s * 64u,
                                     hc4_tc05_smem_desc(sw + sub * 32, 0, 8 * 128, 2),
                                     hc4_tc05_smem_desc(sd + sub * 32, 0, 8 * 128, 2),
                                     id, (ks > 0 || sub > 0) ? 1u : 0u);
                }
            }
        }
        if (do_commit) hc4_tc05_commit(&mbar[buf]);
    };

    auto issue_mma = [&](int buf) {
        issue_mma_half(buf, 0, false);
        issue_mma_half(buf, 2, true);
    };

    int u = u_start;
    while (u < u_end) {
        const int d_tile  = u / n_tc;
        const int seg_end = min(u_end, (d_tile + 1) * n_tc);
        const int seg_len = seg_end - u;
        const int d0      = d_tile * 128;

        if (wg == 0) {
#pragma unroll
            for (int s = 0; s < kHC; ++s) {
                sm_wsc[s * 128 + wr_col] = __ldg(w_up_row_scale + s * kHidden + d0 + ltid);
            }
        }

        const int tc0     = u - d_tile * n_tc;
        const int t_base0 = tc0 * 64;
        const int tn0     = FULL64 ? 64 : min(64, ts - t_base0);
        ldW(d0);
        ldD64(0, t_base0, tn0);
        asm volatile("cp.async.commit_group; cp.async.wait_group 0; fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            issue_mma(0);
        }

#pragma unroll 1
        for (int i = 0; i < seg_len; ++i) {
            const int cur    = i & 1;
            const int nxt    = cur ^ 1;
            const int tc     = tc0 + i;
            const int t_base = tc * 64;
            const int tn     = FULL64 ? 64 : min(64, ts - t_base);

            if (i + 1 < seg_len) {
                const int t_base_n = (tc + 1) * 64;
                ldD64(nxt, t_base_n, FULL64 ? 64 : min(64, ts - t_base_n));
                asm volatile("cp.async.commit_group; cp.async.wait_group 0; fence.proxy.async.shared::cta;\n" ::: "memory");
            }
            if (tid == 0) {
                if (cur == 0) { hc4_mbar_wait_u(&mbar[0], p_m0); p_m0 ^= 1u; }
                else          { hc4_mbar_wait_u(&mbar[1], p_m1); p_m1 ^= 1u; }
            }
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            if (i + 1 < seg_len && tid == 0) {
                issue_mma(nxt);
            }

#pragma unroll
            for (int strip = 0; strip < 2; ++strip) {
                const int s_tok = strip * 32;
                if (!FULL64 && s_tok >= tn) break;

                // Pipelined pair TMEM drain: 2x fewer tcgen05.wait::ld stalls (s=0,1 then s=2,3)!
                const uint32_t t_strip = trow0 + (uint32_t)cur * 256u + (uint32_t)(s_tok + wg_off);
                {
                    uint32_t r0[16], r1[16];
                    hc4_tmem_ld16(t_strip + 0u,  r0);
                    hc4_tmem_ld16(t_strip + 64u, r1);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                    float* p0 = sm_u + (0 * 32 + wg_off) * 128 + wr_col;
                    float* p1 = sm_u + (1 * 32 + wg_off) * 128 + wr_col;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        p0[j * 128] = __uint_as_float(r0[j]);
                        p1[j * 128] = __uint_as_float(r1[j]);
                    }
                    hc4_tmem_ld16(t_strip + 128u, r0);
                    hc4_tmem_ld16(t_strip + 192u, r1);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                    float* p2 = sm_u + (2 * 32 + wg_off) * 128 + wr_col;
                    float* p3 = sm_u + (3 * 32 + wg_off) * 128 + wr_col;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        p2[j * 128] = __uint_as_float(r0[j]);
                        p3[j * 128] = __uint_as_float(r1[j]);
                    }
                }
                __syncthreads();

                const int r_tok = s_tok + ep_r;
                if (FULL64 || r_tok < tn) {
                    const int g_tok = t_base + r_tok;
                    const float xsc = __ldg(d_xsc + g_tok);
                    const __nv_bfloat16* xn_row = scratch_xn + (size_t)g_tok * kHCDim + d0 + ep_c16 * 16;

                    uint32_t xv[4][8];
#pragma unroll
                    for (int s = 0; s < kHC; ++s) {
                        ld_v8_u32_coherent(xn_row + s * kHidden, xv[s]);
                    }

                    float acc[16] = {};
#pragma unroll
                    for (int s = 0; s < kHC; ++s) {
                        const float* u_row = sm_u   + (s * 32 + ep_r) * 128;
                        const float* w_row = sm_wsc + s * 128;
                        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(xv[s]);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int sw_off = ((q << 3) | (ep_c16 ^ (q << 1))) << 2;
                            const float4 uv = *reinterpret_cast<const float4*>(u_row + sw_off);
                            const float4 wv = *reinterpret_cast<const float4*>(w_row + sw_off);
                            const float2 f0 = __bfloat1622float2(xp[q * 2 + 0]);
                            const float2 f1 = __bfloat1622float2(xp[q * 2 + 1]);
                            const float g0 = uv.x * (wv.x * xsc);
                            const float g1 = uv.y * (wv.y * xsc);
                            const float g2 = uv.z * (wv.z * xsc);
                            const float g3 = uv.w * (wv.w * xsc);
                            if constexpr (USE_TANH) {
                                acc[q * 4 + 0] = fmaf(f0.x, hc4_sig_tanh(g0), acc[q * 4 + 0]);
                                acc[q * 4 + 1] = fmaf(f0.y, hc4_sig_tanh(g1), acc[q * 4 + 1]);
                                acc[q * 4 + 2] = fmaf(f1.x, hc4_sig_tanh(g2), acc[q * 4 + 2]);
                                acc[q * 4 + 3] = fmaf(f1.y, hc4_sig_tanh(g3), acc[q * 4 + 3]);
                            } else {
                                acc[q * 4 + 0] = fmaf(f0.x, sigmoid_f32(g0), acc[q * 4 + 0]);
                                acc[q * 4 + 1] = fmaf(f0.y, sigmoid_f32(g1), acc[q * 4 + 1]);
                                acc[q * 4 + 2] = fmaf(f1.x, sigmoid_f32(g2), acc[q * 4 + 2]);
                                acc[q * 4 + 3] = fmaf(f1.y, sigmoid_f32(g3), acc[q * 4 + 3]);
                            }
                        }
                    }

                    uint32_t ov[8];
                    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        op[j] = __floats2bfloat162_rn(acc[j * 2 + 0] * 0.25f, acc[j * 2 + 1] * 0.25f);
                    }
                    if constexpr (CS_OUT) hc4_st_v8_cs_u32(mixed_out + (size_t)g_tok * kHidden + d0 + ep_c16 * 16, ov);
                    else                  st_v8_u32(mixed_out + (size_t)g_tok * kHidden + d0 + ep_c16 * 16, ov);
                }
                if (strip == 0 && (FULL64 || tn > 32)) __syncthreads();
            }
        }
        if (seg_end < u_end) __syncthreads();

        u = seg_end;
    }

    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tbase));
    }
#else
    (void)w_up_fp8; (void)w_up_row_scale; (void)d_fp8; (void)d_xsc; (void)scratch_xn; (void)mixed_out; (void)ts;
#endif
}

__device__ __forceinline__ float2 hc4_tanh_f16x2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t t;
    asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(*reinterpret_cast<const uint32_t*>(&h)));
    return __half22float2(*reinterpret_cast<const __half2*>(&t));
}

__device__ __forceinline__ float hc4_tanh_ffma(float x) {
    const float ax = fabsf(x);
    const float x2 = ax * ax;
    const float p1 = ax * fmaf(x2, fmaf(x2, fmaf(x2, -0.01905740f, 0.10672740f), -0.32582427f), 0.99964046f);
    const float u  = fminf(ax, 5.2f) - 3.225f;
    const float p2 = fmaf(u, fmaf(u, fmaf(u, fmaf(u, fmaf(u, fmaf(u,
        -3.01960787e-4f, 1.21251249e-3f), -1.98544610e-3f), 3.39484233e-3f),
        -6.31131176e-3f), 6.66905642e-3f), 0.996843944f);
    const float mag = (ax <= 1.25f) ? p1 : ((ax >= 5.2f) ? 1.0f : p2);
    return copysignf(mag, x);
}

// Wave-6I (Pillar 1): 512-Thread (16-Warp = 4 Warps/SMSP!) tcgen05 HC4 Up + Mix!
//   - All 4 warpgroups drain all 4 TMEM streams simultaneously in ONE tcgen05.ld.x32 pass (2x faster drain!)
//   - Overlaps cp.async ldD64(nxt) behind mbar_wait(cur) -> zero cp.async stall!
//   - 512-thread epilogue (8 dims/thr = 4 warps/SMSP) saturates SFU + L2 latency with <= 96 regs & 0 spills!
//   - Algebraically folded tanh: 0.125 * (sum(x) + sum(x * tanh(0.5 * g))) saves 10.7B FP32 ops + 50% SFU ops!
template <bool FULL64, bool CS_OUT = false, bool USE_TANH = false, bool CS_XN = false, bool SPLIT_MMA = false, bool PREFOLD_WSC = false>
__global__ void __launch_bounds__(512, 1)
k_hc4_up_mix_tcgen05_v4(const uint8_t* __restrict__ w_up_fp8,         // [4, 2048, 256] FP8 E4M3
                        const float* __restrict__ w_up_row_scale,     // [4, 2048] FP32
                        uint8_t* __restrict__ d_fp8,                  // [ts, 256] per-token FP8 E4M3
                        float* __restrict__ d_xsc,                    // [ts] per-token FP8 scale
                        const __nv_bfloat16* __restrict__ scratch_xn, // [ts, 4, 2048] BF16 (L2-hot!)
                        __nv_bfloat16* __restrict__ mixed_out,        // [ts, 2048] BF16
                        int ts,
                        uint64_t* __restrict__ diag_cyc = nullptr,
                        float* __restrict__ d_part_amax = nullptr,
                        const __nv_bfloat16* __restrict__ scratch_down_in = nullptr,
                        unsigned int* __restrict__ d_grid_bar = nullptr,
                        unsigned int bar_target = 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int bid    = (int)blockIdx.x;
    const int n_ctas = (int)gridDim.x;
    const int tid    = threadIdx.x; // 0..511 (16 warps = 4 warpgroups!)
    const int wid    = tid >> 5;    // 0..15

    // Wave-27I: Fused silu(x*0.25) + FP8 quant prologue (eliminates 3,680 launches/chunk, 100% co-resident n_ctas <= 14!)
    if (scratch_down_in != nullptr) {
        const int lane    = tid & 31;
        const int gwid    = bid * 16 + wid;
        const int gstride = n_ctas * 16;
        for (int r = gwid; r < ts; r += gstride) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(scratch_down_in + (size_t)r * kHCRank) + lane);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
            float vals[8];
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                const float v0 = hc4_silu_tanh(f.x * 0.25f);
                const float v1 = hc4_silu_tanh(f.y * 0.25f);
                vals[j * 2 + 0] = v0;
                vals[j * 2 + 1] = v1;
                amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const float sc     = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
            const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
            if (lane == 0) d_xsc[r] = sc;
            uint16_t p0 = hc4_f32x2_to_e4m3x2(vals[0] * inv_sc, vals[1] * inv_sc);
            uint16_t p1 = hc4_f32x2_to_e4m3x2(vals[2] * inv_sc, vals[3] * inv_sc);
            uint16_t p2 = hc4_f32x2_to_e4m3x2(vals[4] * inv_sc, vals[5] * inv_sc);
            uint16_t p3 = hc4_f32x2_to_e4m3x2(vals[6] * inv_sc, vals[7] * inv_sc);
            uint2 q8 = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
            reinterpret_cast<uint2*>(d_fp8 + (size_t)r * kHCRank)[lane] = q8;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t dummy = 0u;
            asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;\n"
                         : "=r"(dummy) : "l"(d_grid_bar) : "memory");
            uint32_t cur = 0u;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                             : "=r"(cur) : "l"(d_grid_bar) : "memory");
            } while (cur < bar_target);
        }
        __syncthreads();
    }

    const int n_tc        = FULL64 ? (ts >> 6) : ((ts + 63) >> 6);
    const int total_units = (kHidden / 128) * n_tc;
    const int u_start     = (bid * total_units) / n_ctas;
    const int u_end       = ((bid + 1) * total_units) / n_ctas;
    if (u_start >= u_end) return;

    const int wg   = wid >> 2;    // 0..3 (1 warpgroup per HC4 stream!)
    const int ltid = tid & 127;   // 0..127 (hidden dim within d0..d0+127)
    const int lwid = wid & 3;     // 0..3

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W    = sm + 0;                                   // 128 KiB
    uint8_t*  sm_D    = sm + 131072;                              //  32 KiB
    float*    sm_u    = reinterpret_cast<float*>(sm + 163840);    //  64 KiB: [4][32][128] FP32
    float*    sm_wsc  = reinterpret_cast<float*>(sm + 229376);    //   2 KiB: [4][128] FP32
    uint64_t* mbar    = reinterpret_cast<uint64_t*>(sm + 231424); // [2]
    uint32_t* sm_tmem = reinterpret_cast<uint32_t*>(sm + 231440); // [1]

    if (tid == 0) {
        hc4_mbar_init(&mbar[0], 1);
        hc4_mbar_init(&mbar[1], 1);
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tbase = *sm_tmem;
    const uint32_t trow0 = tbase + ((lwid * 32) << 16);
    const uint32_t id    = hc4_tc05_idesc_fp8(128, 64);

    // 512-thr cooperative cp.async coords (2 passes for 128-row W, 2 passes for 64-row D!)
    const int cp_r0   = tid >> 3, cp_c = tid & 7, cp_sw = (cp_c ^ (cp_r0 & 7)) * 16;
    const int d_r0    = tid >> 4, d_c  = tid & 15, d_strip = d_c >> 3, d_sub = d_c & 7;
    const int d_sw    = (d_sub ^ (d_r0 & 7)) * 16;

    // 0-bank-conflict float4 swizzle mapping logical ltid in 0..127 -> swizzled float col in 0..127:
    const int wr_c16  = ltid >> 4;
    const int wr_q    = (ltid >> 2) & 3;
    const int wr_sub  = ltid & 3;
    const int wr_col  = (((wr_q << 3) | (wr_c16 ^ (wr_q << 1))) << 2) | wr_sub;

    // 512-thr Epilogue coords: 32 tokens x 16 threads/token (8 dims = 16B uint4 per thread!)
    const int ep_r    = tid >> 4;       // 0..31
    const int ep_c8   = tid & 15;       // 0..15 -> dims ep_c8*8 .. ep_c8*8+7
    const int ep_c16  = ep_c8 >> 1;     // 0..7
    const int ep_q0   = (ep_c8 & 1) << 1; // 0 or 2 (2 float4s = 8 floats!)
    const int sw_off0 = (( (ep_q0 + 0) << 3) | (ep_c16 ^ ((ep_q0 + 0) << 1))) << 2;
    const int sw_off1 = (( (ep_q0 + 1) << 3) | (ep_c16 ^ ((ep_q0 + 1) << 1))) << 2;

    uint32_t p_m0 = 0u, p_m1 = 0u;
    float cta_amax = 0.0f;
    const bool do_hd = (diag_cyc != nullptr && bid == 0 && tid == 0);
    uint64_t hd_t0 = do_hd ? clock64() : 0, hd_ldw = 0, hd_wait = 0, hd_tmem = 0, hd_ep = 0, hd_u = 0;

    auto ldW = [&](int d0) {
#pragma unroll
        for (int s = 0; s < kHC; ++s) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint8_t* src = w_up_fp8 + (size_t)(s * kHidden + d0 + cp_r0) * kHCRank + ks * 128 + cp_c * 16;
                uint8_t* dst = sm_W + (s * 2 + ks) * 16384 + cp_r0 * 128 + cp_sw;
                hc4_cp_async_ca16(dst,           src);
                hc4_cp_async_ca16(dst + 64 * 128, src + (size_t)64 * kHCRank);
            }
        }
    };

    auto ldD64 = [&](int buf, int t_base, int tn) {
        uint8_t* db = sm_D + buf * 16384 + d_strip * 8192 + d_r0 * 128 + d_sw;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 32 + d_r0;
            uint8_t* dst = db + p * 32 * 128;
            if (FULL64 || r < tn) {
                hc4_cp_async_ca16(dst, d_fp8 + (size_t)(t_base + r) * kHCRank + d_c * 16);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto issue_mma_half = [&](int buf, int s0, bool do_commit) {
        const uint32_t tbuf = tbase + (uint32_t)buf * 256u;
#pragma unroll
        for (int s = s0; s < s0 + 2; ++s) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint8_t* sw = sm_W + (s * 2 + ks) * 16384;
                const uint8_t* sd = sm_D + buf * 16384 + ks * 8192;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    hc4_tc05_mma_fp8(tbuf + (uint32_t)s * 64u,
                                     hc4_tc05_smem_desc(sw + sub * 32, 0, 8 * 128, 2),
                                     hc4_tc05_smem_desc(sd + sub * 32, 0, 8 * 128, 2),
                                     id, (ks > 0 || sub > 0) ? 1u : 0u);
                }
            }
        }
        if (do_commit) hc4_tc05_commit(&mbar[buf]);
    };

    auto issue_mma = [&](int buf) {
        issue_mma_half(buf, 0, false);
        issue_mma_half(buf, 2, true);
    };

    int u = u_start;
    while (u < u_end) {
        const int d_tile  = u / n_tc;
        const int seg_end = min(u_end, (d_tile + 1) * n_tc);
        const int seg_len = seg_end - u;
        const int d0      = d_tile * 128;

        const float my_wsc_h = PREFOLD_WSC
            ? (__ldg(w_up_row_scale + wg * kHidden + d0 + ltid) * 0.5f)
            : 0.0f;
        if constexpr (!PREFOLD_WSC) {
            sm_wsc[wg * 128 + wr_col] = __ldg(w_up_row_scale + wg * kHidden + d0 + ltid);
        }

        const int tc0     = u - d_tile * n_tc;
        const int t_base0 = tc0 * 64;
        const int tn0     = FULL64 ? 64 : min(64, ts - t_base0);
        const uint64_t c_w0 = do_hd ? clock64() : 0;
        ldW(d0);
        ldD64(0, t_base0, tn0);
        asm volatile("cp.async.commit_group; cp.async.wait_group 0; fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (do_hd) hd_ldw += clock64() - c_w0;
        if (tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            issue_mma(0);
        }

#pragma unroll 1
        for (int i = 0; i < seg_len; ++i) {
            const int cur    = i & 1;
            const int nxt    = cur ^ 1;
            const int tc     = tc0 + i;
            const int t_base = tc * 64;
            const int tn     = FULL64 ? 64 : min(64, ts - t_base);

            const uint64_t c_m0 = do_hd ? clock64() : 0;
            // Issue ldD64(nxt) FIRST so it overlaps with mbar_wait(cur)!
            if (i + 1 < seg_len) {
                const int t_base_n = (tc + 1) * 64;
                ldD64(nxt, t_base_n, FULL64 ? 64 : min(64, ts - t_base_n));
                asm volatile("cp.async.commit_group;\n");
            }
            if (tid == 0) {
                if (cur == 0) { hc4_mbar_wait_u(&mbar[0], p_m0); p_m0 ^= 1u; }
                else          { hc4_mbar_wait_u(&mbar[1], p_m1); p_m1 ^= 1u; }
            }
            if (i + 1 < seg_len) {
                asm volatile("cp.async.wait_group 0; fence.proxy.async.shared::cta;\n" ::: "memory");
            }
            __syncthreads();
            if (do_hd) { hd_wait += clock64() - c_m0; hd_u += 1; }
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            if constexpr (!SPLIT_MMA) {
                if (i + 1 < seg_len && tid == 0) {
                    issue_mma(nxt);
                }
            }

#pragma unroll
            for (int strip = 0; strip < 2; ++strip) {
                const int s_tok = strip * 32;
                if (!FULL64 && s_tok >= tn) break;

                const uint64_t c_tm0 = do_hd ? clock64() : 0;
                // ALL 4 warpgroups drain ALL 4 streams in PARALLEL in ONE tcgen05.ld.x32!
                const uint32_t t_stream = trow0 + (uint32_t)cur * 256u + (uint32_t)(wg * 64 + s_tok);
                uint32_t r[32];
                hc4_tmem_ld32(t_stream, r);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                float* pu = sm_u + (wg * 32) * 128 + wr_col;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    pu[j * 128] = PREFOLD_WSC ? (__uint_as_float(r[j]) * my_wsc_h) : __uint_as_float(r[j]);
                }
                __syncthreads();
                const uint64_t c_ep0 = do_hd ? clock64() : 0;
                if (do_hd) hd_tmem += c_ep0 - c_tm0;

                if constexpr (SPLIT_MMA) {
                    // Wave-25B: Issue 16 MMAs AFTER tmem_ld32+__syncthreads so Warp 0 NEVER blocks the other 15 warps!
                    if (i + 1 < seg_len && tid == 0) {
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                        issue_mma_half(nxt, strip * 2, strip == 1);
                    }
                }

                const int r_tok = s_tok + ep_r;
                if (FULL64 || r_tok < tn) {
                    const int g_tok = t_base + r_tok;
                    const __nv_bfloat16* xn_row = scratch_xn + (size_t)g_tok * kHCDim + d0 + ep_c8 * 8;

                    uint4 xv[4];
#pragma unroll
                    for (int s = 0; s < kHC; ++s) {
                        const uint4* xp_ld = reinterpret_cast<const uint4*>(xn_row + s * kHidden);
                        xv[s] = CS_XN ? hc4_ld_v4_cs_u32(xp_ld) : *xp_ld;
                    }

                    uint4 ov;
                    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
                    if constexpr (USE_TANH) {
                        const float xsc_h = PREFOLD_WSC ? d_xsc[g_tok] : (d_xsc[g_tok] * 0.5f);
                        float sx[8] = {}, st[8] = {};
#pragma unroll
                        for (int s = 0; s < kHC; ++s) {
                            const float* u_row = sm_u   + (s * 32 + ep_r) * 128;
                            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[s]);
                            const float4 uv0 = *reinterpret_cast<const float4*>(u_row + sw_off0);
                            const float4 uv1 = *reinterpret_cast<const float4*>(u_row + sw_off1);
                            const float2 f0 = __bfloat1622float2(xp[0]);
                            const float2 f1 = __bfloat1622float2(xp[1]);
                            const float2 f2 = __bfloat1622float2(xp[2]);
                            const float2 f3 = __bfloat1622float2(xp[3]);
                            float g0, g1, g2, g3, g4, g5, g6, g7;
                            if constexpr (PREFOLD_WSC) {
                                g0 = uv0.x * xsc_h;
                                g1 = uv0.y * xsc_h;
                                g2 = uv0.z * xsc_h;
                                g3 = uv0.w * xsc_h;
                                g4 = uv1.x * xsc_h;
                                g5 = uv1.y * xsc_h;
                                g6 = uv1.z * xsc_h;
                                g7 = uv1.w * xsc_h;
                            } else {
                                const float* w_row = sm_wsc + s * 128;
                                const float4 wv0 = *reinterpret_cast<const float4*>(w_row + sw_off0);
                                const float4 wv1 = *reinterpret_cast<const float4*>(w_row + sw_off1);
                                g0 = uv0.x * (wv0.x * xsc_h);
                                g1 = uv0.y * (wv0.y * xsc_h);
                                g2 = uv0.z * (wv0.z * xsc_h);
                                g3 = uv0.w * (wv0.w * xsc_h);
                                g4 = uv1.x * (wv1.x * xsc_h);
                                g5 = uv1.y * (wv1.y * xsc_h);
                                g6 = uv1.z * (wv1.z * xsc_h);
                                g7 = uv1.w * (wv1.w * xsc_h);
                            }
                            float t0, t1, t2, t3, t4, t5, t6, t7;
                            asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(g0));
                            asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(g1));
                            asm("tanh.approx.f32 %0, %1;" : "=f"(t2) : "f"(g2));
                            asm("tanh.approx.f32 %0, %1;" : "=f"(t3) : "f"(g3));
                            asm("tanh.approx.f32 %0, %1;" : "=f"(t4) : "f"(g4));
                            asm("tanh.approx.f32 %0, %1;" : "=f"(t5) : "f"(g5));
                            asm("tanh.approx.f32 %0, %1;" : "=f"(t6) : "f"(g6));
                            asm("tanh.approx.f32 %0, %1;" : "=f"(t7) : "f"(g7));
                            sx[0] += f0.x; st[0] = fmaf(f0.x, t0, st[0]);
                            sx[1] += f0.y; st[1] = fmaf(f0.y, t1, st[1]);
                            sx[2] += f1.x; st[2] = fmaf(f1.x, t2, st[2]);
                            sx[3] += f1.y; st[3] = fmaf(f1.y, t3, st[3]);
                            sx[4] += f2.x; st[4] = fmaf(f2.x, t4, st[4]);
                            sx[5] += f2.y; st[5] = fmaf(f2.y, t5, st[5]);
                            sx[6] += f3.x; st[6] = fmaf(f3.x, t6, st[6]);
                            sx[7] += f3.y; st[7] = fmaf(f3.y, t7, st[7]);
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float y0 = (sx[j * 2 + 0] + st[j * 2 + 0]) * 0.125f;
                            const float y1 = (sx[j * 2 + 1] + st[j * 2 + 1]) * 0.125f;
                            op[j] = __floats2bfloat162_rn(y0, y1);
                            if (d_part_amax != nullptr) {
                                cta_amax = fmaxf(cta_amax, fmaxf(fabsf(y0), fabsf(y1)));
                            }
                        }
                    } else {
                        const float xsc = d_xsc[g_tok];
                        float acc[8] = {};
#pragma unroll
                        for (int s = 0; s < kHC; ++s) {
                            const float* u_row = sm_u   + (s * 32 + ep_r) * 128;
                            const float* w_row = sm_wsc + s * 128;
                            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[s]);
                            const float4 uv0 = *reinterpret_cast<const float4*>(u_row + sw_off0);
                            const float4 wv0 = *reinterpret_cast<const float4*>(w_row + sw_off0);
                            const float4 uv1 = *reinterpret_cast<const float4*>(u_row + sw_off1);
                            const float4 wv1 = *reinterpret_cast<const float4*>(w_row + sw_off1);
                            const float2 f0 = __bfloat1622float2(xp[0]);
                            const float2 f1 = __bfloat1622float2(xp[1]);
                            const float2 f2 = __bfloat1622float2(xp[2]);
                            const float2 f3 = __bfloat1622float2(xp[3]);
                            acc[0] = fmaf(f0.x, sigmoid_f32(uv0.x * (wv0.x * xsc)), acc[0]);
                            acc[1] = fmaf(f0.y, sigmoid_f32(uv0.y * (wv0.y * xsc)), acc[1]);
                            acc[2] = fmaf(f1.x, sigmoid_f32(uv0.z * (wv0.z * xsc)), acc[2]);
                            acc[3] = fmaf(f1.y, sigmoid_f32(uv0.w * (wv0.w * xsc)), acc[3]);
                            acc[4] = fmaf(f2.x, sigmoid_f32(uv1.x * (wv1.x * xsc)), acc[4]);
                            acc[5] = fmaf(f2.y, sigmoid_f32(uv1.y * (wv1.y * xsc)), acc[5]);
                            acc[6] = fmaf(f3.x, sigmoid_f32(uv1.z * (wv1.z * xsc)), acc[6]);
                            acc[7] = fmaf(f3.y, sigmoid_f32(uv1.w * (wv1.w * xsc)), acc[7]);
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float y0 = acc[j * 2 + 0] * 0.25f;
                            const float y1 = acc[j * 2 + 1] * 0.25f;
                            op[j] = __floats2bfloat162_rn(y0, y1);
                            if (d_part_amax != nullptr) {
                                cta_amax = fmaxf(cta_amax, fmaxf(fabsf(y0), fabsf(y1)));
                            }
                        }
                    }
                    uint4* out_p = reinterpret_cast<uint4*>(mixed_out + (size_t)g_tok * kHidden + d0 + ep_c8 * 8);
                    if constexpr (CS_OUT) hc4_st_v4_cs_u32(out_p, ov);
                    else                  *out_p = ov;
                }
                if (strip == 0 && (FULL64 || tn > 32)) __syncthreads();
                if (do_hd) hd_ep += clock64() - c_ep0;
            }
        }
        if (seg_end < u_end) __syncthreads();

        u = seg_end;
    }

    if (do_hd) {
        diag_cyc[0] += clock64() - hd_t0;
        diag_cyc[1] += hd_ldw;
        diag_cyc[2] += hd_wait;
        diag_cyc[3] += hd_tmem;
        diag_cyc[4] += hd_ep;
        diag_cyc[5] += hd_u;
    }

    if (d_part_amax != nullptr) {
        const float wam = warp_reduce_max(cta_amax);
        __syncthreads(); // Ensure all warps done reading sm_wsc before reusing first 64B!
        if ((tid & 31) == 0) sm_wsc[wid] = wam;
        __syncthreads();
        if (wid == 0) {
            float v = (tid < 16) ? sm_wsc[tid] : 0.0f;
            v = warp_reduce_max(v);
            if (tid == 0 && v > 0.0f) {
                atomicMax(reinterpret_cast<unsigned int*>(d_part_amax + (bid & 127)), __float_as_uint(v));
            }
        }
    }

    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tbase));
    }
#else
    (void)w_up_fp8; (void)w_up_row_scale; (void)d_fp8; (void)d_xsc; (void)scratch_xn; (void)mixed_out; (void)ts;
#endif
}

void hc4_inject_and_mix(cublasHandle_t cublas,
                        const HC4Weights& next_hc,
                        __nv_bfloat16* hyper,
                        const __nv_bfloat16* block_out,
                        __nv_bfloat16* mixed_out,
                        float* inject_w_inout,
                        __nv_bfloat16* scratch_xn,
                        __nv_bfloat16* scratch_down,
                        __nv_bfloat16* scratch_up,
                        __nv_bfloat16* fp8_scratch,
                        int T,
                        cudaStream_t stream,
                        const AblateSubspace* ablate,
                        const float* moe_part4,
                        const __nv_bfloat16* moe_sh_out,
                        const float* moe_sh_gate,
                        const float* block_out_scale,
                        const MoePrefillCombineSrc* moe_prefill_src,
                        const float* block_tok_scale,
                        float* d_mixed_part_amax,
                        bool* out_mixed_preamax) {
    if (out_mixed_preamax) *out_mixed_preamax = false;
    const float* abl_u0 = ablate ? ablate->u0 : nullptr;
    const float* abl_u1 = ablate ? ablate->u1 : nullptr;
    const float  abl_a0 = ablate ? ablate->alpha0 : 0.0f;
    const float  abl_a1 = ablate ? ablate->alpha1 : 0.0f;

    // Optimal Blackwell HC4 for Prefill (T > 64, FP8; T <= 64 uses single-pass fused decode/batch path below!):
    // L2-resident sub-chunk tiling keeps scratch_xn (4-8 MiB), scratch_up (4-8 MiB), and W_down_bf16 (4 MiB)
    // 100% hot inside Thor's 24 MiB L2 cache instead of thrashing 128+ MB/call to LPDDR5X DRAM!
    if (T > 64 && next_hc.up.dtype == DenseDType::FP8) {
        static const int hc4_mode = []() {
            const char* e = std::getenv("PICO_HC4_PREFILL_MODE");
            return e ? std::atoi(e) : 55; // kTile=768 + t4<NT=2>(attn->mlp) / batched(moe->attn) + up_v4 512t
        }();
        static int sp_hcf = 0;
        const bool do_sp = subprof_enabled() && (T >= 2048) && (++sp_hcf == 20 || sp_hcf == 100);
        static const bool hc4_diag_env = []() {
            const char* e = std::getenv("PICO_HC4_DIAG");
            return e && std::atoi(e) != 0;
        }();
        static uint64_t* s_hc4_diag = nullptr;
        uint64_t* hd_ptr = nullptr;
        if (do_sp && hc4_diag_env && T >= 8192) {
            if (!s_hc4_diag) CUDA_CHECK(cudaMalloc(&s_hc4_diag, 8 * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemsetAsync(s_hc4_diag, 0, 8 * sizeof(uint64_t), stream));
            hd_ptr = s_hc4_diag;
        }
        cudaEvent_t ev0, ev1; float dt = 0;
        double t_inj = 0, t_dn = 0, t_si = 0, t_up = 0, t_mix = 0;
        auto m0 = [&]() { if (do_sp) cudaEventRecord(ev0, stream); };
        auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1); cudaEventElapsedTime(&dt, ev0, ev1); a += dt; } };
        if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

        if (hc4_mode == 0 || T <= 128) {
            m0();
            k_hc4_inject_add_norm_and_injw<<<T, 256, 0, stream>>>(
                hyper, block_out, inject_w_inout, next_hc.hc_norm,
                inject_w_inout ? next_hc.block_inject : nullptr, scratch_xn,
                abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale);
            m1(t_inj);
            m0();
            dense_linear(cublas, next_hc.down, scratch_xn, scratch_down, T, fp8_scratch, stream, false);
            m1(t_dn);
            m0();
            int n_down = T * kHCRank;
            k_silu_div4_inplace<<<((n_down >> 3) + 255) / 256, 256, 0, stream>>>(scratch_down, n_down);
            m1(t_si);
            m0();
            bool need_sc = dense_linear(cublas, next_hc.up, scratch_down, scratch_up, T, fp8_scratch, stream, false, true);
            m1(t_up);
            m0();
            k_hc4_mix_reduce_and_inject<<<T, 256, 0, stream>>>(
                scratch_xn, scratch_up, need_sc ? next_hc.up.row_scale : nullptr,
                nullptr, mixed_out, nullptr, T);
            m1(t_mix);
        } else if (hc4_mode == 6) {
            // Hybrid: Full-T v8 inj_norm_w + Full-T SM-saturated down + silu, then L2-tiled kTile=512 up + v8 mix!
            m0();
            k_hc4_inject_add_norm_and_injw_v8<false><<<T, 128, 0, stream>>>(
                hyper, block_out, inject_w_inout, next_hc.hc_norm,
                inject_w_inout ? next_hc.block_inject : nullptr, scratch_xn,
                abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale);
            m1(t_inj);
            m0();
            dense_linear(cublas, next_hc.down, scratch_xn, scratch_down, T, fp8_scratch, stream, false);
            m1(t_dn);
            m0();
            int n_down = T * kHCRank;
            k_silu_div4_inplace<<<((n_down >> 3) + 255) / 256, 256, 0, stream>>>(scratch_down, n_down);
            m1(t_si);
            constexpr int kTile = 512;
            for (int t0 = 0; t0 < T; t0 += kTile) {
                const int ts = std::min(kTile, T - t0);
                m0();
                bool need_sc = dense_linear(cublas, next_hc.up, scratch_down + (size_t)t0 * kHCRank,
                                            scratch_up, ts, fp8_scratch, stream, false, true);
                m1(t_up);
                m0();
                k_hc4_mix_reduce_v8<<<ts, 128, 0, stream>>>(
                    scratch_xn + (size_t)t0 * kHCDim, scratch_up,
                    need_sc ? next_hc.up.row_scale : nullptr,
                    mixed_out + (size_t)t0 * kHidden, ts);
                m1(t_mix);
            }
        } else {
            const bool use_tc05_upmix   = (hc4_mode >= 15);
            const bool use_tc05_up_v4   = (hc4_mode >= 32 && hc4_mode <= 35) || (hc4_mode >= 41 && hc4_mode <= 59);
            const bool use_v4_cs_xn     = (hc4_mode == 56 || hc4_mode == 57);
            const bool use_v8_l2xn      = (hc4_mode == 47);
            const bool use_v8_noinj     = (hc4_mode >= 32 && hc4_mode <= 35);
            const bool use_batched_v8   = (hc4_mode == 20 || hc4_mode == 37 || hc4_mode == 38 || hc4_mode == 39 || hc4_mode == 44 || hc4_mode == 45);
            const bool use_batched_t2   = (hc4_mode == 26 || hc4_mode == 27 || hc4_mode == 42);
            const bool use_t2_nomoe     = (hc4_mode == 55); // NT=2 on FROM_MOE=false (-34ms/260K), NT=1 on FROM_MOE=true!
            const bool use_split_injw   = (hc4_mode == 28 || hc4_mode == 29 || (hc4_mode >= 48 && hc4_mode <= 51));
            const bool use_alu_bf16     = (hc4_mode == 51 || hc4_mode == 52 || hc4_mode == 59);
            const bool use_tc05_down    = false; // cuBLAS bf16_linear on L2-hot w_down_bf16 is 4x faster!
            const bool use_v8_inj       = (hc4_mode == 5 || hc4_mode == 7 || hc4_mode == 10 || hc4_mode == 11);
            const bool use_cs_hy        = (hc4_mode >= 10 && hc4_mode <= 14) || use_tc05_upmix;
            const bool use_cs_all       = (hc4_mode == 13 || hc4_mode == 14) || use_tc05_upmix;
            const bool use_batched      = (hc4_mode == 13) || (use_tc05_upmix && !use_batched_v8 && !use_batched_t2 && !use_v8_noinj && !use_v8_l2xn);
            const bool use_v8_mix       = (hc4_mode >= 5);
            const int kTile = (hc4_mode == 40) ? 4096
                            : ((hc4_mode == 39 || hc4_mode == 46) ? 2048
                            : ((hc4_mode == 38 || hc4_mode == 54) ? 640
                            : ((hc4_mode == 36 || hc4_mode == 37 || hc4_mode == 33 || hc4_mode == 53) ? 512
                            : ((hc4_mode == 32 || hc4_mode == 58 || hc4_mode == 59) ? 448
                            : ((hc4_mode == 34 || hc4_mode == 28 || hc4_mode == 30 || hc4_mode == 50 || hc4_mode == 55 || hc4_mode == 57) ? 768
                            : ((hc4_mode == 35 || hc4_mode == 29 || hc4_mode == 31 || hc4_mode == 41 || hc4_mode == 42 || hc4_mode == 44 || hc4_mode == 47 || hc4_mode == 48 || hc4_mode == 51 || hc4_mode == 52 || hc4_mode == 56) ? 1024
                            : ((hc4_mode == 21 || hc4_mode == 43 || hc4_mode == 45 || hc4_mode == 49) ? 896
                            : ((hc4_mode == 22 || hc4_mode == 26) ? 448
                            : ((hc4_mode == 23 || hc4_mode == 27) ? 384
                            : ((hc4_mode == 24) ? 320
                            : ((hc4_mode == 25) ? 256
                            : ((hc4_mode == 20) ? 1024
                            : ((hc4_mode == 15) ? 512
                            : ((hc4_mode == 16) ? 640
                            : ((hc4_mode == 17) ? ((T >= 2048) ? 1024 : 768)
                            : ((hc4_mode == 18) ? 896
                            : ((hc4_mode == 19) ? 1024
                            : ((hc4_mode == 9) ? 1024
                            : ((hc4_mode == 7 || hc4_mode == 8 || hc4_mode == 10 || hc4_mode >= 12) ? 688
                            : ((hc4_mode == 11) ? 384
                            : ((hc4_mode == 1 || hc4_mode == 5) ? 512
                            : ((hc4_mode == 4) ? 128 : 256))))))))))))))))))))));
            const bool use_fused_upmix = (hc4_mode == 3);
            static const bool hc4_down_fp8 = []() {
                const char* e = std::getenv("PICO_HC4_DOWN_FP8");
                return e && std::atoi(e) != 0;
            }();
            static const int hc4_down_tc05_env = []() {
                const char* e = std::getenv("PICO_HC4_DOWN_TC05");
                return e ? std::atoi(e) : 0; // 1=BF16 splitk tc05, 2=Wave-20B FP8 M128xN256 2D-TMA tc05!
            }();
            static const int hc4_down_fp8_sk_env = []() {
                const char* e = std::getenv("PICO_HC4_DOWN_FP8_SK");
                return e ? std::atoi(e) : 0; // 0=auto (3 for <=512, 2 for <=896, 1 for >896)
            }();
            __nv_bfloat16* w_down_bf16 = nullptr;
            if (!hc4_down_fp8 && hc4_down_tc05_env != 2 && hc4_down_tc05_env != 5 && next_hc.down.dtype == DenseDType::FP8 && fp8_scratch != nullptr) {
                w_down_bf16 = fp8_scratch + (24ull << 20);
                m0();
                fp8_dequant_to_bf16(next_hc.down.fp8, next_hc.down.row_scale, w_down_bf16,
                                    next_hc.down.N, next_hc.down.K, stream);
                m1(t_dn);
            }
            if (use_tc05_upmix) {
                static bool hc4_tc05_attr_set = false;
                if (!hc4_tc05_attr_set) {
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4UpMixTc05V3Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4UpMixTc05V3Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4UpMixTc05V3Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<false, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4UpMixTc05V3Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<false, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<true,  false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4UpMixTc05V3Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<true,  false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<false, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4UpMixTc05V3Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<false, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<true,  true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4UpMixTc05V3Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<true,  true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<false, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4UpMixTc05V3Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_up_mix_tcgen05_v3<false, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    auto reg_v4 = [&](auto fn) {
                        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4UpMixTc05V3Smem));
                        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    };
                    reg_v4(k_hc4_up_mix_tcgen05_v4<true,  false, false, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<false, false, false, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<true,  true,  false, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<false, true,  false, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<true,  false, true,  false, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<false, false, true,  false, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<true,  true,  true,  false, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<false, true,  true,  false, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<true,  false, true,  false, true, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<false, false, true,  false, true, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<true,  true,  true,  false, true, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<false, true,  true,  false, true, false>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<true,  false, true,  false, true, true>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<false, false, true,  false, true, true>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<true,  true,  true,  false, true, true>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<false, true,  true,  false, true, true>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<true,  false, true,  true>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<false, false, true,  true>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<true,  true,  true,  true>);
                    reg_v4(k_hc4_up_mix_tcgen05_v4<false, true,  true,  true>);
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_silu_quant_tcgen05<64, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4DownTc05Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_silu_quant_tcgen05<64, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_silu_quant_tcgen05<64, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4DownTc05Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_silu_quant_tcgen05<64, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_silu_quant_tcgen05<32, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4DownTc05Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_silu_quant_tcgen05<32, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_silu_quant_tcgen05<32, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4DownTc05Smem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_silu_quant_tcgen05<32, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_bf16_tcgen05_splitk<true>,     cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4DownSplitKSmem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_bf16_tcgen05_splitk<true>,     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_bf16_tcgen05_splitk<false>,    cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4DownSplitKSmem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_bf16_tcgen05_splitk<false>,    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    auto reg_dn_fp8 = [&](auto fn) {
                        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4DownFp8Tc05Smem));
                        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    };
                    reg_dn_fp8(k_hc4_down_fp8_tc05_splitk<true,  true>);
                    reg_dn_fp8(k_hc4_down_fp8_tc05_splitk<true,  false>);
                    reg_dn_fp8(k_hc4_down_fp8_tc05_splitk<false, true>);
                    reg_dn_fp8(k_hc4_down_fp8_tc05_splitk<false, false>);
                    reg_dn_fp8(k_hc4_down_bf16_m128n256_tc05<true>);
                    reg_dn_fp8(k_hc4_down_bf16_m128n256_tc05<false>);
                    reg_dn_fp8(k_hc4_down_bf16_m256n256_tc05<true>);
                    reg_dn_fp8(k_hc4_down_bf16_m256n256_tc05<false>);
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_fp8_onfly_tc05<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4DownFp8OnflySmem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_fp8_onfly_tc05<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_fp8_onfly_tc05<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kHc4DownFp8OnflySmem));
                    CUDA_CHECK(cudaFuncSetAttribute(k_hc4_down_fp8_onfly_tc05<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                    hc4_tc05_attr_set = true;
                }
            }
            static const int hc4_fuse_v8_env = []() {
                const char* e = std::getenv("PICO_HC4_FUSE_V8");
                return e ? std::atoi(e) : 0; // Wave-18B: 1=128t 256-bit v8_l2xn<true> for MOE_FUSE_HC4
            }();
            const bool use_fp8_down_tc05  = (hc4_down_tc05_env == 2) && use_tc05_upmix && (fp8_scratch != nullptr) &&
                                            (next_hc.down.dtype == DenseDType::FP8) &&
                                            (use_batched && !use_split_injw && !use_alu_bf16);
            const bool use_fp8_down_onfly = (hc4_down_tc05_env == 5) && use_tc05_upmix && (fp8_scratch != nullptr) &&
                                            (next_hc.down.dtype == DenseDType::FP8) &&
                                            (use_batched && !use_split_injw && !use_alu_bf16);
            uint8_t* const fp8_base = reinterpret_cast<uint8_t*>(fp8_scratch);
            uint8_t* const xn_fp8   = use_fp8_down_tc05 ? (fp8_base + (1ull << 20)) : nullptr;
            float*   const xn_xsc   = use_fp8_down_tc05
                ? reinterpret_cast<float*>(fp8_base + (17ull << 20))
                : (use_fp8_down_onfly ? reinterpret_cast<float*>(fp8_base + (1ull << 20)) : nullptr);
            float* const mix_amax_ptr = (d_mixed_part_amax != nullptr && use_tc05_upmix && use_tc05_up_v4 && fp8_scratch != nullptr && w_down_bf16 != nullptr)
                ? d_mixed_part_amax : nullptr;
            if (mix_amax_ptr != nullptr) {
                CUDA_CHECK(cudaMemsetAsync(mix_amax_ptr, 0, 128 * sizeof(float), stream));
            }
            static const int hc4_l2_pin = []() {
                const char* e = std::getenv("PICO_HC4_L2_PIN");
                return e ? std::atoi(e) : 5; // 5=persisting L2 pin on scratch_xn + ctxReset after loop
            }();
            const bool do_hc4_l2_pin = (hc4_l2_pin > 0) && (T >= 256);
            const size_t hc4_xn_bytes = do_hc4_l2_pin ? ((size_t)std::min(kTile, T) * kHCDim * sizeof(__nv_bfloat16)) : 0ull;
            const size_t hc4_pin_b    = do_hc4_l2_pin ? pico_ensure_persisting_l2(hc4_xn_bytes) : 0ull;
            if (do_hc4_l2_pin && hc4_pin_b > 0) {
                pico_set_l2_window(stream, scratch_xn, hc4_xn_bytes, hc4_pin_b, cudaAccessPropertyNormal);
            }
            for (int t0 = 0; t0 < T; t0 += kTile) {
                const int ts = std::min(kTile, T - t0);
                m0();
                if (moe_prefill_src && moe_prefill_src->dn_out != nullptr) {
                    if (use_fp8_down_onfly) {
                        k_hc4_inject_add_norm_and_injw_batched<true, true, true, true, false, 2><<<ts, 256, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            nullptr,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, nullptr,
                            *moe_prefill_src, t0, nullptr, xn_xsc);
                    } else if (use_fp8_down_tc05) {
                        k_hc4_inject_add_norm_and_injw_batched<true, true, true, true, false, 1><<<ts, 256, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            nullptr,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, nullptr,
                            *moe_prefill_src, t0, xn_fp8, xn_xsc);
                    } else if (hc4_fuse_v8_env) {
                        k_hc4_inject_add_norm_v8_l2xn<true><<<ts, 128, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            nullptr,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, nullptr,
                            *moe_prefill_src, t0);
                    } else if (use_alu_bf16) {
                        k_hc4_inject_add_norm_and_injw_batched<true, true, true, true, true><<<ts, 256, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            nullptr,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, nullptr,
                            *moe_prefill_src, t0);
                    } else {
                        k_hc4_inject_add_norm_and_injw_batched<true, true, true, true><<<ts, 256, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            nullptr,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, nullptr,
                            *moe_prefill_src, t0);
                    }
                } else if (use_v8_l2xn) {
                    MoePrefillCombineSrc empty_moe{};
                    k_hc4_inject_add_norm_v8_l2xn<false><<<ts, 128, 0, stream>>>(
                        hyper + (size_t)t0 * kHCDim,
                        block_out + (size_t)t0 * kHidden,
                        inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                        next_hc.hc_norm,
                        inject_w_inout ? next_hc.block_inject : nullptr,
                        scratch_xn,
                        abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale,
                        empty_moe, 0);
                } else if (use_v8_noinj) {
                    k_hc4_inject_add_norm_v8_noinj<true, true><<<ts, 128, 0, stream>>>(
                        hyper + (size_t)t0 * kHCDim,
                        block_out + (size_t)t0 * kHidden,
                        inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                        next_hc.hc_norm,
                        scratch_xn,
                        abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale);
                    if (inject_w_inout && next_hc.block_inject) {
                        k_hc4_injw_from_xn_mma16<<<(ts + 15) / 16, 256, 0, stream>>>(
                            scratch_xn, next_hc.block_inject, inject_w_inout + (size_t)t0 * kHC, ts);
                    }
                } else if (use_t2_nomoe && !use_fp8_down_onfly && !use_fp8_down_tc05) {
                    k_hc4_inject_add_norm_and_injw_t4<true, true, true, false, 2><<<(ts + 1) / 2, 256, 0, stream>>>(
                        hyper + (size_t)t0 * kHCDim,
                        block_out + (size_t)t0 * kHidden,
                        inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                        next_hc.hc_norm,
                        inject_w_inout ? next_hc.block_inject : nullptr,
                        scratch_xn,
                        abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale, ts,
                        MoePrefillCombineSrc{}, 0,
                        block_tok_scale ? (block_tok_scale + t0) : nullptr);
                } else if (use_batched_t2) {
                    k_hc4_inject_add_norm_and_injw_batched_t2<true, true><<<(ts + 1) / 2, 256, 0, stream>>>(
                        hyper + (size_t)t0 * kHCDim,
                        block_out + (size_t)t0 * kHidden,
                        inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                        next_hc.hc_norm,
                        inject_w_inout ? next_hc.block_inject : nullptr,
                        scratch_xn,
                        abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale, ts);
                } else if (use_batched_v8) {
                    k_hc4_inject_add_norm_and_injw_batched_v8<true, true><<<ts, 128, 0, stream>>>(
                        hyper + (size_t)t0 * kHCDim,
                        block_out + (size_t)t0 * kHidden,
                        inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                        next_hc.hc_norm,
                        inject_w_inout ? next_hc.block_inject : nullptr,
                        scratch_xn,
                        abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale);
                } else if (use_batched) {
                    if (use_split_injw) {
                        if (use_alu_bf16) {
                            k_hc4_inject_add_norm_and_injw_batched<true, true, false, false, true><<<ts, 256, 0, stream>>>(
                                hyper + (size_t)t0 * kHCDim,
                                block_out + (size_t)t0 * kHidden,
                                inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                                next_hc.hc_norm,
                                nullptr,
                                scratch_xn,
                                abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale,
                                MoePrefillCombineSrc{}, 0, nullptr, nullptr,
                                block_tok_scale ? (block_tok_scale + t0) : nullptr);
                        } else {
                            k_hc4_inject_add_norm_and_injw_batched<true, true, false, false, false><<<ts, 256, 0, stream>>>(
                                hyper + (size_t)t0 * kHCDim,
                                block_out + (size_t)t0 * kHidden,
                                inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                                next_hc.hc_norm,
                                nullptr,
                                scratch_xn,
                                abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale,
                                MoePrefillCombineSrc{}, 0, nullptr, nullptr,
                                block_tok_scale ? (block_tok_scale + t0) : nullptr);
                        }
                        if (inject_w_inout && next_hc.block_inject) {
                            k_hc4_injw_from_xn_mma16<<<(ts + 15) / 16, 256, 0, stream>>>(
                                scratch_xn, next_hc.block_inject, inject_w_inout + (size_t)t0 * kHC, ts);
                        }
                    } else if (use_alu_bf16) {
                        k_hc4_inject_add_norm_and_injw_batched<true, true, true, false, true><<<ts, 256, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            block_out + (size_t)t0 * kHidden,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale,
                            MoePrefillCombineSrc{}, 0, nullptr, nullptr,
                            block_tok_scale ? (block_tok_scale + t0) : nullptr);
                    } else if (use_fp8_down_onfly) {
                        k_hc4_inject_add_norm_and_injw_batched<true, true, true, false, false, 2><<<ts, 256, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            block_out + (size_t)t0 * kHidden,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale,
                            MoePrefillCombineSrc{}, 0, nullptr, xn_xsc);
                    } else if (use_fp8_down_tc05) {
                        k_hc4_inject_add_norm_and_injw_batched<true, true, true, false, false, 1><<<ts, 256, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            block_out + (size_t)t0 * kHidden,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale,
                            MoePrefillCombineSrc{}, 0, xn_fp8, xn_xsc);
                    } else {
                        k_hc4_inject_add_norm_and_injw_batched<true, true, true, false, false><<<ts, 256, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            block_out + (size_t)t0 * kHidden,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale,
                            MoePrefillCombineSrc{}, 0, nullptr, nullptr,
                            block_tok_scale ? (block_tok_scale + t0) : nullptr);
                    }
                } else if (use_v8_inj) {
                    if (use_cs_hy) {
                        k_hc4_inject_add_norm_and_injw_v8<true><<<ts, 128, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            block_out + (size_t)t0 * kHidden,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale);
                    } else {
                        k_hc4_inject_add_norm_and_injw_v8<false><<<ts, 128, 0, stream>>>(
                            hyper + (size_t)t0 * kHCDim,
                            block_out + (size_t)t0 * kHidden,
                            inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                            next_hc.hc_norm,
                            inject_w_inout ? next_hc.block_inject : nullptr,
                            scratch_xn,
                            abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale);
                    }
                } else if (use_cs_all) {
                    k_hc4_inject_add_norm_and_injw<true, true><<<ts, 256, 0, stream>>>(
                        hyper + (size_t)t0 * kHCDim,
                        block_out + (size_t)t0 * kHidden,
                        inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                        next_hc.hc_norm,
                        inject_w_inout ? next_hc.block_inject : nullptr,
                        scratch_xn,
                        abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale);
                } else if (use_cs_hy) {
                    k_hc4_inject_add_norm_and_injw<true, false><<<ts, 256, 0, stream>>>(
                        hyper + (size_t)t0 * kHCDim,
                        block_out + (size_t)t0 * kHidden,
                        inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                        next_hc.hc_norm,
                        inject_w_inout ? next_hc.block_inject : nullptr,
                        scratch_xn,
                        abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale);
                } else {
                    k_hc4_inject_add_norm_and_injw<false, false><<<ts, 256, 0, stream>>>(
                        hyper + (size_t)t0 * kHCDim,
                        block_out + (size_t)t0 * kHidden,
                        inject_w_inout ? (inject_w_inout + (size_t)t0 * kHC) : nullptr,
                        next_hc.hc_norm,
                        inject_w_inout ? next_hc.block_inject : nullptr,
                        scratch_xn,
                        abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale);
                }
                m1(t_inj);

                if (use_tc05_upmix && fp8_scratch != nullptr) {
                    uint8_t* d_fp8 = reinterpret_cast<uint8_t*>(fp8_scratch);
                    float*   d_xsc = (use_fp8_down_tc05 || use_fp8_down_onfly)
                        ? reinterpret_cast<float*>(fp8_base + (512ull << 10))
                        : reinterpret_cast<float*>(d_fp8 + (((size_t)ts * kHCRank + 255ull) & ~255ull));
                    static const bool hc4_use_tanh = []() {
                        const char* e = std::getenv("PICO_HC4_TANH");
                        return e ? (std::atoi(e) != 0) : true; // Wave-9A: exact 0.5+0.5*tanh(x/2) (-30ms/8K, parity 11/11!)
                    }();
                    static const bool hc4_split_mma = []() {
                        const char* e = std::getenv("PICO_HC4_SPLIT_MMA");
                        return e ? (std::atoi(e) != 0) : true;
                    }();
                    static const bool hc4_fuse_silu = []() {
                        const char* e = std::getenv("PICO_HC4_FUSE_SILU");
                        return e ? (std::atoi(e) != 0) : true; // Fuse silu_quant_down_fp8 into up_mix_v4 prologue
                    }();
                    const int total_units = (kHidden / 128) * ((ts + 63) >> 6);
                    const int n_ctas = std::min(14, total_units);
                    const bool can_fuse_silu = hc4_fuse_silu && use_tc05_up_v4 && hc4_use_tanh && !use_v4_cs_xn && hc4_split_mma && (n_ctas <= 14);
                    const __nv_bfloat16* fuse_down_ptr = nullptr;
                    unsigned int* fuse_bar_ptr = nullptr;
                    unsigned int  fuse_bar_tgt = 0u;

                    if (use_fp8_down_onfly) {
                        static int32_t* d_done_cnt_onfly = []() {
                            int32_t* p = nullptr;
                            CUDA_CHECK(cudaMalloc(&p, 32 * sizeof(int32_t)));
                            CUDA_CHECK(cudaMemset(p, 0, 32 * sizeof(int32_t)));
                            return p;
                        }();
                        const int n_m = (ts + 127) >> 7;
                        const int split_k = (hc4_down_fp8_sk_env > 0) ? hc4_down_fp8_sk_env
                            : ((n_m <= 2) ? 4 : ((n_m <= 4) ? 3 : ((n_m <= 7) ? 2 : 1)));
                        float* part_f32 = reinterpret_cast<float*>(fp8_base + (2ull << 20));
                        const CUtensorMap tm_W = hc4_get_fp8_tmap(next_hc.down.fp8, kHCRank, 128);
                        m0();
                        if ((ts & 127) == 0) {
                            k_hc4_down_fp8_onfly_tc05<true><<<dim3(n_m, split_k), 320, kHc4DownFp8OnflySmem, stream>>>(
                                scratch_xn, xn_xsc, tm_W, next_hc.down.row_scale, part_f32, d_done_cnt_onfly, d_fp8, d_xsc, ts, split_k);
                        } else {
                            k_hc4_down_fp8_onfly_tc05<false><<<dim3(n_m, split_k), 320, kHc4DownFp8OnflySmem, stream>>>(
                                scratch_xn, xn_xsc, tm_W, next_hc.down.row_scale, part_f32, d_done_cnt_onfly, d_fp8, d_xsc, ts, split_k);
                        }
                        m1(t_dn);
                    } else if (use_fp8_down_tc05) {
                        const int n_m = (ts + 127) >> 7;
                        const int split_k = (hc4_down_fp8_sk_env > 0) ? hc4_down_fp8_sk_env
                            : ((n_m <= 2) ? 4 : ((n_m <= 4) ? 3 : ((n_m <= 7) ? 2 : 1)));
                        float* part_f32 = reinterpret_cast<float*>(fp8_base + (18ull << 20));
                        const CUtensorMap tm_X = hc4_get_fp8_tmap(xn_fp8,           ts,      128);
                        const CUtensorMap tm_W = hc4_get_fp8_tmap(next_hc.down.fp8, kHCRank, 128);
                        m0();
                        if (split_k == 1) {
                            if ((ts & 127) == 0) {
                                k_hc4_down_fp8_tc05_splitk<true, true><<<dim3(n_m, 1), 320, kHc4DownFp8Tc05Smem, stream>>>(
                                    tm_X, tm_W, next_hc.down.row_scale, xn_xsc, nullptr, d_fp8, d_xsc, ts, 1);
                            } else {
                                k_hc4_down_fp8_tc05_splitk<false, true><<<dim3(n_m, 1), 320, kHc4DownFp8Tc05Smem, stream>>>(
                                    tm_X, tm_W, next_hc.down.row_scale, xn_xsc, nullptr, d_fp8, d_xsc, ts, 1);
                            }
                            m1(t_dn);
                        } else {
                            if ((ts & 127) == 0) {
                                k_hc4_down_fp8_tc05_splitk<true, false><<<dim3(n_m, split_k), 320, kHc4DownFp8Tc05Smem, stream>>>(
                                    tm_X, tm_W, nullptr, nullptr, part_f32, nullptr, nullptr, ts, split_k);
                            } else {
                                k_hc4_down_fp8_tc05_splitk<false, false><<<dim3(n_m, split_k), 320, kHc4DownFp8Tc05Smem, stream>>>(
                                    tm_X, tm_W, nullptr, nullptr, part_f32, nullptr, nullptr, ts, split_k);
                            }
                            m1(t_dn);
                            m0();
                            k_hc4_down_fp8_reduce_silu_quant<<<(ts + 7) / 8, 256, 0, stream>>>(
                                part_f32, next_hc.down.row_scale, xn_xsc, d_fp8, d_xsc, ts, split_k);
                            m1(t_si);
                        }
                    } else if (hc4_down_tc05_env == 4 && w_down_bf16 != nullptr) {
                        static int32_t* d_done_cnt256 = []() {
                            int32_t* p = nullptr;
                            CUDA_CHECK(cudaMalloc(&p, 32 * sizeof(int32_t)));
                            CUDA_CHECK(cudaMemset(p, 0, 32 * sizeof(int32_t)));
                            return p;
                        }();
                        const int n_m = (ts + 255) >> 8;
                        const int split_k = (hc4_down_fp8_sk_env > 0) ? hc4_down_fp8_sk_env
                            : ((n_m <= 2) ? 7 : ((n_m <= 4) ? 7 : ((n_m <= 7) ? 2 : 1)));
                        float* part_f32 = reinterpret_cast<float*>(fp8_base + (18ull << 20));
                        const CUtensorMap tm_X = hc4_get_bf16_tmap(scratch_xn,  ts,      128);
                        const CUtensorMap tm_W = hc4_get_bf16_tmap(w_down_bf16, kHCRank, 128);
                        m0();
                        if ((ts & 255) == 0) {
                            k_hc4_down_bf16_m256n256_tc05<true><<<dim3(n_m, split_k), 320, kHc4DownBf16M256N256Smem, stream>>>(
                                tm_X, tm_W, part_f32, d_done_cnt256, d_fp8, d_xsc, ts, split_k);
                        } else {
                            k_hc4_down_bf16_m256n256_tc05<false><<<dim3(n_m, split_k), 320, kHc4DownBf16M256N256Smem, stream>>>(
                                tm_X, tm_W, part_f32, d_done_cnt256, d_fp8, d_xsc, ts, split_k);
                        }
                        m1(t_dn);
                    } else if (hc4_down_tc05_env == 3 && w_down_bf16 != nullptr) {
                        static int32_t* d_done_cnt = []() {
                            int32_t* p = nullptr;
                            CUDA_CHECK(cudaMalloc(&p, 32 * sizeof(int32_t)));
                            CUDA_CHECK(cudaMemset(p, 0, 32 * sizeof(int32_t)));
                            return p;
                        }();
                        const int n_m = (ts + 127) >> 7;
                        const int split_k = (hc4_down_fp8_sk_env > 0) ? hc4_down_fp8_sk_env
                            : ((n_m <= 2) ? 4 : ((n_m <= 4) ? 3 : ((n_m <= 7) ? 2 : 1)));
                        float* part_f32 = reinterpret_cast<float*>(fp8_base + (18ull << 20));
                        const CUtensorMap tm_X = hc4_get_bf16_tmap(scratch_xn,  ts,      128);
                        const CUtensorMap tm_W = hc4_get_bf16_tmap(w_down_bf16, kHCRank, 128);
                        m0();
                        if ((ts & 127) == 0) {
                            k_hc4_down_bf16_m128n256_tc05<true><<<dim3(n_m, split_k), 320, kHc4DownBf16M128N256Smem, stream>>>(
                                tm_X, tm_W, part_f32, d_done_cnt, d_fp8, d_xsc, ts, split_k);
                        } else {
                            k_hc4_down_bf16_m128n256_tc05<false><<<dim3(n_m, split_k), 320, kHc4DownBf16M128N256Smem, stream>>>(
                                tm_X, tm_W, part_f32, d_done_cnt, d_fp8, d_xsc, ts, split_k);
                        }
                        m1(t_dn);
                    } else if (hc4_down_tc05_env == 1 && w_down_bf16 != nullptr) {
                        const int n_tiles = (ts + 63) >> 6;
                        const int split_k = (n_tiles <= 2) ? 4 : ((n_tiles <= 4) ? 4 : ((n_tiles <= 7) ? 2 : 1));
                        float* part_f32 = reinterpret_cast<float*>(
                            reinterpret_cast<uint8_t*>(d_xsc) + (((size_t)ts * sizeof(float) + 255ull) & ~255ull));
                        const CUtensorMap tm_W = hc4_get_bf16_tmap(w_down_bf16, kHCRank, 128);
                        const CUtensorMap tm_X = hc4_get_bf16_tmap(scratch_xn,  ts,      64);
                        m0();
                        if ((ts & 63) == 0) {
                            k_hc4_down_bf16_tcgen05_splitk<true><<<dim3(n_tiles, split_k), 320, kHc4DownSplitKSmem, stream>>>(
                                tm_W, tm_X, part_f32, ts, split_k);
                        } else {
                            k_hc4_down_bf16_tcgen05_splitk<false><<<dim3(n_tiles, split_k), 320, kHc4DownSplitKSmem, stream>>>(
                                tm_W, tm_X, part_f32, ts, split_k);
                        }
                        m1(t_dn);
                        m0();
                        k_hc4_down_splitk_reduce_silu_quant<<<(ts + 7) / 8, 256, 0, stream>>>(
                            part_f32, d_fp8, d_xsc, ts, split_k);
                        m1(t_si);
                    } else if (use_tc05_down && w_down_bf16 != nullptr) {
                        m0();
                        const bool use_n32 = (ts <= 512);
                        if (use_n32) {
                            const int g_dn = (ts + 31) >> 5;
                            if ((ts & 31) == 0) {
                                k_hc4_down_silu_quant_tcgen05<32, true><<<g_dn, 256, kHc4DownTc05Smem, stream>>>(
                                    w_down_bf16, scratch_xn, d_fp8, d_xsc, ts);
                            } else {
                                k_hc4_down_silu_quant_tcgen05<32, false><<<g_dn, 256, kHc4DownTc05Smem, stream>>>(
                                    w_down_bf16, scratch_xn, d_fp8, d_xsc, ts);
                            }
                        } else {
                            const int g_dn = (ts + 63) >> 6;
                            if ((ts & 63) == 0) {
                                k_hc4_down_silu_quant_tcgen05<64, true><<<g_dn, 256, kHc4DownTc05Smem, stream>>>(
                                    w_down_bf16, scratch_xn, d_fp8, d_xsc, ts);
                            } else {
                                k_hc4_down_silu_quant_tcgen05<64, false><<<g_dn, 256, kHc4DownTc05Smem, stream>>>(
                                    w_down_bf16, scratch_xn, d_fp8, d_xsc, ts);
                            }
                        }
                        m1(t_dn);
                    } else {
                        m0();
                        if (w_down_bf16 != nullptr) {
                            bf16_linear(cublas, w_down_bf16, scratch_xn, scratch_down, ts, next_hc.down.N, next_hc.down.K, stream, false);
                        } else {
                            dense_linear(cublas, next_hc.down, scratch_xn, scratch_down, ts, fp8_scratch, stream, false);
                        }
                        m1(t_dn);
                        if (can_fuse_silu) {
                            static unsigned int* s_hc4_bar = nullptr;
                            static unsigned int  s_bar_gen = 0u;
                            if (!s_hc4_bar) {
                                CUDA_CHECK(cudaMalloc(&s_hc4_bar, sizeof(unsigned int)));
                                CUDA_CHECK(cudaMemset(s_hc4_bar, 0, sizeof(unsigned int)));
                            }
                            if (s_bar_gen > 0xF0000000u) {
                                CUDA_CHECK(cudaMemsetAsync(s_hc4_bar, 0, sizeof(unsigned int), stream));
                                s_bar_gen = 0u;
                            }
                            s_bar_gen += (unsigned int)n_ctas;
                            fuse_down_ptr = scratch_down;
                            fuse_bar_ptr  = s_hc4_bar;
                            fuse_bar_tgt  = s_bar_gen;
                        } else {
                            m0();
                            k_hc4_silu_quant_down_fp8<<<(ts + 7) / 8, 256, 0, stream>>>(scratch_down, d_fp8, d_xsc, ts);
                            m1(t_si);
                        }
                    }
                    m0();
                    __nv_bfloat16* const tile_mix_out = mixed_out + (size_t)t0 * kHidden;
                    const bool cs_out = (hc4_mode >= 20) && (t0 + ts < T);
                    auto launch_up = [&](auto tag_full, auto tag_cs) {
                        constexpr bool F = decltype(tag_full)::value;
                        constexpr bool C = decltype(tag_cs)::value;
                        if (use_tc05_up_v4) {
                            if (hc4_use_tanh && use_v4_cs_xn) {
                                k_hc4_up_mix_tcgen05_v4<F, C, true, true><<<n_ctas, 512, kHc4UpMixTc05V3Smem, stream>>>(
                                    next_hc.up.fp8, next_hc.up.row_scale, d_fp8, d_xsc, scratch_xn,
                                    tile_mix_out, ts, hd_ptr, mix_amax_ptr);
                            } else if (hc4_use_tanh) {
                                if (hc4_split_mma) {
                                    static const bool hc4_up_prefold = []() {
                                        const char* e = std::getenv("PICO_HC4_UP_PREFOLD");
                                        return e ? (std::atoi(e) != 0) : true; // Pre-fold w_up_row_scale*0.5 during TMEM drain
                                    }();
                                    if (hc4_up_prefold) {
                                        k_hc4_up_mix_tcgen05_v4<F, C, true, false, true, true><<<n_ctas, 512, kHc4UpMixTc05V3Smem, stream>>>(
                                            next_hc.up.fp8, next_hc.up.row_scale, d_fp8, d_xsc, scratch_xn,
                                            tile_mix_out, ts, hd_ptr, mix_amax_ptr,
                                            fuse_down_ptr, fuse_bar_ptr, fuse_bar_tgt);
                                    } else {
                                        k_hc4_up_mix_tcgen05_v4<F, C, true, false, true, false><<<n_ctas, 512, kHc4UpMixTc05V3Smem, stream>>>(
                                            next_hc.up.fp8, next_hc.up.row_scale, d_fp8, d_xsc, scratch_xn,
                                            tile_mix_out, ts, hd_ptr, mix_amax_ptr,
                                            fuse_down_ptr, fuse_bar_ptr, fuse_bar_tgt);
                                    }
                                } else {
                                    k_hc4_up_mix_tcgen05_v4<F, C, true, false, false><<<n_ctas, 512, kHc4UpMixTc05V3Smem, stream>>>(
                                        next_hc.up.fp8, next_hc.up.row_scale, d_fp8, d_xsc, scratch_xn,
                                        tile_mix_out, ts, hd_ptr, mix_amax_ptr);
                                }
                            } else {
                                k_hc4_up_mix_tcgen05_v4<F, C, false, false><<<n_ctas, 512, kHc4UpMixTc05V3Smem, stream>>>(
                                    next_hc.up.fp8, next_hc.up.row_scale, d_fp8, d_xsc, scratch_xn,
                                    tile_mix_out, ts, hd_ptr, mix_amax_ptr);
                            }
                        } else if (hc4_use_tanh) {
                            k_hc4_up_mix_tcgen05_v3<F, C, true><<<n_ctas, 256, kHc4UpMixTc05V3Smem, stream>>>(
                                next_hc.up.fp8, next_hc.up.row_scale, d_fp8, d_xsc, scratch_xn,
                                tile_mix_out, ts);
                        } else {
                            k_hc4_up_mix_tcgen05_v3<F, C, false><<<n_ctas, 256, kHc4UpMixTc05V3Smem, stream>>>(
                                next_hc.up.fp8, next_hc.up.row_scale, d_fp8, d_xsc, scratch_xn,
                                tile_mix_out, ts);
                        }
                    };
                    if ((ts & 63) == 0) {
                        if (cs_out) launch_up(std::true_type{}, std::true_type{});
                        else        launch_up(std::true_type{}, std::false_type{});
                    } else {
                        if (cs_out) launch_up(std::false_type{}, std::true_type{});
                        else        launch_up(std::false_type{}, std::false_type{});
                    }
                    m1(t_up);
                } else {
                    m0();
                    if (w_down_bf16 != nullptr) {
                        bf16_linear(cublas, w_down_bf16, scratch_xn, scratch_down, ts, next_hc.down.N, next_hc.down.K, stream, false);
                    } else {
                        dense_linear(cublas, next_hc.down, scratch_xn, scratch_down, ts, fp8_scratch, stream, false);
                    }
                    m1(t_dn);
                    m0();
                    int n_down = ts * kHCRank;
                    k_silu_div4_inplace<<<((n_down >> 3) + 255) / 256, 256, 0, stream>>>(scratch_down, n_down);
                    m1(t_si);

                    if (use_fused_upmix) {
                        m0();
                        dim3 g(kHidden / 64, (ts + 31) / 32);
                        k_hc4_up_mix_fp8_mma_prefill<<<g, 128, 0, stream>>>(
                            next_hc.up.fp8, next_hc.up.row_scale, scratch_down, scratch_xn,
                            mixed_out + (size_t)t0 * kHidden, ts);
                        m1(t_up);
                    } else {
                        m0();
                        bool need_sc = dense_linear(cublas, next_hc.up, scratch_down, scratch_up, ts, fp8_scratch, stream, false, true);
                        m1(t_up);

                        m0();
                        if (use_v8_mix) {
                            if (use_cs_all) {
                                k_hc4_mix_reduce_v8<true><<<ts, 128, 0, stream>>>(
                                    scratch_xn, scratch_up, need_sc ? next_hc.up.row_scale : nullptr,
                                    mixed_out + (size_t)t0 * kHidden, ts);
                            } else {
                                k_hc4_mix_reduce_v8<false><<<ts, 128, 0, stream>>>(
                                    scratch_xn, scratch_up, need_sc ? next_hc.up.row_scale : nullptr,
                                    mixed_out + (size_t)t0 * kHidden, ts);
                            }
                        } else {
                            k_hc4_mix_reduce_and_inject<<<ts, 256, 0, stream>>>(
                                scratch_xn, scratch_up, need_sc ? next_hc.up.row_scale : nullptr,
                                nullptr, mixed_out + (size_t)t0 * kHidden, nullptr, ts);
                        }
                        m1(t_mix);
                    }
                }
            }
            if (do_hc4_l2_pin && hc4_pin_b > 0) {
                pico_set_l2_window(stream, nullptr, 0, 0);
                if (hc4_l2_pin == 5) {
                    CUDA_CHECK(cudaCtxResetPersistingL2Cache());
                }
            }
            if (out_mixed_preamax && mix_amax_ptr != nullptr) {
                *out_mixed_preamax = true;
            }
        }

        if (do_sp) {
            fprintf(stderr, "[subprof HC4_FUSED(mode=%d T=%d) x80] total=%.2fms | inj_norm_w=%.2f down=%.2f silu=%.2f up=%.2f mix=%.2f\n",
                    hc4_mode, T, 80*(t_inj+t_dn+t_si+t_up+t_mix), 80*t_inj, 80*t_dn, 80*t_si, 80*t_up, 80*t_mix);
            if (hd_ptr) {
                uint64_t h[6] = {};
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(h, hd_ptr, 6 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                double inv_u = (h[5] > 0) ? (1.0 / (double)h[5]) : 0.0;
                fprintf(stderr, "  [hc4_up_diag T=%d units=%llu] cyc/unit: tot=%.0f ldw=%.0f wait_mma=%.0f tmem=%.0f ep=%.0f\n",
                        T, (unsigned long long)h[5], h[0]*inv_u, h[1]*inv_u, h[2]*inv_u, h[3]*inv_u, h[4]*inv_u);
            }
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        return;
    }

    // Fast Decode/Verify/Batch HC4 (T <= 64, FP8):
    // 1) 4x-Parallel Fused [ablate] + inject_add + norm (0.22ms vs 0.66ms!)
    // 2) Piggybacked hc.down + silu(x/4) + parallel 16-CTA next_W_inj (0 extra launches!)
    // 3) Split-S hc.up_mix (210 GB/s!)
    if (T <= 64 && next_hc.down.dtype == DenseDType::FP8) {
        static int sp_h1 = 0, sp_h4 = 0;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const bool unc = (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone);
        const bool do_sp = subprof_enabled() && unc && ((T == 1 && ++sp_h1 == 100) || (T == 4 && ++sp_h4 == 40));
        cudaEvent_t e0, e1; float dt = 0; double t_inj=0, t_mix=0;
        if (do_sp) { cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0, stream); }
        static const bool hc4_inj_pdl_reg = []() {
            pdl_register(k_hc4_inject_add_norm_4x);
            pdl_register(k_hc4_inj_norm_down_4s);
            pdl_register(k_hc4_inj_norm_down_m1<false>);
            pdl_register(k_hc4_inj_norm_down_m1<true>);
            pdl_register(k_hc4_up_mix_fp8_mma_v8_fused<4, 1>);
            return true;
        }();
        (void)hc4_inj_pdl_reg;
        static const bool use_fused_m1 = []() {
            const char* e = std::getenv("PICO_HC4_FUSED_M1");
            return e ? (std::atoi(e) != 0) : false; // 0=6-split down + 1-wave 48-reg up_mix (fastest: 12.96ms B1, 18.13ms B4!)
        }();
        if (use_fused_m1 && T == 1 && scratch_up != nullptr && fp8_scratch != nullptr &&
            next_hc.up.dtype == DenseDType::FP8 && next_hc.down.dtype == DenseDType::FP8) {
            const int grid_n = 64 + (inject_w_inout ? 4 : 0);
            float* part_f32 = reinterpret_cast<float*>(fp8_scratch);
            if (abl_u0 && abl_u1) {
                k_hc4_inj_norm_down_m1<true><<<grid_n, 128, 0, stream>>>(
                    hyper, block_out, inject_w_inout, next_hc.hc_norm,
                    next_hc.down.fp8, inject_w_inout ? next_hc.block_inject : nullptr,
                    abl_u0, abl_u1, abl_a0, abl_a1,
                    scratch_up, scratch_xn, part_f32);
            } else {
                k_hc4_inj_norm_down_m1<false><<<grid_n, 128, 0, stream>>>(
                    hyper, block_out, inject_w_inout, next_hc.hc_norm,
                    next_hc.down.fp8, inject_w_inout ? next_hc.block_inject : nullptr,
                    nullptr, nullptr, 0.0f, 0.0f,
                    scratch_up, scratch_xn, part_f32);
            }
            const float* part_inj = inject_w_inout ? (part_f32 + (size_t)4 * kHCRank) : nullptr;
            k_hc4_up_mix_fp8_mma_v8_fused<4, 1><<<64, 256, 0, stream>>>(
                part_f32, next_hc.down.row_scale, next_hc.up.fp8, next_hc.up.row_scale,
                scratch_xn, mixed_out, 1, scratch_up, hyper, part_inj, inject_w_inout);
            if (do_sp) {
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1);
                fprintf(stderr, "[subprof HC4_T1 x80 FUSED_M1] total=%.2fms\n", 80*dt);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            return;
        }
        static const bool use_fused_inj = []() {
            const char* e = std::getenv("PICO_HC4_FUSED_INJ");
            return e ? (std::atoi(e) != 0) : false;
        }();
        if (use_fused_inj && T <= 4 && scratch_up != nullptr && next_hc.up.dtype == DenseDType::FP8 && next_hc.down.dtype == DenseDType::FP8) {
            const int grid_n = 64 + (inject_w_inout ? 4 : 0);
            float* part_f32 = reinterpret_cast<float*>(scratch_down);
            k_hc4_inj_norm_down_4s<<<grid_n, 128, 0, stream>>>(
                hyper, block_out, inject_w_inout, next_hc.hc_norm,
                next_hc.down.fp8, inject_w_inout ? next_hc.block_inject : nullptr,
                abl_u0, abl_u1, abl_a0, abl_a1,
                scratch_up, scratch_xn, part_f32, T);
            const float* part_inj = inject_w_inout ? (part_f32 + (size_t)4 * T * kHCRank) : nullptr;
            k_hc4_up_mix_fp8_mma_v8_fused<4, 1><<<64, 256, 0, stream>>>(
                part_f32, next_hc.down.row_scale, next_hc.up.fp8, next_hc.up.row_scale,
                scratch_xn, mixed_out, T, scratch_up, hyper, part_inj, inject_w_inout);
            if (do_sp) {
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1);
                fprintf(stderr, "[subprof HC4_T%d x80 FUSED] total=%.2fms\n", T, 80*dt);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            return;
        }
        static const bool m1_mma_inj = []() {
            const char* e = std::getenv("PICO_HC4_M1_MMA");
            return e ? (std::atoi(e) != 0) : true;
        }();
        __half* xn_f16 = (((T >= 2) || (T == 1 && m1_mma_inj)) && scratch_up) ? reinterpret_cast<__half*>(scratch_up) : nullptr;
        k_hc4_inject_add_norm_4x<<<T * kHC, 256, 0, stream>>>(
            hyper, block_out, inject_w_inout, next_hc.hc_norm, scratch_xn, xn_f16,
            abl_u0, abl_u1, abl_a0, abl_a1,
            (T == 1) ? moe_part4 : nullptr, (T == 1) ? moe_sh_out : nullptr, (T == 1) ? moe_sh_gate : nullptr);
        if (do_sp) { cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1); t_inj = dt; cudaEventRecord(e0, stream); }
        hc4_mix_impl(cublas, next_hc, hyper, mixed_out, inject_w_inout, scratch_xn, scratch_down, scratch_up,
                     fp8_scratch, T, stream, true, xn_f16 != nullptr);
        if (do_sp) {
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1); t_mix = dt;
            fprintf(stderr, "[subprof HC4_T%d x80] total=%.2fms | inj_norm_4x=%.2f down+up_mix=%.2f\n",
                    T, 80*(t_inj+t_mix), 80*t_inj, 80*t_mix);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        return;
    }

    // Fallback for BF16 weights or 33 <= T < 64
    k_hc4_inject_add_norm_and_injw<<<T, 256, 0, stream>>>(
        hyper, block_out, inject_w_inout, next_hc.hc_norm,
        inject_w_inout ? next_hc.block_inject : nullptr, scratch_xn,
        abl_u0, abl_u1, abl_a0, abl_a1, block_out_scale);
    hc4_mix(cublas, next_hc, hyper, mixed_out, nullptr, scratch_xn, scratch_down, scratch_up,
            fp8_scratch, T, stream, true);
}

void hc4_inject_add(__nv_bfloat16* hyper,
                    const __nv_bfloat16* block_out,
                    const float* inject_w,
                    int T,
                    cudaStream_t stream) {
    k_hc4_inject_add<<<T, 256, 0, stream>>>(hyper, block_out, inject_w, T);
}

void hc4_inject_add_and_norm(__nv_bfloat16* hyper,
                             const __nv_bfloat16* block_out,
                             const float* inject_w,
                             const __nv_bfloat16* next_norm,
                             __nv_bfloat16* next_scratch_xn,
                             int T,
                             cudaStream_t stream) {
    k_hc4_inject_add_and_norm<<<T * kHC, 256, 0, stream>>>(
        hyper, block_out, inject_w, next_norm, next_scratch_xn);
}

void hc4_ablate_subspace(__nv_bfloat16* block_out,
                         const float* u0,
                         const float* u1,
                         float alpha0,
                         float alpha1,
                         int T,
                         cudaStream_t stream) {
    if (T <= 0) return;
    k_hc4_ablate_subspace<<<T, 256, 0, stream>>>(block_out, u0, u1, alpha0, alpha1);
}

void hc4_copy_aux_tap(const __nv_bfloat16* mixed,
                      __nv_bfloat16* aux_slot,
                      int T,
                      int aux_stride,
                      int slot_offset,
                      cudaStream_t stream) {
    k_hc4_copy_aux_tap<<<T, 256, 0, stream>>>(mixed, aux_slot, T, aux_stride, slot_offset);
}

void hc4_contract(const __nv_bfloat16* hyper,
                  __nv_bfloat16* aux_slot,
                  int T,
                  int aux_stride,
                  int slot_offset,
                  cudaStream_t stream) {
    k_hc4_contract<<<T, 256, 0, stream>>>(hyper, aux_slot, T, aux_stride, slot_offset);
}

} // namespace pico
