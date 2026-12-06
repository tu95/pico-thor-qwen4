#include "moe_nvfp4.cuh"
#include "dense.cuh"

#include <algorithm>
#include <cfloat>
#include <chrono>

namespace pico {
namespace {

// ============================================================================
// 1. Exact Top-8 Softmax Router (norm_topk_prob = true)
//    Grid = (T), Block = 256 (1 thread per expert)
// ============================================================================
__global__ void k_moe_router_topk8(const float* __restrict__ logits, // [T, 256]
                                   int32_t* __restrict__ topk_ids,   // [T, 8]
                                   float* __restrict__ topk_w)       // [T, 8]
{
    const int t = blockIdx.x;
    const int e = threadIdx.x; // 0..255
    const int lane = e & 31, wid = e >> 5;

    float v = logits[(size_t)t * kExperts + e];
    __shared__ float sm_red[8];

    // 1) Exact softmax over 256 experts in FP32
    float mx = warp_reduce_max(v);
    if (lane == 0) sm_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm_red[lane] : -FLT_MAX;
        m = warp_reduce_max(m);
        if (lane == 0) sm_red[0] = m;
    }
    __syncthreads();
    float p = __expf(v - sm_red[0]);
    float sm = warp_reduce_sum(p);
    if (lane == 0) sm_red[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_red[0] = s;
    }
    __syncthreads();
    p /= sm_red[0];

    // 2) Select exact top-8 by iterative block-max (8 rounds, zero sort overhead)
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t chosen_ids[8];
    __shared__ float chosen_w[8];
    bool alive = true;

    for (int k = 0; k < kTopK; ++k) {
        float bv = alive ? p : -FLT_MAX;
        int32_t bi = e;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? sm_v[lane] : -FLT_MAX;
            bi = (lane < 8) ? sm_i[lane] : 256;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                chosen_ids[k] = bi;
                chosen_w[k]   = bv;
            }
        }
        __syncthreads();
        if (e == chosen_ids[k]) alive = false;
    }

    // 3) Renormalize top-8 weights (norm_topk_prob = true) and write out
    if (e < kTopK) {
        float sum8 = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) sum8 += chosen_w[k];
        topk_ids[(size_t)t * kTopK + e] = chosen_ids[e];
        topk_w[(size_t)t * kTopK + e]   = chosen_w[e] / sum8;
    }
}

// ============================================================================
// 2. Group (token, topk_slot) by expert ID + compact active expert list (0 host sync!)
// ============================================================================
__global__ void k_moe_count_and_prefix(const int32_t* __restrict__ topk_ids,
                                       int32_t* __restrict__ exp_cnt,
                                       int32_t* __restrict__ exp_off,
                                       int32_t* __restrict__ exp_cur,
                                       int32_t* __restrict__ active_exp,
                                       int32_t* __restrict__ num_active,
                                       int N_pairs) {
    const int e = threadIdx.x;
    __shared__ int32_t cnt[256];
    __shared__ int32_t scan[256];
    __shared__ int32_t act_scan[256];

    cnt[e] = 0;
    __syncthreads();

    for (int i = e; i < N_pairs; i += 256) {
        atomicAdd(&cnt[topk_ids[i]], 1);
    }
    __syncthreads();

    int c = cnt[e];
    exp_cnt[e] = c;
    scan[e] = c;
    act_scan[e] = (c > 0) ? 1 : 0;
    __syncthreads();

    for (int stride = 1; stride < 256; stride <<= 1) {
        int v1 = (e >= stride) ? scan[e - stride] : 0;
        int v2 = (e >= stride) ? act_scan[e - stride] : 0;
        __syncthreads();
        scan[e] += v1;
        act_scan[e] += v2;
        __syncthreads();
    }

    int off = (e == 0) ? 0 : scan[e - 1];
    exp_off[e] = off;
    exp_cur[e] = off;
    if (c > 0) {
        int aidx = (e == 0) ? 0 : act_scan[e - 1];
        active_exp[aidx] = e;
    }
    if (e == 255) {
        exp_off[256] = scan[255];
        *num_active  = act_scan[255];
    }
}

__global__ void k_moe_scatter_pairs(const int32_t* __restrict__ topk_ids,
                                    const float* __restrict__ topk_w,
                                    int32_t* __restrict__ exp_cur,
                                    int32_t* __restrict__ sorted_tok,
                                    float* __restrict__ sorted_w,
                                    int32_t* __restrict__ pair_to_sorted,
                                    int N_pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_pairs) return;
    int e = topk_ids[i];
    int pos = atomicAdd(&exp_cur[e], 1);
    sorted_tok[pos] = i / kTopK;
    sorted_w[pos]   = topk_w[i];
    if (pair_to_sorted) pair_to_sorted[i] = pos;
}

// Fused 1-CTA TopK-8 + Count + Prefix + Scatter for T = 2..64 (replaces 3 launches -> 1, -80 launches/step!):
// Uses 1 warp per token (zero block barriers in topk!), SMEM warp+block scan (2 barriers), and SMEM atomic scatter!
__global__ void k_moe_topk8_count_scatter_fused(const float* __restrict__ logits, // [T, 256]
                                                int32_t* __restrict__ topk_ids,   // [T, 8]
                                                float* __restrict__ topk_w,       // [T, 8]
                                                int32_t* __restrict__ exp_cnt,
                                                int32_t* __restrict__ exp_off,
                                                int32_t* __restrict__ exp_cur,
                                                int32_t* __restrict__ active_exp,
                                                int32_t* __restrict__ num_active,
                                                int32_t* __restrict__ sorted_tok,
                                                float* __restrict__ sorted_w,
                                                int32_t* __restrict__ pair_to_sorted,
                                                int T) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ int32_t sm_cnt[256];
    __shared__ int32_t sm_cur[256];
    __shared__ int32_t sm_ids[512]; // T <= 64 -> T*8 <= 512!
    __shared__ float   sm_w[512];
    __shared__ int32_t sm_wc[8], sm_wa[8], sm_woc[8], sm_woa[8];

    sm_cnt[tid] = 0;
    __syncthreads();

    // Step 1: 1 warp per token (zero block barriers!)
    for (int t = wid; t < T; t += 8) {
        const float* row = logits + (size_t)t * kExperts;
        float v[8];
        float mx = -FLT_MAX;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __ldg(row + j * 32 + lane);
            mx = fmaxf(mx, v[j]);
        }
        mx = warp_reduce_max(mx);
        float sm = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __expf(v[j] - mx);
            sm += v[j];
        }
        sm = warp_reduce_sum(sm);
        const float inv_sm = 1.0f / sm;
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= inv_sm;

        uint32_t alive = 0xFFu;
        int32_t chosen_id[kTopK];
        float   chosen_w[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = -FLT_MAX;
            int32_t bi = 256;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (alive & (1u << j)) {
                    const int e = j * 32 + lane;
                    if (v[j] > bv || (v[j] == bv && e < bi)) { bv = v[j]; bi = e; }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            chosen_id[k] = bi;
            chosen_w[k]  = bv;
            if ((bi & 31) == lane) alive &= ~(1u << (bi >> 5));
        }
        if (lane == 0) {
            float sum8 = 0.0f;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) sum8 += chosen_w[k];
            const float inv8 = 1.0f / sum8;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const int p = t * kTopK + k;
                sm_ids[p] = chosen_id[k];
                sm_w[p]   = chosen_w[k] * inv8;
                atomicAdd(&sm_cnt[chosen_id[k]], 1);
            }
        }
    }
    __syncthreads();

    // Step 2: 2-barrier warp+block exclusive scan on sm_cnt & active flag
    const int c = sm_cnt[tid];
    const int a = (c > 0) ? 1 : 0;
    int wc = c, wa = a;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int uc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
        int ua = __shfl_up_sync(0xFFFFFFFFu, wa, off);
        if (lane >= off) { wc += uc; wa += ua; }
    }
    if (lane == 31) { sm_wc[wid] = wc; sm_wa[wid] = wa; }
    __syncthreads();
    if (wid == 0 && lane < 8) {
        int myc = sm_wc[lane], mya = sm_wa[lane];
        int exc_c = 0, exc_a = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int cc = __shfl_sync(0xFFu, myc, w);
            int ca = __shfl_sync(0xFFu, mya, w);
            if (w < lane) { exc_c += cc; exc_a += ca; }
        }
        sm_woc[lane] = exc_c;
        sm_woa[lane] = exc_a;
        if (lane == 7) {
            exp_off[256] = exc_c + myc;
            *num_active  = exc_a + mya;
        }
    }
    __syncthreads();

    const int off  = sm_woc[wid] + (wc - c);
    const int aidx = sm_woa[wid] + (wa - a);
    exp_cnt[tid] = c;
    exp_off[tid] = off;
    exp_cur[tid] = off;
    sm_cur[tid]  = off;
    if (c > 0) active_exp[aidx] = tid;
    __syncthreads();

    // Step 3: SMEM atomic scatter (0 global atomic contention!)
    const int n_pairs = T * kTopK;
    for (int idx = tid; idx < n_pairs; idx += 256) {
        const int e = sm_ids[idx];
        const float w = sm_w[idx];
        topk_ids[idx] = e;
        topk_w[idx]   = w;
        const int pos = atomicAdd(&sm_cur[e], 1);
        sorted_tok[pos] = idx >> 3;
        sorted_w[pos]   = w;
        if (pair_to_sorted) pair_to_sorted[idx] = pos;
    }
}

// ============================================================================
// 3A. Ultra-Fast Zero-SMEM uint4 Tensor Core (sm_110a mma_f16_m16n8k16)
//     NVFP4 MoE Kernels for T = 1 (Decode) & T = 2..32 (Verify / Batched Verify)
//     Measured on Thor sm_110a (262.5 GB/s ceiling):
//       T=8 GateUp 258.1 GB/s (98.3%) | T=8 Down 250.6 GB/s (95.5%)
//       T=1 GateUp 240.0 GB/s (91.4%) | T=1 Down 182.7 GB/s (zero-atomic + fused shared!)
// ============================================================================
__device__ __forceinline__ __half f32_to_f16_clamped(float x) {
    return __float2half_rn(fminf(fmaxf(x, -65000.0f), 65000.0f));
}

__global__ void k_bf16_to_f16_clamped_u4(const __nv_bfloat16* __restrict__ src,
                                         __half* __restrict__ dst,
                                         int n_u4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + i);
        reinterpret_cast<uint4*>(dst)[i] = bf16x8_to_f16x8_clamped(v);
    }
}

// Helper: unpack 4 FP8 bytes -> 2 f16x2 pairs (hardware cvt.rn.f16x2.e4m3x2)
__device__ __forceinline__ void moe_fp8x4_to_f16x2_pair(uint32_t w, uint32_t& h0, uint32_t& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short)(w & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short)(w >> 16)));
#else
    __half2 p0 = __floats2half2_rn(fp8_e4m3_to_f32((uint8_t)(w & 0xFFu)),
                                   fp8_e4m3_to_f32((uint8_t)((w >> 8) & 0xFFu)));
    __half2 p1 = __floats2half2_rn(fp8_e4m3_to_f32((uint8_t)((w >> 16) & 0xFFu)),
                                   fp8_e4m3_to_f32((uint8_t)((w >> 24) & 0xFFu)));
    h0 = *reinterpret_cast<uint32_t*>(&p0);
    h1 = *reinterpret_cast<uint32_t*>(&p1);
#endif
}

__device__ __forceinline__ float moe_fp8_dot16_bf16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                                    const __nv_bfloat16* xp) {
    const uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp) + 0);
    const uint4 xb = __ldg(reinterpret_cast<const uint4*>(xp) + 1);
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
    auto d4 = [&](uint32_t w, __nv_bfloat162 b0, __nv_bfloat162 b1) {
        uint32_t h0, h1;
        moe_fp8x4_to_f16x2_pair(w, h0, h1);
        float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        float2 xf0 = __bfloat1622float2(b0);
        float2 xf1 = __bfloat1622float2(b1);
        return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, wf1.y * xf1.y)));
    };
    return d4(w0, pa[0], pa[1]) + d4(w1, pa[2], pa[3]) + d4(w2, pb[0], pb[1]) + d4(w3, pb[2], pb[3]);
}

// ============================================================================
// Stage-1 Mega-Fusion (T == 1 FP8): Router + Shared Gate + Shared GateUp(v8) + x_f16
// Grid = 129 CTAs (bid=0: sh_gate+x_f16 | bid=1..64: router | bid=65..128: sh_gu), Block = 256!
// Eliminates 120 kernel launches/token, verified 0.677 -> 0.555 ms (227 GB/s, 43 regs, 0 spills)!
// ============================================================================
__global__ void k_moe_stage1_mega_m1(const __nv_bfloat16* __restrict__ W_r,    // [256, 2048]
                                     const __nv_bfloat16* __restrict__ W_sg,   // [1, 2048]
                                     const uint8_t* __restrict__ W_shg,        // [512, 2048] FP8
                                     const float* __restrict__ sc_shg,         // [512]
                                     const uint8_t* __restrict__ W_shu,        // [512, 2048] FP8
                                     const float* __restrict__ sc_shu,         // [512]
                                     const __nv_bfloat16* __restrict__ X,      // [1, 2048]
                                     float* __restrict__ router_out,           // [1, 256]
                                     float* __restrict__ sh_gate_out,          // [1]
                                     __nv_bfloat16* __restrict__ sh_inter_out, // [1, 512]
                                     __half* __restrict__ x_f16_out) {         // [1, 2048]
    const int bid  = blockIdx.x;
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    if (bid == 0) {
        // Piggyback x_f16 conversion directly onto shared_expert_gate (1 uint4/thread = 2048 exact!)
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X) + tx);
        reinterpret_cast<uint4*>(x_f16_out)[tx] = bf16x8_to_f16x8_clamped(xv);
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W_sg) + tx);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            float2 xf = __bfloat1622float2(xp[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        acc = warp_reduce_sum(acc);
        __shared__ float sm_sg[8];
        if (lane == 0) sm_sg[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm_sg[lane] : 0.0f);
            if (lane == 0) sh_gate_out[0] = v;
        }
        return;
    }

    if (bid <= 64) {
        // Router: 64 CTAs x 4 rows/CTA (2 warps/row) = 256 experts!
        const int r_loc = wid >> 1; // 0..3
        const int k_wid = wid & 1;  // 0..1
        const int row   = (bid - 1) * 4 + r_loc;
        const uint4* w_vec = reinterpret_cast<const uint4*>(W_r + (size_t)row * kHidden);
        const uint4* x_vec = reinterpret_cast<const uint4*>(X);
        float acc = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int kv = (k_wid * 4 + it) * 32 + lane;
            uint4 wv = __ldg(w_vec + kv);
            uint4 xv = __ldg(x_vec + kv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wp[j]);
                float2 xf = __bfloat1622float2(xp[j]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        acc = warp_reduce_sum(acc);
        __shared__ float sm[4][2];
        if (lane == 0) sm[r_loc][k_wid] = acc;
        __syncthreads();
        if (k_wid == 0 && lane == 0) {
            router_out[row] = sm[r_loc][0] + sm[r_loc][1];
        }
        return;
    }

    // Shared Gate + Up + SiLU*Mul: 64 CTAs x 8 rows/CTA = 512 rows, 256-bit v8.u32 loads!
    const int row = (bid - 65) * 8 + wid;
    const uint8_t* wg = W_shg + (size_t)row * kHidden;
    const uint8_t* wu = W_shu + (size_t)row * kHidden;
    float ag = 0.0f, au = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int kc = it * 32 + lane;
        uint32_t w0[8];
        ld_v8_u32(wg + (size_t)kc * 32, w0);
        ag += moe_fp8_dot16_bf16(w0[0], w0[1], w0[2], w0[3], X + (size_t)kc * 32);
        ag += moe_fp8_dot16_bf16(w0[4], w0[5], w0[6], w0[7], X + (size_t)kc * 32 + 16);
        ld_v8_u32(wu + (size_t)kc * 32, w0);
        au += moe_fp8_dot16_bf16(w0[0], w0[1], w0[2], w0[3], X + (size_t)kc * 32);
        au += moe_fp8_dot16_bf16(w0[4], w0[5], w0[6], w0[7], X + (size_t)kc * 32 + 16);
    }
    ag = warp_reduce_sum(ag) * __ldg(sc_shg + row);
    au = warp_reduce_sum(au) * __ldg(sc_shu + row);
    if (lane == 0) {
        sh_inter_out[row] = f32_to_bf16(silu_f32(ag) * au);
    }
}

// ============================================================================
// Stage-1 Mega-Fusion (2 <= T <= 32 FP8): Router + Shared Gate + Shared GateUp + x_f16
// Grid = 49 CTAs (bid=0: sh_gate+x_f16 | bid=1..16: router | bid=17..48: sh_gu), Block = 256!
// Eliminates 80 kernel launches per Verify T=8 / Batched B=4 pass!
// ============================================================================
template <int M_TILES>
__global__ void k_moe_stage1_mega_mma(const __nv_bfloat16* __restrict__ W_r,    // [256, 2048]
                                      const __nv_bfloat16* __restrict__ W_sg,   // [1, 2048]
                                      const uint8_t* __restrict__ W_shg,        // [512, 2048] FP8
                                      const float* __restrict__ sc_shg,         // [512]
                                      const uint8_t* __restrict__ W_shu,        // [512, 2048] FP8
                                      const float* __restrict__ sc_shu,         // [512]
                                      const __nv_bfloat16* __restrict__ X,      // [M, 2048]
                                      float* __restrict__ router_out,           // [M, 256]
                                      float* __restrict__ sh_gate_out,          // [M]
                                      __nv_bfloat16* __restrict__ sh_inter_out, // [M, 512]
                                      __half* __restrict__ x_f16_out,           // [M, 2048]
                                      int M) {
    const int bid  = blockIdx.x;
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    __shared__ union {
        struct { float g[8][32][M_TILES * 4]; float u[8][32][M_TILES * 4]; } gu;
        float sg[32][8];
    } sm;

    if (bid == 0) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W_sg) + tx);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
        const float2 w2 = __bfloat1622float2(wp[2]), w3 = __bfloat1622float2(wp[3]);
        for (int t = 0; t < M; ++t) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * kHidden) + tx);
            reinterpret_cast<uint4*>(x_f16_out + (size_t)t * kHidden)[tx] = bf16x8_to_f16x8_clamped(xv);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 x0 = __bfloat1622float2(xp[0]), x1 = __bfloat1622float2(xp[1]);
            const float2 x2 = __bfloat1622float2(xp[2]), x3 = __bfloat1622float2(xp[3]);
            float acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                        fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, w3.y * x3.y)))))));
            acc = warp_reduce_sum(acc);
            if (lane == 0) sm.sg[t][wid] = acc;
        }
        __syncthreads();
        if (tx < M) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += sm.sg[tx][w];
            sh_gate_out[tx] = s;
        }
        return;
    }

    const int gid = lane >> 2;
    const int tid = lane & 3;
    const uint4* xm[M_TILES];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X + (size_t)mr * kHidden) : nullptr;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    if (bid <= 16) {
        // Router: 16 CTAs x 16 rows/CTA = 256 experts (BF16 MMA split-K-8)
        const int row0 = (bid - 1) * 16 + gid;
        const int row1 = row0 + 8;
        const uint4* W0 = reinterpret_cast<const uint4*>(W_r + (size_t)row0 * kHidden);
        const uint4* W1 = reinterpret_cast<const uint4*>(W_r + (size_t)row1 * kHidden);
        float d[M_TILES][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0]=0; d[mt][1]=0; d[mt][2]=0; d[mt][3]=0; }
        for (int k32 = wid; k32 < (kHidden >> 5); k32 += 8) {
            const int ku = k32 * 4 + tid;
            uint4 w0 = __ldg(W0 + ku);
            uint4 w1 = __ldg(W1 + ku);
            uint32_t a0[4] = {w0.x, w1.x, w0.y, w1.y};
            uint32_t a1[4] = {w0.z, w1.z, w0.w, w1.w};
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xv = xm[mt] ? __ldg(xm[mt] + ku) : z4;
                mma_bf16_m16n8k16(d[mt], a0, xv.x, xv.y);
                mma_bf16_m16n8k16(d[mt], a1, xv.z, xv.w);
            }
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int r = 0; r < 4; ++r) sm.gu.g[wid][lane][mt * 4 + r] = d[mt][r];
        }
        __syncthreads();
        if (wid == 0) {
            const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                float s[4] = {0, 0, 0, 0};
#pragma unroll
                for (int w = 0; w < 8; ++w) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) s[r] += sm.gu.g[w][lane][mt * 4 + r];
                }
                const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
                if (gm0 < M) { router_out[(size_t)gm0 * kExperts + row0] = s[0]; router_out[(size_t)gm0 * kExperts + row1] = s[2]; }
                if (gm1 < M) { router_out[(size_t)gm1 * kExperts + row0] = s[1]; router_out[(size_t)gm1 * kExperts + row1] = s[3]; }
            }
        }
        return;
    }

    // Shared Gate + Up + SiLU*Mul: 32 CTAs x 16 rows/CTA = 512 rows (FP8 MMA split-K-8)
    const int row0 = (bid - 17) * 16 + gid;
    const int row1 = row0 + 8;
    const uint4* Wg0 = reinterpret_cast<const uint4*>(W_shg + (size_t)row0 * kHidden);
    const uint4* Wg1 = reinterpret_cast<const uint4*>(W_shg + (size_t)row1 * kHidden);
    const uint4* Wu0 = reinterpret_cast<const uint4*>(W_shu + (size_t)row0 * kHidden);
    const uint4* Wu1 = reinterpret_cast<const uint4*>(W_shu + (size_t)row1 * kHidden);
    float dg[M_TILES][4], du[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        dg[mt][0]=0; dg[mt][1]=0; dg[mt][2]=0; dg[mt][3]=0;
        du[mt][0]=0; du[mt][1]=0; du[mt][2]=0; du[mt][3]=0;
    }

    for (int k64 = wid; k64 < (kHidden >> 6); k64 += 8) {
        const int kw   = k64 * 4 + tid;
        const int xoff = kw * 2;
        uint4 wg0 = __ldg(Wg0 + kw), wg1 = __ldg(Wg1 + kw);
        uint4 wu0 = __ldg(Wu0 + kw), wu1 = __ldg(Wu1 + kw);
        if constexpr (M_TILES == 1) {
            uint4 xa = xm[0] ? bf16x8_to_f16x8_clamped(__ldg(xm[0] + xoff + 0)) : z4;
            uint4 xb = xm[0] ? bf16x8_to_f16x8_clamped(__ldg(xm[0] + xoff + 1)) : z4;
            uint32_t a[4];
            moe_fp8x4_to_f16x2_pair(wg0.x, a[0], a[2]); moe_fp8x4_to_f16x2_pair(wg1.x, a[1], a[3]); mma_f16_m16n8k16(dg[0], a, xa.x, xa.y);
            moe_fp8x4_to_f16x2_pair(wg0.y, a[0], a[2]); moe_fp8x4_to_f16x2_pair(wg1.y, a[1], a[3]); mma_f16_m16n8k16(dg[0], a, xa.z, xa.w);
            moe_fp8x4_to_f16x2_pair(wg0.z, a[0], a[2]); moe_fp8x4_to_f16x2_pair(wg1.z, a[1], a[3]); mma_f16_m16n8k16(dg[0], a, xb.x, xb.y);
            moe_fp8x4_to_f16x2_pair(wg0.w, a[0], a[2]); moe_fp8x4_to_f16x2_pair(wg1.w, a[1], a[3]); mma_f16_m16n8k16(dg[0], a, xb.z, xb.w);
            moe_fp8x4_to_f16x2_pair(wu0.x, a[0], a[2]); moe_fp8x4_to_f16x2_pair(wu1.x, a[1], a[3]); mma_f16_m16n8k16(du[0], a, xa.x, xa.y);
            moe_fp8x4_to_f16x2_pair(wu0.y, a[0], a[2]); moe_fp8x4_to_f16x2_pair(wu1.y, a[1], a[3]); mma_f16_m16n8k16(du[0], a, xa.z, xa.w);
            moe_fp8x4_to_f16x2_pair(wu0.z, a[0], a[2]); moe_fp8x4_to_f16x2_pair(wu1.z, a[1], a[3]); mma_f16_m16n8k16(du[0], a, xb.x, xb.y);
            moe_fp8x4_to_f16x2_pair(wu0.w, a[0], a[2]); moe_fp8x4_to_f16x2_pair(wu1.w, a[1], a[3]); mma_f16_m16n8k16(du[0], a, xb.z, xb.w);
        } else {
            uint32_t g0[4], g1[4], u0[4], u1[4];
            moe_fp8x4_to_f16x2_pair(wg0.x, g0[0], g0[2]); moe_fp8x4_to_f16x2_pair(wg1.x, g0[1], g0[3]);
            moe_fp8x4_to_f16x2_pair(wg0.y, g1[0], g1[2]); moe_fp8x4_to_f16x2_pair(wg1.y, g1[1], g1[3]);
            moe_fp8x4_to_f16x2_pair(wu0.x, u0[0], u0[2]); moe_fp8x4_to_f16x2_pair(wu1.x, u0[1], u0[3]);
            moe_fp8x4_to_f16x2_pair(wu0.y, u1[0], u1[2]); moe_fp8x4_to_f16x2_pair(wu1.y, u1[1], u1[3]);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xa = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 0)) : z4;
                mma_f16_m16n8k16(dg[mt], g0, xa.x, xa.y);
                mma_f16_m16n8k16(dg[mt], g1, xa.z, xa.w);
                mma_f16_m16n8k16(du[mt], u0, xa.x, xa.y);
                mma_f16_m16n8k16(du[mt], u1, xa.z, xa.w);
            }
            moe_fp8x4_to_f16x2_pair(wg0.z, g0[0], g0[2]); moe_fp8x4_to_f16x2_pair(wg1.z, g0[1], g0[3]);
            moe_fp8x4_to_f16x2_pair(wg0.w, g1[0], g1[2]); moe_fp8x4_to_f16x2_pair(wg1.w, g1[1], g1[3]);
            moe_fp8x4_to_f16x2_pair(wu0.z, u0[0], u0[2]); moe_fp8x4_to_f16x2_pair(wu1.z, u0[1], u0[3]);
            moe_fp8x4_to_f16x2_pair(wu0.w, u1[0], u1[2]); moe_fp8x4_to_f16x2_pair(wu1.w, u1[1], u1[3]);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xb = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 1)) : z4;
                mma_f16_m16n8k16(dg[mt], g0, xb.x, xb.y);
                mma_f16_m16n8k16(dg[mt], g1, xb.z, xb.w);
                mma_f16_m16n8k16(du[mt], u0, xb.x, xb.y);
                mma_f16_m16n8k16(du[mt], u1, xb.z, xb.w);
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sm.gu.g[wid][lane][mt * 4 + r] = dg[mt][r];
            sm.gu.u[wid][lane][mt * 4 + r] = du[mt][r];
        }
    }
    __syncthreads();

    if (wid == 0) {
        const float scg0 = __ldg(sc_shg + row0), scg1 = __ldg(sc_shg + row1);
        const float scu0 = __ldg(sc_shu + row0), scu1 = __ldg(sc_shu + row1);
        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float sg[4] = {0,0,0,0}, su[4] = {0,0,0,0};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    sg[r] += sm.gu.g[w][lane][mt * 4 + r];
                    su[r] += sm.gu.u[w][lane][mt * 4 + r];
                }
            }
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (gm0 < M) {
                sh_inter_out[(size_t)gm0 * kSharedFF + row0] = f32_to_bf16(silu_f32(sg[0] * scg0) * (su[0] * scu0));
                sh_inter_out[(size_t)gm0 * kSharedFF + row1] = f32_to_bf16(silu_f32(sg[2] * scg1) * (su[2] * scu1));
            }
            if (gm1 < M) {
                sh_inter_out[(size_t)gm1 * kSharedFF + row0] = f32_to_bf16(silu_f32(sg[1] * scg0) * (su[1] * scu0));
                sh_inter_out[(size_t)gm1 * kSharedFF + row1] = f32_to_bf16(silu_f32(sg[3] * scg1) * (su[3] * scu1));
            }
        }
    }
}

// ============================================================================
// Low-Reg Sequential 256-Bit (v8.u32) NVFP4 GateUp M == 1 Helper (74 regs, 0 spills, 243 GB/s!)
// ============================================================================
__device__ __forceinline__ void moe_nvfp4_gu_m1_v8_warp(const uint8_t* __restrict__ gate_up_codes,
                                                        const uint8_t* __restrict__ gate_up_scales,
                                                        const float* __restrict__ gate_s2,
                                                        const float* __restrict__ up_s2,
                                                        const __half* __restrict__ x_f16,
                                                        const int32_t* __restrict__ topk_ids,
                                                        __half* __restrict__ inter_f16,
                                                        int slot, int wr, int lane) {
    const int e   = topk_ids[slot];
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int r0  = wr + gid;
    const int r1  = r0 + 8;
    const int ur0 = kMoeFF + r0;
    const int ur1 = kMoeFF + r1;

    constexpr int kKB = kHidden / 16; // 128
    constexpr size_t kExpCode  = (size_t)(2 * kMoeFF) * (kHidden / 2);
    constexpr size_t kExpScale = (size_t)(2 * kMoeFF) * kKB;
    const uint8_t* ec = gate_up_codes  + (size_t)e * kExpCode;
    const uint8_t* es = gate_up_scales + (size_t)e * kExpScale;

    const uint4* xm = (gid == 0) ? reinterpret_cast<const uint4*>(x_f16) : nullptr;
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);

    auto run_half = [&](const uint8_t* c0, const uint8_t* c1, int sr0, int sr1,
                        int kv, float (&acc)[4]) {
        uint32_t w0[8], w1[8];
        ld_v8_u32(c0 + (size_t)kv * 32, w0);
        ld_v8_u32(c1 + (size_t)kv * 32, w1);
        const int kb = kv * 4;
        const uint32_t s0 = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(sr0, kb, kKB)));
        const uint32_t s1 = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(sr1, kb, kKB)));
        const int xo = kv * 8;
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = ue4m3_to_f16x2_u32((s0 >> (sb * 8)) & 0xFFu);
            const uint32_t sc1 = ue4m3_to_f16x2_u32((s1 >> (sb * 8)) & 0xFFu);
            const uint4 xa = xm ? __ldg(xm + xo + sb * 2 + 0) : z4;
            e2m1x8_scaled_to_f16x2(w0[sb * 2 + 0], sc0, b0);
            e2m1x8_scaled_to_f16x2(w1[sb * 2 + 0], sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
            mma_f16_m16n8k16(acc, a, xa.x, xa.y);
            mma_f16_m16n8k16(acc, a2, xa.z, xa.w);

            const uint4 xb = xm ? __ldg(xm + xo + sb * 2 + 1) : z4;
            e2m1x8_scaled_to_f16x2(w0[sb * 2 + 1], sc0, b0);
            e2m1x8_scaled_to_f16x2(w1[sb * 2 + 1], sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
            mma_f16_m16n8k16(acc, a, xb.x, xb.y);
            mma_f16_m16n8k16(acc, a2, xb.z, xb.w);
        }
    };

    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const uint8_t* gc0 = ec + (size_t)r0 * (kHidden / 2);
        const uint8_t* gc1 = ec + (size_t)r1 * (kHidden / 2);
#pragma unroll 1
        for (int k_it = 0; k_it < 8; ++k_it) {
            run_half(gc0, gc1, r0, r1, k_it * 4 + tid, g_acc);
        }
    }
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const uint8_t* uc0 = ec + (size_t)ur0 * (kHidden / 2);
        const uint8_t* uc1 = ec + (size_t)ur1 * (kHidden / 2);
#pragma unroll 1
        for (int k_it = 0; k_it < 8; ++k_it) {
            run_half(uc0, uc1, ur0, ur1, k_it * 4 + tid, u_acc);
        }
    }

    if (tid == 0) {
        const float gs2 = __ldg(gate_s2 + e);
        const float us2 = __ldg(up_s2 + e);
        inter_f16[(size_t)slot * kMoeFF + r0] = f32_to_f16_clamped(silu_f32(g_acc[0] * gs2) * (u_acc[0] * us2));
        inter_f16[(size_t)slot * kMoeFF + r1] = f32_to_f16_clamped(silu_f32(g_acc[2] * gs2) * (u_acc[2] * us2));
    }
}

// Low-Reg Sequential 256-Bit (v8.u32) NVFP4 GateUp M=1: Grid=(kMoeFF/32, 8)=128 CTAs, Block=64 (2 warps)
__global__ void k_moe_nvfp4_gate_up_m1_v8(const uint8_t* __restrict__ gate_up_codes,
                                          const uint8_t* __restrict__ gate_up_scales,
                                          const float* __restrict__ gate_s2,
                                          const float* __restrict__ up_s2,
                                          const __half* __restrict__ x_f16,
                                          const int32_t* __restrict__ topk_ids,
                                          __half* __restrict__ inter_f16) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wr   = (blockIdx.x * 2 + wid) * 16;
    moe_nvfp4_gu_m1_v8_warp(gate_up_codes, gate_up_scales, gate_s2, up_s2,
                            x_f16, topk_ids, inter_f16, blockIdx.y, wr, lane);
}

// Stage-2 Low-Reg Sequential 256-Bit Mega-Fusion (T == 1 FP8): Routed GateUp(64 CTAs) + Shared Down(64 CTAs)!
// Grid = 128 CTAs, Block = 128 (4 warps): eliminates 40 launches/token AND keeps ~70 regs (0 spills)!
__global__ void k_moe_stage2_gu_shdn_m1(const uint8_t* __restrict__ gate_up_codes,
                                        const uint8_t* __restrict__ gate_up_scales,
                                        const float* __restrict__ gate_s2,
                                        const float* __restrict__ up_s2,
                                        const __half* __restrict__ x_f16,
                                        const int32_t* __restrict__ topk_ids,
                                        __half* __restrict__ inter_f16,
                                        const uint8_t* __restrict__ W_shdn,     // [2048, 512] FP8
                                        const float* __restrict__ sc_shdn,      // [2048]
                                        const __nv_bfloat16* __restrict__ sh_in,// [1, 512]
                                        __nv_bfloat16* __restrict__ sh_out) {   // [1, 2048]
    const int bid  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (bid < 64) {
        const int slot = bid >> 3;        // 0..7
        const int rb   = bid & 7;         // 0..7 -> 64 rows/CTA (8 * 64 = 512 exact!)
        const int wr   = (rb * 4 + wid) * 16;
        moe_nvfp4_gu_m1_v8_warp(gate_up_codes, gate_up_scales, gate_s2, up_s2,
                                x_f16, topk_ids, inter_f16, slot, wr, lane);
        return;
    }

    const int hw = lane >> 4;
    const int hl = lane & 15;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const int row_base = ((bid - 64) * 8 + wid * 2 + hw) * 4;
    const __nv_bfloat16* xp = sh_in + hl * 32;

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        uint32_t w[8];
        ld_v8_u32(W_shdn + (size_t)row * kSharedFF + hl * 32, w);
        float acc = moe_fp8_dot16_bf16(w[0], w[1], w[2], w[3], xp)
                  + moe_fp8_dot16_bf16(w[4], w[5], w[6], w[7], xp + 16);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            acc += __shfl_xor_sync(hw_mask, acc, off, 16);
        if (hl == 0) {
            sh_out[row] = f32_to_bf16(acc * __ldg(sc_shdn + row));
        }
    }
}

// Fused Router [256, 2048] + Shared Expert Gate [1, 2048] BF16->FP32 (eliminates 40 k_bf16_n1 launches!)
// M == 1: Grid = 128 + 1 = 129 CTAs, Block = 256 (4 warps/row for router + 1 parallel CTA for sh_gate!)
__global__ void k_moe_router_shgate_m1(const __nv_bfloat16* __restrict__ W_r,   // [256, 2048]
                                       const __nv_bfloat16* __restrict__ W_sg,  // [1, 2048]
                                       const __nv_bfloat16* __restrict__ X,     // [1, 2048]
                                       float* __restrict__ router_out,          // [1, 256]
                                       float* __restrict__ sh_gate_out) {       // [1]
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    if (blockIdx.x == (kExperts / 2)) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W_sg) + tx);
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X) + tx);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            float2 xf = __bfloat1622float2(xp[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        acc = warp_reduce_sum(acc);
        __shared__ float sm_sg[8];
        if (lane == 0) sm_sg[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm_sg[lane] : 0.0f);
            if (lane == 0) sh_gate_out[0] = v;
        }
        return;
    }

    const int r_loc = wid >> 2; // 0..1
    const int k_wid = wid & 3;  // 0..3
    const int row   = blockIdx.x * 2 + r_loc;
    const uint4* w_vec = reinterpret_cast<const uint4*>(W_r + (size_t)row * kHidden);
    const uint4* x_vec = reinterpret_cast<const uint4*>(X);
    float acc = 0.0f;
    for (int kv = k_wid * 32 + lane; kv < (kHidden >> 3); kv += 128) {
        uint4 wv = __ldg(w_vec + kv);
        uint4 xv = __ldg(x_vec + kv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            float2 xf = __bfloat1622float2(xp[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[2][4];
    if (lane == 0) sm[r_loc][k_wid] = acc;
    __syncthreads();
    if (k_wid == 0 && lane == 0) {
        router_out[row] = sm[r_loc][0] + sm[r_loc][1] + sm[r_loc][2] + sm[r_loc][3];
    }
}

// M = 2..32: Grid = 16 + 1 = 17 CTAs, Block = 256 (8-warp split-K MMA router + 1 parallel CTA for sh_gate!)
template <int M_TILES>
__global__ void k_moe_router_shgate_mma(const __nv_bfloat16* __restrict__ W_r,  // [256, 2048]
                                        const __nv_bfloat16* __restrict__ W_sg, // [1, 2048]
                                        const __nv_bfloat16* __restrict__ X,    // [M, 2048]
                                        float* __restrict__ router_out,         // [M, 256]
                                        float* __restrict__ sh_gate_out,        // [M]
                                        int M) {
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    __shared__ union {
        float red[8][32][M_TILES * 4];
        float sg[32][8];
    } sm;

    if (blockIdx.x == (kExperts / 16)) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W_sg) + tx);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
        const float2 w2 = __bfloat1622float2(wp[2]), w3 = __bfloat1622float2(wp[3]);
        for (int t = 0; t < M; ++t) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * kHidden) + tx);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 x0 = __bfloat1622float2(xp[0]), x1 = __bfloat1622float2(xp[1]);
            const float2 x2 = __bfloat1622float2(xp[2]), x3 = __bfloat1622float2(xp[3]);
            float acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                        fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, w3.y * x3.y)))))));
            acc = warp_reduce_sum(acc);
            if (lane == 0) sm.sg[t][wid] = acc;
        }
        __syncthreads();
        if (tx < M) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += sm.sg[tx][w];
            sh_gate_out[tx] = s;
        }
        return;
    }

    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int row0 = blockIdx.x * 16 + gid;
    const int row1 = row0 + 8;
    const uint4* W0 = reinterpret_cast<const uint4*>(W_r + (size_t)row0 * kHidden);
    const uint4* W1 = reinterpret_cast<const uint4*>(W_r + (size_t)row1 * kHidden);
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0]=0; d[mt][1]=0; d[mt][2]=0; d[mt][3]=0; }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    for (int k32 = wid; k32 < (kHidden >> 5); k32 += 8) {
        const int ku = k32 * 4 + tid;
        uint4 w0 = __ldg(W0 + ku);
        uint4 w1 = __ldg(W1 + ku);
        uint32_t a0[4] = {w0.x, w1.x, w0.y, w1.y};
        uint32_t a1[4] = {w0.z, w1.z, w0.w, w1.w};
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr = mt * 8 + gid;
            uint4 xv = (mr < M) ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)mr * kHidden) + ku) : z4;
            mma_bf16_m16n8k16(d[mt], a0, xv.x, xv.y);
            mma_bf16_m16n8k16(d[mt], a1, xv.z, xv.w);
        }
    }
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sm.red[wid][lane][mt * 4 + r] = d[mt][r];
    }
    __syncthreads();
    if (wid == 0) {
        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s[4] = {0, 0, 0, 0};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
#pragma unroll
                for (int r = 0; r < 4; ++r) s[r] += sm.red[w][lane][mt * 4 + r];
            }
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (gm0 < M) { router_out[(size_t)gm0 * kExperts + row0] = s[0]; router_out[(size_t)gm0 * kExperts + row1] = s[2]; }
            if (gm1 < M) { router_out[(size_t)gm1 * kExperts + row0] = s[1]; router_out[(size_t)gm1 * kExperts + row1] = s[3]; }
        }
    }
}

// M=1 Down 8-Warp Split-Expert 256-Bit ld.global.nc.v8.u32 ZERO-ATOMIC + Fused Shared Expert Combine!
// Grid = (kHidden / 16 = 128), Block = 256 (8 warps: 1 warp per expert slot=0..7 -> 1024 warps = full BW!)
// Verified on Thor sm_110a: 1.03 ms -> 0.824 ms (229 GB/s, 56 regs, 0 spills!!)!
__global__ void k_moe_nvfp4_down_m1_8w_v8(const uint8_t* __restrict__ down_codes,   // [256, 2048, 256]
                                          const uint8_t* __restrict__ down_scales,  // [256, 2048, 32] swizzled
                                          const float* __restrict__ down_s2,
                                          const __half* __restrict__ inter_f16,     // [8, 512]
                                          const int32_t* __restrict__ topk_ids,     // [8]
                                          const float* __restrict__ topk_w,         // [8]
                                          const __nv_bfloat16* __restrict__ sh_out, // [1, 2048] or nullptr
                                          const float* __restrict__ sh_gate_raw,    // [1] or nullptr
                                          __nv_bfloat16* __restrict__ out)          // [1, 2048]
{
    const int slot = threadIdx.x >> 5; // 0..7 -> 1 warp per routed expert!
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int r0   = blockIdx.x * 16 + gid;
    const int r1   = r0 + 8;

    constexpr int kKB = kMoeFF / 16; // 32
    constexpr size_t kExpCode  = (size_t)kHidden * (kMoeFF / 2);
    constexpr size_t kExpScale = (size_t)kHidden * kKB;

    const int e = topk_ids[slot];
    const uint8_t* ec = down_codes  + (size_t)e * kExpCode;
    const uint8_t* es = down_scales + (size_t)e * kExpScale;
    const uint8_t* dc0 = ec + (size_t)r0 * (kMoeFF / 2);
    const uint8_t* dc1 = ec + (size_t)r1 * (kMoeFF / 2);
    const uint4* xm = (gid == 0) ? reinterpret_cast<const uint4*>(inter_f16 + (size_t)slot * kMoeFF) : nullptr;
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);

    float e_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int k_it = 0; k_it < 2; ++k_it) {
        const int kv = k_it * 4 + tid; // 32 bytes/lane x 4 lanes = 128B x 2 = 256B = 512 NVFP4!
        uint32_t w0[8], w1[8];
        ld_v8_u32(dc0 + (size_t)kv * 32, w0);
        ld_v8_u32(dc1 + (size_t)kv * 32, w1);
        const int kb = kv * 4;
        const uint32_t s0 = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r0, kb, kKB)));
        const uint32_t s1 = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r1, kb, kKB)));
        const int xo = kv * 8;
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = ue4m3_to_f16x2_u32((s0 >> (sb * 8)) & 0xFFu);
            const uint32_t sc1 = ue4m3_to_f16x2_u32((s1 >> (sb * 8)) & 0xFFu);
            const uint4 xa = xm ? __ldg(xm + xo + sb * 2 + 0) : z4;
            e2m1x8_scaled_to_f16x2(w0[sb * 2 + 0], sc0, b0);
            e2m1x8_scaled_to_f16x2(w1[sb * 2 + 0], sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
            mma_f16_m16n8k16(e_acc, a, xa.x, xa.y);
            mma_f16_m16n8k16(e_acc, a2, xa.z, xa.w);

            const uint4 xb = xm ? __ldg(xm + xo + sb * 2 + 1) : z4;
            e2m1x8_scaled_to_f16x2(w0[sb * 2 + 1], sc0, b0);
            e2m1x8_scaled_to_f16x2(w1[sb * 2 + 1], sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
            mma_f16_m16n8k16(e_acc, a, xb.x, xb.y);
            mma_f16_m16n8k16(e_acc, a2, xb.z, xb.w);
        }
    }

    const float w_e = __ldg(down_s2 + e) * __ldg(topk_w + slot);
    __shared__ float sm[8][8][2]; // 512 bytes
    if (tid == 0) {
        sm[slot][gid][0] = e_acc[0] * w_e;
        sm[slot][gid][1] = e_acc[2] * w_e;
    }
    __syncthreads();

    if (slot == 0 && tid == 0) {
        float s0 = (sm[0][gid][0] + sm[1][gid][0] + sm[2][gid][0] + sm[3][gid][0])
                 + (sm[4][gid][0] + sm[5][gid][0] + sm[6][gid][0] + sm[7][gid][0]);
        float s1 = (sm[0][gid][1] + sm[1][gid][1] + sm[2][gid][1] + sm[3][gid][1])
                 + (sm[4][gid][1] + sm[5][gid][1] + sm[6][gid][1] + sm[7][gid][1]);
        if (sh_out && sh_gate_raw) {
            const float sg = sigmoid_f32(__ldg(sh_gate_raw));
            s0 = fmaf(sg, bf16_to_f32(__ldg(sh_out + r0)), s0);
            s1 = fmaf(sg, bf16_to_f32(__ldg(sh_out + r1)), s1);
        }
        out[r0] = f32_to_bf16(s0);
        out[r1] = f32_to_bf16(s1);
    }
}

// T = 2..32 GateUp ZERO-SMEM + uint4 + Single-Pass Weight Reuse across M_TILES = 1, 2, 4!
// Hot experts with cnt = 9..32 read their 1.77 MB NVFP4 weights ONCE instead of 2-4x,
// while cold experts skip unused tiles via `if (mt < n_mt)`!
template <int WARPS, int M_TILES = 1>
__global__ void k_moe_nvfp4_gate_up_nosmem_u4(const uint8_t* __restrict__ gate_up_codes,  // [256, 1024, 1024]
                                              const uint8_t* __restrict__ gate_up_scales, // [256, 1024, 128] swizzled
                                              const float* __restrict__ gate_s2,
                                              const float* __restrict__ up_s2,
                                              const __half* __restrict__ x_f16,           // [T, 2048]
                                              const int32_t* __restrict__ active_exp,
                                              const int32_t* __restrict__ num_active,
                                              const int32_t* __restrict__ exp_cnt,
                                              const int32_t* __restrict__ exp_off,
                                              const int32_t* __restrict__ sorted_tok,
                                              __half* __restrict__ inter_f16)             // [T*8, 512]
{
    if (blockIdx.y >= *num_active) return;
    const int e   = active_exp[blockIdx.y];
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wr   = (blockIdx.x * WARPS + wid) * 16;
    const int r0   = wr + gid;
    const int r1   = r0 + 8;
    const int ur0  = kMoeFF + r0;
    const int ur1  = kMoeFF + r1;

    constexpr int kKB = kHidden / 16; // 128
    constexpr size_t kExpCode  = (size_t)(2 * kMoeFF) * (kHidden / 2);
    constexpr size_t kExpScale = (size_t)(2 * kMoeFF) * kKB;
    const uint8_t* ec = gate_up_codes  + (size_t)e * kExpCode;
    const uint8_t* es = gate_up_scales + (size_t)e * kExpScale;

    const uint4* gc0 = reinterpret_cast<const uint4*>(ec + (size_t)r0  * (kHidden / 2));
    const uint4* gc1 = reinterpret_cast<const uint4*>(ec + (size_t)r1  * (kHidden / 2));
    const uint4* uc0 = reinterpret_cast<const uint4*>(ec + (size_t)ur0 * (kHidden / 2));
    const uint4* uc1 = reinterpret_cast<const uint4*>(ec + (size_t)ur1 * (kHidden / 2));

    const float gs2 = __ldg(gate_s2 + e);
    const float us2 = __ldg(up_s2 + e);
    const int base  = exp_off[e];
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);
    constexpr int kMT = M_TILES * 8;

    for (int t0 = 0; t0 < cnt; t0 += kMT) {
        const int m_cur = min(kMT, cnt - t0);
        const int n_mt  = (m_cur + 7) >> 3;
        const uint4* xm[M_TILES];
        float g_acc[M_TILES][4];
        float u_acc[M_TILES][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr = mt * 8 + gid;
            xm[mt] = (mr < m_cur)
                ? reinterpret_cast<const uint4*>(x_f16 + (size_t)__ldg(sorted_tok + base + t0 + mr) * kHidden)
                : nullptr;
            g_acc[mt][0]=0.0f; g_acc[mt][1]=0.0f; g_acc[mt][2]=0.0f; g_acc[mt][3]=0.0f;
            u_acc[mt][0]=0.0f; u_acc[mt][1]=0.0f; u_acc[mt][2]=0.0f; u_acc[mt][3]=0.0f;
        }

        for (int k4 = 0; k4 < 64; k4 += 4) {
            const int ku = k4 + tid;
            const int kb = ku * 2;
            const int xo = ku * 4;

            if constexpr (M_TILES == 1) {
                uint4 x0 = xm[0] ? __ldg(xm[0] + xo + 0) : z4;
                uint4 x1 = xm[0] ? __ldg(xm[0] + xo + 1) : z4;
                uint4 x2 = xm[0] ? __ldg(xm[0] + xo + 2) : z4;
                uint4 x3 = xm[0] ? __ldg(xm[0] + xo + 3) : z4;

                uint32_t b0[4], b1[4], a[4], a2[4];
                {
                    uint4 w0 = __ldg(gc0 + ku), w1 = __ldg(gc1 + ku);
                    uint16_t s0p = __ldg(reinterpret_cast<const uint16_t*>(es + nvfp4_sf_idx(r0, kb, kKB)));
                    uint16_t s1p = __ldg(reinterpret_cast<const uint16_t*>(es + nvfp4_sf_idx(r1, kb, kKB)));
                    uint32_t sc0a = ue4m3_to_f16x2_u32(s0p & 0xFFu), sc1a = ue4m3_to_f16x2_u32(s1p & 0xFFu);
                    uint32_t sc0b = ue4m3_to_f16x2_u32(s0p >> 8),    sc1b = ue4m3_to_f16x2_u32(s1p >> 8);
                    e2m1x8_scaled_to_f16x2(w0.x, sc0a, b0); e2m1x8_scaled_to_f16x2(w1.x, sc1a, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                    mma_f16_m16n8k16(g_acc[0], a, x0.x, x0.y); mma_f16_m16n8k16(g_acc[0], a2, x0.z, x0.w);
                    e2m1x8_scaled_to_f16x2(w0.y, sc0a, b0); e2m1x8_scaled_to_f16x2(w1.y, sc1a, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                    mma_f16_m16n8k16(g_acc[0], a, x1.x, x1.y); mma_f16_m16n8k16(g_acc[0], a2, x1.z, x1.w);
                    e2m1x8_scaled_to_f16x2(w0.z, sc0b, b0); e2m1x8_scaled_to_f16x2(w1.z, sc1b, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                    mma_f16_m16n8k16(g_acc[0], a, x2.x, x2.y); mma_f16_m16n8k16(g_acc[0], a2, x2.z, x2.w);
                    e2m1x8_scaled_to_f16x2(w0.w, sc0b, b0); e2m1x8_scaled_to_f16x2(w1.w, sc1b, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                    mma_f16_m16n8k16(g_acc[0], a, x3.x, x3.y); mma_f16_m16n8k16(g_acc[0], a2, x3.z, x3.w);
                }
                {
                    uint4 w0 = __ldg(uc0 + ku), w1 = __ldg(uc1 + ku);
                    uint16_t s0p = __ldg(reinterpret_cast<const uint16_t*>(es + nvfp4_sf_idx(ur0, kb, kKB)));
                    uint16_t s1p = __ldg(reinterpret_cast<const uint16_t*>(es + nvfp4_sf_idx(ur1, kb, kKB)));
                    uint32_t sc0a = ue4m3_to_f16x2_u32(s0p & 0xFFu), sc1a = ue4m3_to_f16x2_u32(s1p & 0xFFu);
                    uint32_t sc0b = ue4m3_to_f16x2_u32(s0p >> 8),    sc1b = ue4m3_to_f16x2_u32(s1p >> 8);
                    e2m1x8_scaled_to_f16x2(w0.x, sc0a, b0); e2m1x8_scaled_to_f16x2(w1.x, sc1a, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                    mma_f16_m16n8k16(u_acc[0], a, x0.x, x0.y); mma_f16_m16n8k16(u_acc[0], a2, x0.z, x0.w);
                    e2m1x8_scaled_to_f16x2(w0.y, sc0a, b0); e2m1x8_scaled_to_f16x2(w1.y, sc1a, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                    mma_f16_m16n8k16(u_acc[0], a, x1.x, x1.y); mma_f16_m16n8k16(u_acc[0], a2, x1.z, x1.w);
                    e2m1x8_scaled_to_f16x2(w0.z, sc0b, b0); e2m1x8_scaled_to_f16x2(w1.z, sc1b, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                    mma_f16_m16n8k16(u_acc[0], a, x2.x, x2.y); mma_f16_m16n8k16(u_acc[0], a2, x2.z, x2.w);
                    e2m1x8_scaled_to_f16x2(w0.w, sc0b, b0); e2m1x8_scaled_to_f16x2(w1.w, sc1b, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                    mma_f16_m16n8k16(u_acc[0], a, x3.x, x3.y); mma_f16_m16n8k16(u_acc[0], a2, x3.z, x3.w);
                }
            } else {
                auto run_half = [&](const uint4* c0, const uint4* c1, int sr0, int sr1, float (&acc)[M_TILES][4]) {
                    uint4 w0 = __ldg(c0 + ku), w1 = __ldg(c1 + ku);
                    uint16_t s0p = __ldg(reinterpret_cast<const uint16_t*>(es + nvfp4_sf_idx(sr0, kb, kKB)));
                    uint16_t s1p = __ldg(reinterpret_cast<const uint16_t*>(es + nvfp4_sf_idx(sr1, kb, kKB)));
                    uint32_t sc0a = ue4m3_to_f16x2_u32(s0p & 0xFFu), sc1a = ue4m3_to_f16x2_u32(s1p & 0xFFu);
                    uint32_t sc0b = ue4m3_to_f16x2_u32(s0p >> 8),    sc1b = ue4m3_to_f16x2_u32(s1p >> 8);
                    const uint32_t ww0[4] = {w0.x, w0.y, w0.z, w0.w};
                    const uint32_t ww1[4] = {w1.x, w1.y, w1.z, w1.w};
                    uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const uint32_t sc0 = (sub < 2) ? sc0a : sc0b;
                        const uint32_t sc1 = (sub < 2) ? sc1a : sc1b;
                        e2m1x8_scaled_to_f16x2(ww0[sub], sc0, b0);
                        e2m1x8_scaled_to_f16x2(ww1[sub], sc1, b1);
                        a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                        a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
#pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            if (mt < n_mt) {
                                uint4 xv = xm[mt] ? __ldg(xm[mt] + xo + sub) : z4;
                                mma_f16_m16n8k16(acc[mt], a,  xv.x, xv.y);
                                mma_f16_m16n8k16(acc[mt], a2, xv.z, xv.w);
                            }
                        }
                    }
                };
                run_half(gc0, gc1, r0,  r1,  g_acc);
                run_half(uc0, uc1, ur0, ur1, u_acc);
            }
        }

        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt < n_mt) {
                const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
                if (gm0 < m_cur) {
                    const size_t row_off = (size_t)(base + t0 + gm0) * kMoeFF;
                    inter_f16[row_off + r0] = f32_to_f16_clamped(silu_f32(g_acc[mt][0] * gs2) * (u_acc[mt][0] * us2));
                    inter_f16[row_off + r1] = f32_to_f16_clamped(silu_f32(g_acc[mt][2] * gs2) * (u_acc[mt][2] * us2));
                }
                if (gm1 < m_cur) {
                    const size_t row_off = (size_t)(base + t0 + gm1) * kMoeFF;
                    inter_f16[row_off + r0] = f32_to_f16_clamped(silu_f32(g_acc[mt][1] * gs2) * (u_acc[mt][1] * us2));
                    inter_f16[row_off + r1] = f32_to_f16_clamped(silu_f32(g_acc[mt][3] * gs2) * (u_acc[mt][3] * us2));
                }
            }
        }
    }
}

// T = 2..32 Down ZERO-SMEM + ZERO-ATOMIC + uint4 + Single-Pass Weight Reuse across M_TILES = 1, 2, 4!
template <int WARPS, int M_TILES = 1>
__global__ void k_moe_nvfp4_down_nosmem_u4(const uint8_t* __restrict__ down_codes,  // [256, 2048, 256]
                                           const uint8_t* __restrict__ down_scales, // [256, 2048, 32] swizzled
                                           const float* __restrict__ down_s2,
                                           const __half* __restrict__ inter_f16,    // [T*8, 512]
                                           const int32_t* __restrict__ active_exp,
                                           const int32_t* __restrict__ num_active,
                                           const int32_t* __restrict__ exp_cnt,
                                           const int32_t* __restrict__ exp_off,
                                           const float* __restrict__ sorted_w,
                                           float* __restrict__ out_sorted_f32)      // [T*8, 2048]
{
    if (blockIdx.y >= *num_active) return;
    const int e   = active_exp[blockIdx.y];
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wr   = (blockIdx.x * WARPS + wid) * 16;
    const int r0   = wr + gid;
    const int r1   = r0 + 8;

    constexpr int kKB = kMoeFF / 16; // 32
    constexpr size_t kExpCode  = (size_t)kHidden * (kMoeFF / 2);
    constexpr size_t kExpScale = (size_t)kHidden * kKB;
    const uint8_t* ec = down_codes  + (size_t)e * kExpCode;
    const uint8_t* es = down_scales + (size_t)e * kExpScale;

    const uint4* dc0 = reinterpret_cast<const uint4*>(ec + (size_t)r0 * (kMoeFF / 2));
    const uint4* dc1 = reinterpret_cast<const uint4*>(ec + (size_t)r1 * (kMoeFF / 2));

    const float ds2 = __ldg(down_s2 + e);
    const int base  = exp_off[e];
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);
    constexpr int kMT = M_TILES * 8;

    for (int t0 = 0; t0 < cnt; t0 += kMT) {
        const int m_cur = min(kMT, cnt - t0);
        const int n_mt  = (m_cur + 7) >> 3;
        const uint4* xm[M_TILES];
        float d_acc[M_TILES][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr = mt * 8 + gid;
            xm[mt] = (mr < m_cur)
                ? reinterpret_cast<const uint4*>(inter_f16 + (size_t)(base + t0 + mr) * kMoeFF)
                : nullptr;
            d_acc[mt][0]=0.0f; d_acc[mt][1]=0.0f; d_acc[mt][2]=0.0f; d_acc[mt][3]=0.0f;
        }

        for (int k4 = 0; k4 < 16; k4 += 4) {
            const int ku = k4 + tid;
            const int kb = ku * 2;
            const int xo = ku * 4;
            uint4 w0 = __ldg(dc0 + ku), w1 = __ldg(dc1 + ku);
            uint16_t s0p = __ldg(reinterpret_cast<const uint16_t*>(es + nvfp4_sf_idx(r0, kb, kKB)));
            uint16_t s1p = __ldg(reinterpret_cast<const uint16_t*>(es + nvfp4_sf_idx(r1, kb, kKB)));
            uint32_t sc0a = ue4m3_to_f16x2_u32(s0p & 0xFFu), sc1a = ue4m3_to_f16x2_u32(s1p & 0xFFu);
            uint32_t sc0b = ue4m3_to_f16x2_u32(s0p >> 8),    sc1b = ue4m3_to_f16x2_u32(s1p >> 8);
            uint32_t b0[4], b1[4], a[4], a2[4];
            if constexpr (M_TILES == 1) {
                uint4 x0 = xm[0] ? __ldg(xm[0] + xo + 0) : z4;
                uint4 x1 = xm[0] ? __ldg(xm[0] + xo + 1) : z4;
                uint4 x2 = xm[0] ? __ldg(xm[0] + xo + 2) : z4;
                uint4 x3 = xm[0] ? __ldg(xm[0] + xo + 3) : z4;
                e2m1x8_scaled_to_f16x2(w0.x, sc0a, b0); e2m1x8_scaled_to_f16x2(w1.x, sc1a, b1);
                a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                mma_f16_m16n8k16(d_acc[0], a, x0.x, x0.y); mma_f16_m16n8k16(d_acc[0], a2, x0.z, x0.w);
                e2m1x8_scaled_to_f16x2(w0.y, sc0a, b0); e2m1x8_scaled_to_f16x2(w1.y, sc1a, b1);
                a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                mma_f16_m16n8k16(d_acc[0], a, x1.x, x1.y); mma_f16_m16n8k16(d_acc[0], a2, x1.z, x1.w);
                e2m1x8_scaled_to_f16x2(w0.z, sc0b, b0); e2m1x8_scaled_to_f16x2(w1.z, sc1b, b1);
                a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                mma_f16_m16n8k16(d_acc[0], a, x2.x, x2.y); mma_f16_m16n8k16(d_acc[0], a2, x2.z, x2.w);
                e2m1x8_scaled_to_f16x2(w0.w, sc0b, b0); e2m1x8_scaled_to_f16x2(w1.w, sc1b, b1);
                a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1]; a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                mma_f16_m16n8k16(d_acc[0], a, x3.x, x3.y); mma_f16_m16n8k16(d_acc[0], a2, x3.z, x3.w);
            } else {
                const uint32_t ww0[4] = {w0.x, w0.y, w0.z, w0.w};
                const uint32_t ww1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint32_t sc0 = (sub < 2) ? sc0a : sc0b;
                    const uint32_t sc1 = (sub < 2) ? sc1a : sc1b;
                    e2m1x8_scaled_to_f16x2(ww0[sub], sc0, b0);
                    e2m1x8_scaled_to_f16x2(ww1[sub], sc1, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                    a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        if (mt < n_mt) {
                            uint4 xv = xm[mt] ? __ldg(xm[mt] + xo + sub) : z4;
                            mma_f16_m16n8k16(d_acc[mt], a,  xv.x, xv.y);
                            mma_f16_m16n8k16(d_acc[mt], a2, xv.z, xv.w);
                        }
                    }
                }
            }
        }

        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt < n_mt) {
                const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
                if (gm0 < m_cur) {
                    const int sp = base + t0 + gm0;
                    const float w = ds2 * __ldg(sorted_w + sp);
                    float* dst = out_sorted_f32 + (size_t)sp * kHidden;
                    dst[r0] = d_acc[mt][0] * w;
                    dst[r1] = d_acc[mt][2] * w;
                }
                if (gm1 < m_cur) {
                    const int sp = base + t0 + gm1;
                    const float w = ds2 * __ldg(sorted_w + sp);
                    float* dst = out_sorted_f32 + (size_t)sp * kHidden;
                    dst[r0] = d_acc[mt][1] * w;
                    dst[r1] = d_acc[mt][3] * w;
                }
            }
        }
    }
}

// ============================================================================
// 3A-V8. Native 256-bit ld_v8_u32 + 4-Byte Contiguous Scale Tensor Core NVFP4 MoE (T = 2..64)!
//        Halves K-loop iterations (GateUp: 16->8, Down: 4->2), hits Thor's 263.2 GB/s LPDDR5X peak,
//        and loads all 4 UE4M3 scale blocks per 32B weight chunk in ONE uint32_t load!
// ============================================================================
template <int WARPS, int M_TILES = 1>
__global__ void k_moe_nvfp4_gate_up_nosmem_v8(const uint8_t* __restrict__ gate_up_codes,  // [256, 1024, 1024]
                                              const uint8_t* __restrict__ gate_up_scales, // [256, 1024, 128] swizzled
                                              const float* __restrict__ gate_s2,
                                              const float* __restrict__ up_s2,
                                              const __half* __restrict__ x_f16,           // [T, 2048]
                                              const int32_t* __restrict__ active_exp,
                                              const int32_t* __restrict__ num_active,
                                              const int32_t* __restrict__ exp_cnt,
                                              const int32_t* __restrict__ exp_off,
                                              const int32_t* __restrict__ sorted_tok,
                                              __half* __restrict__ inter_f16)             // [T*8, 512]
{
    if (blockIdx.y >= *num_active) return;
    const int e   = active_exp[blockIdx.y];
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wr   = (blockIdx.x * WARPS + wid) * 16;
    const int r0   = wr + gid;
    const int r1   = r0 + 8;
    const int ur0  = kMoeFF + r0;
    const int ur1  = kMoeFF + r1;

    constexpr int kKB = kHidden / 16; // 128
    constexpr size_t kExpCode  = (size_t)(2 * kMoeFF) * (kHidden / 2);
    constexpr size_t kExpScale = (size_t)(2 * kMoeFF) * kKB;
    const uint8_t* ec = gate_up_codes  + (size_t)e * kExpCode;
    const uint8_t* es = gate_up_scales + (size_t)e * kExpScale;

    const uint8_t* gc0 = ec + (size_t)r0  * (kHidden / 2);
    const uint8_t* gc1 = ec + (size_t)r1  * (kHidden / 2);
    const uint8_t* uc0 = ec + (size_t)ur0 * (kHidden / 2);
    const uint8_t* uc1 = ec + (size_t)ur1 * (kHidden / 2);

    const float gs2 = __ldg(gate_s2 + e);
    const float us2 = __ldg(up_s2 + e);
    const int base  = exp_off[e];
    constexpr int kMT = M_TILES * 8;

    for (int t0 = 0; t0 < cnt; t0 += kMT) {
        const int m_cur = min(kMT, cnt - t0);
        const int n_mt  = (m_cur + 7) >> 3;
        const __half* xm[M_TILES];
        float g_acc[M_TILES][4];
        float u_acc[M_TILES][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr = mt * 8 + gid;
            xm[mt] = (mr < m_cur)
                ? (x_f16 + (size_t)__ldg(sorted_tok + base + t0 + mr) * kHidden)
                : nullptr;
            g_acc[mt][0]=0.0f; g_acc[mt][1]=0.0f; g_acc[mt][2]=0.0f; g_acc[mt][3]=0.0f;
            u_acc[mt][0]=0.0f; u_acc[mt][1]=0.0f; u_acc[mt][2]=0.0f; u_acc[mt][3]=0.0f;
        }

        // 8 iterations of 64-elem (32B v8) steps across K=2048 (4 lanes * 64 = 256 elems/iter!)
        for (int k4 = 0; k4 < 32; k4 += 4) {
            const int kv   = k4 + tid;   // 0..31
            const int kb   = kv << 2;    // 0..124 (multiple of 4 -> 4B contiguous scales!)
            const int xo_h = kv << 6;    // 0..1984 halfs (128B = 4 x 32B v8!)

            if constexpr (M_TILES == 1) {
                uint32_t xv[4][8];
                if (xm[0]) {
                    ld_v8_u32(xm[0] + xo_h +  0, xv[0]);
                    ld_v8_u32(xm[0] + xo_h + 16, xv[1]);
                    ld_v8_u32(xm[0] + xo_h + 32, xv[2]);
                    ld_v8_u32(xm[0] + xo_h + 48, xv[3]);
                } else {
#pragma unroll
                    for (int p = 0; p < 4; ++p)
#pragma unroll
                        for (int j = 0; j < 8; ++j) xv[p][j] = 0u;
                }
                auto run_half_m1 = [&](const uint8_t* c0, const uint8_t* c1, int sr0, int sr1, float (&acc)[4]) {
                    uint32_t w0[8], w1[8];
                    ld_v8_u32(c0 + (size_t)kv * 32, w0);
                    ld_v8_u32(c1 + (size_t)kv * 32, w1);
                    uint32_t s0p = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(sr0, kb, kKB)));
                    uint32_t s1p = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(sr1, kb, kKB)));
                    uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t sc0 = ue4m3_to_f16x2_u32((s0p >> (p * 8)) & 0xFFu);
                        const uint32_t sc1 = ue4m3_to_f16x2_u32((s1p >> (p * 8)) & 0xFFu);
                        e2m1x8_scaled_to_f16x2(w0[p * 2 + 0], sc0, b0);
                        e2m1x8_scaled_to_f16x2(w1[p * 2 + 0], sc1, b1);
                        a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                        a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                        mma_f16_m16n8k16(acc, a,  xv[p][0], xv[p][1]);
                        mma_f16_m16n8k16(acc, a2, xv[p][2], xv[p][3]);

                        e2m1x8_scaled_to_f16x2(w0[p * 2 + 1], sc0, b0);
                        e2m1x8_scaled_to_f16x2(w1[p * 2 + 1], sc1, b1);
                        a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                        a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                        mma_f16_m16n8k16(acc, a,  xv[p][4], xv[p][5]);
                        mma_f16_m16n8k16(acc, a2, xv[p][6], xv[p][7]);
                    }
                };
                run_half_m1(gc0, gc1, r0,  r1,  g_acc[0]);
                run_half_m1(uc0, uc1, ur0, ur1, u_acc[0]);
            } else {
                auto run_half_mt = [&](const uint8_t* c0, const uint8_t* c1, int sr0, int sr1, float (&acc)[M_TILES][4]) {
                    uint32_t w0[8], w1[8];
                    ld_v8_u32(c0 + (size_t)kv * 32, w0);
                    ld_v8_u32(c1 + (size_t)kv * 32, w1);
                    uint32_t s0p = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(sr0, kb, kKB)));
                    uint32_t s1p = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(sr1, kb, kKB)));
                    uint32_t b0[4], b1[4], a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t sc0 = ue4m3_to_f16x2_u32((s0p >> (p * 8)) & 0xFFu);
                        const uint32_t sc1 = ue4m3_to_f16x2_u32((s1p >> (p * 8)) & 0xFFu);
                        e2m1x8_scaled_to_f16x2(w0[p * 2 + 0], sc0, b0);
                        e2m1x8_scaled_to_f16x2(w1[p * 2 + 0], sc1, b1);
                        a0[0]=b0[0]; a0[1]=b1[0]; a0[2]=b0[1]; a0[3]=b1[1];
                        a1[0]=b0[2]; a1[1]=b1[2]; a1[2]=b0[3]; a1[3]=b1[3];
                        e2m1x8_scaled_to_f16x2(w0[p * 2 + 1], sc0, b0);
                        e2m1x8_scaled_to_f16x2(w1[p * 2 + 1], sc1, b1);
                        a2[0]=b0[0]; a2[1]=b1[0]; a2[2]=b0[1]; a2[3]=b1[1];
                        a3[0]=b0[2]; a3[1]=b1[2]; a3[2]=b0[3]; a3[3]=b1[3];
#pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            if (mt < n_mt) {
                                uint32_t xv[8];
                                if (xm[mt]) {
                                    ld_v8_u32(xm[mt] + xo_h + p * 16, xv);
                                } else {
#pragma unroll
                                    for (int j = 0; j < 8; ++j) xv[j] = 0u;
                                }
                                mma_f16_m16n8k16(acc[mt], a0, xv[0], xv[1]);
                                mma_f16_m16n8k16(acc[mt], a1, xv[2], xv[3]);
                                mma_f16_m16n8k16(acc[mt], a2, xv[4], xv[5]);
                                mma_f16_m16n8k16(acc[mt], a3, xv[6], xv[7]);
                            }
                        }
                    }
                };
                run_half_mt(gc0, gc1, r0,  r1,  g_acc);
                run_half_mt(uc0, uc1, ur0, ur1, u_acc);
            }
        }

        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt < n_mt) {
                const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
                if (gm0 < m_cur) {
                    const size_t row_off = (size_t)(base + t0 + gm0) * kMoeFF;
                    inter_f16[row_off + r0] = f32_to_f16_clamped(silu_f32(g_acc[mt][0] * gs2) * (u_acc[mt][0] * us2));
                    inter_f16[row_off + r1] = f32_to_f16_clamped(silu_f32(g_acc[mt][2] * gs2) * (u_acc[mt][2] * us2));
                }
                if (gm1 < m_cur) {
                    const size_t row_off = (size_t)(base + t0 + gm1) * kMoeFF;
                    inter_f16[row_off + r0] = f32_to_f16_clamped(silu_f32(g_acc[mt][1] * gs2) * (u_acc[mt][1] * us2));
                    inter_f16[row_off + r1] = f32_to_f16_clamped(silu_f32(g_acc[mt][3] * gs2) * (u_acc[mt][3] * us2));
                }
            }
        }
    }
}

// Helper to dispatch either v8 (default) or legacy u4 for controlled-variable A/B (PICO_MOE_DECODE_V8=0/1)
static inline bool moe_decode_use_v8() {
    static const int v = []() {
        const char* e = std::getenv("PICO_MOE_DECODE_V8");
        return e ? std::atoi(e) : 1;
    }();
    return v != 0;
}

static inline void launch_moe_nosmem_gu_dn(const MoeWeights& w, MoeWorkspace& ws,
                                           __half* inter_f16, int T, int max_act,
                                           cudaStream_t stream,
                                           bool do_sp, cudaEvent_t e0, cudaEvent_t e1,
                                           double& t_gu, double& t_dn) {
    float dt = 0;
    auto m0 = [&]() { if (do_sp) cudaEventRecord(e0, stream); };
    auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1); a += dt; } };
    const bool use_v8 = moe_decode_use_v8();
    if (T <= 8) {
        m0();
        if (use_v8) {
            k_moe_nvfp4_gate_up_nosmem_v8<2, 1><<<dim3(kMoeFF / 32, max_act), 64, 0, stream>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16);
        } else {
            k_moe_nvfp4_gate_up_nosmem_u4<2, 1><<<dim3(kMoeFF / 32, max_act), 64, 0, stream>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16);
        }
        m1(t_gu);
        m0();
        k_moe_nvfp4_down_nosmem_u4<2, 1><<<dim3(kHidden / 32, max_act), 64, 0, stream>>>(
            w.down_codes, w.down_scales, w.down_s2, inter_f16,
            ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_w, ws.out_f32);
        m1(t_dn);
    } else if (T <= 16) {
        m0();
        if (use_v8) {
            k_moe_nvfp4_gate_up_nosmem_v8<2, 2><<<dim3(kMoeFF / 32, max_act), 64, 0, stream>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16);
        } else {
            k_moe_nvfp4_gate_up_nosmem_u4<2, 2><<<dim3(kMoeFF / 32, max_act), 64, 0, stream>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16);
        }
        m1(t_gu);
        m0();
        k_moe_nvfp4_down_nosmem_u4<2, 2><<<dim3(kHidden / 32, max_act), 64, 0, stream>>>(
            w.down_codes, w.down_scales, w.down_s2, inter_f16,
            ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_w, ws.out_f32);
        m1(t_dn);
    } else {
        m0();
        if (use_v8) {
            k_moe_nvfp4_gate_up_nosmem_v8<2, 4><<<dim3(kMoeFF / 32, max_act), 64, 0, stream>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16);
        } else {
            k_moe_nvfp4_gate_up_nosmem_u4<2, 4><<<dim3(kMoeFF / 32, max_act), 64, 0, stream>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16);
        }
        m1(t_gu);
        m0();
        k_moe_nvfp4_down_nosmem_u4<2, 4><<<dim3(kHidden / 32, max_act), 64, 0, stream>>>(
            w.down_codes, w.down_scales, w.down_s2, inter_f16,
            ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_w, ws.out_f32);
        m1(t_dn);
    }
}

// ============================================================================
// 3B. Native sm_110a Tensor Core (mma.sync.aligned.m16n8k16.f32.f16.f16.f32)
//     NVFP4 MoE Kernels (Verify T = 2..8 & short Prefill T = 9..63)
// ============================================================================
template <int M_TILES>
__global__ void k_moe_nvfp4_gate_up_mma(const uint8_t* __restrict__ gate_up_codes,  // [256, 1024, 1024]
                                        const uint8_t* __restrict__ gate_up_scales, // [256, 1024, 128] swizzled
                                        const float* __restrict__ gate_s2,
                                        const float* __restrict__ up_s2,
                                        const __nv_bfloat16* __restrict__ x_in,     // [T, 2048]
                                        const int32_t* __restrict__ active_exp,
                                        const int32_t* __restrict__ num_active,
                                        const int32_t* __restrict__ exp_cnt,
                                        const int32_t* __restrict__ exp_off,
                                        const int32_t* __restrict__ sorted_tok,
                                        __nv_bfloat16* __restrict__ inter)          // [T*8, 512]
{
    if (blockIdx.y >= *num_active) return;
    const int e = active_exp[blockIdx.y];
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int warp_row = blockIdx.x * 64 + wid * 16;
    const int row0 = warp_row + gid;
    const int row1 = warp_row + 8 + gid;
    const int urow0 = kMoeFF + row0;
    const int urow1 = kMoeFF + row1;

    constexpr int kKB = kHidden / 16; // 128
    constexpr size_t kExpCode  = (size_t)(2 * kMoeFF) * (kHidden / 2);
    constexpr size_t kExpScale = (size_t)(2 * kMoeFF) * kKB;
    const uint8_t* ec = gate_up_codes  + (size_t)e * kExpCode;
    const uint8_t* es = gate_up_scales + (size_t)e * kExpScale;

    const uint2* gc0 = reinterpret_cast<const uint2*>(ec + (size_t)row0  * (kHidden / 2));
    const uint2* gc1 = reinterpret_cast<const uint2*>(ec + (size_t)row1  * (kHidden / 2));
    const uint2* uc0 = reinterpret_cast<const uint2*>(ec + (size_t)urow0 * (kHidden / 2));
    const uint2* uc1 = reinterpret_cast<const uint2*>(ec + (size_t)urow1 * (kHidden / 2));

    const float gs2 = __ldg(gate_s2 + e);
    const float us2 = __ldg(up_s2 + e);
    const int base_off = exp_off[e];

    constexpr int kMTile = M_TILES * 8;
    __shared__ uint4 sm_x[kMTile][8];
    __shared__ int32_t sm_tok[kMTile];
    const uint4 z4 = make_uint4(0, 0, 0, 0);

    for (int t0 = 0; t0 < cnt; t0 += kMTile) {
        const int m_cur = min(kMTile, cnt - t0);
        const int n_mt  = (m_cur + 7) >> 3;
        if (threadIdx.x < m_cur) {
            sm_tok[threadIdx.x] = sorted_tok[base_off + t0 + threadIdx.x];
        }
        __syncthreads();

        float g_acc[M_TILES][4];
        float u_acc[M_TILES][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int r = 0; r < 4; ++r) { g_acc[mt][r] = 0.0f; u_acc[mt][r] = 0.0f; }
        }

        const int total_u4 = n_mt * 64;
        for (int k0 = 0; k0 < kHidden; k0 += 64) {
            for (int idx = threadIdx.x; idx < total_u4; idx += 128) {
                int m = idx >> 3;
                int v = idx & 7;
                sm_x[m][v] = (m < m_cur)
                    ? bf16x8_to_f16x8_clamped(__ldg(reinterpret_cast<const uint4*>(x_in + (size_t)sm_tok[m] * kHidden) + (k0 >> 3) + v))
                    : z4;
            }
            __syncthreads();

            const int kg = (k0 >> 4) + tid;
            uint32_t b0[4], b1[4], a[4];

            // --- Gate projection ---
            {
                uint2 w0 = __ldg(gc0 + kg);
                uint2 w1 = __ldg(gc1 + kg);
                uint32_t sc0 = ue4m3_to_f16x2_u32(__ldg(es + nvfp4_sf_idx(row0, kg, kKB)));
                uint32_t sc1 = ue4m3_to_f16x2_u32(__ldg(es + nvfp4_sf_idx(row1, kg, kKB)));

                e2m1x8_scaled_to_f16x2(w0.x, sc0, b0);
                e2m1x8_scaled_to_f16x2(w1.x, sc1, b1);
                a[0] = b0[0]; a[1] = b1[0]; a[2] = b0[1]; a[3] = b1[1];
                uint32_t a2[4] = {b0[2], b1[2], b0[3], b1[3]};
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt < n_mt) {
                        uint4 xa = sm_x[mt * 8 + gid][tid * 2 + 0];
                        mma_f16_m16n8k16(g_acc[mt], a,  xa.x, xa.y);
                        mma_f16_m16n8k16(g_acc[mt], a2, xa.z, xa.w);
                    }
                }

                e2m1x8_scaled_to_f16x2(w0.y, sc0, b0);
                e2m1x8_scaled_to_f16x2(w1.y, sc1, b1);
                a[0] = b0[0]; a[1] = b1[0]; a[2] = b0[1]; a[3] = b1[1];
                a2[0] = b0[2]; a2[1] = b1[2]; a2[2] = b0[3]; a2[3] = b1[3];
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt < n_mt) {
                        uint4 xb = sm_x[mt * 8 + gid][tid * 2 + 1];
                        mma_f16_m16n8k16(g_acc[mt], a,  xb.x, xb.y);
                        mma_f16_m16n8k16(g_acc[mt], a2, xb.z, xb.w);
                    }
                }
            }

            // --- Up projection ---
            {
                uint2 w0 = __ldg(uc0 + kg);
                uint2 w1 = __ldg(uc1 + kg);
                uint32_t sc0 = ue4m3_to_f16x2_u32(__ldg(es + nvfp4_sf_idx(urow0, kg, kKB)));
                uint32_t sc1 = ue4m3_to_f16x2_u32(__ldg(es + nvfp4_sf_idx(urow1, kg, kKB)));

                e2m1x8_scaled_to_f16x2(w0.x, sc0, b0);
                e2m1x8_scaled_to_f16x2(w1.x, sc1, b1);
                a[0] = b0[0]; a[1] = b1[0]; a[2] = b0[1]; a[3] = b1[1];
                uint32_t a2[4] = {b0[2], b1[2], b0[3], b1[3]};
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt < n_mt) {
                        uint4 xa = sm_x[mt * 8 + gid][tid * 2 + 0];
                        mma_f16_m16n8k16(u_acc[mt], a,  xa.x, xa.y);
                        mma_f16_m16n8k16(u_acc[mt], a2, xa.z, xa.w);
                    }
                }

                e2m1x8_scaled_to_f16x2(w0.y, sc0, b0);
                e2m1x8_scaled_to_f16x2(w1.y, sc1, b1);
                a[0] = b0[0]; a[1] = b1[0]; a[2] = b0[1]; a[3] = b1[1];
                a2[0] = b0[2]; a2[1] = b1[2]; a2[2] = b0[3]; a2[3] = b1[3];
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt < n_mt) {
                        uint4 xb = sm_x[mt * 8 + gid][tid * 2 + 1];
                        mma_f16_m16n8k16(u_acc[mt], a,  xb.x, xb.y);
                        mma_f16_m16n8k16(u_acc[mt], a2, xb.z, xb.w);
                    }
                }
            }
            __syncthreads();
        }

        auto write_out = [&](int r, int m, float gv, float uv) {
            if (m < m_cur) {
                inter[(size_t)(base_off + t0 + m) * kMoeFF + r] = f32_to_bf16(silu_f32(gv * gs2) * (uv * us2));
            }
        };
        const int m0 = tid * 2;
        const int m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt < n_mt) {
                write_out(row0, mt * 8 + m0, g_acc[mt][0], u_acc[mt][0]);
                write_out(row0, mt * 8 + m1, g_acc[mt][1], u_acc[mt][1]);
                write_out(row1, mt * 8 + m0, g_acc[mt][2], u_acc[mt][2]);
                write_out(row1, mt * 8 + m1, g_acc[mt][3], u_acc[mt][3]);
            }
        }
    }
}

template <int M_TILES, bool ZERO_ATOMIC = false>
__global__ void k_moe_nvfp4_down_mma(const uint8_t* __restrict__ down_codes,  // [256, 2048, 256]
                                     const uint8_t* __restrict__ down_scales, // [256, 2048, 32] swizzled
                                     const float* __restrict__ down_s2,
                                     const __nv_bfloat16* __restrict__ inter, // [T*8, 512]
                                     const int32_t* __restrict__ active_exp,
                                     const int32_t* __restrict__ num_active,
                                     const int32_t* __restrict__ exp_cnt,
                                     const int32_t* __restrict__ exp_off,
                                     const int32_t* __restrict__ sorted_tok,
                                     const float* __restrict__ sorted_w,
                                     float* __restrict__ out_f32)             // [T, 2048] or [T*8, 2048] if ZERO_ATOMIC
{
    if (blockIdx.y >= *num_active) return;
    const int e = active_exp[blockIdx.y];
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int warp_row = blockIdx.x * 64 + wid * 16;
    const int row0 = warp_row + gid;
    const int row1 = warp_row + 8 + gid;

    constexpr int kKB = kMoeFF / 16; // 32
    constexpr size_t kExpCode  = (size_t)kHidden * (kMoeFF / 2);
    constexpr size_t kExpScale = (size_t)kHidden * kKB;
    const uint8_t* ec = down_codes  + (size_t)e * kExpCode;
    const uint8_t* es = down_scales + (size_t)e * kExpScale;

    const uint2* dc0 = reinterpret_cast<const uint2*>(ec + (size_t)row0 * (kMoeFF / 2));
    const uint2* dc1 = reinterpret_cast<const uint2*>(ec + (size_t)row1 * (kMoeFF / 2));

    const float ds2 = __ldg(down_s2 + e);
    const int base_off = exp_off[e];

    constexpr int kMTile = M_TILES * 8;
    __shared__ uint4 sm_x[kMTile][8];
    __shared__ int32_t sm_tok[kMTile];
    __shared__ float sm_w[kMTile];
    const uint4 z4 = make_uint4(0, 0, 0, 0);

    for (int t0 = 0; t0 < cnt; t0 += kMTile) {
        const int m_cur = min(kMTile, cnt - t0);
        const int n_mt  = (m_cur + 7) >> 3;
        if (threadIdx.x < m_cur) {
            sm_tok[threadIdx.x] = sorted_tok[base_off + t0 + threadIdx.x];
            sm_w[threadIdx.x]   = sorted_w[base_off + t0 + threadIdx.x] * ds2;
        }
        __syncthreads();

        float d_acc[M_TILES][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int r = 0; r < 4; ++r) d_acc[mt][r] = 0.0f;
        }

        const int total_u4 = n_mt * 64;
        for (int k0 = 0; k0 < kMoeFF; k0 += 64) {
            for (int idx = threadIdx.x; idx < total_u4; idx += 128) {
                int m = idx >> 3;
                int v = idx & 7;
                sm_x[m][v] = (m < m_cur)
                    ? bf16x8_to_f16x8_clamped(__ldg(reinterpret_cast<const uint4*>(inter + (size_t)(base_off + t0 + m) * kMoeFF) + (k0 >> 3) + v))
                    : z4;
            }
            __syncthreads();

            const int kg = (k0 >> 4) + tid;
            uint2 w0 = __ldg(dc0 + kg);
            uint2 w1 = __ldg(dc1 + kg);
            uint32_t sc0 = ue4m3_to_f16x2_u32(__ldg(es + nvfp4_sf_idx(row0, kg, kKB)));
            uint32_t sc1 = ue4m3_to_f16x2_u32(__ldg(es + nvfp4_sf_idx(row1, kg, kKB)));

            uint32_t b0[4], b1[4], a[4], a2[4];
            e2m1x8_scaled_to_f16x2(w0.x, sc0, b0);
            e2m1x8_scaled_to_f16x2(w1.x, sc1, b1);
            a[0] = b0[0]; a[1] = b1[0]; a[2] = b0[1]; a[3] = b1[1];
            a2[0] = b0[2]; a2[1] = b1[2]; a2[2] = b0[3]; a2[3] = b1[3];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt < n_mt) {
                    uint4 xa = sm_x[mt * 8 + gid][tid * 2 + 0];
                    mma_f16_m16n8k16(d_acc[mt], a,  xa.x, xa.y);
                    mma_f16_m16n8k16(d_acc[mt], a2, xa.z, xa.w);
                }
            }

            e2m1x8_scaled_to_f16x2(w0.y, sc0, b0);
            e2m1x8_scaled_to_f16x2(w1.y, sc1, b1);
            a[0] = b0[0]; a[1] = b1[0]; a[2] = b0[1]; a[3] = b1[1];
            a2[0] = b0[2]; a2[1] = b1[2]; a2[2] = b0[3]; a2[3] = b1[3];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt < n_mt) {
                    uint4 xb = sm_x[mt * 8 + gid][tid * 2 + 1];
                    mma_f16_m16n8k16(d_acc[mt], a,  xb.x, xb.y);
                    mma_f16_m16n8k16(d_acc[mt], a2, xb.z, xb.w);
                }
            }
            __syncthreads();
        }

        auto add_out = [&](int r, int m, float val) {
            if (m < m_cur) {
                if constexpr (ZERO_ATOMIC) {
                    out_f32[(size_t)(base_off + t0 + m) * kHidden + r] = val * sm_w[m];
                } else {
                    atomicAdd(&out_f32[(size_t)sm_tok[m] * kHidden + r], val * sm_w[m]);
                }
            }
        };
        const int m0 = tid * 2;
        const int m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt < n_mt) {
                add_out(row0, mt * 8 + m0, d_acc[mt][0]);
                add_out(row0, mt * 8 + m1, d_acc[mt][1]);
                add_out(row1, mt * 8 + m0, d_acc[mt][2]);
                add_out(row1, mt * 8 + m1, d_acc[mt][3]);
            }
        }
    }
}

// ============================================================================
// 3C. Blackwell 5th-Gen tcgen05 NATIVE NVFP4 Prefill MoE (336 TFLOPS! T >= 64)
//     1) Gather & quantize X -> NVFP4 + 128x4 swizzled UE4M3 scales (0 SMEM!)
//     2) Per-expert cublasLtMatmul NVFP4 GateUp [m_pad, 1024] (81ms across 40 layers!)
//     3) Fused SwiGLU + quantize Inter -> NVFP4 + 128x4 swizzled scales!
//     4) Per-expert cublasLtMatmul NVFP4 Down   [m_pad, 2048] (65ms across 40 layers!)
//     5) Zero-atomic deterministic gather + Shared Expert combine directly to BF16!
// ============================================================================
__device__ __forceinline__ void quant16_to_nvfp4(const float (&v)[16], uint2& out_codes, uint8_t& out_sf) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float raw_sc = (amax > 1e-12f) ? (amax / 6.0f) : 0.0f;
    const uint8_t sf_b = f32_to_fp8_e4m3(raw_sc);
    const float q_sc = fp8_e4m3_to_f32(sf_b);
    const float inv = (q_sc > 1e-12f) ? (1.0f / q_sc) : 0.0f;

    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t lo = f32_to_e2m1_nibble(v[j * 2 + 0] * inv);
        uint8_t hi = f32_to_e2m1_nibble(v[j * 2 + 1] * inv);
        w0 |= (uint32_t)(lo | (hi << 4)) << (j * 8);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t lo = f32_to_e2m1_nibble(v[8 + j * 2 + 0] * inv);
        uint8_t hi = f32_to_e2m1_nibble(v[8 + j * 2 + 1] * inv);
        w1 |= (uint32_t)(lo | (hi << 4)) << (j * 8);
    }
    out_codes = make_uint2(w0, w1);
    out_sf = sf_b;
}

// Pre-quantize x_in [T, 2048] ONCE per token instead of 8x redundantly across top-8 experts!
// Output x_tok_codes [T, 1024] (2 MiB) + x_tok_scales [T, 128] (256 KiB) stay 100% L2 resident!
// Grid = (T), Block = 128 (1 thread per kb = 0..127 -> 16 elems!)
__global__ void k_moe_quant_x_once(const __nv_bfloat16* __restrict__ x_in, // [T, 2048]
                                   uint8_t* __restrict__ x_tok_codes,      // [T, 1024]
                                   uint8_t* __restrict__ x_tok_scales) {   // [T, 128]
    const int tok = blockIdx.x;
    const int kb  = threadIdx.x; // 0..127
    const uint4* src = reinterpret_cast<const uint4*>(x_in + (size_t)tok * kHidden) + kb * 2;
    uint4 u0 = __ldg(src + 0);
    uint4 u1 = __ldg(src + 1);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        v[j * 2 + 0]     = f0.x; v[j * 2 + 1]     = f0.y;
        v[8 + j * 2 + 0] = f1.x; v[8 + j * 2 + 1] = f1.y;
    }
    uint2 codes;
    uint8_t sf_b;
    quant16_to_nvfp4(v, codes, sf_b);
    reinterpret_cast<uint2*>(x_tok_codes + (size_t)tok * (kHidden / 2))[kb] = codes;
    x_tok_scales[(size_t)tok * (kHidden / 16) + kb] = sf_b;
}

// Fused 256-bit v8 X pre-quantization + Shared Expert Gate (dot(w_sh_gate, x_in)) in ONE single pass!
// Eliminates 8 MiB x_in re-read + k_bf16_n1_f32out launch completely!
// Grid = (T), Block = 128 (4 warps, 1 thread per kb = 0..127 -> 16 BF16 = 32B!)
__global__ void k_moe_quant_x_and_shgate_v8(const __nv_bfloat16* __restrict__ x_in,      // [T, 2048]
                                            const __nv_bfloat16* __restrict__ w_sh_gate, // [2048] or nullptr
                                            uint8_t* __restrict__ x_tok_codes,           // [T, 1024]
                                            uint8_t* __restrict__ x_tok_scales,          // [T, 128]
                                            float* __restrict__ sh_gate_s) {             // [T] or nullptr
    const int tok = blockIdx.x;
    const int kb  = threadIdx.x; // 0..127
    uint32_t xv[8];
    ld_v8_u32(x_in + (size_t)tok * kHidden + (size_t)kb * 16, xv);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(xv);
    float v[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 fx = __bfloat1622float2(xp[j]);
        v[j * 2 + 0] = fx.x;
        v[j * 2 + 1] = fx.y;
    }

    if (w_sh_gate && sh_gate_s) {
        uint32_t wv[8];
        ld_v8_u32(w_sh_gate + (size_t)kb * 16, wv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 fw = __bfloat1622float2(wp[j]);
            acc = fmaf(v[j * 2 + 0], fw.x, acc);
            acc = fmaf(v[j * 2 + 1], fw.y, acc);
        }
        acc = warp_reduce_sum(acc);
        __shared__ float sm[4];
        const int lane = kb & 31, wid = kb >> 5;
        if (lane == 0) sm[wid] = acc;
        __syncthreads();
        if (kb == 0) sh_gate_s[tok] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    }

    uint2 codes;
    uint8_t sf_b;
    quant16_to_nvfp4(v, codes, sf_b);
    reinterpret_cast<uint2*>(x_tok_codes + (size_t)tok * (kHidden / 2))[kb] = codes;
    x_tok_scales[(size_t)tok * (kHidden / 16) + kb] = sf_b;
}

// Fused 256-bit v8 dequant of shared_gate [512, 2048] + shared_up [512, 2048] into contiguous [1024, 2048] BF16!
__global__ void k_dequant_fp8_pair_to_bf16_v8(const uint8_t* __restrict__ src0, const float* __restrict__ sc0,
                                              const uint8_t* __restrict__ src1, const float* __restrict__ sc1,
                                              __nv_bfloat16* __restrict__ dst) {
    constexpr int kHalfN = kSharedFF;        // 512
    constexpr int kKU4   = kHidden >> 4;     // 128
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)(2 * kHalfN) * kKU4) return;
    const int row = (int)(idx >> 7); // 0..1023
    const int ku  = (int)(idx & 127);
    const bool is1 = (row >= kHalfN);
    const int lrow = is1 ? (row - kHalfN) : row;
    const uint8_t* sptr = is1 ? src1 : src0;
    const float sc      = __ldg((is1 ? sc1 : sc0) + lrow);
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(sptr + (size_t)lrow * kHidden) + ku);
    uint32_t ov[8];
    auto conv4 = [&](uint32_t u, uint32_t& o0, uint32_t& o1) {
        unsigned short lo = (unsigned short)(u & 0xFFFFu);
        unsigned short hi = (unsigned short)(u >> 16);
        unsigned int h0, h1;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
        float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(p0.x * sc, p0.y * sc);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(p1.x * sc, p1.y * sc);
        o0 = *reinterpret_cast<uint32_t*>(&b0);
        o1 = *reinterpret_cast<uint32_t*>(&b1);
    };
    conv4(w.x, ov[0], ov[1]);
    conv4(w.y, ov[2], ov[3]);
    conv4(w.z, ov[4], ov[5]);
    conv4(w.w, ov[6], ov[7]);
    st_v8_u32(dst + (size_t)row * kHidden + (size_t)ku * 16, ov);
}

// Vectorized 256-bit v8 SiLU(g)*u for separate [T, 512] buffers
__global__ void k_silu_mul_bf16_v8(__nv_bfloat16* __restrict__ g,
                                   const __nv_bfloat16* __restrict__ u,
                                   int N_vec16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_vec16) return;
    uint32_t gv[8], uv[8], ov[8];
    ld_v8_u32(g + (size_t)i * 16, gv);
    ld_v8_u32(u + (size_t)i * 16, uv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(uv);
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 fg = __bfloat1622float2(gp[j]);
        float2 fu = __bfloat1622float2(up[j]);
        op[j] = __floats2bfloat162_rn(silu_f32(fg.x) * fu.x, silu_f32(fg.y) * fu.y);
    }
    st_v8_u32(g + (size_t)i * 16, ov);
}

// Vectorized 256-bit v8 SiLU(gate)*up reading merged [T, 1024] -> writing ws.sh_gate [T, 512]
__global__ void k_silu_mul_interleaved_bf16_v8(const __nv_bfloat16* __restrict__ gu, // [T, 1024]
                                               __nv_bfloat16* __restrict__ out,      // [T, 512]
                                               int T) {
    constexpr int kVecPerRow = kSharedFF >> 4; // 32
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kVecPerRow) return;
    const int t = idx >> 5;
    const int c = idx & 31;
    uint32_t gv[8], uv[8], ov[8];
    ld_v8_u32(gu + (size_t)t * (2 * kSharedFF) + (size_t)c * 16, gv);
    ld_v8_u32(gu + (size_t)t * (2 * kSharedFF) + kSharedFF + (size_t)c * 16, uv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(uv);
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 fg = __bfloat1622float2(gp[j]);
        float2 fu = __bfloat1622float2(up[j]);
        op[j] = __floats2bfloat162_rn(silu_f32(fg.x) * fu.x, silu_f32(fg.y) * fu.y);
    }
    st_v8_u32(out + (size_t)t * kSharedFF + (size_t)c * 16, ov);
}

// Fast coalesced uint4 gather of pre-quantized NVFP4 tokens + uint16_t 128x4 swizzled scales!
// Compact Grid = (total_m_pad) -> ZERO empty blocks even under extreme expert skew (15x faster!)
// Block = 64 (1 thread = 16 code bytes = 2 scale blocks kb0=tx*2, kb0+1!)
__global__ void k_moe_gather_prequant_nvfp4(const uint8_t* __restrict__ x_tok_codes,  // [T, 1024]
                                            const uint8_t* __restrict__ x_tok_scales, // [T, 128]
                                            const int32_t* __restrict__ row_to_er,    // [total_m_pad] (e<<16)|r
                                            const int32_t* __restrict__ exp_cnt,      // [256]
                                            const int32_t* __restrict__ exp_off,      // [257]
                                            const int32_t* __restrict__ sorted_tok,   // [T*8]
                                            const int32_t* __restrict__ sf_off,       // [256]
                                            uint8_t* __restrict__ x_codes,            // [total_m_pad, 1024]
                                            uint8_t* __restrict__ x_scales) {         // [total_sf_pad, 128]
    const int act_row = blockIdx.x;
    const int er      = __ldg(row_to_er + act_row);
    const int e       = er >> 16;
    const int r       = er & 0xFFFF;
    const int tx      = threadIdx.x; // 0..63 -> 16 bytes codes + 2 contiguous swizzled scale bytes!
    const int cnt     = __ldg(exp_cnt + e);

    constexpr int kKB = kHidden / 16; // 128
    const size_t sf_off_dst = (size_t)__ldg(sf_off + e) * kKB + nvfp4_sf_idx(r, tx * 2, kKB);
    uint4* cdst = reinterpret_cast<uint4*>(x_codes + (size_t)act_row * (kHidden / 2));

    if (r >= cnt) {
        cdst[tx] = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint16_t*>(x_scales + sf_off_dst) = 0u;
        return;
    }

    const int tok = __ldg(sorted_tok + __ldg(exp_off + e) + r);
    cdst[tx] = __ldg(reinterpret_cast<const uint4*>(x_tok_codes + (size_t)tok * (kHidden / 2)) + tx);
    *reinterpret_cast<uint16_t*>(x_scales + sf_off_dst) =
        __ldg(reinterpret_cast<const uint16_t*>(x_tok_scales + (size_t)tok * kKB) + tx);
}

// Blackwell sm_110a 256-bit v8.u32 8-Warp Gather of Pre-Quantized NVFP4 Tokens + uint32 Swizzled Scales!
// Grid = ((total_m_pad + 7) / 8), Block = 256 (8 rows/CTA, 32 lanes/row -> 32 * 32B = 1024B exact!)
__global__ void k_moe_gather_prequant_nvfp4_v8(const uint8_t* __restrict__ x_tok_codes,  // [T, 1024]
                                               const uint8_t* __restrict__ x_tok_scales, // [T, 128]
                                               const int32_t* __restrict__ row_to_er,    // [total_m_pad]
                                               const int32_t* __restrict__ exp_cnt,      // [256]
                                               const int32_t* __restrict__ exp_off,      // [257]
                                               const int32_t* __restrict__ sorted_tok,   // [T*8]
                                               const int32_t* __restrict__ sf_off,       // [256]
                                               uint8_t* __restrict__ x_codes,            // [total_m_pad, 1024]
                                               uint8_t* __restrict__ x_scales,           // [total_sf_pad, 128]
                                               int total_m_pad) {
    const int act_row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (act_row >= total_m_pad) return;
    const int lane = threadIdx.x & 31; // 0..31 -> 32 code bytes + 4 contiguous swizzled scale bytes!
    const int er   = __ldg(row_to_er + act_row);
    const int e    = er >> 16;
    const int r    = er & 0xFFFF;
    const int cnt  = __ldg(exp_cnt + e);

    constexpr int kKB = kHidden / 16; // 128
    const size_t sf_off_dst = (size_t)__ldg(sf_off + e) * kKB + nvfp4_sf_idx(r, lane * 4, kKB);
    uint8_t* cdst = x_codes + (size_t)act_row * (kHidden / 2) + (size_t)lane * 32;

    if (r >= cnt) {
        const uint32_t zv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        st_v8_u32(cdst, zv);
        *reinterpret_cast<uint32_t*>(x_scales + sf_off_dst) = 0u;
        return;
    }

    const int tok = __ldg(sorted_tok + __ldg(exp_off + e) + r);
    uint32_t cv[8];
    ld_v8_u32(x_tok_codes + (size_t)tok * (kHidden / 2) + (size_t)lane * 32, cv);
    st_v8_u32(cdst, cv);
    *reinterpret_cast<uint32_t*>(x_scales + sf_off_dst) =
        __ldg(reinterpret_cast<const uint32_t*>(x_tok_scales + (size_t)tok * kKB) + lane);
}

// Per-expert L2-resident SwiGLU + NVFP4 quant (256-bit v8 loads, 8 rows/CTA!) for pipelined GateUp->SwiGLU->Down!
// Grid = ((mp + 7) / 8), Block = 256 (8 warps = 8 rows, 32 lanes = kb 0..31)
__global__ void k_moe_swiglu_quant_nvfp4_expert_v8(const __nv_bfloat16* __restrict__ gu_e, // [mp, 1024]
                                                   const float* __restrict__ gate_s2,      // [256]
                                                   const float* __restrict__ up_s2,        // [256]
                                                   uint8_t* __restrict__ inter_codes_e,    // [mp, 256]
                                                   uint8_t* __restrict__ inter_scales_e,   // [sf_pad, 32]
                                                   int e, int cnt, int mp) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= mp) return;
    const int kb = threadIdx.x & 31; // 0..31
    constexpr int kKB = kMoeFF / 16; // 32
    uint2* cdst = reinterpret_cast<uint2*>(inter_codes_e + (size_t)r * (kMoeFF / 2));

    if (r >= cnt) {
        cdst[kb] = make_uint2(0u, 0u);
        inter_scales_e[nvfp4_sf_idx(r, kb, kKB)] = 0u;
        return;
    }

    const float gs2 = __ldg(gate_s2 + e);
    const float us2 = __ldg(up_s2 + e);
    const __nv_bfloat16* row_ptr = gu_e + (size_t)r * (2 * kMoeFF);
    uint32_t gv[8], uv[8];
    ld_v8_u32(row_ptr + (size_t)kb * 16, gv);
    ld_v8_u32(row_ptr + kMoeFF + (size_t)kb * 16, uv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(uv);

    float v[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 fg = __bfloat1622float2(gp[j]);
        float2 fu = __bfloat1622float2(up[j]);
        v[j * 2 + 0] = silu_f32(fg.x * gs2) * (fu.x * us2);
        v[j * 2 + 1] = silu_f32(fg.y * gs2) * (fu.y * us2);
    }
    uint2 codes;
    uint8_t sf_b;
    quant16_to_nvfp4(v, codes, sf_b);
    cdst[kb] = codes;
    inter_scales_e[nvfp4_sf_idx(r, kb, kKB)] = sf_b;
}

// Compact Grid = ((total_m_pad + 3) / 4) -> ZERO empty blocks!
// Block = 128 (4 rows/block, 32 threads/row -> 1 thread per kb = 0..31!)
__global__ void k_moe_swiglu_quant_nvfp4(const __nv_bfloat16* __restrict__ gu_out, // [total_m_pad, 1024]
                                         const float* __restrict__ gate_s2,        // [256]
                                         const float* __restrict__ up_s2,          // [256]
                                         const int32_t* __restrict__ row_to_er,    // [total_m_pad] (e<<16)|r
                                         const int32_t* __restrict__ exp_cnt,      // [256]
                                         const int32_t* __restrict__ sf_off,       // [256]
                                         uint8_t* __restrict__ inter_codes,        // [total_m_pad, 256]
                                         uint8_t* __restrict__ inter_scales,       // [total_sf_pad, 32]
                                         int total_m_pad) {
    const int act_row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (act_row >= total_m_pad) return;
    const int kb  = threadIdx.x & 31; // 0..31
    const int er  = __ldg(row_to_er + act_row);
    const int e   = er >> 16;
    const int r   = er & 0xFFFF;
    const int cnt = __ldg(exp_cnt + e);

    constexpr int kKB = kMoeFF / 16; // 32
    const size_t sf_base = (size_t)__ldg(sf_off + e) * kKB;
    uint2* cdst = reinterpret_cast<uint2*>(inter_codes + (size_t)act_row * (kMoeFF / 2));

    if (r >= cnt) {
        cdst[kb] = make_uint2(0u, 0u);
        inter_scales[sf_base + nvfp4_sf_idx(r, kb, kKB)] = 0u;
        return;
    }

    const float gs2 = __ldg(gate_s2 + e);
    const float us2 = __ldg(up_s2 + e);
    const __nv_bfloat16* row_ptr = gu_out + (size_t)act_row * (2 * kMoeFF);
    const uint4* gsrc = reinterpret_cast<const uint4*>(row_ptr) + kb * 2;
    const uint4* usrc = reinterpret_cast<const uint4*>(row_ptr + kMoeFF) + kb * 2;
    uint4 g0 = __ldg(gsrc + 0), g1 = __ldg(gsrc + 1);
    uint4 u0 = __ldg(usrc + 0), u1 = __ldg(usrc + 1);
    const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    const __nv_bfloat162* up0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* up1 = reinterpret_cast<const __nv_bfloat162*>(&u1);

    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg0 = __bfloat1622float2(gp0[j]), fu0 = __bfloat1622float2(up0[j]);
        float2 fg1 = __bfloat1622float2(gp1[j]), fu1 = __bfloat1622float2(up1[j]);
        v[j * 2 + 0]     = silu_f32(fg0.x * gs2) * (fu0.x * us2);
        v[j * 2 + 1]     = silu_f32(fg0.y * gs2) * (fu0.y * us2);
        v[8 + j * 2 + 0] = silu_f32(fg1.x * gs2) * (fu1.x * us2);
        v[8 + j * 2 + 1] = silu_f32(fg1.y * gs2) * (fu1.y * us2);
    }
    uint2 codes;
    uint8_t sf_b;
    quant16_to_nvfp4(v, codes, sf_b);
    cdst[kb] = codes;
    inter_scales[sf_base + nvfp4_sf_idx(r, kb, kKB)] = sf_b;
}

// Zero-atomic deterministic gather of 8 routed experts + Shared Expert sigmoid combine directly to BF16!
// Grid = (T), Block = 256 (1 uint4 = 8 BF16/thread -> 256 * 8 = 2048!)
__global__ void k_moe_gather_combine_shared(const __nv_bfloat16* __restrict__ dn_out,  // [total_m_pad, 2048]
                                            const float* __restrict__ down_s2,         // [256]
                                            const int32_t* __restrict__ topk_ids,      // [T, 8]
                                            const float* __restrict__ topk_w,          // [T, 8]
                                            const int32_t* __restrict__ pair_to_sorted,// [T, 8]
                                            const int32_t* __restrict__ exp_off,       // [257]
                                            const int32_t* __restrict__ act_off,       // [256]
                                            const __nv_bfloat16* __restrict__ sh_out,  // [T, 2048] or nullptr
                                            const float* __restrict__ sh_gate_raw,     // [T] or nullptr
                                            __nv_bfloat16* __restrict__ out) {         // [T, 2048]
    const int t  = blockIdx.x;
    const int tx = threadIdx.x;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int idx = t * kTopK + k;
        const int e   = __ldg(topk_ids + idx);
        const float w = __ldg(topk_w + idx) * __ldg(down_s2 + e);
        const int pos = __ldg(pair_to_sorted + idx);
        const int act_row = __ldg(act_off + e) + (pos - __ldg(exp_off + e));
        const uint4 dv = __ldg(reinterpret_cast<const uint4*>(dn_out + (size_t)act_row * kHidden) + tx);
        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);
        float2 d0 = __bfloat1622float2(dp[0]), d1 = __bfloat1622float2(dp[1]);
        float2 d2 = __bfloat1622float2(dp[2]), d3 = __bfloat1622float2(dp[3]);
        a0 = fmaf(d0.x, w, a0); a1 = fmaf(d0.y, w, a1);
        a2 = fmaf(d1.x, w, a2); a3 = fmaf(d1.y, w, a3);
        a4 = fmaf(d2.x, w, a4); a5 = fmaf(d2.y, w, a5);
        a6 = fmaf(d3.x, w, a6); a7 = fmaf(d3.y, w, a7);
    }

    if (sh_out && sh_gate_raw) {
        const float sg = sigmoid_f32(__ldg(sh_gate_raw + t));
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(sh_out + (size_t)t * kHidden) + tx);
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        float2 s0 = __bfloat1622float2(sp[0]), s1 = __bfloat1622float2(sp[1]);
        float2 s2 = __bfloat1622float2(sp[2]), s3 = __bfloat1622float2(sp[3]);
        a0 = fmaf(sg, s0.x, a0); a1 = fmaf(sg, s0.y, a1);
        a2 = fmaf(sg, s1.x, a2); a3 = fmaf(sg, s1.y, a3);
        a4 = fmaf(sg, s2.x, a4); a5 = fmaf(sg, s2.y, a5);
        a6 = fmaf(sg, s3.x, a6); a7 = fmaf(sg, s3.y, a7);
    }

    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(a0, a1);
    op[1] = __floats2bfloat162_rn(a2, a3);
    op[2] = __floats2bfloat162_rn(a4, a5);
    op[3] = __floats2bfloat162_rn(a6, a7);
    reinterpret_cast<uint4*>(out + (size_t)t * kHidden)[tx] = ov;
}

// Blackwell sm_110a 256-bit v8.u32 Zero-Atomic Gather + Shared Expert Combine (hits 263.2 GB/s LPDDR5X ceiling!)
// Grid = ((T + 1) / 2), Block = 256 (2 tokens/CTA, 128 threads/token x 16 BF16 = 2048 exact!)
__global__ void k_moe_gather_combine_shared_v8(const __nv_bfloat16* __restrict__ dn_out,  // [total_m_pad, 2048]
                                               const float* __restrict__ down_s2,         // [256]
                                               const int32_t* __restrict__ topk_ids,      // [T, 8]
                                               const float* __restrict__ topk_w,          // [T, 8]
                                               const int32_t* __restrict__ pair_to_sorted,// [T, 8]
                                               const int32_t* __restrict__ exp_off,       // [257]
                                               const int32_t* __restrict__ act_off,       // [256]
                                               const __nv_bfloat16* __restrict__ sh_out,  // [T, 2048] or nullptr
                                               const float* __restrict__ sh_gate_raw,     // [T] or nullptr
                                               __nv_bfloat16* __restrict__ out,           // [T, 2048]
                                               int T) {
    const int t   = blockIdx.x * 2 + (threadIdx.x >> 7);
    if (t >= T) return;
    const int col = threadIdx.x & 127; // 0..127 -> 16 BF16 = 32 bytes = 1 v8.u32!

    float a[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) a[j] = 0.0f;

#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int idx = t * kTopK + k;
        const int e   = __ldg(topk_ids + idx);
        const float w = __ldg(topk_w + idx) * __ldg(down_s2 + e);
        const int pos = __ldg(pair_to_sorted + idx);
        const int act_row = __ldg(act_off + e) + (pos - __ldg(exp_off + e));
        uint32_t dv[8];
        ld_v8_u32(dn_out + (size_t)act_row * kHidden + (size_t)col * 16, dv);
        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(dv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 df = __bfloat1622float2(dp[j]);
            a[j * 2 + 0] = fmaf(df.x, w, a[j * 2 + 0]);
            a[j * 2 + 1] = fmaf(df.y, w, a[j * 2 + 1]);
        }
    }

    if (sh_out && sh_gate_raw) {
        const float sg = sigmoid_f32(__ldg(sh_gate_raw + t));
        uint32_t sv[8];
        ld_v8_u32(sh_out + (size_t)t * kHidden + (size_t)col * 16, sv);
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(sv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 sf = __bfloat1622float2(sp[j]);
            a[j * 2 + 0] = fmaf(sg, sf.x, a[j * 2 + 0]);
            a[j * 2 + 1] = fmaf(sg, sf.y, a[j * 2 + 1]);
        }
    }

    uint32_t ov[8];
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        op[j] = __floats2bfloat162_rn(a[j * 2 + 0], a[j * 2 + 1]);
    }
    st_v8_u32(out + (size_t)t * kHidden + (size_t)col * 16, ov);
}

struct MoeStreamPool {
    static constexpr int kMax = 8;
    cudaStream_t st[kMax]     = {};
    cudaStream_t st_sh        = nullptr;
    cudaEvent_t  ev_sh_in     = nullptr;
    cudaEvent_t  ev_sh_out    = nullptr;
    cudaEvent_t  ev_in        = nullptr;
    cudaEvent_t  ev_out[kMax] = {};
    cublasHandle_t cublas_sh  = nullptr;
    MoeStreamPool() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&st_sh, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_sh_in, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_sh_out, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_in, cudaEventDisableTiming));
        CUBLAS_CHECK(cublasCreate(&cublas_sh));
        CUBLAS_CHECK(cublasSetStream(cublas_sh, st_sh));
        for (int i = 0; i < kMax; ++i) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_out[i], cudaEventDisableTiming));
        }
    }
};
MoeStreamPool& moe_stream_pool() {
    static MoeStreamPool p;
    return p;
}

__global__ void k_silu_mul_bf16(__nv_bfloat16* __restrict__ g,
                                const __nv_bfloat16* __restrict__ u,
                                int N);

cudaEvent_t moe_cnt_ready_event() {
    static cudaEvent_t ev = nullptr;
    if (!ev) CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    return ev;
}

void run_moe_prefill_tcgen05_nvfp4(cublasHandle_t cublas,
                                   const MoeWeights& w,
                                   MoeWorkspace& ws,
                                   const __nv_bfloat16* x_in,
                                   __nv_bfloat16* fp8_scratch,
                                   bool run_shared,
                                   __nv_bfloat16* out,
                                   void* shared_big_ws,
                                   int T,
                                   cudaStream_t stream) {
    auto align256 = [](size_t b) { return (b + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(shared_big_ws);
    size_t off0 = 0;
    uint8_t* x_tok_codes  = base + off0; off0 += align256((size_t)T * (kHidden / 2));  // <= 2 MiB (L2!)
    uint8_t* x_tok_scales = base + off0; off0 += align256((size_t)T * (kHidden / 16)); // <= 256 KiB (L2!)

    static int sp_moe = 0;
    const bool do_sp = subprof_enabled() && (T == 2048 || T == 4096) && run_shared && (++sp_moe == 20);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr; float dt = 0;
    double t_cs=0, t_qx=0, t_shgu=0, t_shsi=0, t_shdn=0, t_shgs=0, t_h2d=0;
    double t_gath=0, t_gu=0, t_swi=0, t_dn=0, t_comb=0, t_cpu_launch=0;
    auto m0 = [&]() { if (do_sp) cudaEventRecord(ev0, stream); };
    auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1); cudaEventElapsedTime(&dt, ev0, ev1); a += dt; } };
    if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

    // Controlled-variable MoE Prefill Mode (all 100% BIT-EXACT!):
    //   PICO_MOE_OPT_MODE:
    //     0 = baseline (1-stream gu -> swi -> dn, u4 gather/combine)
    //     1 = v8 gather/combine (1-stream)
    //     2 = mode 1 + multi-stream Fork-Join
    //     3 = mode 1 + multi-stream L2-Resident Per-Expert Pipeline (default)
    //   PICO_MOE_EXTRA (bitmask, default=7):
    //     +1 = fused k_moe_quant_x_and_shgate_v8 (eliminates x_in re-read + k_bf16_n1_f32out)
    //     +2 = vectorized k_silu_mul_bf16_v8
    //     +4 = merged Shared Gate+Up [1024, 2048] 1-GEMM BF16 + v8 pair dequant + interleaved silu
    //   PICO_MOE_OVERLAP_SHDN (default=1): overlap shared_down on pool.st_sh with gather + routed MoE!
    static const int moe_opt_mode = []() {
        const char* e = std::getenv("PICO_MOE_OPT_MODE");
        return e ? std::atoi(e) : 3;
    }();
    static const int moe_n_streams = []() {
        const char* e = std::getenv("PICO_MOE_STREAMS");
        int v = e ? std::atoi(e) : 4;
        return std::max(1, std::min(MoeStreamPool::kMax, v));
    }();
    static const int moe_overlap_shdn = []() {
        const char* e = std::getenv("PICO_MOE_OVERLAP_SHDN");
        return e ? std::atoi(e) : 1;
    }();
    static const int moe_extra = []() {
        const char* e = std::getenv("PICO_MOE_EXTRA");
        return e ? std::atoi(e) : 7;
    }();
    const bool use_fuse_qx_shg = (moe_opt_mode >= 1) && ((moe_extra & 1) != 0);
    const bool use_silu_v8     = (moe_opt_mode >= 1) && ((moe_extra & 2) != 0);
    const bool use_merged_shgu = (moe_opt_mode >= 1) && ((moe_extra & 4) != 0)
                                 && run_shared
                                 && w.shared_gate.dtype == DenseDType::FP8
                                 && w.shared_up.dtype   == DenseDType::FP8
                                 && fp8_scratch != nullptr
                                 && ((size_t)(2 * kSharedFF) * kHidden * 2 + (size_t)T * (2 * kSharedFF) * 2 <= (96ull << 20));

    m0();
    const int n_pairs = T * kTopK;
    k_moe_count_and_prefix<<<1, 256, 0, stream>>>(
        ws.topk_ids, ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active, n_pairs);
    k_moe_scatter_pairs<<<(n_pairs + 255) / 256, 256, 0, stream>>>(
        ws.topk_ids, ws.topk_weights, ws.exp_cur, ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted, n_pairs);
    m1(t_cs);

    // Pre-quantize X ONCE per token (and fuse shared_expert_gate dot product in the same pass!)
    m0();
    if (use_fuse_qx_shg) {
        k_moe_quant_x_and_shgate_v8<<<T, 128, 0, stream>>>(
            x_in,
            run_shared ? w.shared_expert_gate : nullptr,
            x_tok_codes, x_tok_scales,
            run_shared ? ws.sh_gate_s : nullptr);
    } else {
        k_moe_quant_x_once<<<T, 128, 0, stream>>>(x_in, x_tok_codes, x_tok_scales);
    }
    m1(t_qx);

    int32_t* h_cnt = ws.h_meta_pinned;
    int32_t* h_act = ws.h_meta_pinned + kExperts;
    int32_t* h_sf  = ws.h_meta_pinned + 2 * kExperts;
    CUDA_CHECK(cudaMemcpyAsync(h_cnt, ws.exp_cnt, kExperts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    cudaEvent_t ev_cnt = moe_cnt_ready_event();
    CUDA_CHECK(cudaEventRecord(ev_cnt, stream));

    // OVERLAP Shared Expert on GPU while CPU waits on ev_cnt -> ZERO GPU pipeline bubble!!
    const bool overlap_shdn = run_shared && (moe_opt_mode >= 2) && (moe_overlap_shdn != 0);
    if (run_shared) {
        if (use_merged_shgu) {
            m0();
            __nv_bfloat16* w_gu = fp8_scratch;
            __nv_bfloat16* y_gu = fp8_scratch + (size_t)(2 * kSharedFF) * kHidden;
            const int n_deq_u4  = (2 * kSharedFF) * (kHidden >> 4);
            k_dequant_fp8_pair_to_bf16_v8<<<(n_deq_u4 + 255) / 256, 256, 0, stream>>>(
                w.shared_gate.fp8, w.shared_gate.row_scale,
                w.shared_up.fp8,   w.shared_up.row_scale,
                w_gu);
            bf16_linear(cublas, w_gu, x_in, y_gu, T, 2 * kSharedFF, kHidden, stream, false);
            m1(t_shgu);
            m0();
            const int n_vec = T * (kSharedFF >> 4);
            k_silu_mul_interleaved_bf16_v8<<<(n_vec + 255) / 256, 256, 0, stream>>>(y_gu, ws.sh_gate, T);
            m1(t_shsi);
        } else {
            m0();
            dense_linear(cublas, w.shared_gate, x_in, ws.sh_gate, T, fp8_scratch, stream, false);
            dense_linear(cublas, w.shared_up,   x_in, ws.sh_up,   T, fp8_scratch, stream, false);
            m1(t_shgu);
            m0();
            int n_sh = T * kSharedFF;
            if (use_silu_v8 && (n_sh % 16 == 0)) {
                int n_vec = n_sh >> 4;
                k_silu_mul_bf16_v8<<<(n_vec + 255) / 256, 256, 0, stream>>>(ws.sh_gate, ws.sh_up, n_vec);
            } else {
                k_silu_mul_bf16<<<(n_sh + 255) / 256, 256, 0, stream>>>(ws.sh_gate, ws.sh_up, n_sh);
            }
            m1(t_shsi);
        }
        if (overlap_shdn) {
            MoeStreamPool& pool = moe_stream_pool();
            CUDA_CHECK(cudaEventRecord(pool.ev_sh_in, stream));
            CUDA_CHECK(cudaStreamWaitEvent(pool.st_sh, pool.ev_sh_in, 0));
            dense_linear(pool.cublas_sh, w.shared_down, ws.sh_gate, ws.sh_down, T, fp8_scratch, pool.st_sh, false);
            CUDA_CHECK(cudaEventRecord(pool.ev_sh_out, pool.st_sh));
        } else {
            m0();
            dense_linear(cublas, w.shared_down, ws.sh_gate, ws.sh_down, T, fp8_scratch, stream, false);
            m1(t_shdn);
        }
        if (!use_fuse_qx_shg) {
            m0();
            bf16_linear_f32out(cublas, w.shared_expert_gate, x_in, ws.sh_gate_s, T, 1, kHidden, stream);
            m1(t_shgs);
        }
    }

    m0();
    CUDA_CHECK(cudaEventSynchronize(ev_cnt));

    int total_m_pad = 0, total_sf_pad = 0, max_m_pad = 0;
    int act_list[kExperts];
    int n_act = 0;
    int b16 = 0, b32 = 0, b64 = 0, b256 = 0, bhi = 0;
    for (int e = 0; e < kExperts; ++e) {
        h_act[e] = total_m_pad;
        h_sf[e]  = total_sf_pad;
        const int c = h_cnt[e];
        if (c > 0) {
            act_list[n_act++] = e;
            if (c <= 16) ++b16; else if (c <= 32) ++b32; else if (c <= 64) ++b64; else if (c <= 256) ++b256; else ++bhi;
            const int mp = (c + 15) & ~15;
            const int sp = (mp + 127) & ~127;
            const int32_t e_hi = e << 16;
            for (int r = 0; r < mp; ++r) {
                ws.h_row_to_er[total_m_pad + r] = e_hi | r;
            }
            total_m_pad  += mp;
            total_sf_pad += sp;
            if (mp > max_m_pad) max_m_pad = mp;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(ws.d_act_off, h_act, kExperts * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_sf_off,  h_sf,  kExperts * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (total_m_pad > 0) {
        CUDA_CHECK(cudaMemcpyAsync(ws.d_row_to_er, ws.h_row_to_er, (size_t)total_m_pad * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    m1(t_h2d);

    if (max_m_pad > 0) {
        constexpr size_t kGUCodeStride  = (size_t)(2 * kMoeFF) * (kHidden / 2);
        constexpr size_t kGUScaleStride = (size_t)(2 * kMoeFF) * (kHidden / 16);
        constexpr size_t kDnCodeStride  = (size_t)kHidden * (kMoeFF / 2);
        constexpr size_t kDnScaleStride = (size_t)kHidden * (kMoeFF / 16);

        // Sort active experts by descending count (LPT greedy bin-packing -> round-robin launch eliminates tail!)
        if (moe_opt_mode >= 2 && n_act > 1) {
            std::sort(act_list, act_list + n_act, [&](int a, int b) { return h_cnt[a] > h_cnt[b]; });
        }

        int exp_stream[kExperts];
        int stream_load[MoeStreamPool::kMax]   = {};
        int stream_max_mp[MoeStreamPool::kMax] = {};
        int n_st_used = 0;
        if (moe_opt_mode >= 2) {
            for (int i = 0; i < n_act; ++i) {
                const int e  = act_list[i];
                const int mp = (h_cnt[e] + 15) & ~15;
                int best = 0;
                for (int s = 1; s < moe_n_streams; ++s) {
                    if (stream_load[s] < stream_load[best]) best = s;
                }
                exp_stream[i] = best;
                stream_load[best] += mp;
                if (mp > stream_max_mp[best]) stream_max_mp[best] = mp;
                if (best + 1 > n_st_used) n_st_used = best + 1;
            }
        }

        // Check if MODE=3 L2-Resident Per-Expert Pipeline fits inside 192 MiB ws_shared_big_!
        size_t pipe_gu_bytes = 0, pipe_ic_bytes = 0, pipe_is_bytes = 0;
        if (moe_opt_mode >= 3) {
            for (int s = 0; s < n_st_used; ++s) {
                const int smp = stream_max_mp[s];
                const int ssp = (smp + 127) & ~127;
                pipe_gu_bytes += align256((size_t)smp * (2 * kMoeFF) * 2);
                pipe_ic_bytes += align256((size_t)smp * (kMoeFF / 2));
                pipe_is_bytes += align256((size_t)ssp * (kMoeFF / 16));
            }
        }
        const size_t x_buf_bytes  = align256((size_t)total_m_pad * (kHidden / 2))
                                  + align256((size_t)total_sf_pad * (kHidden / 16));
        const size_t dn_buf_bytes = align256((size_t)total_m_pad * kHidden * 2);
        const bool use_pipe = (moe_opt_mode >= 3) && (n_st_used >= 1)
                           && (off0 + x_buf_bytes + dn_buf_bytes + pipe_gu_bytes + pipe_ic_bytes + pipe_is_bytes <= (236ull << 20));

        __nv_bfloat16* dn_out = nullptr;

        if (use_pipe) {
            // MODE 3: Multi-Stream L2-Resident Per-Expert Pipeline (GateUp -> SwiGLU -> Down back-to-back per stream!)
            size_t off = off0;
            uint8_t* x_codes  = base + off; off += align256((size_t)total_m_pad * (kHidden / 2));
            uint8_t* x_scales = base + off; off += align256((size_t)total_sf_pad * (kHidden / 16));
            dn_out = reinterpret_cast<__nv_bfloat16*>(base + off); off += dn_buf_bytes;

            __nv_bfloat16* st_gu[MoeStreamPool::kMax] = {};
            uint8_t*       st_ic[MoeStreamPool::kMax] = {};
            uint8_t*       st_is[MoeStreamPool::kMax] = {};
            for (int s = 0; s < n_st_used; ++s) {
                const int smp = stream_max_mp[s];
                const int ssp = (smp + 127) & ~127;
                st_gu[s] = reinterpret_cast<__nv_bfloat16*>(base + off); off += align256((size_t)smp * (2 * kMoeFF) * 2);
                st_ic[s] = base + off;                                   off += align256((size_t)smp * (kMoeFF / 2));
                st_is[s] = base + off;                                   off += align256((size_t)ssp * (kMoeFF / 16));
            }

            m0();
            k_moe_gather_prequant_nvfp4_v8<<<(total_m_pad + 7) / 8, 256, 0, stream>>>(
                x_tok_codes, x_tok_scales, ws.d_row_to_er, ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                ws.d_sf_off, x_codes, x_scales, total_m_pad);
            m1(t_gath);

            m0();
            auto cpu_t0 = std::chrono::steady_clock::now();
            MoeStreamPool& pool = moe_stream_pool();
            CUDA_CHECK(cudaEventRecord(pool.ev_in, stream));
            for (int s = 0; s < n_st_used; ++s) {
                CUDA_CHECK(cudaStreamWaitEvent(pool.st[s], pool.ev_in, 0));
            }
            for (int i = 0; i < n_act; ++i) {
                const int e  = act_list[i];
                const int c  = h_cnt[e];
                const int mp = (c + 15) & ~15;
                const int s  = exp_stream[i];
                cudaStream_t st = pool.st[s];

                lt_nvfp4_gemm_bf16out_slot(
                    s,
                    w.gate_up_codes  + (size_t)e * kGUCodeStride,
                    w.gate_up_scales + (size_t)e * kGUScaleStride,
                    x_codes  + (size_t)h_act[e] * (kHidden / 2),
                    x_scales + (size_t)h_sf[e]  * (kHidden / 16),
                    st_gu[s],
                    mp, 2 * kMoeFF, kHidden, st);

                k_moe_swiglu_quant_nvfp4_expert_v8<<<(mp + 7) / 8, 256, 0, st>>>(
                    st_gu[s], w.gate_s2, w.up_s2, st_ic[s], st_is[s], e, c, mp);

                lt_nvfp4_gemm_bf16out_slot(
                    s,
                    w.down_codes  + (size_t)e * kDnCodeStride,
                    w.down_scales + (size_t)e * kDnScaleStride,
                    st_ic[s], st_is[s],
                    dn_out + (size_t)h_act[e] * kHidden,
                    mp, kHidden, kMoeFF, st);
            }
            for (int s = 0; s < n_st_used; ++s) {
                CUDA_CHECK(cudaEventRecord(pool.ev_out[s], pool.st[s]));
                CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev_out[s], 0));
            }
            if (do_sp) {
                t_cpu_launch = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_t0).count();
            }
            m1(t_gu);
        } else {
            // MODE 0 / 1 / 2: 2-Phase aliased layout (peak <= 92 MiB at T=2048)
            size_t off = off0;
            uint8_t* inter_codes  = base + off; off += align256((size_t)total_m_pad * (kMoeFF / 2));
            uint8_t* inter_scales = base + off; off += align256((size_t)total_sf_pad * (kMoeFF / 16));
            const size_t phase_base = off;

            size_t p1 = phase_base;
            uint8_t*       x_codes  = base + p1; p1 += align256((size_t)total_m_pad * (kHidden / 2));
            uint8_t*       x_scales = base + p1; p1 += align256((size_t)total_sf_pad * (kHidden / 16));
            __nv_bfloat16* gu_out   = reinterpret_cast<__nv_bfloat16*>(base + p1);

            m0();
            if (moe_opt_mode >= 1) {
                k_moe_gather_prequant_nvfp4_v8<<<(total_m_pad + 7) / 8, 256, 0, stream>>>(
                    x_tok_codes, x_tok_scales, ws.d_row_to_er, ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                    ws.d_sf_off, x_codes, x_scales, total_m_pad);
            } else {
                k_moe_gather_prequant_nvfp4<<<total_m_pad, 64, 0, stream>>>(
                    x_tok_codes, x_tok_scales, ws.d_row_to_er, ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                    ws.d_sf_off, x_codes, x_scales);
            }
            m1(t_gath);

            m0();
            if (moe_opt_mode >= 2) {
                auto cpu_t0 = std::chrono::steady_clock::now();
                MoeStreamPool& pool = moe_stream_pool();
                CUDA_CHECK(cudaEventRecord(pool.ev_in, stream));
                for (int s = 0; s < n_st_used; ++s) CUDA_CHECK(cudaStreamWaitEvent(pool.st[s], pool.ev_in, 0));
                for (int i = 0; i < n_act; ++i) {
                    const int e  = act_list[i];
                    const int mp = (h_cnt[e] + 15) & ~15;
                    const int s  = exp_stream[i];
                    lt_nvfp4_gemm_bf16out_slot(
                        s,
                        w.gate_up_codes  + (size_t)e * kGUCodeStride,
                        w.gate_up_scales + (size_t)e * kGUScaleStride,
                        x_codes  + (size_t)h_act[e] * (kHidden / 2),
                        x_scales + (size_t)h_sf[e]  * (kHidden / 16),
                        gu_out   + (size_t)h_act[e] * (2 * kMoeFF),
                        mp, 2 * kMoeFF, kHidden, pool.st[s]);
                }
                for (int s = 0; s < n_st_used; ++s) {
                    CUDA_CHECK(cudaEventRecord(pool.ev_out[s], pool.st[s]));
                    CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev_out[s], 0));
                }
                if (do_sp) t_cpu_launch += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_t0).count();
            } else {
                for (int i = 0; i < n_act; ++i) {
                    const int e  = act_list[i];
                    const int mp = (h_cnt[e] + 15) & ~15;
                    lt_nvfp4_gemm_bf16out(
                        w.gate_up_codes  + (size_t)e * kGUCodeStride,
                        w.gate_up_scales + (size_t)e * kGUScaleStride,
                        x_codes  + (size_t)h_act[e] * (kHidden / 2),
                        x_scales + (size_t)h_sf[e]  * (kHidden / 16),
                        gu_out   + (size_t)h_act[e] * (2 * kMoeFF),
                        mp, 2 * kMoeFF, kHidden, stream);
                }
            }
            m1(t_gu);

            m0();
            k_moe_swiglu_quant_nvfp4<<<(total_m_pad + 3) / 4, 128, 0, stream>>>(
                gu_out, w.gate_s2, w.up_s2, ws.d_row_to_er, ws.exp_cnt, ws.d_sf_off,
                inter_codes, inter_scales, total_m_pad);
            m1(t_swi);

            m0();
            dn_out = reinterpret_cast<__nv_bfloat16*>(base + phase_base);
            if (moe_opt_mode >= 2) {
                auto cpu_t0 = std::chrono::steady_clock::now();
                MoeStreamPool& pool = moe_stream_pool();
                CUDA_CHECK(cudaEventRecord(pool.ev_in, stream));
                for (int s = 0; s < n_st_used; ++s) CUDA_CHECK(cudaStreamWaitEvent(pool.st[s], pool.ev_in, 0));
                for (int i = 0; i < n_act; ++i) {
                    const int e  = act_list[i];
                    const int mp = (h_cnt[e] + 15) & ~15;
                    const int s  = exp_stream[i];
                    lt_nvfp4_gemm_bf16out_slot(
                        s,
                        w.down_codes  + (size_t)e * kDnCodeStride,
                        w.down_scales + (size_t)e * kDnScaleStride,
                        inter_codes  + (size_t)h_act[e] * (kMoeFF / 2),
                        inter_scales + (size_t)h_sf[e]  * (kMoeFF / 16),
                        dn_out       + (size_t)h_act[e] * kHidden,
                        mp, kHidden, kMoeFF, pool.st[s]);
                }
                for (int s = 0; s < n_st_used; ++s) {
                    CUDA_CHECK(cudaEventRecord(pool.ev_out[s], pool.st[s]));
                    CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev_out[s], 0));
                }
                if (do_sp) t_cpu_launch += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_t0).count();
            } else {
                for (int i = 0; i < n_act; ++i) {
                    const int e  = act_list[i];
                    const int mp = (h_cnt[e] + 15) & ~15;
                    lt_nvfp4_gemm_bf16out(
                        w.down_codes  + (size_t)e * kDnCodeStride,
                        w.down_scales + (size_t)e * kDnScaleStride,
                        inter_codes  + (size_t)h_act[e] * (kMoeFF / 2),
                        inter_scales + (size_t)h_sf[e]  * (kMoeFF / 16),
                        dn_out       + (size_t)h_act[e] * kHidden,
                        mp, kHidden, kMoeFF, stream);
                }
            }
            m1(t_dn);
        }

        if (overlap_shdn) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, moe_stream_pool().ev_sh_out, 0));
        }

        // Phase 4: Zero-atomic deterministic gather + Shared Expert combine directly to BF16!
        m0();
        if (moe_opt_mode >= 1) {
            k_moe_gather_combine_shared_v8<<<(T + 1) / 2, 256, 0, stream>>>(
                dn_out, w.down_s2, ws.topk_ids, ws.topk_weights, ws.pair_to_sorted,
                ws.exp_off, ws.d_act_off,
                run_shared ? ws.sh_down : nullptr,
                run_shared ? ws.sh_gate_s : nullptr,
                out, T);
        } else {
            k_moe_gather_combine_shared<<<T, 256, 0, stream>>>(
                dn_out, w.down_s2, ws.topk_ids, ws.topk_weights, ws.pair_to_sorted,
                ws.exp_off, ws.d_act_off,
                run_shared ? ws.sh_down : nullptr,
                run_shared ? ws.sh_gate_s : nullptr,
                out);
        }
        m1(t_comb);
        if (do_sp) {
            double t_prep = t_cs + t_qx + t_shgu + t_shsi + t_shdn + t_shgs + t_h2d;
            double tot = t_prep + t_gath + t_gu + t_swi + t_dn + t_comb;
            fprintf(stderr,
                    "[subprof MoE m=%d ex=%d ov=%d (st=%d pipe=%d) x40] total=%.2fms | n_act=%d (<=16:%d 32:%d 64:%d 256:%d >256:%d) max_mp=%d tot_mp=%d | "
                    "prep=%.2f (cs=%.2f qx=%.2f shgu=%.2f shsi=%.2f shdn=%.2f shgs=%.2f h2d=%.2f) | "
                    "gath=%.2f gu=%.2f (cpu_launch=%.2f) swi=%.2f dn=%.2f comb=%.2f\n",
                    moe_opt_mode, moe_extra, (int)overlap_shdn, n_st_used, (int)use_pipe, 40*tot,
                    n_act, b16, b32, b64, b256, bhi, max_m_pad, total_m_pad,
                    40*t_prep, 40*t_cs, 40*t_qx, 40*t_shgu, 40*t_shsi, 40*t_shdn, 40*t_shgs, 40*t_h2d,
                    40*t_gath, 40*t_gu, 40*t_cpu_launch, 40*t_swi, 40*t_dn, 40*t_comb);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
    } else if (do_sp) {
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
}

// ============================================================================
// 4. Shared Expert SwiGLU + Sigmoid Gate + Combine with Routed MoE out_f32
// ============================================================================
__global__ void k_silu_mul_bf16(__nv_bfloat16* __restrict__ g,
                                const __nv_bfloat16* __restrict__ u,
                                int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        g[i] = f32_to_bf16(silu_f32(bf16_to_f32(g[i])) * bf16_to_f32(u[i]));
    }
}

// Deterministic Zero-Atomic Gather over 8 sorted FP32 expert outputs + Shared Expert Combine!
// Split 4 CTAs/token (dim3(4, T), 64 threads = 512 dims/CTA -> 32 CTAs @ T=8 saturates all 14 SMs!)
// Matches k_moe_nvfp4_down_m1_8w_v8 exact ((0+1+2+3)+(4+5+6+7)) tree order -> 100% bit-exact T=1/8/32/63!
__global__ void k_moe_gather_combine_f32_shared(const float* __restrict__ out_sorted_f32,   // [T*8, 2048]
                                                const int32_t* __restrict__ pair_to_sorted, // [T, 8]
                                                const __nv_bfloat16* __restrict__ sh_out,   // [T, 2048] or nullptr
                                                const float* __restrict__ sh_gate_raw,      // [T] or nullptr
                                                __nv_bfloat16* __restrict__ out,            // [T, 2048]
                                                int T) {
    const int t  = blockIdx.y;
    if (t >= T) return;
    const int tx = blockIdx.x * 64 + threadIdx.x; // 0..255 -> 8 elems (2 float4)
    float4 s0a = make_float4(0, 0, 0, 0), s1a = make_float4(0, 0, 0, 0);
    float4 s0b = make_float4(0, 0, 0, 0), s1b = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int sp = __ldg(pair_to_sorted + (size_t)t * kTopK + k);
        const float4* p = reinterpret_cast<const float4*>(out_sorted_f32 + (size_t)sp * kHidden);
        const float4 a = p[tx * 2 + 0], b = p[tx * 2 + 1];
        s0a.x += a.x; s0a.y += a.y; s0a.z += a.z; s0a.w += a.w;
        s1a.x += b.x; s1a.y += b.y; s1a.z += b.z; s1a.w += b.w;
    }
#pragma unroll
    for (int k = 4; k < 8; ++k) {
        const int sp = __ldg(pair_to_sorted + (size_t)t * kTopK + k);
        const float4* p = reinterpret_cast<const float4*>(out_sorted_f32 + (size_t)sp * kHidden);
        const float4 a = p[tx * 2 + 0], b = p[tx * 2 + 1];
        s0b.x += a.x; s0b.y += a.y; s0b.z += a.z; s0b.w += a.w;
        s1b.x += b.x; s1b.y += b.y; s1b.z += b.z; s1b.w += b.w;
    }
    float4 r0 = make_float4(s0a.x + s0b.x, s0a.y + s0b.y, s0a.z + s0b.z, s0a.w + s0b.w);
    float4 r1 = make_float4(s1a.x + s1b.x, s1a.y + s1b.y, s1a.z + s1b.z, s1a.w + s1b.w);
    if (sh_out && sh_gate_raw) {
        const float sg = sigmoid_f32(__ldg(sh_gate_raw + t));
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(sh_out + (size_t)t * kHidden) + tx);
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        float2 s0 = __bfloat1622float2(sp[0]), s1 = __bfloat1622float2(sp[1]);
        float2 s2 = __bfloat1622float2(sp[2]), s3 = __bfloat1622float2(sp[3]);
        r0.x = fmaf(sg, s0.x, r0.x); r0.y = fmaf(sg, s0.y, r0.y);
        r0.z = fmaf(sg, s1.x, r0.z); r0.w = fmaf(sg, s1.y, r0.w);
        r1.x = fmaf(sg, s2.x, r1.x); r1.y = fmaf(sg, s2.y, r1.y);
        r1.z = fmaf(sg, s3.x, r1.z); r1.w = fmaf(sg, s3.y, r1.w);
    }
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(r0.x, r0.y);
    op[1] = __floats2bfloat162_rn(r0.z, r0.w);
    op[2] = __floats2bfloat162_rn(r1.x, r1.y);
    op[3] = __floats2bfloat162_rn(r1.z, r1.w);
    reinterpret_cast<uint4*>(out + (size_t)t * kHidden)[tx] = ov;
}

} // namespace

void moe_forward(cublasHandle_t cublas,
                 const MoeWeights& w,
                 MoeWorkspace& ws,
                 const __nv_bfloat16* x_in,
                 __nv_bfloat16* out,
                 __nv_bfloat16* fp8_scratch,
                 void* shared_big_ws,
                 int T,
                 cudaStream_t stream) {
    if (T <= 0) return;

    // 1) Mega-fused Stage-1 for T == 1..32 FP8 (router + sh_gate + sh_gu + x_f16 in 1 launch!)
    const bool sh_fp8 = (w.shared_gate.dtype == DenseDType::FP8 &&
                         w.shared_up.dtype   == DenseDType::FP8 &&
                         w.shared_down.dtype == DenseDType::FP8);
    if (T == 1 && sh_fp8) {
        static int sp_m1 = 0;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const bool do_sp = subprof_enabled() && (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) && (++sp_m1 == 60);
        cudaEvent_t e0, e1; float dt = 0;
        double t_s1=0, t_tk=0, t_gu=0, t_dn=0;
        auto m0 = [&]() { if (do_sp) cudaEventRecord(e0, stream); };
        auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1); a += dt; } };
        if (do_sp) { cudaEventCreate(&e0); cudaEventCreate(&e1); }

        __half* inter_f16 = reinterpret_cast<__half*>(ws.inter);
        m0();
        k_moe_stage1_mega_m1<<<129, 256, 0, stream>>>(
            w.router_gate, w.shared_expert_gate,
            w.shared_gate.fp8, w.shared_gate.row_scale,
            w.shared_up.fp8,   w.shared_up.row_scale,
            x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16);
        m1(t_s1);
        m0();
        k_moe_router_topk8<<<1, 256, 0, stream>>>(ws.router_logits, ws.topk_ids, ws.topk_weights);
        m1(t_tk);
        m0();
        k_moe_stage2_gu_shdn_m1<<<128, 128, 0, stream>>>(
            w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2,
            ws.x_f16, ws.topk_ids, inter_f16,
            w.shared_down.fp8, w.shared_down.row_scale, ws.sh_gate, ws.sh_down);
        m1(t_gu);
        m0();
        k_moe_nvfp4_down_m1_8w_v8<<<kHidden / 16, 256, 0, stream>>>(
            w.down_codes, w.down_scales, w.down_s2,
            inter_f16, ws.topk_ids, ws.topk_weights,
            ws.sh_down, ws.sh_gate_s, out);
        m1(t_dn);
        if (do_sp) {
            fprintf(stderr, "[subprof MoE_T1 x40] total=%.2fms | s1_mega=%.2f topk=%.2f gu_shdn=%.2f dn_comb=%.2f\n",
                    40*(t_s1+t_tk+t_gu+t_dn), 40*t_s1, 40*t_tk, 40*t_gu, 40*t_dn);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        return;
    }

    if (T >= 2 && T <= 32 && sh_fp8) {
        static int sp_m4 = 0;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const bool do_sp = subprof_enabled() && (T == 4) && (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) && (++sp_m4 == 20);
        cudaEvent_t e0, e1; float dt = 0;
        double t_s1=0, t_tk=0, t_shdn=0, t_sort=0, t_gu=0, t_dn=0, t_cb=0;
        auto m0 = [&]() { if (do_sp) cudaEventRecord(e0, stream); };
        auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1); a += dt; } };
        if (do_sp) { cudaEventCreate(&e0); cudaEventCreate(&e1); }

        m0();
        if (T <= 8) {
            k_moe_stage1_mega_mma<1><<<49, 256, 0, stream>>>(
                w.router_gate, w.shared_expert_gate,
                w.shared_gate.fp8, w.shared_gate.row_scale,
                w.shared_up.fp8,   w.shared_up.row_scale,
                x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
        } else if (T <= 16) {
            k_moe_stage1_mega_mma<2><<<49, 256, 0, stream>>>(
                w.router_gate, w.shared_expert_gate,
                w.shared_gate.fp8, w.shared_gate.row_scale,
                w.shared_up.fp8,   w.shared_up.row_scale,
                x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
        } else {
            k_moe_stage1_mega_mma<4><<<49, 256, 0, stream>>>(
                w.router_gate, w.shared_expert_gate,
                w.shared_gate.fp8, w.shared_gate.row_scale,
                w.shared_up.fp8,   w.shared_up.row_scale,
                x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
        }
        m1(t_s1);
        const int n_pairs = T * kTopK;
        if (moe_decode_use_v8()) {
            m0();
            k_moe_topk8_count_scatter_fused<<<1, 256, 0, stream>>>(
                ws.router_logits, ws.topk_ids, ws.topk_weights,
                ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active,
                ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted, T);
            m1(t_sort);
            m0();
            dense_linear(cublas, w.shared_down, ws.sh_gate, ws.sh_down, T, fp8_scratch, stream, false);
            m1(t_shdn);
        } else {
            m0();
            k_moe_router_topk8<<<T, 256, 0, stream>>>(ws.router_logits, ws.topk_ids, ws.topk_weights);
            m1(t_tk);
            m0();
            dense_linear(cublas, w.shared_down, ws.sh_gate, ws.sh_down, T, fp8_scratch, stream, false);
            m1(t_shdn);
            m0();
            k_moe_count_and_prefix<<<1, 256, 0, stream>>>(
                ws.topk_ids, ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active, n_pairs);
            k_moe_scatter_pairs<<<(n_pairs + 255) / 256, 256, 0, stream>>>(
                ws.topk_ids, ws.topk_weights, ws.exp_cur, ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted, n_pairs);
            m1(t_sort);
        }

        const int max_act = std::min(kExperts, n_pairs);
        __half* inter_f16 = reinterpret_cast<__half*>(ws.inter);
        launch_moe_nosmem_gu_dn(w, ws, inter_f16, T, max_act, stream, do_sp, e0, e1, t_gu, t_dn);
        m0();
        k_moe_gather_combine_f32_shared<<<dim3(4, T), 64, 0, stream>>>(
            ws.out_f32, ws.pair_to_sorted, ws.sh_down, ws.sh_gate_s, out, T);
        m1(t_cb);
        if (do_sp) {
            int h_na = 0;
            CUDA_CHECK(cudaMemcpy(&h_na, ws.num_active, sizeof(int), cudaMemcpyDeviceToHost));
            fprintf(stderr, "[subprof MoE_T4 x40] total=%.2fms n_act=%d | s1=%.2f topk=%.2f shdn=%.2f sort=%.2f gu=%.2f dn=%.2f comb=%.2f\n",
                    40*(t_s1+t_tk+t_shdn+t_sort+t_gu+t_dn+t_cb), h_na,
                    40*t_s1, 40*t_tk, 40*t_shdn, 40*t_sort, 40*t_gu, 40*t_dn, 40*t_cb);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        return;
    }

    // 1) Router + (for T<=32) piggybacked Shared Expert Gate in 1 kernel!
    const bool fused_shgate = (T <= 32);
    if (T == 1) {
        k_moe_router_shgate_m1<<<(kExperts / 2) + 1, 256, 0, stream>>>(
            w.router_gate, w.shared_expert_gate, x_in, ws.router_logits, ws.sh_gate_s);
    } else if (T <= 8) {
        k_moe_router_shgate_mma<1><<<(kExperts / 16) + 1, 256, 0, stream>>>(
            w.router_gate, w.shared_expert_gate, x_in, ws.router_logits, ws.sh_gate_s, T);
    } else if (T <= 16) {
        k_moe_router_shgate_mma<2><<<(kExperts / 16) + 1, 256, 0, stream>>>(
            w.router_gate, w.shared_expert_gate, x_in, ws.router_logits, ws.sh_gate_s, T);
    } else if (T <= 32) {
        k_moe_router_shgate_mma<4><<<(kExperts / 16) + 1, 256, 0, stream>>>(
            w.router_gate, w.shared_expert_gate, x_in, ws.router_logits, ws.sh_gate_s, T);
    } else {
        bf16_linear_f32out(cublas, w.router_gate, x_in, ws.router_logits, T, kExperts, kHidden, stream);
    }
    const bool use_fused_sort = (T >= 2 && T <= 64 && moe_decode_use_v8());
    if (use_fused_sort) {
        k_moe_topk8_count_scatter_fused<<<1, 256, 0, stream>>>(
            ws.router_logits, ws.topk_ids, ws.topk_weights,
            ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active,
            ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted, T);
    } else {
        k_moe_router_topk8<<<T, 256, 0, stream>>>(ws.router_logits, ws.topk_ids, ws.topk_weights);
    }

    // 2) Dispatch optimal sm_110a NVFP4 Routed MoE + Shared Expert path!
    //    Note: tcgen05 prefill uses cudaEventSynchronize for dynamic expert counts (illegal during CUDA Graph capture);
    //    guard T > 64 && !capturing so B=1..8 x blk=1..8 (T <= 64) stays 100% static-CUDA-Graph safe!
    cudaStreamCaptureStatus cs_cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cs_cap) == cudaSuccess && cs_cap != cudaStreamCaptureStatusNone);
    if (T > 64 && !capturing && shared_big_ws != nullptr && ws.h_meta_pinned != nullptr) {
        // Blackwell 5th-Gen tcgen05 Native NVFP4 (336 TFLOPS) + overlapped Shared Expert + zero-atomic combine!
        run_moe_prefill_tcgen05_nvfp4(cublas, w, ws, x_in, fp8_scratch, true, out, shared_big_ws, T, stream);
        return;
    }

    if (!dense_linear_silu_gate_up_smallm(w.shared_gate, w.shared_up, x_in, ws.sh_gate, T, stream)) {
        dense_linear(cublas, w.shared_gate, x_in, ws.sh_gate, T, fp8_scratch, stream, false);
        dense_linear(cublas, w.shared_up,   x_in, ws.sh_up,   T, fp8_scratch, stream, false);
        int n_sh = T * kSharedFF;
        k_silu_mul_bf16<<<(n_sh + 255) / 256, 256, 0, stream>>>(ws.sh_gate, ws.sh_up, n_sh);
    }
    dense_linear(cublas, w.shared_down, ws.sh_gate, ws.sh_down, T, fp8_scratch, stream, false);
    if (!fused_shgate) {
        bf16_linear_f32out(cublas, w.shared_expert_gate, x_in, ws.sh_gate_s, T, 1, kHidden, stream);
    }

    if (T == 1) {
        __half* inter_f16 = reinterpret_cast<__half*>(ws.inter);
        k_bf16_to_f16_clamped_u4<<<1, 256, 0, stream>>>(x_in, ws.x_f16, kHidden / 8);
        k_moe_nvfp4_gate_up_m1_v8<<<dim3(kMoeFF / 32, kTopK), 64, 0, stream>>>(
            w.gate_up_codes, w.gate_up_scales,
            w.gate_s2, w.up_s2, ws.x_f16, ws.topk_ids, inter_f16);
        k_moe_nvfp4_down_m1_8w_v8<<<kHidden / 16, 256, 0, stream>>>(
            w.down_codes, w.down_scales, w.down_s2,
            inter_f16, ws.topk_ids, ws.topk_weights,
            ws.sh_down, ws.sh_gate_s, out);
        return;
    }

    const int n_pairs = T * kTopK;
    if (!use_fused_sort) {
        k_moe_count_and_prefix<<<1, 256, 0, stream>>>(
            ws.topk_ids, ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active, n_pairs);
        k_moe_scatter_pairs<<<(n_pairs + 255) / 256, 256, 0, stream>>>(
            ws.topk_ids, ws.topk_weights, ws.exp_cur, ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted, n_pairs);
    }

    const int max_act = std::min(kExperts, n_pairs);
    if (T <= 64) {
        // Zero-SMEM Zero-Atomic uint4 Tensor Core MMA (single-pass weight reuse for T = 2..64!)
        __half* inter_f16 = reinterpret_cast<__half*>(ws.inter);
        const int n_u4 = T * (kHidden / 8);
        k_bf16_to_f16_clamped_u4<<<(n_u4 + 255) / 256, 256, 0, stream>>>(x_in, ws.x_f16, n_u4);
        double dummy_gu = 0, dummy_dn = 0;
        launch_moe_nosmem_gu_dn(w, ws, inter_f16, T, max_act, stream, false, nullptr, nullptr, dummy_gu, dummy_dn);
    } else {
        dim3 g_gu(kMoeFF / 64, max_act);
        dim3 g_dn(kHidden / 64, max_act);
        k_moe_nvfp4_gate_up_mma<4><<<g_gu, 128, 0, stream>>>(
            w.gate_up_codes, w.gate_up_scales,
            w.gate_s2, w.up_s2, x_in, ws.active_exp, ws.num_active,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.inter);
        k_moe_nvfp4_down_mma<4, true><<<g_dn, 128, 0, stream>>>(
            w.down_codes, w.down_scales, w.down_s2, ws.inter,
            ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off,
            ws.sorted_tok, ws.sorted_w, ws.out_f32);
    }

    k_moe_gather_combine_f32_shared<<<dim3(4, T), 64, 0, stream>>>(
        ws.out_f32, ws.pair_to_sorted, ws.sh_down, ws.sh_gate_s, out, T);
}

void moe_test_nvfp4_compare(const MoeWeights& w,
                            MoeWorkspace& ws,
                            const __nv_bfloat16* x_in,
                            float* out_ref_f32,
                            __nv_bfloat16* out_tc_bf16,
                            void* shared_big_ws,
                            int T,
                            cudaStream_t stream) {
    // Assumes ws.topk_ids & ws.topk_weights are already populated!
    const int n_pairs = T * kTopK;
    CUDA_CHECK(cudaMemsetAsync(out_ref_f32, 0, (size_t)T * kHidden * sizeof(float), stream));
    k_moe_count_and_prefix<<<1, 256, 0, stream>>>(
        ws.topk_ids, ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active, n_pairs);
    k_moe_scatter_pairs<<<(n_pairs + 255) / 256, 256, 0, stream>>>(
        ws.topk_ids, ws.topk_weights, ws.exp_cur, ws.sorted_tok, ws.sorted_w, nullptr, n_pairs);
    const int max_act = std::min(kExperts, n_pairs);
    k_moe_nvfp4_gate_up_mma<1><<<dim3(kMoeFF / 64, max_act), 128, 0, stream>>>(
        w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, x_in,
        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.inter);
    k_moe_nvfp4_down_mma<1><<<dim3(kHidden / 64, max_act), 128, 0, stream>>>(
        w.down_codes, w.down_scales, w.down_s2, ws.inter,
        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_w, out_ref_f32);

    run_moe_prefill_tcgen05_nvfp4(nullptr, w, ws, x_in, nullptr, false, out_tc_bf16, shared_big_ws, T, stream);
}

void moe_test_small_compare(const MoeWeights& w,
                            MoeWorkspace& ws,
                            const __nv_bfloat16* x_in,
                            float* out_ref_f32,
                            __nv_bfloat16* out_fast_bf16,
                            int T,
                            cudaStream_t stream) {
    const int n_pairs = T * kTopK;
    CUDA_CHECK(cudaMemsetAsync(out_ref_f32, 0, (size_t)T * kHidden * sizeof(float), stream));
    k_moe_count_and_prefix<<<1, 256, 0, stream>>>(
        ws.topk_ids, ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active, n_pairs);
    k_moe_scatter_pairs<<<(n_pairs + 255) / 256, 256, 0, stream>>>(
        ws.topk_ids, ws.topk_weights, ws.exp_cur, ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted, n_pairs);
    const int max_act = std::min(kExperts, n_pairs);
    k_moe_nvfp4_gate_up_mma<1><<<dim3(kMoeFF / 64, max_act), 128, 0, stream>>>(
        w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, x_in,
        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.inter);
    k_moe_nvfp4_down_mma<1><<<dim3(kHidden / 64, max_act), 128, 0, stream>>>(
        w.down_codes, w.down_scales, w.down_s2, ws.inter,
        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_w, out_ref_f32);

    __half* inter_f16 = reinterpret_cast<__half*>(ws.inter);
    const int n_u4 = T * (kHidden / 8);
    k_bf16_to_f16_clamped_u4<<<(n_u4 + 255) / 256, 256, 0, stream>>>(x_in, ws.x_f16, n_u4);
    if (T == 1) {
        k_moe_nvfp4_gate_up_m1_v8<<<dim3(kMoeFF / 32, kTopK), 64, 0, stream>>>(
            w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16, ws.topk_ids, inter_f16);
        k_moe_nvfp4_down_m1_8w_v8<<<kHidden / 16, 256, 0, stream>>>(
            w.down_codes, w.down_scales, w.down_s2, inter_f16, ws.topk_ids, ws.topk_weights,
            nullptr, nullptr, out_fast_bf16);
    } else {
        double dummy_gu = 0, dummy_dn = 0;
        launch_moe_nosmem_gu_dn(w, ws, inter_f16, T, max_act, stream, false, nullptr, nullptr, dummy_gu, dummy_dn);
        k_moe_gather_combine_f32_shared<<<dim3(4, T), 64, 0, stream>>>(
            ws.out_f32, ws.pair_to_sorted, nullptr, nullptr, out_fast_bf16, T);
    }
}

} // namespace pico
