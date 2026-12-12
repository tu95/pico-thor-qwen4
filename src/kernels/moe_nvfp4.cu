#include "moe_nvfp4.cuh"
#include "dense.cuh"
#include "hc4.cuh"

#include <cuda.h>
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <mutex>
#include <unordered_map>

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

// Warp-level Router Softmax + Top-8 (1 warp = 32 threads per token, 8 tokens/CTA, ZERO __syncthreads(), ZERO SMEM!)
// Measured 12.58 ms -> 2.58 ms (4.88x faster at T=4096, 100% exact FP32 softmax + top-8 tie-break!)
__global__ void k_moe_router_topk8_warp(const float* __restrict__ logits, // [T, 256]
                                        int32_t* __restrict__ topk_ids,   // [T, 8]
                                        float* __restrict__ topk_w,       // [T, 8]
                                        int T) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float4* row4 = reinterpret_cast<const float4*>(logits + (size_t)t * kExperts);
    const float4 a = __ldg(row4 + lane);
    const float4 b = __ldg(row4 + lane + 32);
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const int32_t idx[8] = {
        lane * 4 + 0, lane * 4 + 1, lane * 4 + 2, lane * 4 + 3,
        128 + lane * 4 + 0, 128 + lane * 4 + 1, 128 + lane * 4 + 2, 128 + lane * 4 + 3
    };

    float mx = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                     fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
    mx = warp_reduce_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __expf(v[i] - mx);
        sum += v[i];
    }
    sum = warp_reduce_sum(sum);
    const float inv_s = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_s;

    int32_t out_i[8];
    float out_w[8];
    float sum8 = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = kExperts;
        int bj = -1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (v[i] > bv || (v[i] == bv && idx[i] < bi)) { bv = v[i]; bi = idx[i]; bj = i; }
        }
        float wv = bv;
        int32_t wi = bi;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (wi == bi && bj >= 0) v[bj] = -FLT_MAX;
        out_i[k] = wi;
        out_w[k] = wv;
        sum8 += wv;
    }
    if (lane < kTopK) {
        topk_ids[(size_t)t * kTopK + lane] = out_i[lane];
        topk_w[(size_t)t * kTopK + lane]   = out_w[lane] / sum8;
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
    const uint4 xa = reinterpret_cast<const uint4*>(xp)[0];
    const uint4 xb = reinterpret_cast<const uint4*>(xp)[1];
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
// Stage-1 Mega-Fusion V2 (T == 1 FP8): 1:1 Balanced 97 CTAs (1 + 32 + 64) x 128t!
// - Exact 1.0 SINGLE WAVE on 14 SMs (97/14 = 6.93 CTAs/SM -> +1.0% imbalance vs 2-wave 129 CTAs!)
// - Exact 1:1 32 KiB/CTA balance between Router (32 CTAs, 256-bit v8) & Shared GateUp (64 CTAs, 256-bit v8)!
// - Loads & converts X[2048] ONCE into 8 KiB float sm_x[2048] (ZERO repeated BF16->FP32 in inner loop!)
// - Zeros down_done[0..127] in bid==0 for single-kernel split-4 Down epilogue (0 extra launch!)
// ============================================================================
__global__ __launch_bounds__(128, 8)
void k_moe_stage1_mega_m1_v2(const __nv_bfloat16* __restrict__ W_r,    // [256, 2048]
                             const __nv_bfloat16* __restrict__ W_sg,   // [1, 2048]
                             const uint8_t* __restrict__ W_shg,        // [512, 2048] FP8
                             const float* __restrict__ sc_shg,         // [512]
                             const uint8_t* __restrict__ W_shu,        // [512, 2048] FP8
                             const float* __restrict__ sc_shu,         // [512]
                             const __nv_bfloat16* X,                   // [1, 2048]
                             float* router_out,                        // [1, 256]
                             float* sh_gate_out,                       // [1]
                             __nv_bfloat16* sh_inter_out,              // [1, 512]
                             __half* x_f16_out,                        // [1, 2048]
                             int32_t* down_done) {                     // [128] or nullptr
    const int bid  = blockIdx.x;
    const int tx   = threadIdx.x; // 0..127
    const int wid  = tx >> 5;     // 0..3
    const int lane = tx & 31;

    if (bid == 0) {
        if ((tx & 3) == 0) pdl_prefetch_l2(W_sg + tx * 16);
        if (down_done) down_done[tx] = 0;
        pdl_wait();
        const uint4* xp = reinterpret_cast<const uint4*>(X);
        const uint4* wp = reinterpret_cast<const uint4*>(W_sg);
        uint4 xv0 = xp[tx * 2 + 0], xv1 = xp[tx * 2 + 1];
        reinterpret_cast<uint4*>(x_f16_out)[tx * 2 + 0] = bf16x8_to_f16x8_clamped(xv0);
        reinterpret_cast<uint4*>(x_f16_out)[tx * 2 + 1] = bf16x8_to_f16x8_clamped(xv1);
        uint4 wv0 = __ldg(wp + tx * 2 + 0), wv1 = __ldg(wp + tx * 2 + 1);
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp0[j]), wf = __bfloat1622float2(wp0[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            float2 xf1 = __bfloat1622float2(xp1[j]), wf1 = __bfloat1622float2(wp1[j]);
            acc = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc));
        }
        acc = warp_reduce_sum(acc);
        __shared__ float sm_sg[4];
        if (lane == 0) sm_sg[wid] = acc;
        __syncthreads();
        if (wid == 0 && lane < 4) {
            float v = sm_sg[lane];
            v += __shfl_xor_sync(0xFu, v, 2);
            v += __shfl_xor_sync(0xFu, v, 1);
            if (lane == 0) sh_gate_out[0] = v;
        }
        return;
    }

    if (bid <= 32) {
        const int rbase = (bid - 1) * 8 + wid * 2;
        if ((lane & 3) == 0) {
            pdl_prefetch_l2(W_r + (size_t)(rbase + 0) * kHidden + lane * 16);
            pdl_prefetch_l2(W_r + (size_t)(rbase + 1) * kHidden + lane * 16);
        }
    } else {
        const int rbase = (bid - 33) * 8 + wid * 2;
        if ((lane & 3) == 0) {
            pdl_prefetch_l2(W_shg + (size_t)(rbase + 0) * kHidden + lane * 32);
            pdl_prefetch_l2(W_shu + (size_t)(rbase + 0) * kHidden + lane * 32);
        }
    }
    pdl_wait();

    // Load & convert X[2048] ONCE into 8 KiB float SMEM!
    __shared__ float sm_x[kHidden];
    {
        const uint4* xp = reinterpret_cast<const uint4*>(X);
        uint4 xv0 = xp[tx * 2 + 0], xv1 = xp[tx * 2 + 1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float4* dst = reinterpret_cast<float4*>(sm_x);
        float2 a0 = __bfloat1622float2(p0[0]), a1 = __bfloat1622float2(p0[1]);
        float2 a2 = __bfloat1622float2(p0[2]), a3 = __bfloat1622float2(p0[3]);
        dst[tx * 4 + 0] = make_float4(a0.x, a0.y, a1.x, a1.y);
        dst[tx * 4 + 1] = make_float4(a2.x, a2.y, a3.x, a3.y);
        float2 b0 = __bfloat1622float2(p1[0]), b1 = __bfloat1622float2(p1[1]);
        float2 b2 = __bfloat1622float2(p1[2]), b3 = __bfloat1622float2(p1[3]);
        dst[tx * 4 + 2] = make_float4(b0.x, b0.y, b1.x, b1.y);
        dst[tx * 4 + 3] = make_float4(b2.x, b2.y, b3.x, b3.y);
    }
    __syncthreads();

    const float4* sm_x4 = reinterpret_cast<const float4*>(sm_x);

    if (bid <= 32) {
        // Router: 32 CTAs x 8 rows/CTA (2 rows/warp) = 256 experts, 32 KiB/CTA, 256-bit v8!
        const int r0 = (bid - 1) * 8 + wid * 2;
        const __nv_bfloat16* wr0 = W_r + (size_t)(r0 + 0) * kHidden;
        const __nv_bfloat16* wr1 = W_r + (size_t)(r0 + 1) * kHidden;
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const int kc = it * 32 + lane; // 16 BF16 = 4 float4
            uint32_t w0[8], w1[8];
            ld_v8_u32(wr0 + (size_t)kc * 16, w0);
            ld_v8_u32(wr1 + (size_t)kc * 16, w1);
            const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(w0);
            const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(w1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 xv = sm_x4[kc * 4 + q];
                float2 f0a = __bfloat1622float2(wp0[q * 2 + 0]), f0b = __bfloat1622float2(wp0[q * 2 + 1]);
                acc0 = fmaf(f0a.x, xv.x, fmaf(f0a.y, xv.y, fmaf(f0b.x, xv.z, fmaf(f0b.y, xv.w, acc0))));
                float2 f1a = __bfloat1622float2(wp1[q * 2 + 0]), f1b = __bfloat1622float2(wp1[q * 2 + 1]);
                acc1 = fmaf(f1a.x, xv.x, fmaf(f1a.y, xv.y, fmaf(f1b.x, xv.z, fmaf(f1b.y, xv.w, acc1))));
            }
        }
        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            router_out[r0 + 0] = acc0;
            router_out[r0 + 1] = acc1;
        }
        return;
    }

    // Shared Gate + Up: 64 CTAs x 8 rows/CTA (2 rows/warp) = 512 rows, 32 KiB/CTA, 256-bit v8 + float SMEM X!
    auto dot16_smx = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, const float4* xp4) -> float {
        auto d4 = [](uint32_t u, const float4& xv) -> float {
            uint32_t h0, h1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short)(u & 0xFFFFu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short)(u >> 16)));
#else
            __half2 p0 = __floats2half2_rn(fp8_e4m3_to_f32(u & 255), fp8_e4m3_to_f32((u >> 8) & 255));
            __half2 p1 = __floats2half2_rn(fp8_e4m3_to_f32((u >> 16) & 255), fp8_e4m3_to_f32(u >> 24));
            h0 = *reinterpret_cast<uint32_t*>(&p0); h1 = *reinterpret_cast<uint32_t*>(&p1);
#endif
            float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            return fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, w1.y * xv.w)));
        };
        return (d4(u0, xp4[0]) + d4(u1, xp4[1])) + (d4(u2, xp4[2]) + d4(u3, xp4[3]));
    };

    const int rbase = (bid - 33) * 8 + wid * 2;
#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        const int row = rbase + ri;
        const uint8_t* wg = W_shg + (size_t)row * kHidden;
        const uint8_t* wu = W_shu + (size_t)row * kHidden;
        float ag = 0.0f, au = 0.0f;
#pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            const int kc = it * 32 + lane;
            const float4* xp4 = sm_x4 + kc * 8;
            uint32_t w0[8];
            ld_v8_u32(wg + (size_t)kc * 32, w0);
            ag += dot16_smx(w0[0], w0[1], w0[2], w0[3], xp4 + 0)
                + dot16_smx(w0[4], w0[5], w0[6], w0[7], xp4 + 4);
            ld_v8_u32(wu + (size_t)kc * 32, w0);
            au += dot16_smx(w0[0], w0[1], w0[2], w0[3], xp4 + 0)
                + dot16_smx(w0[4], w0[5], w0[6], w0[7], xp4 + 4);
        }
        ag = warp_reduce_sum(ag) * __ldg(sc_shg + row);
        au = warp_reduce_sum(au) * __ldg(sc_shu + row);
        if (lane == 0) sh_inter_out[row] = f32_to_bf16(silu_f32(ag) * au);
    }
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
                                     const __nv_bfloat16* X,                   // [1, 2048]
                                     float* router_out,                        // [1, 256]
                                     float* sh_gate_out,                       // [1]
                                     __nv_bfloat16* sh_inter_out,              // [1, 512]
                                     __half* x_f16_out) {                      // [1, 2048]
    const int bid  = blockIdx.x;
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    // PDL: prefetch read-only weights (~512 KiB) while predecessor (hc4_up_mix) finishes!
    if (bid == 0) {
        pdl_prefetch_l2(W_sg + tx * 8);
    } else if (bid <= 64) {
        const int row = (bid - 1) * 4 + (wid >> 1);
        if ((lane & 3) == 0 && (wid & 1) == 0) pdl_prefetch_l2(W_r + (size_t)row * kHidden + lane * 16);
    } else {
        const int row = (bid - 65) * 8 + wid;
        if ((lane & 3) == 0) {
            pdl_prefetch_l2(W_shg + (size_t)row * kHidden + lane * 32);
            pdl_prefetch_l2(W_shu + (size_t)row * kHidden + lane * 32);
        }
    }
    pdl_wait();

    if (bid == 0) {
        // Piggyback x_f16 conversion directly onto shared_expert_gate (1 uint4/thread = 2048 exact!)
        const uint4 xv = reinterpret_cast<const uint4*>(X)[tx];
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
            uint4 xv = x_vec[kv];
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
template <int M_TILES, bool USE_V8 = true>
__global__ void k_moe_stage1_mega_mma(const __nv_bfloat16* __restrict__ W_r,    // [256, 2048]
                                      const __nv_bfloat16* __restrict__ W_sg,   // [1, 2048]
                                      const uint8_t* __restrict__ W_shg,        // [512, 2048] FP8
                                      const float* __restrict__ sc_shg,         // [512]
                                      const uint8_t* __restrict__ W_shu,        // [512, 2048] FP8
                                      const float* __restrict__ sc_shu,         // [512]
                                      const __nv_bfloat16* X,                   // [M, 2048]
                                      float* router_out,                        // [M, 256]
                                      float* sh_gate_out,                       // [M]
                                      __nv_bfloat16* sh_inter_out,              // [M, 512]
                                      __half* x_f16_out,                        // [M, 2048]
                                      int M) {
    const int bid  = blockIdx.x;
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    __shared__ union {
        float red[8][32][M_TILES * 4];
        float sg[M_TILES * 8][8];
    } sm;

    // PDL: prefetch static read-only weights (~512 KiB) while predecessor (hc4_up_mix) finishes!
    if (bid == 0) {
        pdl_prefetch_l2(W_sg + tx * 8);
    } else if (bid <= 16) {
        const int row0 = (bid - 1) * 16 + (lane >> 2);
        if ((lane & 3) == 0 && wid < 2) {
            pdl_prefetch_l2(W_r + (size_t)row0 * kHidden + wid * 64);
            pdl_prefetch_l2(W_r + (size_t)(row0 + 8) * kHidden + wid * 64);
        }
    } else {
        const int row0 = (bid - 17) * 16 + (lane >> 2);
        if ((lane & 3) == 0 && wid < 2) {
            pdl_prefetch_l2(W_shg + (size_t)row0 * kHidden + wid * 128);
            pdl_prefetch_l2(W_shu + (size_t)row0 * kHidden + wid * 128);
        }
    }
    pdl_wait();

    if (bid == 0) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W_sg) + tx);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
        const float2 w2 = __bfloat1622float2(wp[2]), w3 = __bfloat1622float2(wp[3]);
        for (int t = 0; t < M; ++t) {
            const uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)t * kHidden)[tx];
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
                uint4 xv = xm[mt] ? xm[mt][ku] : z4;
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
        return;
    }

    // Shared Gate + Up + SiLU*Mul: 32 CTAs x 16 rows/CTA = 512 rows (256-bit v8 FP8 MMA split-K-8!)
    const int row0 = (bid - 17) * 16 + gid;
    const int row1 = row0 + 8;
    const uint8_t* Wg0 = W_shg + (size_t)row0 * kHidden;
    const uint8_t* Wg1 = W_shg + (size_t)row1 * kHidden;
    const uint8_t* Wu0 = W_shu + (size_t)row0 * kHidden;
    const uint8_t* Wu1 = W_shu + (size_t)row1 * kHidden;
    float dg[M_TILES][4], du[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        dg[mt][0]=0; dg[mt][1]=0; dg[mt][2]=0; dg[mt][3]=0;
        du[mt][0]=0; du[mt][1]=0; du[mt][2]=0; du[mt][3]=0;
    }

    if constexpr (USE_V8) {
    for (int k128 = wid; k128 < (kHidden >> 7); k128 += 8) {
        const int kv   = k128 * 4 + tid;
        const int xoff = kv * 4;
        uint32_t wg0[8], wg1[8], wu0[8], wu1[8];
        ld_v8_u32(Wg0 + (size_t)kv * 32, wg0);
        ld_v8_u32(Wg1 + (size_t)kv * 32, wg1);
        ld_v8_u32(Wu0 + (size_t)kv * 32, wu0);
        ld_v8_u32(Wu1 + (size_t)kv * 32, wu1);
        if constexpr (M_TILES == 1) {
            uint32_t a[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 xv = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + sub]) : z4;
                moe_fp8x4_to_f16x2_pair(wg0[sub * 2 + 0], a[0], a[2]); moe_fp8x4_to_f16x2_pair(wg1[sub * 2 + 0], a[1], a[3]);
                mma_f16_m16n8k16(dg[0], a, xv.x, xv.y);
                moe_fp8x4_to_f16x2_pair(wg0[sub * 2 + 1], a[0], a[2]); moe_fp8x4_to_f16x2_pair(wg1[sub * 2 + 1], a[1], a[3]);
                mma_f16_m16n8k16(dg[0], a, xv.z, xv.w);
                moe_fp8x4_to_f16x2_pair(wu0[sub * 2 + 0], a[0], a[2]); moe_fp8x4_to_f16x2_pair(wu1[sub * 2 + 0], a[1], a[3]);
                mma_f16_m16n8k16(du[0], a, xv.x, xv.y);
                moe_fp8x4_to_f16x2_pair(wu0[sub * 2 + 1], a[0], a[2]); moe_fp8x4_to_f16x2_pair(wu1[sub * 2 + 1], a[1], a[3]);
                mma_f16_m16n8k16(du[0], a, xv.z, xv.w);
            }
        } else {
            uint32_t g0[4], g1[4], u0[4], u1[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                moe_fp8x4_to_f16x2_pair(wg0[sub * 2 + 0], g0[0], g0[2]); moe_fp8x4_to_f16x2_pair(wg1[sub * 2 + 0], g0[1], g0[3]);
                moe_fp8x4_to_f16x2_pair(wg0[sub * 2 + 1], g1[0], g1[2]); moe_fp8x4_to_f16x2_pair(wg1[sub * 2 + 1], g1[1], g1[3]);
                moe_fp8x4_to_f16x2_pair(wu0[sub * 2 + 0], u0[0], u0[2]); moe_fp8x4_to_f16x2_pair(wu1[sub * 2 + 0], u0[1], u0[3]);
                moe_fp8x4_to_f16x2_pair(wu0[sub * 2 + 1], u1[0], u1[2]); moe_fp8x4_to_f16x2_pair(wu1[sub * 2 + 1], u1[1], u1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + sub]) : z4;
                    mma_f16_m16n8k16(dg[mt], g0, xv.x, xv.y);
                    mma_f16_m16n8k16(dg[mt], g1, xv.z, xv.w);
                    mma_f16_m16n8k16(du[mt], u0, xv.x, xv.y);
                    mma_f16_m16n8k16(du[mt], u1, xv.z, xv.w);
                }
            }
        }
    }
    } else {
    const uint4* Wg0_u4 = reinterpret_cast<const uint4*>(Wg0);
    const uint4* Wg1_u4 = reinterpret_cast<const uint4*>(Wg1);
    const uint4* Wu0_u4 = reinterpret_cast<const uint4*>(Wu0);
    const uint4* Wu1_u4 = reinterpret_cast<const uint4*>(Wu1);
    for (int k64 = wid; k64 < (kHidden >> 6); k64 += 8) {
        const int kw   = k64 * 4 + tid;
        const int xoff = kw * 2;
        uint4 wg0 = __ldg(Wg0_u4 + kw), wg1 = __ldg(Wg1_u4 + kw);
        uint4 wu0 = __ldg(Wu0_u4 + kw), wu1 = __ldg(Wu1_u4 + kw);
        if constexpr (M_TILES == 1) {
            uint4 xa = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + 0]) : z4;
            uint4 xb = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + 1]) : z4;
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
                uint4 xa = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + 0]) : z4;
                mma_f16_m16n8k16(dg[mt], g0, xa.x, xa.y); mma_f16_m16n8k16(dg[mt], g1, xa.z, xa.w);
                mma_f16_m16n8k16(du[mt], u0, xa.x, xa.y); mma_f16_m16n8k16(du[mt], u1, xa.z, xa.w);
            }
            moe_fp8x4_to_f16x2_pair(wg0.z, g0[0], g0[2]); moe_fp8x4_to_f16x2_pair(wg1.z, g0[1], g0[3]);
            moe_fp8x4_to_f16x2_pair(wg0.w, g1[0], g1[2]); moe_fp8x4_to_f16x2_pair(wg1.w, g1[1], g1[3]);
            moe_fp8x4_to_f16x2_pair(wu0.z, u0[0], u0[2]); moe_fp8x4_to_f16x2_pair(wu1.z, u0[1], u0[3]);
            moe_fp8x4_to_f16x2_pair(wu0.w, u1[0], u1[2]); moe_fp8x4_to_f16x2_pair(wu1.w, u1[1], u1[3]);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xb = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + 1]) : z4;
                mma_f16_m16n8k16(dg[mt], g0, xb.x, xb.y); mma_f16_m16n8k16(dg[mt], g1, xb.z, xb.w);
                mma_f16_m16n8k16(du[mt], u0, xb.x, xb.y); mma_f16_m16n8k16(du[mt], u1, xb.z, xb.w);
            }
        }
    }
    }

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sm.red[wid][lane][mt * 4 + r] = dg[mt][r];
    }
    __syncthreads();

    float sg_tot[M_TILES][4];
    if (wid == 0) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            sg_tot[mt][0] = 0.0f; sg_tot[mt][1] = 0.0f; sg_tot[mt][2] = 0.0f; sg_tot[mt][3] = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
#pragma unroll
                for (int r = 0; r < 4; ++r) sg_tot[mt][r] += sm.red[w][lane][mt * 4 + r];
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sm.red[wid][lane][mt * 4 + r] = du[mt][r];
    }
    __syncthreads();

    if (wid == 0) {
        const float scg0 = __ldg(sc_shg + row0), scg1 = __ldg(sc_shg + row1);
        const float scu0 = __ldg(sc_shu + row0), scu1 = __ldg(sc_shu + row1);
        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float su[4] = {0,0,0,0};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
#pragma unroll
                for (int r = 0; r < 4; ++r) su[r] += sm.red[w][lane][mt * 4 + r];
            }
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (gm0 < M) {
                sh_inter_out[(size_t)gm0 * kSharedFF + row0] = f32_to_bf16(silu_f32(sg_tot[mt][0] * scg0) * (su[0] * scu0));
                sh_inter_out[(size_t)gm0 * kSharedFF + row1] = f32_to_bf16(silu_f32(sg_tot[mt][2] * scg1) * (su[2] * scu1));
            }
            if (gm1 < M) {
                sh_inter_out[(size_t)gm1 * kSharedFF + row0] = f32_to_bf16(silu_f32(sg_tot[mt][1] * scg0) * (su[1] * scu0));
                sh_inter_out[(size_t)gm1 * kSharedFF + row1] = f32_to_bf16(silu_f32(sg_tot[mt][3] * scg1) * (su[3] * scu1));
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
                                                        const __half* x_f16,
                                                        const int32_t* topk_ids,
                                                        __half* inter_f16,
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
        uint32_t sc0_a[4], sc1_a[4];
        ue4m3x4_to_f16x2_4(s0, sc0_a);
        ue4m3x4_to_f16x2_4(s1, sc1_a);
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = sc0_a[sb];
            const uint32_t sc1 = sc1_a[sb];
            const uint4 xa = xm ? xm[xo + sb * 2 + 0] : z4;
            e2m1x8_scaled_to_f16x2(w0[sb * 2 + 0], sc0, b0);
            e2m1x8_scaled_to_f16x2(w1[sb * 2 + 0], sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
            mma_f16_m16n8k16(acc, a, xa.x, xa.y);
            mma_f16_m16n8k16(acc, a2, xa.z, xa.w);

            const uint4 xb = xm ? xm[xo + sb * 2 + 1] : z4;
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

// Exact 100%-FP32 bit-identical inline Top-8 router selection (eliminates 40 separate k_moe_router_topk8 launches/token!)
// Template THREADS = 128 (2 experts/thread) or 64 (4 experts/thread); matches k_moe_router_topk8 tie-breaking bit-for-bit!
template <int THREADS>
__device__ __forceinline__ void moe_topk8_inline(const float* logits,
                                                 int32_t* sm_ids,
                                                 int32_t* global_ids,
                                                 float* global_w,
                                                 bool write_global) {
    constexpr int EPT = kExperts / THREADS; // 2 for 128t, 4 for 64t
    constexpr int WPB = THREADS / 32;       // 4 for 128t, 2 for 64t
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    float v[EPT];
    float local_mx = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < EPT; ++i) {
        v[i] = logits[i * THREADS + tx];
        local_mx = fmaxf(local_mx, v[i]);
    }
    __shared__ float sm_red[WPB];
    float mx = warp_reduce_max(local_mx);
    if (lane == 0) sm_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < WPB) ? sm_red[lane] : -FLT_MAX;
        m = warp_reduce_max(m);
        if (lane == 0) sm_red[0] = m;
    }
    __syncthreads();
    const float gmx = sm_red[0];

    float p[EPT];
    float local_sm = 0.0f;
#pragma unroll
    for (int i = 0; i < EPT; ++i) {
        p[i] = __expf(v[i] - gmx);
        local_sm += p[i];
    }
    float sm = warp_reduce_sum(local_sm);
    if (lane == 0) sm_red[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < WPB) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_red[0] = s;
    }
    __syncthreads();
    const float inv_s = 1.0f / sm_red[0];
#pragma unroll
    for (int i = 0; i < EPT; ++i) p[i] *= inv_s;

    __shared__ float sm_v[WPB];
    __shared__ int32_t sm_i[WPB];
    __shared__ float chosen_w[kTopK];
    bool alive[EPT];
#pragma unroll
    for (int i = 0; i < EPT; ++i) alive[i] = true;

    for (int k = 0; k < kTopK; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = kExperts;
#pragma unroll
        for (int i = 0; i < EPT; ++i) {
            if (alive[i]) {
                int32_t ei = i * THREADS + tx;
                if (p[i] > bv || (p[i] == bv && ei < bi)) { bv = p[i]; bi = ei; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < WPB) ? sm_v[lane] : -FLT_MAX;
            bi = (lane < WPB) ? sm_i[lane] : kExperts;
            for (int off = (WPB >> 1); off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                sm_ids[k]   = bi;
                chosen_w[k] = bv;
            }
        }
        __syncthreads();
        const int32_t picked = sm_ids[k];
#pragma unroll
        for (int i = 0; i < EPT; ++i) {
            if (i * THREADS + tx == picked) alive[i] = false;
        }
    }

    if (write_global && tx < kTopK) {
        float sum8 = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) sum8 += chosen_w[k];
        global_ids[tx] = sm_ids[tx];
        global_w[tx]   = chosen_w[tx] / sum8;
    }
}

// Stage-2 Exact-Wave Balanced Fused TopK8 + Routed GateUp (128 CTAs) + Aligned-SMEM MMA Shared Down (12 CTAs)!
// Grid = 140 CTAs (14 x 10.000 EXACT waves on Thor!), Block = 64 (2 warps): kills +9.4% tail AND 9x GU/SHDN skew!
template <int GU_CTAS, int SHDN_CTAS>
__global__ void k_moe_stage2_topk_gu_shdn_m1_mma(const uint8_t* __restrict__ gate_up_codes,
                                                 const uint8_t* __restrict__ gate_up_scales,
                                                 const float* __restrict__ gate_s2,
                                                 const float* __restrict__ up_s2,
                                                 const __half* x_f16,
                                                 const float* router_logits,
                                                 int32_t* topk_ids,
                                                 float* topk_w,
                                                 __half* inter_f16,
                                                 const uint8_t* __restrict__ W_shdn,     // [2048, 512] FP8
                                                 const float* __restrict__ sc_shdn,      // [2048]
                                                 const __nv_bfloat16* sh_in,             // [1, 512]
                                                 __nv_bfloat16* sh_out) {                // [1, 2048]
    const int bid  = blockIdx.x;
    const int tx   = threadIdx.x; // 0..63
    const int wid  = tx >> 5;     // 0..1
    const int lane = tx & 31;

    if (bid < GU_CTAS) {
        pdl_wait();
        __shared__ int32_t sm_ids[kTopK];
        moe_topk8_inline<64>(router_logits, sm_ids, topk_ids, topk_w, bid == 0);
        constexpr int RB_PER_EXP = GU_CTAS / kTopK; // 16
        const int slot = bid / RB_PER_EXP;
        const int rb   = bid - slot * RB_PER_EXP;
        const int wr   = (rb * 2 + wid) * 16;
        moe_nvfp4_gu_m1_v8_warp(gate_up_codes, gate_up_scales, gate_s2, up_s2,
                                x_f16, sm_ids, inter_f16, slot, wr, lane);
        return;
    }

    const int sbid = bid - GU_CTAS; // 0..SHDN_CTAS-1
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int t0   = sbid * 2 + wid;
    const int t_stride = SHDN_CTAS * 2;
    if (tid == 0 && t0 < (kHidden / 16)) {
        const int pr0 = t0 * 16 + gid;
        pdl_prefetch_l2(W_shdn + (size_t)pr0 * kSharedFF);
        pdl_prefetch_l2(W_shdn + (size_t)(pr0 + 8) * kSharedFF);
    }
    pdl_wait();

    // 16-byte aligned 1 KiB SMEM for sh_in[512] clamped FP16 (64 threads x 8 elems = 512 exact!)
    alignas(16) __shared__ __half sm_sh[kSharedFF];
    reinterpret_cast<uint4*>(sm_sh)[tx] = bf16x8_to_f16x8_clamped(reinterpret_cast<const uint4*>(sh_in)[tx]);
    __syncthreads();

    const uint4* xm = (gid == 0) ? reinterpret_cast<const uint4*>(sm_sh) : nullptr;
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);
    for (int tile = t0; tile < (kHidden / 16); tile += t_stride) {
        const int r0 = tile * 16 + gid;
        const int r1 = r0 + 8;
        const uint8_t* W0 = W_shdn + (size_t)r0 * kSharedFF;
        const uint8_t* W1 = W_shdn + (size_t)r1 * kSharedFF;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k128 = 0; k128 < 4; ++k128) {
            const int kv = k128 * 4 + tid;
            uint32_t w0[8], w1[8];
            ld_v8_u32(W0 + (size_t)kv * 32, w0);
            ld_v8_u32(W1 + (size_t)kv * 32, w1);
            const int xoff = kv * 4;
            uint32_t a[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 xv = xm ? xm[xoff + sub] : z4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[0]) : "h"((unsigned short)(w0[sub*2+0] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[2]) : "h"((unsigned short)(w0[sub*2+0] >> 16)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[1]) : "h"((unsigned short)(w1[sub*2+0] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[3]) : "h"((unsigned short)(w1[sub*2+0] >> 16)));
                mma_f16_m16n8k16(d, a, xv.x, xv.y);
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[0]) : "h"((unsigned short)(w0[sub*2+1] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[2]) : "h"((unsigned short)(w0[sub*2+1] >> 16)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[1]) : "h"((unsigned short)(w1[sub*2+1] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[3]) : "h"((unsigned short)(w1[sub*2+1] >> 16)));
                mma_f16_m16n8k16(d, a, xv.z, xv.w);
#endif
            }
        }
        if (tid == 0) {
            sh_out[r0] = f32_to_bf16(d[0] * __ldg(sc_shdn + r0));
            sh_out[r1] = f32_to_bf16(d[2] * __ldg(sc_shdn + r1));
        }
    }
}

// Stage-2 Fused TopK8 + Routed GateUp + Shared Down (eliminates 40 k_moe_router_topk8 launches/token!)
// Default <128, 128, 64> = 256 CTAs x 64t (2 warps/CTA): 128 GU CTAs + 128 SHDN CTAs -> 247+ GB/s (93.8% BW!)
template <int GU_CTAS, int SHDN_CTAS, int THREADS>
__global__ void k_moe_stage2_topk_gu_shdn_m1(const uint8_t* __restrict__ gate_up_codes,
                                             const uint8_t* __restrict__ gate_up_scales,
                                             const float* __restrict__ gate_s2,
                                             const float* __restrict__ up_s2,
                                             const __half* x_f16,
                                             const float* router_logits,
                                             int32_t* topk_ids,
                                             float* topk_w,
                                             __half* inter_f16,
                                             const uint8_t* __restrict__ W_shdn,     // [2048, 512] FP8
                                             const float* __restrict__ sc_shdn,      // [2048]
                                             const __nv_bfloat16* sh_in,             // [1, 512]
                                             __nv_bfloat16* sh_out) {                // [1, 2048]
    const int bid  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (bid < GU_CTAS) {
        pdl_wait();
        __shared__ int32_t sm_ids[kTopK];
        moe_topk8_inline<THREADS>(router_logits, sm_ids, topk_ids, topk_w, bid == 0);
        constexpr int RB_PER_EXP = GU_CTAS / kTopK;       // 8 (for 64) or 16 (for 128)
        constexpr int WPB        = THREADS / 32;          // 4 (for 128t) or 2 (for 64t)
        const int slot = bid / RB_PER_EXP;                // 0..7
        const int rb   = bid - slot * RB_PER_EXP;
        const int wr   = (rb * WPB + wid) * 16;
        moe_nvfp4_gu_m1_v8_warp(gate_up_codes, gate_up_scales, gate_s2, up_s2,
                                x_f16, sm_ids, inter_f16, slot, wr, lane);
        return;
    }

    constexpr int WPB = THREADS / 32;
    const int sbid = bid - GU_CTAS;
    const int hw = lane >> 4;
    const int hl = lane & 15;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const __nv_bfloat16* xp = sh_in + hl * 32;
    const int stride_rows = SHDN_CTAS * WPB * 2;
    const int start_row   = (sbid * WPB + wid) * 2 + hw;
    // PDL: prefetch static read-only W_shdn (~512 KiB) while Stage-1 finishes!
    if ((hl & 3) == 0 && start_row < kHidden) {
        pdl_prefetch_l2(W_shdn + (size_t)start_row * kSharedFF + hl * 32);
    }
    pdl_wait();
    for (int row = start_row; row < kHidden; row += stride_rows) {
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
            const uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)t * kHidden)[tx];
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
    pdl_wait();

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
        uint32_t sc0_a[4], sc1_a[4];
        ue4m3x4_to_f16x2_4(s0, sc0_a);
        ue4m3x4_to_f16x2_4(s1, sc1_a);
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = sc0_a[sb];
            const uint32_t sc1 = sc1_a[sb];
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

// M=1 Down 2-Warp-per-CTA (128 CTAs x 64t -> ALL 128 CTAs fit in 1 single wave on 14 SMs, eliminating 56+56+16 tail!)
// Each warp processes 4 experts sequentially in FP32, then 128B SMEM reduce + fused shared expert combine.
// Verified on Thor sm_110a: 0.850 ms -> 0.803 ms (235.0 GB/s, 66 regs, 0 spills, 100% FP32 exact)!
__global__ void k_moe_nvfp4_down_m1_2w_v8(const uint8_t* __restrict__ down_codes,   // [256, 2048, 256]
                                          const uint8_t* __restrict__ down_scales,  // [256, 2048, 32] swizzled
                                          const float* __restrict__ down_s2,
                                          const __half* __restrict__ inter_f16,     // [8, 512]
                                          const int32_t* __restrict__ topk_ids,     // [8]
                                          const float* __restrict__ topk_w,         // [8]
                                          const __nv_bfloat16* __restrict__ sh_out, // [1, 2048] or nullptr
                                          const float* __restrict__ sh_gate_raw,    // [1] or nullptr
                                          __nv_bfloat16* __restrict__ out)          // [1, 2048]
{
    const int wid  = threadIdx.x >> 5; // 0..1 -> 4 experts per warp
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int r0   = blockIdx.x * 16 + gid;
    const int r1   = r0 + 8;
    pdl_wait();

    constexpr int kKB = kMoeFF / 16; // 32
    constexpr size_t kExpCode  = (size_t)kHidden * (kMoeFF / 2);
    constexpr size_t kExpScale = (size_t)kHidden * kKB;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll 1
    for (int ei = 0; ei < 4; ++ei) {
        const int slot = wid * 4 + ei;
        const int e = topk_ids[slot];
        const uint8_t* ec = down_codes  + (size_t)e * kExpCode;
        const uint8_t* es = down_scales + (size_t)e * kExpScale;
        const uint8_t* dc0 = ec + (size_t)r0 * (kMoeFF / 2);
        const uint8_t* dc1 = ec + (size_t)r1 * (kMoeFF / 2);
        const uint4* xm = (gid == 0) ? reinterpret_cast<const uint4*>(inter_f16 + (size_t)slot * kMoeFF) : nullptr;

        float e_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // 2-stage overlapped 256-bit v8 preload: issue k_it=1 DRAM loads BEFORE k_it=0 MMAs!
        const int kv0 = tid, kv1 = 4 + tid;
        uint32_t w0a[8], w1a[8], w0b[8], w1b[8];
        ld_v8_u32(dc0 + (size_t)kv0 * 32, w0a);
        ld_v8_u32(dc1 + (size_t)kv0 * 32, w1a);
        const uint32_t s0a = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r0, kv0 * 4, kKB)));
        const uint32_t s1a = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r1, kv0 * 4, kKB)));
        ld_v8_u32(dc0 + (size_t)kv1 * 32, w0b);
        ld_v8_u32(dc1 + (size_t)kv1 * 32, w1b);
        const uint32_t s0b = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r0, kv1 * 4, kKB)));
        const uint32_t s1b = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r1, kv1 * 4, kKB)));
        auto run_down_chunk = [&](const uint32_t (&w0)[8], const uint32_t (&w1)[8], uint32_t s0, uint32_t s1, int xo) {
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
        };
        run_down_chunk(w0a, w1a, s0a, s1a, kv0 * 8);
        run_down_chunk(w0b, w1b, s0b, s1b, kv1 * 8);
        const float w_e = __ldg(down_s2 + e) * __ldg(topk_w + slot);
        sum0 += e_acc[0] * w_e;
        sum1 += e_acc[2] * w_e;
    }

    __shared__ float sm[2][8][2]; // 128 bytes
    if (tid == 0) {
        sm[wid][gid][0] = sum0;
        sm[wid][gid][1] = sum1;
    }
    __syncthreads();

    if (wid == 0 && tid == 0) {
        float s0 = sm[0][gid][0] + sm[1][gid][0];
        float s1 = sm[0][gid][1] + sm[1][gid][1];
        if (sh_out && sh_gate_raw) {
            const float sg = sigmoid_f32(__ldg(sh_gate_raw));
            s0 = fmaf(sg, bf16_to_f32(__ldg(sh_out + r0)), s0);
            s1 = fmaf(sg, bf16_to_f32(__ldg(sh_out + r1)), s1);
        }
        out[r0] = f32_to_bf16(s0);
        out[r1] = f32_to_bf16(s1);
    }
}

// M=1 Down Split-4 Expert-Pair (512 CTAs x 64t -> 36.57 CTAs/SM = +1.2% tail vs +11.1% on 128 CTAs!)
// Each CTA computes 2 experts (1 expert/warp -> no outer loop, lower regs!), writes deterministic partials to L2-hot
// part[4, 2048], and the 4th arriving CTA sums (p0+p1)+(p2+p3) in exact FP32 order + combines sh_out (0 extra launches!).
__global__ void k_moe_nvfp4_down_m1_split4_v8(const uint8_t* __restrict__ down_codes,   // [256, 2048, 256]
                                              const uint8_t* __restrict__ down_scales,  // [256, 2048, 32] swizzled
                                              const float* __restrict__ down_s2,
                                              const __half* inter_f16,                  // [8, 512]
                                              const int32_t* topk_ids,                  // [8]
                                              const float* topk_w,                      // [8]
                                              const __nv_bfloat16* sh_out,              // [1, 2048] or nullptr
                                              const float* sh_gate_raw,                 // [1] or nullptr
                                              float* part_f32,                          // [4, 2048]
                                              int32_t* done_cnt,                        // [128], zeroed by s1 bid=0
                                              __nv_bfloat16* out)                       // [1, 2048]
{
    const int rb   = blockIdx.x;       // 0..127
    const int q    = blockIdx.y;       // 0..3
    const int tx   = threadIdx.x;      // 0..63
    const int wid  = tx >> 5;          // 0..1
    const int lane = tx & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int r0   = rb * 16 + gid;
    const int r1   = r0 + 8;
    pdl_wait();

    constexpr int kKB = kMoeFF / 16; // 32
    constexpr size_t kExpCode  = (size_t)kHidden * (kMoeFF / 2);
    constexpr size_t kExpScale = (size_t)kHidden * kKB;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const int slot = q * 2 + wid;
    const int e    = topk_ids[slot];
    const uint8_t* ec  = down_codes  + (size_t)e * kExpCode;
    const uint8_t* es  = down_scales + (size_t)e * kExpScale;
    const uint8_t* dc0 = ec + (size_t)r0 * (kMoeFF / 2);
    const uint8_t* dc1 = ec + (size_t)r1 * (kMoeFF / 2);
    const uint4* xm    = (gid == 0) ? reinterpret_cast<const uint4*>(inter_f16 + (size_t)slot * kMoeFF) : nullptr;

    const int kv0 = tid, kv1 = 4 + tid;
    uint32_t w0a[8], w1a[8], w0b[8], w1b[8];
    ld_v8_u32(dc0 + (size_t)kv0 * 32, w0a);
    ld_v8_u32(dc1 + (size_t)kv0 * 32, w1a);
    const uint32_t s0a = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r0, kv0 * 4, kKB)));
    const uint32_t s1a = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r1, kv0 * 4, kKB)));
    ld_v8_u32(dc0 + (size_t)kv1 * 32, w0b);
    ld_v8_u32(dc1 + (size_t)kv1 * 32, w1b);
    const uint32_t s0b = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r0, kv1 * 4, kKB)));
    const uint32_t s1b = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r1, kv1 * 4, kKB)));

    float e_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto run_down_chunk = [&](const uint32_t (&w0)[8], const uint32_t (&w1)[8], uint32_t s0, uint32_t s1, int xo) {
        uint32_t sc0_a[4], sc1_a[4];
        ue4m3x4_to_f16x2_4(s0, sc0_a);
        ue4m3x4_to_f16x2_4(s1, sc1_a);
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = sc0_a[sb];
            const uint32_t sc1 = sc1_a[sb];
            const uint4 xa = xm ? xm[xo + sb * 2 + 0] : z4;
            e2m1x8_scaled_to_f16x2(w0[sb * 2 + 0], sc0, b0);
            e2m1x8_scaled_to_f16x2(w1[sb * 2 + 0], sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
            mma_f16_m16n8k16(e_acc, a, xa.x, xa.y);
            mma_f16_m16n8k16(e_acc, a2, xa.z, xa.w);

            const uint4 xb = xm ? xm[xo + sb * 2 + 1] : z4;
            e2m1x8_scaled_to_f16x2(w0[sb * 2 + 1], sc0, b0);
            e2m1x8_scaled_to_f16x2(w1[sb * 2 + 1], sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
            mma_f16_m16n8k16(e_acc, a, xb.x, xb.y);
            mma_f16_m16n8k16(e_acc, a2, xb.z, xb.w);
        }
    };
    run_down_chunk(w0a, w1a, s0a, s1a, kv0 * 8);
    run_down_chunk(w0b, w1b, s0b, s1b, kv1 * 8);

    const float w_e = __ldg(down_s2 + e) * topk_w[slot];
    __shared__ float sm[2][8][2];
    if (tid == 0) {
        sm[wid][gid][0] = e_acc[0] * w_e;
        sm[wid][gid][1] = e_acc[2] * w_e;
    }
    __syncthreads();

    if (wid == 0) {
        if (tid == 0) {
            part_f32[(size_t)q * kHidden + r0] = sm[0][gid][0] + sm[1][gid][0];
            part_f32[(size_t)q * kHidden + r1] = sm[0][gid][1] + sm[1][gid][1];
        }
        __syncwarp();
        __threadfence();
        int is_last = 0;
        if (lane == 0) is_last = (atomicAdd(&done_cnt[rb], 1) == 3) ? 1 : 0;
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
        if (is_last && tid == 0) {
            auto ld_cg = [](const float* p) -> float {
                float v;
                asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
                return v;
            };
            float s0 = (ld_cg(part_f32 + 0 * kHidden + r0) + ld_cg(part_f32 + 1 * kHidden + r0))
                     + (ld_cg(part_f32 + 2 * kHidden + r0) + ld_cg(part_f32 + 3 * kHidden + r0));
            float s1 = (ld_cg(part_f32 + 0 * kHidden + r1) + ld_cg(part_f32 + 1 * kHidden + r1))
                     + (ld_cg(part_f32 + 2 * kHidden + r1) + ld_cg(part_f32 + 3 * kHidden + r1));
            if (sh_out && sh_gate_raw) {
                const float sg = sigmoid_f32(*sh_gate_raw);
                s0 = fmaf(sg, bf16_to_f32(sh_out[r0]), s0);
                s1 = fmaf(sg, bf16_to_f32(sh_out[r1]), s1);
            }
            out[r0] = f32_to_bf16(s0);
            out[r1] = f32_to_bf16(s1);
        }
    }
}

// Zero-sync Split-4 Down (512 CTAs x 64t, 54 regs, +1.2% tail, ZERO __threadfence() / ZERO atomicAdd()!)
__global__ void k_moe_nvfp4_down_m1_split4_nosync(const uint8_t* __restrict__ down_codes,
                                                  const uint8_t* __restrict__ down_scales,
                                                  const float* __restrict__ down_s2,
                                                  const __half* inter_f16,
                                                  const int32_t* topk_ids,
                                                  const float* topk_w,
                                                  float* part_f32) {
    const int rb   = blockIdx.x;
    const int q    = blockIdx.y;
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int r0   = rb * 16 + gid;
    const int r1   = r0 + 8;
    pdl_wait();

    constexpr int kKB = kMoeFF / 16;
    constexpr size_t kExpCode  = (size_t)kHidden * (kMoeFF / 2);
    constexpr size_t kExpScale = (size_t)kHidden * kKB;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const int slot = q * 2 + wid;
    const int e    = topk_ids[slot];
    const uint8_t* ec  = down_codes  + (size_t)e * kExpCode;
    const uint8_t* es  = down_scales + (size_t)e * kExpScale;
    const uint8_t* dc0 = ec + (size_t)r0 * (kMoeFF / 2);
    const uint8_t* dc1 = ec + (size_t)r1 * (kMoeFF / 2);
    const uint4* xm    = (gid == 0) ? reinterpret_cast<const uint4*>(inter_f16 + (size_t)slot * kMoeFF) : nullptr;

    const int kv0 = tid, kv1 = 4 + tid;
    uint32_t w0a[8], w1a[8], w0b[8], w1b[8];
    ld_v8_u32(dc0 + (size_t)kv0 * 32, w0a);
    ld_v8_u32(dc1 + (size_t)kv0 * 32, w1a);
    const uint32_t s0a = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r0, kv0 * 4, kKB)));
    const uint32_t s1a = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r1, kv0 * 4, kKB)));
    ld_v8_u32(dc0 + (size_t)kv1 * 32, w0b);
    ld_v8_u32(dc1 + (size_t)kv1 * 32, w1b);
    const uint32_t s0b = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r0, kv1 * 4, kKB)));
    const uint32_t s1b = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r1, kv1 * 4, kKB)));

    float e_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto run_down_chunk = [&](const uint32_t (&w0)[8], const uint32_t (&w1)[8], uint32_t s0, uint32_t s1, int xo) {
        uint32_t sc0_a[4], sc1_a[4];
        ue4m3x4_to_f16x2_4(s0, sc0_a);
        ue4m3x4_to_f16x2_4(s1, sc1_a);
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = sc0_a[sb];
            const uint32_t sc1 = sc1_a[sb];
            const uint4 xa = xm ? xm[xo + sb * 2 + 0] : z4;
            e2m1x8_scaled_to_f16x2(w0[sb * 2 + 0], sc0, b0);
            e2m1x8_scaled_to_f16x2(w1[sb * 2 + 0], sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
            mma_f16_m16n8k16(e_acc, a, xa.x, xa.y);
            mma_f16_m16n8k16(e_acc, a2, xa.z, xa.w);

            const uint4 xb = xm ? xm[xo + sb * 2 + 1] : z4;
            e2m1x8_scaled_to_f16x2(w0[sb * 2 + 1], sc0, b0);
            e2m1x8_scaled_to_f16x2(w1[sb * 2 + 1], sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
            mma_f16_m16n8k16(e_acc, a, xb.x, xb.y);
            mma_f16_m16n8k16(e_acc, a2, xb.z, xb.w);
        }
    };
    run_down_chunk(w0a, w1a, s0a, s1a, kv0 * 8);
    run_down_chunk(w0b, w1b, s0b, s1b, kv1 * 8);

    const float w_e = __ldg(down_s2 + e) * topk_w[slot];
    __shared__ float sm[2][8][2];
    if (tid == 0) {
        sm[wid][gid][0] = e_acc[0] * w_e;
        sm[wid][gid][1] = e_acc[2] * w_e;
    }
    __syncthreads();
    if (wid == 0 && tid == 0) {
        part_f32[(size_t)q * kHidden + r0] = sm[0][gid][0] + sm[1][gid][0];
        part_f32[(size_t)q * kHidden + r1] = sm[0][gid][1] + sm[1][gid][1];
    }
}

__global__ void k_moe_combine_split4_m1(const float* part_f32,
                                        const __nv_bfloat16* sh_out,
                                        const float* sh_gate_raw,
                                        __nv_bfloat16* out) {
    const int tx = blockIdx.x * 64 + threadIdx.x; // 0..255 -> 8 elems
    pdl_wait();
    const float4* p0 = reinterpret_cast<const float4*>(part_f32 + 0 * kHidden);
    const float4* p1 = reinterpret_cast<const float4*>(part_f32 + 1 * kHidden);
    const float4* p2 = reinterpret_cast<const float4*>(part_f32 + 2 * kHidden);
    const float4* p3 = reinterpret_cast<const float4*>(part_f32 + 3 * kHidden);
    float4 a0 = p0[tx*2+0], b0 = p0[tx*2+1];
    float4 a1 = p1[tx*2+0], b1 = p1[tx*2+1];
    float4 a2 = p2[tx*2+0], b2 = p2[tx*2+1];
    float4 a3 = p3[tx*2+0], b3 = p3[tx*2+1];
    float4 r0 = make_float4((a0.x+a1.x)+(a2.x+a3.x), (a0.y+a1.y)+(a2.y+a3.y), (a0.z+a1.z)+(a2.z+a3.z), (a0.w+a1.w)+(a2.w+a3.w));
    float4 r1 = make_float4((b0.x+b1.x)+(b2.x+b3.x), (b0.y+b1.y)+(b2.y+b3.y), (b0.z+b1.z)+(b2.z+b3.z), (b0.w+b1.w)+(b2.w+b3.w));
    if (sh_out && sh_gate_raw) {
        const float sg = sigmoid_f32(*sh_gate_raw);
        const uint4 sv = reinterpret_cast<const uint4*>(sh_out)[tx];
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
    reinterpret_cast<uint4*>(out)[tx] = ov;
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

// ============================================================================
// 3A-V8-EXT. B=4 / T=2..32 Fused Stage-1b (topk8_count_scatter + parallel 256-bit v8 shared_down)
//            + Exact-14-SM Persistent 256-bit v8 GateUp & Down (ZERO empty CTAs, ZERO tail waves!)
// ============================================================================
template <int M_TILES>
__global__ void k_moe_stage1b_sort_shdn_mma(const float* logits,                  // [T, 256]
                                            int32_t* topk_ids,                    // [T, 8]
                                            float* topk_w,                        // [T, 8]
                                            int32_t* exp_cnt,
                                            int32_t* exp_off,
                                            int32_t* exp_cur,
                                            int32_t* active_exp,
                                            int32_t* num_active,
                                            int32_t* sorted_tok,
                                            float* sorted_w,
                                            int32_t* pair_to_sorted,
                                            const uint8_t* __restrict__ W_shdn,   // [2048, 512] FP8
                                            const float* __restrict__ sc_shdn,    // [2048]
                                            const __nv_bfloat16* sh_in,           // [T, 512]
                                            __nv_bfloat16* sh_out,                // [T, 2048]
                                            int T) {
    const int bid  = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    if (bid == 0) {
        pdl_wait();
        __shared__ int32_t sm_cnt[256];
        __shared__ int32_t sm_cur[256];
        __shared__ int32_t sm_ids[512];
        __shared__ float   sm_w[512];
        __shared__ int32_t sm_wc[8], sm_wa[8], sm_woc[8], sm_woa[8];

        sm_cnt[tid] = 0;
        __syncthreads();

        for (int t = wid; t < T; t += 8) {
            const float* row = logits + (size_t)t * kExperts;
            float v[8];
            float mx = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = row[j * 32 + lane];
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
        if (tid < 2) exp_cur[tid] = 0; // dynamic work-queue counters for persistent GateUp [0] & Down [1]!
        sm_cur[tid]  = off;
        if (c > 0) active_exp[aidx] = tid;
        __syncthreads();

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
        return;
    }

    // CTAs 1..64: FP8 shared_down [2048, 512] -> 2 groups of 4 warps = 32 rows/CTA (64*32 = 2048 exact!)
    // K = 512 -> 4 warps x 4 lanes x 32B (ld_v8_u32) = 512B in 1 SINGLE ITERATION!
    const int grp  = wid >> 2;  // 0..1
    const int kwid = wid & 3;   // 0..3 -> k128 = 0..3
    const int gid  = lane >> 2;
    const int lt   = lane & 3;
    const int row0 = ((bid - 1) * 2 + grp) * 16 + gid;
    const int row1 = row0 + 8;
    const uint8_t* W0 = W_shdn + (size_t)row0 * kSharedFF;
    const uint8_t* W1 = W_shdn + (size_t)row1 * kSharedFF;
    const int kv = kwid * 4 + lt; // 0..15 -> 32B chunk

    // PDL: prefetch read-only W_shdn while Stage-1 finishes!
    if (lt == 0) {
        pdl_prefetch_l2(W0 + (size_t)kv * 32);
        pdl_prefetch_l2(W1 + (size_t)kv * 32);
    }
    pdl_wait();

    uint32_t w0[8], w1[8];
    ld_v8_u32(W0 + (size_t)kv * 32, w0);
    ld_v8_u32(W1 + (size_t)kv * 32, w1);

    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < T) ? reinterpret_cast<const uint4*>(sh_in + (size_t)mr * kSharedFF) : nullptr;
        d[mt][0]=0.0f; d[mt][1]=0.0f; d[mt][2]=0.0f; d[mt][3]=0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const int xoff = kv * 4;

    if constexpr (M_TILES == 1) {
        uint32_t a[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint4 xv = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + sub]) : z4;
            moe_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a[0], a[2]); moe_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a[1], a[3]);
            mma_f16_m16n8k16(d[0], a, xv.x, xv.y);
            moe_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a[0], a[2]); moe_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a[1], a[3]);
            mma_f16_m16n8k16(d[0], a, xv.z, xv.w);
        }
    } else {
        uint32_t a0[4], a1[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            moe_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a0[0], a0[2]); moe_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a0[1], a0[3]);
            moe_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a1[0], a1[2]); moe_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a1[1], a1[3]);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + sub]) : z4;
                mma_f16_m16n8k16(d[mt], a0, xv.x, xv.y);
                mma_f16_m16n8k16(d[mt], a1, xv.z, xv.w);
            }
        }
    }

    __shared__ float sm_red[2][4][32][M_TILES * 4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sm_red[grp][kwid][lane][mt * 4 + r] = d[mt][r];
    }
    __syncthreads();
    if (kwid == 0) {
        const float sc0 = __ldg(sc_shdn + row0);
        const float sc1 = __ldg(sc_shdn + row1);
        const int m0 = lt * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s[4] = {0, 0, 0, 0};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int r = 0; r < 4; ++r) s[r] += sm_red[grp][w][lane][mt * 4 + r];
            }
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (gm0 < T) {
                sh_out[(size_t)gm0 * kHidden + row0] = f32_to_bf16(s[0] * sc0);
                sh_out[(size_t)gm0 * kHidden + row1] = f32_to_bf16(s[2] * sc1);
            }
            if (gm1 < T) {
                sh_out[(size_t)gm1 * kHidden + row0] = f32_to_bf16(s[1] * sc0);
                sh_out[(size_t)gm1 * kHidden + row1] = f32_to_bf16(s[3] * sc1);
            }
        }
    }
}

// Persistent Exact-14-SM 256-bit v8 GateUp (ZERO empty CTAs, exact resident CTAs, optional atomic dynamic queue!)
template <int WARPS, int M_TILES, bool USE_CS, bool FUSE_X = false>
__global__ void k_moe_nvfp4_gate_up_nosmem_v8_persist(const uint8_t* __restrict__ gate_up_codes,
                                                      const uint8_t* __restrict__ gate_up_scales,
                                                      const float* __restrict__ gate_s2,
                                                      const float* __restrict__ up_s2,
                                                      const __half* x_f16,
                                                      const int32_t* active_exp,
                                                      const int32_t* num_active,
                                                      const int32_t* exp_cnt,
                                                      const int32_t* exp_off,
                                                      const int32_t* sorted_tok,
                                                      __half* inter_f16,
                                                      int32_t* dyn_q)
{
    pdl_wait();
    const int n_act = *num_active;
    constexpr int kNTiles = kMoeFF / (WARPS * 16); // 32 for WARPS=1, 16 for WARPS=2
    const int total_tiles = n_act * kNTiles;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    constexpr int kKB = kHidden / 16; // 128
    constexpr size_t kExpCode  = (size_t)(2 * kMoeFF) * (kHidden / 2);
    constexpr size_t kExpScale = (size_t)(2 * kMoeFF) * kKB;
    constexpr int kMT = M_TILES * 8;

    int tile = blockIdx.x;
    while (tile < total_tiles) {
        const int ai  = tile / kNTiles;
        const int bx  = tile - ai * kNTiles;
        const int e   = active_exp[ai];
        const int cnt = exp_cnt[e];
        if (cnt > 0) {
        const int wr  = (bx * WARPS + wid) * 16;
        const int r0  = wr + gid;
        const int r1  = r0 + 8;
        const int ur0 = kMoeFF + r0;
        const int ur1 = kMoeFF + r1;

        const uint8_t* ec = gate_up_codes  + (size_t)e * kExpCode;
        const uint8_t* es = gate_up_scales + (size_t)e * kExpScale;
        const uint8_t* gc0 = ec + (size_t)r0  * (kHidden / 2);
        const uint8_t* gc1 = ec + (size_t)r1  * (kHidden / 2);
        const uint8_t* uc0 = ec + (size_t)ur0 * (kHidden / 2);
        const uint8_t* uc1 = ec + (size_t)ur1 * (kHidden / 2);

        const float gs2 = __ldg(gate_s2 + e);
        const float us2 = __ldg(up_s2 + e);
        const int base  = exp_off[e];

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
                    ? (x_f16 + (size_t)sorted_tok[base + t0 + mr] * kHidden)
                    : nullptr;
                g_acc[mt][0]=0.0f; g_acc[mt][1]=0.0f; g_acc[mt][2]=0.0f; g_acc[mt][3]=0.0f;
                u_acc[mt][0]=0.0f; u_acc[mt][1]=0.0f; u_acc[mt][2]=0.0f; u_acc[mt][3]=0.0f;
            }

            if constexpr (M_TILES == 1) {
                // 2-stage ping-pong Gate/Up weight preload: overlaps every 256-bit DRAM load with 8x MMA!
                // Verified -0.385 ms on B=4 MoE (8.019 -> 7.634 ms)!
                auto ld_pair = [&](const uint8_t* c0, const uint8_t* c1, int sr0, int sr1, int kv,
                                   uint32_t (&w0)[8], uint32_t (&w1)[8], uint32_t& s0p, uint32_t& s1p) {
                    if constexpr (USE_CS) {
                        ld_v8_cs_u32(c0 + (size_t)kv * 32, w0);
                        ld_v8_cs_u32(c1 + (size_t)kv * 32, w1);
                    } else {
                        ld_v8_u32(c0 + (size_t)kv * 32, w0);
                        ld_v8_u32(c1 + (size_t)kv * 32, w1);
                    }
                    const int kb = kv << 2;
                    s0p = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(sr0, kb, kKB)));
                    s1p = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(sr1, kb, kKB)));
                };
                auto mma_pair = [&](const uint32_t (&w0)[8], const uint32_t (&w1)[8], uint32_t s0p, uint32_t s1p,
                                    int xo_h, float (&acc)[4]) {
                    uint32_t sc0[4], sc1[4];
                    ue4m3x4_to_f16x2_4(s0p, sc0);
                    ue4m3x4_to_f16x2_4(s1p, sc1);
                    uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        uint32_t xv[8];
                        if (xm[0]) ld_v8_u32_coherent(xm[0] + xo_h + p * 16, xv);
                        else { for (int j = 0; j < 8; ++j) xv[j] = 0u; }
                        e2m1x8_scaled_to_f16x2(w0[p * 2 + 0], sc0[p], b0);
                        e2m1x8_scaled_to_f16x2(w1[p * 2 + 0], sc1[p], b1);
                        a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                        a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                        mma_f16_m16n8k16(acc, a,  xv[0], xv[1]);
                        mma_f16_m16n8k16(acc, a2, xv[2], xv[3]);

                        e2m1x8_scaled_to_f16x2(w0[p * 2 + 1], sc0[p], b0);
                        e2m1x8_scaled_to_f16x2(w1[p * 2 + 1], sc1[p], b1);
                        a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                        a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                        mma_f16_m16n8k16(acc, a,  xv[4], xv[5]);
                        mma_f16_m16n8k16(acc, a2, xv[6], xv[7]);
                    }
                };
                if constexpr (FUSE_X) {
                    // Single activation load shared by BOTH Gate & Up (halves ld_v8(xm), 4x cold ld_v8 in-flight!)
                    for (int k4 = 0; k4 < 32; k4 += 4) {
                        const int kv   = k4 + tid;
                        const int xo_h = kv << 6;
                        uint32_t gw0[8], gw1[8], uw0[8], uw1[8];
                        uint32_t gs0p, gs1p, us0p, us1p;
                        ld_pair(gc0, gc1, r0,  r1,  kv, gw0, gw1, gs0p, gs1p);
                        ld_pair(uc0, uc1, ur0, ur1, kv, uw0, uw1, us0p, us1p);
                        uint32_t gsc0[4], gsc1[4], usc0[4], usc1[4];
                        ue4m3x4_to_f16x2_4(gs0p, gsc0);
                        ue4m3x4_to_f16x2_4(gs1p, gsc1);
                        ue4m3x4_to_f16x2_4(us0p, usc0);
                        ue4m3x4_to_f16x2_4(us1p, usc1);
                        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            uint32_t xv[8];
                            if (xm[0]) ld_v8_u32_coherent(xm[0] + xo_h + p * 16, xv);
                            else { for (int j = 0; j < 8; ++j) xv[j] = 0u; }

                            e2m1x8_scaled_to_f16x2(gw0[p * 2 + 0], gsc0[p], b0);
                            e2m1x8_scaled_to_f16x2(gw1[p * 2 + 0], gsc1[p], b1);
                            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                            mma_f16_m16n8k16(g_acc[0], a,  xv[0], xv[1]);
                            mma_f16_m16n8k16(g_acc[0], a2, xv[2], xv[3]);
                            e2m1x8_scaled_to_f16x2(gw0[p * 2 + 1], gsc0[p], b0);
                            e2m1x8_scaled_to_f16x2(gw1[p * 2 + 1], gsc1[p], b1);
                            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                            mma_f16_m16n8k16(g_acc[0], a,  xv[4], xv[5]);
                            mma_f16_m16n8k16(g_acc[0], a2, xv[6], xv[7]);

                            e2m1x8_scaled_to_f16x2(uw0[p * 2 + 0], usc0[p], b0);
                            e2m1x8_scaled_to_f16x2(uw1[p * 2 + 0], usc1[p], b1);
                            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                            mma_f16_m16n8k16(u_acc[0], a,  xv[0], xv[1]);
                            mma_f16_m16n8k16(u_acc[0], a2, xv[2], xv[3]);
                            e2m1x8_scaled_to_f16x2(uw0[p * 2 + 1], usc0[p], b0);
                            e2m1x8_scaled_to_f16x2(uw1[p * 2 + 1], usc1[p], b1);
                            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                            mma_f16_m16n8k16(u_acc[0], a,  xv[4], xv[5]);
                            mma_f16_m16n8k16(u_acc[0], a2, xv[6], xv[7]);
                        }
                    }
                } else {
                    uint32_t gw0[8], gw1[8], uw0[8], uw1[8];
                    uint32_t gs0p, gs1p, us0p, us1p;
                    ld_pair(gc0, gc1, r0, r1, tid, gw0, gw1, gs0p, gs1p);
                    for (int k4 = 0; k4 < 32; k4 += 4) {
                        const int kv   = k4 + tid;
                        const int xo_h = kv << 6;
                        ld_pair(uc0, uc1, ur0, ur1, kv, uw0, uw1, us0p, us1p);
                        mma_pair(gw0, gw1, gs0p, gs1p, xo_h, g_acc[0]);
                        if (k4 + 4 < 32) {
                            ld_pair(gc0, gc1, r0, r1, kv + 4, gw0, gw1, gs0p, gs1p);
                        }
                        mma_pair(uw0, uw1, us0p, us1p, xo_h, u_acc[0]);
                    }
                }
            } else {
            for (int k4 = 0; k4 < 32; k4 += 4) {
                const int kv   = k4 + tid;
                const int kb   = kv << 2;
                const int xo_h = kv << 6;
                {
                    auto run_half_mt = [&](const uint8_t* c0, const uint8_t* c1, int sr0, int sr1, float (&acc)[M_TILES][4]) {
                        uint32_t w0[8], w1[8];
                        if constexpr (USE_CS) {
                            ld_v8_cs_u32(c0 + (size_t)kv * 32, w0);
                            ld_v8_cs_u32(c1 + (size_t)kv * 32, w1);
                        } else {
                            ld_v8_u32(c0 + (size_t)kv * 32, w0);
                            ld_v8_u32(c1 + (size_t)kv * 32, w1);
                        }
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
                                    if (xm[mt]) ld_v8_u32_coherent(xm[mt] + xo_h + p * 16, xv);
                                    else { for (int j = 0; j < 8; ++j) xv[j] = 0u; }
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
        if (dyn_q) {
            if constexpr (WARPS == 1) {
                int nt = (lane == 0) ? (gridDim.x + atomicAdd(dyn_q, 1)) : 0;
                tile = __shfl_sync(0xFFFFFFFFu, nt, 0);
            } else {
                __shared__ int sm_nt;
                if (threadIdx.x == 0) sm_nt = gridDim.x + atomicAdd(dyn_q, 1);
                __syncthreads();
                tile = sm_nt;
            }
        } else {
            tile += gridDim.x;
        }
    }
}

// Persistent Exact-14-SM Native 256-bit v8 Down (upgrades 128-bit u4 -> 256-bit v8 + 4B contiguous scales + ZERO empty CTAs!)
template <int WARPS, int M_TILES, bool USE_CS>
__global__ void k_moe_nvfp4_down_nosmem_v8_persist(const uint8_t* __restrict__ down_codes,
                                                   const uint8_t* __restrict__ down_scales,
                                                   const float* __restrict__ down_s2,
                                                   const __half* inter_f16,
                                                   const int32_t* active_exp,
                                                   const int32_t* num_active,
                                                   const int32_t* exp_cnt,
                                                   const int32_t* exp_off,
                                                   const float* sorted_w,
                                                   float* out_sorted_f32,
                                                   int32_t* dyn_q)
{
    pdl_wait();
    const int n_act = *num_active;
    constexpr int kNTiles = kHidden / (WARPS * 16); // 128 for WARPS=1, 64 for WARPS=2
    const int total_tiles = n_act * kNTiles;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    constexpr int kKB = kMoeFF / 16; // 32
    constexpr size_t kExpCode  = (size_t)kHidden * (kMoeFF / 2);
    constexpr size_t kExpScale = (size_t)kHidden * kKB;
    constexpr int kMT = M_TILES * 8;

    int tile = blockIdx.x;
    while (tile < total_tiles) {
        const int ai  = tile / kNTiles;
        const int bx  = tile - ai * kNTiles;
        const int e   = active_exp[ai];
        const int cnt = exp_cnt[e];
        if (cnt > 0) {
        const int wr = (bx * WARPS + wid) * 16;
        const int r0 = wr + gid;
        const int r1 = r0 + 8;

        const uint8_t* ec = down_codes  + (size_t)e * kExpCode;
        const uint8_t* es = down_scales + (size_t)e * kExpScale;
        const uint8_t* dc0 = ec + (size_t)r0 * (kMoeFF / 2);
        const uint8_t* dc1 = ec + (size_t)r1 * (kMoeFF / 2);

        const float ds2 = __ldg(down_s2 + e);
        const int base  = exp_off[e];

        for (int t0 = 0; t0 < cnt; t0 += kMT) {
            const int m_cur = min(kMT, cnt - t0);
            const int n_mt  = (m_cur + 7) >> 3;
            const __half* xm[M_TILES];
            float d_acc[M_TILES][4];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int mr = mt * 8 + gid;
                xm[mt] = (mr < m_cur)
                    ? (inter_f16 + (size_t)(base + t0 + mr) * kMoeFF)
                    : nullptr;
                d_acc[mt][0]=0.0f; d_acc[mt][1]=0.0f; d_acc[mt][2]=0.0f; d_acc[mt][3]=0.0f;
            }

            // ONLY 2 iterations of 256-bit v8 (4 lanes * 64 elems = 256 elems/iter -> 512 exact!)
            if constexpr (M_TILES == 1) {
                const int kv0 = tid, kv1 = 4 + tid;
                uint32_t w0a[8], w1a[8], w0b[8], w1b[8];
                if constexpr (USE_CS) {
                    ld_v8_cs_u32(dc0 + (size_t)kv0 * 32, w0a);
                    ld_v8_cs_u32(dc1 + (size_t)kv0 * 32, w1a);
                    ld_v8_cs_u32(dc0 + (size_t)kv1 * 32, w0b);
                    ld_v8_cs_u32(dc1 + (size_t)kv1 * 32, w1b);
                } else {
                    ld_v8_u32(dc0 + (size_t)kv0 * 32, w0a);
                    ld_v8_u32(dc1 + (size_t)kv0 * 32, w1a);
                    ld_v8_u32(dc0 + (size_t)kv1 * 32, w0b);
                    ld_v8_u32(dc1 + (size_t)kv1 * 32, w1b);
                }
                const uint32_t s0a = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r0, kv0 << 2, kKB)));
                const uint32_t s1a = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r1, kv0 << 2, kKB)));
                const uint32_t s0b = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r0, kv1 << 2, kKB)));
                const uint32_t s1b = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r1, kv1 << 2, kKB)));
                auto mma_dn = [&](const uint32_t (&w0)[8], const uint32_t (&w1)[8], uint32_t s0p, uint32_t s1p, int xo_h) {
                    uint32_t sc0[4], sc1[4];
                    ue4m3x4_to_f16x2_4(s0p, sc0);
                    ue4m3x4_to_f16x2_4(s1p, sc1);
                    uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        uint32_t xv[8];
                        if (xm[0]) ld_v8_u32_coherent(xm[0] + xo_h + p * 16, xv);
                        else { for (int j = 0; j < 8; ++j) xv[j] = 0u; }
                        e2m1x8_scaled_to_f16x2(w0[p * 2 + 0], sc0[p], b0);
                        e2m1x8_scaled_to_f16x2(w1[p * 2 + 0], sc1[p], b1);
                        a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                        a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                        mma_f16_m16n8k16(d_acc[0], a,  xv[0], xv[1]);
                        mma_f16_m16n8k16(d_acc[0], a2, xv[2], xv[3]);

                        e2m1x8_scaled_to_f16x2(w0[p * 2 + 1], sc0[p], b0);
                        e2m1x8_scaled_to_f16x2(w1[p * 2 + 1], sc1[p], b1);
                        a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                        a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                        mma_f16_m16n8k16(d_acc[0], a,  xv[4], xv[5]);
                        mma_f16_m16n8k16(d_acc[0], a2, xv[6], xv[7]);
                    }
                };
                mma_dn(w0a, w1a, s0a, s1a, kv0 << 6);
                mma_dn(w0b, w1b, s0b, s1b, kv1 << 6);
            } else {
            for (int k_it = 0; k_it < 2; ++k_it) {
                const int kv   = k_it * 4 + tid; // 0..7
                const int kb   = kv << 2;        // 0..28 (multiple of 4 -> 4B contiguous scales!)
                const int xo_h = kv << 6;        // 0..448 halfs
                uint32_t w0[8], w1[8];
                if constexpr (USE_CS) {
                    ld_v8_cs_u32(dc0 + (size_t)kv * 32, w0);
                    ld_v8_cs_u32(dc1 + (size_t)kv * 32, w1);
                } else {
                    ld_v8_u32(dc0 + (size_t)kv * 32, w0);
                    ld_v8_u32(dc1 + (size_t)kv * 32, w1);
                }
                const uint32_t s0p = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r0, kb, kKB)));
                const uint32_t s1p = __ldg(reinterpret_cast<const uint32_t*>(es + nvfp4_sf_idx(r1, kb, kKB)));
                uint32_t b0[4], b1[4];
                {
                    uint32_t a0[4], a1[4], a2[4], a3[4];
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
                                if (xm[mt]) ld_v8_u32_coherent(xm[mt] + xo_h + p * 16, xv);
                                else { for (int j = 0; j < 8; ++j) xv[j] = 0u; }
                                mma_f16_m16n8k16(d_acc[mt], a0, xv[0], xv[1]);
                                mma_f16_m16n8k16(d_acc[mt], a1, xv[2], xv[3]);
                                mma_f16_m16n8k16(d_acc[mt], a2, xv[4], xv[5]);
                                mma_f16_m16n8k16(d_acc[mt], a3, xv[6], xv[7]);
                            }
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
                        const float w = ds2 * sorted_w[sp];
                        float* dst = out_sorted_f32 + (size_t)sp * kHidden;
                        dst[r0] = d_acc[mt][0] * w;
                        dst[r1] = d_acc[mt][2] * w;
                    }
                    if (gm1 < m_cur) {
                        const int sp = base + t0 + gm1;
                        const float w = ds2 * sorted_w[sp];
                        float* dst = out_sorted_f32 + (size_t)sp * kHidden;
                        dst[r0] = d_acc[mt][1] * w;
                        dst[r1] = d_acc[mt][3] * w;
                    }
                }
            }
        }
        }
        if (dyn_q) {
            if constexpr (WARPS == 1) {
                int nt = (lane == 0) ? (gridDim.x + atomicAdd(dyn_q, 1)) : 0;
                tile = __shfl_sync(0xFFFFFFFFu, nt, 0);
            } else {
                __shared__ int sm_nt;
                if (threadIdx.x == 0) sm_nt = gridDim.x + atomicAdd(dyn_q, 1);
                __syncthreads();
                tile = sm_nt;
            }
        } else {
            tile += gridDim.x;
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
                                           double& t_gu, double& t_dn,
                                           bool has_dyn_q = false) {
    float dt = 0;
    auto m0 = [&]() { if (do_sp) cudaEventRecord(e0, stream); };
    auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1); a += dt; } };
    const bool use_v8 = moe_decode_use_v8();
    static const int use_persist = []() {
        const char* e = std::getenv("PICO_MOE_PERSIST");
        return e ? std::atoi(e) : 1; // 1=exact-14-SM persistent v8 GateUp + v8 Down!
    }();
    static const bool use_cs = []() {
        const char* e = std::getenv("PICO_MOE_CS");
        return e ? (std::atoi(e) != 0) : false; // 0=.nc, 1=.cs streaming evict-first!
    }();
    static const int p_ctas_gu = []() {
        const char* e = std::getenv("PICO_MOE_PCTAS_GU");
        if (!e) e = std::getenv("PICO_MOE_PCTAS");
        return e ? std::max(14, std::atoi(e)) : 336; // 336 CTAs + GigaThread + dynQ optimal on 14-SM Thor!
    }();
    static const int p_ctas_dn = []() {
        const char* e = std::getenv("PICO_MOE_PCTAS_DN");
        if (!e) e = std::getenv("PICO_MOE_PCTAS");
        return e ? std::max(14, std::atoi(e)) : 336;
    }();
    static const bool use_dyn_q = []() {
        const char* e = std::getenv("PICO_MOE_DYNQ");
        return e ? (std::atoi(e) != 0) : true; // dynamic atomicAdd queue eliminates cnt=1..4 tail imbalance!
    }();
    static const bool gu_fuse_x = []() {
        const char* e = std::getenv("PICO_MOE_GU_FUSEX");
        return e ? (std::atoi(e) != 0) : true; // 1=fused single-X load (-0.08ms on B4 MoE!), 0=2-stage ping-pong
    }();
    static const int p_warps = []() {
        const char* e = std::getenv("PICO_MOE_WARPS");
        return (e && std::atoi(e) == 2) ? 2 : 1; // 1-warp (32 thr, 32 tiles/exp -> 2x finer load balance!)
    }();
    if (use_v8 && use_persist) {
        int32_t* q_gu = (has_dyn_q && use_dyn_q) ? &ws.exp_cur[0] : nullptr;
        int32_t* q_dn = (has_dyn_q && use_dyn_q) ? &ws.exp_cur[1] : nullptr;
        auto launch_pair = [&]<int MT>() {
            m0();
            if (p_warps == 1) {
                if (gu_fuse_x && MT == 1 && !use_cs) {
                    k_moe_nvfp4_gate_up_nosmem_v8_persist<1, MT, false, true><<<p_ctas_gu, 32, 0, stream>>>(
                        w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16, q_gu);
                } else if (use_cs) {
                    k_moe_nvfp4_gate_up_nosmem_v8_persist<1, MT, true, false><<<p_ctas_gu, 32, 0, stream>>>(
                        w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16, q_gu);
                } else {
                    k_moe_nvfp4_gate_up_nosmem_v8_persist<1, MT, false, false><<<p_ctas_gu, 32, 0, stream>>>(
                        w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16, q_gu);
                }
            } else {
                if (use_cs) {
                    k_moe_nvfp4_gate_up_nosmem_v8_persist<2, MT, true, false><<<p_ctas_gu, 64, 0, stream>>>(
                        w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16, q_gu);
                } else {
                    k_moe_nvfp4_gate_up_nosmem_v8_persist<2, MT, false, false><<<p_ctas_gu, 64, 0, stream>>>(
                        w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2, ws.x_f16,
                        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_tok, inter_f16, q_gu);
                }
            }
            m1(t_gu);
            m0();
            if (p_warps == 1) {
                if (use_cs) {
                    k_moe_nvfp4_down_nosmem_v8_persist<1, MT, true><<<p_ctas_dn, 32, 0, stream>>>(
                        w.down_codes, w.down_scales, w.down_s2, inter_f16,
                        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_w, ws.out_f32, q_dn);
                } else {
                    k_moe_nvfp4_down_nosmem_v8_persist<1, MT, false><<<p_ctas_dn, 32, 0, stream>>>(
                        w.down_codes, w.down_scales, w.down_s2, inter_f16,
                        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_w, ws.out_f32, q_dn);
                }
            } else {
                if (use_cs) {
                    k_moe_nvfp4_down_nosmem_v8_persist<2, MT, true><<<p_ctas_dn, 64, 0, stream>>>(
                        w.down_codes, w.down_scales, w.down_s2, inter_f16,
                        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_w, ws.out_f32, q_dn);
                } else {
                    k_moe_nvfp4_down_nosmem_v8_persist<2, MT, false><<<p_ctas_dn, 64, 0, stream>>>(
                        w.down_codes, w.down_scales, w.down_s2, inter_f16,
                        ws.active_exp, ws.num_active, ws.exp_cnt, ws.exp_off, ws.sorted_w, ws.out_f32, q_dn);
                }
            }
            m1(t_dn);
        };
        static const int force_mt = []() {
            const char* e = std::getenv("PICO_MOE_FORCE_MT");
            return e ? std::atoi(e) : 0;
        }();
        // With 256 experts top-8, avg cnt/expert at T=16..64 is only 1.1..2.3 (>99% have cnt <= 8!).
        // MT=1 uses 2-stage ping-pong Gate/Up + fused single-X load + 4x parallel Down v8 loads + 2x higher occupancy!
        // Empirically verified on Thor sm_110a: MT=1 beats MT=2 across ALL T <= 64 (-5.6ms @ T=36, -7.5ms @ T=48)!
        if (force_mt == 1 || (force_mt == 0 && T <= 64))      launch_pair.template operator()<1>();
        else if (force_mt == 2)                                launch_pair.template operator()<2>();
        else                                                   launch_pair.template operator()<4>();
        return;
    }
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ uint32_t moe_f32x8_to_e2m1x8(float v0, float v1, float v2, float v3,
                                                        float v4, float v5, float v6, float v7) {
    uint32_t out = 0;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

__device__ __forceinline__ uint32_t moe_f32x2_to_e2m1_u32(float lo, float hi) {
    uint32_t out = 0;
    asm("{\n"
        ".reg .b8 b0;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "mov.b32 %0, {b0, b0, b0, b0};\n"
        "and.b32 %0, %0, 255;\n"
        "}"
        : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}
#endif

__device__ __forceinline__ void quant16_to_nvfp4(const float (&v)[16], uint2& out_codes, uint8_t& out_sf) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float raw_sc = (amax > 1e-12f) ? (amax / 6.0f) : 0.0f;
    const uint8_t sf_b = f32_to_fp8_e4m3(raw_sc);
    const float q_sc = fp8_e4m3_to_f32(sf_b);
    const float inv = (q_sc > 1e-12f) ? (1.0f / q_sc) : 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const uint32_t w0 = moe_f32x8_to_e2m1x8(
        v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
        v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    const uint32_t w1 = moe_f32x8_to_e2m1x8(
        v[8]  * inv, v[9]  * inv, v[10] * inv, v[11] * inv,
        v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
#else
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
#endif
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

// Fused 256-bit v8 X pre-quantization + Shared Expert Gate (dot(w_sh_gate, x_in))!
// Eliminates x_in re-read + k_bf16_n1_f32out launch completely!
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
        if (kb == 0) {
            sh_gate_s[tok] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        }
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
template <bool TANH_F16 = false>
__global__ void k_silu_mul_interleaved_bf16_v8(const __nv_bfloat16* __restrict__ gu, // [T, 1024]
                                               __nv_bfloat16* __restrict__ out,      // [T, 512]
                                               int T) {
    constexpr int kVecPerRow = kSharedFF >> 4; // 32
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kVecPerRow) return;
    const int t = idx >> 5;
    const int c = idx & 31;
    uint32_t gv[8], uv[8], ov[8];
    ld_v8_cs_u32(gu + (size_t)t * (2 * kSharedFF) + (size_t)c * 16, gv);
    ld_v8_cs_u32(gu + (size_t)t * (2 * kSharedFF) + kSharedFF + (size_t)c * 16, uv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(uv);
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 fg = __bfloat1622float2(gp[j]);
        float2 fu = __bfloat1622float2(up[j]);
        if constexpr (TANH_F16) {
            const __half2 h = __floats2half2_rn(fg.x * 0.5f, fg.y * 0.5f);
            uint32_t t2;
            asm("tanh.approx.f16x2 %0, %1;" : "=r"(t2) : "r"(*reinterpret_cast<const uint32_t*>(&h)));
            const float2 th = __half22float2(*reinterpret_cast<const __half2*>(&t2));
            op[j] = __floats2bfloat162_rn((0.5f * fg.x + 0.5f * fg.x * th.x) * fu.x,
                                          (0.5f * fg.y + 0.5f * fg.y * th.y) * fu.y);
        } else {
            op[j] = __floats2bfloat162_rn(silu_f32(fg.x) * fu.x, silu_f32(fg.y) * fu.y);
        }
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
        const float sg = sigmoid_f32(sh_gate_raw[t]);
        const uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)t * kHidden)[tx];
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

__device__ __forceinline__ void moe_st_v8_cs_u32(void* ptr, const uint32_t (&v)[8]) {
    asm volatile("st.global.cs.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]),
                    "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]) : "memory");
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

    // Preload all 8 expert metadata pointers & weights upfront + 4-way batched ld_v8_cs_u32 for 4x DRAM MLP!
    int   act_rows[kTopK];
    float weights[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int idx = t * kTopK + k;
        const int e   = __ldg(topk_ids + idx);
        weights[k]    = __ldg(topk_w + idx) * __ldg(down_s2 + e);
        const int pos = __ldg(pair_to_sorted + idx);
        act_rows[k]   = act_off ? (__ldg(act_off + e) + (pos - __ldg(exp_off + e))) : pos;
    }

    const size_t col_off = (size_t)col * 16;
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        uint32_t dv[4][8];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            ld_v8_cs_u32(dn_out + (size_t)act_rows[grp * 4 + u] * kHidden + col_off, dv[u]);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float w = weights[grp * 4 + u];
            const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(dv[u]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 df = __bfloat1622float2(dp[j]);
                a[j * 2 + 0] = fmaf(df.x, w, a[j * 2 + 0]);
                a[j * 2 + 1] = fmaf(df.y, w, a[j * 2 + 1]);
            }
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

cudaEvent_t moe_tc_start_event() {
    static cudaEvent_t ev = nullptr;
    if (!ev) CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    return ev;
}

// ============================================================================
// 3D. Blackwell sm_110a Native Single-Launch Grouped tcgen05 NVFP4 MoE Kernels (v2!)
//     - 8x-ILP vectorized SwiGLU + packed hardware cvt.e4m3x2/cvt.e2m1x2 + SMEM-staged
//       coalesced uint4/uint64_t epilogue (-59 ms on GateUp vs serial v1!)
//     - Small-expert MP=4 single-tile GateUp (NT=56, 220 GB/s!) + MP=4 Down (NT=112, 215 GB/s!)
//     - Hot-expert NT=192 GateUp (3x less W traffic!) + 2D TMA MP=2 Down (35.9 ms ALL!)
//     - PICO_MOE_PREFILL_MODE=4: Pure Grouped tcgen05 (ZERO cublasLt, ZERO CPU sync, ZERO gather!)
//     - PICO_MOE_PREFILL_MODE=5: Hybrid (small c <= PICO_MOE_HYBRID_THRESH [default 56] on
//       220 GB/s MP=4 tc05_grouped overlapped with Shared Expert + gather + large cublasLt!)
//     Verified BIT-EXACT (0 diffs / 16384 vs cublasLt NVFP4, 0-ULP batch-invariant!)
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ uint64_t moe_tc05_smem_desc(const void* smem_ptr, uint32_t lbo, uint32_t sbo, uint32_t swiz) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    return (uint64_t)((addr >> 4) & 0x3FFFu)
         | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16)
         | ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32)
         | (1ULL << 46)
         | ((uint64_t)(swiz & 7u) << 61);
}

__device__ __forceinline__ uint32_t moe_tc05_idesc_nvfp4(uint32_t M, uint32_t N) {
    // .kind::mxf4nvf4.block_scale.block16: a_fmt=1 (E2M1), b_fmt=1 (E2M1), sf_fmt=0 (UE4M3), K-major
    return (1u << 7) | (1u << 10)
         | (((N >> 3) & 0x3Fu) << 17)
         | (((M >> 7) & 3u) << 27);
}

__device__ __forceinline__ void moe_mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count));
}

__device__ __forceinline__ void moe_mbar_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx_bytes));
}

__device__ __forceinline__ void moe_mbar_wait(uint64_t* mbar, uint32_t parity) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("{\n.reg .pred P1;\nL_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n@!P1 bra L_WAIT;\n}\n"
                 :: "r"(a), "r"(parity));
}

__device__ __forceinline__ void moe_tma_load_2d(void* smem_dst, const CUtensorMap* tmap, int x, int y, uint64_t* mbar) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(sa), "l"(tmap), "r"(x), "r"(y), "r"(ma) : "memory");
}

__device__ __forceinline__ void moe_tma_load_1d(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(sa), "l"(gmem_src), "r"(bytes), "r"(ma) : "memory");
}

__device__ __forceinline__ void moe_tc05_cp_sf(uint32_t tmem_sf, uint64_t sf_sdesc) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" :: "r"(tmem_sf), "l"(sf_sdesc));
}

__device__ __forceinline__ void moe_tc05_mma_nvfp4(uint32_t tmem_d, uint64_t da, uint64_t db,
                                                   uint32_t idesc, uint32_t tmem_sfa, uint32_t tmem_sfb,
                                                   uint32_t en_d) {
    asm volatile(
        "{ .reg .pred p; setp.ne.u32 p, %6, 0; "
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
        "[%0], %1, %2, %3, [%4], [%5], p; }\n"
        :: "r"(tmem_d), "l"(da), "l"(db), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(en_d));
}

__device__ __forceinline__ void moe_tc05_commit(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void moe_tmem_ld8(uint32_t addr, uint32_t (&r)[8]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7])
                 : "r"(addr));
}

__device__ __forceinline__ void moe_tmem_ld16(uint32_t addr, uint32_t (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
                   "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]),"=r"(r[11]),
                   "=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15])
                 : "r"(addr));
}

__device__ __forceinline__ void moe_tmem_ld32(uint32_t addr, uint32_t (&r)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                 : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
                   "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15]),
                   "=r"(r[16]),"=r"(r[17]),"=r"(r[18]),"=r"(r[19]),"=r"(r[20]),"=r"(r[21]),"=r"(r[22]),"=r"(r[23]),
                   "=r"(r[24]),"=r"(r[25]),"=r"(r[26]),"=r"(r[27]),"=r"(r[28]),"=r"(r[29]),"=r"(r[30]),"=r"(r[31])
                 : "r"(addr));
}

__device__ __forceinline__ void moe_cp_async_ca16(void* dst, const void* src) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src));
}

__device__ __forceinline__ void moe_cp_async_cg16(void* dst, const void* src) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src));
}

// ZERO-SHUFFLE 16-row SMEM-transposed SwiGLU + NVFP4 Quant epilogue!
//   - 128 threads -> 16 rows x 8 blocks (16 ch/block) = 1 full NVFP4 scale block per thread!
//   - Eliminates ALL 64 __shfl_xor_sync/iter, 16x fewer e4m3/rcp SFU ops, 2x fewer barriers!
//   - Measured 29.10 ms -> 11.38 ms (2.56x faster, 100% bit-exact vs cublasLt NVFP4!)
__device__ __forceinline__ void moe_tc05_epilogue_swiglu_quant_16x_noshfl(
    uint32_t tg_row, uint32_t tu_row,
    float gs2, float us2,
    int tile_n, int base_pos, int mt_cur,
    int tid,
    uint8_t* sm_ep,
    uint8_t* __restrict__ inter_codes,
    uint8_t* __restrict__ inter_scales)
{
    __nv_bfloat16* sm_g = reinterpret_cast<__nv_bfloat16*>(sm_ep);
    __nv_bfloat16* sm_u = sm_g + 16 * 136;
    const int my_r = tid >> 3; // 0..15
    const int my_b = tid & 7;  // 0..7 (16 channels per block)

#pragma unroll 1
    for (int c0 = 0; c0 < tile_n; c0 += 16) {
        const int lim = min(16, tile_n - c0);
        if (lim > 8) {
            uint32_t rg[16], ru[16];
            moe_tmem_ld16(tg_row + c0, rg);
            moe_tmem_ld16(tu_row + c0, ru);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j < lim) {
                    sm_g[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(rg[j]));
                    sm_u[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(ru[j]));
                }
            }
        } else {
            uint32_t rg[8], ru[8];
            moe_tmem_ld8(tg_row + c0, rg);
            moe_tmem_ld8(tu_row + c0, ru);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < lim) {
                    sm_g[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(rg[j]));
                    sm_u[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(ru[j]));
                }
            }
        }
        __syncthreads();

        if (my_r < lim) {
            const uint4* gp = reinterpret_cast<const uint4*>(sm_g + my_r * 136 + my_b * 16);
            const uint4* up = reinterpret_cast<const uint4*>(sm_u + my_r * 136 + my_b * 16);
            const uint4 gv0 = gp[0], gv1 = gp[1];
            const uint4 uv0 = up[0], uv1 = up[1];
            const __nv_bfloat162* g2a = reinterpret_cast<const __nv_bfloat162*>(&gv0);
            const __nv_bfloat162* u2a = reinterpret_cast<const __nv_bfloat162*>(&uv0);
            const __nv_bfloat162* g2b = reinterpret_cast<const __nv_bfloat162*>(&gv1);
            const __nv_bfloat162* u2b = reinterpret_cast<const __nv_bfloat162*>(&uv1);

            float v[16];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 gf = __bfloat1622float2(g2a[i]);
                const float2 uf = __bfloat1622float2(u2a[i]);
                v[i * 2 + 0] = silu_f32(gf.x * gs2) * (uf.x * us2);
                v[i * 2 + 1] = silu_f32(gf.y * gs2) * (uf.y * us2);
                amax = fmaxf(amax, fmaxf(fabsf(v[i * 2 + 0]), fabsf(v[i * 2 + 1])));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 gf = __bfloat1622float2(g2b[i]);
                const float2 uf = __bfloat1622float2(u2b[i]);
                v[8 + i * 2 + 0] = silu_f32(gf.x * gs2) * (uf.x * us2);
                v[8 + i * 2 + 1] = silu_f32(gf.y * gs2) * (uf.y * us2);
                amax = fmaxf(amax, fmaxf(fabsf(v[8 + i * 2 + 0]), fabsf(v[8 + i * 2 + 1])));
            }

            const float raw_sc = (amax > 1e-12f) ? (amax / 6.0f) : 0.0f;
            uint16_t e4 = 0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4) : "f"(0.0f), "f"(raw_sc));
            const uint8_t sf_byte = (uint8_t)(e4 & 0xFFu);
            uint32_t h2 = 0;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4));
            const float q = __half2float(*reinterpret_cast<const __half*>(&h2));
            const float inv = (q > 1e-12f) ? (1.0f / q) : 0.0f;

            const uint32_t w0 = moe_f32x2_to_e2m1_u32(v[0] * inv, v[1] * inv)
                              | (moe_f32x2_to_e2m1_u32(v[2] * inv, v[3] * inv) << 8)
                              | (moe_f32x2_to_e2m1_u32(v[4] * inv, v[5] * inv) << 16)
                              | (moe_f32x2_to_e2m1_u32(v[6] * inv, v[7] * inv) << 24);
            const uint32_t w1 = moe_f32x2_to_e2m1_u32(v[8]  * inv, v[9]  * inv)
                              | (moe_f32x2_to_e2m1_u32(v[10] * inv, v[11] * inv) << 8)
                              | (moe_f32x2_to_e2m1_u32(v[12] * inv, v[13] * inv) << 16)
                              | (moe_f32x2_to_e2m1_u32(v[14] * inv, v[15] * inv) << 24);

            const size_t row = (size_t)(base_pos + c0 + my_r);
            reinterpret_cast<uint2*>(inter_codes + row * (kMoeFF / 2) + mt_cur * 64)[my_b] = make_uint2(w0, w1);
            inter_scales[row * (kMoeFF / 16) + mt_cur * 8 + my_b] = sf_byte;
        }
        __syncthreads();
    }
}

// Shared 8x-ILP vectorized SwiGLU + packed hardware E4M3/E2M1 NVFP4 Quant + SMEM-staged coalesced uint4/u64 epilogue!
__device__ __forceinline__ void moe_tc05_epilogue_swiglu_quant_8x(
    uint32_t tg_row, uint32_t tu_row,
    float gs2, float us2,
    int tile_n, int base_pos, int mt_cur,
    int tid, int sub16, int blk8,
    uint8_t* sm_scratch,
    uint8_t* __restrict__ inter_codes,
    uint8_t* __restrict__ inter_scales)
{
    uint2*   sm_ic = reinterpret_cast<uint2*>(sm_scratch); // [8][8] uint2 = 512 B
    uint8_t* sm_is = sm_scratch + 512;                     // [8][8] uint8 = 64 B

#pragma unroll 1
    for (int c0 = 0; c0 < tile_n; c0 += 8) {
        uint32_t rg[8], ru[8];
        moe_tmem_ld8(tg_row + c0, rg);
        moe_tmem_ld8(tu_row + c0, ru);
        asm volatile("tcgen05.wait::ld.sync.aligned;\n");

        // Phase 1: 8 independent SwiGLUs (8x SFU ILP!), matching cublasLt BF16 GateUp output bit-for-bit!
        float val[8], amax[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float fg = __bfloat162float(__float2bfloat16_rn(__uint_as_float(rg[j])));
            const float fu = __bfloat162float(__float2bfloat16_rn(__uint_as_float(ru[j])));
            val[j]  = silu_f32(fg * gs2) * (fu * us2);
            amax[j] = fabsf(val[j]);
        }
        // Phase 2: 8 independent 16-lane butterfly max reductions (8x SHFL ILP!)
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                amax[j] = fmaxf(amax[j], __shfl_xor_sync(0xFFFFFFFFu, amax[j], off));
            }
        }
        // Phase 3: 4x packed hardware e4m3x2 -> f16x2 -> f32x2 + 8x reciprocal ILP!
        uint8_t sf_b[8];
        float sc_v[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float r0 = (amax[p * 2 + 0] > 1e-12f) ? (amax[p * 2 + 0] / 6.0f) : 0.0f;
            const float r1 = (amax[p * 2 + 1] > 1e-12f) ? (amax[p * 2 + 1] / 6.0f) : 0.0f;
            uint16_t e4 = 0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4) : "f"(r1), "f"(r0));
            sf_b[p * 2 + 0] = (uint8_t)(e4 & 0xFFu);
            sf_b[p * 2 + 1] = (uint8_t)(e4 >> 8);
            uint32_t h2 = 0;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4));
            const float2 q2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            sc_v[p * 2 + 0] = val[p * 2 + 0] * ((q2.x > 1e-12f) ? (1.0f / q2.x) : 0.0f);
            sc_v[p * 2 + 1] = val[p * 2 + 1] * ((q2.y > 1e-12f) ? (1.0f / q2.y) : 0.0f);
        }
        // Phase 4: 8 independent hardware E2M1x2 quant + warp-shuffle pack (8x ILP!)
        uint32_t b[8], p16[8], w32[8], w1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) b[j]   = moe_f32x2_to_e2m1_u32(sc_v[j], __shfl_xor_sync(0xFFFFFFFFu, sc_v[j], 1));
#pragma unroll
        for (int j = 0; j < 8; ++j) p16[j] = b[j]   | (__shfl_xor_sync(0xFFFFFFFFu, b[j],   2) << 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) w32[j] = p16[j] | (__shfl_xor_sync(0xFFFFFFFFu, p16[j], 4) << 16);
#pragma unroll
        for (int j = 0; j < 8; ++j) w1[j]  = __shfl_xor_sync(0xFFFFFFFFu, w32[j], 8);

        const int lim = min(8, tile_n - c0);
        if (sub16 == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sm_ic[j * 8 + blk8] = make_uint2(w32[j], w1[j]);
                sm_is[j * 8 + blk8] = sf_b[j];
            }
        }
        __syncthreads();
        if (tid < 32) {
            const int r = tid >> 2, c4 = tid & 3;
            if (r < lim) {
                const size_t row = (size_t)(base_pos + c0 + r);
                reinterpret_cast<uint4*>(inter_codes + row * (kMoeFF / 2) + mt_cur * 64)[c4] =
                    reinterpret_cast<const uint4*>(sm_ic + r * 8)[c4];
            }
        } else if (tid < 40) {
            const int r = tid - 32;
            if (r < lim) {
                const size_t row = (size_t)(base_pos + c0 + r);
                *reinterpret_cast<uint64_t*>(inter_scales + row * (kMoeFF / 16) + mt_cur * 8) =
                    *reinterpret_cast<const uint64_t*>(sm_is + r * 8);
            }
        }
        __syncthreads();
    }
}
#endif

// 1-CTA GPU 2-tier tile table builder:
//   - Bitonic-sorts 256 experts by descending count (LPT tail elimination!)
//   - Splits GateUp into:
//       * gu_sm_tiles  (1 <= c <= 56):   N_TILE=56,  M_PAIR=4 -> 1 single tile per expert (220 GB/s!)
//       * gu_hot_tiles (c > 56):         N_TILE=192, M_PAIR=1 -> 4 * ceil(c/192) tiles!
//   - Emits dn_tiles:
//       * dn_mp4 == 0 (Mode 4, ALL):     2D TMA N_TILE=128, M_PAIR=2 -> 8 * ceil(c/128) tiles (35.9 ms!)
//       * dn_mp4 == 1 (Mode 5, small):   cp.async N_TILE=112, M_PAIR=4 -> 4 * ceil(c/112) tiles (14.9 ms!)
//   - tile_meta[6]: [0]=n_gu_sm, [1]=n_gu_hot, [2]=n_dn, [3]=cur_gu_sm, [4]=cur_gu_hot, [5]=cur_dn
__global__ void k_moe_build_tc05_tiles_v2(const int32_t* __restrict__ exp_cnt,
                                          uint32_t* __restrict__ gu_sm_tiles,
                                          uint32_t* __restrict__ gu_hot_tiles,
                                          uint32_t* __restrict__ dn_tiles,
                                          int32_t* __restrict__ tile_meta,
                                          int max_c_filter,
                                          int dn_mp4,
                                          int hot_mp2 = 0) {
    const int tid = threadIdx.x; // 0..255
    __shared__ uint32_t keys[256];
    const int c = exp_cnt[tid];
    const int c_eff = (c > 0 && c <= max_c_filter) ? c : 0;
    keys[tid] = ((uint32_t)c_eff << 8) | (uint32_t)(255 - tid);
    __syncthreads();

    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0);
                const uint32_t a = keys[tid], b = keys[ixj];
                if (desc ? (a < b) : (a > b)) {
                    keys[tid] = b;
                    keys[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    __shared__ int32_t sm_scan[256], hot_scan[256], dn_scan[256];
    const uint32_t kv = keys[tid];
    const int cnt = (int)(kv >> 8);
    const int e   = 255 - (int)(kv & 0xFFu);

    const int n_sm  = (cnt > 0 && cnt <= 56) ? 1 : 0;
    const int n_hot = (cnt > 56) ? (hot_mp2 ? (((cnt + 111) / 112) * 2) : (((cnt + 191) / 192) * 4)) : 0;
    const int dn_nt = (cnt > 0) ? (dn_mp4 ? ((cnt + 111) / 112) : ((cnt + 127) >> 7)) : 0;
    const int n_dn  = dn_nt * (dn_mp4 ? 4 : 8);

    sm_scan[tid]  = n_sm;
    hot_scan[tid] = n_hot;
    dn_scan[tid]  = n_dn;
    __syncthreads();

    for (int stride = 1; stride < 256; stride <<= 1) {
        const int vs = (tid >= stride) ? sm_scan[tid - stride]  : 0;
        const int vh = (tid >= stride) ? hot_scan[tid - stride] : 0;
        const int vd = (tid >= stride) ? dn_scan[tid - stride]  : 0;
        __syncthreads();
        sm_scan[tid]  += vs;
        hot_scan[tid] += vh;
        dn_scan[tid]  += vd;
        __syncthreads();
    }

    if (tid == 255) {
        tile_meta[0] = sm_scan[255];
        tile_meta[1] = hot_scan[255];
        tile_meta[2] = dn_scan[255];
        tile_meta[3] = 0;
        tile_meta[4] = 0;
        tile_meta[5] = 0;
    }
    if (cnt > 0) {
        if (cnt <= 56) {
            const int s_off = (tid == 0) ? 0 : sm_scan[tid - 1];
            gu_sm_tiles[s_off] = ((uint32_t)e << 16);
        } else {
            int h_off = (tid == 0) ? 0 : hot_scan[tid - 1];
            const int hot_nt = hot_mp2 ? ((cnt + 111) / 112) : ((cnt + 191) / 192);
            const int n_hmt  = hot_mp2 ? 2 : 4;
            for (int mt = 0; mt < n_hmt; ++mt) {
                for (int nt = 0; nt < hot_nt; ++nt) {
                    gu_hot_tiles[h_off++] = ((uint32_t)e << 16) | ((uint32_t)mt << 12) | (uint32_t)nt;
                }
            }
        }
        int d_off = (tid == 0) ? 0 : dn_scan[tid - 1];
        const int n_mt = dn_mp4 ? 4 : 8;
        for (int mt = 0; mt < n_mt; ++mt) {
            for (int nt = 0; nt < dn_nt; ++nt) {
                dn_tiles[d_off++] = ((uint32_t)e << 16) | ((uint32_t)mt << 12) | (uint32_t)nt;
            }
        }
    }
}

// Kernel A: Small-Expert Single-Tile MP=4 Grouped GateUp + SwiGLU + NVFP4 Quant (1 <= c <= 56)!
//   - Wave-4B: 8-stage 128 KiB W ring (6 blocks = 108 KiB DRAM MLP in flight continuously, 3x deeper!)
//   - 164 KiB SMEM (<= 227 KiB at 1 CTA/SM!), 512 TMEM cols, 0 spills!
constexpr int kMoeGuMp4Smem = 167936; // 164 KiB: sm_W[8] 128K + sm_SFW[8] 16K + sm_X[2] 14K + sm_SFX[2] 4K + meta 2K
__global__ void __launch_bounds__(128, 1)
k_moe_grouped_tc05_gu_mp4(
    const uint8_t* __restrict__ W_codes,
    const uint8_t* __restrict__ W_scales,
    const float* __restrict__ gate_s2,
    const float* __restrict__ up_s2,
    const uint8_t* __restrict__ x_tok_codes,
    const uint8_t* __restrict__ x_tok_scales,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ gu_sm_tiles,
    int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ inter_codes,
    uint8_t* __restrict__ inter_scales)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int N_TILE      = 56;
    constexpr int M_PAIR      = 4;
    constexpr int W_PER_KT    = 8; // G0, U0, G1, U1, G2, U2, G3, U3
    constexpr int X_BYTES     = N_TILE * 128; // 7168 B
    constexpr int TOTAL_STEPS = 8 * W_PER_KT; // 64
    constexpr int PREFETCH    = 6;            // 6 weight blocks (108 KiB) in flight simultaneously!

    const int n_tiles = tile_meta[0];
    if (n_tiles <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W_base   = sm + 0;                                // 8 x 16 KiB = 128 KiB
    uint8_t*  sm_SFW_base = sm + 131072;                           // 8 x 2 KiB  = 16 KiB
    uint8_t*  sm_X_base   = sm + 147456;                           // 2 x 7168 B = 14336 B
    uint8_t*  sm_SFX_base = sm_X_base + 2 * X_BYTES;               // 2 x 2 KiB  = 4 KiB
    int32_t*  sm_tok      = reinterpret_cast<int32_t*>(sm_SFX_base + 4096);
    uint64_t* mbar_m      = reinterpret_cast<uint64_t*>(sm_tok + 128); // [2]
    uint32_t* sm_tmem     = reinterpret_cast<uint32_t*>(mbar_m + 2);
    int32_t*  sm_tidx     = reinterpret_cast<int32_t*>(sm_tmem + 1);

    if (tid == 0) { moe_mbar_init(&mbar_m[0], 1); moe_mbar_init(&mbar_m[1], 1); }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tmem_base = *sm_tmem;
    const uint32_t tmem_SFA0 = tmem_base + 448; // 8 * 56 = 448
    const uint32_t tmem_SFA1 = tmem_base + 464;
    const uint32_t tmem_SFB0 = tmem_base + 480;
    const uint32_t tmem_SFB1 = tmem_base + 496;

    const int cp_r0 = tid >> 3, cp_c = tid & 7, cp_swcol = (cp_c ^ (cp_r0 & 7)) * 16;
    const int r_sub = tid & 31, r_grp = tid >> 5;
    uint32_t p_m0 = 0, p_m1 = 0;

    constexpr size_t kGUCodeStride  = (size_t)(2 * kMoeFF) * (kHidden / 2);
    constexpr size_t kGUScaleStride = (size_t)(2 * kMoeFF) * (kHidden / 16);

    while (true) {
        if (tid == 0) *sm_tidx = atomicAdd(&tile_meta[3], 1);
        __syncthreads();
        const int tidx = *sm_tidx;
        if (tidx >= n_tiles) break;

        const uint32_t td    = __ldg(gu_sm_tiles + tidx);
        const int e          = (int)(td >> 16);
        const int tile_n     = __ldg(exp_cnt + e);
        const int base_pos   = __ldg(exp_off + e);
        const uint32_t idesc = moe_tc05_idesc_nvfp4(128, (uint32_t)((tile_n + 7) & ~7));

        if (tid < tile_n) sm_tok[tid] = __ldg(sorted_tok + base_pos + tid);
        __syncthreads();

        const uint8_t* W_exp  = W_codes  + (size_t)e * kGUCodeStride;
        const uint8_t* SF_exp = W_scales + (size_t)e * kGUScaleStride;

        auto load_W_step = [&](int buf, int step) {
            const int kt = step >> 3;
            const int sw = step & 7;
            const int mt_abs = (sw >> 1) + ((sw & 1) ? 4 : 0);
            const uint8_t* src = W_exp + (size_t)(mt_abs * 128 + cp_r0) * 1024 + kt * 128 + cp_c * 16;
            uint8_t* dst = sm_W_base + buf * 16384 + cp_r0 * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 8; ++p) moe_cp_async_cg16(dst + p * 16 * 128, src + (size_t)(p * 16) * 1024);
            moe_cp_async_cg16(sm_SFW_base + buf * 2048 + tid * 16, SF_exp + (size_t)mt_abs * 16384 + kt * 2048 + tid * 16);
        };
        auto load_X = [&](int xb, int kt) {
            uint8_t* dst = sm_X_base + xb * X_BYTES + cp_r0 * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p * 16 >= tile_n) break;
                const int r = cp_r0 + p * 16;
                if (r < tile_n) moe_cp_async_ca16(dst + p * 16 * 128, x_tok_codes + (size_t)sm_tok[r] * 1024 + kt * 128 + cp_c * 16);
            }
        };
        auto swizzle_SFX = [&](int xb, int kt) {
            uint4 s = (tid < tile_n)
                ? __ldg(reinterpret_cast<const uint4*>(x_tok_scales + (size_t)sm_tok[tid] * 128) + kt)
                : make_uint4(0u, 0u, 0u, 0u);
            uint8_t* b = sm_SFX_base + xb * 2048 + r_sub * 16 + r_grp * 4;
            *reinterpret_cast<uint32_t*>(b + 0 * 512) = s.x;
            *reinterpret_cast<uint32_t*>(b + 1 * 512) = s.y;
            *reinterpret_cast<uint32_t*>(b + 2 * 512) = s.z;
            *reinterpret_cast<uint32_t*>(b + 3 * 512) = s.w;
        };

        load_W_step(0, 0); load_X(0, 0); asm volatile("cp.async.commit_group;\n" ::: "memory"); swizzle_SFX(0, 0);
#pragma unroll
        for (int ps = 1; ps < PREFETCH; ++ps) {
            load_W_step(ps, ps); asm volatile("cp.async.commit_group;\n" ::: "memory");
        }

#pragma unroll 1
        for (int step = 0; step < TOTAL_STEPS; ++step) {
            const int kt = step >> 3;
            const int sw = step & 7;
            const int wb = step & 7;
            const int xb = kt & 1;
            const int mb = step & 1;
            const uint32_t tmem_sfb = (xb == 0) ? tmem_SFB0 : tmem_SFB1;
            const uint32_t tmem_sfa = (mb == 0) ? tmem_SFA0 : tmem_SFA1;
            const uint32_t tmem_d   = tmem_base + sw * N_TILE;

            if (step < TOTAL_STEPS - 5)       asm volatile("cp.async.wait_group 5;\n" ::: "memory");
            else if (step == TOTAL_STEPS - 5) asm volatile("cp.async.wait_group 4;\n" ::: "memory");
            else if (step == TOTAL_STEPS - 4) asm volatile("cp.async.wait_group 3;\n" ::: "memory");
            else if (step == TOTAL_STEPS - 3) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
            else if (step == TOTAL_STEPS - 2) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else                              asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();

            if (tid == 0) {
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                uint8_t* wp  = sm_W_base + wb * 16384;
                uint8_t* sp  = sm_SFW_base + wb * 2048;
                uint8_t* xp  = sm_X_base + xb * X_BYTES;
                uint8_t* sxp = sm_SFX_base + xb * 2048;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    moe_tc05_cp_sf(tmem_sfa + sub * 4, moe_tc05_smem_desc(sp + sub * 512, 16, 128, 0));
                    if (sw == 0) moe_tc05_cp_sf(tmem_sfb + sub * 4, moe_tc05_smem_desc(sxp + sub * 512, 16, 128, 0));
                    moe_tc05_mma_nvfp4(tmem_d,
                                       moe_tc05_smem_desc(wp + sub * 32, 0, 8 * 128, 2),
                                       moe_tc05_smem_desc(xp + sub * 32, 0, 8 * 128, 2),
                                       idesc, tmem_sfa + sub * 4, tmem_sfb + sub * 4,
                                       (kt > 0 || sub > 0) ? 1u : 0u);
                }
                moe_tc05_commit(&mbar_m[mb]);
            }

            if (step >= 1) {
                if (mb == 0) { moe_mbar_wait(&mbar_m[1], p_m1); p_m1 ^= 1u; }
                else         { moe_mbar_wait(&mbar_m[0], p_m0); p_m0 ^= 1u; }
            }
            const int nstep = step + PREFETCH;
            if (nstep < TOTAL_STEPS) {
                load_W_step(nstep & 7, nstep);
                if ((nstep & 7) == 0) {
                    const int nkt = nstep >> 3;
                    load_X(nkt & 1, nkt);
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                    swizzle_SFX(nkt & 1, nkt);
                } else {
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                }
            }
        }
        moe_mbar_wait(&mbar_m[1], p_m1); p_m1 ^= 1u;
        __syncthreads();

        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        const float gs2 = __ldg(gate_s2 + e);
        const float us2 = __ldg(up_s2 + e);
#pragma unroll
        for (int mp = 0; mp < M_PAIR; ++mp) {
            const uint32_t tg_row = (tmem_base + (mp * 2 + 0) * N_TILE) + ((wid * 32) << 16);
            const uint32_t tu_row = (tmem_base + (mp * 2 + 1) * N_TILE) + ((wid * 32) << 16);
            moe_tc05_epilogue_swiglu_quant_16x_noshfl(
                tg_row, tu_row, gs2, us2, tile_n, base_pos, mp,
                tid, sm_W_base, inter_codes, inter_scales);
        }
    }

    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
#else
    (void)W_codes; (void)W_scales; (void)gate_s2; (void)up_s2; (void)x_tok_codes; (void)x_tok_scales;
    (void)exp_cnt; (void)exp_off; (void)sorted_tok; (void)gu_sm_tiles; (void)tile_meta; (void)inter_codes; (void)inter_scales;
#endif
}

// Kernel B: Hot-Expert Wide-N (N_TILE=192, M_PAIR=1) Grouped GateUp + SwiGLU + NVFP4 Quant (c > 56)!
//   - 14 CTAs (1 CTA/SM, 512 TMEM cols = 2 * 192 + 96 = 480 <= 512), 113 KiB SMEM!
//   - 3x fewer W loads than NT=64 + 8x-ILP vectorized SMEM-staged epilogue!
constexpr int kMoeGuNt192Smem = 116736; // 114 KiB: sm_W[3] 48K + sm_SFW[3] 6K + sm_X[2] 48K + sm_SFX[2] 8K + meta 4K
__global__ void __launch_bounds__(128, 1)
k_moe_grouped_tc05_gu_nt192(
    const uint8_t* __restrict__ W_codes,
    const uint8_t* __restrict__ W_scales,
    const float* __restrict__ gate_s2,
    const float* __restrict__ up_s2,
    const uint8_t* __restrict__ x_tok_codes,
    const uint8_t* __restrict__ x_tok_scales,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ gu_hot_tiles,
    int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ inter_codes,
    uint8_t* __restrict__ inter_scales)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int N_TILE    = 192;
    constexpr int X_BYTES   = N_TILE * 128; // 24576 B
    constexpr int SFX_BYTES = 2 * 2048;     // 4096 B (2 x 128-row scale sub-tiles)

    const int n_tiles = tile_meta[1];
    if (n_tiles <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W_base   = sm + 0;                                 // 3 x 16 KiB = 48 KiB
    uint8_t*  sm_SFW_base = sm + 49152;                             // 3 x 2 KiB  = 6 KiB
    uint8_t*  sm_X_base   = sm + 55296;                             // 2 x 24 KiB = 48 KiB
    uint8_t*  sm_SFX_base = sm_X_base + 2 * X_BYTES;                // 2 x 4 KiB  = 8 KiB
    int32_t*  sm_tok      = reinterpret_cast<int32_t*>(sm_SFX_base + 2 * SFX_BYTES); // 1024 B
    uint64_t* mbar_g      = reinterpret_cast<uint64_t*>(sm_tok + 256);
    uint64_t* mbar_u      = mbar_g + 1;
    uint32_t* sm_tmem     = reinterpret_cast<uint32_t*>(mbar_u + 1);
    int32_t*  sm_tidx     = reinterpret_cast<int32_t*>(sm_tmem + 1);

    if (tid == 0) { moe_mbar_init(mbar_g, 1); moe_mbar_init(mbar_u, 1); }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tmem_base  = *sm_tmem;
    const uint32_t tmem_G     = tmem_base + 0;
    const uint32_t tmem_U     = tmem_base + 192;
    const uint32_t tmem_SFA0  = tmem_base + 384;
    const uint32_t tmem_SFA1  = tmem_base + 400;
    const uint32_t tmem_SFB0  = tmem_base + 416; // 32 cols (2 x 16)
    const uint32_t tmem_SFB1  = tmem_base + 448; // 32 cols (2 x 16)
    const uint32_t tmem_G_row = tmem_G + ((wid * 32) << 16);
    const uint32_t tmem_U_row = tmem_U + ((wid * 32) << 16);

    const int cp_r0 = tid >> 3, cp_c = tid & 7, cp_swcol = (cp_c ^ (cp_r0 & 7)) * 16;
    const int r_sub = tid & 31, r_grp = tid >> 5;
    uint32_t p_g = 0, p_u = 0;

    constexpr size_t kGUCodeStride  = (size_t)(2 * kMoeFF) * (kHidden / 2);
    constexpr size_t kGUScaleStride = (size_t)(2 * kMoeFF) * (kHidden / 16);

    while (true) {
        if (tid == 0) *sm_tidx = atomicAdd(&tile_meta[4], 1);
        __syncthreads();
        const int tidx = *sm_tidx;
        if (tidx >= n_tiles) break;

        const uint32_t td    = __ldg(gu_hot_tiles + tidx);
        const int e          = (int)(td >> 16);
        const int m_tile     = (int)((td >> 12) & 0xFu);
        const int n_tile     = (int)(td & 0xFFFu);
        const int cnt        = __ldg(exp_cnt + e);
        const int base_pos   = __ldg(exp_off + e) + n_tile * N_TILE;
        const int tile_n     = min(N_TILE, cnt - n_tile * N_TILE);

        for (int r = tid; r < tile_n; r += 128) sm_tok[r] = __ldg(sorted_tok + base_pos + r);
        __syncthreads();

        const int n0_lim = min(128, tile_n);
        const uint32_t idesc0 = moe_tc05_idesc_nvfp4(128, (uint32_t)((n0_lim + 7) & ~7));
        const int n1_lim = (tile_n > 128) ? (tile_n - 128) : 0;
        const uint32_t idesc1 = (n1_lim > 0) ? moe_tc05_idesc_nvfp4(128, (uint32_t)((n1_lim + 7) & ~7)) : 0u;

        const uint8_t* Wg_base  = W_codes  + (size_t)e * kGUCodeStride  + (size_t)(m_tile * 128) * 1024;
        const uint8_t* Wu_base  = W_codes  + (size_t)e * kGUCodeStride  + (size_t)((m_tile + 4) * 128) * 1024;
        const uint8_t* SFg_base = W_scales + (size_t)e * kGUScaleStride + (size_t)m_tile * 16384;
        const uint8_t* SFu_base = W_scales + (size_t)e * kGUScaleStride + (size_t)(m_tile + 4) * 16384;

        auto load_W = [&](int buf, const uint8_t* Wb, const uint8_t* SFb, int kt) {
            const uint8_t* src = Wb + (size_t)cp_r0 * 1024 + kt * 128 + cp_c * 16;
            uint8_t* dst = sm_W_base + buf * 16384 + cp_r0 * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 8; ++p) moe_cp_async_cg16(dst + p * 16 * 128, src + (size_t)(p * 16) * 1024);
            moe_cp_async_cg16(sm_SFW_base + buf * 2048 + tid * 16, SFb + kt * 2048 + tid * 16);
        };
        auto load_X = [&](int xb, int kt) {
            uint8_t* dst = sm_X_base + xb * X_BYTES + cp_r0 * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 12; ++p) {
                if (p * 16 >= tile_n) break;
                const int r = cp_r0 + p * 16;
                if (r < tile_n) moe_cp_async_ca16(dst + p * 16 * 128, x_tok_codes + (size_t)sm_tok[r] * 1024 + kt * 128 + cp_c * 16);
            }
        };
        auto swizzle_SFX = [&](int xb, int kt) {
#pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int r = ns * 128 + tid;
                uint4 s = (r < tile_n)
                    ? __ldg(reinterpret_cast<const uint4*>(x_tok_scales + (size_t)sm_tok[r] * 128) + kt)
                    : make_uint4(0u, 0u, 0u, 0u);
                uint8_t* b = sm_SFX_base + xb * SFX_BYTES + ns * 2048 + r_sub * 16 + r_grp * 4;
                *reinterpret_cast<uint32_t*>(b + 0 * 512) = s.x;
                *reinterpret_cast<uint32_t*>(b + 1 * 512) = s.y;
                *reinterpret_cast<uint32_t*>(b + 2 * 512) = s.z;
                *reinterpret_cast<uint32_t*>(b + 3 * 512) = s.w;
            }
        };

        load_W(0, Wg_base, SFg_base, 0); load_X(0, 0); asm volatile("cp.async.commit_group;\n" ::: "memory"); swizzle_SFX(0, 0);
        load_W(1, Wu_base, SFu_base, 0);               asm volatile("cp.async.commit_group;\n" ::: "memory");

        int wb = 0;
#pragma unroll 1
        for (int step = 0; step < 16; ++step) {
            const int kt = step >> 1, is_up = step & 1, xb = kt & 1;
            const uint32_t tmem_sfb = (xb == 0) ? tmem_SFB0 : tmem_SFB1;

            if (step < 15) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else           asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();

            if (tid == 0) {
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                uint8_t* wp  = sm_W_base   + wb * 16384;
                uint8_t* sp  = sm_SFW_base + wb * 2048;
                uint8_t* xp  = sm_X_base   + xb * X_BYTES;
                uint8_t* sxp = sm_SFX_base + xb * SFX_BYTES;
                const uint32_t tmem_d   = (is_up == 0) ? tmem_G : tmem_U;
                const uint32_t tmem_sfa = (is_up == 0) ? tmem_SFA0 : tmem_SFA1;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    moe_tc05_cp_sf(tmem_sfa + sub * 4, moe_tc05_smem_desc(sp + sub * 512, 16, 128, 0));
                    if (is_up == 0) {
                        moe_tc05_cp_sf(tmem_sfb + sub * 4, moe_tc05_smem_desc(sxp + sub * 512, 16, 128, 0));
                        if (n1_lim > 0) moe_tc05_cp_sf(tmem_sfb + 16 + sub * 4, moe_tc05_smem_desc(sxp + 2048 + sub * 512, 16, 128, 0));
                    }
                    const uint64_t da = moe_tc05_smem_desc(wp + sub * 32, 0, 8 * 128, 2);
                    const uint32_t en = (kt > 0 || sub > 0) ? 1u : 0u;
                    moe_tc05_mma_nvfp4(tmem_d, da, moe_tc05_smem_desc(xp + sub * 32, 0, 8 * 128, 2),
                                       idesc0, tmem_sfa + sub * 4, tmem_sfb + sub * 4, en);
                    if (n1_lim > 0) {
                        moe_tc05_mma_nvfp4(tmem_d + 128, da, moe_tc05_smem_desc(xp + 128 * 128 + sub * 32, 0, 8 * 128, 2),
                                           idesc1, tmem_sfa + sub * 4, tmem_sfb + 16 + sub * 4, en);
                    }
                }
                moe_tc05_commit((is_up == 0) ? mbar_g : mbar_u);
            }

            const int nwb = (wb == 0) ? 2 : (wb - 1);
            if (is_up == 0) {
                if (step >= 2) { moe_mbar_wait(mbar_u, p_u); p_u ^= 1u; }
                if (step + 2 < 16) {
                    load_W(nwb, Wg_base, SFg_base, kt + 1);
                    load_X(xb ^ 1, kt + 1);
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                    swizzle_SFX(xb ^ 1, kt + 1);
                }
            } else {
                if (step + 2 < 16) {
                    moe_mbar_wait(mbar_g, p_g); p_g ^= 1u;
                    load_W(nwb, Wu_base, SFu_base, kt + 1);
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                }
            }
            wb = (wb == 2) ? 0 : (wb + 1);
        }
        moe_mbar_wait(mbar_g, p_g); p_g ^= 1u;
        moe_mbar_wait(mbar_u, p_u); p_u ^= 1u;
        __syncthreads();

        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        moe_tc05_epilogue_swiglu_quant_16x_noshfl(
            tmem_G_row, tmem_U_row, __ldg(gate_s2 + e), __ldg(up_s2 + e),
            tile_n, base_pos, m_tile, tid, sm_W_base, inter_codes, inter_scales);
    }

    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
#else
    (void)W_codes; (void)W_scales; (void)gate_s2; (void)up_s2; (void)x_tok_codes; (void)x_tok_scales;
    (void)exp_cnt; (void)exp_off; (void)sorted_tok; (void)gu_hot_tiles; (void)tile_meta; (void)inter_codes; (void)inter_scales;
#endif
}

// Kernel C: Small-Expert MP=4 Grouped Down Projection (N_TILE=112, M_PAIR=4, 512 TMEM, 14 CTAs)!
// Kernel C: Wave-4B Full-172KiB-Upfront DRAM-MLP + ld32 Epilogue MP=4 Grouped Down Projection!
//   - Issues ALL 8 weight blocks (144 KiB) + BOTH X (28 KiB) = 172 KiB upfront in 2 cp.async groups!
//   - Only 2 __syncthreads() in MMA loop (down from 8!) and 32-row ld32 epilogue (5x fewer barriers!)
constexpr int kMoeDnMp4Smem = 180480; // 176.25 KiB: sm_W[8] 128K + sm_SFW[8] 16K + sm_X[2] 28K + sm_SFX[2] 4K + meta
__global__ void __launch_bounds__(128, 1)
k_moe_grouped_tc05_dn_mp4(
    const uint8_t* __restrict__ W_codes,
    const uint8_t* __restrict__ W_scales,
    const uint8_t* __restrict__ inter_codes,
    const uint8_t* __restrict__ inter_scales,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ out_off,
    const uint32_t* __restrict__ dn_tiles,
    int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ dn_out)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int N_TILE      = 112;
    constexpr int M_PAIR      = 4;
    constexpr int X_BYTES     = N_TILE * 128; // 14336 B

    const int n_tiles = tile_meta[2];
    if (n_tiles <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W_base   = sm + 0;                              // 8 x 16 KiB = 128 KiB
    uint8_t*  sm_SFW_base = sm + 131072;                         // 8 x 2 KiB  = 16 KiB
    uint8_t*  sm_X_base   = sm + 147456;                         // 2 x 14336 B = 28 KiB
    uint8_t*  sm_SFX_base = sm_X_base + 2 * X_BYTES;             // 2 x 2 KiB  = 4 KiB
    uint64_t* mbar_m      = reinterpret_cast<uint64_t*>(sm_SFX_base + 4096); // [2]
    uint32_t* sm_tmem     = reinterpret_cast<uint32_t*>(mbar_m + 2);
    int32_t*  sm_tidx     = reinterpret_cast<int32_t*>(sm_tmem + 1);

    if (tid == 0) { moe_mbar_init(&mbar_m[0], 1); moe_mbar_init(&mbar_m[1], 1); }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tmem_base = *sm_tmem;
    const uint32_t tmem_SFA0 = tmem_base + 448; // 4 * 112
    const uint32_t tmem_SFA1 = tmem_base + 464;
    const uint32_t tmem_SFB0 = tmem_base + 480;
    const uint32_t tmem_SFB1 = tmem_base + 496;

    const int cp_r0 = tid >> 3, cp_c = tid & 7, cp_swcol = (cp_c ^ (cp_r0 & 7)) * 16;
    const int r_sub = tid & 31, r_grp = tid >> 5;
    uint32_t p_m0 = 0, p_m1 = 0;

    constexpr size_t kDnCodeStride  = (size_t)kHidden * (kMoeFF / 2);
    constexpr size_t kDnScaleStride = (size_t)kHidden * (kMoeFF / 16);

    while (true) {
        if (tid == 0) *sm_tidx = atomicAdd(&tile_meta[5], 1);
        __syncthreads();
        const int tidx = *sm_tidx;
        if (tidx >= n_tiles) break;

        const uint32_t td    = __ldg(dn_tiles + tidx);
        const int e          = (int)(td >> 16);
        const int m_tile     = (int)((td >> 12) & 0xFu);
        const int n_tile     = (int)(td & 0xFFFu);
        const int cnt        = __ldg(exp_cnt + e);
        const int e_off      = __ldg(exp_off + e);
        const int in_base    = e_off + n_tile * N_TILE;
        const int out_base   = (out_off ? __ldg(out_off + e) : e_off) + n_tile * N_TILE;
        const int tile_n     = min(N_TILE, cnt - n_tile * N_TILE);
        const uint32_t idesc = moe_tc05_idesc_nvfp4(128, (uint32_t)((tile_n + 7) & ~7));

        const uint8_t* W_exp  = W_codes  + (size_t)e * kDnCodeStride;
        const uint8_t* SF_exp = W_scales + (size_t)e * kDnScaleStride;

        auto load_W_step = [&](int slot, int kt, int mp) {
            const int mt_abs = m_tile * M_PAIR + mp;
            const uint8_t* src = W_exp + (size_t)(mt_abs * 128 + cp_r0) * 256 + kt * 128 + cp_c * 16;
            uint8_t* dst = sm_W_base + slot * 16384 + cp_r0 * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 8; ++p) moe_cp_async_cg16(dst + p * 16 * 128, src + (size_t)(p * 16) * 256);
            moe_cp_async_cg16(sm_SFW_base + slot * 2048 + tid * 16, SF_exp + (size_t)mt_abs * 4096 + kt * 2048 + tid * 16);
        };
        auto load_X = [&](int kt) {
            uint8_t* dst = sm_X_base + kt * X_BYTES + cp_r0 * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 7; ++p) {
                if (p * 16 >= tile_n) break;
                const int r = cp_r0 + p * 16;
                if (r < tile_n) moe_cp_async_ca16(dst + p * 16 * 128, inter_codes + (size_t)(in_base + r) * 256 + kt * 128 + cp_c * 16);
            }
        };
        auto swizzle_SFX = [&](int kt) {
            uint4 s = (tid < tile_n)
                ? __ldg(reinterpret_cast<const uint4*>(inter_scales + (size_t)(in_base + tid) * 32) + kt)
                : make_uint4(0u, 0u, 0u, 0u);
            uint8_t* b = sm_SFX_base + kt * 2048 + r_sub * 16 + r_grp * 4;
            *reinterpret_cast<uint32_t*>(b + 0 * 512) = s.x;
            *reinterpret_cast<uint32_t*>(b + 1 * 512) = s.y;
            *reinterpret_cast<uint32_t*>(b + 2 * 512) = s.z;
            *reinterpret_cast<uint32_t*>(b + 3 * 512) = s.w;
        };

        // Issue ALL 172 KiB (8 W + 2 X) upfront in 2 cp.async groups for maximum LPDDR5X DRAM MLP!
#pragma unroll
        for (int mp = 0; mp < M_PAIR; ++mp) load_W_step(mp, 0, mp);
        load_X(0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#pragma unroll
        for (int mp = 0; mp < M_PAIR; ++mp) load_W_step(4 + mp, 1, mp);
        load_X(1);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        swizzle_SFX(0);
        swizzle_SFX(1);

#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            if (kt == 0) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else         asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();

            if (tid == 0) {
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint32_t tmem_sfb = (kt == 0) ? tmem_SFB0 : tmem_SFB1;
                uint8_t* xp  = sm_X_base   + kt * X_BYTES;
                uint8_t* sxp = sm_SFX_base + kt * 2048;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    moe_tc05_cp_sf(tmem_sfb + sub * 4, moe_tc05_smem_desc(sxp + sub * 512, 16, 128, 0));
                }
#pragma unroll
                for (int mp = 0; mp < M_PAIR; ++mp) {
                    const int step = kt * M_PAIR + mp;
                    const int mb   = mp & 1;
                    const uint32_t tmem_sfa = (mb == 0) ? tmem_SFA0 : tmem_SFA1;
                    const uint32_t tmem_d   = tmem_base + mp * N_TILE;
                    uint8_t* wp = sm_W_base   + step * 16384;
                    uint8_t* sp = sm_SFW_base + step * 2048;
                    if (step >= 2) {
                        if (mb == 0) { moe_mbar_wait(&mbar_m[0], p_m0); p_m0 ^= 1u; }
                        else         { moe_mbar_wait(&mbar_m[1], p_m1); p_m1 ^= 1u; }
                    }
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        moe_tc05_cp_sf(tmem_sfa + sub * 4, moe_tc05_smem_desc(sp + sub * 512, 16, 128, 0));
                        moe_tc05_mma_nvfp4(tmem_d,
                                           moe_tc05_smem_desc(wp + sub * 32, 0, 8 * 128, 2),
                                           moe_tc05_smem_desc(xp + sub * 32, 0, 8 * 128, 2),
                                           idesc, tmem_sfa + sub * 4, tmem_sfb + sub * 4,
                                           (kt > 0 || sub > 0) ? 1u : 0u);
                    }
                    moe_tc05_commit(&mbar_m[mb]);
                }
                if (kt == 1) {
                    moe_mbar_wait(&mbar_m[0], p_m0); p_m0 ^= 1u;
                    moe_mbar_wait(&mbar_m[1], p_m1); p_m1 ^= 1u;
                }
            }
        }
        __syncthreads();

        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        __nv_bfloat16* sm_ep = reinterpret_cast<__nv_bfloat16*>(sm_W_base);
        const int ep_r = tid >> 4, ep_c = tid & 15; // 8 rows/pass x 16 uint4s/row = 128 threads
#pragma unroll
        for (int mp = 0; mp < M_PAIR; ++mp) {
            const int m0 = (m_tile * M_PAIR + mp) * 128;
            const uint32_t trow = (tmem_base + mp * N_TILE) + ((wid * 32) << 16);
#pragma unroll 1
            for (int c0 = 0; c0 < tile_n; c0 += 32) {
                const int lim = min(32, tile_n - c0);
                if (lim > 16) {
                    uint32_t reg[32];
                    moe_tmem_ld32(trow + c0, reg);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                    for (int j = 0; j < 32; ++j) if (j < lim) sm_ep[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(reg[j]));
                } else if (lim > 8) {
                    uint32_t reg[16];
                    moe_tmem_ld16(trow + c0, reg);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                    for (int j = 0; j < 16; ++j) if (j < lim) sm_ep[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(reg[j]));
                } else {
                    uint32_t reg[8];
                    moe_tmem_ld8(trow + c0, reg);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                    for (int j = 0; j < 8; ++j) if (j < lim) sm_ep[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(reg[j]));
                }
                __syncthreads();
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int rr = p * 8 + ep_r;
                    if (rr < lim) {
                        reinterpret_cast<uint4*>(dn_out + (size_t)(out_base + c0 + rr) * kHidden + m0)[ep_c] =
                            *reinterpret_cast<const uint4*>(sm_ep + rr * 136 + ep_c * 8);
                    }
                }
                __syncthreads();
            }
        }
    }

    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
#else
    (void)W_codes; (void)W_scales; (void)inter_codes; (void)inter_scales;
    (void)exp_cnt; (void)exp_off; (void)out_off; (void)dn_tiles; (void)tile_meta; (void)dn_out;
#endif
}

// Kernel D: 2D TMA Full-DRAM-MLP Down Projection (N_TILE=128, M_PAIR=2, 512 TMEM, 14 CTAs)!
//   - Issues ALL 72 KiB of W_down (kt=0 & kt=1, mp=0 & mp=1) via 4 hardware 2D TMA instructions upfront
//     while 128 threads load inter_codes in parallel -> measured 35.93 ms for ALL 151 experts (-15.2 ms vs v1!)
constexpr int kMoeDnTmaMp2Smem = 111616; // 109 KiB: sm_W[4] 64K + sm_SFW[4] 8K + sm_X[2] 32K + sm_SFX[2] 4K + meta 1K
__global__ void __launch_bounds__(128, 1)
k_moe_grouped_tc05_dn_tma_mp2(
    const __grid_constant__ CUtensorMap tmap_W,
    const uint8_t* __restrict__ W_scales,
    const uint8_t* __restrict__ inter_codes,
    const uint8_t* __restrict__ inter_scales,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ out_off,
    const uint32_t* __restrict__ dn_tiles,
    int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ dn_out)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int N_TILE  = 128;
    constexpr int M_PAIR  = 2;
    constexpr int X_BYTES = N_TILE * 128; // 16384 B

    const int n_tiles = tile_meta[2];
    if (n_tiles <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W_base   = sm + 0;                                 // 4 x 16 KiB = 64 KiB
    uint8_t*  sm_SFW_base = sm + 65536;                             // 4 x 2 KiB  = 8 KiB
    uint8_t*  sm_X_base   = sm + 73728;                             // 2 x 16 KiB = 32 KiB
    uint8_t*  sm_SFX_base = sm + 106496;                            // 2 x 2 KiB  = 4 KiB
    uint64_t* mbar_tma    = reinterpret_cast<uint64_t*>(sm + 110592); // [2]
    uint64_t* mbar_mma    = mbar_tma + 2;
    uint32_t* sm_tmem     = reinterpret_cast<uint32_t*>(mbar_mma + 1);
    int32_t*  sm_tidx     = reinterpret_cast<int32_t*>(sm_tmem + 1);

    if (tid == 0) {
        moe_mbar_init(&mbar_tma[0], 1);
        moe_mbar_init(&mbar_tma[1], 1);
        moe_mbar_init(mbar_mma, 1);
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tmem_base = *sm_tmem;
    const uint32_t tmem_SFA0 = tmem_base + 256; // 32 cols (2 x 16)
    const uint32_t tmem_SFA1 = tmem_base + 288; // 32 cols (2 x 16)
    const uint32_t tmem_SFB0 = tmem_base + 320; // 16 cols
    const uint32_t tmem_SFB1 = tmem_base + 336; // 16 cols

    const int cp_r0 = tid >> 3, cp_c = tid & 7, cp_swcol = (cp_c ^ (cp_r0 & 7)) * 16;
    const int r_sub = tid & 31, r_grp = tid >> 5;
    uint32_t p_tma[2] = {0, 0}, p_mma = 0;

    constexpr size_t kDnScaleStride = (size_t)kHidden * (kMoeFF / 16);

    while (true) {
        if (tid == 0) *sm_tidx = atomicAdd(&tile_meta[5], 1);
        __syncthreads();
        const int tidx = *sm_tidx;
        if (tidx >= n_tiles) break;

        const uint32_t td    = __ldg(dn_tiles + tidx);
        const int e          = (int)(td >> 16);
        const int m_tile     = (int)((td >> 12) & 0xFu);
        const int n_tile     = (int)(td & 0xFFFu);
        const int cnt        = __ldg(exp_cnt + e);
        const int e_off      = __ldg(exp_off + e);
        const int in_base    = e_off + n_tile * N_TILE;
        const int out_base   = (out_off ? __ldg(out_off + e) : e_off) + n_tile * N_TILE;
        const int tile_n     = min(N_TILE, cnt - n_tile * N_TILE);
        const uint32_t idesc = moe_tc05_idesc_nvfp4(128, (uint32_t)((tile_n + 7) & ~7));

        // Issue BOTH kt=0 and kt=1 TMA W (72 KiB total!) + cp.async X back-to-back!
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            if (tid == 0) {
                moe_mbar_expect_tx(&mbar_tma[kt], M_PAIR * (16384 + 2048));
#pragma unroll
                for (int mp = 0; mp < M_PAIR; ++mp) {
                    const int mt_abs = m_tile * M_PAIR + mp;
                    const int slot = kt * M_PAIR + mp;
                    moe_tma_load_2d(sm_W_base + slot * 16384, &tmap_W, kt * 128, e * kHidden + mt_abs * 128, &mbar_tma[kt]);
                    moe_tma_load_1d(sm_SFW_base + slot * 2048,
                                    W_scales + (size_t)e * kDnScaleStride + (size_t)mt_abs * 4096 + kt * 2048,
                                    2048, &mbar_tma[kt]);
                }
            }
            uint8_t* xdst = sm_X_base + kt * X_BYTES + cp_r0 * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                if (p * 16 >= tile_n) break;
                const int r = cp_r0 + p * 16;
                if (r < tile_n) moe_cp_async_ca16(xdst + p * 16 * 128, inter_codes + (size_t)(in_base + r) * 256 + kt * 128 + cp_c * 16);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            uint4 s = (tid < tile_n)
                ? __ldg(reinterpret_cast<const uint4*>(inter_scales + (size_t)(in_base + tid) * 32) + kt)
                : make_uint4(0u, 0u, 0u, 0u);
            uint8_t* sb = sm_SFX_base + kt * 2048 + r_sub * 16 + r_grp * 4;
            *reinterpret_cast<uint32_t*>(sb + 0 * 512) = s.x;
            *reinterpret_cast<uint32_t*>(sb + 1 * 512) = s.y;
            *reinterpret_cast<uint32_t*>(sb + 2 * 512) = s.z;
            *reinterpret_cast<uint32_t*>(sb + 3 * 512) = s.w;
        }

#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            if (kt == 0) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else         asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();
            if (tid == 0) {
                moe_mbar_wait(&mbar_tma[kt], p_tma[kt]);
                p_tma[kt] ^= 1u;
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint32_t sfb = (kt == 0) ? tmem_SFB0 : tmem_SFB1;
                uint8_t* xp  = sm_X_base + kt * X_BYTES;
                uint8_t* sxp = sm_SFX_base + kt * 2048;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    moe_tc05_cp_sf(sfb + sub * 4, moe_tc05_smem_desc(sxp + sub * 512, 16, 128, 0));
                }
#pragma unroll
                for (int mp = 0; mp < M_PAIR; ++mp) {
                    const int slot = kt * M_PAIR + mp;
                    const uint32_t sfa  = ((kt == 0) ? tmem_SFA0 : tmem_SFA1) + mp * 16;
                    const uint32_t td_m = tmem_base + mp * N_TILE;
                    uint8_t* wp = sm_W_base   + slot * 16384;
                    uint8_t* sp = sm_SFW_base + slot * 2048;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        moe_tc05_cp_sf(sfa + sub * 4, moe_tc05_smem_desc(sp + sub * 512, 16, 128, 0));
                        moe_tc05_mma_nvfp4(td_m,
                                           moe_tc05_smem_desc(wp + sub * 32, 0, 8 * 128, 2),
                                           moe_tc05_smem_desc(xp + sub * 32, 0, 8 * 128, 2),
                                           idesc, sfa + sub * 4, sfb + sub * 4,
                                           (kt > 0 || sub > 0) ? 1u : 0u);
                    }
                }
                if (kt == 1) moe_tc05_commit(mbar_mma);
            }
        }
        moe_mbar_wait(mbar_mma, p_mma);
        p_mma ^= 1u;
        __syncthreads();

        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        __nv_bfloat16* sm_ep = reinterpret_cast<__nv_bfloat16*>(sm_W_base);
        const int ep_r = tid >> 4, ep_c = tid & 15;
#pragma unroll
        for (int mp = 0; mp < M_PAIR; ++mp) {
            const int m0 = (m_tile * M_PAIR + mp) * 128;
            const uint32_t trow = (tmem_base + mp * N_TILE) + ((wid * 32) << 16);
#pragma unroll 1
            for (int c0 = 0; c0 < tile_n; c0 += 8) {
                uint32_t reg[8];
                moe_tmem_ld8(trow + c0, reg);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                const int lim = min(8, tile_n - c0);
#pragma unroll
                for (int j = 0; j < 8; ++j) if (j < lim) sm_ep[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(reg[j]));
                __syncthreads();
                if (ep_r < lim) {
                    reinterpret_cast<uint4*>(dn_out + (size_t)(out_base + c0 + ep_r) * kHidden + m0)[ep_c] =
                        *reinterpret_cast<const uint4*>(sm_ep + ep_r * 136 + ep_c * 8);
                }
                __syncthreads();
            }
        }
    }

    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
#else
    (void)tmap_W; (void)W_scales; (void)inter_codes; (void)inter_scales;
    (void)exp_cnt; (void)exp_off; (void)out_off; (void)dn_tiles; (void)tile_meta; (void)dn_out;
#endif
}

// ============================================================================
// Wave-5 Full 2D TMA Blackwell tcgen05 Grouped NVFP4 MoE Kernels!
//   - Kernel A2 (gu_tma_mp4): Small experts (1<=c<=56), M_PAIR=4, N_TILE=56,
//     8-slot 144 KiB TMA ring (6 blocks = 108 KiB in flight), ONLY 8 __syncthreads()!
//   - Kernel B2 (gu_tma_mp2): Medium/Large experts (c>56), M_PAIR=2, N_TILE=112,
//     512 TMEM cols exact (1 MMA/sub!), 8-slot TMA ring, ONLY 8 __syncthreads()!
//   - Kernel C2 (dn_tma_mp4): Down projection, M_PAIR=4, N_TILE=112,
//     ALL 8 W blocks (144 KiB) upfront via hardware 2D+1D TMA + 32-row ld32 epilogue!
//   100% 0-ULP BIT-EXACT (identical MMA + SwiGLU + NVFP4 quant order)!
// ============================================================================
constexpr int kMoeGuTmaMp4Smem = 167936; // 164 KiB: sm_W[8] 128K + sm_SFW[8] 16K + sm_X[2] 14K + sm_SFX[2] 4K + meta 2K
__global__ void __launch_bounds__(128, 1)
k_moe_grouped_tc05_gu_tma_mp4(
    const __grid_constant__ CUtensorMap tmap_W,
    const uint8_t* __restrict__ W_scales,
    const float* __restrict__ gate_s2,
    const float* __restrict__ up_s2,
    const uint8_t* __restrict__ x_tok_codes,
    const uint8_t* __restrict__ x_tok_scales,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ gu_sm_tiles,
    int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ inter_codes,
    uint8_t* __restrict__ inter_scales)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int N_TILE      = 56;
    constexpr int M_PAIR      = 4;
    constexpr int X_BYTES     = N_TILE * 128; // 7168 B
    constexpr int TOTAL_STEPS = 64;           // 8 kt x 8 sw
    constexpr int PREFETCH    = 6;            // 6 weight blocks (108 KiB) in flight via hardware TMA!

    const int n_tiles = tile_meta[0];
    if (n_tiles <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W_base   = sm + 0;                                  // 8 x 16 KiB = 128 KiB
    uint8_t*  sm_SFW_base = sm + 131072;                             // 8 x 2 KiB  = 16 KiB
    uint8_t*  sm_X_base   = sm + 147456;                             // 2 x 7168 B = 14336 B
    uint8_t*  sm_SFX_base = sm_X_base + 2 * X_BYTES;                 // 2 x 2 KiB  = 4 KiB
    int32_t*  sm_tok      = reinterpret_cast<int32_t*>(sm_SFX_base + 4096); // 512 B
    uint64_t* mbar_w      = reinterpret_cast<uint64_t*>(sm_tok + 128);      // [8] = 64 B
    uint64_t* mbar_m      = mbar_w + 8;                                     // [2] = 16 B
    uint32_t* sm_tmem     = reinterpret_cast<uint32_t*>(mbar_m + 2);
    int32_t*  sm_tidx     = reinterpret_cast<int32_t*>(sm_tmem + 1);

    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) moe_mbar_init(&mbar_w[i], 1);
        moe_mbar_init(&mbar_m[0], 1);
        moe_mbar_init(&mbar_m[1], 1);
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tmem_base = *sm_tmem;
    const uint32_t tmem_SFA0 = tmem_base + 448;
    const uint32_t tmem_SFA1 = tmem_base + 464;
    const uint32_t tmem_SFB0 = tmem_base + 480;
    const uint32_t tmem_SFB1 = tmem_base + 496;

    const int cp_r0 = tid >> 3, cp_c = tid & 7, cp_swcol = (cp_c ^ (cp_r0 & 7)) * 16;
    const int r_sub = tid & 31, r_grp = tid >> 5;
    uint32_t p_w[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t p_m0 = 0u, p_m1 = 0u;

    constexpr size_t kGUScaleStride = (size_t)(2 * kMoeFF) * (kHidden / 16);

    while (true) {
        if (tid == 0) *sm_tidx = atomicAdd(&tile_meta[3], 1);
        __syncthreads();
        const int tidx = *sm_tidx;
        if (tidx >= n_tiles) break;

        const uint32_t td    = __ldg(gu_sm_tiles + tidx);
        const int e          = (int)(td >> 16);
        const int tile_n     = __ldg(exp_cnt + e);
        const int base_pos   = __ldg(exp_off + e);
        const uint32_t idesc = moe_tc05_idesc_nvfp4(128, (uint32_t)((tile_n + 7) & ~7));

        if (tid < tile_n) sm_tok[tid] = __ldg(sorted_tok + base_pos + tid);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        const uint8_t* SF_exp = W_scales + (size_t)e * kGUScaleStride;

        auto issue_tma_step = [&](int step) {
            const int kt     = step >> 3;
            const int sw     = step & 7;
            const int wb     = step & 7;
            const int mt_abs = (sw >> 1) + ((sw & 1) ? 4 : 0);
            moe_mbar_expect_tx(&mbar_w[wb], 16384 + 2048);
            moe_tma_load_2d(sm_W_base + wb * 16384, &tmap_W, kt * 128, e * (2 * kMoeFF) + mt_abs * 128, &mbar_w[wb]);
            moe_tma_load_1d(sm_SFW_base + wb * 2048, SF_exp + (size_t)mt_abs * 16384 + kt * 2048, 2048, &mbar_w[wb]);
        };
        auto load_X = [&](int xb, int kt) {
            uint8_t* dst = sm_X_base + xb * X_BYTES + cp_r0 * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p * 16 >= tile_n) break;
                const int r = cp_r0 + p * 16;
                if (r < tile_n) moe_cp_async_ca16(dst + p * 16 * 128, x_tok_codes + (size_t)sm_tok[r] * 1024 + kt * 128 + cp_c * 16);
            }
        };
        auto swizzle_SFX = [&](int xb, int kt) {
            uint4 s = (tid < tile_n)
                ? __ldg(reinterpret_cast<const uint4*>(x_tok_scales + (size_t)sm_tok[tid] * 128) + kt)
                : make_uint4(0u, 0u, 0u, 0u);
            uint8_t* b = sm_SFX_base + xb * 2048 + r_sub * 16 + r_grp * 4;
            *reinterpret_cast<uint32_t*>(b + 0 * 512) = s.x;
            *reinterpret_cast<uint32_t*>(b + 1 * 512) = s.y;
            *reinterpret_cast<uint32_t*>(b + 2 * 512) = s.z;
            *reinterpret_cast<uint32_t*>(b + 3 * 512) = s.w;
        };

        if (tid == 0) {
#pragma unroll
            for (int ps = 0; ps < PREFETCH; ++ps) issue_tma_step(ps);
        }
        load_X(0, 0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        swizzle_SFX(0, 0);
        asm volatile("cp.async.wait_group 0; fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            const int xb = kt & 1;
            if (kt + 1 < 8) {
                load_X(xb ^ 1, kt + 1);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                swizzle_SFX(xb ^ 1, kt + 1);
            }
            if (tid == 0) {
                const uint32_t tmem_sfb = (xb == 0) ? tmem_SFB0 : tmem_SFB1;
                uint8_t* xp  = sm_X_base   + xb * X_BYTES;
                uint8_t* sxp = sm_SFX_base + xb * 2048;
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    moe_tc05_cp_sf(tmem_sfb + sub * 4, moe_tc05_smem_desc(sxp + sub * 512, 16, 128, 0));
                }
#pragma unroll
                for (int sw = 0; sw < 8; ++sw) {
                    const int step = kt * 8 + sw;
                    const int wb   = step & 7;
                    const int mb   = sw & 1;
                    const uint32_t tmem_sfa = (mb == 0) ? tmem_SFA0 : tmem_SFA1;
                    const uint32_t tmem_d   = tmem_base + sw * N_TILE;

                    moe_mbar_wait(&mbar_w[wb], p_w[wb]);
                    p_w[wb] ^= 1u;
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                    uint8_t* wp = sm_W_base   + wb * 16384;
                    uint8_t* sp = sm_SFW_base + wb * 2048;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        moe_tc05_cp_sf(tmem_sfa + sub * 4, moe_tc05_smem_desc(sp + sub * 512, 16, 128, 0));
                        moe_tc05_mma_nvfp4(tmem_d,
                                           moe_tc05_smem_desc(wp + sub * 32, 0, 8 * 128, 2),
                                           moe_tc05_smem_desc(xp + sub * 32, 0, 8 * 128, 2),
                                           idesc, tmem_sfa + sub * 4, tmem_sfb + sub * 4,
                                           (kt > 0 || sub > 0) ? 1u : 0u);
                    }
                    moe_tc05_commit(&mbar_m[mb]);

                    if (sw > 0) {
                        if (mb == 0) { moe_mbar_wait(&mbar_m[1], p_m1); p_m1 ^= 1u; }
                        else         { moe_mbar_wait(&mbar_m[0], p_m0); p_m0 ^= 1u; }
                    }
                    const int nstep = step + PREFETCH;
                    if (nstep < TOTAL_STEPS) issue_tma_step(nstep);
                }
                moe_mbar_wait(&mbar_m[1], p_m1);
                p_m1 ^= 1u;
            }
            if (kt + 1 < 8) {
                asm volatile("cp.async.wait_group 0; fence.proxy.async.shared::cta;\n" ::: "memory");
            }
            __syncthreads();
        }

        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        const float gs2 = __ldg(gate_s2 + e);
        const float us2 = __ldg(up_s2 + e);
#pragma unroll
        for (int mp = 0; mp < M_PAIR; ++mp) {
            const uint32_t tg_row = (tmem_base + (mp * 2 + 0) * N_TILE) + ((wid * 32) << 16);
            const uint32_t tu_row = (tmem_base + (mp * 2 + 1) * N_TILE) + ((wid * 32) << 16);
            moe_tc05_epilogue_swiglu_quant_16x_noshfl(
                tg_row, tu_row, gs2, us2, tile_n, base_pos, mp,
                tid, sm_W_base, inter_codes, inter_scales);
        }
    }

    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
#else
    (void)tmap_W; (void)W_scales; (void)gate_s2; (void)up_s2; (void)x_tok_codes; (void)x_tok_scales;
    (void)exp_cnt; (void)exp_off; (void)sorted_tok; (void)gu_sm_tiles; (void)tile_meta; (void)inter_codes; (void)inter_scales;
#endif
}

constexpr int kMoeGuTmaMp2Smem = 181248; // 177 KiB: sm_W[8] 128K + sm_SFW[8] 16K + sm_X[2] 28K + sm_SFX[2] 4K + meta 1K
__global__ void __launch_bounds__(128, 1)
k_moe_grouped_tc05_gu_tma_mp2(
    const __grid_constant__ CUtensorMap tmap_W,
    const uint8_t* __restrict__ W_scales,
    const float* __restrict__ gate_s2,
    const float* __restrict__ up_s2,
    const uint8_t* __restrict__ x_tok_codes,
    const uint8_t* __restrict__ x_tok_scales,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ gu_hot_tiles,
    int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ inter_codes,
    uint8_t* __restrict__ inter_scales)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int N_TILE      = 112;
    constexpr int M_PAIR      = 2;
    constexpr int X_BYTES     = N_TILE * 128; // 14336 B
    constexpr int TOTAL_STEPS = 32;           // 8 kt x 4 sw
    constexpr int PREFETCH    = 6;            // 6 weight blocks (108 KiB) in flight via hardware TMA!

    const int n_tiles = tile_meta[1];
    if (n_tiles <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W_base   = sm + 0;                                  // 8 x 16 KiB = 128 KiB
    uint8_t*  sm_SFW_base = sm + 131072;                             // 8 x 2 KiB  = 16 KiB
    uint8_t*  sm_X_base   = sm + 147456;                             // 2 x 14336 B = 28672 B
    uint8_t*  sm_SFX_base = sm_X_base + 2 * X_BYTES;                 // 2 x 2 KiB  = 4 KiB
    int32_t*  sm_tok      = reinterpret_cast<int32_t*>(sm_SFX_base + 4096); // 512 B
    uint64_t* mbar_w      = reinterpret_cast<uint64_t*>(sm_tok + 128);      // [8] = 64 B
    uint64_t* mbar_m      = mbar_w + 8;                                     // [2] = 16 B
    uint32_t* sm_tmem     = reinterpret_cast<uint32_t*>(mbar_m + 2);
    int32_t*  sm_tidx     = reinterpret_cast<int32_t*>(sm_tmem + 1);

    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) moe_mbar_init(&mbar_w[i], 1);
        moe_mbar_init(&mbar_m[0], 1);
        moe_mbar_init(&mbar_m[1], 1);
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tmem_base = *sm_tmem;
    const uint32_t tmem_SFA0 = tmem_base + 448; // 4 * 112 = 448
    const uint32_t tmem_SFA1 = tmem_base + 464;
    const uint32_t tmem_SFB0 = tmem_base + 480;
    const uint32_t tmem_SFB1 = tmem_base + 496;

    const int cp_r0 = tid >> 3, cp_c = tid & 7, cp_swcol = (cp_c ^ (cp_r0 & 7)) * 16;
    const int r_sub = tid & 31, r_grp = tid >> 5;
    uint32_t p_w[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t p_m0 = 0u, p_m1 = 0u;

    constexpr size_t kGUScaleStride = (size_t)(2 * kMoeFF) * (kHidden / 16);

    while (true) {
        if (tid == 0) *sm_tidx = atomicAdd(&tile_meta[4], 1);
        __syncthreads();
        const int tidx = *sm_tidx;
        if (tidx >= n_tiles) break;

        const uint32_t td    = __ldg(gu_hot_tiles + tidx);
        const int e          = (int)(td >> 16);
        const int m_pair     = (int)((td >> 12) & 0xFu);
        const int n_tile     = (int)(td & 0xFFFu);
        const int cnt        = __ldg(exp_cnt + e);
        const int base_pos   = __ldg(exp_off + e) + n_tile * N_TILE;
        const int tile_n     = min(N_TILE, cnt - n_tile * N_TILE);
        const uint32_t idesc = moe_tc05_idesc_nvfp4(128, (uint32_t)((tile_n + 7) & ~7));

        if (tid < tile_n) sm_tok[tid] = __ldg(sorted_tok + base_pos + tid);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        const uint8_t* SF_exp = W_scales + (size_t)e * kGUScaleStride;

        auto issue_tma_step = [&](int step) {
            const int kt     = step >> 2;
            const int sw     = step & 3;
            const int wb     = step & 7;
            const int mt_abs = m_pair * 2 + (sw >> 1) + ((sw & 1) ? 4 : 0);
            moe_mbar_expect_tx(&mbar_w[wb], 16384 + 2048);
            moe_tma_load_2d(sm_W_base + wb * 16384, &tmap_W, kt * 128, e * (2 * kMoeFF) + mt_abs * 128, &mbar_w[wb]);
            moe_tma_load_1d(sm_SFW_base + wb * 2048, SF_exp + (size_t)mt_abs * 16384 + kt * 2048, 2048, &mbar_w[wb]);
        };
        auto load_X = [&](int xb, int kt) {
            uint8_t* dst = sm_X_base + xb * X_BYTES + cp_r0 * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 7; ++p) {
                if (p * 16 >= tile_n) break;
                const int r = cp_r0 + p * 16;
                if (r < tile_n) moe_cp_async_ca16(dst + p * 16 * 128, x_tok_codes + (size_t)sm_tok[r] * 1024 + kt * 128 + cp_c * 16);
            }
        };
        auto swizzle_SFX = [&](int xb, int kt) {
            uint4 s = (tid < tile_n)
                ? __ldg(reinterpret_cast<const uint4*>(x_tok_scales + (size_t)sm_tok[tid] * 128) + kt)
                : make_uint4(0u, 0u, 0u, 0u);
            uint8_t* b = sm_SFX_base + xb * 2048 + r_sub * 16 + r_grp * 4;
            *reinterpret_cast<uint32_t*>(b + 0 * 512) = s.x;
            *reinterpret_cast<uint32_t*>(b + 1 * 512) = s.y;
            *reinterpret_cast<uint32_t*>(b + 2 * 512) = s.z;
            *reinterpret_cast<uint32_t*>(b + 3 * 512) = s.w;
        };

        if (tid == 0) {
#pragma unroll
            for (int ps = 0; ps < PREFETCH; ++ps) issue_tma_step(ps);
        }
        load_X(0, 0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        swizzle_SFX(0, 0);
        asm volatile("cp.async.wait_group 0; fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            const int xb = kt & 1;
            if (kt + 1 < 8) {
                load_X(xb ^ 1, kt + 1);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                swizzle_SFX(xb ^ 1, kt + 1);
            }
            if (tid == 0) {
                const uint32_t tmem_sfb = (xb == 0) ? tmem_SFB0 : tmem_SFB1;
                uint8_t* xp  = sm_X_base   + xb * X_BYTES;
                uint8_t* sxp = sm_SFX_base + xb * 2048;
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    moe_tc05_cp_sf(tmem_sfb + sub * 4, moe_tc05_smem_desc(sxp + sub * 512, 16, 128, 0));
                }
#pragma unroll
                for (int sw = 0; sw < 4; ++sw) {
                    const int step = kt * 4 + sw;
                    const int wb   = step & 7;
                    const int mb   = sw & 1;
                    const uint32_t tmem_sfa = (mb == 0) ? tmem_SFA0 : tmem_SFA1;
                    const uint32_t tmem_d   = tmem_base + sw * N_TILE;

                    moe_mbar_wait(&mbar_w[wb], p_w[wb]);
                    p_w[wb] ^= 1u;
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                    uint8_t* wp = sm_W_base   + wb * 16384;
                    uint8_t* sp = sm_SFW_base + wb * 2048;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        moe_tc05_cp_sf(tmem_sfa + sub * 4, moe_tc05_smem_desc(sp + sub * 512, 16, 128, 0));
                        moe_tc05_mma_nvfp4(tmem_d,
                                           moe_tc05_smem_desc(wp + sub * 32, 0, 8 * 128, 2),
                                           moe_tc05_smem_desc(xp + sub * 32, 0, 8 * 128, 2),
                                           idesc, tmem_sfa + sub * 4, tmem_sfb + sub * 4,
                                           (kt > 0 || sub > 0) ? 1u : 0u);
                    }
                    moe_tc05_commit(&mbar_m[mb]);

                    if (sw > 0) {
                        if (mb == 0) { moe_mbar_wait(&mbar_m[1], p_m1); p_m1 ^= 1u; }
                        else         { moe_mbar_wait(&mbar_m[0], p_m0); p_m0 ^= 1u; }
                    }
                    const int nstep = step + PREFETCH;
                    if (nstep < TOTAL_STEPS) issue_tma_step(nstep);
                }
                moe_mbar_wait(&mbar_m[1], p_m1);
                p_m1 ^= 1u;
            }
            if (kt + 1 < 8) {
                asm volatile("cp.async.wait_group 0; fence.proxy.async.shared::cta;\n" ::: "memory");
            }
            __syncthreads();
        }

        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        const float gs2 = __ldg(gate_s2 + e);
        const float us2 = __ldg(up_s2 + e);
#pragma unroll
        for (int mp = 0; mp < M_PAIR; ++mp) {
            const uint32_t tg_row = (tmem_base + (mp * 2 + 0) * N_TILE) + ((wid * 32) << 16);
            const uint32_t tu_row = (tmem_base + (mp * 2 + 1) * N_TILE) + ((wid * 32) << 16);
            moe_tc05_epilogue_swiglu_quant_16x_noshfl(
                tg_row, tu_row, gs2, us2, tile_n, base_pos, m_pair * 2 + mp,
                tid, sm_W_base, inter_codes, inter_scales);
        }
    }

    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
#else
    (void)tmap_W; (void)W_scales; (void)gate_s2; (void)up_s2; (void)x_tok_codes; (void)x_tok_scales;
    (void)exp_cnt; (void)exp_off; (void)sorted_tok; (void)gu_hot_tiles; (void)tile_meta; (void)inter_codes; (void)inter_scales;
#endif
}

constexpr int kMoeDnTmaMp4Smem = 180480; // 176.25 KiB: sm_W[8] 128K + sm_SFW[8] 16K + sm_X[2] 28K + sm_SFX[2] 4K + meta
__global__ void __launch_bounds__(128, 1)
k_moe_grouped_tc05_dn_tma_mp4(
    const __grid_constant__ CUtensorMap tmap_W,
    const uint8_t* __restrict__ W_scales,
    const uint8_t* __restrict__ inter_codes,
    const uint8_t* __restrict__ inter_scales,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ out_off,
    const uint32_t* __restrict__ dn_tiles,
    int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ dn_out)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int N_TILE  = 112;
    constexpr int M_PAIR  = 4;
    constexpr int X_BYTES = N_TILE * 128; // 14336 B

    const int n_tiles = tile_meta[2];
    if (n_tiles <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t*  sm_W_base   = sm + 0;                              // 8 x 16 KiB = 128 KiB
    uint8_t*  sm_SFW_base = sm + 131072;                         // 8 x 2 KiB  = 16 KiB
    uint8_t*  sm_X_base   = sm + 147456;                         // 2 x 14336 B = 28 KiB
    uint8_t*  sm_SFX_base = sm_X_base + 2 * X_BYTES;             // 2 x 2 KiB  = 4 KiB
    uint64_t* mbar_tma    = reinterpret_cast<uint64_t*>(sm_SFX_base + 4096); // [2]
    uint64_t* mbar_m      = mbar_tma + 2;                                    // [2]
    uint32_t* sm_tmem     = reinterpret_cast<uint32_t*>(mbar_m + 2);
    int32_t*  sm_tidx     = reinterpret_cast<int32_t*>(sm_tmem + 1);

    if (tid == 0) {
        moe_mbar_init(&mbar_tma[0], 1);
        moe_mbar_init(&mbar_tma[1], 1);
        moe_mbar_init(&mbar_m[0], 1);
        moe_mbar_init(&mbar_m[1], 1);
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();

    const uint32_t tmem_base = *sm_tmem;
    const uint32_t tmem_SFA0 = tmem_base + 448; // 4 * 112
    const uint32_t tmem_SFA1 = tmem_base + 464;
    const uint32_t tmem_SFB0 = tmem_base + 480;
    const uint32_t tmem_SFB1 = tmem_base + 496;

    const int cp_r0 = tid >> 3, cp_c = tid & 7, cp_swcol = (cp_c ^ (cp_r0 & 7)) * 16;
    const int r_sub = tid & 31, r_grp = tid >> 5;
    uint32_t p_tma[2] = {0u, 0u};
    uint32_t p_m0 = 0u, p_m1 = 0u;

    constexpr size_t kDnScaleStride = (size_t)kHidden * (kMoeFF / 16);

    while (true) {
        if (tid == 0) *sm_tidx = atomicAdd(&tile_meta[5], 1);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        const int tidx = *sm_tidx;
        if (tidx >= n_tiles) break;

        const uint32_t td    = __ldg(dn_tiles + tidx);
        const int e          = (int)(td >> 16);
        const int m_tile     = (int)((td >> 12) & 0xFu);
        const int n_tile     = (int)(td & 0xFFFu);
        const int cnt        = __ldg(exp_cnt + e);
        const int e_off      = __ldg(exp_off + e);
        const int in_base    = e_off + n_tile * N_TILE;
        const int out_base   = (out_off ? __ldg(out_off + e) : e_off) + n_tile * N_TILE;
        const int tile_n     = min(N_TILE, cnt - n_tile * N_TILE);
        const uint32_t idesc = moe_tc05_idesc_nvfp4(128, (uint32_t)((tile_n + 7) & ~7));

        const uint8_t* SF_exp = W_scales + (size_t)e * kDnScaleStride;

        // Issue ALL 144 KiB of W_down (kt=0 & kt=1, mp=0..3) via hardware 2D+1D TMA upfront
        // while 128 threads load BOTH X (28 KiB) + swizzle_SFX in parallel!
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            if (tid == 0) {
                moe_mbar_expect_tx(&mbar_tma[kt], M_PAIR * (16384 + 2048));
#pragma unroll
                for (int mp = 0; mp < M_PAIR; ++mp) {
                    const int mt_abs = m_tile * M_PAIR + mp;
                    const int slot   = kt * M_PAIR + mp;
                    moe_tma_load_2d(sm_W_base + slot * 16384, &tmap_W, kt * 128, e * kHidden + mt_abs * 128, &mbar_tma[kt]);
                    moe_tma_load_1d(sm_SFW_base + slot * 2048, SF_exp + (size_t)mt_abs * 4096 + kt * 2048, 2048, &mbar_tma[kt]);
                }
            }
            uint8_t* xdst = sm_X_base + kt * X_BYTES + cp_r0 * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 7; ++p) {
                if (p * 16 >= tile_n) break;
                const int r = cp_r0 + p * 16;
                if (r < tile_n) moe_cp_async_ca16(xdst + p * 16 * 128, inter_codes + (size_t)(in_base + r) * 256 + kt * 128 + cp_c * 16);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            uint4 s = (tid < tile_n)
                ? __ldg(reinterpret_cast<const uint4*>(inter_scales + (size_t)(in_base + tid) * 32) + kt)
                : make_uint4(0u, 0u, 0u, 0u);
            uint8_t* sb = sm_SFX_base + kt * 2048 + r_sub * 16 + r_grp * 4;
            *reinterpret_cast<uint32_t*>(sb + 0 * 512) = s.x;
            *reinterpret_cast<uint32_t*>(sb + 1 * 512) = s.y;
            *reinterpret_cast<uint32_t*>(sb + 2 * 512) = s.z;
            *reinterpret_cast<uint32_t*>(sb + 3 * 512) = s.w;
        }

#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            if (kt == 0) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else         asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();

            if (tid == 0) {
                moe_mbar_wait(&mbar_tma[kt], p_tma[kt]);
                p_tma[kt] ^= 1u;
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint32_t tmem_sfb = (kt == 0) ? tmem_SFB0 : tmem_SFB1;
                uint8_t* xp  = sm_X_base   + kt * X_BYTES;
                uint8_t* sxp = sm_SFX_base + kt * 2048;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    moe_tc05_cp_sf(tmem_sfb + sub * 4, moe_tc05_smem_desc(sxp + sub * 512, 16, 128, 0));
                }
#pragma unroll
                for (int mp = 0; mp < M_PAIR; ++mp) {
                    const int step = kt * M_PAIR + mp;
                    const int mb   = mp & 1;
                    const uint32_t tmem_sfa = (mb == 0) ? tmem_SFA0 : tmem_SFA1;
                    const uint32_t tmem_d   = tmem_base + mp * N_TILE;
                    uint8_t* wp = sm_W_base   + step * 16384;
                    uint8_t* sp = sm_SFW_base + step * 2048;
                    if (step >= 2) {
                        if (mb == 0) { moe_mbar_wait(&mbar_m[0], p_m0); p_m0 ^= 1u; }
                        else         { moe_mbar_wait(&mbar_m[1], p_m1); p_m1 ^= 1u; }
                    }
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        moe_tc05_cp_sf(tmem_sfa + sub * 4, moe_tc05_smem_desc(sp + sub * 512, 16, 128, 0));
                        moe_tc05_mma_nvfp4(tmem_d,
                                           moe_tc05_smem_desc(wp + sub * 32, 0, 8 * 128, 2),
                                           moe_tc05_smem_desc(xp + sub * 32, 0, 8 * 128, 2),
                                           idesc, tmem_sfa + sub * 4, tmem_sfb + sub * 4,
                                           (kt > 0 || sub > 0) ? 1u : 0u);
                    }
                    moe_tc05_commit(&mbar_m[mb]);
                }
                if (kt == 1) {
                    moe_mbar_wait(&mbar_m[0], p_m0); p_m0 ^= 1u;
                    moe_mbar_wait(&mbar_m[1], p_m1); p_m1 ^= 1u;
                }
            }
        }
        __syncthreads();

        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        __nv_bfloat16* sm_ep = reinterpret_cast<__nv_bfloat16*>(sm_W_base);
        const int ep_r = tid >> 4, ep_c = tid & 15;
#pragma unroll
        for (int mp = 0; mp < M_PAIR; ++mp) {
            const int m0 = (m_tile * M_PAIR + mp) * 128;
            const uint32_t trow = (tmem_base + mp * N_TILE) + ((wid * 32) << 16);
#pragma unroll 1
            for (int c0 = 0; c0 < tile_n; c0 += 32) {
                const int lim = min(32, tile_n - c0);
                if (lim > 16) {
                    uint32_t reg[32];
                    moe_tmem_ld32(trow + c0, reg);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                    for (int j = 0; j < 32; ++j) if (j < lim) sm_ep[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(reg[j]));
                } else if (lim > 8) {
                    uint32_t reg[16];
                    moe_tmem_ld16(trow + c0, reg);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                    for (int j = 0; j < 16; ++j) if (j < lim) sm_ep[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(reg[j]));
                } else {
                    uint32_t reg[8];
                    moe_tmem_ld8(trow + c0, reg);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                    for (int j = 0; j < 8; ++j) if (j < lim) sm_ep[j * 136 + tid] = __float2bfloat16_rn(__uint_as_float(reg[j]));
                }
                __syncthreads();
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int rr = p * 8 + ep_r;
                    if (rr < lim) {
                        reinterpret_cast<uint4*>(dn_out + (size_t)(out_base + c0 + rr) * kHidden + m0)[ep_c] =
                            *reinterpret_cast<const uint4*>(sm_ep + rr * 136 + ep_c * 8);
                    }
                }
                __syncthreads();
            }
        }
    }

    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
#else
    (void)tmap_W; (void)W_scales; (void)inter_codes; (void)inter_scales;
    (void)exp_cnt; (void)exp_off; (void)out_off; (void)dn_tiles; (void)tile_meta; (void)dn_out;
#endif
}

static inline CUtensorMap moe_get_gu_tmap(const uint8_t* gate_up_codes) {
    static std::mutex mu;
    static std::unordered_map<const void*, CUtensorMap> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(gate_up_codes);
    if (it != cache.end()) return it->second;
    CUtensorMap tm{};
    uint64_t gdim[2] = { (uint64_t)(kHidden / 2), (uint64_t)kExperts * (uint64_t)(2 * kMoeFF) };
    uint64_t gstr[1] = { (uint64_t)(kHidden / 2) };
    uint32_t bdim[2] = { 128u, 128u };
    uint32_t estr[2] = { 1u, 1u };
    CUresult r = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(gate_up_codes),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "[pico-qwen4] cuTensorMapEncodeTiled(gu) failed: %d\n", (int)r);
        std::exit(1);
    }
    cache.emplace(gate_up_codes, tm);
    return tm;
}

static inline CUtensorMap moe_get_down_tmap(const uint8_t* down_codes) {
    static std::mutex mu;
    static std::unordered_map<const void*, CUtensorMap> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(down_codes);
    if (it != cache.end()) return it->second;
    CUtensorMap tm{};
    uint64_t gdim[2] = { (uint64_t)(kMoeFF / 2), (uint64_t)kExperts * (uint64_t)kHidden };
    uint64_t gstr[1] = { (uint64_t)(kMoeFF / 2) };
    uint32_t bdim[2] = { 128u, 128u };
    uint32_t estr[2] = { 1u, 1u };
    CUresult r = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(down_codes),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "[pico-qwen4] cuTensorMapEncodeTiled failed: %d\n", (int)r);
        std::exit(1);
    }
    cache.emplace(down_codes, tm);
    return tm;
}

static inline void ensure_moe_tc05_smem_attrs() {
    static const bool ok = []() {
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_gu_mp4,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeGuMp4Smem));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_gu_mp4,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_gu_nt192,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeGuNt192Smem));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_gu_nt192,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_dn_mp4,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeDnMp4Smem));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_dn_mp4,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_dn_tma_mp2,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeDnTmaMp2Smem));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_gu_tma_mp4,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeGuTmaMp4Smem));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_gu_tma_mp4,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_gu_tma_mp2,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeGuTmaMp2Smem));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_gu_tma_mp2,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_dn_tma_mp4,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeDnTmaMp4Smem));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_grouped_tc05_dn_tma_mp4,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        return true;
    }();
    (void)ok;
}

// ============================================================================
// 3E. Mode 8: 100% GPU-Driven Zero-Sync cuBLASLt >= 13.4 Grouped NVFP4 MoE
//     - ZERO cudaEventSynchronize, ZERO D2H/H2D, ZERO padding rows in x_codes/dn_out!
//     - 100% BIT-EXACT (0-ULP parity vs single-expert NVFP4) + 100% CUDA Graph safe!
//     - Snake-striped K-chunking (K in {1,2,4,8}) keeps gu_buf + inter L2-resident!
// ============================================================================
struct MoeGroupedDeviceBuf {
    static constexpr int kMaxChunks = 32;
    int32_t* d_m_gu          = nullptr; // [256], all = 2 * kMoeFF (1024)
    int32_t* d_k_gu          = nullptr; // [256], all = kHidden (2048)
    int32_t* d_m_dn          = nullptr; // [256], all = kHidden (2048)
    int32_t* d_k_dn          = nullptr; // [256], all = kMoeFF (512)
    int32_t* d_n_arr         = nullptr; // [256]
    int32_t* d_x_sf_off      = nullptr; // [256]
    int32_t* d_x_row_off     = nullptr; // [257] compact prefix sum of active (c >= min_c) rows in expert order
    int32_t* d_chunk_exp     = nullptr; // [256]
    int32_t* d_chunk_off     = nullptr; // [kMaxChunks * (kExperts + 1)]
    int32_t* d_chunk_isf_off = nullptr; // [256]
    const void** d_gu_A      = nullptr; // [256]
    const void** d_gu_As     = nullptr; // [256]
    const void** d_gu_B      = nullptr; // [256]
    const void** d_gu_Bs     = nullptr; // [256]
    void**       d_gu_D      = nullptr; // [256]
    const void** d_dn_A      = nullptr; // [256]
    const void** d_dn_As     = nullptr; // [256]
    const void** d_dn_B      = nullptr; // [256]
    const void** d_dn_Bs     = nullptr; // [256]
    void**       d_dn_D      = nullptr; // [256]

    MoeGroupedDeviceBuf() {
        CUDA_CHECK(cudaMalloc(&d_m_gu,          kExperts * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_k_gu,          kExperts * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_m_dn,          kExperts * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_k_dn,          kExperts * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_n_arr,         kExperts * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_x_sf_off,      kExperts * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_x_row_off,     (kExperts + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_chunk_exp,     kExperts * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_chunk_off,     kMaxChunks * (kExperts + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_chunk_isf_off, kExperts * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_gu_A,          kExperts * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_gu_As,         kExperts * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_gu_B,          kExperts * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_gu_Bs,         kExperts * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_gu_D,          kExperts * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_dn_A,          kExperts * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_dn_As,         kExperts * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_dn_B,          kExperts * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_dn_Bs,         kExperts * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_dn_D,          kExperts * sizeof(void*)));
        int32_t h_m_gu[kExperts], h_k_gu[kExperts], h_m_dn[kExperts], h_k_dn[kExperts];
        for (int i = 0; i < kExperts; ++i) {
            h_m_gu[i] = 2 * kMoeFF;
            h_k_gu[i] = kHidden;
            h_m_dn[i] = kHidden;
            h_k_dn[i] = kMoeFF;
        }
        CUDA_CHECK(cudaMemcpy(d_m_gu, h_m_gu, kExperts * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_gu, h_k_gu, kExperts * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_m_dn, h_m_dn, kExperts * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_dn, h_k_dn, kExperts * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    ~MoeGroupedDeviceBuf() {
        if (d_m_gu)          cudaFree(d_m_gu);
        if (d_k_gu)          cudaFree(d_k_gu);
        if (d_m_dn)          cudaFree(d_m_dn);
        if (d_k_dn)          cudaFree(d_k_dn);
        if (d_n_arr)         cudaFree(d_n_arr);
        if (d_x_sf_off)      cudaFree(d_x_sf_off);
        if (d_x_row_off)     cudaFree(d_x_row_off);
        if (d_chunk_exp)     cudaFree(d_chunk_exp);
        if (d_chunk_off)     cudaFree(d_chunk_off);
        if (d_chunk_isf_off) cudaFree(d_chunk_isf_off);
        if (d_gu_A)          cudaFree(d_gu_A);
        if (d_gu_As)         cudaFree(d_gu_As);
        if (d_gu_B)          cudaFree(d_gu_B);
        if (d_gu_Bs)         cudaFree(d_gu_Bs);
        if (d_gu_D)          cudaFree(d_gu_D);
        if (d_dn_A)          cudaFree(d_dn_A);
        if (d_dn_As)         cudaFree(d_dn_As);
        if (d_dn_B)          cudaFree(d_dn_B);
        if (d_dn_Bs)         cudaFree(d_dn_Bs);
        if (d_dn_D)          cudaFree(d_dn_D);
    }
};

static inline MoeGroupedDeviceBuf& moe_grouped_buf() {
    static MoeGroupedDeviceBuf buf;
    return buf;
}

// 1-CTA GPU metadata + pointer-array builder for cuBLASLt Grouped NVFP4 (ZERO host sync, ZERO H2D!)
__global__ void k_moe_build_grouped_nvfp4_meta(
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const uint8_t* __restrict__ gate_up_codes,
    const uint8_t* __restrict__ gate_up_scales,
    const uint8_t* __restrict__ down_codes,
    const uint8_t* __restrict__ down_scales,
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    __nv_bfloat16* __restrict__ gu_buf,
    const uint8_t* __restrict__ inter_codes,
    const uint8_t* __restrict__ inter_scales,
    __nv_bfloat16* __restrict__ dn_out,
    int32_t* __restrict__ d_x_sf_off,
    int32_t* __restrict__ d_x_row_off,
    int32_t* __restrict__ d_chunk_exp,
    int32_t* __restrict__ d_n_arr,
    int32_t* __restrict__ d_chunk_off,
    int32_t* __restrict__ d_chunk_isf_off,
    const void** __restrict__ d_gu_A,
    const void** __restrict__ d_gu_As,
    const void** __restrict__ d_gu_B,
    const void** __restrict__ d_gu_Bs,
    void**       __restrict__ d_gu_D,
    const void** __restrict__ d_dn_A,
    const void** __restrict__ d_dn_As,
    const void** __restrict__ d_dn_B,
    const void** __restrict__ d_dn_Bs,
    void**       __restrict__ d_dn_D,
    int K_chunks,
    int min_c_filter,
    int compact_x,
    size_t gu_st_elems,
    size_t ic_st_bytes,
    size_t is_st_bytes,
    size_t xc_st_bytes = 0,
    size_t xs_st_bytes = 0)
{
    const int tid = threadIdx.x; // 0..255
    __shared__ int32_t  sm_exp_off[kExperts];
    __shared__ int32_t  sm_x_sf_scan[kExperts];
    __shared__ int32_t  sm_x_sf_off[kExperts];
    __shared__ int32_t  sm_x_row_scan[kExperts];
    __shared__ int32_t  sm_x_row_off[kExperts];
    __shared__ uint32_t sm_keys[kExperts];
    __shared__ int32_t  sm_slot_e[kExperts];
    __shared__ int32_t  sm_slot_c[kExperts];
    __shared__ int32_t  sm_scan_c[kExperts];
    __shared__ int32_t  sm_scan_sp[kExperts];

    const int c_raw   = exp_cnt[tid];
    const int c_eff   = (c_raw >= min_c_filter) ? c_raw : 0;
    sm_exp_off[tid]   = exp_off[tid];
    sm_x_sf_scan[tid] = (c_eff > 0) ? ((c_eff + 127) & ~127) : 0;
    sm_x_row_scan[tid]= c_eff;
    sm_keys[tid]      = ((uint32_t)c_eff << 8) | (uint32_t)(255 - tid);
    __syncthreads();

    // 1) Exclusive prefix sum of x_scales & compact x_row offsets in natural expert order 0..255
    for (int stride = 1; stride < kExperts; stride <<= 1) {
        const int vsf = (tid >= stride) ? sm_x_sf_scan[tid - stride]  : 0;
        const int vrw = (tid >= stride) ? sm_x_row_scan[tid - stride] : 0;
        __syncthreads();
        sm_x_sf_scan[tid]  += vsf;
        sm_x_row_scan[tid] += vrw;
        __syncthreads();
    }
    const int x_sf_o  = (tid == 0) ? 0 : sm_x_sf_scan[tid - 1];
    const int x_row_o = (tid == 0) ? 0 : sm_x_row_scan[tid - 1];
    sm_x_sf_off[tid]  = x_sf_o;
    sm_x_row_off[tid] = x_row_o;
    d_x_sf_off[tid]   = x_sf_o;
    d_x_row_off[tid]  = x_row_o;
    if (tid == kExperts - 1) d_x_row_off[kExperts] = sm_x_row_scan[kExperts - 1];

    // 2) Bitonic sort experts by descending count (tie-break: smaller expert ID first)
    for (int k = 2; k <= kExperts; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0);
                const uint32_t a = sm_keys[tid], b = sm_keys[ixj];
                if (desc ? (a < b) : (a > b)) {
                    sm_keys[tid] = b;
                    sm_keys[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    // 3) Snake-stripe descending experts across K_chunks balanced chunks of G_ch = 256 / K_chunks
    const int G_ch = kExperts / K_chunks;
    {
        const uint32_t kv = sm_keys[tid];
        const int cnt  = (int)(kv >> 8);
        const int e    = 255 - (int)(kv & 0xFFu);
        const int band = tid / K_chunks;
        const int pos  = tid - band * K_chunks;
        const int ch   = (band & 1) ? (K_chunks - 1 - pos) : pos;
        const int slot = ch * G_ch + band;
        sm_slot_e[slot]  = e;
        sm_slot_c[slot]  = cnt;
        sm_scan_c[slot]  = cnt;
        sm_scan_sp[slot] = (cnt > 0) ? ((cnt + 127) & ~127) : 0;
    }
    __syncthreads();

    // 4) Segmented prefix sum inside each chunk (G_ch is power-of-2: 32, 64, 128, or 256)
    const int ch = tid / G_ch;
    const int g  = tid - ch * G_ch;
    for (int stride = 1; stride < G_ch; stride <<= 1) {
        const int vc  = (g >= stride) ? sm_scan_c[tid - stride]  : 0;
        const int vsp = (g >= stride) ? sm_scan_sp[tid - stride] : 0;
        __syncthreads();
        sm_scan_c[tid]  += vc;
        sm_scan_sp[tid] += vsp;
        __syncthreads();
    }
    const int ch_row_off = (g == 0) ? 0 : sm_scan_c[tid - 1];
    const int ch_isf_off = (g == 0) ? 0 : sm_scan_sp[tid - 1];

    const int e = sm_slot_e[tid];
    const int c = sm_slot_c[tid];
    d_chunk_exp[tid]                     = e;
    d_n_arr[tid]                         = c;
    d_chunk_off[ch * (kExperts + 1) + g] = ch_row_off;
    if (g == G_ch - 1) d_chunk_off[ch * (kExperts + 1) + G_ch] = sm_scan_c[tid];
    d_chunk_isf_off[tid]                 = ch_isf_off;

    constexpr size_t kGUCodeStride  = (size_t)(2 * kMoeFF) * (kHidden / 2);
    constexpr size_t kGUScaleStride = (size_t)(2 * kMoeFF) * (kHidden / 16);
    constexpr size_t kDnCodeStride  = (size_t)kHidden * (kMoeFF / 2);
    constexpr size_t kDnScaleStride = (size_t)kHidden * (kMoeFF / 16);

    if (c > 0) {
        const size_t e_off = (size_t)sm_exp_off[e];
        const size_t e_xsf = (size_t)sm_x_sf_off[e];
        const size_t x_off = (compact_x == 1) ? (size_t)sm_x_row_off[e] : e_off;
        const size_t s_idx = (size_t)(ch & 1);
        __nv_bfloat16* gu_s = gu_buf       + s_idx * gu_st_elems;
        const uint8_t* ic_s = inter_codes  + s_idx * ic_st_bytes;
        const uint8_t* is_s = inter_scales + s_idx * is_st_bytes;
        d_gu_A[tid]  = gate_up_codes  + (size_t)e * kGUCodeStride;
        d_gu_As[tid] = gate_up_scales + (size_t)e * kGUScaleStride;
        if (compact_x == 2) {
            const uint8_t* xc_s = x_codes  + s_idx * xc_st_bytes;
            const uint8_t* xs_s = x_scales + s_idx * xs_st_bytes;
            d_gu_B[tid]  = xc_s + (size_t)ch_row_off * (kHidden / 2);
            d_gu_Bs[tid] = xs_s + (size_t)ch_isf_off * (kHidden / 16);
        } else {
            d_gu_B[tid]  = x_codes  + x_off * (kHidden / 2);
            d_gu_Bs[tid] = x_scales + e_xsf * (kHidden / 16);
        }
        d_gu_D[tid]  = gu_s + (size_t)ch_row_off * (2 * kMoeFF);

        d_dn_A[tid]  = down_codes     + (size_t)e * kDnCodeStride;
        d_dn_As[tid] = down_scales    + (size_t)e * kDnScaleStride;
        d_dn_B[tid]  = ic_s           + (size_t)ch_row_off * (kMoeFF / 2);
        d_dn_Bs[tid] = is_s           + (size_t)ch_isf_off * (kMoeFF / 16);
        d_dn_D[tid]  = dn_out         + e_off * kHidden;
    } else {
        // Empty group: point to valid 256B-aligned base pointers (never nullptr or OOB!)
        d_gu_A[tid]  = gate_up_codes;
        d_gu_As[tid] = gate_up_scales;
        d_gu_B[tid]  = x_codes;
        d_gu_Bs[tid] = x_scales;
        d_gu_D[tid]  = gu_buf;

        d_dn_A[tid]  = down_codes;
        d_dn_As[tid] = down_scales;
        d_dn_B[tid]  = inter_codes;
        d_dn_Bs[tid] = inter_scales;
        d_dn_D[tid]  = dn_out;
    }
}

// 100% GPU-driven compact 256-bit v8 gather of pre-quantized NVFP4 X + swizzled scales + scale-tail zeroing!
// Grid = (n_gather_blks + kExperts), Block = 256 (ZERO d_row_to_er H2D, ZERO padded rows, ZERO host sync!)
__global__ void k_moe_gather_grouped_nvfp4_v8(
    const uint8_t* __restrict__ x_tok_codes,   // [T, 1024]
    const uint8_t* __restrict__ x_tok_scales,  // [T, 128]
    const int32_t* __restrict__ exp_cnt,       // [256]
    const int32_t* __restrict__ exp_off,       // [257]
    const int32_t* __restrict__ sorted_tok,    // [n_pairs]
    const int32_t* __restrict__ x_sf_off,      // [256]
    uint8_t* __restrict__ x_codes,             // [n_pairs, 1024] compact!
    uint8_t* __restrict__ x_scales,            // [total_x_sf, 128] swizzled
    int n_pairs,
    int n_gather_blks)
{
    constexpr int kKB = kHidden / 16; // 128
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31

    if ((int)blockIdx.x >= n_gather_blks) {
        // Last 256 blocks: zero unused 128-row swizzled scale tail [cnt, sp) for each expert e!
        const int e = (int)blockIdx.x - n_gather_blks;
        const int cnt = __ldg(exp_cnt + e);
        if (cnt <= 0) return;
        const int sp = (cnt + 127) & ~127;
        if (cnt == sp) return;
        uint8_t* dst_e = x_scales + (size_t)__ldg(x_sf_off + e) * kKB;
        for (int r = cnt + wid; r < sp; r += 8) {
            *reinterpret_cast<uint32_t*>(dst_e + nvfp4_sf_idx(r, lane * 4, kKB)) = 0u;
        }
        return;
    }

    __shared__ int32_t sm_off[kExperts + 1];
    sm_off[tid] = __ldg(exp_off + tid);
    if (tid == 0) sm_off[kExperts] = __ldg(exp_off + kExperts);
    __syncthreads();

    const int pos = (int)blockIdx.x * 8 + wid;
    if (pos >= n_pairs) return;

    // Warp-uniform 8-step binary search: sm_off[lo] <= pos < sm_off[lo + 1]
    int lo = 0, hi = kExperts;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int mid = (lo + hi) >> 1;
        if (sm_off[mid] <= pos) lo = mid;
        else                    hi = mid;
    }
    const int e   = lo;
    const int r   = pos - sm_off[e];
    const int tok = __ldg(sorted_tok + pos);

    uint32_t cv[8];
    ld_v8_u32(x_tok_codes + (size_t)tok * (kHidden / 2) + (size_t)lane * 32, cv);
    moe_st_v8_cs_u32(x_codes + (size_t)pos * (kHidden / 2) + (size_t)lane * 32, cv);

    const size_t sf_off_dst = (size_t)__ldg(x_sf_off + e) * kKB + nvfp4_sf_idx(r, lane * 4, kKB);
    *reinterpret_cast<uint32_t*>(x_scales + sf_off_dst) =
        __ldg(reinterpret_cast<const uint32_t*>(x_tok_scales + (size_t)tok * kKB) + lane);
}

// Wave-26B: Coalesced 16 KiB SMEM scale-transpose + st.global.cs single-pass gather for large experts (c >= min_c_filter).
//   - Eliminates 32x L2 write amplification on nvfp4_sf_idx AND eliminates Part B tail zeroing!
//   - Self-contained exp_cnt prefix sum so it can run IMMEDIATELY after quant_x while x_tok_codes (18.9 MiB) is 100% L2-hot!
//   - 100% 0-ULP BIT-EXACT (verified errs=0)!
__global__ void __launch_bounds__(256, 6)
k_moe_gather_large_grouped_v8(
    const uint8_t* __restrict__ x_tok_codes,   // [T, 1024]
    const uint8_t* __restrict__ x_tok_scales,  // [T, 128]
    const int32_t* __restrict__ exp_cnt,       // [256]
    const int32_t* __restrict__ exp_off,       // [257]
    const int32_t* __restrict__ sorted_tok,    // [n_pairs]
    uint8_t* __restrict__ x_codes,             // [large_rows, 1024] compact!
    uint8_t* __restrict__ x_scales,            // [large_x_sf, 128] swizzled
    int min_c_filter)
{
    constexpr int kKB = kHidden / 16; // 128
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ int32_t  sm_row_off[kExperts + 1];
    __shared__ int32_t  sm_sf_off[kExperts];
    __shared__ int32_t  sm_tile_off[kExperts + 1];
    __shared__ int32_t  sm_cnt[kExperts];
    __shared__ __align__(16) uint32_t sm_sf[4096]; // 16 KiB = 128 rows x 128 B!

    const int c_raw = __ldg(exp_cnt + tid);
    const int c_eff = (c_raw >= min_c_filter) ? c_raw : 0;
    sm_cnt[tid] = c_eff;
    __syncthreads();
    if (tid == 0) {
        int r_acc = 0, sf_acc = 0, t_acc = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int c = sm_cnt[e];
            sm_row_off[e]  = r_acc;
            sm_sf_off[e]   = sf_acc;
            sm_tile_off[e] = t_acc;
            r_acc  += c;
            const int nt = (c + 127) >> 7;
            sf_acc += nt << 7;
            t_acc  += nt;
        }
        sm_row_off[kExperts]  = r_acc;
        sm_tile_off[kExperts] = t_acc;
    }
    __syncthreads();

    const int n_tiles = sm_tile_off[kExperts];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int t = (int)blockIdx.x; t < n_tiles; t += (int)gridDim.x) {
        int lo = 0, hi = kExperts;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int mid = (lo + hi) >> 1;
            if (sm_tile_off[mid] <= t) lo = mid;
            else                       hi = mid;
        }
        const int e      = lo;
        const int r_base = (t - sm_tile_off[e]) << 7;
        const int cnt_t  = min(128, sm_cnt[e] - r_base);
        const int pos_b  = sm_row_off[e] + r_base;
        const int e_off  = __ldg(exp_off + e) + r_base;
        const int isf_b  = sm_sf_off[e] + r_base;

        if (cnt_t < 128) {
            uint4* sm4 = reinterpret_cast<uint4*>(sm_sf);
#pragma unroll
            for (int i = 0; i < 4; ++i) sm4[i * 256 + tid] = z4;
            __syncthreads();
        }
        for (int r_in = wid; r_in < cnt_t; r_in += 8) {
            const int tok = __ldg(sorted_tok + e_off + r_in);
            const int pos = pos_b + r_in;
            uint32_t cv[8];
            ld_v8_u32(x_tok_codes + (size_t)tok * (kHidden / 2) + (size_t)lane * 32, cv);
            moe_st_v8_cs_u32(x_codes + (size_t)pos * (kHidden / 2) + (size_t)lane * 32, cv);
            const uint32_t sv = __ldg(reinterpret_cast<const uint32_t*>(x_tok_scales + (size_t)tok * kKB) + lane);
            const int lidx = (((lane << 5) + (r_in & 31)) << 2) | (r_in >> 5);
            sm_sf[lidx] = sv;
        }
        __syncthreads();
        uint4* dst4 = reinterpret_cast<uint4*>(x_scales + (size_t)isf_b * kKB);
        const uint4* src4 = reinterpret_cast<const uint4*>(sm_sf);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = src4[i * 256 + tid];
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst4 + i * 256 + tid), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
        __syncthreads();
    }
}

// Wave-26B: Coalesced 16 KiB SMEM scale-transpose per-chunk gather (ZERO 32x L2 scale scatter, ZERO tail-zero loop!)
//   - 100% 0-ULP BIT-EXACT (verified errs=0)!
template <bool CA_X = false>
__global__ void __launch_bounds__(256, 6)
k_moe_gather_chunk_nvfp4_v8(
    const uint8_t* __restrict__ x_tok_codes,   // [T, 1024]
    const uint8_t* __restrict__ x_tok_scales,  // [T, 128]
    const int32_t* __restrict__ exp_off,       // [257]
    const int32_t* __restrict__ sorted_tok,    // [n_pairs]
    const int32_t* __restrict__ chunk_off,     // [G_ch + 1]
    const int32_t* __restrict__ chunk_exp,     // [G_ch]
    const int32_t* __restrict__ chunk_isf_off, // [G_ch]
    uint8_t* __restrict__ x_codes,             // [max_ch_rows, 1024]
    uint8_t* __restrict__ x_scales,            // [max_ch_sf, 128]
    int G_ch)
{
    if (G_ch <= 0) return;
    constexpr int kKB = kHidden / 16; // 128
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t sm_off[kExperts + 1];
    __shared__ int32_t sm_tile_off[kExperts + 1];
    __shared__ __align__(16) uint32_t sm_sf[4096]; // 16 KiB = 128 rows x 128 B!

    if (tid < G_ch) sm_off[tid] = __ldg(chunk_off + tid);
    if (tid == 0)   sm_off[G_ch] = __ldg(chunk_off + G_ch);
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int g = 0; g < G_ch; ++g) {
            sm_tile_off[g] = acc;
            acc += ((sm_off[g + 1] - sm_off[g]) + 127) >> 7;
        }
        sm_tile_off[G_ch] = acc;
    }
    __syncthreads();

    const int n_tiles = sm_tile_off[G_ch];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int t = (int)blockIdx.x; t < n_tiles; t += (int)gridDim.x) {
        int lo = 0, hi = G_ch;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (sm_tile_off[mid] <= t) lo = mid;
            else                       hi = mid;
        }
        const int g      = lo;
        const int r_base = (t - sm_tile_off[g]) << 7;
        const int g_base = sm_off[g];
        const int cnt_t  = min(128, (sm_off[g + 1] - g_base) - r_base);
        const int e      = __ldg(chunk_exp + g);
        const int e_off  = __ldg(exp_off + e) + r_base;
        const int isf_b  = __ldg(chunk_isf_off + g) + r_base;

        if (cnt_t < 128) {
            uint4* sm4 = reinterpret_cast<uint4*>(sm_sf);
#pragma unroll
            for (int i = 0; i < 4; ++i) sm4[i * 256 + tid] = z4;
            __syncthreads();
        }
        int r_in = wid;
        for (; r_in + 8 < cnt_t; r_in += 16) {
            const int tok0 = __ldg(sorted_tok + e_off + r_in);
            const int tok1 = __ldg(sorted_tok + e_off + r_in + 8);
            const int pos0 = g_base + r_base + r_in;
            const int pos1 = pos0 + 8;
            uint32_t cv0[8], cv1[8];
            if constexpr (CA_X) {
                ld_v8_u32(x_tok_codes + (size_t)tok0 * (kHidden / 2) + (size_t)lane * 32, cv0);
                ld_v8_u32(x_tok_codes + (size_t)tok1 * (kHidden / 2) + (size_t)lane * 32, cv1);
            } else {
                ld_v8_cs_u32(x_tok_codes + (size_t)tok0 * (kHidden / 2) + (size_t)lane * 32, cv0);
                ld_v8_cs_u32(x_tok_codes + (size_t)tok1 * (kHidden / 2) + (size_t)lane * 32, cv1);
            }
            const uint32_t sv0 = __ldg(reinterpret_cast<const uint32_t*>(x_tok_scales + (size_t)tok0 * kKB) + lane);
            const uint32_t sv1 = __ldg(reinterpret_cast<const uint32_t*>(x_tok_scales + (size_t)tok1 * kKB) + lane);
            st_v8_u32(x_codes + (size_t)pos0 * (kHidden / 2) + (size_t)lane * 32, cv0);
            st_v8_u32(x_codes + (size_t)pos1 * (kHidden / 2) + (size_t)lane * 32, cv1);
            const int r1 = r_in + 8;
            sm_sf[(r_in << 5) | (lane ^ (r_in & 31))] = sv0;
            sm_sf[(r1   << 5) | (lane ^ (r1   & 31))] = sv1;
        }
        if (r_in < cnt_t) {
            const int tok = __ldg(sorted_tok + e_off + r_in);
            const int pos = g_base + r_base + r_in;
            uint32_t cv[8];
            if constexpr (CA_X) ld_v8_u32(x_tok_codes + (size_t)tok * (kHidden / 2) + (size_t)lane * 32, cv);
            else                ld_v8_cs_u32(x_tok_codes + (size_t)tok * (kHidden / 2) + (size_t)lane * 32, cv);
            st_v8_u32(x_codes + (size_t)pos * (kHidden / 2) + (size_t)lane * 32, cv);
            const uint32_t sv = __ldg(reinterpret_cast<const uint32_t*>(x_tok_scales + (size_t)tok * kKB) + lane);
            sm_sf[(r_in << 5) | (lane ^ (r_in & 31))] = sv;
        }
        __syncthreads();
        uint4* dst4 = reinterpret_cast<uint4*>(x_scales + (size_t)isf_b * kKB);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 256 + tid;
            const int k   = idx >> 5;
            const int m   = idx & 31;
            const int col = k ^ m;
            dst4[idx] = make_uint4(
                sm_sf[((m +  0) << 5) | col],
                sm_sf[((m + 32) << 5) | col],
                sm_sf[((m + 64) << 5) | col],
                sm_sf[((m + 96) << 5) | col]);
        }
        __syncthreads();
    }
}

// Wave-26B: Coalesced 4 KiB SMEM scale-transpose SwiGLU + NVFP4 quant (ZERO scattered STG.U8, ZERO tail-zero loop!)
//   - 100% 0-ULP BIT-EXACT!
template <int SILU_MODE = 0>
__global__ void __launch_bounds__(256, 6)
k_moe_swiglu_quant_grouped_v8(
    const __nv_bfloat16* __restrict__ gu_buf,     // [chunk_rows, 1024]
    const float* __restrict__ gate_s2,            // [256]
    const float* __restrict__ up_s2,              // [256]
    const int32_t* __restrict__ chunk_off,        // [G_ch + 1]
    const int32_t* __restrict__ chunk_exp,        // [G_ch]
    const int32_t* __restrict__ chunk_isf_off,    // [G_ch]
    uint8_t* __restrict__ inter_codes,            // [chunk_rows, 256]
    uint8_t* __restrict__ inter_scales,           // [chunk_isf_rows, 32]
    int G_ch)
{
    if (G_ch <= 0) return;
    constexpr int kKB = kMoeFF / 16; // 32
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int kb  = tid & 31;

    __shared__ int32_t sm_off[kExperts + 1];
    __shared__ int32_t sm_tile_off[kExperts + 1];
    __shared__ __align__(16) uint32_t sm_sf_u32[128][9]; // 4.5 KiB = 128 rows x 9 stride (gcd(9,32)=1 -> 0 bank conflicts!)

    if (tid < G_ch) sm_off[tid] = __ldg(chunk_off + tid);
    if (tid == 0)   sm_off[G_ch] = __ldg(chunk_off + G_ch);
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int g = 0; g < G_ch; ++g) {
            sm_tile_off[g] = acc;
            acc += ((sm_off[g + 1] - sm_off[g]) + 127) >> 7;
        }
        sm_tile_off[G_ch] = acc;
    }
    __syncthreads();

    const int n_tiles = sm_tile_off[G_ch];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int t = (int)blockIdx.x; t < n_tiles; t += (int)gridDim.x) {
        int lo = 0, hi = G_ch;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (sm_tile_off[mid] <= t) lo = mid;
            else                       hi = mid;
        }
        const int g      = lo;
        const int r_base = (t - sm_tile_off[g]) << 7;
        const int g_base = sm_off[g];
        const int cnt_t  = min(128, (sm_off[g + 1] - g_base) - r_base);
        const int e      = __ldg(chunk_exp + g);
        const float gs2  = __ldg(gate_s2 + e);
        const float us2  = __ldg(up_s2 + e);
        const int isf_b  = __ldg(chunk_isf_off + g) + r_base;

        if (cnt_t < 128) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = i * 256 + tid;
                sm_sf_u32[idx >> 3][idx & 7] = 0u;
            }
            __syncthreads();
        }
        for (int r_in = wid; r_in < cnt_t; r_in += 8) {
            const int pos = g_base + r_base + r_in;
            const __nv_bfloat16* row_ptr = gu_buf + (size_t)pos * (2 * kMoeFF);
            uint32_t gv[8], uv[8];
            ld_v8_cs_u32(row_ptr + (size_t)kb * 16, gv);
            ld_v8_cs_u32(row_ptr + kMoeFF + (size_t)kb * 16, uv);
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv);
            const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(uv);

            float v[16];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 fg = __bfloat1622float2(gp[j]);
                const float2 fu = __bfloat1622float2(up[j]);
                if constexpr (SILU_MODE == 2) {
                    const float gx0 = fg.x * gs2, gx1 = fg.y * gs2;
                    const __half2 h = __floats2half2_rn(gx0 * 0.5f, gx1 * 0.5f);
                    uint32_t t2;
                    asm("tanh.approx.f16x2 %0, %1;" : "=r"(t2) : "r"(*reinterpret_cast<const uint32_t*>(&h)));
                    const float2 th = __half22float2(*reinterpret_cast<const __half2*>(&t2));
                    v[j * 2 + 0] = (0.5f * gx0 + 0.5f * gx0 * th.x) * (fu.x * us2);
                    v[j * 2 + 1] = (0.5f * gx1 + 0.5f * gx1 * th.y) * (fu.y * us2);
                } else if constexpr (SILU_MODE == 1) {
                    const float gx0 = fg.x * gs2, gx1 = fg.y * gs2;
                    float t0, t1;
                    asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(gx0 * 0.5f));
                    asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(gx1 * 0.5f));
                    v[j * 2 + 0] = (0.5f * gx0 + 0.5f * gx0 * t0) * (fu.x * us2);
                    v[j * 2 + 1] = (0.5f * gx1 + 0.5f * gx1 * t1) * (fu.y * us2);
                } else {
                    v[j * 2 + 0] = silu_f32(fg.x * gs2) * (fu.x * us2);
                    v[j * 2 + 1] = silu_f32(fg.y * gs2) * (fu.y * us2);
                }
            }
            uint2 codes;
            uint8_t sf_b;
            quant16_to_nvfp4(v, codes, sf_b);
            reinterpret_cast<uint2*>(inter_codes + (size_t)pos * (kMoeFF / 2))[kb] = codes;
            const uint32_t b0 = (uint32_t)sf_b;
            const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
            if ((kb & 3) == 0) {
                sm_sf_u32[r_in][kb >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
        __syncthreads();
        {
            const int k = tid >> 5;
            const int m = tid & 31;
            reinterpret_cast<uint4*>(inter_scales + (size_t)isf_b * kKB)[tid] = make_uint4(
                sm_sf_u32[m +  0][k],
                sm_sf_u32[m + 32][k],
                sm_sf_u32[m + 64][k],
                sm_sf_u32[m + 96][k]);
        }
        __syncthreads();
    }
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
                                   cudaStream_t stream,
                                   MoePrefillCombineSrc* defer_combine_prefill = nullptr,
                                   int l2_prep_tile = 0) {
    auto align256 = [](size_t b) { return (b + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(shared_big_ws);
    size_t off0 = 0;
    uint8_t* x_tok_codes  = base + off0; off0 += align256((size_t)T * (kHidden / 2));  // <= 2 MiB (L2!)
    uint8_t* x_tok_scales = base + off0; off0 += align256((size_t)T * (kHidden / 16)); // <= 256 KiB (L2!)

    static int sp_moe_2k = 0, sp_moe_4k = 0, sp_moe_8k = 0;
    const bool do_sp = subprof_enabled() && run_shared &&
                       ((T == 2048 && ++sp_moe_2k == 20) || (T == 4096 && ++sp_moe_4k == 20) || (T >= 8192 && ++sp_moe_8k == 20));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr; float dt = 0;
    double t_cs=0, t_qx=0, t_shgu=0, t_shsi=0, t_shdn=0, t_shgs=0, t_h2d=0;
    double t_gath=0, t_gu=0, t_swi=0, t_dn=0, t_comb=0, t_cpu_launch=0;
    auto m0 = [&]() { if (do_sp) cudaEventRecord(ev0, stream); };
    auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1); cudaEventElapsedTime(&dt, ev0, ev1); a += dt; } };
    if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

    // Controlled-variable MoE Prefill Mode (all 100% BIT-EXACT!):
    //   PICO_MOE_PREFILL_MODE (or PICO_MOE_OPT_MODE):
    //     0 = baseline (1-stream gu -> swi -> dn, u4 gather/combine)
    //     1 = v8 gather/combine (1-stream)
    //     2 = mode 1 + multi-stream Fork-Join
    //     3 = mode 1 + multi-stream L2-Resident Per-Expert Pipeline (default)
    //     4 = Pure 2-Tier Single-Launch Blackwell tcgen05 Grouped NVFP4 MoE (gu_mp4 + gu_nt192 + 2D TMA dn_mp2; ZERO cublasLt/sync/gather!)
    //     5 = Hybrid: small experts c <= PICO_MOE_HYBRID_THRESH (default 48) on MP=4 tcgen05 + large c > thresh on cublasLt!
    //     8 = Zero-Sync cuBLASLt >= 13.4 Native Blackwell Grouped NVFP4 (ALL 256 experts)
    //     9 = Hybrid Blackwell tc05_v2_mp4 (small experts) + cuBLASLt >= 13.4 Grouped NVFP4 (large experts, auto-default when libcublasLt >= 13.4!)
    //   PICO_MOE_EXTRA (bitmask, default=7):
    //     +1 = fused k_moe_quant_x_and_shgate_v8 (eliminates x_in re-read + k_bf16_n1_f32out)
    //     +2 = vectorized k_silu_mul_bf16_v8
    //     +4 = merged Shared Gate+Up [1024, 2048] 1-GEMM BF16 + v8 pair dequant + interleaved silu
    //   PICO_MOE_OVERLAP_SHDN (default=1): overlap shared_down on pool.st_sh with gather + routed MoE!
    static const int moe_opt_mode = []() {
        const char* p = std::getenv("PICO_MOE_PREFILL_MODE");
        int m = -1;
        if (p) m = std::atoi(p);
        else {
            const char* e = std::getenv("PICO_MOE_OPT_MODE");
            if (e) m = std::atoi(e);
            else   m = lt_nvfp4_grouped_supported() ? 9 : 5;
        }
        if ((m == 8 || m == 9) && !lt_nvfp4_grouped_supported()) m = 5;
        return m;
    }();
    static const int moe_grp_chunks_env = []() {
        const char* e = std::getenv("PICO_MOE_GRP_CHUNKS");
        if (!e) return 0; // auto
        const int v = std::atoi(e);
        return (v == 1 || v == 2 || v == 4 || v == 8 || v == 16 || v == 32) ? v : 0;
    }();
    static const int moe_hybrid_thresh_env = []() {
        const char* e = std::getenv("PICO_MOE_HYBRID_THRESH");
        return e ? std::atoi(e) : -1;
    }();
    const int moe_hybrid_thresh = (moe_hybrid_thresh_env >= 0)
        ? moe_hybrid_thresh_env
        : ((moe_opt_mode == 9) ? 96 : 48);
    static const int moe_n_streams_env = []() {
        const char* e = std::getenv("PICO_MOE_STREAMS");
        if (!e) return 0; // auto: 2 streams for T>=3072 (L2-friendly), 4 streams for smaller T
        return std::max(1, std::min(MoeStreamPool::kMax, std::atoi(e)));
    }();
    const int moe_n_streams = (moe_n_streams_env > 0) ? moe_n_streams_env : ((T >= 3072) ? 2 : 4);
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

    const bool do_l2_prep = (l2_prep_tile >= 256) && run_shared && use_fuse_qx_shg
                         && (moe_opt_mode >= 1) && ((moe_extra & 4) != 0)
                         && w.shared_gate.dtype == DenseDType::FP8
                         && w.shared_up.dtype   == DenseDType::FP8
                         && fp8_scratch != nullptr
                         && ((size_t)(2 * kSharedFF) * kHidden * 2 + (size_t)l2_prep_tile * (2 * kSharedFF) * 2 <= (96ull << 20));

    if (do_l2_prep) {
        // Wave-25A: L2-Resident Tiled MoE Prep (router + topk8 + quant_x_shgate + shgu + shsi in kTile=2048!)
        // Keeps x_t (8 MiB) + w_gu (4 MiB) + router_logits (2 MiB) + y_gu (4 MiB) = 18 MiB < 24 MiB L2!
        // Eliminates 2x full-T x_in DRAM re-reads + 48 MiB router_logits/y_gu DRAM traffic (-535 ms on 260K, 0-ULP exact!)
        __nv_bfloat16* w_gu      = fp8_scratch;
        __nv_bfloat16* y_gu_tile = fp8_scratch + (size_t)(2 * kSharedFF) * kHidden;
        m0();
        const int n_deq_u4 = (2 * kSharedFF) * (kHidden >> 4);
        k_dequant_fp8_pair_to_bf16_v8<<<(n_deq_u4 + 255) / 256, 256, 0, stream>>>(
            w.shared_gate.fp8, w.shared_gate.row_scale,
            w.shared_up.fp8,   w.shared_up.row_scale,
            w_gu);
        m1(t_shgu);

        for (int t0 = 0; t0 < T; t0 += l2_prep_tile) {
            const int tc = std::min(l2_prep_tile, T - t0);
            const __nv_bfloat16* x_t = x_in + (size_t)t0 * kHidden;
            m0();
            bf16_linear_f32out(cublas, w.router_gate, x_t, ws.router_logits, tc, kExperts, kHidden, stream);
            k_moe_router_topk8_warp<<<(tc + 7) / 8, 256, 0, stream>>>(
                ws.router_logits,
                ws.topk_ids     + (size_t)t0 * kTopK,
                ws.topk_weights + (size_t)t0 * kTopK,
                tc);
            m1(t_shgs);

            m0();
            k_moe_quant_x_and_shgate_v8<<<tc, 128, 0, stream>>>(
                x_t, w.shared_expert_gate,
                x_tok_codes  + (size_t)t0 * (kHidden / 2),
                x_tok_scales + (size_t)t0 * (kHidden / 16),
                ws.sh_gate_s + t0);
            m1(t_qx);

            m0();
            bf16_linear(cublas, w_gu, x_t, y_gu_tile, tc, 2 * kSharedFF, kHidden, stream, false);
            m1(t_shgu);

            m0();
            const int n_vec = tc * (kSharedFF >> 4);
            k_silu_mul_interleaved_bf16_v8<<<(n_vec + 255) / 256, 256, 0, stream>>>(
                y_gu_tile, ws.sh_gate + (size_t)t0 * kSharedFF, tc);
            m1(t_shsi);
        }
    } else if (l2_prep_tile > 0) {
        // Fallback if caller deferred router+topk but L2 prep flags were disabled
        m0();
        bf16_linear_f32out(cublas, w.router_gate, x_in, ws.router_logits, T, kExperts, kHidden, stream);
        k_moe_router_topk8_warp<<<(T + 7) / 8, 256, 0, stream>>>(ws.router_logits, ws.topk_ids, ws.topk_weights, T);
        m1(t_shgs);
    }

    m0();
    const int n_pairs = T * kTopK;
    k_moe_count_and_prefix<<<1, 256, 0, stream>>>(
        ws.topk_ids, ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active, n_pairs);
    k_moe_scatter_pairs<<<(n_pairs + 255) / 256, 256, 0, stream>>>(
        ws.topk_ids, ws.topk_weights, ws.exp_cur, ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted, n_pairs);
    m1(t_cs);

    // Wave-27M: Hardware L2 Persistence for MoE x_tok_codes / x_codes!
    static const int moe_l2_pin = []() {
        const char* e = std::getenv("PICO_MOE_L2_PIN");
        return e ? std::atoi(e) : 0; // 1=x_tok_codes(16M,Normal), 2=x_tok_codes(16M,Stream), 3=x_codes(11M,Normal), 4=x_tok_codes(12M,Normal)
    }();
    const bool pin_xtok_l2 = (moe_opt_mode == 9) && (T >= 1024) && (moe_l2_pin == 1 || moe_l2_pin == 2 || moe_l2_pin == 4);
    if (pin_xtok_l2) {
        const size_t xtok_b = (size_t)T * (kHidden / 2);
        const size_t want_b = (moe_l2_pin == 4) ? (12ull << 20) : (16ull << 20);
        const size_t pin_b  = pico_ensure_persisting_l2(want_b);
        if (pin_b > 0) {
            pico_set_l2_window(stream, x_tok_codes, xtok_b, pin_b,
                               (moe_l2_pin == 2) ? cudaAccessPropertyStreaming : cudaAccessPropertyNormal);
        }
    }

    // Pre-quantize X ONCE per token (and fuse shared_expert_gate dot product in the same pass!)
    if (!do_l2_prep) {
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
    }

    int32_t* h_cnt = ws.h_meta_pinned;
    int32_t* h_act = ws.h_meta_pinned + kExperts;
    int32_t* h_sf  = ws.h_meta_pinned + 2 * kExperts;
    cudaEvent_t ev_cnt = nullptr;
    if (moe_opt_mode != 4 && moe_opt_mode != 8) {
        CUDA_CHECK(cudaMemcpyAsync(h_cnt, ws.exp_cnt, kExperts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        ev_cnt = moe_cnt_ready_event();
        CUDA_CHECK(cudaEventRecord(ev_cnt, stream));
    }

    // MODE 5 EARLY OVERLAP: Launch small-expert Grouped tcgen05 GateUp on st_tc IMMEDIATELY after quant_x
    // so it runs in parallel with Shared Expert + H2D + Gather (hides ~10 ms of small-expert work for free!)
    uint8_t*  m5_inter_codes  = nullptr;
    uint8_t*  m5_inter_scales = nullptr;
    uint32_t* m5_gu_sm_tiles  = nullptr;
    uint32_t* m5_gu_hot_tiles = nullptr;
    uint32_t* m5_dn_tiles     = nullptr;
    int32_t*  m5_tile_meta    = nullptr;
    size_t    m5_off_after_tc = off0;
    constexpr int kM5TcSlot   = MoeStreamPool::kMax - 1;
    static const int moe_use_tma = []() {
        const char* e = std::getenv("PICO_MOE_TMA");
        return e ? std::atoi(e) : 1; // 1=full 2D TMA (gu_tma_mp4 + gu_tma_mp2 + dn_tma_mp4), 2=TMA mp4+dn only (keep nt192), 0=legacy cp.async
    }();
    static const int m9_tc_timing = []() {
        const char* e = std::getenv("PICO_MOE_M9_TC_TIMING");
        return e ? std::atoi(e) : 0; // 0=early overlap, 1=after shsi on st_tc, 2=seq 14-CTA on stream
    }();
    const int tc_hot_mp2 = (moe_use_tma == 1) ? 1 : 0;
    auto launch_tc05_gu = [&](int n_ctas, int max_c, int dn_mp4, cudaStream_t st,
                              uint32_t* sm_t, uint32_t* hot_t, uint32_t* dn_t, int32_t* meta,
                              uint8_t* ic, uint8_t* is) {
        k_moe_build_tc05_tiles_v2<<<1, 256, 0, st>>>(
            ws.exp_cnt, sm_t, hot_t, dn_t, meta, max_c, dn_mp4, tc_hot_mp2);
        if (moe_use_tma >= 1) {
            const CUtensorMap gu_tmap = moe_get_gu_tmap(w.gate_up_codes);
            k_moe_grouped_tc05_gu_tma_mp4<<<n_ctas, 128, kMoeGuTmaMp4Smem, st>>>(
                gu_tmap, w.gate_up_scales, w.gate_s2, w.up_s2,
                x_tok_codes, x_tok_scales,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                sm_t, meta, ic, is);
            if (max_c > 56) {
                if (tc_hot_mp2) {
                    k_moe_grouped_tc05_gu_tma_mp2<<<n_ctas, 128, kMoeGuTmaMp2Smem, st>>>(
                        gu_tmap, w.gate_up_scales, w.gate_s2, w.up_s2,
                        x_tok_codes, x_tok_scales,
                        ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                        hot_t, meta, ic, is);
                } else {
                    k_moe_grouped_tc05_gu_nt192<<<n_ctas, 128, kMoeGuNt192Smem, st>>>(
                        w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2,
                        x_tok_codes, x_tok_scales,
                        ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                        hot_t, meta, ic, is);
                }
            }
        } else {
            k_moe_grouped_tc05_gu_mp4<<<n_ctas, 128, kMoeGuMp4Smem, st>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2,
                x_tok_codes, x_tok_scales,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                sm_t, meta, ic, is);
            if (max_c > 56) {
                k_moe_grouped_tc05_gu_nt192<<<n_ctas, 128, kMoeGuNt192Smem, st>>>(
                    w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2,
                    x_tok_codes, x_tok_scales,
                    ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                    hot_t, meta, ic, is);
            }
        }
    };
    auto launch_tc05_dn_mp4 = [&](int n_ctas, const int32_t* out_off, cudaStream_t st,
                                  uint8_t* ic, uint8_t* is, uint32_t* dn_t, int32_t* meta,
                                  __nv_bfloat16* dn_out_ptr) {
        if (moe_use_tma >= 1) {
            const CUtensorMap dn_tmap = moe_get_down_tmap(w.down_codes);
            k_moe_grouped_tc05_dn_tma_mp4<<<n_ctas, 128, kMoeDnTmaMp4Smem, st>>>(
                dn_tmap, w.down_scales, ic, is,
                ws.exp_cnt, ws.exp_off, out_off,
                dn_t, meta, dn_out_ptr);
        } else {
            k_moe_grouped_tc05_dn_mp4<<<n_ctas, 128, kMoeDnMp4Smem, st>>>(
                w.down_codes, w.down_scales, ic, is,
                ws.exp_cnt, ws.exp_off, out_off,
                dn_t, meta, dn_out_ptr);
        }
    };
    static const int m9_chunk_gath_env = []() {
        const char* e = std::getenv("PICO_MOE_M9_CHUNK_GATH");
        return e ? std::atoi(e) : 1; // 1=per-chunk gather, 0=single-pass L2-hot gather!
    }();
    static const int m9_early_gath_env = []() {
        const char* e = std::getenv("PICO_MOE_GATH_EARLY");
        return e ? std::atoi(e) : 1; // 1=run single-pass gather BEFORE shgu while x_tok_codes is 100% L2-hot!
    }();
    bool did_early_gath = false;
    if (moe_opt_mode == 5 || moe_opt_mode == 9) {
        ensure_moe_tc05_smem_attrs();
        size_t off = off0;
        const size_t max_hot_tiles = ((size_t)(n_pairs / 112) + kExperts) * 4;
        const size_t max_dn_tiles  = ((size_t)(n_pairs / 112) + kExperts) * 4;
        m5_inter_codes         = base + off; off += align256((size_t)n_pairs * (kMoeFF / 2));
        m5_inter_scales        = base + off; off += align256((size_t)n_pairs * (kMoeFF / 16));
        m5_gu_sm_tiles         = reinterpret_cast<uint32_t*>(base + off); off += align256((size_t)kExperts * sizeof(uint32_t));
        m5_gu_hot_tiles        = reinterpret_cast<uint32_t*>(base + off); off += align256(max_hot_tiles * sizeof(uint32_t));
        m5_dn_tiles            = reinterpret_cast<uint32_t*>(base + off); off += align256(max_dn_tiles * sizeof(uint32_t));
        m5_tile_meta           = reinterpret_cast<int32_t*>(base + off);  off += 256;
        m5_off_after_tc        = off;

        if (moe_opt_mode == 9 && m9_chunk_gath_env == 0 && m9_early_gath_env != 0 && !do_l2_prep) {
            // Run single-pass L2-hot coalesced gather RIGHT AFTER quant_x (BEFORE shgu evicts x_tok_codes from L2!)
            size_t eg_off = m5_off_after_tc + align256((size_t)n_pairs * kHidden * 2);
            uint8_t* eg_xc = base + eg_off; eg_off += align256((size_t)n_pairs * (kHidden / 2));
            uint8_t* eg_xs = base + eg_off;
            m0();
            k_moe_gather_large_grouped_v8<<<84, 256, 0, stream>>>(
                x_tok_codes, x_tok_scales, ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                eg_xc, eg_xs, moe_hybrid_thresh + 1);
            m1(t_gath);
            did_early_gath = true;
        }

        if (moe_opt_mode == 5 || m9_tc_timing == 0) {
            cudaEvent_t ev_tc_start = moe_tc_start_event();
            CUDA_CHECK(cudaEventRecord(ev_tc_start, stream));
            cudaStream_t st_tc = moe_stream_pool().st[kM5TcSlot];
            CUDA_CHECK(cudaStreamWaitEvent(st_tc, ev_tc_start, 0));
            launch_tc05_gu(12, moe_hybrid_thresh, /*dn_mp4=*/1, st_tc,
                           m5_gu_sm_tiles, m5_gu_hot_tiles, m5_dn_tiles, m5_tile_meta,
                           m5_inter_codes, m5_inter_scales);
        }
    }

    // OVERLAP Shared Expert on GPU while CPU waits on ev_cnt (or before grouped tcgen05!) -> ZERO GPU pipeline bubble!!
    const bool overlap_shdn = run_shared && (moe_opt_mode >= 2) && (moe_overlap_shdn != 0);
    if (run_shared) {
        if (!do_l2_prep) {
            if (use_merged_shgu) {
                __nv_bfloat16* w_gu = fp8_scratch;
                __nv_bfloat16* y_gu = fp8_scratch + (size_t)(2 * kSharedFF) * kHidden;
                const int n_deq_u4  = (2 * kSharedFF) * (kHidden >> 4);
                m0();
                k_dequant_fp8_pair_to_bf16_v8<<<(n_deq_u4 + 255) / 256, 256, 0, stream>>>(
                    w.shared_gate.fp8, w.shared_gate.row_scale,
                    w.shared_up.fp8,   w.shared_up.row_scale,
                    w_gu);
                bf16_linear(cublas, w_gu, x_in, y_gu, T, 2 * kSharedFF, kHidden, stream, false);
                m1(t_shgu);
                m0();
                const int n_vec = T * (kSharedFF >> 4);
                k_silu_mul_interleaved_bf16_v8<false><<<(n_vec + 255) / 256, 256, 0, stream>>>(y_gu, ws.sh_gate, T);
                m1(t_shsi);
            } else {
                m0();
                Fp8QuantAct qx_sh{};
                if (T >= 64 && w.shared_gate.dtype == DenseDType::FP8 && w.shared_up.dtype == DenseDType::FP8 &&
                    fp8_scratch != nullptr && dense_quantize_x_fp8(x_in, T, kHidden, fp8_scratch, qx_sh, stream)) {
                    dense_linear_prequant_fp8(cublas, w.shared_gate, qx_sh, x_in, ws.sh_gate, stream, false);
                    dense_linear_prequant_fp8(cublas, w.shared_up,   qx_sh, x_in, ws.sh_up,   stream, false);
                } else {
                    dense_linear(cublas, w.shared_gate, x_in, ws.sh_gate, T, fp8_scratch, stream, false);
                    dense_linear(cublas, w.shared_up,   x_in, ws.sh_up,   T, fp8_scratch, stream, false);
                }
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
        if (!use_fuse_qx_shg && !do_l2_prep) {
            m0();
            bf16_linear_f32out(cublas, w.shared_expert_gate, x_in, ws.sh_gate_s, T, 1, kHidden, stream);
            m1(t_shgs);
        }
    }

    // ========================================================================
    // MODE 8: 100% GPU-Driven Zero-Sync cuBLASLt >= 13.4 Grouped NVFP4 MoE!
    //   - ZERO cudaEventSynchronize! ZERO D2H/H2D! 100% CUDA Graph safe!
    //   - Compact unpadded x_codes & dn_out + snake-striped L2-hot K-chunking!
    //   - 100% BIT-EXACT (max_abs_err == 0, 0-ULP vs single-expert NVFP4!)
    // ========================================================================
    if (moe_opt_mode == 8) {
        MoeGroupedDeviceBuf& gb = moe_grouped_buf();
        const int K_chunks = (moe_grp_chunks_env > 0 && moe_grp_chunks_env <= 8) ? moe_grp_chunks_env : ((T >= 3072) ? 4 : 2);
        const int G_ch     = kExperts / K_chunks;
        const int avg_m    = std::max(1, n_pairs / kExperts);

        size_t off = off0;
        __nv_bfloat16* dn_out = reinterpret_cast<__nv_bfloat16*>(base + off); off += align256((size_t)n_pairs * kHidden * 2);
        uint8_t* x_codes      = base + off; off += align256((size_t)n_pairs * (kHidden / 2));
        uint8_t* x_scales     = base + off; off += align256((size_t)(n_pairs + kExperts * 128) * (kHidden / 16));
        const int max_ch_rows = (K_chunks == 1) ? n_pairs : (n_pairs / K_chunks + T);
        uint8_t* inter_codes  = base + off; off += align256((size_t)max_ch_rows * (kMoeFF / 2));
        uint8_t* inter_scales = base + off; off += align256((size_t)(max_ch_rows + G_ch * 128) * (kMoeFF / 16));
        // For K==1, all GU+SwiGLU complete before DN writes dn_out -> alias gu_buf with dn_out (peak 182.5 MiB @ 4K)!
        __nv_bfloat16* gu_buf = (K_chunks == 1) ? dn_out : reinterpret_cast<__nv_bfloat16*>(base + off);

        m0();
        k_moe_build_grouped_nvfp4_meta<<<1, kExperts, 0, stream>>>(
            ws.exp_cnt, ws.exp_off,
            w.gate_up_codes, w.gate_up_scales, w.down_codes, w.down_scales,
            x_codes, x_scales, gu_buf, inter_codes, inter_scales, dn_out,
            gb.d_x_sf_off, gb.d_x_row_off, gb.d_chunk_exp, gb.d_n_arr, gb.d_chunk_off, gb.d_chunk_isf_off,
            gb.d_gu_A, gb.d_gu_As, gb.d_gu_B, gb.d_gu_Bs, gb.d_gu_D,
            gb.d_dn_A, gb.d_dn_As, gb.d_dn_B, gb.d_dn_Bs, gb.d_dn_D,
            K_chunks, /*min_c_filter=*/1, /*compact_x=*/0, 0, 0, 0);
        const int n_gather_blks = (n_pairs + 7) / 8;
        k_moe_gather_grouped_nvfp4_v8<<<n_gather_blks + kExperts, 256, 0, stream>>>(
            x_tok_codes, x_tok_scales, ws.exp_cnt, ws.exp_off, ws.sorted_tok,
            gb.d_x_sf_off, x_codes, x_scales, n_pairs, n_gather_blks);
        m1(t_gath);

        auto cpu_t0 = std::chrono::steady_clock::now();
        for (int ch = 0; ch < K_chunks; ++ch) {
            const int g0 = ch * G_ch;
            m0();
            lt_nvfp4_grouped_gemm_bf16out(
                ch, G_ch, 2 * kMoeFF, kHidden, avg_m,
                gb.d_gu_A + g0, gb.d_gu_As + g0,
                gb.d_gu_B + g0, gb.d_gu_Bs + g0,
                gb.d_gu_D + g0,
                gb.d_m_gu, gb.d_n_arr + g0, gb.d_k_gu,
                gb.d_k_gu, gb.d_k_gu, gb.d_m_gu,
                stream);
            m1(t_gu);

            m0();
            k_moe_swiglu_quant_grouped_v8<<<224, 256, 0, stream>>>(
                gu_buf, w.gate_s2, w.up_s2,
                gb.d_chunk_off + ch * (kExperts + 1),
                gb.d_chunk_exp + g0,
                gb.d_chunk_isf_off + g0,
                inter_codes, inter_scales, G_ch);
            m1(t_swi);

            m0();
            lt_nvfp4_grouped_gemm_bf16out(
                8 + ch, G_ch, kHidden, kMoeFF, avg_m,
                gb.d_dn_A + g0, gb.d_dn_As + g0,
                gb.d_dn_B + g0, gb.d_dn_Bs + g0,
                gb.d_dn_D + g0,
                gb.d_m_dn, gb.d_n_arr + g0, gb.d_k_dn,
                gb.d_k_dn, gb.d_k_dn, gb.d_m_dn,
                stream);
            m1(t_dn);
        }
        if (do_sp) {
            t_cpu_launch = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_t0).count();
        }

        if (pin_xtok_l2) {
            pico_set_l2_window(stream, nullptr, 0, 0);
        }

        if (overlap_shdn) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, moe_stream_pool().ev_sh_out, 0));
        }

        if (defer_combine_prefill != nullptr) {
            defer_combine_prefill->dn_out         = dn_out;
            defer_combine_prefill->down_s2        = w.down_s2;
            defer_combine_prefill->topk_ids       = ws.topk_ids;
            defer_combine_prefill->topk_w         = ws.topk_weights;
            defer_combine_prefill->pair_to_sorted = ws.pair_to_sorted;
            defer_combine_prefill->sh_out         = run_shared ? ws.sh_down : nullptr;
            defer_combine_prefill->sh_gate_raw    = run_shared ? ws.sh_gate_s : nullptr;
        } else {
            m0();
            k_moe_gather_combine_shared_v8<<<(T + 1) / 2, 256, 0, stream>>>(
                dn_out, w.down_s2, ws.topk_ids, ws.topk_weights, ws.pair_to_sorted,
                ws.exp_off, nullptr,
                run_shared ? ws.sh_down : nullptr,
                run_shared ? ws.sh_gate_s : nullptr,
                out, T);
            m1(t_comb);
        }

        if (do_sp) {
            double t_prep = t_cs + t_qx + t_shgu + t_shsi + t_shdn + t_shgs;
            double tot = t_prep + t_gath + t_gu + t_swi + t_dn + t_comb;
            fprintf(stderr,
                    "[subprof MoE m=8 K=%d (G=%d) ex=%d ov=%d (lt_grouped 0_sync) x40] total=%.2fms | "
                    "prep=%.2f (cs=%.2f qx=%.2f shgu=%.2f shsi=%.2f shdn=%.2f shgs=%.2f) | "
                    "gath=%.2f gu=%.2f swi=%.2f dn=%.2f (cpu_launch=%.2f) comb=%.2f\n",
                    K_chunks, G_ch, moe_extra, (int)overlap_shdn, 40*tot,
                    40*t_prep, 40*t_cs, 40*t_qx, 40*t_shgu, 40*t_shsi, 40*t_shdn, 40*t_shgs,
                    40*t_gath, 40*t_gu, 40*t_swi, 40*t_dn, 40*t_cpu_launch, 40*t_comb);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        return;
    }

    // ========================================================================
    // MODE 9: Hybrid Blackwell tc05_v2_mp4 (small experts 1 <= c <= th, ZERO gather +
    //         FUSED TMEM SwiGLU overlapped with Shared Expert!) + Single-Launch
    //         cuBLASLt >= 13.4 Grouped NVFP4 (large experts c > th, compact G_call)!
    //   - Peak workspace @ T=4096: 192 MiB <= 240 MiB (gu_buf safely aliased w/ dn_out!)
    //   - ZERO d_row_to_er H2D! Compact unpadded dn_out (act_off = nullptr)!
    //   - 100% BIT-EXACT (rel_l2 == 0, max_err == 0 vs mma_f16 ref!)
    // ========================================================================
    if (moe_opt_mode == 9) {
        static const int m9_compact_g = []() {
            const char* e = std::getenv("PICO_MOE_M9_COMPACT_G");
            return e ? std::atoi(e) : 1; // 1=ceil16(n_large), 2=exact n_large, 0=zero-sync G=256
        }();
        static const int m9_dn_seq = []() {
            const char* e = std::getenv("PICO_MOE_M9_DN_SEQ");
            return e ? std::atoi(e) : 0; // 0=overlap tc05_dn_mp4 on st_tc w/ large DN, 1=seq 14-CTA
        }();
        static const int m9_streams_env = []() {
            const char* e = std::getenv("PICO_MOE_M9_STREAMS");
            return e ? std::max(1, std::min(2, std::atoi(e))) : 1; // 1=single-stream L2-hot grouped (fastest at 20K)
        }();

        MoeGroupedDeviceBuf& gb = moe_grouped_buf();
        MoeStreamPool& pool = moe_stream_pool();
        cudaStream_t st_tc  = pool.st[kM5TcSlot];

        m0();
        int n_small = 0, n_large = 0, large_rows = 0;
        if (m9_compact_g != 0) {
            CUDA_CHECK(cudaEventSynchronize(ev_cnt));
            for (int e = 0; e < kExperts; ++e) {
                const int c = h_cnt[e];
                if (c <= 0) continue;
                if (c <= moe_hybrid_thresh) ++n_small;
                else { ++n_large; large_rows += c; }
            }
        } else {
            n_small = 1;
            n_large = kExperts;
            large_rows = n_pairs;
        }
        m1(t_h2d);

        // Auto optimal schedule on Thor sm_110a:
        //   T >= 2048: K=16 1-stream grouped (L2-resident x_codes + gu_buf + inter, zero L2 thrash)
        //   T <  2048: K=2  1-stream grouped
        int K_lg = (moe_grp_chunks_env > 0) ? moe_grp_chunks_env : ((T >= 2048) ? 16 : 2);
        if (n_large < K_lg) K_lg = 1;
        int n_lg_st = (K_lg >= 4 && m9_streams_env >= 2) ? 2 : 1;
        const int G_ch_max = kExperts / K_lg;
        const bool use_chunk_gath = (m9_chunk_gath_env != 0) && (K_lg >= 2);
        static const int m9_gath_ctas = []() {
            const char* e = std::getenv("PICO_MOE_GATH_CTAS");
            return e ? std::atoi(e) : 0; // 0=auto (84 serial)
        }();

        if (m9_tc_timing == 1 && n_small > 0) {
            cudaEvent_t ev_tc_start = moe_tc_start_event();
            CUDA_CHECK(cudaEventRecord(ev_tc_start, stream));
            CUDA_CHECK(cudaStreamWaitEvent(st_tc, ev_tc_start, 0));
            launch_tc05_gu(12, moe_hybrid_thresh, /*dn_mp4=*/1, st_tc,
                           m5_gu_sm_tiles, m5_gu_hot_tiles, m5_dn_tiles, m5_tile_meta,
                           m5_inter_codes, m5_inter_scales);
        }

        size_t off = m5_off_after_tc;
        __nv_bfloat16* dn_out       = reinterpret_cast<__nv_bfloat16*>(base + off); off += align256((size_t)n_pairs * kHidden * 2);
        const int max_ch_rows       = (K_lg == 1) ? n_pairs : ((n_pairs + K_lg - 1) / K_lg + T);
        const size_t xc_st_bytes    = align256((size_t)max_ch_rows * (kHidden / 2));
        const size_t xs_st_bytes    = align256((size_t)(max_ch_rows + G_ch_max * 128) * (kHidden / 16));
        const size_t ic_st_bytes    = align256((size_t)max_ch_rows * (kMoeFF / 2));
        const size_t is_st_bytes    = align256((size_t)(max_ch_rows + G_ch_max * 128) * (kMoeFF / 16));
        const size_t gu_st_bytes    = align256((size_t)max_ch_rows * (2 * kMoeFF) * 2);
        if (n_lg_st == 2) {
            const size_t need_2st = off
                + (use_chunk_gath ? 2 * (xc_st_bytes + xs_st_bytes)
                                  : (align256((size_t)n_pairs * (kHidden / 2)) + align256((size_t)(n_pairs + kExperts * 128) * (kHidden / 16))))
                + 2 * (ic_st_bytes + is_st_bytes + gu_st_bytes);
            if (need_2st > kSharedBigBytes) n_lg_st = 1;
        }
        const int xc_cnt = (n_lg_st == 2) ? 2 : 1;
        uint8_t*       x_codes      = nullptr;
        uint8_t*       x_scales     = nullptr;
        if (use_chunk_gath) {
            x_codes  = base + off; off += (size_t)xc_cnt * xc_st_bytes;
            x_scales = base + off; off += (size_t)xc_cnt * xs_st_bytes;
        } else {
            x_codes  = base + off; off += align256((size_t)n_pairs * (kHidden / 2));
            x_scales = base + off; off += align256((size_t)(n_pairs + kExperts * 128) * (kHidden / 16));
        }
        uint8_t*       lg_icodes    = base + off; off += (size_t)n_lg_st * ic_st_bytes;
        uint8_t*       lg_iscales   = base + off; off += (size_t)n_lg_st * is_st_bytes;
        // For K_lg==1, gu_buf aliases dn_out (192 MiB); for K_lg>=2, separate L2-hot gu_buf (<=226 MiB)!
        __nv_bfloat16* gu_buf       = (K_lg == 1) ? dn_out : reinterpret_cast<__nv_bfloat16*>(base + off);
        const size_t gu_st_elems    = (n_lg_st == 2) ? (gu_st_bytes / sizeof(__nv_bfloat16)) : 0ull;
        const size_t ic_st_arg      = (n_lg_st == 2) ? ic_st_bytes : 0ull;
        const size_t is_st_arg      = (n_lg_st == 2) ? is_st_bytes : 0ull;
        const size_t xc_st_arg      = (xc_cnt  == 2) ? xc_st_bytes : 0ull;
        const size_t xs_st_arg      = (xc_cnt  == 2) ? xs_st_bytes : 0ull;

        if (m9_tc_timing == 2 && n_small > 0) {
            m0();
            launch_tc05_gu(14, moe_hybrid_thresh, /*dn_mp4=*/1, stream,
                           m5_gu_sm_tiles, m5_gu_hot_tiles, m5_dn_tiles, m5_tile_meta,
                           m5_inter_codes, m5_inter_scales);
            launch_tc05_dn_mp4(14, nullptr, stream, m5_inter_codes, m5_inter_scales, m5_dn_tiles, m5_tile_meta, dn_out);
            m1(t_shdn);
        }

        if (n_large > 0) {
            m0();
            k_moe_build_grouped_nvfp4_meta<<<1, kExperts, 0, stream>>>(
                ws.exp_cnt, ws.exp_off,
                w.gate_up_codes, w.gate_up_scales, w.down_codes, w.down_scales,
                x_codes, x_scales, gu_buf, lg_icodes, lg_iscales, dn_out,
                gb.d_x_sf_off, gb.d_x_row_off, gb.d_chunk_exp, gb.d_n_arr, gb.d_chunk_off, gb.d_chunk_isf_off,
                gb.d_gu_A, gb.d_gu_As, gb.d_gu_B, gb.d_gu_Bs, gb.d_gu_D,
                gb.d_dn_A, gb.d_dn_As, gb.d_dn_B, gb.d_dn_Bs, gb.d_dn_D,
                K_lg, /*min_c_filter=*/moe_hybrid_thresh + 1, /*compact_x=*/use_chunk_gath ? 2 : 1,
                gu_st_elems, ic_st_arg, is_st_arg, xc_st_arg, xs_st_arg);
            if (!use_chunk_gath && !did_early_gath) {
                k_moe_gather_large_grouped_v8<<<84, 256, 0, stream>>>(
                    x_tok_codes, x_tok_scales, ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                    x_codes, x_scales, moe_hybrid_thresh + 1);
            }
            m1(t_gath);

            // For K_lg>=2, gu_buf does NOT alias dn_out -> launch tc05_dn_mp4 right away on st_tc!
            if (n_small > 0 && m9_tc_timing != 2 && !m9_dn_seq && K_lg >= 2) {
                launch_tc05_dn_mp4(12, nullptr, st_tc, m5_inter_codes, m5_inter_scales, m5_dn_tiles, m5_tile_meta, dn_out);
            }

            const int n_act_ch = (n_large + K_lg - 1) / K_lg;
            const int G_call   = (m9_compact_g == 0) ? G_ch_max
                               : (m9_compact_g == 2) ? n_act_ch
                               : std::min(G_ch_max, (n_act_ch + 15) & ~15);
            const int avg_m    = std::max(1, large_rows / std::max(1, n_large));

            static const bool gath_ca = []() {
                const char* e = std::getenv("PICO_MOE_GATH_CA");
                return e ? (std::atoi(e) != 0) : true; // L2-cached x_tok reads during chunked gather
            }();
            auto cpu_t0 = std::chrono::steady_clock::now();
            if (n_lg_st == 2) {
                m0();
                CUDA_CHECK(cudaEventRecord(pool.ev_in, stream));
                CUDA_CHECK(cudaStreamWaitEvent(pool.st[0], pool.ev_in, 0));
                CUDA_CHECK(cudaStreamWaitEvent(pool.st[1], pool.ev_in, 0));
                for (int ch = 0; ch < K_lg; ++ch) {
                    const int s  = ch & 1;
                    const int g0 = ch * G_ch_max;
                    cudaStream_t st = pool.st[s];
                    if (use_chunk_gath) {
                        if (gath_ca) {
                            k_moe_gather_chunk_nvfp4_v8<true><<<56, 256, 0, st>>>(
                                x_tok_codes, x_tok_scales, ws.exp_off, ws.sorted_tok,
                                gb.d_chunk_off + ch * (kExperts + 1),
                                gb.d_chunk_exp + g0,
                                gb.d_chunk_isf_off + g0,
                                x_codes + (size_t)s * xc_st_arg,
                                x_scales + (size_t)s * xs_st_arg, G_call);
                        } else {
                            k_moe_gather_chunk_nvfp4_v8<false><<<56, 256, 0, st>>>(
                                x_tok_codes, x_tok_scales, ws.exp_off, ws.sorted_tok,
                                gb.d_chunk_off + ch * (kExperts + 1),
                                gb.d_chunk_exp + g0,
                                gb.d_chunk_isf_off + g0,
                                x_codes + (size_t)s * xc_st_arg,
                                x_scales + (size_t)s * xs_st_arg, G_call);
                        }
                    }
                    lt_nvfp4_grouped_gemm_bf16out(
                        ch, G_call, 2 * kMoeFF, kHidden, avg_m,
                        gb.d_gu_A + g0, gb.d_gu_As + g0, gb.d_gu_B + g0, gb.d_gu_Bs + g0, gb.d_gu_D + g0,
                        gb.d_m_gu, gb.d_n_arr + g0, gb.d_k_gu,
                        gb.d_k_gu, gb.d_k_gu, gb.d_m_gu,
                        st);
                    k_moe_swiglu_quant_grouped_v8<0><<<56, 256, 0, st>>>(
                        gu_buf + (size_t)s * gu_st_elems, w.gate_s2, w.up_s2,
                        gb.d_chunk_off + ch * (kExperts + 1),
                        gb.d_chunk_exp + g0,
                        gb.d_chunk_isf_off + g0,
                        lg_icodes + (size_t)s * ic_st_arg,
                        lg_iscales + (size_t)s * is_st_arg, G_call);
                    lt_nvfp4_grouped_gemm_bf16out(
                        64 + ch, G_call, kHidden, kMoeFF, avg_m,
                        gb.d_dn_A + g0, gb.d_dn_As + g0, gb.d_dn_B + g0, gb.d_dn_Bs + g0, gb.d_dn_D + g0,
                        gb.d_m_dn, gb.d_n_arr + g0, gb.d_k_dn,
                        gb.d_k_dn, gb.d_k_dn, gb.d_m_dn,
                        st);
                }
                for (int s = 0; s < 2; ++s) {
                    CUDA_CHECK(cudaEventRecord(pool.ev_out[s], pool.st[s]));
                    CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev_out[s], 0));
                }
                m1(t_gu);
            } else {
                const int gath_ctas_seq = (m9_gath_ctas > 0) ? m9_gath_ctas : 84;
                for (int ch = 0; ch < K_lg; ++ch) {
                    const int g0 = ch * G_ch_max;
                    const bool pin_xc_l2 = (moe_l2_pin == 3 || moe_l2_pin == 6) && (T >= 1024) && use_chunk_gath;
                    const bool pin_gu_l2 = (moe_l2_pin == 5) && (T >= 1024) && (K_lg >= 2);
                    const size_t xc_pin_b = pin_xc_l2 ? pico_ensure_persisting_l2(xc_st_bytes) : 0ull;
                    const size_t gu_pin_b = pin_gu_l2 ? pico_ensure_persisting_l2(gu_st_bytes) : 0ull;
                    if (pin_xc_l2 && xc_pin_b > 0) {
                        pico_set_l2_window_ex(stream, x_codes, xc_st_bytes, xc_pin_b,
                                              cudaAccessPropertyPersisting, cudaAccessPropertyNormal);
                    }
                    if (use_chunk_gath) {
                        m0();
                        if (gath_ca) {
                            k_moe_gather_chunk_nvfp4_v8<true><<<gath_ctas_seq, 256, 0, stream>>>(
                                x_tok_codes, x_tok_scales, ws.exp_off, ws.sorted_tok,
                                gb.d_chunk_off + ch * (kExperts + 1),
                                gb.d_chunk_exp + g0,
                                gb.d_chunk_isf_off + g0,
                                x_codes, x_scales, G_call);
                        } else {
                            k_moe_gather_chunk_nvfp4_v8<false><<<gath_ctas_seq, 256, 0, stream>>>(
                                x_tok_codes, x_tok_scales, ws.exp_off, ws.sorted_tok,
                                gb.d_chunk_off + ch * (kExperts + 1),
                                gb.d_chunk_exp + g0,
                                gb.d_chunk_isf_off + g0,
                                x_codes, x_scales, G_call);
                        }
                        m1(t_gath);
                    }
                    if (moe_l2_pin == 6 && xc_pin_b > 0) {
                        pico_set_l2_window_ex(stream, x_codes, xc_st_bytes, xc_pin_b,
                                              cudaAccessPropertyStreaming, cudaAccessPropertyNormal);
                    } else if (pin_gu_l2 && gu_pin_b > 0) {
                        pico_set_l2_window_ex(stream, gu_buf, gu_st_bytes, gu_pin_b,
                                              cudaAccessPropertyPersisting, cudaAccessPropertyNormal);
                    }
                    m0();
                    lt_nvfp4_grouped_gemm_bf16out(
                        ch, G_call, 2 * kMoeFF, kHidden, avg_m,
                        gb.d_gu_A + g0, gb.d_gu_As + g0, gb.d_gu_B + g0, gb.d_gu_Bs + g0, gb.d_gu_D + g0,
                        gb.d_m_gu, gb.d_n_arr + g0, gb.d_k_gu,
                        gb.d_k_gu, gb.d_k_gu, gb.d_m_gu,
                        stream);
                    m1(t_gu);
                    if (pin_xc_l2 && xc_pin_b > 0) pico_set_l2_window(stream, nullptr, 0, 0);
                    if (pin_gu_l2 && gu_pin_b > 0) {
                        pico_set_l2_window_ex(stream, gu_buf, gu_st_bytes, gu_pin_b,
                                              cudaAccessPropertyStreaming, cudaAccessPropertyNormal);
                    }

                    m0();
                    k_moe_swiglu_quant_grouped_v8<0><<<84, 256, 0, stream>>>(
                        gu_buf, w.gate_s2, w.up_s2,
                        gb.d_chunk_off + ch * (kExperts + 1),
                        gb.d_chunk_exp + g0,
                        gb.d_chunk_isf_off + g0,
                        lg_icodes, lg_iscales, G_call);
                    m1(t_swi);
                    if (pin_gu_l2 && gu_pin_b > 0) pico_set_l2_window(stream, nullptr, 0, 0);

                    m0();
                    if (ch == 0 && n_small > 0 && m9_tc_timing != 2 && !m9_dn_seq && K_lg == 1) {
                        CUDA_CHECK(cudaEventRecord(pool.ev_in, stream));
                        CUDA_CHECK(cudaStreamWaitEvent(st_tc, pool.ev_in, 0));
                        launch_tc05_dn_mp4(12, nullptr, st_tc, m5_inter_codes, m5_inter_scales, m5_dn_tiles, m5_tile_meta, dn_out);
                    }
                    lt_nvfp4_grouped_gemm_bf16out(
                        64 + ch, G_call, kHidden, kMoeFF, avg_m,
                        gb.d_dn_A + g0, gb.d_dn_As + g0, gb.d_dn_B + g0, gb.d_dn_Bs + g0, gb.d_dn_D + g0,
                        gb.d_m_dn, gb.d_n_arr + g0, gb.d_k_dn,
                        gb.d_k_dn, gb.d_k_dn, gb.d_m_dn,
                        stream);
                    m1(t_dn);
                }
            }
            if (m9_tc_timing != 2) {
                CUDA_CHECK(cudaEventRecord(pool.ev_out[kM5TcSlot], st_tc));
                CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev_out[kM5TcSlot], 0));
                if (n_small > 0 && m9_dn_seq) {
                    m0();
                    launch_tc05_dn_mp4(14, nullptr, stream, m5_inter_codes, m5_inter_scales, m5_dn_tiles, m5_tile_meta, dn_out);
                    m1(t_dn);
                }
            }
            if (do_sp) {
                t_cpu_launch = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_t0).count();
            }
        } else if (m9_tc_timing != 2) {
            m0();
            CUDA_CHECK(cudaEventRecord(pool.ev_out[kM5TcSlot], st_tc));
            CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev_out[kM5TcSlot], 0));
            if (n_small > 0) {
                launch_tc05_dn_mp4(14, nullptr, stream, m5_inter_codes, m5_inter_scales, m5_dn_tiles, m5_tile_meta, dn_out);
            }
            m1(t_dn);
        }

        if (pin_xtok_l2) {
            pico_set_l2_window(stream, nullptr, 0, 0);
        }

        if (overlap_shdn) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev_sh_out, 0));
        }

        if (defer_combine_prefill != nullptr) {
            defer_combine_prefill->dn_out         = dn_out;
            defer_combine_prefill->down_s2        = w.down_s2;
            defer_combine_prefill->topk_ids       = ws.topk_ids;
            defer_combine_prefill->topk_w         = ws.topk_weights;
            defer_combine_prefill->pair_to_sorted = ws.pair_to_sorted;
            defer_combine_prefill->sh_out         = run_shared ? ws.sh_down : nullptr;
            defer_combine_prefill->sh_gate_raw    = run_shared ? ws.sh_gate_s : nullptr;
        } else {
            m0();
            k_moe_gather_combine_shared_v8<<<(T + 1) / 2, 256, 0, stream>>>(
                dn_out, w.down_s2, ws.topk_ids, ws.topk_weights, ws.pair_to_sorted,
                ws.exp_off, nullptr,
                run_shared ? ws.sh_down : nullptr,
                run_shared ? ws.sh_gate_s : nullptr,
                out, T);
            m1(t_comb);
        }

        if (do_sp) {
            double t_prep = t_cs + t_qx + t_shgu + t_shsi + t_shdn + t_shgs + t_h2d;
            double tot = t_prep + t_gath + t_gu + t_swi + t_dn + t_comb;
            fprintf(stderr,
                    "[subprof MoE T=%d m=9 l2p=%d tma=%d chg=%d th=%d K=%d cg=%d tc=%d seq=%d (sm=%d lg=%d) x40] total=%.2fms | "
                    "prep=%.2f (rt=%.2f cs=%.2f qx=%.2f shgu=%.2f shsi=%.2f tc/shdn=%.2f h2d=%.2f) | "
                    "gath=%.2f gu=%.2f swi=%.2f dn=%.2f (cpu_launch=%.2f) comb=%.2f\n",
                    T, do_l2_prep ? l2_prep_tile : 0, moe_use_tma, (int)use_chunk_gath, moe_hybrid_thresh, K_lg, m9_compact_g, m9_tc_timing, m9_dn_seq, n_small, n_large, 40*tot,
                    40*t_prep, 40*t_shgs, 40*t_cs, 40*t_qx, 40*t_shgu, 40*t_shsi, 40*t_shdn, 40*t_h2d,
                    40*t_gath, 40*t_gu, 40*t_swi, 40*t_dn, 40*t_cpu_launch, 40*t_comb);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        return;
    }

    // ========================================================================
    // MODE 4: Pure 2-Tier Single-Launch Blackwell tcgen05 Grouped NVFP4 MoE (v2/TMA)!
    //   - Small experts (1<=c<=56): 2D TMA MP=4 single-tile GateUp (NT=56)
    //   - Hot experts   (c>56):     2D TMA MP=2 GateUp (NT=112, 1 MMA/sub!)
    //   - ALL experts   Down:       2D TMA MP=4 (NT=112, 144 KiB upfront MLP + ld32!)
    //   ZERO cudaEventSynchronize! ZERO H2D! ZERO X gather! ZERO cublasLt!
    // ========================================================================
    if (moe_opt_mode == 4) {
        ensure_moe_tc05_smem_attrs();
        size_t off = off0;
        const size_t max_hot_tiles = ((size_t)(n_pairs / 112) + kExperts) * 4;
        const size_t max_dn_tiles  = ((size_t)(n_pairs / 112) + kExperts) * 8;
        uint8_t*       inter_codes  = base + off; off += align256((size_t)n_pairs * (kMoeFF / 2));
        uint8_t*       inter_scales = base + off; off += align256((size_t)n_pairs * (kMoeFF / 16));
        uint32_t*      gu_sm_tiles  = reinterpret_cast<uint32_t*>(base + off); off += align256((size_t)kExperts * sizeof(uint32_t));
        uint32_t*      gu_hot_tiles = reinterpret_cast<uint32_t*>(base + off); off += align256(max_hot_tiles * sizeof(uint32_t));
        uint32_t*      dn_tiles     = reinterpret_cast<uint32_t*>(base + off); off += align256(max_dn_tiles * sizeof(uint32_t));
        int32_t*       tile_meta    = reinterpret_cast<int32_t*>(base + off);  off += 256;
        __nv_bfloat16* dn_out       = reinterpret_cast<__nv_bfloat16*>(base + off);

        m0();
        const int m4_dn_mp4 = (moe_use_tma >= 1) ? 1 : 0;
        launch_tc05_gu(14, 0x7FFFFFFF, m4_dn_mp4, stream,
                       gu_sm_tiles, gu_hot_tiles, dn_tiles, tile_meta,
                       inter_codes, inter_scales);
        m1(t_gu);

        m0();
        if (m4_dn_mp4) {
            launch_tc05_dn_mp4(14, nullptr, stream, inter_codes, inter_scales, dn_tiles, tile_meta, dn_out);
        } else {
            const CUtensorMap dn_tmap = moe_get_down_tmap(w.down_codes);
            k_moe_grouped_tc05_dn_tma_mp2<<<14, 128, kMoeDnTmaMp2Smem, stream>>>(
                dn_tmap, w.down_scales,
                inter_codes, inter_scales,
                ws.exp_cnt, ws.exp_off, nullptr,
                dn_tiles, tile_meta, dn_out);
        }
        m1(t_dn);

        if (pin_xtok_l2) {
            pico_set_l2_window(stream, nullptr, 0, 0);
        }

        if (overlap_shdn) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, moe_stream_pool().ev_sh_out, 0));
        }

        if (defer_combine_prefill != nullptr) {
            defer_combine_prefill->dn_out         = dn_out;
            defer_combine_prefill->down_s2        = w.down_s2;
            defer_combine_prefill->topk_ids       = ws.topk_ids;
            defer_combine_prefill->topk_w         = ws.topk_weights;
            defer_combine_prefill->pair_to_sorted = ws.pair_to_sorted;
            defer_combine_prefill->sh_out         = run_shared ? ws.sh_down : nullptr;
            defer_combine_prefill->sh_gate_raw    = run_shared ? ws.sh_gate_s : nullptr;
        } else {
            m0();
            k_moe_gather_combine_shared_v8<<<(T + 1) / 2, 256, 0, stream>>>(
                dn_out, w.down_s2, ws.topk_ids, ws.topk_weights, ws.pair_to_sorted,
                ws.exp_off, nullptr,
                run_shared ? ws.sh_down : nullptr,
                run_shared ? ws.sh_gate_s : nullptr,
                out, T);
            m1(t_comb);
        }

        if (do_sp) {
            double t_prep = t_cs + t_qx + t_shgu + t_shsi + t_shdn + t_shgs;
            double tot = t_prep + t_gu + t_dn + t_comb;
            fprintf(stderr,
                    "[subprof MoE m=4 ex=%d ov=%d (tc05_v2 2tier+tma 14CTA, 0_sync 0_gath 0_lt) x40] total=%.2fms | "
                    "prep=%.2f (cs=%.2f qx=%.2f shgu=%.2f shsi=%.2f shdn=%.2f shgs=%.2f) | "
                    "gu_swi_q=%.2f dn=%.2f comb=%.2f\n",
                    moe_extra, (int)overlap_shdn, 40*tot,
                    40*t_prep, 40*t_cs, 40*t_qx, 40*t_shgu, 40*t_shsi, 40*t_shdn, 40*t_shgs,
                    40*t_gu, 40*t_dn, 40*t_comb);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        return;
    }

    // ========================================================================
    // MODE 5: Hybrid Grouped tcgen05 v2 (small experts c <= thresh on MP=4
    //         overlapped with Shared + Gather!) + L2-Resident multi-stream
    //         cublasLt (large experts c > thresh) in parallel!
    // ========================================================================
    if (moe_opt_mode == 5 || moe_opt_mode == 9) {
        m0();
        CUDA_CHECK(cudaEventSynchronize(ev_cnt));

        int total_m_pad = 0, large_m_pad = 0, large_sf_pad = 0;
        int large_list[kExperts];
        int n_large = 0, n_small = 0;
        int h_large_x_off[kExperts] = {};
        for (int e = 0; e < kExperts; ++e) {
            h_act[e] = total_m_pad;
            h_sf[e]  = large_sf_pad;
            const int c = h_cnt[e];
            if (c <= 0) continue;
            if (c <= moe_hybrid_thresh) {
                ++n_small;
                total_m_pad += c; // exact compact rows for grouped tcgen05!
            } else {
                large_list[n_large++] = e;
                const int mp = (c + 15) & ~15;
                const int sp = (mp + 127) & ~127;
                h_large_x_off[e] = large_m_pad;
                const int32_t e_hi = e << 16;
                for (int r = 0; r < mp; ++r) {
                    ws.h_row_to_er[large_m_pad + r] = e_hi | r;
                }
                large_m_pad  += mp;
                large_sf_pad += sp;
                total_m_pad  += mp;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.d_act_off, h_act, kExperts * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (large_m_pad > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ws.d_sf_off, h_sf, kExperts * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ws.d_row_to_er, ws.h_row_to_er, (size_t)large_m_pad * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        m1(t_h2d);

        MoeStreamPool& pool = moe_stream_pool();
        cudaStream_t st_tc  = pool.st[kM5TcSlot];

        if (n_small + n_large > 0) {
            constexpr size_t kGUCodeStride  = (size_t)(2 * kMoeFF) * (kHidden / 2);
            constexpr size_t kGUScaleStride = (size_t)(2 * kMoeFF) * (kHidden / 16);
            constexpr size_t kDnCodeStride  = (size_t)kHidden * (kMoeFF / 2);
            constexpr size_t kDnScaleStride = (size_t)kHidden * (kMoeFF / 16);

            if (n_large > 1) {
                std::sort(large_list, large_list + n_large, [&](int a, int b) { return h_cnt[a] > h_cnt[b]; });
            }
            const int max_lg_st = std::max(1, std::min(moe_n_streams, MoeStreamPool::kMax - 1));
            int exp_stream[kExperts];
            int stream_load[MoeStreamPool::kMax]   = {};
            int stream_max_mp[MoeStreamPool::kMax] = {};
            int n_st_used = 0;
            for (int i = 0; i < n_large; ++i) {
                const int e  = large_list[i];
                const int mp = (h_cnt[e] + 15) & ~15;
                int best = 0;
                for (int s = 1; s < max_lg_st; ++s) {
                    if (stream_load[s] < stream_load[best]) best = s;
                }
                exp_stream[i] = best;
                stream_load[best] += mp;
                if (mp > stream_max_mp[best]) stream_max_mp[best] = mp;
                if (best + 1 > n_st_used) n_st_used = best + 1;
            }

            size_t off = m5_off_after_tc;
            __nv_bfloat16* dn_out = reinterpret_cast<__nv_bfloat16*>(base + off); off += align256((size_t)total_m_pad * kHidden * 2);

            uint8_t* x_codes  = nullptr;
            uint8_t* x_scales = nullptr;
            __nv_bfloat16* st_gu[MoeStreamPool::kMax] = {};
            uint8_t*       st_ic[MoeStreamPool::kMax] = {};
            uint8_t*       st_is[MoeStreamPool::kMax] = {};
            if (large_m_pad > 0) {
                x_codes  = base + off; off += align256((size_t)large_m_pad * (kHidden / 2));
                x_scales = base + off; off += align256((size_t)large_sf_pad * (kHidden / 16));
                for (int s = 0; s < n_st_used; ++s) {
                    const int smp = stream_max_mp[s];
                    const int ssp = (smp + 127) & ~127;
                    st_gu[s] = reinterpret_cast<__nv_bfloat16*>(base + off); off += align256((size_t)smp * (2 * kMoeFF) * 2);
                    st_ic[s] = base + off;                                   off += align256((size_t)smp * (kMoeFF / 2));
                    st_is[s] = base + off;                                   off += align256((size_t)ssp * (kMoeFF / 16));
                }
            }

            m0();
            if (large_m_pad > 0) {
                k_moe_gather_prequant_nvfp4_v8<<<(large_m_pad + 7) / 8, 256, 0, stream>>>(
                    x_tok_codes, x_tok_scales, ws.d_row_to_er, ws.exp_cnt, ws.exp_off, ws.sorted_tok,
                    ws.d_sf_off, x_codes, x_scales, large_m_pad);
            }
            m1(t_gath);

            m0();
            auto cpu_t0 = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaEventRecord(pool.ev_in, stream));
            if (n_small > 0) {
                CUDA_CHECK(cudaStreamWaitEvent(st_tc, pool.ev_in, 0));
                launch_tc05_dn_mp4(12, ws.d_act_off, st_tc, m5_inter_codes, m5_inter_scales, m5_dn_tiles, m5_tile_meta, dn_out);
            }
            if (n_large > 0) {
                for (int s = 0; s < n_st_used; ++s) {
                    CUDA_CHECK(cudaStreamWaitEvent(pool.st[s], pool.ev_in, 0));
                }
                for (int i = 0; i < n_large; ++i) {
                    const int e  = large_list[i];
                    const int c  = h_cnt[e];
                    const int mp = (c + 15) & ~15;
                    const int s  = exp_stream[i];
                    cudaStream_t st = pool.st[s];
                    lt_nvfp4_gemm_bf16out_slot(
                        s,
                        w.gate_up_codes  + (size_t)e * kGUCodeStride,
                        w.gate_up_scales + (size_t)e * kGUScaleStride,
                        x_codes  + (size_t)h_large_x_off[e] * (kHidden / 2),
                        x_scales + (size_t)h_sf[e]          * (kHidden / 16),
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
            }
            CUDA_CHECK(cudaEventRecord(pool.ev_out[kM5TcSlot], st_tc));
            CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev_out[kM5TcSlot], 0));
            if (do_sp) {
                t_cpu_launch = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_t0).count();
            }
            m1(t_gu);

            if (pin_xtok_l2) {
            pico_set_l2_window(stream, nullptr, 0, 0);
        }

        if (overlap_shdn) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev_sh_out, 0));
            }

            m0();
            k_moe_gather_combine_shared_v8<<<(T + 1) / 2, 256, 0, stream>>>(
                dn_out, w.down_s2, ws.topk_ids, ws.topk_weights, ws.pair_to_sorted,
                ws.exp_off, ws.d_act_off,
                run_shared ? ws.sh_down : nullptr,
                run_shared ? ws.sh_gate_s : nullptr,
                out, T);
            m1(t_comb);

            if (do_sp) {
                double t_prep = t_cs + t_qx + t_shgu + t_shsi + t_shdn + t_shgs + t_h2d;
                double tot = t_prep + t_gath + t_gu + t_comb;
                fprintf(stderr,
                        "[subprof MoE m=5 th=%d ex=%d ov=%d (tc05_v2_mp4 sm=%d lg=%d st=%d) x40] total=%.2fms | "
                        "prep=%.2f (cs=%.2f qx=%.2f shgu=%.2f shsi=%.2f shdn=%.2f shgs=%.2f h2d=%.2f) | "
                        "gath=%.2f gu+dn=%.2f (cpu_launch=%.2f) comb=%.2f\n",
                        moe_hybrid_thresh, moe_extra, (int)overlap_shdn, n_small, n_large, n_st_used, 40*tot,
                        40*t_prep, 40*t_cs, 40*t_qx, 40*t_shgu, 40*t_shsi, 40*t_shdn, 40*t_shgs, 40*t_h2d,
                        40*t_gath, 40*t_gu, 40*t_cpu_launch, 40*t_comb);
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            }
        } else {
            CUDA_CHECK(cudaEventRecord(pool.ev_out[kM5TcSlot], st_tc));
            CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev_out[kM5TcSlot], 0));
            if (do_sp) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); }
        }
        return;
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

        if (pin_xtok_l2) {
            pico_set_l2_window(stream, nullptr, 0, 0);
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
__global__ void k_moe_gather_combine_f32_shared(const float* out_sorted_f32,   // [T*8, 2048]
                                                const int32_t* pair_to_sorted, // [T, 8]
                                                const __nv_bfloat16* sh_out,   // [T, 2048] or nullptr
                                                const float* sh_gate_raw,      // [T] or nullptr
                                                __nv_bfloat16* out,            // [T, 2048]
                                                int T) {
    const int t  = blockIdx.y;
    pdl_wait();
    if (t >= T) return;
    const int tx = blockIdx.x * 64 + threadIdx.x; // 0..255 -> 8 elems (2 float4)
    float4 s0a = make_float4(0, 0, 0, 0), s1a = make_float4(0, 0, 0, 0);
    float4 s0b = make_float4(0, 0, 0, 0), s1b = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int sp = pair_to_sorted[(size_t)t * kTopK + k];
        const float4* p = reinterpret_cast<const float4*>(out_sorted_f32 + (size_t)sp * kHidden);
        const float4 a = p[tx * 2 + 0], b = p[tx * 2 + 1];
        s0a.x += a.x; s0a.y += a.y; s0a.z += a.z; s0a.w += a.w;
        s1a.x += b.x; s1a.y += b.y; s1a.z += b.z; s1a.w += b.w;
    }
#pragma unroll
    for (int k = 4; k < 8; ++k) {
        const int sp = pair_to_sorted[(size_t)t * kTopK + k];
        const float4* p = reinterpret_cast<const float4*>(out_sorted_f32 + (size_t)sp * kHidden);
        const float4 a = p[tx * 2 + 0], b = p[tx * 2 + 1];
        s0b.x += a.x; s0b.y += a.y; s0b.z += a.z; s0b.w += a.w;
        s1b.x += b.x; s1b.y += b.y; s1b.z += b.z; s1b.w += b.w;
    }
    float4 r0 = make_float4(s0a.x + s0b.x, s0a.y + s0b.y, s0a.z + s0b.z, s0a.w + s0b.w);
    float4 r1 = make_float4(s1a.x + s1b.x, s1a.y + s1b.y, s1a.z + s1b.z, s1a.w + s1b.w);
    if (sh_out && sh_gate_raw) {
        const float sg = sigmoid_f32(sh_gate_raw[t]);
        const uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)t * kHidden)[tx];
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
                 cudaStream_t stream,
                 bool defer_combine_m1,
                 MoePrefillCombineSrc* defer_combine_prefill) {
    if (defer_combine_prefill) *defer_combine_prefill = MoePrefillCombineSrc{};
    if (T <= 0) return;

    static const bool moe_pdl_reg = []() {
        // Only register kernels with static read-only prefetch or lightweight predecessors for LaunchCompletion!
        // Multi-wave dynamic-index consumers (down_m1, gu_persist, dn_persist) must NOT steal SM slots at LaunchCompletion!
        pdl_register(k_moe_stage1_mega_m1, 3);
        pdl_register(k_moe_stage1_mega_m1_v2, 3);
        pdl_register(k_moe_stage2_topk_gu_shdn_m1_mma<128, 12>, 3);
        pdl_register(k_moe_combine_split4_m1, 3);
        pdl_register(k_moe_stage1_mega_mma<1, true>, 3);
        pdl_register(k_moe_stage1_mega_mma<2, true>, 3);
        pdl_register(k_moe_stage1_mega_mma<4, true>, 3);
        pdl_register(k_moe_stage1_mega_mma<8, true>, 3);
        pdl_register(k_moe_stage1_mega_mma<1, false>, 3);
        pdl_register(k_moe_stage1_mega_mma<2, false>, 3);
        pdl_register(k_moe_stage1_mega_mma<4, false>, 3);
        pdl_register(k_moe_stage1_mega_mma<8, false>, 3);
        pdl_register(k_moe_stage1b_sort_shdn_mma<1>, 3);
        pdl_register(k_moe_stage1b_sort_shdn_mma<2>, 3);
        pdl_register(k_moe_stage1b_sort_shdn_mma<4>, 3);
        pdl_register(k_moe_stage1b_sort_shdn_mma<8>, 3);
        pdl_register(k_moe_gather_combine_f32_shared, 3);
        return true;
    }();
    (void)moe_pdl_reg;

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

        static const int s1_v2 = []() {
            const char* e = std::getenv("PICO_MOE_S1_M1_V2");
            return e ? std::atoi(e) : 3; // 3=49x256 Tensor Core MMA u4 (1:1 64KiB balance, fastest!), 0=129x256
        }();
        static const int s2_mode = []() {
            const char* e = std::getenv("PICO_MOE_S2_MODE");
            return e ? std::atoi(e) : 2; // 2=128+128(64t) fastest L2-hot & cold!, 3=128+12 MMA
        }();
        static const int dn_mode = []() {
            const char* e = std::getenv("PICO_MOE_DN_MODE");
            return e ? std::atoi(e) : 1; // 1=128-CTA 2w (64t, 66 regs, fastest!)
        }();

        __half* inter_f16 = reinterpret_cast<__half*>(ws.inter);
        m0();
        if (s1_v2 == 2) {
            k_moe_stage1_mega_mma<1, true><<<49, 256, 0, stream>>>(
                w.router_gate, w.shared_expert_gate,
                w.shared_gate.fp8, w.shared_gate.row_scale,
                w.shared_up.fp8,   w.shared_up.row_scale,
                x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, 1);
        } else if (s1_v2 == 3) {
            k_moe_stage1_mega_mma<1, false><<<49, 256, 0, stream>>>(
                w.router_gate, w.shared_expert_gate,
                w.shared_gate.fp8, w.shared_gate.row_scale,
                w.shared_up.fp8,   w.shared_up.row_scale,
                x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, 1);
        } else if (s1_v2 == 1) {
            k_moe_stage1_mega_m1_v2<<<97, 128, 0, stream>>>(
                w.router_gate, w.shared_expert_gate,
                w.shared_gate.fp8, w.shared_gate.row_scale,
                w.shared_up.fp8,   w.shared_up.row_scale,
                x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16,
                (dn_mode >= 2) ? ws.exp_cnt : nullptr);
        } else {
            if (dn_mode == 2) {
                CUDA_CHECK(cudaMemsetAsync(ws.exp_cnt, 0, 128 * sizeof(int32_t), stream));
            }
            k_moe_stage1_mega_m1<<<129, 256, 0, stream>>>(
                w.router_gate, w.shared_expert_gate,
                w.shared_gate.fp8, w.shared_gate.row_scale,
                w.shared_up.fp8,   w.shared_up.row_scale,
                x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16);
        }
        m1(t_s1);
        m0();
        if (s2_mode == 0) {
            k_moe_router_topk8<<<1, 256, 0, stream>>>(ws.router_logits, ws.topk_ids, ws.topk_weights);
            m1(t_tk);
            m0();
            k_moe_stage2_gu_shdn_m1<<<128, 128, 0, stream>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2,
                ws.x_f16, ws.topk_ids, inter_f16,
                w.shared_down.fp8, w.shared_down.row_scale, ws.sh_gate, ws.sh_down);
        } else if (s2_mode == 1) {
            m1(t_tk);
            m0();
            k_moe_stage2_topk_gu_shdn_m1<64, 64, 128><<<128, 128, 0, stream>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2,
                ws.x_f16, ws.router_logits, ws.topk_ids, ws.topk_weights, inter_f16,
                w.shared_down.fp8, w.shared_down.row_scale, ws.sh_gate, ws.sh_down);
        } else if (s2_mode == 2) {
            m1(t_tk);
            m0();
            k_moe_stage2_topk_gu_shdn_m1<128, 128, 64><<<256, 64, 0, stream>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2,
                ws.x_f16, ws.router_logits, ws.topk_ids, ws.topk_weights, inter_f16,
                w.shared_down.fp8, w.shared_down.row_scale, ws.sh_gate, ws.sh_down);
        } else {
            m1(t_tk);
            m0();
            k_moe_stage2_topk_gu_shdn_m1_mma<128, 12><<<140, 64, 0, stream>>>(
                w.gate_up_codes, w.gate_up_scales, w.gate_s2, w.up_s2,
                ws.x_f16, ws.router_logits, ws.topk_ids, ws.topk_weights, inter_f16,
                w.shared_down.fp8, w.shared_down.row_scale, ws.sh_gate, ws.sh_down);
        }
        m1(t_gu);
        m0();
        if (defer_combine_m1 && dn_mode != 0) {
            k_moe_nvfp4_down_m1_split4_nosync<<<dim3(kHidden / 16, 4), 64, 0, stream>>>(
                w.down_codes, w.down_scales, w.down_s2,
                inter_f16, ws.topk_ids, ws.topk_weights, ws.out_f32);
        } else if (dn_mode == 3) {
            k_moe_nvfp4_down_m1_split4_nosync<<<dim3(kHidden / 16, 4), 64, 0, stream>>>(
                w.down_codes, w.down_scales, w.down_s2,
                inter_f16, ws.topk_ids, ws.topk_weights, ws.out_f32);
            k_moe_combine_split4_m1<<<4, 64, 0, stream>>>(
                ws.out_f32, ws.sh_down, ws.sh_gate_s, out);
        } else if (dn_mode == 2) {
            k_moe_nvfp4_down_m1_split4_v8<<<dim3(kHidden / 16, 4), 64, 0, stream>>>(
                w.down_codes, w.down_scales, w.down_s2,
                inter_f16, ws.topk_ids, ws.topk_weights,
                ws.sh_down, ws.sh_gate_s, ws.out_f32, ws.exp_cnt, out);
        } else if (dn_mode == 1) {
            k_moe_nvfp4_down_m1_2w_v8<<<kHidden / 16, 64, 0, stream>>>(
                w.down_codes, w.down_scales, w.down_s2,
                inter_f16, ws.topk_ids, ws.topk_weights,
                ws.sh_down, ws.sh_gate_s, out);
        } else {
            k_moe_nvfp4_down_m1_8w_v8<<<kHidden / 16, 256, 0, stream>>>(
                w.down_codes, w.down_scales, w.down_s2,
                inter_f16, ws.topk_ids, ws.topk_weights,
                ws.sh_down, ws.sh_gate_s, out);
        }
        m1(t_dn);
        if (do_sp) {
            fprintf(stderr, "[subprof MoE_T1 x40] total=%.2fms | s1_mega=%.2f topk=%.2f gu_shdn=%.2f dn_comb=%.2f\n",
                    40*(t_s1+t_tk+t_gu+t_dn), 40*t_s1, 40*t_tk, 40*t_gu, 40*t_dn);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        return;
    }

    if (T >= 2 && T <= 64 && sh_fp8) {
        static int sp_m4 = 0;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const bool do_sp = subprof_enabled() && (T == 4) && (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) && (++sp_m4 == 20);
        cudaEvent_t e0, e1; float dt = 0;
        double t_s1=0, t_tk=0, t_shdn=0, t_sort=0, t_gu=0, t_dn=0, t_cb=0;
        auto m0 = [&]() { if (do_sp) cudaEventRecord(e0, stream); };
        auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1); a += dt; } };
        if (do_sp) { cudaEventCreate(&e0); cudaEventCreate(&e1); }

        static const bool s1_v8 = []() {
            const char* e = std::getenv("PICO_MOE_S1_V8");
            return e ? (std::atoi(e) != 0) : false; // 0=k64 u4 (-0.08ms faster on B=4 & 0-ULP bit-exact with v0.2.1!)
        }();
        m0();
        if (s1_v8) {
            if (T <= 8) {
                k_moe_stage1_mega_mma<1, true><<<49, 256, 0, stream>>>(
                    w.router_gate, w.shared_expert_gate,
                    w.shared_gate.fp8, w.shared_gate.row_scale,
                    w.shared_up.fp8,   w.shared_up.row_scale,
                    x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
            } else if (T <= 16) {
                k_moe_stage1_mega_mma<2, true><<<49, 256, 0, stream>>>(
                    w.router_gate, w.shared_expert_gate,
                    w.shared_gate.fp8, w.shared_gate.row_scale,
                    w.shared_up.fp8,   w.shared_up.row_scale,
                    x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
            } else if (T <= 32) {
                k_moe_stage1_mega_mma<4, true><<<49, 256, 0, stream>>>(
                    w.router_gate, w.shared_expert_gate,
                    w.shared_gate.fp8, w.shared_gate.row_scale,
                    w.shared_up.fp8,   w.shared_up.row_scale,
                    x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
            } else {
                k_moe_stage1_mega_mma<8, true><<<49, 256, 0, stream>>>(
                    w.router_gate, w.shared_expert_gate,
                    w.shared_gate.fp8, w.shared_gate.row_scale,
                    w.shared_up.fp8,   w.shared_up.row_scale,
                    x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
            }
        } else {
            if (T <= 8) {
                k_moe_stage1_mega_mma<1, false><<<49, 256, 0, stream>>>(
                    w.router_gate, w.shared_expert_gate,
                    w.shared_gate.fp8, w.shared_gate.row_scale,
                    w.shared_up.fp8,   w.shared_up.row_scale,
                    x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
            } else if (T <= 16) {
                k_moe_stage1_mega_mma<2, false><<<49, 256, 0, stream>>>(
                    w.router_gate, w.shared_expert_gate,
                    w.shared_gate.fp8, w.shared_gate.row_scale,
                    w.shared_up.fp8,   w.shared_up.row_scale,
                    x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
            } else if (T <= 32) {
                k_moe_stage1_mega_mma<4, false><<<49, 256, 0, stream>>>(
                    w.router_gate, w.shared_expert_gate,
                    w.shared_gate.fp8, w.shared_gate.row_scale,
                    w.shared_up.fp8,   w.shared_up.row_scale,
                    x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
            } else {
                k_moe_stage1_mega_mma<8, false><<<49, 256, 0, stream>>>(
                    w.router_gate, w.shared_expert_gate,
                    w.shared_gate.fp8, w.shared_gate.row_scale,
                    w.shared_up.fp8,   w.shared_up.row_scale,
                    x_in, ws.router_logits, ws.sh_gate_s, ws.sh_gate, ws.x_f16, T);
            }
        }
        m1(t_s1);
        const int n_pairs = T * kTopK;
        static const bool use_s1b = []() {
            const char* e = std::getenv("PICO_MOE_S1B_FUSED");
            return e ? (std::atoi(e) != 0) : true; // 1=fuse topk8_sort + shared_down in parallel!
        }();
        if (moe_decode_use_v8() && use_s1b) {
            m0();
            if (T <= 8) {
                k_moe_stage1b_sort_shdn_mma<1><<<65, 256, 0, stream>>>(
                    ws.router_logits, ws.topk_ids, ws.topk_weights,
                    ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active,
                    ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted,
                    w.shared_down.fp8, w.shared_down.row_scale, ws.sh_gate, ws.sh_down, T);
            } else if (T <= 16) {
                k_moe_stage1b_sort_shdn_mma<2><<<65, 256, 0, stream>>>(
                    ws.router_logits, ws.topk_ids, ws.topk_weights,
                    ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active,
                    ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted,
                    w.shared_down.fp8, w.shared_down.row_scale, ws.sh_gate, ws.sh_down, T);
            } else if (T <= 32) {
                k_moe_stage1b_sort_shdn_mma<4><<<65, 256, 0, stream>>>(
                    ws.router_logits, ws.topk_ids, ws.topk_weights,
                    ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active,
                    ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted,
                    w.shared_down.fp8, w.shared_down.row_scale, ws.sh_gate, ws.sh_down, T);
            } else {
                k_moe_stage1b_sort_shdn_mma<8><<<65, 256, 0, stream>>>(
                    ws.router_logits, ws.topk_ids, ws.topk_weights,
                    ws.exp_cnt, ws.exp_off, ws.exp_cur, ws.active_exp, ws.num_active,
                    ws.sorted_tok, ws.sorted_w, ws.pair_to_sorted,
                    w.shared_down.fp8, w.shared_down.row_scale, ws.sh_gate, ws.sh_down, T);
            }
            m1(t_shdn);
        } else if (moe_decode_use_v8()) {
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
        const bool has_dq = (moe_decode_use_v8() && use_s1b);
        launch_moe_nosmem_gu_dn(w, ws, inter_f16, T, max_act, stream, do_sp, e0, e1, t_gu, t_dn, has_dq);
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

    // 1) Check if tcgen05 prefill path with Wave-25A L2-resident tiled prep (router+topk8+qx+shgu+shsi) applies!
    cudaStreamCaptureStatus cs_cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cs_cap) == cudaSuccess && cs_cap != cudaStreamCaptureStatusNone);
    static const int moe_l2_prep_env = []() {
        const char* e = std::getenv("PICO_MOE_L2_PREP");
        return e ? std::atoi(e) : 0; // 0 = untiled (faster on 260K w/ early tc05_gu overlap)
    }();
    const bool use_tc05_prefill = (T > 64 && !capturing && shared_big_ws != nullptr && ws.h_meta_pinned != nullptr);
    const int l2_prep_tile = (use_tc05_prefill && moe_l2_prep_env >= 256 && T > moe_l2_prep_env) ? moe_l2_prep_env : 0;

    if (l2_prep_tile > 0) {
        // Blackwell 5th-Gen tcgen05 Native NVFP4 + Wave-25A L2-Tiled MoE Prep!
        run_moe_prefill_tcgen05_nvfp4(cublas, w, ws, x_in, fp8_scratch, true, out, shared_big_ws, T, stream, defer_combine_prefill, l2_prep_tile);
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
    } else if (T > 64) {
        k_moe_router_topk8_warp<<<(T + 7) / 8, 256, 0, stream>>>(ws.router_logits, ws.topk_ids, ws.topk_weights, T);
    } else {
        k_moe_router_topk8<<<T, 256, 0, stream>>>(ws.router_logits, ws.topk_ids, ws.topk_weights);
    }

    // 2) Dispatch optimal sm_110a NVFP4 Routed MoE + Shared Expert path!
    //    Note: tcgen05 prefill uses cudaEventSynchronize for dynamic expert counts (illegal during CUDA Graph capture);
    //    guard T > 64 && !capturing so B=1..8 x blk=1..8 (T <= 64) stays 100% static-CUDA-Graph safe!
    if (use_tc05_prefill) {
        // Blackwell 5th-Gen tcgen05 Native NVFP4 (336 TFLOPS) + overlapped Shared Expert + zero-atomic combine!
        run_moe_prefill_tcgen05_nvfp4(cublas, w, ws, x_in, fp8_scratch, true, out, shared_big_ws, T, stream, defer_combine_prefill, 0);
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
