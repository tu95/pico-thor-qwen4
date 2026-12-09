#include "qsa.cuh"
#include "dense.cuh"

#include <cuda.h>
#include <algorithm>
#include <cfloat>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace pico {
namespace {

// 25% partial NeoX RoPE helper (rotary_dim=64 -> pairs (d, d+32) for d=0..31, theta=1e7)
__device__ __forceinline__ void apply_rope64_pair(float& x0, float& x1, int pos, int d) {
    float freq = powf(kRopeTheta, -(float)(2 * d) / (float)kQsaRopeDim);
    float ang  = (float)pos * freq;
    float s, c;
    __sincosf(ang, &s, &c);
    float y0 = x0 * c - x1 * s;
    float y1 = x1 * c + x0 * s;
    x0 = y0;
    x1 = y1;
}

// Interleaved M-RoPE position lookup (Qwen4-VL: mrope_interleaved=true, mrope_section=[11, 11, 10])
// For rotary_dim=64, pair d in 0..31:
//   d % 3 == 0 -> T axis (11 pairs), d % 3 == 1 -> H axis (11 pairs), d % 3 == 2 -> W axis (10 pairs).
// When pos3 == nullptr (pure text or post-prefill decode/verify), falls back to kv_pos + rope_delta.
__device__ __forceinline__ int qsa_mrope_pos(const int32_t* __restrict__ pos3,
                                             int stride,
                                             int kv_pos,
                                             int rope_delta,
                                             int d) {
    if (pos3 && kv_pos < stride) {
        return __ldg(pos3 + (size_t)(d % 3) * stride + kv_pos);
    }
    return kv_pos + rope_delta;
}

// ============================================================================
// 1. Q RMSNorm (1+w) + RoPE64 (optionally fusing FP8 q_proj row_scale on Q & gate!)
// ============================================================================
__global__ void k_qsa_q_norm_rope(__nv_bfloat16* __restrict__ q_gate,
                                  const __nv_bfloat16* __restrict__ w_qnorm,
                                  const float* __restrict__ q_row_scale, // nullptr if already scaled
                                  int pos_start,
                                  const int32_t* __restrict__ d_pos_start = nullptr,
                                  const int32_t* __restrict__ d_mrope_pos3 = nullptr,
                                  int mrope_stride = 0,
                                  int rope_delta = 0,
                                  const int32_t* __restrict__ d_rope_delta = nullptr) {
    const int pos0   = d_pos_start ? *d_pos_start : pos_start;
    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    __nv_bfloat16* q = q_gate + ((size_t)t * kQsaQHeads + h) * 512;

    float v = bf16_to_f32(q[d]);
    if (q_row_scale) {
        v *= __ldg(q_row_scale + h * 512 + d);
        float gv = bf16_to_f32(q[256 + d]) * __ldg(q_row_scale + h * 512 + 256 + d);
        q[256 + d] = f32_to_bf16(gv);
    }
    __shared__ float sm_q[256];
    __shared__ float sm_red[8];
    float ss = warp_reduce_sum(v * v);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_red[0] = rsqrtf(s / 256.0f + kRmsEps);
    }
    __syncthreads();
    float normed = v * sm_red[0] * (1.0f + bf16_to_f32(__ldg(w_qnorm + d)));
    sm_q[d] = normed;
    __syncthreads();

    if (d < 32) {
        float x0 = sm_q[d];
        float x1 = sm_q[d + 32];
        apply_rope64_pair(x0, x1, qsa_mrope_pos(d_mrope_pos3, mrope_stride, pos0 + t, rdelta, d), d);
        q[d]      = f32_to_bf16(x0);
        q[d + 32] = f32_to_bf16(x1);
    } else if (d >= 64) {
        q[d] = f32_to_bf16(normed);
    }
}

// Wave-5E: 256-bit v8 Zero-SMEM Zero-Barrier Prefill Q/KV/idxQ RMSNorm+RoPE kernels!
// Replaces 90,112 scalar 16-bit CTAs with 5,120 coalesced 256-bit v8 CTAs (100% 0-ULP bit-exact!)
__global__ void k_qsa_q_norm_rope_v8(__nv_bfloat16* __restrict__ q_gate,
                                     const __nv_bfloat16* __restrict__ w_qnorm,
                                     const float* __restrict__ q_row_scale,
                                     int pos_start,
                                     const int32_t* __restrict__ d_pos_start = nullptr,
                                     const int32_t* __restrict__ d_mrope_pos3 = nullptr,
                                     int mrope_stride = 0,
                                     int rope_delta = 0,
                                     const int32_t* __restrict__ d_rope_delta = nullptr) {
    const int pos0   = d_pos_start ? *d_pos_start : pos_start;
    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;
    const int t      = blockIdx.x;
    const int h      = threadIdx.x >> 4; // 0..15 -> all 16 Q heads of token t!
    const int hl     = threadIdx.x & 15; // 0..15 -> 16 BF16 = 32B (256 dims exact!)
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    __nv_bfloat16* q = q_gate + ((size_t)t * kQsaQHeads + h) * 512;
    uint32_t qv[8], wv[8];
    ld_v8_u32(q + hl * 16, qv);
    ld_v8_u32(w_qnorm + hl * 16, wv);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(qv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv);

    float v[16];
    float ss = 0.0f;
    if (q_row_scale) {
        const float4* sp = reinterpret_cast<const float4*>(q_row_scale + h * 512) + hl * 4;
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const float4 sc = __ldg(sp + q4);
            const float2 f0 = __bfloat1622float2(qp[q4 * 2 + 0]);
            const float2 f1 = __bfloat1622float2(qp[q4 * 2 + 1]);
            v[q4 * 4 + 0] = f0.x * sc.x; v[q4 * 4 + 1] = f0.y * sc.y;
            v[q4 * 4 + 2] = f1.x * sc.z; v[q4 * 4 + 3] = f1.y * sc.w;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __bfloat1622float2(qp[j]);
            v[j * 2 + 0] = f.x; v[j * 2 + 1] = f.y;
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) ss = fmaf(v[j], v[j], ss);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(hw_mask, ss, off, 16);
    const float inv = rsqrtf(ss / 256.0f + kRmsEps);

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 w2 = __bfloat1622float2(wp[j]);
        v[j * 2 + 0] = v[j * 2 + 0] * inv * (1.0f + w2.x);
        v[j * 2 + 1] = v[j * 2 + 1] * inv * (1.0f + w2.y);
    }

    float oth[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) oth[j] = __shfl_xor_sync(hw_mask, v[j], 2, 16);
    if (hl < 4) {
        const int base_d = (hl & 1) * 16;
        const bool is_hi = (hl >= 2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int dd = base_d + j;
            float x0 = is_hi ? oth[j] : v[j];
            float x1 = is_hi ? v[j] : oth[j];
            apply_rope64_pair(x0, x1, qsa_mrope_pos(d_mrope_pos3, mrope_stride, pos0 + t, rdelta, dd), dd);
            v[j] = is_hi ? x1 : x0;
        }
    }

    uint32_t outv[8];
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(outv);
#pragma unroll
    for (int j = 0; j < 8; ++j) op[j] = __floats2bfloat162_rn(v[j * 2 + 0], v[j * 2 + 1]);
    st_v8_u32(q + hl * 16, outv);

    if (q_row_scale) {
        uint32_t gv[8];
        ld_v8_u32(q + 256 + hl * 16, gv);
        __nv_bfloat162* gp = reinterpret_cast<__nv_bfloat162*>(gv);
        const float4* sp = reinterpret_cast<const float4*>(q_row_scale + h * 512 + 256) + hl * 4;
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const float4 sc = __ldg(sp + q4);
            const float2 f0 = __bfloat1622float2(gp[q4 * 2 + 0]);
            const float2 f1 = __bfloat1622float2(gp[q4 * 2 + 1]);
            gp[q4 * 2 + 0] = __floats2bfloat162_rn(f0.x * sc.x, f0.y * sc.y);
            gp[q4 * 2 + 1] = __floats2bfloat162_rn(f1.x * sc.z, f1.y * sc.w);
        }
        st_v8_u32(q + 256 + hl * 16, gv);
    }
}

__global__ void k_qsa_kv_norm_rope_store_v8(const __nv_bfloat16* __restrict__ k_in,
                                            const __nv_bfloat16* __restrict__ v_in,
                                            const __nv_bfloat16* __restrict__ w_knorm,
                                            QsaLayerCache cache,
                                            int pos_start,
                                            int T,
                                            const int32_t* __restrict__ d_pos_start = nullptr,
                                            const int32_t* __restrict__ d_mrope_pos3 = nullptr,
                                            int mrope_stride = 0,
                                            int rope_delta = 0,
                                            const int32_t* __restrict__ d_rope_delta = nullptr) {
    const int hw  = threadIdx.x >> 4; // 0..15 -> 8 tokens x 2 KV heads
    const int hl  = threadIdx.x & 15; // 0..15 -> 16 BF16 = 32B
    const int row = (int)blockIdx.x * 16 + hw;
    const int t   = row >> 1;
    if (t >= T) return;
    const int h      = row & 1;
    const int pos0   = d_pos_start ? *d_pos_start : pos_start;
    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;
    const int pos    = pos0 + t;
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    const __nv_bfloat16* rk = k_in + (size_t)row * 256;
    const __nv_bfloat16* rv = v_in + (size_t)row * 256;
    uint32_t kv_raw[8], vv_raw[8], wv_raw[8];
    ld_v8_u32(rk + hl * 16, kv_raw);
    ld_v8_u32(rv + hl * 16, vv_raw);
    ld_v8_u32(w_knorm + hl * 16, wv_raw);
    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(kv_raw);
    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(vv_raw);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv_raw);

    float kf[16], vf[16];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 fk = __bfloat1622float2(kp[j]);
        const float2 fv = __bfloat1622float2(vp[j]);
        kf[j * 2 + 0] = fk.x; kf[j * 2 + 1] = fk.y;
        vf[j * 2 + 0] = fv.x; vf[j * 2 + 1] = fv.y;
        ss = fmaf(fk.x, fk.x, fmaf(fk.y, fk.y, ss));
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(hw_mask, ss, off, 16);
    const float inv = rsqrtf(ss / 256.0f + kRmsEps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 w2 = __bfloat1622float2(wp[j]);
        kf[j * 2 + 0] = kf[j * 2 + 0] * inv * (1.0f + w2.x);
        kf[j * 2 + 1] = kf[j * 2 + 1] * inv * (1.0f + w2.y);
    }

    float oth[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) oth[j] = __shfl_xor_sync(hw_mask, kf[j], 2, 16);
    if (hl < 4) {
        const int base_d = (hl & 1) * 16;
        const bool is_hi = (hl >= 2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int dd = base_d + j;
            float x0 = is_hi ? oth[j] : kf[j];
            float x1 = is_hi ? kf[j] : oth[j];
            apply_rope64_pair(x0, x1, qsa_mrope_pos(d_mrope_pos3, mrope_stride, pos, rdelta, dd), dd);
            kf[j] = is_hi ? x1 : x0;
        }
    }

    const size_t slot_row = (size_t)pos * kQsaKVHeads + h;
    if (cache.kv_dtype == KvDType::BF16) {
        uint32_t ko[8];
        __nv_bfloat162* kop = reinterpret_cast<__nv_bfloat162*>(ko);
#pragma unroll
        for (int j = 0; j < 8; ++j) kop[j] = __floats2bfloat162_rn(kf[j * 2 + 0], kf[j * 2 + 1]);
        st_v8_u32(cache.k_bf16 + slot_row * 256 + hl * 16, ko);
        st_v8_u32(cache.v_bf16 + slot_row * 256 + hl * 16, vv_raw);
    } else {
        float ak = 0.0f, av = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            ak = fmaxf(ak, fabsf(kf[j]));
            av = fmaxf(av, fabsf(vf[j]));
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(hw_mask, ak, off, 16));
            av = fmaxf(av, __shfl_xor_sync(hw_mask, av, off, 16));
        }
        const float sk = (ak > 1e-12f) ? (ak / 448.0f) : 1.0f;
        const float sv = (av > 1e-12f) ? (av / 448.0f) : 1.0f;
        if (hl == 0) {
            cache.k_scale[slot_row] = __float2half(sk);
            cache.v_scale[slot_row] = __float2half(sv);
        }
        uint8_t kq[16], vq[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            kq[j] = f32_to_fp8_e4m3(kf[j] / sk);
            vq[j] = f32_to_fp8_e4m3(vf[j] / sv);
        }
        reinterpret_cast<uint4*>(cache.k_fp8 + slot_row * 256)[hl] = *reinterpret_cast<const uint4*>(kq);
        reinterpret_cast<uint4*>(cache.v_fp8 + slot_row * 256)[hl] = *reinterpret_cast<const uint4*>(vq);
    }
}

__global__ void k_qsa_idx_q_norm_rope_v8(__nv_bfloat16* __restrict__ iqk,
                                         const __nv_bfloat16* __restrict__ w_qnorm,
                                         int pos_start,
                                         int T,
                                         const int32_t* __restrict__ d_pos_start = nullptr,
                                         const int32_t* __restrict__ d_mrope_pos3 = nullptr,
                                         int mrope_stride = 0,
                                         int rope_delta = 0,
                                         const int32_t* __restrict__ d_rope_delta = nullptr) {
    const int qw  = threadIdx.x >> 3; // 0..31 -> 8 tokens x 4 idx Q heads
    const int ql  = threadIdx.x & 7;  // 0..7  -> 16 BF16 = 32B (128 dims exact!)
    const int row = (int)blockIdx.x * 32 + qw;
    const int t   = row >> 2;
    if (t >= T) return;
    const int h      = row & 3;
    const int pos0   = d_pos_start ? *d_pos_start : pos_start;
    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;
    const uint32_t qw_mask = 0xFFu << (threadIdx.x & 24);

    __nv_bfloat16* q = iqk + (size_t)t * kIdxProjDim + (size_t)h * 128;
    uint32_t qv[8], wv[8];
    ld_v8_u32(q + ql * 16, qv);
    ld_v8_u32(w_qnorm + ql * 16, wv);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(qv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv);

    float v[16];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 f = __bfloat1622float2(qp[j]);
        v[j * 2 + 0] = f.x; v[j * 2 + 1] = f.y;
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) ss += __shfl_xor_sync(qw_mask, ss, off, 8);
    const float inv = rsqrtf(ss / 128.0f + kRmsEps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 w2 = __bfloat1622float2(wp[j]);
        v[j * 2 + 0] = v[j * 2 + 0] * inv * (1.0f + w2.x);
        v[j * 2 + 1] = v[j * 2 + 1] * inv * (1.0f + w2.y);
    }

    float oth[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) oth[j] = __shfl_xor_sync(qw_mask, v[j], 2, 8);
    if (ql < 4) {
        const int base_d = (ql & 1) * 16;
        const bool is_hi = (ql >= 2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int dd = base_d + j;
            float x0 = is_hi ? oth[j] : v[j];
            float x1 = is_hi ? v[j] : oth[j];
            apply_rope64_pair(x0, x1, qsa_mrope_pos(d_mrope_pos3, mrope_stride, pos0 + t, rdelta, dd), dd);
            v[j] = is_hi ? x1 : x0;
        }
    }

    uint32_t outv[8];
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(outv);
#pragma unroll
    for (int j = 0; j < 8; ++j) op[j] = __floats2bfloat162_rn(v[j * 2 + 0], v[j * 2 + 1]);
    st_v8_u32(q + ql * 16, outv);
}

// ============================================================================
// 2. K RMSNorm (1+w) + RoPE64 + Write (K, V) to FP8 or BF16 KV cache
// ============================================================================
__global__ void k_qsa_kv_norm_rope_store(const __nv_bfloat16* __restrict__ k_in,
                                         const __nv_bfloat16* __restrict__ v_in,
                                         const __nv_bfloat16* __restrict__ w_knorm,
                                         QsaLayerCache cache,
                                         int pos_start,
                                         const int32_t* __restrict__ d_pos_start = nullptr,
                                         const int32_t* __restrict__ d_mrope_pos3 = nullptr,
                                         int mrope_stride = 0,
                                         int rope_delta = 0,
                                         const int32_t* __restrict__ d_rope_delta = nullptr) {
    const int pos0   = d_pos_start ? *d_pos_start : pos_start;
    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int pos = pos0 + t;

    const __nv_bfloat16* rk = k_in + ((size_t)t * kQsaKVHeads + h) * 256;
    const __nv_bfloat16* rv = v_in + ((size_t)t * kQsaKVHeads + h) * 256;

    float kv = bf16_to_f32(rk[d]);
    float vv = bf16_to_f32(rv[d]);

    __shared__ float sm_k[256];
    __shared__ float sm_red[8];
    float ss = warp_reduce_sum(kv * kv);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_red[0] = rsqrtf(s / 256.0f + kRmsEps);
    }
    __syncthreads();
    float kn = kv * sm_red[0] * (1.0f + bf16_to_f32(__ldg(w_knorm + d)));
    sm_k[d] = kn;
    __syncthreads();

    if (d < 32) {
        float x0 = sm_k[d];
        float x1 = sm_k[d + 32];
        apply_rope64_pair(x0, x1, qsa_mrope_pos(d_mrope_pos3, mrope_stride, pos, rdelta, d), d);
        sm_k[d]      = x0;
        sm_k[d + 32] = x1;
    }
    __syncthreads();
    float k_final = sm_k[d];

    const size_t slot_off = ((size_t)pos * kQsaKVHeads + h) * 256 + d;
    if (cache.kv_dtype == KvDType::BF16) {
        cache.k_bf16[slot_off] = f32_to_bf16(k_final);
        cache.v_bf16[slot_off] = f32_to_bf16(vv);
    } else {
        float mk = warp_reduce_max(fabsf(k_final));
        float mv = warp_reduce_max(fabsf(vv));
        __shared__ float sm_mk[8], sm_mv[8];
        if (lane == 0) { sm_mk[wid] = mk; sm_mv[wid] = mv; }
        __syncthreads();
        if (wid == 0) {
            float ak = (lane < 8) ? sm_mk[lane] : 0.0f;
            float av = (lane < 8) ? sm_mv[lane] : 0.0f;
            ak = warp_reduce_max(ak);
            av = warp_reduce_max(av);
            if (lane == 0) {
                float sk = (ak > 1e-12f) ? (ak / 448.0f) : 1.0f;
                float sv = (av > 1e-12f) ? (av / 448.0f) : 1.0f;
                sm_mk[0] = sk;
                sm_mv[0] = sv;
                cache.k_scale[(size_t)pos * kQsaKVHeads + h] = __float2half(sk);
                cache.v_scale[(size_t)pos * kQsaKVHeads + h] = __float2half(sv);
            }
        }
        __syncthreads();
        cache.k_fp8[slot_off] = f32_to_fp8_e4m3(k_final / sm_mk[0]);
        cache.v_fp8[slot_off] = f32_to_fp8_e4m3(vv      / sm_mv[0]);
    }
}

// ============================================================================
// 3. Indexer Q norm(1+w) + RoPE64, AND Compressed-4 Indexer K formation
// ============================================================================
__global__ void k_qsa_idx_q_norm_rope(__nv_bfloat16* __restrict__ iqk,
                                      const __nv_bfloat16* __restrict__ w_qnorm,
                                      int pos_start,
                                      const int32_t* __restrict__ d_pos_start = nullptr,
                                      const int32_t* __restrict__ d_mrope_pos3 = nullptr,
                                      int mrope_stride = 0,
                                      int rope_delta = 0,
                                      const int32_t* __restrict__ d_rope_delta = nullptr) {
    const int pos0   = d_pos_start ? *d_pos_start : pos_start;
    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    __nv_bfloat16* q = iqk + (size_t)t * kIdxProjDim + (size_t)h * 128;

    float v = bf16_to_f32(q[d]);
    __shared__ float sm[128], sm_red[4];
    float ss = warp_reduce_sum(v * v);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
    }
    __syncthreads();
    float normed = v * sm_red[0] * (1.0f + bf16_to_f32(__ldg(w_qnorm + d)));
    sm[d] = normed;
    __syncthreads();

    if (d < 32) {
        float x0 = sm[d];
        float x1 = sm[d + 32];
        apply_rope64_pair(x0, x1, qsa_mrope_pos(d_mrope_pos3, mrope_stride, pos0 + t, rdelta, d), d);
        q[d]      = f32_to_bf16(x0);
        q[d + 32] = f32_to_bf16(x1);
    } else if (d >= 64) {
        q[d] = f32_to_bf16(normed);
    }
}

__global__ void k_qsa_idx_k_compress(const __nv_bfloat16* __restrict__ iqk,
                                     const __nv_bfloat16* __restrict__ w_knorm,
                                     QsaLayerCache cache,
                                     int pos_start,
                                     int T,
                                     bool is_verify,
                                     const int32_t* __restrict__ d_pos_start = nullptr,
                                     const int32_t* __restrict__ d_mrope_pos3 = nullptr,
                                     int mrope_stride = 0,
                                     int rope_delta = 0,
                                     const int32_t* __restrict__ d_rope_delta = nullptr) {
    const int pos0   = d_pos_start ? *d_pos_start : pos_start;
    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;
    const int d = threadIdx.x;
    __shared__ float sm_tail[4][128];
    __shared__ float sm_mean[128];
    __shared__ float sm_red[4];

    int tail_len = pos0 & 3;
    for (int i = 0; i < tail_len; ++i) {
        sm_tail[i][d] = bf16_to_f32(cache.idx_k_tail[(size_t)i * 128 + d]);
    }
    __syncthreads();

    const float wn = 1.0f + bf16_to_f32(__ldg(w_knorm + d));
    const int lane = d & 31, wid = d >> 5;

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16 raw_bf = iqk[(size_t)t * kIdxProjDim + 512 + d];
        if (is_verify) {
            cache.idx_k_verify_raw[(size_t)t * 128 + d] = raw_bf;
        }
        sm_tail[tail_len][d] = bf16_to_f32(raw_bf);
        ++tail_len;

        if (tail_len == 4) {
            const int g = (pos0 + t) >> 2;
            const int g_pos = g << 2;
            float m = 0.25f * (sm_tail[0][d] + sm_tail[1][d] + sm_tail[2][d] + sm_tail[3][d]);
            m = bf16_to_f32(f32_to_bf16(m));

            float ss = warp_reduce_sum(m * m);
            if (lane == 0) sm_red[wid] = ss;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 4) ? sm_red[lane] : 0.0f;
                s = warp_reduce_sum(s);
                if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
            }
            __syncthreads();
            sm_mean[d] = m * sm_red[0] * wn;
            __syncthreads();

            __nv_bfloat16* dst = cache.idx_k_comp + (size_t)g * 128;
            if (d < 32) {
                float x0 = sm_mean[d];
                float x1 = sm_mean[d + 32];
                apply_rope64_pair(x0, x1, qsa_mrope_pos(d_mrope_pos3, mrope_stride, g_pos, rdelta, d), d);
                dst[d]      = f32_to_bf16(x0);
                dst[d + 32] = f32_to_bf16(x1);
            } else if (d >= 64) {
                dst[d] = f32_to_bf16(sm_mean[d]);
            }
            tail_len = 0;
            __syncthreads();
        }
    }

    if (!is_verify) {
        for (int i = 0; i < tail_len; ++i) {
            cache.idx_k_tail[(size_t)i * 128 + d] = f32_to_bf16(sm_tail[i][d]);
        }
    }
}

// Parallel Prefill idx_K Compression (1 CTA per complete 4-token group -> 100% bit-exact vs serial k_qsa_idx_k_compress!)
// Grid = (n_groups), Block = 128! Eliminates serial 1-CTA bottleneck (1,024 sequential barriers @ T=4096)!
__global__ void k_qsa_idx_k_compress_prefill(const __nv_bfloat16* __restrict__ iqk,
                                             const __nv_bfloat16* __restrict__ w_knorm,
                                             QsaLayerCache cache,
                                             int pos0,
                                             int tail_len,
                                             const int32_t* __restrict__ d_mrope_pos3,
                                             int mrope_stride,
                                             int rdelta) {
    const int b = blockIdx.x;
    const int d = threadIdx.x;
    const int g = (pos0 >> 2) + b;
    const int g_pos = g << 2;
    const int lane = d & 31, wid = d >> 5;
    __shared__ float sm_mean[128];
    __shared__ float sm_red[4];

    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = b * 4 + j;
        const __nv_bfloat16 raw_bf = (idx < tail_len)
            ? cache.idx_k_tail[(size_t)idx * 128 + d]
            : __ldg(iqk + (size_t)(idx - tail_len) * kIdxProjDim + 512 + d);
        sum += bf16_to_f32(raw_bf);
    }
    float m = bf16_to_f32(f32_to_bf16(0.25f * sum));
    float ss = warp_reduce_sum(m * m);
    if (lane == 0) sm_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
    }
    __syncthreads();
    const float wn = 1.0f + bf16_to_f32(__ldg(w_knorm + d));
    sm_mean[d] = m * sm_red[0] * wn;
    __syncthreads();

    __nv_bfloat16* dst = cache.idx_k_comp + (size_t)g * 128;
    if (d < 32) {
        float x0 = sm_mean[d];
        float x1 = sm_mean[d + 32];
        apply_rope64_pair(x0, x1, qsa_mrope_pos(d_mrope_pos3, mrope_stride, g_pos, rdelta, d), d);
        dst[d]      = f32_to_bf16(x0);
        dst[d + 32] = f32_to_bf16(x1);
    } else if (d >= 64) {
        dst[d] = f32_to_bf16(sm_mean[d]);
    }
}

// Wave-5F: Quarter-warp 256-bit v8 Parallel Prefill idx_K Compression (32 groups/CTA, 0 SMEM, 0 barriers, 0 spills!)
// Grid = ((n_grp + 31) / 32), Block = 256 (32 quarter-warps x 8 lanes x 16 BF16 = 128 dims/group exact!)
__global__ void __launch_bounds__(256, 4)
k_qsa_idx_k_compress_prefill_v8(const __nv_bfloat16* __restrict__ iqk,
                                const __nv_bfloat16* __restrict__ w_knorm,
                                QsaLayerCache cache,
                                int pos0,
                                int tail_len,
                                int n_grp,
                                const int32_t* __restrict__ d_mrope_pos3,
                                int mrope_stride,
                                int rdelta) {
    const int b = blockIdx.x * 32 + (threadIdx.x >> 3);
    if (b >= n_grp) return;
    const int ql = threadIdx.x & 7; // 0..7 -> 16 BF16 = 32B
    const uint32_t qw_mask = 0xFFu << (threadIdx.x & 24);
    const int g = (pos0 >> 2) + b;
    const int g_pos = g << 2;

    float sum[16] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = b * 4 + j;
        const __nv_bfloat16* src = (idx < tail_len)
            ? (cache.idx_k_tail + (size_t)idx * 128 + ql * 16)
            : (iqk + (size_t)(idx - tail_len) * kIdxProjDim + 512 + ql * 16);
        uint32_t rv[8];
        ld_v8_u32(src, rv);
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(rv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float2 f = __bfloat1622float2(rp[k]);
            sum[k * 2 + 0] += f.x;
            sum[k * 2 + 1] += f.y;
        }
    }

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float m = bf16_to_f32(f32_to_bf16(0.25f * sum[i]));
        sum[i] = m;
        ss = fmaf(m, m, ss);
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) ss += __shfl_xor_sync(qw_mask, ss, off, 8);
    const float inv = rsqrtf(ss / 128.0f + kRmsEps);

    uint32_t wv[8];
    ld_v8_u32(w_knorm + ql * 16, wv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float2 w2 = __bfloat1622float2(wp[k]);
        sum[k * 2 + 0] = sum[k * 2 + 0] * inv * (1.0f + w2.x);
        sum[k * 2 + 1] = sum[k * 2 + 1] * inv * (1.0f + w2.y);
    }

    float oth[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) oth[i] = __shfl_xor_sync(qw_mask, sum[i], 2, 8);
    if (ql < 4) {
        const int base_d = (ql & 1) * 16;
        const bool is_hi = (ql >= 2);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int dd = base_d + i;
            float x0 = is_hi ? oth[i] : sum[i];
            float x1 = is_hi ? sum[i] : oth[i];
            apply_rope64_pair(x0, x1, qsa_mrope_pos(d_mrope_pos3, mrope_stride, g_pos, rdelta, dd), dd);
            sum[i] = is_hi ? x1 : x0;
        }
    }

    uint32_t outv[8];
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(outv);
#pragma unroll
    for (int k = 0; k < 8; ++k) op[k] = __floats2bfloat162_rn(sum[k * 2 + 0], sum[k * 2 + 1]);
    st_v8_u32(cache.idx_k_comp + (size_t)g * 128 + ql * 16, outv);
}

__global__ void k_qsa_idx_k_save_tail(const __nv_bfloat16* __restrict__ iqk,
                                      QsaLayerCache cache,
                                      int T,
                                      int new_tail) {
    const int d = threadIdx.x;
    const int start = T - new_tail;
    for (int i = 0; i < new_tail; ++i) {
        cache.idx_k_tail[(size_t)i * 128 + d] = __ldg(iqk + (size_t)(start + i) * kIdxProjDim + 512 + d);
    }
}

// Fused Small-T (T <= 8) QSA Prep: Q norm+RoPE (T*16) + KV norm+RoPE+store (T*2) + idx_Q norm+RoPE (T*4) + idx_K compress (1)
// Grid = T * 22 + 1, Block = 256! Eliminates 30 launches/step (120 launches on B=4)!
__global__ void k_qsa_prep_fused_smallt(__nv_bfloat16* q_gate,
                                        const __nv_bfloat16* k_in,
                                        const __nv_bfloat16* v_in,
                                        __nv_bfloat16* iqk,
                                        const __nv_bfloat16* __restrict__ w_qnorm,
                                        const __nv_bfloat16* __restrict__ w_knorm,
                                        const __nv_bfloat16* __restrict__ w_iqnorm,
                                        const __nv_bfloat16* __restrict__ w_iknorm,
                                        QsaLayerCache cache,
                                        int pos_start,
                                        int T,
                                        bool is_verify,
                                        const int32_t* d_pos_start,
                                        int rope_delta = 0,
                                        const int32_t* d_rope_delta = nullptr) {
    const int pos0   = d_pos_start ? *d_pos_start : pos_start;
    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;
    const int bid  = blockIdx.x;
    const int d    = threadIdx.x; // 0..255
    const int lane = d & 31, wid = d >> 5;
    pdl_wait();

    // CTA 0: idx_k_compress (serial across T <= 8 tokens, dims 0..127)
    if (bid == 0) {
        __shared__ float sm_tail[4][128];
        __shared__ float sm_mean[128];
        __shared__ float sm_red[4];
        int tail_len = pos0 & 3;
        if (d < 128) {
            for (int i = 0; i < tail_len; ++i)
                sm_tail[i][d] = bf16_to_f32(cache.idx_k_tail[(size_t)i * 128 + d]);
        }
        __syncthreads();
        const float wn = (d < 128) ? (1.0f + bf16_to_f32(__ldg(w_iknorm + d))) : 0.0f;
        for (int t = 0; t < T; ++t) {
            if (d < 128) {
                const __nv_bfloat16 raw_bf = iqk[(size_t)t * kIdxProjDim + 512 + d];
                if (is_verify) cache.idx_k_verify_raw[(size_t)t * 128 + d] = raw_bf;
                sm_tail[tail_len][d] = bf16_to_f32(raw_bf);
            }
            ++tail_len;
            if (tail_len == 4) {
                const int g = (pos0 + t) >> 2;
                const int g_pos = g << 2;
                float m = 0.0f;
                if (d < 128) {
                    m = 0.25f * (sm_tail[0][d] + sm_tail[1][d] + sm_tail[2][d] + sm_tail[3][d]);
                    m = bf16_to_f32(f32_to_bf16(m));
                    float ss = warp_reduce_sum(m * m);
                    if (lane == 0) sm_red[wid] = ss;
                }
                __syncthreads();
                if (wid == 0) {
                    float s = (lane < 4) ? sm_red[lane] : 0.0f;
                    s = warp_reduce_sum(s);
                    if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
                }
                __syncthreads();
                if (d < 128) sm_mean[d] = m * sm_red[0] * wn;
                __syncthreads();
                __nv_bfloat16* dst = cache.idx_k_comp + (size_t)g * 128;
                if (d < 32) {
                    float x0 = sm_mean[d], x1 = sm_mean[d + 32];
                    apply_rope64_pair(x0, x1, g_pos + rdelta, d);
                    dst[d]      = f32_to_bf16(x0);
                    dst[d + 32] = f32_to_bf16(x1);
                } else if (d >= 64 && d < 128) {
                    dst[d] = f32_to_bf16(sm_mean[d]);
                }
                tail_len = 0;
                __syncthreads();
            }
        }
        if (!is_verify && d < 128) {
            for (int i = 0; i < tail_len; ++i)
                cache.idx_k_tail[(size_t)i * 128 + d] = f32_to_bf16(sm_tail[i][d]);
        }
        return;
    }

    const int b1 = bid - 1;
    const int n_q = T * kQsaQHeads;
    const int n_kv = T * kQsaKVHeads;

    // CTAs 1 .. T*16: Q norm + RoPE64
    if (b1 < n_q) {
        const int t = b1 / kQsaQHeads;
        const int h = b1 % kQsaQHeads;
        __nv_bfloat16* q = q_gate + ((size_t)t * kQsaQHeads + h) * 512;
        float v = bf16_to_f32(q[d]);
        __shared__ float sm_q[256];
        __shared__ float sm_red[8];
        float ss = warp_reduce_sum(v * v);
        if (lane == 0) sm_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float s = warp_reduce_sum((lane < 8) ? sm_red[lane] : 0.0f);
            if (lane == 0) sm_red[0] = rsqrtf(s / 256.0f + kRmsEps);
        }
        __syncthreads();
        float normed = v * sm_red[0] * (1.0f + bf16_to_f32(__ldg(w_qnorm + d)));
        sm_q[d] = normed;
        __syncthreads();
        if (d < 32) {
            float x0 = sm_q[d], x1 = sm_q[d + 32];
            apply_rope64_pair(x0, x1, pos0 + t + rdelta, d);
            q[d]      = f32_to_bf16(x0);
            q[d + 32] = f32_to_bf16(x1);
        } else if (d >= 64) {
            q[d] = f32_to_bf16(normed);
        }
        return;
    }

    const int b2 = b1 - n_q;
    // CTAs T*16+1 .. T*18: KV norm + RoPE64 + store
    if (b2 < n_kv) {
        const int t = b2 / kQsaKVHeads;
        const int h = b2 % kQsaKVHeads;
        const int pos = pos0 + t;
        const __nv_bfloat16* rk = k_in + ((size_t)t * kQsaKVHeads + h) * 256;
        const __nv_bfloat16* rv = v_in + ((size_t)t * kQsaKVHeads + h) * 256;
        float kv = bf16_to_f32(rk[d]);
        float vv = bf16_to_f32(rv[d]);
        __shared__ float sm_k[256];
        __shared__ float sm_red[8];
        float ss = warp_reduce_sum(kv * kv);
        if (lane == 0) sm_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float s = warp_reduce_sum((lane < 8) ? sm_red[lane] : 0.0f);
            if (lane == 0) sm_red[0] = rsqrtf(s / 256.0f + kRmsEps);
        }
        __syncthreads();
        sm_k[d] = kv * sm_red[0] * (1.0f + bf16_to_f32(__ldg(w_knorm + d)));
        __syncthreads();
        if (d < 32) {
            float x0 = sm_k[d], x1 = sm_k[d + 32];
            apply_rope64_pair(x0, x1, pos + rdelta, d);
            sm_k[d] = x0; sm_k[d + 32] = x1;
        }
        __syncthreads();
        float k_final = sm_k[d];
        const size_t slot_off = ((size_t)pos * kQsaKVHeads + h) * 256 + d;
        if (cache.kv_dtype == KvDType::BF16) {
            cache.k_bf16[slot_off] = f32_to_bf16(k_final);
            cache.v_bf16[slot_off] = f32_to_bf16(vv);
        } else {
            float mk = warp_reduce_max(fabsf(k_final));
            float mv = warp_reduce_max(fabsf(vv));
            __shared__ float sm_mk[8], sm_mv[8];
            if (lane == 0) { sm_mk[wid] = mk; sm_mv[wid] = mv; }
            __syncthreads();
            if (wid == 0) {
                float ak = warp_reduce_max((lane < 8) ? sm_mk[lane] : 0.0f);
                float av = warp_reduce_max((lane < 8) ? sm_mv[lane] : 0.0f);
                if (lane == 0) {
                    float sk = (ak > 1e-12f) ? (ak / 448.0f) : 1.0f;
                    float sv = (av > 1e-12f) ? (av / 448.0f) : 1.0f;
                    sm_mk[0] = sk; sm_mv[0] = sv;
                    cache.k_scale[(size_t)pos * kQsaKVHeads + h] = __float2half(sk);
                    cache.v_scale[(size_t)pos * kQsaKVHeads + h] = __float2half(sv);
                }
            }
            __syncthreads();
            cache.k_fp8[slot_off] = f32_to_fp8_e4m3(k_final / sm_mk[0]);
            cache.v_fp8[slot_off] = f32_to_fp8_e4m3(vv      / sm_mv[0]);
        }
        return;
    }

    // Remaining T*4 CTAs: idx_q_norm_rope (dims 0..127)
    const int b3 = b2 - n_kv;
    const int t = b3 / kIdxQHeads;
    const int h = b3 % kIdxQHeads;
    __nv_bfloat16* q = iqk + (size_t)t * kIdxProjDim + (size_t)h * 128;
    __shared__ float sm[128], sm_red[4];
    float v = 0.0f;
    if (d < 128) {
        v = bf16_to_f32(q[d]);
        float ss = warp_reduce_sum(v * v);
        if (lane == 0) sm_red[wid] = ss;
    }
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 4) ? sm_red[lane] : 0.0f);
        if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
    }
    __syncthreads();
    float normed = (d < 128) ? (v * sm_red[0] * (1.0f + bf16_to_f32(__ldg(w_iqnorm + d)))) : 0.0f;
    if (d < 128) sm[d] = normed;
    __syncthreads();
    if (d < 32) {
        float x0 = sm[d], x1 = sm[d + 32];
        apply_rope64_pair(x0, x1, pos0 + t + rdelta, d);
        q[d]      = f32_to_bf16(x0);
        q[d + 32] = f32_to_bf16(x1);
    } else if (d >= 64 && d < 128) {
        q[d] = f32_to_bf16(normed);
    }
}

__global__ void k_qsa_commit_tail(QsaLayerCache cache, int pos_start, int n_accept) {
    const int d = threadIdx.x;
    int new_len = pos_start + n_accept;
    int new_tail = new_len & 3;
    if (new_tail == 0) return;

    int old_tail = pos_start & 3;
    int tail_start_pos = new_len - new_tail;
    __nv_bfloat16 tmp[3];
    for (int i = 0; i < new_tail; ++i) {
        int p = tail_start_pos + i;
        if (p < pos_start) {
            int old_idx = p - (pos_start - old_tail);
            tmp[i] = cache.idx_k_tail[(size_t)old_idx * 128 + d];
        } else {
            tmp[i] = cache.idx_k_verify_raw[(size_t)(p - pos_start) * 128 + d];
        }
    }
    for (int i = 0; i < new_tail; ++i) {
        cache.idx_k_tail[(size_t)i * 128 + d] = tmp[i];
    }
}

// ============================================================================
// 4. QSA Indexer Scoring (cuBLAS Tensor Core GEMM for T >= 2!) + Radix Top-512!
//    Reads idx_k_comp ONCE per sub-chunk instead of T times (60x faster at 94K!)
// ============================================================================
// Pack scratch_iqk[t0..t0+tc-1, 0..511] -> contiguous q_packed[tc * 4, 128] BF16
// Grid = (tc), Block = 64 (1 uint4 = 8 BF16/thread -> 64 * 8 = 512 elems!)
__global__ void k_qsa_pack_idx_q(const __nv_bfloat16* __restrict__ iqk,
                                 __nv_bfloat16* __restrict__ q_packed,
                                 int t0) {
    const int tl = blockIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(iqk + (size_t)(t0 + tl) * kIdxProjDim);
    uint4* dst = reinterpret_cast<uint4*>(q_packed + (size_t)tl * 512);
    dst[threadIdx.x] = __ldg(src + threadIdx.x);
}

// 256-thread parallel descending suffix scan over 256-bin histogram (ZERO serial loops!)
__device__ __forceinline__ void radix256_find_cut(const int32_t* sm_hist,
                                                  int target_k,
                                                  int32_t& sm_cut,
                                                  int32_t& sm_gt) {
    __shared__ int32_t sm_wsum[8];
    const int tx   = threadIdx.x; // 0..255
    const int wid  = tx >> 5;
    const int lane = tx & 31;
    const int bin  = 255 - tx;
    const int c    = sm_hist[bin];
    int v = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) sm_wsum[wid] = v;
    __syncthreads();
    if (wid == 0) {
        int ws = (lane < 8) ? sm_wsum[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (lane >= off) ws += n;
        }
        if (lane < 8) sm_wsum[lane] = ws;
    }
    __syncthreads();
    const int w_pref = (wid > 0) ? sm_wsum[wid - 1] : 0;
    const int incl   = w_pref + v;
    const int excl   = incl - c;
    if (tx == 0) { sm_cut = 0; sm_gt = 0; }
    __syncthreads();
    if (excl < target_k && incl >= target_k) {
        sm_cut = bin;
        sm_gt  = excl;
    }
    __syncthreads();
}

// Fast 100% SMEM Radix-256 Top-512 over BF16 S_raw[tc * 4, max_groups] (for n_groups <= 16384 -> <= 64K ctx)!
// Halves S_raw DRAM bandwidth (BF16 vs FP32), eliminates ALL global writes & ALL global passes in topk512!
// Grid = (tc), Block = 256
constexpr int kIdxSmemMaxGroups = 16384;

// Deterministic zero-atomic 256-thread emit (8 warps): writes all `g` with `take == true`
// in exact ascending `g` order into `out[sm_out ..]`, stopping once `sm_out >= kIdxTopBlocks`.
__device__ __forceinline__ void det_emit_256(int32_t* out, int32_t& sm_out,
                                             int32_t (&sm_wcnt)[8], int32_t (&sm_woff)[8],
                                             int g, bool take) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, take);
    if (lane == 0) sm_wcnt[wid] = __popc(m);
    __syncthreads();
    const int base = sm_out;
    if (wid == 0 && lane < 8) {
        int my_c = sm_wcnt[lane];
        int exc = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int c = __shfl_sync(0xFFu, my_c, w);
            if (w < lane) exc += c;
        }
        sm_woff[lane] = exc;
        if (lane == 7) sm_out = base + exc + my_c;
    }
    __syncthreads();
    if (take) {
        int slot = base + sm_woff[wid] + __popc(m & ((1u << lane) - 1u));
        if (slot < kIdxTopBlocks) out[slot] = g;
    }
    __syncthreads();
}

__global__ void k_qsa_indexer_relu_topk_bf16_smem(const __nv_bfloat16* __restrict__ s_raw, // [tc * 4, max_groups]
                                                  int32_t* __restrict__ topk_out,          // [T, 512]
                                                  int pos_start,
                                                  int t0,
                                                  int max_groups) {
    const int tl = blockIdx.x;
    const int t  = t0 + tl;
    const int pos = pos_start + t;
    const int n_groups = (pos + 1) >> 2;
    if (n_groups <= kIdxTopBlocks) return;

    __shared__ uint16_t sm_key[kIdxSmemMaxGroups]; // 32 KiB: top-16-bit IEEE float key (exact BF16 order!)
    __shared__ int32_t  sm_hist[256];              // 1 KiB
    __shared__ int32_t  sm_wcnt[8], sm_woff[8];
    __shared__ int32_t  sm_cut;
    __shared__ int32_t  sm_gt;
    __shared__ int32_t  sm_out;
    __shared__ int32_t  sm_sub_cut;

    sm_hist[threadIdx.x] = 0;
    __syncthreads();

    const __nv_bfloat16* r0 = s_raw + (size_t)(tl * 4 + 0) * max_groups;
    const __nv_bfloat16* r1 = s_raw + (size_t)(tl * 4 + 1) * max_groups;
    const __nv_bfloat16* r2 = s_raw + (size_t)(tl * 4 + 2) * max_groups;
    const __nv_bfloat16* r3 = s_raw + (size_t)(tl * 4 + 3) * max_groups;

    // Coalesced BF16 read + ReLU sum across 4 heads -> 16-bit monotonic float key in SMEM!
    // Note: inv_sqrt128 is a positive constant so it does not affect top-512 ranking!
    for (int g = threadIdx.x; g < n_groups; g += 256) {
        float sc = fmaxf(bf16_to_f32(__ldg(r0 + g)), 0.0f)
                 + fmaxf(bf16_to_f32(__ldg(r1 + g)), 0.0f)
                 + fmaxf(bf16_to_f32(__ldg(r2 + g)), 0.0f)
                 + fmaxf(bf16_to_f32(__ldg(r3 + g)), 0.0f);
        uint16_t key = (uint16_t)(__float_as_uint(sc) >> 16);
        sm_key[g] = key;
        atomicAdd(&sm_hist[key >> 8], 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int acc = 0, cut = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + sm_hist[b] >= kIdxTopBlocks) { cut = b; break; }
            acc += sm_hist[b];
        }
        sm_cut = cut;
        sm_gt  = acc;
        sm_out = 0;
    }
    __syncthreads();

    int32_t* my_topk = topk_out + (size_t)t * kIdxTopBlocks;
    const int cut_hi = sm_cut;
    const int need_eq = kIdxTopBlocks - sm_gt;

    for (int g0 = 0; g0 < n_groups; g0 += 256) {
        int g = g0 + threadIdx.x;
        bool take = (g < n_groups) && ((int)(sm_key[g] >> 8) > cut_hi);
        det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
    }

    if (need_eq > 0) {
        sm_hist[threadIdx.x] = 0;
        __syncthreads();
        for (int g = threadIdx.x; g < n_groups; g += 256) {
            uint16_t k = sm_key[g];
            if ((int)(k >> 8) == cut_hi) {
                atomicAdd(&sm_hist[k & 255], 1);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0, sc = 0;
            for (int b = 255; b >= 0; --b) {
                if (acc + sm_hist[b] >= need_eq) { sc = b; break; }
                acc += sm_hist[b];
            }
            sm_sub_cut = sc;
        }
        __syncthreads();
        const int cut_lo = sm_sub_cut;
        for (int g0 = 0; g0 < n_groups; g0 += 256) {
            int g = g0 + threadIdx.x;
            bool take = (g < n_groups) && ((int)(sm_key[g] >> 8) == cut_hi) && ((int)(sm_key[g] & 255) > cut_lo);
            det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
        }
        for (int g0 = 0; g0 < n_groups; g0 += 256) {
            if (sm_out >= kIdxTopBlocks) break;
            int g = g0 + threadIdx.x;
            bool take = (g < n_groups) && ((int)(sm_key[g] >> 8) == cut_hi) && ((int)(sm_key[g] & 255) == cut_lo);
            det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
        }
    }
}

// ReLU-sum across 4 heads + 2-level 256-bin radix top-512 on BF16 S_raw[tc * 4, max_groups] (for > 64K..262K ctx)!
// Stores 16-bit monotonic float keys in-place in head-0 slice r0 (2 bytes/group = L2-resident!) -> 2x faster than FP32!
// Grid = (tc), Block = 256
__global__ void k_qsa_indexer_relu_topk_bf16_large(__nv_bfloat16* __restrict__ s_raw, // [tc * 4, max_groups]
                                                   int32_t* __restrict__ topk_out,    // [T, 512]
                                                   int pos_start,
                                                   int t0,
                                                   int max_groups) {
    const int tl = blockIdx.x;
    const int t  = t0 + tl;
    const int pos = pos_start + t;
    const int n_groups = (pos + 1) >> 2;
    if (n_groups <= kIdxTopBlocks) return;

    __shared__ int32_t sm_hist[256];
    __shared__ int32_t sm_wcnt[8], sm_woff[8];
    __shared__ int32_t sm_cut, sm_gt, sm_out, sm_sub_cut;
    sm_hist[threadIdx.x] = 0;
    __syncthreads();

    __nv_bfloat16*       r0 = s_raw + (size_t)(tl * 4 + 0) * max_groups;
    const __nv_bfloat16* r1 = s_raw + (size_t)(tl * 4 + 1) * max_groups;
    const __nv_bfloat16* r2 = s_raw + (size_t)(tl * 4 + 2) * max_groups;
    const __nv_bfloat16* r3 = s_raw + (size_t)(tl * 4 + 3) * max_groups;
    uint16_t* keys = reinterpret_cast<uint16_t*>(r0);

    for (int g = threadIdx.x; g < n_groups; g += 256) {
        float sc = fmaxf(bf16_to_f32(__ldg(r0 + g)), 0.0f)
                 + fmaxf(bf16_to_f32(__ldg(r1 + g)), 0.0f)
                 + fmaxf(bf16_to_f32(__ldg(r2 + g)), 0.0f)
                 + fmaxf(bf16_to_f32(__ldg(r3 + g)), 0.0f);
        uint16_t key = (uint16_t)(__float_as_uint(sc) >> 16);
        keys[g] = key;
        atomicAdd(&sm_hist[key >> 8], 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int acc = 0, cut = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + sm_hist[b] >= kIdxTopBlocks) { cut = b; break; }
            acc += sm_hist[b];
        }
        sm_cut = cut;
        sm_gt  = acc;
        sm_out = 0;
    }
    __syncthreads();

    int32_t* my_topk = topk_out + (size_t)t * kIdxTopBlocks;
    const int cut_hi = sm_cut;
    const int need_eq = kIdxTopBlocks - sm_gt;

    // Combined pass: deterministically emit keys > cut_hi AND build fine histogram for keys == cut_hi!
    sm_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int g0 = 0; g0 < n_groups; g0 += 256) {
        int g = g0 + threadIdx.x;
        bool take = false;
        if (g < n_groups) {
            uint16_t k = keys[g];
            int hi = (int)(k >> 8);
            if (hi > cut_hi) take = true;
            else if (need_eq > 0 && hi == cut_hi) atomicAdd(&sm_hist[k & 255], 1);
        }
        det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
    }

    if (need_eq > 0) {
        if (threadIdx.x == 0) {
            int acc = 0, sc = 0;
            for (int b = 255; b >= 0; --b) {
                if (acc + sm_hist[b] >= need_eq) { sc = b; break; }
                acc += sm_hist[b];
            }
            sm_sub_cut = sc;
        }
        __syncthreads();
        const int cut_lo = sm_sub_cut;
        for (int g0 = 0; g0 < n_groups; g0 += 256) {
            int g = g0 + threadIdx.x;
            bool take = false;
            if (g < n_groups) {
                uint16_t k = keys[g];
                take = ((int)(k >> 8) == cut_hi) && ((int)(k & 255) > cut_lo);
            }
            det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
        }
        for (int g0 = 0; g0 < n_groups; g0 += 256) {
            if (sm_out >= kIdxTopBlocks) break;
            int g = g0 + threadIdx.x;
            bool take = false;
            if (g < n_groups) {
                uint16_t k = keys[g];
                take = ((int)(k >> 8) == cut_hi) && ((int)(k & 255) == cut_lo);
            }
            det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
        }
    }
}

// Device helper: 256-bit ld_v8_u32 + mma_bf16_m16n8k16 T=1 Indexer Scorer (hits 263.2 GB/s peak, 0 SMEM, 0 barriers!)
__device__ __forceinline__ void qsa_idx_score_t1_v8_body(const __nv_bfloat16* iqk_b,
                                                         const __nv_bfloat16* idx_k_comp,
                                                         float* scores_buf,
                                                         int max_groups) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2; // 0..7
    const int tid  = lane & 3;  // 0..3
    const int g_stride = gridDim.x * 4 * 16;
    const float inv_sqrt128 = 0.08838834764831845f;

    // Preload all 128 dims of Q head `gid` (0..3) into registers ONCE (zero SMEM, zero repeated Q loads!)
    uint32_t q0[8], q1[8];
    if (gid < 4) {
        const __nv_bfloat16* qp = iqk_b + (size_t)gid * 128;
        ld_v8_u32_coherent(qp + (size_t)(0 + tid) * 16, q0);
        ld_v8_u32_coherent(qp + (size_t)(4 + tid) * 16, q1);
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) { q0[j] = 0u; q1[j] = 0u; }
    }

    for (int g0 = (blockIdx.x * 4 + wid) * 16; g0 < max_groups; g0 += g_stride) {
        const int row0 = g0 + gid, row1 = row0 + 8;
        const __nv_bfloat16* K0 = (row0 < max_groups) ? (idx_k_comp + (size_t)row0 * 128) : nullptr;
        const __nv_bfloat16* K1 = (row1 < max_groups) ? (idx_k_comp + (size_t)row1 * 128) : nullptr;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t k0[8], k1[8];
        if (K0) ld_v8_u32_coherent(K0 + (size_t)(0 + tid) * 16, k0);
        else    { for (int j = 0; j < 8; ++j) k0[j] = 0u; }
        if (K1) ld_v8_u32_coherent(K1 + (size_t)(0 + tid) * 16, k1);
        else    { for (int j = 0; j < 8; ++j) k1[j] = 0u; }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t a[4] = {k0[p * 2], k1[p * 2], k0[p * 2 + 1], k1[p * 2 + 1]};
            mma_bf16_m16n8k16(d, a, q0[p * 2], q0[p * 2 + 1]);
        }

        if (K0) ld_v8_u32_coherent(K0 + (size_t)(4 + tid) * 16, k0);
        else    { for (int j = 0; j < 8; ++j) k0[j] = 0u; }
        if (K1) ld_v8_u32_coherent(K1 + (size_t)(4 + tid) * 16, k1);
        else    { for (int j = 0; j < 8; ++j) k1[j] = 0u; }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t a[4] = {k0[p * 2], k1[p * 2], k0[p * 2 + 1], k1[p * 2 + 1]};
            mma_bf16_m16n8k16(d, a, q1[p * 2], q1[p * 2 + 1]);
        }

        float r0 = fmaxf(d[0], 0.0f) + fmaxf(d[1], 0.0f);
        float r1 = fmaxf(d[2], 0.0f) + fmaxf(d[3], 0.0f);
        r0 += __shfl_xor_sync(0xFFFFFFFFu, r0, 1);
        r1 += __shfl_xor_sync(0xFFFFFFFFu, r1, 1);
        if (tid == 0) {
            if (row0 < max_groups) scores_buf[row0] = r0 * inv_sqrt128;
            if (row1 < max_groups) scores_buf[row1] = r1 * inv_sqrt128;
        }
    }
}

// Device helper: 100% bit-exact fast Top-512 radix selector (eliminates 2,048 barriers @ 260K -> ~35 barriers!)
__device__ __forceinline__ void qsa_idx_topk_smallt_v2_body(const uint32_t* my_bits,
                                                            int32_t* my_topk,
                                                            int n_groups) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t sm_hist[256];
    __shared__ int32_t sm_wcnt[8], sm_woff[8];
    __shared__ int32_t sm_cut, sm_gt, sm_out;

    auto hist_add_warp = [&](bool valid, int bin) {
        const uint32_t amask = __ballot_sync(0xFFFFFFFFu, valid);
        if (valid) {
            const uint32_t peers = __match_any_sync(amask, bin);
            if (lane == (__ffs(peers) - 1)) atomicAdd(&sm_hist[bin], __popc(peers));
        }
    };

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(my_bits) & 15ull) == 0ull);
    const uint4* bits_u4 = reinterpret_cast<const uint4*>(my_bits);

    auto load4 = [&](int g, uint32_t (&w)[4]) {
        if (aligned16 && g + 4 <= n_groups) {
            const uint4 v = bits_u4[g >> 2];
            w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = (g + j < n_groups) ? my_bits[g + j] : 0u;
        }
    };

    // Pass 1: Level-1 histogram (bits >> 23 & 255) — ALL 256 threads execute every iter (0 warp divergence!)
    sm_hist[tid] = 0;
    if (tid == 0) sm_out = 0;
    __syncthreads();
    for (int g0 = 0; g0 < n_groups; g0 += 1024) {
        const int g = g0 + tid * 4;
        uint32_t w[4];
        load4(g, w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            hist_add_warp(g + j < n_groups, (int)((w[j] >> 23) & 255u));
        }
    }
    __syncthreads();
    radix256_find_cut(sm_hist, kIdxTopBlocks, sm_cut, sm_gt);
    const int cut1  = sm_cut;
    const int need1 = kIdxTopBlocks - sm_gt;

    int cut2 = 255, need2 = 0, cut3 = 255;
    if (need1 > 0) {
        // Pass 2: Level-2 histogram (bits >> 15 & 255) for b1 == cut1 (0 emit barriers!)
        sm_hist[tid] = 0;
        __syncthreads();
        for (int g0 = 0; g0 < n_groups; g0 += 1024) {
            const int g = g0 + tid * 4;
            uint32_t w[4];
            load4(g, w);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool hit = (g + j < n_groups) && ((int)((w[j] >> 23) & 255u) == cut1);
                hist_add_warp(hit, (int)((w[j] >> 15) & 255u));
            }
        }
        __syncthreads();
        radix256_find_cut(sm_hist, need1, sm_cut, sm_gt);
        cut2  = sm_cut;
        need2 = need1 - sm_gt;

        if (need2 > 0) {
            // Pass 3: Level-3 histogram (bits >> 7 & 255) for b1 == cut1 && b2 == cut2 (0 emit barriers!)
            sm_hist[tid] = 0;
            __syncthreads();
            const uint32_t p12 = ((uint32_t)cut1 << 8) | (uint32_t)cut2;
            for (int g0 = 0; g0 < n_groups; g0 += 1024) {
                const int g = g0 + tid * 4;
                uint32_t w[4];
                load4(g, w);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool hit = (g + j < n_groups) && (((w[j] >> 15) & 0xFFFFu) == p12);
                    hist_add_warp(hit, (int)((w[j] >> 7) & 255u));
                }
            }
            __syncthreads();
            radix256_find_cut(sm_hist, need2, sm_cut, sm_gt);
            cut3 = sm_cut;
        }
    }

    const uint32_t cut24 = (need1 == 0)
        ? (((uint32_t)cut1 << 16) | 0xFFFFu)
        : ((need2 == 0)
            ? (((uint32_t)cut1 << 16) | ((uint32_t)cut2 << 8) | 0xFFu)
            : (((uint32_t)cut1 << 16) | ((uint32_t)cut2 << 8) | (uint32_t)cut3));

    // Pass 4: 8-elem/thread emit (2048 elems/step -> 32 steps @ 260K vs 1024 steps!) with empty-step skip!
    auto emit_x8 = [&](bool match_eq) {
        for (int g0 = 0; g0 < n_groups; g0 += 2048) {
            if (match_eq && sm_out >= kIdxTopBlocks) break;
            const int gb = g0 + tid * 8;
            uint32_t tmask = 0u;
            if (aligned16 && gb + 8 <= n_groups) {
                const uint4 v0 = bits_u4[gb >> 2];
                const uint4 v1 = bits_u4[(gb >> 2) + 1];
                const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t b24 = (ws[j] >> 7) & 0xFFFFFFu;
                    if (match_eq ? (b24 == cut24) : (b24 > cut24)) tmask |= (1u << j);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (gb + j < n_groups) {
                        const uint32_t b24 = (my_bits[gb + j] >> 7) & 0xFFFFFFu;
                        if (match_eq ? (b24 == cut24) : (b24 > cut24)) tmask |= (1u << j);
                    }
                }
            }
            const int my_cnt = __popc(tmask);
            if (!__syncthreads_or(my_cnt > 0)) continue;
            int w_inc = my_cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
                if (lane >= off) w_inc += up;
            }
            if (lane == 31) sm_wcnt[wid] = w_inc;
            __syncthreads();
            if (wid == 0 && lane < 8) {
                int my_c = sm_wcnt[lane];
                int exc = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    int c = __shfl_sync(0xFFu, my_c, w);
                    if (w < lane) exc += c;
                }
                sm_woff[lane] = sm_out + exc;
                if (lane == 7) sm_out += exc + my_c;
            }
            __syncthreads();
            if (tmask != 0u) {
                int slot = sm_woff[wid] + (w_inc - my_cnt);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (tmask & (1u << j)) {
                        if (slot < kIdxTopBlocks) my_topk[slot] = gb + j;
                        ++slot;
                    }
                }
            }
            __syncthreads();
        }
    };

    emit_x8(false);
    if (sm_out < kIdxTopBlocks) emit_x8(true);
}

__global__ void k_qsa_idx_score_t1_v8(const __nv_bfloat16* iqk,
                                      const __nv_bfloat16* idx_k_comp,
                                      float* scores_buf,
                                      int pos_start,
                                      const int32_t* d_pos_start) {
    const int pos0 = d_pos_start ? *d_pos_start : pos_start;
    const int max_groups = (pos0 + 1) >> 2;
    pdl_wait();
    if (max_groups <= kIdxTopBlocks) return;
    qsa_idx_score_t1_v8_body(iqk, idx_k_comp, scores_buf, max_groups);
}

__global__ void k_qsa_idx_topk_smallt_v2(const float* scores_buf,
                                         int32_t* topk_out,
                                         int pos_start,
                                         int T,
                                         const int32_t* d_pos_start) {
    const int pos0 = d_pos_start ? *d_pos_start : pos_start;
    const int t = blockIdx.x;
    const int max_groups = (pos0 + T) >> 2;
    const int n_groups = (pos0 + t + 1) >> 2;
    pdl_wait();
    if (n_groups <= kIdxTopBlocks) return;
    const uint32_t* my_bits = reinterpret_cast<const uint32_t*>(scores_buf + (size_t)t * max_groups);
    int32_t* my_topk = topk_out + (size_t)t * kIdxTopBlocks;
    qsa_idx_topk_smallt_v2_body(my_bits, my_topk, n_groups);
}

// Split-G Direct T == 1 Indexer Kernel (128-bit uint4 half-warp: 16 lanes/group, 2 groups/warp!)
// 100% static CUDA Graph compatible, exact FP32 scoring, 2x higher throughput at 24K..262K ctx!
__global__ void k_qsa_idx_score_t1(const __nv_bfloat16* __restrict__ iqk,
                                   const __nv_bfloat16* __restrict__ idx_k_comp,
                                   float* __restrict__ scores_buf,
                                   int pos_start,
                                   const int32_t* __restrict__ d_pos_start) {
    const int pos0 = d_pos_start ? *d_pos_start : pos_start;
    const int max_groups = (pos0 + 1) >> 2;
    if (max_groups <= kIdxTopBlocks) return;

    __shared__ float sm_q[4][128];
    for (int idx = threadIdx.x; idx < 512; idx += 128) {
        sm_q[idx >> 7][idx & 127] = bf16_to_f32(__ldg(iqk + idx));
    }
    __syncthreads();

    const float inv_sqrt128 = 0.08838834764831845f;
    const int hg_id  = (blockIdx.x * 8) + (threadIdx.x >> 4); // 8 half-warps per 128-thread CTA
    const int hl     = threadIdx.x & 15;                      // 0..15 -> 8 BF16/lane = 128 dims!
    const int stride = gridDim.x * 8;
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    for (int g = hg_id; g < max_groups; g += stride) {
        const uint4 kv = __ldg(reinterpret_cast<const uint4*>(idx_k_comp + (size_t)g * 128) + hl);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const float2 kf0 = __bfloat1622float2(kp[0]);
        const float2 kf1 = __bfloat1622float2(kp[1]);
        const float2 kf2 = __bfloat1622float2(kp[2]);
        const float2 kf3 = __bfloat1622float2(kp[3]);
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 q0 = *reinterpret_cast<const float4*>(&sm_q[h][hl * 8 + 0]);
            const float4 q1 = *reinterpret_cast<const float4*>(&sm_q[h][hl * 8 + 4]);
            float dot = fmaf(q0.x, kf0.x, fmaf(q0.y, kf0.y, fmaf(q0.z, kf1.x, fmaf(q0.w, kf1.y,
                        fmaf(q1.x, kf2.x, fmaf(q1.y, kf2.y, fmaf(q1.z, kf3.x, q1.w * kf3.y)))))));
#pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                dot += __shfl_xor_sync(hw_mask, dot, off, 16);
            if (dot > 0.0f) total += dot;
        }
        if (hl == 0) {
            scores_buf[g] = total * inv_sqrt128;
        }
    }
}

// Tensor Core mma_bf16_m16n8k16 Small-T (2 <= T <= 8) Indexer Scoring (100% static CUDA Graph safe!)
// Each mma_bf16 tile computes 16 groups x (2 tokens * 4 heads) = 8 cols -> ONLY 1 XOR-1 shuffle (vs 160)!
// Zero SMEM, zero __syncthreads(), pure DRAM-bound at 250+ GB/s even at 96K/256K context!
__global__ void k_qsa_idx_score_smallt_mma(const __nv_bfloat16* __restrict__ iqk,
                                           const __nv_bfloat16* __restrict__ idx_k_comp,
                                           float* __restrict__ scores_buf,
                                           int pos_start,
                                           int T,
                                           const int32_t* __restrict__ d_pos_start) {
    const int pos0 = d_pos_start ? *d_pos_start : pos_start;
    const int max_groups = (pos0 + T) >> 2;
    if (max_groups <= kIdxTopBlocks) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2; // 0..7
    const int tid  = lane & 3;  // 0..3
    const int g_stride = gridDim.x * 4 * 16;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const float inv_sqrt128 = 0.08838834764831845f;

    // Precompute the 4 Q pointers for each lane's (tok, head) column (mt = 0..3 -> 2 tokens/mt)
    const uint4* Qp[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int tok = mt * 2 + (gid >> 2);
        const int hd  = gid & 3;
        Qp[mt] = (tok < T) ? reinterpret_cast<const uint4*>(iqk + (size_t)tok * kIdxProjDim + (size_t)hd * 128) : nullptr;
    }

    for (int g0 = (blockIdx.x * 4 + wid) * 16; g0 < max_groups; g0 += g_stride) {
        const int row0 = g0 + gid;
        const int row1 = row0 + 8;
        const uint4* K0 = (row0 < max_groups) ? reinterpret_cast<const uint4*>(idx_k_comp + (size_t)row0 * 128) : nullptr;
        const uint4* K1 = (row1 < max_groups) ? reinterpret_cast<const uint4*>(idx_k_comp + (size_t)row1 * 128) : nullptr;

        float d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
        for (int ku = 0; ku < 16; ku += 4) {
            const uint4 k0 = K0 ? __ldg(K0 + ku + tid) : z4;
            const uint4 k1 = K1 ? __ldg(K1 + ku + tid) : z4;
            uint32_t a0[4] = {k0.x, k1.x, k0.y, k1.y};
            uint32_t a1[4] = {k0.z, k1.z, k0.w, k1.w};
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 2 < T) {
                    const uint4 qv = Qp[mt] ? __ldg(Qp[mt] + ku + tid) : z4;
                    mma_bf16_m16n8k16(d[mt], a0, qv.x, qv.y);
                    mma_bf16_m16n8k16(d[mt], a1, qv.z, qv.w);
                }
            }
        }

#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt * 2 < T) {
                float r0 = fmaxf(d[mt][0], 0.0f) + fmaxf(d[mt][1], 0.0f);
                float r1 = fmaxf(d[mt][2], 0.0f) + fmaxf(d[mt][3], 0.0f);
                r0 += __shfl_xor_sync(0xFFFFFFFFu, r0, 1);
                r1 += __shfl_xor_sync(0xFFFFFFFFu, r1, 1);
                if ((tid & 1) == 0) {
                    const int tok = mt * 2 + (tid >> 1);
                    if (tok < T) {
                        if (row0 < max_groups) scores_buf[(size_t)tok * max_groups + row0] = r0 * inv_sqrt128;
                        if (row1 < max_groups) scores_buf[(size_t)tok * max_groups + row1] = r1 * inv_sqrt128;
                    }
                }
            }
        }
    }
}

__global__ void k_qsa_idx_topk_smallt(const float* __restrict__ scores_buf,
                                      int32_t* __restrict__ topk_out,
                                      int pos_start,
                                      int T,
                                      const int32_t* __restrict__ d_pos_start) {
    const int pos0 = d_pos_start ? *d_pos_start : pos_start;
    const int t = blockIdx.x;
    const int max_groups = (pos0 + T) >> 2;
    const int n_groups = (pos0 + t + 1) >> 2;
    if (n_groups <= kIdxTopBlocks) return;

    __shared__ int32_t sm_hist[256];
    __shared__ int32_t sm_wcnt[8], sm_woff[8];
    __shared__ int32_t sm_cut, sm_gt, sm_out;

    sm_hist[threadIdx.x] = 0;
    if (threadIdx.x == 0) sm_out = 0;
    __syncthreads();

    const uint32_t* my_bits = reinterpret_cast<const uint32_t*>(scores_buf + (size_t)t * max_groups);
    int32_t* my_topk = topk_out + (size_t)t * kIdxTopBlocks;

    // Level 1: top 8 non-negative IEEE exponent bits (bits >> 23 -> 0..255)
    for (int g = threadIdx.x; g < n_groups; g += 256) {
        uint32_t bits = __ldg(my_bits + g);
        atomicAdd(&sm_hist[(bits >> 23) & 255u], 1);
    }
    __syncthreads();
    radix256_find_cut(sm_hist, kIdxTopBlocks, sm_cut, sm_gt);
    const int cut1  = sm_cut;
    const int need1 = kIdxTopBlocks - sm_gt;

    // Combined pass: deterministically emit b1 > cut1 AND build Level-2 histogram (bits >> 15 & 255)
    sm_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int g0 = 0; g0 < n_groups; g0 += 256) {
        int g = g0 + threadIdx.x;
        bool take = false;
        if (g < n_groups) {
            uint32_t bits = __ldg(my_bits + g);
            int b1 = (int)((bits >> 23) & 255u);
            if (b1 > cut1) take = true;
            else if (need1 > 0 && b1 == cut1) atomicAdd(&sm_hist[(bits >> 15) & 255u], 1);
        }
        det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
    }

    if (need1 > 0) {
        radix256_find_cut(sm_hist, need1, sm_cut, sm_gt);
        const int cut2  = sm_cut;
        const int need2 = need1 - sm_gt;

        sm_hist[threadIdx.x] = 0;
        __syncthreads();
        for (int g0 = 0; g0 < n_groups; g0 += 256) {
            int g = g0 + threadIdx.x;
            bool take = false;
            if (g < n_groups) {
                uint32_t bits = __ldg(my_bits + g);
                if ((int)((bits >> 23) & 255u) == cut1) {
                    int b2 = (int)((bits >> 15) & 255u);
                    if (b2 > cut2) take = true;
                    else if (need2 > 0 && b2 == cut2) atomicAdd(&sm_hist[(bits >> 7) & 255u], 1);
                }
            }
            det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
        }

        if (need2 > 0) {
            radix256_find_cut(sm_hist, need2, sm_cut, sm_gt);
            const int cut3 = sm_cut;
            for (int g0 = 0; g0 < n_groups; g0 += 256) {
                int g = g0 + threadIdx.x;
                bool take = false;
                if (g < n_groups) {
                    uint32_t bits = __ldg(my_bits + g);
                    if ((int)((bits >> 23) & 255u) == cut1 && (int)((bits >> 15) & 255u) == cut2) {
                        take = ((int)((bits >> 7) & 255u) > cut3);
                    }
                }
                det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
            }
            for (int g0 = 0; g0 < n_groups; g0 += 256) {
                if (sm_out >= kIdxTopBlocks) break;
                int g = g0 + threadIdx.x;
                bool take = false;
                if (g < n_groups) {
                    uint32_t bits = __ldg(my_bits + g);
                    if ((int)((bits >> 23) & 255u) == cut1 && (int)((bits >> 15) & 255u) == cut2 &&
                        (int)((bits >> 7) & 255u) == cut3) {
                        take = true;
                    }
                }
                det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
            }
        }
    }
}

// L2-Resident Streaming Tiled Top-512 over BF16 S_tile[tc * 4, ldc] (fits inside 24 MiB L2!).
// Eliminates 10.7 GB DRAM traffic at 128K context while staying 100% BIT-EXACT vs global full-range top-512!
constexpr int kIdxTileG       = 4096;
constexpr int kIdxTileT       = 256;
constexpr int kIdxTileMaxCand = kIdxTopBlocks + kIdxTileG; // 4608

__device__ __forceinline__ void det_emit_kv_256(int32_t* out_idx, uint16_t* out_key, int32_t& sm_out,
                                                int32_t (&sm_wcnt)[8], int32_t (&sm_woff)[8],
                                                int32_t g_val, uint16_t k_val, bool take) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, take);
    if (lane == 0) sm_wcnt[wid] = __popc(m);
    __syncthreads();
    const int base = sm_out;
    if (wid == 0 && lane < 8) {
        int my_c = sm_wcnt[lane];
        int exc = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int c = __shfl_sync(0xFFu, my_c, w);
            if (w < lane) exc += c;
        }
        sm_woff[lane] = exc;
        if (lane == 7) sm_out = base + exc + my_c;
    }
    __syncthreads();
    if (take) {
        int slot = base + sm_woff[wid] + __popc(m & ((1u << lane) - 1u));
        if (slot < kIdxTopBlocks) {
            out_idx[slot] = g_val;
            if (out_key) out_key[slot] = k_val;
        }
    }
    __syncthreads();
}

// Fast 2-barrier deterministic emit with 1-cycle __syncthreads_or skip on empty 256-chunks!
__device__ __forceinline__ void det_emit_kv_256_fast(int32_t* out_idx, uint16_t* out_key, int32_t& sm_out,
                                                     int32_t (&sm_wcnt)[8], int32_t (&sm_woff)[8],
                                                     int32_t g_val, uint16_t k_val, bool take) {
    if (!__syncthreads_or(take)) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, take);
    if (lane == 0) sm_wcnt[wid] = __popc(m);
    __syncthreads();
    if (wid == 0 && lane < 8) {
        int my_c = sm_wcnt[lane];
        int exc = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int c = __shfl_sync(0xFFu, my_c, w);
            if (w < lane) exc += c;
        }
        sm_woff[lane] = sm_out + exc;
        if (lane == 7) sm_out += exc + my_c;
    }
    __syncthreads();
    if (take) {
        int slot = sm_woff[wid] + __popc(m & ((1u << lane) - 1u));
        if (slot < kIdxTopBlocks) {
            out_idx[slot] = g_val;
            if (out_key) out_key[slot] = k_val;
        }
    }
}

__global__ void k_qsa_idx_tile_merge_topk(const __nv_bfloat16* __restrict__ s_tile, // [tc * 4, gc]
                                          int32_t* __restrict__ run_idx,            // [tc, 512]
                                          uint16_t* __restrict__ run_key,           // [tc, 512]
                                          int32_t* __restrict__ topk_out,           // [T, 512]
                                          int pos_start,
                                          int t0,
                                          int g0,
                                          int gc) {
    const int tl       = blockIdx.x;
    const int t        = t0 + tl;
    const int pos      = pos_start + t;
    const int n_groups = (pos + 1) >> 2;
    if (n_groups <= kIdxTopBlocks || n_groups <= g0) return;

    const int gc_tok    = min(gc, n_groups - g0);
    const bool is_first = (g0 == 0);
    const bool is_final = (g0 + gc >= n_groups);
    const int prev_cnt  = is_first ? 0 : kIdxTopBlocks;
    const int n_cand    = prev_cnt + gc_tok;

    __shared__ uint16_t sm_key[kIdxTileMaxCand];
    __shared__ int32_t  sm_idx[kIdxTileMaxCand];
    __shared__ int32_t  sm_hist[256];
    __shared__ int32_t  sm_wcnt[8], sm_woff[8];
    __shared__ int32_t  sm_cut, sm_gt, sm_out, sm_sub_cut;

    sm_hist[threadIdx.x] = 0;
    if (threadIdx.x == 0) sm_out = 0;
    __syncthreads();

    int32_t*  my_run_idx = run_idx + (size_t)tl * kIdxTopBlocks;
    uint16_t* my_run_key = run_key + (size_t)tl * kIdxTopBlocks;

    if (!is_first) {
        for (int i = threadIdx.x; i < kIdxTopBlocks; i += 256) {
            const uint16_t k = __ldg(my_run_key + i);
            sm_key[i] = k;
            sm_idx[i] = __ldg(my_run_idx + i);
            atomicAdd(&sm_hist[k >> 8], 1);
        }
    }

    const __nv_bfloat16* r0 = s_tile + (size_t)(tl * 4 + 0) * gc;
    const __nv_bfloat16* r1 = s_tile + (size_t)(tl * 4 + 1) * gc;
    const __nv_bfloat16* r2 = s_tile + (size_t)(tl * 4 + 2) * gc;
    const __nv_bfloat16* r3 = s_tile + (size_t)(tl * 4 + 3) * gc;
    for (int i = threadIdx.x; i < gc_tok; i += 256) {
        float sc = fmaxf(bf16_to_f32(__ldg(r0 + i)), 0.0f)
                 + fmaxf(bf16_to_f32(__ldg(r1 + i)), 0.0f)
                 + fmaxf(bf16_to_f32(__ldg(r2 + i)), 0.0f)
                 + fmaxf(bf16_to_f32(__ldg(r3 + i)), 0.0f);
        uint16_t k = (uint16_t)(__float_as_uint(sc) >> 16);
        sm_key[prev_cnt + i] = k;
        sm_idx[prev_cnt + i] = g0 + i;
        atomicAdd(&sm_hist[k >> 8], 1);
    }
    __syncthreads();

    radix256_find_cut(sm_hist, kIdxTopBlocks, sm_cut, sm_gt);
    const int cut_hi  = sm_cut;
    const int need_eq = kIdxTopBlocks - sm_gt;

    int32_t*  dst_idx = is_final ? (topk_out + (size_t)t * kIdxTopBlocks) : my_run_idx;
    uint16_t* dst_key = is_final ? nullptr : my_run_key;

    sm_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int i0 = 0; i0 < n_cand; i0 += 256) {
        const int i = i0 + threadIdx.x;
        bool take = false;
        uint16_t k = 0;
        int32_t  g = 0;
        if (i < n_cand) {
            k = sm_key[i];
            g = sm_idx[i];
            const int hi = (int)(k >> 8);
            if (hi > cut_hi) take = true;
            else if (need_eq > 0 && hi == cut_hi) atomicAdd(&sm_hist[k & 255], 1);
        }
        det_emit_kv_256(dst_idx, dst_key, sm_out, sm_wcnt, sm_woff, g, k, take);
    }

    if (need_eq > 0) {
        radix256_find_cut(sm_hist, need_eq, sm_sub_cut, sm_gt);
        const int cut_lo = sm_sub_cut;
        for (int i0 = 0; i0 < n_cand; i0 += 256) {
            const int i = i0 + threadIdx.x;
            bool take = false;
            uint16_t k = 0;
            int32_t  g = 0;
            if (i < n_cand) {
                k = sm_key[i];
                g = sm_idx[i];
                take = ((int)(k >> 8) == cut_hi) && ((int)(k & 255) > cut_lo);
            }
            det_emit_kv_256(dst_idx, dst_key, sm_out, sm_wcnt, sm_woff, g, k, take);
        }
        for (int i0 = 0; i0 < n_cand; i0 += 256) {
            if (sm_out >= kIdxTopBlocks) break;
            const int i = i0 + threadIdx.x;
            bool take = false;
            uint16_t k = 0;
            int32_t  g = 0;
            if (i < n_cand) {
                k = sm_key[i];
                g = sm_idx[i];
                take = ((int)(k >> 8) == cut_hi) && ((int)(k & 255) == cut_lo);
            }
            det_emit_kv_256(dst_idx, dst_key, sm_out, sm_wcnt, sm_woff, g, k, take);
        }
    }
}

// Blackwell sm_110a 100% BIT-EXACT Fast Streaming Tiled Top-512 Merge:
// 1. 128-bit uint4 vectorized BF16 loads (8 groups/thread/iter -> 8x fewer load instructions!)
// 2. Running 512th-key threshold pruning on g0 > 0 (k <= min_key cannot enter top-512 when ties favor smaller g!)
//    -> skips entire radix merge when 0 survivors, and compacts only ~50..300 survivors in ascending g order!
// 3. __match_any_sync warp-aggregated SMEM histogram -> eliminates 256-way bank/atomic contention on exponent bins!
// 4. Single-pass (k > cut_key) + early-exit (k == cut_key) emit with __syncthreads_or chunk skipping!
__global__ void k_qsa_idx_tile_merge_topk_fast(const __nv_bfloat16* __restrict__ s_tile, // [tc * 4, ldc] (ldc % 8 == 0)
                                               int32_t* __restrict__ run_idx,            // [tc, 512]
                                               uint16_t* __restrict__ run_key,           // [tc, 512]
                                               uint16_t* __restrict__ run_min_key,       // [tc]
                                               int32_t* __restrict__ topk_out,           // [T, 512]
                                               int pos_start,
                                               int t0,
                                               int g0,
                                               int gc,
                                               int ldc,
                                               int max_cand_cap) {
    const int tl       = blockIdx.x;
    const int t        = t0 + tl;
    const int pos      = pos_start + t;
    const int n_groups = (pos + 1) >> 2;
    if (n_groups <= kIdxTopBlocks || n_groups <= g0) return;

    const int gc_tok    = min(gc, n_groups - g0);
    const bool is_first = (g0 == 0);
    const bool is_final = (g0 + gc >= n_groups);
    const int wid       = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;

    // Dynamic SMEM layout: int32_t sm_idx[max_cand_cap] + uint16_t sm_key[max_cand_cap]
    extern __shared__ int32_t sm_idx_dyn[];
    int32_t*  sm_idx = sm_idx_dyn;
    uint16_t* sm_key = reinterpret_cast<uint16_t*>(sm_idx_dyn + max_cand_cap);
    __shared__ int32_t sm_hist[256];
    __shared__ int32_t sm_wcnt[8], sm_woff[8];
    __shared__ int32_t sm_cut, sm_gt, sm_out, sm_sub_cut, sm_surv;

    int32_t*  my_run_idx = run_idx + (size_t)tl * kIdxTopBlocks;
    uint16_t* my_run_key = run_key + (size_t)tl * kIdxTopBlocks;
    int32_t*  dst_idx    = is_final ? (topk_out + (size_t)t * kIdxTopBlocks) : my_run_idx;
    uint16_t* dst_key    = is_final ? nullptr : my_run_key;

    const uint4* r0_u4 = reinterpret_cast<const uint4*>(s_tile + (size_t)(tl * 4 + 0) * ldc);
    const uint4* r1_u4 = reinterpret_cast<const uint4*>(s_tile + (size_t)(tl * 4 + 1) * ldc);
    const uint4* r2_u4 = reinterpret_cast<const uint4*>(s_tile + (size_t)(tl * 4 + 2) * ldc);
    const uint4* r3_u4 = reinterpret_cast<const uint4*>(s_tile + (size_t)(tl * 4 + 3) * ldc);

    auto load_8keys = [&](int u4_idx, uint16_t (&kv)[8]) {
        const uint4 v0 = __ldg(r0_u4 + u4_idx);
        const uint4 v1 = __ldg(r1_u4 + u4_idx);
        const uint4 v2 = __ldg(r2_u4 + u4_idx);
        const uint4 v3 = __ldg(r3_u4 + u4_idx);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 a0 = __bfloat1622float2(p0[j]);
            const float2 a1 = __bfloat1622float2(p1[j]);
            const float2 a2 = __bfloat1622float2(p2[j]);
            const float2 a3 = __bfloat1622float2(p3[j]);
            const float s0 = fmaxf(a0.x, 0.0f) + fmaxf(a1.x, 0.0f) + fmaxf(a2.x, 0.0f) + fmaxf(a3.x, 0.0f);
            const float s1 = fmaxf(a0.y, 0.0f) + fmaxf(a1.y, 0.0f) + fmaxf(a2.y, 0.0f) + fmaxf(a3.y, 0.0f);
            kv[j * 2 + 0] = (uint16_t)(__float_as_uint(s0) >> 16);
            kv[j * 2 + 1] = (uint16_t)(__float_as_uint(s1) >> 16);
        }
    };

    int n_cand = 0;
    if (is_first) {
        sm_hist[threadIdx.x] = 0;
        __syncthreads();
        n_cand = gc_tok;
        for (int base = 0; base < gc_tok; base += 2048) {
            const int i0 = base + threadIdx.x * 8;
            uint16_t kv[8];
            if (i0 < gc_tok) {
                load_8keys(i0 >> 3, kv);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int idx = i0 + j;
                const bool valid = (idx < gc_tok);
                if (valid) {
                    sm_key[idx] = kv[j];
                    sm_idx[idx] = idx;
                }
                const uint32_t amask = __ballot_sync(0xFFFFFFFFu, valid);
                if (valid) {
                    const int bin = (int)(kv[j] >> 8);
                    const uint32_t peers = __match_any_sync(amask, bin);
                    if (lane == (__ffs(peers) - 1)) atomicAdd(&sm_hist[bin], __popc(peers));
                }
            }
        }
        __syncthreads();
    } else {
        const uint16_t min_key = __ldg(run_min_key + tl);
        if (threadIdx.x == 0) sm_surv = 0;
        __syncthreads();

        for (int base = 0; base < gc_tok; base += 2048) {
            const int i0 = base + threadIdx.x * 8;
            uint16_t kv[8];
            uint32_t smask = 0u;
            if (i0 < gc_tok) {
                load_8keys(i0 >> 3, kv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((i0 + j < gc_tok) && (kv[j] > min_key)) smask |= (1u << j);
                }
            }
            const int my_cnt = __popc(smask);
            if (!__syncthreads_or(my_cnt > 0)) continue;

            // Warp-inclusive prefix sum of my_cnt (preserves exact ascending g order!)
            int w_inc = my_cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
                if (lane >= off) w_inc += up;
            }
            if (lane == 31) sm_wcnt[wid] = w_inc;
            __syncthreads();
            if (wid == 0 && lane < 8) {
                int my_c = sm_wcnt[lane];
                int exc = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    int c = __shfl_sync(0xFFu, my_c, w);
                    if (w < lane) exc += c;
                }
                sm_woff[lane] = sm_surv + exc;
                if (lane == 7) sm_surv += exc + my_c;
            }
            __syncthreads();
            if (my_cnt > 0) {
                int dst = kIdxTopBlocks + sm_woff[wid] + (w_inc - my_cnt);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (smask & (1u << j)) {
                        sm_key[dst] = kv[j];
                        sm_idx[dst] = g0 + i0 + j;
                        ++dst;
                    }
                }
            }
        }
        __syncthreads();

        const int n_surv = sm_surv;
        if (n_surv == 0) {
            if (is_final) {
                // Fast coalesced copy of running top-512 -> topk_out (2 int32/thread = 1 uint2!)
                reinterpret_cast<uint2*>(dst_idx)[threadIdx.x] =
                    __ldg(reinterpret_cast<const uint2*>(my_run_idx) + threadIdx.x);
            }
            return;
        }

        // Load running top-512 into sm[0..511] and build warp-aggregated coarse histogram over [0..512+n_surv)
        sm_hist[threadIdx.x] = 0;
        __syncthreads();
        n_cand = kIdxTopBlocks + n_surv;
        for (int i = threadIdx.x; i < kIdxTopBlocks; i += 256) {
            sm_key[i] = __ldg(my_run_key + i);
            sm_idx[i] = __ldg(my_run_idx + i);
        }
        __syncthreads();

        for (int i0 = 0; i0 < n_cand; i0 += 256) {
            const int i = i0 + threadIdx.x;
            const bool valid = (i < n_cand);
            const uint32_t amask = __ballot_sync(0xFFFFFFFFu, valid);
            if (valid) {
                const int bin = (int)(sm_key[i] >> 8);
                const uint32_t peers = __match_any_sync(amask, bin);
                if (lane == (__ffs(peers) - 1)) atomicAdd(&sm_hist[bin], __popc(peers));
            }
        }
        __syncthreads();
    }

    radix256_find_cut(sm_hist, kIdxTopBlocks, sm_cut, sm_gt);
    const int cut_hi  = sm_cut;
    const int need_eq = kIdxTopBlocks - sm_gt;

    // Level-2 warp-aggregated histogram over elements with (k >> 8) == cut_hi
    sm_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int i0 = 0; i0 < n_cand; i0 += 256) {
        const int i = i0 + threadIdx.x;
        const uint16_t k = (i < n_cand) ? sm_key[i] : 0;
        const bool hit = (i < n_cand) && ((int)(k >> 8) == cut_hi);
        const uint32_t amask = __ballot_sync(0xFFFFFFFFu, hit);
        if (hit) {
            const int bin = (int)(k & 255);
            const uint32_t peers = __match_any_sync(amask, bin);
            if (lane == (__ffs(peers) - 1)) atomicAdd(&sm_hist[bin], __popc(peers));
        }
    }
    __syncthreads();
    radix256_find_cut(sm_hist, need_eq, sm_sub_cut, sm_gt);
    const uint16_t cut_key = (uint16_t)((cut_hi << 8) | sm_sub_cut);
    if (threadIdx.x == 0) {
        sm_out = 0;
        if (!is_final) run_min_key[tl] = cut_key;
    }
    __syncthreads();

    // Pass C: Single combined emit for ALL keys strictly > cut_key (preserves exact ascending g per equal key!)
    for (int i0 = 0; i0 < n_cand; i0 += 256) {
        const int i = i0 + threadIdx.x;
        uint16_t k = 0;
        int32_t  g = 0;
        bool take  = false;
        if (i < n_cand) {
            k = sm_key[i];
            if (k > cut_key) {
                g = sm_idx[i];
                take = true;
            }
        }
        det_emit_kv_256_fast(dst_idx, dst_key, sm_out, sm_wcnt, sm_woff, g, k, take);
    }

    // Pass D: Early-exit tie-breaker emit for keys == cut_key (smallest g wins!)
    for (int i0 = 0; i0 < n_cand; i0 += 256) {
        if (sm_out >= kIdxTopBlocks) break;
        const int i = i0 + threadIdx.x;
        uint16_t k = 0;
        int32_t  g = 0;
        bool take  = false;
        if (i < n_cand) {
            k = sm_key[i];
            if (k == cut_key) {
                g = sm_idx[i];
                take = true;
            }
        }
        det_emit_kv_256_fast(dst_idx, dst_key, sm_out, sm_wcnt, sm_woff, g, k, take);
    }
}

// ============================================================================
// Blackwell 5th-Gen tcgen05 FP8/BF16 Indexer + Lazy Survivor Buffering Merge!
// - Lazy Survivor Buffering (kRunCap=2048, max_cand=6144 -> 36 KiB SMEM = 6 CTAs/SM):
//   Appends survivors k > min_key across tiles without re-running radix top-512 until buffer > 2048 or is_final!
//   Cuts 128K radix merges from 8 -> 2-3 (100% BIT-EXACT BF16)!
// ============================================================================
constexpr int kIdxLazyRunCap = 2048;

template <bool IS_FP8>
__global__ void k_qsa_idx_tile_merge_topk_lazy(const void* __restrict__ s_tile_raw,
                                               int32_t* __restrict__ run_idx,       // [tc, kIdxLazyRunCap]
                                               uint16_t* __restrict__ run_key,      // [tc, kIdxLazyRunCap]
                                               int32_t* __restrict__ run_cnt,       // [tc]
                                               uint16_t* __restrict__ run_min_key,  // [tc]
                                               int32_t* __restrict__ topk_out,      // [T, 512]
                                               int pos_start,
                                               int t0,
                                               int g0,
                                               int gc,
                                               int ldc,
                                               int max_cand_cap) {
    const int tl       = blockIdx.x;
    const int t        = t0 + tl;
    const int pos      = pos_start + t;
    const int n_groups = (pos + 1) >> 2;
    if (n_groups <= kIdxTopBlocks || n_groups <= g0) return;

    const int gc_tok    = min(gc, n_groups - g0);
    const bool is_first = (g0 == 0);
    const bool is_final = (g0 + gc >= n_groups);
    const int wid       = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;

    extern __shared__ int32_t sm_idx_dyn[];
    int32_t*  sm_idx = sm_idx_dyn;
    uint16_t* sm_key = reinterpret_cast<uint16_t*>(sm_idx_dyn + max_cand_cap);
    __shared__ int32_t sm_hist[256];
    __shared__ int32_t sm_wcnt[8], sm_woff[8];
    __shared__ int32_t sm_cut, sm_gt, sm_out, sm_sub_cut, sm_surv;

    int32_t*  my_run_idx = run_idx + (size_t)tl * kIdxLazyRunCap;
    uint16_t* my_run_key = run_key + (size_t)tl * kIdxLazyRunCap;
    int32_t*  dst_idx    = is_final ? (topk_out + (size_t)t * kIdxTopBlocks) : my_run_idx;
    uint16_t* dst_key    = is_final ? nullptr : my_run_key;

    constexpr int kPerThread = 16; // 16 groups/thread -> 256*16 = 4096 in 1 iter! (keeps 40 regs & 6 CTAs/SM!)
    constexpr int kChunkStep = 256 * kPerThread; // 4096 (both FP8 and BF16: 1 iter!)

    auto load_keys = [&](int blk_idx, uint16_t (&kv)[kPerThread]) {
        if constexpr (!IS_FP8) {
            // 256-bit streaming ld_v8_cs_u32: 16 BF16 groups/thread without polluting L2!
            const __nv_bfloat16* s_bf = static_cast<const __nv_bfloat16*>(s_tile_raw);
            uint32_t v0[8], v1[8], v2[8], v3[8];
            ld_v8_cs_u32(s_bf + (size_t)(tl * 4 + 0) * ldc + (size_t)blk_idx * 16, v0);
            ld_v8_cs_u32(s_bf + (size_t)(tl * 4 + 1) * ldc + (size_t)blk_idx * 16, v1);
            ld_v8_cs_u32(s_bf + (size_t)(tl * 4 + 2) * ldc + (size_t)blk_idx * 16, v2);
            ld_v8_cs_u32(s_bf + (size_t)(tl * 4 + 3) * ldc + (size_t)blk_idx * 16, v3);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(v1);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(v2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(v3);
            const __nv_bfloat162 zbf = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 a0 = __bfloat1622float2(__hmax2(p0[j], zbf));
                const float2 a1 = __bfloat1622float2(__hmax2(p1[j], zbf));
                const float2 a2 = __bfloat1622float2(__hmax2(p2[j], zbf));
                const float2 a3 = __bfloat1622float2(__hmax2(p3[j], zbf));
                const float s0 = (a0.x + a1.x) + (a2.x + a3.x);
                const float s1 = (a0.y + a1.y) + (a2.y + a3.y);
                kv[j * 2 + 0] = (uint16_t)(__float_as_uint(s0) >> 16);
                kv[j * 2 + 1] = (uint16_t)(__float_as_uint(s1) >> 16);
            }
        } else {
            // 128-bit uint4: 16 FP8 groups/thread (40 regs -> max 6 CTAs/SM occupancy!) -> 1 iter for 4096!
            const uint8_t* s_f8 = static_cast<const uint8_t*>(s_tile_raw);
            const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(s_f8 + (size_t)(tl * 4 + 0) * ldc) + blk_idx);
            const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(s_f8 + (size_t)(tl * 4 + 1) * ldc) + blk_idx);
            const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(s_f8 + (size_t)(tl * 4 + 2) * ldc) + blk_idx);
            const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(s_f8 + (size_t)(tl * 4 + 3) * ldc) + blk_idx);
            const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t w2[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t w3[4] = {v3.x, v3.y, v3.z, v3.w};
            const __half2 zh2 = __float2half2_rn(0.0f);
            uint32_t* kout = reinterpret_cast<uint32_t*>(kv);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                unsigned int h0, h1, h2, h3;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short)(w0[w] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short)(w1[w] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short)(w2[w] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"((unsigned short)(w3[w] & 0xFFFFu)));
                __half2 t0 = __hadd2(__hadd2(__hmax2(*reinterpret_cast<__half2*>(&h0), zh2),
                                             __hmax2(*reinterpret_cast<__half2*>(&h1), zh2)),
                                     __hadd2(__hmax2(*reinterpret_cast<__half2*>(&h2), zh2),
                                             __hmax2(*reinterpret_cast<__half2*>(&h3), zh2)));
                kout[w * 2 + 0] = (*reinterpret_cast<uint32_t*>(&t0)) & 0x7FFF7FFFu;

                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short)(w0[w] >> 16)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short)(w1[w] >> 16)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short)(w2[w] >> 16)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"((unsigned short)(w3[w] >> 16)));
                __half2 t1 = __hadd2(__hadd2(__hmax2(*reinterpret_cast<__half2*>(&h0), zh2),
                                             __hmax2(*reinterpret_cast<__half2*>(&h1), zh2)),
                                     __hadd2(__hmax2(*reinterpret_cast<__half2*>(&h2), zh2),
                                             __hmax2(*reinterpret_cast<__half2*>(&h3), zh2)));
                kout[w * 2 + 1] = (*reinterpret_cast<uint32_t*>(&t1)) & 0x7FFF7FFFu;
            }
        }
    };

    int n_cand = 0;
    if (is_first) {
        sm_hist[threadIdx.x] = 0;
        __syncthreads();
        n_cand = gc_tok;
        for (int base = 0; base < gc_tok; base += kChunkStep) {
            const int i0 = base + threadIdx.x * kPerThread;
            uint16_t kv[kPerThread];
            if (i0 < gc_tok) {
                load_keys(i0 >> 4, kv);
            }
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const int idx = i0 + j;
                if (idx < gc_tok) {
                    sm_key[idx] = kv[j];
                    sm_idx[idx] = idx;
                    atomicAdd(&sm_hist[kv[j] >> 8], 1);
                }
            }
        }
        __syncthreads();
    } else {
        const uint16_t min_key = __ldg(run_min_key + tl);
        const int      cur_cnt = __ldg(run_cnt + tl); // invariant: 512 <= cur_cnt <= kIdxLazyRunCap
        if (threadIdx.x == 0) sm_surv = 0;
        __syncthreads();

        for (int base = 0; base < gc_tok; base += kChunkStep) {
            const int i0 = base + threadIdx.x * kPerThread;
            uint16_t kv[kPerThread];
            uint32_t smask = 0u;
            if (i0 < gc_tok) {
                load_keys(i0 >> 4, kv);
#pragma unroll
                for (int j = 0; j < kPerThread; ++j) {
                    if ((i0 + j < gc_tok) && (kv[j] > min_key)) smask |= (1u << j);
                }
            }
            const int my_cnt = __popc(smask);
            if (!__syncthreads_or(my_cnt > 0)) continue;

            int w_inc = my_cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
                if (lane >= off) w_inc += up;
            }
            if (lane == 31) sm_wcnt[wid] = w_inc;
            __syncthreads();
            if (wid == 0 && lane < 8) {
                int my_c = sm_wcnt[lane];
                int exc = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    int c = __shfl_sync(0xFFu, my_c, w);
                    if (w < lane) exc += c;
                }
                sm_woff[lane] = sm_surv + exc;
                if (lane == 7) sm_surv += exc + my_c;
            }
            __syncthreads();
            if (my_cnt > 0) {
                int dst = cur_cnt + sm_woff[wid] + (w_inc - my_cnt);
#pragma unroll
                for (int j = 0; j < kPerThread; ++j) {
                    if (smask & (1u << j)) {
                        sm_key[dst] = kv[j];
                        sm_idx[dst] = g0 + i0 + j;
                        ++dst;
                    }
                }
            }
        }
        __syncthreads();

        const int n_surv = sm_surv;
        const int total_cand = cur_cnt + n_surv;

        // Fast Path 1: 0 new survivors on non-final tile -> instant return (0 writes, 0 radix)!
        if (n_surv == 0 && !is_final) return;

        // Fast Path 2: 0 new survivors on final tile & already compacted to 512 -> direct coalesced copy!
        if (n_surv == 0 && is_final && cur_cnt == kIdxTopBlocks) {
            reinterpret_cast<uint2*>(dst_idx)[threadIdx.x] =
                __ldg(reinterpret_cast<const uint2*>(my_run_idx) + threadIdx.x);
            return;
        }

        // Fast Path 3 (LAZY BUFFERING!): fits in run_cap & not final -> append survivors, SKIP RADIX MERGE!
        if (!is_final && total_cand <= kIdxLazyRunCap) {
            for (int i = threadIdx.x; i < n_surv; i += 256) {
                my_run_key[cur_cnt + i] = sm_key[cur_cnt + i];
                my_run_idx[cur_cnt + i] = sm_idx[cur_cnt + i];
            }
            if (threadIdx.x == 0) run_cnt[tl] = total_cand;
            return;
        }

        // Compact Path: load buffered run[0..cur_cnt-1] into SMEM and run 1 radix compaction down to 512!
        sm_hist[threadIdx.x] = 0;
        __syncthreads();
        n_cand = total_cand;
        for (int i = threadIdx.x; i < cur_cnt; i += 256) {
            sm_key[i] = __ldg(my_run_key + i);
            sm_idx[i] = __ldg(my_run_idx + i);
        }
        __syncthreads();

        for (int i0 = 0; i0 < n_cand; i0 += 256) {
            const int i = i0 + threadIdx.x;
            if (i < n_cand) {
                atomicAdd(&sm_hist[sm_key[i] >> 8], 1);
            }
        }
        __syncthreads();
    }

    radix256_find_cut(sm_hist, kIdxTopBlocks, sm_cut, sm_gt);
    const int cut_hi  = sm_cut;
    const int need_eq = kIdxTopBlocks - sm_gt;

    sm_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int i0 = 0; i0 < n_cand; i0 += 256) {
        const int i = i0 + threadIdx.x;
        if (i < n_cand) {
            const uint16_t k = sm_key[i];
            if ((int)(k >> 8) == cut_hi) {
                atomicAdd(&sm_hist[k & 255], 1);
            }
        }
    }
    __syncthreads();
    radix256_find_cut(sm_hist, need_eq, sm_sub_cut, sm_gt);
    const uint16_t cut_key = (uint16_t)((cut_hi << 8) | sm_sub_cut);
    if (threadIdx.x == 0) {
        sm_out = 0;
        if (!is_final) {
            run_min_key[tl] = cut_key;
            run_cnt[tl]     = kIdxTopBlocks;
        }
    }
    __syncthreads();

    // 4-element-per-thread deterministic emit (1024 elems/step -> 6x fewer __syncthreads barriers, 100% bit-exact!)
    auto emit_x4 = [&](bool match_eq) {
        for (int i0 = 0; i0 < n_cand; i0 += 1024) {
            if (match_eq && sm_out >= kIdxTopBlocks) break;
            const int b = i0 + threadIdx.x * 4;
            uint16_t ks[4];
            uint32_t tmask = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = b + j;
                if (idx < n_cand) {
                    const uint16_t k = sm_key[idx];
                    ks[j] = k;
                    if (match_eq ? (k == cut_key) : (k > cut_key)) tmask |= (1u << j);
                }
            }
            const int my_cnt = __popc(tmask);
            if (!__syncthreads_or(my_cnt > 0)) continue;
            int w_inc = my_cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
                if (lane >= off) w_inc += up;
            }
            if (lane == 31) sm_wcnt[wid] = w_inc;
            __syncthreads();
            if (wid == 0 && lane < 8) {
                int my_c = sm_wcnt[lane];
                int exc = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    int c = __shfl_sync(0xFFu, my_c, w);
                    if (w < lane) exc += c;
                }
                sm_woff[lane] = sm_out + exc;
                if (lane == 7) sm_out += exc + my_c;
            }
            __syncthreads();
            if (tmask != 0u) {
                int slot = sm_woff[wid] + (w_inc - my_cnt);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (tmask & (1u << j)) {
                        if (slot < kIdxTopBlocks) {
                            dst_idx[slot] = sm_idx[b + j];
                            if (dst_key) dst_key[slot] = ks[j];
                        }
                        ++slot;
                    }
                }
            }
            __syncthreads();
        }
    };
    emit_x4(false);
    emit_x4(true);
}

// ============================================================================
// 4B. Blackwell sm_110a 5th-Gen Fused tcgen05 BF16 Indexer + Online Filter (ZERO s_tile!)
//     Eliminates 10.24 GB of s_tile global write+read at 256K (100% 0-ULP bit-exact vs BF16!)
//     - Grid = (tc + 31) / 32 (28 CTAs = 1.000 exact wave @ tile_t=896!), Block = 128 (4 warps)
//     - 105 KiB SMEM + 256 TMEM cols -> 2 CTAs/SM = 28 CTAs/wave!
//     - Double-buffered sm_K[2] (128 groups) + double-buffered tmem_S[2] overlaps tcgen05 with ReLU+filter!
//     - Discards ~95-99% of groups (key <= min_key) in registers -> ZERO global writes!
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ uint64_t qsa_idx_tc05_smem_desc(const void* smem_ptr, uint32_t lbo, uint32_t sbo, uint32_t swiz) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    return (uint64_t)((addr >> 4) & 0x3FFFu)
         | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16)
         | ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32)
         | (1ULL << 46)
         | ((uint64_t)(swiz & 7u) << 61);
}

__device__ __forceinline__ uint32_t qsa_idx_tc05_idesc_bf16(uint32_t M, uint32_t N) {
    return (1u << 4) | (1u << 7) | (1u << 10)
         | (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

__device__ __forceinline__ void qsa_idx_mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count));
}

__device__ __forceinline__ void qsa_idx_mbar_arrive(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void qsa_idx_mbar_expect_tx(uint64_t* mbar, uint32_t bytes) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes));
}

__device__ __forceinline__ void qsa_idx_tma_load_2d(void* smem_dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* mbar) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(sa), "l"(tmap), "r"(c0), "r"(c1), "r"(ma) : "memory");
}

__device__ __forceinline__ void qsa_idx_mbar_wait(uint64_t* mbar, uint32_t parity) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("{\n.reg .pred P1;\n$L_QIW%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n@!P1 bra $L_QIW%=;\n}\n"
                 :: "r"(a), "r"(parity));
}

__device__ __forceinline__ void qsa_idx_tc05_mma_bf16(uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc, uint32_t en_d) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }\n"
                 :: "r"(tmem_d), "l"(da), "l"(db), "r"(idesc), "r"(en_d));
}

__device__ __forceinline__ void qsa_idx_tc05_commit(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void qsa_idx_tmem_ld32(uint32_t addr, uint32_t (&r)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                 : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
                   "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15]),
                   "=r"(r[16]),"=r"(r[17]),"=r"(r[18]),"=r"(r[19]),"=r"(r[20]),"=r"(r[21]),"=r"(r[22]),"=r"(r[23]),
                   "=r"(r[24]),"=r"(r[25]),"=r"(r[26]),"=r"(r[27]),"=r"(r[28]),"=r"(r[29]),"=r"(r[30]),"=r"(r[31])
                 : "r"(addr));
}
#endif

constexpr int kQsaIdxTc05FirstG  = 512;    // Exact top-512 seed on g0==0 -> 2 KiB SMEM, 0-write Fast Path 3 min_key, tightest pruning across 24K-256K!
constexpr int kQsaIdxTc05TileG   = 7168;   // 56 steps x M=128 on g0>0  -> 1.75 MiB idx_k_comp L2-hot; 1024+7168=8192 exact!
constexpr int kQsaIdxTc05LazyCap = 1024;   // Tighter lazy cap keeps f_thresh sharp (~2x fewer survivor writes on 64K-256K!)
constexpr int kQsaIdxTc05MaxCand = 8192;   // Packed uint32_t (key<<16)|g_abs -> 32 KiB compact SMEM (mathematically 0-overflow!)
constexpr int kQsaIdxTc05Smem    = 164864; // 161.0 KiB (sm_Q 64K + 3x sm_K 96K + mbar/tmem/sm_meta -> 1 CTA/SM, 512 TMEM cols!)

static inline CUtensorMap qsa_get_idx_k_tmap(const __nv_bfloat16* idx_k_comp, int max_groups_cap) {
    struct Key {
        const void* ptr;
        int cap;
        bool operator==(const Key& o) const { return ptr == o.ptr && cap == o.cap; }
    };
    struct Hash {
        size_t operator()(const Key& k) const {
            return std::hash<const void*>()(k.ptr) ^ (std::hash<int>()(k.cap) * 0x9e3779b97f4a7c15ULL);
        }
    };
    static std::mutex mu;
    static std::unordered_map<Key, CUtensorMap, Hash> cache;
    const int cap_exact = std::max(1, max_groups_cap);
    Key key{idx_k_comp, cap_exact};
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    CUtensorMap tm{};
    uint64_t gdim[2] = { 128ull, (uint64_t)cap_exact };
    uint64_t gstr[1] = { 128ull * 2ull };
    uint32_t bdim[2] = { 64u, 128u };
    uint32_t estr[2] = { 1u, 1u };
    CUresult r = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<__nv_bfloat16*>(idx_k_comp),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "[pico-qwen4] qsa_get_idx_k_tmap cuTensorMapEncodeTiled failed: %d\n", (int)r);
        std::exit(1);
    }
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(key, tm);
    return tm;
}

// Wave-3 Transposed ZERO-SHFL M128xN256 10-Warp (320-thr, 3-Stage TMA + Back-to-Back MMA + Dual WG Epilogue!):
//   - Transposed tcgen05 M128xN256xK16: A=K[128 groups, 128], B=Q[64 toks x 4 heads, 128] -> D[row=g, col=4*tok+h]!
//   - 2x arithmetic intensity per K TMA load (8.39M FLOPs/tile), 3-stage sm_K[3] (96 KiB), 512 TMEM cols (S0+S1)!
//   - ALL 4 heads of a token sit in 4 consecutive TMEM cols of ONE thread -> ZERO SHFL.BFLY!
//   - Warp 8 = 3-Stage 2D TMA Producer, Warp 9 = tcgen05 M128xN256 MMA Producer,
//     WG0 (Warps 0..3) = EVEN steps (S0), WG1 (Warps 4..7) = ODD steps (S1)!
//   - 100% 0-ULP BIT-EXACT top-512 vs full BF16!
template <bool IS_FIRST, bool SPLIT_G = false, int TOK_PER_CTA = 64>
__global__ void __launch_bounds__(320, 1)
k_qsa_idx_tcgen05_filter(const __grid_constant__ CUtensorMap tm_K,      // [max_groups, 128] BF16 2D TMA
                         const __nv_bfloat16* __restrict__ scratch_iqk, // [T, kIdxProjDim]
                         uint32_t* __restrict__ run_pair,               // [tc, kQsaIdxTc05MaxCand] packed (key<<16)|g_abs
                         int32_t* __restrict__ run_cnt,                 // [tc]
                         const uint16_t* __restrict__ run_min_key,      // [tc]
                         int pos_start,
                         int t0,
                         int tc,
                         int g0,
                         int gc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    static_assert(TOK_PER_CTA <= 64 && (TOK_PER_CTA % 8) == 0, "TOK_PER_CTA must be multiple of 8 <= 64");
    constexpr int kQRows = TOK_PER_CTA * 4;
    const int tl_base = blockIdx.x * TOK_PER_CTA;
    const int tl_last = min(tc - 1, tl_base + TOK_PER_CTA - 1);
    const int max_ngrp_cta = (pos_start + t0 + tl_last + 1) >> 2;
    const int g_off_blk = SPLIT_G ? ((int)blockIdx.y * ((((gc + (int)gridDim.y - 1) / (int)gridDim.y) + 127) & ~127)) : 0;
    const int gc_blk    = SPLIT_G ? min(((((gc + (int)gridDim.y - 1) / (int)gridDim.y) + 127) & ~127), gc - g_off_blk) : gc;
    const int g0_blk    = g0 + g_off_blk;
    if (max_ngrp_cta <= kIdxTopBlocks || max_ngrp_cta <= g0_blk || gc_blk <= 0) return;

    const int tid  = threadIdx.x; // 0..319 (10 warps)
    const int wid  = tid >> 5;    // 0..9
    const int lane = tid & 31;    // 0..31

    extern __shared__ __align__(1024) uint8_t sm_raw[];
    uint8_t*  sm_Q         = sm_raw + 0;       // 64 KiB: [2 strips][kQRows Q-rows: tok*4+h][128B]
    uint8_t*  sm_K0        = sm_raw + 65536;   // 32 KiB: [2 strips][128 G-rows][128B]
    uint8_t*  sm_K1        = sm_raw + 98304;   // 32 KiB
    uint8_t*  sm_K2        = sm_raw + 131072;  // 32 KiB
    uint64_t* mbar_k_ready = reinterpret_cast<uint64_t*>(sm_raw + 163840); // [3] (count=1, TMA expect_tx=32768)
    uint64_t* mbar_k_free  = reinterpret_cast<uint64_t*>(sm_raw + 163864); // [3] (count=1, MMA finished reading sm_K[s])
    uint64_t* mbar_s_ready = reinterpret_cast<uint64_t*>(sm_raw + 163888); // [2] (count=1, MMA finished writing tmem_S[s])
    uint64_t* mbar_s_free  = reinterpret_cast<uint64_t*>(sm_raw + 163904); // [2] (count=128, WG finished reading tmem_S[s])
    uint32_t* sm_tmem_ptr  = reinterpret_cast<uint32_t*>(sm_raw + 163920);
    int32_t*  sm_cnt       = reinterpret_cast<int32_t*>(sm_raw + 163936);  // [64] SMEM survivor counters
    int32_t*  sm_ngrp      = reinterpret_cast<int32_t*>(sm_raw + 164192);  // [64] active ngrp (0 = skip)
    uint32_t* sm_thresh    = reinterpret_cast<uint32_t*>(sm_raw + 164448); // [64] exact u32 threshold (mk+1)<<16 (FTZ-proof!)

    if (tid == 0) {
        qsa_idx_mbar_init(&mbar_k_ready[0], 1);
        qsa_idx_mbar_init(&mbar_k_ready[1], 1);
        qsa_idx_mbar_init(&mbar_k_ready[2], 1);
        qsa_idx_mbar_init(&mbar_k_free[0],  1);
        qsa_idx_mbar_init(&mbar_k_free[1],  1);
        qsa_idx_mbar_init(&mbar_k_free[2],  1);
        qsa_idx_mbar_init(&mbar_s_ready[0], 1);
        qsa_idx_mbar_init(&mbar_s_ready[1], 1);
        qsa_idx_mbar_init(&mbar_s_free[0],  128);
        qsa_idx_mbar_init(&mbar_s_free[1],  128);
    }
    if (tid < TOK_PER_CTA) {
        const int tl   = tl_base + tid;
        const bool vt  = (tl < tc);
        const int ngrp = vt ? ((pos_start + t0 + tl + 1) >> 2) : 0;
        const bool act = vt && (ngrp > kIdxTopBlocks) && (ngrp > g0_blk);
        sm_ngrp[tid]   = act ? ngrp : 0;
        const uint32_t mk = (!IS_FIRST && act) ? (uint32_t)__ldg(run_min_key + tl) : 0u;
        // Inactive tokens get 0xFFFFFFFFu -> branchless u32 compare su >= th is ALWAYS false & 100% FTZ-proof even when mk==0!
        sm_thresh[tid] = (!IS_FIRST && act) ? ((mk + 1u) << 16) : 0xFFFFFFFFu;
        sm_cnt[tid]    = (!IS_FIRST && act && !SPLIT_G) ? __ldg(run_cnt + tl) : ((IS_FIRST && act) ? min(gc, ngrp) : 0);
    }
    if (wid == 0) {
        uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_ptr));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sm_addr));
    }

    // Cooperatively load sm_Q using Warps 0..7 (256 threads = 16 rows/pass x (kQRows/16) passes)
    if (tid < 256) {
        const int cp_r_sub = tid >> 4;    // 0..15
        const int cp_c16   = tid & 15;    // 0..15 (x 8 BF16 = 128 BF16/row)
        const int cp_strip = cp_c16 >> 3; // 0..1
        const int cp_sub   = cp_c16 & 7;  // 0..7
        const int cp_swcol = (cp_sub ^ (cp_r_sub & 7)) * 16;
        uint8_t* dst_base  = sm_Q + (cp_strip * kQRows + cp_r_sub) * 128 + cp_swcol;
#pragma unroll
        for (int p = 0; p < (kQRows / 16); ++p) {
            const int r    = p * 16 + cp_r_sub;
            const int qtok = r >> 2;
            const int qh   = r & 3;
            const int tl   = tl_base + qtok;
            if (tl < tc) {
                cp_async_ca_16(dst_base + p * 16 * 128,
                               scratch_iqk + (size_t)(t0 + tl) * kIdxProjDim + qh * 128 + cp_c16 * 8, 16);
            } else {
                cp_async_ca_16(dst_base + p * 16 * 128, scratch_iqk, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();

    const uint32_t tmem_base = *sm_tmem_ptr;
    const uint32_t tmem_S0   = tmem_base;
    const uint32_t tmem_S1   = tmem_base + 256;
    const int n_steps        = (gc_blk + 127) >> 7;

    // =========================================================================
    // WARP 8 (lane 0): Dedicated 3-Stage 2D TMA K-Loader (2 steps ahead of MMA!)
    // =========================================================================
    if (wid == 8) {
        if (lane == 0) {
            int k_cur = 0;
            uint32_t k_ph = 0;
            for (int step = 0; step < n_steps; ++step) {
                if (step >= 3) {
                    qsa_idx_mbar_wait(&mbar_k_free[k_cur], k_ph ^ 1u);
                }
                uint8_t* sm_k = (k_cur == 0) ? sm_K0 : ((k_cur == 1) ? sm_K1 : sm_K2);
                const int g_step = g0_blk + step * 128;
                qsa_idx_mbar_expect_tx(&mbar_k_ready[k_cur], 32768);
                qsa_idx_tma_load_2d(sm_k + 0,     &tm_K, 0,  g_step, &mbar_k_ready[k_cur]);
                qsa_idx_tma_load_2d(sm_k + 16384, &tm_K, 64, g_step, &mbar_k_ready[k_cur]);
                if (++k_cur == 3) { k_cur = 0; k_ph ^= 1u; }
            }
        }
    }
    // =========================================================================
    // WARP 9 (lane 0): Dedicated Transposed tcgen05 M128xN(kQRows) BF16 MMA Producer!
    // =========================================================================
    else if (wid == 9) {
        if (lane == 0) {
            const uint32_t idesc = qsa_idx_tc05_idesc_bf16(128, kQRows);
            int k_cur = 0;
            uint32_t k_ph = 0;
            for (int step = 0; step < n_steps; ++step) {
                const int s_cur = step & 1;
                qsa_idx_mbar_wait(&mbar_k_ready[k_cur], k_ph);
                if (step >= 2) {
                    qsa_idx_mbar_wait(&mbar_s_free[s_cur], (uint32_t)(((step - 2) >> 1) & 1));
                }
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint32_t tmem_dst = s_cur ? tmem_S1 : tmem_S0;
                const uint8_t* sm_k     = (k_cur == 0) ? sm_K0 : ((k_cur == 1) ? sm_K1 : sm_K2);
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int strip = ks >> 2;
                    const int sub32 = ks & 3;
                    // Transposed: A = sm_k (M=128 groups), B = sm_Q (N=kQRows = TOK_PER_CTA toks x 4 heads)!
                    const uint64_t da = qsa_idx_tc05_smem_desc(sm_k + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                    const uint64_t db = qsa_idx_tc05_smem_desc(sm_Q + strip * (kQRows * 128) + sub32 * 32, 0, 8 * 128, 2);
                    qsa_idx_tc05_mma_bf16(tmem_dst, da, db, idesc, (ks > 0) ? 1u : 0u);
                }
                qsa_idx_tc05_commit(&mbar_s_ready[s_cur]);
                qsa_idx_tc05_commit(&mbar_k_free[k_cur]);
                if (++k_cur == 3) { k_cur = 0; k_ph ^= 1u; }
            }
        }
    }
    // =========================================================================
    // WARP GROUPS 0 & 1 (Warps 0..7, 256 threads): ZERO-SHFL Dual Epilogue (x32 TMEM!)
    // =========================================================================
    else {
        const int wg       = wid >> 2;   // 0 (even steps -> S0) or 1 (odd steps -> S1)
        const int ltid     = tid & 127;  // 0..127 (group offset within 128-group step!)
        const int lwid     = wid & 3;    // 0..3
        const uint32_t lane_lt_mask = (1u << lane) - 1u;
        const __nv_bfloat162 zbf    = __floats2bfloat162_rn(0.0f, 0.0f);
        const uint32_t tmem_row     = (wg ? tmem_S1 : tmem_S0) + ((lwid * 32) << 16);
        const int n_tok_cta         = min(TOK_PER_CTA, tc - tl_base);
        const int last_tb           = (n_tok_cta - 1) & ~7;

        for (int step = wg; step < n_steps; step += 2) {
            qsa_idx_mbar_wait(&mbar_s_ready[wg], (uint32_t)((step >> 1) & 1));
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            const int g_loc_blk = step * 128 + ltid;
            const int g_loc     = g_off_blk + g_loc_blk;
            const int g_abs     = g0 + g_loc;
            const bool g_in_gc  = (g_loc_blk < gc_blk);

            // (TOK_PER_CTA/8) batches x 8 tokens (32 TMEM cols = 8 tokens x 4 heads -> 100% hidden behind MMA!)
            for (int tb = 0; tb < n_tok_cta; tb += 8) {
                uint32_t raw[32];
                qsa_idx_tmem_ld32(tmem_row + tb * 4, raw);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                if (tb == last_tb) {
                    qsa_idx_mbar_arrive(&mbar_s_free[wg]);
                }
                float s8[8];
#pragma unroll
                for (int ti = 0; ti < 8; ++ti) {
                    __nv_bfloat162 p0 = __hmax2(
                        __floats2bfloat162_rn(__uint_as_float(raw[ti * 4 + 0]), __uint_as_float(raw[ti * 4 + 1])), zbf);
                    __nv_bfloat162 p1 = __hmax2(
                        __floats2bfloat162_rn(__uint_as_float(raw[ti * 4 + 2]), __uint_as_float(raw[ti * 4 + 3])), zbf);
                    const float2 f0 = __bfloat1622float2(p0);
                    const float2 f1 = __bfloat1622float2(p1);
                    s8[ti] = (f0.x + f1.x) + (f0.y + f1.y);
                }
                if constexpr (IS_FIRST) {
                    if (g_in_gc) {
#pragma unroll
                        for (int ti = 0; ti < 8; ++ti) {
                            const int tok  = tb + ti;
                            const int ngrp = sm_ngrp[tok];
                            if (g_abs < ngrp) {
                                run_pair[(size_t)(tl_base + tok) * kQsaIdxTc05MaxCand + g_loc] =
                                    (__float_as_uint(s8[ti]) & 0xFFFF0000u) | (uint32_t)g_abs;
                            }
                        }
                    }
                } else {
                    const uint4 th0 = *reinterpret_cast<const uint4*>(sm_thresh + tb + 0);
                    const uint4 th1 = *reinterpret_cast<const uint4*>(sm_thresh + tb + 4);
                    const uint32_t th[8] = { th0.x, th0.y, th0.z, th0.w, th1.x, th1.y, th1.z, th1.w };
                    const uint32_t su[8] = {
                        __float_as_uint(s8[0]), __float_as_uint(s8[1]), __float_as_uint(s8[2]), __float_as_uint(s8[3]),
                        __float_as_uint(s8[4]), __float_as_uint(s8[5]), __float_as_uint(s8[6]), __float_as_uint(s8[7])
                    };
                    bool any = (su[0] >= th[0]) | (su[1] >= th[1]) | (su[2] >= th[2]) | (su[3] >= th[3])
                             | (su[4] >= th[4]) | (su[5] >= th[5]) | (su[6] >= th[6]) | (su[7] >= th[7]);
                    if (__ballot_sync(0xFFFFFFFFu, g_in_gc && any) != 0u) {
#pragma unroll
                        for (int ti = 0; ti < 8; ++ti) {
                            const int tok  = tb + ti;
                            const int ngrp = sm_ngrp[tok];
                            const bool cand = g_in_gc && (g_abs < ngrp) && (su[ti] >= th[ti]);
                            const uint32_t m32 = __ballot_sync(0xFFFFFFFFu, cand);
                            if (m32 != 0u) {
                                int base_slot = 0;
                                if (lane == 0) {
                                    if constexpr (SPLIT_G) base_slot = atomicAdd(&run_cnt[tl_base + tok], __popc(m32));
                                    else                   base_slot = atomicAdd(&sm_cnt[tok], __popc(m32));
                                }
                                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, 0);
                                if (cand) {
                                    const uint32_t pk = (su[ti] & 0xFFFF0000u) | (uint32_t)g_abs;
                                    run_pair[(size_t)(tl_base + tok) * kQsaIdxTc05MaxCand + base_slot + __popc(m32 & lane_lt_mask)] = pk;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    if (tid < TOK_PER_CTA && sm_ngrp[tid] > 0) {
        if constexpr (IS_FIRST) {
            if (!SPLIT_G || blockIdx.y == 0) run_cnt[tl_base + tid] = sm_cnt[tid];
        } else if constexpr (!SPLIT_G) {
            run_cnt[tl_base + tid] = sm_cnt[tid];
        }
    }
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
    }
#else
    (void)tm_K; (void)scratch_iqk; (void)run_pair; (void)run_cnt; (void)run_min_key;
    (void)pos_start; (void)t0; (void)tc; (void)g0; (void)gc;
#endif
}

// Fast Packed uint32_t ((key<<16)|g_abs) Lazy Survivor Compaction for Mode 7!
// Wave-3: Native hardware SMEM atomicAdd + single-pass uint32_t keep_mask emit (only 2 __syncthreads()!)
// Grid = (tc), Block = 256, dyn_smem = 8..32 KiB (6..12 CTAs/SM!)
__global__ void k_qsa_idx_compact_run(uint32_t* __restrict__ run_pair,       // [tc, 8192] packed (key<<16)|g_abs
                                      int32_t* __restrict__ run_cnt,         // [tc]
                                      uint16_t* __restrict__ run_min_key,    // [tc]
                                      int32_t* __restrict__ topk_out,        // [T, 512]
                                      int pos_start,
                                      int t0,
                                      int g0,
                                      int gc) {
    const int tl       = blockIdx.x;
    const int t        = t0 + tl;
    const int pos      = pos_start + t;
    const int n_groups = (pos + 1) >> 2;
    if (n_groups <= kIdxTopBlocks || n_groups <= g0) return;

    const bool is_first = (g0 == 0);
    const bool is_final = (g0 + gc >= n_groups);
    const int  n_cand   = __ldg(run_cnt + tl);

    // Fast Path 1: non-first, non-final, fits in tight lazy buffer -> instant return!
    if (!is_first && !is_final && n_cand <= kQsaIdxTc05LazyCap) return;

    uint32_t* my_run_pair = run_pair + (size_t)tl * kQsaIdxTc05MaxCand;
    int32_t*  dst_idx     = topk_out + (size_t)t * kIdxTopBlocks;

    // Fast Path 2: final tile already compacted to 512 -> direct unpack copy!
    if (is_final && n_cand == kIdxTopBlocks) {
        const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(my_run_pair) + threadIdx.x);
        uint2 o2 = make_uint2(p2.x & 0xFFFFu, p2.y & 0xFFFFu);
        reinterpret_cast<uint2*>(dst_idx)[threadIdx.x] = o2;
        return;
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Fast Path 3: first tile with exact 512 candidates (g0==0, first_g==512) -> compute exact min_key only (0 rewrites, 0 atomics!)
    if (is_first && !is_final && n_cand == kIdxTopBlocks) {
        __shared__ uint32_t sm_wmin[8];
        const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(my_run_pair) + threadIdx.x);
        uint32_t mn = min(p2.x >> 16, p2.y >> 16);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        if (lane == 0) sm_wmin[wid] = mn;
        __syncthreads();
        if (wid == 0) {
            uint32_t v = (lane < 8) ? sm_wmin[lane] : 0xFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
            if (lane == 0) run_min_key[tl] = (uint16_t)v;
        }
        return;
    }

    extern __shared__ uint32_t sm_pair[]; // up to [8192] = 32 KiB
    __shared__ int32_t sm_hist[256];
    __shared__ int32_t sm_wcnt[8], sm_woff[8];
    __shared__ int32_t sm_cut, sm_gt, sm_out, sm_sub_cut;

    sm_hist[threadIdx.x] = 0;
    __syncthreads();

    for (int i0 = 0; i0 < n_cand; i0 += 1024) {
        const int b = i0 + threadIdx.x * 4;
        if (b + 4 <= n_cand) {
            const uint4 p4 = __ldg(reinterpret_cast<const uint4*>(my_run_pair + b));
            *reinterpret_cast<uint4*>(sm_pair + b) = p4;
            atomicAdd(&sm_hist[p4.x >> 24], 1);
            atomicAdd(&sm_hist[p4.y >> 24], 1);
            atomicAdd(&sm_hist[p4.z >> 24], 1);
            atomicAdd(&sm_hist[p4.w >> 24], 1);
        } else if (b < n_cand) {
            const int cnt = n_cand - b;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < cnt) {
                    const uint32_t p = __ldg(my_run_pair + b + j);
                    sm_pair[b + j] = p;
                    atomicAdd(&sm_hist[p >> 24], 1);
                }
            }
        }
    }
    __syncthreads();

    radix256_find_cut(sm_hist, kIdxTopBlocks, sm_cut, sm_gt);
    const int cut_hi  = sm_cut;
    const int need_eq = kIdxTopBlocks - sm_gt;

    sm_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int i0 = 0; i0 < n_cand; i0 += 1024) {
        const int b = i0 + threadIdx.x * 4;
        if (b + 4 <= n_cand) {
            const uint4 p4 = *reinterpret_cast<const uint4*>(sm_pair + b);
            if ((int)(p4.x >> 24) == cut_hi) atomicAdd(&sm_hist[(p4.x >> 16) & 255u], 1);
            if ((int)(p4.y >> 24) == cut_hi) atomicAdd(&sm_hist[(p4.y >> 16) & 255u], 1);
            if ((int)(p4.z >> 24) == cut_hi) atomicAdd(&sm_hist[(p4.z >> 16) & 255u], 1);
            if ((int)(p4.w >> 24) == cut_hi) atomicAdd(&sm_hist[(p4.w >> 16) & 255u], 1);
        } else if (b < n_cand) {
            const int cnt = n_cand - b;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < cnt) {
                    const uint32_t p = sm_pair[b + j];
                    if ((int)(p >> 24) == cut_hi) atomicAdd(&sm_hist[(p >> 16) & 255u], 1);
                }
            }
        }
    }
    __syncthreads();
    radix256_find_cut(sm_hist, need_eq, sm_sub_cut, sm_gt);

    const uint32_t cut_key32 = (uint32_t)((cut_hi << 8) | sm_sub_cut);
    const int rem_ties = need_eq - sm_gt;
    const int tie_cnt  = sm_hist[sm_sub_cut];
    __syncthreads(); // Ensure ALL warps read tie_cnt from sm_hist before zeroing sm_hist!
    uint32_t cut_g_max = 0xFFFFu;
    const bool exact_tie_resolved = !(is_first && tie_cnt > rem_ties && rem_ties > 0);
    if (!is_first && tie_cnt > rem_ties && rem_ties > 0) {
        // Exact deterministic tie-break on smallest g_abs (0-ULP bit-exact even under async WG0/WG1/Split-G append order!):
        sm_hist[threadIdx.x] = 0;
        __syncthreads();
        for (int i0 = 0; i0 < n_cand; i0 += 1024) {
            const int b = i0 + threadIdx.x * 4;
            if (b + 4 <= n_cand) {
                const uint4 p4 = *reinterpret_cast<const uint4*>(sm_pair + b);
                if ((p4.x >> 16) == cut_key32) atomicAdd(&sm_hist[(65535u - (p4.x & 0xFFFFu)) >> 8], 1);
                if ((p4.y >> 16) == cut_key32) atomicAdd(&sm_hist[(65535u - (p4.y & 0xFFFFu)) >> 8], 1);
                if ((p4.z >> 16) == cut_key32) atomicAdd(&sm_hist[(65535u - (p4.z & 0xFFFFu)) >> 8], 1);
                if ((p4.w >> 16) == cut_key32) atomicAdd(&sm_hist[(65535u - (p4.w & 0xFFFFu)) >> 8], 1);
            } else if (b < n_cand) {
                const int cnt = n_cand - b;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < cnt) {
                        const uint32_t p = sm_pair[b + j];
                        if ((p >> 16) == cut_key32) atomicAdd(&sm_hist[(65535u - (p & 0xFFFFu)) >> 8], 1);
                    }
                }
            }
        }
        __syncthreads();
        radix256_find_cut(sm_hist, rem_ties, sm_cut, sm_gt);
        const uint32_t ighi = (uint32_t)sm_cut;
        const int need_ilo  = rem_ties - sm_gt;

        sm_hist[threadIdx.x] = 0;
        __syncthreads();
        for (int i0 = 0; i0 < n_cand; i0 += 1024) {
            const int b = i0 + threadIdx.x * 4;
            if (b + 4 <= n_cand) {
                const uint4 p4 = *reinterpret_cast<const uint4*>(sm_pair + b);
                if ((p4.x >> 16) == cut_key32) { const uint32_t ig = 65535u - (p4.x & 0xFFFFu); if ((ig >> 8) == ighi) atomicAdd(&sm_hist[ig & 255u], 1); }
                if ((p4.y >> 16) == cut_key32) { const uint32_t ig = 65535u - (p4.y & 0xFFFFu); if ((ig >> 8) == ighi) atomicAdd(&sm_hist[ig & 255u], 1); }
                if ((p4.z >> 16) == cut_key32) { const uint32_t ig = 65535u - (p4.z & 0xFFFFu); if ((ig >> 8) == ighi) atomicAdd(&sm_hist[ig & 255u], 1); }
                if ((p4.w >> 16) == cut_key32) { const uint32_t ig = 65535u - (p4.w & 0xFFFFu); if ((ig >> 8) == ighi) atomicAdd(&sm_hist[ig & 255u], 1); }
            } else if (b < n_cand) {
                const int cnt = n_cand - b;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < cnt) {
                        const uint32_t p = sm_pair[b + j];
                        if ((p >> 16) == cut_key32) { const uint32_t ig = 65535u - (p & 0xFFFFu); if ((ig >> 8) == ighi) atomicAdd(&sm_hist[ig & 255u], 1); }
                    }
                }
            }
        }
        __syncthreads();
        radix256_find_cut(sm_hist, need_ilo, sm_sub_cut, sm_gt);
        cut_g_max = 65535u - ((ighi << 8) | (uint32_t)sm_sub_cut);
    }

    if (threadIdx.x == 0) {
        sm_out = 0;
        if (!is_final) {
            run_min_key[tl] = (uint16_t)cut_key32;
            run_cnt[tl]     = kIdxTopBlocks;
        }
    }

    if (exact_tie_resolved) {
        // Fast single-pass exact keep_mask emit (exact 512 elements kept, ONLY 2 __syncthreads() total!)
        const bool allow_eq = (rem_ties > 0);
        uint32_t keep_mask = 0u;
        int chunk = 0;
        for (int i0 = 0; i0 < n_cand; i0 += 1024, ++chunk) {
            const int b = i0 + threadIdx.x * 4;
            if (b + 4 <= n_cand) {
                const uint4 p4 = *reinterpret_cast<const uint4*>(sm_pair + b);
                const uint32_t k0 = p4.x >> 16, k1 = p4.y >> 16, k2 = p4.z >> 16, k3 = p4.w >> 16;
                if ((k0 > cut_key32) || (allow_eq && k0 == cut_key32 && (p4.x & 0xFFFFu) <= cut_g_max)) keep_mask |= (1u << (chunk * 4 + 0));
                if ((k1 > cut_key32) || (allow_eq && k1 == cut_key32 && (p4.y & 0xFFFFu) <= cut_g_max)) keep_mask |= (1u << (chunk * 4 + 1));
                if ((k2 > cut_key32) || (allow_eq && k2 == cut_key32 && (p4.z & 0xFFFFu) <= cut_g_max)) keep_mask |= (1u << (chunk * 4 + 2));
                if ((k3 > cut_key32) || (allow_eq && k3 == cut_key32 && (p4.w & 0xFFFFu) <= cut_g_max)) keep_mask |= (1u << (chunk * 4 + 3));
            } else if (b < n_cand) {
                const int cnt = n_cand - b;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < cnt) {
                        const uint32_t p = sm_pair[b + j];
                        const uint32_t k = p >> 16;
                        if ((k > cut_key32) || (allow_eq && k == cut_key32 && (p & 0xFFFFu) <= cut_g_max)) {
                            keep_mask |= (1u << (chunk * 4 + j));
                        }
                    }
                }
            }
        }
        const int my_cnt = __popc(keep_mask);
        int w_inc = my_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int up = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += up;
        }
        if (lane == 31) sm_wcnt[wid] = w_inc;
        __syncthreads();
        if (wid == 0 && lane < 8) {
            int my_c = sm_wcnt[lane];
            int exc = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                int c = __shfl_sync(0xFFu, my_c, w);
                if (w < lane) exc += c;
            }
            sm_woff[lane] = exc;
        }
        __syncthreads();
        int slot = sm_woff[wid] + (w_inc - my_cnt);
        while (keep_mask != 0u) {
            const int bit = __ffs(keep_mask) - 1;
            keep_mask &= (keep_mask - 1u);
            const int idx = ((bit >> 2) << 10) + threadIdx.x * 4 + (bit & 3);
            const uint32_t p = sm_pair[idx];
            if (slot < kIdxTopBlocks) {
                if (is_final) dst_idx[slot]     = (int32_t)(p & 0xFFFFu);
                else          my_run_pair[slot] = p;
            }
            ++slot;
        }
        return;
    }

    // is_first with excess ties at cut_key32: sm_pair is already in ascending g_abs order (0..n_cand-1),
    // so emit > cut_key32 first, then first rem_ties of == cut_key32 (exact smallest g_abs, 0 extra radix passes!)
    __syncthreads();
    auto emit_x4 = [&](bool match_eq) {
        for (int i0 = 0; i0 < n_cand; i0 += 1024) {
            if (match_eq && sm_out >= kIdxTopBlocks) break;
            const int b = i0 + threadIdx.x * 4;
            uint32_t ps[4];
            uint32_t tmask = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = b + j;
                if (idx < n_cand) {
                    const uint32_t p = sm_pair[idx];
                    const uint32_t k = p >> 16;
                    ps[j] = p;
                    if (match_eq ? (k == cut_key32) : (k > cut_key32)) tmask |= (1u << j);
                }
            }
            const int my_cnt = __popc(tmask);
            if (!__syncthreads_or(my_cnt > 0)) continue;
            int w_inc = my_cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
                if (lane >= off) w_inc += up;
            }
            if (lane == 31) sm_wcnt[wid] = w_inc;
            __syncthreads();
            if (wid == 0 && lane < 8) {
                int my_c = sm_wcnt[lane];
                int exc = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    int c = __shfl_sync(0xFFu, my_c, w);
                    if (w < lane) exc += c;
                }
                sm_woff[lane] = sm_out + exc;
                if (lane == 7) sm_out += exc + my_c;
            }
            __syncthreads();
            if (tmask != 0u) {
                int slot = sm_woff[wid] + (w_inc - my_cnt);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (tmask & (1u << j)) {
                        if (slot < kIdxTopBlocks) {
                            if (is_final) dst_idx[slot]     = (int32_t)(ps[j] & 0xFFFFu);
                            else          my_run_pair[slot] = ps[j];
                        }
                        ++slot;
                    }
                }
            }
            __syncthreads();
        }
    };
    emit_x4(false);
    emit_x4(true);
}

void run_qsa_indexer_topk(cublasHandle_t cublas,
                          const __nv_bfloat16* scratch_iqk,
                          const __nv_bfloat16* idx_k_comp,
                          void* scratch_idx_buf,
                          size_t scratch_idx_bytes,
                          int32_t* topk_out,
                          int pos_start,
                          int T,
                          cudaStream_t stream,
                          const int32_t* d_pos_start = nullptr,
                          bool force_legacy_full = false,
                          int max_groups_cap = 0) {
    if (T <= 8) {
        static const int dec_idx_v2 = []() {
            const char* e = std::getenv("PICO_QSA_DEC_IDX_V2");
            return e ? std::atoi(e) : 1;
        }();
        // Always launch unconditionally with static grid -> 100% CUDA Graph safe for pos 0..262K!
        if (T >= 2) {
            k_qsa_idx_score_smallt_mma<<<56, 128, 0, stream>>>(
                scratch_iqk, idx_k_comp, static_cast<float*>(scratch_idx_buf), pos_start, T, d_pos_start);
        } else if (dec_idx_v2) {
            k_qsa_idx_score_t1_v8<<<56, 128, 0, stream>>>(
                scratch_iqk, idx_k_comp, static_cast<float*>(scratch_idx_buf), pos_start, d_pos_start);
        } else {
            k_qsa_idx_score_t1<<<56, 128, 0, stream>>>(
                scratch_iqk, idx_k_comp, static_cast<float*>(scratch_idx_buf), pos_start, d_pos_start);
        }
        if (dec_idx_v2) {
            k_qsa_idx_topk_smallt_v2<<<T, 256, 0, stream>>>(
                static_cast<const float*>(scratch_idx_buf), topk_out, pos_start, T, d_pos_start);
        } else {
            k_qsa_idx_topk_smallt<<<T, 256, 0, stream>>>(
                static_cast<const float*>(scratch_idx_buf), topk_out, pos_start, T, d_pos_start);
        }
        return;
    }
    const int max_pos = pos_start + T - 1;
    const int max_groups = (max_pos + 1) >> 2;
    if (max_groups <= kIdxTopBlocks) return;

    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(cublas, stream));

    // Controlled-variable Indexer Tiling Mode:
    //   0 = baseline (tc=256, gc=4096, legacy merge, BF16 bit-exact)
    //   1 = fast merge @ tc=256, gc=4096 (BF16 bit-exact)
    //   2 = fast merge @ tc=512, gc=4096 (BF16 bit-exact)
    //   3 = fast merge @ tc=256, gc=8192 (BF16 bit-exact)
    //   6 = Lazy Survivor Buffering (2-3 merges vs 8!) @ tc=512, gc=4096 (100% BF16 BIT-EXACT)
    //   7 = Blackwell Fused tcgen05 BF16 Score+ReLU+Filter (ZERO 10.24 GB s_tile! 100% BIT-EXACT!)
    static const int idx_mode_env = []() {
        const char* e = std::getenv("PICO_QSA_IDX_MODE");
        if (!e) return -1; // auto: Mode 7 (2-CTA/SM tcgen05) for >32K ctx (max_groups>8192), Mode 6 for <=32K
        int v = std::atoi(e);
        return (v >= 7) ? 7 : v;
    }();
    const int idx_mode = (idx_mode_env < 0) ? ((max_groups > 2048) ? 7 : 6) : idx_mode_env;

    // Mode 7: Fused Blackwell sm_110a 2D TMA + tcgen05 BF16 Indexer + Packed uint32_t Filter (ZERO s_tile!)
    //   Packed (key<<16)|g_abs fits 100% exactly for max_groups <= 65536 (full 262,144 context!).
    if (!force_legacy_full && idx_mode == 7 && max_groups <= 65536 && scratch_idx_bytes >= (2ull << 20)) {
        constexpr int dyn_smem = kQsaIdxTc05MaxCand * (int)sizeof(uint32_t); // 32,768 B (6 CTAs/SM!)
        constexpr size_t bytes_per_tok = (size_t)kQsaIdxTc05MaxCand * sizeof(uint32_t) + 16ull;
        const int max_t_fit = (scratch_idx_bytes > 4096ull) ? (int)((scratch_idx_bytes - 4096ull) / bytes_per_tok) : 0;
        if (max_t_fit >= 32) {
            static bool tc05_idx_attr_set = false;
            if (!tc05_idx_attr_set) {
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<true,  false, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaIdxTc05Smem));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<true,  true,  64>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaIdxTc05Smem));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<false, false, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaIdxTc05Smem));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<false, true,  64>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaIdxTc05Smem));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<true,  false, 40>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaIdxTc05Smem));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<false, false, 40>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaIdxTc05Smem));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<true,  false, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<true,  true,  64>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<false, false, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<false, true,  64>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<true,  false, 40>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_tcgen05_filter<false, false, 40>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
                CUDA_CHECK(cudaFuncSetAttribute(k_qsa_idx_compact_run,                      cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
                tc05_idx_attr_set = true;
            }
            const CUtensorMap tm_K = qsa_get_idx_k_tmap(idx_k_comp, (max_groups_cap > 0) ? max_groups_cap : max_groups);
            int tile_t = std::min(T, max_t_fit);
            if (tile_t < T) {
                if (tile_t >= 896) tile_t = (tile_t / 896) * 896; // exact 1-wave multiple (28 CTAs @ 2 CTAs/SM!)
                else               tile_t = std::max(32, tile_t & ~31);
            }

            auto align256_sz = [](size_t x) { return (x + 255ull) & ~255ull; };
            uint8_t* base = static_cast<uint8_t*>(scratch_idx_buf);
            size_t off = 0;

            uint32_t* run_pair    = reinterpret_cast<uint32_t*>(base + off); off += align256_sz((size_t)tile_t * kQsaIdxTc05MaxCand * sizeof(uint32_t));
            int32_t*  run_cnt     = reinterpret_cast<int32_t*>(base + off);  off += align256_sz((size_t)tile_t * sizeof(int32_t));
            uint16_t* run_min_key = reinterpret_cast<uint16_t*>(base + off); off += align256_sz((size_t)tile_t * sizeof(uint16_t));

            static int sp_idx_7 = 0;
            const bool do_sp = subprof_enabled() && (T == 2048 || T == 4096) && (pos_start >= 18000) && ((++sp_idx_7 % 10) == 5);
            cudaEvent_t ev0, ev1; float dt = 0;
            double t_filt = 0, t_comp = 0;
            auto m0 = [&]() { if (do_sp) cudaEventRecord(ev0, stream); };
            auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1); cudaEventElapsedTime(&dt, ev0, ev1); a += dt; } };
            if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

            for (int t0 = 0; t0 < T; t0 += tile_t) {
                const int tc = std::min(tile_t, T - t0);
                const int max_g_tc = (pos_start + t0 + tc) >> 2;
                if (max_g_tc <= kIdxTopBlocks) continue;
                const int n_ctas = (tc + 63) >> 6;
                static const int first_g_env = []() {
                    const char* e = std::getenv("PICO_QSA_FIRST_G");
                    return e ? std::atoi(e) : -1;
                }();
                const int first_g = (first_g_env > 0) ? std::min(first_g_env, kQsaIdxTc05MaxCand)
                                  : kQsaIdxTc05FirstG;
                for (int g0 = 0; g0 < max_g_tc; ) {
                    const int step_g = (g0 == 0) ? first_g : kQsaIdxTc05TileG;
                    const int gc = std::min(step_g, max_g_tc - g0);
                    const int comp_smem = (g0 == 0)
                        ? (std::min(gc, kQsaIdxTc05MaxCand) * (int)sizeof(uint32_t))
                        : (std::min(kQsaIdxTc05MaxCand, kQsaIdxTc05LazyCap + gc) * (int)sizeof(uint32_t));
                    m0();
                    // Tail-wave balancing on 14-SM Thor:
                    //   - n_rem in [1..7] (e.g. 32 CTAs @ 2K -> 28 full + 4x3=12 tail!): Split-G tail wave!
                    //   - n_rem == 8 (e.g. 64 CTAs @ 4K -> 56 full + 512 rem toks -> 13 CTAs @ N=160 [40 toks/CTA]!):
                    //     13/14 SMs active @ 0.625 wave instead of 8/14 @ 1.000 wave!
                    const int n_full = (n_ctas / 14) * 14;
                    const int n_rem  = n_ctas - n_full;
                    const int tail_sg = (n_rem > 0 && n_rem <= 7 && gc >= 1536) ? std::min(14 / n_rem, gc / 512) : 1;
                    const int tc_full = n_full * 64;
                    const int tc_rem  = tc - tc_full;
                    const bool use_tail_n160 = (n_full > 0 && n_rem >= 8 && tc_rem <= 560 && tc_rem > 448);
                    if (g0 == 0) {
                        if (tail_sg > 1 && n_full > 0) {
                            k_qsa_idx_tcgen05_filter<true, false, 64><<<n_full, 320, kQsaIdxTc05Smem, stream>>>(
                                tm_K, scratch_iqk, run_pair, run_cnt, run_min_key,
                                pos_start, t0, tc_full, g0, gc);
                            k_qsa_idx_tcgen05_filter<true, true, 64><<<dim3(n_rem, tail_sg), 320, kQsaIdxTc05Smem, stream>>>(
                                tm_K, scratch_iqk,
                                run_pair + (size_t)tc_full * kQsaIdxTc05MaxCand,
                                run_cnt + tc_full, run_min_key + tc_full,
                                pos_start, t0 + tc_full, tc_rem, g0, gc);
                        } else if (use_tail_n160) {
                            const int n_tail40 = (tc_rem + 39) / 40;
                            k_qsa_idx_tcgen05_filter<true, false, 64><<<n_full, 320, kQsaIdxTc05Smem, stream>>>(
                                tm_K, scratch_iqk, run_pair, run_cnt, run_min_key,
                                pos_start, t0, tc_full, g0, gc);
                            k_qsa_idx_tcgen05_filter<true, false, 40><<<n_tail40, 320, kQsaIdxTc05Smem, stream>>>(
                                tm_K, scratch_iqk,
                                run_pair + (size_t)tc_full * kQsaIdxTc05MaxCand,
                                run_cnt + tc_full, run_min_key + tc_full,
                                pos_start, t0 + tc_full, tc_rem, g0, gc);
                        } else {
                            k_qsa_idx_tcgen05_filter<true, false, 64><<<n_ctas, 320, kQsaIdxTc05Smem, stream>>>(
                                tm_K, scratch_iqk, run_pair, run_cnt, run_min_key,
                                pos_start, t0, tc, g0, gc);
                        }
                    } else {
                        if (tail_sg > 1 && n_full > 0) {
                            k_qsa_idx_tcgen05_filter<false, false, 64><<<n_full, 320, kQsaIdxTc05Smem, stream>>>(
                                tm_K, scratch_iqk, run_pair, run_cnt, run_min_key,
                                pos_start, t0, tc_full, g0, gc);
                            k_qsa_idx_tcgen05_filter<false, true, 64><<<dim3(n_rem, tail_sg), 320, kQsaIdxTc05Smem, stream>>>(
                                tm_K, scratch_iqk,
                                run_pair + (size_t)tc_full * kQsaIdxTc05MaxCand,
                                run_cnt + tc_full, run_min_key + tc_full,
                                pos_start, t0 + tc_full, tc_rem, g0, gc);
                        } else if (use_tail_n160) {
                            const int n_tail40 = (tc_rem + 39) / 40;
                            k_qsa_idx_tcgen05_filter<false, false, 64><<<n_full, 320, kQsaIdxTc05Smem, stream>>>(
                                tm_K, scratch_iqk, run_pair, run_cnt, run_min_key,
                                pos_start, t0, tc_full, g0, gc);
                            k_qsa_idx_tcgen05_filter<false, false, 40><<<n_tail40, 320, kQsaIdxTc05Smem, stream>>>(
                                tm_K, scratch_iqk,
                                run_pair + (size_t)tc_full * kQsaIdxTc05MaxCand,
                                run_cnt + tc_full, run_min_key + tc_full,
                                pos_start, t0 + tc_full, tc_rem, g0, gc);
                        } else {
                            k_qsa_idx_tcgen05_filter<false, false, 64><<<n_ctas, 320, kQsaIdxTc05Smem, stream>>>(
                                tm_K, scratch_iqk, run_pair, run_cnt, run_min_key,
                                pos_start, t0, tc, g0, gc);
                        }
                    }
                    m1(t_filt);
                    m0();
                    k_qsa_idx_compact_run<<<tc, 256, comp_smem, stream>>>(
                        run_pair, run_cnt, run_min_key, topk_out,
                        pos_start, t0, g0, gc);
                    m1(t_comp);
                    g0 += gc;
                }
            }
            if (do_sp) {
                fprintf(stderr, "[subprof QSA_IDX_TC05 m=7 x10 pos=%d] total=%.2fms | tc05_filt=%.2f compact=%.2f\n",
                        pos_start, 10*(t_filt+t_comp), 10*t_filt, 10*t_comp);
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            }
            return;
        }
    }

    // 100% Bit-Exact BF16 Lazy Survivor Buffering path (mode 6):
    if (!force_legacy_full && idx_mode == 6 && max_groups > kIdxTileG && scratch_idx_bytes >= (26ull << 20)) {
        constexpr int tile_t       = 512;
        constexpr int tile_g       = kIdxTileG; // 4096 (36 KiB SMEM = 6 CTAs/SM & 40 regs!)
        constexpr int max_cand_cap = kIdxLazyRunCap + tile_g; // 6144
        constexpr int dyn_smem     = max_cand_cap * (int)(sizeof(int32_t) + sizeof(uint16_t)); // 36,864 B (< 48 KiB!)

        auto align256_sz = [](size_t x) { return (x + 255ull) & ~255ull; };
        uint8_t* base = static_cast<uint8_t*>(scratch_idx_buf);
        size_t off = 0;

        int32_t*  run_idx     = reinterpret_cast<int32_t*>(base + off);  off += align256_sz((size_t)tile_t * kIdxLazyRunCap * sizeof(int32_t));
        uint16_t* run_key     = reinterpret_cast<uint16_t*>(base + off); off += align256_sz((size_t)tile_t * kIdxLazyRunCap * sizeof(uint16_t));
        int32_t*  run_cnt     = reinterpret_cast<int32_t*>(base + off);  off += align256_sz((size_t)tile_t * sizeof(int32_t));
        uint16_t* run_min_key = reinterpret_cast<uint16_t*>(base + off); off += align256_sz((size_t)tile_t * sizeof(uint16_t));

        static int sp_idx_l = 0;
        const bool do_sp = subprof_enabled() && (T == 2048 || T == 4096) && (pos_start >= 18000) && ((++sp_idx_l % 10) == 5);
        cudaEvent_t ev0, ev1; float dt = 0;
        double t_pack = 0, t_gemm = 0, t_merge = 0;
        auto m0 = [&]() { if (do_sp) cudaEventRecord(ev0, stream); };
        auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1); cudaEventElapsedTime(&dt, ev0, ev1); a += dt; } };
        if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

        // 100% BIT-EXACT BF16 cublasGemmEx + Lazy Survivor Buffering!
        __nv_bfloat16* q_packed = reinterpret_cast<__nv_bfloat16*>(base + off); off += align256_sz((size_t)tile_t * 512 * 2);
        __nv_bfloat16* s_tile   = reinterpret_cast<__nv_bfloat16*>(base + off);

        for (int t0 = 0; t0 < T; t0 += tile_t) {
            const int tc = std::min(tile_t, T - t0);
            const int max_g_tc = (pos_start + t0 + tc) >> 2;
            if (max_g_tc <= kIdxTopBlocks) continue;

            m0();
            k_qsa_pack_idx_q<<<tc, 64, 0, stream>>>(scratch_iqk, q_packed, t0);
            m1(t_pack);
            for (int g0 = 0; g0 < max_g_tc; g0 += tile_g) {
                const int gc  = std::min(tile_g, max_g_tc - g0);
                const int ldc = (gc + 15) & ~15;
                m0();
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    gc, tc * 4, 128,
                    &alpha,
                    idx_k_comp + (size_t)g0 * 128, CUDA_R_16BF, 128,
                    q_packed,                      CUDA_R_16BF, 128,
                    &beta,
                    s_tile,                        CUDA_R_16BF, ldc,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                m1(t_gemm);
                m0();
                k_qsa_idx_tile_merge_topk_lazy<false><<<tc, 256, dyn_smem, stream>>>(
                    s_tile, run_idx, run_key, run_cnt, run_min_key, topk_out,
                    pos_start, t0, g0, gc, ldc, max_cand_cap);
                m1(t_merge);
            }
        }
        if (do_sp) {
            fprintf(stderr, "[subprof QSA_IDX_SPLIT m=6 (BF16+LAZY) x10 pos=%d] total=%.2fms | pack=%.2f gemm=%.2f merge=%.2f\n",
                    pos_start, 10*(t_pack+t_gemm+t_merge), 10*t_pack, 10*t_gemm, 10*t_merge);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        return;
    }

    const int tile_t = (idx_mode == 2) ? 512 : kIdxTileT;
    const int tile_g = (idx_mode == 3) ? 8192 : kIdxTileG;
    const size_t min_scratch = (idx_mode >= 2) ? (20ull << 20) : (10ull << 20);

    // L2-resident tiled streaming path for > 16K context (max_groups > kIdxTileG):
    if (!force_legacy_full && max_groups > kIdxTileG && scratch_idx_bytes >= min_scratch) {
        const int max_cand_cap = kIdxTopBlocks + tile_g;
        const int dyn_smem_bytes = max_cand_cap * (int)(sizeof(int32_t) + sizeof(uint16_t));
        static bool idx_attr_set = false;
        if (!idx_attr_set) {
            CUDA_CHECK(cudaFuncSetAttribute(
                k_qsa_idx_tile_merge_topk_fast, cudaFuncAttributeMaxDynamicSharedMemorySize,
                (kIdxTopBlocks + 8192) * (int)(sizeof(int32_t) + sizeof(uint16_t))));
            idx_attr_set = true;
        }

        auto align256_sz = [](size_t x) { return (x + 255ull) & ~255ull; };
        uint8_t* base = static_cast<uint8_t*>(scratch_idx_buf);
        size_t off = 0;
        __nv_bfloat16* q_packed    = reinterpret_cast<__nv_bfloat16*>(base + off); off += align256_sz((size_t)tile_t * 512 * 2);
        int32_t*       run_idx     = reinterpret_cast<int32_t*>(base + off);       off += align256_sz((size_t)tile_t * kIdxTopBlocks * sizeof(int32_t));
        uint16_t*      run_key     = reinterpret_cast<uint16_t*>(base + off);      off += align256_sz((size_t)tile_t * kIdxTopBlocks * sizeof(uint16_t));
        uint16_t*      run_min_key = reinterpret_cast<uint16_t*>(base + off);      off += align256_sz((size_t)tile_t * sizeof(uint16_t));
        __nv_bfloat16* s_tile      = reinterpret_cast<__nv_bfloat16*>(base + off);

        static int sp_idx_det = 0;
        const bool do_sp = subprof_enabled() && (T == 2048) && (pos_start >= 18000) && ((++sp_idx_det % 10) == 5);
        cudaEvent_t ev0, ev1; float dt = 0;
        double t_pack = 0, t_gemm = 0, t_merge = 0;
        auto m0 = [&]() { if (do_sp) cudaEventRecord(ev0, stream); };
        auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1); cudaEventElapsedTime(&dt, ev0, ev1); a += dt; } };
        if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

        for (int t0 = 0; t0 < T; t0 += tile_t) {
            const int tc = std::min(tile_t, T - t0);
            const int max_g_tc = (pos_start + t0 + tc) >> 2;
            if (max_g_tc <= kIdxTopBlocks) continue;

            m0();
            k_qsa_pack_idx_q<<<tc, 64, 0, stream>>>(scratch_iqk, q_packed, t0);
            m1(t_pack);
            for (int g0 = 0; g0 < max_g_tc; g0 += tile_g) {
                const int gc  = std::min(tile_g, max_g_tc - g0);
                const int ldc = (idx_mode == 0) ? gc : ((gc + 15) & ~15);
                m0();
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    gc, tc * 4, 128,
                    &alpha,
                    idx_k_comp + (size_t)g0 * 128, CUDA_R_16BF, 128,
                    q_packed,                      CUDA_R_16BF, 128,
                    &beta,
                    s_tile,                        CUDA_R_16BF, ldc,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                m1(t_gemm);
                m0();
                if (idx_mode == 0) {
                    k_qsa_idx_tile_merge_topk<<<tc, 256, 0, stream>>>(
                        s_tile, run_idx, run_key, topk_out, pos_start, t0, g0, gc);
                } else {
                    k_qsa_idx_tile_merge_topk_fast<<<tc, 256, dyn_smem_bytes, stream>>>(
                        s_tile, run_idx, run_key, run_min_key, topk_out, pos_start, t0, g0, gc, ldc, max_cand_cap);
                }
                m1(t_merge);
            }
        }
        if (do_sp) {
            fprintf(stderr, "[subprof QSA_IDX_SPLIT m=%d (%dx%d) x10 pos=%d] total=%.2fms | pack=%.2f gemm=%.2f merge=%.2f\n",
                    idx_mode, tile_t, tile_g, pos_start, 10*(t_pack+t_gemm+t_merge), 10*t_pack, 10*t_gemm, 10*t_merge);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        return;
    }

    // Reserve 2 MiB for packed Q_idx [T_sub * 4, 128] BF16, rest for BF16 S_raw (2K..16K single-pass SMEM path)
    constexpr size_t kQPackBytes = (size_t)kMaxChunk * 512 * 2; // 2 MiB
    __nv_bfloat16* q_packed = static_cast<__nv_bfloat16*>(scratch_idx_buf);
    auto* s_raw_bf = reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(scratch_idx_buf) + kQPackBytes);
    const size_t s_raw_bytes = (scratch_idx_bytes > kQPackBytes) ? (scratch_idx_bytes - kQPackBytes) : 0;
    const bool use_bf16_smem = (max_groups <= kIdxSmemMaxGroups);
    const int t_sub = std::max(1, std::min(T, (int)((s_raw_bytes / 2) / ((size_t)4 * (size_t)max_groups))));

    for (int t0 = 0; t0 < T; t0 += t_sub) {
        const int tc = std::min(t_sub, T - t0);
        // Skip leading tokens that don't need sparse indexing yet
        if (((pos_start + t0 + tc) >> 2) <= kIdxTopBlocks) continue;

        k_qsa_pack_idx_q<<<tc, 64, 0, stream>>>(scratch_iqk, q_packed, t0);
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            max_groups, tc * 4, 128,
            &alpha,
            idx_k_comp, CUDA_R_16BF, 128,
            q_packed,   CUDA_R_16BF, 128,
            &beta,
            s_raw_bf,   CUDA_R_16BF, max_groups,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (use_bf16_smem) {
            k_qsa_indexer_relu_topk_bf16_smem<<<tc, 256, 0, stream>>>(
                s_raw_bf, topk_out, pos_start, t0, max_groups);
        } else {
            k_qsa_indexer_relu_topk_bf16_large<<<tc, 256, 0, stream>>>(
                s_raw_bf, topk_out, pos_start, t0, max_groups);
        }
    }
}

// ============================================================================
// 5A. Native Blackwell mma_f16_m16n8k16 GQA-8 FlashAttention for Prefill (T > 8)!
//     Grid = (T, 2 KV heads), Block = 128 (4 warps).
//     4 MMAs (QK^T) + 4 MMAs (PV) = 8 Tensor Core ops per 16 KV tokens -> 10x faster!
//     Zero FP32 KV dequant (native cvt.rn.f16x2.e4m3x2 * scale_h2 directly into SMEM!)
// ============================================================================
constexpr int kQsaMmaTileKV = 16;

__global__ void k_qsa_attn_gqa8_mma(const __nv_bfloat16* __restrict__ q_gate,  // [T, 16, 512]
                                    const QsaLayerCache cache,
                                    const int32_t* __restrict__ topk_groups,   // [T, 512]
                                    __nv_bfloat16* __restrict__ attn_out,      // [T, 16, 256]
                                    int pos_start,
                                    int t_offset = 0) {
    const int t    = t_offset + blockIdx.x;
    const int kvh  = blockIdx.y; // 0..1
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;  // 0..7
    const int tid  = lane & 3;   // 0..3

    const int pos = pos_start + t;
    const int total_causal = pos + 1;
    const int n_comp_groups = total_causal >> 2;
    const bool is_sparse = (n_comp_groups > kIdxTopBlocks);
    const int tail_start = n_comp_groups << 2;
    const int tail_len   = total_causal - tail_start;
    const int n_attend   = is_sparse ? (kIdxBudget + tail_len) : total_causal;

    constexpr int kKS = 264;                 // +8 pad -> 528B = 4 mod 32 banks (ZERO 8-way conflicts!)
    __shared__ __half sm_q[8][kKS];          // 4.125 KiB
    __shared__ __half sm_k[16][kKS];         // 8.25 KiB
    __shared__ __half sm_vt[256][20];        // 10 KiB (+4 pad eliminates bank conflicts!)
    __shared__ float  sm_s[4][16][8];        // 2 KiB
    __shared__ __half sm_p[8][20];           // 320 B
    __shared__ float  sm_m[8];
    __shared__ float  sm_l[8];
    __shared__ float  sm_alpha[8];

    // Load all 8 Q heads (pre-scaled by 1/sqrt(256) = 0.0625) into sm_q[8][256]
    // 128 threads * 16 elems = 2048 elems (8 * 256)
    for (int idx = threadIdx.x; idx < 8 * 128; idx += 128) {
        int q   = idx >> 7;        // 0..7
        int d2  = (idx & 127) * 2; // 0..254 step 2
        int qh  = kvh * 8 + q;
        const __nv_bfloat162 q2 = *reinterpret_cast<const __nv_bfloat162*>(
            q_gate + ((size_t)t * kQsaQHeads + qh) * 512 + d2);
        float2 qf = __bfloat1622float2(q2);
        qf.x = fminf(fmaxf(qf.x * 0.0625f, -65000.0f), 65000.0f);
        qf.y = fminf(fmaxf(qf.y * 0.0625f, -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(&sm_q[q][d2]) = __float22half2_rn(qf);
    }
    if (threadIdx.x < 8) {
        sm_m[threadIdx.x] = -FLT_MAX;
        sm_l[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Output accumulator: warp wid owns 4 tiles of 16 Dv rows (64 dims/warp, 16 FP32 regs/thread!)
    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = 0.0f;
    }

    const int32_t* my_topk = topk_groups + (size_t)t * kIdxTopBlocks;
    const int sub_b = threadIdx.x >> 6; // 0..1 (2 KV vecs loaded in parallel by 128 threads!)
    const int q_idx = threadIdx.x & 63; // 0..63 -> d0 = q_idx * 4
    const int d0    = q_idx * 4;
    const __half z_h = __float2half(0.0f);

    for (int i0 = 0; i0 < n_attend; i0 += kQsaMmaTileKV) {
        const int nb = min(kQsaMmaTileKV, n_attend - i0);

        // 1) Load 16 KV vectors into sm_k[16][256] and transposed sm_vt[256][20]
        for (int b0 = 0; b0 < kQsaMmaTileKV; b0 += 2) {
            const int b = b0 + sub_b;
            if (b < nb) {
                const int i = i0 + b;
                int kv_pos;
                if (!is_sparse) kv_pos = i;
                else if (i < kIdxBudget) kv_pos = (my_topk[i >> 2] << 2) + (i & 3);
                else kv_pos = tail_start + (i - kIdxBudget);

                const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256;
                if (cache.kv_dtype == KvDType::BF16) {
                    uint2 ku = __ldg(reinterpret_cast<const uint2*>(cache.k_bf16 + row_off) + q_idx);
                    uint2 vu = __ldg(reinterpret_cast<const uint2*>(cache.v_bf16 + row_off) + q_idx);
                    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                    float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
                    float2 v0 = __bfloat1622float2(vp[0]), v1 = __bfloat1622float2(vp[1]);
                    k0.x = fminf(fmaxf(k0.x, -65000.0f), 65000.0f); k0.y = fminf(fmaxf(k0.y, -65000.0f), 65000.0f);
                    k1.x = fminf(fmaxf(k1.x, -65000.0f), 65000.0f); k1.y = fminf(fmaxf(k1.y, -65000.0f), 65000.0f);
                    v0.x = fminf(fmaxf(v0.x, -65000.0f), 65000.0f); v0.y = fminf(fmaxf(v0.y, -65000.0f), 65000.0f);
                    v1.x = fminf(fmaxf(v1.x, -65000.0f), 65000.0f); v1.y = fminf(fmaxf(v1.y, -65000.0f), 65000.0f);
                    *reinterpret_cast<__half2*>(&sm_k[b][d0 + 0]) = __float22half2_rn(k0);
                    *reinterpret_cast<__half2*>(&sm_k[b][d0 + 2]) = __float22half2_rn(k1);
                    sm_vt[d0 + 0][b] = __float2half_rn(v0.x); sm_vt[d0 + 1][b] = __float2half_rn(v0.y);
                    sm_vt[d0 + 2][b] = __float2half_rn(v1.x); sm_vt[d0 + 3][b] = __float2half_rn(v1.y);
                } else {
                    const __half ks = __ldg(cache.k_scale + (size_t)kv_pos * kQsaKVHeads + kvh);
                    const __half vs = __ldg(cache.v_scale + (size_t)kv_pos * kQsaKVHeads + kvh);
                    const __half2 ks2 = __half2half2(ks);
                    const __half2 vs2 = __half2half2(vs);
                    uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(cache.k_fp8 + row_off) + q_idx);
                    uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(cache.v_fp8 + row_off) + q_idx);
                    unsigned int kh0, kh1, vh0, vh1;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh0) : "h"((unsigned short)(k4 & 0xFFFFu)));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh1) : "h"((unsigned short)(k4 >> 16)));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh0) : "h"((unsigned short)(v4 & 0xFFFFu)));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh1) : "h"((unsigned short)(v4 >> 16)));
                    __half2 kk0 = __hmul2(*reinterpret_cast<const __half2*>(&kh0), ks2);
                    __half2 kk1 = __hmul2(*reinterpret_cast<const __half2*>(&kh1), ks2);
                    __half2 vv0 = __hmul2(*reinterpret_cast<const __half2*>(&vh0), vs2);
                    __half2 vv1 = __hmul2(*reinterpret_cast<const __half2*>(&vh1), vs2);
                    *reinterpret_cast<__half2*>(&sm_k[b][d0 + 0]) = kk0;
                    *reinterpret_cast<__half2*>(&sm_k[b][d0 + 2]) = kk1;
                    sm_vt[d0 + 0][b] = __low2half(vv0);  sm_vt[d0 + 1][b] = __high2half(vv0);
                    sm_vt[d0 + 2][b] = __low2half(vv1);  sm_vt[d0 + 3][b] = __high2half(vv1);
                }
            } else {
                *reinterpret_cast<uint2*>(&sm_k[b][d0]) = make_uint2(0, 0);
                sm_vt[d0 + 0][b] = z_h; sm_vt[d0 + 1][b] = z_h;
                sm_vt[d0 + 2][b] = z_h; sm_vt[d0 + 3][b] = z_h;
            }
        }
        __syncthreads();

        // 2) QK^T: 4 warps split K_dim=256 into 4x64 -> ONLY 4 mma_f16_m16n8k16 per warp!
        float s_part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int kd = wid * 64 + ki * 16;
            const int c0 = kd + tid * 2;
            const int c8 = c0 + 8;
            uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(&sm_k[gid    ][c0]),
                *reinterpret_cast<const uint32_t*>(&sm_k[gid + 8][c0]),
                *reinterpret_cast<const uint32_t*>(&sm_k[gid    ][c8]),
                *reinterpret_cast<const uint32_t*>(&sm_k[gid + 8][c8])
            };
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_q[gid][c0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_q[gid][c8]);
            mma_f16_m16n8k16(s_part, a, b0, b1);
        }
        sm_s[wid][gid    ][tid * 2 + 0] = s_part[0];
        sm_s[wid][gid    ][tid * 2 + 1] = s_part[1];
        sm_s[wid][gid + 8][tid * 2 + 0] = s_part[2];
        sm_s[wid][gid + 8][tid * 2 + 1] = s_part[3];
        __syncthreads();

        // 3) Reduce 4 split-K partials across all 128 (b, q) entries + online softmax for 8 Q heads!
        {
            const int b = threadIdx.x >> 3; // 0..15
            const int q = threadIdx.x & 7;  // 0..7
            sm_s[0][b][q] = (b < nb)
                ? (sm_s[0][b][q] + sm_s[1][b][q] + sm_s[2][b][q] + sm_s[3][b][q])
                : -FLT_MAX;
        }
        __syncthreads();

        if (threadIdx.x < 8) {
            const int q = threadIdx.x;
            float tm = -FLT_MAX;
#pragma unroll
            for (int b = 0; b < kQsaMmaTileKV; ++b) tm = fmaxf(tm, sm_s[0][b][q]);
            float old_m = sm_m[q];
            float new_m = fmaxf(old_m, tm);
            float al = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m);
            sm_alpha[q] = al;
            float tl = 0.0f;
#pragma unroll
            for (int b = 0; b < kQsaMmaTileKV; ++b) {
                float p = (b < nb) ? __expf(sm_s[0][b][q] - new_m) : 0.0f;
                tl += p;
                sm_p[q][b] = __float2half_rn(p);
            }
            sm_l[q] = fmaf(sm_l[q], al, tl);
            sm_m[q] = new_m;
        }
        __syncthreads();

        // 4) PV: O[256_dv, 8_q] += V^T[256_dv, 16_kv] @ P[16_kv, 8_q] -> ONLY 4 mma_f16_m16n8k16 per warp!
        const float al0 = sm_alpha[tid * 2 + 0];
        const float al1 = sm_alpha[tid * 2 + 1];
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm_p[gid][tid * 2 + 0]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sm_p[gid][tid * 2 + 8]);
#pragma unroll
        for (int dv_t = 0; dv_t < 4; ++dv_t) {
            acc[dv_t][0] *= al0; acc[dv_t][1] *= al1;
            acc[dv_t][2] *= al0; acc[dv_t][3] *= al1;
            const int dv0 = wid * 64 + dv_t * 16 + gid;
            const int dv1 = dv0 + 8;
            uint32_t va[4] = {
                *reinterpret_cast<const uint32_t*>(&sm_vt[dv0][tid * 2 + 0]),
                *reinterpret_cast<const uint32_t*>(&sm_vt[dv1][tid * 2 + 0]),
                *reinterpret_cast<const uint32_t*>(&sm_vt[dv0][tid * 2 + 8]),
                *reinterpret_cast<const uint32_t*>(&sm_vt[dv1][tid * 2 + 8])
            };
            mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
        }
        __syncthreads();
    }

    // 5) Final normalize + fused * sigmoid(gate) -> attn_out[t, qh, dv]
    const int q0 = tid * 2 + 0, q1 = q0 + 1;
    const int qh0 = kvh * 8 + q0, qh1 = kvh * 8 + q1;
    const float inv_l0 = (sm_l[q0] > 0.0f) ? (1.0f / sm_l[q0]) : 0.0f;
    const float inv_l1 = (sm_l[q1] > 0.0f) ? (1.0f / sm_l[q1]) : 0.0f;
    const __nv_bfloat16* g_ptr0 = q_gate + ((size_t)t * kQsaQHeads + qh0) * 512 + 256;
    const __nv_bfloat16* g_ptr1 = q_gate + ((size_t)t * kQsaQHeads + qh1) * 512 + 256;
    __nv_bfloat16* o_ptr0 = attn_out + ((size_t)t * kQsaQHeads + qh0) * 256;
    __nv_bfloat16* o_ptr1 = attn_out + ((size_t)t * kQsaQHeads + qh1) * 256;

#pragma unroll
    for (int dv_t = 0; dv_t < 4; ++dv_t) {
        const int dv0 = wid * 64 + dv_t * 16 + gid;
        const int dv1 = dv0 + 8;
        o_ptr0[dv0] = f32_to_bf16(acc[dv_t][0] * inv_l0 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr0 + dv0))));
        o_ptr1[dv0] = f32_to_bf16(acc[dv_t][1] * inv_l1 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr1 + dv0))));
        o_ptr0[dv1] = f32_to_bf16(acc[dv_t][2] * inv_l0 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr0 + dv1))));
        o_ptr1[dv1] = f32_to_bf16(acc[dv_t][3] * inv_l1 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr1 + dv1))));
    }
}

// ============================================================================
// 5B. Decode/Verify Split-KV (kQsaSplits=14) GQA-8 FlashAttention (T <= 8)
//     - T == 1: TILE_KV=32, 128-bit uint4 FP8 loads, parallel 128-thread softmax, 28 CTAs = 2.0 waves!
//     - T == 2..8: Shared-KV Union + 8-Warp (1 warp/token) In-Register Warp-Shuffle Softmax!
//       Reads KV cache ONCE across all T tokens (up to 8x less KV bandwidth!), 2 barriers/tile!
// ============================================================================
constexpr int kQsaTileKV = 8;

__device__ __forceinline__ void qsa_load_kv_tile4(const QsaLayerCache& cache,
                                                  const int32_t* __restrict__ my_topk,
                                                  int i0, int nb, int kvh,
                                                  bool is_sparse, int tail_start,
                                                  float sm_k[kQsaTileKV][256],
                                                  float sm_v[kQsaTileKV][256]) {
    const int sub_b = threadIdx.x >> 6;
    const int q_idx = threadIdx.x & 63;
    const int d0    = q_idx * 4;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b = b0 + sub_b;
        if (b < nb) {
            const int i = i0 + b;
            int kv_pos;
            if (!is_sparse) kv_pos = i;
            else if (i < kIdxBudget) kv_pos = (my_topk[i >> 2] << 2) + (i & 3);
            else kv_pos = tail_start + (i - kIdxBudget);

            const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256;
            if (cache.kv_dtype == KvDType::BF16) {
                uint2 ku = __ldg(reinterpret_cast<const uint2*>(cache.k_bf16 + row_off) + q_idx);
                uint2 vu = __ldg(reinterpret_cast<const uint2*>(cache.v_bf16 + row_off) + q_idx);
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
                float2 v0 = __bfloat1622float2(vp[0]), v1 = __bfloat1622float2(vp[1]);
                sm_k[b][d0 + 0] = k0.x; sm_k[b][d0 + 1] = k0.y; sm_k[b][d0 + 2] = k1.x; sm_k[b][d0 + 3] = k1.y;
                sm_v[b][d0 + 0] = v0.x; sm_v[b][d0 + 1] = v0.y; sm_v[b][d0 + 2] = v1.x; sm_v[b][d0 + 3] = v1.y;
            } else {
                const float ks = __half2float(__ldg(cache.k_scale + (size_t)kv_pos * kQsaKVHeads + kvh));
                const float vs = __half2float(__ldg(cache.v_scale + (size_t)kv_pos * kQsaKVHeads + kvh));
                uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(cache.k_fp8 + row_off) + q_idx);
                uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(cache.v_fp8 + row_off) + q_idx);
                unsigned int kh0, kh1, vh0, vh1;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh0) : "h"((unsigned short)(k4 & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh1) : "h"((unsigned short)(k4 >> 16)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh0) : "h"((unsigned short)(v4 & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh1) : "h"((unsigned short)(v4 >> 16)));
                float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kh0));
                float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kh1));
                float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vh0));
                float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vh1));
                sm_k[b][d0 + 0] = kf0.x * ks; sm_k[b][d0 + 1] = kf0.y * ks;
                sm_k[b][d0 + 2] = kf1.x * ks; sm_k[b][d0 + 3] = kf1.y * ks;
                sm_v[b][d0 + 0] = vf0.x * vs; sm_v[b][d0 + 1] = vf0.y * vs;
                sm_v[b][d0 + 2] = vf1.x * vs; sm_v[b][d0 + 3] = vf1.y * vs;
            }
        }
    }
}

__global__ void k_qsa_attn_gqa8_direct(const __nv_bfloat16* __restrict__ q_gate,
                                       const QsaLayerCache cache,
                                       const int32_t* __restrict__ topk_groups,
                                       __nv_bfloat16* __restrict__ attn_out,
                                       int pos_start) {
    const int t   = blockIdx.x;
    const int kvh = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh  = kvh * 8 + wid;

    const int pos = pos_start + t;
    const int total_causal = pos + 1;
    const int n_comp_groups = total_causal >> 2;
    const bool is_sparse = (n_comp_groups > kIdxTopBlocks);
    const int tail_start = n_comp_groups << 2;
    const int tail_len   = total_causal - tail_start;
    const int n_attend   = is_sparse ? (kIdxBudget + tail_len) : total_causal;

    const __nv_bfloat16* q_ptr = q_gate + ((size_t)t * kQsaQHeads + qh) * 512;
    float qv[8], acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j]  = bf16_to_f32(q_ptr[lane + j * 32]) * 0.0625f;
        acc[j] = 0.0f;
    }
    float m_max = -FLT_MAX, l_sum = 0.0f;

    const int32_t* my_topk = topk_groups + (size_t)t * kIdxTopBlocks;
    __shared__ float sm_k[kQsaTileKV][256];
    __shared__ float sm_v[kQsaTileKV][256];

    for (int i0 = 0; i0 < n_attend; i0 += kQsaTileKV) {
        const int nb = min(kQsaTileKV, n_attend - i0);
        qsa_load_kv_tile4(cache, my_topk, i0, nb, kvh, is_sparse, tail_start, sm_k, sm_v);
        __syncthreads();
        for (int b = 0; b < nb; ++b) {
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(qv[j], sm_k[b][lane + j * 32], dot);
            dot = warp_reduce_sum(dot);
            float new_m = fmaxf(m_max, dot);
            float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_m);
            float p     = __expf(dot - new_m);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(p, sm_v[b][lane + j * 32], acc[j] * alpha);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_m;
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* out_ptr = attn_out + ((size_t)t * kQsaQHeads + qh) * 256;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = lane + j * 32;
        float gate = sigmoid_f32(bf16_to_f32(q_ptr[256 + idx]));
        out_ptr[idx] = f32_to_bf16(acc[j] * inv_l * gate);
    }
}

// Helper: unpack 16 FP8 bytes (uint4) * scale_h2 -> 8 __half2 stored to sm_k[b][d0..d0+15] and sm_vt[d0..d0+15][b]
template <int VT_STRIDE>
__device__ __forceinline__ void qsa_load_kv16_to_smem(const QsaLayerCache& cache,
                                                      int kv_pos, int kvh, int b, int c,
                                                      __half* sm_k_row,
                                                      __half* sm_vt_base) {
    const int d0 = c * 16;
    const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256;
    if (cache.kv_dtype == KvDType::FP8) {
        const __half2 ks2 = __half2half2(__ldg(cache.k_scale + (size_t)kv_pos * kQsaKVHeads + kvh));
        const __half2 vs2 = __half2half2(__ldg(cache.v_scale + (size_t)kv_pos * kQsaKVHeads + kvh));
        const uint4 k16 = __ldg(reinterpret_cast<const uint4*>(cache.k_fp8 + row_off) + c);
        const uint4 v16 = __ldg(reinterpret_cast<const uint4*>(cache.v_fp8 + row_off) + c);
        const uint32_t kw[4] = {k16.x, k16.y, k16.z, k16.w};
        const uint32_t vw[4] = {v16.x, v16.y, v16.z, v16.w};
        uint4 k_out[2];
        __half2* ko = reinterpret_cast<__half2*>(k_out);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int kh0, kh1, vh0, vh1;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh0) : "h"((unsigned short)(kw[j] & 0xFFFFu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh1) : "h"((unsigned short)(kw[j] >> 16)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh0) : "h"((unsigned short)(vw[j] & 0xFFFFu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh1) : "h"((unsigned short)(vw[j] >> 16)));
            ko[j * 2 + 0] = __hmul2(*reinterpret_cast<const __half2*>(&kh0), ks2);
            ko[j * 2 + 1] = __hmul2(*reinterpret_cast<const __half2*>(&kh1), ks2);
            __half2 vv0   = __hmul2(*reinterpret_cast<const __half2*>(&vh0), vs2);
            __half2 vv1   = __hmul2(*reinterpret_cast<const __half2*>(&vh1), vs2);
            sm_vt_base[(d0 + j * 4 + 0) * VT_STRIDE + b] = __low2half(vv0);
            sm_vt_base[(d0 + j * 4 + 1) * VT_STRIDE + b] = __high2half(vv0);
            sm_vt_base[(d0 + j * 4 + 2) * VT_STRIDE + b] = __low2half(vv1);
            sm_vt_base[(d0 + j * 4 + 3) * VT_STRIDE + b] = __high2half(vv1);
        }
        reinterpret_cast<uint4*>(sm_k_row + d0)[0] = k_out[0];
        reinterpret_cast<uint4*>(sm_k_row + d0)[1] = k_out[1];
    } else {
        const uint4* ks = reinterpret_cast<const uint4*>(cache.k_bf16 + row_off) + c * 2;
        const uint4* vs = reinterpret_cast<const uint4*>(cache.v_bf16 + row_off) + c * 2;
        reinterpret_cast<uint4*>(sm_k_row + d0)[0] = bf16x8_to_f16x8_clamped(__ldg(ks + 0));
        reinterpret_cast<uint4*>(sm_k_row + d0)[1] = bf16x8_to_f16x8_clamped(__ldg(ks + 1));
        uint4 v0 = bf16x8_to_f16x8_clamped(__ldg(vs + 0));
        uint4 v1 = bf16x8_to_f16x8_clamped(__ldg(vs + 1));
        const __half* vp0 = reinterpret_cast<const __half*>(&v0);
        const __half* vp1 = reinterpret_cast<const __half*>(&v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sm_vt_base[(d0 + j)     * VT_STRIDE + b] = vp0[j];
            sm_vt_base[(d0 + 8 + j) * VT_STRIDE + b] = vp1[j];
        }
    }
}

constexpr int kQsaSplitsT1 = 28; // Exact 4.0 waves on 14-SM Thor for dim3(28, 2) = 56 CTAs (0 extra VRAM vs B*8*14)!

__device__ __forceinline__ void qsa_ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// Fast 10.9 KiB SMEM Blackwell 256-Bit (ld_v8_u32) + ldmatrix.x4 / ldmatrix.x4.trans T == 1 GQA-8 Attention!
//   - Preloads Q into registers via ldmatrix_x2 (ZERO sm_q SMEM -> 10.9 KiB SMEM -> 6+ CTAs/SM!)
//   - Overlaps K and V 256-bit global loads, applies k_scale & v_scale in FP32 (higher precision & fewer ops!)
//   - Verified on Thor sm_110a: 0.361 ms -> 0.225 ms (1.60x faster, 0 spills, 100% static CUDA Graph safe!)
template <int SPLITS>
__device__ __forceinline__ void qsa_attn_t1_ldm_body(const __nv_bfloat16* q_gate,
                                                     const QsaLayerCache& cache,
                                                     const int32_t* topk_groups,
                                                     float* split_o,
                                                     float* split_ml,
                                                     int pos0, int sp, int kvh) {
    constexpr int kKS = 264;
    constexpr int kPS = 24;
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int total_causal  = pos0 + 1;
    const int n_comp_groups = total_causal >> 2;
    const bool is_sparse    = (n_comp_groups > kIdxTopBlocks);
    const int tail_start    = n_comp_groups << 2;
    const int tail_len      = total_causal - tail_start;
    const int n_attend      = is_sparse ? (kIdxBudget + tail_len) : total_causal;

    const int chunk = (n_attend + SPLITS - 1) / SPLITS;
    const int i_beg = sp * chunk;
    const int i_end = min(n_attend, i_beg + chunk);
    if (i_beg >= i_end) {
        if (tx < 8) {
            const int th = kvh * 8 + tx;
            split_ml[((size_t)th * SPLITS + sp) * 2 + 0] = -FLT_MAX;
            split_ml[((size_t)th * SPLITS + sp) * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ __half sm_kv[16][kKS]; // 8.4 KiB (reused: Q init -> K -> V)
    __shared__ float  sm_s[4][16][9]; // 2.25 KiB (padded to 9 -> zero bank conflicts!)
    __shared__ __half sm_p[8][kPS];   // 384 B
    __shared__ float  sm_ks[16], sm_vs[16];
    __shared__ float  sm_m[8], sm_l[8], sm_alpha[8];

    for (int idx = tx; idx < 8 * 128; idx += 128) {
        const int q  = idx >> 7;
        const int d2 = (idx & 127) * 2;
        const int qh = kvh * 8 + q;
        float2 qf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_gate + (size_t)qh * 512 + d2));
        qf.x = fminf(fmaxf(qf.x * 0.0625f, -65000.0f), 65000.0f);
        qf.y = fminf(fmaxf(qf.y * 0.0625f, -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(&sm_kv[q][d2]) = __float22half2_rn(qf);
    }
    if (tx < 8) { sm_m[tx] = -FLT_MAX; sm_l[tx] = 0.0f; }
    __syncthreads();

    uint32_t qb0[4], qb1[4];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int col = wid * 64 + ki * 16;
        ldmatrix_x2(qb0[ki], qb1[ki], &sm_kv[lane & 7][col + (((lane >> 3) & 1) * 8)]);
    }
    __syncthreads();

    float acc[4][4] = {{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f}};
    const int b_row = tx >> 3; // 0..15 (16 KV rows in parallel!)
    const int c_v8  = tx & 7;  // 0..7  -> 32 dims/lane = 256 dims exact!
    const int d0    = c_v8 * 32;
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);
    const bool is_fp8 = (cache.kv_dtype == KvDType::FP8);

    for (int i0 = i_beg; i0 < i_end; i0 += 16) {
        const int nb = min(16, i_end - i0);
        uint4* skv = reinterpret_cast<uint4*>(sm_kv[b_row] + d0);
        uint32_t kw[8], vw[8];
        uint4 vbf[4];
        if (b_row < nb) {
            const int i = i0 + b_row;
            int kv_pos;
            if (!is_sparse) kv_pos = i;
            else if (i < kIdxBudget) kv_pos = (topk_groups[i >> 2] << 2) + (i & 3);
            else kv_pos = tail_start + (i - kIdxBudget);
            const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256;
            if (is_fp8) {
                ld_v8_u32_coherent(cache.k_fp8 + row_off + d0, kw);
                ld_v8_u32_coherent(cache.v_fp8 + row_off + d0, vw);
                if (c_v8 == 0) {
                    sm_ks[b_row] = __half2float(cache.k_scale[(size_t)kv_pos * kQsaKVHeads + kvh]);
                    sm_vs[b_row] = __half2float(cache.v_scale[(size_t)kv_pos * kQsaKVHeads + kvh]);
                }
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint4 ko;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.x) : "h"((unsigned short)(kw[q*2+0] & 0xFFFFu)));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.y) : "h"((unsigned short)(kw[q*2+0] >> 16)));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.z) : "h"((unsigned short)(kw[q*2+1] & 0xFFFFu)));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.w) : "h"((unsigned short)(kw[q*2+1] >> 16)));
                    skv[q] = ko;
                }
            } else {
                const uint4* ks = reinterpret_cast<const uint4*>(cache.k_bf16 + row_off + d0);
                const uint4* vs = reinterpret_cast<const uint4*>(cache.v_bf16 + row_off + d0);
                if (c_v8 == 0) { sm_ks[b_row] = 1.0f; sm_vs[b_row] = 1.0f; }
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    skv[q] = bf16x8_to_f16x8_clamped(ks[q]);
                    vbf[q] = vs[q];
                }
            }
        } else {
            if (c_v8 == 0) { sm_ks[b_row] = 0.0f; sm_vs[b_row] = 0.0f; }
            skv[0] = z4; skv[1] = z4; skv[2] = z4; skv[3] = z4;
        }
        __syncthreads();

        float s_part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int col = wid * 64 + ki * 16;
            uint32_t a[4];
            ldmatrix_x4(a, &sm_kv[lane & 15][col + ((lane >> 4) * 8)]);
            mma_f16_m16n8k16(s_part, a, qb0[ki], qb1[ki]);
        }
        sm_s[wid][gid    ][tid * 2 + 0] = s_part[0];
        sm_s[wid][gid    ][tid * 2 + 1] = s_part[1];
        sm_s[wid][gid + 8][tid * 2 + 0] = s_part[2];
        sm_s[wid][gid + 8][tid * 2 + 1] = s_part[3];
        __syncthreads();

        if (b_row < nb) {
            if (is_fp8) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint4 vo;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.x) : "h"((unsigned short)(vw[q*2+0] & 0xFFFFu)));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.y) : "h"((unsigned short)(vw[q*2+0] >> 16)));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.z) : "h"((unsigned short)(vw[q*2+1] & 0xFFFFu)));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.w) : "h"((unsigned short)(vw[q*2+1] >> 16)));
                    skv[q] = vo;
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) skv[q] = bf16x8_to_f16x8_clamped(vbf[q]);
            }
        } else {
            skv[0] = z4; skv[1] = z4; skv[2] = z4; skv[3] = z4;
        }
        {
            const int qi = lane >> 4, kl = lane & 15, q = wid * 2 + qi;
            const uint32_t hm = qi ? 0xFFFF0000u : 0x0000FFFFu;
            float s = (kl < nb)
                ? (((sm_s[0][kl][q] + sm_s[1][kl][q]) + (sm_s[2][kl][q] + sm_s[3][kl][q])) * sm_ks[kl])
                : -FLT_MAX;
            float tm = s;
            tm = fmaxf(tm, __shfl_xor_sync(hm, tm, 8, 16));
            tm = fmaxf(tm, __shfl_xor_sync(hm, tm, 4, 16));
            tm = fmaxf(tm, __shfl_xor_sync(hm, tm, 2, 16));
            tm = fmaxf(tm, __shfl_xor_sync(hm, tm, 1, 16));
            float old_m = sm_m[q], new_m = fmaxf(old_m, tm);
            float al = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m);
            float p  = (kl < nb && new_m != -FLT_MAX) ? __expf(s - new_m) : 0.0f;
            float tl = p;
            tl += __shfl_xor_sync(hm, tl, 8, 16);
            tl += __shfl_xor_sync(hm, tl, 4, 16);
            tl += __shfl_xor_sync(hm, tl, 2, 16);
            tl += __shfl_xor_sync(hm, tl, 1, 16);
            sm_p[q][kl] = __float2half_rn(fminf(fmaxf(p * sm_vs[kl], -65000.0f), 65000.0f));
            if (kl == 0) { sm_alpha[q] = al; sm_l[q] = fmaf(sm_l[q], al, tl); sm_m[q] = new_m; }
        }
        __syncthreads();

        const float al0 = sm_alpha[tid * 2 + 0], al1 = sm_alpha[tid * 2 + 1];
#pragma unroll
        for (int dv_t = 0; dv_t < 4; ++dv_t) {
            acc[dv_t][0] *= al0; acc[dv_t][1] *= al1;
            acc[dv_t][2] *= al0; acc[dv_t][3] *= al1;
        }
        uint32_t pb0, pb1;
        ldmatrix_x2(pb0, pb1, &sm_p[lane & 7][((lane >> 3) & 1) * 8]);
        const int m_id  = lane >> 3;
        const int v_row = ((m_id >> 1) * 8) + (lane & 7);
#pragma unroll
        for (int dv_t = 0; dv_t < 4; ++dv_t) {
            const int v_col = wid * 64 + dv_t * 16 + ((m_id & 1) * 8);
            uint32_t va[4];
            qsa_ldmatrix_x4_trans(va, &sm_kv[v_row][v_col]);
            mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
        }
        __syncthreads();
    }

    const int th0 = kvh * 8 + tid * 2 + 0;
    const int th1 = th0 + 1;
    float* so0 = split_o + ((size_t)th0 * SPLITS + sp) * 256;
    float* so1 = split_o + ((size_t)th1 * SPLITS + sp) * 256;
#pragma unroll
    for (int dv_t = 0; dv_t < 4; ++dv_t) {
        const int dv0 = wid * 64 + dv_t * 16 + gid;
        const int dv1 = dv0 + 8;
        so0[dv0] = acc[dv_t][0];
        so1[dv0] = acc[dv_t][1];
        so0[dv1] = acc[dv_t][2];
        so1[dv1] = acc[dv_t][3];
    }
    if (tx < 8) {
        const int th = kvh * 8 + tx;
        split_ml[((size_t)th * SPLITS + sp) * 2 + 0] = sm_m[tx];
        split_ml[((size_t)th * SPLITS + sp) * 2 + 1] = sm_l[tx];
    }
}

// Ultra-Fast 128-Thread (4-Warp) Double-Buffered + Overlapped-Load + In-Register Softmax T == 1 GQA-8 Attention!
// - ONLY 2 barriers per 16-token tile (down from 4!)
// - 1-pass 256-bit ld_v8 K+V loads issued BEFORE PV so DRAM streams in parallel with PV MMA!
// - In-register 3-shuffle online softmax + warp-private sm_p[4] (zero sm_m/l/alpha, zero softmax CTA sync!)
// - Identical FP32 accumulation & parenthesization to qsa_attn_t1_ldm_body -> 100% lossless!
template <int SPLITS>
__device__ __forceinline__ void qsa_attn_t1_2w_body(const __nv_bfloat16* q_gate,
                                                    const QsaLayerCache& cache,
                                                    const int32_t* topk_groups,
                                                    float* split_o,
                                                    float* split_ml,
                                                    int pos0, int sp, int kvh) {
    constexpr int kKS = 264;
    constexpr int kPS = 24;
    const int tx   = threadIdx.x; // 0..127
    const int wid  = tx >> 5;     // 0..3
    const int lane = tx & 31;
    const int gid  = lane >> 2;   // 0..7
    const int tid  = lane & 3;    // 0..3

    const int total_causal  = pos0 + 1;
    const int n_comp_groups = total_causal >> 2;
    const bool is_sparse    = (n_comp_groups > kIdxTopBlocks);
    const int tail_start    = n_comp_groups << 2;
    const int tail_len      = total_causal - tail_start;
    const int n_attend      = is_sparse ? (kIdxBudget + tail_len) : total_causal;

    const int chunk = (n_attend + SPLITS - 1) / SPLITS;
    const int i_beg = sp * chunk;
    const int i_end = min(n_attend, i_beg + chunk);
    if (i_beg >= i_end) {
        if (tx < 8) {
            const int th = kvh * 8 + tx;
            split_ml[((size_t)th * SPLITS + sp) * 2 + 0] = -FLT_MAX;
            split_ml[((size_t)th * SPLITS + sp) * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ __half sm_k[16][kKS];     // 8.4 KiB (reused: Q preload -> K)
    __shared__ __half sm_v[2][16][kKS];  // 16.9 KiB (double-buffered V -> 2 barriers/tile!)
    __shared__ float  sm_s[4][16][9];    // 2.25 KiB (4-warp partial QK^T, padded to 9 -> 0 bank conflicts)
    __shared__ __half sm_p[4][8][kPS];   // 1.5 KiB (warp-private -> __syncwarp only!)
    __shared__ float  sm_ks[2][16], sm_vs[2][16];

    for (int idx = tx; idx < 8 * 128; idx += 128) {
        const int q  = idx >> 7;
        const int d2 = (idx & 127) * 2;
        const int qh = kvh * 8 + q;
        float2 qf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_gate + (size_t)qh * 512 + d2));
        qf.x = fminf(fmaxf(qf.x * 0.0625f, -65000.0f), 65000.0f);
        qf.y = fminf(fmaxf(qf.y * 0.0625f, -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(&sm_k[q][d2]) = __float22half2_rn(qf);
    }
    __syncthreads();

    uint32_t qb0[4], qb1[4];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int col = wid * 64 + ki * 16;
        ldmatrix_x2(qb0[ki], qb1[ki], &sm_k[lane & 7][col + (((lane >> 3) & 1) * 8)]);
    }
    __syncthreads();

    const int b_row = tx >> 3; // 0..15 (all 16 KV rows in 1 single pass!)
    const int c_v8  = tx & 7;  // 0..7 -> 32 dims/lane = 256 exact
    const int d0    = c_v8 * 32;
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);
    const bool is_fp8 = (cache.kv_dtype == KvDType::FP8);

    auto issue_tile_fp8 = [&](int base_i, int nb_t, uint32_t (&kw)[8], uint32_t (&vw)[8], float& ks_r, float& vs_r) {
        if (b_row < nb_t) {
            const int i = base_i + b_row;
            int kv_pos;
            if (!is_sparse) kv_pos = i;
            else if (i < kIdxBudget) kv_pos = (topk_groups[i >> 2] << 2) + (i & 3);
            else kv_pos = tail_start + (i - kIdxBudget);
            const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256;
            ld_v8_u32_coherent(cache.k_fp8 + row_off + d0, kw);
            ld_v8_u32_coherent(cache.v_fp8 + row_off + d0, vw);
            if (c_v8 == 0) {
                ks_r = __half2float(cache.k_scale[(size_t)kv_pos * kQsaKVHeads + kvh]);
                vs_r = __half2float(cache.v_scale[(size_t)kv_pos * kQsaKVHeads + kvh]);
            }
        } else {
            ks_r = 0.0f; vs_r = 0.0f;
        }
    };

    auto store_tile_fp8 = [&](int nb_t, int buf_idx, const uint32_t (&kw)[8], const uint32_t (&vw)[8], float ks_r, float vs_r) {
        uint4* sk = reinterpret_cast<uint4*>(sm_k[b_row] + d0);
        uint4* sv = reinterpret_cast<uint4*>(sm_v[buf_idx][b_row] + d0);
        if (c_v8 == 0) { sm_ks[buf_idx][b_row] = ks_r; sm_vs[buf_idx][b_row] = vs_r; }
        if (b_row < nb_t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 ko, vo;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.x) : "h"((unsigned short)(kw[q*2+0] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.y) : "h"((unsigned short)(kw[q*2+0] >> 16)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.z) : "h"((unsigned short)(kw[q*2+1] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.w) : "h"((unsigned short)(kw[q*2+1] >> 16)));
                sk[q] = ko;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.x) : "h"((unsigned short)(vw[q*2+0] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.y) : "h"((unsigned short)(vw[q*2+0] >> 16)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.z) : "h"((unsigned short)(vw[q*2+1] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.w) : "h"((unsigned short)(vw[q*2+1] >> 16)));
                sv[q] = vo;
            }
        } else {
            sk[0] = z4; sk[1] = z4; sk[2] = z4; sk[3] = z4;
            sv[0] = z4; sv[1] = z4; sv[2] = z4; sv[3] = z4;
        }
    };

    auto load_tile_bf16 = [&](int base_i, int nb_t, int buf_idx) {
        uint4* sk = reinterpret_cast<uint4*>(sm_k[b_row] + d0);
        uint4* sv = reinterpret_cast<uint4*>(sm_v[buf_idx][b_row] + d0);
        if (b_row < nb_t) {
            const int i = base_i + b_row;
            int kv_pos;
            if (!is_sparse) kv_pos = i;
            else if (i < kIdxBudget) kv_pos = (topk_groups[i >> 2] << 2) + (i & 3);
            else kv_pos = tail_start + (i - kIdxBudget);
            const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256;
            const uint4* ks = reinterpret_cast<const uint4*>(cache.k_bf16 + row_off + d0);
            const uint4* vs = reinterpret_cast<const uint4*>(cache.v_bf16 + row_off + d0);
            if (c_v8 == 0) { sm_ks[buf_idx][b_row] = 1.0f; sm_vs[buf_idx][b_row] = 1.0f; }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                sk[q] = bf16x8_to_f16x8_clamped(ks[q]);
                sv[q] = bf16x8_to_f16x8_clamped(vs[q]);
            }
        } else {
            if (c_v8 == 0) { sm_ks[buf_idx][b_row] = 0.0f; sm_vs[buf_idx][b_row] = 0.0f; }
            sk[0] = z4; sk[1] = z4; sk[2] = z4; sk[3] = z4;
            sv[0] = z4; sv[1] = z4; sv[2] = z4; sv[3] = z4;
        }
    };

    float acc[4][4] = {{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f}};
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

    // Prologue: load first 16-token tile
    {
        const int nb0 = min(16, i_end - i_beg);
        if (is_fp8) {
            uint32_t kw[8], vw[8]; float ks_r = 0.0f, vs_r = 0.0f;
            issue_tile_fp8(i_beg, nb0, kw, vw, ks_r, vs_r);
            store_tile_fp8(nb0, 0, kw, vw, ks_r, vs_r);
        } else {
            load_tile_bf16(i_beg, nb0, 0);
        }
    }
    __syncthreads();

    const int k0    = gid, k1 = gid + 8;
    const int q0    = tid * 2 + 0, q1 = tid * 2 + 1;
    const int m_id  = lane >> 3;
    const int v_row = ((m_id >> 1) * 8) + (lane & 7);

    int iter = 0;
    for (int i0 = i_beg; i0 < i_end; i0 += 16, ++iter) {
        const int cur = iter & 1;
        const int nxt = cur ^ 1;
        const int nb  = min(16, i_end - i0);

        float s_part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int col = wid * 64 + ki * 16;
            uint32_t a[4];
            ldmatrix_x4(a, &sm_k[lane & 15][col + ((lane >> 4) * 8)]);
            mma_f16_m16n8k16(s_part, a, qb0[ki], qb1[ki]);
        }
        sm_s[wid][k0][q0] = s_part[0];
        sm_s[wid][k0][q1] = s_part[1];
        sm_s[wid][k1][q0] = s_part[2];
        sm_s[wid][k1][q1] = s_part[3];
        __syncthreads(); // Barrier #1: sm_k FREE; sm_s READY!

        // Overlap NEXT tile's 256-bit DRAM loads WITH Softmax + PV MMA!
        const bool has_next = (i0 + 16 < i_end);
        const int nb_nxt = has_next ? min(16, i_end - (i0 + 16)) : 0;
        uint32_t kw_n[8], vw_n[8];
        float ks_n = 0.0f, vs_n = 0.0f;
        if (has_next && is_fp8) {
            issue_tile_fp8(i0 + 16, nb_nxt, kw_n, vw_n, ks_n, vs_n);
        }

        const float ks0 = sm_ks[cur][k0], ks1 = sm_ks[cur][k1];
        const float s00 = (k0 < nb) ? (((sm_s[0][k0][q0] + sm_s[1][k0][q0]) + (sm_s[2][k0][q0] + sm_s[3][k0][q0])) * ks0) : -FLT_MAX;
        const float s01 = (k0 < nb) ? (((sm_s[0][k0][q1] + sm_s[1][k0][q1]) + (sm_s[2][k0][q1] + sm_s[3][k0][q1])) * ks0) : -FLT_MAX;
        const float s10 = (k1 < nb) ? (((sm_s[0][k1][q0] + sm_s[1][k1][q0]) + (sm_s[2][k1][q0] + sm_s[3][k1][q0])) * ks1) : -FLT_MAX;
        const float s11 = (k1 < nb) ? (((sm_s[0][k1][q1] + sm_s[1][k1][q1]) + (sm_s[2][k1][q1] + sm_s[3][k1][q1])) * ks1) : -FLT_MAX;

        float tm0 = fmaxf(s00, s10), tm1 = fmaxf(s01, s11);
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 16));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 16));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 8));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 8));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 4));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 4));

        const float nm0 = fmaxf(m0, tm0), nm1 = fmaxf(m1, tm1);
        const float al0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - nm0);
        const float al1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - nm1);
        const float p00 = (k0 < nb && nm0 != -FLT_MAX) ? __expf(s00 - nm0) : 0.0f;
        const float p01 = (k0 < nb && nm1 != -FLT_MAX) ? __expf(s01 - nm1) : 0.0f;
        const float p10 = (k1 < nb && nm0 != -FLT_MAX) ? __expf(s10 - nm0) : 0.0f;
        const float p11 = (k1 < nb && nm1 != -FLT_MAX) ? __expf(s11 - nm1) : 0.0f;

        float tl0 = p00 + p10, tl1 = p01 + p11;
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 16);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 16);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 8);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 8);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 4);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 4);
        l0 = fmaf(l0, al0, tl0); m0 = nm0;
        l1 = fmaf(l1, al1, tl1); m1 = nm1;

        const float vs0 = sm_vs[cur][k0], vs1 = sm_vs[cur][k1];
        sm_p[wid][q0][k0] = __float2half_rn(fminf(fmaxf(p00 * vs0, -65000.0f), 65000.0f));
        sm_p[wid][q1][k0] = __float2half_rn(fminf(fmaxf(p01 * vs0, -65000.0f), 65000.0f));
        sm_p[wid][q0][k1] = __float2half_rn(fminf(fmaxf(p10 * vs1, -65000.0f), 65000.0f));
        sm_p[wid][q1][k1] = __float2half_rn(fminf(fmaxf(p11 * vs1, -65000.0f), 65000.0f));
        __syncwarp();

#pragma unroll
        for (int dv_t = 0; dv_t < 4; ++dv_t) {
            acc[dv_t][0] *= al0; acc[dv_t][1] *= al1;
            acc[dv_t][2] *= al0; acc[dv_t][3] *= al1;
        }
        uint32_t pb0, pb1;
        ldmatrix_x2(pb0, pb1, &sm_p[wid][lane & 7][((lane >> 3) & 1) * 8]);
#pragma unroll
        for (int dv_t = 0; dv_t < 4; ++dv_t) {
            const int v_col = wid * 64 + dv_t * 16 + ((m_id & 1) * 8);
            uint32_t va[4];
            qsa_ldmatrix_x4_trans(va, &sm_v[cur][v_row][v_col]);
            mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
        }

        if (has_next) {
            if (is_fp8) store_tile_fp8(nb_nxt, nxt, kw_n, vw_n, ks_n, vs_n);
            else        load_tile_bf16(i0 + 16, nb_nxt, nxt);
            __syncthreads(); // Barrier #2: next sm_k, sm_v[nxt] READY!
        }
    }

    const int th0 = kvh * 8 + q0;
    const int th1 = kvh * 8 + q1;
    float* so0 = split_o + ((size_t)th0 * SPLITS + sp) * 256;
    float* so1 = split_o + ((size_t)th1 * SPLITS + sp) * 256;
#pragma unroll
    for (int dv_t = 0; dv_t < 4; ++dv_t) {
        const int dv0 = wid * 64 + dv_t * 16 + gid;
        const int dv1 = dv0 + 8;
        so0[dv0] = acc[dv_t][0]; so1[dv0] = acc[dv_t][1];
        so0[dv1] = acc[dv_t][2]; so1[dv1] = acc[dv_t][3];
    }
    if (wid == 0 && gid == 0) {
        split_ml[((size_t)th0 * SPLITS + sp) * 2 + 0] = m0;
        split_ml[((size_t)th0 * SPLITS + sp) * 2 + 1] = l0;
        split_ml[((size_t)th1 * SPLITS + sp) * 2 + 0] = m1;
        split_ml[((size_t)th1 * SPLITS + sp) * 2 + 1] = l1;
    }
}

// Ultra-Fast 128-Thread (4-Warp) TILE_KV=32 + In-Register Softmax T == 1 GQA-8 Attention!
// - 32 KV tokens/tile -> HALVES barriers (1.5 vs 2.0/16 tok), HALVES softmax & acc rescaling, ~72 regs (5 CTAs/SM = 20 warps/SM)!
// - 100% FP32 accumulation & exact softmax matching qsa_attn_t1_ldm_body!
template <int SPLITS>
__device__ __forceinline__ void qsa_attn_t1_4w32_body(const __nv_bfloat16* q_gate,
                                                      const QsaLayerCache& cache,
                                                      const int32_t* topk_groups,
                                                      float* split_o,
                                                      float* split_ml,
                                                      int pos0, int sp, int kvh) {
    constexpr int kKS = 264;
    constexpr int kPS = 24;
    const int tx   = threadIdx.x; // 0..127
    const int wid  = tx >> 5;     // 0..3
    const int lane = tx & 31;
    const int gid  = lane >> 2;   // 0..7
    const int tid  = lane & 3;    // 0..3

    const int total_causal  = pos0 + 1;
    const int n_comp_groups = total_causal >> 2;
    const bool is_sparse    = (n_comp_groups > kIdxTopBlocks);
    const int tail_start    = n_comp_groups << 2;
    const int tail_len      = total_causal - tail_start;
    const int n_attend      = is_sparse ? (kIdxBudget + tail_len) : total_causal;

    const int chunk = (n_attend + SPLITS - 1) / SPLITS;
    const int i_beg = sp * chunk;
    const int i_end = min(n_attend, i_beg + chunk);
    if (i_beg >= i_end) {
        if (tx < 8) {
            const int th = kvh * 8 + tx;
            split_ml[((size_t)th * SPLITS + sp) * 2 + 0] = -FLT_MAX;
            split_ml[((size_t)th * SPLITS + sp) * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ __half sm_k[32][kKS];     // 16.9 KiB (reused: Q preload -> K)
    __shared__ __half sm_v[32][kKS];     // 16.9 KiB
    __shared__ float  sm_s[4][32][9];    // 4.5 KiB (4-warp partial QK^T, padded to 9 -> 0 bank conflicts)
    __shared__ __half sm_p[4][8][kPS];   // 1.5 KiB (warp-private -> __syncwarp only, reused across h=0/1!)
    __shared__ float  sm_ks[32], sm_vs[32];

    for (int idx = tx; idx < 8 * 128; idx += 128) {
        const int q  = idx >> 7;
        const int d2 = (idx & 127) * 2;
        const int qh = kvh * 8 + q;
        float2 qf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_gate + (size_t)qh * 512 + d2));
        qf.x = fminf(fmaxf(qf.x * 0.0625f, -65000.0f), 65000.0f);
        qf.y = fminf(fmaxf(qf.y * 0.0625f, -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(&sm_k[q][d2]) = __float22half2_rn(qf);
    }
    __syncthreads();

    uint32_t qb0[4], qb1[4];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int col = wid * 64 + ki * 16;
        ldmatrix_x2(qb0[ki], qb1[ki], &sm_k[lane & 7][col + (((lane >> 3) & 1) * 8)]);
    }
    __syncthreads();

    float acc[4][4] = {{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f}};
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

    const int b_row = tx >> 3; // 0..15
    const int c_v8  = tx & 7;  // 0..7 -> 32 dims/lane = 256 exact
    const int d0    = c_v8 * 32;
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);
    const bool is_fp8 = (cache.kv_dtype == KvDType::FP8);

    const int q0    = tid * 2 + 0, q1 = tid * 2 + 1;
    const int m_id  = lane >> 3;
    const int v_row = ((m_id >> 1) * 8) + (lane & 7);

    for (int i0 = i_beg; i0 < i_end; i0 += 32) {
        const int nb = min(32, i_end - i0);
        // Step 1: Load 32 KV tokens (2 passes x 16 rows) into sm_k[32] & sm_v[32]
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = h * 16 + b_row;
            uint4* sk = reinterpret_cast<uint4*>(sm_k[r] + d0);
            uint4* sv = reinterpret_cast<uint4*>(sm_v[r] + d0);
            if (r < nb) {
                const int i = i0 + r;
                int kv_pos;
                if (!is_sparse) kv_pos = i;
                else if (i < kIdxBudget) kv_pos = (topk_groups[i >> 2] << 2) + (i & 3);
                else kv_pos = tail_start + (i - kIdxBudget);
                const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256;
                if (is_fp8) {
                    uint32_t kw[8], vw[8];
                    ld_v8_u32_coherent(cache.k_fp8 + row_off + d0, kw);
                    ld_v8_u32_coherent(cache.v_fp8 + row_off + d0, vw);
                    if (c_v8 == 0) {
                        sm_ks[r] = __half2float(cache.k_scale[(size_t)kv_pos * kQsaKVHeads + kvh]);
                        sm_vs[r] = __half2float(cache.v_scale[(size_t)kv_pos * kQsaKVHeads + kvh]);
                    }
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 ko, vo;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.x) : "h"((unsigned short)(kw[q*2+0] & 0xFFFFu)));
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.y) : "h"((unsigned short)(kw[q*2+0] >> 16)));
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.z) : "h"((unsigned short)(kw[q*2+1] & 0xFFFFu)));
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ko.w) : "h"((unsigned short)(kw[q*2+1] >> 16)));
                        sk[q] = ko;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.x) : "h"((unsigned short)(vw[q*2+0] & 0xFFFFu)));
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.y) : "h"((unsigned short)(vw[q*2+0] >> 16)));
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.z) : "h"((unsigned short)(vw[q*2+1] & 0xFFFFu)));
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vo.w) : "h"((unsigned short)(vw[q*2+1] >> 16)));
                        sv[q] = vo;
                    }
                } else {
                    const uint4* ks = reinterpret_cast<const uint4*>(cache.k_bf16 + row_off + d0);
                    const uint4* vs = reinterpret_cast<const uint4*>(cache.v_bf16 + row_off + d0);
                    if (c_v8 == 0) { sm_ks[r] = 1.0f; sm_vs[r] = 1.0f; }
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        sk[q] = bf16x8_to_f16x8_clamped(ks[q]);
                        sv[q] = bf16x8_to_f16x8_clamped(vs[q]);
                    }
                }
            } else {
                if (c_v8 == 0) { sm_ks[r] = 0.0f; sm_vs[r] = 0.0f; }
                sk[0] = z4; sk[1] = z4; sk[2] = z4; sk[3] = z4;
                sv[0] = z4; sv[1] = z4; sv[2] = z4; sv[3] = z4;
            }
        }
        __syncthreads(); // Barrier #1: 32 rows of K & V ready!

        // Step 2: QK^T for both 16-token halves
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float s_part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int col = wid * 64 + ki * 16;
                uint32_t a[4];
                ldmatrix_x4(a, &sm_k[h * 16 + (lane & 15)][col + ((lane >> 4) * 8)]);
                mma_f16_m16n8k16(s_part, a, qb0[ki], qb1[ki]);
            }
            const int r0 = h * 16 + gid;
            sm_s[wid][r0    ][q0] = s_part[0];
            sm_s[wid][r0    ][q1] = s_part[1];
            sm_s[wid][r0 + 8][q0] = s_part[2];
            sm_s[wid][r0 + 8][q1] = s_part[3];
        }
        __syncthreads(); // Barrier #2: sm_s ready!

        // Step 3: Two serial 16-token BIT-EXACT online softmax + PV updates (h=0, h=1)
        // matching 16-token baseline rounding order 100%, with warp-uniform bit-exact rescale skip!
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int base_r = h * 16;
            if (base_r >= nb) break;
            const int k0 = base_r + gid;
            const int k1 = base_r + gid + 8;
            const float ks0 = sm_ks[k0], ks1 = sm_ks[k1];
            const float s00 = (k0 < nb) ? (((sm_s[0][k0][q0] + sm_s[1][k0][q0]) + (sm_s[2][k0][q0] + sm_s[3][k0][q0])) * ks0) : -FLT_MAX;
            const float s01 = (k0 < nb) ? (((sm_s[0][k0][q1] + sm_s[1][k0][q1]) + (sm_s[2][k0][q1] + sm_s[3][k0][q1])) * ks0) : -FLT_MAX;
            const float s10 = (k1 < nb) ? (((sm_s[0][k1][q0] + sm_s[1][k1][q0]) + (sm_s[2][k1][q0] + sm_s[3][k1][q0])) * ks1) : -FLT_MAX;
            const float s11 = (k1 < nb) ? (((sm_s[0][k1][q1] + sm_s[1][k1][q1]) + (sm_s[2][k1][q1] + sm_s[3][k1][q1])) * ks1) : -FLT_MAX;

            float tm0 = fmaxf(s00, s10), tm1 = fmaxf(s01, s11);
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 16));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 16));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 8));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 8));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 4));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 4));

            const float old_m0 = m0, old_m1 = m1;
            const float nm0 = fmaxf(old_m0, tm0), nm1 = fmaxf(old_m1, tm1);
            const float al0 = (old_m0 == -FLT_MAX) ? 0.0f : ((nm0 == old_m0) ? 1.0f : __expf(old_m0 - nm0));
            const float al1 = (old_m1 == -FLT_MAX) ? 0.0f : ((nm1 == old_m1) ? 1.0f : __expf(old_m1 - nm1));
            const float p00 = (k0 < nb && nm0 != -FLT_MAX) ? __expf(s00 - nm0) : 0.0f;
            const float p01 = (k0 < nb && nm1 != -FLT_MAX) ? __expf(s01 - nm1) : 0.0f;
            const float p10 = (k1 < nb && nm0 != -FLT_MAX) ? __expf(s10 - nm0) : 0.0f;
            const float p11 = (k1 < nb && nm1 != -FLT_MAX) ? __expf(s11 - nm1) : 0.0f;

            float tl0 = p00 + p10, tl1 = p01 + p11;
            tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 16);
            tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 16);
            tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 8);
            tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 8);
            tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 4);
            tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 4);
            l0 = fmaf(l0, al0, tl0); m0 = nm0;
            l1 = fmaf(l1, al1, tl1); m1 = nm1;

            const float vs0 = sm_vs[k0], vs1 = sm_vs[k1];
            sm_p[wid][q0][gid    ] = __float2half_rn(fminf(fmaxf(p00 * vs0, -65000.0f), 65000.0f));
            sm_p[wid][q1][gid    ] = __float2half_rn(fminf(fmaxf(p01 * vs0, -65000.0f), 65000.0f));
            sm_p[wid][q0][gid + 8] = __float2half_rn(fminf(fmaxf(p10 * vs1, -65000.0f), 65000.0f));
            sm_p[wid][q1][gid + 8] = __float2half_rn(fminf(fmaxf(p11 * vs1, -65000.0f), 65000.0f));
            __syncwarp();

            // Bit-exact warp-uniform rescale skip: when nm == old_m for all lanes, al == 1.0f exact!
            if (__any_sync(0xFFFFFFFFu, nm0 != old_m0 || nm1 != old_m1)) {
#pragma unroll
                for (int dv_t = 0; dv_t < 4; ++dv_t) {
                    acc[dv_t][0] *= al0; acc[dv_t][1] *= al1;
                    acc[dv_t][2] *= al0; acc[dv_t][3] *= al1;
                }
            }
            uint32_t pb0, pb1;
            ldmatrix_x2(pb0, pb1, &sm_p[wid][lane & 7][((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int dv_t = 0; dv_t < 4; ++dv_t) {
                const int v_col = wid * 64 + dv_t * 16 + ((m_id & 1) * 8);
                uint32_t va[4];
                qsa_ldmatrix_x4_trans(va, &sm_v[base_r + v_row][v_col]);
                mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
            }
        }
        if (i0 + 32 < i_end) __syncthreads(); // Barrier #3: sm_k/sm_v free for next 32-token tile!
    }

    const int th0 = kvh * 8 + q0;
    const int th1 = kvh * 8 + q1;
    float* so0 = split_o + ((size_t)th0 * SPLITS + sp) * 256;
    float* so1 = split_o + ((size_t)th1 * SPLITS + sp) * 256;
#pragma unroll
    for (int dv_t = 0; dv_t < 4; ++dv_t) {
        const int dv0 = wid * 64 + dv_t * 16 + gid;
        const int dv1 = dv0 + 8;
        so0[dv0] = acc[dv_t][0]; so1[dv0] = acc[dv_t][1];
        so0[dv1] = acc[dv_t][2]; so1[dv1] = acc[dv_t][3];
    }
    if (wid == 0 && gid == 0) {
        split_ml[((size_t)th0 * SPLITS + sp) * 2 + 0] = m0;
        split_ml[((size_t)th0 * SPLITS + sp) * 2 + 1] = l0;
        split_ml[((size_t)th1 * SPLITS + sp) * 2 + 0] = m1;
        split_ml[((size_t)th1 * SPLITS + sp) * 2 + 1] = l1;
    }
}

__global__ void __launch_bounds__(128, 5)
k_qsa_attn_t1_4w32_split1(const __nv_bfloat16* q_gate,
                          const QsaLayerCache cache,
                          const int32_t* topk_groups,
                          float* split_o,
                          float* split_ml,
                          int pos_start,
                          const int32_t* d_pos_start) {
    const int pos0 = d_pos_start ? *d_pos_start : pos_start;
    pdl_wait();
    qsa_attn_t1_4w32_body<kQsaSplitsT1>(q_gate, cache, topk_groups, split_o, split_ml, pos0, blockIdx.x, blockIdx.y);
}

__global__ void __launch_bounds__(128, 4)
k_qsa_attn_t1_2w_split1(const __nv_bfloat16* q_gate,
                        const QsaLayerCache cache,
                        const int32_t* topk_groups,
                        float* split_o,
                        float* split_ml,
                        int pos_start,
                        const int32_t* d_pos_start) {
    const int pos0 = d_pos_start ? *d_pos_start : pos_start;
    pdl_wait();
    qsa_attn_t1_2w_body<kQsaSplitsT1>(q_gate, cache, topk_groups, split_o, split_ml, pos0, blockIdx.x, blockIdx.y);
}

__global__ void __launch_bounds__(128, 6)
k_qsa_attn_t1_mma_split1(const __nv_bfloat16* q_gate,  // [1, 16, 512]
                         const QsaLayerCache cache,
                         const int32_t* topk_groups,   // [1, 512]
                         float* split_o,               // [16, kQsaSplitsT1, 256]
                         float* split_ml,              // [16, kQsaSplitsT1, 2]
                         int pos_start,
                         const int32_t* d_pos_start) {
    const int pos0 = d_pos_start ? *d_pos_start : pos_start;
    pdl_wait();
    qsa_attn_t1_ldm_body<kQsaSplitsT1>(q_gate, cache, topk_groups, split_o, split_ml, pos0, blockIdx.x, blockIdx.y);
}

// Build exact 8-token sparse block union in 1 CTA (64 KiB dynamic SMEM, ZERO host sync, 100% static graph safe!)
// If ALL T tokens are dense ((pos0 + T) >> 2 <= 512), writes *union_cnt = 0 immediately!
constexpr int kSmallUnionHash = 8192;
constexpr int kSmallUnionMask = kSmallUnionHash - 1;

// Deterministic in-place ascending Bitonic Sort on N (power-of-2, N <= 8192) uint32_t entries by 512 threads.
__device__ __forceinline__ void bitonic_sort_u32_512(uint32_t* sm_arr, int N) {
    const int tx = threadIdx.x;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tx; i < N; i += 512) {
                int ixj = i ^ j;
                if (ixj > i) {
                    uint32_t a = sm_arr[i];
                    uint32_t b = sm_arr[ixj];
                    bool asc = ((i & k) == 0);
                    if ((a > b) == asc) {
                        sm_arr[i]   = b;
                        sm_arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void k_qsa_build_union_smallt(const int32_t* __restrict__ topk_groups, // [T, 512]
                                         int32_t* __restrict__ union_blocks,      // [4096]
                                         uint8_t* __restrict__ union_masks,       // [4096]
                                         int32_t* __restrict__ union_cnt,         // [1] (0 = all dense)
                                         int pos_start,
                                         int T,
                                         const int32_t* __restrict__ d_pos_start) {
    const int pos0 = d_pos_start ? *d_pos_start : pos_start;
    if (((pos0 + T) >> 2) <= kIdxTopBlocks) {
        if (threadIdx.x == 0) *union_cnt = 0;
        return;
    }

    extern __shared__ uint32_t sm_u32[];
    int32_t*  sm_keys  = reinterpret_cast<int32_t*>(sm_u32);                  // 32 KiB
    uint32_t* sm_masks = sm_u32 + kSmallUnionHash;                            // 32 KiB
    __shared__ int32_t sm_cnt;

    for (int s = threadIdx.x; s < kSmallUnionHash; s += 512) {
        sm_keys[s]  = -1;
        sm_masks[s] = 0u;
    }
    if (threadIdx.x == 0) sm_cnt = 0;
    __syncthreads();

    const int k = threadIdx.x; // 0..511
    for (int t = 0; t < T; ++t) {
        const int n_comp_t = (pos0 + t + 1) >> 2;
        int32_t blk = -1;
        if (n_comp_t <= kIdxTopBlocks) {
            if (k < n_comp_t) blk = k;
        } else {
            blk = __ldg(topk_groups + (size_t)t * kIdxTopBlocks + k);
        }
        if (blk >= 0) {
            const uint32_t bit = 1u << t;
            uint32_t slot = ((uint32_t)blk * 2654435761u) & kSmallUnionMask;
            for (int probe = 0; probe < kSmallUnionHash; ++probe) {
                int32_t prev = atomicCAS(&sm_keys[slot], -1, blk);
                if (prev == -1 || prev == blk) {
                    atomicOr(&sm_masks[slot], bit);
                    break;
                }
                slot = (slot + 1u) & kSmallUnionMask;
            }
        }
    }
    __syncthreads();

    // Compact (key << 13 | slot) then sort into exact ascending block order (100% deterministic + sequential KV reads!)
    uint32_t* tmp_packed = reinterpret_cast<uint32_t*>(union_blocks);
    for (int s = threadIdx.x; s < kSmallUnionHash; s += 512) {
        int32_t key = sm_keys[s];
        if (key != -1) {
            int p = atomicAdd(&sm_cnt, 1);
            tmp_packed[p] = ((uint32_t)key << 13) | (uint32_t)s;
        }
    }
    __syncthreads();

    const int U = sm_cnt;
    if (U > 0) {
        int N = 1;
        while (N < U) N <<= 1;
        uint32_t* sm_sort = sm_u32; // reuse sm_keys (32 KiB = 8192 uint32 >= N)
        for (int i = threadIdx.x; i < N; i += 512) {
            sm_sort[i] = (i < U) ? tmp_packed[i] : 0xFFFFFFFFu;
        }
        __syncthreads();
        if (N > 1) bitonic_sort_u32_512(sm_sort, N);
        for (int i = threadIdx.x; i < U; i += 512) {
            uint32_t packed = sm_sort[i];
            union_blocks[i] = (int32_t)(packed >> 13);
            union_masks[i]  = (uint8_t)(sm_masks[packed & kSmallUnionMask] & 0xFFu);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *union_cnt = U;
}

// Shared-KV Split-14 8-Warp Tensor Core FlashAttention for T = 2..8 (Verify / Batched Verify)!
//   - Grid = (14, 2) = 28 CTAs (exact 1.0 wave of 2 CTAs/SM on 14-SM Thor!)
//   - Block = 256 (8 warps: warp wid owns token t = wid across all 8 Q heads!)
//   - TILE_KV=32 + kKS=264 (+8 half stride padding eliminates 8-way SMEM bank conflicts -> 2.38x faster!)
//   - ZERO split-K barriers, ZERO serial softmax: 100% in-register warp-shuffle online softmax!
//   - Only 2 __syncthreads() per 32 KV tokens!
__global__ void __launch_bounds__(256, 2)
k_qsa_attn_sharedkv_mma_split1(const __nv_bfloat16* __restrict__ q_gate,   // [T, 16, 512]
                               const QsaLayerCache cache,
                               const int32_t* __restrict__ union_blocks,   // [U]
                               const uint8_t* __restrict__ union_masks,    // [U]
                               const int32_t* __restrict__ union_cnt,      // [1] (0 = all dense)
                               float* __restrict__ split_o,                // [T*16, 14, 256]
                               float* __restrict__ split_ml,               // [T*16, 14, 2]
                               int pos_start,
                               int T,
                               const int32_t* __restrict__ d_pos_start) {
    constexpr int kTile = 32;
    constexpr int kKS   = 264; // +8 pad -> 528B = 4 mod 32 banks -> ZERO 8-way SMEM bank conflicts!
    constexpr int kVtS  = 34;  // +2 pad -> 68B = 17 banks (gcd(17,32)=1 -> 0 read conflicts!)
    const int pos0 = d_pos_start ? *d_pos_start : pos_start;
    const int sp   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int wid  = threadIdx.x >> 5; // 0..7 -> token t!
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;        // 0..7
    const int tid  = lane & 3;         // 0..3

    const int U         = *union_cnt;
    const bool is_dense = (U == 0);
    const int base_tail = (pos0 + 1) & ~3;
    const int end_pos   = pos0 + T - 1;
    const int n_tail    = end_pos - base_tail + 1;
    const int u4        = U << 2;
    const int n_kv      = is_dense ? (pos0 + T) : (u4 + n_tail);

    const int chunk = (n_kv + kQsaSplits - 1) / kQsaSplits;
    const int i_beg = sp * chunk;
    const int i_end = min(n_kv, i_beg + chunk);

    if (i_beg >= i_end) {
        if (wid < T && lane < 8) {
            const int th = wid * kQsaQHeads + kvh * 8 + lane;
            split_ml[((size_t)th * kQsaSplits + sp) * 2 + 0] = -FLT_MAX;
            split_ml[((size_t)th * kQsaSplits + sp) * 2 + 1] = 0.0f;
        }
        return;
    }

    extern __shared__ __half sm_dyn[];
    // Layout: sm_q[8][8][264] (33 KiB) | sm_k[32][264] (16.5 KiB) | sm_vt[256][34] (17 KiB) | sm_p[8][8][34] (4.25 KiB) = 70.75 KiB!
    __half* sm_q  = sm_dyn;
    __half* sm_k  = sm_q  + 8 * 8 * kKS;
    __half* sm_vt = sm_k  + kTile * kKS;
    __half* sm_p  = sm_vt + 256 * kVtS;
    __shared__ uint8_t sm_mask[kTile];

    // Load Q[0..T-1, 0..7, 0..255] pre-scaled by 1/sqrt(256)=0.0625 into sm_q
    for (int idx = threadIdx.x; idx < T * 8 * 128; idx += 256) {
        int t  = idx >> 10;
        int q  = (idx >> 7) & 7;
        int d2 = (idx & 127) * 2;
        int qh = kvh * 8 + q;
        const __nv_bfloat162 q2 = *reinterpret_cast<const __nv_bfloat162*>(
            q_gate + ((size_t)t * kQsaQHeads + qh) * 512 + d2);
        float2 qf = __bfloat1622float2(q2);
        qf.x = fminf(fmaxf(qf.x * 0.0625f, -65000.0f), 65000.0f);
        qf.y = fminf(fmaxf(qf.y * 0.0625f, -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(sm_q + ((t * 8 + q) * kKS) + d2) = __float22half2_rn(qf);
    }
    __syncthreads();

    // Per-warp (token t = wid) online softmax state & Dv=256 output accumulators (64 FP32 regs!)
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;
    float acc[16][4];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = 0.0f;
    }

    const int b_ld = threadIdx.x >> 4; // 0..15 -> 16 KV rows per pass x 2 = 32 KV rows!
    const int c_u4 = threadIdx.x & 15; // 0..15 -> d0 = c_u4 * 16
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const __half z_h = __float2half(0.0f);
    const __half* my_q = sm_q + wid * (8 * kKS);
    __half*       my_p = sm_p + wid * (8 * kVtS);
    const uint8_t t_bit = (uint8_t)(1u << wid);

    for (int i0 = i_beg; i0 < i_end; i0 += kTile) {
        const int nb = min(kTile, i_end - i0);
        // 1) All 256 threads cooperatively load 32 KV vectors ONCE via 128-bit uint4!
#pragma unroll
        for (int b0 = 0; b0 < kTile; b0 += 16) {
            const int b = b0 + b_ld;
            if (b < nb) {
                const int i = i0 + b;
                int kv_pos;
                uint8_t mask;
                if (is_dense) {
                    kv_pos = i;
                    int first_t = max(0, kv_pos - pos0);
                    mask = (first_t < T) ? (uint8_t)(((1u << T) - 1u) & ~((1u << first_t) - 1u)) : 0u;
                } else if (i < u4) {
                    const int blk = __ldg(union_blocks + (i >> 2));
                    kv_pos = (blk << 2) + (i & 3);
                    mask   = __ldg(union_masks + (i >> 2));
                } else {
                    kv_pos = base_tail + (i - u4);
                    uint8_t mm = 0u;
#pragma unroll
                    for (int tt = 0; tt < 8; ++tt) {
                        if (tt < T) {
                            int p = pos0 + tt;
                            if (kv_pos >= ((p + 1) & ~3) && kv_pos <= p) mm |= (uint8_t)(1u << tt);
                        }
                    }
                    mask = mm;
                }
                if (c_u4 == 0) sm_mask[b] = mask;
                qsa_load_kv16_to_smem<kVtS>(cache, kv_pos, kvh, b, c_u4, sm_k + b * kKS, sm_vt);
            } else {
                if (c_u4 == 0) sm_mask[b] = 0u;
                reinterpret_cast<uint4*>(sm_k + b * kKS + c_u4 * 16)[0] = z4;
                reinterpret_cast<uint4*>(sm_k + b * kKS + c_u4 * 16)[1] = z4;
#pragma unroll
                for (int j = 0; j < 16; ++j) sm_vt[(c_u4 * 16 + j) * kVtS + b] = z_h;
            }
        }
        __syncthreads();

        // 2) Each warp wid (= token t) independently runs QK^T (2x16 KV tiles reusing my_q) + Softmax + PV!
        if (wid < T) {
            const bool ok0 = (gid < nb) && ((sm_mask[gid] & t_bit) != 0u);
            const bool ok1 = ((gid + 8) < nb) && ((sm_mask[gid + 8] & t_bit) != 0u);
            const bool ok2 = ((gid + 16) < nb) && ((sm_mask[gid + 16] & t_bit) != 0u);
            const bool ok3 = ((gid + 24) < nb) && ((sm_mask[gid + 24] & t_bit) != 0u);
            const uint32_t any_ok = __ballot_sync(0xFFFFFFFFu, ok0 || ok1 || ok2 || ok3);
            if (any_ok != 0u) {
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    const int c0 = ki * 16 + tid * 2;
                    const int c8 = c0 + 8;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_q + gid * kKS + c0);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_q + gid * kKS + c8);
                    uint32_t a[4] = {
                        *reinterpret_cast<const uint32_t*>(sm_k + gid * kKS + c0),
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 8) * kKS + c0),
                        *reinterpret_cast<const uint32_t*>(sm_k + gid * kKS + c8),
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 8) * kKS + c8)
                    };
                    mma_f16_m16n8k16(s0, a, b0, b1);
                    uint32_t a2[4] = {
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 16) * kKS + c0),
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 24) * kKS + c0),
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 16) * kKS + c8),
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 24) * kKS + c8)
                    };
                    mma_f16_m16n8k16(s1, a2, b0, b1);
                }
                if (!ok0) { s0[0] = -FLT_MAX; s0[1] = -FLT_MAX; }
                if (!ok1) { s0[2] = -FLT_MAX; s0[3] = -FLT_MAX; }
                if (!ok2) { s1[0] = -FLT_MAX; s1[1] = -FLT_MAX; }
                if (!ok3) { s1[2] = -FLT_MAX; s1[3] = -FLT_MAX; }

                // In-register warp-shuffle max across all 32 KV rows (gid=0..7 x 4)
                float tm0 = fmaxf(fmaxf(s0[0], s0[2]), fmaxf(s1[0], s1[2]));
                float tm1 = fmaxf(fmaxf(s0[1], s0[3]), fmaxf(s1[1], s1[3]));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 16));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 8));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 4));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 16));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 8));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 4));

                const float new_m0 = fmaxf(m0, tm0);
                const float new_m1 = fmaxf(m1, tm1);
                const float al0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - new_m0);
                const float al1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - new_m1);

                const float p00 = (ok0 && new_m0 != -FLT_MAX) ? __expf(s0[0] - new_m0) : 0.0f;
                const float p01 = (ok0 && new_m1 != -FLT_MAX) ? __expf(s0[1] - new_m1) : 0.0f;
                const float p02 = (ok1 && new_m0 != -FLT_MAX) ? __expf(s0[2] - new_m0) : 0.0f;
                const float p03 = (ok1 && new_m1 != -FLT_MAX) ? __expf(s0[3] - new_m1) : 0.0f;
                const float p10 = (ok2 && new_m0 != -FLT_MAX) ? __expf(s1[0] - new_m0) : 0.0f;
                const float p11 = (ok2 && new_m1 != -FLT_MAX) ? __expf(s1[1] - new_m1) : 0.0f;
                const float p12 = (ok3 && new_m0 != -FLT_MAX) ? __expf(s1[2] - new_m0) : 0.0f;
                const float p13 = (ok3 && new_m1 != -FLT_MAX) ? __expf(s1[3] - new_m1) : 0.0f;

                float tl0 = (p00 + p02) + (p10 + p12);
                float tl1 = (p01 + p03) + (p11 + p13);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 16);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 8);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 4);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 16);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 8);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 4);

                l0 = fmaf(l0, al0, tl0); m0 = new_m0;
                l1 = fmaf(l1, al1, tl1); m1 = new_m1;

                my_p[(tid * 2 + 0) * kVtS + gid     ] = __float2half_rn(p00);
                my_p[(tid * 2 + 1) * kVtS + gid     ] = __float2half_rn(p01);
                my_p[(tid * 2 + 0) * kVtS + gid + 8 ] = __float2half_rn(p02);
                my_p[(tid * 2 + 1) * kVtS + gid + 8 ] = __float2half_rn(p03);
                my_p[(tid * 2 + 0) * kVtS + gid + 16] = __float2half_rn(p10);
                my_p[(tid * 2 + 1) * kVtS + gid + 16] = __float2half_rn(p11);
                my_p[(tid * 2 + 0) * kVtS + gid + 24] = __float2half_rn(p12);
                my_p[(tid * 2 + 1) * kVtS + gid + 24] = __float2half_rn(p13);
                __syncwarp(0xFFFFFFFFu);

#pragma unroll
                for (int dv_t = 0; dv_t < 16; ++dv_t) {
                    acc[dv_t][0] *= al0; acc[dv_t][1] *= al1;
                    acc[dv_t][2] *= al0; acc[dv_t][3] *= al1;
                }
#pragma unroll
                for (int kb = 0; kb < kTile; kb += 16) {
                    const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(my_p + gid * kVtS + kb + tid * 2 + 0);
                    const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(my_p + gid * kVtS + kb + tid * 2 + 8);
#pragma unroll
                    for (int dv_t = 0; dv_t < 16; ++dv_t) {
                        const int dv0 = dv_t * 16 + gid;
                        const int dv1 = dv0 + 8;
                        uint32_t va[4] = {
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv0 * kVtS + kb + tid * 2 + 0),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv1 * kVtS + kb + tid * 2 + 0),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv0 * kVtS + kb + tid * 2 + 8),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv1 * kVtS + kb + tid * 2 + 8)
                        };
                        mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wid < T) {
        const int th0 = wid * kQsaQHeads + kvh * 8 + tid * 2 + 0;
        const int th1 = th0 + 1;
        float* so0 = split_o + ((size_t)th0 * kQsaSplits + sp) * 256;
        float* so1 = split_o + ((size_t)th1 * kQsaSplits + sp) * 256;
#pragma unroll
        for (int dv_t = 0; dv_t < 16; ++dv_t) {
            const int dv0 = dv_t * 16 + gid;
            const int dv1 = dv0 + 8;
            so0[dv0] = acc[dv_t][0];
            so1[dv0] = acc[dv_t][1];
            so0[dv1] = acc[dv_t][2];
            so1[dv1] = acc[dv_t][3];
        }
        if (gid == 0) {
            split_ml[((size_t)th0 * kQsaSplits + sp) * 2 + 0] = m0;
            split_ml[((size_t)th0 * kQsaSplits + sp) * 2 + 1] = l0;
            split_ml[((size_t)th1 * kQsaSplits + sp) * 2 + 0] = m1;
            split_ml[((size_t)th1 * kQsaSplits + sp) * 2 + 1] = l1;
        }
    }
}

template <int SPLITS = kQsaSplits>
__global__ void k_qsa_attn_split2(const __nv_bfloat16* q_gate,
                                  const float* split_o,
                                  const float* split_ml,
                                  __nv_bfloat16* attn_out) {
    const int th = blockIdx.x;
    const int d  = threadIdx.x;
    pdl_wait();

    // Compute gm, exp weights sm_w[sp], and gl ONCE per CTA in warp 0 (256x fewer __expf calls!)
    __shared__ float sm_w[SPLITS];
    __shared__ float sm_inv_gl;
    if (d < 32) {
        const float m = (d < SPLITS) ? split_ml[((size_t)th * SPLITS + d) * 2 + 0] : -FLT_MAX;
        const float l = (d < SPLITS) ? split_ml[((size_t)th * SPLITS + d) * 2 + 1] : 0.0f;
        float gm = m;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
        }
        const float w = (d < SPLITS && l > 0.0f) ? __expf(m - gm) : 0.0f;
        if (d < SPLITS) sm_w[d] = w;
        float gl = warp_reduce_sum(l * w);
        if (d == 0) sm_inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    const float* base_o = split_o + (size_t)th * SPLITS * 256 + d;
    float ga = 0.0f;
#pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        const float w = sm_w[sp];
        if (w > 0.0f) ga = fmaf(base_o[(size_t)sp * 256], w, ga);
    }
    const __nv_bfloat16* q_ptr = q_gate + (size_t)th * 512;
    const float gate = sigmoid_f32(bf16_to_f32(q_ptr[256 + d]));
    attn_out[(size_t)th * 256 + d] = f32_to_bf16((ga * sm_inv_gl) * gate);
}

void run_qsa_smallt_attn(const __nv_bfloat16* q_gate,
                         const QsaLayerCache& cache,
                         const int32_t* topk_groups,
                         void* scratch_union_buf,
                         float* split_o,
                         float* split_ml,
                         __nv_bfloat16* attn_out,
                         int pos_start,
                         int T,
                         cudaStream_t stream,
                         const int32_t* d_pos_start) {
    if (T == 1) {
        static const int use_2w = []() {
            const char* e = std::getenv("PICO_QSA_2W");
            return e ? std::atoi(e) : 1;
        }();
        static const int use_t32 = []() {
            const char* e = std::getenv("PICO_QSA_T32");
            return e ? std::atoi(e) : 0;
        }();
        if (use_t32) {
            k_qsa_attn_t1_4w32_split1<<<dim3(kQsaSplitsT1, kQsaKVHeads), 128, 0, stream>>>(
                q_gate, cache, topk_groups, split_o, split_ml, pos_start, d_pos_start);
        } else if (use_2w) {
            k_qsa_attn_t1_2w_split1<<<dim3(kQsaSplitsT1, kQsaKVHeads), 128, 0, stream>>>(
                q_gate, cache, topk_groups, split_o, split_ml, pos_start, d_pos_start);
        } else {
            k_qsa_attn_t1_mma_split1<<<dim3(kQsaSplitsT1, kQsaKVHeads), 128, 0, stream>>>(
                q_gate, cache, topk_groups, split_o, split_ml, pos_start, d_pos_start);
        }
        k_qsa_attn_split2<kQsaSplitsT1><<<kQsaQHeads, 256, 0, stream>>>(q_gate, split_o, split_ml, attn_out);
        return;
    }

    constexpr int kBuildSmem = kSmallUnionHash * (int)(sizeof(int32_t) + sizeof(uint32_t)); // 64 KiB
    constexpr int kAttnSmem  = (8 * 8 * 264 + 32 * 264 + 256 * 34 + 8 * 8 * 34) * (int)sizeof(__half); // 72,448 B
    static bool attr_set = false;
    if (!attr_set) {
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_build_union_smallt, cudaFuncAttributeMaxDynamicSharedMemorySize, kBuildSmem));
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_sharedkv_mma_split1, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem));
        attr_set = true;
    }

    uint8_t* ub = static_cast<uint8_t*>(scratch_union_buf);
    int32_t* union_blocks = reinterpret_cast<int32_t*>(ub);                // 16 KiB (4096 * 4)
    uint8_t* union_masks  = ub + 16384;                                    // 4 KiB  (4096 * 1)
    int32_t* union_cnt    = reinterpret_cast<int32_t*>(ub + 16384 + 4096); // 4 B

    k_qsa_build_union_smallt<<<1, 512, kBuildSmem, stream>>>(
        topk_groups, union_blocks, union_masks, union_cnt, pos_start, T, d_pos_start);
    k_qsa_attn_sharedkv_mma_split1<<<dim3(kQsaSplits, kQsaKVHeads), 256, kAttnSmem, stream>>>(
        q_gate, cache, union_blocks, union_masks, union_cnt, split_o, split_ml, pos_start, T, d_pos_start);
    k_qsa_attn_split2<<<T * kQsaQHeads, 256, 0, stream>>>(q_gate, split_o, split_ml, attn_out);
}

// ============================================================================
// 5C. Blackwell 5th-Gen tcgen05 QSA Prefill Attention:
//     - Dense Prefix (<= 2051): L2-resident cuBLAS Attention
//     - Sparse Union-128 + L2-Resident 32-Token Sub-Tiles (K_u 2.6M + V_u_T 2.6M + S_sub 5.2M + P_sub 2.6M = 13 MiB < 24 MiB L2!)
//       with ZERO-scatter coalesced GQA-8 FP8 softmax & 249 TFLOPS FP8 QK + FP8 PV!
// ============================================================================
constexpr int kQsaMaxUnion  = 6144;
constexpr int kQsaHashSize  = 8192;
constexpr int kQsaHashMask  = kQsaHashSize - 1;
constexpr int kQsaDenseBQ   = 128;

// Shared unpack O[2, M_q_stride, 256] * optional inv_l[2, M_q_stride] * sigmoid(gate) -> attn_out[t0+tl, 16, 256]
// Grid = (tg, 16), Block = 256
__global__ void k_qsa_unpack_o_gated(const __nv_bfloat16* __restrict__ O_tile, // [2, M_q_stride, 256]
                                     const float* __restrict__ inv_l,          // [2, M_q_stride] or nullptr
                                     const __nv_bfloat16* __restrict__ q_gate, // [T, 16, 512]
                                     __nv_bfloat16* __restrict__ attn_out,     // [T, 16, 256]
                                     int t0, int M_q_stride) {
    const int tl  = blockIdx.x;
    const int qh  = blockIdx.y; // 0..15
    const int kvh = qh >> 3;    // 0..1
    const int q   = qh & 7;     // 0..7
    const int d   = threadIdx.x; // 0..255
    const int row = tl * 8 + q;

    float o = bf16_to_f32(__ldg(O_tile + ((size_t)kvh * M_q_stride + row) * 256 + d));
    if (inv_l) o *= __ldg(inv_l + (size_t)kvh * M_q_stride + row);
    float gate = sigmoid_f32(bf16_to_f32(__ldg(q_gate + ((size_t)(t0 + tl) * kQsaQHeads + qh) * 512 + 256 + d)));
    attn_out[((size_t)(t0 + tl) * kQsaQHeads + qh) * 256 + d] = f32_to_bf16(o * gate);
}

// --- Path 4A: Dense Causal Prefix (pos_start + T <= 2051) ---
// Grid = (N_kv, 2), Block = 64 (4 elems/thread = 256 dims!)
__global__ void k_qsa_dequant_kv_headmajor(const QsaLayerCache cache,
                                           __nv_bfloat16* __restrict__ K_hm, // [2, N_kv, 256]
                                           __nv_bfloat16* __restrict__ V_hm, // [2, N_kv, 256]
                                           int N_kv) {
    const int pos   = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int q_idx = threadIdx.x; // 0..63 -> d0 = q_idx * 4
    const size_t src_row = ((size_t)pos * kQsaKVHeads + kvh) * 256;
    const size_t dst_row = ((size_t)kvh * N_kv + pos) * 256;

    if (cache.kv_dtype == KvDType::BF16) {
        reinterpret_cast<uint2*>(K_hm + dst_row)[q_idx] = __ldg(reinterpret_cast<const uint2*>(cache.k_bf16 + src_row) + q_idx);
        reinterpret_cast<uint2*>(V_hm + dst_row)[q_idx] = __ldg(reinterpret_cast<const uint2*>(cache.v_bf16 + src_row) + q_idx);
    } else {
        const float ks = __half2float(__ldg(cache.k_scale + (size_t)pos * kQsaKVHeads + kvh));
        const float vs = __half2float(__ldg(cache.v_scale + (size_t)pos * kQsaKVHeads + kvh));
        uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(cache.k_fp8 + src_row) + q_idx);
        uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(cache.v_fp8 + src_row) + q_idx);
        unsigned int kh0, kh1, vh0, vh1;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh0) : "h"((unsigned short)(k4 & 0xFFFFu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh1) : "h"((unsigned short)(k4 >> 16)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh0) : "h"((unsigned short)(v4 & 0xFFFFu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh1) : "h"((unsigned short)(v4 >> 16)));
        float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kh0));
        float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kh1));
        float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vh0));
        float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vh1));
        __nv_bfloat162 kb0 = __floats2bfloat162_rn(kf0.x * ks, kf0.y * ks);
        __nv_bfloat162 kb1 = __floats2bfloat162_rn(kf1.x * ks, kf1.y * ks);
        __nv_bfloat162 vb0 = __floats2bfloat162_rn(vf0.x * vs, vf0.y * vs);
        __nv_bfloat162 vb1 = __floats2bfloat162_rn(vf1.x * vs, vf1.y * vs);
        reinterpret_cast<uint2*>(K_hm + dst_row)[q_idx] = make_uint2(*reinterpret_cast<uint32_t*>(&kb0), *reinterpret_cast<uint32_t*>(&kb1));
        reinterpret_cast<uint2*>(V_hm + dst_row)[q_idx] = make_uint2(*reinterpret_cast<uint32_t*>(&vb0), *reinterpret_cast<uint32_t*>(&vb1));
    }
}

// Grid = (tg, 16), Block = 256
__global__ void k_qsa_pack_q_bf16(const __nv_bfloat16* __restrict__ q_gate,
                                  __nv_bfloat16* __restrict__ Q_tile, // [2, tg*8, 256]
                                  int t0, int tg) {
    const int tl  = blockIdx.x;
    const int qh  = blockIdx.y;
    const int kvh = qh >> 3;
    const int q   = qh & 7;
    const int d   = threadIdx.x;
    float v = bf16_to_f32(__ldg(q_gate + ((size_t)(t0 + tl) * kQsaQHeads + qh) * 512 + d)) * 0.0625f;
    Q_tile[((size_t)kvh * (tg * 8) + tl * 8 + q) * 256 + d] = f32_to_bf16(v);
}

// L2-resident in-place unnormalized causal softmax on BF16 S_tile [2, tg*8, n_kv_cur]!
// Single __expf pass, ZERO separate P_tile buffer, 100% L2 resident (<= 8 MiB < 24 MiB L2)!
// Grid = (tg * 8, 2), Block = 256
__global__ void k_qsa_dense_causal_softmax_inplace(__nv_bfloat16* __restrict__ S_tile, // [2, tg*8, n_kv_cur]
                                                   float* __restrict__ d_inv_l,        // [2, tg*8]
                                                   int pos_start, int t0, int tg, int n_kv_cur) {
    const int row = blockIdx.x; // tl * 8 + q
    const int kvh = blockIdx.y;
    const int tl  = row >> 3;
    const int pos = pos_start + t0 + tl;
    const int M_q = tg * 8;
    __nv_bfloat16* s_row = S_tile + ((size_t)kvh * M_q + row) * n_kv_cur;

    float mx = -FLT_MAX;
    for (int j = threadIdx.x; j <= pos; j += 256) {
        mx = fmaxf(mx, bf16_to_f32(s_row[j]));
    }
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    mx = warp_reduce_max(mx);
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : -FLT_MAX;
        v = warp_reduce_max(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    const float m = sm[0];

    float l = 0.0f;
    const __nv_bfloat16 z_bf = f32_to_bf16(0.0f);
    for (int j = threadIdx.x; j < n_kv_cur; j += 256) {
        if (j <= pos) {
            float p = __expf(bf16_to_f32(s_row[j]) - m);
            l += p;
            s_row[j] = f32_to_bf16(p);
        } else {
            s_row[j] = z_bf;
        }
    }
    l = warp_reduce_sum(l);
    if (lane == 0) sm[wid] = l;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) d_inv_l[(size_t)kvh * M_q + row] = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
}

void run_qsa_dense_tcgen05(cublasHandle_t cublas,
                           const __nv_bfloat16* q_gate,
                           const QsaLayerCache& cache,
                           void* scratch_buf,
                           __nv_bfloat16* attn_out,
                           int pos_start, int T,
                           cudaStream_t stream) {
    const int N_kv = pos_start + T; // <= 2051
    auto align256 = [](size_t b) { return (b + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(scratch_buf);
    size_t off = 0;
    auto take = [&](size_t b) { uint8_t* p = base + off; off += align256(b); return p; };

    // Total working set <= 14 MiB -> 100% L2 resident on Thor (24 MiB L2)!
    auto* K_hm    = reinterpret_cast<__nv_bfloat16*>(take((size_t)2 * N_kv * 256 * 2));
    auto* V_hm    = reinterpret_cast<__nv_bfloat16*>(take((size_t)2 * N_kv * 256 * 2));
    auto* Q_tile  = reinterpret_cast<__nv_bfloat16*>(take((size_t)2 * kQsaDenseBQ * 8 * 256 * 2));
    auto* O_tile  = reinterpret_cast<__nv_bfloat16*>(take((size_t)2 * kQsaDenseBQ * 8 * 256 * 2));
    auto* d_inv_l = reinterpret_cast<float*>(take((size_t)2 * kQsaDenseBQ * 8 * 4));
    auto* S_tile  = reinterpret_cast<__nv_bfloat16*>(take((size_t)2 * kQsaDenseBQ * 8 * N_kv * 2));

    k_qsa_dequant_kv_headmajor<<<dim3(N_kv, 2), 64, 0, stream>>>(cache, K_hm, V_hm, N_kv);

    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(cublas, stream));

    for (int t0 = 0; t0 < T; t0 += kQsaDenseBQ) {
        const int tg       = std::min(kQsaDenseBQ, T - t0);
        const int M_q      = tg * 8;
        const int n_kv_cur = pos_start + t0 + tg;

        k_qsa_pack_q_bf16<<<dim3(tg, kQsaQHeads), 256, 0, stream>>>(q_gate, Q_tile, t0, tg);

        // S_tile[2, M_q, n_kv_cur] BF16 = Q_tile @ K_hm^T (FP32 accum -> BF16 out, L2 resident!)
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            n_kv_cur, M_q, 256, &alpha,
            K_hm,   CUDA_R_16BF, 256, (long long)N_kv * 256,
            Q_tile, CUDA_R_16BF, 256, (long long)M_q * 256,
            &beta,
            S_tile, CUDA_R_16BF, n_kv_cur, (long long)M_q * n_kv_cur,
            2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        k_qsa_dense_causal_softmax_inplace<<<dim3(M_q, 2), 256, 0, stream>>>(
            S_tile, d_inv_l, pos_start, t0, tg, n_kv_cur);

        // O_tile[2, M_q, 256] = P_unnorm @ V_hm (in-place S_tile!)
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            256, M_q, n_kv_cur, &alpha,
            V_hm,   CUDA_R_16BF, 256,      (long long)N_kv * 256,
            S_tile, CUDA_R_16BF, n_kv_cur, (long long)M_q * n_kv_cur,
            &beta,
            O_tile, CUDA_R_16BF, 256,      (long long)M_q * 256,
            2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        k_qsa_unpack_o_gated<<<dim3(tg, kQsaQHeads), 256, 0, stream>>>(
            O_tile, d_inv_l, q_gate, attn_out, t0, M_q);
    }
}

// --- Path 4B: Adaptive Sparse Union (G=64 @ <24K, G=32 @ 24K..80K, G=16 @ >=80K) tcgen05 FP8-QK & FP8-PV ---
// Dynamic SMEM: 96 KiB (8192 uint64 masks + 8192 int32 keys -> 2 CTAs/SM!).
// Overflow-safe: stops immediately once sm_cnt >= kQsaMaxUnion (6144 + 512 < 8192) -> mathematically impossible to hang!
// Grid = (n_grp), Block = 512!
__global__ void k_qsa_build_union64(const int32_t* __restrict__ topk_groups, // [T, 512]
                                    int32_t* __restrict__ union_blocks,      // [n_grp, kQsaMaxUnion]
                                    uint64_t* __restrict__ union_masks,      // [n_grp, kQsaMaxUnion]
                                    int32_t* __restrict__ union_cnt,         // [n_grp] (-1 = fallback)
                                    int pos_start, int T, int union_g) {
    const int g     = blockIdx.x;
    const int t_beg = g * union_g;
    const int tg    = min(union_g, T - t_beg);

    if (((pos_start + t_beg + 1) >> 2) <= kIdxTopBlocks) {
        if (threadIdx.x == 0) union_cnt[g] = -1;
        return;
    }

    extern __shared__ unsigned long long sm_raw64[];
    unsigned long long* sm_m0   = sm_raw64;
    int32_t*            sm_keys = reinterpret_cast<int32_t*>(sm_raw64 + kQsaHashSize);
    __shared__ int32_t sm_cnt;
    __shared__ int32_t sm_overflow;

    for (int s = threadIdx.x; s < kQsaHashSize; s += 512) {
        sm_keys[s] = -1;
        sm_m0[s]   = 0ull;
    }
    if (threadIdx.x == 0) { sm_cnt = 0; sm_overflow = 0; }
    __syncthreads();

    const int k = threadIdx.x; // 0..511
    for (int tl = 0; tl < tg; ++tl) {
        const int32_t blk = __ldg(topk_groups + (size_t)(t_beg + tl) * kIdxTopBlocks + k);
        const unsigned long long bit = 1ull << tl;
        uint32_t slot = ((uint32_t)blk * 2654435761u) & kQsaHashMask;
        for (int probe = 0; probe < kQsaHashSize; ++probe) {
            int32_t prev = atomicCAS(&sm_keys[slot], -1, blk);
            if (prev == -1) {
                atomicOr(&sm_m0[slot], bit);
                int idx = atomicAdd(&sm_cnt, 1);
                if (idx >= kQsaMaxUnion) sm_overflow = 1;
                break;
            }
            if (prev == blk) {
                atomicOr(&sm_m0[slot], bit);
                break;
            }
            slot = (slot + 1u) & kQsaHashMask;
        }
        __syncthreads();
        if (sm_overflow != 0) break;
    }

    if (sm_overflow != 0) {
        if (threadIdx.x == 0) union_cnt[g] = -1;
        return;
    }

    if (threadIdx.x == 0) sm_cnt = 0;
    __syncthreads();

    int32_t*  dst_blk = union_blocks + (size_t)g * kQsaMaxUnion;
    uint64_t* dst_m0  = union_masks  + (size_t)g * kQsaMaxUnion;
    uint32_t* tmp_packed = reinterpret_cast<uint32_t*>(dst_blk);
    for (int s = threadIdx.x; s < kQsaHashSize; s += 512) {
        int32_t key = sm_keys[s];
        if (key != -1) {
            int p = atomicAdd(&sm_cnt, 1);
            tmp_packed[p] = ((uint32_t)key << 13) | (uint32_t)s;
        }
    }
    __syncthreads();

    // Sort union into exact ascending block order (100% deterministic FP8 PV accumulation + monotonic KV gather!)
    const int U = sm_cnt;
    if (U > 0) {
        int N = 1;
        while (N < U) N <<= 1;
        uint32_t* sm_sort = reinterpret_cast<uint32_t*>(sm_keys); // 32 KiB = 8192 uint32 >= N
        for (int i = threadIdx.x; i < N; i += 512) {
            sm_sort[i] = (i < U) ? tmp_packed[i] : 0xFFFFFFFFu;
        }
        __syncthreads();
        if (N > 1) bitonic_sort_u32_512(sm_sort, N);
        for (int i = threadIdx.x; i < U; i += 512) {
            uint32_t packed = sm_sort[i];
            dst_blk[i] = (int32_t)(packed >> 13);
            dst_m0[i]  = (uint64_t)sm_m0[packed & kQsaHashMask];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) union_cnt[g] = U;
}

// Pack & quantize Q for ALL sub-tiles (sub_g in {16, 32, 64}) in parallel: Grid = (n_sub, 2), Block = 256!
// Pre-folds 1/sqrt(256) = 0.0625f directly into d_q_sc[sub * 2 + kvh]!
__global__ void k_qsa_pack_q_fp8_all(const __nv_bfloat16* __restrict__ q_gate, // [T, 16, 512]
                                     uint8_t* __restrict__ Q_all_fp8,          // [n_sub, 2, sub_g*8, 256]
                                     float* __restrict__ d_q_sc,               // [n_sub, 2]
                                     int T, int sub_g) {
    const int sub   = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int d     = threadIdx.x; // 0..255
    const int t_beg = sub * sub_g;
    const int tg    = min(sub_g, T - t_beg);
    const int M_q   = tg * 8;
    const int M_pad = (M_q + 15) & ~15;

    float mx = 0.0f;
    for (int row = 0; row < M_q; ++row) {
        int tl = row >> 3, q = row & 7;
        int qh = kvh * 8 + q;
        float v = bf16_to_f32(__ldg(q_gate + ((size_t)(t_beg + tl) * kQsaQHeads + qh) * 512 + d));
        mx = fmaxf(mx, fabsf(v));
    }
    __shared__ float sm[8];
    const int lane = d & 31, wid = d >> 5;
    mx = warp_reduce_max(mx);
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            float sc = (v > 1e-12f) ? (v / 448.0f) : 1.0f;
            d_q_sc[sub * 2 + kvh] = sc * 0.0625f;
            sm[0] = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv_sc = sm[0];

    uint8_t* dst = Q_all_fp8 + ((size_t)sub * 2 + kvh) * ((size_t)(sub_g * 8) * 256);
    for (int row = 0; row < M_pad; ++row) {
        if (row < M_q) {
            int tl = row >> 3, q = row & 7;
            int qh = kvh * 8 + q;
            float v = bf16_to_f32(__ldg(q_gate + ((size_t)(t_beg + tl) * kQsaQHeads + qh) * 512 + d));
            dst[(size_t)row * 256 + d] = f32_to_fp8_e4m3(v * inv_sc);
        } else {
            dst[(size_t)row * 256 + d] = 0u;
        }
    }
}

// Vectorized uint4 (8 BF16/thread) single-CTA-per-token unpack O[M_q, 256] * inv_l * sigmoid(gate) -> attn_out!
// 8 warps = 8 Q heads per block, 32 lanes x 8 BF16 = 256 dims exact -> 8x fewer blocks & full 128-bit coalescing!
// Grid = (tg), Block = 256
__global__ void k_qsa_unpack_o_gated_1kvh_u4(const __nv_bfloat16* __restrict__ O_tile, // [M_q_stride, 256]
                                             const float* __restrict__ inv_l,          // [M_q_stride]
                                             const __nv_bfloat16* __restrict__ q_gate, // [T, 16, 512]
                                             __nv_bfloat16* __restrict__ attn_out,     // [T, 16, 256]
                                             int t0, int kvh) {
    const int tl   = blockIdx.x;
    const int q    = threadIdx.x >> 5; // 0..7 -> Q head within kvh
    const int lane = threadIdx.x & 31; // 0..31 -> 8 BF16 = 16 bytes -> 256 elems exact!
    const int qh   = kvh * 8 + q;
    const int row  = tl * 8 + q;
    const float il = __ldg(inv_l + row);

    const uint4 ov_in = __ldg(reinterpret_cast<const uint4*>(O_tile + (size_t)row * 256) + lane);
    const uint4 gv_in = __ldg(reinterpret_cast<const uint4*>(q_gate + ((size_t)(t0 + tl) * kQsaQHeads + qh) * 512 + 256) + lane);
    const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ov_in);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv_in);
    uint4 out_v;
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 o = __bfloat1622float2(op[j]);
        float2 g = __bfloat1622float2(gp[j]);
        dst[j] = __floats2bfloat162_rn((o.x * il) * sigmoid_f32(g.x),
                                       (o.y * il) * sigmoid_f32(g.y));
    }
    reinterpret_cast<uint4*>(attn_out + ((size_t)(t0 + tl) * kQsaQHeads + qh) * 256)[lane] = out_v;
}

// Single-KV-head unpack O[M_q_stride, 256] * inv_l[M_q_stride] * sigmoid(gate) -> attn_out[t0+tl, kvh*8+q, 256]
// Grid = (tg, 8), Block = 256
__global__ void k_qsa_unpack_o_gated_1kvh(const __nv_bfloat16* __restrict__ O_tile, // [M_q_stride, 256]
                                          const float* __restrict__ inv_l,          // [M_q_stride]
                                          const __nv_bfloat16* __restrict__ q_gate, // [T, 16, 512]
                                          __nv_bfloat16* __restrict__ attn_out,     // [T, 16, 256]
                                          int t0, int kvh) {
    const int tl  = blockIdx.x;
    const int q   = blockIdx.y; // 0..7
    const int qh  = kvh * 8 + q;
    const int d   = threadIdx.x; // 0..255
    const int row = tl * 8 + q;

    float o = bf16_to_f32(__ldg(O_tile + (size_t)row * 256 + d)) * __ldg(inv_l + row);
    float gate = sigmoid_f32(bf16_to_f32(__ldg(q_gate + ((size_t)(t0 + tl) * kQsaQHeads + qh) * 512 + 256 + d)));
    attn_out[((size_t)(t0 + tl) * kQsaQHeads + qh) * 256 + d] = f32_to_bf16(o * gate);
}

// Coalesced uint4 Gather of native FP8 K + SMEM-Transposed native FP8 V_T + scales (1 KV head at a time for 100% L2 residency!)
// Grid = (N_kv_pad / 64), Block = 256
__global__ void k_qsa_gather_union_kv_fp8_1kvh(const QsaLayerCache cache,
                                               const int32_t* __restrict__ g_blocks, // [U]
                                               uint8_t* __restrict__ K_u_fp8,        // [N_kv_pad, 256]
                                               float* __restrict__ K_u_sc,           // [N_kv_pad]
                                               uint8_t* __restrict__ V_u_T_fp8,      // [256, N_kv_pad]
                                               float* __restrict__ V_u_sc,           // [N_kv_pad]
                                               int kvh, int U, int base_tail, int N_kv, int N_kv_pad) {
    const int j_base = blockIdx.x * 64;
    const int tx     = threadIdx.x; // 0..255
    const int r_sub  = tx >> 4;     // 0..15
    const int c_u4   = tx & 15;     // 0..15 -> 16 bytes (1 uint4) across 256 bytes!
    const int u4     = U << 2;

    __shared__ uint32_t sm_v[64][65]; // 16.25 KiB (+1 uint32 pad: ZERO bank conflicts!)
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int r = pass * 16 + r_sub;
        const int j = j_base + r;
        const size_t dst_k = (size_t)j * 256;
        if (j < N_kv) {
            const int kv_pos = (j < u4) ? ((__ldg(g_blocks + (j >> 2)) << 2) + (j & 3))
                                        : (base_tail + (j - u4));
            const size_t src_row = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256;
            reinterpret_cast<uint4*>(K_u_fp8 + dst_k)[c_u4] =
                __ldg(reinterpret_cast<const uint4*>(cache.k_fp8 + src_row) + c_u4);
            uint4 vv = __ldg(reinterpret_cast<const uint4*>(cache.v_fp8 + src_row) + c_u4);
            sm_v[r][c_u4 * 4 + 0] = vv.x;
            sm_v[r][c_u4 * 4 + 1] = vv.y;
            sm_v[r][c_u4 * 4 + 2] = vv.z;
            sm_v[r][c_u4 * 4 + 3] = vv.w;
            if (c_u4 == 0) {
                const size_t sc_src = (size_t)kv_pos * kQsaKVHeads + kvh;
                K_u_sc[j] = __half2float(__ldg(cache.k_scale + sc_src));
                V_u_sc[j] = __half2float(__ldg(cache.v_scale + sc_src));
            }
        } else {
            reinterpret_cast<uint4*>(K_u_fp8 + dst_k)[c_u4] = z4;
            sm_v[r][c_u4 * 4 + 0] = 0u;
            sm_v[r][c_u4 * 4 + 1] = 0u;
            sm_v[r][c_u4 * 4 + 2] = 0u;
            sm_v[r][c_u4 * 4 + 3] = 0u;
            if (c_u4 == 0) {
                K_u_sc[j] = 0.0f;
                V_u_sc[j] = 0.0f;
            }
        }
    }
    __syncthreads();

    const int row_in_pass = tx >> 2;  // 0..63
    const int chunk       = tx & 3;   // 0..3 -> j offset chunk * 16
    const int r0          = chunk * 16;
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
        const int d  = dp * 64 + row_in_pass;
        const int dw = d >> 2;
        const int bs = (d & 3) * 8;
        auto b_at = [&](int rr) -> uint32_t { return (sm_v[rr][dw] >> bs) & 0xFFu; };
        uint4 out;
        out.x = b_at(r0 + 0)  | (b_at(r0 + 1)  << 8) | (b_at(r0 + 2)  << 16) | (b_at(r0 + 3)  << 24);
        out.y = b_at(r0 + 4)  | (b_at(r0 + 5)  << 8) | (b_at(r0 + 6)  << 16) | (b_at(r0 + 7)  << 24);
        out.z = b_at(r0 + 8)  | (b_at(r0 + 9)  << 8) | (b_at(r0 + 10) << 16) | (b_at(r0 + 11) << 24);
        out.w = b_at(r0 + 12) | (b_at(r0 + 13) << 8) | (b_at(r0 + 14) << 16) | (b_at(r0 + 15) << 24);
        *reinterpret_cast<uint4*>(V_u_T_fp8 + (size_t)d * N_kv_pad + j_base + r0) = out;
    }
}

// 1-Pass Register-Cached Zero-Atomic Ballot-Compacted GQA-8 FP8 Softmax!
// - Scans g_mask[0..U-1] ONCE across all 8 Q heads (ballot-compacts <= 512 active blocks, ZERO atomics!)
// - Preloads active K_u_sc & V_u_sc ONCE into 16 KiB SMEM!
// - Each warp caches its <= 16 active blocks' raw BF16 scores in uint2 reg_s[16] during Pass 1
//   -> Pass 2 has ZERO global reads of S_u!!
// Grid = (tg_sub_pad), Block = 256
__global__ void k_qsa_union_mask_softmax_fp8_gqa8(const __nv_bfloat16* __restrict__ S_u, // [M_sub_pad, N_kv_pad]
                                                  const float* __restrict__ K_u_sc,      // [N_kv_pad]
                                                  const float* __restrict__ V_u_sc,      // [N_kv_pad]
                                                  const uint64_t* __restrict__ g_mask,   // [U] 64-bit mask for sub-tile!
                                                  uint8_t* __restrict__ P_u_fp8,         // [M_sub_pad, N_kv_pad]
                                                  float* __restrict__ d_inv_l,           // [M_sub_pad]
                                                  int U, int base_tail, int N_kv_pad,
                                                  int pos_sub_beg, int tg_sub, int M_sub_pad) {
    const int tl   = blockIdx.x;
    const int wid  = threadIdx.x >> 5; // 0..7 -> Q head q = wid
    const int lane = threadIdx.x & 31;
    const int row  = tl * 8 + wid;

    if (row < M_sub_pad) {
        uint8_t* pr = P_u_fp8 + (size_t)row * N_kv_pad;
        const int n_v8 = N_kv_pad >> 5;
        const uint32_t zv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = lane; i < n_v8; i += 32) {
            st_v8_u32(pr + (size_t)i * 32, zv);
        }
    }
    if (tl >= tg_sub) {
        if (row < M_sub_pad && lane == 0) d_inv_l[row] = 0.0f;
        return;
    }

    const int pos = pos_sub_beg + tl;
    const int tail_start_tl = (pos + 1) & ~3;
    const int tail_cnt_tl   = pos + 1 - tail_start_tl; // 0..3
    const int u4 = U << 2;
    const uint64_t tl_bit = 1ull << tl;

    __shared__ uint16_t sm_blk[kIdxTopBlocks];
    __shared__ float4   sm_ksc[kIdxTopBlocks];
    __shared__ float4   sm_vsc[kIdxTopBlocks];
    __shared__ int32_t  sm_wcnt[8];
    __shared__ int32_t  sm_woff[8];
    __shared__ int32_t  sm_nact;
    __shared__ float    sm_vmx[8];
    __shared__ float    sm_row_sc;

    if (threadIdx.x == 0) sm_nact = 0;
    __syncthreads();

    // 1) Zero-atomic warp-ballot compaction of active union blocks (ONCE for all 8 Q heads!)
    const int n_iters = (U + 255) >> 8;
    for (int it = 0; it < n_iters; ++it) {
        const int blk = it * 256 + threadIdx.x;
        const bool active = (blk < U) && ((__ldg(g_mask + blk) & tl_bit) != 0ull);
        if (!__syncthreads_or(active)) continue;
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
        const int w_cnt = __popc(mask);
        if (lane == 0) sm_wcnt[wid] = w_cnt;
        __syncthreads();

        if (wid == 0 && lane < 8) {
            int my_c = sm_wcnt[lane];
            int exc = 0;
            for (int w = 0; w < 8; ++w) {
                int c = __shfl_sync(0xFFu, my_c, w);
                if (w < lane) exc += c;
            }
            sm_woff[lane] = sm_nact + exc;
            if (lane == 7) sm_nact += exc + my_c;
        }
        __syncthreads();

        if (active) {
            const int rank_in_warp = __popc(mask & ((1u << lane) - 1u));
            const int dst = sm_woff[wid] + rank_in_warp;
            if (dst < kIdxTopBlocks) sm_blk[dst] = (uint16_t)blk;
        }
    }
    __syncthreads();

    const int n_act = min(sm_nact, kIdxTopBlocks);

    // 2) Preload active K_u_sc & V_u_sc ONCE into SMEM + compute shared row_sc!
    const float4* ksc4 = reinterpret_cast<const float4*>(K_u_sc);
    const float4* vsc4 = reinterpret_cast<const float4*>(V_u_sc);
    float vmx = 0.0f;
    for (int idx = threadIdx.x; idx < n_act; idx += 256) {
        const int blk = sm_blk[idx];
        sm_ksc[idx] = __ldg(ksc4 + blk);
        float4 vv   = __ldg(vsc4 + blk);
        sm_vsc[idx] = vv;
        vmx = fmaxf(vmx, fmaxf(fmaxf(vv.x, vv.y), fmaxf(vv.z, vv.w)));
    }
    if (threadIdx.x < tail_cnt_tl) {
        int j = u4 + (tail_start_tl - base_tail) + threadIdx.x;
        vmx = fmaxf(vmx, __ldg(V_u_sc + j));
    }
    vmx = warp_reduce_max(vmx);
    if (lane == 0) sm_vmx[wid] = vmx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm_vmx[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) sm_row_sc = (v > 1e-12f) ? (v / 448.0f) : 1.0f;
    }
    __syncthreads();

    const float row_sc  = sm_row_sc;
    const float inv_rsc = 1.0f / row_sc;

    // 3) High-occupancy (40 regs/thread!) L1-hot softmax per warp (ZERO __syncthreads()!)
    const __nv_bfloat16* s_row = S_u + (size_t)row * N_kv_pad;
    uint8_t*             p_row = P_u_fp8 + (size_t)row * N_kv_pad;
    const uint2*         s_row4 = reinterpret_cast<const uint2*>(s_row);
    uint32_t*            p_row4 = reinterpret_cast<uint32_t*>(p_row);

    uint2 reg_s[16];
    float mx = -FLT_MAX;
    for (int it = 0, idx = lane; idx < n_act; ++it, idx += 32) {
        const int blk = sm_blk[idx];
        uint2 sv  = __ldg(s_row4 + blk);
        reg_s[it] = sv;
        float4 kv = sm_ksc[idx];
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        float2 s0 = __bfloat1622float2(sp[0]);
        float2 s1 = __bfloat1622float2(sp[1]);
        mx = fmaxf(mx, fmaxf(fmaxf(s0.x * kv.x, s0.y * kv.y), fmaxf(s1.x * kv.z, s1.y * kv.w)));
    }
    float tail_x = -FLT_MAX;
    int   tail_j = -1;
    if (lane < tail_cnt_tl) {
        tail_j = u4 + (tail_start_tl - base_tail) + lane;
        tail_x = bf16_to_f32(__ldg(s_row + tail_j)) * __ldg(K_u_sc + tail_j);
        mx = fmaxf(mx, tail_x);
    }
    const float m = warp_reduce_max(mx);

    float l = 0.0f;
    for (int it = 0, idx = lane; idx < n_act; ++it, idx += 32) {
        const int blk = sm_blk[idx];
        uint2  sv = reg_s[it];
        float4 kv = sm_ksc[idx];
        float4 vv = sm_vsc[idx];
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        float2 s0 = __bfloat1622float2(sp[0]);
        float2 s1 = __bfloat1622float2(sp[1]);
        float p0 = __expf(s0.x * kv.x - m);
        float p1 = __expf(s0.y * kv.y - m);
        float p2 = __expf(s1.x * kv.z - m);
        float p3 = __expf(s1.y * kv.w - m);
        l += (p0 + p1) + (p2 + p3);
        uint16_t lo = f32x2_to_fp8x2_u16(p0 * vv.x * inv_rsc, p1 * vv.y * inv_rsc);
        uint16_t hi = f32x2_to_fp8x2_u16(p2 * vv.z * inv_rsc, p3 * vv.w * inv_rsc);
        p_row4[blk] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    if (lane < tail_cnt_tl) {
        float p = __expf(tail_x - m);
        l += p;
        p_row[tail_j] = f32_to_fp8_e4m3(p * __ldg(V_u_sc + tail_j) * inv_rsc);
    }
    l = warp_reduce_sum(l);
    if (lane == 0) d_inv_l[row] = (l > 0.0f) ? (row_sc / l) : 0.0f;
}

// ============================================================================
// 5D. Blackwell sm_110a Fused Flash-Sparse-Union Prefill Attention (G=8 / G=16)!
//     - ZERO intermediate K_u / V_u_T / S_u / P_u buffers!
//     - ZERO cublasLt launches (2 kernel launches/layer vs 2,562)!
//     - ZERO cudaStreamSynchronize CPU-GPU stalls!
//     - ZERO hash overflows mathematically (H = 2 * G * 512 -> load <= 50% ALWAYS)!
//     - 256-bit ld_v8_u32 KV loads + (2, n_grp) lockstep ascending L2 KV sharing!
//     - Native Blackwell mma_e4m3_m16n8k32 FP8 Tensor Core + per-warp half-tile mask skipping!
//     - Per-Q-head Q scale + per-tile per-head P*V_scale -> HIGHER precision than Union-GEMM!
// ============================================================================
template <int G>
__global__ void k_qsa_build_union_flash(const int32_t* __restrict__ topk_groups, // [T, 512]
                                        int32_t* __restrict__ union_blocks,      // [n_grp, G*512]
                                        uint16_t* __restrict__ union_masks,      // [n_grp, G*512]
                                        int32_t* __restrict__ union_cnt,         // [n_grp]
                                        int pos_start, int T) {
    constexpr int kMaxU     = G * kIdxTopBlocks; // 1024 (G=2), 2048 (G=4), 4096 (G=8), 8192 (G=16)
    constexpr int kHash     = kMaxU * 2;         // 2048..16384 -> load <= 50% ALWAYS!
    constexpr int kHashMask = kHash - 1;
    constexpr int kHashBits = (G == 2) ? 11 : ((G == 4) ? 12 : ((G == 8) ? 13 : 14));

    const int g     = blockIdx.x;
    const int t_beg = g * G;
    const int tg    = min(G, T - t_beg);

    extern __shared__ uint32_t sm_u32[];
    int32_t*  sm_keys  = reinterpret_cast<int32_t*>(sm_u32);
    uint32_t* sm_masks = sm_u32 + kHash;
    __shared__ int32_t sm_cnt;

    for (int s = threadIdx.x; s < kHash; s += 512) {
        sm_keys[s]  = -1;
        sm_masks[s] = 0u;
    }
    if (threadIdx.x == 0) sm_cnt = 0;
    __syncthreads();

    const int k = threadIdx.x; // 0..511
    for (int tl = 0; tl < tg; ++tl) {
        const int n_comp_t = (pos_start + t_beg + tl + 1) >> 2;
        int32_t blki = -1;
        if (n_comp_t <= kIdxTopBlocks) {
            if (k < n_comp_t) blki = k;
        } else {
            blki = __ldg(topk_groups + (size_t)(t_beg + tl) * kIdxTopBlocks + k);
        }
        if (blki >= 0) {
            const uint32_t bit = 1u << tl;
            uint32_t slot = ((uint32_t)blki * 2654435761u) & kHashMask;
            for (int probe = 0; probe < kHash; ++probe) {
                int32_t prev = atomicCAS(&sm_keys[slot], -1, blki);
                if (prev == -1 || prev == blki) {
                    atomicOr(&sm_masks[slot], bit);
                    break;
                }
                slot = (slot + 1u) & kHashMask;
            }
        }
    }
    __syncthreads();

    int32_t*  dst_blk = union_blocks + (size_t)g * kMaxU;
    uint16_t* dst_msk = union_masks  + (size_t)g * kMaxU;
    uint32_t* tmp_packed = reinterpret_cast<uint32_t*>(dst_blk);
    for (int s = threadIdx.x; s < kHash; s += 512) {
        int32_t key = sm_keys[s];
        if (key != -1) {
            int p = atomicAdd(&sm_cnt, 1);
            tmp_packed[p] = ((uint32_t)key << kHashBits) | (uint32_t)s;
        }
    }
    __syncthreads();

    const int U = sm_cnt;
    if (U > 0) {
        int N = 1;
        while (N < U) N <<= 1;
        uint32_t* sm_sort = sm_u32; // size kHash >= 2*kMaxU >= N -> does NOT overlap sm_masks!
        for (int i = threadIdx.x; i < N; i += 512) {
            sm_sort[i] = (i < U) ? tmp_packed[i] : 0xFFFFFFFFu;
        }
        __syncthreads();
        if (N > 1) bitonic_sort_u32_512(sm_sort, N);
        for (int i = threadIdx.x; i < U; i += 512) {
            uint32_t packed = sm_sort[i];
            dst_blk[i] = (int32_t)(packed >> kHashBits);
            dst_msk[i] = (uint16_t)(sm_masks[packed & kHashMask] & 0xFFFFu);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) union_cnt[g] = U;
}

// Direct zero-hash, zero-sort ascending union builder for context <= 262,144 tokens (n_blk <= 65,536)!
// Eliminates ALL atomicCAS probe loops and ALL 78-barrier bitonic sorts (100% bit-exact ascending output!),
// while shrinking SMEM from 128 KiB -> 16-64 KiB at 32K-128K (3x-4x higher SM occupancy)!
template <int G>
__global__ void k_qsa_build_union_flash_direct(const int32_t* __restrict__ topk_groups, // [T, 512]
                                               int32_t* __restrict__ union_blocks,      // [n_grp, G*512]
                                               uint16_t* __restrict__ union_masks,      // [n_grp, G*512]
                                               int32_t* __restrict__ union_cnt,         // [n_grp]
                                               int pos_start, int T) {
    constexpr int kMaxU = G * kIdxTopBlocks;
    const int g     = blockIdx.x;
    const int t_beg = g * G;
    const int tg    = min(G, T - t_beg);
    const int tid   = threadIdx.x; // 0..511
    const int wid   = tid >> 5;    // 0..15
    const int lane  = tid & 31;

    const int n_blk_g = (pos_start + t_beg + tg) >> 2;
    const int n_u4_g  = (n_blk_g + 7) >> 3;

    extern __shared__ uint32_t sm_u32[];
    uint4* sm_u4 = reinterpret_cast<uint4*>(sm_u32);
    __shared__ int32_t sm_wcnt[16];
    __shared__ int32_t sm_woff[16];
    __shared__ int32_t sm_total;

    // 1) Vectorized 128-bit zero of active SMEM range
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid; i < n_u4_g; i += 512) sm_u4[i] = z4;
    if (tid == 0) sm_total = 0;
    __syncthreads();

    // 2) Direct scatter: 1 single atomicOr per (tl, k) — ZERO hashing, ZERO collisions!
    for (int tl = 0; tl < tg; ++tl) {
        const int n_comp_t = (pos_start + t_beg + tl + 1) >> 2;
        int32_t blki = -1;
        if (n_comp_t <= kIdxTopBlocks) {
            if (tid < n_comp_t) blki = tid;
        } else {
            blki = __ldg(topk_groups + (size_t)(t_beg + tl) * kIdxTopBlocks + tid);
        }
        if ((uint32_t)blki < (uint32_t)n_blk_g) {
            const uint32_t bit = 1u << (tl + ((blki & 1) << 4));
            atomicOr(&sm_u32[blki >> 1], bit);
        }
    }
    __syncthreads();

    // 3) Bank-conflict-free 4096-block stripe compaction in strictly ascending order!
    int32_t*  dst_blk = union_blocks + (size_t)g * kMaxU;
    uint16_t* dst_msk = union_masks  + (size_t)g * kMaxU;

    for (int base_u4 = 0; base_u4 < n_u4_g; base_u4 += 512) {
        const int u4_idx = base_u4 + tid;
        const uint4 v = (u4_idx < n_u4_g) ? sm_u4[u4_idx] : z4;
        const uint32_t any = v.x | v.y | v.z | v.w;
        if (!__syncthreads_or(any != 0u)) continue;

        uint32_t nz_mask = 0u;
        if (any != 0u) {
            if (v.x & 0xFFFFu) nz_mask |= 1u << 0;
            if (v.x >> 16)     nz_mask |= 1u << 1;
            if (v.y & 0xFFFFu) nz_mask |= 1u << 2;
            if (v.y >> 16)     nz_mask |= 1u << 3;
            if (v.z & 0xFFFFu) nz_mask |= 1u << 4;
            if (v.z >> 16)     nz_mask |= 1u << 5;
            if (v.w & 0xFFFFu) nz_mask |= 1u << 6;
            if (v.w >> 16)     nz_mask |= 1u << 7;
        }
        const int my_cnt = __popc(nz_mask);

        int w_inc = my_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int up = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += up;
        }
        if (lane == 31) sm_wcnt[wid] = w_inc;
        __syncthreads();
        if (wid == 0 && lane < 16) {
            int c = sm_wcnt[lane];
            int exc = 0;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                int cw = __shfl_sync(0xFFFFu, c, w);
                if (w < lane) exc += cw;
            }
            sm_woff[lane] = sm_total + exc;
            if (lane == 15) sm_total += exc + c;
        }
        __syncthreads();

        if (nz_mask != 0u) {
            int out_p = sm_woff[wid] + (w_inc - my_cnt);
            const int blk_base = u4_idx << 3;
            const uint16_t m8[8] = {
                (uint16_t)(v.x & 0xFFFFu), (uint16_t)(v.x >> 16),
                (uint16_t)(v.y & 0xFFFFu), (uint16_t)(v.y >> 16),
                (uint16_t)(v.z & 0xFFFFu), (uint16_t)(v.z >> 16),
                (uint16_t)(v.w & 0xFFFFu), (uint16_t)(v.w >> 16)
            };
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (nz_mask & (1u << j)) {
                    dst_blk[out_p] = blk_base + j;
                    dst_msk[out_p] = m8[j];
                    ++out_p;
                }
            }
        }
    }
    if (tid == 0) union_cnt[g] = sm_total;
}

template <int G, bool F16_ACC = false>
__global__ void __launch_bounds__(G * 32, (G == 2) ? 6 : ((G == 4) ? 4 : ((G == 8) ? 2 : 1)))
k_qsa_flash_union_fp8(const __nv_bfloat16* __restrict__ q_gate,      // [T, 16, 512]
                      const QsaLayerCache cache,
                      const int32_t* __restrict__ union_blocks,      // [n_grp, G*512]
                      const uint16_t* __restrict__ union_masks,      // [n_grp, G*512]
                      const int32_t* __restrict__ union_cnt,         // [n_grp]
                      __nv_bfloat16* __restrict__ attn_out,          // [T, 16, 256]
                      int pos_start, int T) {
    constexpr int kMaxU    = G * kIdxTopBlocks;
    constexpr int kTile    = 32;
    constexpr int kQPad    = 272; // 68 uint32 (17 uint4) -> 16B aligned + ZERO bank conflicts!
    constexpr int kQStride = kQPad >> 2; // 68
    constexpr int kVtS     = 12;  // 12 uint32 = 48B -> ZERO bank conflicts across gid=0..7!
    constexpr int kThreads = G * 32;

    const int kvh   = blockIdx.x; // 0..1 (scheduled together for lockstep L2 KV sharing!)
    const int g     = blockIdx.y; // 0..n_grp-1
    const int t_beg = g * G;
    const int tg    = min(G, T - t_beg);

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2; // 0..7
    const int tid  = lane & 3;  // 0..3

    extern __shared__ uint32_t sm_dyn32[];
    uint32_t* sm_q_u32  = sm_dyn32;                                    // [G * 8, 68]
    uint32_t* sm_k_u32  = sm_q_u32  + G * 8 * kQStride;                // [32, 68]
    uint32_t* sm_vtmp   = sm_k_u32  + kTile * kQStride;                // [32, 65] (0 bank conflicts!)
    uint32_t* sm_vt     = sm_vtmp   + kTile * 65;                      // [256, 12]
    uint32_t* sm_p_u32  = sm_vt     + 256 * kVtS;                      // [G * 8, 12]
    __shared__ float    sm_qsc[G][8];
    __shared__ float    sm_ksc[kTile];
    __shared__ float    sm_vsc[kTile];
    __shared__ uint16_t sm_mask[kTile];

    // 1) Quantize Q per-token, per-Q-head (8x finer than per-group!) directly into sm_q_u32!
    if (wid < tg) {
        const int t = t_beg + wid;
        for (int q = 0; q < 8; ++q) {
            const int qh = kvh * 8 + q;
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
                q_gate + ((size_t)t * kQsaQHeads + qh) * 512) + lane);
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
            float2 f0 = __bfloat1622float2(qp[0]);
            float2 f1 = __bfloat1622float2(qp[1]);
            float2 f2 = __bfloat1622float2(qp[2]);
            float2 f3 = __bfloat1622float2(qp[3]);
            float mx = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                             fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            mx = warp_reduce_max(mx);
            const float q_max = F16_ACC ? 0.5f : 448.0f; // F16_ACC: 256 * 0.5 * 448 = 57344 < 65504 (overflow-proof!)
            const float q_sc = (mx > 1e-12f) ? (mx / q_max) : 1.0f;
            const float inv_q = 1.0f / q_sc;
            if (lane == 0) sm_qsc[wid][q] = q_sc * 0.0625f;
            uint16_t e0 = f32x2_to_fp8x2_u16(f0.x * inv_q, f0.y * inv_q);
            uint16_t e1 = f32x2_to_fp8x2_u16(f1.x * inv_q, f1.y * inv_q);
            uint16_t e2 = f32x2_to_fp8x2_u16(f2.x * inv_q, f2.y * inv_q);
            uint16_t e3 = f32x2_to_fp8x2_u16(f3.x * inv_q, f3.y * inv_q);
            uint32_t* dst = sm_q_u32 + (wid * 8 + q) * kQStride + lane * 2;
            dst[0] = (uint32_t)e0 | ((uint32_t)e1 << 16);
            dst[1] = (uint32_t)e2 | ((uint32_t)e3 << 16);
        }
    }
    __syncthreads();

    const int U         = union_cnt[g];
    const int u4        = U << 2;
    const int base_tail = (pos_start + t_beg + 1) & ~3;
    const int end_pos   = pos_start + t_beg + tg - 1;
    const int n_tail    = end_pos - base_tail + 1;
    const int n_kv      = u4 + n_tail;

    const int32_t*  g_blocks = union_blocks + (size_t)g * kMaxU;
    const uint16_t* g_masks  = union_masks  + (size_t)g * kMaxU;

    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    float acc[16][4];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = 0.0f;
    }

    const float qsc0 = (wid < tg) ? sm_qsc[wid][tid * 2 + 0] : 0.0f;
    const float qsc1 = (wid < tg) ? sm_qsc[wid][tid * 2 + 1] : 0.0f;
    const uint32_t* my_q = sm_q_u32 + (wid * 8) * kQStride;
    uint32_t*       my_p = sm_p_u32 + (wid * 8) * kVtS;
    const uint16_t t_bit = (uint16_t)(1u << wid);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto resolve_kv = [&](int i, int& kv_pos, uint16_t& mask) {
        if (i < u4) {
            const int gblk = __ldg(g_blocks + (i >> 2));
            kv_pos = (gblk << 2) + (i & 3);
            mask   = __ldg(g_masks + (i >> 2));
        } else {
            kv_pos = base_tail + (i - u4);
            uint32_t mm = 0u;
#pragma unroll
            for (int tt = 0; tt < G; ++tt) {
                if (tt < tg) {
                    int p = pos_start + t_beg + tt;
                    if (kv_pos >= ((p + 1) & ~3) && kv_pos <= p) mm |= (1u << tt);
                }
            }
            mask = (uint16_t)mm;
        }
    };

    for (int i0 = 0; i0 < n_kv; i0 += kTile) {
        const int nb = min(kTile, n_kv - i0);

        // Step 1: 256-bit ld_v8_u32 + STS.128 load of 32 KV tokens (overlaps previous PV!)
        if constexpr (G == 16) {
            const bool is_v = (threadIdx.x >= 256);
            const int l_tx  = threadIdx.x & 255;
            const int bb    = l_tx >> 3;
            const int c_v8  = l_tx & 7;
            if (bb < nb) {
                int kv_pos; uint16_t mask;
                resolve_kv(i0 + bb, kv_pos, mask);
                const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256 + (size_t)c_v8 * 32;
                uint32_t vec[8];
                if (!is_v) {
                    ld_v8_u32(cache.k_fp8 + row_off, vec);
                    uint4* kd = reinterpret_cast<uint4*>(sm_k_u32 + bb * kQStride + c_v8 * 8);
                    kd[0] = make_uint4(vec[0], vec[1], vec[2], vec[3]);
                    kd[1] = make_uint4(vec[4], vec[5], vec[6], vec[7]);
                    if (c_v8 == 0) {
                        sm_ksc[bb]  = __half2float(__ldg(cache.k_scale + (size_t)kv_pos * kQsaKVHeads + kvh));
                        sm_mask[bb] = mask;
                    }
                } else {
                    ld_v8_u32(cache.v_fp8 + row_off, vec);
                    uint32_t* vd = sm_vtmp + bb * 65 + c_v8 * 8;
#pragma unroll
                    for (int j = 0; j < 8; ++j) vd[j] = vec[j];
                    if (c_v8 == 0) {
                        sm_vsc[bb] = __half2float(__ldg(cache.v_scale + (size_t)kv_pos * kQsaKVHeads + kvh));
                    }
                }
            } else {
                if (!is_v) {
                    uint4* kd = reinterpret_cast<uint4*>(sm_k_u32 + bb * kQStride + c_v8 * 8);
                    kd[0] = z4; kd[1] = z4;
                    if (c_v8 == 0) { sm_ksc[bb] = 0.0f; sm_mask[bb] = 0u; }
                } else {
                    uint32_t* vd = sm_vtmp + bb * 65 + c_v8 * 8;
#pragma unroll
                    for (int j = 0; j < 8; ++j) vd[j] = 0u;
                    if (c_v8 == 0) { sm_vsc[bb] = 0.0f; }
                }
            }
        } else {
            constexpr int b_step = kThreads >> 3; // 8 (G=2), 16 (G=4), 32 (G=8)
            const int b_sub = threadIdx.x >> 3;
            const int c_v8  = threadIdx.x & 7;
#pragma unroll
            for (int b0 = 0; b0 < kTile; b0 += b_step) {
                const int bb = b0 + b_sub;
                uint4*    kd = reinterpret_cast<uint4*>(sm_k_u32 + bb * kQStride + c_v8 * 8);
                uint32_t* vd = sm_vtmp + bb * 65 + c_v8 * 8;
                if (bb < nb) {
                    int kv_pos; uint16_t mask;
                    resolve_kv(i0 + bb, kv_pos, mask);
                    const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256 + (size_t)c_v8 * 32;
                    uint32_t kv[8], vv[8];
                    ld_v8_u32(cache.k_fp8 + row_off, kv);
                    ld_v8_u32(cache.v_fp8 + row_off, vv);
                    kd[0] = make_uint4(kv[0], kv[1], kv[2], kv[3]);
                    kd[1] = make_uint4(kv[4], kv[5], kv[6], kv[7]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) vd[j] = vv[j];
                    if (c_v8 == 0) {
                        const size_t sc_off = (size_t)kv_pos * kQsaKVHeads + kvh;
                        sm_ksc[bb]  = __half2float(__ldg(cache.k_scale + sc_off));
                        sm_vsc[bb]  = __half2float(__ldg(cache.v_scale + sc_off));
                        sm_mask[bb] = mask;
                    }
                } else {
                    kd[0] = z4; kd[1] = z4;
#pragma unroll
                    for (int j = 0; j < 8; ++j) vd[j] = 0u;
                    if (c_v8 == 0) { sm_ksc[bb] = 0.0f; sm_vsc[bb] = 0.0f; sm_mask[bb] = 0u; }
                }
            }
        }
        __syncthreads(); // Barrier 1: sm_k/sm_vtmp ready; previous PV finished reading sm_vt!

        // Step 2: Conflict-free 4x4 __byte_perm transpose sm_vtmp[32][65] -> sm_vt[256][12] AND QK^T + Softmax!
        for (int blk = threadIdx.x; blk < 64 * 8; blk += kThreads) {
            const int c4 = blk & 7;  // 0..7 -> (c4*4*65 + dw) mod 32 = ALL 32 DISTINCT BANKS (0-way reads!)
            const int dw = blk >> 3; // 0..63 (only 2-way writes vs 16-way!)
            const int r0 = c4 * 4;
            const uint32_t v0 = sm_vtmp[(r0 + 0) * 65 + dw];
            const uint32_t v1 = sm_vtmp[(r0 + 1) * 65 + dw];
            const uint32_t v2 = sm_vtmp[(r0 + 2) * 65 + dw];
            const uint32_t v3 = sm_vtmp[(r0 + 3) * 65 + dw];
            const uint32_t t01_lo = __byte_perm(v0, v1, 0x5140u);
            const uint32_t t23_lo = __byte_perm(v2, v3, 0x5140u);
            const uint32_t t01_hi = __byte_perm(v0, v1, 0x7362u);
            const uint32_t t23_hi = __byte_perm(v2, v3, 0x7362u);
            const int d0 = dw * 4;
            sm_vt[(d0 + 0) * kVtS + c4] = __byte_perm(t01_lo, t23_lo, 0x5410u);
            sm_vt[(d0 + 1) * kVtS + c4] = __byte_perm(t01_lo, t23_lo, 0x7632u);
            sm_vt[(d0 + 2) * kVtS + c4] = __byte_perm(t01_hi, t23_hi, 0x5410u);
            sm_vt[(d0 + 3) * kVtS + c4] = __byte_perm(t01_hi, t23_hi, 0x7632u);
        }

        bool do_pv = false;
        float al0 = 1.0f, al1 = 1.0f, psc0 = 0.0f, psc1 = 0.0f;

        if (wid < tg) {
            const bool ok0 = (gid < nb)        && ((sm_mask[gid]      & t_bit) != 0u);
            const bool ok1 = ((gid + 8) < nb)  && ((sm_mask[gid + 8]  & t_bit) != 0u);
            const bool ok2 = ((gid + 16) < nb) && ((sm_mask[gid + 16] & t_bit) != 0u);
            const bool ok3 = ((gid + 24) < nb) && ((sm_mask[gid + 24] & t_bit) != 0u);
            const bool act_h0 = (__ballot_sync(0xFFFFFFFFu, ok0 || ok1) != 0u);
            const bool act_h1 = (__ballot_sync(0xFFFFFFFFu, ok2 || ok3) != 0u);

            if (act_h0 || act_h1) {
                do_pv = true;
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                if constexpr (F16_ACC) {
                    uint32_t h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
                    if (act_h0 && act_h1) {
#pragma unroll
                        for (int ki = 0; ki < 8; ++ki) {
                            const int c0 = ki * 8 + tid, c4 = c0 + 4;
                            const uint32_t b0 = my_q[gid * kQStride + c0], b1 = my_q[gid * kQStride + c4];
                            uint32_t a0[4] = { sm_k_u32[gid * kQStride + c0], sm_k_u32[(gid + 8) * kQStride + c0],
                                               sm_k_u32[gid * kQStride + c4], sm_k_u32[(gid + 8) * kQStride + c4] };
                            mma_e4m3_f16acc_m16n8k32(h0, a0, b0, b1);
                            uint32_t a1[4] = { sm_k_u32[(gid + 16) * kQStride + c0], sm_k_u32[(gid + 24) * kQStride + c0],
                                               sm_k_u32[(gid + 16) * kQStride + c4], sm_k_u32[(gid + 24) * kQStride + c4] };
                            mma_e4m3_f16acc_m16n8k32(h1, a1, b0, b1);
                        }
                    } else if (act_h0) {
#pragma unroll
                        for (int ki = 0; ki < 8; ++ki) {
                            const int c0 = ki * 8 + tid, c4 = c0 + 4;
                            const uint32_t b0 = my_q[gid * kQStride + c0], b1 = my_q[gid * kQStride + c4];
                            uint32_t a0[4] = { sm_k_u32[gid * kQStride + c0], sm_k_u32[(gid + 8) * kQStride + c0],
                                               sm_k_u32[gid * kQStride + c4], sm_k_u32[(gid + 8) * kQStride + c4] };
                            mma_e4m3_f16acc_m16n8k32(h0, a0, b0, b1);
                        }
                    } else {
#pragma unroll
                        for (int ki = 0; ki < 8; ++ki) {
                            const int c0 = ki * 8 + tid, c4 = c0 + 4;
                            const uint32_t b0 = my_q[gid * kQStride + c0], b1 = my_q[gid * kQStride + c4];
                            uint32_t a1[4] = { sm_k_u32[(gid + 16) * kQStride + c0], sm_k_u32[(gid + 24) * kQStride + c0],
                                               sm_k_u32[(gid + 16) * kQStride + c4], sm_k_u32[(gid + 24) * kQStride + c4] };
                            mma_e4m3_f16acc_m16n8k32(h1, a1, b0, b1);
                        }
                    }
                    float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&h0[0]));
                    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0[1]));
                    float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&h1[0]));
                    float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&h1[1]));
                    s0[0] = f00.x; s0[1] = f00.y; s0[2] = f01.x; s0[3] = f01.y;
                    s1[0] = f10.x; s1[1] = f10.y; s1[2] = f11.x; s1[3] = f11.y;
                } else if (act_h0 && act_h1) {
#pragma unroll
                    for (int ki = 0; ki < 8; ++ki) {
                        const int c0 = ki * 8 + tid;
                        const int c4 = c0 + 4;
                        const uint32_t b0 = my_q[gid * kQStride + c0];
                        const uint32_t b1 = my_q[gid * kQStride + c4];
                        uint32_t a0[4] = {
                            sm_k_u32[gid * kQStride + c0],       sm_k_u32[(gid + 8) * kQStride + c0],
                            sm_k_u32[gid * kQStride + c4],       sm_k_u32[(gid + 8) * kQStride + c4]
                        };
                        mma_e4m3_m16n8k32(s0, a0, b0, b1);
                        uint32_t a1[4] = {
                            sm_k_u32[(gid + 16) * kQStride + c0], sm_k_u32[(gid + 24) * kQStride + c0],
                            sm_k_u32[(gid + 16) * kQStride + c4], sm_k_u32[(gid + 24) * kQStride + c4]
                        };
                        mma_e4m3_m16n8k32(s1, a1, b0, b1);
                    }
                } else if (act_h0) {
#pragma unroll
                    for (int ki = 0; ki < 8; ++ki) {
                        const int c0 = ki * 8 + tid;
                        const int c4 = c0 + 4;
                        const uint32_t b0 = my_q[gid * kQStride + c0];
                        const uint32_t b1 = my_q[gid * kQStride + c4];
                        uint32_t a0[4] = {
                            sm_k_u32[gid * kQStride + c0], sm_k_u32[(gid + 8) * kQStride + c0],
                            sm_k_u32[gid * kQStride + c4], sm_k_u32[(gid + 8) * kQStride + c4]
                        };
                        mma_e4m3_m16n8k32(s0, a0, b0, b1);
                    }
                } else {
#pragma unroll
                    for (int ki = 0; ki < 8; ++ki) {
                        const int c0 = ki * 8 + tid;
                        const int c4 = c0 + 4;
                        const uint32_t b0 = my_q[gid * kQStride + c0];
                        const uint32_t b1 = my_q[gid * kQStride + c4];
                        uint32_t a1[4] = {
                            sm_k_u32[(gid + 16) * kQStride + c0], sm_k_u32[(gid + 24) * kQStride + c0],
                            sm_k_u32[(gid + 16) * kQStride + c4], sm_k_u32[(gid + 24) * kQStride + c4]
                        };
                        mma_e4m3_m16n8k32(s1, a1, b0, b1);
                    }
                }

                const float ks0 = ok0 ? sm_ksc[gid]      : 0.0f;
                const float ks1 = ok1 ? sm_ksc[gid + 8]  : 0.0f;
                const float ks2 = ok2 ? sm_ksc[gid + 16] : 0.0f;
                const float ks3 = ok3 ? sm_ksc[gid + 24] : 0.0f;
                s0[0] = ok0 ? (s0[0] * qsc0 * ks0) : -FLT_MAX;
                s0[1] = ok0 ? (s0[1] * qsc1 * ks0) : -FLT_MAX;
                s0[2] = ok1 ? (s0[2] * qsc0 * ks1) : -FLT_MAX;
                s0[3] = ok1 ? (s0[3] * qsc1 * ks1) : -FLT_MAX;
                s1[0] = ok2 ? (s1[0] * qsc0 * ks2) : -FLT_MAX;
                s1[1] = ok2 ? (s1[1] * qsc1 * ks2) : -FLT_MAX;
                s1[2] = ok3 ? (s1[2] * qsc0 * ks3) : -FLT_MAX;
                s1[3] = ok3 ? (s1[3] * qsc1 * ks3) : -FLT_MAX;

                float tm0 = fmaxf(fmaxf(s0[0], s0[2]), fmaxf(s1[0], s1[2]));
                float tm1 = fmaxf(fmaxf(s0[1], s0[3]), fmaxf(s1[1], s1[3]));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 16));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 8));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 4));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 16));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 8));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 4));

                const float new_m0 = fmaxf(m0, tm0), new_m1 = fmaxf(m1, tm1);
                al0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - new_m0);
                al1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - new_m1);

                const float p00 = (ok0 && new_m0 != -FLT_MAX) ? __expf(s0[0] - new_m0) : 0.0f;
                const float p01 = (ok0 && new_m1 != -FLT_MAX) ? __expf(s0[1] - new_m1) : 0.0f;
                const float p02 = (ok1 && new_m0 != -FLT_MAX) ? __expf(s0[2] - new_m0) : 0.0f;
                const float p03 = (ok1 && new_m1 != -FLT_MAX) ? __expf(s0[3] - new_m1) : 0.0f;
                const float p10 = (ok2 && new_m0 != -FLT_MAX) ? __expf(s1[0] - new_m0) : 0.0f;
                const float p11 = (ok2 && new_m1 != -FLT_MAX) ? __expf(s1[1] - new_m1) : 0.0f;
                const float p12 = (ok3 && new_m0 != -FLT_MAX) ? __expf(s1[2] - new_m0) : 0.0f;
                const float p13 = (ok3 && new_m1 != -FLT_MAX) ? __expf(s1[3] - new_m1) : 0.0f;

                float tl0 = (p00 + p02) + (p10 + p12);
                float tl1 = (p01 + p03) + (p11 + p13);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 16);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 8);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 4);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 16);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 8);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 4);

                l0 = fmaf(l0, al0, tl0); m0 = new_m0;
                l1 = fmaf(l1, al1, tl1); m1 = new_m1;

                const float vs0 = sm_vsc[gid],      vs1 = sm_vsc[gid + 8];
                const float vs2 = sm_vsc[gid + 16], vs3 = sm_vsc[gid + 24];
                const float pv00 = p00 * vs0, pv02 = p02 * vs1, pv10 = p10 * vs2, pv12 = p12 * vs3;
                const float pv01 = p01 * vs0, pv03 = p03 * vs1, pv11 = p11 * vs2, pv13 = p13 * vs3;

                float pmx0 = fmaxf(fmaxf(pv00, pv02), fmaxf(pv10, pv12));
                float pmx1 = fmaxf(fmaxf(pv01, pv03), fmaxf(pv11, pv13));
                pmx0 = fmaxf(pmx0, __shfl_xor_sync(0xFFFFFFFFu, pmx0, 16));
                pmx0 = fmaxf(pmx0, __shfl_xor_sync(0xFFFFFFFFu, pmx0, 8));
                pmx0 = fmaxf(pmx0, __shfl_xor_sync(0xFFFFFFFFu, pmx0, 4));
                pmx1 = fmaxf(pmx1, __shfl_xor_sync(0xFFFFFFFFu, pmx1, 16));
                pmx1 = fmaxf(pmx1, __shfl_xor_sync(0xFFFFFFFFu, pmx1, 8));
                pmx1 = fmaxf(pmx1, __shfl_xor_sync(0xFFFFFFFFu, pmx1, 4));

                const float p_max = F16_ACC ? 4.0f : 448.0f; // F16_ACC: 32 * 4.0 * 448 = 57344 < 65504 (overflow-proof!)
                psc0 = (pmx0 > 1e-12f) ? (pmx0 / p_max) : 0.0f;
                const float inv_p0 = (psc0 > 0.0f) ? (1.0f / psc0) : 0.0f;
                psc1 = (pmx1 > 1e-12f) ? (pmx1 / p_max) : 0.0f;
                const float inv_p1 = (psc1 > 0.0f) ? (1.0f / psc1) : 0.0f;

                auto store_p_head = [&](int q_local, uint32_t vp) {
                    uint32_t vp1 = __shfl_down_sync(0xFFFFFFFFu, vp, 4);
                    uint32_t vp2 = __shfl_down_sync(0xFFFFFFFFu, vp, 8);
                    uint32_t vp3 = __shfl_down_sync(0xFFFFFFFFu, vp, 12);
                    if ((gid & 3) == 0) {
                        const int cb = gid >> 2;
                        uint32_t* dst = my_p + q_local * kVtS;
                        uint32_t t01_lo = __byte_perm(vp,  vp1, 0x5140u);
                        uint32_t t23_lo = __byte_perm(vp2, vp3, 0x5140u);
                        dst[cb + 0] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                        dst[cb + 2] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                        uint32_t t01_hi = __byte_perm(vp,  vp1, 0x7362u);
                        uint32_t t23_hi = __byte_perm(vp2, vp3, 0x7362u);
                        dst[cb + 4] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                        dst[cb + 6] = __byte_perm(t01_hi, t23_hi, 0x7632u);
                    }
                };
                uint32_t vp0 = (uint32_t)f32x2_to_fp8x2_u16(pv00 * inv_p0, pv02 * inv_p0)
                             | ((uint32_t)f32x2_to_fp8x2_u16(pv10 * inv_p0, pv12 * inv_p0) << 16);
                uint32_t vp1 = (uint32_t)f32x2_to_fp8x2_u16(pv01 * inv_p1, pv03 * inv_p1)
                             | ((uint32_t)f32x2_to_fp8x2_u16(pv11 * inv_p1, pv13 * inv_p1) << 16);
                store_p_head(tid * 2 + 0, vp0);
                store_p_head(tid * 2 + 1, vp1);
            }
        }
        __syncthreads(); // Barrier 2: sm_vt ready; ALL warps done reading sm_k/sm_vtmp/sm_ksc/sm_vsc/sm_mask!

        // Step 3: PV (16 mma_e4m3_m16n8k32; inactive warps skip straight to loading next tile!)
        if (do_pv) {
            const uint32_t pb0 = my_p[gid * kVtS + tid];
            const uint32_t pb1 = my_p[gid * kVtS + tid + 4];
#pragma unroll
            for (int dv_t = 0; dv_t < 16; ++dv_t) {
                const int dv0 = dv_t * 16 + gid, dv1 = dv0 + 8;
                uint32_t va[4] = {
                    sm_vt[dv0 * kVtS + tid],     sm_vt[dv1 * kVtS + tid],
                    sm_vt[dv0 * kVtS + tid + 4], sm_vt[dv1 * kVtS + tid + 4]
                };
                if constexpr (F16_ACC) {
                    uint32_t th[2] = {0u, 0u};
                    mma_e4m3_f16acc_m16n8k32(th, va, pb0, pb1);
                    float2 t01 = __half22float2(*reinterpret_cast<const __half2*>(&th[0]));
                    float2 t23 = __half22float2(*reinterpret_cast<const __half2*>(&th[1]));
                    acc[dv_t][0] = fmaf(acc[dv_t][0], al0, t01.x * psc0);
                    acc[dv_t][1] = fmaf(acc[dv_t][1], al1, t01.y * psc1);
                    acc[dv_t][2] = fmaf(acc[dv_t][2], al0, t23.x * psc0);
                    acc[dv_t][3] = fmaf(acc[dv_t][3], al1, t23.y * psc1);
                } else {
                    float to[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_e4m3_m16n8k32(to, va, pb0, pb1);
                    acc[dv_t][0] = fmaf(acc[dv_t][0], al0, to[0] * psc0);
                    acc[dv_t][1] = fmaf(acc[dv_t][1], al1, to[1] * psc1);
                    acc[dv_t][2] = fmaf(acc[dv_t][2], al0, to[2] * psc0);
                    acc[dv_t][3] = fmaf(acc[dv_t][3], al1, to[3] * psc1);
                }
            }
        }
    }

    // 3) Fused epilogue: normalize + * sigmoid(gate) -> attn_out!
    if (wid < tg) {
        const int t   = t_beg + wid;
        const int qh0 = kvh * 8 + tid * 2 + 0;
        const int qh1 = qh0 + 1;
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const __nv_bfloat16* g_ptr0 = q_gate + ((size_t)t * kQsaQHeads + qh0) * 512 + 256;
        const __nv_bfloat16* g_ptr1 = q_gate + ((size_t)t * kQsaQHeads + qh1) * 512 + 256;
        __nv_bfloat16* o_ptr0 = attn_out + ((size_t)t * kQsaQHeads + qh0) * 256;
        __nv_bfloat16* o_ptr1 = attn_out + ((size_t)t * kQsaQHeads + qh1) * 256;
#pragma unroll
        for (int dv_t = 0; dv_t < 16; ++dv_t) {
            const int dv0 = dv_t * 16 + gid, dv1 = dv0 + 8;
            o_ptr0[dv0] = f32_to_bf16(acc[dv_t][0] * inv_l0 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr0 + dv0))));
            o_ptr1[dv0] = f32_to_bf16(acc[dv_t][1] * inv_l1 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr1 + dv0))));
            o_ptr0[dv1] = f32_to_bf16(acc[dv_t][2] * inv_l0 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr0 + dv1))));
            o_ptr1[dv1] = f32_to_bf16(acc[dv_t][3] * inv_l1 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr1 + dv1))));
        }
    }
}

template <int G>
__global__ void __launch_bounds__(G * 32, (G == 8) ? 2 : 1)
k_qsa_flash_union_f16(const __nv_bfloat16* __restrict__ q_gate,      // [T, 16, 512]
                      const QsaLayerCache cache,
                      const int32_t* __restrict__ union_blocks,      // [n_grp, G*512]
                      const uint16_t* __restrict__ union_masks,      // [n_grp, G*512]
                      const int32_t* __restrict__ union_cnt,         // [n_grp]
                      __nv_bfloat16* __restrict__ attn_out,          // [T, 16, 256]
                      int pos_start, int T) {
    constexpr int kMaxU    = G * kIdxTopBlocks;
    constexpr int kTile    = 32;
    constexpr int kKS      = 264;
    constexpr int kVtS     = 34;
    constexpr int kThreads = G * 32;

    const int kvh   = blockIdx.x;
    const int g     = blockIdx.y;
    const int t_beg = g * G;
    const int tg    = min(G, T - t_beg);

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    extern __shared__ __half sm_dyn[];
    __half* sm_q  = sm_dyn;
    __half* sm_k  = sm_q  + G * 8 * kKS;
    __half* sm_vt = sm_k  + kTile * kKS;
    __half* sm_p  = sm_vt + 256 * kVtS;
    __shared__ uint16_t sm_mask[kTile];

    for (int idx = threadIdx.x; idx < tg * 8 * 128; idx += kThreads) {
        int tl = idx >> 10, q = (idx >> 7) & 7, d2 = (idx & 127) * 2, qh = kvh * 8 + q;
        const __nv_bfloat162 q2 = *reinterpret_cast<const __nv_bfloat162*>(
            q_gate + ((size_t)(t_beg + tl) * kQsaQHeads + qh) * 512 + d2);
        float2 qf = __bfloat1622float2(q2);
        qf.x = fminf(fmaxf(qf.x * 0.0625f, -65000.0f), 65000.0f);
        qf.y = fminf(fmaxf(qf.y * 0.0625f, -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(sm_q + (tl * 8 + q) * kKS + d2) = __float22half2_rn(qf);
    }
    __syncthreads();

    const int U         = union_cnt[g];
    const int u4        = U << 2;
    const int base_tail = (pos_start + t_beg + 1) & ~3;
    const int end_pos   = pos_start + t_beg + tg - 1;
    const int n_tail    = end_pos - base_tail + 1;
    const int n_kv      = u4 + n_tail;

    const int32_t*  g_blocks = union_blocks + (size_t)g * kMaxU;
    const uint16_t* g_masks  = union_masks  + (size_t)g * kMaxU;

    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    float acc[16][4];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = 0.0f;
    }

    const int b_ld = threadIdx.x >> 4;
    const int c_u4 = threadIdx.x & 15;
    const int b_step = (G == 16) ? 32 : 16;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const __half z_h = __float2half(0.0f);
    const __half* my_q = sm_q + wid * (8 * kKS);
    __half*       my_p = sm_p + wid * (8 * kVtS);
    const uint16_t t_bit = (uint16_t)(1u << wid);

    for (int i0 = 0; i0 < n_kv; i0 += kTile) {
        const int nb = min(kTile, n_kv - i0);
#pragma unroll
        for (int b0 = 0; b0 < kTile; b0 += b_step) {
            const int bb = b0 + b_ld;
            if (bb < nb) {
                const int i = i0 + bb;
                int kv_pos; uint16_t mask;
                if (i < u4) {
                    const int gblk = __ldg(g_blocks + (i >> 2));
                    kv_pos = (gblk << 2) + (i & 3);
                    mask   = __ldg(g_masks + (i >> 2));
                } else {
                    kv_pos = base_tail + (i - u4);
                    uint32_t mm = 0u;
#pragma unroll
                    for (int tt = 0; tt < G; ++tt) {
                        if (tt < tg) {
                            int p = pos_start + t_beg + tt;
                            if (kv_pos >= ((p + 1) & ~3) && kv_pos <= p) mm |= (1u << tt);
                        }
                    }
                    mask = (uint16_t)mm;
                }
                if (c_u4 == 0) sm_mask[bb] = mask;
                qsa_load_kv16_to_smem<kVtS>(cache, kv_pos, kvh, bb, c_u4, sm_k + bb * kKS, sm_vt);
            } else {
                if (c_u4 == 0) sm_mask[bb] = 0u;
                reinterpret_cast<uint4*>(sm_k + bb * kKS + c_u4 * 16)[0] = z4;
                reinterpret_cast<uint4*>(sm_k + bb * kKS + c_u4 * 16)[1] = z4;
#pragma unroll
                for (int j = 0; j < 16; ++j) sm_vt[(c_u4 * 16 + j) * kVtS + bb] = z_h;
            }
        }
        __syncthreads();

        if (wid < tg) {
            const bool ok0 = (gid < nb)        && ((sm_mask[gid]      & t_bit) != 0u);
            const bool ok1 = ((gid + 8) < nb)  && ((sm_mask[gid + 8]  & t_bit) != 0u);
            const bool ok2 = ((gid + 16) < nb) && ((sm_mask[gid + 16] & t_bit) != 0u);
            const bool ok3 = ((gid + 24) < nb) && ((sm_mask[gid + 24] & t_bit) != 0u);
            const bool act_h0 = (__ballot_sync(0xFFFFFFFFu, ok0 || ok1) != 0u);
            const bool act_h1 = (__ballot_sync(0xFFFFFFFFu, ok2 || ok3) != 0u);
            if (act_h0 || act_h1) {
                float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
                if (act_h0 && act_h1) {
#pragma unroll
                    for (int ki = 0; ki < 16; ++ki) {
                        const int c0 = ki * 16 + tid * 2, c8 = c0 + 8;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_q + gid * kKS + c0);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_q + gid * kKS + c8);
                        uint32_t a[4] = {
                            *reinterpret_cast<const uint32_t*>(sm_k + gid * kKS + c0),
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 8) * kKS + c0),
                            *reinterpret_cast<const uint32_t*>(sm_k + gid * kKS + c8),
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 8) * kKS + c8)
                        };
                        mma_f16_m16n8k16(s0, a, b0, b1);
                        uint32_t a2[4] = {
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 16) * kKS + c0),
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 24) * kKS + c0),
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 16) * kKS + c8),
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 24) * kKS + c8)
                        };
                        mma_f16_m16n8k16(s1, a2, b0, b1);
                    }
                } else if (act_h0) {
#pragma unroll
                    for (int ki = 0; ki < 16; ++ki) {
                        const int c0 = ki * 16 + tid * 2, c8 = c0 + 8;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_q + gid * kKS + c0);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_q + gid * kKS + c8);
                        uint32_t a[4] = {
                            *reinterpret_cast<const uint32_t*>(sm_k + gid * kKS + c0),
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 8) * kKS + c0),
                            *reinterpret_cast<const uint32_t*>(sm_k + gid * kKS + c8),
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 8) * kKS + c8)
                        };
                        mma_f16_m16n8k16(s0, a, b0, b1);
                    }
                } else {
#pragma unroll
                    for (int ki = 0; ki < 16; ++ki) {
                        const int c0 = ki * 16 + tid * 2, c8 = c0 + 8;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_q + gid * kKS + c0);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_q + gid * kKS + c8);
                        uint32_t a2[4] = {
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 16) * kKS + c0),
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 24) * kKS + c0),
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 16) * kKS + c8),
                            *reinterpret_cast<const uint32_t*>(sm_k + (gid + 24) * kKS + c8)
                        };
                        mma_f16_m16n8k16(s1, a2, b0, b1);
                    }
                }
                if (!ok0) { s0[0] = -FLT_MAX; s0[1] = -FLT_MAX; }
                if (!ok1) { s0[2] = -FLT_MAX; s0[3] = -FLT_MAX; }
                if (!ok2) { s1[0] = -FLT_MAX; s1[1] = -FLT_MAX; }
                if (!ok3) { s1[2] = -FLT_MAX; s1[3] = -FLT_MAX; }

                float tm0 = fmaxf(fmaxf(s0[0], s0[2]), fmaxf(s1[0], s1[2]));
                float tm1 = fmaxf(fmaxf(s0[1], s0[3]), fmaxf(s1[1], s1[3]));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 16));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 8));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 4));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 16));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 8));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 4));

                const float new_m0 = fmaxf(m0, tm0), new_m1 = fmaxf(m1, tm1);
                const float al0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - new_m0);
                const float al1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - new_m1);

                const float p00 = (ok0 && new_m0 != -FLT_MAX) ? __expf(s0[0] - new_m0) : 0.0f;
                const float p01 = (ok0 && new_m1 != -FLT_MAX) ? __expf(s0[1] - new_m1) : 0.0f;
                const float p02 = (ok1 && new_m0 != -FLT_MAX) ? __expf(s0[2] - new_m0) : 0.0f;
                const float p03 = (ok1 && new_m1 != -FLT_MAX) ? __expf(s0[3] - new_m1) : 0.0f;
                const float p10 = (ok2 && new_m0 != -FLT_MAX) ? __expf(s1[0] - new_m0) : 0.0f;
                const float p11 = (ok2 && new_m1 != -FLT_MAX) ? __expf(s1[1] - new_m1) : 0.0f;
                const float p12 = (ok3 && new_m0 != -FLT_MAX) ? __expf(s1[2] - new_m0) : 0.0f;
                const float p13 = (ok3 && new_m1 != -FLT_MAX) ? __expf(s1[3] - new_m1) : 0.0f;

                float tl0 = (p00 + p02) + (p10 + p12);
                float tl1 = (p01 + p03) + (p11 + p13);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 16);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 8);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 4);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 16);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 8);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 4);

                l0 = fmaf(l0, al0, tl0); m0 = new_m0;
                l1 = fmaf(l1, al1, tl1); m1 = new_m1;

                my_p[(tid * 2 + 0) * kVtS + gid     ] = __float2half_rn(p00);
                my_p[(tid * 2 + 1) * kVtS + gid     ] = __float2half_rn(p01);
                my_p[(tid * 2 + 0) * kVtS + gid + 8 ] = __float2half_rn(p02);
                my_p[(tid * 2 + 1) * kVtS + gid + 8 ] = __float2half_rn(p03);
                my_p[(tid * 2 + 0) * kVtS + gid + 16] = __float2half_rn(p10);
                my_p[(tid * 2 + 1) * kVtS + gid + 16] = __float2half_rn(p11);
                my_p[(tid * 2 + 0) * kVtS + gid + 24] = __float2half_rn(p12);
                my_p[(tid * 2 + 1) * kVtS + gid + 24] = __float2half_rn(p13);
                __syncwarp(0xFFFFFFFFu);

#pragma unroll
                for (int dv_t = 0; dv_t < 16; ++dv_t) {
                    acc[dv_t][0] *= al0; acc[dv_t][1] *= al1; acc[dv_t][2] *= al0; acc[dv_t][3] *= al1;
                }
                if (act_h0) {
                    const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(my_p + gid * kVtS + tid * 2 + 0);
                    const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(my_p + gid * kVtS + tid * 2 + 8);
#pragma unroll
                    for (int dv_t = 0; dv_t < 16; ++dv_t) {
                        const int dv0 = dv_t * 16 + gid, dv1 = dv0 + 8;
                        uint32_t va[4] = {
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv0 * kVtS + tid * 2 + 0),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv1 * kVtS + tid * 2 + 0),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv0 * kVtS + tid * 2 + 8),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv1 * kVtS + tid * 2 + 8)
                        };
                        mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
                    }
                }
                if (act_h1) {
                    const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(my_p + gid * kVtS + 16 + tid * 2 + 0);
                    const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(my_p + gid * kVtS + 16 + tid * 2 + 8);
#pragma unroll
                    for (int dv_t = 0; dv_t < 16; ++dv_t) {
                        const int dv0 = dv_t * 16 + gid, dv1 = dv0 + 8;
                        uint32_t va[4] = {
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv0 * kVtS + 16 + tid * 2 + 0),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv1 * kVtS + 16 + tid * 2 + 0),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv0 * kVtS + 16 + tid * 2 + 8),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv1 * kVtS + 16 + tid * 2 + 8)
                        };
                        mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wid < tg) {
        const int t   = t_beg + wid;
        const int qh0 = kvh * 8 + tid * 2 + 0;
        const int qh1 = qh0 + 1;
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const __nv_bfloat16* g_ptr0 = q_gate + ((size_t)t * kQsaQHeads + qh0) * 512 + 256;
        const __nv_bfloat16* g_ptr1 = q_gate + ((size_t)t * kQsaQHeads + qh1) * 512 + 256;
        __nv_bfloat16* o_ptr0 = attn_out + ((size_t)t * kQsaQHeads + qh0) * 256;
        __nv_bfloat16* o_ptr1 = attn_out + ((size_t)t * kQsaQHeads + qh1) * 256;
#pragma unroll
        for (int dv_t = 0; dv_t < 16; ++dv_t) {
            const int dv0 = dv_t * 16 + gid, dv1 = dv0 + 8;
            o_ptr0[dv0] = f32_to_bf16(acc[dv_t][0] * inv_l0 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr0 + dv0))));
            o_ptr1[dv0] = f32_to_bf16(acc[dv_t][1] * inv_l1 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr1 + dv0))));
            o_ptr0[dv1] = f32_to_bf16(acc[dv_t][2] * inv_l0 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr0 + dv1))));
            o_ptr1[dv1] = f32_to_bf16(acc[dv_t][3] * inv_l1 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr1 + dv1))));
        }
    }
}

template <int G, bool USE_FP8, bool F16_ACC = false>
void run_qsa_flash_union(const __nv_bfloat16* q_gate,
                         const QsaLayerCache& cache,
                         const int32_t* topk_groups,
                         void* scratch_buf,
                         __nv_bfloat16* attn_out,
                         int pos_start, int T,
                         cudaStream_t stream) {
    constexpr int kMaxU      = G * kIdxTopBlocks;
    constexpr int kBuildSmem = (kMaxU * 2) * (int)(sizeof(int32_t) + sizeof(uint32_t));
    constexpr int kFp8Smem   = (G * 8 * 68 + 32 * 68 + 32 * 65 + 256 * 12 + G * 8 * 12) * (int)sizeof(uint32_t);
    constexpr int kF16Smem   = (G * 8 * 264 + 32 * 264 + 256 * 34 + G * 8 * 34) * (int)sizeof(__half);

    static bool attr_set = false;
    if (!attr_set) {
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_build_union_flash<G>, cudaFuncAttributeMaxDynamicSharedMemorySize, kBuildSmem));
        if constexpr (USE_FP8) {
            CUDA_CHECK(cudaFuncSetAttribute(k_qsa_flash_union_fp8<G, F16_ACC>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFp8Smem));
        } else {
            CUDA_CHECK(cudaFuncSetAttribute(k_qsa_flash_union_f16<G>, cudaFuncAttributeMaxDynamicSharedMemorySize, kF16Smem));
        }
        attr_set = true;
    }

    const int n_grp = (T + G - 1) / G;
    auto align256 = [](size_t b) { return (b + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(scratch_buf);
    size_t off = 0;
    auto take = [&](size_t b) { uint8_t* p = base + off; off += align256(b); return p; };

    auto* union_blocks = reinterpret_cast<int32_t*>(take((size_t)n_grp * kMaxU * sizeof(int32_t)));
    auto* union_masks  = reinterpret_cast<uint16_t*>(take((size_t)n_grp * kMaxU * sizeof(uint16_t)));
    auto* union_cnt    = reinterpret_cast<int32_t*>(take((size_t)n_grp * sizeof(int32_t)));

    static int sp_fl = 0;
    const bool do_sp = subprof_enabled() && (T >= 2048) && (pos_start >= 18000) && ((++sp_fl % 10) == 5);
    cudaEvent_t ev0, ev1, ev2;
    if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2); cudaEventRecord(ev0, stream); }

    k_qsa_build_union_flash<G><<<n_grp, 512, kBuildSmem, stream>>>(
        topk_groups, union_blocks, union_masks, union_cnt, pos_start, T);
    if (do_sp) cudaEventRecord(ev1, stream);

    if constexpr (USE_FP8) {
        k_qsa_flash_union_fp8<G, F16_ACC><<<dim3(2, n_grp), G * 32, kFp8Smem, stream>>>(
            q_gate, cache, union_blocks, union_masks, union_cnt, attn_out, pos_start, T);
    } else {
        k_qsa_flash_union_f16<G><<<dim3(2, n_grp), G * 32, kF16Smem, stream>>>(
            q_gate, cache, union_blocks, union_masks, union_cnt, attn_out, pos_start, T);
    }

    if (do_sp) {
        cudaEventRecord(ev2, stream);
        cudaEventSynchronize(ev2);
        float t_ub = 0.0f, t_fl = 0.0f;
        cudaEventElapsedTime(&t_ub, ev0, ev1);
        cudaEventElapsedTime(&t_fl, ev1, ev2);
        std::vector<int32_t> hcnt(n_grp);
        CUDA_CHECK(cudaMemcpy(hcnt.data(), union_cnt, (size_t)n_grp * 4, cudaMemcpyDeviceToHost));
        long long sum_u = 0; int max_u = 0;
        for (int u : hcnt) { sum_u += u; if (u > max_u) max_u = u; }
        fprintf(stderr, "[subprof QSA_FLASH_%s_G%d x10 pos=%d] total=%.2fms | avgU=%lld maxU=%d | ub=%.2f flash=%.2f\n",
                USE_FP8 ? (F16_ACC ? "FP8H" : "FP8") : "F16", G, pos_start, 10.0f * (t_ub + t_fl),
                sum_u / std::max(1, n_grp), max_u, 10.0f * t_ub, 10.0f * t_fl);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    }
}

// ============================================================================
// 5F. Blackwell sm_110a 5th-Gen tcgen05 UMMA + TMEM Fused Flash-Sparse-4 (G=16, M=128)!
//     - 3-warp-group warp-specialized pipeline (288 threads = 9 warps, 1 CTA/SM):
//         * Warps 0..3 (128 thr): 1 thread = 1 Q row! Masked online-softmax + conditional TMEM O rescale
//           (skipped completely on ~92%+ tiles!) + 64B-swizzled smP store + fused sigmoid-gate epilogue!
//         * Warps 4..7 (128 thr): 3-stage triple-buffered 256-bit ld_v8_u32 KV loader into 128B-swizzled SMEM!
//         * Warp 8 (1 thr): Dedicated async tcgen05.mma issuer overlapping QK(t+1) with Softmax(t) & PV(t)!
//     - ZERO V transpose! MN-major 128B-swizzled V[64, 256] matches K[64, 256] identically!
//     - FULL FP32 TMEM accumulators (O: 256 cols, S0/S1: 2x64 cols = 384/512 cols) + FULL 448.0 FP8 range!
//     - 280 TFLOPS Tensor Core throughput (~30x-70x faster compute than warp mma.sync) + 2x less KV reads vs G=4!
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ uint64_t qsa_tc05_smem_desc(const void* smem_ptr, uint32_t lbo, uint32_t sbo, uint32_t swiz) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    return (uint64_t)((addr >> 4) & 0x3FFFu)
         | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16)
         | ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32)
         | (1ULL << 46)
         | ((uint64_t)(swiz & 7u) << 61);
}

__device__ __forceinline__ uint32_t qsa_tc05_idesc_e4m3(uint32_t M, uint32_t N, uint32_t trans_b) {
    // d_fmt=1 (F32), a_fmt=0 (E4M3), b_fmt=0 (E4M3), trans_a=0 (K-major), trans_b=0/1
    return (1u << 4) | ((trans_b & 1u) << 16) | (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

__device__ __forceinline__ void qsa_mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count));
}

__device__ __forceinline__ void qsa_mbar_arrive(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void qsa_mbar_wait(uint64_t* mbar, uint32_t parity) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("{\n.reg .pred P1;\nL_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n@!P1 bra L_WAIT;\n}\n"
                 :: "r"(a), "r"(parity));
}

__device__ __forceinline__ void qsa_tc05_mma_f8(uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc, uint32_t en_d) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }\n"
                 :: "r"(tmem_d), "l"(da), "l"(db), "r"(idesc), "r"(en_d));
}

__device__ __forceinline__ void qsa_tc05_commit(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void qsa_tmem_ld16(uint32_t addr, uint32_t (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
                 : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
                   "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15])
                 : "r"(addr));
}

__device__ __forceinline__ void qsa_tmem_st16(uint32_t addr, const uint32_t (&r)[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%16], {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};\n"
                 :: "r"(r[0]),"r"(r[1]),"r"(r[2]),"r"(r[3]),"r"(r[4]),"r"(r[5]),"r"(r[6]),"r"(r[7]),
                    "r"(r[8]),"r"(r[9]),"r"(r[10]),"r"(r[11]),"r"(r[12]),"r"(r[13]),"r"(r[14]),"r"(r[15]),
                    "r"(addr));
}
__device__ __forceinline__ float qsa_ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void qsa_cp_async_ca16_fast(void* smem_dst, const void* gmem_src) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src));
}
#endif

__global__ void __launch_bounds__(416, 1)
k_qsa_flash_tcgen05_g16(const __nv_bfloat16* __restrict__ q_gate,      // [T, 16, 512]
                        const QsaLayerCache cache,
                        const int32_t* __restrict__ union_blocks,      // [n_grp, 16*512]
                        const uint16_t* __restrict__ union_masks,      // [n_grp, 16*512]
                        const int32_t* __restrict__ union_cnt,         // [n_grp]
                        __nv_bfloat16* __restrict__ attn_out,          // [T, 16, 256]
                        int pos_start, int T,
                        float* __restrict__ d_part_amax = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int kG      = 16;
    constexpr int kMaxU   = kG * kIdxTopBlocks; // 8192
    constexpr int kTile   = 64;
    constexpr int kStages = 3;
    constexpr float kLog2E = 1.4426950408889634074f;

    const int kvh   = blockIdx.x; // 0..1 (scheduled side-by-side for L2 sharing!)
    const int g     = blockIdx.y; // 0..n_grp-1
    const int t_beg = g * kG;
    const int tg    = min(kG, T - t_beg);

    const int tid  = threadIdx.x; // 0..415 (13 warps: 0..3 Softmax, 4..11 all-cp.async KV+Scales, 12 MMA)
    const int wid  = tid >> 5;    // 0..12
    const int lane = tid & 31;

    const int U            = union_cnt[g];
    const int u4           = U << 2;
    const int base_tail    = (pos_start + t_beg + 1) & ~3;
    const int end_pos      = pos_start + t_beg + tg - 1;
    const int n_tail       = end_pos - base_tail + 1;
    const int n_kv         = u4 + n_tail;
    const int n_tiles      = (n_kv + kTile - 1) / kTile;
    const int n_fast_tiles = u4 >> 6; // All tiles < n_fast_tiles are 16 full 4-tok blocks -> 100% cp.async!

    if (n_tiles <= 0) {
        for (int idx = tid; idx < tg * 8 * 256; idx += 416) {
            int tl = idx >> 11, q = (idx >> 8) & 7, d = idx & 255;
            attn_out[((size_t)(t_beg + tl) * kQsaQHeads + kvh * 8 + q) * 256 + d] = f32_to_bf16(0.0f);
        }
        return;
    }

    // Dynamic SMEM layout (1024B aligned at offset 0 — CRITICAL for 128B/64B swizzle base_offset=0!):
    //   smQ      : [2][128][128B]    = 32,768 B (offset 0,      % 1024 == 0!)
    //   smK      : [3][2][64][128B]  = 49,152 B (offset 32768,  % 1024 == 0!)
    //   smV      : [3][2][64][128B]  = 49,152 B (offset 81920,  % 1024 == 0!)
    //   smP      : [2][128][64B]     = 16,384 B (offset 131072, % 1024 == 0! DOUBLE-BUFFERED!)
    //   sm_qsc   : [128] float       =    512 B (offset 147456)
    //   sm_ks    : [3][64][2] __half =    768 B (offset 147968, 16B aligned per 4-tok block -> cp.async!)
    //   sm_vs    : [3][64][2] __half =    768 B (offset 148736, 16B aligned per 4-tok block -> cp.async!)
    //   sm_mask  : [3][64] u16       =    384 B (offset 149504, 16B aligned!)
    //   sm_kf    : [4][64] float     =  1,024 B (offset 150016, 16B aligned per-warp FP32 k_scale!)
    //   sm_vf    : [4][64] float     =  1,024 B (offset 151040, 16B aligned per-warp FP32 v_scale!)
    //   mbar_* + sm_tmem at offset 152064 (total 152,192 B = 148.6 KiB << 227 KiB!)
    extern __shared__ __align__(1024) uint8_t sm_raw[];
    uint8_t*  smQ     = sm_raw;
    uint8_t*  smK     = smQ     + 128 * 256;
    uint8_t*  smV     = smK     + kStages * 64 * 256;
    uint8_t*  smP     = smV     + kStages * 64 * 256;
    float*    sm_qsc  = reinterpret_cast<float*>(smP + 2 * 128 * 64);
    __half*   sm_ks   = reinterpret_cast<__half*>(sm_qsc + 128);
    __half*   sm_vs   = sm_ks + kStages * 128;
    uint16_t* sm_mask = reinterpret_cast<uint16_t*>(sm_vs + kStages * 128);
    float*    sm_kf   = reinterpret_cast<float*>(sm_raw + 150016);
    float*    sm_vf   = sm_kf + 4 * 64;
    uint64_t* sm_mbar = reinterpret_cast<uint64_t*>(sm_raw + 152064);
    uint64_t* mbar_kv_ready = sm_mbar + 0;              // [3] (count = 256)
    uint64_t* mbar_s_ready  = sm_mbar + kStages;        // [2] (count = 1)
    uint64_t* mbar_s_free   = sm_mbar + kStages + 2;    // [2] (count = 128)
    uint64_t* mbar_p_ready  = sm_mbar + kStages + 4;    // [2] (count = 128, double-buffered with smP[2]!)
    uint64_t* mbar_pv_done  = sm_mbar + kStages + 6;    // [3] (count = 1)
    uint32_t* sm_tmem_ptr   = reinterpret_cast<uint32_t*>(sm_mbar + 12);

    // 1) Allocate 512 TMEM cols (O: 0..255, S0: 256..319, S1: 320..383) & init mbarriers
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            qsa_mbar_init(&mbar_kv_ready[s], 256);
            qsa_mbar_init(&mbar_pv_done[s],  1);
        }
        qsa_mbar_init(&mbar_s_ready[0], 1);
        qsa_mbar_init(&mbar_s_ready[1], 1);
        qsa_mbar_init(&mbar_s_free[0],  128);
        qsa_mbar_init(&mbar_s_free[1],  128);
        qsa_mbar_init(&mbar_p_ready[0], 128);
        qsa_mbar_init(&mbar_p_ready[1], 128);
    }
    if (wid == 0) {
        uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_ptr));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sm_addr));
    }

    // 2) Cooperatively load & per-row quantize Q[128, 256] -> 128B-swizzled smQ using Warps 0..7 (256 threads)
    if (wid < 8) {
        const int r_sub = (wid << 2) + (lane >> 3); // 0..31
        const int c32   = lane & 7;                 // 0..7 -> 32 BF16/thread (256 BF16/row)
        const int strip = c32 >> 2;                 // 0..1
        const int sub0  = (c32 & 3) * 2;
        const int sub1  = sub0 + 1;
        const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r  = r0 + r_sub;
            const int tl = r >> 3;
            const int dst_base = (strip * 128 + r) * 128;
            if (tl < tg) {
                const int qh = kvh * 8 + (r & 7);
                const __nv_bfloat16* qp = q_gate + ((size_t)(t_beg + tl) * kQsaQHeads + qh) * 512 + c32 * 32;
                uint32_t qv0[8], qv1[8];
                ld_v8_u32(qp,      qv0);
                ld_v8_u32(qp + 16, qv1);
                const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(qv0);
                const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(qv1);
                float f0[16], f1[16];
                float mx = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 a = __bfloat1622float2(bp0[j]);
                    float2 b = __bfloat1622float2(bp1[j]);
                    f0[j * 2 + 0] = a.x; f0[j * 2 + 1] = a.y;
                    f1[j * 2 + 0] = b.x; f1[j * 2 + 1] = b.y;
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                const float qsc = (mx > 1e-12f) ? (mx / 448.0f) : 0.0f;
                const float inv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
                if (c32 == 0) sm_qsc[r] = qsc * (0.0625f * kLog2E); // fuses 1/sqrt(256) * log2(e)!
                uint32_t p0[4], p1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p0[j] = (uint32_t)f32x2_to_fp8x2_u16(f0[j * 4 + 0] * inv, f0[j * 4 + 1] * inv)
                          | ((uint32_t)f32x2_to_fp8x2_u16(f0[j * 4 + 2] * inv, f0[j * 4 + 3] * inv) << 16);
                    p1[j] = (uint32_t)f32x2_to_fp8x2_u16(f1[j * 4 + 0] * inv, f1[j * 4 + 1] * inv)
                          | ((uint32_t)f32x2_to_fp8x2_u16(f1[j * 4 + 2] * inv, f1[j * 4 + 3] * inv) << 16);
                }
                *reinterpret_cast<uint4*>(smQ + dst_base + (sub0 ^ (r & 7)) * 16) = make_uint4(p0[0], p0[1], p0[2], p0[3]);
                *reinterpret_cast<uint4*>(smQ + dst_base + (sub1 ^ (r & 7)) * 16) = make_uint4(p1[0], p1[1], p1[2], p1[3]);
            } else {
                if (c32 == 0) sm_qsc[r] = 0.0f;
                *reinterpret_cast<uint4*>(smQ + dst_base + (sub0 ^ (r & 7)) * 16) = z4;
                *reinterpret_cast<uint4*>(smQ + dst_base + (sub1 ^ (r & 7)) * 16) = z4;
            }
        }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    const uint32_t tmem_O  = *sm_tmem_ptr;
    const uint32_t tmem_S0 = tmem_O + 256;
    const uint32_t tmem_S1 = tmem_O + 320;

    // =========================================================================
    // WARP GROUP 1 (Warps 4..11, 256 threads): 2-Tile-in-Flight 100% ALL-cp.async.ca Loader!
    //   Signals kv_ready[tile] IMMEDIATELY before waiting on pv_done[tile-1] for tile+2!
    // =========================================================================
    if (wid >= 4 && wid < 12) {
        const int ltid   = tid - 128; // 0..255
        const int bb_sub = ltid >> 3; // 0..31 (32 tokens/iter x 2 iters = 64 tokens!)
        const int c32    = ltid & 7;  // 0..7  (32 bytes/lane = 2x cp.async.ca 16B)
        const int strip  = c32 >> 2;  // 0..1
        const int sub0   = (c32 & 3) * 2;
        const int sub1   = sub0 + 1;
        const int dst_off0_a = (strip * 64 + bb_sub)      * 128 + (sub0 ^ (bb_sub & 7)) * 16;
        const int dst_off1_a = (strip * 64 + bb_sub)      * 128 + (sub1 ^ (bb_sub & 7)) * 16;
        const int dst_off0_b = (strip * 64 + bb_sub + 32) * 128 + (sub0 ^ (bb_sub & 7)) * 16;
        const int dst_off1_b = (strip * 64 + bb_sub + 32) * 128 + (sub1 ^ (bb_sub & 7)) * 16;
        const int blk_sub0   = bb_sub >> 2;
        const int blk_sub1   = (bb_sub + 32) >> 2;
        const int tok_in_blk = bb_sub & 3;
        const bool is_sc_thr = ((bb_sub & 3) == 0) && (c32 == 0);
        const int32_t*  g_blocks = union_blocks + (size_t)g * kMaxU;
        const uint16_t* g_masks  = union_masks  + (size_t)g * kMaxU;

        auto issue_fast_tile = [&](int tile, int st) {
            if (tile >= kStages) {
                qsa_mbar_wait(&mbar_pv_done[st], (uint32_t)(((tile - kStages) / kStages) & 1));
            }
            uint8_t*  sk  = smK + st * (64 * 256);
            uint8_t*  sv  = smV + st * (64 * 256);
            __half*   ks  = sm_ks   + st * 128;
            __half*   vs  = sm_vs   + st * 128;
            uint16_t* msk = sm_mask + st * 64;
            const int blk0 = tile * 16;
            const int gblk0 = __ldg(g_blocks + blk0 + blk_sub0);
            const int gblk1 = __ldg(g_blocks + blk0 + blk_sub1);
            if (ltid < 2) {
                qsa_cp_async_ca16_fast(msk + ltid * 8, g_masks + blk0 + ltid * 8);
            }
            const size_t row_off0 = ((size_t)((gblk0 << 2) + tok_in_blk) * kQsaKVHeads + kvh) * 256 + (size_t)c32 * 32;
            const size_t row_off1 = ((size_t)((gblk1 << 2) + tok_in_blk) * kQsaKVHeads + kvh) * 256 + (size_t)c32 * 32;
            qsa_cp_async_ca16_fast(sk + dst_off0_a, cache.k_fp8 + row_off0);
            qsa_cp_async_ca16_fast(sk + dst_off1_a, cache.k_fp8 + row_off0 + 16);
            qsa_cp_async_ca16_fast(sv + dst_off0_a, cache.v_fp8 + row_off0);
            qsa_cp_async_ca16_fast(sv + dst_off1_a, cache.v_fp8 + row_off0 + 16);
            qsa_cp_async_ca16_fast(sk + dst_off0_b, cache.k_fp8 + row_off1);
            qsa_cp_async_ca16_fast(sk + dst_off1_b, cache.k_fp8 + row_off1 + 16);
            qsa_cp_async_ca16_fast(sv + dst_off0_b, cache.v_fp8 + row_off1);
            qsa_cp_async_ca16_fast(sv + dst_off1_b, cache.v_fp8 + row_off1 + 16);
            if (is_sc_thr) {
                const size_t sc0 = (size_t)(gblk0 << 2) * kQsaKVHeads;
                const size_t sc1 = (size_t)(gblk1 << 2) * kQsaKVHeads;
                qsa_cp_async_ca16_fast(ks + bb_sub * 2,        cache.k_scale + sc0);
                qsa_cp_async_ca16_fast(vs + bb_sub * 2,        cache.v_scale + sc0);
                qsa_cp_async_ca16_fast(ks + (bb_sub + 32) * 2, cache.k_scale + sc1);
                qsa_cp_async_ca16_fast(vs + (bb_sub + 32) * 2, cache.v_scale + sc1);
            }
            asm volatile("cp.async.commit_group;\n");
        };

        auto issue_tail_tile = [&](int tile, int st) {
            if (tile >= kStages) {
                qsa_mbar_wait(&mbar_pv_done[st], (uint32_t)(((tile - kStages) / kStages) & 1));
            }
            uint8_t*  sk  = smK + st * (64 * 256);
            uint8_t*  sv  = smV + st * (64 * 256);
            __half*   ks  = sm_ks   + st * 128;
            __half*   vs  = sm_vs   + st * 128;
            uint16_t* msk = sm_mask + st * 64;
            const int i0 = tile * kTile;
            const int nb = min(kTile, n_kv - i0);
#pragma unroll
            for (int b0 = 0; b0 < kTile; b0 += 32) {
                const int bb = b0 + bb_sub;
                const int off0 = (b0 == 0) ? dst_off0_a : dst_off0_b;
                const int off1 = (b0 == 0) ? dst_off1_a : dst_off1_b;
                if (bb < nb) {
                    const int i = i0 + bb;
                    int kv_pos;
                    uint16_t mask;
                    if (i < u4) {
                        const int blk_idx = i >> 2;
                        kv_pos = (__ldg(g_blocks + blk_idx) << 2) + (i & 3);
                        mask   = __ldg(g_masks + blk_idx);
                    } else {
                        kv_pos = base_tail + (i - u4);
                        uint32_t mm = 0u;
#pragma unroll
                        for (int tt = 0; tt < kG; ++tt) {
                            if (tt < tg) {
                                int p = pos_start + t_beg + tt;
                                if (kv_pos >= ((p + 1) & ~3) && kv_pos <= p) mm |= (1u << tt);
                            }
                        }
                        mask = (uint16_t)mm;
                    }
                    const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256 + (size_t)c32 * 32;
                    cp_async_ca_16(sk + off0, cache.k_fp8 + row_off,      16);
                    cp_async_ca_16(sk + off1, cache.k_fp8 + row_off + 16, 16);
                    cp_async_ca_16(sv + off0, cache.v_fp8 + row_off,      16);
                    cp_async_ca_16(sv + off1, cache.v_fp8 + row_off + 16, 16);
                    if (c32 == 0) {
                        const size_t sc_off = (size_t)kv_pos * kQsaKVHeads + kvh;
                        ks[bb * 2 + kvh] = __ldg(cache.k_scale + sc_off);
                        vs[bb * 2 + kvh] = __ldg(cache.v_scale + sc_off);
                        msk[bb] = mask;
                    }
                } else {
                    cp_async_ca_16(sk + off0, cache.k_fp8, 0);
                    cp_async_ca_16(sk + off1, cache.k_fp8, 0);
                    cp_async_ca_16(sv + off0, cache.v_fp8, 0);
                    cp_async_ca_16(sv + off1, cache.v_fp8, 0);
                    if (c32 == 0) {
                        ks[bb * 2 + kvh] = __float2half(0.0f);
                        vs[bb * 2 + kvh] = __float2half(0.0f);
                        msk[bb] = 0u;
                    }
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };

        auto issue_any = [&](int tile, int st) {
            if (tile < n_fast_tiles) issue_fast_tile(tile, st);
            else                     issue_tail_tile(tile, st);
        };

        // 2-Tile Prologue: keep 2 full async KV tiles in flight at all times!
        issue_any(0, 0);
        if (n_tiles > 1) issue_any(1, 1);

        int stage = 0;
        // Fast steady-state loop: ZERO tile<n_fast_tiles branch on hot path!
        const int fast_loop_end = max(0, n_fast_tiles - 2);
        for (int tile = 0; tile < fast_loop_end; ++tile) {
            asm volatile("cp.async.wait_group 1;\n");
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            qsa_mbar_arrive(&mbar_kv_ready[stage]);
            const int st2 = (stage == 0) ? 2 : (stage - 1);
            issue_fast_tile(tile + 2, st2);
            if (++stage == kStages) stage = 0;
        }
        for (int tile = fast_loop_end; tile < n_tiles; ++tile) {
            if (tile + 1 < n_tiles) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            qsa_mbar_arrive(&mbar_kv_ready[stage]);
            if (tile + 2 < n_tiles) {
                const int st2 = (stage == 0) ? 2 : (stage - 1);
                issue_any(tile + 2, st2);
            }
            if (++stage == kStages) stage = 0;
        }
    }
    // =========================================================================
    // WARP GROUP 2 (Warp 12, single thread lane==0): Async tcgen05 MMA Issuer
    // =========================================================================
    else if (wid == 12) {
        if (lane == 0) {
            const uint32_t idesc_qk = qsa_tc05_idesc_e4m3(128, 64, 0);  // K-major B
            const uint32_t idesc_pv = qsa_tc05_idesc_e4m3(128, 256, 1); // MN-major B (ZERO transpose!)
            auto issue_qk = [&](int t_qk) {
                const int st   = t_qk % kStages;
                const uint32_t kv_par = (uint32_t)((t_qk / kStages) & 1);
                const int sbuf = t_qk & 1;
                qsa_mbar_wait(&mbar_kv_ready[st], kv_par);
                if (t_qk >= 2) {
                    qsa_mbar_wait(&mbar_s_free[sbuf], (uint32_t)(((t_qk - 2) >> 1) & 1));
                }
                const uint32_t tmem_s = sbuf ? tmem_S1 : tmem_S0;
                const uint8_t* sk = smK + st * (64 * 256);
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int strip = ks >> 2, sub32 = ks & 3;
                    const uint64_t da = qsa_tc05_smem_desc(smQ + strip * 128 * 128 + sub32 * 32, 0, 8 * 128, 2);
                    const uint64_t db = qsa_tc05_smem_desc(sk  + strip * 64  * 128 + sub32 * 32, 0, 8 * 128, 2);
                    qsa_tc05_mma_f8(tmem_s, da, db, idesc_qk, (ks > 0) ? 1u : 0u);
                }
                qsa_tc05_commit(&mbar_s_ready[sbuf]);
            };

            issue_qk(0);

            int pv_stage = 0;
            for (int tile = 0; tile < n_tiles; ++tile) {
                if (tile + 1 < n_tiles) {
                    issue_qk(tile + 1);
                }
                qsa_mbar_wait(&mbar_p_ready[tile & 1], (uint32_t)((tile >> 1) & 1));
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint8_t* sp = smP + (tile & 1) * (128 * 64);
                const uint8_t* sv = smV + pv_stage * (64 * 256);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint64_t da = qsa_tc05_smem_desc(sp + ks * 32, 0, 8 * 64, 4);
                    const uint64_t db = qsa_tc05_smem_desc(sv + ks * 32 * 128, 64 * 128, 8 * 128, 2);
                    qsa_tc05_mma_f8(tmem_O, da, db, idesc_pv, (tile > 0 || ks > 0) ? 1u : 0u);
                }
                qsa_tc05_commit(&mbar_pv_done[pv_stage]);
                if (++pv_stage == kStages) pv_stage = 0;
            }
        }
    }
    // =========================================================================
    // WARP GROUP 0 (Warps 0..3, 128 threads): Straight-Line Softmax V4!
    //   - Cooperative 2-elem/lane FP16->FP32 scale conversion OVERLAPPED with TMEM x32 S load!
    //   - Algebraic qsc fusion into Pass 2 FFMA (-128 FP32 ops/tile) + zero c_act branches!
    //   - 16x vref headroom + 4.0 log2 jump threshold + x32 TMEM O rescale!
    // =========================================================================
    else {
        const int r       = tid;       // 0..127 (wid * 32 + lane)
        const int tl      = r >> 3;    // 0..15 token inside group
        const int qh      = kvh * 8 + (r & 7);
        const int tl_base = wid * 4;
        const int loc_tok = lane >> 3; // 0..3 within this warp
        const float qsc   = sm_qsc[r]; // already includes 1/sqrt(256) * log2(e)!
        const float qsc_eff = (qsc > 0.0f) ? qsc : 1.0f;
        const uint4 z4    = make_uint4(0u, 0u, 0u, 0u);
        const int sw_r    = (r >> 1) & 3;
        float* const my_kf = sm_kf + wid * 64;
        float* const my_vf = sm_vf + wid * 64;
        const float4* const kf4 = reinterpret_cast<const float4*>(my_kf);
        const float4* const vf4 = reinterpret_cast<const float4*>(my_vf);

        float m    = -FLT_MAX; // in log2 units!
        float l    = 0.0f;
        float vref = 0.0f;

        auto finish_tile_o_and_p = [&](int tile, const uint4 (&p_u4)[4], float rescale_O, bool need_rescale) {
            if (tile > 0) {
                if (__any_sync(0xFFFFFFFFu, need_rescale)) {
                    const int prev_st = (tile - 1) % kStages;
                    qsa_mbar_wait(&mbar_pv_done[prev_st], (uint32_t)(((tile - 1) / kStages) & 1));
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    const uint32_t o_base = tmem_O + ((wid * 32) << 16);
                    for (int c0 = 0; c0 < 256; c0 += 16) {
                        uint32_t ov[16];
                        qsa_tmem_ld16(o_base + c0, ov);
                        asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                        for (int j = 0; j < 16; ++j) ov[j] = __float_as_uint(__uint_as_float(ov[j]) * rescale_O);
                        qsa_tmem_st16(o_base + c0, ov);
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;\n");
                } else if (tile >= 2) {
                    const int p2_st = (tile - 2) % kStages;
                    qsa_mbar_wait(&mbar_pv_done[p2_st], (uint32_t)(((tile - 2) / kStages) & 1));
                }
            }
            uint8_t* p_row = smP + (tile & 1) * (128 * 64) + r * 64;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                *reinterpret_cast<uint4*>(p_row + (c ^ sw_r) * 16) = p_u4[c];
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            qsa_mbar_arrive(&mbar_p_ready[tile & 1]);
        };

        int stage = 0;
        // ---- FAST LOOP (~99.3% of tiles!): 16-bit block masks + warp-uniform block skip + 2x x32 TMEM S load! ----
        for (int tile = 0; tile < n_fast_tiles; ++tile) {
            const int sbuf = tile & 1;
            qsa_mbar_wait(&mbar_s_ready[sbuf], (uint32_t)((tile >> 1) & 1));
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // Issue 4x x16 TMEM S loads FIRST, overlap with 4x cooperative scale converts + 4x ballot!
            const uint32_t s_base = (sbuf ? tmem_S1 : tmem_S0) + ((wid * 32) << 16);
            uint32_t s_raw[4][16];
            qsa_tmem_ld16(s_base + 0,  s_raw[0]);
            qsa_tmem_ld16(s_base + 16, s_raw[1]);
            qsa_tmem_ld16(s_base + 32, s_raw[2]);
            qsa_tmem_ld16(s_base + 48, s_raw[3]);

            const __half* ks_h = sm_ks + stage * 128 + kvh;
            const __half* vs_h = sm_vs + stage * 128 + kvh;
            my_kf[lane]      = __half2float(ks_h[lane * 2]);
            my_kf[lane + 32] = __half2float(ks_h[(lane + 32) * 2]);
            my_vf[lane]      = __half2float(vs_h[lane * 2]);
            my_vf[lane + 32] = __half2float(vs_h[(lane + 32) * 2]);

            const uint16_t* msk = sm_mask + stage * 64;
            const uint16_t m_blk = (lane < 16) ? msk[lane] : 0u;
            uint32_t my_b16 = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t bit = (uint16_t)(1u << (tl_base + k));
                const uint32_t b16 = __ballot_sync(0xFFFFFFFFu, (m_blk & bit) != 0u);
                if (loc_tok == k) my_b16 = b16;
            }
            if (tl >= tg) my_b16 = 0u;
            __syncwarp();

            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            qsa_mbar_arrive(&mbar_s_free[sbuf]);

            uint4 p_u4[4];
            float rescale_O   = 1.0f;
            bool need_rescale = false;

            if (!__any_sync(0xFFFFFFFFu, my_b16 != 0u)) {
                p_u4[0] = z4; p_u4[1] = z4; p_u4[2] = z4; p_u4[3] = z4;
            } else {
                // Pass 1 (100% straight-line, 16x float4 LDS.128, 16 block mask tests, 1 FMUL/elem!)
                float tm = -1e20f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int blk = c * 4 + b;
                        const float4 ks4 = kf4[blk];
                        const bool vb = (my_b16 & (1u << blk)) != 0u;
                        const int j0 = b << 2;
                        const float s0 = vb ? (__uint_as_float(s_raw[c][j0 + 0]) * ks4.x) : -1e20f;
                        const float s1 = vb ? (__uint_as_float(s_raw[c][j0 + 1]) * ks4.y) : -1e20f;
                        const float s2 = vb ? (__uint_as_float(s_raw[c][j0 + 2]) * ks4.z) : -1e20f;
                        const float s3 = vb ? (__uint_as_float(s_raw[c][j0 + 3]) * ks4.w) : -1e20f;
                        s_raw[c][j0 + 0] = __float_as_uint(s0);
                        s_raw[c][j0 + 1] = __float_as_uint(s1);
                        s_raw[c][j0 + 2] = __float_as_uint(s2);
                        s_raw[c][j0 + 3] = __float_as_uint(s3);
                        tm = fmaxf(tm, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
                    }
                }

                const bool my_has_valid = (my_b16 != 0u);
                const float tm_q        = my_has_valid ? (tm * qsc_eff) : -1e20f;
                const bool first_tile   = (m == -FLT_MAX);
                const bool big_jump     = my_has_valid && (first_tile || (tm_q > m + 4.0f));
                const float new_m       = my_has_valid ? (big_jump ? tm_q : m) : m;
                const float al          = (!my_has_valid) ? 1.0f : (first_tile ? 0.0f : (big_jump ? qsa_ex2_approx(m - new_m) : 1.0f));
                const float neg_new_m   = my_has_valid ? -new_m : -1e20f;

                // Pass 2 (100% branchless, FFMA fuses *qsc_eff - new_m, float4 LDS.128 v_scale!)
                float tl_sum      = 0.0f;
                float tile_pv_max = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const float4 vs4 = vf4[c * 4 + b];
                        const int j0 = b << 2;
                        const float p0 = qsa_ex2_approx(fmaf(__uint_as_float(s_raw[c][j0 + 0]), qsc_eff, neg_new_m));
                        const float p1 = qsa_ex2_approx(fmaf(__uint_as_float(s_raw[c][j0 + 1]), qsc_eff, neg_new_m));
                        const float p2 = qsa_ex2_approx(fmaf(__uint_as_float(s_raw[c][j0 + 2]), qsc_eff, neg_new_m));
                        const float p3 = qsa_ex2_approx(fmaf(__uint_as_float(s_raw[c][j0 + 3]), qsc_eff, neg_new_m));
                        tl_sum += (p0 + p1) + (p2 + p3);
                        const float pv0 = p0 * vs4.x, pv1 = p1 * vs4.y, pv2 = p2 * vs4.z, pv3 = p3 * vs4.w;
                        s_raw[c][j0 + 0] = __float_as_uint(pv0);
                        s_raw[c][j0 + 1] = __float_as_uint(pv1);
                        s_raw[c][j0 + 2] = __float_as_uint(pv2);
                        s_raw[c][j0 + 3] = __float_as_uint(pv3);
                        tile_pv_max = fmaxf(tile_pv_max, fmaxf(fmaxf(pv0, pv1), fmaxf(pv2, pv3)));
                    }
                }

                // 16x vref headroom -> practically eliminates TMEM O rescales while keeping full FP8 normal precision!
                float new_vref = vref;
                if (my_has_valid) {
                    if (first_tile) {
                        new_vref = 16.0f * tile_pv_max;
                    } else if (big_jump || (tile_pv_max > al * vref)) {
                        new_vref = fmaxf(al * vref, 16.0f * tile_pv_max);
                    } else if (al < 1.0f) {
                        new_vref = al * vref;
                    }
                    if (l > 0.0f && new_vref > 0.0f) {
                        rescale_O    = (al * vref) / new_vref;
                        need_rescale = (rescale_O < 0.999999f);
                    }
                    l    = fmaf(l, al, tl_sum);
                    m    = new_m;
                    vref = new_vref;
                }

                // Pass 3 (100% straight-line FP8 quant -> uint4!)
                const float inv_pv = (my_has_valid && new_vref > 1e-30f) ? (448.0f / new_vref) : 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t w[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        w[q] = (uint32_t)f32x2_to_fp8x2_u16(__uint_as_float(s_raw[c][q * 4 + 0]) * inv_pv,
                                                            __uint_as_float(s_raw[c][q * 4 + 1]) * inv_pv)
                             | ((uint32_t)f32x2_to_fp8x2_u16(__uint_as_float(s_raw[c][q * 4 + 2]) * inv_pv,
                                                             __uint_as_float(s_raw[c][q * 4 + 3]) * inv_pv) << 16);
                    }
                    p_u4[c] = make_uint4(w[0], w[1], w[2], w[3]);
                }
            }

            finish_tile_o_and_p(tile, p_u4, rescale_O, need_rescale);
            if (++stage == kStages) stage = 0;
        }

        // ---- TAIL LOOP (last 1-2 tiles only): exact per-token causal masks! ----
        for (int tile = n_fast_tiles; tile < n_tiles; ++tile) {
            const int sbuf = tile & 1;
            qsa_mbar_wait(&mbar_s_ready[sbuf], (uint32_t)((tile >> 1) & 1));
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            const uint32_t s_base = (sbuf ? tmem_S1 : tmem_S0) + ((wid * 32) << 16);
            uint32_t s_raw[4][16];
            qsa_tmem_ld16(s_base + 0,  s_raw[0]);
            qsa_tmem_ld16(s_base + 16, s_raw[1]);
            qsa_tmem_ld16(s_base + 32, s_raw[2]);
            qsa_tmem_ld16(s_base + 48, s_raw[3]);

            const __half* ks_h = sm_ks + stage * 128 + kvh;
            const __half* vs_h = sm_vs + stage * 128 + kvh;
            my_kf[lane]      = __half2float(ks_h[lane * 2]);
            my_kf[lane + 32] = __half2float(ks_h[(lane + 32) * 2]);
            my_vf[lane]      = __half2float(vs_h[lane * 2]);
            my_vf[lane + 32] = __half2float(vs_h[(lane + 32) * 2]);

            const uint16_t* msk = sm_mask + stage * 64;
            const uint16_t m_lo = msk[lane];
            const uint16_t m_hi = msk[lane + 32];
            uint32_t my_lo = 0u, my_hi = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t bit = (uint16_t)(1u << (tl_base + k));
                const uint32_t blo = __ballot_sync(0xFFFFFFFFu, (m_lo & bit) != 0u);
                const uint32_t bhi = __ballot_sync(0xFFFFFFFFu, (m_hi & bit) != 0u);
                if (loc_tok == k) { my_lo = blo; my_hi = bhi; }
            }
            if (tl >= tg) { my_lo = 0u; my_hi = 0u; }
            __syncwarp();

            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            qsa_mbar_arrive(&mbar_s_free[sbuf]);

            uint4 p_u4[4];
            float rescale_O   = 1.0f;
            bool need_rescale = false;

            if (!__any_sync(0xFFFFFFFFu, (my_lo | my_hi) != 0u)) {
                p_u4[0] = z4; p_u4[1] = z4; p_u4[2] = z4; p_u4[3] = z4;
            } else {
                const uint16_t cm[4] = {
                    (uint16_t)(my_lo & 0xFFFFu), (uint16_t)(my_lo >> 16),
                    (uint16_t)(my_hi & 0xFFFFu), (uint16_t)(my_hi >> 16)
                };
                float tm = -1e20f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t mask_c = cm[c];
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float sc = (mask_c & (1u << j)) ? (__uint_as_float(s_raw[c][j]) * my_kf[c * 16 + j]) : -1e20f;
                        s_raw[c][j] = __float_as_uint(sc);
                        tm = fmaxf(tm, sc);
                    }
                }

                const bool my_has_valid = ((my_lo | my_hi) != 0u);
                const float tm_q        = my_has_valid ? (tm * qsc_eff) : -1e20f;
                const bool first_tile   = (m == -FLT_MAX);
                const bool big_jump     = my_has_valid && (first_tile || (tm_q > m + 4.0f));
                const float new_m       = my_has_valid ? (big_jump ? tm_q : m) : m;
                const float al          = (!my_has_valid) ? 1.0f : (first_tile ? 0.0f : (big_jump ? qsa_ex2_approx(m - new_m) : 1.0f));
                const float neg_new_m   = my_has_valid ? -new_m : -1e20f;

                float tl_sum      = 0.0f;
                float tile_pv_max = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float p  = qsa_ex2_approx(fmaf(__uint_as_float(s_raw[c][j]), qsc_eff, neg_new_m));
                        tl_sum += p;
                        const float pv = p * my_vf[c * 16 + j];
                        s_raw[c][j] = __float_as_uint(pv);
                        tile_pv_max = fmaxf(tile_pv_max, pv);
                    }
                }

                float new_vref = vref;
                if (my_has_valid) {
                    if (first_tile) {
                        new_vref = 16.0f * tile_pv_max;
                    } else if (big_jump || (tile_pv_max > al * vref)) {
                        new_vref = fmaxf(al * vref, 16.0f * tile_pv_max);
                    } else if (al < 1.0f) {
                        new_vref = al * vref;
                    }
                    if (l > 0.0f && new_vref > 0.0f) {
                        rescale_O    = (al * vref) / new_vref;
                        need_rescale = (rescale_O < 0.999999f);
                    }
                    l    = fmaf(l, al, tl_sum);
                    m    = new_m;
                    vref = new_vref;
                }

                const float inv_pv = (my_has_valid && new_vref > 1e-30f) ? (448.0f / new_vref) : 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t w[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        w[q] = (uint32_t)f32x2_to_fp8x2_u16(__uint_as_float(s_raw[c][q * 4 + 0]) * inv_pv,
                                                            __uint_as_float(s_raw[c][q * 4 + 1]) * inv_pv)
                             | ((uint32_t)f32x2_to_fp8x2_u16(__uint_as_float(s_raw[c][q * 4 + 2]) * inv_pv,
                                                             __uint_as_float(s_raw[c][q * 4 + 3]) * inv_pv) << 16);
                    }
                    p_u4[c] = make_uint4(w[0], w[1], w[2], w[3]);
                }
            }

            finish_tile_o_and_p(tile, p_u4, rescale_O, need_rescale);
            if (++stage == kStages) stage = 0;
        }

        const int last_st = (n_tiles - 1) % kStages;
        qsa_mbar_wait(&mbar_pv_done[last_st], (uint32_t)(((n_tiles - 1) / kStages) & 1));
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        const float final_scale = (l > 0.0f) ? ((vref / 448.0f) / l) : 0.0f;
        const uint32_t o_base   = tmem_O + ((wid * 32) << 16);
        const __nv_bfloat16* g_ptr = (tl < tg) ? (q_gate + ((size_t)(t_beg + tl) * kQsaQHeads + qh) * 512 + 256) : nullptr;
        __nv_bfloat16*       o_ptr = (tl < tg) ? (attn_out + ((size_t)(t_beg + tl) * kQsaQHeads + qh) * 256) : nullptr;
        float row_amax = 0.0f;
        for (int c0 = 0; c0 < 256; c0 += 16) {
            uint32_t ov[16];
            qsa_tmem_ld16(o_base + c0, ov);
            uint32_t gv[8];
            if (tl < tg) ld_v8_u32(g_ptr + c0, gv);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            if (tl < tg) {
                const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv);
                uint32_t out_v[8];
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out_v);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 gf = __bfloat1622float2(gp[j]);
                    float y0 = __uint_as_float(ov[j * 2 + 0]) * final_scale * sigmoid_f32(gf.x);
                    float y1 = __uint_as_float(ov[j * 2 + 1]) * final_scale * sigmoid_f32(gf.y);
                    op[j] = __floats2bfloat162_rn(y0, y1);
                    if (d_part_amax != nullptr) {
                        float2 rf = __bfloat1622float2(op[j]);
                        row_amax = fmaxf(row_amax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
                    }
                }
                reinterpret_cast<uint4*>(o_ptr + c0)[0] = make_uint4(out_v[0], out_v[1], out_v[2], out_v[3]);
                reinterpret_cast<uint4*>(o_ptr + c0)[1] = make_uint4(out_v[4], out_v[5], out_v[6], out_v[7]);
            }
        }
        if (d_part_amax != nullptr) {
            float mx = warp_reduce_max(row_amax);
            if (lane == 0 && mx > 0.0f) {
                atomicMax(reinterpret_cast<unsigned int*>(d_part_amax + (((g * 2 + kvh) * 4 + wid) & 127)),
                          __float_as_uint(mx));
            }
        }
    }

    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_O));
    }
#else
    (void)q_gate; (void)cache; (void)union_blocks; (void)union_masks; (void)union_cnt; (void)attn_out; (void)pos_start; (void)T; (void)d_part_amax;
#endif
}

void run_qsa_flash_tcgen05_g16(const __nv_bfloat16* q_gate,
                               const QsaLayerCache& cache,
                               const int32_t* topk_groups,
                               void* scratch_buf,
                               __nv_bfloat16* attn_out,
                               int pos_start, int T,
                               cudaStream_t stream,
                               float* d_part_amax = nullptr) {
    constexpr int kG         = 16;
    constexpr int kMaxU      = kG * kIdxTopBlocks; // 8192
    constexpr int kBuildSmem = (kMaxU * 2) * (int)(sizeof(int32_t) + sizeof(uint32_t)); // 128 KiB
    constexpr int kTc05Smem  = 152064 + 128; // 152,192 B (148.6 KiB, 1024B-aligned offset 0, double-buffered smP + per-warp f32 scales!)

    static bool attr_set = false;
    if (!attr_set) {
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_build_union_flash<kG>,        cudaFuncAttributeMaxDynamicSharedMemorySize, kBuildSmem));
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_build_union_flash_direct<kG>, cudaFuncAttributeMaxDynamicSharedMemorySize, kBuildSmem));
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_flash_tcgen05_g16,            cudaFuncAttributeMaxDynamicSharedMemorySize, kTc05Smem));
        attr_set = true;
    }

    const int n_grp = (T + kG - 1) / kG;
    auto align256 = [](size_t b) { return (b + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(scratch_buf);
    size_t off = 0;
    auto take = [&](size_t b) { uint8_t* p = base + off; off += align256(b); return p; };

    auto* union_blocks = reinterpret_cast<int32_t*>(take((size_t)n_grp * kMaxU * sizeof(int32_t)));
    auto* union_masks  = reinterpret_cast<uint16_t*>(take((size_t)n_grp * kMaxU * sizeof(uint16_t)));
    auto* union_cnt    = reinterpret_cast<int32_t*>(take((size_t)n_grp * sizeof(int32_t)));

    static int sp_tc = 0;
    const bool do_sp = subprof_enabled() && (T >= 2048) && (pos_start >= 18000) && ((++sp_tc % 10) == 5);
    cudaEvent_t ev0, ev1, ev2;
    if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2); cudaEventRecord(ev0, stream); }

    const int max_blk_all = (pos_start + T) >> 2;
    if (max_blk_all <= 65536) {
        const int direct_smem = std::max(16, ((max_blk_all + 7) >> 3) * 16);
        k_qsa_build_union_flash_direct<kG><<<n_grp, 512, direct_smem, stream>>>(
            topk_groups, union_blocks, union_masks, union_cnt, pos_start, T);
    } else {
        k_qsa_build_union_flash<kG><<<n_grp, 512, kBuildSmem, stream>>>(
            topk_groups, union_blocks, union_masks, union_cnt, pos_start, T);
    }
    if (do_sp) cudaEventRecord(ev1, stream);

    k_qsa_flash_tcgen05_g16<<<dim3(2, n_grp), 416, kTc05Smem, stream>>>(
        q_gate, cache, union_blocks, union_masks, union_cnt, attn_out, pos_start, T, d_part_amax);

    if (do_sp) {
        cudaEventRecord(ev2, stream);
        cudaEventSynchronize(ev2);
        float t_ub = 0.0f, t_fl = 0.0f;
        cudaEventElapsedTime(&t_ub, ev0, ev1);
        cudaEventElapsedTime(&t_fl, ev1, ev2);
        std::vector<int32_t> hcnt(n_grp);
        CUDA_CHECK(cudaMemcpy(hcnt.data(), union_cnt, (size_t)n_grp * 4, cudaMemcpyDeviceToHost));
        long long sum_u = 0; int max_u = 0;
        for (int u : hcnt) { sum_u += u; if (u > max_u) max_u = u; }
        fprintf(stderr, "[subprof QSA_FLASH_TCGEN05_G16 x10 pos=%d] total=%.2fms | avgU=%lld maxU=%d | ub=%.2f flash=%.2f\n",
                pos_start, 10.0f * (t_ub + t_fl), sum_u / std::max(1, n_grp), max_u, 10.0f * t_ub, 10.0f * t_fl);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    }
}

// ============================================================================
// 5E. Blackwell sm_110a O(1)-Context Zero-Union Flash-Sparse G=1 Attention!
//     - CONSTANT 512 blocks (2048 KV tokens = 64 tiles) at ANY context (4K..262K..1M)!
//     - ZERO union build, ZERO masking, ZERO wasted FLOPs, ZERO intermediate buffers!
//     - 4 warps (128 threads), <=56 regs/thread, 35.5 KiB SMEM -> 6 CTAs/SM (84 CTAs = 42 tokens x 2 kvh)!
//     - dim3(2, T) grid -> 42 consecutive tokens x 2 kvh run concurrently -> working set (~17 MiB)
//       FITS 100% IN THOR'S 24 MiB L2 CACHE!
//     - 3-barrier hazard-free pipeline (PV overlaps next tile's 256-bit ld_v8_u32 KV loads!)
// ============================================================================
__global__ void __launch_bounds__(128, 6)
k_qsa_flash_g1_fp8(const __nv_bfloat16* __restrict__ q_gate,      // [T, 16, 512]
                   const QsaLayerCache cache,
                   const int32_t* __restrict__ topk_groups,       // [T, 512]
                   __nv_bfloat16* __restrict__ attn_out,          // [T, 16, 256]
                   int pos_start) {
    constexpr int kTile    = 32;
    constexpr int kQStride = 68; // 272B -> ZERO bank conflicts!
    constexpr int kVtS     = 12; // 48B  -> ZERO bank conflicts!

    const int kvh  = blockIdx.x; // 0..1 (scheduled side-by-side for L2 sharing!)
    const int t    = blockIdx.y; // 0..T-1
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;  // 0..7
    const int tid  = lane & 3;   // 0..3

    const int pos           = pos_start + t;
    const int total_causal  = pos + 1;
    const int n_comp_groups = total_causal >> 2;
    const bool is_sparse    = (n_comp_groups > kIdxTopBlocks);
    const int tail_start    = n_comp_groups << 2;
    const int tail_len      = total_causal - tail_start;
    const int n_attend      = is_sparse ? (kIdxBudget + tail_len) : total_causal;

    __shared__ uint32_t sm_q[8 * kQStride];     //  2,176 B
    __shared__ uint32_t sm_k[kTile * kQStride]; //  8,704 B
    __shared__ uint32_t sm_vtmp[kTile * 65];    //  8,320 B (0 bank conflicts!)
    __shared__ uint32_t sm_vt[256 * kVtS];      // 12,288 B
    __shared__ float    sm_s[4][kTile][9];      //  4,608 B
    __shared__ uint32_t sm_p[8 * kVtS];         //    384 B
    __shared__ float    sm_qsc[8];
    __shared__ float    sm_ksc[kTile];
    __shared__ float    sm_vsc[kTile];
    __shared__ float    sm_m[8];
    __shared__ float    sm_l[8];
    __shared__ float    sm_alpha[8];
    __shared__ float    sm_psc[8];

    // 1) Quantize all 8 Q heads (2 heads per warp, per-head FP8 scale, pre-fold 1/sqrt(256)=0.0625)
#pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        const int q  = wid * 2 + qi;
        const int qh = kvh * 8 + q;
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
            q_gate + ((size_t)t * kQsaQHeads + qh) * 512) + lane);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(qp[0]);
        float2 f1 = __bfloat1622float2(qp[1]);
        float2 f2 = __bfloat1622float2(qp[2]);
        float2 f3 = __bfloat1622float2(qp[3]);
        float mx = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                         fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        mx = warp_reduce_max(mx);
        const float q_sc  = (mx > 1e-12f) ? (mx / 448.0f) : 1.0f;
        const float inv_q = 1.0f / q_sc;
        if (lane == 0) {
            sm_qsc[q] = q_sc * 0.0625f;
            sm_m[q]   = -FLT_MAX;
            sm_l[q]   = 0.0f;
        }
        uint16_t e0 = f32x2_to_fp8x2_u16(f0.x * inv_q, f0.y * inv_q);
        uint16_t e1 = f32x2_to_fp8x2_u16(f1.x * inv_q, f1.y * inv_q);
        uint16_t e2 = f32x2_to_fp8x2_u16(f2.x * inv_q, f2.y * inv_q);
        uint16_t e3 = f32x2_to_fp8x2_u16(f3.x * inv_q, f3.y * inv_q);
        uint32_t* dst = sm_q + q * kQStride + lane * 2;
        dst[0] = (uint32_t)e0 | ((uint32_t)e1 << 16);
        dst[1] = (uint32_t)e2 | ((uint32_t)e3 << 16);
    }

    float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    const int32_t* my_topk = topk_groups + (size_t)t * kIdxTopBlocks;
    const int b_sub = threadIdx.x >> 3; // 0..15 (16 KV tokens/pass!)
    const int c_v8  = threadIdx.x & 7;  // 0..7  (32B * 8 = 256B!)
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);

    for (int i0 = 0; i0 < n_attend; i0 += kTile) {
        const int nb = min(kTile, n_attend - i0);

        // Step 1: 2-pass 256-bit ld_v8_u32 + STS.128 load of 32 KV tokens!
#pragma unroll
        for (int b0 = 0; b0 < kTile; b0 += 16) {
            const int bb = b0 + b_sub;
            uint4*    kd = reinterpret_cast<uint4*>(sm_k + bb * kQStride + c_v8 * 8);
            uint32_t* vd = sm_vtmp + bb * 65 + c_v8 * 8;
            if (bb < nb) {
                const int i = i0 + bb;
                int kv_pos;
                if (!is_sparse) kv_pos = i;
                else if (i < kIdxBudget) kv_pos = (__ldg(my_topk + (i >> 2)) << 2) + (i & 3);
                else kv_pos = tail_start + (i - kIdxBudget);
                const size_t row_off = ((size_t)kv_pos * kQsaKVHeads + kvh) * 256 + (size_t)c_v8 * 32;
                uint32_t kv[8], vv[8];
                ld_v8_u32(cache.k_fp8 + row_off, kv);
                ld_v8_u32(cache.v_fp8 + row_off, vv);
                kd[0] = make_uint4(kv[0], kv[1], kv[2], kv[3]);
                kd[1] = make_uint4(kv[4], kv[5], kv[6], kv[7]);
#pragma unroll
                for (int j = 0; j < 8; ++j) vd[j] = vv[j];
                if (c_v8 == 0) {
                    const size_t sc_off = (size_t)kv_pos * kQsaKVHeads + kvh;
                    sm_ksc[bb] = __half2float(__ldg(cache.k_scale + sc_off));
                    sm_vsc[bb] = __half2float(__ldg(cache.v_scale + sc_off));
                }
            } else {
                kd[0] = z4; kd[1] = z4;
#pragma unroll
                for (int j = 0; j < 8; ++j) vd[j] = 0u;
                if (c_v8 == 0) { sm_ksc[bb] = 0.0f; sm_vsc[bb] = 0.0f; }
            }
        }
        __syncthreads(); // Barrier 1: sm_k, sm_vtmp, sm_q ready; previous PV finished reading sm_vt!

        // Step 2: Conflict-free 4-iter 4x4 __byte_perm transpose sm_vtmp[32][65] -> sm_vt[256][12] AND QK^T!
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int blk = it * 128 + threadIdx.x;
            const int c4  = blk & 7;  // 0..7 -> 0-way reads on sm_vtmp!
            const int dw  = blk >> 3; // 0..63 -> 2-way writes on sm_vt (vs 16-way)!
            const int r0  = c4 * 4;
            const uint32_t v0 = sm_vtmp[(r0 + 0) * 65 + dw];
            const uint32_t v1 = sm_vtmp[(r0 + 1) * 65 + dw];
            const uint32_t v2 = sm_vtmp[(r0 + 2) * 65 + dw];
            const uint32_t v3 = sm_vtmp[(r0 + 3) * 65 + dw];
            const uint32_t t01_lo = __byte_perm(v0, v1, 0x5140u);
            const uint32_t t23_lo = __byte_perm(v2, v3, 0x5140u);
            const uint32_t t01_hi = __byte_perm(v0, v1, 0x7362u);
            const uint32_t t23_hi = __byte_perm(v2, v3, 0x7362u);
            const int d0 = dw * 4;
            sm_vt[(d0 + 0) * kVtS + c4] = __byte_perm(t01_lo, t23_lo, 0x5410u);
            sm_vt[(d0 + 1) * kVtS + c4] = __byte_perm(t01_lo, t23_lo, 0x7632u);
            sm_vt[(d0 + 2) * kVtS + c4] = __byte_perm(t01_hi, t23_hi, 0x5410u);
            sm_vt[(d0 + 3) * kVtS + c4] = __byte_perm(t01_hi, t23_hi, 0x7632u);
        }

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int c0 = (wid * 2 + ki) * 8 + tid;
            const int c4 = c0 + 4;
            const uint32_t b0 = sm_q[gid * kQStride + c0];
            const uint32_t b1 = sm_q[gid * kQStride + c4];
            uint32_t a0[4] = {
                sm_k[gid * kQStride + c0],       sm_k[(gid + 8) * kQStride + c0],
                sm_k[gid * kQStride + c4],       sm_k[(gid + 8) * kQStride + c4]
            };
            mma_e4m3_m16n8k32(s0, a0, b0, b1);
            uint32_t a1[4] = {
                sm_k[(gid + 16) * kQStride + c0], sm_k[(gid + 24) * kQStride + c0],
                sm_k[(gid + 16) * kQStride + c4], sm_k[(gid + 24) * kQStride + c4]
            };
            mma_e4m3_m16n8k32(s1, a1, b0, b1);
        }
        sm_s[wid][gid     ][tid * 2 + 0] = s0[0];
        sm_s[wid][gid     ][tid * 2 + 1] = s0[1];
        sm_s[wid][gid + 8 ][tid * 2 + 0] = s0[2];
        sm_s[wid][gid + 8 ][tid * 2 + 1] = s0[3];
        sm_s[wid][gid + 16][tid * 2 + 0] = s1[0];
        sm_s[wid][gid + 16][tid * 2 + 1] = s1[1];
        sm_s[wid][gid + 24][tid * 2 + 0] = s1[2];
        sm_s[wid][gid + 24][tid * 2 + 1] = s1[3];
        __syncthreads(); // Barrier 2: BOTH sm_vt AND sm_s ready!

        // Step 3: 128-thread parallel online softmax + hardware PTX FP8 P*V_scale quant!
        const float ks_lane = (lane < nb) ? sm_ksc[lane] : 0.0f;
        const float vs_lane = (lane < nb) ? sm_vsc[lane] : 0.0f;
#pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
            const int q = wid * 2 + qi;
            const float s = (lane < nb)
                ? ((sm_s[0][lane][q] + sm_s[1][lane][q] + sm_s[2][lane][q] + sm_s[3][lane][q]) * sm_qsc[q] * ks_lane)
                : -FLT_MAX;
            const float tm    = warp_reduce_max(s);
            const float old_m = sm_m[q];
            const float new_m = fmaxf(old_m, tm);
            const float al    = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m);
            const float p     = (lane < nb && new_m != -FLT_MAX) ? __expf(s - new_m) : 0.0f;
            const float tl    = warp_reduce_sum(p);
            const float pv    = p * vs_lane;
            const float pmx   = warp_reduce_max(pv);
            const float psc   = (pmx > 1e-12f) ? (pmx / 448.0f) : 0.0f;
            const float inv_p = (psc > 0.0f)   ? (1.0f / psc)   : 0.0f;
            const uint32_t pb  = (uint32_t)(f32x2_to_fp8x2_u16(pv * inv_p, 0.0f) & 0xFFu);
            const uint32_t pb1 = __shfl_down_sync(0xFFFFFFFFu, pb, 1);
            const uint32_t pb2 = __shfl_down_sync(0xFFFFFFFFu, pb, 2);
            const uint32_t pb3 = __shfl_down_sync(0xFFFFFFFFu, pb, 3);
            if ((lane & 3) == 0) {
                sm_p[q * kVtS + (lane >> 2)] = pb | (pb1 << 8) | (pb2 << 16) | (pb3 << 24);
            }
            if (lane == 0) {
                sm_alpha[q] = al;
                sm_psc[q]   = psc;
                sm_l[q]     = fmaf(sm_l[q], al, tl);
                sm_m[q]     = new_m;
            }
        }
        __syncthreads(); // Barrier 3: sm_p, sm_alpha, sm_psc ready; sm_k/sm_vtmp/sm_ksc/sm_vsc free for next tile!

        // Step 4: Split-Dv FP8 PV (ONLY 4 mma_e4m3_m16n8k32 per warp!)
        const float al0 = sm_alpha[tid * 2 + 0], al1 = sm_alpha[tid * 2 + 1];
        const float ps0 = sm_psc[tid * 2 + 0],   ps1 = sm_psc[tid * 2 + 1];
        const uint32_t pb0 = sm_p[gid * kVtS + tid];
        const uint32_t pb1 = sm_p[gid * kVtS + tid + 4];
#pragma unroll
        for (int dv_t = 0; dv_t < 4; ++dv_t) {
            const int dv0 = wid * 64 + dv_t * 16 + gid, dv1 = dv0 + 8;
            uint32_t va[4] = {
                sm_vt[dv0 * kVtS + tid],     sm_vt[dv1 * kVtS + tid],
                sm_vt[dv0 * kVtS + tid + 4], sm_vt[dv1 * kVtS + tid + 4]
            };
            float to[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_e4m3_m16n8k32(to, va, pb0, pb1);
            acc[dv_t][0] = fmaf(acc[dv_t][0], al0, to[0] * ps0);
            acc[dv_t][1] = fmaf(acc[dv_t][1], al1, to[1] * ps1);
            acc[dv_t][2] = fmaf(acc[dv_t][2], al0, to[2] * ps0);
            acc[dv_t][3] = fmaf(acc[dv_t][3], al1, to[3] * ps1);
        }
    }

    // 5) Fused epilogue: normalize + * sigmoid(gate) -> attn_out!
    const int q0 = tid * 2 + 0, q1 = q0 + 1;
    const int qh0 = kvh * 8 + q0, qh1 = kvh * 8 + q1;
    const float inv_l0 = (sm_l[q0] > 0.0f) ? (1.0f / sm_l[q0]) : 0.0f;
    const float inv_l1 = (sm_l[q1] > 0.0f) ? (1.0f / sm_l[q1]) : 0.0f;
    const __nv_bfloat16* g_ptr0 = q_gate + ((size_t)t * kQsaQHeads + qh0) * 512 + 256;
    const __nv_bfloat16* g_ptr1 = q_gate + ((size_t)t * kQsaQHeads + qh1) * 512 + 256;
    __nv_bfloat16* o_ptr0 = attn_out + ((size_t)t * kQsaQHeads + qh0) * 256;
    __nv_bfloat16* o_ptr1 = attn_out + ((size_t)t * kQsaQHeads + qh1) * 256;
#pragma unroll
    for (int dv_t = 0; dv_t < 4; ++dv_t) {
        const int dv0 = wid * 64 + dv_t * 16 + gid, dv1 = dv0 + 8;
        o_ptr0[dv0] = f32_to_bf16(acc[dv_t][0] * inv_l0 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr0 + dv0))));
        o_ptr1[dv0] = f32_to_bf16(acc[dv_t][1] * inv_l1 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr1 + dv0))));
        o_ptr0[dv1] = f32_to_bf16(acc[dv_t][2] * inv_l0 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr0 + dv1))));
        o_ptr1[dv1] = f32_to_bf16(acc[dv_t][3] * inv_l1 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr1 + dv1))));
    }
}

__global__ void __launch_bounds__(128, 4)
k_qsa_flash_g1_f16(const __nv_bfloat16* __restrict__ q_gate,      // [T, 16, 512]
                   const QsaLayerCache cache,
                   const int32_t* __restrict__ topk_groups,       // [T, 512]
                   __nv_bfloat16* __restrict__ attn_out,          // [T, 16, 256]
                   int pos_start) {
    constexpr int kTile = 32;
    constexpr int kKS   = 264;
    constexpr int kVtS  = 34;

    const int kvh  = blockIdx.x;
    const int t    = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int pos           = pos_start + t;
    const int total_causal  = pos + 1;
    const int n_comp_groups = total_causal >> 2;
    const bool is_sparse    = (n_comp_groups > kIdxTopBlocks);
    const int tail_start    = n_comp_groups << 2;
    const int tail_len      = total_causal - tail_start;
    const int n_attend      = is_sparse ? (kIdxBudget + tail_len) : total_causal;

    __shared__ __half sm_q[8][kKS];
    __shared__ __half sm_k[kTile][kKS];
    __shared__ __half sm_vt[256][kVtS];
    __shared__ float  sm_s[4][kTile][9];
    __shared__ __half sm_p[8][kVtS];
    __shared__ float  sm_m[8], sm_l[8], sm_alpha[8];

    for (int idx = threadIdx.x; idx < 8 * 128; idx += 128) {
        int q = idx >> 7, d2 = (idx & 127) * 2, qh = kvh * 8 + q;
        const __nv_bfloat162 q2 = *reinterpret_cast<const __nv_bfloat162*>(
            q_gate + ((size_t)t * kQsaQHeads + qh) * 512 + d2);
        float2 qf = __bfloat1622float2(q2);
        qf.x = fminf(fmaxf(qf.x * 0.0625f, -65000.0f), 65000.0f);
        qf.y = fminf(fmaxf(qf.y * 0.0625f, -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(&sm_q[q][d2]) = __float22half2_rn(qf);
    }
    if (threadIdx.x < 8) { sm_m[threadIdx.x] = -FLT_MAX; sm_l[threadIdx.x] = 0.0f; }
    __syncthreads();

    float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    const int32_t* my_topk = topk_groups + (size_t)t * kIdxTopBlocks;
    const int b_sub = threadIdx.x >> 4;
    const int c_u4  = threadIdx.x & 15;
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);
    const __half z_h = __float2half(0.0f);

    for (int i0 = 0; i0 < n_attend; i0 += kTile) {
        const int nb = min(kTile, n_attend - i0);
#pragma unroll
        for (int b0 = 0; b0 < kTile; b0 += 8) {
            const int bb = b0 + b_sub;
            if (bb < nb) {
                const int i = i0 + bb;
                int kv_pos;
                if (!is_sparse) kv_pos = i;
                else if (i < kIdxBudget) kv_pos = (__ldg(my_topk + (i >> 2)) << 2) + (i & 3);
                else kv_pos = tail_start + (i - kIdxBudget);
                qsa_load_kv16_to_smem<kVtS>(cache, kv_pos, kvh, bb, c_u4, sm_k[bb], &sm_vt[0][0]);
            } else {
                reinterpret_cast<uint4*>(sm_k[bb] + c_u4 * 16)[0] = z4;
                reinterpret_cast<uint4*>(sm_k[bb] + c_u4 * 16)[1] = z4;
#pragma unroll
                for (int j = 0; j < 16; ++j) sm_vt[c_u4 * 16 + j][bb] = z_h;
            }
        }
        __syncthreads();

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int br = mt * 16;
            float s_part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int c0 = wid * 64 + ki * 16 + tid * 2, c8 = c0 + 8;
                uint32_t a[4] = {
                    *reinterpret_cast<const uint32_t*>(&sm_k[br + gid    ][c0]),
                    *reinterpret_cast<const uint32_t*>(&sm_k[br + gid + 8][c0]),
                    *reinterpret_cast<const uint32_t*>(&sm_k[br + gid    ][c8]),
                    *reinterpret_cast<const uint32_t*>(&sm_k[br + gid + 8][c8])
                };
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_q[gid][c0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_q[gid][c8]);
                mma_f16_m16n8k16(s_part, a, b0, b1);
            }
            sm_s[wid][br + gid    ][tid * 2 + 0] = s_part[0];
            sm_s[wid][br + gid    ][tid * 2 + 1] = s_part[1];
            sm_s[wid][br + gid + 8][tid * 2 + 0] = s_part[2];
            sm_s[wid][br + gid + 8][tid * 2 + 1] = s_part[3];
        }
        __syncthreads();

#pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
            const int q = wid * 2 + qi;
            float s = (lane < nb) ? (sm_s[0][lane][q] + sm_s[1][lane][q] + sm_s[2][lane][q] + sm_s[3][lane][q]) : -FLT_MAX;
            float tm = warp_reduce_max(s);
            float old_m = sm_m[q], new_m = fmaxf(old_m, tm);
            float al = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m);
            float p  = (lane < nb && new_m != -FLT_MAX) ? __expf(s - new_m) : 0.0f;
            float tl = warp_reduce_sum(p);
            sm_p[q][lane] = __float2half_rn(p);
            if (lane == 0) { sm_alpha[q] = al; sm_l[q] = fmaf(sm_l[q], al, tl); sm_m[q] = new_m; }
        }
        __syncthreads();

        const float al0 = sm_alpha[tid * 2 + 0], al1 = sm_alpha[tid * 2 + 1];
#pragma unroll
        for (int dv_t = 0; dv_t < 4; ++dv_t) {
            acc[dv_t][0] *= al0; acc[dv_t][1] *= al1; acc[dv_t][2] *= al0; acc[dv_t][3] *= al1;
        }
#pragma unroll
        for (int kb = 0; kb < kTile; kb += 16) {
            const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm_p[gid][kb + tid * 2 + 0]);
            const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sm_p[gid][kb + tid * 2 + 8]);
#pragma unroll
            for (int dv_t = 0; dv_t < 4; ++dv_t) {
                const int dv0 = wid * 64 + dv_t * 16 + gid, dv1 = dv0 + 8;
                uint32_t va[4] = {
                    *reinterpret_cast<const uint32_t*>(&sm_vt[dv0][kb + tid * 2 + 0]),
                    *reinterpret_cast<const uint32_t*>(&sm_vt[dv1][kb + tid * 2 + 0]),
                    *reinterpret_cast<const uint32_t*>(&sm_vt[dv0][kb + tid * 2 + 8]),
                    *reinterpret_cast<const uint32_t*>(&sm_vt[dv1][kb + tid * 2 + 8])
                };
                mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
            }
        }
        __syncthreads();
    }

    const int q0 = tid * 2 + 0, q1 = q0 + 1;
    const int qh0 = kvh * 8 + q0, qh1 = kvh * 8 + q1;
    const float inv_l0 = (sm_l[q0] > 0.0f) ? (1.0f / sm_l[q0]) : 0.0f;
    const float inv_l1 = (sm_l[q1] > 0.0f) ? (1.0f / sm_l[q1]) : 0.0f;
    const __nv_bfloat16* g_ptr0 = q_gate + ((size_t)t * kQsaQHeads + qh0) * 512 + 256;
    const __nv_bfloat16* g_ptr1 = q_gate + ((size_t)t * kQsaQHeads + qh1) * 512 + 256;
    __nv_bfloat16* o_ptr0 = attn_out + ((size_t)t * kQsaQHeads + qh0) * 256;
    __nv_bfloat16* o_ptr1 = attn_out + ((size_t)t * kQsaQHeads + qh1) * 256;
#pragma unroll
    for (int dv_t = 0; dv_t < 4; ++dv_t) {
        const int dv0 = wid * 64 + dv_t * 16 + gid, dv1 = dv0 + 8;
        o_ptr0[dv0] = f32_to_bf16(acc[dv_t][0] * inv_l0 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr0 + dv0))));
        o_ptr1[dv0] = f32_to_bf16(acc[dv_t][1] * inv_l1 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr1 + dv0))));
        o_ptr0[dv1] = f32_to_bf16(acc[dv_t][2] * inv_l0 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr0 + dv1))));
        o_ptr1[dv1] = f32_to_bf16(acc[dv_t][3] * inv_l1 * sigmoid_f32(bf16_to_f32(__ldg(g_ptr1 + dv1))));
    }
}

template <bool USE_FP8>
void run_qsa_flash_g1(const __nv_bfloat16* q_gate,
                      const QsaLayerCache& cache,
                      const int32_t* topk_groups,
                      __nv_bfloat16* attn_out,
                      int pos_start, int T,
                      cudaStream_t stream) {
    static int sp_g1 = 0;
    const bool do_sp = subprof_enabled() && (T >= 2048) && (pos_start >= 18000) && ((++sp_g1 % 10) == 5);
    cudaEvent_t ev0, ev1;
    if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventRecord(ev0, stream); }

    if constexpr (USE_FP8) {
        k_qsa_flash_g1_fp8<<<dim3(2, T), 128, 0, stream>>>(q_gate, cache, topk_groups, attn_out, pos_start);
    } else {
        k_qsa_flash_g1_f16<<<dim3(2, T), 128, 0, stream>>>(q_gate, cache, topk_groups, attn_out, pos_start);
    }

    if (do_sp) {
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        fprintf(stderr, "[subprof QSA_FLASH_%s_G1 x10 pos=%d] total=%.2fms (O(1) 512 blks, 0 union!)\n",
                USE_FP8 ? "FP8" : "F16", pos_start, 10.0f * ms);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
}

int32_t* qsa_pinned_union_cnt() {
    static int32_t* p = nullptr;
    if (!p) {
        // Enough for adaptive union_g down to 16 (kMaxChunk / 16 = 256 groups)
        CUDA_CHECK(cudaHostAlloc(&p, (size_t)((kMaxChunk + 15) / 16) * sizeof(int32_t),
                                 cudaHostAllocDefault));
    }
    return p;
}

bool run_qsa_sparse_union128(const __nv_bfloat16* q_gate,
                             const QsaLayerCache& cache,
                             const int32_t* topk_groups,
                             void* scratch_buf,
                             __nv_bfloat16* attn_out,
                             int pos_start, int T,
                             cudaStream_t stream,
                             float* d_part_amax = nullptr) {
    // Controlled-variable QSA sparse prefill mode:
    //   0 = legacy adaptive U64/U32/U16 (kvh-outer, scalar unpack)
    //   1 = U64 across all context lengths
    //   2 = U64 + g-outer/kvh-inner + u4 unpack
    //   3 = Fused Flash-Sparse-Union G=16 FP16 mma_f16 (0 intermediates, 0 sync, 0 overflow!)
    //   4 = Fused Flash-Sparse-Union G=16 FP8  mma_e4m3_m16n8k32 + 256b ld_v8_u32!
    //   5 = Fused Flash-Sparse-Union G=8  FP8  mma_e4m3_m16n8k32 + 256b ld_v8_u32 (2 CTAs/SM)!
    //   6 = Fused Flash-Sparse-Union G=8  FP16 mma_f16 (2 CTAs/SM)!
    //   7 = O(1) Zero-Union Flash-Sparse G=1 FP8  mma_e4m3_m16n8k32 + STS.128 + 4x4 byte_perm (6 CTAs/SM)!
    //   8 = O(1) Zero-Union Flash-Sparse G=1 FP16 mma_f16 (4 CTAs/SM)!
    //   9 = Fused Flash-Sparse-Union G=4  FP8  mma_e4m3_m16n8k32 + 2-barrier + 4x4 byte_perm (4 CTAs/SM)!
    //  10 = Fused Flash-Sparse-Union G=2  FP8  mma_e4m3_m16n8k32 + 2-barrier + 4x4 byte_perm (6 CTAs/SM)!
    //  13 = Fused Flash-Sparse-Union G=4  FP8H (mma_e4m3_f16acc + FP32 tile acc, overflow-proof Q<=0.5 / P<=4.0)!
    //  16 = Blackwell 5th-Gen tcgen05 UMMA + TMEM Warp-Specialized Flash-Sparse-4 (G=16, M=128, ZERO V transpose!)
    static const int qsa_mode = []() {
        const char* e = std::getenv("PICO_QSA_PREFILL_MODE");
        return e ? std::atoi(e) : 16;
    }();
    if (qsa_mode == 16) {
        if (d_part_amax != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(d_part_amax, 0, 128 * sizeof(float), stream));
        }
        run_qsa_flash_tcgen05_g16(q_gate, cache, topk_groups, scratch_buf, attn_out, pos_start, T, stream, d_part_amax);
        return (d_part_amax != nullptr);
    }
    if (qsa_mode == 7) {
        run_qsa_flash_g1<true>(q_gate, cache, topk_groups, attn_out, pos_start, T, stream);
        return false;
    }
    if (qsa_mode == 8) {
        run_qsa_flash_g1<false>(q_gate, cache, topk_groups, attn_out, pos_start, T, stream);
        return false;
    }
    if (qsa_mode == 13) {
        run_qsa_flash_union<4, true, true>(q_gate, cache, topk_groups, scratch_buf, attn_out, pos_start, T, stream);
        return false;
    }
    if (qsa_mode == 15) {
        run_qsa_flash_union<8, true, true>(q_gate, cache, topk_groups, scratch_buf, attn_out, pos_start, T, stream);
        return false;
    }
    if (qsa_mode == 9) {
        run_qsa_flash_union<4, true>(q_gate, cache, topk_groups, scratch_buf, attn_out, pos_start, T, stream);
        return false;
    }
    if (qsa_mode == 10) {
        run_qsa_flash_union<2, true>(q_gate, cache, topk_groups, scratch_buf, attn_out, pos_start, T, stream);
        return false;
    }
    if (qsa_mode == 3) {
        run_qsa_flash_union<16, false>(q_gate, cache, topk_groups, scratch_buf, attn_out, pos_start, T, stream);
        return false;
    }
    if (qsa_mode == 4) {
        run_qsa_flash_union<16, true>(q_gate, cache, topk_groups, scratch_buf, attn_out, pos_start, T, stream);
        return false;
    }
    if (qsa_mode == 5) {
        run_qsa_flash_union<8, true>(q_gate, cache, topk_groups, scratch_buf, attn_out, pos_start, T, stream);
        return false;
    }
    if (qsa_mode == 6) {
        run_qsa_flash_union<8, false>(q_gate, cache, topk_groups, scratch_buf, attn_out, pos_start, T, stream);
        return false;
    }

    constexpr int kUnionSmemBytes = kQsaHashSize * (int)(sizeof(unsigned long long) + sizeof(int32_t)); // 96 KiB (2 CTAs/SM!)
    static bool smem_attr_set = false;
    if (!smem_attr_set) {
        CUDA_CHECK(cudaFuncSetAttribute(
            k_qsa_build_union64, cudaFuncAttributeMaxDynamicSharedMemorySize, kUnionSmemBytes));
        smem_attr_set = true;
    }

    const int union_g = (qsa_mode == 11)
        ? 32
        : ((qsa_mode == 12) ? 16 : ((qsa_mode >= 1) ? 64 : ((pos_start < 24576) ? 64 : ((pos_start < 53248) ? 32 : 16))));
    const int n_grp   = (T + union_g - 1) / union_g;
    const int max_mq  = union_g * 8; // 512 / 256 / 128 -> all saturate Blackwell tcgen05 lt_fp8!
    auto align256 = [](size_t b) { return (b + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(scratch_buf);
    size_t off = 0;
    auto take = [&](size_t b) { uint8_t* p = base + off; off += align256(b); return p; };

    auto* union_blocks = reinterpret_cast<int32_t*>(take((size_t)n_grp * kQsaMaxUnion * 4));
    auto* union_masks  = reinterpret_cast<uint64_t*>(take((size_t)n_grp * kQsaMaxUnion * 8));
    auto* union_cnt    = reinterpret_cast<int32_t*>(take((size_t)n_grp * 4));
    auto* d_q_sc       = reinterpret_cast<float*>(take((size_t)n_grp * 2 * 4));
    auto* d_inv_l      = reinterpret_cast<float*>(take((size_t)max_mq * 4));
    auto* Q_all_fp8    = reinterpret_cast<uint8_t*>(take((size_t)n_grp * 2 * max_mq * 256));
    auto* O_u_bf16     = reinterpret_cast<__nv_bfloat16*>(take((size_t)max_mq * 256 * 2));
    const size_t dyn_base = off;

    static int sp_qsa = 0;
    const bool do_sp = subprof_enabled() && (T >= 2048) && (pos_start >= 18000) && ((++sp_qsa % 10) == 5);
    cudaEvent_t ev0, ev1; float dt = 0;
    double t_ub=0, t_gath=0, t_qk=0, t_sm=0, t_pv=0, t_unp=0, t_fb=0;
    int sum_u=0, max_u=0, n_fb=0;
    auto m0 = [&]() { if (do_sp) cudaEventRecord(ev0, stream); };
    auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1); cudaEventElapsedTime(&dt, ev0, ev1); a += dt; } };
    if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

    m0();
    k_qsa_build_union64<<<n_grp, 512, kUnionSmemBytes, stream>>>(
        topk_groups, union_blocks, union_masks, union_cnt, pos_start, T, union_g);
    k_qsa_pack_q_fp8_all<<<dim3(n_grp, 2), 256, 0, stream>>>(q_gate, Q_all_fp8, d_q_sc, T, union_g);

    int32_t* h_ucnt = qsa_pinned_union_cnt();
    CUDA_CHECK(cudaMemcpyAsync(h_ucnt, union_cnt, (size_t)n_grp * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    m1(t_ub);

    for (int g = 0; g < n_grp; ++g) {
        const int U = h_ucnt[g];
        if (U <= 0) {
            ++n_fb;
            const int t_beg = g * union_g;
            const int tg    = std::min(union_g, T - t_beg);
            m0();
            k_qsa_attn_gqa8_mma<<<dim3(tg, kQsaKVHeads), 128, 0, stream>>>(
                q_gate, cache, topk_groups, attn_out, pos_start, t_beg);
            m1(t_fb);
        } else {
            sum_u += U;
            if (U > max_u) max_u = U;
        }
    }

    LtContext& ltc = lt_context();

    auto run_one_group_kvh = [&](int g, int kvh) {
        const int U = h_ucnt[g];
        if (U <= 0) return;

        const int t_beg     = g * union_g;
        const int tg        = std::min(union_g, T - t_beg);
        const int base_tail = (pos_start + t_beg + 1) & ~3;
        const int end_pos   = pos_start + t_beg + tg - 1;
        const int n_tail    = end_pos - base_tail + 1;
        const int N_kv      = U * 4 + n_tail;
        const int N_kv_pad  = (N_kv + 255) & ~255;

        size_t doff = dyn_base;
        auto dtake = [&](size_t b) { uint8_t* p = base + doff; doff += align256(b); return p; };
        auto* K_u_fp8   = reinterpret_cast<uint8_t*>(dtake((size_t)N_kv_pad * 256));
        auto* K_u_sc    = reinterpret_cast<float*>(dtake((size_t)N_kv_pad * 4));
        auto* V_u_T_fp8 = reinterpret_cast<uint8_t*>(dtake((size_t)256 * N_kv_pad));
        auto* V_u_sc    = reinterpret_cast<float*>(dtake((size_t)N_kv_pad * 4));
        auto* S_u_bf16  = reinterpret_cast<__nv_bfloat16*>(dtake((size_t)max_mq * N_kv_pad * 2));
        auto* P_u_fp8   = reinterpret_cast<uint8_t*>(dtake((size_t)max_mq * N_kv_pad));

        const int32_t* g_blocks = union_blocks + (size_t)g * kQsaMaxUnion;

        m0();
        k_qsa_gather_union_kv_fp8_1kvh<<<N_kv_pad / 64, 256, 0, stream>>>(
            cache, g_blocks, K_u_fp8, K_u_sc, V_u_T_fp8, V_u_sc, kvh, U, base_tail, N_kv, N_kv_pad);
        m1(t_gath);

        const int M_sub     = tg * 8;
        const int M_sub_pad = (M_sub + 15) & ~15;
        const uint64_t* g_mask_sub = union_masks + (size_t)g * kQsaMaxUnion;

        m0();
        lt_fp8_gemm_bf16out(
            K_u_fp8,
            Q_all_fp8 + ((size_t)g * 2 + kvh) * ((size_t)max_mq * 256),
            S_u_bf16,
            ltc.d_one,
            d_q_sc + (g * 2 + kvh),
            M_sub_pad, N_kv_pad, 256, stream);
        m1(t_qk);

        m0();
        const int tg_sub_pad = (M_sub_pad + 7) >> 3;
        k_qsa_union_mask_softmax_fp8_gqa8<<<tg_sub_pad, 256, 0, stream>>>(
            S_u_bf16, K_u_sc, V_u_sc, g_mask_sub, P_u_fp8, d_inv_l,
            U, base_tail, N_kv_pad, pos_start + t_beg, tg, M_sub_pad);
        m1(t_sm);

        m0();
        lt_fp8_gemm_bf16out(
            V_u_T_fp8,
            P_u_fp8,
            O_u_bf16,
            ltc.d_one,
            ltc.d_one,
            M_sub_pad, 256, N_kv_pad, stream);
        m1(t_pv);

        m0();
        if (qsa_mode >= 2) {
            k_qsa_unpack_o_gated_1kvh_u4<<<tg, 256, 0, stream>>>(
                O_u_bf16, d_inv_l, q_gate, attn_out, t_beg, kvh);
        } else {
            k_qsa_unpack_o_gated_1kvh<<<dim3(tg, 8), 256, 0, stream>>>(
                O_u_bf16, d_inv_l, q_gate, attn_out, t_beg, kvh);
        }
        m1(t_unp);
    };

    if (qsa_mode >= 2) {
        // g-outer, kvh-inner: kvh=1 immediately hits kvh=0's adjacent 512B KV cache lines + g_blocks/g_mask in L2!
        for (int g = 0; g < n_grp; ++g) {
            if (h_ucnt[g] <= 0) continue;
            run_one_group_kvh(g, 0);
            run_one_group_kvh(g, 1);
        }
    } else {
        for (int kvh = 0; kvh < 2; ++kvh) {
            for (int g = 0; g < n_grp; ++g) {
                run_one_group_kvh(g, kvh);
            }
        }
    }
    if (do_sp) {
        double tot = t_ub+t_gath+t_qk+t_sm+t_pv+t_unp+t_fb;
        fprintf(stderr, "[subprof QSA_U%d x10 pos=%d] total=%.2fms | avgU=%d maxU=%d fb=%d/%d | ub=%.2f gath=%.2f qk=%.2f sm=%.2f pv=%.2f unp=%.2f fb_ms=%.2f\n",
                union_g, pos_start, 10*tot, (n_grp > n_fb) ? sum_u/(n_grp-n_fb) : 0, max_u, n_fb, n_grp,
                10*t_ub, 10*t_gath, 10*t_qk, 10*t_sm, 10*t_pv, 10*t_unp, 10*t_fb);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
    return false;
}

// ============================================================================
// 6. Static-CUDA-Graph-Safe 3D-Grid Batched QSA Kernels (1 launch across B slots!)
// ============================================================================
constexpr size_t kQsaIdxScoreSlotFloats = (size_t)kDfBlock * 65536ull; // 2 MiB/slot (max_ctx=262144 -> 65536 groups)
constexpr size_t kQsaUnionSlotBytes     = 32768ull;                    // 32 KiB/slot (16K blocks + 4K masks + 4B cnt)

__global__ void k_qsa_prep_fused_smallt_batch(__nv_bfloat16* q_gate,
                                              const __nv_bfloat16* k_in,
                                              const __nv_bfloat16* v_in,
                                              __nv_bfloat16* iqk,
                                              const __nv_bfloat16* __restrict__ w_qnorm,
                                              const __nv_bfloat16* __restrict__ w_knorm,
                                              const __nv_bfloat16* __restrict__ w_iqnorm,
                                              const __nv_bfloat16* __restrict__ w_iknorm,
                                              const BatchStepMeta* meta,
                                              int qi, int blk, bool is_verify) {
    const int b    = blockIdx.y;
    const int bid  = blockIdx.x;
    const int d    = threadIdx.x;
    const int lane = d & 31, wid = d >> 5;
    const int pos0   = meta->pos_start[b];
    const int rdelta = meta->rope_delta[b];
    const QsaLayerCache cache = meta->qsa_cache[qi][b];
    pdl_wait();

    __nv_bfloat16* qg_b  = q_gate + (size_t)b * blk * kQsaQGateDim;
    const __nv_bfloat16* k_b = k_in + (size_t)b * blk * kQsaKVDim;
    const __nv_bfloat16* v_b = v_in + (size_t)b * blk * kQsaKVDim;
    __nv_bfloat16* iqk_b = iqk    + (size_t)b * blk * kIdxProjDim;

    if (bid == 0) {
        __shared__ float sm_tail[4][128], sm_mean[128], sm_red[4];
        int tail_len = pos0 & 3;
        if (d < 128) {
            for (int i = 0; i < tail_len; ++i) sm_tail[i][d] = bf16_to_f32(cache.idx_k_tail[(size_t)i * 128 + d]);
        }
        __syncthreads();
        const float wn = (d < 128) ? (1.0f + bf16_to_f32(__ldg(w_iknorm + d))) : 0.0f;
        for (int t = 0; t < blk; ++t) {
            if (d < 128) {
                const __nv_bfloat16 raw_bf = iqk_b[(size_t)t * kIdxProjDim + 512 + d];
                if (is_verify) cache.idx_k_verify_raw[(size_t)t * 128 + d] = raw_bf;
                sm_tail[tail_len][d] = bf16_to_f32(raw_bf);
            }
            ++tail_len;
            if (tail_len == 4) {
                const int g = (pos0 + t) >> 2;
                const int g_pos = g << 2;
                float m = 0.0f;
                if (d < 128) {
                    m = 0.25f * (sm_tail[0][d] + sm_tail[1][d] + sm_tail[2][d] + sm_tail[3][d]);
                    m = bf16_to_f32(f32_to_bf16(m));
                    float ss = warp_reduce_sum(m * m);
                    if (lane == 0) sm_red[wid] = ss;
                }
                __syncthreads();
                if (wid == 0) {
                    float s = warp_reduce_sum((lane < 4) ? sm_red[lane] : 0.0f);
                    if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
                }
                __syncthreads();
                if (d < 128) sm_mean[d] = m * sm_red[0] * wn;
                __syncthreads();
                __nv_bfloat16* dst = cache.idx_k_comp + (size_t)g * 128;
                if (d < 32) {
                    float x0 = sm_mean[d], x1 = sm_mean[d + 32];
                    apply_rope64_pair(x0, x1, g_pos + rdelta, d);
                    dst[d] = f32_to_bf16(x0); dst[d + 32] = f32_to_bf16(x1);
                } else if (d >= 64 && d < 128) {
                    dst[d] = f32_to_bf16(sm_mean[d]);
                }
                tail_len = 0;
                __syncthreads();
            }
        }
        if (!is_verify && d < 128) {
            for (int i = 0; i < tail_len; ++i) cache.idx_k_tail[(size_t)i * 128 + d] = f32_to_bf16(sm_tail[i][d]);
        }
        return;
    }

    const int b1 = bid - 1;
    const int n_q = blk * kQsaQHeads;
    const int n_kv = blk * kQsaKVHeads;
    if (b1 < n_q) {
        const int t = b1 / kQsaQHeads, h = b1 % kQsaQHeads;
        __nv_bfloat16* q = qg_b + ((size_t)t * kQsaQHeads + h) * 512;
        float v = bf16_to_f32(q[d]);
        __shared__ float sm_q[256], sm_red[8];
        float ss = warp_reduce_sum(v * v);
        if (lane == 0) sm_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float s = warp_reduce_sum((lane < 8) ? sm_red[lane] : 0.0f);
            if (lane == 0) sm_red[0] = rsqrtf(s / 256.0f + kRmsEps);
        }
        __syncthreads();
        float normed = v * sm_red[0] * (1.0f + bf16_to_f32(__ldg(w_qnorm + d)));
        sm_q[d] = normed;
        __syncthreads();
        if (d < 32) {
            float x0 = sm_q[d], x1 = sm_q[d + 32];
            apply_rope64_pair(x0, x1, pos0 + t + rdelta, d);
            q[d] = f32_to_bf16(x0); q[d + 32] = f32_to_bf16(x1);
        } else if (d >= 64) {
            q[d] = f32_to_bf16(normed);
        }
        return;
    }

    const int b2 = b1 - n_q;
    if (b2 < n_kv) {
        const int t = b2 / kQsaKVHeads, h = b2 % kQsaKVHeads;
        const int pos = pos0 + t;
        const __nv_bfloat16* rk = k_b + ((size_t)t * kQsaKVHeads + h) * 256;
        const __nv_bfloat16* rv = v_b + ((size_t)t * kQsaKVHeads + h) * 256;
        float kv = bf16_to_f32(rk[d]), vv = bf16_to_f32(rv[d]);
        __shared__ float sm_k[256], sm_red[8];
        float ss = warp_reduce_sum(kv * kv);
        if (lane == 0) sm_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float s = warp_reduce_sum((lane < 8) ? sm_red[lane] : 0.0f);
            if (lane == 0) sm_red[0] = rsqrtf(s / 256.0f + kRmsEps);
        }
        __syncthreads();
        sm_k[d] = kv * sm_red[0] * (1.0f + bf16_to_f32(__ldg(w_knorm + d)));
        __syncthreads();
        if (d < 32) {
            float x0 = sm_k[d], x1 = sm_k[d + 32];
            apply_rope64_pair(x0, x1, pos + rdelta, d);
            sm_k[d] = x0; sm_k[d + 32] = x1;
        }
        __syncthreads();
        float k_final = sm_k[d];
        const size_t slot_off = ((size_t)pos * kQsaKVHeads + h) * 256 + d;
        if (cache.kv_dtype == KvDType::BF16) {
            cache.k_bf16[slot_off] = f32_to_bf16(k_final);
            cache.v_bf16[slot_off] = f32_to_bf16(vv);
        } else {
            float mk = warp_reduce_max(fabsf(k_final)), mv = warp_reduce_max(fabsf(vv));
            __shared__ float sm_mk[8], sm_mv[8];
            if (lane == 0) { sm_mk[wid] = mk; sm_mv[wid] = mv; }
            __syncthreads();
            if (wid == 0) {
                float ak = warp_reduce_max((lane < 8) ? sm_mk[lane] : 0.0f);
                float av = warp_reduce_max((lane < 8) ? sm_mv[lane] : 0.0f);
                if (lane == 0) {
                    float sk = (ak > 1e-12f) ? (ak / 448.0f) : 1.0f;
                    float sv = (av > 1e-12f) ? (av / 448.0f) : 1.0f;
                    sm_mk[0] = sk; sm_mv[0] = sv;
                    cache.k_scale[(size_t)pos * kQsaKVHeads + h] = __float2half(sk);
                    cache.v_scale[(size_t)pos * kQsaKVHeads + h] = __float2half(sv);
                }
            }
            __syncthreads();
            cache.k_fp8[slot_off] = f32_to_fp8_e4m3(k_final / sm_mk[0]);
            cache.v_fp8[slot_off] = f32_to_fp8_e4m3(vv      / sm_mv[0]);
        }
        return;
    }

    const int b3 = b2 - n_kv;
    const int t = b3 / kIdxQHeads, h = b3 % kIdxQHeads;
    __nv_bfloat16* q = iqk_b + (size_t)t * kIdxProjDim + (size_t)h * 128;
    __shared__ float sm[128], sm_red[4];
    float v = 0.0f;
    if (d < 128) {
        v = bf16_to_f32(q[d]);
        float ss = warp_reduce_sum(v * v);
        if (lane == 0) sm_red[wid] = ss;
    }
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 4) ? sm_red[lane] : 0.0f);
        if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
    }
    __syncthreads();
    float normed = (d < 128) ? (v * sm_red[0] * (1.0f + bf16_to_f32(__ldg(w_iqnorm + d)))) : 0.0f;
    if (d < 128) sm[d] = normed;
    __syncthreads();
    if (d < 32) {
        float x0 = sm[d], x1 = sm[d + 32];
        apply_rope64_pair(x0, x1, pos0 + t + rdelta, d);
        q[d] = f32_to_bf16(x0); q[d + 32] = f32_to_bf16(x1);
    } else if (d >= 64 && d < 128) {
        q[d] = f32_to_bf16(normed);
    }
}

__global__ void k_qsa_idx_score_t1_batch_v8(const __nv_bfloat16* iqk,
                                            const BatchStepMeta* meta,
                                            int qi,
                                            float* scores_base) {
    const int b = blockIdx.y;
    const int pos0 = meta->pos_start[b];
    const int max_groups = (pos0 + 1) >> 2;
    if (max_groups <= kIdxTopBlocks) return;
    pdl_wait();
    const __nv_bfloat16* iqk_b      = iqk + (size_t)b * kIdxProjDim;
    const __nv_bfloat16* idx_k_comp = meta->qsa_cache[qi][b].idx_k_comp;
    float* scores_buf = scores_base + (size_t)b * kQsaIdxScoreSlotFloats;
    qsa_idx_score_t1_v8_body(iqk_b, idx_k_comp, scores_buf, max_groups);
}

__global__ void k_qsa_idx_topk_smallt_batch_v2(const float* scores_base,
                                               int32_t* topk_out,
                                               const BatchStepMeta* meta,
                                               int blk) {
    const int t = blockIdx.x;
    const int b = blockIdx.y;
    const int pos0 = meta->pos_start[b];
    const int max_groups = (pos0 + blk) >> 2;
    const int n_groups = (pos0 + t + 1) >> 2;
    if (n_groups <= kIdxTopBlocks) return;
    pdl_wait();
    const float* scores_buf = scores_base + (size_t)b * kQsaIdxScoreSlotFloats;
    const uint32_t* my_bits = reinterpret_cast<const uint32_t*>(scores_buf + (size_t)t * max_groups);
    int32_t* my_topk = topk_out + ((size_t)b * blk + t) * kIdxTopBlocks;
    qsa_idx_topk_smallt_v2_body(my_bits, my_topk, n_groups);
}

__global__ void k_qsa_idx_score_t1_batch(const __nv_bfloat16* __restrict__ iqk,
                                         const BatchStepMeta* __restrict__ meta,
                                         int qi,
                                         float* __restrict__ scores_base) {
    const int b = blockIdx.y;
    const int pos0 = meta->pos_start[b];
    const int max_groups = (pos0 + 1) >> 2;
    if (max_groups <= kIdxTopBlocks) return;

    const __nv_bfloat16* iqk_b      = iqk + (size_t)b * kIdxProjDim;
    const __nv_bfloat16* idx_k_comp = meta->qsa_cache[qi][b].idx_k_comp;
    float* scores_buf = scores_base + (size_t)b * kQsaIdxScoreSlotFloats;

    __shared__ float sm_q[4][128];
    for (int idx = threadIdx.x; idx < 512; idx += 128) sm_q[idx >> 7][idx & 127] = bf16_to_f32(__ldg(iqk_b + idx));
    __syncthreads();

    const float inv_sqrt128 = 0.08838834764831845f;
    const int hg_id  = (blockIdx.x * 8) + (threadIdx.x >> 4);
    const int hl     = threadIdx.x & 15;
    const int stride = gridDim.x * 8;
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    for (int g = hg_id; g < max_groups; g += stride) {
        const uint4 kv = __ldg(reinterpret_cast<const uint4*>(idx_k_comp + (size_t)g * 128) + hl);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
        const float2 kf2 = __bfloat1622float2(kp[2]), kf3 = __bfloat1622float2(kp[3]);
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 q0 = *reinterpret_cast<const float4*>(&sm_q[h][hl * 8 + 0]);
            const float4 q1 = *reinterpret_cast<const float4*>(&sm_q[h][hl * 8 + 4]);
            float dot = fmaf(q0.x, kf0.x, fmaf(q0.y, kf0.y, fmaf(q0.z, kf1.x, fmaf(q0.w, kf1.y,
                        fmaf(q1.x, kf2.x, fmaf(q1.y, kf2.y, fmaf(q1.z, kf3.x, q1.w * kf3.y)))))));
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(hw_mask, dot, off, 16);
            if (dot > 0.0f) total += dot;
        }
        if (hl == 0) scores_buf[g] = total * inv_sqrt128;
    }
}

__global__ void k_qsa_idx_score_smallt_mma_batch(const __nv_bfloat16* __restrict__ iqk,
                                                 const BatchStepMeta* __restrict__ meta,
                                                 int qi,
                                                 float* __restrict__ scores_base,
                                                 int blk) {
    const int b = blockIdx.y;
    const int pos0 = meta->pos_start[b];
    const int max_groups = (pos0 + blk) >> 2;
    if (max_groups <= kIdxTopBlocks) return;

    const __nv_bfloat16* iqk_b      = iqk + (size_t)b * blk * kIdxProjDim;
    const __nv_bfloat16* idx_k_comp = meta->qsa_cache[qi][b].idx_k_comp;
    float* scores_buf = scores_base + (size_t)b * kQsaIdxScoreSlotFloats;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int g_stride = gridDim.x * 4 * 16;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const float inv_sqrt128 = 0.08838834764831845f;

    const uint4* Qp[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int tok = mt * 2 + (gid >> 2);
        const int hd  = gid & 3;
        Qp[mt] = (tok < blk) ? reinterpret_cast<const uint4*>(iqk_b + (size_t)tok * kIdxProjDim + (size_t)hd * 128) : nullptr;
    }

    for (int g0 = (blockIdx.x * 4 + wid) * 16; g0 < max_groups; g0 += g_stride) {
        const int row0 = g0 + gid, row1 = row0 + 8;
        const uint4* K0 = (row0 < max_groups) ? reinterpret_cast<const uint4*>(idx_k_comp + (size_t)row0 * 128) : nullptr;
        const uint4* K1 = (row1 < max_groups) ? reinterpret_cast<const uint4*>(idx_k_comp + (size_t)row1 * 128) : nullptr;

        float d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
        for (int ku = 0; ku < 16; ku += 4) {
            const uint4 k0 = K0 ? __ldg(K0 + ku + tid) : z4;
            const uint4 k1 = K1 ? __ldg(K1 + ku + tid) : z4;
            uint32_t a0[4] = {k0.x, k1.x, k0.y, k1.y};
            uint32_t a1[4] = {k0.z, k1.z, k0.w, k1.w};
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 2 < blk) {
                    const uint4 qv = Qp[mt] ? __ldg(Qp[mt] + ku + tid) : z4;
                    mma_bf16_m16n8k16(d[mt], a0, qv.x, qv.y);
                    mma_bf16_m16n8k16(d[mt], a1, qv.z, qv.w);
                }
            }
        }

#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt * 2 < blk) {
                float r0 = fmaxf(d[mt][0], 0.0f) + fmaxf(d[mt][1], 0.0f);
                float r1 = fmaxf(d[mt][2], 0.0f) + fmaxf(d[mt][3], 0.0f);
                r0 += __shfl_xor_sync(0xFFFFFFFFu, r0, 1);
                r1 += __shfl_xor_sync(0xFFFFFFFFu, r1, 1);
                if ((tid & 1) == 0) {
                    const int tok = mt * 2 + (tid >> 1);
                    if (tok < blk) {
                        if (row0 < max_groups) scores_buf[(size_t)tok * max_groups + row0] = r0 * inv_sqrt128;
                        if (row1 < max_groups) scores_buf[(size_t)tok * max_groups + row1] = r1 * inv_sqrt128;
                    }
                }
            }
        }
    }
}

__global__ void k_qsa_idx_topk_smallt_batch(const float* __restrict__ scores_base,
                                            int32_t* __restrict__ topk_out,
                                            const BatchStepMeta* __restrict__ meta,
                                            int blk) {
    const int t = blockIdx.x;
    const int b = blockIdx.y;
    const int pos0 = meta->pos_start[b];
    const int max_groups = (pos0 + blk) >> 2;
    const int n_groups = (pos0 + t + 1) >> 2;
    if (n_groups <= kIdxTopBlocks) return;

    __shared__ int32_t sm_hist[256], sm_wcnt[8], sm_woff[8];
    __shared__ int32_t sm_cut, sm_gt, sm_out;
    sm_hist[threadIdx.x] = 0;
    if (threadIdx.x == 0) sm_out = 0;
    __syncthreads();

    const float* scores_buf = scores_base + (size_t)b * kQsaIdxScoreSlotFloats;
    const uint32_t* my_bits = reinterpret_cast<const uint32_t*>(scores_buf + (size_t)t * max_groups);
    int32_t* my_topk = topk_out + ((size_t)b * blk + t) * kIdxTopBlocks;

    for (int g = threadIdx.x; g < n_groups; g += 256) atomicAdd(&sm_hist[(__ldg(my_bits + g) >> 23) & 255u], 1);
    __syncthreads();
    radix256_find_cut(sm_hist, kIdxTopBlocks, sm_cut, sm_gt);
    const int cut1 = sm_cut, need1 = kIdxTopBlocks - sm_gt;

    sm_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int g0 = 0; g0 < n_groups; g0 += 256) {
        int g = g0 + threadIdx.x;
        bool take = false;
        if (g < n_groups) {
            uint32_t bits = __ldg(my_bits + g);
            int b1 = (int)((bits >> 23) & 255u);
            if (b1 > cut1) take = true;
            else if (need1 > 0 && b1 == cut1) atomicAdd(&sm_hist[(bits >> 15) & 255u], 1);
        }
        det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
    }

    if (need1 > 0) {
        radix256_find_cut(sm_hist, need1, sm_cut, sm_gt);
        const int cut2 = sm_cut, need2 = need1 - sm_gt;
        sm_hist[threadIdx.x] = 0;
        __syncthreads();
        for (int g0 = 0; g0 < n_groups; g0 += 256) {
            int g = g0 + threadIdx.x;
            bool take = false;
            if (g < n_groups) {
                uint32_t bits = __ldg(my_bits + g);
                if ((int)((bits >> 23) & 255u) == cut1) {
                    int b2 = (int)((bits >> 15) & 255u);
                    if (b2 > cut2) take = true;
                    else if (need2 > 0 && b2 == cut2) atomicAdd(&sm_hist[(bits >> 7) & 255u], 1);
                }
            }
            det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
        }
        if (need2 > 0) {
            radix256_find_cut(sm_hist, need2, sm_cut, sm_gt);
            const int cut3 = sm_cut;
            for (int g0 = 0; g0 < n_groups; g0 += 256) {
                int g = g0 + threadIdx.x;
                bool take = false;
                if (g < n_groups) {
                    uint32_t bits = __ldg(my_bits + g);
                    if ((int)((bits >> 23) & 255u) == cut1 && (int)((bits >> 15) & 255u) == cut2) {
                        take = ((int)((bits >> 7) & 255u) > cut3);
                    }
                }
                det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
            }
            for (int g0 = 0; g0 < n_groups; g0 += 256) {
                if (sm_out >= kIdxTopBlocks) break;
                int g = g0 + threadIdx.x;
                bool take = false;
                if (g < n_groups) {
                    uint32_t bits = __ldg(my_bits + g);
                    if ((int)((bits >> 23) & 255u) == cut1 && (int)((bits >> 15) & 255u) == cut2 &&
                        (int)((bits >> 7) & 255u) == cut3) take = true;
                }
                det_emit_256(my_topk, sm_out, sm_wcnt, sm_woff, g, take);
            }
        }
    }
}

__global__ void k_qsa_build_union_smallt_batch(const int32_t* __restrict__ topk_groups,
                                               uint8_t* __restrict__ union_base,
                                               const BatchStepMeta* __restrict__ meta,
                                               int blk) {
    const int b = blockIdx.x;
    const int pos0 = meta->pos_start[b];
    uint8_t* ub = union_base + (size_t)b * kQsaUnionSlotBytes;
    int32_t* union_blocks = reinterpret_cast<int32_t*>(ub);
    uint8_t* union_masks  = ub + 16384;
    int32_t* union_cnt    = reinterpret_cast<int32_t*>(ub + 16384 + 4096);

    if (((pos0 + blk) >> 2) <= kIdxTopBlocks) {
        if (threadIdx.x == 0) *union_cnt = 0;
        return;
    }

    extern __shared__ uint32_t sm_u32[];
    int32_t*  sm_keys  = reinterpret_cast<int32_t*>(sm_u32);
    uint32_t* sm_masks = sm_u32 + kSmallUnionHash;
    __shared__ int32_t sm_cnt;

    for (int s = threadIdx.x; s < kSmallUnionHash; s += 512) { sm_keys[s] = -1; sm_masks[s] = 0u; }
    if (threadIdx.x == 0) sm_cnt = 0;
    __syncthreads();

    const int32_t* topk_b = topk_groups + (size_t)b * blk * kIdxTopBlocks;
    const int k = threadIdx.x;
    for (int t = 0; t < blk; ++t) {
        const int n_comp_t = (pos0 + t + 1) >> 2;
        int32_t blki = -1;
        if (n_comp_t <= kIdxTopBlocks) { if (k < n_comp_t) blki = k; }
        else                           { blki = __ldg(topk_b + (size_t)t * kIdxTopBlocks + k); }
        if (blki >= 0) {
            const uint32_t bit = 1u << t;
            uint32_t slot = ((uint32_t)blki * 2654435761u) & kSmallUnionMask;
            for (int probe = 0; probe < kSmallUnionHash; ++probe) {
                int32_t prev = atomicCAS(&sm_keys[slot], -1, blki);
                if (prev == -1 || prev == blki) { atomicOr(&sm_masks[slot], bit); break; }
                slot = (slot + 1u) & kSmallUnionMask;
            }
        }
    }
    __syncthreads();

    uint32_t* tmp_packed = reinterpret_cast<uint32_t*>(union_blocks);
    for (int s = threadIdx.x; s < kSmallUnionHash; s += 512) {
        int32_t key = sm_keys[s];
        if (key != -1) {
            int p = atomicAdd(&sm_cnt, 1);
            tmp_packed[p] = ((uint32_t)key << 13) | (uint32_t)s;
        }
    }
    __syncthreads();

    const int U = sm_cnt;
    if (U > 0) {
        int N = 1;
        while (N < U) N <<= 1;
        uint32_t* sm_sort = sm_u32;
        for (int i = threadIdx.x; i < N; i += 512) sm_sort[i] = (i < U) ? tmp_packed[i] : 0xFFFFFFFFu;
        __syncthreads();
        if (N > 1) bitonic_sort_u32_512(sm_sort, N);
        for (int i = threadIdx.x; i < U; i += 512) {
            uint32_t packed = sm_sort[i];
            union_blocks[i] = (int32_t)(packed >> 13);
            union_masks[i]  = (uint8_t)(sm_masks[packed & kSmallUnionMask] & 0xFFu);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *union_cnt = U;
}

template <int SPLITS = kQsaSplitsT1>
__global__ void __launch_bounds__(128, 5)
k_qsa_attn_t1_4w32_split1_batch(const __nv_bfloat16* q_gate,
                                const BatchStepMeta* meta,
                                int qi,
                                const int32_t* topk_groups,
                                float* split_o,
                                float* split_ml) {
    const int b = blockIdx.z;
    const int pos0 = meta->pos_start[b];
    const QsaLayerCache cache = meta->qsa_cache[qi][b];
    pdl_wait();
    const __nv_bfloat16* qg_b = q_gate + (size_t)b * kQsaQGateDim;
    const int32_t* topk_b     = topk_groups + (size_t)b * kIdxTopBlocks;
    float* split_o_b  = split_o  + (size_t)b * kQsaQHeads * SPLITS * 256;
    float* split_ml_b = split_ml + (size_t)b * kQsaQHeads * SPLITS * 2;
    qsa_attn_t1_4w32_body<SPLITS>(qg_b, cache, topk_b, split_o_b, split_ml_b, pos0, blockIdx.x, blockIdx.y);
}

template <int SPLITS = kQsaSplitsT1>
__global__ void __launch_bounds__(128, 4)
k_qsa_attn_t1_2w_split1_batch(const __nv_bfloat16* q_gate,
                              const BatchStepMeta* meta,
                              int qi,
                              const int32_t* topk_groups,
                              float* split_o,
                              float* split_ml) {
    const int b = blockIdx.z;
    const int pos0 = meta->pos_start[b];
    const QsaLayerCache cache = meta->qsa_cache[qi][b];
    pdl_wait();
    const __nv_bfloat16* qg_b = q_gate + (size_t)b * kQsaQGateDim;
    const int32_t* topk_b     = topk_groups + (size_t)b * kIdxTopBlocks;
    float* split_o_b  = split_o  + (size_t)b * kQsaQHeads * SPLITS * 256;
    float* split_ml_b = split_ml + (size_t)b * kQsaQHeads * SPLITS * 2;
    qsa_attn_t1_2w_body<SPLITS>(qg_b, cache, topk_b, split_o_b, split_ml_b, pos0, blockIdx.x, blockIdx.y);
}

template <int SPLITS = kQsaSplitsT1>
__global__ void __launch_bounds__(128, 4)
k_qsa_attn_t1_mma_split1_batch(const __nv_bfloat16* q_gate,
                               const BatchStepMeta* meta,
                               int qi,
                               const int32_t* topk_groups,
                               float* split_o,
                               float* split_ml) {
    const int b = blockIdx.z;
    const int pos0 = meta->pos_start[b];
    const QsaLayerCache cache = meta->qsa_cache[qi][b];
    pdl_wait();
    const __nv_bfloat16* qg_b = q_gate + (size_t)b * kQsaQGateDim;
    const int32_t* topk_b     = topk_groups + (size_t)b * kIdxTopBlocks;
    float* split_o_b  = split_o  + (size_t)b * kQsaQHeads * SPLITS * 256;
    float* split_ml_b = split_ml + (size_t)b * kQsaQHeads * SPLITS * 2;
    qsa_attn_t1_ldm_body<SPLITS>(qg_b, cache, topk_b, split_o_b, split_ml_b, pos0, blockIdx.x, blockIdx.y);
}

__global__ void __launch_bounds__(256, 2)
k_qsa_attn_sharedkv_mma_split1_batch(const __nv_bfloat16* __restrict__ q_gate,
                                     const BatchStepMeta* __restrict__ meta,
                                     int qi,
                                     const uint8_t* __restrict__ union_base,
                                     float* __restrict__ split_o,
                                     float* __restrict__ split_ml,
                                     int blk) {
    constexpr int kTile = 32;
    constexpr int kKS   = 264;
    constexpr int kVtS  = 34;
    const int sp   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int b    = blockIdx.z;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int pos0 = meta->pos_start[b];
    const QsaLayerCache cache = meta->qsa_cache[qi][b];
    const __nv_bfloat16* qg_b = q_gate + (size_t)b * blk * kQsaQGateDim;
    const uint8_t* ub = union_base + (size_t)b * kQsaUnionSlotBytes;
    const int32_t* union_blocks = reinterpret_cast<const int32_t*>(ub);
    const uint8_t* union_masks  = ub + 16384;
    const int32_t* union_cnt    = reinterpret_cast<const int32_t*>(ub + 16384 + 4096);
    float* split_o_b  = split_o  + (size_t)b * blk * kQsaQHeads * kQsaSplits * 256;
    float* split_ml_b = split_ml + (size_t)b * blk * kQsaQHeads * kQsaSplits * 2;

    const int U         = *union_cnt;
    const bool is_dense = (U == 0);
    const int base_tail = (pos0 + 1) & ~3;
    const int end_pos   = pos0 + blk - 1;
    const int n_tail    = end_pos - base_tail + 1;
    const int u4        = U << 2;
    const int n_kv      = is_dense ? (pos0 + blk) : (u4 + n_tail);

    const int chunk = (n_kv + kQsaSplits - 1) / kQsaSplits;
    const int i_beg = sp * chunk;
    const int i_end = min(n_kv, i_beg + chunk);

    if (i_beg >= i_end) {
        if (wid < blk && lane < 8) {
            const int th = wid * kQsaQHeads + kvh * 8 + lane;
            split_ml_b[((size_t)th * kQsaSplits + sp) * 2 + 0] = -FLT_MAX;
            split_ml_b[((size_t)th * kQsaSplits + sp) * 2 + 1] = 0.0f;
        }
        return;
    }

    extern __shared__ __half sm_dyn[];
    __half* sm_q  = sm_dyn;
    __half* sm_k  = sm_q  + 8 * 8 * kKS;
    __half* sm_vt = sm_k  + kTile * kKS;
    __half* sm_p  = sm_vt + 256 * kVtS;
    __shared__ uint8_t sm_mask[kTile];

    for (int idx = threadIdx.x; idx < blk * 8 * 128; idx += 256) {
        int t = idx >> 10, q = (idx >> 7) & 7, d2 = (idx & 127) * 2, qh = kvh * 8 + q;
        const __nv_bfloat162 q2 = *reinterpret_cast<const __nv_bfloat162*>(qg_b + ((size_t)t * kQsaQHeads + qh) * 512 + d2);
        float2 qf = __bfloat1622float2(q2);
        qf.x = fminf(fmaxf(qf.x * 0.0625f, -65000.0f), 65000.0f);
        qf.y = fminf(fmaxf(qf.y * 0.0625f, -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(sm_q + ((t * 8 + q) * kKS) + d2) = __float22half2_rn(qf);
    }
    __syncthreads();

    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    float acc[16][4];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = 0.0f;
    }

    const int b_ld = threadIdx.x >> 4;
    const int c_u4 = threadIdx.x & 15;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const __half z_h = __float2half(0.0f);
    const __half* my_q = sm_q + wid * (8 * kKS);
    __half*       my_p = sm_p + wid * (8 * kVtS);
    const uint8_t t_bit = (uint8_t)(1u << wid);

    for (int i0 = i_beg; i0 < i_end; i0 += kTile) {
        const int nb = min(kTile, i_end - i0);
#pragma unroll
        for (int b0 = 0; b0 < kTile; b0 += 16) {
            const int bb = b0 + b_ld;
            if (bb < nb) {
                const int i = i0 + bb;
                int kv_pos; uint8_t mask;
                if (is_dense) {
                    kv_pos = i;
                    int first_t = max(0, kv_pos - pos0);
                    mask = (first_t < blk) ? (uint8_t)(((1u << blk) - 1u) & ~((1u << first_t) - 1u)) : 0u;
                } else if (i < u4) {
                    const int gblk = __ldg(union_blocks + (i >> 2));
                    kv_pos = (gblk << 2) + (i & 3);
                    mask   = __ldg(union_masks + (i >> 2));
                } else {
                    kv_pos = base_tail + (i - u4);
                    uint8_t mm = 0u;
#pragma unroll
                    for (int tt = 0; tt < 8; ++tt) {
                        if (tt < blk) {
                            int p = pos0 + tt;
                            if (kv_pos >= ((p + 1) & ~3) && kv_pos <= p) mm |= (uint8_t)(1u << tt);
                        }
                    }
                    mask = mm;
                }
                if (c_u4 == 0) sm_mask[bb] = mask;
                qsa_load_kv16_to_smem<kVtS>(cache, kv_pos, kvh, bb, c_u4, sm_k + bb * kKS, sm_vt);
            } else {
                if (c_u4 == 0) sm_mask[bb] = 0u;
                reinterpret_cast<uint4*>(sm_k + bb * kKS + c_u4 * 16)[0] = z4;
                reinterpret_cast<uint4*>(sm_k + bb * kKS + c_u4 * 16)[1] = z4;
#pragma unroll
                for (int j = 0; j < 16; ++j) sm_vt[(c_u4 * 16 + j) * kVtS + bb] = z_h;
            }
        }
        __syncthreads();

        if (wid < blk) {
            const bool ok0 = (gid < nb) && ((sm_mask[gid] & t_bit) != 0u);
            const bool ok1 = ((gid + 8) < nb) && ((sm_mask[gid + 8] & t_bit) != 0u);
            const bool ok2 = ((gid + 16) < nb) && ((sm_mask[gid + 16] & t_bit) != 0u);
            const bool ok3 = ((gid + 24) < nb) && ((sm_mask[gid + 24] & t_bit) != 0u);
            if (__ballot_sync(0xFFFFFFFFu, ok0 || ok1 || ok2 || ok3) != 0u) {
                float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    const int c0 = ki * 16 + tid * 2, c8 = c0 + 8;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_q + gid * kKS + c0);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_q + gid * kKS + c8);
                    uint32_t a[4] = {
                        *reinterpret_cast<const uint32_t*>(sm_k + gid * kKS + c0),
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 8) * kKS + c0),
                        *reinterpret_cast<const uint32_t*>(sm_k + gid * kKS + c8),
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 8) * kKS + c8)
                    };
                    mma_f16_m16n8k16(s0, a, b0, b1);
                    uint32_t a2[4] = {
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 16) * kKS + c0),
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 24) * kKS + c0),
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 16) * kKS + c8),
                        *reinterpret_cast<const uint32_t*>(sm_k + (gid + 24) * kKS + c8)
                    };
                    mma_f16_m16n8k16(s1, a2, b0, b1);
                }
                if (!ok0) { s0[0] = -FLT_MAX; s0[1] = -FLT_MAX; }
                if (!ok1) { s0[2] = -FLT_MAX; s0[3] = -FLT_MAX; }
                if (!ok2) { s1[0] = -FLT_MAX; s1[1] = -FLT_MAX; }
                if (!ok3) { s1[2] = -FLT_MAX; s1[3] = -FLT_MAX; }

                float tm0 = fmaxf(fmaxf(s0[0], s0[2]), fmaxf(s1[0], s1[2]));
                float tm1 = fmaxf(fmaxf(s0[1], s0[3]), fmaxf(s1[1], s1[3]));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 16));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 8));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 4));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 16));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 8));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 4));

                const float new_m0 = fmaxf(m0, tm0), new_m1 = fmaxf(m1, tm1);
                const float al0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - new_m0);
                const float al1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - new_m1);

                const float p00 = (ok0 && new_m0 != -FLT_MAX) ? __expf(s0[0] - new_m0) : 0.0f;
                const float p01 = (ok0 && new_m1 != -FLT_MAX) ? __expf(s0[1] - new_m1) : 0.0f;
                const float p02 = (ok1 && new_m0 != -FLT_MAX) ? __expf(s0[2] - new_m0) : 0.0f;
                const float p03 = (ok1 && new_m1 != -FLT_MAX) ? __expf(s0[3] - new_m1) : 0.0f;
                const float p10 = (ok2 && new_m0 != -FLT_MAX) ? __expf(s1[0] - new_m0) : 0.0f;
                const float p11 = (ok2 && new_m1 != -FLT_MAX) ? __expf(s1[1] - new_m1) : 0.0f;
                const float p12 = (ok3 && new_m0 != -FLT_MAX) ? __expf(s1[2] - new_m0) : 0.0f;
                const float p13 = (ok3 && new_m1 != -FLT_MAX) ? __expf(s1[3] - new_m1) : 0.0f;

                float tl0 = (p00 + p02) + (p10 + p12);
                float tl1 = (p01 + p03) + (p11 + p13);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 16);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 8);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 4);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 16);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 8);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 4);

                l0 = fmaf(l0, al0, tl0); m0 = new_m0;
                l1 = fmaf(l1, al1, tl1); m1 = new_m1;

                my_p[(tid * 2 + 0) * kVtS + gid     ] = __float2half_rn(p00);
                my_p[(tid * 2 + 1) * kVtS + gid     ] = __float2half_rn(p01);
                my_p[(tid * 2 + 0) * kVtS + gid + 8 ] = __float2half_rn(p02);
                my_p[(tid * 2 + 1) * kVtS + gid + 8 ] = __float2half_rn(p03);
                my_p[(tid * 2 + 0) * kVtS + gid + 16] = __float2half_rn(p10);
                my_p[(tid * 2 + 1) * kVtS + gid + 16] = __float2half_rn(p11);
                my_p[(tid * 2 + 0) * kVtS + gid + 24] = __float2half_rn(p12);
                my_p[(tid * 2 + 1) * kVtS + gid + 24] = __float2half_rn(p13);
                __syncwarp(0xFFFFFFFFu);

#pragma unroll
                for (int dv_t = 0; dv_t < 16; ++dv_t) {
                    acc[dv_t][0] *= al0; acc[dv_t][1] *= al1; acc[dv_t][2] *= al0; acc[dv_t][3] *= al1;
                }
#pragma unroll
                for (int kb = 0; kb < kTile; kb += 16) {
                    const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(my_p + gid * kVtS + kb + tid * 2 + 0);
                    const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(my_p + gid * kVtS + kb + tid * 2 + 8);
#pragma unroll
                    for (int dv_t = 0; dv_t < 16; ++dv_t) {
                        const int dv0 = dv_t * 16 + gid, dv1 = dv0 + 8;
                        uint32_t va[4] = {
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv0 * kVtS + kb + tid * 2 + 0),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv1 * kVtS + kb + tid * 2 + 0),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv0 * kVtS + kb + tid * 2 + 8),
                            *reinterpret_cast<const uint32_t*>(sm_vt + dv1 * kVtS + kb + tid * 2 + 8)
                        };
                        mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wid < blk) {
        const int th0 = wid * kQsaQHeads + kvh * 8 + tid * 2 + 0, th1 = th0 + 1;
        float* so0 = split_o_b + ((size_t)th0 * kQsaSplits + sp) * 256;
        float* so1 = split_o_b + ((size_t)th1 * kQsaSplits + sp) * 256;
#pragma unroll
        for (int dv_t = 0; dv_t < 16; ++dv_t) {
            const int dv0 = dv_t * 16 + gid, dv1 = dv0 + 8;
            so0[dv0] = acc[dv_t][0]; so1[dv0] = acc[dv_t][1];
            so0[dv1] = acc[dv_t][2]; so1[dv1] = acc[dv_t][3];
        }
        if (gid == 0) {
            split_ml_b[((size_t)th0 * kQsaSplits + sp) * 2 + 0] = m0;
            split_ml_b[((size_t)th0 * kQsaSplits + sp) * 2 + 1] = l0;
            split_ml_b[((size_t)th1 * kQsaSplits + sp) * 2 + 0] = m1;
            split_ml_b[((size_t)th1 * kQsaSplits + sp) * 2 + 1] = l1;
        }
    }
}

__global__ void k_qsa_commit_tail_batch(const BatchStepMeta* __restrict__ meta, int qi) {
    const int b = blockIdx.x;
    const int d = threadIdx.x;
    const int pos_start = meta->pos_start[b];
    const int n_accept  = meta->n_commit[b];
    if (n_accept <= 0) return;
    const QsaLayerCache cache = meta->qsa_cache[qi][b];

    int new_len = pos_start + n_accept;
    int new_tail = new_len & 3;
    if (new_tail == 0) return;

    int old_tail = pos_start & 3;
    int tail_start_pos = new_len - new_tail;
    __nv_bfloat16 tmp[3];
    for (int i = 0; i < new_tail; ++i) {
        int p = tail_start_pos + i;
        if (p < pos_start) {
            int old_idx = p - (pos_start - old_tail);
            tmp[i] = cache.idx_k_tail[(size_t)old_idx * 128 + d];
        } else {
            tmp[i] = cache.idx_k_verify_raw[(size_t)(p - pos_start) * 128 + d];
        }
    }
    for (int i = 0; i < new_tail; ++i) cache.idx_k_tail[(size_t)i * 128 + d] = tmp[i];
}

} // namespace

static inline void qsa_register_pdl() {
    static const bool reg = []() {
        pdl_register(k_qsa_prep_fused_smallt, 2);
        pdl_register(k_qsa_prep_fused_smallt_batch, 2);
        pdl_register(k_qsa_idx_score_t1_v8, 2);
        pdl_register(k_qsa_idx_score_t1_batch_v8, 2);
        pdl_register(k_qsa_idx_topk_smallt_v2, 2);
        pdl_register(k_qsa_idx_topk_smallt_batch_v2, 2);
        pdl_register(k_qsa_attn_split2<kQsaSplitsT1>, 2);
        pdl_register(k_qsa_attn_split2<kQsaSplits>, 2);
        pdl_register(k_qsa_attn_split2<7>, 2);
        cudaFuncSetAttribute(k_qsa_attn_t1_4w32_split1, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_qsa_attn_t1_4w32_split1_batch<7>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_qsa_attn_t1_4w32_split1_batch<kQsaSplits>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_qsa_attn_t1_4w32_split1_batch<kQsaSplitsT1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)reg;
}

void qsa_forward(cublasHandle_t cublas,
                 const QsaWeights& w,
                 QsaLayerCache& cache,
                 const __nv_bfloat16* x_in,
                 __nv_bfloat16* out,
                 __nv_bfloat16* scratch_qgate,
                 __nv_bfloat16* scratch_k,
                 __nv_bfloat16* scratch_v,
                 __nv_bfloat16* scratch_iqk,
                 __nv_bfloat16* scratch_attn_out,
                 void*          scratch_idx_buf,
                 size_t         scratch_idx_bytes,
                 int32_t*       scratch_topk_groups,
                 float*         scratch_split_o,
                 float*         scratch_split_ml,
                 __nv_bfloat16* fp8_scratch,
                 int pos_start,
                 int T,
                 bool is_verify,
                 cudaStream_t stream,
                 const int32_t* d_pos_start,
                 const int32_t* d_mrope_pos3,
                 int mrope_stride,
                 int rope_delta,
                 const int32_t* d_rope_delta,
                 const float** out_deferred_scale) {
    if (out_deferred_scale) *out_deferred_scale = nullptr;
    if (T <= 0) return;
    qsa_register_pdl();

    static int sp_q1 = 0;
    cudaStreamCaptureStatus cs_q1 = cudaStreamCaptureStatusNone;
    const bool do_q1 = subprof_enabled() && (T == 1) &&
                       (cudaStreamIsCapturing(stream, &cs_q1) == cudaSuccess && cs_q1 == cudaStreamCaptureStatusNone) &&
                       (++sp_q1 == 15);
    cudaEvent_t qe0, qe1; float qdt = 0;
    double q_proj_ms = 0, q_prep_ms = 0, q_idx_ms = 0, q_attn_ms = 0, q_out_ms = 0;
    auto qm0 = [&]() { if (do_q1) cudaEventRecord(qe0, stream); };
    auto qm1 = [&](double& a) { if (do_q1) { cudaEventRecord(qe1, stream); cudaEventSynchronize(qe1); cudaEventElapsedTime(&qdt, qe0, qe1); a += qdt; } };
    if (do_q1) { cudaEventCreate(&qe0); cudaEventCreate(&qe1); }

    // 1) Projections: 4-way exact-14-SM-wave fusion (T<=32 FP8) OR shared FP8 input quant (T>=64 prefill)!
    qm0();
    bool q_need_sc = false;
    if (!dense_linear_4way_smallm(w.q_proj, scratch_qgate, w.k_proj, scratch_k,
                                  w.v_proj, scratch_v, w.idx_qk_proj, scratch_iqk,
                                  x_in, T, stream)) {
        Fp8QuantAct qx{};
        if (T >= 64 && w.q_proj.dtype == DenseDType::FP8 && w.k_proj.dtype == DenseDType::FP8 &&
            w.v_proj.dtype == DenseDType::FP8 && w.idx_qk_proj.dtype == DenseDType::FP8 &&
            dense_quantize_x_fp8(x_in, T, kHidden, fp8_scratch, qx, stream)) {
            q_need_sc = dense_linear_prequant_fp8(cublas, w.q_proj,      qx, x_in, scratch_qgate, stream, false, true);
            dense_linear_prequant_fp8(cublas, w.k_proj,      qx, x_in, scratch_k,     stream, false);
            dense_linear_prequant_fp8(cublas, w.v_proj,      qx, x_in, scratch_v,     stream, false);
            dense_linear_prequant_fp8(cublas, w.idx_qk_proj, qx, x_in, scratch_iqk,   stream, false);
        } else {
            q_need_sc = dense_linear(cublas, w.q_proj, x_in, scratch_qgate, T, fp8_scratch, stream, false, true);
            dense_linear(cublas, w.k_proj,      x_in, scratch_k,     T, fp8_scratch, stream, false);
            dense_linear(cublas, w.v_proj,      x_in, scratch_v,     T, fp8_scratch, stream, false);
            dense_linear(cublas, w.idx_qk_proj, x_in, scratch_iqk,   T, fp8_scratch, stream, false);
        }
    }
    qm1(q_proj_ms);

    // 2+3) Q/KV/idx_Q norm+RoPE+KV store + idx_K compress (fused into 1 launch for T <= 8 when 1D RoPE!)
    qm0();
    if (T <= 8 && !q_need_sc && !d_mrope_pos3) {
        k_qsa_prep_fused_smallt<<<T * (kQsaQHeads + kQsaKVHeads + kIdxQHeads) + 1, 256, 0, stream>>>(
            scratch_qgate, scratch_k, scratch_v, scratch_iqk,
            w.q_norm, w.k_norm, w.idx_q_norm, w.idx_k_norm,
            cache, pos_start, T, is_verify, d_pos_start, rope_delta, d_rope_delta);
    } else {
        static const bool qsa_prep_v8 = []() {
            const char* e = std::getenv("PICO_QSA_PREP_V8");
            return e ? (std::atoi(e) != 0) : true;
        }();
        if (qsa_prep_v8) {
            k_qsa_q_norm_rope_v8<<<T, 256, 0, stream>>>(
                scratch_qgate, w.q_norm, q_need_sc ? w.q_proj.row_scale : nullptr, pos_start, d_pos_start,
                d_mrope_pos3, mrope_stride, rope_delta, d_rope_delta);
            k_qsa_kv_norm_rope_store_v8<<<(T + 7) / 8, 256, 0, stream>>>(
                scratch_k, scratch_v, w.k_norm, cache, pos_start, T, d_pos_start,
                d_mrope_pos3, mrope_stride, rope_delta, d_rope_delta);
            k_qsa_idx_q_norm_rope_v8<<<(T + 7) / 8, 256, 0, stream>>>(
                scratch_iqk, w.idx_q_norm, pos_start, T, d_pos_start,
                d_mrope_pos3, mrope_stride, rope_delta, d_rope_delta);
        } else {
            dim3 gq(T, kQsaQHeads), gkv(T, kQsaKVHeads);
            k_qsa_q_norm_rope<<<gq, 256, 0, stream>>>(
                scratch_qgate, w.q_norm, q_need_sc ? w.q_proj.row_scale : nullptr, pos_start, d_pos_start,
                d_mrope_pos3, mrope_stride, rope_delta, d_rope_delta);
            k_qsa_kv_norm_rope_store<<<gkv, 256, 0, stream>>>(
                scratch_k, scratch_v, w.k_norm, cache, pos_start, d_pos_start,
                d_mrope_pos3, mrope_stride, rope_delta, d_rope_delta);

            dim3 giq(T, kIdxQHeads);
            k_qsa_idx_q_norm_rope<<<giq, 128, 0, stream>>>(
                scratch_iqk, w.idx_q_norm, pos_start, d_pos_start,
                d_mrope_pos3, mrope_stride, rope_delta, d_rope_delta);
        }
        if (T >= 16 && !is_verify && d_pos_start == nullptr && d_rope_delta == nullptr) {
            const int tail_len = pos_start & 3;
            const int n_grp    = (tail_len + T) >> 2;
            const int new_tail = (tail_len + T) & 3;
            if (n_grp > 0) {
                if (qsa_prep_v8) {
                    k_qsa_idx_k_compress_prefill_v8<<<(n_grp + 31) / 32, 256, 0, stream>>>(
                        scratch_iqk, w.idx_k_norm, cache, pos_start, tail_len, n_grp,
                        d_mrope_pos3, mrope_stride, rope_delta);
                } else {
                    k_qsa_idx_k_compress_prefill<<<n_grp, 128, 0, stream>>>(
                        scratch_iqk, w.idx_k_norm, cache, pos_start, tail_len,
                        d_mrope_pos3, mrope_stride, rope_delta);
                }
            }
            if (new_tail > 0) {
                k_qsa_idx_k_save_tail<<<1, 128, 0, stream>>>(scratch_iqk, cache, T, new_tail);
            }
        } else {
            k_qsa_idx_k_compress<<<1, 128, 0, stream>>>(
                scratch_iqk, w.idx_k_norm, cache, pos_start, T, is_verify, d_pos_start,
                d_mrope_pos3, mrope_stride, rope_delta, d_rope_delta);
        }
    }
    qm1(q_prep_ms);

    // 4) Indexer Top-512 block selection (static Split-G for T<=8; cuBLAS BF16+SMEM for Prefill!)
    static int sp_idx = 0;
    const bool do_idx_sp = subprof_enabled() && (T == 2048) && (pos_start >= 18000) && ((++sp_idx % 10) == 5);
    cudaEvent_t ie0, ie1;
    if (do_idx_sp) { cudaEventCreate(&ie0); cudaEventCreate(&ie1); cudaEventRecord(ie0, stream); }
    qm0();
    run_qsa_indexer_topk(cublas, scratch_iqk, cache.idx_k_comp,
                         scratch_idx_buf, scratch_idx_bytes,
                         scratch_topk_groups, pos_start, T, stream, d_pos_start, false, cache.max_ctx >> 2);
    qm1(q_idx_ms);
    if (do_idx_sp) {
        cudaEventRecord(ie1, stream); cudaEventSynchronize(ie1);
        float ims = 0; cudaEventElapsedTime(&ims, ie0, ie1);
        fprintf(stderr, "[subprof QSA_INDEXER x10 pos=%d] total=%.2fms\n", pos_start, 10.0f * ims);
        cudaEventDestroy(ie0); cudaEventDestroy(ie1);
    }

    // 5) GQA-8 Attention * sigmoid(gate):
    //    - T <= 8:                 Tensor Core mma_f16 Split-KV Decode/Verify (100% static CUDA Graph!)
    //    - T >= 32 & dense prefix: Blackwell tcgen05 Dense cuBLAS Attention
    //    - T >= 32 & sparse FP8:   Blackwell tcgen05 Union-64 + M=512 FP8-QK & FP8-PV Attention!
    //    - else:                   mma_f16 GQA-8 FlashAttention
    qm0();
    bool out_preamax = false;
    if (T <= 8) {
        run_qsa_smallt_attn(scratch_qgate, cache, scratch_topk_groups, scratch_idx_buf,
                            scratch_split_o, scratch_split_ml, scratch_attn_out,
                            pos_start, T, stream, d_pos_start);
    } else if (T >= 32 && (((pos_start + T) >> 2) <= kIdxTopBlocks) && scratch_idx_buf != nullptr) {
        run_qsa_dense_tcgen05(cublas, scratch_qgate, cache, scratch_idx_buf, scratch_attn_out, pos_start, T, stream);
    } else if (T >= 32 && cache.kv_dtype == KvDType::FP8 && scratch_idx_buf != nullptr) {
        float* d_amax = (w.o_proj.dtype == DenseDType::FP8 && fp8_scratch != nullptr)
            ? lt_context().d_part_amax : nullptr;
        out_preamax = run_qsa_sparse_union128(scratch_qgate, cache, scratch_topk_groups,
                                              scratch_idx_buf, scratch_attn_out, pos_start, T, stream, d_amax);
    } else {
        dim3 gd(T, kQsaKVHeads);
        k_qsa_attn_gqa8_mma<<<gd, 128, 0, stream>>>(
            scratch_qgate, cache, scratch_topk_groups, scratch_attn_out, pos_start, 0);
    }
    qm1(q_attn_ms);

    // 6) Output projection (when out_deferred_scale != nullptr, skip row_scale pass and fuse into HC4 inject_add!)
    qm0();
    const bool want_skip_sc = (out_deferred_scale != nullptr);
    const bool need_out_sc = dense_linear(cublas, w.o_proj, scratch_attn_out, out, T, fp8_scratch, stream, false, want_skip_sc, out_preamax);
    if (out_deferred_scale) *out_deferred_scale = need_out_sc ? w.o_proj.row_scale : nullptr;
    qm1(q_out_ms);
    if (do_q1) {
        fprintf(stderr, "[subprof QSA_T1 x10] total=%.2fms | qkv_iqk=%.2f prep=%.2f idx=%.2f attn=%.2f out=%.2f\n",
                10*(q_proj_ms+q_prep_ms+q_idx_ms+q_attn_ms+q_out_ms),
                10*q_proj_ms, 10*q_prep_ms, 10*q_idx_ms, 10*q_attn_ms, 10*q_out_ms);
        cudaEventDestroy(qe0); cudaEventDestroy(qe1);
    }
}

void qsa_forward_batch(cublasHandle_t cublas,
                       const QsaWeights& w,
                       QsaLayerCache* const* caches,
                       const __nv_bfloat16* x_in,
                       __nv_bfloat16* out,
                       __nv_bfloat16* scratch_qgate,
                       __nv_bfloat16* scratch_k,
                       __nv_bfloat16* scratch_v,
                       __nv_bfloat16* scratch_iqk,
                       __nv_bfloat16* scratch_attn_out,
                       void*          scratch_idx_buf,
                       size_t         scratch_idx_bytes,
                       int32_t*       scratch_topk_groups,
                       float*         scratch_split_o,
                       float*         scratch_split_ml,
                       __nv_bfloat16* fp8_scratch,
                       const int*     pos_starts,
                       int B, int blk,
                       bool is_verify,
                       cudaStream_t stream,
                       const int*     rope_deltas) {
    const int T_tot = B * blk;
    if (T_tot <= 0) return;
    qsa_register_pdl();

    // 1) Shared batched projections across all B slots (4-way fused for T_tot <= 32 FP8!)
    if (!dense_linear_4way_smallm(w.q_proj, scratch_qgate, w.k_proj, scratch_k,
                                  w.v_proj, scratch_v, w.idx_qk_proj, scratch_iqk,
                                  x_in, T_tot, stream)) {
        dense_linear(cublas, w.q_proj,      x_in, scratch_qgate, T_tot, fp8_scratch, stream, false, false);
        dense_linear(cublas, w.k_proj,      x_in, scratch_k,     T_tot, fp8_scratch, stream, false, false);
        dense_linear(cublas, w.v_proj,      x_in, scratch_v,     T_tot, fp8_scratch, stream, false, false);
        dense_linear(cublas, w.idx_qk_proj, x_in, scratch_iqk,   T_tot, fp8_scratch, stream, false, false);
    }

    // 2) Per-slot fused Q/KV/idx prep + Indexer + Shared-KV Split-14 Tensor Core GQA-8 Attention
    dim3 gq(blk, kQsaQHeads), gkv(blk, kQsaKVHeads), giq(blk, kIdxQHeads);
    for (int b = 0; b < B; ++b) {
        QsaLayerCache& cache = *caches[b];
        const int pos0   = pos_starts[b];
        const int rdelta = rope_deltas ? rope_deltas[b] : 0;
        __nv_bfloat16* qg_b   = scratch_qgate    + (size_t)b * blk * kQsaQGateDim;
        __nv_bfloat16* k_b    = scratch_k        + (size_t)b * blk * kQsaKVDim;
        __nv_bfloat16* v_b    = scratch_v        + (size_t)b * blk * kQsaKVDim;
        __nv_bfloat16* iqk_b  = scratch_iqk      + (size_t)b * blk * kIdxProjDim;
        __nv_bfloat16* attn_b = scratch_attn_out + (size_t)b * blk * kQsaQDim;

        if (blk <= 8) {
            k_qsa_prep_fused_smallt<<<blk * (kQsaQHeads + kQsaKVHeads + kIdxQHeads) + 1, 256, 0, stream>>>(
                qg_b, k_b, v_b, iqk_b,
                w.q_norm, w.k_norm, w.idx_q_norm, w.idx_k_norm,
                cache, pos0, blk, is_verify, nullptr, rdelta, nullptr);
        } else {
            k_qsa_q_norm_rope<<<gq, 256, 0, stream>>>(qg_b, w.q_norm, nullptr, pos0, nullptr, nullptr, 0, rdelta, nullptr);
            k_qsa_kv_norm_rope_store<<<gkv, 256, 0, stream>>>(k_b, v_b, w.k_norm, cache, pos0, nullptr, nullptr, 0, rdelta, nullptr);
            k_qsa_idx_q_norm_rope<<<giq, 128, 0, stream>>>(iqk_b, w.idx_q_norm, pos0, nullptr, nullptr, 0, rdelta, nullptr);
            k_qsa_idx_k_compress<<<1, 128, 0, stream>>>(iqk_b, w.idx_k_norm, cache, pos0, blk, is_verify, nullptr, nullptr, 0, rdelta, nullptr);
        }

        run_qsa_indexer_topk(cublas, iqk_b, cache.idx_k_comp,
                             scratch_idx_buf, scratch_idx_bytes,
                             scratch_topk_groups, pos0, blk, stream, nullptr);

        run_qsa_smallt_attn(qg_b, cache, scratch_topk_groups, scratch_idx_buf,
                            scratch_split_o, scratch_split_ml, attn_b, pos0, blk, stream, nullptr);
    }

    // 3) Shared batched output projection
    dense_linear(cublas, w.o_proj, scratch_attn_out, out, T_tot, fp8_scratch, stream, false);
}

void qsa_forward_batch_meta(cublasHandle_t cublas,
                            const QsaWeights& w,
                            const BatchStepMeta* d_meta,
                            int qsa_layer_idx,
                            const __nv_bfloat16* x_in,
                            __nv_bfloat16* out,
                            __nv_bfloat16* scratch_qgate,
                            __nv_bfloat16* scratch_k,
                            __nv_bfloat16* scratch_v,
                            __nv_bfloat16* scratch_iqk,
                            __nv_bfloat16* scratch_attn_out,
                            void*          scratch_idx_buf,
                            int32_t*       scratch_topk_groups,
                            float*         scratch_split_o,
                            float*         scratch_split_ml,
                            __nv_bfloat16* fp8_scratch,
                            int B, int blk,
                            bool is_verify,
                            cudaStream_t stream) {
    const int T_tot = B * blk;
    if (T_tot <= 0) return;
    qsa_register_pdl();

    static int sp_qb4 = 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const bool do_sp = subprof_enabled() && (B == 4 && blk == 1) &&
                       (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) && (++sp_qb4 == 5);
    cudaEvent_t e0, e1; float dt = 0;
    double t_in=0, t_prep=0, t_idx=0, t_attn=0, t_out=0;
    auto m0 = [&]() { if (do_sp) cudaEventRecord(e0, stream); };
    auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1); a += dt; } };
    if (do_sp) { cudaEventCreate(&e0); cudaEventCreate(&e1); }

    m0();
    // 1) Shared batched projections across all B slots (4-way fused for T_tot <= 32 FP8!)
    if (!dense_linear_4way_smallm(w.q_proj, scratch_qgate, w.k_proj, scratch_k,
                                  w.v_proj, scratch_v, w.idx_qk_proj, scratch_iqk,
                                  x_in, T_tot, stream)) {
        dense_linear(cublas, w.q_proj,      x_in, scratch_qgate, T_tot, fp8_scratch, stream, false, false);
        dense_linear(cublas, w.k_proj,      x_in, scratch_k,     T_tot, fp8_scratch, stream, false, false);
        dense_linear(cublas, w.v_proj,      x_in, scratch_v,     T_tot, fp8_scratch, stream, false, false);
        dense_linear(cublas, w.idx_qk_proj, x_in, scratch_iqk,   T_tot, fp8_scratch, stream, false, false);
    }
    m1(t_in);

    // 2) Single-launch 3D-grid Prep + Indexer + Attention across ALL B slots (100% static CUDA Graph safe!)
    m0();
    k_qsa_prep_fused_smallt_batch<<<dim3(blk * (kQsaQHeads + kQsaKVHeads + kIdxQHeads) + 1, B), 256, 0, stream>>>(
        scratch_qgate, scratch_k, scratch_v, scratch_iqk,
        w.q_norm, w.k_norm, w.idx_q_norm, w.idx_k_norm,
        d_meta, qsa_layer_idx, blk, is_verify);
    m1(t_prep);

    static const int dec_idx_v2 = []() {
        const char* e = std::getenv("PICO_QSA_DEC_IDX_V2");
        return e ? std::atoi(e) : 1;
    }();
    if (blk == 1) {
        m0();
        if (dec_idx_v2) {
            k_qsa_idx_score_t1_batch_v8<<<dim3(56, B), 128, 0, stream>>>(
                scratch_iqk, d_meta, qsa_layer_idx, static_cast<float*>(scratch_idx_buf));
            k_qsa_idx_topk_smallt_batch_v2<<<dim3(1, B), 256, 0, stream>>>(
                static_cast<const float*>(scratch_idx_buf), scratch_topk_groups, d_meta, 1);
        } else {
            k_qsa_idx_score_t1_batch<<<dim3(56, B), 128, 0, stream>>>(
                scratch_iqk, d_meta, qsa_layer_idx, static_cast<float*>(scratch_idx_buf));
            k_qsa_idx_topk_smallt_batch<<<dim3(1, B), 256, 0, stream>>>(
                static_cast<const float*>(scratch_idx_buf), scratch_topk_groups, d_meta, 1);
        }
        m1(t_idx);
        m0();
        static const int use_2w = []() {
            const char* e = std::getenv("PICO_QSA_2W");
            return e ? std::atoi(e) : 1;
        }();
        static const int use_t32 = []() {
            const char* e = std::getenv("PICO_QSA_T32");
            return e ? std::atoi(e) : 0;
        }();
        static const int b_splits = []() {
            const char* e = std::getenv("PICO_QSA_BSPLITS");
            return e ? std::atoi(e) : 7;
        }();
        if (B >= 2 && b_splits != kQsaSplitsT1) {
            if (b_splits == 7 && (use_t32 || use_2w)) {
                if (use_t32) {
                    k_qsa_attn_t1_4w32_split1_batch<7><<<dim3(7, kQsaKVHeads, B), 128, 0, stream>>>(
                        scratch_qgate, d_meta, qsa_layer_idx, scratch_topk_groups, scratch_split_o, scratch_split_ml);
                } else {
                    k_qsa_attn_t1_2w_split1_batch<7><<<dim3(7, kQsaKVHeads, B), 128, 0, stream>>>(
                        scratch_qgate, d_meta, qsa_layer_idx, scratch_topk_groups, scratch_split_o, scratch_split_ml);
                }
                k_qsa_attn_split2<7><<<B * kQsaQHeads, 256, 0, stream>>>(
                    scratch_qgate, scratch_split_o, scratch_split_ml, scratch_attn_out);
            } else {
                if (use_t32) {
                    k_qsa_attn_t1_4w32_split1_batch<kQsaSplits><<<dim3(kQsaSplits, kQsaKVHeads, B), 128, 0, stream>>>(
                        scratch_qgate, d_meta, qsa_layer_idx, scratch_topk_groups, scratch_split_o, scratch_split_ml);
                } else if (use_2w) {
                    k_qsa_attn_t1_2w_split1_batch<kQsaSplits><<<dim3(kQsaSplits, kQsaKVHeads, B), 128, 0, stream>>>(
                        scratch_qgate, d_meta, qsa_layer_idx, scratch_topk_groups, scratch_split_o, scratch_split_ml);
                } else {
                    k_qsa_attn_t1_mma_split1_batch<kQsaSplits><<<dim3(kQsaSplits, kQsaKVHeads, B), 128, 0, stream>>>(
                        scratch_qgate, d_meta, qsa_layer_idx, scratch_topk_groups, scratch_split_o, scratch_split_ml);
                }
                k_qsa_attn_split2<kQsaSplits><<<B * kQsaQHeads, 256, 0, stream>>>(
                    scratch_qgate, scratch_split_o, scratch_split_ml, scratch_attn_out);
            }
        } else {
            if (use_t32) {
                k_qsa_attn_t1_4w32_split1_batch<kQsaSplitsT1><<<dim3(kQsaSplitsT1, kQsaKVHeads, B), 128, 0, stream>>>(
                    scratch_qgate, d_meta, qsa_layer_idx, scratch_topk_groups, scratch_split_o, scratch_split_ml);
            } else if (use_2w) {
                k_qsa_attn_t1_2w_split1_batch<kQsaSplitsT1><<<dim3(kQsaSplitsT1, kQsaKVHeads, B), 128, 0, stream>>>(
                    scratch_qgate, d_meta, qsa_layer_idx, scratch_topk_groups, scratch_split_o, scratch_split_ml);
            } else {
                k_qsa_attn_t1_mma_split1_batch<kQsaSplitsT1><<<dim3(kQsaSplitsT1, kQsaKVHeads, B), 128, 0, stream>>>(
                    scratch_qgate, d_meta, qsa_layer_idx, scratch_topk_groups, scratch_split_o, scratch_split_ml);
            }
            k_qsa_attn_split2<kQsaSplitsT1><<<B * kQsaQHeads, 256, 0, stream>>>(
                scratch_qgate, scratch_split_o, scratch_split_ml, scratch_attn_out);
        }
        m1(t_attn);
    } else {
        constexpr int kBuildSmem = kSmallUnionHash * (int)(sizeof(int32_t) + sizeof(uint32_t));
        constexpr int kAttnSmem  = (8 * 8 * 264 + 32 * 264 + 256 * 34 + 8 * 8 * 34) * (int)sizeof(__half);
        static bool batch_attr_set = false;
        if (!batch_attr_set) {
            CUDA_CHECK(cudaFuncSetAttribute(k_qsa_build_union_smallt_batch, cudaFuncAttributeMaxDynamicSharedMemorySize, kBuildSmem));
            CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_sharedkv_mma_split1_batch, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem));
            batch_attr_set = true;
        }
        k_qsa_idx_score_smallt_mma_batch<<<dim3(56, B), 128, 0, stream>>>(
            scratch_iqk, d_meta, qsa_layer_idx, static_cast<float*>(scratch_idx_buf), blk);
        if (dec_idx_v2) {
            k_qsa_idx_topk_smallt_batch_v2<<<dim3(blk, B), 256, 0, stream>>>(
                static_cast<const float*>(scratch_idx_buf), scratch_topk_groups, d_meta, blk);
        } else {
            k_qsa_idx_topk_smallt_batch<<<dim3(blk, B), 256, 0, stream>>>(
                static_cast<const float*>(scratch_idx_buf), scratch_topk_groups, d_meta, blk);
        }
        k_qsa_build_union_smallt_batch<<<B, 512, kBuildSmem, stream>>>(
            scratch_topk_groups, static_cast<uint8_t*>(scratch_idx_buf), d_meta, blk);
        k_qsa_attn_sharedkv_mma_split1_batch<<<dim3(kQsaSplits, kQsaKVHeads, B), 256, kAttnSmem, stream>>>(
            scratch_qgate, d_meta, qsa_layer_idx, static_cast<const uint8_t*>(scratch_idx_buf),
            scratch_split_o, scratch_split_ml, blk);
        k_qsa_attn_split2<<<T_tot * kQsaQHeads, 256, 0, stream>>>(
            scratch_qgate, scratch_split_o, scratch_split_ml, scratch_attn_out);
    }

    // 3) Shared batched output projection
    m0();
    dense_linear(cublas, w.o_proj, scratch_attn_out, out, T_tot, fp8_scratch, stream, false);
    m1(t_out);
    if (do_sp) {
        fprintf(stderr, "[subprof QSA_B4T1 x10] total=%.2fms | qkv_iqk=%.2f prep=%.2f idx=%.2f attn=%.2f out=%.2f\n",
                10*(t_in+t_prep+t_idx+t_attn+t_out), 10*t_in, 10*t_prep, 10*t_idx, 10*t_attn, 10*t_out);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
}

void qsa_commit_tail(QsaLayerCache& cache, int pos_start, int n_accept, cudaStream_t stream) {
    if (n_accept <= 0) return;
    k_qsa_commit_tail<<<1, 128, 0, stream>>>(cache, pos_start, n_accept);
}

void qsa_commit_tail_batch_meta(const BatchStepMeta* d_meta, int qsa_layer_idx, int B, cudaStream_t stream) {
    if (B <= 0) return;
    k_qsa_commit_tail_batch<<<B, 128, 0, stream>>>(d_meta, qsa_layer_idx);
}

void qsa_test_attn_compare(cublasHandle_t cublas,
                           const __nv_bfloat16* q_gate,
                           const QsaLayerCache& cache,
                           const int32_t* topk_groups,
                           void* scratch_buf,
                           size_t scratch_bytes,
                           __nv_bfloat16* out_ref,
                           __nv_bfloat16* out_fast,
                           int pos_start,
                           int T,
                           cudaStream_t stream) {
    (void)scratch_bytes;
    dim3 gd(T, kQsaKVHeads);
    k_qsa_attn_gqa8_direct<<<gd, 256, 0, stream>>>(q_gate, cache, topk_groups, out_ref, pos_start);
    const bool all_dense = (((pos_start + T) >> 2) <= kIdxTopBlocks);
    if (T >= 32 && all_dense && scratch_buf != nullptr) {
        run_qsa_dense_tcgen05(cublas, q_gate, cache, scratch_buf, out_fast, pos_start, T, stream);
    } else if (T >= 32 && cache.kv_dtype == KvDType::FP8 && scratch_buf != nullptr) {
        run_qsa_sparse_union128(q_gate, cache, topk_groups, scratch_buf, out_fast, pos_start, T, stream);
    } else {
        k_qsa_attn_gqa8_mma<<<gd, 128, 0, stream>>>(q_gate, cache, topk_groups, out_fast, pos_start, 0);
    }
}

void qsa_test_small_compare(const __nv_bfloat16* q_gate,
                            const QsaLayerCache& cache,
                            const int32_t* topk_groups,
                            void* scratch_buf,
                            float* split_o,
                            float* split_ml,
                            __nv_bfloat16* out_ref,
                            __nv_bfloat16* out_fast,
                            int pos_start,
                            int T,
                            cudaStream_t stream) {
    dim3 gd(T, kQsaKVHeads);
    k_qsa_attn_gqa8_direct<<<gd, 256, 0, stream>>>(q_gate, cache, topk_groups, out_ref, pos_start);
    run_qsa_smallt_attn(q_gate, cache, topk_groups, scratch_buf, split_o, split_ml, out_fast, pos_start, T, stream, nullptr);
}

void qsa_test_indexer_tiled_compare(cublasHandle_t cublas,
                                    const __nv_bfloat16* scratch_iqk,
                                    const __nv_bfloat16* idx_k_comp,
                                    void* scratch_buf,
                                    size_t scratch_bytes,
                                    int32_t* topk_ref,
                                    int32_t* topk_tiled,
                                    int pos_start,
                                    int T,
                                    cudaStream_t stream) {
    run_qsa_indexer_topk(cublas, scratch_iqk, idx_k_comp, scratch_buf, scratch_bytes,
                         topk_ref, pos_start, T, stream, nullptr, /*force_legacy_full=*/true);
    run_qsa_indexer_topk(cublas, scratch_iqk, idx_k_comp, scratch_buf, scratch_bytes,
                         topk_tiled, pos_start, T, stream, nullptr, /*force_legacy_full=*/false);
    if (std::getenv("PICO_BENCH_IDX")) {
        // Compute exact top-512 recall vs BF16 reference (useful when evaluating FP8 modes 7/8!)
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int32_t> hr((size_t)T * kIdxTopBlocks), ht((size_t)T * kIdxTopBlocks);
        CUDA_CHECK(cudaMemcpy(hr.data(), topk_ref,   hr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ht.data(), topk_tiled, ht.size() * 4, cudaMemcpyDeviceToHost));
        double sum_rec = 0.0; int min_hit = kIdxTopBlocks;
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> a(hr.begin() + t * kIdxTopBlocks, hr.begin() + (t + 1) * kIdxTopBlocks);
            std::vector<int32_t> b(ht.begin() + t * kIdxTopBlocks, ht.begin() + (t + 1) * kIdxTopBlocks);
            std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
            int hit = 0; size_t ia = 0, ib = 0;
            while (ia < a.size() && ib < b.size()) {
                if (a[ia] == b[ib]) { ++hit; ++ia; ++ib; }
                else if (a[ia] < b[ib]) ++ia;
                else ++ib;
            }
            sum_rec += (double)hit / kIdxTopBlocks;
            if (hit < min_hit) min_hit = hit;
        }
        fprintf(stderr, "  [IDX RECALL vs BF16 ref] avg=%.2f%% min=%d/512\n", 100.0 * sum_rec / T, min_hit);
        // Real non-zero random 128K Indexer benchmark (pos=129024, T=2048, G=32768 -> x10 layers!)
        constexpr int bpos = 129024, bT = 2048, bG = (bpos + bT) >> 2;
        uint64_t r = 123456789ull;
        auto r01 = [&]() -> float { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return (float)(r & 0xFFFFFFu) / 16777216.0f; };
        std::vector<__nv_bfloat16> hq((size_t)bT * kIdxProjDim), hk((size_t)bG * kIdxHeadDim);
        for (auto& v : hq) v = __float2bfloat16((r01() - 0.5f) * 1.5f);
        for (auto& v : hk) v = __float2bfloat16((r01() - 0.5f) * 1.5f);
        __nv_bfloat16 *dq = nullptr, *dk = nullptr; int32_t *do_t = nullptr;
        CUDA_CHECK(cudaMalloc(&dq, hq.size() * 2));
        CUDA_CHECK(cudaMalloc(&dk, hk.size() * 2));
        CUDA_CHECK(cudaMalloc(&do_t, (size_t)bT * kIdxTopBlocks * 4));
        CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        // Warmup
        run_qsa_indexer_topk(cublas, dq, dk, scratch_buf, scratch_bytes, do_t, bpos, bT, stream, nullptr, false);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int it = 0; it < 10; ++it) {
            run_qsa_indexer_topk(cublas, dq, dk, scratch_buf, scratch_bytes, do_t, bpos, bT, stream, nullptr, false);
        }
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        fprintf(stderr, "  [BENCH_IDX 128K NON-ZERO x10 layers] total=%.2f ms (per-layer=%.2f ms)\n", ms, ms / 10.0f);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dq); cudaFree(dk); cudaFree(do_t);
    }
}

} // namespace pico
