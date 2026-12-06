#include "vision.cuh"
#include "dense.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace pico {
namespace {

// ============================================================================
// 1. Add patch_embed bias + 4-tap bilinear pos_embed (align_corners=True)
//    Grid = (N_patch), Block = 256 (handles 1152 dims)
// ============================================================================
__global__ void k_vis_add_bias_pos_embed(__nv_bfloat16* __restrict__ hidden,        // [N_patch, 1152]
                                         const __nv_bfloat16* __restrict__ bias,    // [1152]
                                         const __nv_bfloat16* __restrict__ pos_emb, // [2304, 1152]
                                         const int32_t* __restrict__ interp_idx,    // [N_patch, 4]
                                         const float* __restrict__ interp_wt) {     // [N_patch, 4]
    const int p = blockIdx.x;
    const int i0 = interp_idx[p * 4 + 0];
    const int i1 = interp_idx[p * 4 + 1];
    const int i2 = interp_idx[p * 4 + 2];
    const int i3 = interp_idx[p * 4 + 3];
    const float w0 = interp_wt[p * 4 + 0];
    const float w1 = interp_wt[p * 4 + 1];
    const float w2 = interp_wt[p * 4 + 2];
    const float w3 = interp_wt[p * 4 + 3];

    __nv_bfloat16* row = hidden + (size_t)p * kVisHidden;
    const __nv_bfloat16* e0 = pos_emb + (size_t)i0 * kVisHidden;
    const __nv_bfloat16* e1 = pos_emb + (size_t)i1 * kVisHidden;
    const __nv_bfloat16* e2 = pos_emb + (size_t)i2 * kVisHidden;
    const __nv_bfloat16* e3 = pos_emb + (size_t)i3 * kVisHidden;

    for (int d = threadIdx.x; d < kVisHidden; d += blockDim.x) {
        float x = bf16_to_f32(row[d]) + bf16_to_f32(__ldg(bias + d));
        float pe = w0 * bf16_to_f32(__ldg(e0 + d))
                 + w1 * bf16_to_f32(__ldg(e1 + d))
                 + w2 * bf16_to_f32(__ldg(e2 + d))
                 + w3 * bf16_to_f32(__ldg(e3 + d));
        // Match PyTorch: hidden = patch_embed(x) + pos_embeds.to(bf16)
        float pe_bf = bf16_to_f32(f32_to_bf16(pe));
        row[d] = f32_to_bf16(bf16_to_f32(f32_to_bf16(x)) + pe_bf);
    }
}

// ============================================================================
// 2. Standard nn.LayerNorm(1152, eps=1e-6) with weight + bias (NOT 1+w!)
//    Grid = (N_patch), Block = 256
// ============================================================================
__global__ void k_vis_layernorm(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ w,
                                const __nv_bfloat16* __restrict__ b,
                                __nv_bfloat16* __restrict__ out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const __nv_bfloat16* rx = x + (size_t)row * kVisHidden;
    __nv_bfloat16* ro = out + (size_t)row * kVisHidden;

    __shared__ float sm_x[kVisHidden];
    __shared__ float sm_red[8];

    float sum = 0.0f;
    for (int d = tid; d < kVisHidden; d += blockDim.x) {
        float v = bf16_to_f32(rx[d]);
        sm_x[d] = v;
        sum += v;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) sm_red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_red[0] = s / (float)kVisHidden;
    }
    __syncthreads();
    const float mean = sm_red[0];

    float var = 0.0f;
    for (int d = tid; d < kVisHidden; d += blockDim.x) {
        float diff = sm_x[d] - mean;
        var += diff * diff;
    }
    var = warp_reduce_sum(var);
    if (lane == 0) sm_red[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_red[0] = rsqrtf(s / (float)kVisHidden + kVisLnEps);
    }
    __syncthreads();
    const float inv_std = sm_red[0];

    for (int d = tid; d < kVisHidden; d += blockDim.x) {
        float y = (sm_x[d] - mean) * inv_std * bf16_to_f32(__ldg(w + d)) + bf16_to_f32(__ldg(b + d));
        ro[d] = f32_to_bf16(y);
    }
}

// ============================================================================
// 3. QKV Bias + 2D Axial RoPE (head_dim=72, spatial_dim=36, theta=10000) + Split to Q, K, V
//    Input qkv:  [N_patch, 3, 16, 72]
//    Output q,k,v: [N_patch, 16, 72]
//    Grid = (N_patch, 16), Block = 72
// ============================================================================
__global__ void k_vis_qkv_bias_rope_split(const __nv_bfloat16* __restrict__ qkv,  // [N, 3456]
                                          const __nv_bfloat16* __restrict__ bias, // [3456]
                                          const int32_t* __restrict__ pos_hw,     // [N, 2]
                                          __nv_bfloat16* __restrict__ q_out,      // [N, 16, 72]
                                          __nv_bfloat16* __restrict__ k_out,      // [N, 16, 72]
                                          __nv_bfloat16* __restrict__ v_out) {    // [N, 16, 72]
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..71

    const size_t base_qkv = (size_t)p * (3 * kVisHidden);
    const int off_q = 0 * kVisHidden + h * kVisHeadDim + d;
    const int off_k = 1 * kVisHidden + h * kVisHeadDim + d;
    const int off_v = 2 * kVisHidden + h * kVisHeadDim + d;

    __shared__ float sm_q[kVisHeadDim];
    __shared__ float sm_k[kVisHeadDim];

    float qv = bf16_to_f32(qkv[base_qkv + off_q]) + bf16_to_f32(__ldg(bias + off_q));
    float kv = bf16_to_f32(qkv[base_qkv + off_k]) + bf16_to_f32(__ldg(bias + off_k));
    float vv = bf16_to_f32(qkv[base_qkv + off_v]) + bf16_to_f32(__ldg(bias + off_v));

    // Match PyTorch linear bias output dtype (BF16) before apply_rotary_pos_emb_vision casts to FP32
    sm_q[d] = bf16_to_f32(f32_to_bf16(qv));
    sm_k[d] = bf16_to_f32(f32_to_bf16(kv));
    __syncthreads();

    const size_t out_base = ((size_t)p * kVisHeads + h) * kVisHeadDim;
    v_out[out_base + d] = f32_to_bf16(vv);

    if (d < 36) {
        const int ph = pos_hw[p * 2 + 0];
        const int pw = pos_hw[p * 2 + 1];
        const int coord = (d < 18) ? ph : pw;
        const int fi = (d < 18) ? d : (d - 18);
        const float inv_freq = powf(kVisRopeTheta, -(float)(2 * fi) / 36.0f);
        const float ang = (float)coord * inv_freq;
        float s, c;
        __sincosf(ang, &s, &c);

        float q0 = sm_q[d], q1 = sm_q[d + 36];
        q_out[out_base + d]      = f32_to_bf16(q0 * c - q1 * s);
        q_out[out_base + d + 36] = f32_to_bf16(q1 * c + q0 * s);

        float k0 = sm_k[d], k1 = sm_k[d + 36];
        k_out[out_base + d]      = f32_to_bf16(k0 * c - k1 * s);
        k_out[out_base + d + 36] = f32_to_bf16(k1 * c + k0 * s);
    }
}

// ============================================================================
// 4. Tensor Core mma_bf16_m16n8k16 FlashAttention-2 for ViT (head_dim=72, non-causal)
//    Br = 64 (4 warps x 16 rows), Bc = 32, D = 72 (padded to 80 in SMEM)
//    Grid = (ceil(S / 64), 16), Block = 128
// ============================================================================
__device__ __forceinline__ uint32_t pack_bf16x2_from_f32(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_bf16x2_from_bf16(__nv_bfloat16 a, __nv_bfloat16 b) {
    __nv_bfloat162 h = __halves2bfloat162(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void k_vis_flash_attn_mma(const __nv_bfloat16* __restrict__ q_all, // [N_tot, 16, 72]
                                     const __nv_bfloat16* __restrict__ k_all, // [N_tot, 16, 72]
                                     const __nv_bfloat16* __restrict__ v_all, // [N_tot, 16, 72]
                                     __nv_bfloat16* __restrict__ o_all,       // [N_tot, 16, 72]
                                     int seg_start,
                                     int S) {
    constexpr int kBr   = 64;
    constexpr int kBc   = 32;
    constexpr int kDpad = 80; // 5 * 16, zero-padded cols 72..79

    const int q_block = blockIdx.x * kBr;
    const int head    = blockIdx.y;
    const int tid     = threadIdx.x; // 0..127
    const int wid     = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int gid     = lane >> 2;   // 0..7
    const int tg      = lane & 3;    // 0..3

    const float scale = 0.11785113019775793f; // 1 / sqrt(72)

    __shared__ __nv_bfloat16 sm_Q[kBr][kDpad];
    __shared__ __nv_bfloat16 sm_K[kBc][kDpad];
    __shared__ __nv_bfloat16 sm_V[kBc][kDpad];

    // Load Q tile [kBr, 72] (+ zero pad 72..79)
    for (int idx = tid; idx < kBr * kDpad; idx += 128) {
        const int r = idx / kDpad;
        const int d = idx % kDpad;
        const int gr = q_block + r;
        if (gr < S && d < kVisHeadDim) {
            sm_Q[r][d] = q_all[((size_t)(seg_start + gr) * kVisHeads + head) * kVisHeadDim + d];
        } else {
            sm_Q[r][d] = f32_to_bf16(0.0f);
        }
    }
    __syncthreads();

    // Per-warp online softmax state & output accumulator (9 tiles x 8 cols = 72 exact dims!)
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f,   l_row1 = 0.0f;
    float acc[9][4];
#pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f; acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }

    const int wr0 = wid * 16 + gid;
    const int wr1 = wr0 + 8;

    for (int kb = 0; kb < S; kb += kBc) {
        // Collaboratively load K and V tiles [kBc, 72] (+ zero pad)
        for (int idx = tid; idx < kBc * kDpad; idx += 128) {
            const int r = idx / kDpad;
            const int d = idx % kDpad;
            const int gr = kb + r;
            if (gr < S && d < kVisHeadDim) {
                const size_t off = ((size_t)(seg_start + gr) * kVisHeads + head) * kVisHeadDim + d;
                sm_K[r][d] = k_all[off];
                sm_V[r][d] = v_all[off];
            } else {
                sm_K[r][d] = f32_to_bf16(0.0f);
                sm_V[r][d] = f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        // 1) Compute S_tile[16, 32] = Q[16, 80] @ K[32, 80]^T using mma_bf16_m16n8k16
        float sc[4][4] = {};
#pragma unroll
        for (int kt = 0; kt < 5; ++kt) {
            const int d0 = kt * 16 + tg * 2;
            uint32_t qa[4];
            qa[0] = pack_bf16x2_from_bf16(sm_Q[wr0][d0],     sm_Q[wr0][d0 + 1]);
            qa[1] = pack_bf16x2_from_bf16(sm_Q[wr1][d0],     sm_Q[wr1][d0 + 1]);
            qa[2] = pack_bf16x2_from_bf16(sm_Q[wr0][d0 + 8], sm_Q[wr0][d0 + 9]);
            qa[3] = pack_bf16x2_from_bf16(sm_Q[wr1][d0 + 8], sm_Q[wr1][d0 + 9]);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kr = nt * 8 + gid;
                uint32_t kb0 = pack_bf16x2_from_bf16(sm_K[kr][d0],     sm_K[kr][d0 + 1]);
                uint32_t kb1 = pack_bf16x2_from_bf16(sm_K[kr][d0 + 8], sm_K[kr][d0 + 9]);
                mma_bf16_m16n8k16(sc[nt], qa, kb0, kb1);
            }
        }

        // 2) Scale, mask OOB columns, and online softmax over row0 & row1
        float m0_blk = -1e30f;
        float m1_blk = -1e30f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = kb + nt * 8 + tg * 2;
            const int c1 = c0 + 1;
            sc[nt][0] = (c0 < S) ? (sc[nt][0] * scale) : -1e30f;
            sc[nt][1] = (c1 < S) ? (sc[nt][1] * scale) : -1e30f;
            sc[nt][2] = (c0 < S) ? (sc[nt][2] * scale) : -1e30f;
            sc[nt][3] = (c1 < S) ? (sc[nt][3] * scale) : -1e30f;
            m0_blk = fmaxf(m0_blk, fmaxf(sc[nt][0], sc[nt][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(sc[nt][2], sc[nt][3]));
        }
        // Reduce max across 4 lanes sharing the same row (gid)
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffffu, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffffu, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffffu, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffffu, m1_blk, 2));

        const float m0_new = fmaxf(m_row0, m0_blk);
        const float m1_new = fmaxf(m_row1, m1_blk);
        const float alpha0 = expf(m_row0 - m0_new);
        const float alpha1 = expf(m_row1 - m1_new);
        m_row0 = m0_new;
        m_row1 = m1_new;

        l_row0 *= alpha0;
        l_row1 *= alpha1;
#pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            acc[dt][0] *= alpha0;
            acc[dt][1] *= alpha0;
            acc[dt][2] *= alpha1;
            acc[dt][3] *= alpha1;
        }

        float p0_sum = 0.0f;
        float p1_sum = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = kb + nt * 8 + tg * 2;
            const int c1 = c0 + 1;
            sc[nt][0] = (c0 < S) ? expf(sc[nt][0] - m0_new) : 0.0f;
            sc[nt][1] = (c1 < S) ? expf(sc[nt][1] - m0_new) : 0.0f;
            sc[nt][2] = (c0 < S) ? expf(sc[nt][2] - m1_new) : 0.0f;
            sc[nt][3] = (c1 < S) ? expf(sc[nt][3] - m1_new) : 0.0f;
            p0_sum += sc[nt][0] + sc[nt][1];
            p1_sum += sc[nt][2] + sc[nt][3];
        }
        p0_sum += __shfl_xor_sync(0xffffffffu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xffffffffu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xffffffffu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xffffffffu, p1_sum, 2);
        l_row0 += p0_sum;
        l_row1 += p1_sum;

        // 3) P[16, 32] @ V[32, 72] directly from register P fragments (ZERO SMEM round-trip!)
        uint32_t pa0[4], pa1[4];
        pa0[0] = pack_bf16x2_from_f32(sc[0][0], sc[0][1]);
        pa0[1] = pack_bf16x2_from_f32(sc[0][2], sc[0][3]);
        pa0[2] = pack_bf16x2_from_f32(sc[1][0], sc[1][1]);
        pa0[3] = pack_bf16x2_from_f32(sc[1][2], sc[1][3]);

        pa1[0] = pack_bf16x2_from_f32(sc[2][0], sc[2][1]);
        pa1[1] = pack_bf16x2_from_f32(sc[2][2], sc[2][3]);
        pa1[2] = pack_bf16x2_from_f32(sc[3][0], sc[3][1]);
        pa1[3] = pack_bf16x2_from_f32(sc[3][2], sc[3][3]);

#pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            const int dcol = dt * 8 + gid;
            const int r0 = tg * 2;
            uint32_t vb0 = pack_bf16x2_from_bf16(sm_V[r0][dcol],     sm_V[r0 + 1][dcol]);
            uint32_t vb1 = pack_bf16x2_from_bf16(sm_V[r0 + 8][dcol], sm_V[r0 + 9][dcol]);
            mma_bf16_m16n8k16(acc[dt], pa0, vb0, vb1);

            uint32_t vb2 = pack_bf16x2_from_bf16(sm_V[16 + r0][dcol],     sm_V[16 + r0 + 1][dcol]);
            uint32_t vb3 = pack_bf16x2_from_bf16(sm_V[16 + r0 + 8][dcol], sm_V[16 + r0 + 9][dcol]);
            mma_bf16_m16n8k16(acc[dt], pa1, vb2, vb3);
        }
        __syncthreads();
    }

    // 4) Normalize by l_row and write output [S, 16, 72]
    const int gr0 = q_block + wr0;
    const int gr1 = q_block + wr1;
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;

    if (gr0 < S) {
        __nv_bfloat16* dst0 = o_all + ((size_t)(seg_start + gr0) * kVisHeads + head) * kVisHeadDim;
#pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            const int c = dt * 8 + tg * 2;
            dst0[c]     = f32_to_bf16(acc[dt][0] * inv_l0);
            dst0[c + 1] = f32_to_bf16(acc[dt][1] * inv_l0);
        }
    }
    if (gr1 < S) {
        __nv_bfloat16* dst1 = o_all + ((size_t)(seg_start + gr1) * kVisHeads + head) * kVisHeadDim;
#pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            const int c = dt * 8 + tg * 2;
            dst1[c]     = f32_to_bf16(acc[dt][2] * inv_l1);
            dst1[c + 1] = f32_to_bf16(acc[dt][3] * inv_l1);
        }
    }
}

// Exact FP32 reference bidirectional attention for --test-kernels self-test (Grid = (S, 16), Block = 128)
__global__ void k_vis_attn_ref(const __nv_bfloat16* __restrict__ q,
                               const __nv_bfloat16* __restrict__ k,
                               const __nv_bfloat16* __restrict__ v,
                               __nv_bfloat16* __restrict__ out,
                               int S) {
    const int qr = blockIdx.x;
    const int h  = blockIdx.y;
    const int tid = threadIdx.x;
    const float scale = 0.11785113019775793f;

    __shared__ float sm_q[kVisHeadDim];
    if (tid < kVisHeadDim) {
        sm_q[tid] = bf16_to_f32(q[((size_t)qr * kVisHeads + h) * kVisHeadDim + tid]);
    }
    __syncthreads();

    // Thread tid (0..71) computes output dim tid via exact 2-pass softmax over S
    if (tid >= kVisHeadDim) return;

    float m = -1e30f;
    for (int kr = 0; kr < S; ++kr) {
        const __nv_bfloat16* rk = k + ((size_t)kr * kVisHeads + h) * kVisHeadDim;
        float dot = 0.0f;
        for (int d = 0; d < kVisHeadDim; ++d) dot += sm_q[d] * bf16_to_f32(rk[d]);
        m = fmaxf(m, dot * scale);
    }
    float l = 0.0f;
    float acc = 0.0f;
    for (int kr = 0; kr < S; ++kr) {
        const __nv_bfloat16* rk = k + ((size_t)kr * kVisHeads + h) * kVisHeadDim;
        const __nv_bfloat16* rv = v + ((size_t)kr * kVisHeads + h) * kVisHeadDim;
        float dot = 0.0f;
        for (int d = 0; d < kVisHeadDim; ++d) dot += sm_q[d] * bf16_to_f32(rk[d]);
        float p = expf(dot * scale - m);
        l += p;
        acc += p * bf16_to_f32(rv[tid]);
    }
    out[((size_t)qr * kVisHeads + h) * kVisHeadDim + tid] = f32_to_bf16(acc / l);
}

// ============================================================================
// 5. Bias + Residual Add, Bias + GELU (tanh approx & exact erf), Bias Add
// ============================================================================
__global__ void k_vis_bias_residual_add(__nv_bfloat16* __restrict__ hidden,
                                        const __nv_bfloat16* __restrict__ delta,
                                        const __nv_bfloat16* __restrict__ bias,
                                        int N, int D) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    const int d = (int)(idx % (size_t)D);
    float y = bf16_to_f32(delta[idx]) + bf16_to_f32(__ldg(bias + d));
    // Match PyTorch: residual = residual + bf16(proj(x) + bias)
    hidden[idx] = f32_to_bf16(bf16_to_f32(hidden[idx]) + bf16_to_f32(f32_to_bf16(y)));
}

__global__ void k_vis_bias_gelu_tanh(__nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ bias,
                                     int N, int D) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    const int d = (int)(idx % (size_t)D);
    float v = bf16_to_f32(f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(__ldg(bias + d))));
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    float g = 0.5f * v * (1.0f + tanhf(inner));
    x[idx] = f32_to_bf16(g);
}

__global__ void k_vis_bias_gelu_exact(__nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ bias,
                                      int N, int D) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    const int d = (int)(idx % (size_t)D);
    float v = bf16_to_f32(f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(__ldg(bias + d))));
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    float g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    x[idx] = f32_to_bf16(g);
}

__global__ void k_vis_bias_add(__nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ bias,
                               int N, int D) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    const int d = (int)(idx % (size_t)D);
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(__ldg(bias + d)));
}

// ============================================================================
// 6. Scatter vision embeddings [N_merged, 2048] into HC4 hyper [T, 4, 2048]
//    Grid = (T), Block = 256
// ============================================================================
__global__ void k_scatter_vision_hc4(const __nv_bfloat16* __restrict__ vis_emb,
                                     const int32_t* __restrict__ img_tok_idx,
                                     __nv_bfloat16* __restrict__ hyper) {
    const int t = blockIdx.x;
    const int vi = img_tok_idx[t];
    if (vi < 0) return;

    const uint4* src = reinterpret_cast<const uint4*>(vis_emb + (size_t)vi * kHidden);
    const uint4 v = __ldg(src + threadIdx.x); // 256 threads * 8 BF16 = 2048!
    __nv_bfloat16* dst_base = hyper + (size_t)t * kHCDim;
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        reinterpret_cast<uint4*>(dst_base + (size_t)s * kHidden)[threadIdx.x] = v;
    }
}

void dump_bf16_to_f32_host(const __nv_bfloat16* d_src, size_t n, std::vector<float>& out, cudaStream_t stream) {
    std::vector<uint16_t> h_bf(n);
    CUDA_CHECK(cudaMemcpyAsync(h_bf.data(), d_src, n * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = ((uint32_t)h_bf[i]) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(float));
        out[i] = f;
    }
}

} // namespace

bool vision_encode_images(cublasHandle_t cublas,
                          const VisionWeights& w,
                          const std::vector<VisionImageInput>& images,
                          GpuBuf& out_embeds_bf16,
                          cudaStream_t stream,
                          VisionDebugOutputs* debug_out) {
    if (!w.loaded || images.empty()) {
        out_embeds_bf16.free();
        return false;
    }

    int total_patches = 0;
    for (const auto& img : images) {
        if (img.grid_t <= 0 || img.grid_h <= 0 || img.grid_w <= 0 ||
            (img.grid_h % kVisMergeSize) != 0 || (img.grid_w % kVisMergeSize) != 0) {
            fprintf(stderr, "[pico-qwen4] vision: invalid grid_thw (%d, %d, %d)\n",
                    img.grid_t, img.grid_h, img.grid_w);
            return false;
        }
        const int np = img.num_patches();
        if ((int)img.pixel_values_bf16.size() != np * kVisPatchDim) {
            fprintf(stderr, "[pico-qwen4] vision: pixel_values size mismatch got=%zu exp=%d\n",
                    img.pixel_values_bf16.size(), np * kVisPatchDim);
            return false;
        }
        total_patches += np;
    }
    const int total_merged = total_patches / (kVisMergeSize * kVisMergeSize);

    // 1) Precompute per-patch (row, col), 4-tap bilinear pos_embed indices/weights, & cu_seqlens on host
    std::vector<uint16_t> h_pixels;
    h_pixels.reserve((size_t)total_patches * kVisPatchDim);
    std::vector<int32_t> h_pos_hw((size_t)total_patches * 2);
    std::vector<int32_t> h_interp_idx((size_t)total_patches * 4);
    std::vector<float>   h_interp_wt((size_t)total_patches * 4);
    std::vector<int>     seg_starts;
    std::vector<int>     seg_lens;

    int patch_off = 0;
    for (const auto& img : images) {
        h_pixels.insert(h_pixels.end(), img.pixel_values_bf16.begin(), img.pixel_values_bf16.end());
        const int gt = img.grid_t;
        const int gh = img.grid_h;
        const int gw = img.grid_w;
        const int blocks_h = gh / kVisMergeSize;
        const int blocks_w = gw / kVisMergeSize;
        const float denom_h = (float)std::max(gh - 1, 1);
        const float denom_w = (float)std::max(gw - 1, 1);

        for (int t = 0; t < gt; ++t) {
            seg_starts.push_back(patch_off);
            seg_lens.push_back(gh * gw);
            for (int br = 0; br < blocks_h; ++br) {
                for (int bc = 0; bc < blocks_w; ++bc) {
                    for (int ir = 0; ir < kVisMergeSize; ++ir) {
                        for (int ic = 0; ic < kVisMergeSize; ++ic) {
                            const int row = br * kVisMergeSize + ir;
                            const int col = bc * kVisMergeSize + ic;
                            h_pos_hw[(size_t)patch_off * 2 + 0] = row;
                            h_pos_hw[(size_t)patch_off * 2 + 1] = col;

                            // Exact match to _interpolation_axis_taps_weights(mode="bilinear", align_corners=True)
                            const float src_h = (float)row * (float)(kVisPosGrid - 1) / denom_h;
                            const float src_w = (float)col * (float)(kVisPosGrid - 1) / denom_w;
                            const int h0 = std::clamp((int)std::floor(src_h), 0, kVisPosGrid - 1);
                            const int h1 = std::clamp(h0 + 1, 0, kVisPosGrid - 1);
                            const int w0 = std::clamp((int)std::floor(src_w), 0, kVisPosGrid - 1);
                            const int w1 = std::clamp(w0 + 1, 0, kVisPosGrid - 1);
                            const float dh = std::max(0.0f, src_h - std::floor(src_h));
                            const float dw = std::max(0.0f, src_w - std::floor(src_w));
                            const float wh0 = std::max(0.0f, 1.0f - dh);
                            const float wh1 = std::max(0.0f, dh);
                            const float ww0 = std::max(0.0f, 1.0f - dw);
                            const float ww1 = std::max(0.0f, dw);

                            const size_t o4 = (size_t)patch_off * 4;
                            h_interp_idx[o4 + 0] = h0 * kVisPosGrid + w0;
                            h_interp_idx[o4 + 1] = h0 * kVisPosGrid + w1;
                            h_interp_idx[o4 + 2] = h1 * kVisPosGrid + w0;
                            h_interp_idx[o4 + 3] = h1 * kVisPosGrid + w1;
                            h_interp_wt[o4 + 0]  = wh0 * ww0;
                            h_interp_wt[o4 + 1]  = wh0 * ww1;
                            h_interp_wt[o4 + 2]  = wh1 * ww0;
                            h_interp_wt[o4 + 3]  = wh1 * ww1;
                            ++patch_off;
                        }
                    }
                }
            }
        }
    }

    // 2) Allocate ephemeral GPU scratch buffers sized to total_patches
    GpuBuf d_pixels, d_pos_hw, d_interp_idx, d_interp_wt;
    GpuBuf d_hidden, d_norm, d_tmp, d_qkv, d_q, d_k, d_v, d_mlp;
    d_pixels.alloc((size_t)total_patches * kVisPatchDim * sizeof(__nv_bfloat16));
    d_pos_hw.alloc((size_t)total_patches * 2 * sizeof(int32_t));
    d_interp_idx.alloc((size_t)total_patches * 4 * sizeof(int32_t));
    d_interp_wt.alloc((size_t)total_patches * 4 * sizeof(float));

    d_hidden.alloc((size_t)total_patches * kVisHidden * sizeof(__nv_bfloat16));
    d_norm.alloc((size_t)total_patches * kVisHidden * sizeof(__nv_bfloat16));
    d_tmp.alloc((size_t)total_patches * kVisHidden * sizeof(__nv_bfloat16));
    d_qkv.alloc((size_t)total_patches * 3 * kVisHidden * sizeof(__nv_bfloat16));
    d_q.alloc((size_t)total_patches * kVisHidden * sizeof(__nv_bfloat16));
    d_k.alloc((size_t)total_patches * kVisHidden * sizeof(__nv_bfloat16));
    d_v.alloc((size_t)total_patches * kVisHidden * sizeof(__nv_bfloat16));
    // Reused for both block MLP [N_patch, 4304] and merger fc1 [N_merged, 4608] (N_patch*4304 >= N_merged*4608!)
    d_mlp.alloc(std::max((size_t)total_patches * kVisFF, (size_t)total_merged * kVisMergeDim) * sizeof(__nv_bfloat16));
    out_embeds_bf16.alloc((size_t)total_merged * kHidden * sizeof(__nv_bfloat16));

    CUDA_CHECK(cudaMemcpyAsync(d_pixels.ptr, h_pixels.data(), d_pixels.bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_hw.ptr, h_pos_hw.data(), d_pos_hw.bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_interp_idx.ptr, h_interp_idx.data(), d_interp_idx.bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_interp_wt.ptr, h_interp_wt.data(), d_interp_wt.bytes, cudaMemcpyHostToDevice, stream));

    // 3) PatchEmbed + Bilinear PosEmbed
    bf16_linear(cublas, w.patch_proj_w, d_pixels.as<__nv_bfloat16>(), d_hidden.as<__nv_bfloat16>(),
                total_patches, kVisHidden, kVisPatchDim, stream);
    k_vis_add_bias_pos_embed<<<total_patches, 256, 0, stream>>>(
        d_hidden.as<__nv_bfloat16>(), w.patch_proj_b, w.pos_embed,
        d_interp_idx.as<int32_t>(), d_interp_wt.as<float>());

    if (debug_out) {
        dump_bf16_to_f32_host(d_hidden.as<__nv_bfloat16>(), (size_t)total_patches * kVisHidden,
                              debug_out->after_patch_pos, stream);
    }

    const int n_hid_blocks = (int)(((size_t)total_patches * kVisHidden + 255) / 256);
    const int n_mlp_blocks = (int)(((size_t)total_patches * kVisFF + 255) / 256);

    // 4) 27 Vision Transformer Blocks
    for (int l = 0; l < kVisLayers; ++l) {
        const VisionBlockWeights& blk = w.blocks[l];

        // 4a) Pre-Attn LayerNorm
        k_vis_layernorm<<<total_patches, 256, 0, stream>>>(
            d_hidden.as<__nv_bfloat16>(), blk.norm1_w, blk.norm1_b, d_norm.as<__nv_bfloat16>());

        // 4b) QKV projection + bias + 2D Axial RoPE + split
        bf16_linear(cublas, blk.qkv_w, d_norm.as<__nv_bfloat16>(), d_qkv.as<__nv_bfloat16>(),
                    total_patches, 3 * kVisHidden, kVisHidden, stream);
        k_vis_qkv_bias_rope_split<<<dim3(total_patches, kVisHeads), kVisHeadDim, 0, stream>>>(
            d_qkv.as<__nv_bfloat16>(), blk.qkv_b, d_pos_hw.as<int32_t>(),
            d_q.as<__nv_bfloat16>(), d_k.as<__nv_bfloat16>(), d_v.as<__nv_bfloat16>());

        // 4c) Per-frame bidirectional FlashAttention-2 (mma_bf16_m16n8k16) -> d_norm [N_patch, 16, 72]
        for (size_t si = 0; si < seg_starts.size(); ++si) {
            const int S = seg_lens[si];
            dim3 grid((S + 63) / 64, kVisHeads);
            k_vis_flash_attn_mma<<<grid, 128, 0, stream>>>(
                d_q.as<__nv_bfloat16>(), d_k.as<__nv_bfloat16>(), d_v.as<__nv_bfloat16>(),
                d_norm.as<__nv_bfloat16>(), seg_starts[si], S);
        }

        // 4d) Output projection + bias + residual
        bf16_linear(cublas, blk.proj_w, d_norm.as<__nv_bfloat16>(), d_tmp.as<__nv_bfloat16>(),
                    total_patches, kVisHidden, kVisHidden, stream);
        k_vis_bias_residual_add<<<n_hid_blocks, 256, 0, stream>>>(
            d_hidden.as<__nv_bfloat16>(), d_tmp.as<__nv_bfloat16>(), blk.proj_b, total_patches, kVisHidden);

        // 4e) Pre-MLP LayerNorm
        k_vis_layernorm<<<total_patches, 256, 0, stream>>>(
            d_hidden.as<__nv_bfloat16>(), blk.norm2_w, blk.norm2_b, d_norm.as<__nv_bfloat16>());

        // 4f) MLP fc1 + gelu_pytorch_tanh -> fc2 + bias + residual
        bf16_linear(cublas, blk.fc1_w, d_norm.as<__nv_bfloat16>(), d_mlp.as<__nv_bfloat16>(),
                    total_patches, kVisFF, kVisHidden, stream);
        k_vis_bias_gelu_tanh<<<n_mlp_blocks, 256, 0, stream>>>(
            d_mlp.as<__nv_bfloat16>(), blk.fc1_b, total_patches, kVisFF);
        bf16_linear(cublas, blk.fc2_w, d_mlp.as<__nv_bfloat16>(), d_tmp.as<__nv_bfloat16>(),
                    total_patches, kVisHidden, kVisFF, stream);
        k_vis_bias_residual_add<<<n_hid_blocks, 256, 0, stream>>>(
            d_hidden.as<__nv_bfloat16>(), d_tmp.as<__nv_bfloat16>(), blk.fc2_b, total_patches, kVisHidden);

        if (debug_out && l == 0) {
            dump_bf16_to_f32_host(d_hidden.as<__nv_bfloat16>(), (size_t)total_patches * kVisHidden,
                                  debug_out->after_block0, stream);
        }
    }

    // 5) 2x2 PatchMerger (use_postshuffle_norm=False: LayerNorm(1152) BEFORE grouping 4 patches -> 4608!)
    k_vis_layernorm<<<total_patches, 256, 0, stream>>>(
        d_hidden.as<__nv_bfloat16>(), w.merger_norm_w, w.merger_norm_b, d_norm.as<__nv_bfloat16>());
    bf16_linear(cublas, w.merger_fc1_w, d_norm.as<__nv_bfloat16>(), d_mlp.as<__nv_bfloat16>(),
                total_merged, kVisMergeDim, kVisMergeDim, stream);
    const int n_m1_blocks = (int)(((size_t)total_merged * kVisMergeDim + 255) / 256);
    k_vis_bias_gelu_exact<<<n_m1_blocks, 256, 0, stream>>>(
        d_mlp.as<__nv_bfloat16>(), w.merger_fc1_b, total_merged, kVisMergeDim);
    bf16_linear(cublas, w.merger_fc2_w, d_mlp.as<__nv_bfloat16>(), out_embeds_bf16.as<__nv_bfloat16>(),
                total_merged, kHidden, kVisMergeDim, stream);
    const int n_m2_blocks = (int)(((size_t)total_merged * kHidden + 255) / 256);
    k_vis_bias_add<<<n_m2_blocks, 256, 0, stream>>>(
        out_embeds_bf16.as<__nv_bfloat16>(), w.merger_fc2_b, total_merged, kHidden);

    if (debug_out) {
        dump_bf16_to_f32_host(out_embeds_bf16.as<__nv_bfloat16>(), (size_t)total_merged * kHidden,
                              debug_out->merged_out, stream);
    }

    // Synchronize before ephemeral scratch GpuBufs go out of scope!
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

void vision_scatter_to_hc4(const __nv_bfloat16* d_vision_embeds,
                           const int32_t* d_img_tok_idx,
                           __nv_bfloat16* d_hyper,
                           int T,
                           cudaStream_t stream) {
    if (T <= 0 || !d_vision_embeds || !d_img_tok_idx) return;
    k_scatter_vision_hc4<<<T, 256, 0, stream>>>(d_vision_embeds, d_img_tok_idx, d_hyper);
}

void vision_test_attn_compare(const __nv_bfloat16* d_q,
                              const __nv_bfloat16* d_k,
                              const __nv_bfloat16* d_v,
                              __nv_bfloat16* d_out_ref,
                              __nv_bfloat16* d_out_fast,
                              int S,
                              cudaStream_t stream) {
    k_vis_attn_ref<<<dim3(S, kVisHeads), 128, 0, stream>>>(d_q, d_k, d_v, d_out_ref, S);
    k_vis_flash_attn_mma<<<dim3((S + 63) / 64, kVisHeads), 128, 0, stream>>>(
        d_q, d_k, d_v, d_out_fast, 0, S);
}

} // namespace pico
